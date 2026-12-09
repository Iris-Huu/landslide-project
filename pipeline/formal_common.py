"""Shared helpers for the formal pre-test, test evaluation and statistics (supervisor scripts)."""
import numpy as np
import torch

import pilot
from src.models.deeplabv3plus import build_deeplabv3plus
from src.models.segformer import build_segformer

# fine logit histograms for pool thresholds (0.01-wide bins on [-40, 40])
LO, HI, W = -40.0, 40.0, 0.01
NB = int(round((HI - LO) / W))
EDGES_LEFT = LO + W * np.arange(NB)
# test-block histograms: fused probability -> logit, 0.01-wide bins on [-16.5, 16.5]; logit 0 is a bin edge
TLO, THI, TW = -16.5, 16.5, 0.01
TNB = int(round((THI - TLO) / TW))
PROFILES = {'deeplab': 'configs/protocols/current/uav_a_resnet50_imagenet_v1.json',
            'segformer': 'configs/protocols/current/segformer_mit_b2_imagenet_v1.json'}


def hist_of(logits):
    idx = torch.clamp(((logits - LO) / W).long(), 0, NB - 1)
    return torch.bincount(idx, minlength=NB)


def otsu_scalar(h):
    """SCALAR Appendix C: clip p to [0.001, 0.999]; 1000 equal-width logit bins on [-7, 7]; sigmoid; clip [0.02, 0.98].
    Returns the logit threshold (positives: logit >= threshold)."""
    x = EDGES_LEFT + W / 2
    lim = float(np.log(0.999 / 0.001))
    xc = np.clip(x, -lim, lim)
    j = np.clip(np.round((xc + 7.0) / 14.0 * 999).astype(int), 0, 999)
    hb = np.bincount(j, weights=np.asarray(h, dtype=np.float64), minlength=1000)
    z = -7.0 + 14.0 * np.arange(1000) / 999
    tot = hb.sum(); w0 = np.cumsum(hb); w1 = tot - w0; m0 = np.cumsum(hb * z); mt = m0[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        mu0 = m0 / w0; mu1 = (mt - m0) / w1
        between = (w0 / tot) * (w1 / tot) * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = 0.0
    k = int(np.argmax(between[:-1]))
    p = float(np.clip(1 / (1 + np.exp(-z[k])), 0.02, 0.98))
    return float(np.log(p / (1 - p)))


def quantile(h, frac):
    """Logit threshold (a bin's left edge) whose exceedance fraction is closest to frac."""
    h = np.asarray(h, dtype=np.float64)
    exceed = np.cumsum(h[::-1])[::-1] / h.sum()
    k = int(np.argmin(np.abs(exceed - frac)))
    return float(EDGES_LEFT[k])


def val_threshold(hist_half_label_bin):
    """Probability threshold on the 0.005 grid maximising pooled validation IoU (ties: lowest)."""
    total = np.asarray(hist_half_label_bin).sum(axis=0)
    best, best_iou = None, -1.0
    for t in range(5, 1000, 5):
        tp = total[1, t:].sum(); fp = total[0, t:].sum(); fn = total[1, :t].sum()
        iou = tp / max(tp + fp + fn, 1)
        if iou > best_iou + 1e-12:
            best, best_iou = t, iou
    return best / 1000.0, float(best_iou)


def build(arch):
    if arch == 'deeplab':
        return build_deeplabv3plus('resnet50', None)[0]
    if arch == 'segformer':
        return build_segformer('mit_b2', None, pretrained_required=False, expected_sha256=None)[0]
    raise ValueError(arch)


def load_dl_sf(entry, device='cuda:0'):
    ckpt = torch.load(entry['checkpoint'], map_location='cpu', weights_only=False)  # absolute, or relative to cwd
    model = build(entry['arch'])
    model.load_state_dict(ckpt['model'], strict=True)
    return model.to(device).eval()


def adabn_(model, loader, device='cuda:0'):
    """Re-estimate every BatchNorm layer on the unlabelled pool (only BN in train mode; dropout stays off)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats(); m.momentum = None; m.train()
    with torch.no_grad():
        for b in loader:
            model(b['image'].to(device))
    model.eval()
    return {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
