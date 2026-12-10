"""Method pilots (Longxi, validation band only; the test band is never read).
Shared helpers: 833-px block geometry of the Longxi training region, block-masked and pseudo-labelled training sets,
fused validation-band evaluation (the lx_eval protocol of ft_run.py), training loops."""
import numpy as np
import rasterio
import torch

import formal_common as FC
import lx_common as L
from formal_stats import ap_oracle, kbin, lgt
from formal_test_eval import BLOCK, SIDE, STEP, block_hist, logit_bins
from lx_train import build
from src.data.inference_validity import inference_valid_mask
from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8
from src.metrics.mosaic_v1 import ProbabilityMosaic
from src.training.segmentation_steps import masked_dice_bce

DEV = 'cuda:0'
Z0 = int(round(-FC.TLO / FC.TW))
PGRID = np.arange(5, 1000, 5) / 1000.0
KGRID = np.array([kbin(lgt(p)) for p in PGRID])
VAL_TOP = 85 * STEP  # first pixel row of the validation band


def train_rows():
    rows = [r for r in L.rows_of(L.SPLIT) if r['split'] == 'train']
    assert len(rows) == 1777, len(rows)
    return rows


def tile_blocks(r):
    y0, x0 = int(r['grid_row']) * STEP, int(r['grid_col']) * STEP
    return {(by, bx) for by in range(y0 // BLOCK, (y0 + SIDE - 1) // BLOCK + 1)
            for bx in range(x0 // BLOCK, (x0 + SIDE - 1) // BLOCK + 1)}


def block_mask2d(r, bset):
    y = int(r['grid_row']) * STEP + np.arange(SIDE)
    x = int(r['grid_col']) * STEP + np.arange(SIDE)
    by, bx = (y // BLOCK)[:, None], (x // BLOCK)[None, :]
    m = np.zeros((SIDE, SIDE), bool)
    for b0, b1 in bset:
        m |= (by == b0) & (bx == b1)
    return m


def read_rgb(path):
    with rasterio.Env(GDAL_PAM_ENABLED='NO'):
        with rasterio.open(L.ROOT / path) as ds:
            return ds.read()


class BlockTiles2D(torch.utils.data.Dataset):
    """Labelled training-region tiles, loss restricted to the drawn 833-px blocks."""

    def __init__(self, rows, blocks, seed, preprocessing):
        bset = {tuple(b) for b in blocks}
        self.items = []
        for r in rows:
            if tile_blocks(r) & bset:
                m = block_mask2d(r, bset)
                if m.any():
                    self.items.append((r, m))
        self.seed, self.epoch, self.pre = seed, 1, preprocessing

    def __len__(self):
        return len(self.items)

    def set_epoch(self, e):
        self.epoch = e

    def __getitem__(self, i):
        r, m = self.items[i]
        image, label, valid = L.read_tile(r, L.ROOT, SIDE)
        valid = np.asarray(valid, bool) & m
        image, label, valid = L.apply_geometry(image, label, valid, *L.sample_geometry(self.seed, self.epoch, i))
        image = preprocess_rgb_uint8(image.copy(), self.pre)
        return (torch.from_numpy(image.copy()), torch.from_numpy(label.copy()).unsqueeze(0).float(),
                torch.from_numpy(valid.copy()).unsqueeze(0))


class PseudoTiles(torch.utils.data.Dataset):
    """Unlabelled pool tiles with fixed pseudo-labels; ignored pixels are marked invalid."""

    def __init__(self, items, seed, preprocessing):
        self.items, self.seed, self.epoch, self.pre = items, seed, 1, preprocessing  # items: (row, pseudo, keep)

    def __len__(self):
        return len(self.items)

    def set_epoch(self, e):
        self.epoch = e

    def __getitem__(self, i):
        r, pseudo, keep = self.items[i]
        rgb = read_rgb(r['img_path'])
        valid = np.asarray(inference_valid_mask(rgb), bool) & keep
        image, label, valid = L.apply_geometry(rgb, pseudo.copy(), valid, *L.sample_geometry(self.seed, self.epoch, i))
        image = preprocess_rgb_uint8(image.copy(), self.pre)
        return (torch.from_numpy(image.copy()), torch.from_numpy(label.copy()).unsqueeze(0).float(),
                torch.from_numpy(valid.copy()).unsqueeze(0))


def pool_logits(model, rows, batch=16):
    """Per-tile logits (float32) and validity of unlabelled tiles, in the training preprocessing (IMAGENET)."""
    out = []
    model.eval()
    with torch.no_grad():
        for b0 in range(0, len(rows), batch):
            rgbs = [read_rgb(r['img_path']) for r in rows[b0:b0 + batch]]
            x = torch.stack([torch.from_numpy(preprocess_rgb_uint8(g.copy(), IMAGENET).copy()) for g in rgbs]).to(DEV)
            z = model(x)[:, 0].float().cpu().numpy()
            for g, zz in zip(rgbs, z):
                out.append((zz, np.asarray(inference_valid_mask(g), bool)))
    return out


def fused_hist(model, rows):
    """lx_eval.py protocol on the given rows: batch 1, IMAGENET, ProbabilityMosaic, global 833-px blocks."""
    tiles = []
    for r in rows:
        image, label, valid = L.read_tile(r, L.ROOT, SIDE)
        tiles.append({'row': int(r['grid_row']), 'col': int(r['grid_col']), 'image': image, 'label': label,
                      'valid': np.asarray(valid, bool)})
    top = min(t['row'] for t in tiles) * STEP; left = min(t['col'] for t in tiles) * STEP
    H = max(t['row'] for t in tiles) * STEP + SIDE - top; W = max(t['col'] for t in tiles) * STEP + SIDE - left
    mosaic = ProbabilityMosaic(H, W)
    model.eval()
    with torch.no_grad():
        for t in tiles:
            x = torch.from_numpy(preprocess_rgb_uint8(t['image'].copy(), IMAGENET).copy()).unsqueeze(0).to(DEV)
            p = torch.sigmoid(model(x))[0, 0].float().cpu().numpy().astype(np.float64)
            mosaic.add(p, t['label'], t['valid'], t['row'] * STEP - top, t['col'] * STEP - left)
    prob, truth, valid = mosaic.result()
    return block_hist(logit_bins(prob), truth, valid, top, left, 0, BLOCK)


def blocks_hist(model, trows, blocks):
    """Fused histogram restricted to the drawn training-region blocks (one mosaic per block)."""
    total = None
    for b in blocks:
        rows = [r for r in trows if tuple(b) in tile_blocks(r)]
        ids, h = fused_hist(model, rows)
        sel = (ids[:, 1] == b[0]) & (ids[:, 2] == b[1])
        hb = h[sel].sum(0).astype(np.int64)
        total = hb if total is None else total + hb
    return total


def pick_bin(h2):
    """Threshold bin maximising pooled IoU over the 0.005 probability grid (first maximum), as in ft_run.py."""
    c1 = np.cumsum(h2[1, ::-1])[::-1]; c0 = np.cumsum(h2[0, ::-1])[::-1]
    tp = c1[KGRID].astype(float); fp = c0[KGRID].astype(float); fn = h2[1].sum() - tp
    j = int(np.argmax(tp / np.maximum(tp + fp + fn, 1)))
    return int(KGRID[j]), float(PGRID[j])


def metrics(h, kt=None):
    tot = h.sum(0).astype(np.int64)

    def at(k):
        tp = tot[1, k:].sum(); fp = tot[0, k:].sum(); fn = tot[1, :k].sum()
        return float(tp / max(tp + fp + fn, 1)), float((tp + fp) / tot.sum())
    i05, pp05 = at(Z0)
    ap, oracle = ap_oracle(h.astype(np.int64))
    true = float(tot[1].sum() / tot.sum())
    out = {'iou@0.5': i05, 'pred_true@0.5': pp05 / true, 'ap': float(ap), 'oracle_iou': float(oracle), 'true_pos': true}
    if kt is not None:
        out['iou@kthr'], ppk = at(kt)
        out['pred_true@kthr'] = ppk / true
    return out


def val_eval(model, kt=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = model.to(memory_format=torch.contiguous_format).eval()
    _, h = fused_hist(model, L.split_rows('val'))
    return metrics(h, kt)


def norm_affine_params(model):
    ps = []
    for m in model.modules():
        if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.LayerNorm, torch.nn.GroupNorm)):
            ps += [p for p in (m.weight, m.bias) if p is not None]
    return ps


def train_loop(model, ds, steps, seed, arch, params=None, lr=None, loss='seg'):
    """ft_run.py loop: per-epoch permutations, batch 8, Adam, BCE+Dice on valid pixels (or entropy for TENT)."""
    cfg = L.CFG[arch]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    model = model.to(memory_format=torch.channels_last).train()
    if params is None:
        params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr or cfg['learning_rate'])
    rng = np.random.default_rng(seed)
    n, step, epoch, diverged = len(ds), 0, 1, False
    while step < steps and not diverged:
        ds.set_epoch(epoch)
        order = rng.permutation(n).tolist()
        while len(order) < 8:
            order += rng.permutation(n).tolist()
        for b0 in range(0, len(order) - 7, 8):
            batch = [ds[i] for i in order[b0:b0 + 8]]
            image = torch.stack([b[0] for b in batch]).to(DEV).to(memory_format=torch.channels_last)
            label = torch.stack([b[1] for b in batch]).to(DEV)
            valid = torch.stack([b[2] for b in batch]).to(DEV)
            opt.zero_grad(set_to_none=True)
            z = model(image)
            if loss == 'entropy':
                p = torch.sigmoid(z).clamp(1e-6, 1 - 1e-6)
                ent = -(p * p.log() + (1 - p) * (1 - p).log())
                v = valid.float()
                lv = (ent * v).sum() / v.sum().clamp(min=1)
            else:
                lv = masked_dice_bce(z, label, valid, cfg['bce_weight'], cfg['dice_weight'], cfg['dice_smooth'])
            if not torch.isfinite(lv):
                diverged = True
                break
            lv.backward()
            opt.step()
            step += 1
            if step >= steps:
                break
        epoch += 1
    return model, step, diverged


def load_base(entry):
    return FC.load_dl_sf(entry, DEV)


def fresh(arch):
    return build(arch).to(DEV)
