"""X3 (supervisor pilot): frozen DINOv3 ViT-L/16 + 1x1 linear head, using the student's model code and weights.

Part 1 re-evaluates the student's controlled heads (800 updates, Adam 1e-4, batch 4) on the 71 validation tiles
with the same calibration decomposition used for DeepLab and SegFormer.
Part 2 trains fresh heads to convergence on cached frozen features. Every training tile is encoded once in each of
the 8 distinct views produced by the student's augmentation (flips x quarter turns; sample_geometry draws 16 equally
likely combinations that map two-to-one onto these 8), so a head update costs almost nothing. Sampling follows the
student's loop: a stream of per-epoch permutations, batch 4, one uniformly drawn view per draw.
The 71 validation tiles only; the 149 test tiles are never opened (FormalUAVDataset refuses the test split).

usage: python dino_x3.py --variant sat493m --out runs/X3_sat493m.json [--quick]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('/root/autodl-tmp/landslide_project')
sys.path.insert(0, str(ROOT))
from src.data.e2_training_v1 import E2TrainingDataset  # noqa: E402
from src.data.uav_formal_v1 import FormalUAVDataset  # noqa: E402
from src.data.geometric_augmentation import BASIC_GEOMETRY, apply_geometry  # noqa: E402
from src.metrics.checkpoint_evaluation import read_tile  # noqa: E402
from src.models.dinov3_segmentation import build_local_dinov3  # noqa: E402
from src.training.segmentation_steps import masked_dice_bce  # noqa: E402

CFG = json.loads((ROOT / 'configs/protocols/current/dinov3_n237_controlled_800_v1.json').read_text())
SPLIT = ROOT / 'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
UAV_DIR = ROOT / 'data/raw/CAS/Moxitaidi_UAV_0.6m'
EXP = ROOT / 'experiments/dinov3_n237_controlled_800_v1'
TRAIN_PREVALENCE = {'A': 0.0875, 'B': 0.0687, 'C': 0.1330, 'D': 0.0670}
VIEWS = [(h, False, q) for h in (False, True) for q in range(4)]  # the 8 distinct dihedral views
BINS = 1000
DEV = 'cuda:0'


def val_halves():
    rows = [r for r in csv.DictReader(SPLIT.open(encoding='utf-8-sig')) if r['split_v1'] == 'val']
    cols = sorted(int(r['grid_col']) for r in rows)
    median = cols[len(cols) // 2]
    return {r['filename']: int(int(r['grid_col']) >= median) for r in rows}


@torch.no_grad()
def encode(model, images):
    """Frozen patch features exactly as FrozenDINOv3Segmentation.forward computes them (fp32)."""
    feats = model.encoder(pixel_values=(images - model.mean) / model.std).last_hidden_state
    tokens = feats[:, model.special_tokens:, :]
    b, n, c = tokens.shape
    g = int(round(n ** 0.5))
    return tokens.transpose(1, 2).reshape(b, c, g, g)


def logits_of(head, f):
    return F.interpolate(head(f), size=(512, 512), mode='bilinear', align_corners=False)


def summarise(hist, ap, prior, nll):
    """Same post-processing as pilot.evaluate (hist: half x label x bin)."""
    def counts(hh, t):
        return hh[1, t:].sum(), hh[0, t:].sum(), hh[1, :t].sum()

    def iou(tp, fp, fn):
        return float(tp / max(tp + fp + fn, 1))

    total = hist.sum(axis=0)
    tp, fp, fn = counts(total, 500)
    n_valid = int(total.sum())
    out = {'iou@0.5': iou(tp, fp, fn), 'precision@0.5': float(tp / max(tp + fp, 1)),
           'recall@0.5': float(tp / max(tp + fn, 1)), 'pred_pos_frac@0.5': float((tp + fp) / n_valid),
           'true_pos_frac': float(total[1].sum() / n_valid), 'ap': ap, 'val_nll': nll}
    grid = list(range(5, 1000, 5))
    ious = [iou(*counts(total, t)) for t in grid]
    j = int(np.argmax(ious))
    out['oracle_threshold'] = grid[j] / BINS
    out['oracle_iou'] = ious[j]
    cv = np.zeros(3)
    chosen = []
    for h in (0, 1):
        best = grid[int(np.argmax([iou(*counts(hist[1 - h], t)) for t in grid]))]
        chosen.append(best / BINS)
        cv += np.array(counts(hist[h], best), dtype=float)
    out['cv_thresholds'] = chosen
    out['cv_iou'] = iou(*cv)
    allc = total.sum(axis=0).astype(np.float64)
    frac = np.cumsum(allc[::-1])[::-1] / n_valid
    t = int(np.argmin(np.abs(frac - prior)))
    out.update(prior=prior, prior_threshold=t / BINS, prior_iou=iou(*counts(total, t)))
    centers = (np.arange(BINS) + 0.5) / BINS
    w0 = np.cumsum(allc); w1 = allc.sum() - w0; m0 = np.cumsum(allc * centers); mt = m0[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        mu0 = m0 / w0; mu1 = (mt - m0) / w1
        between = (w0 / allc.sum()) * (w1 / allc.sum()) * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = -1
    t_otsu = int(np.argmax(between[:-1])) + 1
    out.update(otsu_threshold=t_otsu / BINS, otsu_iou=iou(*counts(total, t_otsu)))
    out['hist_half_label_bin'] = hist.tolist()
    return out


@torch.no_grad()
def evaluate_head(head, vf, vy, vv, vhalf, prior):
    hist = torch.zeros(4 * BINS, dtype=torch.int64, device=DEV)
    ps, ys = [], []
    nll_sum, n = 0.0, 0
    for i in range(0, vf.shape[0], 8):
        logits = logits_of(head, vf[i:i + 8])[:, 0]
        prob = torch.sigmoid(logits)
        m, y = vv[i:i + 8], vy[i:i + 8]
        nll_sum += float(F.binary_cross_entropy_with_logits(logits[m], y[m].float(), reduction='sum'))
        n += int(m.sum())
        b = torch.clamp((prob * BINS).long(), max=BINS - 1)
        half = vhalf[i:i + 8].view(-1, 1, 1).expand_as(b)
        idx = (half * 2 + y.long()) * BINS + b
        hist += torch.bincount(idx[m], minlength=4 * BINS)
        ps.append(prob[m].half())
        ys.append(y[m])
    p = torch.cat(ps).float()
    y = torch.cat(ys).double()
    order = torch.argsort(-p, stable=True)
    ysorted = y[order]
    precision = torch.cumsum(ysorted, 0) / torch.arange(1, ysorted.numel() + 1, device=DEV, dtype=torch.float64)
    ap = float((precision * ysorted).sum() / ysorted.sum().clamp(min=1))
    return summarise(hist.view(2, 2, BINS).cpu().numpy(), ap, prior, nll_sum / max(n, 1))


def load_student_head(variant, unit, seed):
    d = EXP / variant / unit / f'seed{seed}'
    path = d / 'last.pt'
    if not path.exists():
        audit = json.loads((d / 'reuse_audit.json').read_text())
        path = ROOT / audit['checkpoint']
    c = torch.load(path, map_location='cpu', weights_only=False)
    if 'head' in c:
        state = c['head']
    else:
        model_state = c.get('model', c.get('state_dict', c))
        state = {k[len('head.'):]: v for k, v in model_state.items() if k.startswith('head.')}
    head = torch.nn.Conv2d(1024, 1, kernel_size=1)
    head.load_state_dict(state)
    summary = d / 'summary.json'
    dev = json.loads(summary.read_text()).get('development_validation') if summary.exists() else None
    return head.to(DEV), str(path.relative_to(ROOT)), dev


def encode_unit(model, unit):
    ds = E2TrainingDataset(ROOT / CFG['registry'], unit, 'RGB uint8 / 255', BASIC_GEOMETRY, 17)
    if ds.manifest_sha256 != CFG['unit_manifests'][unit]['sha256']:
        raise SystemExit('unit manifest hash mismatch')
    n = len(ds.rows)
    feats = torch.empty((n * 8, 1024, 32, 32), dtype=torch.float16, device=DEV)
    labels = torch.empty((n * 8, 512, 512), dtype=torch.uint8, device=DEV)
    valids = torch.empty((n * 8, 512, 512), dtype=torch.bool, device=DEV)
    for i, row in enumerate(ds.rows):
        image, label, valid = read_tile(row, ROOT, 512)
        xs = []
        for k, view in enumerate(VIEWS):
            im, la, va = apply_geometry(image, label, valid, *view)
            xs.append(torch.from_numpy(im.astype(np.float32) / np.float32(255)))
            labels[i * 8 + k] = torch.from_numpy(la.copy())
            valids[i * 8 + k] = torch.from_numpy(va.copy().astype(bool))
        feats[i * 8:(i + 1) * 8] = encode(model, torch.stack(xs).to(DEV)).half()
    return feats, labels, valids


def train_head(feats, labels, valids, seed, lr, batch, evals, vdata, prior):
    torch.manual_seed(seed)
    head = torch.nn.Conv2d(1024, 1, kernel_size=1).to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = feats.shape[0] // 8
    order, pos = rng.permutation(n).tolist(), 0
    losses, out, step = [], [], 0
    started = time.time()
    while step < max(evals):
        idx = []
        for _ in range(batch):
            if pos == n:
                order, pos = rng.permutation(n).tolist(), 0
            idx.append(order[pos] * 8 + int(rng.integers(0, 8)))
            pos += 1
        idx = torch.tensor(idx, device=DEV)
        loss = masked_dice_bce(logits_of(head, feats[idx].float()), labels[idx].unsqueeze(1).float(),
                               valids[idx].unsqueeze(1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
        step += 1
        if step in evals:
            r = evaluate_head(head, *vdata, prior)
            r.update(step=step, train_loss_last200=float(torch.stack(losses[-200:]).mean()),
                     seconds=round(time.time() - started, 1))
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=('lvd1689m', 'sat493m'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--quick', action='store_true', help='smoke test: unit A, seed 17, 400 updates')
    args = ap.parse_args()
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f'{out_path} exists; refusing to overwrite')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    snapshot = ROOT / CFG['variants'][args.variant]['snapshot']
    model = build_local_dinov3(snapshot).to(DEV).eval()
    if any(p.requires_grad for p in model.encoder.parameters()):
        raise SystemExit('encoder not frozen')

    val = FormalUAVDataset(SPLIT, UAV_DIR, 'val', 'RGB uint8 / 255')
    if len(val) != 71:
        raise SystemExit('unexpected validation count')
    halves = val_halves()
    vfs, vys, vvs, vh = [], [], [], []
    for i, sample in enumerate(val.samples):
        image, label, valid = val[i]
        vfs.append(encode(model, image.unsqueeze(0).to(DEV)))
        vys.append(torch.as_tensor(label).reshape(512, 512).to(DEV).to(torch.uint8))
        vvs.append(torch.as_tensor(valid).reshape(512, 512).to(DEV).bool())
        vh.append(halves[sample.filename])
    vdata = (torch.cat(vfs), torch.stack(vys), torch.stack(vvs), torch.tensor(vh, device=DEV))

    units = ['A'] if args.quick else ['A', 'B', 'C', 'D']
    seeds = [17] if args.quick else [17, 42, 123]
    arms = ([('lr1e-4_b4', 1e-4, 4, [200, 400])] if args.quick else
            [('lr1e-4_b4', 1e-4, 4, [200, 400, 800, 1600, 3200, 6400, 12800, 25600]),
             ('lr1e-3_b4', 1e-3, 4, [200, 400, 800, 1600, 3200, 6400, 12800])])
    record = {'variant': args.variant, 'evaluation': '71 frozen validation tiles; test never opened',
              'views': 'all 8 distinct dihedral views cached per training tile', 'student_heads': [], 'converged': []}
    for unit in units:
        prior = TRAIN_PREVALENCE[unit]
        for seed in [17, 42, 123]:
            try:
                head, path, dev = load_student_head(args.variant, unit, seed)
                r = evaluate_head(head, *vdata, prior)
                r.update(arch=f'DINO-{args.variant}', unit=unit, seed=seed, checkpoint=path, student_dev_validation=dev)
                record['student_heads'].append(r)
                print('STUDENT', args.variant, unit, seed, round(r['iou@0.5'], 4), round(r['ap'], 4),
                      round(r['pred_pos_frac@0.5'], 4), round(r['prior_iou'], 4), flush=True)
            except Exception as e:  # missing or unreadable checkpoint: record and continue
                record['student_heads'].append({'unit': unit, 'seed': seed, 'error': repr(e)})
                print('STUDENT_FAIL', unit, seed, repr(e), flush=True)
        t0 = time.time()
        feats, labels, valids = encode_unit(model, unit)
        print('ENCODED', unit, feats.shape, round(time.time() - t0, 1), 's', flush=True)
        for arm, lr, batch, evals in arms:
            for seed in seeds:
                evs = train_head(feats, labels, valids, seed, lr, batch, evals, vdata, prior)
                for r in evs:
                    r.update(arch=f'DINO-{args.variant}', unit=unit, seed=seed, arm=arm)
                record['converged'].extend(evs)
                last = evs[-1]
                print('CONV', unit, arm, seed, [(r['step'], round(r['iou@0.5'], 3), round(r['ap'], 3),
                                                 round(r['train_loss_last200'], 4)) for r in evs], flush=True)
                out_path.write_text(json.dumps(record))
        del feats, labels, valids
        torch.cuda.empty_cache()
    out_path.write_text(json.dumps(record))
    print('done', out_path, flush=True)


if __name__ == '__main__':
    main()
