"""Supervisor pilot (read-only use of the student's code and data; writes only to its own run directory).

Trains DeepLabV3+/ResNet-50 (ImageNet encoder, the student's frozen weights and preprocessing) on one
N237 unit and evaluates on the 71 frozen Moxitaidi UAV validation tiles. Never opens the 149 test tiles.
Reports IoU@0.5, precision, recall, predicted-positive fraction, AP, oracle-threshold IoU and a
two-fold spatially cross-validated threshold IoU (threshold chosen on one half of the validation tiles,
scored on the other half).

usage: python pilot.py --unit A --steps 3200 --sched poly --eval-at 400,800,1600,3200 --out runs/A_poly.json
       [--degrade-gsd 3.0]   # only for unit C: artificial detail reduction from nominal 0.5 m
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/root/autodl-tmp/landslide_project')
sys.path.insert(0, str(ROOT))

from src.data.e2_training_v1 import E2TrainingDataset  # noqa: E402
from src.data.uav_formal_v1 import FormalUAVDataset  # noqa: E402
from src.data.geometric_augmentation import apply_geometry, sample_geometry  # noqa: E402
from src.data.preprocessing import preprocess_rgb_uint8  # noqa: E402
from src.data.degradation import degrade_to_gsd  # noqa: E402
from src.metrics.checkpoint_evaluation import read_tile  # noqa: E402
from src.models.deeplabv3plus import build_deeplabv3plus  # noqa: E402
from src.training.segmentation_steps import masked_dice_bce  # noqa: E402

CONFIG = json.loads((ROOT / 'configs/protocols/current/e2_n237_deeplab_formal_v1.json').read_text())
PROFILE = json.loads((ROOT / CONFIG['pretrained_profile']).read_text())
REGISTRY = ROOT / CONFIG['data_registry']
SPLIT = ROOT / 'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
UAV_DIR = ROOT / 'data/raw/CAS/Moxitaidi_UAV_0.6m'


class PilotTrainSet(torch.utils.data.Dataset):
    """The student's N237 dataset, with an optional detail-reduction step before augmentation."""

    def __init__(self, unit, seed, degrade_gsd=None, manifest=None):
        if manifest:  # single-source manifest written by make_source_manifests.py
            self.rows = list(csv.DictReader(open(manifest, encoding='utf-8')))
        else:
            self.rows = E2TrainingDataset(REGISTRY, unit, PROFILE['preprocessing'], CONFIG['augmentation'], seed).rows
        self.seed, self.degrade_gsd, self.epoch = seed, degrade_gsd, 1

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        row = self.rows[index]
        image, label, valid = read_tile(row, ROOT, 512)
        if self.degrade_gsd:
            image, label, valid, _ = degrade_to_gsd(image, label, valid, 0.5, self.degrade_gsd)
        image, label, valid = apply_geometry(image, label, valid, *sample_geometry(self.seed, self.epoch, index))
        image = preprocess_rgb_uint8(image.copy(), PROFILE['preprocessing'])
        return (torch.from_numpy(image.copy()), torch.from_numpy(label.copy()).unsqueeze(0).float(),
                torch.from_numpy(valid.copy()).unsqueeze(0))


def val_halves():
    rows = [r for r in csv.DictReader(SPLIT.open(encoding='utf-8-sig')) if r['split_v1'] == 'val']
    cols = sorted(int(r['grid_col']) for r in rows)
    median = cols[len(cols) // 2]
    return {r['filename']: int(int(r['grid_col']) >= median) for r in rows}


TRAIN_PREVALENCE = {'A': 0.0875, 'B': 0.0687, 'C': 0.1330, 'D': 0.0670}  # pooled positive fraction of each N237 unit


@torch.no_grad()
def evaluate(model, loader, filenames, halves, device, prior=None):
    model.eval()
    bins = 1000
    hist = np.zeros((2, 2, bins), dtype=np.int64)  # half, label(0/1), probability bin
    probs_all, labels_all = [], []
    k = 0
    for image, label, valid in loader:
        image = image.to(device, non_blocking=True)
        prob = torch.sigmoid(model(image)).float().cpu().numpy()[:, 0]
        label = label.numpy()[:, 0] if label.ndim == 4 else label.numpy()
        valid = valid.numpy()[:, 0] if valid.ndim == 4 else valid.numpy()
        for i in range(prob.shape[0]):
            h = halves[filenames[k]]
            k += 1
            p = prob[i][valid[i].astype(bool)]
            y = label[i][valid[i].astype(bool)].astype(np.int64)
            b = np.minimum((p * bins).astype(np.int64), bins - 1)
            hist[h, 1] += np.bincount(b[y == 1], minlength=bins)
            hist[h, 0] += np.bincount(b[y == 0], minlength=bins)
            probs_all.append(p.astype(np.float16))
            labels_all.append(y.astype(np.uint8))
    model.train()

    def counts(hh, t_bin):
        tp = hh[1, t_bin:].sum(); fp = hh[0, t_bin:].sum(); fn = hh[1, :t_bin].sum()
        return tp, fp, fn

    def iou(tp, fp, fn):
        return float(tp / max(tp + fp + fn, 1))

    total = hist.sum(axis=0)
    tp, fp, fn = counts(total, 500)
    n_valid = int(total.sum())
    out = {'iou@0.5': iou(tp, fp, fn), 'precision@0.5': float(tp / max(tp + fp, 1)),
           'recall@0.5': float(tp / max(tp + fn, 1)), 'pred_pos_frac@0.5': float((tp + fp) / n_valid),
           'true_pos_frac': float(total[1].sum() / n_valid)}
    grid = list(range(5, 1000, 5))  # thresholds 0.005..0.995
    ious = [iou(*counts(total, t)) for t in grid]
    j = int(np.argmax(ious))
    out['oracle_threshold'] = grid[j] / bins
    out['oracle_iou'] = ious[j]
    cv = np.zeros(3)
    chosen = []
    for h in (0, 1):
        other = hist[1 - h]
        best = grid[int(np.argmax([iou(*counts(other, t)) for t in grid]))]
        chosen.append(best / bins)
        cv += np.array(counts(hist[h], best), dtype=float)
    out['cv_thresholds'] = chosen
    out['cv_iou'] = iou(*cv)
    p = np.concatenate(probs_all).astype(np.float32)
    y = np.concatenate(labels_all)
    order = np.argsort(-p, kind='stable')
    ys = y[order]
    tpc = np.cumsum(ys)
    precision = tpc / np.arange(1, ys.size + 1)
    out['ap'] = float(precision[ys == 1].sum() / max(ys.sum(), 1))
    # Label-free (target) calibrations: thresholds use no target labels.
    allc = total.sum(axis=0).astype(np.float64)
    if prior is not None:
        frac = np.cumsum(allc[::-1])[::-1] / n_valid  # predicted-positive fraction for threshold bin t
        t = int(np.argmin(np.abs(frac - prior)))
        out.update(prior=prior, prior_threshold=t / bins, prior_iou=iou(*counts(total, t)))
    centers = (np.arange(bins) + 0.5) / bins
    w0 = np.cumsum(allc); w1 = allc.sum() - w0; m0 = np.cumsum(allc * centers); mt = m0[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        mu0 = m0 / w0; mu1 = (mt - m0) / w1
        between = (w0 / allc.sum()) * (w1 / allc.sum()) * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = -1
    t_otsu = int(np.argmax(between[:-1])) + 1
    out.update(otsu_threshold=t_otsu / bins, otsu_iou=iou(*counts(total, t_otsu)))
    out['hist_half_label_bin'] = hist.tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unit', required=True, choices=list('ABCD'))
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--sched', choices=('const', 'poly'), required=True)
    ap.add_argument('--eval-at', default='')
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--degrade-gsd', type=float)
    ap.add_argument('--manifest', help='single-source manifest CSV (overrides the N237 unit rows)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--save', help='save the final model state to this path (formal runs)')
    args = ap.parse_args()
    if args.degrade_gsd and args.unit != 'C':
        raise SystemExit('degradation is defined for unit C (nominal 0.5 m) only')
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f'{out_path} exists; refusing to overwrite')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_at = sorted({int(x) for x in args.eval_at.split(',') if x} | {args.steps})

    device = 'cuda:0'
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    train = PilotTrainSet(args.unit, args.seed, args.degrade_gsd, args.manifest)
    if args.manifest:
        prior = sum(int(r['valid_positive_pixels']) for r in train.rows) / sum(int(r['provisional_valid_pixels']) for r in train.rows)
    else:
        prior = TRAIN_PREVALENCE[args.unit]
    val = FormalUAVDataset(SPLIT, UAV_DIR, 'val', PROFILE['preprocessing'])
    if len(val) != 71:
        raise SystemExit('unexpected validation count')
    filenames = [s.filename for s in val.samples]
    halves = val_halves()
    val_loader = torch.utils.data.DataLoader(val, batch_size=8, shuffle=False, num_workers=4)

    weights = ROOT / PROFILE['weights']['path']
    model, _ = build_deeplabv3plus('resnet50', weights)
    model.to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    base_lr = CONFIG['learning_rate']

    record = {'unit': args.unit, 'steps': args.steps, 'sched': args.sched, 'seed': args.seed,
              'degrade_gsd': args.degrade_gsd, 'manifest': args.manifest, 'source_prior': prior, 'batch': 8, 'lr': base_lr, 'augmentation': CONFIG['augmentation'],
              'preprocessing': PROFILE['preprocessing'], 'evaluation': '71 frozen validation tiles; test never opened',
              'loss_every_100': [], 'evals': []}
    rng = np.random.default_rng(args.seed)
    step, epoch, started = 0, 1, time.time()
    running = []
    while step < args.steps:
        train.set_epoch(epoch)
        order = rng.permutation(len(train))
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train, order.tolist()), batch_size=8,
                                             shuffle=False, num_workers=6, drop_last=True)
        for image, label, valid in loader:
            if args.sched == 'poly':
                for g in optimizer.param_groups:
                    g['lr'] = base_lr * (1 - step / args.steps) ** 0.9
            image = image.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            label = label.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_dice_bce(model(image), label, valid, CONFIG['bce_weight'], CONFIG['dice_weight'],
                                   CONFIG['dice_smooth'])
            loss.backward()
            optimizer.step()
            running.append(float(loss.detach()))
            step += 1
            if step % 100 == 0:
                record['loss_every_100'].append([step, float(np.mean(running))])
                running = []
            if step in eval_at:
                result = evaluate(model, val_loader, filenames, halves, device, prior)
                result.update(step=step, minutes=round((time.time() - started) / 60, 2))
                record['evals'].append(result)
                print(json.dumps(result), flush=True)
            if step >= args.steps:
                break
        epoch += 1
    record['minutes'] = round((time.time() - started) / 60, 2)
    if args.save:
        save_path = Path(args.save)
        if save_path.exists():
            raise SystemExit(f'{save_path} exists; refusing to overwrite')
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model': model.state_dict(),
                    'config': {'model': 'deeplabv3plus_resnet50', 'unit': args.unit, 'seed': args.seed, 'steps': args.steps,
                               'sched': args.sched, 'degrade_gsd': args.degrade_gsd, 'manifest': args.manifest,
                               'normalization': PROFILE['preprocessing'], 'source_prior': prior,
                               'trainer': Path(sys.argv[0]).name}}, save_path)
        record['checkpoint'] = str(save_path)
    out_path.write_text(json.dumps(record, indent=1))
    print('done', out_path, flush=True)


if __name__ == '__main__':
    main()
