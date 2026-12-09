"""Step 2b (preregistered addendum, lx/FTA_PREREG.json): the target-site model A fine-tuned on the same k blocks.
Identical to ft_run.py (step 2) except the job list and output directory (lx/fta). Step-2 description:
Step 2 (preregistered addendum, lx/FT_PREREG.json): few-label fine-tuning versus threshold-only, Longxi.
One job = one model trained on the labelled pixels of k merged validation blocks, then evaluated ONCE on the Longxi
test band (mosaic fusion and 833-px blocks exactly as lx_eval.py). Two job kinds:
  ft      : start from an off-target checkpoint (collapsed cell, seed), 100 updates
  scratch : ImageNet-initialised encoder, trained only on the k blocks (DeepLab 400 / SegFormer 200 updates)
Common recipe: Adam 1e-4, batch 8 (tiles drawn as per-epoch permutations, repeated to fill a batch), the student's flips
/ quarter turns, BCE + Dice; loss on valid pixels inside the drawn blocks only. Secondary threshold: chosen on the drawn
blocks exactly like the threshold-only baseline (fused validation mosaic, block columns merged, 0.005 probability grid
on the logit bins, pooled IoU, first maximum). A job marks the test band as opened (atomic file) before reading it and
never runs again after that, whatever happens; a diverged job is recorded without opening the test band.
usage: python ft_run.py --job <id> --prereg lx/FT_PREREG.json --prereg-sha256 <sha>
       python ft_run.py --job <id> --prereg lx/FT_PREREG_DRAFT.json --prereg-sha256 <sha> --dry-run   (validation band)"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import formal_common as FC
import lx_common as L
from formal_stats import kbin, lgt
from formal_test_eval import BLOCK, SIDE, STEP, block_hist, logit_bins
from lx_train import build
from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8
from src.metrics.mosaic_v1 import ProbabilityMosaic
from src.training.segmentation_steps import masked_dice_bce

DEV = 'cuda:0'
PGRID = np.arange(5, 1000, 5) / 1000.0
KGRID = np.array([kbin(lgt(p)) for p in PGRID])
Z0 = int(round(-FC.TLO / FC.TW))


def block_mask(row, cols):
    """pixels of a validation tile that fall in the drawn merged block columns (global 833-px columns)."""
    x = int(row['grid_col']) * STEP + np.arange(SIDE)
    return np.broadcast_to(np.isin(x // BLOCK, cols)[None, :], (SIDE, SIDE))


class BlockTiles(torch.utils.data.Dataset):
    def __init__(self, rows, cols, seed, preprocessing):
        self.items = []
        for r in rows:
            m = block_mask(r, cols)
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


def fused_block_hist(model, rows, check_hash):
    """lx_eval.py protocol on the given rows: batch 1, IMAGENET, ProbabilityMosaic, global 833-px blocks."""
    tiles = []
    for r in rows:
        if check_hash:
            if (L.sha(L.ROOT / r['img_path']), L.sha(L.ROOT / r['mask_path'])) != (r['img_sha256'], r['mask_sha256']):
                raise SystemExit('tile hash differs from the frozen split: ' + r['filename'])
        image, label, valid = L.read_tile(r, L.ROOT, SIDE)
        tiles.append({'row': int(r['grid_row']), 'col': int(r['grid_col']), 'image': image, 'label': label,
                      'valid': np.asarray(valid, bool)})
    top = min(t['row'] for t in tiles) * STEP; left = min(t['col'] for t in tiles) * STEP
    H = max(t['row'] for t in tiles) * STEP + SIDE - top; W = max(t['col'] for t in tiles) * STEP + SIDE - left
    mosaic = ProbabilityMosaic(H, W)
    with torch.no_grad():
        for t in tiles:
            x = torch.from_numpy(preprocess_rgb_uint8(t['image'].copy(), IMAGENET).copy()).unsqueeze(0).to(DEV)
            p = torch.sigmoid(model(x))[0, 0].float().cpu().numpy().astype(np.float64)
            mosaic.add(p, t['label'], t['valid'], t['row'] * STEP - top, t['col'] * STEP - left)
    prob, truth, valid = mosaic.result()
    return block_hist(logit_bins(prob), truth, valid, top, left, 0, BLOCK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True)
    ap.add_argument('--prereg', required=True)
    ap.add_argument('--prereg-sha256', required=True)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if L.sha(args.prereg) != args.prereg_sha256:
        raise SystemExit('addendum hash mismatch')
    pre = json.loads(Path(args.prereg).read_text())
    if not args.dry_run and pre.get('status') != 'frozen':
        raise SystemExit('addendum not frozen')
    for name, digest in {**pre['script_sha256'], **pre['dependency_sha256']}.items():
        if L.sha(name) != digest:
            raise SystemExit('changed since the addendum: ' + name)
    job = json.loads(Path('lx/fta/jobs.json').read_text())[args.job]
    base_dir = Path('lx/fta/dry') if args.dry_run else Path('lx/fta')
    out = base_dir / 'runs' / f'{args.job}.json'
    mark = base_dir / 'opened' / f'{args.job}.json'
    if out.exists() or mark.exists():
        raise SystemExit('job already ran (result or opened marker exists); refusing')
    started_utc = datetime.now(timezone.utc).isoformat()
    cfg, prof = L.CFG[job['arch']], L.PROF[job['arch']]
    torch.manual_seed(job['seed']); np.random.seed(job['seed'])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    vrows = L.split_rows('val')
    train = BlockTiles(vrows, job['cols'], job['seed'], prof['preprocessing'])
    n = len(train)
    assert n > 0, 'no validation tile in the drawn blocks'
    if job['kind'] == 'ft':
        m = {x['id']: x for x in pre['base_models']}[job['base']]
        if L.sha(m['checkpoint']) != m['checkpoint_sha256']:
            raise SystemExit('base checkpoint changed')
        model = FC.load_dl_sf(m, DEV)
    else:
        model = build(job['arch']).to(DEV)
    model = model.to(memory_format=torch.channels_last).train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    rng = np.random.default_rng(job['seed'])
    step, epoch, started, diverged = 0, 1, time.time(), False
    while step < job['updates'] and not diverged:
        train.set_epoch(epoch)
        order = rng.permutation(n).tolist()
        while len(order) < 8:
            order += rng.permutation(n).tolist()
        for b0 in range(0, len(order) - 7, 8):
            batch = [train[i] for i in order[b0:b0 + 8]]
            image = torch.stack([b[0] for b in batch]).to(DEV).to(memory_format=torch.channels_last)
            label = torch.stack([b[1] for b in batch]).to(DEV)
            valid = torch.stack([b[2] for b in batch]).to(DEV)
            opt.zero_grad(set_to_none=True)
            loss = masked_dice_bce(model(image), label, valid, cfg['bce_weight'], cfg['dice_weight'], cfg['dice_smooth'])
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            opt.step()
            step += 1
            if step >= job['updates']:
                break
        epoch += 1
    rec = {**job, 'job': args.job, 'prereg_sha256': args.prereg_sha256, 'started_utc': started_utc, 'n_train_tiles': n,
           'updates_done': step, 'diverged': diverged}
    # evaluation in the numerical setting of lx_eval.py
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = model.to(memory_format=torch.contiguous_format).eval()
    if not diverged:
        # secondary threshold: fused validation mosaic of the drawn columns, as the threshold-only baseline
        vids, vh = fused_block_hist(model, [r for r, _ in train.items], False)
        vh = np.stack([vh[vids[:, 2] == c].sum(0) for c in job['cols'] if (vids[:, 2] == c).any()]).astype(np.int64)
        c1 = np.cumsum(vh[:, 1, ::-1], axis=1)[:, ::-1]; c0 = np.cumsum(vh[:, 0, ::-1], axis=1)[:, ::-1]
        tp = c1[:, KGRID].sum(0).astype(float); fp = c0[:, KGRID].sum(0).astype(float); fn = vh[:, 1].sum() - tp
        j = int(np.argmax(tp / np.maximum(tp + fp + fn, 1)))
        kt, thr = int(KGRID[j]), float(PGRID[j])
        if not np.isfinite(vh.sum()):
            diverged = True
    if diverged:
        rec.update(test_opened=False, minutes=round((time.time() - started) / 60, 2))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1))
        print(args.job, 'DIVERGED; test band not opened', flush=True)
        return
    # one-shot test-band (or, in a dry run, validation-band) evaluation
    mark.parent.mkdir(parents=True, exist_ok=True)
    with open(mark, 'x') as f:  # atomic: a second run of this job (or a parallel duplicate) stops here
        json.dump({'started_utc': started_utc, 'opened_utc': datetime.now(timezone.utc).isoformat(),
                   'prereg_sha256': args.prereg_sha256, 'split': 'val' if args.dry_run else 'test'}, f)
    ids, hist = fused_block_hist(model, L.split_rows('val' if args.dry_run else 'test'), True)
    (base_dir / 'hist').mkdir(parents=True, exist_ok=True)
    hpath = base_dir / 'hist' / f'{args.job}.npz'
    np.savez_compressed(hpath, block_ids=ids, hist=hist)
    tot = hist.sum(0).astype(np.int64)

    def iou_at(k):
        tp_ = tot[1, k:].sum(); fp_ = tot[0, k:].sum(); fn_ = tot[1, :k].sum()
        return float(tp_ / max(tp_ + fp_ + fn_, 1)), float((tp_ + fp_) / tot.sum())
    i05, pp05 = iou_at(Z0)
    ik, ppk = iou_at(kt)
    rec.update(test_opened=True, threshold_k_blocks=thr, threshold_bin=kt, **{'test_iou@0.5': i05, 'test_pred_pos@0.5': pp05,
               'test_iou@k_threshold': ik, 'test_pred_pos@k_threshold': ppk}, test_true_pos=float(tot[1].sum() / tot.sum()),
               minutes=round((time.time() - started) / 60, 2), finished_utc=datetime.now(timezone.utc).isoformat(),
               hist_sha256=L.sha(hpath), split='val' if args.dry_run else 'test')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(args.job, 'iou@0.5 %.3f @k-thr %.3f (thr %.3f, %d tiles, %.1f min)' % (i05, ik, thr, n, rec['minutes']), flush=True)


if __name__ == '__main__':
    main()
