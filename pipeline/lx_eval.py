"""Longxi replication: one-shot evaluation (test split only once, after lx/PREREGISTRATION.json is frozen).
Same protocol as formal_test_eval.py at Moxitaidi: 512-pixel tiles on a 256-pixel grid, equal-weight mean of valid tile
probabilities in a mosaic (union validity, label-conflict check, each covered valid pixel scored once), global 833-pixel
spatial blocks (also 600 and 1250 px for the sensitivity analysis), per-block histograms of the fused probability on the
logit scale (0.01-wide bins on [-16.5, 16.5]; logit 0 is a bin edge) for label 0 and label 1. Condition: orig only.
usage: python lx_eval.py --split test --prereg lx/PREREGISTRATION.json --prereg-sha256 <sha> --out lx/test
       python lx_eval.py --split val --prereg lx/PREREG_DRAFT.json --prereg-sha256 <sha> --out lx/valdry   (dry run)"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import dino_x3 as X
import formal_common as FC
import lx_common as L
from formal_test_eval import BLOCK, SENS_BLOCKS, SIDE, STEP, block_hist, logit_bins
from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8
from src.metrics.mosaic_v1 import ProbabilityMosaic
from src.models.dinov3_segmentation import build_local_dinov3

DEV = 'cuda:0'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=('test', 'val'))
    ap.add_argument('--prereg', required=True)
    ap.add_argument('--prereg-sha256', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if L.sha(args.prereg) != args.prereg_sha256:
        raise SystemExit('preregistration hash mismatch')
    prereg = json.loads(Path(args.prereg).read_text())
    for name, digest in {**prereg['script_sha256'], **prereg.get('dependency_sha256', {})}.items():
        if L.sha(name) != digest:
            raise SystemExit(f'script or dependency changed since preregistration: {name}')
    if args.split == 'test' and (prereg.get('status') != 'frozen'
                                 or prereg['diagnostics'].get('target_prevalence_val_mosaic') is None):
        raise SystemExit('the test needs the frozen preregistration (status frozen, validation prevalence recorded)')
    models = prereg['models']
    for m in models:  # all checks that need no test tile come before the lock
        if L.sha(m['checkpoint']) != m['checkpoint_sha256']:
            raise SystemExit('checkpoint changed: ' + m['id'])
    rows = L.split_rows(args.split)
    out = Path(args.out)
    log_path = out / 'ACCESS_LOG.json'
    lock = L.LX / 'TEST_OPENED.json'  # site-level lock: one Longxi test run; only an interrupted run may be resumed
    if args.split == 'test' and lock.exists():
        lk = json.loads(lock.read_text())
        resumable = (lk['out'] == args.out and log_path.exists()
                     and json.loads(log_path.read_text()).get('status') != 'completed')
        if not resumable:
            raise SystemExit('the Longxi test has already been opened (lx/TEST_OPENED.json); refusing')
    if log_path.exists():
        if json.loads(log_path.read_text()).get('status') == 'completed':
            raise SystemExit('this evaluation has already been completed once; refusing to rerun')
        k = 1  # an aborted attempt is kept, never overwritten
        while (out / f'ACCESS_LOG.attempt{k}.json').exists():
            k += 1
        log_path.rename(out / f'ACCESS_LOG.attempt{k}.json')
    previous = sorted(p.name for p in out.glob('ACCESS_LOG.attempt*.json')) if out.exists() else []
    (out / 'hist').mkdir(parents=True, exist_ok=True)
    if args.split == 'test':
        attempts = json.loads(lock.read_text())['attempts'] if lock.exists() else []
        attempts.append({'started_utc': datetime.now(timezone.utc).isoformat(), 'prereg_sha256': args.prereg_sha256})
        lock.write_text(json.dumps({'out': args.out, 'prereg_sha256': args.prereg_sha256, 'attempts': attempts}, indent=1))
    log = {'status': 'started', 'site': 'Longxi', 'split': args.split, 'started_utc': datetime.now(timezone.utc).isoformat(),
           'prereg_sha256': args.prereg_sha256, 'script_sha256': L.sha(__file__), 'previous_attempts': previous, 'tiles': []}
    log_path.write_text(json.dumps(log, indent=1))
    tiles = []
    for r in rows:
        hi, hm = L.sha(L.ROOT / r['img_path']), L.sha(L.ROOT / r['mask_path'])  # computed, not copied from the split file
        if (hi, hm) != (r['img_sha256'], r['mask_sha256']):
            raise SystemExit('tile hash differs from the frozen split: ' + r['filename'])
        image, label, valid = L.read_tile(r, L.ROOT, SIDE)
        tiles.append({'name': r['filename'], 'row': int(r['grid_row']), 'col': int(r['grid_col']), 'image': image,
                      'label': label, 'valid': np.asarray(valid, dtype=bool)})
        log['tiles'].append({'filename': r['filename'], 'img_sha256': hi, 'mask_sha256': hm})
    top = min(t['row'] for t in tiles) * STEP
    left = min(t['col'] for t in tiles) * STEP
    H = max(t['row'] for t in tiles) * STEP + SIDE - top
    Wd = max(t['col'] for t in tiles) * STEP + SIDE - left

    def fuse(probs):
        mosaic = ProbabilityMosaic(H, Wd)
        for t, p in zip(tiles, probs):
            mosaic.add(p, t['label'], t['valid'], t['row'] * STEP - top, t['col'] * STEP - left)
        return mosaic.result()

    def save(mid, probs):
        prob, truth, valid = fuse(probs)
        idx = logit_bins(prob)
        ids, hist = block_hist(idx, truth, valid, top, left, 0, BLOCK)
        extra = {}
        for bs in SENS_BLOCKS:
            extra[f'block_ids_{bs}'], extra[f'hist_{bs}'] = block_hist(idx, truth, valid, top, left, 0, bs)
        path = out / 'hist' / f'{mid}__orig.npz'
        np.savez_compressed(path, block_ids=ids, hist=hist, **extra)
        z0 = int(round((0 - FC.TLO) / FC.TW))
        tot = hist.sum(axis=0).astype(np.int64)
        tp = int(tot[1, z0:].sum()); fp = int(tot[0, z0:].sum()); fn = int(tot[1, :z0].sum())
        hashes[mid] = L.sha(path)
        return ids, tp / max(tp + fp + fn, 1)

    hashes = {}

    index = {}
    inputs = [torch.from_numpy(preprocess_rgb_uint8(t['image'].copy(), IMAGENET).copy()) for t in tiles]
    for m in [m for m in models if m['arch'] in ('deeplab', 'segformer')]:
        model = FC.load_dl_sf(m, DEV)
        probs = []
        with torch.no_grad():
            for x in inputs:  # batch 1, as the student's evaluation
                probs.append(torch.sigmoid(model(x.unsqueeze(0).to(DEV)))[0, 0].float().cpu().numpy().astype(np.float64))
        ids, iou05 = save(m['id'], probs)
        index[f"{m['id']}__orig"] = {'iou@0.5': iou05, 'n_blocks': len(ids)}
        print(m['id'], 'iou@0.5 %.4f' % iou05, flush=True)
        del model
        torch.cuda.empty_cache()
    dms = [m for m in models if m['arch'] == 'dino']
    if dms:
        enc = build_local_dinov3(X.ROOT / X.CFG['variants']['sat493m']['snapshot']).to(DEV).eval()
        feats = [X.encode(enc, torch.from_numpy(t['image'].astype(np.float32) / np.float32(255)).unsqueeze(0).to(DEV)).half()
                 for t in tiles]
        for m in dms:
            head = torch.nn.Conv2d(1024, 1, kernel_size=1).to(DEV)
            head.load_state_dict(torch.load(m['checkpoint'], map_location='cpu', weights_only=False)['head'])
            with torch.no_grad():
                probs = [torch.sigmoid(X.logits_of(head, f.float()))[0, 0].double().cpu().numpy() for f in feats]
            ids, iou05 = save(m['id'], probs)
            index[f"{m['id']}__orig"] = {'iou@0.5': iou05, 'n_blocks': len(ids)}
            print(m['id'], 'iou@0.5 %.4f' % iou05, flush=True)
        del enc, feats
        torch.cuda.empty_cache()
    (out / 'index.json').write_text(json.dumps(index, indent=1))
    log.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat(), n_passes=len(index),
               mosaic={'top': top, 'left': left, 'height': H, 'width': Wd}, hist_sha256=hashes)
    log_path.write_text(json.dumps(log, indent=1))
    print('LX_EVAL_DONE', len(index), 'passes', flush=True)


if __name__ == '__main__':
    main()
