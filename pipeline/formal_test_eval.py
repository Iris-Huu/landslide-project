"""One-shot formal evaluation (run on the test split only once, after formal/PREREGISTRATION.json is frozen).
Follows the student's frozen target protocol: 512-pixel tiles on a 256-pixel grid (component 2), equal-weight mean of
valid tile probabilities in a mosaic (union validity, label-conflict check, each covered valid pixel scored once),
global 833-pixel spatial blocks (also 600 and 1250 px for the sensitivity analysis). For every model and condition it stores per-block histograms of the fused
probability on the logit scale (0.01-wide bins on [-16.5, 16.5]; logit 0 is a bin edge) for label 0 and label 1, so
every preregistered threshold rule, AP and the oracle diagnostic can be computed from one pass.
Conditions: orig (all models); adabn (E2_DL, E2_SF; BatchNorm buffers frozen before the test); deg3m (E2_DL, E2_SF,
DINO; tiles degraded 0.6 m -> 3 m equivalent with the student's degrade_to_gsd, labels and validity unchanged).
Cross-check: for the student's 12 DeepLab models, counts at 0.5 must equal his all_spatial_block_counts.npz.
usage: python formal_test_eval.py --split test --prereg formal/PREREGISTRATION.json --prereg-sha256 <sha> --out formal/test
       python formal_test_eval.py --split val ... --out formal/valdry   (dry run on the 71 validation tiles)"""
import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import pilot
import dino_x3 as X
import formal_common as FC
from src.data.degradation import degrade_to_gsd
from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8
from src.metrics.checkpoint_evaluation import read_tile
from src.metrics.mosaic_v1 import ProbabilityMosaic
from src.models.dinov3_segmentation import build_local_dinov3

SIDE, STEP, BLOCK = 512, 256, 833
SENS_BLOCKS = (600, 1250)  # block sides for the sensitivity analysis (plan v3); stored as hist_600 / hist_1250
DEV = 'cuda:0'
STUDENT_TEST = pilot.ROOT / 'experiments/deeplab_n237_target_test_xYpsv4Wh'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def logit_bins(prob):
    z = np.log(np.clip(prob, 1e-7, 1 - 1e-7) / np.clip(1 - prob, 1e-7, 1))
    # bin k covers [TLO + k*TW, TLO + (k+1)*TW); computed as floor(z/TW) + offset so that logit 0 (p = 0.5) is an exact edge
    return np.clip(np.floor(z / FC.TW).astype(np.int64) + int(round(-FC.TLO / FC.TW)), 0, FC.TNB - 1)


def block_hist(idx, truth, valid, top, left, group_index, block=BLOCK):
    h, w = truth.shape
    ids, hists = [], []
    for by in range(top // block, (top + h - 1) // block + 1):
        for bx in range(left // block, (left + w - 1) // block + 1):
            region = np.s_[max(0, by * block - top):min(h, (by + 1) * block - top),
                           max(0, bx * block - left):min(w, (bx + 1) * block - left)]
            m = valid[region]
            if not m.any():
                continue
            ii, yy = idx[region][m], truth[region][m].astype(bool)
            hists.append(np.stack([np.bincount(ii[~yy], minlength=FC.TNB), np.bincount(ii[yy], minlength=FC.TNB)]))
            ids.append([group_index, by, bx])
    return np.asarray(ids, dtype=np.int64), np.asarray(hists, dtype=np.uint32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=('test', 'val'))
    ap.add_argument('--prereg', required=True)
    ap.add_argument('--prereg-sha256', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if sha(args.prereg) != args.prereg_sha256:
        raise SystemExit('preregistration hash mismatch')
    prereg = json.loads(Path(args.prereg).read_text())
    for name, digest in {**prereg['script_sha256'], **prereg.get('dependency_sha256', {})}.items():
        if sha(name) != digest:
            raise SystemExit(f'script or dependency changed since preregistration: {name}')
    out = Path(args.out)
    log_path = out / 'ACCESS_LOG.json'
    if log_path.exists():
        if json.loads(log_path.read_text()).get('status') == 'completed':
            raise SystemExit('this evaluation has already been completed once; refusing to rerun')
        k = 1  # an aborted attempt is kept, never overwritten
        while (out / f'ACCESS_LOG.attempt{k}.json').exists():
            k += 1
        log_path.rename(out / f'ACCESS_LOG.attempt{k}.json')
    previous = sorted(p.name for p in out.glob('ACCESS_LOG.attempt*.json')) if out.exists() else []
    (out / 'hist').mkdir(parents=True, exist_ok=True)
    models = prereg['models']
    for m in models:
        if sha(m['checkpoint']) != m['checkpoint_sha256']:
            raise SystemExit('checkpoint changed: ' + m['id'])
        if m.get('adabn_buffers') and sha(m['adabn_buffers']) != m['adabn_buffers_sha256']:
            raise SystemExit('AdaBN buffers changed: ' + m['id'])
    rows = [r for r in csv.DictReader(pilot.SPLIT.open(encoding='utf-8-sig')) if r['split_v1'] == args.split]
    expected = {'test': 149, 'val': 71}[args.split]
    if len(rows) != expected or any(r['component'] != '2' for r in rows):
        raise SystemExit('unexpected split rows')
    log = {'status': 'started', 'split': args.split, 'started_utc': datetime.now(timezone.utc).isoformat(),
           'prereg_sha256': args.prereg_sha256, 'script_sha256': sha(__file__), 'previous_attempts': previous, 'tiles': []}
    log_path.write_text(json.dumps(log, indent=1))
    prior_hashes = {}
    if args.split == 'test' and (STUDENT_TEST / 'target_manifest_verified.csv').exists():
        prior_hashes = {r['filename']: (r['img_sha256'], r['mask_sha256']) for r in
                        csv.DictReader((STUDENT_TEST / 'target_manifest_verified.csv').open(encoding='utf-8'))}
    tiles = []
    for r in rows:
        img = pilot.UAV_DIR / 'img' / r['filename']
        msk = pilot.UAV_DIR / 'mask' / r['filename']
        row = {'img_path': str(img), 'mask_path': str(msk), 'img_sha256': sha(img), 'mask_sha256': sha(msk)}
        if r['filename'] in prior_hashes and prior_hashes[r['filename']] != (row['img_sha256'], row['mask_sha256']):
            raise SystemExit('tile hash differs from the student test manifest: ' + r['filename'])
        image, label, valid = read_tile(row, pilot.ROOT, SIDE)
        dimg, _, _, _ = degrade_to_gsd(image, label, valid, 0.6, 3.0)
        tiles.append({'name': r['filename'], 'row': int(r['grid_row']), 'col': int(r['grid_col']), 'image': image,
                      'deg3m': dimg, 'label': label, 'valid': np.asarray(valid, dtype=bool)})
        log['tiles'].append({'filename': r['filename'], 'img_sha256': row['img_sha256'], 'mask_sha256': row['mask_sha256']})
    top = min(t['row'] for t in tiles) * STEP
    left = min(t['col'] for t in tiles) * STEP
    H = max(t['row'] for t in tiles) * STEP + SIDE - top
    Wd = max(t['col'] for t in tiles) * STEP + SIDE - left

    def fuse(probs):
        mosaic = ProbabilityMosaic(H, Wd)
        for t, p in zip(tiles, probs):
            mosaic.add(p, t['label'], t['valid'], t['row'] * STEP - top, t['col'] * STEP - left)
        return mosaic.result()

    def save(mid, cond, probs):
        prob, truth, valid = fuse(probs)
        idx = logit_bins(prob)
        ids, hist = block_hist(idx, truth, valid, top, left, 0)
        extra = {}
        for bs in SENS_BLOCKS:  # block-size sensitivity (same pixels, other partitions)
            extra[f'block_ids_{bs}'], extra[f'hist_{bs}'] = block_hist(idx, truth, valid, top, left, 0, bs)
        np.savez_compressed(out / 'hist' / f'{mid}__{cond}.npz', block_ids=ids, hist=hist, **extra)
        z0 = int(round((0 - FC.TLO) / FC.TW))
        tot = hist.sum(axis=0).astype(np.int64)
        tp = int(tot[1, z0:].sum()); fp = int(tot[0, z0:].sum()); fn = int(tot[1, :z0].sum())
        return ids, hist, tp / max(tp + fp + fn, 1)

    index = {}
    # DeepLab / SegFormer
    batches = lambda arr: [arr[i:i + 1] for i in range(len(arr))]  # noqa: E731  (batch 1, as the student's evaluation)
    inputs = {cond: [torch.from_numpy(preprocess_rgb_uint8(t[cond if cond != 'orig' else 'image'].copy(), IMAGENET).copy())
                     for t in tiles] for cond in ('orig', 'deg3m')}
    for m in [m for m in models if m['arch'] in ('deeplab', 'segformer')]:
        model = FC.load_dl_sf(m, DEV)
        conds = ['orig']
        if m['family'] in ('E2_DL', 'E2_SF'):
            conds += ['deg3m', 'adabn']
        for cond in conds:
            if cond == 'adabn':
                model.load_state_dict(torch.load(m['adabn_buffers'], map_location='cpu'), strict=False)
                model.eval()
            src = inputs['deg3m' if cond == 'deg3m' else 'orig']
            probs = []
            with torch.no_grad():
                for b in batches(src):
                    probs.extend(torch.sigmoid(model(torch.stack(b).to(DEV)))[:, 0].float().cpu().numpy().astype(np.float64))
            ids, hist, iou05 = save(m['id'], cond, probs)
            index[f"{m['id']}__{cond}"] = {'iou@0.5': iou05, 'n_blocks': len(ids)}
            print(m['id'], cond, 'iou@0.5 %.4f' % iou05, flush=True)
        del model
        torch.cuda.empty_cache()
    # DINO
    for variant in sorted({m['variant'] for m in models if m['arch'] == 'dino'}):
        enc = build_local_dinov3(X.ROOT / X.CFG['variants'][variant]['snapshot']).to(DEV).eval()
        feats = {}
        for cond in ('orig', 'deg3m'):
            key = 'image' if cond == 'orig' else 'deg3m'
            feats[cond] = [X.encode(enc, torch.from_numpy(t[key].astype(np.float32) / np.float32(255)).unsqueeze(0).to(DEV)).half()
                           for t in tiles]
        for m in [m for m in models if m['arch'] == 'dino' and m['variant'] == variant]:
            head = torch.nn.Conv2d(1024, 1, kernel_size=1).to(DEV)
            head.load_state_dict(torch.load(m['checkpoint'], map_location='cpu', weights_only=False)['head'])
            for cond in ('orig', 'deg3m'):
                with torch.no_grad():
                    probs = [torch.sigmoid(X.logits_of(head, f.float()))[0, 0].double().cpu().numpy() for f in feats[cond]]
                ids, hist, iou05 = save(m['id'], cond, probs)
                index[f"{m['id']}__{cond}"] = {'iou@0.5': iou05, 'n_blocks': len(ids)}
                print(m['id'], cond, 'iou@0.5 %.4f' % iou05, flush=True)
        del enc, feats
        torch.cuda.empty_cache()
    (out / 'index.json').write_text(json.dumps(index, indent=1))
    # cross-check against the student's own block counts at 0.5 (his 12 DeepLab models); a failure here is recorded,
    # it never prevents the access record from being completed
    check = {}
    try:
        npz = STUDENT_TEST / 'all_spatial_block_counts.npz'
        if args.split == 'test' and npz.exists():
            ref = np.load(npz, allow_pickle=False)
            z0 = int(round((0 - FC.TLO) / FC.TW))
            for k, rid in enumerate(ref['run_ids']):
                u, s = str(rid).split('_')
                f = out / 'hist' / f'E2_DLst_{u}_s{s}__orig.npz'
                if not f.exists():
                    continue
                d = np.load(f)
                hist = d['hist'].astype(np.int64)
                mine = np.stack([hist[:, 1, z0:].sum(1), hist[:, 0, z0:].sum(1), hist[:, 1, :z0].sum(1), hist[:, 0, :z0].sum(1)], 1)
                same_ids = np.array_equal(d['block_ids'], ref['block_ids'])
                check[str(rid)] = {'block_ids_equal': bool(same_ids), 'counts_equal': bool(same_ids and np.array_equal(mine, ref['counts'][k])),
                                   'max_abs_count_diff': int(np.abs(mine - ref['counts'][k]).max()) if same_ids else None}
    except Exception as e:  # noqa: BLE001
        check = {'error': repr(e)}
    log.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat(), n_passes=len(index),
               student_crosscheck=check, mosaic={'top': top, 'left': left, 'height': H, 'width': Wd})
    log_path.write_text(json.dumps(log, indent=1))
    print('EVAL_DONE', len(index), 'passes; cross-check:', json.dumps(check), flush=True)


if __name__ == '__main__':
    main()
