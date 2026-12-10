"""Method pilots, one job (validation band only; the Longxi test band is never read).
Few-label kinds (labels from 4 drawn 833-px blocks of the Longxi training region):
  ft      off-target checkpoint, all weights, 100 updates (the step-2 recipe)
  ftdec   off-target checkpoint, encoder frozen (decoder + head trained), 100 updates
  Aft     target-site model A, all weights, 100 updates (reference)
  scratch ImageNet encoder trained on the blocks only (DeepLab 400 / SegFormer 200 updates)
  Every job with a checkpoint also records the threshold-only reference (threshold chosen on the drawn blocks).
Label-free kinds (unlabelled target pool, 484 training-region tiles; labels never read):
  tent    entropy minimisation of the normalisation affine parameters, 100 updates
  locst   self-training on pseudo-labels at the Logit-Otsu boundary of the pool logits (+-0.5 logit ignored), 200 updates
  past    prevalence-anchored self-training: positives = top 0.5*pi of pool pixels, negatives = below the top 2*pi,
          pi = source prior of the off-target training set, the rest ignored; 200 updates
usage: python mp_run.py --job <id>"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import lx_common as L
import mp_common as M


def otsu(values, lo=-16.5, hi=16.5, width=0.01):
    h, edges = np.histogram(values, bins=int(round((hi - lo) / width)), range=(lo, hi))
    h = h.astype(np.float64); c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(c[int(np.argmax(between))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True)
    args = ap.parse_args()
    job = json.loads(Path('lx/mp/jobs.json').read_text())[args.job]
    out = Path('lx/mp/runs') / f'{args.job}.json'
    if out.exists():
        raise SystemExit('result exists; refusing')
    t0 = time.time()
    torch.manual_seed(job['seed']); np.random.seed(job['seed'])
    models = {m['id']: m for m in json.loads(Path('lx/PREREGISTRATION.json').read_text())['models']}
    arch = job['arch']
    prof = L.PROF[arch]
    rec = dict(job, job=args.job)
    if job['kind'] in ('ft', 'ftdec', 'Aft', 'scratch'):
        trows = M.train_rows()
        blocks = [tuple(b) for b in job['blocks']]
        ds = M.BlockTiles2D(trows, blocks, job['seed'], prof['preprocessing'])
        rec['n_tiles'] = len(ds)
        if job['kind'] == 'scratch':
            model = M.fresh(arch)
        else:
            model = M.load_base(models[job['base']])
            kt0, thr0 = M.pick_bin(M.blocks_hist(model, trows, blocks))
            rec['base'] = M.val_eval(model, kt0)
            rec['base_thr'] = thr0
            model = M.load_base(models[job['base']])
        if job['kind'] == 'ftdec':
            for n, p in model.named_parameters():
                p.requires_grad = not n.startswith('encoder')
        rec['n_trainable'] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        model, steps, div = M.train_loop(model, ds, job['steps'], job['seed'], arch)
        rec['steps_done'], rec['diverged'] = steps, div
        if not div:
            kt, thr = M.pick_bin(M.blocks_hist(model, trows, blocks))
            rec['after'] = M.val_eval(model, kt)
            rec['after_thr'] = thr
    else:
        m = models[job['base']]
        model = M.load_base(m)
        rec['base'] = M.val_eval(model)
        model = M.load_base(m)
        prow = L.rows_of(L.POOL)
        if job['kind'] == 'tent':
            items = [(r, np.zeros((M.SIDE, M.SIDE), np.uint8), np.ones((M.SIDE, M.SIDE), bool)) for r in prow]
            ds = M.PseudoTiles(items, job['seed'], prof['preprocessing'])
            for p in model.parameters():
                p.requires_grad = False
            params = M.norm_affine_params(model)
            for p in params:
                p.requires_grad = True
            rec['n_trainable'] = int(sum(p.numel() for p in params))
            model, steps, div = M.train_loop(model, ds, job['steps'], job['seed'], arch, params=params, loss='entropy')
        else:
            lg = M.pool_logits(model, prow)
            allv = np.concatenate([z[v] for z, v in lg])
            if job['kind'] == 'past':
                pi = float(m['source_prior'])
                hi, lo = float(np.quantile(allv, 1 - 0.5 * pi)), float(np.quantile(allv, 1 - 2 * pi))
            else:
                t = otsu(allv)
                hi, lo = t + 0.5, t - 0.5
            rec['pseudo_hi'], rec['pseudo_lo'] = hi, lo
            items, npos, nneg, nall = [], 0, 0, 0
            for r, (z, v) in zip(prow, lg):
                pos = (z >= hi) & v
                neg = (z < lo) & v
                items.append((r, pos.astype(np.uint8), pos | neg))
                npos += int(pos.sum()); nneg += int(neg.sum()); nall += int(v.sum())
            rec['pseudo_pos_frac'], rec['pseudo_neg_frac'] = npos / max(nall, 1), nneg / max(nall, 1)
            del lg, allv
            ds = M.PseudoTiles(items, job['seed'], prof['preprocessing'])
            rec['n_trainable'] = int(sum(p.numel() for p in model.parameters()))
            model, steps, div = M.train_loop(model, ds, job['steps'], job['seed'], arch)
        rec['steps_done'], rec['diverged'] = steps, div
        if not div:
            rec['after'] = M.val_eval(model)
    rec['minutes'] = round((time.time() - t0) / 60, 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    a, b = rec.get('after', {}), rec.get('base', {})
    print(args.job, 'base iou %.3f ap %.3f -> after iou %.3f ap %.3f pred/true %.2f (%.1f min)' % (
        b.get('iou@0.5', float('nan')), b.get('ap', float('nan')), a.get('iou@0.5', float('nan')),
        a.get('ap', float('nan')), a.get('pred_true@0.5', float('nan')), rec['minutes']), flush=True)


if __name__ == '__main__':
    main()
