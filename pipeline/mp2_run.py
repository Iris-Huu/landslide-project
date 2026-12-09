"""Method pilots, round 2 (validation band only; the Longxi test band is never read). Rules: mp2_rules.md.
Kinds:
  fttent    full fine-tuning on 4 far blocks, then TENT (normalisation affine, 100 updates) on the unlabelled
            deployment imagery (the 90 validation tiles, images only)
  ftdectent the same with the encoder frozen during fine-tuning
  ftadabn   full fine-tuning on 4 far blocks, then AdaBN (BatchNorm statistics re-estimated) on the deployment imagery
  guidednear fine-tuning on the 4 near-zone blocks with the largest predicted landslide fraction (label-free)
  randnear  fine-tuning on 4 random eligible near-zone blocks (label-free; 3 draws)
  tentq     no labels: TENT on the deployment imagery, then the source-prior quantile threshold of the adapted
            model's scores on the deployment imagery
usage: python mp2_run.py --job <id>"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import lx_common as L
import mp_common as M
from formal_test_eval import logit_bins


def deploy_items():
    return [(r, np.zeros((M.SIDE, M.SIDE), np.uint8), np.ones((M.SIDE, M.SIDE), bool)) for r in L.split_rows('val')]


def tent(model, arch, seed, steps=100):
    ds = M.PseudoTiles(deploy_items(), seed, L.PROF[arch]['preprocessing'])
    for p in model.parameters():
        p.requires_grad = False
    params = M.norm_affine_params(model)
    for p in params:
        p.requires_grad = True
    model, _, div = M.train_loop(model, ds, steps, seed, arch, params=params, loss='entropy')
    for p in model.parameters():
        p.requires_grad = True
    return model, div


def adabn(model):
    rows = L.split_rows('val')
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats(); m.momentum = None; m.train()
    with torch.no_grad():
        for b0 in range(0, len(rows), 8):
            x = torch.stack([torch.from_numpy(M.preprocess_rgb_uint8(M.read_rgb(r['img_path']).copy(), M.IMAGENET).copy())
                             for r in rows[b0:b0 + 8]]).to(M.DEV)
            model(x)
    return model.eval()


def quantile_bin(model, prior):
    """Label-free threshold: source-prior quantile of the model's logits on the deployment imagery (validity mask only)."""
    lg = M.pool_logits(model, L.split_rows('val'))
    allv = np.concatenate([z[v] for z, v in lg])
    q = float(np.quantile(allv, 1 - prior))
    return int(logit_bins(np.array([1 / (1 + np.exp(-q))]))[0]), q


def guided_near(model, trows, near_blocks, prior):
    """Score the eligible near-zone blocks by predicted landslide fraction at the source-prior quantile threshold."""
    cand = {tuple(b) for b in near_blocks}
    rows = [r for r in trows if M.tile_blocks(r) & cand]
    lg = M.pool_logits(model, rows)
    allv = np.concatenate([z[v] for z, v in lg])
    q = float(np.quantile(allv, 1 - prior))
    num, den = {}, {}
    for r, (z, v) in zip(rows, lg):
        y0, x0 = int(r['grid_row']) * M.STEP, int(r['grid_col']) * M.STEP
        pred = (z >= q) & v
        for key in M.tile_blocks(r) & cand:
            ty0, ty1 = max(key[0] * M.BLOCK - y0, 0), min((key[0] + 1) * M.BLOCK - y0, M.SIDE)
            tx0, tx1 = max(key[1] * M.BLOCK - x0, 0), min((key[1] + 1) * M.BLOCK - x0, M.SIDE)
            num[key] = num.get(key, 0) + int(pred[ty0:ty1, tx0:tx1].sum())
            den[key] = den.get(key, 0) + int(v[ty0:ty1, tx0:tx1].sum())
    score = {k: num[k] / max(den[k], 1) for k in num}
    return [list(k) for k in sorted(score, key=lambda k: -score[k])[:4]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True)
    args = ap.parse_args()
    job = json.loads(Path('lx/mp2/jobs.json').read_text())[args.job]
    out = Path('lx/mp2/runs') / f'{args.job}.json'
    if out.exists():
        raise SystemExit('result exists; refusing')
    t0 = time.time()
    torch.manual_seed(job['seed']); np.random.seed(job['seed'])
    models = {m['id']: m for m in json.loads(Path('lx/PREREGISTRATION.json').read_text())['models']}
    arch = job['arch']
    prof = L.PROF[arch]
    m = models[job['base']]
    rec = dict(job, job=args.job)
    model = M.load_base(m)
    trows = M.train_rows()
    if job['kind'] == 'tentq':
        kb, qb = quantile_bin(model, m['source_prior'])
        rec['base_quantile'] = M.val_eval(model, kb)
        model = M.load_base(m)
        model, div = tent(model, arch, job['seed'])
        rec['diverged'] = div
        if not div:
            kt, qt = quantile_bin(model, m['source_prior'])
            rec['after'] = M.val_eval(model, kt)
    else:
        if job['kind'] == 'guidednear':
            job['blocks'] = guided_near(model, trows, job['candidates'], m['source_prior'])
            rec['blocks'] = job['blocks']
            model = M.load_base(m)
        blocks = [tuple(b) for b in job['blocks']]
        ds = M.BlockTiles2D(trows, blocks, job['seed'], prof['preprocessing'])
        if job['kind'] == 'ftdectent':
            for n, p in model.named_parameters():
                p.requires_grad = not n.startswith('encoder')
        model, steps, div = M.train_loop(model, ds, 100, job['seed'], arch)
        for p in model.parameters():
            p.requires_grad = True
        rec['diverged'] = div
        if not div:
            rec['after_ft'] = M.val_eval(model)
            if job['kind'] in ('fttent', 'ftdectent'):
                model, div2 = tent(model, arch, job['seed'])
                rec['diverged'] = div2
                if not div2:
                    rec['after'] = M.val_eval(model)
            elif job['kind'] == 'ftadabn':
                rec['after'] = M.val_eval(adabn(model))
            else:
                rec['after'] = rec['after_ft']
    rec['minutes'] = round((time.time() - t0) / 60, 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    a = rec.get('after', {})
    print(args.job, 'after iou %.3f ap %.3f pred/true %.2f (%.1f min)' % (a.get('iou@0.5', float('nan')), a.get('ap', float('nan')),
          a.get('pred_true@0.5', float('nan')), rec['minutes']), flush=True)


if __name__ == '__main__':
    main()
