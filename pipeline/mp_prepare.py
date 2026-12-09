"""Method pilots, preparation (validation-only; the Longxi test band is never read).
1. Block statistics of the Longxi training region on the 833-px grid: unique valid coverage, landslide fraction,
   distance to the validation band.
2. Block draws (k = 4): rand_any (any eligible block), rand_pos_near / rand_pos_far (blocks with landslides, near or
   far from the validation band; 'with landslides' uses the labels, i.e. an oracle choice), and 'guided' per
   off-target model (label-free: the 4 eligible blocks with the largest predicted landslide fraction at the
   model's source-prior quantile threshold on that block).
3. Job list lx/mp/jobs.json.
usage: python mp_prepare.py"""
import json
from pathlib import Path

import numpy as np
import torch

import lx_common as L
import mp_common as M
from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8

B, S, ST = M.BLOCK, M.SIDE, M.STEP
OUT = Path('lx/mp')
OUT.mkdir(parents=True, exist_ok=True)
if (OUT / 'jobs.json').exists():
    raise SystemExit('lx/mp/jobs.json exists; refusing to rebuild')
trows = M.train_rows()

# ---- 1. block statistics (unique coverage) and a tile cache for guided selection
cov, pos = {}, {}
cache = []
for r in trows:
    image, label, valid = L.read_tile(r, L.ROOT, S)
    valid = np.asarray(valid, bool)
    lab = np.asarray(label) > 0
    cache.append((r, image, valid))
    y0, x0 = int(r['grid_row']) * ST, int(r['grid_col']) * ST
    for by, bx in M.tile_blocks(r):
        ty0, ty1 = max(by * B - y0, 0), min((by + 1) * B - y0, S)
        tx0, tx1 = max(bx * B - x0, 0), min((bx + 1) * B - x0, S)
        if ty1 <= ty0 or tx1 <= tx0:
            continue
        key = (by, bx)
        if key not in cov:
            cov[key] = np.zeros((B, B), bool); pos[key] = np.zeros((B, B), bool)
        sy, sx = y0 + ty0 - by * B, x0 + tx0 - bx * B
        cov[key][sy:sy + ty1 - ty0, sx:sx + tx1 - tx0] |= valid[ty0:ty1, tx0:tx1]
        pos[key][sy:sy + ty1 - ty0, sx:sx + tx1 - tx0] |= (lab & valid)[ty0:ty1, tx0:tx1]
blocks = {}
for key in cov:
    v = int(cov[key].sum()); p = int(pos[key].sum())
    blocks[key] = {'block': list(key), 'valid_px': v, 'valid_frac': v / (B * B), 'pos_frac': p / max(v, 1),
                   'dist_px': int(M.VAL_TOP - (key[0] + 1) * B)}
elig = [k for k, b in blocks.items() if b['valid_frac'] >= 0.5]
near = [k for k in elig if k[0] >= 23 and blocks[k]['pos_frac'] >= 0.01]
far = [k for k in elig if k[0] <= 15 and blocks[k]['pos_frac'] >= 0.01]
print('blocks', len(blocks), 'eligible', len(elig), 'near-with-landslides', len(near), 'far-with-landslides', len(far))

# ---- 2. draws
rng = np.random.default_rng(20261208)
draws = {}
for d in range(3):
    draws[f'rand_any_d{d}'] = [list(elig[i]) for i in rng.choice(len(elig), 4, replace=False)]
    draws[f'rand_pos_near_d{d}'] = [list(near[i]) for i in rng.choice(len(near), 4, replace=False)]
    draws[f'rand_pos_far_d{d}'] = [list(far[i]) for i in rng.choice(len(far), 4, replace=False)]

pre = json.loads(Path('lx/PREREGISTRATION.json').read_text())
models = {m['id']: m for m in pre['models']}
CELLS = (('DL', 'deeplab', 'B'), ('DL', 'deeplab', 'C'), ('DL', 'deeplab', 'D'), ('SF', 'segformer', 'B'),
         ('SF', 'segformer', 'D'))
SEEDS = (17, 42, 123)
guided = {}
eset = set(elig)
for tag, arch, u in CELLS:
    for s in SEEDS:
        mid = f'LX_{tag}_{u}_s{s}'
        model = M.load_base(models[mid]).eval()
        zs = []
        with torch.no_grad():
            for b0 in range(0, len(cache), 16):
                x = torch.stack([torch.from_numpy(preprocess_rgb_uint8(c[1].copy(), IMAGENET).copy())
                                 for c in cache[b0:b0 + 16]]).to(M.DEV)
                zs.extend(model(x)[:, 0].float().cpu().numpy())
        allv = np.concatenate([z[c[2]][::8] for z, c in zip(zs, cache)])  # every 8th valid pixel is enough
        prior = models[mid]['source_prior']
        q = float(np.quantile(allv, 1 - prior))  # source-prior quantile threshold on the training-region imagery
        num, den = {}, {}
        for z, (r, _, valid) in zip(zs, cache):
            y0, x0 = int(r['grid_row']) * ST, int(r['grid_col']) * ST
            pred = (z >= q) & valid
            for key in M.tile_blocks(r):
                if key not in eset:
                    continue
                ty0, ty1 = max(key[0] * B - y0, 0), min((key[0] + 1) * B - y0, S)
                tx0, tx1 = max(key[1] * B - x0, 0), min((key[1] + 1) * B - x0, S)
                num[key] = num.get(key, 0) + int(pred[ty0:ty1, tx0:tx1].sum())
                den[key] = den.get(key, 0) + int(valid[ty0:ty1, tx0:tx1].sum())
        score = {k: num[k] / max(den[k], 1) for k in num}
        top = sorted(score, key=lambda k: -score[k])[:4]
        guided[mid] = {'blocks': [list(k) for k in top], 'threshold_logit': q,
                       'true_pos_frac_of_chosen': [blocks[k]['pos_frac'] for k in top]}
        print(mid, 'guided', top, 'true landslide fraction', [round(blocks[k]['pos_frac'], 3) for k in top], flush=True)
        del model
        torch.cuda.empty_cache()

# ---- 3. jobs
jobs = {}
for tag, arch, u in CELLS:
    for s in SEEDS:
        mid = f'LX_{tag}_{u}_s{s}'
        for dn, bl in list(draws.items()) + [('guided', guided[mid]['blocks'])]:
            jobs[f'ft_{tag}_{u}_s{s}_{dn}'] = {'kind': 'ft', 'arch': arch, 'unit': u, 'seed': s, 'base': mid, 'draw': dn,
                                               'blocks': bl, 'steps': 100}
        for dn in ('rand_pos_far_d0', 'rand_pos_far_d1', 'rand_pos_far_d2'):
            jobs[f'ftdec_{tag}_{u}_s{s}_{dn}'] = {'kind': 'ftdec', 'arch': arch, 'unit': u, 'seed': s, 'base': mid,
                                                  'draw': dn, 'blocks': draws[dn], 'steps': 100}
        for kind, steps in (('tent', 100), ('past', 200), ('locst', 200)):
            jobs[f'{kind}_{tag}_{u}_s{s}'] = {'kind': kind, 'arch': arch, 'unit': u, 'seed': s, 'base': mid,
                                              'draw': None, 'blocks': None, 'steps': steps}
for tag, arch in (('DL', 'deeplab'), ('SF', 'segformer')):
    for s in SEEDS:
        for dn in [k for k in draws if k.startswith('rand_pos')]:
            jobs[f'Aft_{tag}_s{s}_{dn}'] = {'kind': 'Aft', 'arch': arch, 'unit': 'A', 'seed': s, 'base': f'LX_{tag}_A_s{s}',
                                            'draw': dn, 'blocks': draws[dn], 'steps': 100}
            jobs[f'scratch_{tag}_s{s}_{dn}'] = {'kind': 'scratch', 'arch': arch, 'unit': None, 'seed': s, 'base': None,
                                                'draw': dn, 'blocks': draws[dn],
                                                'steps': int(L.CFG[arch]['max_updates'])}
(OUT / 'blocks.json').write_text(json.dumps({'blocks': list(blocks.values()), 'eligible': [list(k) for k in elig],
                                             'near': [list(k) for k in near], 'far': [list(k) for k in far]}, indent=1))
(OUT / 'draws.json').write_text(json.dumps({'draws': draws, 'guided': guided}, indent=1))
(OUT / 'jobs.json').write_text(json.dumps(jobs, indent=1))
print('jobs', len(jobs), {k: sum(1 for j in jobs.values() if j['kind'] == k) for k in
                          ('ft', 'ftdec', 'Aft', 'scratch', 'tent', 'past', 'locst')})
for dn, bl in draws.items():
    print(dn, bl, 'landslide fraction', [round(blocks[tuple(b)]['pos_frac'], 3) for b in bl],
          'distance px', [blocks[tuple(b)]['dist_px'] for b in bl])
