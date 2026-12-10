"""POST HOC (after the one-shot Moxitaidi test): label budget at Moxitaidi from stored histograms only (no inference).
k = 1, 2, 4, 8 random validation blocks out of the 16 833-px validation blocks (third validation dry run, same checkpoints
as the frozen preregistration), 500 draws, seed 20261207, the same draw for every model; each model takes the 0.005-grid
probability threshold maximising pooled IoU on the drawn blocks; the stored test block histograms give the D-cell
deficit and R. Same algorithm as the preregistered Longxi analysis (lx_stats.py).
usage: python mx_budget.py --prereg formal/PREREGISTRATION.json --eval formal/test --val-eval formal/valdry3 --out formal/posthoc/label_budget_moxitaidi.json"""
import argparse
import json
from pathlib import Path

import numpy as np

from formal_stats import CONTRASTS, UNITS, Z0, counts, iou, kbin, lgt, load

PGRID = np.arange(5, 1000, 5) / 1000.0
KGRID = np.array([kbin(lgt(p)) for p in PGRID])
BACKBONES = {'DeepLab': 'E2_DL', 'SegFormer': 'E2_SF', 'DeepLab-student': 'E2_DL_student'}

ap = argparse.ArgumentParser()
ap.add_argument('--prereg', required=True)
ap.add_argument('--eval', required=True)
ap.add_argument('--val-eval', required=True)
ap.add_argument('--out', required=True)
args = ap.parse_args()
pre = json.loads(Path(args.prereg).read_text())
by_family = {}
for m in pre['models']:
    by_family.setdefault(m['family'], []).append(m)
vids0, _ = load(args.val_eval, pre['models'][0]['id'], 'orig')
nvb = len(vids0)
vc, tc = {}, {}


def val_counts(mid):
    if mid not in vc:
        vids, vh = load(args.val_eval, mid, 'orig')
        assert np.array_equal(vids, vids0)
        c1 = np.cumsum(vh[:, 1, ::-1], axis=1)[:, ::-1]; c0 = np.cumsum(vh[:, 0, ::-1], axis=1)[:, ::-1]
        tp = c1[:, KGRID].astype(np.float64); fp = c0[:, KGRID].astype(np.float64)
        vc[mid] = (tp, fp, vh[:, 1].sum(1)[:, None].astype(np.float64) - tp)
    return vc[mid]


def test_iou(mid, k):
    key = (mid, k)
    if key not in tc:
        _, h = load(args.eval, mid, 'orig')
        tp, fp, fn = counts(h, k)
        tc[key] = float(iou(tp.sum(), fp.sum(), fn.sum()))
    return tc[key]


def pick(mid, sel):
    tp, fp, fn = val_counts(mid)
    t, f, n = tp[sel].sum(0), fp[sel].sum(0), fn[sel].sum(0)
    return int(KGRID[int(np.argmax(t / np.maximum(t + f + n, 1)))])


_, vh0 = load(args.val_eval, pre['models'][0]['id'], 'orig')
vpos = vh0[:, 1].sum(1) > 0  # labels are the same for every model
vsize = vh0.sum((1, 2))
rng = np.random.default_rng(20261207)
subsets, redraws = {}, {}
for k in (1, 2, 4, 8):  # a draw without any positive pixel carries no threshold information and is redrawn
    subsets[k], redraws[str(k)] = [], 0
    while len(subsets[k]) < 500:
        sel = rng.choice(nvb, size=k, replace=False)
        if vpos[sel].any():
            subsets[k].append(sel)
        else:
            redraws[str(k)] += 1
subsets['all'] = [np.arange(nvb)]
res = {'status': 'post hoc (after the one-shot test); stored histograms only', 'n_val_blocks': nvb,
       'blocks_with_positives': int(vpos.sum()), 'redraws_without_positives': redraws,
       'block_valid_pixels': {'min': int(vsize.min()), 'median': int(np.median(vsize)), 'max': int(vsize.max())},
       'backbones': {}}
c = CONTRASTS['deficit']
for name, fam in BACKBONES.items():
    if fam not in by_family:
        continue
    d05 = sum(ci * np.mean([test_iou(m['id'], Z0) for m in by_family[fam] if m['unit'] == u]) for ci, u in zip(c, UNITS))
    per = {}
    for k, sels in subsets.items():
        Rk, dk = [], []
        for sel in sels:
            um = {u: np.mean([test_iou(m['id'], pick(m['id'], sel)) for m in by_family[fam] if m['unit'] == u]) for u in UNITS}
            d = sum(ci * um[u] for ci, u in zip(c, UNITS))
            dk.append(d); Rk.append(1 - abs(d) / abs(d05))
        Rk = np.array(Rk)
        per[str(k)] = {'R_median': float(np.median(Rk)), 'R_p10': float(np.percentile(Rk, 10)), 'R_p90': float(np.percentile(Rk, 90)),
                       'P_R_ge_0.5': float(np.mean(Rk >= 0.5)), 'deficit_median': float(np.median(dk))}
    res['backbones'][name] = {'deficit_0.5': float(d05), 'by_k': per}
    print(name, 'd05 %.3f' % d05, {k: (round(v['R_median'], 2), round(v['R_p10'], 2), round(v['R_p90'], 2), round(v['P_R_ge_0.5'], 2)) for k, v in per.items()}, flush=True)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(res, indent=1))
