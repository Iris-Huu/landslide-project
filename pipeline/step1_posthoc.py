"""Step-1 post hoc analyses 1-3 (rules: step1_rules.md, fixed before computing; stored histograms only).
1 label-free LOC / source-prevalence quantile estimated on deployment imagery (validation band; test band, transductive)
2 per-block oracle upper bound vs global oracle
3 Moxitaidi label budget in the cell metric (D - A)
Writes step1_posthoc.json."""
import json
from pathlib import Path

import numpy as np

import formal_common as FC
import lx_common as L
from formal_stats import UNITS, Z0, ap_oracle, counts, iou, kbin, lgt, load, rule_bins

OFF = int(round((FC.TLO - FC.LO) / FC.W))  # TLO grid -> [-40, 40] grid offset
SITES = {
    'Moxitaidi': {'prereg': 'formal/PREREGISTRATION.json', 'eval': 'formal/test', 'val': 'formal/valdry3', 'status': 'post hoc',
                  'cells': [('DeepLab', 'E2_DL', 'D'), ('SegFormer', 'E2_SF', 'D'), ('DINO-lvd', 'DINO_lvd', 'B')]},
    'Longxi': {'prereg': 'lx/PREREGISTRATION.json', 'eval': 'lx/test', 'val': 'lx/valdry', 'status': 'preregistered cells',
               'cells': [('DeepLab', 'E2_DL', 'B'), ('DeepLab', 'E2_DL', 'C'), ('DeepLab', 'E2_DL', 'D'),
                         ('SegFormer', 'E2_SF', 'B'), ('SegFormer', 'E2_SF', 'D')]}}
RULES_SHA = L.sha('step1_rules.md')


def full(h_t):
    h = np.zeros(FC.NB); h[OFF:OFF + FC.TNB] = h_t
    return h


def block_oracle_counts(h):
    """per-block best threshold (first max of the block IoU; blocks without positives predict nothing)."""
    tp_c = np.cumsum(h[:, 1, ::-1], axis=1)[:, ::-1]
    fp_c = np.cumsum(h[:, 0, ::-1], axis=1)[:, ::-1]
    P = h[:, 1].sum(1)
    TP = FP = FN = 0.0
    for b in range(h.shape[0]):
        if P[b] == 0:
            continue
        tp, fp = tp_c[b].astype(float), fp_c[b].astype(float)
        j = int(np.argmax(tp / np.maximum(tp + fp + (P[b] - tp), 1)))
        TP += tp[j]; FP += fp[j]; FN += P[b] - tp[j]
    return TP, FP, FN


out = {'rules_sha256': RULES_SHA, 'sites': {}}
for site, cfg in SITES.items():
    pre = json.loads(Path(cfg['prereg']).read_text())
    models = {m['id']: m for m in pre['models']}
    pi_t = pre.get('diagnostics', {}).get('target_prevalence_val_mosaic')
    by_family = {}
    for m in pre['models']:
        by_family.setdefault(m['family'], []).append(m)
    fams = {f for _, f, _ in cfg['cells']}
    hist_t, bins = {}, {}
    for f in fams:
        for m in by_family[f]:
            _, ht = load(cfg['eval'], m['id'], 'orig')
            _, hv = load(cfg['val'], m['id'], 'orig')
            hist_t[m['id']] = ht
            lf_t, lf_v = full(ht.sum(axis=(0, 1))), full(hv.sum(axis=(0, 1)))
            b = rule_bins(m, pi_t)
            b.update({'loc_val': kbin(FC.otsu_scalar(lf_v)), 'loc_test': kbin(FC.otsu_scalar(lf_t)),
                      'quant_val': kbin(FC.quantile(lf_v, m['source_prior'])),
                      'quant_test': kbin(FC.quantile(lf_t, m['source_prior']))})
            bins[m['id']] = b
    ids0, _ = load(cfg['eval'], pre['models'][0]['id'], 'orig')
    nb = len(ids0)
    WR = np.random.default_rng(20261128).multinomial(nb, np.full(nb, 1 / nb), size=2000).astype(np.float64)

    def unit_ious(fam, rule, W=None):
        res = {}
        for u in UNITS:
            vals = []
            for m in [m for m in by_family[fam] if m['unit'] == u]:
                if rule == 'block_oracle':
                    tp, fp, fn = block_oracle_counts(hist_t[m['id']])
                    vals.append(iou(tp, fp, fn))
                    continue
                if rule == 'global_oracle':
                    vals.append(ap_oracle(hist_t[m['id']])[1])
                    continue
                tp, fp, fn = counts(hist_t[m['id']], bins[m['id']][rule])
                tp, fp, fn = tp.astype(float), fp.astype(float), fn.astype(float)
                vals.append(iou(tp.sum(), fp.sum(), fn.sum()) if W is None else iou(W @ tp, W @ fp, W @ fn))
            res[u] = np.array(vals) if W is None else np.stack(vals, axis=1)
        return res

    rows = []
    rules = ['val', 'loc', 'loc_val', 'loc_test', 'quantile', 'quant_val', 'quant_test', 'global_oracle', 'block_oracle']
    for name, fam, u in cfg['cells']:
        c = {x: (-1 if x == 'A' else (1 if x == u else 0)) for x in UNITS}
        f05 = unit_ious(fam, '0.5')
        g05 = f05[u].mean() - f05['A'].mean()
        rec = {'cell': f'{name}:{u}', 'gap_0.5': float(g05), 'R': {}, 'iou_u': {}, 'iou_A': {}}
        for r in rules:
            fr = unit_ious(fam, r)
            g = fr[u].mean() - fr['A'].mean()
            rec['R'][r] = float(1 - abs(g) / abs(g05))
            rec['iou_u'][r], rec['iou_A'][r] = float(fr[u].mean()), float(fr['A'].mean())
        # joint block x seed bootstrap for val, loc_test, loc_val; paired differences val - loc_test / loc_val
        bR = {r: unit_ious(fam, r, WR) for r in ('0.5', 'val', 'loc_test', 'loc_val')}
        rs = np.random.default_rng(20261129)
        draws = {r: [] for r in ('val', 'loc_test', 'loc_val')}
        for i in range(WR.shape[0]):
            mm = {r: 0.0 for r in bR}
            for x in UNITS:
                k = bR['0.5'][x].shape[1]
                pick = rs.integers(0, k, size=k)
                for r in bR:
                    mm[r] += c[x] * bR[r][x][i, pick].mean()
            if mm['0.5'] != 0:
                for r in draws:
                    draws[r].append(1 - abs(mm[r]) / abs(mm['0.5']))
        d = {r: np.array(v) for r, v in draws.items()}
        rec['R_ci'] = {r: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for r, v in d.items()}
        rec['diff_val_minus_loc_test_ci'] = [float(np.percentile(d['val'] - d['loc_test'], 2.5)),
                                             float(np.percentile(d['val'] - d['loc_test'], 97.5))]
        rec['diff_val_minus_loc_val_ci'] = [float(np.percentile(d['val'] - d['loc_val'], 2.5)),
                                            float(np.percentile(d['val'] - d['loc_val'], 97.5))]
        rows.append(rec)
        print(site, rec['cell'], 'gap %.1f' % (100 * g05), ' '.join('%s %.2f' % (r, rec['R'][r]) for r in rules), flush=True)
    sres = {'status': cfg['status'], 'cells': rows}
    if site == 'Longxi':
        lx = rows
        n = len(lx)
        within = sum(r['R']['loc_test'] >= r['R']['val'] - 0.05 for r in lx)
        below = sum(r['R']['loc_test'] < r['R']['val'] - 0.10 for r in lx)
        within_v = sum(r['R']['loc_val'] >= r['R']['val'] - 0.05 for r in lx)
        below_v = sum(r['R']['loc_val'] < r['R']['val'] - 0.10 for r in lx)
        rd = lambda w, b: ('LOC works on deployment imagery' if w >= 4 else  # noqa: E731
                           'LOC insufficient even on deployment imagery' if b >= 4 else 'mixed')
        bo = sum(r['R']['block_oracle'] - r['R']['global_oracle'] >= 0.30 for r in lx)
        sres['reading'] = {'loc_test_band': rd(within, below), 'loc_val_band': rd(within_v, below_v),
                           'counts': {'loc_test_within': within, 'loc_test_below': below, 'loc_val_within': within_v,
                                      'loc_val_below': below_v, 'block_oracle_gain_ge_0.30': bo, 'n_cells': n},
                           'remaining_loss': ('much of the remaining loss is spatially varying calibration' if bo >= 4
                                              else 'the remaining loss is ranking loss')}
        print('READING', json.dumps(sres['reading']), flush=True)
    out['sites'][site] = sres

# 3. Moxitaidi label budget, cell metric (D - A), 16 validation blocks, redraw subsets without positives
pre = json.loads(Path('formal/PREREGISTRATION.json').read_text())
by_family = {}
for m in pre['models']:
    by_family.setdefault(m['family'], []).append(m)
PGRID = np.arange(5, 1000, 5) / 1000.0
KGRID = np.array([kbin(lgt(p)) for p in PGRID])
vids0, vh0 = load('formal/valdry3', pre['models'][0]['id'], 'orig')
nvb = len(vids0)
vpos = vh0[:, 1].sum(1) > 0
vc, tc = {}, {}


def vcounts(mid):
    if mid not in vc:
        vids, vh = load('formal/valdry3', mid, 'orig')
        assert np.array_equal(vids, vids0)
        c1 = np.cumsum(vh[:, 1, ::-1], axis=1)[:, ::-1]; c0 = np.cumsum(vh[:, 0, ::-1], axis=1)[:, ::-1]
        tp = c1[:, KGRID].astype(float); fp = c0[:, KGRID].astype(float)
        vc[mid] = (tp, fp, vh[:, 1].sum(1)[:, None].astype(float) - tp)
    return vc[mid]


def tiou(mid, k):
    if (mid, k) not in tc:
        _, h = load('formal/test', mid, 'orig')
        tp, fp, fn = counts(h, k)
        tc[(mid, k)] = float(iou(tp.sum(), fp.sum(), fn.sum()))
    return tc[(mid, k)]


def pick(mid, sel):
    tp, fp, fn = vcounts(mid)
    t, f, n = tp[sel].sum(0), fp[sel].sum(0), fn[sel].sum(0)
    return int(KGRID[int(np.argmax(t / np.maximum(t + f + n, 1)))])


rng = np.random.default_rng(20261207)
subsets, redraws = {}, {}
for k in (1, 2, 4, 8):
    subsets[k], redraws[str(k)] = [], 0
    while len(subsets[k]) < 500:
        sel = rng.choice(nvb, size=k, replace=False)
        if vpos[sel].any():
            subsets[k].append(sel)
        else:
            redraws[str(k)] += 1
subsets['all'] = [np.arange(nvb)]
mb = {'redraws_without_positives': redraws, 'n_val_blocks': nvb, 'cells': {}}
for name, fam in (('DeepLab', 'E2_DL'), ('SegFormer', 'E2_SF')):
    ms = {u: [m['id'] for m in by_family[fam] if m['unit'] == u] for u in ('A', 'D')}
    g05 = np.mean([tiou(i, Z0) for i in ms['D']]) - np.mean([tiou(i, Z0) for i in ms['A']])
    per = {}
    for k, sels in subsets.items():
        Rk = []
        for sel in sels:
            uD = np.mean([tiou(i, pick(i, sel)) for i in ms['D']]); uA = np.mean([tiou(i, pick(i, sel)) for i in ms['A']])
            Rk.append(1 - abs(uD - uA) / abs(g05))
        Rk = np.array(Rk)
        per[str(k)] = {'R_median': float(np.median(Rk)), 'R_p10': float(np.percentile(Rk, 10)),
                       'R_p90': float(np.percentile(Rk, 90)), 'P_R_ge_0.5': float(np.mean(Rk >= 0.5))}
    mb['cells'][f'{name}:D'] = {'gap_0.5': float(g05), 'by_k': per}
    print('Moxitaidi budget', name, {k: (round(v['R_median'], 2), round(v['R_p10'], 2), round(v['R_p90'], 2)) for k, v in per.items()}, flush=True)
out['moxitaidi_label_budget_cell'] = mb
Path('step1_posthoc.json').write_text(json.dumps(out, indent=1))
print('STEP1_POSTHOC_DONE', flush=True)
