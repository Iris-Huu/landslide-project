"""Unified collapsed-cell table for both sites (stored test histograms only; no inference).
Cell-level metric R(u - A) = 1 - |(u - A)_rule| / |(u - A)_0.5| as preregistered at Longxi (lx_stats.py). For each
collapsed cell: the 0.5 gap with the composite interval; R under val / quantile / LOC / known prior with the joint
block x seed bootstrap (same draws and seeds as formal_stats.py); the paired bootstrap interval of R_val - R_loc;
R at the per-model oracle threshold (diagnostic: the best threshold on the test labels); unit-mean AP of u and A.
Longxi cells are the preregistered ones; Moxitaidi cells are POST HOC (cells whose unit mean test predicted / true
positive fraction at 0.5 is below 0.3). Writes cells_unified.json."""
import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

from formal_stats import UNITS, Z0, ap_oracle, counts, iou, load, rule_bins

SITES = {
    'Moxitaidi': {'prereg': 'formal/PREREGISTRATION.json', 'eval': 'formal/test', 'status': 'post hoc',
                  'cells': [('DeepLab', 'E2_DL', 'D'), ('SegFormer', 'E2_SF', 'D'), ('DINO-lvd', 'DINO_lvd', 'B')]},
    'Longxi': {'prereg': 'lx/PREREGISTRATION.json', 'eval': 'lx/test', 'status': 'preregistered',
               'cells': [('DeepLab', 'E2_DL', 'B'), ('DeepLab', 'E2_DL', 'C'), ('DeepLab', 'E2_DL', 'D'),
                         ('SegFormer', 'E2_SF', 'B'), ('SegFormer', 'E2_SF', 'D')]}}
RULES = ('val', 'quantile', 'loc', 'prior')
out = {}
for site, cfg in SITES.items():
    pre = json.loads(Path(cfg['prereg']).read_text())
    models = {m['id']: m for m in pre['models']}
    pi_t = pre.get('diagnostics', {}).get('target_prevalence_val_mosaic')
    by_family = {}
    for m in pre['models']:
        by_family.setdefault(m['family'], []).append(m)
    ids0, _ = load(cfg['eval'], pre['models'][0]['id'], 'orig')
    nb = len(ids0)
    Wb = np.random.default_rng(20261127).multinomial(nb, np.full(nb, 1 / nb), size=10000).astype(np.float64)
    WR = np.random.default_rng(20261128).multinomial(nb, np.full(nb, 1 / nb), size=2000).astype(np.float64)
    cache, hcache = {}, {}

    def hist(mid):
        if mid not in hcache:
            hcache[mid] = load(cfg['eval'], mid, 'orig')[1]
        return hcache[mid]

    def mc(mid, rule):
        if (mid, rule) not in cache:
            k = Z0 if rule == '0.5' else rule_bins(models[mid], pi_t)[rule]
            tp, fp, fn = counts(hist(mid), k)
            cache[(mid, rule)] = (tp.astype(float), fp.astype(float), fn.astype(float))
        return cache[(mid, rule)]

    def unit_ious(fam, rule, W=None):
        res = {}
        for u in UNITS:
            vals = []
            for m in [m for m in by_family[fam] if m['unit'] == u]:
                tp, fp, fn = mc(m['id'], rule)
                vals.append(iou(tp.sum(), fp.sum(), fn.sum()) if W is None else iou(W @ tp, W @ fp, W @ fn))
            res[u] = np.array(vals) if W is None else np.stack(vals, axis=1)
        return res

    rows = []
    for name, fam, u in cfg['cells']:
        c = {x: (-1 if x == 'A' else (1 if x == u else 0)) for x in UNITS}
        f05 = unit_ious(fam, '0.5')
        g05 = f05[u].mean() - f05['A'].mean()
        # composite interval of the 0.5 gap (block bootstrap + seed variance, t with df = min n - 1)
        b05 = unit_ious(fam, '0.5', Wb)
        bt = b05[u].mean(axis=1) - b05['A'].mean(axis=1)
        n = {x: len(f05[x]) for x in UNITS}
        vs = f05[u].var(ddof=1) / n[u] + f05['A'].var(ddof=1) / n['A']
        se = (np.var(bt, ddof=1) + vs) ** 0.5
        tq = sps.t.ppf(0.975, max(min(n.values()) - 1, 1))
        rec = {'site': site, 'status': cfg['status'], 'cell': f'{name}:{u}', 'gap_0.5': float(g05),
               'gap_ci': [float(g05 - tq * se), float(g05 + tq * se)]}
        full = {r: unit_ious(fam, r) for r in RULES}
        for r in RULES:
            g = full[r][u].mean() - full[r]['A'].mean()
            rec[f'R_{r}'] = float(1 - abs(g) / abs(g05))
            rec[f'own_change_share_{r}'] = float((full[r][u].mean() - f05[u].mean()) / (g - g05)) if g != g05 else float('nan')
        # joint block x seed bootstrap (as formal_stats.recovery), val and LOC on the same draws
        bR = {r: unit_ious(fam, r, WR) for r in ('0.5', 'val', 'loc')}
        rs = np.random.default_rng(20261129)
        Rv, Rl = [], []
        for i in range(WR.shape[0]):
            m = {r: 0.0 for r in bR}
            for x in UNITS:
                k = bR['0.5'][x].shape[1]
                pick = rs.integers(0, k, size=k)
                for r in bR:
                    m[r] += c[x] * bR[r][x][i, pick].mean()
            if m['0.5'] != 0:
                Rv.append(1 - abs(m['val']) / abs(m['0.5'])); Rl.append(1 - abs(m['loc']) / abs(m['0.5']))
        Rv, Rl = np.array(Rv), np.array(Rl)
        rec['R_val_ci'] = [float(np.percentile(Rv, 2.5)), float(np.percentile(Rv, 97.5))]
        rec['R_loc_ci'] = [float(np.percentile(Rl, 2.5)), float(np.percentile(Rl, 97.5))]
        d = Rv - Rl
        rec['R_val_minus_R_loc'] = float(rec['R_val'] - rec['R_loc'])
        rec['R_val_minus_R_loc_ci'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        # oracle (diagnostic) and AP
        orc = {x: np.mean([ap_oracle(hist(m['id']))[1] for m in by_family[fam] if m['unit'] == x]) for x in ('A', u)}
        ap = {x: np.mean([ap_oracle(hist(m['id']))[0] for m in by_family[fam] if m['unit'] == x]) for x in ('A', u)}
        rec['R_oracle'] = float(1 - abs(orc[u] - orc['A']) / abs(g05))
        rec['AP_u'], rec['AP_A'] = float(ap[u]), float(ap['A'])
        pp = []
        for m in [m for m in by_family[fam] if m['unit'] == u]:
            tp, fp, fn = mc(m['id'], '0.5'); h = hist(m['id'])
            pp.append((tp.sum() + fp.sum()) / h.sum() / (h[:, 1].sum() / h.sum()))
        rec['test_pred_over_true'] = float(np.mean(pp))
        if site == 'Longxi':
            rec['loc_clamp_flag'] = name == 'DeepLab' and u == 'B'
        rows.append(rec)
        print(site, rec['cell'], 'gap %.1f [%.1f, %.1f]' % (100 * g05, 100 * rec['gap_ci'][0], 100 * rec['gap_ci'][1]),
              'R val %.2f [%.2f, %.2f] loc %.2f [%.2f, %.2f] q %.2f prior %.2f oracle %.2f | val-loc %.2f [%.2f, %.2f] | AP %.3f vs A %.3f | pred/true %.2f' % (
                  rec['R_val'], *rec['R_val_ci'], rec['R_loc'], *rec['R_loc_ci'], rec['R_quantile'], rec['R_prior'], rec['R_oracle'],
                  rec['R_val_minus_R_loc'], *rec['R_val_minus_R_loc_ci'], rec['AP_u'], rec['AP_A'], rec['test_pred_over_true']), flush=True)
    out[site] = rows
Path('cells_unified.json').write_text(json.dumps(out, indent=1))
