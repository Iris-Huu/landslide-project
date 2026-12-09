"""Longxi replication: preregistered statistics (fixed before the Longxi test is opened).
Main quantities are computed exactly as formal_stats.py at Moxitaidi (same rules, contrasts, composite interval, joint
bootstrap for R, H1 decision table, cross-backbone rule, block-size and influential-block sensitivity), for the three
backbones DeepLab (10 seeds), SegFormer (10 seeds) and DINO-SAT (3 seeds). Mechanism conditions (AdaBN, degradation),
X5/X9/X1 and the temperature fit are not part of the replication.
Added analyses (preregistered here; 'cells' carries the primary claim at Longxi, alarm and budget are secondary):
  alarm  - label-free alarm ratio = predicted-positive fraction on the unlabelled pool at logit 0 / source prevalence;
           alarm if ratio < 0.5; a model has collapsed if its test predicted-positive fraction at 0.5 is < 0.3 x the
           test positive fraction; report hits, false alarms, misses, Spearman(ratio, test predicted / true);
           the alarm is called useful if precision >= 0.8 and recall >= 0.6 (only judged when >= 5 models collapse).
  cells  - cell-level recovery: for every cell u in {B, C, D} judged collapsed on validation before the test (mean
           validation predicted / true positive fraction at 0.5 < 0.3, stored in the preregistration) whose test gap to
           A at 0.5 is negative with the composite interval excluding 0, R for u - A under each rule (joint block x seed
           bootstrap) and a decision with the H1 cut-offs incl. the own-change share >= 0.5; primary_claim as in the
           preregistration.
  budget - label budget: validation blocks = 833-px blocks merged per block column (16 of about 768 x 833 px); k = 1, 2,
           4, 8 drawn at random and all 16 (500 draws, seed 20261207, the same draw for every model; draws without a
           positive pixel are redrawn and counted); each model takes the 0.005-grid probability threshold maximising the
           pooled IoU on those blocks (ties: lowest); R is recomputed for the D-cell deficit (if negative at 0.5) and for
           every eligible collapsed cell's gap to A; report the median and 10-90 % range of R and P(R >= 0.5).
usage: python lx_stats.py --prereg lx/PREREGISTRATION.json --eval lx/test --val-eval lx/valdry --out lx/test/STATS.json"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

import formal_common as FC  # noqa: F401  (hash-checked dependency of formal_stats)
import lx_common as L
from formal_stats import CONTRASTS, DELTA, EXTRA_RULES, MAIN_RULES, SENS_BLOCKS, UNITS, Z0, ap_oracle, counts, draws, \
    iou, kbin, lgt, load, rule_bins

BACKBONES = {'DeepLab': 'E2_DL', 'SegFormer': 'E2_SF', 'DINO': 'DINO_sat'}
BUDGET_K = (1, 2, 4, 8)  # plus 'all' (16 merged validation blocks)
BUDGET_DRAWS, BUDGET_SEED = 500, 20261207
ALARM_RATIO, COLLAPSE_RATIO = 0.5, 0.3
PGRID = np.arange(5, 1000, 5) / 1000.0  # probability thresholds 0.005..0.995 (as FC.val_threshold)
KGRID = np.array([kbin(lgt(p)) for p in PGRID])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prereg', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--val-eval', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dry-run', action='store_true', help='code check on validation outputs (skips the access-log checks)')
    args = ap.parse_args()
    pre = json.loads(Path(args.prereg).read_text())
    pre_sha = hashlib.sha256(Path(args.prereg).read_bytes()).hexdigest()
    for s in ('lx_stats.py', 'formal_stats.py', 'formal_common.py'):
        if L.sha(s) != pre['script_sha256'].get(s):
            raise SystemExit(f'{s} differs from the preregistered version')
    alog = Path(args.eval) / 'ACCESS_LOG.json'
    if args.dry_run and alog.exists() and json.loads(alog.read_text()).get('split') == 'test':
        raise SystemExit('--dry-run is for validation outputs only')
    if not args.dry_run:
        if not alog.exists():
            raise SystemExit('evaluation access log missing')
        Lg = json.loads(alog.read_text())
        if Lg.get('status') != 'completed' or Lg.get('prereg_sha256') != pre_sha:
            raise SystemExit('evaluation log is incomplete or belongs to another preregistration')
        if Lg.get('split') == 'test' and pre.get('status') != 'frozen':
            raise SystemExit('test statistics need the frozen preregistration')
        if set(Lg.get('hist_sha256', {})) != {m['id'] for m in pre['models']}:
            raise SystemExit('the access log does not list a histogram hash for every model')
        for mid, h in Lg['hist_sha256'].items():
            if L.sha(Path(args.eval) / 'hist' / f'{mid}__orig.npz') != h:
                raise SystemExit('evaluation histogram changed: ' + mid)
        for m in pre['models']:
            p = str(Path(args.val_eval) / 'hist' / f"{m['id']}__orig.npz")
            if pre['dependency_sha256'].get(p) != L.sha(p):
                raise SystemExit('validation histogram is not the preregistered one: ' + p)
    models = {m['id']: m for m in pre['models']}
    pi_t = pre.get('diagnostics', {}).get('target_prevalence_val_mosaic')
    by_family = {}
    for m in pre['models']:
        by_family.setdefault(m['family'], []).append(m)
    ids0, hist0 = load(args.eval, pre['models'][0]['id'], 'orig')
    nb = len(ids0)
    rng = np.random.default_rng(20261127)
    Wb = rng.multinomial(nb, np.full(nb, 1 / nb), size=10000).astype(np.float64)
    rngR = np.random.default_rng(20261128)
    WR = rngR.multinomial(nb, np.full(nb, 1 / nb), size=2000).astype(np.float64)
    ids_bs, W_bs = {}, {}
    for bs in SENS_BLOCKS:
        ids_bs[bs], _ = load(args.eval, pre['models'][0]['id'], 'orig', bs)
        W_bs[bs] = draws(len(ids_bs[bs]), 10000)
    pos_per_block = hist0[:, 1, :].sum(1)
    order = np.argsort(-pos_per_block, kind='stable')
    keep_masks, W_keep = {}, {}
    for k in (1, 2, 3):
        keep = np.ones(nb, dtype=bool)
        keep[order[:k]] = False
        keep_masks[k] = keep
        W_keep[k] = draws(int(keep.sum()), 10000)
    cache = {}

    def model_counts(mid, rule, bs=None, kforce=None):
        key = (mid, rule, bs, kforce)
        if key not in cache:
            ids, hist = load(args.eval, mid, 'orig', bs)
            assert np.array_equal(ids, ids0 if bs is None else ids_bs[bs]), 'block identities differ'
            k = kforce if kforce is not None else rule_bins(models[mid], pi_t)[rule]
            tp, fp, fn = counts(hist, k)
            cache[key] = (tp.astype(np.float64), fp.astype(np.float64), fn.astype(np.float64))
        return cache[key]

    def unit_ious(family, rule, W=None, bs=None, keep=None):
        out = {}
        for u in UNITS:
            vals = []
            for mid in [m['id'] for m in by_family[family] if m['unit'] == u]:
                tp, fp, fn = model_counts(mid, rule, bs)
                if keep is not None:
                    tp, fp, fn = tp[keep], fp[keep], fn[keep]
                vals.append(iou(tp.sum(), fp.sum(), fn.sum()) if W is None else iou(W @ tp, W @ fp, W @ fn))
            out[u] = np.array(vals) if W is None else np.stack(vals, axis=1)
        return out

    def contrast(family, rule):
        full = unit_ious(family, rule)
        boot = unit_ious(family, rule, Wb)
        n = {u: len(full[u]) for u in UNITS}
        res = {'unit_mean_iou': {u: float(full[u].mean()) for u in UNITS},
               'unit_seed_sd': {u: float(full[u].std(ddof=1)) if n[u] > 1 else None for u in UNITS}, 'n_seeds': n}
        df = max(min(n.values()) - 1, 1)
        tq = float(sps.t.ppf(0.975, df))
        for name, c in CONTRASTS.items():
            est = sum(ci * full[u].mean() for ci, u in zip(c, UNITS))
            bt = sum(ci * boot[u].mean(axis=1) for ci, u in zip(c, UNITS))
            vb = float(np.var(bt, ddof=1))
            vs = float(sum(ci ** 2 * (full[u].var(ddof=1) / n[u] if n[u] > 1 else 0.0) for ci, u in zip(c, UNITS)))
            se = (vb + vs) ** 0.5
            res[name] = {'estimate': float(est), 'ci_composite': [float(est - tq * se), float(est + tq * se)],
                         'ci_block_percentile': [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                         'var_block': vb, 'var_seed': vs, 'df': df}
        lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / np.clip(1 - x, 1e-6, 1))  # noqa: E731
        c = CONTRASTS['deficit']
        est = sum(ci * lg(full[u].mean()) for ci, u in zip(c, UNITS))
        bt = sum(ci * lg(boot[u].mean(axis=1)) for ci, u in zip(c, UNITS))
        vs = sum(ci ** 2 * ((full[u].var(ddof=1) / n[u]) / (full[u].mean() * (1 - full[u].mean())) ** 2 if n[u] > 1 else 0)
                 for ci, u in zip(c, UNITS))
        se = (float(np.var(bt, ddof=1)) + float(vs)) ** 0.5
        res['deficit_logit'] = {'estimate': float(est), 'ci_composite': [float(est - tq * se), float(est + tq * se)]}
        return res

    def deficit_ci(family, rule, W, bs=None, keep=None, c=CONTRASTS['deficit']):
        full = unit_ious(family, rule, bs=bs, keep=keep)
        boot = unit_ious(family, rule, W, bs=bs, keep=keep)
        n = {u: len(full[u]) for u in UNITS}
        tq = float(sps.t.ppf(0.975, max(min(n.values()) - 1, 1)))
        est = sum(ci * full[u].mean() for ci, u in zip(c, UNITS))
        bt = sum(ci * boot[u].mean(axis=1) for ci, u in zip(c, UNITS))
        vs = sum(ci ** 2 * (full[u].var(ddof=1) / n[u] if n[u] > 1 else 0.0) for ci, u in zip(c, UNITS))
        se = (float(np.var(bt, ddof=1)) + float(vs)) ** 0.5
        return {'estimate': float(est), 'ci_composite': [float(est - tq * se), float(est + tq * se)], 'n_blocks': int(W.shape[1]),
                'unit_mean_iou': {u: float(full[u].mean()) for u in UNITS}}

    def recovery(family, rule, c=CONTRASTS['deficit']):
        f05, fr = unit_ious(family, '0.5'), unit_ious(family, rule)
        d05 = sum(ci * f05[u].mean() for ci, u in zip(c, UNITS))
        dr = sum(ci * fr[u].mean() for ci, u in zip(c, UNITS))
        R = 1 - abs(dr) / abs(d05) if d05 != 0 else float('nan')
        over = bool(np.sign(dr) != np.sign(d05) and abs(dr) > abs(d05))
        dD = fr['D'].mean() - f05['D'].mean()
        share = float(dD / (dr - d05)) if dr != d05 else float('nan')
        b05, br = unit_ious(family, '0.5', WR), unit_ious(family, rule, WR)
        rs = np.random.default_rng(20261129)
        Rb = []
        for i in range(WR.shape[0]):
            m05, mr = 0.0, 0.0
            for ci, u in zip(c, UNITS):
                k = b05[u].shape[1]
                pick = rs.integers(0, k, size=k)
                m05 += ci * b05[u][i, pick].mean()
                mr += ci * br[u][i, pick].mean()
            if m05 != 0:
                Rb.append(1 - abs(mr) / abs(m05))
        Rb = np.array(Rb)
        return {'deficit_0.5': float(d05), 'deficit_rule': float(dr), 'R': float(R),
                'R_ci_joint_bootstrap': [float(np.percentile(Rb, 2.5)), float(np.percentile(Rb, 97.5))],
                'overcorrection': over, 'delta_D': float(dD), 'D_share_of_deficit_change': share,
                'delta_units': {u: float(fr[u].mean() - f05[u].mean()) for u in UNITS}}

    def wording(est, ci):
        lo, hi = ci
        excl0 = lo > 0 or hi < 0
        inside = lo >= -DELTA and hi <= DELTA
        if excl0 and not inside:
            return 'interval excludes 0 and extends beyond +-5 pp: report the size'
        if excl0 and inside:
            return 'difference present but within 5 pp'
        if inside:
            return 'difference within 5 pp'
        return 'no difference detected; report interval endpoints'

    result = {'site': 'Longxi', 'prereg_sha256': pre_sha, 'prereg_status': pre.get('status'), 'dry_run': bool(args.dry_run),
              'n_blocks': nb, 'bootstrap': {'block_draws': 10000, 'seed': 20261127, 'R_draws': 2000},
              'backbones': {}, 'target_prevalence_val_mosaic': pi_t,
              'test_positive_fraction': float(hist0[:, 1].sum() / hist0.sum()),
              'influence_blocks': {'order_by_positive_pixels': [ids0[i].tolist() for i in order[:3]],
                                   'positive_pixels': [int(pos_per_block[i]) for i in order[:3]],
                                   'share_of_all_positives': [float(pos_per_block[i] / max(pos_per_block.sum(), 1)) for i in order[:3]]},
              'n_blocks_sensitivity': {str(bs): len(v) for bs, v in ids_bs.items()}}
    for name, fam in BACKBONES.items():
        if fam not in by_family:
            continue
        b = {'rules': {}}
        avail = rule_bins(by_family[fam][0], pi_t)
        rules_here = list(MAIN_RULES) + [r for r in EXTRA_RULES if r in avail]
        for rule in rules_here:
            b['rules'][rule] = contrast(fam, rule)
            for eff in ('B-A', 'D-C', 'C-A', 'D-B'):
                r = b['rules'][rule][eff]
                r['wording'] = wording(r['estimate'], r['ci_composite'])
        b['recovery'] = {rule: recovery(fam, rule) for rule in rules_here if rule != '0.5'}
        sens = {'block_size': {}, 'influence': {}}
        for bs in W_bs:
            sens['block_size'][str(bs)] = {rule: deficit_ci(fam, rule, W_bs[bs], bs=bs) for rule in ('0.5', 'val')}
        for k in (1, 2, 3):
            d = {rule: deficit_ci(fam, rule, W_keep[k], keep=keep_masks[k]) for rule in ('0.5', 'val')}
            d05, dv = d['0.5']['estimate'], d['val']['estimate']
            d['R_val'] = float(1 - abs(dv) / abs(d05)) if d05 != 0 else float('nan')
            sens['influence'][f'drop_top{k}'] = d
        b['sensitivity'] = sens
        rows = {}
        for u in UNITS:
            vals = []
            for m in [m for m in by_family[fam] if m['unit'] == u]:
                _, hist = load(args.eval, m['id'], 'orig')
                a, o = ap_oracle(hist)
                tp, fp, fn = counts(hist, Z0)
                tot = hist.sum()
                vals.append({'seed': m['seed'], 'ap': a, 'oracle_iou': o, 'iou@0.5': float(iou(tp.sum(), fp.sum(), fn.sum())),
                             'pred_pos@0.5': float((tp.sum() + fp.sum()) / tot), 'true_pos': float(hist[:, 1].sum() / tot)})
            rows[u] = vals
        b['per_model'] = {'orig': rows}
        result['backbones'][name] = b
    # H1 (same decision table as at Moxitaidi)
    incl, Rs = [], {}
    for name in BACKBONES:
        if name in result['backbones'] and result['backbones'][name]['rules']['0.5']['deficit']['estimate'] < 0:
            incl.append(name)
            Rs[name] = result['backbones'][name]['recovery']['val']
    if not incl:
        h1 = 'not_applicable: no backbone has a negative 0.5 deficit on the test set'
    else:
        minR = min(Rs[n]['R'] for n in incl)
        bad = any(Rs[n]['overcorrection'] or not (Rs[n]['D_share_of_deficit_change'] >= 0.5) for n in incl)
        if minR < 0.2 or bad:
            h1 = 'ranking_loss_dominates'
        elif minR < 0.5:
            h1 = 'threshold_and_ranking_both'
        elif all(Rs[n]['R_ci_joint_bootstrap'][0] >= 0.5 for n in incl):
            h1 = 'confirmed'
        else:
            h1 = 'threshold_main_source_uncertain'
    result['H1'] = {'included_backbones': incl, 'decision': h1, 'recovery_val': Rs}
    for rule in ('0.5', 'val'):
        ests = {n: result['backbones'][n]['rules'][rule]['deficit'] for n in BACKBONES if n in result['backbones']}
        signs = {np.sign(v['estimate']) for v in ests.values()}
        nz = sum((v['ci_composite'][0] > 0) or (v['ci_composite'][1] < 0) for v in ests.values())
        result[f'cross_backbone_deficit_{rule}'] = {'same_sign': len(signs) == 1, 'n_intervals_excluding_0': int(nz),
                                                     'main_conclusion': bool(len(signs) == 1 and nz >= 2)}
    # replication summary (per backbone): 0.5 deficit negative with the interval excluding 0; LOC recovers less than val
    rep = {}
    for name in BACKBONES:
        bb = result['backbones'].get(name)
        if not bb:
            continue
        d = bb['rules']['0.5']['deficit']
        rep[name] = {'deficit_0.5_negative_and_excludes_0': bool(d['estimate'] < 0 and d['ci_composite'][1] < 0),
                     'R_val': bb['recovery']['val']['R'], 'R_loc': bb['recovery']['loc']['R'],
                     'loc_recovers_less_than_val': bool(bb['recovery']['loc']['R'] < bb['recovery']['val']['R'])}
    result['replication'] = rep
    # cell-level recovery (preregistered for Longxi, primary): for every cell u in {B, C, D} judged collapsed on validation
    # before the test (lx_prereg.py: mean validation predicted / true positive fraction at 0.5 < 0.3), the contrast u - A
    # at 0.5 versus under each rule. A cell is eligible if its 0.5 gap to A on the test is negative with the composite
    # interval excluding 0; decision with the H1 cut-offs, including the own-change condition (the change of u must carry
    # at least half of the change of the gap, so that a gap closed by A getting worse is not counted as recovery).
    cells = {}
    for name, fam in BACKBONES.items():
        if fam not in by_family:
            continue
        for u in pre['collapsed_cells'].get(fam, []):
            coef = tuple(-1 if x == 'A' else (1 if x == u else 0) for x in UNITS)
            gap = deficit_ci(fam, '0.5', Wb, c=coef)
            rec_cell = {'gap_to_A_0.5': gap['estimate'], 'gap_ci_composite': gap['ci_composite']}
            if not (gap['estimate'] < 0 and gap['ci_composite'][1] < 0):
                rec_cell.update(eligible=False, decision='not_applicable: no test gap to A at 0.5 with the interval excluding 0',
                                recovery=None, loc_recovers_less_than_val=None)
                cells[f'{name}:{u}'] = rec_cell
                continue
            recs = {rule: recovery(fam, rule, coef) for rule in result['backbones'][name]['recovery']}
            for r in recs.values():
                r.pop('D_share_of_deficit_change', None); r.pop('delta_D', None)
                den = r['deficit_rule'] - r['deficit_0.5']
                r['own_change_share'] = float(r['delta_units'][u] / den) if den != 0 else float('nan')
            rv = recs['val']
            if rv['R'] < 0.2 or rv['overcorrection'] or not (rv['own_change_share'] >= 0.5):
                dec = 'ranking_loss_dominates'
            elif rv['R'] < 0.5:
                dec = 'threshold_and_ranking_both'
            elif rv['R_ci_joint_bootstrap'][0] >= 0.5:
                dec = 'threshold_main_source_confirmed'
            else:
                dec = 'threshold_main_source_uncertain'
            vt = [m['val_threshold'] for m in by_family[fam] if m['unit'] == u]
            rec_cell.update(eligible=True, decision=dec, recovery=recs,
                            loc_recovers_less_than_val=bool(recs['loc']['R'] < rv['R']),
                            val_threshold_below_loc_clamp=bool(np.mean([t < 0.02 for t in vt]) > 0.5),
                            val_threshold_at_grid_floor=bool(np.mean([t <= 0.005 + 1e-9 for t in vt]) > 0.5),
                            test_ap_unit_means={x: float(np.mean([y['ap'] for y in result['backbones'][name]['per_model']['orig'][x]]))
                                                for x in UNITS})
            cells[f'{name}:{u}'] = rec_cell
    result['cell_recovery'] = cells
    elig = [v for v in cells.values() if v['eligible']]
    ok_dec = ('threshold_and_ranking_both', 'threshold_main_source_uncertain', 'threshold_main_source_confirmed')
    if not elig:
        pc = 'not_applicable: no eligible collapsed cell'
    elif all(v['decision'] in ok_dec and (v['val_threshold_below_loc_clamp'] or v['loc_recovers_less_than_val']) for v in elig):
        pc = 'holds'
    else:
        pc = 'does_not_hold'
    result['primary_claim'] = {'statement': 'every eligible collapsed cell is at least threshold_and_ranking_both under the '
                                            'validation-chosen threshold, and LOC recovers less than val in each cell not '
                                            'flagged val_threshold_below_loc_clamp (there LOC cannot reach val by construction)',
                               'eligible_cells': [k for k, v in cells.items() if v['eligible']], 'result': pc,
                               'cells_flagged_loc_clamp': [k for k, v in cells.items() if v['eligible'] and v['val_threshold_below_loc_clamp']],
                               'cells_flagged_grid_floor': [k for k, v in cells.items() if v['eligible'] and v['val_threshold_at_grid_floor']]}
    # label-free alarm; primary scope excludes A (its pool contains its own training tiles), 'with_A' is secondary
    al = []
    for name, fam in BACKBONES.items():
        for m in by_family.get(fam, []):
            pm = [x for x in result['backbones'][name]['per_model']['orig'][m['unit']] if x['seed'] == m['seed']][0]
            ratio = m['pool_pred_pos_at_0'] / m['source_prior']
            al.append({'id': m['id'], 'backbone': name, 'unit': m['unit'], 'ratio': ratio, 'alarm': bool(ratio < ALARM_RATIO),
                       'test_pred_over_true': pm['pred_pos@0.5'] / pm['true_pos'],
                       'collapsed': bool(pm['pred_pos@0.5'] < COLLAPSE_RATIO * pm['true_pos']), 'iou@0.5': pm['iou@0.5']})

    def alarm_summary(rows):
        hits = sum(a['alarm'] and a['collapsed'] for a in rows)
        n_al, n_co = sum(a['alarm'] for a in rows), sum(a['collapsed'] for a in rows)
        prec = hits / n_al if n_al else float('nan')
        rec = hits / n_co if n_co else float('nan')
        rho = float(sps.spearmanr([a['ratio'] for a in rows], [a['test_pred_over_true'] for a in rows]).correlation)
        return {'n_models': len(rows), 'n_alarm': n_al, 'n_collapsed': n_co, 'hits': hits, 'false_alarms': n_al - hits,
                'misses': n_co - hits, 'precision': prec, 'recall': rec, 'spearman': rho,
                'useful': (bool(prec >= 0.8 and rec >= 0.6) if n_co >= 5 else 'not judged: fewer than 5 collapsed models')}
    result['alarm'] = {'models': al, **alarm_summary([a for a in al if a['unit'] != 'A']), 'with_A': alarm_summary(al)}
    # label budget: validation blocks merged per 833-px block column (the validation band is 768 px high and straddles
    # two block rows); subsets without any positive pixel are redrawn (no threshold information), the redraws are counted
    vids_raw, vh0 = load(args.val_eval, pre['models'][0]['id'], 'orig')
    vcols = np.unique(vids_raw[:, 2])
    nvb = len(vcols)
    vcache = {}

    def merged(vids, vh):
        return np.stack([vh[vids[:, 2] == cc].sum(0) for cc in vcols])

    vpos = merged(vids_raw, vh0)[:, 1].sum(1) > 0  # labels are the same for every model
    if not vpos.any():
        raise SystemExit('no validation block contains a positive pixel')

    def val_block_counts(mid):
        if mid not in vcache:
            vids, vh = load(args.val_eval, mid, 'orig')
            assert np.array_equal(vids, vids_raw)
            vh = merged(vids, vh)
            c1 = np.cumsum(vh[:, 1, ::-1], axis=1)[:, ::-1]  # positives at or above bin k
            c0 = np.cumsum(vh[:, 0, ::-1], axis=1)[:, ::-1]
            P = vh[:, 1].sum(1)
            tp = c1[:, KGRID]; fp = c0[:, KGRID]; fn = P[:, None] - tp
            vcache[mid] = (tp.astype(np.float64), fp.astype(np.float64), fn.astype(np.float64))
        return vcache[mid]

    def pick_bin(mid, sel):
        tp, fp, fn = val_block_counts(mid)
        t, f, n = tp[sel].sum(0), fp[sel].sum(0), fn[sel].sum(0)
        j = int(np.argmax(t / np.maximum(t + f + n, 1)))  # first maximum = lowest threshold
        return int(KGRID[j])

    rngb = np.random.default_rng(BUDGET_SEED)
    subsets, redraws = {}, {}
    for k in BUDGET_K:
        if k >= nvb:
            continue
        subsets[k], redraws[str(k)] = [], 0
        while len(subsets[k]) < BUDGET_DRAWS:
            sel = rngb.choice(nvb, size=k, replace=False)
            if vpos[sel].any():
                subsets[k].append(sel)
            else:
                redraws[str(k)] += 1
    subsets['all'] = [np.arange(nvb)]
    budget = {'n_val_blocks_merged': nvb, 'blocks_with_positives': int(vpos.sum()), 'redraws_without_positives': redraws,
              'note': "'all' selects the threshold on the fused validation mosaic, the preregistered 'val' rule on the "
                      "unfused tiles; R_val_rule is given for reference", 'k': {}}
    for name, fam in BACKBONES.items():
        if fam not in by_family:
            continue
        f05 = unit_ious(fam, '0.5')
        c = CONTRASTS['deficit']
        d05 = sum(ci * f05[u].mean() for ci, u in zip(c, UNITS))
        coll = [u for u in pre['collapsed_cells'].get(fam, []) if cells[f'{name}:{u}']['eligible']]
        g05 = {u: f05[u].mean() - f05['A'].mean() for u in coll}
        targets = (['deficit'] if d05 < 0 else []) + [f'{u}-A' for u in coll]
        per_t = {t: {} for t in targets}
        for k, sels in subsets.items():
            vals_t = {t: [] for t in targets}
            for sel in sels:
                um = {}
                for u in UNITS:
                    vals = []
                    for m in [m for m in by_family[fam] if m['unit'] == u]:
                        tp, fp, fn = model_counts(m['id'], None, kforce=pick_bin(m['id'], sel))
                        vals.append(iou(tp.sum(), fp.sum(), fn.sum()))
                    um[u] = float(np.mean(vals))
                for t in targets:
                    if t == 'deficit':
                        d, ref = sum(ci * um[u] for ci, u in zip(c, UNITS)), d05
                    else:
                        d, ref = um[t[0]] - um['A'], g05[t[0]]
                    vals_t[t].append(1 - abs(d) / abs(ref))
            for t in targets:
                Rk = np.array(vals_t[t])
                per_t[t][str(k)] = {'R_median': float(np.median(Rk)), 'R_p10': float(np.percentile(Rk, 10)),
                                    'R_p90': float(np.percentile(Rk, 90)), 'P_R_ge_0.5': float(np.mean(Rk >= 0.5))}
        rv = {t: (result['backbones'][name]['recovery']['val']['R'] if t == 'deficit' else
                  result['cell_recovery'][f'{name}:{t[0]}']['recovery']['val']['R']) for t in targets}
        budget['k'][name] = {'deficit_0.5': float(d05), 'gap_to_A_0.5': {u: float(v) for u, v in g05.items()}, 'by_target': per_t,
                             'R_val_rule': rv}
    result['label_budget'] = budget
    Path(args.out).write_text(json.dumps(result, indent=1))
    print('H1:', result['H1']['decision'], '| included:', incl)
    for name in result['backbones']:
        b = result['backbones'][name]
        print(name, 'deficit 0.5 %.1f val %.1f q %.1f loc %.1f' % tuple(100 * b['rules'][r]['deficit']['estimate'] for r in ('0.5', 'val', 'quantile', 'loc')),
              '| R val %.2f loc %.2f' % (b['recovery']['val']['R'], b['recovery']['loc']['R']))
    for key, v in result['cell_recovery'].items():
        if v['eligible']:
            print('cell', key, 'gap %.1f R val %.2f loc %.2f share %.2f' % (100 * v['gap_to_A_0.5'], v['recovery']['val']['R'],
                  v['recovery']['loc']['R'], v['recovery']['val']['own_change_share']), v['decision'])
        else:
            print('cell', key, 'gap %.1f' % (100 * v['gap_to_A_0.5']), v['decision'])
    print('primary claim:', result['primary_claim']['result'], result['primary_claim']['eligible_cells'])
    a = result['alarm']
    print('alarm (no A): alarms %d collapsed %d hits %d precision %.2f recall %.2f rho %.2f' % (
        a['n_alarm'], a['n_collapsed'], a['hits'], a['precision'], a['recall'], a['spearman']))


if __name__ == '__main__':
    main()
