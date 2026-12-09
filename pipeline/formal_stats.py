"""Preregistered statistics for the one-shot evaluation (fixed before the test is opened).
Reads the per-block logit histograms written by formal_test_eval.py and the thresholds in PREREGISTRATION.json.
Main quantities (per backbone; IoU pooled over blocks; unit = mean over seeds):
  simple effects B-A, D-C, C-A, D-B and the D-cell deficit D-(B+C-A), under the rules 0.5 / val / quantile / LOC;
  composite interval: block-bootstrap variance (10000 draws, seed 20261127, 833-px blocks shared by all models) +
  seed variance sum(c_u^2 s_u^2 / n_u); t interval with df = min(n_u) - 1;
  recovery R = 1 - |deficit_rule| / |deficit_0.5| with a joint block x seed bootstrap (2000 draws);
  H1 on the backbones whose 0.5 deficit is negative (DeepLab, SegFormer, DINO with satellite-pretrained weights).
Secondary: AdaBN, target degradation (3 m), X5, X5b, X9, single-effect wording, cross-backbone rule.
Sensitivity and diagnostics (added after the first validation dry run, before the test was opened): block sides 600
and 1250 px; influence of the 1-3 blocks with the most positive pixels; quantile rule at x0.5 and x2 of the source
prevalence; known-prior correction with the validation (mosaic) prevalence; temperature fitted on the validation
histograms (reliability only, it cannot change a 0.5 decision).
usage: python formal_stats.py --prereg formal/PREREGISTRATION.json --eval formal/test --out formal/test/STATS.json
       [--val-eval formal/valdry2]   (validation histograms for the temperature fit)"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import optimize as spo
from scipy import stats as sps

import formal_common as FC

Z0 = int(round(-FC.TLO / FC.TW))  # bin index of logit 0
UNITS = 'ABCD'
CONTRASTS = {'B-A': (-1, 1, 0, 0), 'D-C': (0, 0, -1, 1), 'C-A': (-1, 0, 1, 0), 'D-B': (0, -1, 0, 1), 'deficit': (1, -1, -1, 1)}
BACKBONES = {'DeepLab': 'E2_DL', 'SegFormer': 'E2_SF', 'DINO': 'DINO_sat'}
SENSITIVITY = {'DINO-lvd': 'DINO_lvd', 'DeepLab-student': 'E2_DL_student'}
DELTA = 0.05
AP_TOL = 0.01  # "other units' mean AP not up" = mean change <= +0.01 (strict 0 was a knife edge in the first dry run)
SENS_BLOCKS = (600, 1250)
MAIN_RULES = ('0.5', 'val', 'quantile', 'loc')
EXTRA_RULES = ('quantile_x0.5', 'quantile_x2', 'prior')  # sensitivity / diagnostic only
ZC = FC.TLO + FC.TW * (np.arange(FC.TNB) + 0.5)  # logit bin centres


def kbin(logit):
    return int(np.clip(np.floor(logit / FC.TW + 1e-9) + Z0, 0, FC.TNB))


def lgt(p):
    return float(np.log(p / (1 - p)))


def rule_bins(m, pi_t=None):
    t = m['val_threshold']
    out = {'0.5': Z0, 'val': kbin(lgt(t)), 'quantile': kbin(m['quantile_logit']), 'loc': kbin(m['loc_logit'])}
    if 'quantile_logit_x0_5' in m:
        out['quantile_x0.5'] = kbin(m['quantile_logit_x0_5'])
        out['quantile_x2'] = kbin(m['quantile_logit_x2'])
    if pi_t is not None:  # posterior shift for a known target prior: logit p_t = logit p_s + logit pi_t - logit pi_s
        out['prior'] = kbin(lgt(m['source_prior']) - lgt(pi_t))
    return out


def fit_temperature(h):
    """h: 2 x bins (label 0, label 1) summed over blocks; T minimising the binned NLL of sigmoid(z / T)."""
    n0, n1 = h[0].astype(np.float64), h[1].astype(np.float64)
    nz = (n0 + n1) > 0
    z, a0, a1 = ZC[nz], n0[nz], n1[nz]

    def nll(lt):
        s = z / np.exp(lt)
        return float((a1 * np.logaddexp(0, -s) + a0 * np.logaddexp(0, s)).sum())
    r = spo.minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method='bounded')
    return float(np.exp(r.x))


def reliability(h, T=1.0, nbins=15):
    n0, n1 = h[0].astype(np.float64), h[1].astype(np.float64)
    p = 1 / (1 + np.exp(-ZC / T))
    b = np.minimum((p * nbins).astype(int), nbins - 1)
    cnt = np.bincount(b, weights=n0 + n1, minlength=nbins)
    pos = np.bincount(b, weights=n1, minlength=nbins)
    conf = np.bincount(b, weights=p * (n0 + n1), minlength=nbins)
    N = cnt.sum()
    return {'ece': float(np.abs(pos - conf).sum() / N), 'mean_prob': float(conf.sum() / N), 'true_frac': float(pos.sum() / N)}


def counts(hist, k):
    """hist: blocks x 2 x bins -> per-block TP, FP, FN at bin threshold k."""
    return hist[:, 1, k:].sum(1), hist[:, 0, k:].sum(1), hist[:, 1, :k].sum(1)


def iou(tp, fp, fn):
    return tp / np.maximum(tp + fp + fn, 1)


def ap_oracle(hist):
    tot = hist.sum(0).astype(np.float64)
    pos, neg = tot[1][::-1], tot[0][::-1]
    tpc, fpc = np.cumsum(pos), np.cumsum(neg)
    prec = np.divide(tpc, tpc + fpc, out=np.zeros_like(tpc), where=(tpc + fpc) > 0)
    ap = float((prec * pos).sum() / max(pos.sum(), 1))
    P = pos.sum()
    ious = tpc / np.maximum(P + fpc, 1)
    return ap, float(ious.max())


def load(eval_dir, mid, cond, bs=None):
    d = np.load(Path(eval_dir) / 'hist' / f'{mid}__{cond}.npz')
    if bs is None:
        return d['block_ids'], d['hist'].astype(np.int64)
    return d[f'block_ids_{bs}'], d[f'hist_{bs}'].astype(np.int64)


def draws(n, size, seed=20261127):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=size).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prereg', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--val-eval', default='')
    args = ap.parse_args()
    alog = Path(args.eval) / 'ACCESS_LOG.json'  # the histograms must come from a completed run of this preregistration
    if alog.exists():
        L = json.loads(alog.read_text())
        if L.get('status') != 'completed' or L.get('prereg_sha256') != hashlib.sha256(Path(args.prereg).read_bytes()).hexdigest():
            raise SystemExit('evaluation log is incomplete or belongs to another preregistration')
    pre = json.loads(Path(args.prereg).read_text())
    models = {m['id']: m for m in pre['models']}
    pi_t = pre.get('diagnostics', {}).get('target_prevalence_val_mosaic')
    by_family = {}
    for m in pre['models']:
        by_family.setdefault(m['family'], []).append(m)
    ids0, hist0 = load(args.eval, pre['models'][0]['id'], 'orig')
    nb = len(ids0)
    rng = np.random.default_rng(20261127)
    Wb = rng.multinomial(nb, np.full(nb, 1 / nb), size=10000).astype(np.float64)  # block draws shared by all models
    rngR = np.random.default_rng(20261128)
    WR = rngR.multinomial(nb, np.full(nb, 1 / nb), size=2000).astype(np.float64)
    # sensitivity: other block sides (same pixels) and dropping the blocks with the most positive pixels
    ids_bs, W_bs = {}, {}
    for bs in SENS_BLOCKS:
        try:
            ids_bs[bs], _ = load(args.eval, pre['models'][0]['id'], 'orig', bs)
            W_bs[bs] = draws(len(ids_bs[bs]), 10000)
        except KeyError:
            pass
    pos_per_block = hist0[:, 1, :].sum(1)
    order = np.argsort(-pos_per_block, kind='stable')
    keep_masks, W_keep = {}, {}
    for k in (1, 2, 3):
        keep = np.ones(nb, dtype=bool)
        keep[order[:k]] = False
        keep_masks[k] = keep
        W_keep[k] = draws(int(keep.sum()), 10000)
    cache = {}

    def model_counts(mid, cond, rule, bs=None):
        key = (mid, cond, rule, bs)
        if key not in cache:
            ids, hist = load(args.eval, mid, cond, bs)
            assert np.array_equal(ids, ids0 if bs is None else ids_bs[bs]), 'block identities differ'
            k = rule_bins(models[mid], pi_t)[rule] if cond == 'orig' else Z0
            tp, fp, fn = counts(hist, k)
            cache[key] = (tp.astype(np.float64), fp.astype(np.float64), fn.astype(np.float64))
        return cache[key]

    def unit_ious(family, cond, rule, W=None, bs=None, keep=None):
        """dict unit -> array over seeds of IoU (full test, or per bootstrap draw if W given: draws x seeds)."""
        out = {}
        for u in UNITS:
            ms = [m['id'] for m in by_family[family] if m['unit'] == u]
            vals = []
            for mid in ms:
                tp, fp, fn = model_counts(mid, cond, rule, bs)
                if keep is not None:
                    tp, fp, fn = tp[keep], fp[keep], fn[keep]
                if W is None:
                    vals.append(iou(tp.sum(), fp.sum(), fn.sum()))
                else:
                    vals.append(iou(W @ tp, W @ fp, W @ fn))
            out[u] = np.array(vals) if W is None else np.stack(vals, axis=1)
        return out

    def contrast(family, cond, rule):
        full = unit_ious(family, cond, rule)
        boot = unit_ious(family, cond, rule, Wb)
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
        # logit-scale deficit on unit means
        lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / np.clip(1 - x, 1e-6, 1))  # noqa: E731
        c = CONTRASTS['deficit']
        est = sum(ci * lg(full[u].mean()) for ci, u in zip(c, UNITS))
        bt = sum(ci * lg(boot[u].mean(axis=1)) for ci, u in zip(c, UNITS))
        vs = sum(ci ** 2 * ((full[u].var(ddof=1) / n[u]) / (full[u].mean() * (1 - full[u].mean())) ** 2 if n[u] > 1 else 0)
                 for ci, u in zip(c, UNITS))
        se = (float(np.var(bt, ddof=1)) + float(vs)) ** 0.5
        res['deficit_logit'] = {'estimate': float(est), 'ci_composite': [float(est - tq * se), float(est + tq * se)]}
        return res

    def deficit_ci(family, rule, W, bs=None, keep=None):
        """D-cell deficit with the composite interval on another block partition or a subset of blocks."""
        full = unit_ious(family, 'orig', rule, bs=bs, keep=keep)
        boot = unit_ious(family, 'orig', rule, W, bs=bs, keep=keep)
        n = {u: len(full[u]) for u in UNITS}
        tq = float(sps.t.ppf(0.975, max(min(n.values()) - 1, 1)))
        c = CONTRASTS['deficit']
        est = sum(ci * full[u].mean() for ci, u in zip(c, UNITS))
        bt = sum(ci * boot[u].mean(axis=1) for ci, u in zip(c, UNITS))
        vs = sum(ci ** 2 * (full[u].var(ddof=1) / n[u] if n[u] > 1 else 0.0) for ci, u in zip(c, UNITS))
        se = (float(np.var(bt, ddof=1)) + float(vs)) ** 0.5
        return {'estimate': float(est), 'ci_composite': [float(est - tq * se), float(est + tq * se)], 'n_blocks': int(W.shape[1]),
                'unit_mean_iou': {u: float(full[u].mean()) for u in UNITS}}

    def recovery(family, rule):
        f05, fr = unit_ious(family, 'orig', '0.5'), unit_ious(family, 'orig', rule)
        c = CONTRASTS['deficit']
        d05 = sum(ci * f05[u].mean() for ci, u in zip(c, UNITS))
        dr = sum(ci * fr[u].mean() for ci, u in zip(c, UNITS))
        R = 1 - abs(dr) / abs(d05) if d05 != 0 else float('nan')
        over = bool(np.sign(dr) != np.sign(d05) and abs(dr) > abs(d05))
        dD = fr['D'].mean() - f05['D'].mean()
        # share of the deficit change carried by D's own change (defined for either sign of the 0.5 deficit; for the
        # negative deficits that enter H1 it equals the former definition whenever the deficit shrinks)
        share = float(dD / (dr - d05)) if dr != d05 else float('nan')
        b05, br = unit_ious(family, 'orig', '0.5', WR), unit_ious(family, 'orig', rule, WR)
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

    result = {'n_blocks': nb, 'bootstrap': {'block_draws': 10000, 'seed': 20261127, 'R_draws': 2000}, 'backbones': {},
              'target_prevalence_val_mosaic': pi_t,
              'influence_blocks': {'order_by_positive_pixels': [ids0[i].tolist() for i in order[:3]],
                                   'positive_pixels': [int(pos_per_block[i]) for i in order[:3]],
                                   'share_of_all_positives': [float(pos_per_block[i] / max(pos_per_block.sum(), 1)) for i in order[:3]]},
              'n_blocks_sensitivity': {str(bs): len(v) for bs, v in ids_bs.items()}}
    for name, fam in {**BACKBONES, **SENSITIVITY}.items():
        if fam not in by_family:
            continue
        b = {'rules': {}}
        avail = rule_bins(by_family[fam][0], pi_t)
        rules_here = list(MAIN_RULES) + [r for r in EXTRA_RULES if r in avail]
        for rule in rules_here:
            b['rules'][rule] = contrast(fam, 'orig', rule)
            for eff in ('B-A', 'D-C', 'C-A', 'D-B'):
                r = b['rules'][rule][eff]
                r['wording'] = wording(r['estimate'], r['ci_composite'])
        b['recovery'] = {rule: recovery(fam, rule) for rule in rules_here if rule != '0.5'}
        # sensitivity: block side and influential blocks (deficit under 0.5 and the validation-chosen thresholds)
        sens = {'block_size': {}, 'influence': {}}
        for bs in W_bs:
            sens['block_size'][str(bs)] = {rule: deficit_ci(fam, rule, W_bs[bs], bs=bs) for rule in ('0.5', 'val')}
        for k in (1, 2, 3):
            d = {rule: deficit_ci(fam, rule, W_keep[k], keep=keep_masks[k]) for rule in ('0.5', 'val')}
            d05, dv = d['0.5']['estimate'], d['val']['estimate']
            d['R_val'] = float(1 - abs(dv) / abs(d05)) if d05 != 0 else float('nan')
            sens['influence'][f'drop_top{k}'] = d
        b['sensitivity'] = sens
        # temperature fitted on the validation histograms; reliability on this evaluation (0.5 decisions unchanged)
        if args.val_eval:
            temp = {}
            for u in UNITS:
                rows = []
                for m in [m for m in by_family[fam] if m['unit'] == u]:
                    hv = load(args.val_eval, m['id'], 'orig')[1].sum(0)
                    ht = load(args.eval, m['id'], 'orig')[1].sum(0)
                    T = fit_temperature(hv)
                    rows.append({'seed': m['seed'], 'T_val': T, 'before': reliability(ht), 'after': reliability(ht, T)})
                temp[u] = rows
            b['temperature'] = temp
        # AP / oracle / predicted positives per unit (orig, and other conditions where present)
        per = {}
        for cond in ('orig', 'adabn', 'deg3m'):
            rows = {}
            for u in UNITS:
                vals = []
                for m in [m for m in by_family[fam] if m['unit'] == u]:
                    f = Path(args.eval) / 'hist' / f"{m['id']}__{cond}.npz"
                    if not f.exists():
                        continue
                    _, hist = load(args.eval, m['id'], cond)
                    a, o = ap_oracle(hist)
                    tp, fp, fn = counts(hist, Z0)
                    tot = hist.sum()
                    vals.append({'seed': m['seed'], 'ap': a, 'oracle_iou': o, 'iou@0.5': float(iou(tp.sum(), fp.sum(), fn.sum())),
                                 'pred_pos@0.5': float((tp.sum() + fp.sum()) / tot), 'true_pos': float(hist[:, 1].sum() / tot)})
                if vals:
                    rows[u] = vals
            if rows:
                per[cond] = rows
        b['per_model'] = per
        if 'deg3m' in per:
            b['deg3m_contrast_0.5'] = contrast(fam, 'deg3m', '0.5')
        if 'adabn' in per:
            b['adabn_contrast_0.5'] = contrast(fam, 'adabn', '0.5')
        result['backbones'][name] = b
    # H1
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
    # cross-backbone sign rule on the 0.5 deficit and on the val deficit
    for rule in ('0.5', 'val'):
        ests = {n: result['backbones'][n]['rules'][rule]['deficit'] for n in BACKBONES if n in result['backbones']}
        signs = {np.sign(v['estimate']) for v in ests.values()}
        nz = sum((v['ci_composite'][0] > 0) or (v['ci_composite'][1] < 0) for v in ests.values())
        result[f'cross_backbone_deficit_{rule}'] = {'same_sign': len(signs) == 1, 'n_intervals_excluding_0': int(nz),
                                                     'main_conclusion': bool(len(signs) == 1 and nz >= 2)}
    # AdaBN and target degradation rules (D AP up in every seed; others' mean AP not up, i.e. <= +AP_TOL; oracle +3 pp)
    for name in BACKBONES:
        b = result['backbones'].get(name)
        if not b:
            continue
        for cond in ('adabn', 'deg3m'):
            if cond not in b['per_model']:
                continue
            o, c2 = b['per_model']['orig'], b['per_model'][cond]
            dAP = {u: [x2['ap'] - x1['ap'] for x1, x2 in zip(o[u], c2[u])] for u in UNITS}
            dOr = {u: float(np.mean([x2['oracle_iou'] - x1['oracle_iou'] for x1, x2 in zip(o[u], c2[u])])) for u in UNITS}
            dI = {u: float(np.mean([x2['iou@0.5'] - x1['iou@0.5'] for x1, x2 in zip(o[u], c2[u])])) for u in UNITS}
            d_all_up = all(v > 0 for v in dAP['D'])
            others_not_up = all(np.mean(dAP[u]) <= AP_TOL for u in 'ABC')
            if cond == 'adabn':
                verdict = 'D-specific feature-statistics shift' if (d_all_up and others_not_up) else 'report values only'
            else:
                verdict = ('affects score level and ranking' if (d_all_up and dOr['D'] >= 0.03) else
                           'mainly affects score level' if dI['D'] > 0 else 'report values only')
            b[f'{cond}_rule'] = {'delta_ap_per_seed': dAP, 'delta_oracle_mean': dOr, 'delta_iou05_mean': dI, 'verdict': verdict}
    # X5 / X5b / X9 (single-unit families, 0.5 threshold)
    def fam_rows(fam):
        out = []
        for m in by_family.get(fam, []):
            _, hist = load(args.eval, m['id'], 'orig')
            a, o = ap_oracle(hist)
            tp, fp, fn = counts(hist, Z0)
            tot = hist.sum()
            out.append({'seed': m['seed'], 'iou@0.5': float(iou(tp.sum(), fp.sum(), fn.sum())), 'ap': a, 'oracle_iou': o,
                        'pred_pos@0.5': float((tp.sum() + fp.sum()) / tot), 'source_prior': m['source_prior']})
        return out
    sec = {}
    ref = {u: [x for x in result['backbones']['DeepLab']['per_model']['orig'][u] if x['seed'] in (17, 42, 123)] for u in 'CD'}
    sec['X5_reference_C'] = ref['C']
    for fam in ('X5_deg3m', 'X5_deg5m'):
        rows = fam_rows(fam)
        c_pred = np.mean([x['pred_pos@0.5'] for x in ref['C']]); c_ap = np.mean([x['ap'] for x in ref['C']])
        collapse = np.mean([x['pred_pos@0.5'] for x in rows]) < 0.25 * c_pred
        ap_drop = c_ap - np.mean([x['ap'] for x in rows])
        sec[fam] = {'models': rows, 'collapse': bool(collapse), 'ap_drop': float(ap_drop),
                    'verdict': ('detail loss alone shifts scores' if collapse and ap_drop <= 0.05 else
                                'detail loss also hurts ranking' if collapse else 'no collapse')}
    sec['X5b_blur'] = {'models': fam_rows('X5b_blur'), 'reference_D': ref['D']}
    if 'X1_random' in by_family:  # random-split models (444 non-test tiles) on the spatial test region; descriptive
        sec['X1_random'] = {'models': fam_rows('X1_random')}
    x9 = {}
    for fam in sorted(f for f in by_family if f.startswith('X9_')):
        rows = fam_rows(fam)
        ratios = [x['pred_pos@0.5'] / x['source_prior'] for x in rows]
        x9[fam[3:]] = {'models': rows, 'ratios': ratios, 'under_prediction_all_seeds': bool(all(r < 0.5 for r in ratios))}
    uav = {'Jiuzhai_UAV_0.5m', 'Longxi_UAV'}
    under = [s for s, v in x9.items() if v['under_prediction_all_seeds']]
    sec['X9'] = {'sources': x9, 'verdict': ('source-related, not satellite-only' if any(s in uav for s in under) else
                                            'concentrated in satellite sources' if under else
                                            'single-source training does not reproduce the shift')}
    result['secondary'] = sec
    Path(args.out).write_text(json.dumps(result, indent=1))
    print('H1:', result['H1']['decision'], '| included:', incl)
    for name in result['backbones']:
        b = result['backbones'][name]
        print(name, 'deficit 0.5 %.1f val %.1f q %.1f loc %.1f' % tuple(100 * b['rules'][r]['deficit']['estimate'] for r in ('0.5', 'val', 'quantile', 'loc')),
              '| R val %.2f' % b['recovery']['val']['R'])


if __name__ == '__main__':
    main()
