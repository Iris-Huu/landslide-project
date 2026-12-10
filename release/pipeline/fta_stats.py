"""Step 2b statistics (rules in lx/FTA_PREREG.json): model A fine-tuned on the same k blocks versus the step-2
off-target fine-tuned models. Checks provenance, pairs every step-2 off-target ft result with the A-ft job of the same
architecture, seed and draw, applies the frozen decision rule and writes lx/fta/FTA_STATS.json."""
import json
from pathlib import Path

import numpy as np

import lx_common as L
from formal_stats import Z0, ap_oracle, counts, iou, kbin, lgt, load

D = 0.05
pre = json.loads(Path('lx/FTA_PREREG.json').read_text())
assert pre['status'] == 'frozen'
psha = L.sha('lx/FTA_PREREG.json')
for name, digest in {**pre['script_sha256'], **pre['dependency_sha256']}.items():
    assert L.sha(name) == digest, 'changed since the addendum: ' + name
main = json.loads(Path('lx/PREREGISTRATION.json').read_text())
jobs = json.loads(Path('lx/fta/jobs.json').read_text())
ftst = json.loads(Path('lx/ft/FT_STATS.json').read_text())
ftjobs = json.loads(Path('lx/ft/jobs.json').read_text())
runs = {}
for p in Path('lx/fta/runs').glob('*.json'):
    r = json.loads(p.read_text())
    assert r['prereg_sha256'] == psha, 'run from another addendum: ' + p.stem
    if r.get('test_opened'):
        assert L.sha(Path('lx/fta/hist') / f'{p.stem}.npz') == r['hist_sha256'], 'histogram changed: ' + p.stem
    runs[p.stem] = r
opened = {p.stem for p in Path('lx/fta/opened').glob('*.json')} if Path('lx/fta/opened').exists() else set()
missing = sorted(set(jobs) - set(runs))
diverged = sorted(k for k, r in runs.items() if r.get('diverged'))
PGRID = np.arange(5, 1000, 5) / 1000.0
KGRID = np.array([kbin(lgt(p)) for p in PGRID])
vids0, _ = load('lx/valdry', main['models'][0]['id'], 'orig')
vcols = np.unique(vids0[:, 2])


def ok(r):
    return r is not None and r.get('test_opened') and not r.get('diverged')


def test_iou(mid, k):
    _, h = load('lx/test', mid, 'orig')
    tp, fp, fn = counts(h, k)
    return float(iou(tp.sum(), fp.sum(), fn.sum()))


def thr_only(mid, sel):
    vids, vh = load('lx/valdry', mid, 'orig')
    vh = np.stack([vh[vids[:, 2] == c].sum(0) for c in vcols])
    c1 = np.cumsum(vh[:, 1, ::-1], axis=1)[:, ::-1]; c0 = np.cumsum(vh[:, 0, ::-1], axis=1)[:, ::-1]
    tp = c1[sel][:, KGRID].sum(0).astype(float); fp = c0[sel][:, KGRID].sum(0).astype(float)
    fn = vh[sel, 1].sum() - tp
    return test_iou(mid, int(KGRID[int(np.argmax(tp / np.maximum(tp + fp + fn, 1)))]))


def ap_hist(path):
    return ap_oracle(np.load(path)['hist'].astype(np.int64))[0]


def pt(r):
    return r['test_pred_pos@0.5'] / r['test_true_pos']


Ainfo = {}
for jid, j in jobs.items():
    tag = 'DL' if j['arch'] == 'deeplab' else 'SF'
    r = runs.get(jid)
    Ainfo[(tag, j['seed'], j['draw'])] = {
        'job': jid, 'valid': ok(r), 'A_ft_0.5': r['test_iou@0.5'] if ok(r) else None,
        'A_ft_kthr': r['test_iou@k_threshold'] if ok(r) else None, 'A_ft_pred_true': pt(r) if ok(r) else None,
        'A_ft_ap': ap_hist(Path('lx/fta/hist') / f'{jid}.npz') if ok(r) else None,
        'A_0.5': test_iou(j['base'], Z0), 'A_thr_only': thr_only(j['base'], pre['draws'][j['draw']]['sel']),
        'A_ap': ap_oracle(load('lx/test', j['base'], 'orig')[1])[0]}
pairs = []
for p in ftst['pairs']:
    tag, u = p['cell'].split(':')
    a = Ainfo[(tag, p['seed'], p['draw'])]
    uft = Path('lx/ft/hist') / f"{p['job']}.npz"
    q = {'cell': p['cell'], 'k': p['k'], 'seed': p['seed'], 'draw': p['draw'], 'u_job': p['job'], 'A_job': a['job'],
         'u_ft_0.5': p['ft_0.5'], 'u_ft_kthr': p['ft_kthr'], 'u_thr_only': p['thr_only'], 'scratch_0.5': p['scratch_0.5'],
         'u_ft_ap': ap_hist(uft) if p['ft_0.5'] is not None else None, **{k: v for k, v in a.items() if k not in ('job',)}}
    q['d_0.5'] = (a['A_ft_0.5'] - p['ft_0.5']) if (a['A_ft_0.5'] is not None and p['ft_0.5'] is not None) else None
    q['d_kthr'] = (a['A_ft_kthr'] - p['ft_kthr']) if (a['A_ft_kthr'] is not None and p['ft_kthr'] is not None) else None
    pairs.append(q)


def decide(diffs, planned):
    d = np.array([x for x in diffs if x is not None], float)
    if d.size == 0:
        return {'decision': 'no data', 'median_diff': None, 'n': 0}
    med = float(np.median(d))
    pos, neg, within = (float((d > 0).sum() / planned), float((d < 0).sum() / planned),
                        float((np.abs(d) < D).sum() / planned))
    if med >= D and pos >= 0.8:
        dec = 'A better'
    elif med <= -D and neg >= 0.8:
        dec = 'off-target better'
    elif abs(med) < D and within >= 0.8:
        dec = 'small difference'
    else:
        dec = 'unclear'
    return {'decision': dec, 'median_diff': med, 'p10': float(np.percentile(d, 10)), 'p90': float(np.percentile(d, 90)),
            'share_pos_planned': pos, 'share_neg_planned': neg, 'share_within_planned': within, 'n': int(d.size)}


def med(ps, key):
    v = [p[key] for p in ps if p[key] is not None]
    return float(np.median(v)) if v else None


summary = {}
cells = sorted({p['cell'] for p in pairs})
for cell in cells:
    for k in sorted({p['k'] for p in pairs}):
        ps = [p for p in pairs if p['cell'] == cell and p['k'] == k]
        planned = len(ps)
        s = {'planned_pairs': planned, 'A_vs_u_0.5': decide([p['d_0.5'] for p in ps], planned),
             'A_vs_u_kthr': decide([p['d_kthr'] for p in ps], planned),
             'median': {key: med(ps, key) for key in ('u_ft_0.5', 'A_ft_0.5', 'u_ft_kthr', 'A_ft_kthr', 'u_thr_only',
                                                       'A_thr_only', 'A_0.5', 'scratch_0.5', 'u_ft_ap', 'A_ft_ap', 'A_ap',
                                                       'A_ft_pred_true')},
             'A_ft_minus_A_0.5': med([{'x': p['A_ft_0.5'] - p['A_0.5'] if p['A_ft_0.5'] is not None else None} for p in ps], 'x'),
             'A_ft_minus_A_thr_only': med([{'x': p['A_ft_0.5'] - p['A_thr_only'] if p['A_ft_0.5'] is not None else None}
                                           for p in ps], 'x'),
             'A_ft_minus_scratch': med([{'x': p['A_ft_0.5'] - p['scratch_0.5']
                                         if (p['A_ft_0.5'] is not None and p['scratch_0.5'] is not None) else None}
                                        for p in ps], 'x')}
        summary[f'{cell}|k={k}'] = s
        m = s['median']
        print(cell, 'k=%d' % k, '| u-ft %.3f A-ft %.3f | d med %s -> %s' % (
            m['u_ft_0.5'] or float('nan'), m['A_ft_0.5'] or float('nan'),
            '%.3f' % s['A_vs_u_0.5']['median_diff'] if s['A_vs_u_0.5']['median_diff'] is not None else 'NA',
            s['A_vs_u_0.5']['decision']), flush=True)
kbig = (4, pre['draws']['k16']['k'])
n_small = sum(all(summary[f'{c}|k={k}']['A_vs_u_0.5']['decision'] == 'small difference' for k in kbig) for c in cells)
n_A4 = sum(summary[f'{c}|k=4']['A_vs_u_0.5']['decision'] == 'A better' for c in cells)
if n_small >= 4:
    statement = ('after fine-tuning on four or more labelled blocks the training source matters little (within 5 IoU '
                 'points of A fine-tuned on the same blocks)')
elif n_A4 >= 4:
    statement = ('even after fine-tuning on the same blocks the target-site model stays ahead: a few labelled blocks '
                 'repair the threshold and part of the ranking, not all of it')
else:
    statement = 'no general statement; report per cell'
reading = {'cells_small_difference_at_k4_and_k16': n_small, 'cells_A_better_at_k4': n_A4, 'statement': statement}
out = {'addendum_sha256': psha, 'missing_jobs': missing, 'diverged_jobs': diverged,
       'opened_without_result': sorted(opened - set(runs)), 'pairs': pairs, 'summary': summary, 'reading': reading}
Path('lx/fta/FTA_STATS.json').write_text(json.dumps(out, indent=1))
print('READING', json.dumps(reading), '| missing', len(missing), 'diverged', len(diverged))
