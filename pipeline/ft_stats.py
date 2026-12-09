"""Step 2 statistics (rules in lx/FT_PREREG.json). Reads the job results, checks their provenance, rebuilds the
threshold-only baseline from the stored validation / test histograms (same label-budget algorithm as the main
preregistration) and writes lx/ft/FT_STATS.json. Missing or diverged jobs count as not positive (planned pairs)."""
import json
from pathlib import Path

import numpy as np

import lx_common as L
from formal_stats import Z0, counts, iou, kbin, lgt, load

pre = json.loads(Path('lx/FT_PREREG.json').read_text())
assert pre['status'] == 'frozen'
psha = L.sha('lx/FT_PREREG.json')
for name, digest in {**pre['script_sha256'], **pre['dependency_sha256']}.items():
    assert L.sha(name) == digest, 'changed since the addendum: ' + name
main = json.loads(Path('lx/PREREGISTRATION.json').read_text())
jobs = json.loads(Path('lx/ft/jobs.json').read_text())
res_runs = {}
for p in Path('lx/ft/runs').glob('*.json'):
    r = json.loads(p.read_text())
    assert r['prereg_sha256'] == psha, 'run from another addendum: ' + p.stem
    if r.get('test_opened'):
        assert L.sha(Path('lx/ft/hist') / f'{p.stem}.npz') == r['hist_sha256'], 'histogram changed: ' + p.stem
    res_runs[p.stem] = r
opened = {p.stem for p in Path('lx/ft/opened').glob('*.json')} if Path('lx/ft/opened').exists() else set()
missing = sorted(set(jobs) - set(res_runs))
diverged = sorted(k for k, r in res_runs.items() if r.get('diverged'))
PGRID = np.arange(5, 1000, 5) / 1000.0
KGRID = np.array([kbin(lgt(p)) for p in PGRID])
vids0, _ = load('lx/valdry', main['models'][0]['id'], 'orig')
vcols = np.unique(vids0[:, 2])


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


A = {fam: float(np.mean([test_iou(m['id'], Z0) for m in main['models'] if m['family'] == fam and m['unit'] == 'A']))
     for fam in ('E2_DL', 'E2_SF')}
fts = {jid: j for jid, j in jobs.items() if j['kind'] == 'ft'}
cellmean = {}
for j in fts.values():
    key = (j['family'], j['unit'])
    if key not in cellmean:
        cellmean[key] = float(np.mean([test_iou(f"LX_{'DL' if j['arch'] == 'deeplab' else 'SF'}_{j['unit']}_s{s}", Z0)
                                       for s in (17, 42, 123, 1, 2)]))


def ok(r):
    return r is not None and r.get('test_opened') and not r.get('diverged')


pairs = []
for jid, j in fts.items():
    tag = 'DL' if j['arch'] == 'deeplab' else 'SF'
    r = res_runs.get(jid)
    sc = res_runs.get(f"scratch_{tag}_s{j['seed']}_{j['draw']}")
    u05 = test_iou(j['base'], Z0)
    gap = A[j['family']] - cellmean[(j['family'], j['unit'])]
    to = thr_only(j['base'], pre['draws'][j['draw']]['sel'])
    p = {'job': jid, 'cell': f"{tag}:{j['unit']}", 'k': j['k'], 'seed': j['seed'], 'draw': j['draw'], 'valid': ok(r),
         'base_0.5': u05, 'thr_only': to, 'A_0.5': A[j['family']], 'gap_cell': gap,
         'ft_0.5': r['test_iou@0.5'] if ok(r) else None, 'ft_kthr': r['test_iou@k_threshold'] if ok(r) else None,
         'scratch_0.5': sc['test_iou@0.5'] if ok(sc) else None, 'scratch_kthr': sc['test_iou@k_threshold'] if ok(sc) else None}
    p['closed_thr_only'] = (to - u05) / gap
    p['closed_ft_0.5'] = (p['ft_0.5'] - u05) / gap if p['ft_0.5'] is not None else None
    p['closed_ft_kthr'] = (p['ft_kthr'] - u05) / gap if p['ft_kthr'] is not None else None
    pairs.append(p)


def decide(diffs, planned):
    """diffs: list with None for missing / diverged; positive share over PLANNED pairs."""
    d = np.array([x for x in diffs if x is not None], float)
    if d.size == 0:
        return {'decision': 'no data', 'median_diff': None, 'share_pos_planned': 0.0, 'share_neg_planned': 0.0, 'n': 0}
    med = float(np.median(d))
    pos, neg = float((d > 0).sum() / planned), float((d < 0).sum() / planned)
    dec = 'better' if (med > 0 and pos >= 0.8) else 'worse' if (med < 0 and neg >= 0.8) else 'no clear difference'
    return {'decision': dec, 'median_diff': med, 'share_pos_planned': pos, 'share_neg_planned': neg, 'n': int(d.size)}


def q(ps, key):
    v = [p[key] for p in ps if p[key] is not None]
    return [float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))] if v else None


summary = {}
cells = sorted({p['cell'] for p in pairs})
ks = sorted({p['k'] for p in pairs})
for cell in cells:
    for k in ks:
        ps = [p for p in pairs if p['cell'] == cell and p['k'] == k]
        planned = len(ps)
        d1 = [p['ft_0.5'] - p['thr_only'] if p['ft_0.5'] is not None else None for p in ps]
        d2 = [p['ft_kthr'] - p['thr_only'] if p['ft_kthr'] is not None else None for p in ps]
        d3 = [p['ft_0.5'] - p['scratch_0.5'] if (p['ft_0.5'] is not None and p['scratch_0.5'] is not None) else None for p in ps]
        s = {'planned_pairs': planned, 'valid_pairs': sum(p['valid'] for p in ps),
             'gap_closed_thr_only': q(ps, 'closed_thr_only'), 'gap_closed_ft_0.5': q(ps, 'closed_ft_0.5'),
             'gap_closed_ft_kthr': q(ps, 'closed_ft_kthr'),
             'iou_median': {key: (float(np.median([p[key] for p in ps if p[key] is not None]))
                                  if any(p[key] is not None for p in ps) else None)
                            for key in ('base_0.5', 'thr_only', 'ft_0.5', 'ft_kthr', 'scratch_0.5', 'scratch_kthr', 'A_0.5')},
             'ft05_vs_thr_only': decide(d1, planned), 'ftk_vs_thr_only': decide(d2, planned), 'ft05_vs_scratch': decide(d3, planned)}
        summary[f'{cell}|k={k}'] = s
        g = s['gap_closed_ft_0.5']
        print(cell, 'k=%d' % k, 'closed thr %.2f ft %s ftk %s' % (
            s['gap_closed_thr_only'][0], '%.2f' % g[0] if g else 'NA',
            '%.2f' % s['gap_closed_ft_kthr'][0] if s['gap_closed_ft_kthr'] else 'NA'),
            '| ft vs thr', s['ft05_vs_thr_only']['decision'], '| ftk vs thr', s['ftk_vs_thr_only']['decision'],
            '| ft vs scratch', s['ft05_vs_scratch']['decision'], flush=True)
kbig = (4, pre['draws']['k16']['k'])
n_better = sum(all(summary.get(f'{c}|k={k}', {}).get('ft05_vs_thr_only', {}).get('decision') == 'better' for k in kbig)
               for c in cells)
reading = {'cells_ft_better_at_k4_and_k16': n_better,
           'statement': ('labelled blocks should be used for fine-tuning (k >= 4)' if n_better >= 4 else
                         'fine-tuning is not consistently better than threshold-only'),
           'cells_k_ft_worse_than_threshold_only': [key for key, v in summary.items() if v['ft05_vs_thr_only']['decision'] == 'worse'],
           'cells_k_scratch_not_worse_than_ft': [key for key, v in summary.items()
                                                 if v['ft05_vs_scratch']['decision'] in ('worse', 'no clear difference')]}
out = {'addendum_sha256': psha, 'missing_jobs': missing, 'diverged_jobs': diverged,
       'opened_without_result': sorted(opened - set(res_runs)), 'pairs': pairs, 'summary': summary, 'reading': reading}
Path('lx/ft/FT_STATS.json').write_text(json.dumps(out, indent=1))
print('READING', json.dumps(reading), '| missing', len(missing), 'diverged', len(diverged))
