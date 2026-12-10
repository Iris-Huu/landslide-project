"""Confirmatory test B statistics (rules in formal/CB_PREREG.json; Chinese reading in cb_rules.md). Checks provenance,
computes the threshold-only baseline from the stored histograms, applies the frozen rules and writes
formal/cb/CB_STATS.json and formal/cb/CB_REPORT.md."""
import json
from pathlib import Path

import numpy as np

import lx_common as L
import mp_common as M
from formal_stats import Z0, ap_oracle, counts, iou, load

D = 0.05
pre = json.loads(Path('formal/CB_PREREG.json').read_text())
assert pre['status'] == 'frozen'
psha = L.sha('formal/CB_PREREG.json')
for name, digest in {**pre['script_sha256'], **pre['dependency_sha256']}.items():
    assert L.sha(name) == digest, 'changed since the addendum: ' + name
jobs = json.loads(Path('formal/cb/jobs.json').read_text())
runs = {}
for p in Path('formal/cb/runs').glob('*.json'):
    r = json.loads(p.read_text())
    assert r['prereg_sha256'] == psha, 'run from another addendum: ' + p.stem
    if r.get('band_opened'):
        assert L.sha(Path('formal/cb/hist') / f'{p.stem}.npz') == r['hist_sha256'], 'histogram changed: ' + p.stem
    runs[p.stem] = r
opened = {}
if Path('formal/cb/opened').exists():
    opened = {p.stem: json.loads(p.read_text()) for p in Path('formal/cb/opened').glob('*.json')}
missing = sorted(set(jobs) - set(runs))
diverged = sorted(k for k, r in runs.items() if r.get('diverged'))
SEEDS = {'DL': (17, 42, 123, 1, 2), 'SF': (17, 42, 123)}
FAM = {'DL': 'E2_DL', 'SF': 'E2_SF'}
NAME = {'DL': 'DeepLab D', 'SF': 'SegFormer D'}


def val(jid, key='iou@0.5'):
    r = runs.get(jid)
    if r is None or r.get('diverged') or 'after' not in r:
        return None
    return r['after'].get(key)


def test_iou_at(mid, k):
    _, h = load('formal/test', mid, 'orig')
    tp, fp, fn = counts(h, k)
    return float(iou(tp.sum(), fp.sum(), fn.sum()))


def thr_only(mid, blocks):
    vids, vh = load('formal/valdry3', mid, 'orig')
    sel = np.zeros(len(vids), bool)
    for by, bx in blocks:
        sel |= (vids[:, 1] == by) & (vids[:, 2] == bx)
    assert sel.sum() == len(blocks), (mid, blocks)
    kt, thr = M.pick_bin(vh[sel].sum(0).astype(np.int64))
    return test_iou_at(mid, kt), thr


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def decide(diffs, planned):
    d = np.array([x for x in diffs if x is not None], float)
    if d.size == 0:
        return {'decision': 'no data', 'median_diff': None, 'n': 0}
    m = float(np.median(d))
    pos, neg, within = (float((d > 0).sum() / planned), float((d < 0).sum() / planned),
                        float((np.abs(d) < D).sum() / planned))
    if m >= D and pos >= 0.8:
        dec = 'A better'
    elif m <= -D and neg >= 0.8:
        dec = 'off-target better'
    elif abs(m) < D and within >= 0.8:
        dec = 'small difference'
    else:
        dec = 'unclear'
    return {'decision': dec, 'median_diff': m, 'share_pos_planned': pos, 'share_neg_planned': neg,
            'share_within_planned': within, 'n': int(d.size)}


cells, n1, n2, n3 = {}, 0, 0, 0
for tag in ('DL', 'SF'):
    pairs = [(s, d) for s in SEEDS[tag] for d in range(3)]
    planned = len(pairs)
    near = {(s, d): val(f'near_{tag}_D_s{s}_d{d}') for s, d in pairs}
    far = {(s, d): val(f'far_{tag}_D_s{s}_d{d}') for s, d in pairs}
    Anear = {(s, d): val(f'Anear_{tag}_s{s}_d{d}') for s, d in pairs}
    thr = {(s, d): thr_only(f'{FAM[tag]}_D_s{s}', pre['draws'][f'near_d{d}']['blocks'])[0] for s, d in pairs}
    base05 = med([test_iou_at(f'{FAM[tag]}_D_s{s}', Z0) for s in SEEDS[tag]])
    A05 = med([test_iou_at(f'{FAM[tag]}_A_s{s}', Z0) for s in SEEDS[tag]])
    d1 = [near[k] - thr[k] if near[k] is not None else None for k in pairs]
    dd1 = np.array([x for x in d1 if x is not None], float)
    r1 = {'median_diff': med(d1), 'share_pos_planned': float((dd1 > 0).sum() / planned) if dd1.size else 0.0}
    r1['ft_better'] = r1['median_diff'] is not None and r1['median_diff'] > 0 and r1['share_pos_planned'] >= 0.8
    r2 = decide([Anear[k] - near[k] if (Anear[k] is not None and near[k] is not None) else None for k in pairs], planned)
    d3 = [near[k] - far[k] if (near[k] is not None and far[k] is not None) else None for k in pairs]
    r3 = {'median_diff': med(d3), 'share_pos_planned': sum(x > 0 for x in d3 if x is not None) / planned}
    r3['near_better'] = r3['median_diff'] is not None and r3['median_diff'] >= D
    n1 += r1['ft_better']; n2 += r2['decision'] == 'small difference'; n3 += r3['near_better']
    cells[tag] = {'planned_pairs': planned, 'base_0.5': base05, 'A_0.5': A05, 'median_near_ft': med(near.values()),
                  'median_far_ft': med(far.values()), 'median_A_near_ft': med(Anear.values()),
                  'median_thr_only': med(thr.values()),
                  'median_near_ap': med([val(f'near_{tag}_D_s{s}_d{d}', 'ap') for s, d in pairs]),
                  'median_far_ap': med([val(f'far_{tag}_D_s{s}_d{d}', 'ap') for s, d in pairs]),
                  'median_base_ap': med([float(ap_oracle(load('formal/test', f'{FAM[tag]}_D_s{s}', 'orig')[1])[0])
                                         for s in SEEDS[tag]]),
                  'median_near_pred_true': med([val(f'near_{tag}_D_s{s}_d{d}', 'pred_true@0.5') for s, d in pairs]),
                  'rule1': r1, 'rule2': r2, 'rule3': r3}


def word(n):
    return '复现' if n == 2 else ('部分复现' if n == 1 else '未复现')


reading = {'rule1_cells': n1, 'rule1': word(n1), 'rule2_cells_small_difference': n2, 'rule2': word(n2),
           'rule3_cells': n3, 'rule3': word(n3)}
times = sorted(o['opened_utc'] for o in opened.values())
access = {'n_opened': len(opened), 'first_opened_utc': times[0] if times else None,
          'last_opened_utc': times[-1] if times else None, 'opened_without_result': sorted(set(opened) - set(runs))}
Path('formal/cb/CB_STATS.json').write_text(json.dumps({'addendum_sha256': psha, 'missing_jobs': missing,
                                                       'diverged_jobs': diverged, 'access': access, 'cells': cells,
                                                       'reading': reading}, indent=1))


def f(x, sign=False):
    return '—' if x is None else (('%+.1f' if sign else '%.1f') % (100 * x))


R = ['# 确认测试B结果（Moxitaidi测试区第二次使用）', '',
     '任务%d个，完成%d个，缺失%d个，发散%d个；测试图块打开%d次（%s 至 %s UTC），有标记无结果%d个。' % (
         len(jobs), len(runs), len(missing), len(diverged), access['n_opened'], access['first_opened_utc'],
         access['last_opened_utc'], len(access['opened_without_result'])), '',
     'IoU单位为个百分点，取种子×抽样的中位数（DeepLab 5×3，SegFormer 3×3）。', '',
     '| 单元 | 原模型0.5 | 只定阈值 | 近处续训 | A近处续训 | 远处续训 | A（未续训） | AP（原→近处续训） |',
     '| --- | --- | --- | --- | --- | --- | --- | --- |']
for tag, c in cells.items():
    R.append('| %s | %s | %s | %s | %s | %s | %s | %.2f→%s |' % (
        NAME[tag], f(c['base_0.5']), f(c['median_thr_only']), f(c['median_near_ft']), f(c['median_A_near_ft']),
        f(c['median_far_ft']), f(c['A_0.5']), c['median_base_ap'],
        '—' if c['median_near_ap'] is None else '%.2f' % c['median_near_ap']))
R += ['', '| 单元 | 1 续训−只定阈值 | 2 A近处续训−近处续训 | 3 近处−远处 |', '| --- | --- | --- | --- |']
for tag, c in cells.items():
    R.append('| %s | %s（正配对%d%%） | %s（%s） | %s（正配对%d%%） |' % (
        NAME[tag], f(c['rule1']['median_diff'], True), round(100 * c['rule1']['share_pos_planned']),
        f(c['rule2']['median_diff'], True), c['rule2']['decision'], f(c['rule3']['median_diff'], True),
        round(100 * c['rule3']['share_pos_planned'])))
R += ['', '读法：第1条%s（%d个单元续训更好）；第2条%s（%d个单元相差很小）；第3条%s（%d个单元近处好于远处）。' % (
    reading['rule1'], n1, reading['rule2'], n2, reading['rule3'], n3)]
Path('formal/cb/CB_REPORT.md').write_text('\n'.join(R) + '\n', encoding='utf-8')
print('\n'.join(R))
print('READING', json.dumps(reading, ensure_ascii=False))
