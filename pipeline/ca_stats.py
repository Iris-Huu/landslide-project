"""Confirmatory test A statistics (rules in lx/CA_PREREG.json; Chinese reading in ca_rules.md). Checks provenance,
pairs the results, applies the frozen rules, writes lx/ca/CA_STATS.json and lx/ca/CA_REPORT.md."""
import json
from pathlib import Path

import numpy as np

import lx_common as L
from formal_stats import ap_oracle

D = 0.05
pre = json.loads(Path('lx/CA_PREREG.json').read_text())
assert pre['status'] == 'frozen'
psha = L.sha('lx/CA_PREREG.json')
for name, digest in {**pre['script_sha256'], **pre['dependency_sha256']}.items():
    assert L.sha(name) == digest, 'changed since the addendum: ' + name
jobs = json.loads(Path('lx/ca/jobs.json').read_text())
runs = {}
for p in Path('lx/ca/runs').glob('*.json'):
    r = json.loads(p.read_text())
    assert r['prereg_sha256'] == psha, 'run from another addendum: ' + p.stem
    for tag, hs in r.get('hist_sha256', {}).items():
        assert L.sha(Path('lx/ca/hist') / f'{p.stem}__{tag}.npz') == hs, 'histogram changed: ' + p.stem
    runs[p.stem] = r
opened = {}
if Path('lx/ca/opened').exists():
    opened = {p.stem: json.loads(p.read_text()) for p in Path('lx/ca/opened').glob('*.json')}
missing = sorted(set(jobs) - set(runs))
diverged = sorted(k for k, r in runs.items() if r.get('diverged'))
ftruns = {p.stem: json.loads(p.read_text()) for p in Path('lx/ft/runs').glob('*.json')}
SEEDS = (17, 42, 123, 1, 2)
CELLS = [('DL', 'B'), ('DL', 'C'), ('DL', 'D'), ('SF', 'B'), ('SF', 'D')]
NAME = {'DL': 'DeepLab', 'SF': 'SegFormer'}
refs = pre['references']


def val(jid, part='after', key='iou@0.5'):
    r = runs.get(jid)
    if r is None or r.get('diverged') or part not in r:
        return None
    return r[part].get(key)


def near(tag, u, s, d, key='iou'):
    r = ftruns.get(f'ft_{tag}_{u}_s{s}_k4d{d}')
    if r is None or r.get('diverged') or not r.get('test_opened'):
        return None
    if key == 'iou':
        return r['test_iou@0.5']
    return float(ap_oracle(np.load(Path('lx/ft/hist') / f'ft_{tag}_{u}_s{s}_k4d{d}.npz')['hist'].astype(np.int64))[0])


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


cells = {}
n_near, n_Abetter, n_small, n_tq, n_ap_up, n_adabn = 0, 0, 0, 0, 0, 0
for tag, u in CELLS:
    c = {}
    pairs = [(s, d) for s in SEEDS for d in range(3)]
    far_ = {(s, d): val(f'far_{tag}_{u}_s{s}_far_d{d}') for s, d in pairs}
    near_ = {(s, d): near(tag, u, s, d) for s, d in pairs}
    Afar_ = {(s, d): val(f'Afar_{tag}_s{s}_far_d{d}') for s, d in pairs}
    # rule 1
    dl = [near_[k] - far_[k] for k in pairs if near_[k] is not None and far_[k] is not None]
    m1 = med(dl)
    c['rule1'] = {'median_near_minus_far': m1, 'share_pos_planned': sum(x > 0 for x in dl) / len(pairs), 'n': len(dl),
                  'near_better': m1 is not None and m1 >= D, 'median_near': med(near_.values()),
                  'median_far': med(far_.values()),
                  'median_near_ap': med([near(tag, u, s, d, 'ap') for s, d in pairs]),
                  'median_far_ap': med([val(f'far_{tag}_{u}_s{s}_far_d{d}', key='ap') for s, d in pairs]),
                  'median_far_pred_true': med([val(f'far_{tag}_{u}_s{s}_far_d{d}', key='pred_true@0.5') for s, d in pairs])}
    n_near += c['rule1']['near_better']
    # rule 2
    c['rule2'] = decide([Afar_[k] - far_[k] if (Afar_[k] is not None and far_[k] is not None) else None for k in pairs],
                        len(pairs))
    c['rule2']['median_A_far'] = med(Afar_.values())
    c['rule2']['median_A_0.5'] = refs['A_iou05'][tag]['median']
    n_Abetter += c['rule2']['decision'] == 'A better'
    n_small += c['rule2']['decision'] == 'small difference'
    # rule 3
    b = refs['base_iou05'][f'{tag}:{u}']
    tq = med([val(f'tentq_{tag}_{u}_s{s}', 'after', 'iou@kthr') for s in SEEDS])
    bq = med([val(f'tentq_{tag}_{u}_s{s}', 'base_eval', 'iou@kthr') for s in SEEDS])
    ap_after = med([val(f'tentq_{tag}_{u}_s{s}', 'after', 'ap') for s in SEEDS])
    ap_base = refs['base_ap'][f'{tag}:{u}']['median']
    c['rule3'] = {'base_0.5': b['median'], 'target': b['target'], 'tent_quantile': tq, 'base_quantile': bq,
                  'reached': tq is not None and tq >= b['target'], 'ap_base': ap_base, 'ap_after': ap_after,
                  'ap_up': ap_after is not None and ap_after > ap_base,
                  'pred_true_after': med([val(f'tentq_{tag}_{u}_s{s}', 'after', 'pred_true@kthr') for s in SEEDS])}
    n_tq += c['rule3']['reached']
    n_ap_up += c['rule3']['ap_up']
    # rule 4
    if tag == 'DL':
        imp = [val(f'far_{tag}_{u}_s{s}_far_d{d}', 'after_adabn') - far_[(s, d)] for s, d in pairs
               if val(f'far_{tag}_{u}_s{s}_far_d{d}', 'after_adabn') is not None and far_[(s, d)] is not None]
        m4 = med(imp)
        c['rule4'] = {'median_improvement': m4, 'useful': m4 is not None and m4 >= D,
                      'median_far_adabn': med([val(f'far_{tag}_{u}_s{s}_far_d{d}', 'after_adabn') for s, d in pairs])}
        n_adabn += c['rule4']['useful']
    cells[f'{tag}:{u}'] = c
reading = {
    'rule1_cells_near_better': n_near, 'rule1_holds': n_near >= 4,
    'rule2_cells_A_better': n_Abetter, 'rule2_cells_small_difference': n_small,
    'rule2_statement': ('with far labels the training source matters again' if n_Abetter >= 4 else
                        'the training source matters little even with far labels' if n_small >= 4 else 'per cell'),
    'rule3_cells_reached': n_tq, 'rule3_holds': n_tq >= 3, 'rule3_cells_ap_up': n_ap_up,
    'rule4_DL_cells_useful': n_adabn, 'rule4_holds': n_adabn >= 2}
times = sorted(o['opened_utc'] for o in opened.values())
access = {'n_opened': len(opened), 'first_opened_utc': times[0] if times else None,
          'last_opened_utc': times[-1] if times else None, 'opened_without_result': sorted(set(opened) - set(runs))}
out = {'addendum_sha256': psha, 'missing_jobs': missing, 'diverged_jobs': diverged, 'access': access, 'cells': cells,
       'reading': reading}
Path('lx/ca/CA_STATS.json').write_text(json.dumps(out, indent=1))


def f(x, sign=False):
    return '—' if x is None else (('%+.1f' if sign else '%.1f') % (100 * x))


R = ['# 确认测试A结果（Longxi测试带第四次使用）', '',
     '任务%d个，完成%d个，缺失%d个，发散%d个；测试带打开%d次（%s 至 %s UTC），有标记无结果%d个。' % (
         len(jobs), len(runs), len(missing), len(diverged), access['n_opened'], access['first_opened_utc'],
         access['last_opened_utc'], len(access['opened_without_result'])), '',
     'IoU单位为个百分点，取5个种子×3次抽样（或5个种子）的中位数。', '',
     '## 1 标注位置（近处为第二步k=4续训，远处为本次）', '',
     '| 单元 | 近处续训 | 远处续训 | 配对差中位数 | 正配对比例 | 近处AP | 远处AP |', '| --- | --- | --- | --- | --- | --- | --- |']
for k, c in cells.items():
    t, u = k.split(':'); r1 = c['rule1']
    R.append('| %s %s | %s | %s | %s | %d%% | %s | %s |' % (
        NAME[t], u, f(r1['median_near']), f(r1['median_far']), f(r1['median_near_minus_far'], True),
        round(100 * r1['share_pos_planned']), '—' if r1['median_near_ap'] is None else '%.2f' % r1['median_near_ap'],
        '—' if r1['median_far_ap'] is None else '%.2f' % r1['median_far_ap']))
R += ['', '读法：%d个单元配对差中位数≥5个点（门槛：至少4个）→ %s。' % (n_near, '成立' if n_near >= 4 else '不成立'), '',
      '## 2 公平参照：A用同样远处块续训', '', '| 单元 | 离线远处续训 | A远处续训 | 配对差中位数 | 判定 |',
      '| --- | --- | --- | --- | --- |']
for k, c in cells.items():
    t, u = k.split(':'); r2 = c['rule2']
    R.append('| %s %s | %s | %s | %s | %s |' % (NAME[t], u, f(c['rule1']['median_far']), f(r2['median_A_far']),
                                               f(r2['median_diff'], True), r2['decision']))
R += ['', '读法：“A更好”%d个单元、“相差很小”%d个单元 → %s。' % (n_Abetter, n_small, reading['rule2_statement']), '',
      '## 3 完全不用标注：部署区TENT加先验分位阈值', '',
      '| 单元 | 原模型0.5 | 只取分位阈值 | TENT加分位阈值 | 目标 | AP（原→后） |', '| --- | --- | --- | --- | --- | --- |']
for k, c in cells.items():
    t, u = k.split(':'); r3 = c['rule3']
    R.append('| %s %s | %s | %s | %s | %s | %.2f→%s |' % (
        NAME[t], u, f(r3['base_0.5']), f(r3['base_quantile']), f(r3['tent_quantile']), f(r3['target']), r3['ap_base'],
        '—' if r3['ap_after'] is None else '%.2f' % r3['ap_after']))
R += ['', '读法：%d个单元达到目标（门槛：至少3个）→ %s；AP上升%d个单元。' % (n_tq, '成立' if n_tq >= 3 else '不成立', n_ap_up), '',
      '## 4 DeepLab远处续训后做AdaBN', '', '| 单元 | 远处续训 | 加AdaBN | 配对提升中位数 |', '| --- | --- | --- | --- |']
for k, c in cells.items():
    if 'rule4' in c:
        t, u = k.split(':'); r4 = c['rule4']
        R.append('| %s %s | %s | %s | %s |' % (NAME[t], u, f(c['rule1']['median_far']), f(r4['median_far_adabn']),
                                              f(r4['median_improvement'], True)))
R += ['', '读法：%d个DeepLab单元提升≥5个点（门槛：至少2个）→ %s。' % (n_adabn, '有用' if n_adabn >= 2 else '不成立')]
Path('lx/ca/CA_REPORT.md').write_text('\n'.join(R) + '\n', encoding='utf-8')
print('\n'.join(R))
print('READING', json.dumps(reading))
