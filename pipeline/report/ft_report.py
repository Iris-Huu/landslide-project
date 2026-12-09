"""Step-2 report: reads lx/ft/FT_STATS.json (written by ft_stats.py) and prints Chinese markdown tables.
Gap closed here = (IoU_method(u) - IoU_0.5(u)) / (IoU_0.5(A) - IoU_0.5(u)), A fixed at 0.5 (as preregistered in the
addendum); it is not the cell metric R of the main preregistration, where A is re-thresholded by the same rule.
usage: python ft_report.py <FT_STATS.json> > report.md"""
import json
import sys


def pct(v, p):
    """Percentile with linear interpolation (same as numpy's default), so the report needs no numpy."""
    s = sorted(v)
    pos = (len(s) - 1) * p / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


class np:  # minimal stand-in for the two numpy calls used below
    median = staticmethod(lambda v: pct(v, 50))
    percentile = staticmethod(pct)


st = json.load(open(sys.argv[1], encoding='utf-8'))
pairs = st['pairs']
CELLS = ['DL:B', 'DL:C', 'DL:D', 'SF:B', 'SF:D']
NAME = {'DL:B': 'DeepLab B', 'DL:C': 'DeepLab C', 'DL:D': 'DeepLab D', 'SF:B': 'SegFormer B', 'SF:D': 'SegFormer D'}
DEC = {'better': '更好', 'worse': '更差', 'no clear difference': '无明确差异', 'no data': '无数据'}


def q(v):
    v = [x for x in v if x is not None]
    if not v:
        return '—'
    return '%.2f（%.2f～%.2f）' % (np.median(v), np.percentile(v, 10), np.percentile(v, 90))


def dec(d):
    if d['median_diff'] is None:
        return DEC[d['decision']]
    return '%s（%+.1f，正%d%%）' % (DEC[d['decision']], 100 * d['median_diff'], round(100 * d['share_pos_planned']))


print('缺失任务：%d；发散任务：%d；打开测试却无结果：%d' % (len(st['missing_jobs']), len(st['diverged_jobs']),
                                                    len(st['opened_without_result'])))
print()
print('| 单元 | k | 只定阈值 | 续训（0.5） | 续训（k块阈值） | 只用k块从头训（0.5） | 续训对只定阈值 | 续训（k块阈值）对只定阈值 | 续训对从头训 |')
print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
for c in CELLS:
    for k in (1, 4, 16):
        ps = [p for p in pairs if p['cell'] == c and p['k'] == k]
        if not ps:
            continue
        s = st['summary']['%s|k=%d' % (c, k)]
        scr = [((p['scratch_0.5'] - p['base_0.5']) / p['gap_cell']) if p['scratch_0.5'] is not None else None for p in ps]
        print('| %s | %d | %s | %s | %s | %s | %s | %s | %s |' % (
            NAME[c], k, q([p['closed_thr_only'] for p in ps]), q([p['closed_ft_0.5'] for p in ps]),
            q([p['closed_ft_kthr'] for p in ps]), q(scr), dec(s['ft05_vs_thr_only']), dec(s['ftk_vs_thr_only']),
            dec(s['ft05_vs_scratch'])))
print()
print('| 单元 | k | IoU中位数：离线0.5 | 只定阈值 | 续训0.5 | 续训k块阈值 | 从头训0.5 | A（0.5） |')
print('| --- | --- | --- | --- | --- | --- | --- | --- |')
for c in CELLS:
    for k in (1, 4, 16):
        key = '%s|k=%d' % (c, k)
        if key not in st['summary']:
            continue
        m = st['summary'][key]['iou_median']
        f = lambda x: '—' if x is None else '%.1f' % (100 * x)
        print('| %s | %d | %s | %s | %s | %s | %s | %s |' % (NAME[c], k, f(m['base_0.5']), f(m['thr_only']), f(m['ft_0.5']),
                                                         f(m['ft_kthr']), f(m['scratch_0.5']), f(m['A_0.5'])))
print()
print('READING', json.dumps(st['reading'], ensure_ascii=False))
