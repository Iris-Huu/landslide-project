"""Step-2b report: reads lx/fta/FTA_STATS.json (written by fta_stats.py) and prints Chinese markdown tables.
d = IoU(A fine-tuned on the same k blocks) - IoU(off-target model fine-tuned on those blocks), both at 0.5.
usage: python fta_report.py <FTA_STATS.json> > report.md"""
import json
import sys

st = json.load(open(sys.argv[1], encoding='utf-8'))
CELLS = ['DL:B', 'DL:C', 'DL:D', 'SF:B', 'SF:D']
NAME = {'DL:B': 'DeepLab B', 'DL:C': 'DeepLab C', 'DL:D': 'DeepLab D', 'SF:B': 'SegFormer B', 'SF:D': 'SegFormer D'}
DEC = {'A better': 'A更好', 'small difference': '相差很小', 'off-target better': '离线更好', 'unclear': '不确定',
       'no data': '无数据'}


def f(x, scale=100, fmt='%.1f'):
    return '—' if x is None else fmt % (scale * x)


def dec(d):
    if d['median_diff'] is None:
        return DEC[d['decision']]
    return '%s（%+.1f；%.1f～%.1f；±5内%d%%）' % (DEC[d['decision']], 100 * d['median_diff'], 100 * d['p10'], 100 * d['p90'],
                                         round(100 * d['share_within_planned']))


print('缺失任务：%d；发散任务：%d；打开测试却无结果：%d' % (len(st['missing_jobs']), len(st['diverged_jobs']),
                                                    len(st['opened_without_result'])))
print()
print('| 单元 | k | 离线续训 | A续训 | 差d（中位数；10%～90%；±5点内比例） | k块阈值下的判定 |')
print('| --- | --- | --- | --- | --- | --- |')
for c in CELLS:
    for k in (1, 4, 16):
        s = st['summary'].get('%s|k=%d' % (c, k))
        if not s:
            continue
        m = s['median']
        print('| %s | %d | %s | %s | %s | %s |' % (NAME[c], k, f(m['u_ft_0.5']), f(m['A_ft_0.5']), dec(s['A_vs_u_0.5']),
                                                DEC[s['A_vs_u_kthr']['decision']]))
print()
print('| 单元 | k | AP：离线续训 | AP：A续训 | AP：A原模型 | A续训−A原模型（0.5） | A续训−A只定阈值 | A续训−只用k块从头训 | A续训预测／真实 |')
print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
for c in CELLS:
    for k in (1, 4, 16):
        s = st['summary'].get('%s|k=%d' % (c, k))
        if not s:
            continue
        m = s['median']
        print('| %s | %d | %s | %s | %s | %s | %s | %s | %s |' % (
            NAME[c], k, f(m['u_ft_ap'], 1, '%.3f'), f(m['A_ft_ap'], 1, '%.3f'), f(m['A_ap'], 1, '%.3f'),
            f(s['A_ft_minus_A_0.5'], 100, '%+.1f'), f(s['A_ft_minus_A_thr_only'], 100, '%+.1f'),
            f(s['A_ft_minus_scratch'], 100, '%+.1f'), f(m['A_ft_pred_true'], 1, '%.2f')))
print()
print('READING', json.dumps(st['reading'], ensure_ascii=False))
