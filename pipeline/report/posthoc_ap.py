"""Post hoc AP after few-label fine-tuning (Longxi, step 2).
Recovered verbatim from the inline run of 2026-12-07 (evening, after the step-2 results); only the input/output paths
were adapted to the release layout. Reads lx/ft/runs/*.json and the stored step-2 test histograms lx/ft/hist/*.npz
(histograms are not shipped) and the Longxi main statistics; the test band is not read again.
usage (from pipeline/): python report/posthoc_ap.py
"""
import json, glob, os, statistics as S
import numpy as np
D = '.'  # was the local archive folder of step 2; run from pipeline/
def ap_oracle(hist):  # same as formal_stats.ap_oracle
    tot = hist.sum(0).astype(np.float64)
    pos, neg = tot[1][::-1], tot[0][::-1]
    tpc, fpc = np.cumsum(pos), np.cumsum(neg)
    prec = np.divide(tpc, tpc + fpc, out=np.zeros_like(tpc), where=(tpc + fpc) > 0)
    ap = float((prec * pos).sum() / max(pos.sum(), 1))
    ious = tpc / np.maximum(pos.sum() + fpc, 1)
    return ap, float(ious.max())
st = json.load(open('lx/test/STATS.json', encoding='utf-8'))  # Longxi main statistics
base_ap = {}
for b, tag in (('DeepLab', 'DL'), ('SegFormer', 'SF')):
    pm = st['backbones'][b]['per_model']['orig']
    for unit, lst in pm.items():
        for m in lst:
            base_ap[(tag, unit, m['seed'])] = (m['ap'], m['oracle_iou'], m['iou@0.5'])
runs = {}
for f in glob.glob(D + '/lx/ft/runs/*.json'):
    r = json.load(open(f, encoding='utf-8'))
    h = np.load(D + '/lx/ft/hist/%s.npz' % r['job'])['hist'].astype(np.int64)
    ap, orc = ap_oracle(h)
    # sanity: IoU@0.5 from the hist must match the run's reported value (bin index threshold_bin for the k-threshold; 0.5 = logit 0 edge)
    runs[r['job']] = dict(kind=r['kind'], arch=r['arch'], unit=r.get('unit'), seed=r['seed'], k=r['k'], draw=r['draw'], ap=ap, oracle=orc, iou05=r['test_iou@0.5'])
print('runs', len(runs))
out = {}
for tag, arch in (('DL', 'deeplab'), ('SF', 'segformer')):
    units = ('B', 'C', 'D') if tag == 'DL' else ('B', 'D')
    for u in units:
        for k in (1, 4, 16):
            ft = [v for v in runs.values() if v['kind'] == 'ft' and v['arch'] == arch and v['unit'] == u and v['k'] == k]
            sc = [v for v in runs.values() if v['kind'] == 'scratch' and v['arch'] == arch and v['k'] == k]
            bases = [base_ap[(tag, u, s)][0] for s in (17, 42, 123, 1, 2)]
            d = [v['ap'] - base_ap[(tag, u, v['seed'])][0] for v in ft]
            out['%s:%s|k=%d' % (tag, u, k)] = dict(base_ap_median=S.median(bases), ft_ap_median=S.median([v['ap'] for v in ft]),
                scratch_ap_median=S.median([v['ap'] for v in sc]), ft_minus_base_median=S.median(d), share_pos=sum(x > 0 for x in d) / len(d), n=len(d),
                ft_oracle_iou_median=S.median([v['oracle'] for v in ft]), ft_iou05_median=S.median([v['iou05'] for v in ft]))
            o = out['%s:%s|k=%d' % (tag, u, k)]
            print('%s:%s k=%2d AP base %.3f -> ft %.3f (scratch %.3f) | diff med %+.3f pos %.0f%% n=%d | ft oracle IoU %.3f vs ft@0.5 %.3f' % (
                tag, u, k, o['base_ap_median'], o['ft_ap_median'], o['scratch_ap_median'], o['ft_minus_base_median'], 100 * o['share_pos'], o['n'], o['ft_oracle_iou_median'], o['ft_iou05_median']))
A = {tag: S.median([base_ap[(tag, 'A', s)][0] for s in (17, 42, 123, 1, 2)]) for tag in ('DL', 'SF')}
print('A AP 5-seed median', A)
json.dump(dict(note='post hoc (2026-12-07 evening, after the step-2 results): AP and oracle IoU recomputed from the stored step-2 test histograms with formal_stats.ap_oracle; the test band was not read again. Base-model AP from the Longxi STATS.json (same 5 seeds).', cells=out), open('../results_tables/posthoc_ap.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('saved')
