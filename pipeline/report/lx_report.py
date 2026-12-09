"""Longxi replication: STATS.json -> Markdown tables (Chinese), same layout as formal_report.py plus the alarm and the
label-budget tables.  usage: python lx_report.py STATS.json > tables_longxi.md"""
import json
import sys

import numpy as np

UNITS = 'ABCD'
RULE_NAMES = {'0.5': '0.5', 'val': '验证集定阈值', 'quantile': '分位阈值', 'loc': 'LOC',
              'quantile_x0.5': '分位阈值（源域比例×0.5）', 'quantile_x2': '分位阈值（源域比例×2）', 'prior': '已知先验（诊断）'}


def pct(x):
    return f'{100 * x:.1f}'


def ci(c):
    return f'［{100 * c[0]:+.1f}，{100 * c[1]:+.1f}］'


def main():
    S = json.load(open(sys.argv[1], encoding='utf-8'))
    out = [f"站点：Longxi；H1判定：{S['H1']['decision']}；纳入的骨干：{'、'.join(S['H1']['included_backbones']) or '无'}",
           f"测试区真实阳性比例：{100 * S['test_positive_fraction']:.1f}%；空间块数 {S['n_blocks']}；验证集拼图阳性比例 "
           f"{100 * (S['target_prevalence_val_mosaic'] or 0):.1f}%\n"]
    out.append('| 骨干 | 单元 | 种子数 | IoU@0.5（%） | 验证集定阈值（%） | 分位阈值（%） | LOC（%） | AP | 0.5阈值下预测阳性 |')
    out.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for name, b in S['backbones'].items():
        per = b['per_model']['orig']
        for u in UNITS:
            ms = per[u]
            row = [name, u, str(len(ms))]
            for r in ('0.5', 'val', 'quantile', 'loc'):
                m, sd = b['rules'][r]['unit_mean_iou'][u], b['rules'][r]['unit_seed_sd'][u]
                row.append(f'{pct(m)}±{100 * sd:.1f}' if sd is not None else pct(m))
            row.append(f"{np.mean([x['ap'] for x in ms]):.3f}")
            row.append(f"{100 * np.mean([x['pred_pos@0.5'] for x in ms]):.1f}%")
            out.append('| ' + ' | '.join(row) + ' |')
    out.append('\n| 骨干 | 阈值规则 | B−A | D−C | C−A | D−B | D单元偏差 |')
    out.append('| --- | --- | --- | --- | --- | --- | --- |')
    for name, b in S['backbones'].items():
        for r in b['rules']:
            c = b['rules'][r]
            cells = [f"{100 * c[e]['estimate']:+.1f} {ci(c[e]['ci_composite'])}" for e in ('B-A', 'D-C', 'C-A', 'D-B', 'deficit')]
            out.append(f'| {name} | {RULE_NAMES[r]} | ' + ' | '.join(cells) + ' |')
    out.append('\n区间为“块自助方差＋种子方差÷种子数”合成的95% t区间，单位为百分点。\n')
    out.append('| 骨干 | 阈值规则 | 0.5下偏差 | 规则下偏差 | 收回率R | R的区间 | 过校正 | ΔA | ΔB | ΔC | ΔD | D占偏差变化 |')
    out.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for name, b in S['backbones'].items():
        for r, v in b['recovery'].items():
            d = v['delta_units']
            out.append(f"| {name} | {RULE_NAMES[r]} | {100 * v['deficit_0.5']:+.1f} | {100 * v['deficit_rule']:+.1f} | {v['R']:.2f} | "
                       f"［{v['R_ci_joint_bootstrap'][0]:.2f}，{v['R_ci_joint_bootstrap'][1]:.2f}］ | {'是' if v['overcorrection'] else '否'} | "
                       + ' | '.join(f'{100 * d[u]:+.1f}' for u in UNITS) + f" | {v['D_share_of_deficit_change']:.2f} |")
    for r in ('0.5', 'val'):
        cb = S[f'cross_backbone_deficit_{r}']
        out.append(f"\n跨骨干（D单元偏差，{RULE_NAMES[r]}）：同号={cb['same_sign']}，区间不含0的骨干数={cb['n_intervals_excluding_0']}，"
                   f"写成主结论={cb['main_conclusion']}")
    out.append('\n| 骨干 | 0.5下D单元偏差为负且区间不含0 | R（验证集定阈值） | R（LOC） | LOC收回少于验证集定阈值 |')
    out.append('| --- | --- | --- | --- | --- |')
    for name, v in S['replication'].items():
        out.append(f"| {name} | {'是' if v['deficit_0.5_negative_and_excludes_0'] else '否'} | {v['R_val']:.2f} | {v['R_loc']:.2f} | "
                   f"{'是' if v['loc_recovers_less_than_val'] else '否'} |")
    a = S['alarm']
    out.append(f"\n无标签预警：模型{a['n_models']}个，预警{a['n_alarm']}次，测试塌陷{a['n_collapsed']}个，命中{a['hits']}，误报"
               f"{a['false_alarms']}，漏报{a['misses']}；精确率{a['precision']:.2f}，召回率{a['recall']:.2f}，Spearman {a['spearman']:.2f}；"
               f"判定：{a['useful']}\n")
    out.append('| 骨干 | 单元 | 预警比值（均值） | 预警次数 | 测试塌陷数 |')
    out.append('| --- | --- | --- | --- | --- |')
    for name in S['backbones']:
        for u in UNITS:
            ms = [m for m in a['models'] if m['backbone'] == name and m['unit'] == u]
            out.append(f"| {name} | {u} | {np.mean([m['ratio'] for m in ms]):.2f} | {sum(m['alarm'] for m in ms)}/{len(ms)} | "
                       f"{sum(m['collapsed'] for m in ms)}/{len(ms)} |")
    pc = S.get('primary_claim', {})
    out.append(f"\n主要结论（按单元收回）：{pc.get('result')}；合格单元：{'、'.join(pc.get('eligible_cells', [])) or '无'}\n")
    out.append('| 骨干:塌陷单元 | 0.5下与A之差［区间］ | R（验证集定阈值） | R的区间 | 自身变化占比 | R（分位） | R（LOC） | R（已知先验） | LOC少于验证集 | 判定 |')
    out.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for key, v in S.get('cell_recovery', {}).items():
        g = f"{100 * v['gap_to_A_0.5']:+.1f} {ci(v['gap_ci_composite'])}"
        if not v['eligible']:
            out.append(f"| {key} | {g} | — | — | — | — | — | — | — | {v['decision']} |")
            continue
        r = v['recovery']
        out.append(f"| {key} | {g} | {r['val']['R']:.2f} | ［{r['val']['R_ci_joint_bootstrap'][0]:.2f}，"
                   f"{r['val']['R_ci_joint_bootstrap'][1]:.2f}］ | {r['val']['own_change_share']:.2f} | {r['quantile']['R']:.2f} | "
                   f"{r['loc']['R']:.2f} | {r.get('prior', {}).get('R', float('nan')):.2f} | "
                   f"{'是' if v['loc_recovers_less_than_val'] else '否'}{'（val阈值低于LOC下限）' if v.get('val_threshold_below_loc_clamp') else ''} | {v['decision']} |")
    lb = S['label_budget']
    out.append(f"\n标签预算（合并后验证块{lb['n_val_blocks_merged']}个，其中有阳性的{lb['blocks_with_positives']}个，每个k抽500次，"
               f"无阳性重抽次数{lb['redraws_without_positives']}）：R的中位数［10%，90%］，R≥0.5的比例\n")
    for name, v in lb['k'].items():
        for t, byk in v['by_target'].items():
            out.append(f"- {name}，对象 {t}（预登记验证集定阈值的R为{v['R_val_rule'][t]:.2f}）：" +
                       '；'.join(f"k={k} {x['R_median']:.2f}［{x['R_p10']:.2f}，{x['R_p90']:.2f}］，{x['P_R_ge_0.5']:.2f}"
                                for k, x in byk.items()))
    out.append('\n| 骨干 | 设定 | 块数 | 0.5下D单元偏差 | 验证集定阈值下D单元偏差 | R（验证集定阈值） |')
    out.append('| --- | --- | --- | --- | --- | --- |')
    for name, b in S['backbones'].items():
        main_d, main_v = b['rules']['0.5']['deficit'], b['rules']['val']['deficit']
        out.append(f"| {name} | 主分析（833像素） | {S['n_blocks']} | {100 * main_d['estimate']:+.1f} {ci(main_d['ci_composite'])} | "
                   f"{100 * main_v['estimate']:+.1f} {ci(main_v['ci_composite'])} | {b['recovery']['val']['R']:.2f} |")
        for bs, d in b['sensitivity']['block_size'].items():
            out.append(f"| {name} | {bs}像素块 | {d['0.5']['n_blocks']} | {100 * d['0.5']['estimate']:+.1f} {ci(d['0.5']['ci_composite'])} | "
                       f"{100 * d['val']['estimate']:+.1f} {ci(d['val']['ci_composite'])} | — |")
        for k, d in b['sensitivity']['influence'].items():
            out.append(f"| {name} | 剔除前{k[-1]}块 | {d['0.5']['n_blocks']} | {100 * d['0.5']['estimate']:+.1f} {ci(d['0.5']['ci_composite'])} | "
                       f"{100 * d['val']['estimate']:+.1f} {ci(d['val']['ci_composite'])} | {d['R_val']:.2f} |")
    inf = S['influence_blocks']
    out.append('\n阳性最多的3个块：' + '；'.join(f"{tuple(i)}，{p}像素（占{100 * s:.1f}%）" for i, p, s in
                                         zip(inf['order_by_positive_pixels'], inf['positive_pixels'], inf['share_of_all_positives'])))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
