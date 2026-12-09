"""Turns formal/test/STATS.json (+ x1_eval.json) into Markdown tables for the plan and the report.
usage: python formal_report.py STATS.json [x1_eval.json] > tables.md"""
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
    x1 = json.load(open(sys.argv[2], encoding='utf-8')) if len(sys.argv) > 2 else None
    out = []
    out.append(f"H1判定：{S['H1']['decision']}；纳入的骨干：{'、'.join(S['H1']['included_backbones']) or '无'}\n")
    # main table per backbone x unit
    out.append('| 骨干 | 单元 | 种子数 | IoU@0.5（%） | 验证集定阈值（%） | 分位阈值（%） | LOC（%） | AP | 0.5阈值下预测阳性 |')
    out.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for name, b in S['backbones'].items():
        per = b['per_model']['orig']
        for u in UNITS:
            ms = per[u]
            row = [name, u, str(len(ms))]
            for r in ('0.5', 'val', 'quantile', 'loc'):
                m = b['rules'][r]['unit_mean_iou'][u]
                sd = b['rules'][r]['unit_seed_sd'][u]
                row.append(f'{pct(m)}±{100 * sd:.1f}' if sd is not None else pct(m))
            row.append(f"{np.mean([x['ap'] for x in ms]):.3f}")
            row.append(f"{100 * np.mean([x['pred_pos@0.5'] for x in ms]):.1f}%")
            out.append('| ' + ' | '.join(row) + ' |')
    out.append(f"\n测试块的真实阳性比例：{100 * S['backbones']['DeepLab']['per_model']['orig']['A'][0]['true_pos']:.1f}%；空间块数 {S['n_blocks']}。\n")
    # effects table
    out.append('| 骨干 | 阈值规则 | B−A | D−C | C−A | D−B | D单元偏差 |')
    out.append('| --- | --- | --- | --- | --- | --- | --- |')
    for name, b in S['backbones'].items():
        for r in ('0.5', 'val', 'quantile', 'loc'):
            c = b['rules'][r]
            cells = [f"{100 * c[e]['estimate']:+.1f} {ci(c[e]['ci_composite'])}" for e in ('B-A', 'D-C', 'C-A', 'D-B', 'deficit')]
            out.append(f'| {name} | {RULE_NAMES[r]} | ' + ' | '.join(cells) + ' |')
    out.append('\n区间为“块自助方差＋种子方差÷种子数”合成的95% t区间，单位为百分点。\n')
    # recovery
    out.append('| 骨干 | 阈值规则 | 0.5下偏差 | 规则下偏差 | 收回率R | R的区间 | 过校正 | ΔA | ΔB | ΔC | ΔD | D占偏差变化 |')
    out.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for name, b in S['backbones'].items():
        for r, v in b['recovery'].items():
            d = v['delta_units']
            out.append(f"| {name} | {RULE_NAMES[r]} | {100 * v['deficit_0.5']:+.1f} | {100 * v['deficit_rule']:+.1f} | {v['R']:.2f} | "
                       f"［{v['R_ci_joint_bootstrap'][0]:.2f}，{v['R_ci_joint_bootstrap'][1]:.2f}］ | {'是' if v['overcorrection'] else '否'} | "
                       + ' | '.join(f'{100 * d[u]:+.1f}' for u in UNITS) + f" | {v['D_share_of_deficit_change']:.2f} |")
    # cross-backbone
    for r in ('0.5', 'val'):
        cb = S.get(f'cross_backbone_deficit_{r}')
        if cb:
            out.append(f"\n跨骨干（D单元偏差，{RULE_NAMES[r]}）：同号={cb['same_sign']}，区间不含0的骨干数={cb['n_intervals_excluding_0']}，"
                       f"写成主结论={cb['main_conclusion']}")
    # AdaBN / degradation
    out.append('\n| 骨干 | 条件 | ΔAP（D，按种子） | ΔAP均值（A／B／C） | Δ最优阈值IoU（D） | ΔIoU@0.5（D） | 判定 |')
    out.append('| --- | --- | --- | --- | --- | --- | --- |')
    for name, b in S['backbones'].items():
        for cond in ('adabn', 'deg3m'):
            v = b.get(f'{cond}_rule')
            if not v:
                continue
            dap = v['delta_ap_per_seed']
            out.append(f"| {name} | {cond} | {'、'.join(f'{x:+.3f}' for x in dap['D'])} | "
                       f"{'／'.join(f'{np.mean(dap[u]):+.3f}' for u in 'ABC')} | {100 * v['delta_oracle_mean']['D']:+.1f} | "
                       f"{100 * v['delta_iou05_mean']['D']:+.1f} | {v['verdict']} |")
    sec = S['secondary']
    out.append('\n| 对照 | IoU@0.5（%） | 预测阳性 | AP | 最优阈值IoU（%） | 判定 |')
    out.append('| --- | --- | --- | --- | --- | --- |')
    refC = sec['X5_reference_C']
    out.append(f"| C（DeepLab，种子17／42／123） | {pct(np.mean([x['iou@0.5'] for x in refC]))} | {100 * np.mean([x['pred_pos@0.5'] for x in refC]):.1f}% | "
               f"{np.mean([x['ap'] for x in refC]):.3f} | {pct(np.mean([x['oracle_iou'] for x in refC]))} | — |")
    for fam in ('X5_deg3m', 'X5_deg5m'):
        ms = sec[fam]['models']
        out.append(f"| {fam} | {pct(np.mean([x['iou@0.5'] for x in ms]))} | {100 * np.mean([x['pred_pos@0.5'] for x in ms]):.1f}% | "
                   f"{np.mean([x['ap'] for x in ms]):.3f} | {pct(np.mean([x['oracle_iou'] for x in ms]))} | {sec[fam]['verdict']} |")
    refD = sec['X5b_blur']['reference_D']
    for label, ms in (('D（DeepLab，种子17／42／123）', refD), ('D加模糊增强', sec['X5b_blur']['models'])):
        out.append(f"| {label} | {pct(np.mean([x['iou@0.5'] for x in ms]))} | {100 * np.mean([x['pred_pos@0.5'] for x in ms]):.1f}% | "
                   f"{np.mean([x['ap'] for x in ms]):.3f} | {pct(np.mean([x['oracle_iou'] for x in ms]))} | — |")
    out.append('\n| 来源 | IoU@0.5（%） | 预测阳性 | 预测阳性与源域比例之比（各种子） | AP | 3个种子都不足 |')
    out.append('| --- | --- | --- | --- | --- | --- |')
    for s, v in sec['X9']['sources'].items():
        ms = v['models']
        out.append(f"| {s} | {pct(np.mean([x['iou@0.5'] for x in ms]))} | {100 * np.mean([x['pred_pos@0.5'] for x in ms]):.1f}% | "
                   f"{'、'.join(f'{r:.2f}' for r in v['ratios'])} | {np.mean([x['ap'] for x in ms]):.3f} | {'是' if v['under_prediction_all_seeds'] else '否'} |")
    out.append(f"\nX9判定：{sec['X9']['verdict']}")
    # sensitivity: block size and influential blocks
    if 'influence_blocks' in S:
        ib = S['influence_blocks']
        out.append('\n阳性最多的3个块：' + '；'.join(f"{tuple(i)}，{p}像素（占{100 * s:.1f}%）" for i, p, s in
                                              zip(ib['order_by_positive_pixels'], ib['positive_pixels'], ib['share_of_all_positives'])))
        out.append(f"敏感性块数：{S.get('n_blocks_sensitivity')}\n")
        out.append('| 骨干 | 设定 | 块数 | 0.5下D单元偏差 | 验证集定阈值下D单元偏差 | R（验证集定阈值） |')
        out.append('| --- | --- | --- | --- | --- | --- |')
        for name, b in S['backbones'].items():
            sens = b.get('sensitivity', {})
            r0 = b['rules']
            out.append(f"| {name} | 主分析（833像素） | {S['n_blocks']} | {100 * r0['0.5']['deficit']['estimate']:+.1f} {ci(r0['0.5']['deficit']['ci_composite'])} | "
                       f"{100 * r0['val']['deficit']['estimate']:+.1f} {ci(r0['val']['deficit']['ci_composite'])} | {b['recovery']['val']['R']:.2f} |")
            for bs, d in sens.get('block_size', {}).items():
                out.append(f"| {name} | {bs}像素块 | {d['0.5']['n_blocks']} | {100 * d['0.5']['estimate']:+.1f} {ci(d['0.5']['ci_composite'])} | "
                           f"{100 * d['val']['estimate']:+.1f} {ci(d['val']['ci_composite'])} | — |")
            for k, d in sens.get('influence', {}).items():
                out.append(f"| {name} | 剔除前{k[-1]}块 | {d['0.5']['n_blocks']} | {100 * d['0.5']['estimate']:+.1f} {ci(d['0.5']['ci_composite'])} | "
                           f"{100 * d['val']['estimate']:+.1f} {ci(d['val']['ci_composite'])} | {d['R_val']:.2f} |")
    # temperature (reliability only)
    rows_t = [(n, b['temperature']) for n, b in S['backbones'].items() if 'temperature' in b]
    if rows_t:
        out.append('\n| 骨干 | 单元 | 验证集拟合的温度T（均值，范围） | ECE（缩放前→后） | 平均预测概率／真实阳性比例 |')
        out.append('| --- | --- | --- | --- | --- |')
        for name, temp in rows_t:
            for u in UNITS:
                rs = temp[u]
                Ts = [r['T_val'] for r in rs]
                out.append(f"| {name} | {u} | {np.mean(Ts):.2f}（{min(Ts):.2f}～{max(Ts):.2f}） | "
                           f"{np.mean([r['before']['ece'] for r in rs]):.3f}→{np.mean([r['after']['ece'] for r in rs]):.3f} | "
                           f"{100 * np.mean([r['before']['mean_prob'] for r in rs]):.1f}%／{100 * rs[0]['before']['true_frac']:.1f}% |")
    if S.get('target_prevalence_val_mosaic'):
        out.append(f"\n已知先验诊断所用的目标阳性比例（验证集拼图）：{100 * S['target_prevalence_val_mosaic']:.1f}%")
    if x1:
        rh = x1['random_heldout']
        tr = x1['A_train_in_sample']
        out.append(f"\nX1随机划分：随机留出块上IoU@0.5 = {pct(np.mean([v['iou@0.5'] for v in rh.values()]))}%（3个种子）；"
                   f"A单元训练块（样本内）IoU@0.5 = {pct(np.mean([v['iou@0.5'] for v in tr.values()]))}%（10个种子）。")
    if sec.get('X1_random'):
        ms = sec['X1_random']['models']
        out.append(f"随机划分训练的模型（444块）在本次评价区上：IoU@0.5 = {pct(np.mean([x['iou@0.5'] for x in ms]))}%"
                   f"（{'、'.join(pct(x['iou@0.5']) for x in ms)}），AP {np.mean([x['ap'] for x in ms]):.3f}。")
    print('\n'.join(out))


if __name__ == '__main__':
    main()
