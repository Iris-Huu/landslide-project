# DINOv3 N237 受控矩阵（800步）

状态：全部完成；配置SHA256 `49c1c1ab4be7dda591696c3ca7f69fe1aa9b130a73b108af20acf19a8b820144`。800步是在LVD A seed17开发后确定，3200次图块曝光仅为资源说明，不表示与DeepLab优化过程等价或已经收敛。A验证结果为开发记录，B/C/D未进行目标验证；没有访问正式测试。

| 版本 | 单元 | 种子 | 状态 | A开发验证IoU | 训练+评价耗时秒 | 检查点 |
|---|---|---:|---|---:|---:|---|
| lvd1689m | A | 17 | reused_development | 27.72% | 119.0 | `experiments/dino_lvd_an237_seed17_continuation_800_v1/checkpoint_800.pt` |
| lvd1689m | A | 42 | completed | 29.74% | 100.2 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/A/seed42/last.pt` |
| lvd1689m | A | 123 | completed | 29.40% | 99.3 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/A/seed123/last.pt` |
| lvd1689m | B | 17 | completed | — | 97.0 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/B/seed17/last.pt` |
| lvd1689m | B | 42 | completed | — | 96.5 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/B/seed42/last.pt` |
| lvd1689m | B | 123 | completed | — | 96.6 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/B/seed123/last.pt` |
| lvd1689m | C | 17 | completed | — | 97.1 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/C/seed17/last.pt` |
| lvd1689m | C | 42 | completed | — | 97.4 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/C/seed42/last.pt` |
| lvd1689m | C | 123 | completed | — | 97.7 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/C/seed123/last.pt` |
| lvd1689m | D | 17 | completed | — | 96.6 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/D/seed17/last.pt` |
| lvd1689m | D | 42 | completed | — | 96.1 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/D/seed42/last.pt` |
| lvd1689m | D | 123 | completed | — | 97.0 | `experiments/dinov3_n237_controlled_800_v1/lvd1689m/D/seed123/last.pt` |
| sat493m | A | 17 | completed | 16.18% | 99.2 | `experiments/dinov3_n237_controlled_800_v1/sat493m/A/seed17/last.pt` |
| sat493m | A | 42 | completed | 20.00% | 99.6 | `experiments/dinov3_n237_controlled_800_v1/sat493m/A/seed42/last.pt` |
| sat493m | A | 123 | completed | 21.81% | 99.7 | `experiments/dinov3_n237_controlled_800_v1/sat493m/A/seed123/last.pt` |
| sat493m | B | 17 | completed | — | 97.0 | `experiments/dinov3_n237_controlled_800_v1/sat493m/B/seed17/last.pt` |
| sat493m | B | 42 | completed | — | 96.8 | `experiments/dinov3_n237_controlled_800_v1/sat493m/B/seed42/last.pt` |
| sat493m | B | 123 | completed | — | 96.7 | `experiments/dinov3_n237_controlled_800_v1/sat493m/B/seed123/last.pt` |
| sat493m | C | 17 | completed | — | 97.6 | `experiments/dinov3_n237_controlled_800_v1/sat493m/C/seed17/last.pt` |
| sat493m | C | 42 | completed | — | 98.3 | `experiments/dinov3_n237_controlled_800_v1/sat493m/C/seed42/last.pt` |
| sat493m | C | 123 | completed | — | 97.4 | `experiments/dinov3_n237_controlled_800_v1/sat493m/C/seed123/last.pt` |
| sat493m | D | 17 | completed | — | 96.7 | `experiments/dinov3_n237_controlled_800_v1/sat493m/D/seed17/last.pt` |
| sat493m | D | 42 | completed | — | 96.7 | `experiments/dinov3_n237_controlled_800_v1/sat493m/D/seed42/last.pt` |
| sat493m | D | 123 | completed | — | 97.2 | `experiments/dinov3_n237_controlled_800_v1/sat493m/D/seed123/last.pt` |

LVD A seed17使用原400步及严格恢复后的800步检查点，核验原源码、配置、清单、权重及采样游标；它参与过预算开发，初始头哈希和全程顺序从记录的种子及代码重建，而不是最初逐步保存的轨迹。其余组合按此协议从各自本地预训练编码器启动。LVD使用均值[0.485,0.456,0.406]、标准差[0.229,0.224,0.225]；SAT使用均值[0.430,0.411,0.296]、标准差[0.213,0.156,0.143]。均为512×512分割视场，无分类预处理默认224缩放。

同种子样本顺序和同步几何轨迹均逐组合按预期核验；各种子初始化头一致性：`{'17': True, '42': True, '123': True}`。结果文件、逐组合训练日志、来源/初始化/编码器哈希与恢复检查点在 `experiments/dinov3_n237_controlled_800_v1/`；头部检查点须配合对应冻结预训练权重加载。

本表支持同骨干结构、数据、预算下比较LVD与SAT的预训练来源；当前仅A的开发验证可见，不作为独立确认。不同网络的batch、更新次数、冻结方式与计算量不同，不把本结果作为等优化预算的跨网络比较。正式测试与空间统计需另行事前冻结。

## 开发验证与运行成本

| 版本 | A seed17 / 42 / 123 验证IoU | 均值 ± 样本标准差 |
|---|---|---|
| lvd1689m | 27.72% / 29.74% / 29.40% | 28.95 ± 1.08% |
| sat493m | 16.18% / 20.00% / 21.81% | 19.33 ± 2.87% |

开发验证只反映当前71张开发图块，三个种子的标准差不是空间区间；LVD seed17参与了预算开发，不能将这组均值作为盲法或独立确认结论。B/C/D只训练不报告目标验证，须待正式评价方案冻结后才能讨论四单元效应。

本轮23个新组合各自计时的训练及允许评价时间合计约2244秒；其中首个SAT A seed17单独运行，其余队列墙钟约2324秒，包含部分模型初始化与进程启动。各组合峰值显存和初始化、编码器哈希在对应summary/identity中。预训练来源及revision汇总见 `experiments/dinov3_n237_controlled_800_v1/matrix_provenance.json`；LVD来自 `facebook/dinov3-vitl16-pretrain-lvd1689m` revision `ea8dc2863c51be0a264bab82070e3e8836b02d51`，SAT来自 `facebook/dinov3-vitl16-pretrain-sat493m` revision `f692fa42da72c6797b67cd73494a168d1120d3ee`。
