# E0–E3 成果盘点与依赖（2026-12-05）

范围：第1–4周及前置任务；M4正式训练、零样本和外部验证不进入队列。此盘点根据用户转述的任务要求、README、现有协议与产物；工作区和 `/root/autodl-tmp` 浅层搜索未找到任务书原文或反馈原文，不能逐字核对其完整要求。未找到证据记为待核实。历史产物均保留。状态标签分别为“实现”“检查通过”“单种子开发”“三种子结果”，不互相替代。

| 项目 / 要求 | 已确认调整 | 证据与状态 | 缺口 |
|---|---|---|---|
| E0 冻结空间划分和哈希 | A训练484、验证71、测试149、缓冲57；其余223排除 | `data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.{csv,json}`；历史空间间距检查通过；本次清单哈希通过 | 间距结论有原记录的局部空间范围，不自动保证跨平台或其他连通组独立 |
| E0 NoData | 离线标签辅助：边缘四连通纯黑忽略，保留正类和白色；无标签目标只能用不依赖标签的推理有效区 | `src/data/`、`data/interim/audits/uav_nodata_v1_train_val_stats.json` 和 `uav_nodata_review_supplement_v1.json`；实现、既有检查 | 目标无标签规则不能保护边缘黑色正类；不能以有标签规则替代 |
| E0 同址配准 | B分组用实测局部变换；排除Satellite100；不统一2倍上采样 | `data/interim/registration/b156_independent_windows_v1.json`、`data/interim/splits/e2_equal237_candidates_v1/summary.json`；已有几何与缓冲检查 | 局部尺度及保守包围盒不构成全局配准误差界 |
| E0 有效分辨率报告 | 不将标称GSD或局部比例直接当作绝对有效分辨率 | `data/interim/provenance/effective_resolution_audit_v1.csv`、`sat154_training_blur_fit_v1/fit_results.json`；审计及训练窗口拟合已有 | 绝对有效分辨率仍不确定；154组8窗σ中位0、四分位0–0.3，不能支持统一σ |
| E1 DeepLab上界参考 | 预训练、增强、末次检查点；A_N237及A484分开 | `experiments/uav_AN237_deeplab_fixed400_a0dildy8/summary.json`、`uav_A484_formal_fixed400_kY6hnfcR/summary.json`；三种子及已有测试汇总 | 400步非最优证明；A为有标签参考，不保证数值上界 |
| E1 SegFormer上界参考 | ImageNet MiT-B2；固定200步和末次检查点 | `experiments/uav_AN237_segformer_formal200_Qo2x6Vtf/summary.json`；三种子和既有测试 | A484同条件三种子待核实；200步不与DeepLab 400步等计算量 |
| E1 DINOv3 LVD/SAT | 历史结果不得冒充新协议；两套本地预训练权重 | `weights/dinov3/checksums.json`、`experiments/results/dinov3_linear_A_v1_{training,test}_summary.json`；两版各三种子**历史**冻结特征线性头、按验证选best的结果 | 新协议的在线增强、固定步数、末次检查点训练入口和预算待制定；两版新协议三种子及其评价待核实，不以旧结果替代 |
| E2 N237 A/B/C/D | 不恢复600；四单元固定抽样清单复用，种子17/42/123 | `configs/protocols/current/e2_n237_data_manifest_v1.json`；DeepLab 400步和SegFormer 200步四单元各三种子；各自 `experiments/*n237_target_test*/summary.json` | 新骨干或新增匹配实验不自动覆盖；C/D来源与标签构成不同，析因结果非纯因果拆解 |
| E2 匹配分辨率 A′/B′/D′ | B′两倍上采样取消；154组σ拟合不支持统一A′；D分辨率不明不构造D′ | `data/interim/provenance/sat154_training_blur_fit_v1/fit_results.json`、`effective_resolution_audit_v1.csv` | 分辨率解释比例未估计，不能填0；其他可用匹配版本待核实 |
| E2 分辨率曲线 | 原空间先划分并缓冲，所有降质版本继承；各档匹配和失配评价 | `configs/protocols/current/degradation_curve_draft_v1.json`、`src/data/degradation.py`、`data/interim/degradation/`；实现、预览及草案 | 原始空间分块、比例、缓冲和训练配置尚未冻结；曲线三种子结果待核实。工程抗混叠不等于真实PSF |
| E2 测试与统计 | 既有测试拼图去重，28块、10000次配对空间bootstrap；不重跑测试 | 两骨干测试 `summary.json` 和空间块计数；DeepLab A484比较汇总 | 空间区间只条件于该区域及固定模型；新测试访问需先冻结最终评价方案并报告 |
| E3 M1 分辨率匹配 | 依E2审计和可辨识性决定 | 同E2尺度证据 | 不存在有依据的D统一匹配参数；直接套用A′估计不成立，M1对照暂不能有意义实施 |
| E3 M2 光度对齐 | D237有标签源，A484仅无标签RGB；按有效像素逐通道CDF匹配 | `configs/protocols/current/e3_m2_histogram_match_v1.json`、`src/data/e3_m2_histogram.py`；检查与三种子开发对照 | 验证域开发结果不是正式测试；200步仅开发预算 |
| E3 M3 自训练 | 基础EMA、置信阈值0.95/0.05、源损失与目标损失 | `configs/protocols/current/e3_m3_ema_self_training_candidate_v1.json`、`experiments/e3_deeplab_four_methods_three_seeds_v1/`；实现、检查、三种子开发 | 不等于DACS或MIC；额外200步是否足够尚无依据，尚无正式测试 |
| E3 DACS/MIC | DACS应明确实际机制；不将基础EMA称为完整DACS | `src/training/e3_classmix.py`；简化二分类ClassMix已有三种子开发 | 完整DACS机制覆盖及任务书要求待核实；MIC实现及对应三种子结果未找到，待核实 |

## 已有结果与方法边界

DeepLab A/B/C/D 测试IoU三种子均值分别为28.12/25.17/28.02/5.52%；SegFormer为27.17/29.89/32.35/11.07%。DeepLab平台、地域、交互效应分别−12.72、−9.88、−19.54个百分点，SegFormer分别−9.28、−6.82、−24.00；两模型交互空间区间均不跨零。A−B空间区间均跨零；来源构成、标签、绝对分辨率和交互限制解释，不能判定单一主导因素或等效。

E3开发四组均从对应种子的D237 DeepLab 400步检查点初始化，重建Adam 1e-4，源批8、目标批8（source-only无目标损失），额外200成功步、FP32、最终学生、BN统计冻结，71张验证仅开发。A source-only、B source-only+M2、C 基础EMA、D 简化ClassMix；对应三种子验证IoU均值分别7.65%、6.61%、10.26%、9.66%，波动大，不能解释为已证实增益。A是额外训练的共同对照，E2原始D检查点也在聚合中保留；原始D与续训A不等价。`configs/protocols/current/e3_deeplab_four_methods_development_v1.json` 固定输入、初始化、随机流和参数；`experiments/e3_deeplab_four_methods_three_seeds_v1/aggregate_metrics.json` 有逐种子数据。种子17参与过开发，不是独立验证。

## 最短依赖顺序和运行量

1. 补齐任务书及反馈原文的可追溯依据，核实DACS/MIC要求、上界与曲线覆盖；已完成的清单与检查不重跑。本次只读核对14个清单/初始化/复用检查点哈希全部一致，四清单均237行，见 `data/interim/audits/e0_e3_inventory_hash_check_20261205.json`；没有读取目标影像或标签。
2. 冻结曲线原空间分块、缓冲、比例、训练及评价，并验证无重叠后执行；两源×至少5个训练分辨率×3种子=至少30次训练，是否必须两个源独立训练及种子数需核对任务书；同档/原图评价至少60组模型评价。此为条件性数量，非已冻结计划，时间未知。
3. 新协议DINOv3至少2版本×3种子=6次A域训练，加开发预算与实现检查；具体训练步数及GPU耗时尚无依据，不能由历史缓存线性头速度外推。正式测试需单独事先冻结方案并报告。
4. 依据已完成E2尺度证据将M1标为不可辨识而非杜撰参数；核对M2、EMA、ClassMix方法覆盖及共同对照，再以预先规定的开发预算证据决定是否需要重新成组训练。若重做四方法三种子至少12次；尚无经验证的正式步数，不能以200步自动充当。MIC/DACS实际补齐数量取决于原任务要求与完整实现。

不访问目标训练人工标签、不新增正式测试访问；不提交或推送。当前无M4或训练进程，M4扫描未启动。原有未提交修改及产物保留。
