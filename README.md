# 卫星到无人机的跨平台滑坡分割

本项目研究跨平台、跨地域滑坡分割的**性能差距及无目标训练标签适配**。DeepLab/SegFormer 已完成 N237 四单元三种子训练、既有目标测试和空间统计；DINO 两版本 24 个训练组合完成但尚未进行该矩阵的正式测试；分辨率匹配/失配和 E3 四方法完成三种子开发。SAM 3.1 已通过接口与两步训练集成检查，正式 M4 和 E4 外部评价尚未完成。

## 1. 项目概述

卫星影像与无人机影像在观测平台、地域、采样尺度及标注上存在差异，跨来源训练模型直接用于目标无人机区域时可能产生性能落差。本项目围绕三个问题展开：

1. 在样本量控制下，平台、地域及其交互与目标分割性能有什么关系？
2. 合成分辨率匹配或失配会怎样改变开发域结果，能否辨识真实平台差距中的分辨率作用？
3. 不使用目标训练人工标签的适配能否相对公平对照改善性能，结论能否推广到独立事件？

研究范围包括数据审计和空间隔离（E0）、有监督参考（E1）、四单元与分辨率比较（E2）、无标签目标适配（E3）以及独立事件验证（E4）。预期成果是可追溯的数据与协议、分阶段比较结果、适配方法和有边界的结论；项目不以追求数据集最高分为唯一目标。

## 2. 当前状态摘要

**核验日期：2026-12-07。** 下表的“开发验证”不等于最终测试；模型训练、评价和统计分别计数。历史配置的 `status` 记录其冻结或编写时状态，后续成果以对应运行结果为准，不反向改写历史配置。

| 阶段 | 目标 | 已完成成果 | 当前完成层级 | 剩余工作 |
|---|---|---|---|---|
| E0 | 数据质量、空间划分、配准及有效区 | 冻结主任务划分与N237清单；已有NoData、局部配准、哈希和缓冲审计 | 实现、既有数据检查 | 披露局部配准与跨来源地理覆盖限制 |
| E1 | 目标域有监督参考 | DeepLab A_N237/A484、SegFormer A_N237各三种子及既有目标测试 | 训练、最终评价、统计 | 参考不是保证达到的数值上界；DINO新矩阵评价另计 |
| E2 | 分离平台与地域差异，探索分辨率 | DeepLab/SegFormer四单元各三种子既有目标测试及析因统计；DINO两版本24/24训练；分辨率两来源三种子开发 | 两骨干最终评价与统计；DINO训练；分辨率开发 | DINO矩阵最终评价和空间统计未完成；分辨率地理外推及正式评价方案未冻结 |
| E3 | 无目标训练人工标签适配 | M2、基础EMA、简化ClassMix及同预算源域对照完成400步三种子开发；SAM 3.1接口检查 | 实现、真实GPU检查、三种子开发 | 完整DACS/MIC对照、M4正式训练及最终评价未完成 |
| E4 | 独立事件外部验证 | 保留GDCLD Lushan资产与探索性对齐审计 | 数据准备和探索检查 | 核实CRS、有效区及独立事件；正式整景评价和统计未完成 |

## 3. 数据与评价协议

### 数据来源和划分

主任务使用 [CAS Landslide Dataset](https://doi.org/10.5281/zenodo.10294997)；[GDCLD](https://doi.org/10.5281/zenodo.13612636)用于E4外部验证准备。Moxitaidi UAV-0.6m共有984对512×512图块，冻结为484训练池、71开发验证、149正式测试、57缓冲、223排除；详见[空间清单](data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv)和[划分元数据](data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.json)。

| 单元 | 来源和数量 | 与目标的关系 |
|---|---|---|
| A484 | Moxitaidi UAV冻结训练池484张 | 有监督目标域参考；其影像也可作为E3无标签目标池 |
| A_N237 | 从A484训练池抽取237张 | E2等样本目标域参考，不由A484替代 |
| B237 | 同址Moxitaidi SAT：154组234张、156组3张 | 与A比较同址平台差异 |
| C237 | Jiuzhai UAV 119、Longxi UAV 118 | 其他地域无人机来源 |
| D237 | Mengdong 48、Hokkaido 48、Palu 47、Lombok 47、Longxi SAT 47 | 其他地域卫星来源；E3有标签源域 |

四份[采用清单](data/interim/splits/e2_equal237_candidates_v1/)由[数据登记配置](configs/protocols/current/e2_n237_data_manifest_v1.json)固定哈希，抽样种子17；模型训练种子17、42、123复用同一批清单。B从旧238候选中剔除 `Moxitaidi_Satellite100.tif`，分别使用154、156组局部变换；237张通过既有512像素缓冲和额外128像素敏感性检查。两平台的覆盖及标签构成不同，局部配准不构成全局误差界；按最新确认反馈，**B不统一做两倍上采样**。

分辨率开发使用CAS中的Moxi town、Jiuzhai标称0.2m数据，各自在一个已确认相对坐标连通组选择237训练和71开发图块，具有原网格空间缓冲；它们不是主任务的71张开发验证。两来源地理独立性尚未独立证明。E4的GDCLD Lushan ZIP及3幅影像、3幅标签留作外部验证准备；已有探索性虚拟对齐和CRS假设，尚不能确认最终对齐或将其当成已完成的独立评价。

### 标签授权和测试边界

- **E1/E2 A有监督训练**允许读取冻结A训练人工标签。**E3目标训练**仅使用A484影像及无标签推理有效区，禁止读取A训练人工标签；少量超参数可按预先规定的开发协议使用71张验证及其标签。
- 有标签源域与允许的评价采用标签辅助离线有效区：忽略与边缘四连通的纯黑背景、保留标签正类和白色。E3目标训练的有效区不依赖标签，不能保护无法辨认的边缘黑色正类。
- 149张主任务测试图块在开发期间暂时封存；最终模型、参数、检查点与评价规则冻结并事前写定后统一评价，不根据测试成绩返回调参。E4保留区也不作为开发数据。
- **测试访问已有历史。** 历史A484和当前DeepLab/SegFormer结果曾使用主任务测试；DeepLab结果早于SegFormer预算冻结已公布，整个研究不能称为全程盲测。记录中未发现新DINO矩阵或E3开发正式测试。既有记录不是对所有历史操作系统访问的完整审计。

### 指标和不确定性

训练/开发验证按图块有效像素池化，重叠可能重复计数。已有正式目标测试对重叠图块的预测概率先做网格融合，再以0.5阈值分类；DeepLab四单元共用149张图块、12,266,695个唯一有效像素。空间统计使用28个非空、边长833原始像素的空间块，按标称0.6m约500m；种子20261127、10,000次配对空间bootstrap，各模型共用抽样序列，先累计块计数重算IoU，再汇总种子和效应。空间置信区间条件于当前区域和固定模型，不等同训练种子样本标准差或跨地域泛化保证。

## 4. 已完成工作

- **数据审计与配准：**完成冻结空间清单、E2等样本清单、NoData规则及B局部配准/缓冲审计；证据见[清单汇总](data/interim/splits/e2_equal237_candidates_v1/summary.json)、[配准目录](data/interim/registration/)及[已有哈希核验](data/interim/audits/e0_e3_inventory_hash_check_20261205.json)。
- **预训练基线及实现诊断：**DeepLab/ResNet-50、SegFormer/MiT-B2均使用ImageNet预训练编码器、随机分割头、基础几何增强、Adam 1e-4和末次检查点；固定预算分别为400、200次成功更新，batch8、FP32。早期A484单种子3000步无增强/增强对照和随机划分重叠诊断是历史开发证据，不等于当前E2协议。详见[3000步对照](experiments/uav_A484_pretrain_compare_Lusxvnfp/summary.json)和[随机划分诊断](experiments/uav_A_random_split_diagnostic_gBuidxzm/summary.json)。
- **E2两骨干：**完成A/B/C/D各三种子训练、既有正式目标测试及配对空间统计；原始结果为[DeepLab汇总](experiments/deeplab_n237_target_test_xYpsv4Wh/summary.json)和[SegFormer汇总](experiments/segformer_n237_target_test_J6T3HoXi/summary.json)。
- **DINO两版本：**LVD1689M、SAT493M分别完成A/B/C/D × 17/42/123共24个冻结编码器线性头训练组合，其中LVD A seed17复用经恢复审计的开发运行。仅A有开发验证；该矩阵正式测试和空间统计未执行。见[矩阵清单](experiments/dinov3_n237_controlled_800_v1/matrix_inventory.json)及[来源记录](experiments/dinov3_n237_controlled_800_v1/matrix_provenance.json)。
- **分辨率：**已完成Moxi town、Jiuzhai各五训练档、三种子的预定匹配/失配开发比较，seed17探索后固定重复方案；见[比较结果](experiments/resolution_three_seed_development_v1/paired_comparisons.json)及[逐种子CSV](experiments/resolution_three_seed_development_v1/paired_comparisons.csv)。A′的统一额外模糊σ当前**不可辨识**，不是σ=0，也不是贡献为零，见[A′可行性审计](data/interim/provenance/sat154_training_blur_fit_v1/feasibility_audit_20261207.json)。
- **E3开发：**从对应种子的D237模型出发，完成额外400步的源域续训、M2逐通道CDF匹配、基础EMA和简化二分类ClassMix三种子开发；结果见[seed17](experiments/e3_seed17_budget_400_continuation_v1/summary.json)及[seed42/123](experiments/e3_seed42_123_budget_400_continuation_v1/summary.json)。M2不是FDA，基础EMA及简化ClassMix不是完整DACS或MIC。
- **SAM 3.1：**固定8张A训练影像的GPU推理检查产生7个提示框、5个候选掩码，4个接受、3个拒绝；两次成功更新及恢复重放检查通过。见[推理检查](experiments/e3_m4_sam31_smoke_v1/summary.json)和[训练集成检查](experiments/e3_m4_online_integration_smoke_v1/summary.json)。这只支持接口可运行，不代表正式M4或质量提升。
- **组织与复现：**本README为唯一维护的项目文字说明；配置、清单、指标、日志和源码快照保留机器可读证据。原始数据、权重和大型运行产物不随Git分发；历史运行入口及配置因哈希和恢复语义保留。

## 5. 主要结果与结论边界

### DeepLab与SegFormer四单元

以下为**149张正式目标测试**的去重拼图IoU（%），三个训练种子的均值±**样本标准差**；括号为三种子均值的95%配对空间bootstrap区间。结果来自上节两份正式汇总。

| 模型 | A_N | B | C | D |
|---|---|---|---|---|
| DeepLab | 28.12±2.50 [18.81,36.32] | 25.17±3.70 [18.80,30.82] | 28.02±6.16 [20.80,34.90] | 5.52±1.11 [2.23,10.19] |
| SegFormer | 27.17±3.05 [18.44,36.13] | 29.89±8.17 [22.16,36.84] | 32.35±2.65 [21.94,41.85] | 11.07±10.57 [7.27,15.01] |

效应单位为IoU**百分点**，括号为95%配对空间区间；A、B、C、D表示各单元三种子平均IoU。

| 比较及方向 | 定义 | DeepLab | SegFormer |
|---|---|---|---|
| 同址：A−B | A−B | +2.95 [−6.28,+11.28] | −2.72 [−8.19,+2.69] |
| 平台：卫星−无人机 | [(B−A)+(D−C)]/2 | −12.72 [−17.27,−7.32] | −9.28 [−13.33,−4.65] |
| 地域：其他−目标 | [(C−A)+(D−B)]/2 | −9.88 [−13.00,−6.36] | −6.82 [−9.49,−3.89] |
| 平台×地域交互 | (D−C)−(B−A) | −19.54 [−32.62,−5.46] | −24.00 [−34.84,−12.45] |

DeepLab A484正式测试为30.06±6.08%，比A_N高1.94个百分点，配对空间区间[−0.97,+5.46]；固定更新次数带来不同重复曝光，不能当成纯样本量因果效应。[样本量对照](experiments/uav_A484_fixed400_target_test_DSgeMsXa/summary.json)

### DINO A单元开发验证

下表为**71张开发验证图块**的有效像素池化IoU（%），三个种子的均值±样本标准差；完整逐种子和训练身份见[矩阵清单](experiments/dinov3_n237_controlled_800_v1/matrix_inventory.json)。

| 版本 | seed17 / 42 / 123 | 均值±SD |
|---|---|---:|
| LVD1689M | 27.72 / 29.74 / 29.40 | 28.95±1.08 |
| SAT493M | 16.18 / 20.00 / 21.81 | 19.33±2.87 |

800步在LVD A seed17开发观察后确定；冻结编码器线性头、batch4与全网络DeepLab/SegFormer训练不构成相同计算或优化预算。B/C/D只训练，没有目标开发验证；该新矩阵**尚未正式测试或计算四单元效应**。

### 分辨率三种子开发比较

下表为两来源各自**71张开发图块**、三个种子的IoU差值均值±样本标准差，单位为**百分点**。L=原图训练模型的原图IoU−其r输入IoU；M=r训练在r输入的IoU−原图训练在同一r输入的IoU；U=r训练模型在r输入的IoU−其原图输入IoU。每一项回答不同问题；逐种子方向与完整指标见[JSON](experiments/resolution_three_seed_development_v1/paired_comparisons.json)和[CSV](experiments/resolution_three_seed_development_v1/paired_comparisons.csv)。

| 来源 | r | L：输入退化损失 | M：相同输入的训练匹配差值 | U：退化训练模型的原图失配差值 |
|---|---:|---:|---:|---:|
| Moxi town | 0.5m | +15.18±9.27 | +19.02±16.35 | +52.22±4.06 |
| Moxi town | 1m | +31.37±14.24 | +27.96±15.27 | +45.00±9.43 |
| Moxi town | 2m | +44.15±10.39 | +38.17±9.50 | +35.97±12.78 |
| Moxi town | 4m | +47.26±11.87 | +40.65±8.72 | +38.27±11.85 |
| Jiuzhai | 0.5m | +3.70±5.18 | +3.83±3.74 | +18.35±16.24 |
| Jiuzhai | 1m | +7.19±4.33 | +10.75±0.52 | +12.98±1.56 |
| Jiuzhai | 2m | +30.98±9.74 | +33.43±8.20 | +7.28±1.88 |
| Jiuzhai | 4m | +68.80±5.25 | +70.20±1.56 | +10.90±1.67 |

Moxi三个差值在四档均为三个种子同向正；Jiuzhai的U均为正，L和M在0.5m随种子改变方向。合成处理为掩膜加权高斯抗混叠→面积降采样→双线性恢复原网格，标签与有效区不变；标称0.5/1/2/4m中间尺寸分别为205/102/51/26像素。它不是实测传感器PSF。三种子方案在观察seed17后固定，不是独立区域或完全盲选确认。

### E3四方法400步开发

下表为**71张开发验证图块**的有效像素池化IoU（%）及相对同种子、同预算源域续训的配对差值（百分点）；均为三个种子的均值±样本标准差。完整逐种子、0/200/400步指标和恢复记录见上节E3结果。

| 方法 | 400步IoU | 相对同预算源域续训 |
|---|---:|---:|
| 仅源域续训 | 9.76±4.67 | 0 |
| M2逐通道CDF匹配 | 2.81±2.90 | −6.94±1.99 |
| 基础EMA | 10.49±2.86 | +0.74±7.50 |
| 简化ClassMix | 13.64±4.67 | +3.88±9.34 |

M2相对同预算对照三个种子均下降；EMA和简化ClassMix相对原始D模型均为正，但相对同预算对照在seed17/42为正、seed123为负，不能声称净收益跨种子稳定。SAM检查没有目标标签精度结论，也不能证明适配提升。

### 证据支持与不能推出的结论

**现有证据支持：**在当前数据组成和固定目标测试区，两骨干的四单元平台、地域和交互比较具有所列空间统计；合成退化与训练/输入匹配会改变当前开发域预测；M2有一致的开发负结果，EMA与简化ClassMix存在种子差异。

**尚不能推出：**同址平台差距方向已确定，或区间跨零意味着等效；平台与地域效应可脱离交互解释成单一纯因果因素；合成退化能换算真实传感器对平台差距的贡献；分辨率或适配结果已跨地区推广。A′统一σ不可辨识，不将未估计的贡献写为零；也不将开发验证包装成正式测试。

## 6. 当前问题与限制

| 类型与问题 | 已有证据 | 对结论的影响 | 拟处理方式 |
|---|---|---|---|
| 工程：环境与历史资产 | 环境版本有记录但未完整锁定；历史DeepLab/SegFormer的6个 `best.pt` 原路径及早期3000步无增强端点原路径未找到 | 历史汇总不等于完整可重放运行 | 核对备份，记录依赖与源码快照；不伪称文件不存在于所有备份 |
| 工程：源码和恢复兼容 | 共享训练器后来变化，历史运行含源码哈希保护；SegFormer从零完成，端到端中断恢复证据有限 | 直接用当前代码重放可能失败 | 使用各运行对应快照和哈希；不绕过保护 |
| 实验：DINO及适配正式评价 | DINO 24训练完成但未正式测试；E3仅开发，完整DACS/MIC与M4未完成 | 不能报告完整矩阵效应或适配正式收益 | 先冻结检查点、对照与评价方案，再按方案执行 |
| 不可辨识：A′与真实分辨率 | 154是连通组编号；8个训练窗口中5个最优值在零边界，局部配准和插值影响拟合 | 统一σ及真实平台差距解释比例未知 | 保留不可辨识结论，不无边界追σ或填零 |
| 必须披露：预算和开发选择 | DeepLab 400×8、SegFormer 200×8、冻结DINO头800×4；部分种子及分辨率方案参与开发 | 曝光次数不等于相同计算/收敛；验证不是独立确认 | 分骨干报告预算与选择历史，不把开发结果用于无条件跨骨干排序 |
| 必须披露：测试历史与地理外推 | 主测试已有历史访问；分辨率两来源各一个相对连通组，跨来源重叠和GDCLD CRS未完全确认 | 不能称全程盲测或跨事件泛化已证实 | 保留访问历史；正式方案冻结后评价，E4先核对数据与有效区 |

## 7. 后续工作与优先级

以下是待规划任务，不代表本次运行授权。DACS/MIC是已确认的任务书要求；原任务书与反馈原件仍需归档，以核对细则和排期。

**本周及此前待收束：**

1. **复现资产与协议核对。** 交付依赖/权重/源码快照对应关系及历史缺失检查点的备份核查；完成标准是关键结果可定位其配置、清单、输入哈希和可用检查点，无法恢复者明确标注。
2. **DINO最终评价方案。** 交付事前登记的24个模型、预处理、目标集、指标及配对空间统计方案；完成标准是冻结记录经核对后完成评价与统计，不能把训练完成直接称为评价完成。
3. **E3完整对照设计。** DACS/MIC按任务要求补齐机制与共同对照；交付方法覆盖、源域续训基线、标签授权和预算说明。完成标准取决于冻结方案及对应结果，不以现有简化ClassMix冒充完整实现。

**下一阶段：**

4. **M4正式适配。** 先确定M3/M4教师视图、在线/离线伪标签、阈值与公平对照；交付冻结方案、训练记录及评价。现有两步检查不满足正式完成标准。
5. **E4外部事件。** 核实GDCLD影像/标签对齐、CRS和有效区，冻结独立事件及整景评价；交付IoU、误报面积和限制说明。仅有资产或探索性对齐不算完成。

**可选增强：**在明确科学问题与资源后扩展独立地理区域、分辨率条件或环境恢复检查。已有两来源分辨率三种子开发已完成，不重复列为待启动；A′已有不可辨识结论，不继续无边界追σ。

## 8. 代码结构与复现指南

| 目录 | 职责 |
|---|---|
| [src/](src/) | 数据读取、NoData、模型、训练、配准和统计公共实现 |
| [scripts/](scripts/) | 数据审计、运行入口和只读结果汇总；含历史和本次冻结入口 |
| [configs/protocols/](configs/protocols/) | 当前正式、开发、候选及历史配置；各自状态须结合执行结果读取 |
| [data/interim/](data/interim/) | 冻结划分、清单、哈希、配准及派生缓存 |
| [experiments/](experiments/) | 检查点、运行日志、指标、失败与修复记录；大量产物被Git忽略 |
| [reproducibility/](reproducibility/) | 历史源码快照；旧运行须匹配其哈希 |
| [tests/](tests/) | 数据、模型及训练机制检查 |

### 推荐入口和依赖

| 主线 | 入口/配置 | 主要结果或用途 |
|---|---|---|
| E0 | [N237清单构建](scripts/audit/e2_build_equal237_candidates_v1.py)、[NoData实现](src/data/nodata_v1.py) | 现有清单已冻结，不需为读取结果重建 |
| E1/E2 | [固定步入口](scripts/training/uav_fixed_updates.py)、[DeepLab配置](configs/protocols/current/e2_n237_deeplab_formal_v1.json)、[SegFormer配置](configs/protocols/current/e2_n237_segformer_formal_v1.json) | 新运行须指定新输出路径；历史测试结果见第5节 |
| DINO | [矩阵入口](scripts/training/run_dinov3_n237_controlled_800_v1.py)、[配置](configs/protocols/current/dinov3_n237_controlled_800_v1.json) | 训练和A开发验证已完成；DINO头需对应LVD/SAT冻结编码器和各自归一化 |
| 分辨率 | [三种子入口](scripts/training/run_resolution_three_seed_development_v1.py)、[冻结配置](configs/protocols/current/resolution_three_seed_development_v1.json) | 固定运行已完成且拒绝覆盖；[只读结果](experiments/resolution_three_seed_development_v1/paired_comparisons.json)优先 |
| E3/M4 | [EMA实现](src/training/e3_ema_self_training.py)、[ClassMix实现](src/training/e3_classmix.py)、[M3/M4候选入口](scripts/training/run_e3_m3_m4_matched_development.py) | 候选入口与已完成E3历史续训不同；M4正式方案未定 |
| 正式目标评价 | [评价入口](scripts/training/evaluate_checkpoints.py) | 须先冻结获准的协议、SHA256、模型与输出位置；DINO正式命令待方案确定后补充 |
| E4 | [GDCLD CRS假设](data/interim/audits/gdcld_lushan_crs_hypothesis.json)、[对齐探索](data/interim/audits/gdcld_lushan_positive_alignment.json) | 正式整景评价入口和协议待补 |

原始影像和标签位于本机 `data/raw/`，ResNet-50、MiT-B2与DINO预训练权重位于 `weights/`，SAM代码及依赖位于 `/root/autodl-tmp/sam3_m4_assets/`；这些资产、虚拟环境和大型检查点不随Git分发。运行记录使用本机绝对路径，迁移时须逐项核对。现有环境记录包括Python 3.12.3、PyTorch 2.8.0+cu128、SMP 0.5.0；SAM另用NumPy 1.26.4、SciPy 1.15.3、timm 1.0.24。环境尚未完整锁定。

以下命令已核对为参数帮助或**只读已有结果**，不训练、不打开影像：

```bash
# 开发训练入口参数；执行训练需要事先冻结配置及指定新输出目录
PYTHONDONTWRITEBYTECODE=1 .venv/torch-gpu/bin/python -B scripts/training/uav_fixed_updates.py --help

# 已有A484历史汇总；只读归档，不执行测试推理
PYTHONDONTWRITEBYTECODE=1 .venv/torch-gpu/bin/python -B scripts/training/read_completed_results.py --model deeplab

# 最终测试入口参数；实际运行须先冻结并批准具体评价方案
PYTHONDONTWRITEBYTECODE=1 .venv/torch-gpu/bin/python -B scripts/training/evaluate_checkpoints.py --help
```

诊断的现成证据见[分辨率输入链检查](experiments/resolution_original_reference_v1/input_chain_diagnostic.json)和[SAM检查](experiments/e3_m4_sam31_smoke_v1/summary.json)。历史SAM八图脚本会重写原输出，执行前必须保护既有结果；面向新输出的诊断运行命令待补。历史 `scripts/training/uav_a_v1.py`、`src/training/mixed_sources.py` 和旧DINO线性头入口属于旧随机初始化、验证选best或历史协议，不能作为当前固定步比较入口。分辨率历次入口和E3不同种子续训入口有不同的哈希、恢复及输出语义，保留用于各自历史复现，不强行合并。

## 9. 研究记录与资料

- **数据及规则：**[主空间划分](data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.json)、[N237登记](configs/protocols/current/e2_n237_data_manifest_v1.json)、[154组局部配准目录](data/interim/registration/)和[A′审计](data/interim/provenance/sat154_training_blur_fit_v1/feasibility_audit_20261207.json)。
- **参数选择及失败修复：**[DINO早期开发](experiments/dino_lvd_an237_seed17_development_400_v1/)、[E3恢复记录](experiments/e3_seed17_budget_400_continuation_v1/)、[SAM失败及修复](experiments/e3_m4_online_integration_smoke_v1/)；当前SAM候选配置保留早期认证阻塞状态，后续[实际推理检查](experiments/e3_m4_sam31_smoke_v1/summary.json)已完成，两者记录不同时间点。
- **既有测试访问：**[历史DeepLab](experiments/results/uav_A_v1_test_summary.json)、[历史SegFormer](experiments/results/uav_segformer_A_v1_test_summary.json)、[历史DINO](experiments/results/dinov3_linear_A_v1_test_summary.json)及第5节两骨干正式结果。历史A484验证选best结果不等于当前N237固定末次协议；历史结果公布时间限制全程盲测说法。
- **数据和第三方许可：**[CAS数据集论文](https://doi.org/10.1038/s41597-023-02847-z)、[GDCLD数据集论文](https://doi.org/10.5194/essd-16-4817-2024)；DINO模型卡和许可证在本地 `weights/dinov3/` 对应目录，SAM官方代码及许可在独立资产目录，SegFormer预训练来源及许可元数据见[配置](configs/protocols/current/segformer_mit_b2_imagenet_v1.json)。使用或分发时以各来源许可为准。
