# 卫星到无人机的跨平台滑坡分割

本项目研究跨平台、跨地域滑坡分割的**性能差距及无目标训练标签适配**。DeepLab/SegFormer 与 DINO 两版本 N237 四单元三种子已完成既有目标测试和空间统计；分辨率匹配/失配、DACS、MIC及M4匹配对照已完成三种子开发。零样本对照及适配正式评价尚未完成，E4外部评价留待下周。

## 1. 项目概述

卫星影像与无人机影像在观测平台、地域、采样尺度及标注上存在差异，跨来源训练模型直接用于目标无人机区域时可能产生性能落差。本项目围绕三个问题展开：

1. 在样本量控制下，平台、地域及其交互与目标分割性能有什么关系？
2. 合成分辨率匹配或失配会怎样改变开发域结果，能否辨识真实平台差距中的分辨率作用？
3. 不使用目标训练人工标签的适配能否相对公平对照改善性能，结论能否推广到独立事件？

研究范围包括数据审计和空间隔离（E0）、有监督参考（E1）、四单元与分辨率比较（E2）、无标签目标适配（E3）以及独立事件验证（E4）。预期成果是可追溯的数据与协议、分阶段比较结果、适配方法和有边界的结论；项目不以追求数据集最高分为唯一目标。

## 2. 当前状态摘要

**核验日期：2026-12-09。** 下表的“开发验证”不等于最终测试；模型训练、评价和统计分别计数。历史配置的 `status` 记录其冻结或编写时状态，后续成果以对应运行结果为准，不反向改写历史配置。

| 阶段 | 目标 | 已完成成果 | 当前完成层级 | 剩余工作 |
|---|---|---|---|---|
| E0 | 数据质量、空间划分、配准及有效区 | 冻结主任务划分与N237清单；已有NoData、局部配准、哈希和缓冲审计 | 实现、既有数据检查 | 披露局部配准与跨来源地理覆盖限制 |
| E1 | 目标域有监督参考 | DeepLab A_N237/A484、SegFormer A_N237各三种子及既有目标测试 | 训练、最终评价、统计 | 参考不是保证达到的数值上界 |
| E2 | 分离平台与地域差异，探索分辨率 | DeepLab/SegFormer及DINO两版本四单元三种子目标测试和统计；分辨率两来源三种子开发完成 | 目标评价与统计；分辨率开发 | A′统一σ不可辨识，后续处理待学长确认；模型计算预算不同 |
| E3 | 无目标训练人工标签适配 | 项目条件下DACS及DACS+MIC三种子开发完成；[数值设置匹配的源域续训和基础EMA共同对照](experiments/e3_dacs_matched_controls_v1/summary.json)各三种子完成；M2、简化ClassMix有既有开发记录 | 400步固定端点开发验证与共同对照 | 零样本对照及适配最终评价和空间统计待完成 |
| M4 / 零样本 | M4三种子匹配开发完成，零样本待开展 | 原图教师EMA与SAM在线精修配对；τ由seed17开发集选择 | 开发完成 | 同一区域开发重复，正式评价待统一安排 |
| E4 | 独立事件外部验证 | 保留GDCLD Lushan资产与探索性对齐审计 | 数据准备和探索检查 | 留待下周；核实CRS、有效区及独立事件，正式整景评价和统计未完成 |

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
- 149张主任务测试图块已用于既有正式评价；今后的适配评价须先冻结模型、参数、检查点与评价规则，不根据测试成绩返回调参。E4保留区不作为开发数据。
- **测试访问已有历史。** 历史A484、DeepLab/SegFormer和其他既有评价曾使用主任务测试；DINO矩阵本轮在冻结方案后评价，整个研究不能称为全程盲测。DACS、MIC及M4仍为开发验证，正式评价与空间统计待统一安排。既有记录不是对所有历史操作系统访问的完整审计。

### 指标和不确定性

训练/开发验证按图块有效像素池化，重叠可能重复计数。已有正式目标测试对重叠图块的预测概率先做网格融合，再以0.5阈值分类；DeepLab四单元共用149张图块、12,266,695个唯一有效像素。空间统计使用28个非空、边长833原始像素的空间块，按标称0.6m约500m；种子20261127、10,000次配对空间bootstrap，各模型共用抽样序列，先累计块计数重算IoU，再汇总种子和效应。空间置信区间条件于当前区域和固定模型，不等同训练种子样本标准差或跨地域泛化保证。

## 4. 已完成工作

- **数据审计与配准：**完成冻结空间清单、E2等样本清单、NoData规则及B局部配准/缓冲审计；证据见[清单汇总](data/interim/splits/e2_equal237_candidates_v1/summary.json)、[配准目录](data/interim/registration/)及[已有哈希核验](data/interim/audits/e0_e3_inventory_hash_check_20261205.json)。
- **预训练基线及实现诊断：**DeepLab/ResNet-50、SegFormer/MiT-B2均使用ImageNet预训练编码器、随机分割头、基础几何增强、Adam 1e-4和末次检查点；固定预算分别为400、200次成功更新，batch8、FP32。早期A484单种子3000步无增强/增强对照和随机划分重叠诊断是历史开发证据，不等于当前E2协议。详见[3000步对照](experiments/uav_A484_pretrain_compare_Lusxvnfp/summary.json)和[随机划分诊断](experiments/uav_A_random_split_diagnostic_gBuidxzm/summary.json)。
- **E2两骨干：**完成A/B/C/D各三种子训练、既有正式目标测试及配对空间统计；原始结果为[DeepLab汇总](experiments/deeplab_n237_target_test_xYpsv4Wh/summary.json)和[SegFormer汇总](experiments/segformer_n237_target_test_J6T3HoXi/summary.json)。
- **DINO两版本：**LVD1689M、SAT493M分别完成A/B/C/D × 17/42/123共24个冻结编码器线性头训练与目标测试及空间统计，其中LVD A seed17参与过预算开发并复用经恢复审计的运行。见[矩阵清单](experiments/dinov3_n237_controlled_800_v1/matrix_inventory.json)、[测试冻结方案](configs/protocols/current/dinov3_n237_target_test_frozen_v1.json)和[测试结果](experiments/dinov3_n237_target_test_final_v1/summary.json)。
- **分辨率：**已完成Moxi town、Jiuzhai各五训练档、三种子的预定匹配/失配开发比较，seed17探索后固定重复方案；见[比较结果](experiments/resolution_three_seed_development_v1/paired_comparisons.json)及[逐种子CSV](experiments/resolution_three_seed_development_v1/paired_comparisons.csv)。A′的统一额外模糊σ当前**不可辨识**，不是σ=0，也不是贡献为零，见[A′可行性审计](data/interim/provenance/sat154_training_blur_fit_v1/feasibility_audit_20261207.json)。
- **E3开发：**从对应种子的D237模型出发，完成额外400步的源域续训、M2逐通道CDF匹配、基础EMA和简化二分类ClassMix三种子开发；结果见[seed17](experiments/e3_seed17_budget_400_continuation_v1/summary.json)及[seed42/123](experiments/e3_seed42_123_budget_400_continuation_v1/summary.json)。M2不是FDA，基础EMA及简化ClassMix不是完整DACS或MIC。
- **M4匹配开发：**八组400步固定端点已完成。τ=0.5由seed17及同一区域开发集按预定规则选择；原图教师匹配M3与M4的对照及限制见第5节。[逐种子结果与运行统计](experiments/e3_m3_original_m4_400_v1/comparison.json)、[中断重启记录](experiments/e3_m3_original_m4_restart_v1/restart.json)。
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

### DINO矩阵目标测试及析因统计

下表为149张主测试的去重拼图IoU（%），三种子均值±样本标准差；逐种子的IoU/F1/Precision/Recall/Boundary F1和访问记录见[完整结果](experiments/dinov3_n237_target_test_final_v1/summary.json)。使用对应编码器归一化、0.5阈值、原28个空间块和10,000次配对空间bootstrap；LVD A seed17参与预算开发，主测试此前也已有访问，不能称为全程盲测。

| 编码器 | A | B | C | D |
|---|---:|---:|---:|---:|
| LVD1689M | 16.50±0.71 | 5.51±0.71 | 17.96±0.35 | 10.84±1.24 |
| SAT493M | 11.71±0.88 | 3.01±0.46 | 19.42±0.23 | 2.76±0.56 |

| 对比，IoU百分点 | LVD及95%空间区间 | SAT及95%空间区间 |
|---|---:|---:|
| 同址A−B | +10.99 [5.78,16.09] | +8.70 [4.40,12.63] |
| 平台：卫星−无人机 | −9.05 [−14.20,−4.67] | −12.68 [−17.71,−7.77] |
| 地域：其他−目标 | +3.40 [0.14,7.47] | +3.73 [−0.14,7.78] |
| 平台×地域交互 | +3.87 [−0.97,8.51] | −7.96 [−14.95,−2.23] |

空间区间条件于当前区域和固定模型，不代表跨事件不确定性；种子样本标准差另列。DINO冻结编码器、只训练线性头800×4，DeepLab/SegFormer训练全网络且分别为400×8/200×8；曝光量相近不代表计算或优化预算相同。原DeepLab评价器的冻结源码与当前版本仅有SegFormer预处理检查差异；本轮使用原快照的读图及输入函数、原拼图/边界/统计实现，适配本批DINO头检查点格式。

### DINO A单元开发验证

下表为**71张开发验证图块**的有效像素池化IoU（%），三个种子的均值±样本标准差；完整逐种子和训练身份见[矩阵清单](experiments/dinov3_n237_controlled_800_v1/matrix_inventory.json)。

| 版本 | seed17 / 42 / 123 | 均值±SD |
|---|---|---:|
| LVD1689M | 27.72 / 29.74 / 29.40 | 28.95±1.08 |
| SAT493M | 16.18 / 20.00 / 21.81 | 19.33±2.87 |

800步在LVD A seed17开发观察后确定；冻结编码器线性头、batch4与全网络DeepLab/SegFormer训练不构成相同计算或优化预算。该表仅报告A单元开发验证；B/C/D未进行对应目标开发验证。四单元的正式目标测试与析因统计已完成，见上一节。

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

### E3 400步开发汇总

以下均为71张开发验证图块的有效像素池化IoU（%），三个种子的均值±**种子样本标准差**；差值使用同种子配对的IoU百分点。各组均从对应E2 D初始化并训练额外400步，取最终学生；400步不代表训练充分。

**共同数值设置的DACS/MIC比较：**采用匹配的源域续训和基础EMA共同对照；DACS另外使用类别混合、强增强、置信权重和自适应EMA，MIC在DACS上增加掩码一致性损失。

| 方法 | 开发IoU（%，均值±种子样本标准差） | 主要比较 |
|---|---:|---|
| 匹配源域续训 | 14.13±7.55 | 共同数值设置的源域对照 |
| 匹配基础EMA | 11.15±4.54 | 共同数值设置的基础EMA对照 |
| DACS | 24.77±5.21 | 相对匹配源域续训+10.64个百分点；相对匹配基础EMA+13.62个百分点 |
| DACS+MIC | 28.91±7.33 | 相对DACS+4.14个百分点；seed17为−0.56个百分点 |

DACS相对匹配源域续训在seed42为−1.02个百分点；MIC相对DACS在seed17下降，不能称为所有种子稳定提升。[匹配对照及历史比较](experiments/e3_dacs_matched_controls_v1/summary.json)、[DACS逐种子](experiments/e3_dacs_mechanism_development_v1/summary.json)和[MIC逐种子](experiments/e3_mic_development_v1/summary.json)保留配置、运行成本和访问证据。历史对照与新对照的设置不同，只作历史说明。

**原图教师M3/M4比较：**M3以原图作为教师输入，M4在相同EMA基础上增加SAM3.1在线精修；标签和有效区的变化属于M4方法差异。历史增强视图EMA及DACS/MIC不作为该组的完全匹配对照。

| 方法 | 开发IoU（%，均值±种子样本标准差） | 相对匹配M3 |
|---|---:|---:|
| 原图教师匹配M3 | 11.98±1.16 | — |
| M4，τ=0.5 | 17.31±4.66 | +5.33个百分点，三种子均为正 |

M4三个种子的Precision均下降。τ由seed17及同一区域开发集从0.4/0.5/0.6中按预定规则选出，seed42/123也是同一区域开发重复，不能代表独立区域或正式测试收益。seed42 M4中断时没有完整恢复点，之后从原始E2 D重新初始化训练，**不是完整续训**；[结果及运行统计](experiments/e3_m3_original_m4_400_v1/comparison.json)、[τ选择](experiments/e3_m3_original_m4_400_v1/tau_selection.json)、[重启记录](experiments/e3_m3_original_m4_restart_v1/restart.json)。

**历史开发对照：**原源域续训、M2逐通道CDF匹配、增强视图基础EMA及简化ClassMix的结果保留在[seed17](experiments/e3_seed17_budget_400_continuation_v1/summary.json)和[seed42/123](experiments/e3_seed42_123_budget_400_continuation_v1/summary.json)。M2在三个种子均低于当时源域对照；EMA和简化ClassMix的配对差值跨种子方向不一。这些历史数值不与上面两组混排为完全匹配比较。

### DACS机制核对与实现状态

依据[DACS原论文](https://openaccess.thecvf.com/content/WACV2021/papers/Tranheden_DACS_Domain_Adaptation_via_Cross-Domain_Mixed_Sampling_WACV_2021_paper.pdf)及[官方代码固定版本 `cc6a87f`](https://github.com/vikolss/DACS/tree/cc6a87f23b1c81ae32edad767b9772258774a974)：源标签选取约一半出现的类别，粘贴到目标伪标签图；源监督损失与混合损失共同训练，混合图使用颜色扰动及高斯模糊。论文伪代码写当前网络产生伪标签；该官方版本实际使用EMA教师，更新系数前期为 `min(1-1/(迭代+1), 0.99)`。官方实现以0.968阈值下的高置信比例给目标伪标签统一加权，源标签区域权重为1，并非逐像素丢弃所有低置信预测。

现有EMA实现覆盖教师和伪标签，简化ClassMix覆盖源类别混合，但使用逐像素置信筛选，缺少上述统一置信权重和混合后强增强，不能直接改名为DACS。新增独立[机制实现](src/training/e3_dacs.py)采用EMA、二分类ClassMix、统一置信加权和颜色/模糊增强，源/目标有效区随混合传播；原实现未改动。它有意沿用项目DeepLabV3+/ResNet-50、ImageNet初始化、BCE+Dice、冻结学生BN和现有E3数据设置，不同于论文的多类交叉熵、DeepLab-v2/ResNet-101、SGD与长预算。候选实现使用现有0.95阈值、逐图有效目标像素置信比例、教师eval及EMA浮点缓冲；官方代码采用0.968、批次比例且教师处于train模式。二分类加权Dice及NoData处理是项目扩展，故只能称为项目条件下的DACS机制复现，不是论文成绩复现。

[候选配置](configs/protocols/current/e3_dacs_mechanism_candidate_v1.json)经CPU合成及真实GPU小批恢复重放检查后，固定为[本轮开发方案](experiments/e3_dacs_mechanism_development_v1/frozen_config.json)：三个种子各从对应E2 D末次模型开始，额外400次成功更新，D237有标签源域与A484无标签影像，固定0.5阈值仅在终点评价71张开发验证图块。训练入口为[run_e3_dacs_development_v1.py](scripts/training/run_e3_dacs_development_v1.py)，[恢复入口](scripts/training/resume_e3_dacs_development_v1.py)核验并跳过已完成种子；若评价中断，访问标记阻止自动重复评价。[检查记录](experiments/e3_dacs_mechanism_checks_v1/result.json)和[结果汇总](experiments/e3_dacs_mechanism_development_v1/summary.json)保留恢复、访问、损失、覆盖和资源证据。三个种子均完成，未打开主测试或E4。400步只是受控开发端点。

| 种子 | 开发验证 IoU / F1 / Precision / Recall（%） | 相对初始IoU | 相对匹配源域续训IoU | 相对匹配基础EMA IoU |
|---|---:|---:|---:|---:|
| 17 | 30.39 / 46.61 / 41.61 / 52.98 | +18.92点 | +24.27点 | +17.51点 |
| 42 | 20.10 / 33.47 / 46.62 / 26.11 | +9.01点 | −1.02点 | +5.53点 |
| 123 | 23.83 / 38.48 / 69.51 / 26.61 | +19.05点 | +8.66点 | +17.83点 |
| 均值±样本标准差 | 24.77±5.21 / 39.52±6.63 / 52.58±14.87 / 35.23±15.37 | +15.66±5.76点 | +10.64±12.76点 | +13.62±7.01点 |

上述主比较使用[新匹配共同对照](experiments/e3_dacs_matched_controls_v1/summary.json)：相对源域续训均值+10.64点，seed42为−1.02点；相对基础EMA均值+13.62点，三个种子均为正。历史对照对应的旧差值分别为+15.01和+14.28点，仅作历史记录。历史/新源域续训seed42分别为7.51%和21.12%；差异原因未确定，不推测归因。历史对照在200步评价后续训且未完整记录确定性/TF32开关；新共同对照与DACS共享确定性FP32、禁用TF32、初始化及源域轨迹。方法特有的混合、强增强、置信权重和自适应EMA仍不同；强模糊会影响有效区边缘附近的影像值。这是开发集结果，不能据此选择测试方案或宣称普遍收益。

### MIC机制与项目适配

依据[MIC论文](https://openaccess.thecvf.com/content/CVPR2023/papers/Hoyer_MIC_Masked_Image_Consistency_for_Context-Enhanced_Domain_Adaptation_CVPR_2023_paper.pdf)及[官方代码固定版本 `2f932a9`](https://github.com/lhoyer/MIC/tree/2f932a98b5dd9f598aaeb32411863ceea0809314)：MIC作为基础UDA的附加损失，教师用完整目标影像生成伪标签和置信权重，学生对先颜色增强再进行64像素块随机遮挡的目标影像预测；参考配置遮挡概率0.7、损失权重1，并在整个有效目标区域计算一致性，而非只对遮挡像素计算。遮挡值为归一化后的0。

本项目的[独立MIC分支](src/training/e3_mic.py)叠加在既有DACS损失上，复用其完整图EMA教师、二分类伪标签和仅基于有效像素的逐图置信比例；保留原DACS混合、强增强、权重及损失。MIC的掩码/颜色增强使用独立随机流，额外学生前向保存并恢复Torch随机状态；关闭MIC时走原DACS路径。项目使用二分类加权BCE+Dice、置信阈值0.95、DACS教师上限0.99和冻结学生BN，区别于参考配置中的多类交叉熵、0.968阈值与0.999教师；采用DeepLabV3+/ResNet-50、D237/A484及400步预算，不声称复现论文成绩。颜色模糊可能影响有效区边缘附近的影像值。

[固定开发方案](experiments/e3_mic_development_v1/frozen_config.json)从对应E2 D初始模型和新优化器开始，三个种子各额外400步，最后一次学生模型仅评价既定71张开发验证块；[检查记录](experiments/e3_mic_checks_v1/result.json)和[结果汇总](experiments/e3_mic_development_v1/summary.json)保留恢复、访问、损失、掩码和资源证据。MIC关闭时与DACS更新一致，MIC额外前向不改变基础随机流；三种子源/目标采样轨迹及逐段基础混合像素计数核对通过。未打开主测试或E4。

| 种子 | DACS+MIC开发验证 IoU / F1 / Precision / Recall（%） | 相对DACS IoU | 相对匹配源域续训 IoU | 相对匹配基础EMA IoU |
|---|---:|---:|---:|---:|
| 17 | 29.83 / 45.95 / 35.71 / 64.42 | −0.56点 | +23.71点 | +16.95点 |
| 42 | 21.17 / 34.94 / 54.13 / 25.79 | +1.07点 | +0.05点 | +6.60点 |
| 123 | 35.74 / 52.66 / 55.64 / 49.98 | +11.91点 | +20.57点 | +29.74点 |
| 均值±样本标准差 | 28.91±7.33 / 44.52±8.95 / 48.49±11.09 / 46.73±19.52 | +4.14±6.78点 | +14.78±12.85点 | +17.76±11.59点 |

相对DACS的开发集差值跨种子方向不一致，平均增益主要来自seed123；本结果不证明稳定收益或跨域泛化。400步只是受控开发端点，没有依据中间结果调整参数。

### 证据支持与不能推出的结论

**现有证据支持：**在当前数据组成和固定目标测试区，两骨干的四单元平台、地域和交互比较具有所列空间统计；合成退化与训练/输入匹配会改变当前开发域预测；M2有一致的开发负结果，EMA与简化ClassMix存在种子差异。

**尚不能推出：**同址平台差距方向已确定，或区间跨零意味着等效；平台与地域效应可脱离交互解释成单一纯因果因素；合成退化能换算真实传感器对平台差距的贡献；分辨率或适配结果已跨地区推广。A′统一σ不可辨识，不将未估计的贡献写为零；也不将开发验证包装成正式测试。

## 6. 当前问题与限制

| 类型与问题 | 已有证据 | 对结论的影响 | 拟处理方式 |
|---|---|---|---|
| 工程：环境与历史资产 | 环境版本有记录但未完整锁定；历史DeepLab/SegFormer的6个 `best.pt` 原路径及早期3000步无增强端点原路径未找到 | 历史汇总不等于完整可重放运行 | 核对备份，记录依赖与源码快照；不伪称文件不存在于所有备份 |
| 工程：源码和恢复兼容 | 共享训练器后来变化，历史运行含源码哈希保护；SegFormer从零完成，端到端中断恢复证据有限 | 直接用当前代码重放可能失败 | 使用各运行对应快照和哈希；不绕过保护 |
| 实验：适配正式评价 | DINO 24模型目标测试及统计已完成；DACS/MIC与M4均完成三种子开发 | 不能把适配开发结果当正式测试收益 | 适配评价方案统一冻结后再执行 |
| 不可辨识：A′与真实分辨率 | 154是连通组编号；8个训练窗口中5个最优值在零边界，局部配准和插值影响拟合 | 统一σ及真实平台差距解释比例未知 | 保留不可辨识结论，不无边界追σ或填零 |
| 必须披露：预算和开发选择 | DeepLab 400×8、SegFormer 200×8、冻结DINO头800×4；部分种子及分辨率方案参与开发 | 曝光次数不等于相同计算/收敛；验证不是独立确认 | 分骨干报告预算与选择历史，不把开发结果用于无条件跨骨干排序 |
| 必须披露：测试历史与地理外推 | 主测试已有历史访问；分辨率两来源各一个相对连通组，跨来源重叠和GDCLD CRS未完全确认 | 不能称全程盲测或跨事件泛化已证实 | 保留访问历史；正式方案冻结后评价，E4先核对数据与有效区 |

## 7. 后续工作与优先级

以下是待规划任务，不代表本次运行授权。DACS/MIC是已确认的任务书要求；原任务书与反馈原件仍需归档，以核对细则和排期。

**本周剩余事项：**整理GitHub上传范围和轻量结果，核对环境、权重及历史缺失检查点的可追溯性；A′统一σ不可辨识，后续处理待学长确认。零样本对照以及适配方法的最终评价和空间统计尚未完成，须先冻结具体方案。

**下周及后续：**E4留待下周，先核实GDCLD影像/标签对齐、CRS和有效区，再冻结独立事件及整景评价。已有探索性对齐不等于完成外部评价。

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
| DINO | [矩阵入口](scripts/training/run_dinov3_n237_controlled_800_v1.py)、[测试冻结方案](configs/protocols/current/dinov3_n237_target_test_frozen_v1.json) | 24模型目标测试和统计已完成；头需对应LVD/SAT冻结编码器和各自归一化 |
| 分辨率 | [三种子入口](scripts/training/run_resolution_three_seed_development_v1.py)、[冻结配置](configs/protocols/current/resolution_three_seed_development_v1.json) | 固定运行已完成且拒绝覆盖；[只读结果](experiments/resolution_three_seed_development_v1/paired_comparisons.json)优先 |
| E3/M4 | [EMA实现](src/training/e3_ema_self_training.py)、[ClassMix实现](src/training/e3_classmix.py)、[M3/M4开发入口](scripts/training/run_e3_m4_matched_400_v1.py) | 原图教师匹配三种子开发已完成；正式评价方案待定 |
| 正式目标评价 | [通用入口](scripts/training/evaluate_checkpoints.py)、[本批DINO入口](scripts/training/evaluate_dinov3_n237_final_v1.py) | 固定方案和输出后执行；本批DINO结果已完成并保留逐模型记录 |
| E4 | [GDCLD CRS假设](data/interim/audits/gdcld_lushan_crs_hypothesis.json)、[对齐探索](data/interim/audits/gdcld_lushan_positive_alignment.json) | 正式整景评价入口和协议待补 |

原始影像和标签位于本机 `data/raw/`，ResNet-50、MiT-B2与DINO预训练权重位于 `weights/`，SAM代码及依赖位于 `/root/autodl-tmp/sam3_m4_assets/`；这些资产、虚拟环境和大型检查点不随Git分发。运行记录使用本机绝对路径，迁移时须逐项核对。现有环境记录包括Python 3.12.3、PyTorch 2.8.0+cu128、SMP 0.5.0；SAM另用NumPy 1.26.4、SciPy 1.15.3、timm 1.0.24。环境尚未完整锁定。

**上传准备：**本页部分结果链接指向本机被Git忽略的 `experiments/` 目录，直接上传README不会同时发布这些结果；需先单独审阅并选择轻量JSON/CSV及其引用依赖。权重、原始影像、缓存和完整恢复状态不作为上传内容；仓库现有忽略规则不能代替对拟暂存文件及凭据的逐项检查。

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
