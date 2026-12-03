# 卫星到无人机的跨平台滑坡分割

本项目研究卫星训练数据向无人机滑坡分割迁移时的平台、地域与影像分辨率差异，并计划开展无目标训练标签适配与独立事件外部验证。研究依据为任务书及学长反馈；[研究协议](docs/current_protocol.md)的部分阶段描述待同步，当前完成状态如下。

**更新日期：2026-12-04**

**当前阶段：DeepLab与SegFormer的N237四单元三种子训练、目标测试及析因统计已完成；DeepLab A484样本量对照和E3基础方法开发对照已完成。SAM 3.1八图精修接口冒烟检查已通过，尚未开展正式M4适配训练。154组模糊拟合未支持统一σ，A′暂不执行。**

## 数据与实验设计

Moxitaidi UAV-0.6m共有984对512×512图块：冻结训练池484、验证71、测试149、缓冲57，其他223张排除。A484是样本量参考，不代替A_N等量训练。冻结划分及哈希见[空间清单](data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv)和[元数据](data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.json)。

| E2单元 | 训练来源 | 采用数量 |
|---|---|---:|
| A_N | Moxitaidi UAV-0.6m训练池 | 237 |
| B | 同址 Moxitaidi SAT：154组234张、156组3张 | 237 |
| C | Jiuzhai UAV-0.5m 119、Longxi UAV 118 | 237 |
| D | Mengdong 48、Hokkaido 48、Palu 47、Lombok 47、Longxi SAT 47 | 237 |

B从原稳健238张候选中剔除 `Moxitaidi_Satellite100.tif`，分别沿用154、156组实测变换，不统一按两倍尺度上采样。237张均通过既有512像素缓冲及额外128像素敏感性检查，与冻结buffer图块的保守包围盒无相交；局部变换及敏感性边距不是全局配准误差界。旧N=238清单保留作历史证据，不再是当前执行方案。

四份[采用清单](data/interim/splits/e2_equal237_candidates_v1/)由[数据采用记录](configs/protocols/current/e2_n237_data_manifest_v1.json)固定哈希，抽样种子17。A从484张训练池抽取；C/D来源内部按有效区正类比例分层、最大余数分配、不放回抽样。各模型和训练种子复用同一套清单；原候选生成记录的状态字段保留其历史含义。

## 训练与结果

正式基线使用ImageNet预训练编码器和基础几何增强；两种骨干分别在A域完成有限超参数开发，再固定同骨干各单元的设置。

| 设置 | DeepLabV3+ / ResNet-50 | SegFormer-B2 / MiT-B2 |
|---|---|---|
| 编码器 | ImageNet预训练，严格核验加载 | ImageNet预训练，332个编码器键严格核验 |
| 解码器与分割头 | 随机初始化 | 随机初始化 |
| 优化器与学习率 | Adam，0.0001 | Adam，0.0001 |
| 实际batch与精度 | 8，无梯度累积，FP32 | 8，无梯度累积，FP32 |
| 成功更新次数 | **400** | **200** |
| 最终模型 | 最后一个 `last.pt`，无early stopping或验证选模 | 同左 |
| 训练种子 | 17、42、123 | 17、42、123 |
| 新协议完成范围 | A_N/B/C/D、A484对照及正式测试 | A_N/B/C/D训练及正式目标测试 |

两者均使用RGB/255后ImageNet mean/std归一化；同步水平/竖直翻转及90°整数倍旋转，评价关闭增强。损失为有效像素BCE均值加**批次汇总**soft Dice。SegFormer将128×128 logits双线性上采样到512×512，标签与有效区不插值。400/200步是有限A域开发后选择的统一实验预算，不宣称最优，也不代表两个架构计算量或收敛程度相同。

DeepLab设置见[正式配置](configs/protocols/current/e2_n237_deeplab_formal_v1.json)。服务器端SegFormer正式配置为 `configs/protocols/current/e2_n237_segformer_formal_v1.json`。B/C/D不使用目标验证标签选模；71张验证仅用于A域开发及开发域结果报告。

### DeepLab N237正式目标测试

下表为三个种子的均值±样本标准差，单位为%；IoU的95%空间区间针对重采样后的三种子均值，单独报告。

| 单元 | IoU | IoU 95%空间区间 | F1 | Precision | Recall | Boundary F1 |
|---|---:|---|---:|---:|---:|---:|
| A_N | 28.12 ± 2.50 | [18.81, 36.32] | 43.86 ± 3.07 | 63.69 ± 4.69 | 33.54 ± 3.23 | 8.70 ± 1.54 |
| B | 25.17 ± 3.70 | [18.80, 30.82] | 40.13 ± 4.65 | 43.74 ± 8.45 | 37.37 ± 2.57 | 6.60 ± 1.05 |
| C | 28.02 ± 6.16 | [20.80, 34.90] | 43.52 ± 7.70 | 42.54 ± 2.81 | 46.71 ± 15.20 | 7.97 ± 0.78 |
| D | 5.52 ± 1.11 | [2.23, 10.19] | 10.45 ± 1.99 | 60.18 ± 5.01 | 5.74 ± 1.21 | 2.36 ± 0.55 |

以A、B、C、D表示各单元三种子平均IoU，效应单位为百分点：

| 比较 | 定义 | 点估计 | 95%配对空间区间 |
|---|---|---:|---|
| 同址差距 | A−B | +2.95 | [−6.28, +11.28] |
| 平台主效应：卫星−无人机 | [(B−A)+(D−C)]/2 | −12.72 | [−17.27, −7.32] |
| 地域主效应：其他地域−目标地域 | [(C−A)+(D−B)]/2 | −9.88 | [−13.00, −6.36] |
| 交互效应 | (D−C)−(B−A) | −19.54 | [−32.62, −5.46] |

同址差距点估计小于5个百分点，但区间跨零且较宽，不能据此证明等效或确定A的优势。平台、地域主效应及交互效应须联合解释，不能单凭主效应点估计确定主导因素。A_N是目标域有标注参考，不保证对所有配置构成数值上界。以上仅为DeepLab结论。

服务器端正式结果：`experiments/deeplab_n237_target_test_xYpsv4Wh/summary.json`。

SegFormer四单元三种子正式目标测试也已完成，使用独立配置及相同空间统计规则；服务器端结果为 `experiments/segformer_n237_target_test_J6T3HoXi/summary.json`。该结果不代替其他骨干的实验。

### DeepLab样本量对照

A484与A_N均采用同一预训练、增强及400步设置，在相同目标测试像素和空间块上评价。

| 数据量 | 测试IoU均值±种子标准差 | IoU 95%空间区间 | F1 | Precision | Recall | Boundary F1 |
|---|---:|---|---:|---:|---:|---:|
| A484 | 30.06 ± 6.08 | [22.77, 36.86] | 46.00 ± 7.37 | 56.74 ± 9.89 | 38.69 ± 5.91 | 9.71 ± 1.56 |
| A_N237 | 28.12 ± 2.50 | [18.81, 36.32] | 43.86 ± 3.07 | 63.69 ± 4.69 | 33.54 ± 3.23 | 8.70 ± 1.54 |

A484−A_N237为 **+1.94个百分点**，95%配对空间区间 **[−0.97, +5.46]**，未确定正向收益。固定预算约3200次图块曝光，分别约6.61轮和13.50轮；不能把差异解释为排除重复曝光机制的纯样本量因果效应。服务器端汇总：`experiments/uav_A484_fixed400_target_test_DSgeMsXa/summary.json`。

### A域训练与验证

以下IoU为三种子均值±样本标准差：

| 模型及数据量 | 训练IoU | 验证IoU |
|---|---:|---:|
| DeepLab A_N237，400步 | 75.71% ± 2.26% | 44.00% ± 1.43% |
| DeepLab A484，400步 | 75.49% ± 0.90% | 46.69% ± 3.70% |
| SegFormer A_N237，200步 | 70.06% ± 0.11% | 41.07% ± 3.86% |

验证集属于超参数开发域，不是独立测试。DeepLab A_N seed42复用了核验一致的400步确认运行，期间观察过验证曲线；检查支持观察未改变训练状态或随机过程。SegFormer seed17、42参与过A域开发，正式200步运行未使用验证选模。服务器端SegFormer汇总：`experiments/uav_AN237_segformer_formal200_Qo2x6Vtf/summary.json`。

### 随机划分辅助诊断与历史结果

仅将A原训练池484张与验证池71张合并后随机划分，未引入正式测试或buffer；DeepLab单种子400步的随机训练/诊断验证IoU为72.00%/70.16%。按几何覆盖并集，训练共享像素占诊断验证覆盖的96.47%，全部71张诊断验证图块均与训练区域重叠；该统计包含可能的NoData。

该实验只作辅助诊断，不能作为无泄漏正式结果，也不是CAS全部UAV子集的严格复现。训练样本量与组成也发生变化，不能把差异完全归因于重叠。正式空间划分保持不变。

历史DeepLab/SegFormer随机初始化、早停及验证选 `best.pt` 的结果，以及旧DINOv3冻结编码器线性头的epoch/验证选模结果，均不计入新协议正式比较：[DeepLab历史汇总](experiments/results/uav_A_v1_test_summary.json)、[SegFormer历史汇总](experiments/results/uav_segformer_A_v1_test_summary.json)、[DINOv3历史汇总](experiments/results/dinov3_linear_A_v1_test_summary.json)。归档汇总不应冒充完整原始运行链。

### E3开发与SAM 3.1接口检查

DeepLab的source-only、M2、基础EMA和简化ClassMix三种子开发对照及一次EMA正类阈值敏感性检查已完成；71张验证仍是开发域，并非独立测试。ClassMix是简化实现，不称为完整DACS复现。

SAM 3.1 `sam3.1_multiplex.pt`大小为3,502,755,717字节，SHA256为 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`，已与官方记录一致。固定8张A训练影像的GPU接口检查完成：7个提示框、5个候选掩码，4个接受、3个因无候选拒绝。检查只证明流程可运行；没有目标标签，不能证明分割质量提升或声称找回无提示框的漏检目标。固定清单及规则为 `configs/protocols/current/e3_m4_sam31_box_candidate_v1.json`，其status保留执行前的凭据阻塞状态；服务器端逐图统计、可视化及失败/修复记录位于 `experiments/e3_m4_sam31_smoke_v1/`。

SAM官方代码revision为 `31cb7e624e4fe95301b1be1d4e809111593d2e45`；环境为Python 3.12.3、PyTorch 2.8.0+cu128、NumPy 1.26.4、SciPy 1.15.3、timm 1.0.24，附加依赖和代码隔离在 `/root/autodl-tmp/sam3_m4_assets/`。加载时从检查点的复数位置编码派生64个非参数实部/虚部缓冲区，再严格加载并逐值核验全部1687项；会话兼容层仅移除官方模型不支持的 `offload_state_to_cpu=False` 参数，注意力使用官方 `use_fa3=False` 回退。原始失败日志及修复检查均予保留。

八图实测的入口原文保存在[源码快照](reproducibility/sources/1e7a4517f847187b59917ded750eaa33416a05199b6b12e1b308cd7f3d458d3a/check_e3_m4_sam31.py)。当前入口仅将该快照依赖的配置路径和JSON写入助手改为本地定义，去除对E3训练队列脚本的导入；实际推理与筛选代码未更改。

以下命令使用已核验的本地权重重新运行同一八图检查；它会重写该检查目录的统计和可视化，复核时应先保留已有结果：

```bash
PYTHONPATH=/root/autodl-tmp/sam3_m4_assets/python_deps:/root/autodl-tmp/sam3_m4_assets/sam3:. MPLBACKEND=Agg .venv/torch-gpu/bin/python -u -B scripts/training/check_e3_m4_sam31.py
```

## 评价规则与边界

- 离线NoData仅忽略与边缘四连通的纯黑背景，保留白色及标签正类；标签辅助的离线有效区与无标签推理有效区不能混用。
- 训练/验证按有效图块像素汇总，重叠可能重复计数；正式测试按网格融合有效贡献的预测概率，等权平均后以0.5阈值分类，每个有效拼图像素只计一次。
- DeepLab12模型共用149张目标测试图块及 **12,266,695个唯一有效像素**；文件SHA256与历史记录一致。
- 指标为IoU、F1、Precision、Recall及Boundary F1；边界容差2个原始像素，沿用既定覆盖边界处理。
- 采用28个非空、边长833像素的空间块；按标称0.6 m/像素约500 m，并非独立测得物理尺度。
- 固定随机种子20261127、10,000次配对空间bootstrap，共用重采样序列；先累计块计数重算各模型IoU，再汇总种子及计算效应，不简单平均块IoU。
- 种子标准差与空间区间分别描述训练随机性和当前测试区域的空间不确定性；空间区间条件于固定模型，不构成跨地区泛化保证。
- 后续不得根据已公布测试结果调整既有训练配置。DeepLab测试结果早于SegFormer预算冻结已公布；SegFormer开发记录基于A验证，但不应将整个跨模型过程描述为完全盲测。

## 尺度审计与剩余工作

154组已完成8个训练范围窗口的相对模糊拟合，中位数σ=0，四分位范围0–0.3个UAV原始像素；5个窗口最优值在零边界，只有一个窗口较稳定支持正σ。插值、局部配准偏差及窗口残差限制解释，不能稳定支持“154组卫星普遍更模糊”或统一σ。

**A′暂不执行，分辨率解释比例未估计，不能填写为0。** 未辨识出额外高斯模糊不等于两类影像所有清晰度特征相同。早期SAT001探索σ不能代替154组结果。服务器端记录：`data/interim/provenance/sat154_training_blur_fit_v1/fit_results.json`。

后续工作：

- 先复核SAM 3.1精修实现、固定八图结果及接口差异，再按既定实验协议确定后续步骤。
- 完成DINOv3 LVD/SAT在新预训练、增强、固定步数及最终检查点协议下的实验；旧线性头结果不算已完成。
- 冻结Moxi town/Jiuzhai 0.2 m原始空间分块和缓冲，各降质版本继承同一划分；每档训练模型分别评价原始网格影像与同档降质影像，形成失配/匹配曲线。
- 根据完整分解选择E3适配模块，落实训练不使用目标人工标签、71张验证仅用于允许的超参数选择；完成E4 GDCLD独立事件整景IoU及误报面积评价。
- C/D纯训练源不要求额外全域网格重建。绝对GSD、局部配准外推、来源标签差异及独立覆盖不同仍限制效应解释。

## 工程与入口

| 位置 | 用途 |
|---|---|
| [src/training/fixed_updates.py](src/training/fixed_updates.py) | DeepLab/SegFormer成功更新计数、数据遍历、最终检查点及恢复 |
| [scripts/training/uav_fixed_updates.py](scripts/training/uav_fixed_updates.py) | 固定步数训练入口；`--unit`与`--seed`指定单元和已登记种子 |
| [src/data/e2_training_v1.py](src/data/e2_training_v1.py) | 哈希固定的N237混合来源读取、有效区、同步增强和归一化 |
| [scripts/training/evaluate_an237_split.py](scripts/training/evaluate_an237_split.py) | A_N可信检查点的完整训练集或验证集评价 |
| [scripts/training/evaluate_checkpoints.py](scripts/training/evaluate_checkpoints.py) | 按新协议和输入哈希执行拼图去重评价 |
| [scripts/training/read_completed_results.py](scripts/training/read_completed_results.py) | 只读历史归档结果，不执行测试推理 |
| [scripts/audit/e2_build_equal237_candidates_v1.py](scripts/audit/e2_build_equal237_candidates_v1.py) | N237候选生成与核验；既有清单已采用，不需重复抽样 |

旧 [E2混合训练草案](src/training/mixed_sources.py)保留用于历史核对，仍采用旧验证选最优逻辑，不能作为当前DeepLab正式入口。`scripts/training/uav_a_v1.py`及历史协议也不代表当前四单元固定步数设置。SegFormer已接入共享固定步数训练器；DINOv3尚待新协议接入。

共享训练器及通用评价源码在SegFormer接入后已变化。旧DeepLab检查点续训及冻结评价协议不能直接用新版源码重放；须使用对应运行的源码快照和哈希校验，不得绕过保护。该兼容性限制不否定已保存结果。现有端到端恢复实证主要来自DeepLab；SegFormer三次正式运行均从零完成，尚无同类中断恢复记录。

当前服务器GPU环境为 `.venv/torch-gpu/bin/python`（PyTorch 2.8.0+cu128、SMP 0.5.0）；依赖环境尚未完整锁定。查看入口参数和运行相关单元测试：

```bash
.venv/torch-gpu/bin/python scripts/training/uav_fixed_updates.py --help
.venv/torch-gpu/bin/python scripts/training/evaluate_checkpoints.py --help
.venv/torch-gpu/bin/python -m unittest discover -s tests -p 'test_e2_n237_deeplab.py'
.venv/torch-gpu/bin/python -m unittest discover -s tests -p 'test_fixed_updates.py'
```

原始影像和标签、ZIP、权重、检查点、虚拟环境和大型缓存留在服务器，不随Git分发；运行记录中的本地路径不保证在其他机器可用。使用数据和模型时遵循各来源及权重所附许可。

## 数据来源

- [CAS Landslide Dataset](https://doi.org/10.5281/zenodo.10294997)及[数据集论文](https://doi.org/10.1038/s41597-023-02847-z)
- [GDCLD](https://doi.org/10.5281/zenodo.13612636)及[数据集论文](https://doi.org/10.5194/essd-16-4817-2024)
