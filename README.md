# 卫星到无人机的跨平台滑坡分割

本项目研究卫星训练数据向无人机滑坡分割迁移时的平台、地域与影像分辨率差异，并计划开展无目标训练标签适配与独立事件外部验证。研究依据为任务书及学长反馈；当前决议见[研究协议](docs/current_protocol.md)。

**当前阶段：E2采用N=237四单元数据清单；DeepLab共同训练设置已冻结，A_N三个种子已完成。B/C/D尚未正式训练，新协议尚未运行正式测试；后续先推进B。**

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

正式基线要求预训练和基础几何增强。DeepLabV3+/ResNet-50共同设置已冻结，见[正式配置](configs/protocols/current/e2_n237_deeplab_formal_v1.json)：

- 官方ImageNet预训练，RGB/255后按ImageNet mean/std归一化；编码器权重来源、哈希和实际加载结果需记录。
- 图像、标签和NoData有效区同步执行水平/竖直翻转及90°整数倍旋转；评价时关闭增强。
- Adam，学习率0.0001；实际batch=8、FP32；BCE加批次汇总soft Dice。
- 固定400次**成功**优化更新，无early stopping，不按验证指标选模，使用最终 `last.pt`；种子17、42、123。该预算是统一实验设置，不宣称最优。
- B/C/D训练不传入目标验证清单，不用目标验证标签选模；A_N的71张验证块仅用于允许的开发评价。

| DeepLab A_N结果 | 训练IoU | 验证IoU |
|---|---:|---:|
| 三种子均值 ± 样本标准差 | 75.71% ± 2.26% | 44.00% ± 1.43% |

结果见[A_N三种子机器汇总](experiments/uav_AN237_deeplab_fixed400_a0dildy8/summary.json)。验证集属于超参数开发域，不是独立测试结果；seed=42参与过A上的超参数开发，其已有400步最终结果经核验后复用。三种子样本标准差描述种子间波动，不是空间置信区间。

历史A484 DeepLab/SegFormer结果采用随机初始化、旧早停及验证选 `best.pt`；历史DINOv3 LVD/SAT为预训练冻结编码器加线性头，但同样采用旧epoch/验证选模协议。这些结果保留为历史参考，不是新协议正式基线或E2结果：[DeepLab](experiments/results/uav_A_v1_test_summary.json)、[SegFormer](experiments/results/uav_segformer_A_v1_test_summary.json)、[DINOv3](experiments/results/dinov3_linear_A_v1_test_summary.json)。历史运行记录或检查点可能不全，归档汇总不应冒充完整原始运行链。

## 评价规则与边界

当前离线NoData规则仅忽略与边缘四连通的纯黑背景，保留白色及标签正类；标签辅助的离线有效区与不依赖标签的推理有效区不能混用。训练/验证指标按有效图块像素汇总，重叠区域可能重复计数。

最终目标测试应在空间网格上对有效重叠预测概率等权平均、拼图去重，再计算IoU、F1、Precision、Recall及规定的Boundary F1；空间不确定性使用约500 m空间块、三种子及10,000次配对空间bootstrap。历史UAV口径的833像素约500 m依赖标称0.6 m/像素，而非独立测得的绝对分辨率。新协议正式测试尚未运行，评价协议和对应检查点、清单需事先固定，不能根据测试成绩调参。

## 尚需完成

- 先按冻结DeepLab设置推进B，再完成C/D；不能使用目标验证标签为其选模。完成四单元后再计算主效应、交互效应和不确定性。
- 后续在154组训练范围窗口拟合相对模糊σ并构造A′；早期SAT001探索窗口的σ不能直接代替154组拟合。
- Moxi town/Jiuzhai 0.2 m降质实验仍须冻结原始空间分块和缓冲，各降质版本继承同一原图划分；其他骨干的预训练、增强及新协议训练尚未完成。
- E3适配、E4独立事件整景评价及GDCLD对齐仍待完成；C/D纯训练源不要求为训练额外重建全部网格。绝对地面分辨率、跨组关系及来源间标签差异仍限制解释。

## 工程与入口

| 位置 | 用途 |
|---|---|
| [src/training/fixed_updates.py](src/training/fixed_updates.py) | DeepLab成功更新计数、数据遍历、最终检查点及恢复 |
| [scripts/training/uav_fixed_updates.py](scripts/training/uav_fixed_updates.py) | 固定步数训练入口；`--unit`与`--seed`指定单元和已登记种子 |
| [src/data/e2_training_v1.py](src/data/e2_training_v1.py) | 哈希固定的N237混合来源读取、有效区、同步增强和归一化 |
| [scripts/training/evaluate_an237_split.py](scripts/training/evaluate_an237_split.py) | A_N可信检查点的完整训练集或验证集评价 |
| [scripts/training/evaluate_checkpoints.py](scripts/training/evaluate_checkpoints.py) | 按新协议和输入哈希执行拼图去重评价 |
| [scripts/training/read_completed_results.py](scripts/training/read_completed_results.py) | 只读历史归档结果，不执行测试推理 |
| [scripts/audit/e2_build_equal237_candidates_v1.py](scripts/audit/e2_build_equal237_candidates_v1.py) | N237候选生成与核验；既有清单已采用，不需重复抽样 |

旧 [E2混合训练草案](src/training/mixed_sources.py)保留用于历史核对，仍采用旧验证选最优逻辑，不能作为当前DeepLab正式入口。`scripts/training/uav_a_v1.py`及历史协议也不代表当前四单元固定步数设置。其他骨干尚未完成符合新协议的训练接入。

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
