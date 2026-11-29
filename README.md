# 卫星到无人机的跨平台滑坡分割

研究卫星训练数据向无人机滑坡分割迁移时的性能变化，分析平台、地域与影像分辨率的影响，并开展针对性的适配与外部验证。

**更新日期：2026-11-29**  
**当前阶段：E1基线评价完成；E2数据与运行准备完成，共同样本量和训练协议待确定。尚未启动真实E2训练。**

## 1. 实验设计与状态

四个单元使用不同来源的数据训练，最终在同一套Moxitaidi无人机测试区上评价。单元表示训练数据条件，与模型架构分别管理。

| 单元 | 平台 | 地域 | 训练来源 |
|---|---|---|---|
| A | 无人机 | 同址 | Moxitaidi UAV-0.6m训练区 |
| B | 卫星 | 同址 | 通过空间隔离筛选的Moxitaidi SAT图块 |
| C | 无人机 | 异址 | Jiuzhai UAV-0.5m、Longxi UAV |
| D | 卫星 | 异址 | Mengdong、Hokkaido、Palu、Lombok、Longxi SAT |

| 阶段 | 目标 | 状态 |
|---|---|---|
| E0 数据与空间准备 | 数据可读性、标签、有效区、网格、同址与隔离证据 | 当前基线与候选池所需检查已完成；跨组关系、绝对尺度等限制保留 |
| E1 同址标注基线 | A484上的模型训练与评价 | 四种配置均完成3个种子训练及测试 |
| E2 因素分解 | 等样本量A/B/C/D比较及分辨率实验 | 候选、混合训练入口和预检查完成；真实训练未启动 |
| E3 针对性适配 | 针对主要差距来源开展无目标训练标签适配 | 未开展；需先确定选模时可使用的标签范围 |
| E4 外部验证 | 独立整景上的分割与误报评价 | GDCLD数据已准备；坐标与标签对齐、正式评价待开展 |

### 1.1 已完成

- 冻结Moxitaidi UAV空间划分及输入哈希，采用保守NoData规则。
- 完成A484四种模型配置、种子17/42/123的正式评价。
- 完成B扩展筛选：稳健空间候选238张，基础512像素口径242张仅供敏感性诊断。
- 完成C/D共9,917对影像与mask基础审计，异常0；32,944对组内mask重叠差异与读取错误均为0。
- 生成N=238四单元候选，共952张；路径、配对、哈希、配额及输入预检查952/952通过。
- 实现混合来源训练、固定更新步数、验证选模、检查点恢复及新检查点评价；合成流程检查通过。
- 完成两套0.2m降质来源的数据提取、相对网格和组内影像重叠验证；四档降质变换及少量样例已验证。
- 统一代码公共逻辑、必要机器记录和历史路径解析；项目说明集中于本README。

### 1.2 未完成

- [ ] 确定E2共同样本量、来源配额及正式执行配置。
- [ ] 固定各模型的更新预算、验证频率、验证清单与检查点选择规则。
- [ ] 明确B/C/D选模是否使用目标域验证标签，以及与无标注适配实验的边界。
- [ ] 启动等样本量A/B/C/D训练，补齐至少3个种子及正式评价。
- [ ] 冻结降质数据原始空间划分、缓冲和实验协议，运行完整降质曲线。
- [ ] 确定适配实验配置并开展消融。
- [ ] 完成GDCLD外部整景对齐检查及评价。

## 2. 数据与评价协议

### 2.1 冻结目标域划分

Moxitaidi UAV-0.6m共984对512×512图块。正式划分使用最大连通组，其他组暂不使用。

| 用途 | 图块数 |
|---|---:|
| 训练池 | 484 |
| 验证 | 71 |
| 测试 | 149 |
| 缓冲 | 57 |
| 其他连通组，排除 | 223 |

清单：[moxitaidi_uav_spatial_split_formal_v1.csv](data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv)。划分不随模型测试成绩调整。A238必须重新训练，不能使用A484检查点充当等样本量结果。

### 2.2 有效区与输入

- 影像为RGB uint8，图块512×512；mask为单通道0/1。
- 当前离线规则：仅忽略与边缘四连通的纯黑背景；保留纯白及标签正类。
- `valid_mask_v1(image, label)`用于离线训练与评价；`inference_valid_mask(image)`用于无标签推理，两者不能混称。
- 黑白疑似区域只用于诊断，不能直接用来剔除亮色滑坡裸地。
- DeepLab与SegFormer基线使用RGB/255；DINOv3另按对应快照的mean/std归一化。

### 2.3 正式测试口径

| 项目 | 设置 |
|---|---|
| 输入与网格 | 512×512图块，256像素网格步长 |
| 重叠预测 | 有效贡献的概率等权平均，拼图像素去重 |
| 分类阈值 | 0.5 |
| 主指标 | 滑坡IoU、F1、Precision、Recall |
| 边界指标 | Boundary F1，2个原始像素容差，排除既定覆盖边界带 |
| 空间不确定性 | 28个非空空间块，10,000次bootstrap |
| 空间块边长 | 833像素；按标称0.6m约499.8m |

种子标准差描述训练随机性；空间区间条件于固定模型及当前测试区域。两者不等价，也不构成跨地区泛化保证。验证采用图块像素汇总，既有正式测试采用拼图去重，不直接把二者差值解释为单一因素。

## 3. 已完成实验结果

### 3.1 A484正式测试

以下均为种子17、42、123的均值。IoU的“±”为种子样本标准差，单位为百分点；其余指标单位为百分数。

| 配置 | IoU均值 ± 标准差 | 条件空间95%区间 | F1 | Precision | Recall | Boundary F1 |
|---|---:|---|---:|---:|---:|---:|
| DeepLabV3+ / ResNet-50，随机初始化 | 17.11 ± 1.28 | [12.14%, 22.09%] | 29.21 | 31.05 | 27.87 | 7.58 |
| SegFormer-B2，随机初始化 | 18.09 ± 2.05 | [12.43%, 23.46%] | 30.60 | 27.34 | 35.51 | 7.08 |
| DINOv3 LVD-1689M，冻结编码器＋线性头 | 37.23 ± 0.34 | [28.77%, 44.41%] | 54.26 | 66.83 | 45.67 | 10.35 |
| DINOv3 SAT-493M，冻结编码器＋线性头 | 37.99 ± 0.05 | [29.06%, 45.08%] | 55.06 | 73.13 | 44.15 | 11.18 |

机器记录：
[DeepLab](experiments/results/uav_A_v1_test_summary.json) ·
[SegFormer](experiments/results/uav_segformer_A_v1_test_summary.json) ·
[DINOv3](experiments/results/dinov3_linear_A_v1_test_summary.json)。

解释范围：

- 这四行均是A484配置，不是A/B/C/D四单元结果；目前尚无正式平台差距或地域效应估计。
- DINOv3仅训练1,025个线性头参数，与全参数随机初始化配置不是初始化因素的单独对照。
- SAT与LVD之间尚未计算指标差值的配对空间区间，不据均值差声称显著优胜。
- DeepLab明显低于数据集论文引用的84.3% IoU；训练数据范围、初始化、划分与评价条件不同，尚非公平复现，差距未充分解释。
- 不根据这些测试成绩选择训练样本、修改划分或调整超参数。

### 3.2 B空间候选

| 连通组 | 稳健候选数 | 当前尺度记录：原始SAT像素→UAV像素 |
|---|---:|---|
| 154 | 234 | 约0.999647 |
| 156 | 3 | 约1.000325 |
| 100 | 1 | 局部约2.000178–2.000300 |
| 合计 | **238** | 不采用全B统一尺度 |

- 稳健238张均通过512像素缓冲及额外128像素敏感性口径。
- 基础512像素口径共242张，额外4张边界余量小，未纳入稳健池。
- 158组未通过隔离；148组虽已与UAV第1组建立同址关系，但未可靠联系到冻结第2组，故不纳入。
- 扩展搜索已结束。剩余图块定位不确定，不等于已证明不存在重叠。
- 额外128像素是敏感性设置，不是已测得的全局配准误差界。
- 不同组尺度差异尚未解释，不能统一使用2倍上采样。UAV-1m相对尺度中位数1.638868也不能单独证明绝对GSD。

清单：[B238稳健候选](data/interim/splits/moxitaidi_sat_B_candidates_v3_robust.csv)。  
证据：[几何与敏感性记录](data/interim/provenance/satellite_B_geometry_candidates_v3.json)。

## 4. 当前E2与降质准备

### 4.1 N=238候选方案

**状态：备选方案，尚未授权正式执行。** N=234旧版本保留，不覆盖；N=238配置的执行开关为false。

| 单元 | 候选数 | 来源配额 |
|---|---:|---|
| A | 238 | 从冻结484张训练池选取 |
| B | 238 | 稳健空间候选全量 |
| C | 238 | Jiuzhai 0.5m / Longxi UAV：119 / 119 |
| D | 238 | Mengdong / Hokkaido / Palu / Lombok / Longxi SAT：48 / 48 / 48 / 47 / 47 |

- 抽样种子20261129；模型训练种子拟为17/42/123，二者分别记录。
- 来源内按当前有效区正类比例分层、最大余数法分配、无放回抽样，所有模型拟共用同一清单。
- 分层边界为0、1%、5%、10%、100%；不是跨单元标签分布匹配。
- 等切片数不等于等独立覆盖、物理面积或信息量。原234版本B几何覆盖比例约35.04%、A约55.24%，不冒充当前238版本统计。
- C/D作为纯训练来源，不要求完成全域定位；现有空间证据不作为继续扩展审计的前提。

清单：[e2_equal238_candidates_v1](data/interim/splits/e2_equal238_candidates_v1/)。  
配置：[e2_mixed_n238_candidate_v1.json](configs/protocols/current/e2_mixed_n238_candidate_v1.json)。

配置尚缺：
`max_updates`、`validate_every_updates`、`validation_manifest`路径及哈希，以及共同N、来源配额、选模口径和模型预算的最终确定。Batch 4、Adam学习率1e-4等当前仅为工程默认。

### 4.2 分辨率降质

| 项目 | 当前状态 |
|---|---|
| 来源 | Moxi town 0.2m：1,635对；Jiuzhai 0.2m：5,925对 |
| 相对网格 | 19 / 104个连通组，冲突0 |
| 组内影像重叠验证 | 5,066 / 18,845对一致 |
| 目标标称尺度 | 0.5 / 1 / 2 / 4m |
| 处理方式 | 有效支持加权Gaussian抗混叠 → 面积降采样 → 恢复原输入网格 |
| 标签与有效区 | 保留原始网格，不插值标签，不从降质后RGB重算有效区 |
| 样例 | 每来源2张；未批量生成完整多尺度数据 |
| 空间划分 | 只有原始分块草案；train/val/test、缓冲尚未冻结 |

Gaussian参数是工程抗混叠设置，不代表实测传感器PSF；目标尺度依赖原始标称0.2m，实际缩放受尺寸取整影响。所有降质版本必须继承同一原图身份和空间划分，不能分别随机切分。

配置：[degradation_curve_draft_v1.json](configs/protocols/current/degradation_curve_draft_v1.json)。  
实现：[degradation.py](src/data/degradation.py)。样例位于服务器`data/interim/image_previews/degradation_examples_v1/`。

## 5. 当前问题与后续计划

| 优先级 | 问题 / 待决事项 | 下一步 |
|---|---|---|
| P0 | B稳健池238张，低于原样本量设想及300张讨论参考线 | 确定共同N与来源配额；不复制样本凑数 |
| P0 | E2更新预算、验证频率及清单未冻结 | 固定同架构四单元的更新预算与选模规则，再启用执行配置 |
| P0 | 目标域验证标签的使用边界未确定 | 区分目标验证监督下的比较与无目标标签适配 |
| P1 | 降质原始空间划分未冻结 | 确定分块、缓冲与划分比例，运行完整降质实验 |
| P1 | 平台、地域、标签比例、重复覆盖及尺度共同变化 | 保留配额与覆盖统计，限定效应解释，不声称纯因果归因 |
| P1 | DeepLab与论文参考值差距较大 | 在数据范围、初始化及训练设置层面核对；不使用测试成绩调参 |
| P2 | GDCLD坐标与标签对齐未完成 | 在外部验证阶段处理，不阻塞基础E2 |
| P2 | 两份历史原始评价记录在923缺失 | 保留归档汇总及缺失提示，条件允许时核验补回 |

建议执行顺序：

1. 确定E2共同N、配额、验证标签使用方式和固定更新预算。
2. 冻结新协议并启动等量训练；A_N作为新实验，保留A484结果。
3. 完成各配置至少3个种子及既定最终评价，形成因素比较结果。
4. 并行完成降质空间划分和曲线实验；不再重复全量训练源审计。
5. 根据因素分析设计适配与外部验证。

## 6. 工程结构与运行

### 6.1 目录职责

| 路径 | 用途 |
|---|---|
| `src/` | 数据、模型、训练、指标、配准、网格及公共逻辑 |
| `scripts/` | 审计、数据准备、训练、评价和结果读取入口 |
| `tests/` | 单元测试与合成流程检查 |
| `configs/protocols/current/` | 当前配置与待确定草案，执行前检查状态 |
| `configs/protocols/historical/` | 原始冻结协议 |
| `configs/artifact_paths.json` | 必要历史路径与源码快照映射 |
| `data/raw/`、`weights/` | 原始数据、ZIP及预训练权重，服务器本地保留 |
| `data/interim/` | 划分、网格、审计、来源证据及数据准备产物 |
| `experiments/` | 运行日志、特征缓存和检查点；`results/`存放归档机器结果 |
| `reproducibility/sources/` | 按哈希保存的必要历史源码，不作为当前维护入口 |

原始影像、权重、检查点、虚拟环境和大型缓存不随Git分发。历史协议校验对应历史源码；整理后的维护源码不冒充原源码。当前输出不使用`reports/`目录。

### 6.2 环境

以下路径对应923服务器，不是通用安装路径。

| 用途 | Python |
|---|---|
| GPU训练 | `.venv/torch-gpu/bin/python`，PyTorch 2.8.0+cu128、SMP 0.5.0 |
| 常规审计与结果读取 | `/root/miniconda3/bin/python` |
| 几何工具 | `/root/miniconda3/envs/landslide-audit/bin/python`，具备OpenCV |
| CPU环境 | `.venv/torch-cpu/bin/python` |

GPU环境已修正Transformers 4.57.1与huggingface-hub 0.36.0兼容性；环境尚未完整锁定，运行记录保留实际版本。

### 6.3 常用命令

在项目根目录执行：

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

# 读取已完成结果，不执行模型推理
/root/miniconda3/bin/python scripts/training/read_completed_results.py --model deeplab
/root/miniconda3/bin/python scripts/training/read_completed_results.py --model segformer
/root/miniconda3/bin/python scripts/training/read_completed_results.py --model dinov3

# 查看E2配置状态；不启动训练，也不等于完整数据preflight
/root/miniconda3/bin/python scripts/training/e2_mixed.py \
  --config configs/protocols/current/e2_mixed_n238_candidate_v1.json --check-config

# 相关单元测试与CLI说明
/root/miniconda3/bin/python -m unittest discover -s tests -p 'test_e2*.py'
.venv/torch-gpu/bin/python scripts/training/e2_mixed.py --help
/root/miniconda3/bin/python scripts/training/evaluate_checkpoints.py --help
```

E2入口为[scripts/training/e2_mixed.py](scripts/training/e2_mixed.py)，公共训练逻辑为[src/training/mixed_sources.py](src/training/mixed_sources.py)。支持按单元/种子运行、固定更新步数及`--resume`；恢复要求清单、配置和总预算不变，合成对照已验证参数连续性。

新检查点评价入口为[scripts/training/evaluate_checkpoints.py](scripts/training/evaluate_checkpoints.py)。采用独立新协议，固定检查点与输入哈希，按来源/component拼图，配置分别汇总；输出新的运行记录及空间计数，不覆盖已完成结果。历史读取器不能替代该入口。

当前N=238配置的执行开关为false，本文不提供可误触发的草案训练命令。旧A训练入口对应A484，不能直接当作E2或A238入口。

### 6.4 历史记录边界

923缺少以下两份原始文件：

- `experiments/uav_A_v1_test_wg_u2mzu/run.json`
- `experiments/uav_A_segformer_v1_test_1k4qlykn/run.json`

归档汇总仍包含逐种子指标、Boundary F1和空间bootstrap，但不是原始运行记录。历史读取工具会提示缺失；该缺口不阻塞新模型训练与评价，也不通过重跑测试来伪造补齐。

## 7. 数据来源

- [CAS Landslide Dataset](https://doi.org/10.5281/zenodo.10294997)
- [CAS数据集论文](https://doi.org/10.1038/s41597-023-02847-z)
- [GDCLD](https://doi.org/10.5281/zenodo.13612636)
- [GDCLD论文](https://doi.org/10.5194/essd-16-4817-2024)

数据使用遵循各来源及模型快照所附许可证；原始数据不在本仓库重新分发。
