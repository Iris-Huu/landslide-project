# 离开目标区训练的无人机滑坡分割：阈值塌陷与排序退化

本项目以 Moxitaidi 和 Longxi 两个同址站点为研究对象，分析离开目标区训练时，无人机滑坡分割在默认阈值下的预测塌陷与排序退化，并研究少量目标域标注的使用方式及其空间位置影响。平台与地域四单元用于构造受控训练来源，不能据此直接认定平台或地域具有独立的因果贡献。

项目采用空间独立的数据划分、受控对比实验和统一评价协议，提供模型实现、实验配置、统计分析、结果汇总及离线复现工具。

## 目录

- [研究内容](#研究内容)
- [数据集](#数据集)
- [模型架构](#模型架构)
- [实验设计](#实验设计)
- [评价指标](#评价指标)
- [实验结果](#实验结果)
- [项目结构](#项目结构)
- [运行环境](#运行环境)
- [使用方法](#使用方法)
- [可复现性](#可复现性)
- [数据与许可](#数据与许可)

## 研究内容

- **跨域性能评估**：比较同址无人机、同址卫星及异址训练来源在目标无人机影像上的表现。
- **阈值退化分析**：研究域偏移对预测排序能力和决策阈值有效性的影响。
- **模型对比**：比较传统卷积分割网络、Transformer 分割网络及视觉基础模型的迁移能力。
- **少样本微调与标注位置**：比较只定阈值、少量标注微调及对应对照，并区分部署区附近与同站远处标注的作用；分别报告两站点的结果。
- **无标注对照**：报告 LOC、源域先验分位阈值、AdaBN 及 TENT 加分位阈值等对照，不将其表述为本项目提出的新方法。
- **统计可靠性分析**：结合空间块与训练种子的不确定性，使用与各阶段协议对应的区间和配对判定。

## 数据集

实验基于 [CAS Landslide Dataset](https://doi.org/10.5281/zenodo.10294997)，以 Moxitaidi 和 Longxi River 为主要研究区域。

| 数据子集 | 影像平台 | 实验用途 |
| --- | --- | --- |
| Moxitaidi UAV | 无人机 | 同址训练与目标域评价 |
| Moxitaidi SAT | 卫星 | 同址跨平台迁移 |
| Longxi UAV | 无人机 | Longxi 目标域训练与评价；Moxitaidi 的异址训练来源 |
| Longxi SAT | 卫星 | Longxi 同址跨平台训练；Moxitaidi 的异址训练来源 |
| Jiuzhai UAV | 无人机 | 异址源域训练 |
| Mengdong | 卫星 | 异址源域训练 |
| Hokkaido | 卫星 | 异址源域训练 |
| Palu | 卫星 | 异址源域训练 |
| Lombok | 卫星 | 异址源域训练 |

### 数据划分与预处理

数据处理与评价遵循以下原则：

- 采用空间分块划分，控制重叠切片造成的数据泄漏。
- 训练、验证与测试使用固定的空间划分及实验清单。
- 无效影像区域不参与有效像素评价。
- 重叠图块先进行预测概率融合，再开展空间块级统计。
- 各正式阶段按对应冻结规则及测试访问协议执行；研究存在历史测试访问，不属于全程盲测，详情见各阶段协议的声明。

空间划分及数据清单位于 `data/interim/splits/` 和 `pipeline/`，无效区域处理规则见 `src/data/nodata_v1.py`。

原始影像和标注不随仓库分发，需通过数据集官方渠道获取。

## 模型架构

| 模型 | 编码器 | 训练方式 |
| --- | --- | --- |
| DeepLabV3+ | ResNet-50 | ImageNet 预训练初始化，全网络微调 |
| SegFormer-B2 | MiT-B2 | ImageNet 预训练初始化，全网络微调 |
| DINOv3-LVD | ViT-L/16 · LVD-1689M | 冻结编码器，训练线性分割头 |
| DINOv3-SAT | ViT-L/16 · SAT-493M | 冻结编码器，训练线性分割头 |

正式主分析采用 DINOv3-SAT；Moxitaidi 的 DINOv3-LVD 作为补充／敏感性比较。两版本及历史开发结果的适用范围以对应协议为准，不能将旧的 800 步开发结果与正式 6,400 步结果混用。

## 实验设计

### 平台与地域对比

通过平台与地域两个维度构建受控训练配置：

| 实验单元 | 训练平台 | 地域关系 |
| --- | --- | --- |
| A | 无人机 | 同址 |
| B | 卫星 | 同址 |
| C | 无人机 | 异址 |
| D | 卫星 | 异址 |

每站点四个训练单元均使用 N=237。结合两站点分别评价、阈值分析、少样本微调及确认性实验，分析不同训练来源的模型表现。同址关系不等于获取时相或标签完全一致，尤其 Longxi 卫星与无人机存在时相及标注差异。

### 训练设置

| 参数 | DeepLabV3+ | SegFormer-B2 | DINOv3 |
| --- | --- | --- | --- |
| 训练更新次数 | 400 | 200 | 6,400 |
| Batch size | 8 | 8 | 4 |
| 优化器 | Adam | Adam | Adam |
| 学习率 | 1e-4 | 1e-4 | 1e-3 |
| 编码器 | 可训练 | 可训练 | 冻结 |

上表为正式四单元模型的基础训练预算，不包含少量标注微调、测试时适配等后续阶段。各组采用固定更新次数和最终检查点；具体训练样本、模型参数、随机种子及评价规则以各阶段冻结协议为准。

主要实验协议：

- [Moxitaidi 实验协议](pipeline/formal/PREREGISTRATION.json)
- [Longxi 实验协议](pipeline/lx/PREREGISTRATION.json)

## 评价指标

| 指标 | 说明 |
| --- | --- |
| IoU | 滑坡预测区域与真实区域的交并比 |
| ρ | 预测阳性像素比例 / 真实阳性像素比例；用于描述过少或过多预测，需结合 AP 和阈值结果解释 |
| AP | Average Precision，衡量像素预测的排序能力；本项目由保存的分块 logit 直方图计算 |
| R | 相对 A 单元的差距恢复率，定义见下文；不能与历史交互项恢复率或少标注表中的 gap closed 混用 |
| CI | 不确定性区间，具体构造按对应阶段协议执行 |

逐单元主分析采用：

$
R_u(r)=1-\frac{|\operatorname{IoU}_u(r)-\operatorname{IoU}_A(r)|}{|\operatorname{IoU}_u(0.5)-\operatorname{IoU}_A(0.5)|},\qquad u\in\{B,C,D\}.
$

其中 r 为同一阈值规则，而非要求不同模型使用同一个数值阈值。R=0 表示绝对差距未缩小，R=1 表示差距消失，R<0 表示绝对差距扩大；基准差距为零时该比值无定义，适用单元还应遵循协议的资格条件。逐单元汇总见 [`pipeline/cells_unified.json`](pipeline/cells_unified.json)。历史主表同时保留基于析因交互项的 R，少标注表另有固定 A 基准的 gap closed，引用时须注明定义。

主实验差值区间结合 10,000 次配对空间块抽样的方差与种子方差，采用对应自由度的 t 区间；逐单元 R 使用 2,000 次块×种子联合抽样。少标注和确认性阶段的配对判定、区间或分位数分别按相应协议报告，不将所有区间统称为纯空间 bootstrap 区间。

## 实验结果

正式实验结果统一保存在 [`results_tables/`](results_tables/) 和 [`pipeline/`](pipeline/) 中。

| 实验内容 | 结果位置 |
| --- | --- |
| 两站点主实验 | [Moxitaidi](results_tables/moxitaidi_main_tables.md)、[Longxi](results_tables/longxi_main_tables.md) |
| 逐单元差距恢复率 | [cells_unified.json](pipeline/cells_unified.json) |
| 少样本微调 | [longxi_fewlabel_tables.md](results_tables/longxi_fewlabel_tables.md) |
| 同址监督对照 | [longxi_A_control_tables.md](results_tables/longxi_A_control_tables.md) |
| 确认性实验 | [Longxi CA](results_tables/longxi_confirmatory_A.md)、[Moxitaidi CB](results_tables/moxitaidi_confirmatory_B.md) |
| AP 补充分析 | [posthoc_ap.json](results_tables/posthoc_ap.json) |
| Moxitaidi 详细统计 | [pipeline/formal/test/](pipeline/formal/test/) |
| Longxi 详细统计 | [pipeline/lx/test/](pipeline/lx/test/) |

完整结果包括分割性能、阈值规则、性能恢复指标、统计区间、敏感性分析及确认性实验统计。

## 项目结构

```text
landslide_project/
├── configs/             # 路径配置与实验协议
├── pipeline/            # 冻结实验流程与正式统计
├── src/                 # 公共核心实现
│   ├── data/            # 数据加载与预处理
│   ├── data_audit/      # 数据质量审计
│   ├── metrics/         # 评价指标与统计计算
│   └── training/        # 训练相关实现
├── scripts/             # 数据准备与辅助处理
├── tools/               # 结果查看、资产核验与离线复现
├── tests/               # 功能测试
├── results_tables/      # 正式实验结果表
├── provenance/          # 实验来源与完整性记录
├── environment/         # 运行环境记录
├── weights_metadata/    # 模型权重元数据
├── assets/              # 正式实验资产（本地）
├── data/                # 原始数据与中间清单
├── weights/             # 预训练权重（本地）
├── experiments/         # 实验运行资产（本地）
├── LICENSES.md
└── README.md
```

大型数据集、模型权重及检查点采用独立资产管理，不纳入 Git 版本控制。

其中，`pipeline/` 保存正式实验的冻结脚本、协议和统计结果，`src/` 提供公共实现，`tools/` 提供当前支持的离线操作入口。

## 运行环境

### 正式实验环境

| 依赖 | 版本 |
| --- | --- |
| Python | 3.12.3 |
| PyTorch | 2.8.0+cu128 |
| CUDA | 12.8（PyTorch 构建版本） |
| segmentation-models-pytorch | 0.5.0 |
| Transformers | 4.57.1 |
| timm | 1.0.31 |

完整环境记录：

- [Python 依赖记录](environment/requirements-freeze.txt)
- [系统环境记录](environment/system.txt)

环境记录包含平台相关的构建路径，不能直接作为跨平台安装锁文件使用。完整训练环境尚未经过全新机器的安装验证。

### 离线分析环境

查看已保存的 Markdown 和 JSON 结果无需安装深度学习环境。

如需执行离线统计和表格生成，可建立独立的轻量 Python 环境：

```bash
python3.12 -m venv .venv/offline
source .venv/offline/bin/activate
python -m pip install numpy==2.3.2
```

该环境独立于模型训练环境，不需要 GPU。

### 预训练权重

正式实验使用以下预训练资产：

| 权重 | 用途 |
| --- | --- |
| ResNet-50 ImageNet | DeepLabV3+ 编码器初始化 |
| MiT-B2 ImageNet | SegFormer-B2 编码器初始化 |
| DINOv3 ViT-L/16 LVD-1689M | 通用视觉特征提取 |
| DINOv3 ViT-L/16 SAT-493M | 卫星遥感特征提取 |

权重来源、许可及哈希记录见 [`weights_metadata/`](weights_metadata/) 和对应实验协议。

部分预训练权重需要独立申请访问权限。

## 使用方法

项目通过 `tools/delivery.py` 提供统一的离线操作入口。以下命令均在项目根目录执行。

### 1. 路径配置

统一路径配置位于：

```text
configs/formal_paths.json
```

路径配置支持相对仓库目录的路径及对应环境变量覆盖。当前远端实现中，各字段的相对路径均相对代码所在仓库根目录解析；仅设置 `LANDSLIDE_PROJECT` 不会自动重定位其他资产根路径，异地资产应逐项配置或提供绝对路径。

查看当前路径解析结果：

```bash
python -B tools/delivery.py paths
```

支持的环境变量：

| 环境变量 | 用途 |
| --- | --- |
| `LANDSLIDE_PROJECT` | 项目根目录 |
| `LANDSLIDE_PIPELINE` | 正式实验流程目录 |
| `LANDSLIDE_RESULTS` | 实验结果目录 |
| `LANDSLIDE_FORMAL_ASSETS` | 正式实验资产目录 |
| `LANDSLIDE_RAW_DATA` | 原始数据目录 |
| `LANDSLIDE_WEIGHTS` | 模型权重目录 |
| `LANDSLIDE_HISTOGRAM_MAPPING` | 直方图路径映射 |

### 2. 查看实验结果

列出已保存的正式实验结果：

```bash
python -B tools/delivery.py show-results
```

也可以直接查看 `results_tables/` 中的 Markdown 表格。

### 3. 生成实验表格

根据已保存的正式统计离线生成实验表格，并与发布结果进行一致性比较：

```bash
python -B tools/delivery.py tables \
    --output-dir /tmp/landslide-tables
```

该命令生成两站点主表、Longxi 少标注表和 A 对照表共四张表，不生成 CA/CB 确认表。输出目录须位于项目及受保护资产目录之外，且不能已有同名表格；生成结果不覆盖正式结果。

### 4. 复现 AP 汇总

取得并配置原 FT 逐块预测直方图后，可复现已发布的少样本微调 AP 汇总。直方图不随 Git 仓库分发，仅克隆仓库不能执行此项重算：

```bash
python -B tools/delivery.py histogram-report \
    --output /tmp/landslide-posthoc-ap.json
```

该操作在核验 245 份 FT 直方图任务哈希后执行，不读取测试影像或标签，也不运行模型。

### 5. 核验实验资产

```bash
python -B tools/delivery.py audit-assets \
    --output /tmp/landslide-assets.json
```

资产核验涵盖：

- 正式模型检查点。
- 预训练模型权重。
- 已保存的逐块预测直方图。
- 文件大小及 SHA-256 哈希。
- 资产完整性与历史一致性状态。

原始数据仅进行目录存在性检查，不重新读取或计算原始影像及标签的哈希。

若存在缺失资产，核验命令仍会生成资产索引，并返回非零退出状态。

### 6. 历史路径解析

查看冻结记录中历史路径的当前对应位置：

```bash
python -B tools/delivery.py map-path "<historical_path>"
```

当前远端入口仅支持单个路径的 `map-path`，不提供 `map-json` 子命令。路径映射只用于定位已有文件，不修改原始记录及预期哈希；不代表冻结训练脚本已完成路径适配。

### 7. 查看实验复现协议

```bash
python -B tools/delivery.py reproduction-method
```

该命令用于查看正式实验的方法说明及协议位置。

上述离线工具不执行模型训练、推理或测试集评价，也不覆盖已有正式实验结果。

## 可复现性

正式实验采用固定的数据划分、训练配置和评价协议。实验来源、资产哈希及统计记录统一保存在 `provenance/` 和 `pipeline/` 中。

正式实验版本：`landslide-offtarget-v1.0`

发布日期：2026-12-08

### 实验来源与完整性记录

| 文件 | 说明 |
| --- | --- |
| `provenance/release_v1_manifest.sha256` | 正式发布文件哈希清单 |
| `provenance/release_transfer.json` | 发布包及文件完整性记录 |
| `provenance/formal_assets.json` | 正式实验资产索引 |
| `provenance/access_markers.json` | 测试访问及任务记录 |
| `provenance/integration_record.json` | 工程集成与路径适配记录 |
| `provenance/delivery_record.json` | 交付状态及复现范围 |

冻结源码及协议的完整性核验由 `tools/check_integration.py` 提供。完整来源核验需要原始发布 ZIP。

### 复现范围

| 内容 | 状态 |
| --- | --- |
| 正式实验结果查看 | 支持 |
| 已保存统计的表格复现 | 支持上述四张表 |
| FT 预测直方图的 AP 汇总 | 取得并配置对应直方图后支持 |
| 正式模型及预训练权重核验 | 取得并配置对应资产后支持 |
| CA、CB 底层统计完整重算 | 受缺失资产限制 |
| 全新环境完整训练复现 | 尚未验证 |
| 正式测试集重新评价 | 已关闭 |

### 资产完整性

以下为已有实例资产核验记录，并非声明 GitHub 已包含这些模型文件：

- 213 个正式索引模型通过历史哈希一致性核验。
- 3 个 A484 模型通过历史哈希一致性核验。
- 4 份预训练权重通过历史哈希一致性核验。

CA、CB 确认性实验共有 272 份逐块直方图缺失，其中 CA 为 200 份，CB 为 72 份。已保存的正式统计和实验表格仍可使用，但相关底层结果无法完整独立重算。

仅具有当前哈希记录的资产，不视为已通过历史一致性核验。

### 研究与复现限制

- 冻结实验脚本保留原始运行路径，完整训练流程尚未完成可移植性验证。
- 原始数据、模型检查点和部分预测直方图需要独立获取。
- 正式发布流程记录了 Longxi 四次、Moxitaidi 两次测试阶段；这不是整个项目全部历史访问次数。部分基础模型有更早的测试访问，Longxi 划分和同址核实也使用过相关影像／标签信息，详见各协议声明，不能称为全程盲测。正式测试访问现已关闭。
- 不重新运行正式测试任务，不重新生成冻结记录或访问标记。
- 离线操作入口不提供训练、推理及测试集评价功能；它没有在操作系统层面隔离原冻结脚本，不应绕过入口直接重跑已完成任务。

实验结论适用于所采用的数据区域、空间划分、模型及评价协议，不应直接外推为对任意地理区域的泛化保证。

## 数据与许可

本项目使用的公开数据集、预训练模型及第三方软件遵循各自的许可协议。

主要资源：

- [CAS Landslide Dataset](https://doi.org/10.5281/zenodo.10294997)
- [PyTorch](https://pytorch.org/)
- [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [DINOv3](https://github.com/facebookresearch/dinov3)

详细许可与第三方资源说明见 [`LICENSES.md`](LICENSES.md)。

预训练权重的来源及相关元数据见 [`weights_metadata/`](weights_metadata/)。

项目代码许可尚未确定。
