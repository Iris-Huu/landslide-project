# 卫星到无人机的跨平台滑坡分割

本项目研究卫星影像与无人机影像之间的**域偏移**对滑坡语义分割的影响，并探索同址影像的跨平台模型适配。

**当前进度：A484四种配置的三种子正式评价已完成；B最新稳健空间候选238张，基础口径242张不用于当前稳健清单。N=238四单元共952张候选preflight全部通过。E2训练入口、检查点恢复和0.5/1/2/4m四档降质实现已准备，尚未启动真实E2训练。** 项目说明仅保留此README，历史机器记录及路径映射继续保留。

## 项目数据

- CAS已获取16个影像子集及研究区矢量ZIP，17包原有CRC检查通过，尚未逐包比对发布者校验值。
- Moxitaidi SAT 652张、UAV-0.6m 984张，均为512×512；冻结UAV划分为训练484、验证71、测试149、缓冲57，其他223暂不使用。
- C/D共9,917对影像与mask通过基础读取、尺寸、通道、dtype及0/1标签审计。C为Jiuzhai 0.5m、Longxi UAV；D为Mengdong、Hokkaido、Palu、Lombok、Longxi SAT。
- GDCLD已整理Lushan_1/2/3，进一步处理延期。原始数据、ZIP、权重、检查点和环境留在923服务器，不随Git分发；272外部核对尚未完成。

## 已完成的工作

| 工作 | 目前结果 |
|---|---|
| A484正式评价 | DeepLab、SegFormer测试IoU三种子均值17.11%、18.09%；DINOv3 LVD、SAT冻结特征线性头为37.23%、37.99% |
| 评价口径 | 拼图概率平均、重叠去重、Boundary F1（2像素）、10,000次空间bootstrap；种子17/42/123 |
| E2候选 | 供B不足300时讨论的N=234备选：A/B/C/D各234，共936，抽样种子20261129，不放回；所有模型拟共用清单，训练种子另记17/42/123 |
| C/D配额 | C两来源各117；D按Mengdong、Hokkaido、Palu、Lombok、Longxi SAT顺序47/47/47/47/46 |
| 分层 | 每子域训练池当前规则有效区域正类比例，边界0、1%、5%、10%、100%，最大余数法分配；不是四单元标签分布匹配 |
| 空间证据 | 七个C/D来源有相对网格，32,944对组内水平、垂直、对角mask重叠一致，读取错误与冲突均0；影像一致性另有记录 |
| 候选覆盖 | 已按来源/component统计几何并集和当前规则有效区域OR并集；A与冻结验证/测试区同组几何重叠0，最小边界间距512/3840原始UAV像素 |
| B资格 | 原154组234；当前稳健新版238（新增156组三张、100组一张），正式训练仍未批准；512像素几何口径242中的4张边界敏感项不计入稳健新版。原B234覆盖35.04%、A234为55.24%，等切片数不代表等独立信息量 |

## 当前困难与未完成事项

1. 正式共同N、来源配额、训练/验证预算、目标域验证标签的使用方式及降质实验空间划分待定；A_N需独立训练，不能复用A484模型充当等量结果。
2. NoData v1仅忽略边缘四连通纯黑背景且保留正类和白色，这是学长确认的当前规则，不以所有源域再次全面核实作为统一阻塞。白色疑似区域包含真实亮色裸地，不能直接剔除；离线规则依赖真值保护正类，部署不能要求真值。
3. 相对网格仅建立组内坐标，跨component及跨来源关系未知；累计覆盖不是唯一地面面积、独立样本量或物理面积。组内标签一致不证明语义正确。
4. 标签分布、重复覆盖、地域与训练策略不同，不能直接归因为平台或预训练效果；不根据已有测试成绩选样本或调参。原始测试区标签统计用于事前空间划分不等于测试污染；以后不得按模型测试表现选样本、调参或重定方案。
5. 923缺少历史汇总所引用的两个原始评价run.json：`experiments/uav_A_v1_test_wg_u2mzu/run.json`、`experiments/uav_A_segformer_v1_test_1k4qlykn/run.json`。保留现有汇总及其原哈希，不声称原运行链完整；结果读取器会明确提示。
6. 绝对地面分辨率未独立确认；不同SAT组的相对尺度不能统一推广。

## 项目文件说明

| 目录 | 主要内容 |
|---|---|
| `src/` | 数据读取、NoData、模型、训练、指标、网格、配准与公共审计逻辑 |
| `scripts/` | 审计、划分、训练及历史结果读取入口；通用E2函数在`src/data_audit/e2_common.py` |
| `tests/` | 单元测试与合成检查，不含正式测试集重评 |
| `configs/protocols/historical/` | 原始冻结协议，不改写历史哈希 |
| `configs/artifact_paths.json` | 必要历史路径及源码快照映射，供`src/project_paths.py`解析 |
| `data/raw/`、`weights/` | 原始数据/ZIP及预训练权重 |
| `data/interim/splits/`、`reconstructed_grids/` | 冻结划分、候选及相对网格 |
| `data/interim/audits/`、`provenance/` | 当前必要审计表、提取映射、来源及空间尺度证据 |
| `data/interim/image_previews/` | 可重建预览输出，不随Git分发 |
| `experiments/` | 唯一运行日志、特征缓存及检查点；`results/`保留机器可读汇总及空间计数 |
| `reproducibility/sources/` | 按内容哈希保存的少量历史源码证据；来源和提交以映射配置为准，不作为当前执行入口 |

## 运行环境与当前入口

当前机器923，RTX 5090。审计Python为`/root/miniconda3/bin/python`；GPU训练环境为`.venv/torch-gpu/bin/python`（PyTorch 2.8.0+cu128、SMP 0.5.0），CPU环境为`.venv/torch-cpu/bin/python`。环境复用基础依赖，尚非完整锁定环境。

在项目根目录运行：

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/root/miniconda3/bin/python -m unittest discover -s tests -p 'test_e2*.py'
/root/miniconda3/bin/python scripts/training/read_completed_results.py --model dinov3 --verify-history
```

执行顺序为来源盘点 → 基础审计 → 网格 → 候选 → 空间及mask/有效覆盖。当前已完成的机器结果位于 `data/interim/audits/e2_cd_candidate_audit_v1/`、`e2_candidate_spatial_review_v2/`、`e2_mask_and_valid_coverage_v1/`；候选在 `data/interim/splits/e2_equal234_candidates_v1/`。复查B使用 `e2_b_candidate_audit_v2/`，初版覆盖计算有坐标换算错误，其结论不再使用。

审计入口在`scripts/audit/`，支持`--help`及指定新输出目录；入口拒绝覆盖已有成果。例如：

```bash
/root/miniconda3/bin/python scripts/audit/e2_cd_candidate_audit_v1.py --help
/root/miniconda3/bin/python scripts/audit/e2_mask_and_valid_coverage_v1.py --help
```

`scripts/training/uav_a_v1.py`和`uav_a_models_v1.py`为A训练入口，DINOv3为`dinov3_linear_a_v1.py`；当前不启动训练。原`*_test_v1.py`入口改为读取既有结果，不执行测试集推理。历史协议对应源码按记录哈希核验，整理后的维护源码不冒充历史源码。新DINOv3训练协议输出到`configs/protocols/current/`的新版本，不覆盖历史协议。

## 数据来源

- [CAS Landslide Dataset](https://doi.org/10.5281/zenodo.10294997)
- [CAS数据集论文](https://doi.org/10.1038/s41597-023-02847-z)
- [GDCLD](https://doi.org/10.5281/zenodo.13612636)
- [GDCLD论文](https://doi.org/10.5194/essd-16-4817-2024)

## E2运行准备与新检查点评价

训练、模型/优化器/RNG检查点保存恢复、拼图去重评价能力仍可用。`src/training/exploratory.py`的`save_checkpoint`和`load_checkpoint`已由合成测试验证；现有A训练入口保存`best.pt`与`last.pt`。以下是新A484运行命令，**不是A234或E2训练命令，本轮未执行**：

```bash
.venv/torch-gpu/bin/python scripts/training/uav_a_v1.py --seed 17
.venv/torch-gpu/bin/python scripts/training/uav_a_models_v1.py --architecture segformer --seed 17
.venv/torch-gpu/bin/python scripts/training/dinov3_linear_a_v1.py --variant sat493m --seed 17
```

DINOv3入口保护已完成的同版本/种子运行，会拒绝重复执行；A训练脚本目前没有命令行续训参数，恢复函数可供训练循环调用。A484已有结果继续通过`read_completed_results.py`只读，读取器明确标为归档汇总；它不能替代原始run.json，也不是新模型评价入口。

新模型评价入口是`scripts/training/evaluate_checkpoints.py`，公共实现为`src/metrics/checkpoint_evaluation.py`，不改历史协议。命令模板（占位参数须先替换，不是已批准实验）：

```bash
/root/miniconda3/bin/python scripts/training/evaluate_checkpoints.py \
  --protocol /absolute/path/new_protocol.json \
  --protocol-sha256 PROTOCOL_SHA256 \
  --checkpoint configA_seed17=/absolute/path/new_checkpoint.pt \
  --output-dir /absolute/path/new_evaluation --device cuda:0
```

协议和CSV中的相对路径以新协议所在目录为基准；检查点路径由命令明确提供。协议必须是新版本，字段为：`schema_version=1`、`approved_for_evaluation`、`scope`、`manifest`及`manifest_sha256`、`tile_size`、`grid_step`、`valid_policy="valid_mask_v1"`、`threshold`、`boundary_tolerance_pixels`、`block_side_pixels`、`bootstrap_replicates`、`bootstrap_seed`、`max_mosaic_pixels`及`runs`。沿用既定评价口径时取512/256像素切片/步长、阈值0.5、边界容差2、空间块边长833、bootstrap 10,000次；这些参数对新实验仍须事前确认。

每个run需要唯一`id`、`configuration`、`seed`、`checkpoint_sha256`和`model`。模型支持`deeplabv3plus`（encoder默认resnet50）、`segformer`（默认mit_b2）、`dinov3_linear`及合成检查用`small_unet`。DINOv3还须固定本地`snapshot`和`snapshot_sha256`中的模型权重、config、预处理文件哈希；仅线性头检查点需声明`head_only=true`。CSV至少包含`source,component,grid_row,grid_col,img_path,mask_path,img_sha256,mask_sha256`。按来源与component分别拼接；组间只累计计数，不叠加局部坐标。每个配置单独汇总其种子与bootstrap；输出新`run.json`和空间计数NPZ，拒绝覆盖既有目录，记录输入和评价实现哈希。

当前已实现参数化混合来源E2训练器（见下节），仍缺**确定的共同N、正式训练/验证清单、统一更新预算、新评价协议和新检查点**。不能把A484专用脚本直接当E2训练器。936张未批准候选位于`data/interim/splits/e2_equal234_candidates_v1/`。共同N=234/300、C/D配额、验证方案、预算与配置比较规则仍是草案；A234必须作为独立新实验训练，不能复用A484模型。两个缺失历史run.json不阻塞新检查点评价，但使对应历史原始运行链无法完整校验；归档汇总仍包含逐种子指标、Boundary F1、bootstrap及配置汇总。

历史引用仅通过`artifact_paths.json`兼容解析，再核对原记录的输入哈希；当前评价不用历史别名，缺失文件报错，不回退到其他文件。当前输出不能使用`reports`路径。

## 学长意见校正后的执行门槛与实际准备

冻结Moxitaidi UAV最大连通组划分为train484、val71、test149、buffer57，其余223不用。四单元原拟约480；B不足300时共同样本量须再商量。当前N=234只是讨论备选，不能自行冻结。普通代码实现不需要逐项征求老师批准；训练前只冻结实际研究设计、清单与预算，不全局改候选批准字段。

**C/D纯训练源无需恢复全域位置或完成网格才可训练**。已有基础审计与空间/mask证据到此为止，后续不扩展；B则必须满足相对目标验证/测试区的空间隔离。GDCLD坐标与对齐暂缓；D的绝对分辨率未核实只限制D′解释，不阻塞基础E2。当前使用保守NoData规则：边缘四连通纯黑忽略、纯白保留、正类保留。`valid_mask_v1(image,label)`用于离线训练/评价；`inference_valid_mask(image)`位于`src/data/inference_validity.py`，推理不需要真值标签，无法享受真值正类保护。

B几何复核入口为`scripts/registration/recheck_b_geometry.py`，结果元信息在`data/interim/provenance/b_coordinate_review_v2.json`。原始尺度换算为**工作图尺度×UAV缩小因子/SAT缩小因子**：154为0.4998236×4/2=0.9996472，158为0.5005513×4/2=1.0011027；保存原始角点差异为0。154到冻结val/test的保守轴对齐包围框最小间距1275.33原始UAV像素；512缓冲再加32/64/128像素仍保留234。158全部81张失败（间距0至14.69），没有增加B。148的既有匹配不可靠，仍不纳入。154四处既有梯度相关局部位移为4至16.49原始像素，仅作局部诊断而非全局误差界。证据足够支持当前候选范围后停止，不追求额外像素级配准。

早期SAT100→UAV局部尺度约2，直接在原始TIFF坐标估计；154/158则约1。工作图曾带有“原始比例约2”的假设，但实际相似变换测得工作比例约0.5，原始坐标转换没有把1误写为2。该差异是不同局部/组的测量差异，具体成像/处理原因未证实，不能统一设为2或1。`study_areas_shp.zip`已核对11个研究区多边形的范围、CRS及属性字段；没有切片文件名或切片地理变换，不能直接定位无地理参考的图块，到此停止深挖。UAV-1m既有39/80处支持结果的相对尺度中位数1.638868直接复用，接近1.67但不单独证明绝对GSD。

参数化混合训练入口为`scripts/training/e2_mixed.py`，实现位于`src/training/mixed_sources.py`，复用现有模型、Dice+BCE、验证与检查点函数；不要求C/D坐标。支持配置共同N、每来源配额、独立抽样/训练种子、固定优化器更新步数、验证间隔及恢复。各模型共用冻结清单，按完整训练池循环无放回排列；跨轮允许重复使用训练样本，不能把234重复抽样伪装为300个独立样本。配置中`common_n`及每单元配额必须与清单一致；训练/验证样本身份不得交叉。新配置中的`data_root`指定清单内影像路径的基准（当前草案为项目根）；清单文件路径相对配置目录。清单每图输入哈希和配置哈希均记录，恢复不更换清单或预算。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/root/miniconda3/bin/python scripts/training/e2_mixed.py \
  --config configs/protocols/current/e2_mixed_draft_v1.json --check-config
# 以下为设计确定后的模板；当前草案执行开关为false，将拒绝正式训练：
/root/miniconda3/bin/python scripts/training/e2_mixed.py \
  --config /absolute/path/frozen_e2_config.json --unit C --seed 17 \
  --output-dir /absolute/path/new_run --device cuda:0
# 在同一配置和总更新预算下，可加 --resume /absolute/path/old_run/last.pt
```

`e2_mixed_draft_v1.json`仍将共同N、更新步数、验证清单/间隔和正式来源配额留空；batch4、Adam学习率0.0001及DeepLab示例仅为沿用基线的工程默认，不是新实验的最终决议。DINOv3已可用，不再切换备选或重新申请权限。A_N是独立实验，不能用A484检查点充当等量结果。

降质曲线两源已实际按需提取img/mask（不提取label）：Moxi town0.2m为1635对、Jiuzhai0.2m为5925对。所需解压总量7,929,215,280字节，提取前可用18,439,331,840字节；逐成员CRC读取及SHA保存在`data/interim/degradation/*_members.csv`，原ZIP保留。复用现有工具重建`moxi_uav_02`、`jiuzhai_uav_02`网格：分别19组/104组、冲突0；Jiuzhai有25条歧义候选未采纳。组内所有几何暗示影像重叠分别5066对/18845对逐像素一致。网格位于`data/interim/reconstructed_grids/`，准备元信息及空间分块草案位于`data/interim/degradation/`。

`*_spatial_blocks_draft.csv`已分配按source/component区分的相对4096像素块索引，**4096仅工程草案，split均未分配**，不把不同组的局部坐标叠加。配置为`configs/protocols/current/degradation_curve_draft_v1.json`；最终空间块大小、缓冲和划分比例未定；目标0.5/1/2/4m现已按任务书实现，工程抗混叠滤波不声称真实传感器PSF。冻结原始空间划分后，所有降质版本必须继承同一`parent_id`和split，边界跨块/近邻图块先按缓冲规则排除。`src/data/degradation.py`实现RGB模糊、面积降采样与恢复输入尺寸，保持原始标签网格；继承函数会拒绝未冻结划分或重复原图身份，避免同一地面影像不同版本混入训练和测试。未启动完整降质实验。

本轮只做合成训练/恢复及降质继承检查，不重跑A484或根据测试成绩调参。当前决策集中为：B仍234时共同N及来源配额、统一更新/验证预算；降质曲线另需冻结原始分块与参数轴。后续工作服务于任务书的模型基线表（已有A484/E1）、四单元析因与效应表（E2）、分辨率降质曲线以及后续适配对照；本地只有任务书转述，未自行补写缺少原文的E3/E4细分条款。


## 本轮E2预检查、四档降质与B增量定位

936张候选已通过实际训练读取函数的只读检查：路径/来源/同名配对、输入SHA、A/B/C/D各234与来源配额、RGB uint8→float32/255、1×3×512×512形状和当前NoData正类保留均通过，异常0。机器记录为`data/interim/audits/e2_runtime_preflight_v1/`。DeepLab/ResNet50、SegFormer/mit_b2以及DINOv3两版本均已构建，并以纯合成512×512输入通过有限logits检查，未将候选或真实测试区送入模型评价。

首次检查发现GPU虚拟环境的huggingface-hub 2.4.0与继承的Transformers 4.57.1不兼容；已仅将该虚拟环境的huggingface-hub调整为0.36.0，两DINOv3版本的本地权重和预处理哈希复核通过。修正后的模型记录在`data/interim/audits/e2_model_preflight_v2/`，首次失败记录仍保留而不作为最终状态。混合训练的合成检查补充了“验证指标选中的best.pt→新评价入口”的衔接，固定步数/中断恢复沿用已有检查，未重复真实训练或A484评价。

降质实现使用`degrade_to_gsd`，当前模式明确为**降低RGB细节后恢复原始512×512网格**，不改变标签或有效区网格。原始标称0.2m，任务书目标标称0.5/1/2/4m，对应请求因子2.5/5/10/20。512像素舍入后的低分辨率边长为205/102/51/26，实际因子分别为512除以这些尺寸；不能把请求因子或人工处理结果称为测得的真实传感器有效GSD。

顺序为：原始标签辅助规则计算一次有效区→按有效支持归一化的Gaussian抗混叠→对RGB加权分子和支持权重分别做面积降采样→双线性恢复模型输入尺寸→按支持权重归一化→只在原始无效位置回填0。抗混叠sigma为`0.5*sqrt(factor²-1)`原始像素，额外模糊sigma当前候选为0；这是明确的工程滤波方案，不是拟合传感器PSF。纯白按当前规则保留，不擅自视为NoData。mask从不使用双线性插值；原始mask/valid逐位不变，NPZ训练读取会保留其`valid`，不会从降质后RGB重新推断有效区。

每来源仅取文件名排序前2张作为**实现检查候选**，没有正式训练/测试身份。四档处理、原始mask/valid、参数和预览保存在`data/interim/image_previews/degradation_examples_v1/`（`parameters.json`及`*_preview.png`），总计4个原图样例，未批量生成全量多尺度数据。两来源预览已目视检查：随目标尺度增大，细节减少，场景布局不变；参数未依据模型成绩选择。候选配置仍为`configs/protocols/current/degradation_curve_draft_v1.json`。原始划分未确定，所有版本仍须通过`inherit_variants`接入同一冻结原图划分，未分配split会被拒绝，不能跨版本随机分割。

B增量搜索先排除已完成的154/158/148，仅按剩余组大小检查157(29)、156(24)、153(13)、161(11)、160(9)。复用梯度masked NCC方法，比较接近原始比例1及2的合理假设；参考拼图只由冻结train484的RGB构建，未读目标验证/测试影像或标签。157/156峰值弱，161/160峰值歧义；153粗峰0.615，但局部SIFT只有6个唯一互匹配点，不满足已有拟合/留出验证要求，未执行不可靠变换的候选纳入。记录在`data/interim/registration/b_incremental_groups_v1.json`及`b153_local_confirmation_v1.json`。该轮新增0，后续增量见下节；原候选版本和批准字段未改；无明确线索的小组到此停止，未逐张盲配或降低512像素隔离标准。

当前剩余设计决策仍是共同N/来源配额、固定更新与验证预算，以及降质曲线的原始空间划分/缓冲。目标四档尺度由任务书给定，无需再把它们作为待定轴；实现样例不等于批准正式曲线实验。代码预检查通过不等于N=234获批，不启动尚未确定方案的E2训练。


## B扩展定位的当前结果

**当前稳健空间候选为原234 + 新增4 = 238，未达到超过300的目标。** 新增为156组的`Moxitaidi_Satellite486.tif`、`487.tif`、`488.tif`，以及100组的`Moxitaidi_Satellite100.tif`，全部仍是未批准候选。现有ABCD各234的936清单保持冻结候选原样，不自动扩为每单元238。最终稳健清单为`data/interim/splits/moxitaidi_sat_B_candidates_v3_robust.csv`；逐图变换范围、隔离距离、敏感性和输入哈希在`data/interim/provenance/satellite_B_geometry_candidates_v3.json`。原234和中间v2版均保留。

原卫星HV/对角记录中5条跨组关系实际属于旧v1编号，已被当前v2网格吸收，不能再次增加样本。对未定位的12个至少3张的组完成了到154/158的任意相似变换特征桥接检查，未找到新可靠桥接。新锚点156确认后又做一轮有界桥接检查，也没有足够新关系；没有强行合并component。较小无可靠线索的组不穷举，仅对已有SAT099/100正线索在519周边做了有限确认，099未达到新的独立支持要求；100新增图像窗核验结果见下文。

旧增量搜索仅使用UAV第2组train484，并要求源覆盖80%；153局部参考还先缩至1/4后放大，可能损失匹配证据。本轮改用完整第2组RGB和其余7个UAV组作几何参考，未读任何目标验证/测试标签。对主要未定位组补查25%源支持的部分覆盖，在原始比例近1和近2（0.95/1/1.05、1.9/2/2.1）及旋转±0.5°内有限搜索，检查第二峰并对最多3个分离位置作局部确认。定位参考使用验证/测试RGB仅为几何，不训练、不计算模型成绩。局部复核最后直接从原始UAV RGB生成1/2参考，纠正了先缩至1/4再放大的信息损失，未重跑原搜索来冒充新证据。

156组新的直接SAT→UAV第2组关系有17个拟合内点、12/18留出点支持，留出中位误差约3.88原始UAV像素；6处分离栅格窗口相关系数0.842–0.896，实测原始尺度1.000325、旋转约0.068°。新增关系使用拟合、留出、不同位置非低纹理影像窗及叠加图共同确认，不凭最高峰放行。完整24张均已变换并与全部冻结val/test图块逐图检查512像素缓冲；7张按512几何口径通过，但489–492四张仅多出约10–11像素余量，额外32像素即失败，**只保留作边界敏感诊断，不纳入稳健候选**。486–488最小距离约778像素，额外32/64/128均通过，且无重复文件或拆块凑数。

SAT100没有因为原有局部尺度约2而被丢弃：将0519和0533两份既有变换分别换到冻结UAV原始坐标，四角最大分歧约9.88像素；再用9个分离非平坦栅格窗口补充影像验证。两份模型的最小验证/测试间距分别1781.40、1777.38像素，额外128仍通过，故新增1张。既有人工点是否独立未擅自确认，两个变换的一致性也不冒充外部GCP；新增证据在`sat100_independent_windows_v1.json`。

因此最终512/544/576/640像素四个敏感性口径分别为242/238/238/238；`moxitaidi_sat_B_candidates_v3_geometry512.csv`是242张基础几何诊断清单，当前采用的稳健清单是另列的238张。128是沿用敏感性边距，不冒充测得的全局误差界；所有定位仍有局部模型与外推限制。

另一项已验证结果是148组69张与UAV第1组确实同址：352个拟合内点、205/252留出支持点，6窗口相关约0.93–0.95，原始尺度1.000089。**这不证明其与冻结第2组隔离**。第1/3组到第2组的特征、部分覆盖相关和经156的新桥接均无可靠联系，故这69张不纳入B。158已有定位下仍不能通过隔离；没有新证据改变它的结果。157、153、161、160等组缺少足够独立支持，仍定位不确定，不能声称确实不存在重叠。

本轮必要机器证据分别位于`data/interim/registration/b_expansion_v2/`、`b_partial_search_v1/`、`uav_partial_bridge_v1/`、`b_native_local_v1/`及`b_new_anchor_bridges_v1.json`；早期窗口诊断不足的`b156_independent_windows_v1.json`保留，156最终结论使用后续原始影像局部复核`b_native_local_v1/`。目视核验叠加图保存在`data/interim/image_previews/b_expansion_checks_v1/`，未把mask作为定位特征。

主要入口是`scripts/registration/expand_b_spatial.py`、`b_partial_mosaic_search.py`、`b_native_local_confirm.py`、`build_b_candidates_v2.py`；几何工具需要使用已具OpenCV的`/root/miniconda3/envs/landslide-audit/bin/python`，未改模型训练环境。原234版、冻结UAV划分、历史模型结果及所有正式批准字段均未更改；未训练、提交或推送。


## 已采用B238空间池与N238备选清单

B扩搜到此结束，采用`moxitaidi_sat_B_candidates_v3_robust.csv`的238张作为最新空间候选池；基础512口径242张中的额外4张不纳入。这里的空间候选不等于正式训练批准。核验入口`scripts/audit/e2_build_equal238_candidates_v1.py`已逐图复算238张的坐标范围和最小隔离距离：全部通过512+128像素口径，文件名和影像SHA无重复，组构成为154组234、156组3、100组1，没有148或158组。结果在新备选目录的`b_geometry_checks.csv`；不再追加B定位。

仅对新增4张复用原B审计入口，记录位于`data/interim/audits/e2_b_added4_audit_v1/`：影像均3×512×512 uint8、mask均1×512×512 uint8、标签0/1、文件SHA与空间候选一致，配对/读取/标签异常0。486/487/488/100的正类像素分别15889/26115/10226/16626；边缘黑背景排除19/53/77/14像素，所有正类保留。纯白疑似区域不据此排除，逐图全图与有效区正类比例和疑似区域正类重叠量均在`per_image.csv`。

**N=238仍是待确定的备选，不是已批准正式E2样本量。** 新清单目录为`data/interim/splits/e2_equal238_candidates_v1/`，A/B/C/D各238、共952。A从冻结484训练池抽取，B使用稳健238全量；C为Jiuzhai0.5m/Longxi UAV各119；D按Mengdong/Hokkaido/Palu/Lombok/Longxi SAT为48/48/48/47/47。原`e2_equal234_candidates_v1/`及936清单、A484结果和旧B234空间清单全部保留。所有模型拟共用同一新清单，模型训练种子17/42/123与抽样种子20261129分开。

沿用原来源内有效区正类比例分层，边界zero、(0,1%)、[1%,5%)、[5%,10%)、[10%,100%]，最大余数法、余数并列按层次顺序、SHA派生子种子、无放回；容量按已有训练源审计表核对，不重审全部C/D。`allocation.csv`记录每来源每层池容量与实际抽样数。元数据重放测试确认此实现可复现原N234抽样。`changes_from234.csv`和`summary.json`逐项记录增删：本次实际各单元均保留234、增加4、删除0，但不能推广为改变N后算法必然保证嵌套。

来源和尺度限制保留：不是跨单元标签分布匹配，等切片数不等于等独立覆盖或物理面积；C/D来源构成不同，不能仅凭样本数解释为纯平台效应。`b_component_scales.csv`分别记录154≈0.999647、156≈1.000325、100≈2.000178–2.000300的局部原始像素比例；没有把Satellite100约2与154约1混成统一尺度，也未生成全B统一2倍上采样版本。旧234覆盖数值不冒充当前238的覆盖统计。

既有只读preflight现可通过`--manifest`及候选目录的`summary.json`读取不同N和配额；本次952/952通过路径、配对、SHA、来源配额、RGB/255、输入形状与NoData核验，异常0，记录在`data/interim/audits/e2_runtime_preflight_n238_v1/`。模型构建能力直接复用已通过的四配置记录，未重跑模型检查或测试集。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/root/miniconda3/bin/python scripts/training/e2_mixed.py   --config configs/protocols/current/e2_mixed_n238_candidate_v1.json --check-config
# 只读preflight重跑必须提供新的输出目录：
/root/miniconda3/bin/python scripts/audit/e2_runtime_preflight.py   --manifest data/interim/splits/e2_equal238_candidates_v1/all_candidates.csv   --output-dir /absolute/path/new_preflight_output
```

`e2_mixed_n238_candidate_v1.json`已绑定四份候选训练清单及其哈希、来源配额、数据根目录和模型可用配置，执行开关保持false；原通用草案不覆盖。**仍缺的实际运行参数**是`max_updates`、`validate_every_updates`和`validation_manifest`（路径及哈希）；仍需确定是否正式采用共同N238，并确认四模型预算及batch4、Adam学习率0.0001、Dice+BCE和无增强等工程默认及验证选模口径。验证清单不能直接拿149张测试区代替。A238必须独立训练，不能使用A484模型充当等量结果。本轮未改变正式批准字段，未训练、提交或推送。

下次从确定探索训练协议继续：先明确共同N、来源配额、训练/验证预算及目标域验证标签的使用方式，再完善降质空间划分；不重复全量审计。本次收工只保存现有成果，未启动真实E2训练。
