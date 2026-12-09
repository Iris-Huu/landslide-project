# 滑坡分割：跨站点训练与阈值退化

本项目以学长的 `landslide-offtarget-v1.0` 正式发布版为准，研究同址及异址训练对无人机滑坡分割的影响。论文主线比较 Moxitaidi 和 Longxi 两个站点的 DeepLabV3+、SegFormer-B2 与冻结 DINOv3 线性头，分析阈值失效、排序、少量标注微调及适配。正式发布于 2026-12-08，对应论文投稿版本；学生项目源码快照为 `c4b59a509b6405b267c302e3ae92d7747c911e10`。

正式统计和表格已保存，可离线查看。两个站点的空间组成不同，空间区间及结果条件于所用区域、划分和模型，不能直接视为跨地域泛化保证。Longxi 测试带已访问四次，Moxitaidi 测试区已访问两次，分别遵循已冻结记录；测试带现已关闭。未列入论文主线的学生探索结果不是正式结果。

## 目录

- `pipeline/`：正式发布的原样冻结脚本、协议、划分、结构化统计与结果；这些来源证据保留历史路径，不作为本实例的运行入口。额外保留的访问和逐任务打开标记见 `provenance/access_markers.json`。
- `src/`、`configs/`、`scripts/`、`data/interim/`：学生项目快照对应的源码、配置和轻量输入；与正式快照的对应文件核对一致。已有仓库后续文件也仍在，不能仅凭目录存在就视为论文主线。
- `results_tables/`：发布的正式表格和 `posthoc_ap.json`。
- `environment/`：正式运行环境记录；`weights_metadata/`、[LICENSES.md](LICENSES.md)：权重元数据和第三方条款。项目代码许可在发布时尚未选定。
- `tools/`：当前可维护的路径解析、资产核对和安全离线出表入口；`provenance/`：来源清单、资产索引、访问标记索引、迁移记录和 `historical_records/` 历史轻量记录。
- `data/raw/`、`weights/`、`experiments/`：本地数据、预训练权重和部分检查点；`assets/formal_runtime/`：正式检查点、AdaBN 缓冲、预检记录及已保存直方图。这些大型资产不随 Git 分发。`assets/release/` 内保留一份原发布 ZIP，也不纳入 Git。

当前安全离线入口和资产配置不依赖旁边的 `supervisor_pilot/`。旧目录暂时保留，因为其中仍有未确认是否唯一的日志、诊断和图片；精确文件清单见 `provenance/legacy_supervisor_remaining.json`，不要把它作为运行入口。

## 环境和数据

发布环境记录为 Python 3.12.3、PyTorch 2.8.0+cu128、segmentation_models_pytorch 0.5.0、transformers 4.57.1、timm 1.0.31，完整列表见 `environment/requirements-freeze.txt`。这是一份运行时快照，包含原机器 `file:///croot/...` 构建路径，不能直接当作通用安装锁文件。本机 `.venv/torch-gpu` 的这些版本与记录一致，基础 Python 环境中的 segmentation_models_pytorch 为 0.6.0。未在全新环境中验证完整安装。

只查看结果不需要安装深度学习环境。若需在新环境离线生成表格，可在独立环境安装 NumPy（下列步骤不会修改已有 GPU 环境）：

```bash
python3.12 -m venv .venv/offline
. .venv/offline/bin/activate
python -m pip install numpy==2.3.2
```

如需另建完整科研环境，应参照 `environment/requirements-freeze.txt`、`environment/system.txt` 和各包来源，先解决其中不可移植的本地构建路径并核对 CUDA、许可及平台；本项目没有声称这些步骤已经在新机器验证。

原始数据采用 [CAS Landslide Dataset](https://doi.org/10.5281/zenodo.10294997)，使用 Moxitaidi UAV 0.6m 和卫星、Longxi UAV 和卫星、Jiuzhai UAV 0.5m、Mengdong、Hokkaido、Palu、Lombok 等子集。数据及标签不随项目发布；使用前应自行取得并遵守各子集条款。冻结空间划分和清单位于 `data/interim/splits/` 和 `pipeline/`，不得重新划分后冒充原方案；有效区规则见 `src/data/nodata_v1.py`。

预训练资产需要 ResNet-50 ImageNet、MiT-B2 ImageNet、DINOv3 ViT-L/16 的 LVD1689M 和 SAT493M；来源、许可及哈希见 `configs/protocols/current/` 和 `weights_metadata/`。DINOv3 获取可能需要许可与访问授权。正式检查点和分块 logit 直方图未包含在发布 ZIP 或 Git 中，需要从作者资产取得。`provenance/formal_assets.json` 记录当前实例的逻辑名称、实际位置、大小、SHA-256 和基准状态：仅记录当前哈希的项目没有历史一致性结论；原始影像和标签本轮未打开或重新哈希。

当前实例的 213 个正式索引模型、3 个 A484 模型和 4 份预训练权重均匹配已有哈希。CA 和 CB 任务结果还登记了 272 份本机未找到的逐块直方图：CA 为 200 份，CB 为 72 份。已发布统计、表格及逐任务结果保留；缺失部分未补生成，相应底层重算受限，缺失状态及原预期哈希见资产索引。根据学长的收尾安排，补齐这些文件不是项目整理、实验冻结或开始写作的前置条件。其余部分直方图只有本轮哈希，不能声称通过历史一致性核验。

`configs/formal_paths.json` 为统一路径配置，路径相对于项目根；可用 `LANDSLIDE_PROJECT`、`LANDSLIDE_PIPELINE`、`LANDSLIDE_RESULTS`、`LANDSLIDE_FORMAL_ASSETS`、`LANDSLIDE_RAW_DATA`、`LANDSLIDE_WEIGHTS` 和 `LANDSLIDE_HISTOGRAM_MAPPING` 环境变量覆盖。可用 `python -B tools/delivery.py paths` 查看解析结果，`python -B tools/delivery.py map-path <冻结记录中的路径>` 查看历史引用的当前对应位置。只读资产核验命令为：

```bash
python -B tools/delivery.py audit-assets --output /tmp/landslide-assets.json
```

它读取模型、权重和已保存直方图来计算哈希；对原始数据只检查子集目录是否存在，不枚举或打开影像和标签，大小沿用带时间的既有记录。统一配置供交付包装入口和资产索引使用；冻结的训练和评价源码仍保留原服务器绝对路径，不会被包装入口改写。
当前仍缺 272 份直方图，因此资产核验会写出索引并返回非零状态；该状态表示资产不完整。

## 查看结果和离线生成表格

直接查看 `results_tables/` 或 `pipeline/formal/test/STATS.json`、`pipeline/lx/test/STATS.json` 及各项 `*_STATS.json`，也可用 `python -B tools/delivery.py show-results` 列出结果。以下命令只读取已保存统计，向项目外的新目录生成四张表，不覆盖正式结果：

```bash
python -B tools/delivery.py tables --output-dir /tmp/landslide-tables
```

工具会与正式表比较；发布文件使用 CRLF 时，允许只存在换行格式差异。目录中的同名文件已存在时命令会停止。

也可使用 `python -B tools/delivery.py histogram-report --output /tmp/landslide-posthoc-ap.json`，在核对 245 份已保存 FT 直方图的任务哈希后，在临时隔离目录用未修改的发布脚本重现已发布 AP 汇总并比较 JSON；不读取测试影像或标签，也不运行模型。缺少文件或结果不一致时停止，输出不得覆盖已有文件。

当前按已发布结果收尾，不为写作重跑测试或补生成直方图。任务记录没有缺失文件的大小，补件清单中的预期大小为 null；现有预期哈希不变。

## 已发布结果的使用范围

- 两站点主结果的 IoU、AP、阈值规则、R、区间及敏感性统计，见 `results_tables/*main_tables.md` 和对应的 `pipeline/formal/test/STATS.json`、`pipeline/lx/test/STATS.json`；主统计记录 10,000 次块抽样，R 使用 2,000 次抽样。
- Longxi 少标注微调及 A 对照，见 `results_tables/longxi_fewlabel_tables.md`、`results_tables/longxi_A_control_tables.md` 和对应 `FT_STATS.json`、`FTA_STATS.json`；既有事后 AP 汇总见 `results_tables/posthoc_ap.json`。
- Longxi 确认测试 A、Moxitaidi 确认测试 B 的现有中位数、配对比例、AP、预设判定及访问汇总，见 `results_tables/*confirmatory*.md` 和对应 `CA_STATS.json`、`CB_STATS.json`。可引用已发布数值；原统计脚本核验并依赖缺失的 CA/CB 直方图，不能从当前资产完整重算其底层结果。
- 站点划分与描述、逐单元 R、部署影像 LOC、源域保留块和预算检查等已发布附加结果，分别见 `pipeline/lx/split_summary.json`、`pipeline/ab_agreement.json`、`pipeline/cells_unified.json`、`pipeline/step1_posthoc.json`、`pipeline/*/src_heldout.json` 和 `pipeline/lx/check_summary.json`。这些是对应的已保存汇总；它们各自的原始计算依赖以发布说明及冻结方案为准。

以上覆盖发布包说明中列出的论文结果类别，并不证明所有底层证据完整。当前未提供或找到可逐项比对的最终正文与图注，因此不能断言任意拟定图表或图注所需的每个数值都已覆盖；写作时应按具体引用逐项对照原统计及其单位、样本数和适用范围。重新绘制需要原逐块 CA/CB 直方图或未保存分布的图形，当前不可从这些缺失资产独立重算。

## 复现方法与本实例限制

原方法按各站点冻结清单训练：DeepLab 与 SegFormer 使用预训练编码器、batch 8、Adam 1e-4，分别固定 400 和 200 次更新；DINOv3 冻结编码器、训练线性头 6,400 次更新。重叠图块先融合概率，再按空间块汇总和自助抽样；少标注实验按预先登记的块、规则和任务执行。具体参数、输入、哈希与模型列表以 `pipeline/formal/PREREGISTRATION.json`、`pipeline/lx/PREREGISTRATION.json` 及 FT、FTA、CA、CB 冻结记录为准。

这段是方法说明，不是本实例测试执行指令。实验已停止，此实例的测试带已关闭；不运行训练、推理或测试任务来重现论文结果，不移动、删除或重建访问日志和已打开标记。`python -B tools/delivery.py reproduction-method` 只显示方法说明的位置；包装入口拒绝 `train`、`test`、`evaluate`、`infer` 和 `run`，不接受任意脚本或输出路径来运行实验。`pipeline/` 中的原冻结脚本仍可被直接调用，包装入口不能在操作系统层面阻止绕过它；这些脚本保留原服务器路径，完整训练流程尚无经过验证的可移植运行副本。若未来获得合法的新研究方案，应另行审查数据权限、隔离环境、路径和访问控制，不能重建冻结记录或绕开已有标记。

## 来源与冻结状态

`provenance/release_v1_manifest.sha256` 是原发布清单；原 ZIP 在 `assets/release/landslide-offtarget-upload.zip`，ZIP 哈希和逐项校验记录见 `provenance/release_transfer.json`。整合项目增加了路径配置、离线工具、资产索引和访问标记等文件，并使用现有仓库中与发布学生快照一致的文件；根 README、`.gitignore` 和 `.gitattributes` 已调整，因此整合项目不是发布 ZIP 的逐字节副本。正式实验按原冻结协议停止；没有重新生成冻结记录，也未创建 Git 标签。各项交付状态及限制见 `provenance/delivery_record.json`。冻结脚本仍含原服务器绝对路径，环境未在全新安装中验证；不含在 Git 中的原始数据、模型和直方图仍是进一步独立复核的外部条件。
