# 无人机滑坡分割：正式研究代码发布

本仓库保存学长交付的 `landslide-offtarget-release-v1.0` 正式版本，研究离开目标区训练时的阈值塌陷、排序退化，以及少量目标标注的作用和位置影响。

**正式内容以 [release/](release/) 为准。该目录完整保留原始发布包的文件结构和内容，不包含后续整理中的路径改写或旧实验合并版本。** 仓库此前版本保留在 Git 历史中。

## 目录与来源

```text
release/
├── student_project/   原学生项目 c4b59a5 的快照及正式流程需要的补充输入
├── pipeline/          正式流程、冻结协议、划分清单、统计与访问记录
├── results_tables/    已发布结果表格
├── environment/       原运行环境记录
├── weights_metadata/  预训练权重来源、许可及哈希
├── tools/verify_release.py
├── MANIFEST.sha256
├── README.md          学长原始英文说明及阶段对应关系
├── 使用说明.md         学长原始中文说明
├── RELEASE_NOTES.md
└── LICENSES.md
```

`student_project/` 是正式流程依赖的代码快照，并非需要重新运行的学生任务清单。其中历史代码及原始说明作为发布包的一部分保留，不另行删减或重构。

来源：`landslide-offtarget-release-v1.0.zip`（2026-12-08 版）。本次上传副本名为 `landslide-offtarget-release-v1.0(1).zip`，大小 10,505,820 字节，SHA-256：

```text
4b2140521f22cc0c91e8783bf07b4d5da66b4e16192ea74ddcac71a3e20fdbd8
```

本次核验：原清单的 1408 项全部匹配；连同清单文件本身，`release/` 共 1409 个文件。六份冻结记录中，随包脚本和依赖均与原哈希匹配。核验不表示原包之外的模型和数据已随仓库提供。

## 第一步：校验正式包

从仓库根目录执行，仅需 Python 标准库，不需要 GPU 或原始数据：

```bash
cd release
python -B tools/verify_release.py
```

预期最后一行：

```text
RESULT: all shipped files match the frozen records
```

工具报告的未随包文件与随包文件不匹配是两种不同情况。原包明确不提供原始影像和标签、预训练权重、模型检查点以及测试逐块 logit 直方图。

## 查看与使用正式结果

- [原始使用说明](release/使用说明.md)
- [原始英文说明：研究阶段、脚本、协议与输出对应关系](release/README.md)
- [结果表格](release/results_tables/)
- [逐单元差距恢复率](release/pipeline/cells_unified.json)
- [Moxitaidi 主实验统计](release/pipeline/formal/test/STATS.json)
- [Longxi 主实验统计](release/pipeline/lx/test/STATS.json)
- [Longxi 少标注微调统计](release/pipeline/lx/ft/FT_STATS.json)
- [Longxi A 微调对照](release/pipeline/lx/fta/FTA_STATS.json)
- [Longxi 确认统计](release/pipeline/lx/ca/CA_STATS.json)
- [Moxitaidi 确认统计](release/pipeline/formal/cb/CB_STATS.json)

写作数字从正式表格和相应统计文件取，并注明来源。逐单元 R、历史交互项恢复率和少标注表的 gap closed 定义不同，不混用。均值、中位数、区间、站点与 near/far 标注位置均按原记录表述；两站点的结果不作无条件推广。

## 从已保存统计生成表格

以下操作只读取随包统计，不运行模型、不读取测试影像或标签。示例适用于 Linux/macOS shell，从仓库根目录开始；使用新的输出目录以避免覆盖已有文件：

```bash
out_dir="$(mktemp -d)"
cd release/pipeline
python -X utf8 report/formal_report.py formal/test/STATS.json formal/x1_eval.json > "$out_dir/moxitaidi_main_tables.md"
python -X utf8 report/lx_report.py lx/test/STATS.json > "$out_dir/longxi_main_tables.md"
python -X utf8 report/ft_report.py lx/ft/FT_STATS.json > "$out_dir/longxi_fewlabel_tables.md"
python -X utf8 report/fta_report.py lx/fta/FTA_STATS.json > "$out_dir/longxi_A_control_tables.md"
printf '表格输出目录：%s\\n' "$out_dir"
```

前两项需要 NumPy，后两项使用标准库。直接阅读已发布 Markdown/JSON 无需安装深度学习环境。上述四项不包含 CA/CB 底层统计重算或需要外部直方图的 AP 重算。

## 实验复现顺序与运行边界

完整的阶段入口、冻结记录及输出顺序见 [原包阶段对应表](release/README.md#paper-item--scripts--outputs)：数据审计与划分 → 基础模型训练 → 阈值与验证带演练 → 主实验 → 少标注微调及 A 对照 → 确认性实验 → 统计与表格。

这张顺序表是已完成研究的流程说明，**不是要求在本实例重新执行实验**。原实验已结束，不再读取测试带，不删除访问标记、不修改任务身份、不绕过队列保护；不为补文件重新运行测试。

冻结脚本保留原服务器的绝对路径，以维持哈希一致；原说明记录了 `student_project/` 与 `pipeline/` 对应的运行位置。此发布不承诺克隆后可直接在任意机器训练，也没有进行全新环境安装验证。模型、数据及直方图需独立提供；仅有本仓库不能完整重算全部统计。不将旧学生开发结果替代正式结果。

## 许可

第三方数据、模型和软件的条款见 [原包 LICENSES.md](release/LICENSES.md)。本次未替作者选择项目代码许可证；原包说明项目代码许可仍待作者确定。
