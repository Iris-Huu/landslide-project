# DeepLab M3/M4 开发对照方案（待确认）

状态：开发候选，不是正式适配协议；本方案尚未运行。依据为 `configs/protocols/current/e3_deeplab_four_methods_development_v1.json`、已有 M3 seed17 运行配置、`e3_m4_sam31_box_candidate_v1.json` 及八图集成记录。README 说明 71 张验证是开发域、测试结果不能用于调参。项目中未找到已冻结的 τ 候选范围或选择准则；0.5 仅为接口检查候选。八图未使用真实标签，不能用于选择 τ。

## 已有依据和共同设置

- D237 人工标签源域；冻结 A484 训练影像作为无标签目标，禁止读取其人工 mask。正式测试封存。源、目标清单和三个初始 D 检查点的路径及哈希继承四方法配置，预检逐项核验。
- 每个训练种子 17、42、123 从相应 E2 D 的 400 步 `last.pt` 独立初始化学生，再完整复制给 EMA 教师；各方法使用相同种子的源/目标排列及增强随机流，两个域 batch 均为 8。M2、ClassMix 和 MIC 关闭。
- 新建 Adam，学习率 0.0001；学生和教师 FP32，额外 200 次成功更新，最终学生 `last.pt`，不使用 early stopping 或最佳检查点。源标签/有效区同步基础几何增强；目标学生图像和有效区同样增强。学生 BN 运行统计冻结、仿射可训练，教师 eval；EMA=0.99，仅成功更新后更新，浮点参数和缓冲做 EMA，整数计数复制。
- 源损失与目标损失均为有效像素 BCE 均值加批次有效像素 pooled soft Dice；目标权重 1、无预热；全忽略目标损失为零。M3 使用 EMA 预测 p≥0.95 的正像素和 p≤0.05 的负像素。M4 继承相同基础置信及 NoData 规则，但接受的 SAM 正区替代教师正区，未精修的小连通域、无候选、拒绝及冲突区域忽略，接受的正区优先于高置信背景，余下可靠背景保留。候选由对应教师连通域的最大 IoU 选择；不能将忽略区当背景。
- 教师视图存在明确差异：既有 M3 教师在增强视图推理；当前 M4 教师与 SAM 在原始网格推理，再把标签和有效区同步翻转、旋转到学生视图。学生输入和变换参数相同，但神经网络不保证严格几何等变，因此这不是严格只有 SAM 标签规则不同的消融。若需严格隔离 SAM 效果，须先决定是否另加原图教师的匹配 M3 对照并验证；不得将历史 M3 静默改成此口径。

## 候选方式和阈值

推荐在线：每批用当前 EMA 教师预测并调用冻结 SAM，教师随学生成功更新，伪标签不固定；其计算和显存成本高于 M3。离线方式则先用固定教师生成并保存伪标签，训练期间不随教师变化，存储及访问控制也不同。目前既有协议没有冻结在线或离线，两者不可视为等价。

三个不同的阈值：教师 0.95 用于可靠前景/背景筛选；τ 是每个 SAM 候选与其教师连通域在有效区上的 IoU 接受门槛；SAM 内部输出概率二值化默认 0.5（固定代码 `sam3/model_builder.py` 和 predictor），不是 τ，也不是教师置信度。连通域由教师 p≥0.5 生成，最小面积 64 像素，沿用接口检查规则。

建议先在 seed17 上预先约定小范围 τ={0.4,0.5,0.6}，其他设置相同，各自完成固定 200 步及最终学生评价；用 71 张开发验证的 IoU 选取，结果相同时预先选较大 τ；同时报告 Precision、Recall 和接受比例，避免只看 IoU。该范围仅为围绕接口候选的有限、对称探索，不来自八图效果，也尚未获确认；不运行扫描，不扩大范围。选择使用了目标域验证标签，因而不是完全无目标标注的模型选择；选定后须在任何正式测试前记录并冻结，不用测试集回选。已有 seed17/42 参与过 E3 开发，开发验证不得当成独立泛化证据。

## 评价、恢复和执行

每组结束后关闭增强及 M2，评价最终学生在原始 D237 训练影像和原 71 张验证块上的损失、IoU、F1、Precision、Recall；不选验证最佳检查点。已有四方法 M3 可作为历史开发参照；由于本候选启用统一确定性设置及教师视图差异，不能未经核验直接声称完全匹配历史运行。

恢复接口保存学生、教师、优化器、成功步数、全局及源/目标独立随机状态、排列和游标。恢复状态正确不自动保证 GPU 位级复现：原始 GPU 非确定性检查重放不逐位相同；开启 `torch.use_deterministic_algorithms(True)`、cuDNN deterministic、关闭 benchmark，并在进程启动前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 后，单机两步集成检查逐位通过。两组候选统一这些设置；确定性算法可能更慢或遇到不支持的算子，尚无正式 8+8 批次的速度、显存和兼容性证明，遇错应停止报告，不得偷偷降批次或精度。SAM 构造后的两个全局 BF16 上下文按逆序退出，学生和教师 FP32；SAM 提示推理自身保留局部 BF16。原 M3 不构造 SAM，且独立进程运行。

共同配置 `configs/protocols/current/e3_m3_m4_matched_candidate_v1.json` 哈希绑定相关输入、源码和初始化；每次执行记录运行环境、Git HEAD、源哈希和 SAM 加载审计。准备时 HEAD 为配置中记录的值，实际代码含未提交改动，以逐文件哈希为准。独立隔离的 SAM 3.1 官方代码版本为 `31cb7e624e4fe95301b1be1d4e809111593d2e45`，权重 SHA256 为 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`。两方法使用相同 `PYTHONPATH`：Python 3.12.3、PyTorch 2.8.0+cu128、NumPy 1.26.4、SciPy 1.15.3、rasterio 1.4.4、Pillow 11.3.0、timm 1.0.24；依赖隔离目录不进入 Git。

只读预检（不初始化模型、不读取目标图像或标签、不训练）：

```bash
PYTHONPATH=/root/autodl-tmp/sam3_m4_assets/python_deps:/root/autodl-tmp/sam3_m4_assets/sam3:. .venv/torch-gpu/bin/python -m scripts.training.run_e3_m3_m4_matched_development --method M3 --seed 17
PYTHONPATH=/root/autodl-tmp/sam3_m4_assets/python_deps:/root/autodl-tmp/sam3_m4_assets/sam3:. .venv/torch-gpu/bin/python -m scripts.training.run_e3_m3_m4_matched_development --method M4 --seed 17
```

候选规则确认且 GPU 空闲后，以下命令才会训练；两行必须顺序执行。当前 M4 配置的 τ=0.5 仅供候选开发，如选择其他方案需先修订并记录配置，不能在运行时偷偷改参：

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/root/autodl-tmp/sam3_m4_assets/python_deps:/root/autodl-tmp/sam3_m4_assets/sam3:. .venv/torch-gpu/bin/python -u -m scripts.training.run_e3_m3_m4_matched_development --method M3 --seed 17 --execute
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/root/autodl-tmp/sam3_m4_assets/python_deps:/root/autodl-tmp/sam3_m4_assets/sam3:. .venv/torch-gpu/bin/python -u -m scripts.training.run_e3_m3_m4_matched_development --method M4 --seed 17 --execute
```

换 seed 参数可扩展 42、123，仍须先确定并冻结开发选择。输出各自进入独立目录，每 50 步原子覆盖一个可恢复 `last.pt`，不以验证选模。以上是运行入口，未执行完整训练，后续需使用可靠后台方式启动。
