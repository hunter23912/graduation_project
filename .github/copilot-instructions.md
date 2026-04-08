# EEG-Conformer 模块化开发指南

- 本仓库当前只围绕 SEED 数据集的 EEG 情绪识别展开，论文主线只保留：轻量化 Conformer 复现、DE 特征上的 DANN / DAN-MMD 跨被试对齐、数据处理与结果分析。
- `waste/` 目录里的内容默认视为废弃探索，不要作为当前设计依据，也不要把其中结果写入论文主线，除非用户明确要求。
- MSMDA、二分类试验和其他历史分支仅作为归档参考，不要主动扩展或在正文中重点介绍。

## 1. 目录结构与职责

- [conformerlite.py](../conformerlite.py): 轻量化 EEG-Conformer 基线，保留原始时序输入和三分类任务，作为被试依赖与对比实验的主模型。
- [conformerlite_test.py](../conformerlite_test.py): ConformerLite 的训练与评估脚本，支持 inner-trial、cross-trial、LOSO 等划分，包含混合精度、OneCycleLR、标签平滑、早停、TensorBoard 和曲线保存。
- [data_loader.py](../data_loader.py): SEED 原始时序数据读取、标签映射、训练集统计量标准化、EA 对齐、5-fold 划分和 LOSO 划分。
- [tools.py](../tools.py): DE 特征的 `.npz` 读取、归一化、随机种子设置等辅助处理，主要服务于 DANN / DAN-MMD 分支。
- [dann.py](../dann.py) / [dann_test.py](../dann_test.py): 基于 GRL 的 DANN 跨被试实验。
- [dan_mmd.py](../dan_mmd.py) / [dan_mmd_test.py](../dan_mmd_test.py): 基于 MMD 的跨被试实验。
- [utils.py](../utils.py): split tag、结果路径、训练历史 CSV、曲线图、模型保存/加载。
- [plot_step_value.py](../plot_step_value.py): 汇总实验 CSV，生成被试级均值柱状图和方法对比图。
- [draw_from_csv.py](../draw_from_csv.py): 从导出的 CSV 中绘图的辅助脚本，如无需要不要额外扩展。
- [msmda_model.py](../msmda_model.py) / [msmda_test.py](../msmda_test.py): 历史多源域实验，仅作归档参考，默认不要继续沿这条线写论文内容。
- `results/`: 训练输出目录，包含 `logs/`、`images/`、`models/`、`download_data/`。
- `SEED/raw_mat/`: 原始 SEED EEG 数据。

## 2. 核心约定

### 数据与张量规范

- 原始时序模型输入为 `(batch, 1, 62, 200)`。
- DE 特征分支输入为 `(batch, 310)`。
- 分类模型的返回值要保证 `logits` 在第一个位置；如果需要额外特征或中间输出，可以放在后面，但不能影响训练脚本对 `logits` 的读取。
- 原始标签 `-1 / 0 / 1` 统一映射为 `0 / 1 / 2`。
- 标准化必须只用训练集的均值和标准差，测试集不得参与统计。
- EA 或其他对齐操作要在数据流里写清楚，避免训练、测试两侧处理不一致。

### 结果记录规范

- 训练日志优先写入 `results/logs/tensorboard/`。
- 曲线和统计图统一写入 `results/images/`。
- 保存 CSV 时保持稳定列名，优先使用 `epoch/train_loss/test_loss/train_acc/test_acc`。
- 若某个实验中断，保留已经生成的 CSV、TensorBoard 和曲线图，不要把中断前结果当成无效数据直接清理。

## 3. 写作与实验范围

- 论文正文只围绕 Conformer 复现、DANN、DAN-MMD、数据处理和结果比较展开。
- 不要把 MSMDA、二分类对比或 `waste/` 中的实验写成正文主线。
- 不要强行写“某个模块一定有效”的理论证明；如果缺乏严格消融，就用整体实验对比、收敛曲线、被试级均值和方差来说明。
- `t-SNE` 之类的图只作为定性分析，不作为唯一结论依据。
- 如果某个改动本质上是工程性优化，应写成“提升训练稳定性/效率”，不要硬包装成新的模型创新。

## 4. 调试与验证

- 修改 Conformer 相关代码后，优先跑 [conformerlite_test.py](../conformerlite_test.py)，检查训练/测试曲线和早停表现。
- 修改 DANN 或 DAN-MMD 后，分别跑 [dann_test.py](../dann_test.py) 和 [dan_mmd_test.py](../dan_mmd_test.py)。
- 完整实验结束后，用 [plot_step_value.py](../plot_step_value.py) 重新汇总 CSV，并检查方法对比图是否更新正确。
- 如果训练被中断，优先保证结果文件完整可追溯，而不是重新开始覆盖已有结果。
- 保持文件命名和 split tag 一致，方便后期做总表和论文图表。

## 5. 代码风格

- 保持注释简洁，重点解释卷积核大小、张量维度变化、域对齐逻辑和数据划分逻辑。
- 优先使用 `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`。
- 新增代码尽量不破坏现有训练脚本接口，尤其是 `forward` 的返回值顺序。
- 只在当前毕设主线内继续扩展，避免把废弃分支重新引回主线。

---

_此文档用于引导 AI 理解当前毕设主线，避免把废弃实验与正文内容混在一起。_
