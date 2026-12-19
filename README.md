# 跨被试脑电情绪识别 · SEED

如果把受试者换成训练时没见过的人，模型还能从 EEG 中分辨积极、中性和消极情绪吗？这是我的本科毕业设计。我比较了直接学习时序信号的 ConformerLite，以及用差分熵（DE）特征做域适应的 DANN 和 DAN-MMD。

[实验总结](summary.md) · [数据划分](data_loader.py) · [模型结构图源码](https://github.com/hunter23912/learn_tikz)

## 如何读结果

以下数值来自[原实验记录](summary.md)，对应 SEED 的第一个 session。每轮以 14 名被试为源域，剩下一人为目标域，轮换 15 次。准确率以均值 ± 标准差表示。

| 方法 | 输入 | 跨被试准确率 | 训练入口 |
| --- | --- | ---: | --- |
| [ConformerLite](conformerlite.py) | 62 通道 EEG 时序 | 61.9 ± 6.8% | [conformerlite_test.py](conformerlite_test.py) |
| [DANN](dann.py) | 310 维 DE，梯度反转 | 85.6 ± 5.9% | [dann_test.py](dann_test.py) |
| [DAN-MMD](dan_mmd.py) | 310 维 DE，线性 MMD | 87.9 ± 5.2% | [dan_mmd_test.py](dan_mmd_test.py) |

DANN 和 DAN-MMD 在训练期间使用目标被试的无标签特征进行对齐。与 ConformerLite 相比，输入特征和训练协议都变了，不能把全部差异归因于对齐算法。

三个入口都会报告 `Best Acc` 和 `Final Acc`。前者取测试集上观察到的最高值，后者来自最后一次评估。原总结未区分这两种统计口径。做独立评估时，应在源域验证集上确定训练轮数，再报告目标域结果。

## 准备数据

从 [SEED 官网](https://bcmi.sjtu.edu.cn/home/seed/seed.html)申请数据。仓库提供模型和训练脚本，以下两种输入需要自行整理。所有命令均从仓库根目录执行。

**DANN 和 DAN-MMD** 共用 `SEED/seed_de_data_label.npz`。[加载函数](tools.py)直接读取这两个数组。

| 键 | 形状 | 维度顺序 |
| --- | --- | --- |
| `data` | `(3, 15, 3394, 310)` | session、被试、样本、62 个电极 × 5 个频带 |
| `label` | `(3, 15, 3394, 1)` | 前三维与数据对齐，末维为类别索引 0、1、2 |

文件需保留三个 session，第一个 session 对应数组下标 0。仓库未包含从原始特征打包 NPZ 的脚本。

**ConformerLite** 从 `SEED/raw_mat/S1/S1_session1.npy` 和 `SEED/raw_mat/S1/S1_session1_label.npy` 开始读取，按同一命名规则准备到 `S15`。保留每个 trial 的分组，单个 trial 的数据形状为 `(片段数, 62, 200)`。数据加载器使用 NumPy 对象数组，请仅加载可信文件。

## 运行

在独立的 Python 3.10+ 环境中安装支持 `torch.amp` 的 PyTorch 及依赖。

```bash
python -m pip install torch numpy tensorboard matplotlib einops
```

按已准备的数据选择一个入口。文件名中的 `_test` 表示实验入口，运行后会启动训练。

```bash
python dan_mmd_test.py
# 或
python dann_test.py
# 或
python conformerlite_test.py
```

ConformerLite 默认使用 `loso`。如需分析同一被试内的变化，在 [main 函数](conformerlite_test.py)中查看 `inner_trial` 和 `cross_trial` 两种划分。它们与跨被试实验回答的问题不同，比较时请单独列出。
