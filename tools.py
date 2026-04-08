"""
base_trainer.py - 轻量工具函数集合

说明:
- 该模块仅保留数据加载、归一化、数据划分与 DataLoader 构建。
- 不再包含 Trainer 基类、绘图、YAML/CSV 日志保存等逻辑。
"""

import numpy as np
import torch


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def load_data_npz() -> tuple[np.ndarray, np.ndarray]:
    data = np.load("SEED/seed_de_data_label.npz")
    return data["data"], data["label"]


def norm_min_max(data: np.ndarray) -> np.ndarray:
    data_t = data.T
    for i in range(data_t.shape[0]):
        min_val = np.min(data_t[i])
        max_val = np.max(data_t[i])
        value_range = max_val - min_val
        data_t[i] = (data_t[i] - min_val) / value_range if value_range > 0 else 0
    return data_t.T


def norm(data: np.ndarray) -> None:
    for i in range(len(data)):
        for j in range(len(data[0])):
            data[i][j] = norm_min_max(data[i][j])


def normalize_nested_sessions_inplace(data: np.ndarray) -> None:
    norm(data)


def split_cross_sub_data(
    data: np.ndarray,
    label: np.ndarray,
    sess: int,
    test_sub: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    one_sess_data, one_sess_label = data[sess], label[sess]
    train_idxs = list(range(len(one_sess_data)))
    del train_idxs[test_sub]
    target_data, target_label = one_sess_data[test_sub], one_sess_label[test_sub]
    source_data, source_label = one_sess_data[train_idxs], one_sess_label[train_idxs]
    return target_data, target_label, source_data, source_label


def split_cross_subject_data(
    data: np.ndarray,
    label: np.ndarray,
    sess: int,
    test_sub: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return split_cross_sub_data(data, label, sess, test_sub)


def make_tensor_loader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    drop_last: bool = True,
):
    from torch.utils.data import DataLoader, TensorDataset

    dataset = TensorDataset(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
    )


def make_domain_loaders(
    source_data: np.ndarray,
    source_label: np.ndarray,
    batch_size: int,
):
    return [
        make_tensor_loader(source_data[i], source_label[i], batch_size)
        for i in range(len(source_data))
    ]


def estimate_iteration(
    epochs: int, batch_size: int, samples_per_sub: int = 3394
) -> int:
    return int(np.ceil(epochs * samples_per_sub / batch_size))
