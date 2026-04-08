"""
SEED 数据集处理
- 被试数: 15 (S1-S15)
- 每被试的 Session 数: 3
- 每 Session 的 Trial 数: 15
- 合并后15个视频总样本数： 3394
- 每 Trial 的样本数: 可变（通常为200～270个）
- EEG 电极数: 62
- 时间序列长度: 200 个时间点
- 情感标签: 0 (负面), 1 (中性), 2 (正面)

张量规范:
- 输入: (batch_size, 1, 62, 200) -> (批大小, 单通道, 电极数, 时间点)
- 输出: 标准化后的数据已满足上述规范
"""

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import TensorDataset, DataLoader
from typing import Tuple, List, cast

NUM_SUBJECTS = 15
NUM_SESSIONS = 3
NUM_TRIALS = 15
NUM_CHANNELS = 62
NUM_TIME_POINTS = 200
NUM_CLASSES = 3

DEFAULT_N_SPLITS = 5
DEFAULT_BATCH_SIZE = 256
DEFAULT_RANDOM_STATE = 42
EPSILON = 1e-8


class DataTool:
    def __init__(self):
        self.data_root: str = "SEED/raw_mat/"
        # 缓存加载的数据，避免重复IO（适合训练时多次读取同一 sub/sess 的场景）
        self._cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def load_raw2array(self, sub: int, sess: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        返回 data 和 label 的 array
        数据已经将一个 trial 用 200 分为若干片段了（samples, 62, 200）
        """
        key = (sub, sess)
        if key in self._cache:
            return self._cache[key]

        sub_str = f"S{sub}"
        sess_str = f"session{sess}"
        data_path = f"{self.data_root}{sub_str}/{sub_str}_{sess_str}.npy"
        label_path = f"{self.data_root}{sub_str}/{sub_str}_{sess_str}_label.npy"

        data_array = np.load(data_path, allow_pickle=True)
        label_array = np.load(label_path, allow_pickle=True)

        self._cache[key] = (data_array, label_array)
        return data_array, label_array

    def process_labels(self, labels: np.ndarray) -> np.ndarray:
        """
        标签范围标准化
        """
        labels = np.array(labels)

        # 处理标签范围 {-1, 0, 1} → {0, 1, 2}
        if np.any(labels == -1):
            return labels + 1

        # 处理标签范围 {1, 2, 3} → {0, 1, 2}
        if labels.size > 0 and labels.min() == 1:
            return labels - 1

        # 其他情况: 将最小值映射到 0
        if labels.size > 0 and labels.min() != 0:
            return labels - labels.min()

        return labels

    def array_to_loader(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> DataLoader[Tuple[Tensor, Tensor]]:
        """将 np.array 转换为 DataLoader。

        Args:
            data: 形状 (N, 62, 200)
            labels: 形状 (N,)
            batch_size: DataLoader 的 batch_size
        """
        # (batch, 62, 200) → (batch, 1, 62, 200)
        data = np.expand_dims(data, axis=1)

        # 标准化标签
        labels = self.process_labels(labels)

        # 创建 PyTorch 张量数据集
        dataset = TensorDataset(
            torch.as_tensor(data, dtype=torch.float32),
            torch.as_tensor(labels, dtype=torch.long),  # 计算 loss 需要 long 类型
        )

        data_loader = cast(
            DataLoader[Tuple[Tensor, Tensor]],
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
            ),
        )
        return data_loader


    def standardize(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        数据标准化
        """
        mean = np.mean(data, axis=(0, 2), keepdims=True)
        std = np.std(data, axis=(0, 2), keepdims=True)

        # 数值稳定性: 避免除以极小的标准差
        std[std < EPSILON] = EPSILON

        return mean, std

    def compute_ea(self, data: np.ndarray) -> np.ndarray:
        """
        计算欧拉对齐采用的变换矩阵。
        参数:
            data: 形状为 (N, channels, time) 的 EEG 样本。
        返回:
            align_mat: 形状为 (channels, channels) 的变换矩阵，
        """
        # 计算每个样本的协方差矩阵 (channels x channels)
        # 使用时间点数量进行归一化，以模拟 np.cov 的行为
        _, _, n_t = data.shape
        covs = np.einsum("nik,njk->nij", data, data) / float(n_t)
        R = np.mean(covs, axis=0)
        # 特征值分解以计算逆平方根
        eigvals, eigvecs = np.linalg.eigh(R)  # 返回特征值和特征向量
        eigvals[eigvals < EPSILON] = EPSILON
        align_mat = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        return align_mat

    def apply_ea(self, data: np.ndarray) -> np.ndarray:
        """
        应用变换矩阵进行EA对齐,维度1左乘操作
        """
        align_mat = self.compute_ea(data)
        return np.einsum("ij,njk->nik", align_mat, data)

    def augment_with_sliding_window(
        self,
        raw_trials: np.ndarray,
        raw_labels: np.ndarray,
        window: int = 200,
        stride: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        将离散的片段 (N, 62, 200) 沿着时间轴拼贴回连续波形，
        再利用指定的 stride 生成重叠滑动窗口样本。
        """
        aug_data = []
        aug_labels = []

        for i in range(len(raw_trials)):
            trial_data = np.array(raw_trials[i])  # 形如 (片段数, 62, 200)
            trial_labels = np.array(raw_labels[i])  # 形如 (片段数,)

            if len(trial_data) == 0:
                continue

            # 一个 trial 内部标签通常是相同的，取第一个
            single_label = trial_labels[0]

            # 拼贴连续的脑电序列
            # transpose 后形状 (62, 片段数, 200)，将其展平可以完美在时间轴缝合 -> (62, 总时间点)
            continuous_data = np.transpose(trial_data, (1, 0, 2)).reshape(62, -1)
            total_time = continuous_data.shape[1]  # 片段数*200

            # 重新进行滑动窗口切分
            for start in range(0, total_time - window + 1, stride):
                aug_data.append(continuous_data[:, start : start + window])
                aug_labels.append(single_label)

        if len(aug_data) > 0:
            # 返回形状：(增强样本数, 62, 200), (增强样本数,)
            return np.stack(aug_data, axis=0), np.array(aug_labels)
        else:
            exit("数据增强--滑动窗口失败: 没有生成任何样本")




class SEEDDataLoader:
    def __init__(self):
        self.tool = DataTool()

    def _build_loaders(
        self,
        train_data_arr: np.ndarray,
        train_labels_arr: np.ndarray,
        test_data_arr: np.ndarray,
        test_labels_arr: np.ndarray,
        align_ea: bool,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> Tuple[DataLoader[Tuple[Tensor, Tensor]], DataLoader[Tuple[Tensor, Tensor]]]:
        mean, std = self.tool.standardize(train_data_arr)
        train_data_arr = (train_data_arr - mean) / std
        test_data_arr = (test_data_arr - mean) / std

        if align_ea:
            train_data_arr = self.tool.apply_ea(train_data_arr)
            test_data_arr = self.tool.apply_ea(test_data_arr)

        train_loader = self.tool.array_to_loader(
            train_data_arr,
            train_labels_arr,
            batch_size=batch_size,
        )
        test_loader = self.tool.array_to_loader(
            test_data_arr,
            test_labels_arr,
            batch_size=batch_size,
        )
        return train_loader, test_loader

    def _prepare_split(
        self,
        sub: int,
        sess: int,
        overlap_stride: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """加载并拼接指定 sub/session 的原始数据或滑窗增强数据。"""
        data_raw, labels_raw = self.tool.load_raw2array(sub, sess)
        if overlap_stride > 0:
            return self.tool.augment_with_sliding_window(
                data_raw, labels_raw, window=200, stride=overlap_stride
            )
        return np.concatenate(data_raw), np.concatenate(labels_raw)


    def inner_trial5fold(
        self,
        sub: int,
        sess: int,
        test_idx: int = 0,
        align_ea: bool = False,
    ) -> Tuple[DataLoader[Tuple[Tensor, Tensor]], DataLoader[Tuple[Tensor, Tensor]]]:
        """
        inner-trial 内 5 折划分，合并所有 trial 的训练片段和测试片段。
        return: (train_loader, test_loader)
        """
        raw_trials, raw_labels = self.tool.load_raw2array(sub, sess)

        train_data: List[np.ndarray] = []
        train_labels: List[np.ndarray] = []
        test_data: List[np.ndarray] = []
        test_labels: List[np.ndarray] = []

        # 遍历15个 trial
        for idx in range(len(raw_trials)):
            trial_data_arr = np.array(raw_trials[idx])  # (片段数, 62, 200)
            trial_label_arr = np.array(raw_labels[idx])  # (片段数,)

            n_samples = int(trial_data_arr.shape[0])
            fold_size = n_samples // DEFAULT_N_SPLITS

            # 处理不能整除的情况，最后一折包含所有剩余
            test_start = int(fold_size * test_idx)
            test_end = (
                int(fold_size * (test_idx + 1))
                if test_idx < DEFAULT_N_SPLITS - 1
                else n_samples
            )
            test_idxs = np.arange(test_start, test_end)

            train_idxs = np.setdiff1d(np.arange(n_samples), test_idxs)

            train_data.append(trial_data_arr[train_idxs])
            train_labels.append(trial_label_arr[train_idxs])

            test_data.append(trial_data_arr[test_idxs])
            test_labels.append(trial_label_arr[test_idxs])

        train_data_arr = np.concatenate(train_data, axis=0)
        train_labels_arr = np.concatenate(train_labels, axis=0)
        test_data_arr = np.concatenate(test_data, axis=0)
        test_labels_arr = np.concatenate(test_labels, axis=0)

        return self._build_loaders(
            train_data_arr,
            train_labels_arr,
            test_data_arr,
            test_labels_arr,
            align_ea,
        )

    def cross_trial5fold(
        self,
        sub: int,
        sess: int,
        test_idx: int = 0,
        align_ea: bool = False,
    ) -> Tuple[DataLoader[Tuple[Tensor, Tensor]], DataLoader[Tuple[Tensor, Tensor]]]:
        """
        cross-trial 5 折划分：15个trial分为5份，每份3个trial做测试。
        return: (train_loader, test_loader)
        """
        raw_trials, raw_labels = self.tool.load_raw2array(sub, sess)

        # 15个 trial，每份 3 个
        trials_per_fold = NUM_TRIALS // DEFAULT_N_SPLITS
        test_start = test_idx * trials_per_fold
        test_end = (test_idx + 1) * trials_per_fold

        test_idxs = list(range(test_start, test_end))
        train_idxs = [i for i in range(NUM_TRIALS) if i not in test_idxs]

        # 提取数据
        train_data_list = [raw_trials[i] for i in train_idxs]
        train_labels_list = [raw_labels[i] for i in train_idxs]
        test_data_list = [raw_trials[i] for i in test_idxs]
        test_labels_list = [raw_labels[i] for i in test_idxs]

        train_data_arr = np.concatenate(train_data_list, axis=0)
        train_labels_arr = np.concatenate(train_labels_list, axis=0)
        test_data_arr = np.concatenate(test_data_list, axis=0)
        test_labels_arr = np.concatenate(test_labels_list, axis=0)

        return self._build_loaders(
            train_data_arr,
            train_labels_arr,
            test_data_arr,
            test_labels_arr,
            align_ea,
        )
    
    # 效果不好，暂时不使用
    def cross_session(
        self,
        sub: int,
        train_sess: int,
        test_sess: int,
        align_ea: bool = False,
        train_overlap_stride: int = 0,
    ) -> Tuple[DataLoader[Tuple[Tensor, Tensor]], DataLoader[Tuple[Tensor, Tensor]]]:
        """跨 session 划分：同一被试不同 session 训练/测试。"""
        train_data_arr, train_labels_arr = self._prepare_split(
            sub, train_sess, overlap_stride=train_overlap_stride
        )
        test_data_arr, test_labels_arr = self._prepare_split(sub, test_sess)

        return self._build_loaders(
            train_data_arr,
            train_labels_arr,
            test_data_arr,
            test_labels_arr,
            align_ea,
        )

    def cross_subject(
        self,
        train_sub: int,
        test_sub: int,
        train_sess: int,
        test_sess: int,
        align_ea: bool = False,
        train_overlap_stride: int = 0,
    ) -> Tuple[DataLoader[Tuple[Tensor, Tensor]], DataLoader[Tuple[Tensor, Tensor]]]:
        """跨受试划分：训练/测试来自不同被试，允许不同 session。"""

        train_data_arr, train_labels_arr = self._prepare_split(
            train_sub, train_sess, overlap_stride=train_overlap_stride
        )
        test_data_arr, test_labels_arr = self._prepare_split(test_sub, test_sess)

        return self._build_loaders(
            train_data_arr,
            train_labels_arr,
            test_data_arr,
            test_labels_arr,
            align_ea,
        )

    def leave_one_sub_out(
        self,
        test_sub: int,
        sess: int,
        align_ea: bool = False,
        train_overlap_stride: int = 0,
        batch_size: int = DEFAULT_BATCH_SIZE * 2,
        shuffle: bool = True,
        seed: int = DEFAULT_RANDOM_STATE,
    ) -> Tuple[DataLoader, DataLoader]:
        """Leave-One-Subject-Out 划分：训练集为除 test_sub 外所有被试（同一 session），测试集为 test_sub."""

        train_subs = [s for s in range(1, NUM_SUBJECTS + 1) if s != test_sub]

        # 先把所有训练子集一次性拼接到内存中，加快迭代速度
        train_data_list: List[np.ndarray] = []
        train_labels_list: List[np.ndarray] = []
        train_domain_list: List[np.ndarray] = []

        for i, sub in enumerate(train_subs) :
            data_arr, label_arr = self._prepare_split(sub, sess, overlap_stride=train_overlap_stride)
            train_data_list.append(data_arr)
            train_labels_list.append(label_arr)
            train_domain_list.append(np.full(len(label_arr), i, dtype=np.int64))

        train_data_arr = np.concatenate(train_data_list, axis=0)
        train_labels_arr = np.concatenate(train_labels_list, axis=0)
        train_domain_arr = np.concatenate(train_domain_list, axis=0)

        # 统一标签范围，避免负值或超界
        train_labels_arr = self.tool.process_labels(train_labels_arr)

        # 对训练集做标准化、EA（如果需要）。
        # 为了避免重复计算，我们只计算一次 mean/std，后续测试集直接复用。
        if align_ea:
            train_data_arr = self.tool.apply_ea(train_data_arr)

        mean, std = self.tool.standardize(train_data_arr)
        train_data_arr = (train_data_arr - mean) / std

        # 测试集也按同样 mean/std 处理
        test_data_arr, test_labels_arr = self._prepare_split(test_sub, sess)
        if align_ea:
            test_data_arr = self.tool.apply_ea(test_data_arr)
        test_data_arr = (test_data_arr - mean) / std
        test_labels_arr = self.tool.process_labels(test_labels_arr)

        train_loader = self.tool.array_to_loader(
            train_data_arr, train_labels_arr, batch_size=batch_size
        )

        train_data_arr = np.expand_dims(train_data_arr, axis=1)
        train_labels_arr = self.tool.process_labels(train_labels_arr)
        train_dataset = TensorDataset(
            torch.as_tensor(train_data_arr, dtype=torch.float32),
            torch.as_tensor(train_labels_arr, dtype=torch.long),
            torch.as_tensor(train_domain_arr, dtype=torch.long),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
        )

        test_loader = self.tool.array_to_loader(
            test_data_arr, test_labels_arr, batch_size=batch_size
        )

        return train_loader, test_loader


if __name__ == "__main__":
    data_loader = SEEDDataLoader()

    # 直接打印 Train/Test 样本的张量形状，方便观察数据量
    train_loader, test_loader = data_loader.leave_one_sub_out(
        test_sub=1, sess=1, align_ea=False, batch_size=128
    )
    train_x, train_y = train_loader.dataset.tensors # type: ignore
    test_x, test_y = test_loader.dataset.tensors # type: ignore
    print("train_x shape:", train_x.shape)
    print("train_y shape:", train_y.shape)
    print("test_x shape:", test_x.shape)
    print("test_y shape:", test_y.shape)
