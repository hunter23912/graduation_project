import time
import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Any, List


def make_split_tag(
    split_type: str,
    train_sub: int | None = None,
    test_sub: int | None = None,
    train_sess: int | None = None,
    test_sess: int | None = None,
    fold: int | None = None,
) -> str:
    """生成用于保存结果的 split tag。

    规则：
      - inner_trial / cross_trial：生成 inner_trial/cross_trial_sub1_sess1
      - cross_session：生成 cross_session_sub1_sess12（train/test 同时信息）
      - cross_subject：生成 cross_subject_sub12_sess1（train_sub/test_sub + sess）
    """

    parts: list[str] = [split_type]

    # cross-subject（跨被试）标签：sub12 表示 train_sub=1, test_sub=2
    if train_sub is not None and test_sub is not None:
        parts.append(f"sub{train_sub}{test_sub}")
    elif train_sub is not None:
        parts.append(f"sub{train_sub}")

    if train_sess is not None and test_sess is not None:
        # cross_session 需要同时表达 train/test sess 信息
        parts.append(f"sess{train_sess}{test_sess}")
    elif train_sess is not None:
        parts.append(f"sess{train_sess}")

    if fold is not None:
        parts.append(f"fold{fold}")

    return "_".join(parts)


def generate_path(split_type: str, **tag_kwargs) -> Tuple[str, str]:
    """生成用于保存模型和图像的路径。

    split_type 可以是固定标签，也可以通过 tag_kwargs 补充子标签（sub/sess 等）。
    """
    tag = make_split_tag(split_type, **tag_kwargs)
    version = time.strftime("%m%d_%H%M", time.localtime())
    image_path = f"results/images/{tag}_{version}.svg"
    model_path = f"results/models/{tag}_{version}.pth"
    return model_path, image_path


def generate_csv_path(split_type: str, **tag_kwargs) -> str:
    """生成用于保存训练历史 CSV 的路径。"""
    tag = make_split_tag(split_type, **tag_kwargs)
    version = time.strftime("%m%d_%H%M", time.localtime())
    return f"results/logs/{tag}_{version}.csv"


def save_history_csv(
    history: Tuple[List[float], List[float], List[float], List[float]],
    split_type: str,
    **tag_kwargs,
) -> str:
    """保存训练历史到 CSV，数值统一保留 4 位小数。"""
    train_loss, test_loss, train_acc, test_acc = history
    max_len = max(len(train_loss), len(test_loss), len(train_acc), len(test_acc), 1)

    csv_path = generate_csv_path(split_type, **tag_kwargs)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    def _get_value(values: List[float], idx: int) -> str:
        if idx < len(values):
            return f"{float(values[idx]):.4f}"
        return ""

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "test_loss", "train_acc", "test_acc"])
        for i in range(max_len):
            writer.writerow(
                [
                    i + 1,
                    _get_value(train_loss, i),
                    _get_value(test_loss, i),
                    _get_value(train_acc, i),
                    _get_value(test_acc, i),
                ]
            )

    print(f"训练历史CSV已保存至: {csv_path}")
    return csv_path


def show(
    history: Tuple[List[float], List[float], List[float], List[float]],
    test_acc_best: float,
    model_name: str,
    split_type: str,
) -> None:
    train_loss, test_loss, train_acc, test_acc = history

    max_len = max(len(train_loss), len(test_loss), len(train_acc), len(test_acc))

    # 如果没有完成任何 epoch（比如在第一轮就 Ctrl+C 退出），仍然保存一个空的图像以便排查。
    if max_len == 0:
        _, image_path = generate_path(split_type)
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        plt.figure(figsize=(6, 3))  # type: ignore
        plt.text(0.5, 0.5, "No epochs completed", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(image_path, dpi=200)  # type: ignore
        print(f"训练历史曲线已保存至: {image_path}")
        return

    def pad_to_length(values: List[float], target_len: int) -> np.ndarray:
        # Ensure tensor values (e.g., CUDA tensors) are converted to Python floats first.
        processed = []
        for v in values:
            if isinstance(v, torch.Tensor):
                processed.append(v.detach().cpu().item())
            else:
                processed.append(float(v))
        arr = np.asarray(processed, dtype=float)
        if len(arr) < target_len:
            pad = np.full(target_len - len(arr), np.nan, dtype=float)
            arr = np.concatenate([arr, pad])
        return arr

    train_loss_arr = pad_to_length(train_loss, max_len)
    train_acc_arr = pad_to_length(train_acc, max_len)
    test_loss_arr = pad_to_length(test_loss, max_len)
    test_acc_arr = pad_to_length(test_acc, max_len)

    epoch_axis = np.arange(max_len)
    valid_test_loss = ~np.isnan(test_loss_arr)
    valid_test_acc = ~np.isnan(test_acc_arr)

    _, image_path = generate_path(split_type)
    os.makedirs(os.path.dirname(image_path), exist_ok=True)

    _, axes = plt.subplots(1, 2, figsize=(12, 5))  # type: ignore
    axes_list: Any = axes
    axes_list[0].plot(epoch_axis, train_loss_arr, label="Train Loss", color="blue")
    if np.any(valid_test_loss):
        valid_x = epoch_axis[valid_test_loss]
        valid_y = test_loss_arr[valid_test_loss]
        axes_list[0].plot(
            valid_x,
            valid_y,
            color="red",
            linestyle="--",
            markersize=3,
            label="Test Loss",
        )
        if len(valid_x) >= 2:
            interp_y = np.interp(epoch_axis, valid_x, valid_y)
            axes_list[0].plot(
                epoch_axis,
                interp_y,
                color="red",
                linestyle=":",
                alpha=0.8,
                label="_nolegend_",
            )
    axes_list[0].set_xlabel("Epoch")
    axes_list[0].set_ylabel("Loss")
    axes_list[0].set_title("Loss Curve")
    axes_list[0].legend()
    axes_list[0].grid(True, alpha=0.3)

    axes_list[1].plot(epoch_axis, train_acc_arr, label="Train Acc", color="blue")
    if np.any(valid_test_acc):
        valid_x = epoch_axis[valid_test_acc]
        valid_y = test_acc_arr[valid_test_acc]
        axes_list[1].plot(
            valid_x,
            valid_y,
            color="red",
            linestyle="--",
            markersize=3,
            label="Test Acc",
        )
        if len(valid_x) >= 2:
            interp_y = np.interp(epoch_axis, valid_x, valid_y)
            axes_list[1].plot(
                epoch_axis,
                interp_y,
                color="salmon",
                linestyle=":",
                alpha=0.8,
                label="_nolegend_",
            )

        best_idx = int(np.nanargmax(test_acc_arr))
        axes_list[1].scatter(
            best_idx,
            test_acc_best,
            color="green",
            label=f"Best Acc: {test_acc_best:.4f}",
            zorder=3,
        )
    axes_list[1].set_xlabel("Epoch")
    axes_list[1].set_ylabel("Acc")
    axes_list[1].set_title("Acc Curve")
    axes_list[1].legend()
    axes_list[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(image_path, dpi=200)  # type: ignore

    print(f"训练历史曲线已保存至: {image_path}")


def save_model(model: torch.nn.Module, split_name: str) -> None:
    model_path, _ = generate_path(split_name)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"模型已保存至: {model_path}")


def load_model(model: torch.nn.Module, model_path: str) -> torch.nn.Module:
    try:
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else exit("In load_model: get cuda failed.")
        )
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        print("模型已加载")
    except FileNotFoundError:
        exit(f"模型文件未找到: {model_path}")
    return model
