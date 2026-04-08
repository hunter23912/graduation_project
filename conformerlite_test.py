import os
import time
import torch
from data_loader import SEEDDataLoader
from utils import make_split_tag, show
import numpy as np
from torch import Tensor
from typing import Optional, Tuple
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.tensorboard import SummaryWriter
from conformerlite import ConformerLite


def set_random_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ConformerLiteTrainer:
    """Class-based training/evaluation helper for ConformerLite.

    设计思路参考 msmda_test.py：
    - 训练状态和超参在 init 中初始化为 self.xxx
    - train() 为主要训练入口，可以重复调用
    - 可在外部读取 self.history 等变量
    """

    def __init__(
        self,
        device: torch.device,
        train_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        model: Optional[torch.nn.Module] = None,
        epochs: int = 200,
        early_stop_patience: int = 30,
        use_mixed_precision: bool = True,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        max_norm: float = 3.0,
        label_smoothing: float = 0.2,
        run_name: str = "conformerlite",
    ):
        self.device = device
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.early_stop_patience = early_stop_patience
        self.use_mixed_precision = use_mixed_precision
        self.max_norm = max_norm

        self.model = (
            model.to(self.device)
            if model is not None
            else ConformerLite().to(self.device)
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=lr,
            epochs=self.epochs,
            steps_per_epoch=len(self.train_loader),
            pct_start=0.2,
            div_factor=10,
        )
        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.scaler = GradScaler() if self.use_mixed_precision else None

        self.train_loss_list: list[float] = []
        self.train_acc_list: list[float] = []
        self.test_loss_list: list[float] = []
        self.test_acc_list: list[float] = []

        self.test_acc_best = 0.0
        self.no_improve_epochs = 0
        self.eval_count = 0

        self.split_name = None
        self.model_name = self.model.__class__.__name__

        # TensorBoard 支持
        timestamp = time.strftime("%m%d_%H%M", time.localtime())
        tb_dir = f"results/logs/tensorboard/{run_name}_{timestamp}"
        os.makedirs(tb_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tb_dir)
        self.tensorboard_dir = tb_dir

    def bind_split_info(self, split_name: str) -> None:
        """可选函数：让调用方指定记录/文件名中的 split tag。"""
        self.split_name = split_name

    def optimizer_step(
        self,
        loss: Tensor,
    ) -> bool:
        """执行一步优化器更新，支持混合精度训练。"""
        if self.scaler is not None:
            prev_scale = self.scaler.get_scale()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.max_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            return self.scaler.get_scale() >= prev_scale

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_norm)
        self.optimizer.step()
        return True

    def train_one_epoch(self) -> tuple[float, float]:
        """训练一个 epoch，并返回 (loss, acc)。

        该方法把需要的参数都从 self 属性中取出，
        因而调用方（如 train()）无需再传入额外参数。
        """
        self.model.train()
        total_loss = 0.0
        correct_cnt = 0
        total_cnt = 0

        total_batches = len(self.train_loader)
        max_line_len = 0
        last_msg = ""

        for batch_idx, batch in enumerate(self.train_loader, start=1):
            X, Y = batch[0], batch[1]
            x, y = X.to(self.device), Y.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            # ---------- 混合精度上下文 ----------
            with autocast(
                device_type=self.device.type, enabled=self.scaler is not None
            ):
                out = self.model(x)
                logits = out[0]
                loss = self.criterion(logits, y)

            optimizer_step_completed = self.optimizer_step(loss)
            if self.scheduler is not None and optimizer_step_completed:
                self.scheduler.step()

            total_loss += loss.item() * x.size(0)
            pred_y = logits.argmax(dim=1)
            correct_cnt += pred_y.eq(y).sum().item()
            total_cnt += x.size(0)

            # 默认每个 batch 都实时刷新，便于观察收敛过程。
            should_print = True

            if should_print:
                avg_loss = total_loss / total_cnt
                acc = correct_cnt / total_cnt

                msg = (
                    f"batch {batch_idx}/{total_batches} | "
                    f"train_loss={avg_loss:.4f} train_acc={acc:.4f}"
                )
                # 统一覆盖长度，避免遗留残余字符
                if len(msg) < max_line_len:
                    msg += " " * (max_line_len - len(msg))
                max_line_len = max(max_line_len, len(msg))
                last_msg = msg
                print(msg, end="\r", flush=True)

        # 最后一批后保留最终进度行，并换行给后续 epoch 级日志。
        if last_msg:
            print(last_msg)

        avg_loss = total_loss / total_cnt
        acc = correct_cnt / total_cnt
        return avg_loss, acc

    def train(self) -> float:
        assert self.split_name is not None, (
            "请先调用 bind_split_info() 设置 split 名称。"
        )

        try:
            for epoch in range(self.epochs):
                print(f"Epoch {epoch + 1}/{self.epochs}")
                train_loss, train_acc = self.train_one_epoch()

                test_loss, test_acc = self.evaluate()

                print(
                    f"Train Loss:{train_loss:.4f} Train Acc:{train_acc:.4f}, "
                    f"Test Loss:{test_loss:.4f} Test Acc:{test_acc:.4f}"
                )

                self.eval_count += 1
                self.train_loss_list.append(train_loss)
                self.train_acc_list.append(train_acc)
                self.test_loss_list.append(test_loss)
                self.test_acc_list.append(test_acc)

                # 添加到 TensorBoard
                self.writer.add_scalar("train/loss", train_loss, epoch + 1)
                self.writer.add_scalar("train/acc", train_acc, epoch + 1)
                self.writer.add_scalar("test/loss", test_loss, epoch + 1)
                self.writer.add_scalar("test/acc", test_acc, epoch + 1)

                if test_acc > self.test_acc_best:
                    self.test_acc_best = test_acc
                    self.no_improve_epochs = 0
                else:
                    self.no_improve_epochs += 1

                if self.no_improve_epochs >= self.early_stop_patience:
                    print(
                        f"\nEarly stopping at epoch {epoch + 1} "
                        f"(no improvement for {self.no_improve_epochs} epochs)"
                    )
                    break

        except KeyboardInterrupt:
            print("\n检测到 Ctrl+C，正在停止训练并保存已完成的结果...")

        finally:
            self.writer.flush()
            self.writer.close()
            print(f"TensorBoard 日志目录: {self.tensorboard_dir}")

        avg_test_acc = self.test_acc_sum / max(self.eval_count, 1)
        print(
            f"Average test acc: {avg_test_acc:.4f}, Best test acc: {self.test_acc_best:.4f}"
        )

        history = (
            self.train_loss_list,
            self.test_loss_list,
            self.train_acc_list,
            self.test_acc_list,
        )
        show(history, self.test_acc_best, self.model_name, self.split_name)

        return self.test_acc_best

    @property
    def test_acc_sum(self) -> float:
        return sum(self.test_acc_list)

    def evaluate(self) -> Tuple[float, float]:
        """评估模型在测试集上的性能。"""
        self.model.eval()
        total_loss = 0.0
        correct_cnt = 0
        total_cnt = 0

        with torch.no_grad():
            for batch in self.test_loader:
                X, Y = batch[0], batch[1]
                x, y = X.to(self.device), Y.to(self.device)

                out = self.model(x)  # may return extra outputs
                if isinstance(out, tuple) and len(out) >= 1:
                    logits = out[0]
                else:
                    logits = out
                loss = self.criterion(logits, y)
                total_loss += loss.item() * x.size(0)
                pred_y = logits.argmax(dim=1)  # type: ignore
                correct_cnt += pred_y.eq(y).sum().item()
                total_cnt += x.size(0)

        avg_loss = total_loss / total_cnt
        acc = correct_cnt / total_cnt

        return avg_loss, acc


set_random_seed(20)

# 训练超参（仿照 msmda_test.py 的配置方式）
params = {
    "epochs": 200,
    "early_stop_patience": 30,
    "use_mixed_precision": True,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "max_norm": 3.0,
    "label_smoothing": 0.2,
}


def train_from_loaders(
    device: torch.device,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    split_name: str,
    run_name: str,
) -> dict:
    """训练给定 DataLoader（用于统一 LOso / 5-fold 等逻辑）。"""

    trainer = ConformerLiteTrainer(
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=params["epochs"],
        early_stop_patience=params["early_stop_patience"],
        use_mixed_precision=params["use_mixed_precision"],
        lr=params["lr"],
        weight_decay=params["weight_decay"],
        max_norm=params["max_norm"],
        label_smoothing=params["label_smoothing"],
        run_name=run_name,
    )

    trainer.bind_split_info(split_name)

    best_acc = trainer.train()
    final_acc = trainer.test_acc_list[-1] if trainer.test_acc_list else 0.0

    return {
        "best_test_acc": best_acc,
        "final_test_acc": final_acc,
    }


def train_interface(
    data_loader: SEEDDataLoader,
    device: torch.device,
    sub: int,
    sess: int,
    split_mode: str = "inner_trial",
    fold_idx: int = 4,
) -> dict:
    """
    训练单个被试的单个 fold，返回结果字典。

    Parameters
    ----------
    split_mode : str
        可选: "inner_trial" 或 "cross_trial"。

    Parameters
    ----------
    data_loader : SEEDDataLoader
        数据加载器实例
    device : torch.device
        计算设备
    sub : int
        被试编号 (1-15)
    sess : int
        session 编号 (0 或 1)
    fold_idx : int
        测试 fold 索引 (0-4)

    Returns
    -------
    dict
        包含 test_sub, best_test_acc, final_test_acc 的字典
    """
    if split_mode == "inner_trial":
        train_loader, test_loader = data_loader.inner_trial5fold(
            sub=sub, sess=sess, test_idx=fold_idx
        )
    elif split_mode == "cross_trial":
        train_loader, test_loader = data_loader.cross_trial5fold(
            sub=sub, sess=sess, test_idx=fold_idx, align_ea=True
        )
    else:
        raise ValueError(
            f"Unsupported split_mode={split_mode!r}, expect 'inner_trial' or 'cross_trial'"
        )

    trainer = ConformerLiteTrainer(
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=params["epochs"],
        early_stop_patience=params["early_stop_patience"],
        use_mixed_precision=params["use_mixed_precision"],
        lr=params["lr"],
        weight_decay=params["weight_decay"],
        max_norm=params["max_norm"],
        label_smoothing=params["label_smoothing"],
        run_name=f"conformerlite_sub{sub}_sess{sess}_fold{fold_idx}",
    )

    # split_name 用于结果文件与可视化命名
    split_name = make_split_tag(
        split_mode,
        train_sub=sub,
        train_sess=sess,
        fold=fold_idx,
    )
    trainer.bind_split_info(split_name)

    best_acc = trainer.train()
    final_acc = trainer.test_acc_list[-1] if trainer.test_acc_list else 0.0

    print(
        f"Sub={sub} | Sess={sess} | Fold={fold_idx} | "
        f"Best: {best_acc:.4f} | Final: {final_acc:.4f}"
    )

    return {
        "test_sub": sub,
        "test_sess": sess,
        "test_fold": fold_idx,
        "best_test_acc": best_acc,
        "final_test_acc": final_acc,
    }


def main() -> None:

    device = torch.device(
        "cuda" if torch.cuda.is_available() else exit("No GPU available")
    )

    data_loader = SEEDDataLoader()

    # ---------- 实验配置 ----------
    # 可选项："inner_trial"、"cross_trial"、"loso"
    experiment_mode = "loso"

    session_id = 1
    fold_idx = 4  # 仅在 inner_trial/cross_trial 模式下有效

    results = []

    if experiment_mode in {"inner_trial", "cross_trial"}:
        # 每个被试分别跑一个 fold（inner_trial 或 cross_trial）
        for sub in range(1, 16):
            print("\n" + "=" * 70)
            print(f"ConformerLite {experiment_mode} | sess={session_id} | sub={sub}")

            result = train_interface(
                data_loader=data_loader,
                device=device,
                sub=sub,
                sess=session_id,
                split_mode=experiment_mode,
                fold_idx=fold_idx,
            )
            results.append(result)

    elif experiment_mode == "loso":
        # LOSO: 15 个被试，依次作为测试集，其余为训练集
        for test_sub in range(1, 16):
            print("\n" + "=" * 70)
            print(f"ConformerLite LOSO | sess={session_id} | test_sub={test_sub}")

            train_loader, test_loader = data_loader.leave_one_sub_out(
                test_sub=test_sub,
                sess=session_id,
                shuffle=True,
            )

            split_name = make_split_tag(
                "loso",
                test_sub=test_sub,
                train_sess=session_id,
                test_sess=session_id,
            )

            run_name = f"conformerlite_loso_sub{test_sub}_sess{session_id}"
            result = train_from_loaders(
                device=device,
                train_loader=train_loader,
                test_loader=test_loader,
                split_name=split_name,
                run_name=run_name,
            )

            result.update({"test_sub": test_sub, "test_sess": session_id})
            results.append(result)

    else:
        raise ValueError(f"Unsupported experiment_mode: {experiment_mode}")

    # 计算统计量
    best_list = np.asarray([r["best_test_acc"] for r in results], dtype=float)
    final_list = np.asarray([r["final_test_acc"] for r in results], dtype=float)

    print("\n" + "=" * 70)
    print("Summary")
    print(
        f"Completed: {len(results)}/{15} | "
        f"Best Acc Mean±Std: {np.mean(best_list):.4f} ± {np.std(best_list):.4f}"
    )
    print(f"Final Acc Mean±Std: {np.mean(final_list):.4f} ± {np.std(final_list):.4f}")
    print(f"Best Acc All: {best_list}")
    print(f"Final Acc All: {final_list}")


if __name__ == "__main__":
    main()
