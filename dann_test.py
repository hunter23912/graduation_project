import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import math
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from dann import DANN
from tools import norm, setup_seed, load_data_npz


class DANNTrainer:
    def __init__(
        self,
        model: nn.Module,
        source_loader: DataLoader,
        target_loader: DataLoader,
        iteration: int,
        lr: float,
        log_interval: int,
        patience: int,
        run_name: str,
    ):
        # 参数初始化
        self.device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else exit("No GPU available")
        )
        self.model = model.to(self.device)
        self.source_loader = source_loader
        self.target_loader = target_loader
        self.iteration = iteration
        self.lr = lr
        self.log_interval = log_interval
        self.patience = patience

        # 额外属性
        self.cls_criterion = nn.CrossEntropyLoss()  # 分类损失
        self.domain_criterion = nn.BCELoss()  # 域损失
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)  # 优化器

        timestamp = time.strftime("%m%d_%H%M", time.localtime())
        tensorboard_dir = f"results/logs/tensorboard/{run_name}_{timestamp}"
        os.makedirs(tensorboard_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tensorboard_dir)
        self.tensorboard_dir = tensorboard_dir

        self.best_test_acc = 0.0
        self.final_test_acc = 0.0
        self.best_model_state = None
        self.patience_counter = 0

    def _next_batch(self, iterator, loader):
        """
        为了在数据集遍历完后重新生成迭代器，直至迭代次数完成。
        """
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        return batch, iterator

    def evaluate(self) -> tuple[float, float]:
        self.model.eval()
        loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in self.target_loader:
                data = data.to(self.device)
                target = target.to(self.device).view(-1)
                cls_logits, _ = self.model(data)

                batch_size = target.size(0)
                loss = self.cls_criterion(cls_logits, target)
                loss_sum += float(loss.item()) * batch_size
                total += batch_size

                pred = cls_logits.argmax(dim=1)
                correct += int((pred == target).sum().item())

        return loss_sum / max(total, 1), correct / max(total, 1)

    def train(self) -> tuple[float, float]:
        source_iter = iter(self.source_loader)
        target_iter = iter(self.target_loader)

        try:
            for i in range(1, self.iteration + 1):
                self.model.train()

                (source_data, source_label), source_iter = self._next_batch(
                    source_iter, self.source_loader
                )
                (target_data, _), target_iter = self._next_batch(
                    target_iter, self.target_loader
                )

                source_data = source_data.to(self.device)
                source_label = source_label.to(self.device).view(-1)
                target_data = target_data.to(self.device)

                self.optimizer.zero_grad()

                source_cls_logits, source_domain_logits = self.model(source_data)
                _, target_domain_logits = self.model(target_data)

                cls_loss = self.cls_criterion(source_cls_logits, source_label)

                source_domain_labels = torch.ones_like(source_domain_logits)
                target_domain_labels = torch.zeros_like(target_domain_logits)
                domain_loss = self.domain_criterion(
                    torch.cat([source_domain_logits, target_domain_logits], dim=0),
                    torch.cat([source_domain_labels, target_domain_labels], dim=0),
                )

                gamma = 2 / (1 + math.exp(-10 * i / self.iteration)) - 1
                loss = cls_loss + gamma * domain_loss

                loss.backward()
                self.optimizer.step()

                with torch.no_grad():
                    train_acc = (
                        (source_cls_logits.argmax(dim=1) == source_label)
                        .float()
                        .mean()
                        .item()
                    )

                self.writer.add_scalar("loss/train", float(loss.item()), i)
                self.writer.add_scalar("loss/cls_loss", float(cls_loss.item()), i)
                self.writer.add_scalar("loss/domain_loss", float(domain_loss.item()), i)
                self.writer.add_scalar("acc/train", float(train_acc), i)

                if i % self.log_interval == 0:
                    test_loss, test_acc = self.evaluate()
                    self.final_test_acc = test_acc
                    self.writer.add_scalar("loss/test", float(test_loss), i)
                    self.writer.add_scalar("acc/test", float(test_acc), i)

                    if test_acc > self.best_test_acc:
                        self.best_test_acc = test_acc
                        self.patience_counter = 0
                        self.best_model_state = {
                            k: v.detach().cpu().clone()
                            for k, v in self.model.state_dict().items()
                        }
                    else:
                        self.patience_counter += 1

                    print(
                        f"[{i:d}/{self.iteration:d}] "
                        f"loss {loss.item():.6f} | cls_loss {cls_loss.item():.6f} | "
                        f"domain_loss {domain_loss.item():.6f} | train_acc {train_acc:.4f} | "
                        f"test_acc {test_acc:.4f} | patience {self.patience_counter}/{self.patience}"
                    )

                    if self.patience_counter >= self.patience:
                        print(f"Early stopping (patience={self.patience})")
                        if self.best_model_state is not None:
                            self.model.load_state_dict(self.best_model_state)
                        break

        except KeyboardInterrupt:
            print("检测到 Ctrl+C，当前被试训练提前结束。")

        finally:
            self.writer.flush()
            self.writer.close()
            print(f"TensorBoard 日志目录: {self.tensorboard_dir}")

        return self.best_test_acc, self.final_test_acc


def cross_sub_loader(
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

    assert source_data.shape == (14, 3394, 310), "source_data shape wrong"
    assert source_label.shape == (14, 3394, 1), "source_label shape wrong"
    assert target_data.shape == (3394, 310), "target_data shape wrong"
    assert target_label.shape == (3394, 1), "target_label shape wrong"
    source_dataset = TensorDataset(
        torch.tensor(np.concatenate(source_data, axis=0), dtype=torch.float32),
        torch.tensor(np.concatenate(source_label, axis=0), dtype=torch.long),
    )

    target_dataset = TensorDataset(
        torch.tensor(target_data, dtype=torch.float32),
        torch.tensor(target_label, dtype=torch.long),
    )

    source_loader = DataLoader(
        source_dataset, batch_size=params["batch_size"], shuffle=True, drop_last=True
    )
    target_loader = DataLoader(
        target_dataset, batch_size=params["batch_size"], shuffle=True, drop_last=True
    )

    return source_loader, target_loader


def train_interface(
    data: np.ndarray,
    label: np.ndarray,
    sess: int,
    test_sub: int,
) -> dict:
    source_loader, target_loader = cross_sub_loader(data, label, sess, test_sub)

    assert isinstance(source_loader, DataLoader), "source_loader type wrong"
    assert isinstance(target_loader, DataLoader), "target_loader type wrong"

    iteration = int(np.ceil(params["epochs"] * 3394 / params["batch_size"]))

    trainer = DANNTrainer(
        model=DANN(),
        source_loader=source_loader,
        target_loader=target_loader,
        iteration=iteration,
        lr=params["lr"],
        log_interval=params["log_interval"],
        patience=params["patience"],
        run_name=f"dann_sub{test_sub}_sess{sess}",
    )

    best_acc, final_acc = trainer.train()

    print(
        f"Target_sub_id: {test_sub} | current_sess_id: {sess} | "
        f"Best: {best_acc:.4f} | Final: {final_acc:.4f}"
    )
    return {
        "test_sub": test_sub,
        "best_test_acc": best_acc,
        "final_test_acc": final_acc,
    }


params = {
    "batch_size": 256,
    "epochs": 200,
    "lr": 0.01,
    "log_interval": 10,
    "patience": 9999,
}


def main() -> None:
    setup_seed(20)
    data, label = load_data_npz()
    assert data.shape == (3, 15, 3394, 310), "data shape wrong"
    assert label.shape == (3, 15, 3394, 1), "label shape wrong"
    norm(data)
    sess_id = 0
    results = []

    for sub in range(15):
        print("\n" + "=" * 70)
        print(f"DANN cross-sub | sess={sess_id} | test_sub={sub}")
        result_dict = train_interface(data, label, sess=sess_id, test_sub=sub)
        results.append(result_dict)

    best_acc_array = np.asarray([r["best_test_acc"] for r in results], dtype=float)
    final_acc_array = np.asarray([r["final_test_acc"] for r in results], dtype=float)

    print("\n" + "=" * 70)
    print("Cross-Sub Summary")
    print(
        f"Completed: {len(results)} | "
        f"Best Acc Mean±Std: {np.mean(best_acc_array):.4f} ± {np.std(best_acc_array):.4f}"
    )
    print(
        f"Final Acc Mean±Std: {np.mean(final_acc_array):.4f} ± {np.std(final_acc_array):.4f}"
    )


if __name__ == "__main__":
    main()
