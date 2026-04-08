import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import math
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from dan_mmd import DAN_MMD
from tools import load_data_npz, norm, setup_seed


class DAN_MMD_Trainer:
    def __init__(
        self,
        model,
        source_loader,
        target_loader,
        iteration,
        lr,
        log_interval,
        patience,
        run_name,
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else exit("No GPU available")
        )
        self.model = model.to(self.device)
        self.source_loader = source_loader
        self.target_loader = target_loader
        self.iteration = iteration
        self.log_interval = log_interval
        self.patience = patience
        self.cls_criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        tb_dir = f"results/logs/tensorboard/{run_name}_{time.strftime('%m%d_%H%M', time.localtime())}"
        os.makedirs(tb_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tb_dir)
        self.tb_dir = tb_dir
        self.best_test_acc = 0.0
        self.final_test_acc = 0.0
        self.best_model_state = None
        self.patience_counter = 0

    def _next_batch(self, iterator, loader):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        return batch, iterator

    def evaluate(self):
        self.model.eval()
        loss_sum = correct = total = 0.0
        with torch.no_grad():
            for data, target in self.target_loader:
                data = data.to(self.device)
                target = target.to(self.device).view(-1)
                logits, _ = self.model(data)
                batch = target.size(0)
                loss_sum += float(self.cls_criterion(logits, target).item()) * batch
                total += batch
                correct += int((logits.argmax(dim=1) == target).sum().item())
        return loss_sum / max(total, 1), correct / max(total, 1)

    def train(self):
        source_iter = iter(self.source_loader)
        target_iter = iter(self.target_loader)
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
            source_logits, mmd_loss = self.model(source_data, target_data)
            cls_loss = self.cls_criterion(source_logits, source_label)
            loss = cls_loss + mmd_loss
            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                train_acc = (
                    (source_logits.argmax(dim=1) == source_label).float().mean().item()
                )

            self.writer.add_scalar("loss/train", float(loss.item()), i)
            self.writer.add_scalar("loss/cls_loss", float(cls_loss.item()), i)
            self.writer.add_scalar("loss/mmd_loss", float(mmd_loss.item()), i)
            self.writer.add_scalar("acc/train", float(train_acc), i)

            if i % self.log_interval == 0:
                test_loss, test_acc = self.evaluate()
                self.final_test_acc = test_acc
                self.writer.add_scalar("loss/test", float(test_loss), i)
                self.writer.add_scalar("acc/test", float(test_acc), i)
                if test_acc > self.best_test_acc:
                    self.best_test_acc = test_acc
                    self.best_model_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.model.state_dict().items()
                    }
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                print(
                    f"[{i:d}/{self.iteration:d}] "
                    f"loss {loss.item():.6f} | cls_loss {cls_loss.item():.6f} | "
                    f"mmd_loss {mmd_loss.item():.6f} | train_acc {train_acc:.4f} | "
                    f"test_acc {test_acc:.4f} | patience {self.patience_counter}/{self.patience}"
                )
                if self.patience_counter >= self.patience:
                    if self.best_model_state is not None:
                        self.model.load_state_dict(self.best_model_state)
                    break
        self.writer.flush()
        self.writer.close()
        print(f"TensorBoard 日志目录: {self.tb_dir}")
        return self.best_test_acc, self.final_test_acc


def cross_sub_loader(data, label, sess, test_sub):
    one_sess_data, one_sess_label = data[sess], label[sess]
    train_idxs = list(range(15))
    del train_idxs[test_sub]
    source_data, source_label = one_sess_data[train_idxs], one_sess_label[train_idxs]
    target_data, target_label = one_sess_data[test_sub], one_sess_label[test_sub]
    assert source_data.shape == (14, 3394, 310), "source_data shape wrong"
    assert source_label.shape == (14, 3394, 1), "source_label shape wrong"
    assert target_data.shape == (3394, 310), "target_data shape wrong"
    assert target_label.shape == (3394, 1), "target_label shape wrong"
    source_loader = DataLoader(
        TensorDataset(
            torch.tensor(np.concatenate(source_data, axis=0), dtype=torch.float32),
            torch.tensor(np.concatenate(source_label, axis=0), dtype=torch.long),
        ),
        batch_size=params["batch_size"],
        shuffle=True,
        drop_last=True,
    )
    target_loader = DataLoader(
        TensorDataset(
            torch.tensor(target_data, dtype=torch.float32),
            torch.tensor(target_label, dtype=torch.long),
        ),
        batch_size=params["batch_size"],
        shuffle=True,
        drop_last=True,
    )
    return source_loader, target_loader


def train_interface(data, label, sess, test_sub):
    source_loader, target_loader = cross_sub_loader(data, label, sess, test_sub)
    assert isinstance(source_loader, DataLoader), "source_loader type wrong"
    assert isinstance(target_loader, DataLoader), "target_loader type wrong"
    trainer = DAN_MMD_Trainer(
        model=DAN_MMD(),
        source_loader=source_loader,
        target_loader=target_loader,
        iteration=int(math.ceil(params["epochs"] * 3394 / params["batch_size"])),
        lr=params["lr"],
        log_interval=params["log_interval"],
        patience=params["patience"],
        run_name=f"dan_mmd_sub{test_sub}_sess{sess}",
    )
    best_acc, final_acc = trainer.train()
    print(
        f"Target_sub_id: {test_sub} | current_sess_id: {sess} | Best: {best_acc:.4f} | Final: {final_acc:.4f}"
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
    results = []
    for sub in range(15):
        print("\n" + "=" * 70)
        print(f"DAN mini cross-sub | sess=0 | test_sub={sub}")
        results.append(train_interface(data, label, sess=0, test_sub=sub))

    best = np.asarray([r["best_test_acc"] for r in results], dtype=float)
    final = np.asarray([r["final_test_acc"] for r in results], dtype=float)
    print("\n" + "=" * 70)
    print(f"Best Acc Mean±Std: {np.mean(best):.4f} ± {np.std(best):.4f}")
    print(f"Final Acc Mean±Std: {np.mean(final):.4f} ± {np.std(final):.4f}")


if __name__ == "__main__":
    main()
