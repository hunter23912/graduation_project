import torch.nn as nn
import torch


def mmd_linear(X, Y):
    """
    最大均值差异 maximum mean discrepancy
    """
    delta = X - Y
    loss = torch.mean(torch.matmul(delta, delta.T))
    return loss


class CFE(nn.Module):
    """
    通用特征提取器
    """

    def __init__(self):
        super().__init__()
        self.module = nn.Sequential(
            nn.Linear(310, 256),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),  # 原地修改张量
            nn.Linear(256, 128),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Linear(128, 64),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x):
        x = self.module(x)
        return x


class DAN_MMD(nn.Module):
    def __init__(self):
        super().__init__()
        self.sharedNet = CFE()
        self.cls_fc = nn.Linear(64, 3)

    def forward(self, data_src, data_tgt):
        loss = 0
        data_src_feature = self.sharedNet(data_src)
        if self.training:
            data_tgt_feature = self.sharedNet(data_tgt)
            loss += mmd_linear(data_src_feature, data_tgt_feature)

        data_src_cls = self.cls_fc(data_src_feature)
        return data_src_cls, loss
