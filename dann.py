import numpy as np
import torch
import torch.nn as nn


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


class GRL(torch.autograd.Function):
    """
    梯度反转层 (Gradient Reversal Layer)，用于域适应中的对抗学习
    """

    iter_num = 0
    alpha = 10.0
    low = 0.0
    high = 1.0
    max_iter = 2000.0

    @staticmethod
    def forward(ctx, input):
        return input.clone()

    @staticmethod
    def backward(ctx, grad_output):
        grl = GRL
        grl.iter_num += 1
        coeff = float(
            2.0
            * (grl.high - grl.low)
            / (1.0 + np.exp(-grl.alpha * grl.iter_num / grl.max_iter))
            - (grl.high - grl.low)
            + grl.low
        )
        return -coeff * grad_output


class DANN(nn.Module):
    """
    域自适应神经网络 (Domain Adversarial Neural Network)
    包含共享特征提取器、分类器和域判别器
    """

    def __init__(self, num_classes=3):
        super().__init__()
        self.feature_extractor = CFE()  # 共享特征提取器
        self.classifier = nn.Linear(64, num_classes)  # 分类器

        # 域判别器network
        self.domain_discriminator = nn.Sequential(
            nn.Linear(64, 32),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(32, 32),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # >0.5表示源域
        )
        self._init_weights()

    def _init_weights(self):
        """初始化对抗网络权重"""
        layers = [m for m in self.domain_discriminator if isinstance(m, nn.Linear)]
        for i, layer in enumerate(layers):
            std = 0.01 if i < 2 else 0.3
            layer.weight.data.normal_(0, std)
            layer.bias.data.fill_(0.0)

    def forward(self, data):
        """
        前向传播
        返回: (class_logits, domain_logits) 用于训练，或 (class_logits, features) 用于推理
        """
        features = self.feature_extractor(data)  # 特征提取
        class_logits = self.classifier(features)  # 分类头

        # 对特征用GRL进行反转
        grl_features = GRL.apply(features)
        # 对GRL层的特征进行域判别
        domain_logits = self.domain_discriminator(grl_features)

        return class_logits, domain_logits
