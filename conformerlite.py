import torch
from torch import Tensor
import torch.nn as nn
from typing import Tuple, Optional
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


class ConformerLite(nn.Module):
    """
    轻量版官方模型：
    - 保留官方 ShallowNet 嵌入
    - 保留官方展平分类头
    - 仅缩减 Transformer 深度和 FFN 宽度，加快训练
    """

    def __init__(
        self,
        emb_size: int = 40,
        num_heads: int = 4,
        depth: int = 2,
        n_classes: int = 3,
        drop_p: float = 0.5,
        forward_expansion: int = 2,
        forward_drop_p: float = 0.5,
        patch_hidden: int = 40,
        patch_time_kernel: int = 25,
        patch_pool_kernel: tuple[int, int] = (1, 75),
        patch_pool_stride: tuple[int, int] = (1, 15),
        patch_dropout: float = 0.5,
    ):
        super().__init__()
        self.model_params = {
            "emb_size": emb_size,
            "num_heads": num_heads,
            "depth": depth,
            "n_classes": n_classes,
            "drop_p": drop_p,
            "forward_expansion": forward_expansion,
            "forward_drop_p": forward_drop_p,
            "patch_hidden": patch_hidden,
            "patch_time_kernel": patch_time_kernel,
            "patch_pool_kernel": patch_pool_kernel,
            "patch_pool_stride": patch_pool_stride,
            "patch_dropout": patch_dropout,
        }

        self.embedding = PatchEmbedding(
            emb_size=emb_size,
            hidden_channels=patch_hidden,
            time_kernel=patch_time_kernel,
            pool_kernel=patch_pool_kernel,
            pool_stride=patch_pool_stride,
            dropout=patch_dropout,
        )

        # 自动推断 patch 数量（避免依赖硬编码值）
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 62, 200)
            num_patches = self.embedding(dummy).shape[1]

        self.transformer = TransformerEncoder(
            num_heads=num_heads,
            depth=depth,
            emb_size=emb_size,
            drop_p=drop_p,
            forward_expansion=forward_expansion,
            forward_drop_p=forward_drop_p,
        )
        self.head = ClassificationHead(emb_size, n_classes, num_patches)

    def forward(self, x: Tensor):
        emb = self.embedding(x)         # (batch, num_patches, emb_size)
        t = self.transformer(emb)       # (batch, num_patches, emb_size)
        logits, features = self.head(t)

        return logits, features, emb


class PatchEmbedding(nn.Module):
    """
    原始ShallowNet嵌入层（通常是时域卷积、空间卷积、非线性/池化）
    输入: (batch, 1, 62, 200)
    输出: (batch, num_patches, emb_size)
    """

    def __init__(
        self,
        emb_size: int,
        hidden_channels: int,
        time_kernel: int,
        pool_kernel: tuple[int, int],
        pool_stride: tuple[int, int],
        dropout: float,
    ):
        super().__init__()

        # ShallowNet - 论文中的标准配置
        self.shallownet = nn.Sequential(
            nn.Conv2d(
                1,
                hidden_channels,
                kernel_size=(1, time_kernel),
                stride=(1, 1),
            ),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=(62, 1),
                stride=(1, 1),
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=pool_kernel, stride=pool_stride),
            nn.Dropout(dropout),
        )

        # 投影到嵌入维度
        self.projection = nn.Sequential(
            nn.Conv2d(hidden_channels, emb_size, kernel_size=(1, 1), stride=(1, 1)),
            Rearrange("b e h w -> b (h w) e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (batch, 1, 62, 200)
        Returns:
            (batch, num_patches, emb_size)
        """
        x = self.shallownet(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    """
    标准多头自注意力机制（论文原实现）
    """

    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads

        self.queries = nn.Linear(emb_size, emb_size)
        self.keys = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)

        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x: (batch, seq_len, emb_size)
        Returns:
            (batch, seq_len, emb_size)
        """
        # 多头拆分
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)

        # 计算注意力权重
        energy = torch.einsum("bhqd, bhkd -> bhqk", queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy = energy.masked_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)

        # 应用注意力
        out = torch.einsum("bhal, bhlv -> bhav", att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)

        return out


class ResidualAdd(nn.Module):
    """
    残差连接包装器
    """

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return x + self.fn(x, **kwargs)


class FeedForwardBlock(nn.Sequential):
    """
    前馈网络块
    """

    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    """
    标准Transformer编码器块: LN->MHA->LN->FFN（论文原设计）
    """

    def __init__(self, emb_size, num_heads, drop_p, forward_expansion, forward_drop_p):
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    MultiHeadAttention(emb_size, num_heads, drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    FeedForwardBlock(
                        emb_size, expansion=forward_expansion, drop_p=forward_drop_p
                    ),
                    nn.Dropout(drop_p),
                )
            ),
        )


class TransformerEncoder(nn.Sequential):
    """
    堆叠的Transformer编码器块
    """

    def __init__(
        self,
        num_heads,
        depth,
        emb_size,
        drop_p,
        forward_expansion,
        forward_drop_p,
    ):
        super().__init__(
            *[
                TransformerEncoderBlock(
                    emb_size,
                    num_heads=num_heads,
                    drop_p=drop_p,
                    forward_expansion=forward_expansion,
                    forward_drop_p=forward_drop_p,
                )
                for _ in range(depth)
            ]
        )


class ClassificationHead(nn.Module):
    """官方分类头（论文原设计）。

    通过展平 patch 特征并用两层全连接分类。

    注意：patch 数量依赖于 PatchEmbedding 的池化参数（kernel/stride），
    可能不是固定的 7，还可能是 11、12 等。因此这里需要传入实际 patch 数量。
    """

    def __init__(self, emb_size, n_classes, num_patches: int):
        super().__init__()

        in_features = num_patches * emb_size
        self.fc = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(16, n_classes),
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: (batch, num_patches, emb_size) -> e.g., (B, 7, 40)
        Returns:
            logits: (batch, n_classes)
            features: (batch, 280) - 展平特征，用于可视化/分析
        """
        # 展平所有patch
        features = x.contiguous().view(x.size(0), -1)  # (B, 280)
        logits = self.fc(features)  # 每行[负类分数，中性分数，正类分数]
        return logits, features