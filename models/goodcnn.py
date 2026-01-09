# siestapp/models/goodcnn.py
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class GoodCNN(nn.Module):
    """
    A better-but-not-too-perfect CNN for CIFAR-100.
    Layout (32x32):
      [c1] -> [c2] -> pool -> [c3] -> [c4] -> pool -> [c5] -> [c6] -> pool -> GAP -> FC(num_classes)

    - 6 conv blocks (vs 3 in SmallCNN), stronger feature extraction.
    - Still plain ConvBNReLU + MaxPool + GAP, leaving room for sleep/expansion improvements.
    - Keeps the same expansion primitives as SmallCNN: widen_block(idx) and channel_layout().
    """
    def __init__(
        self,
        c1: int = 48,
        c2: int = 64,
        c3: int = 96,
        c4: int = 128,
        c5: int = 160,
        c6: int = 192,
        num_classes: int = 100,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            ConvBNReLU(3,  c1),
            ConvBNReLU(c1, c2),

            ConvBNReLU(c2, c3),
            ConvBNReLU(c3, c4),

            ConvBNReLU(c4, c5),
            ConvBNReLU(c5, c6),
        ])
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(p=dropout) if dropout and dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(c6, num_classes)
        print("This is Good CNN")

    def forward(self, x):
        # stage 1
        x = self.blocks[0](x)
        x = self.blocks[1](x)
        x = self.pool(x)  # 32 -> 16

        # stage 2
        x = self.blocks[2](x)
        x = self.blocks[3](x)
        x = self.pool(x)  # 16 -> 8

        # stage 3
        x = self.blocks[4](x)
        x = self.blocks[5](x)
        x = self.pool(x)  # 8 -> 4

        x = F.adaptive_avg_pool2d(x, 1).squeeze(-1).squeeze(-1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits

    # -------- 扩张原语：对指定block进行“通道加宽” --------
    @torch.no_grad()
    def widen_block(self, idx: int, delta: int = 16, noise_std: float = 1e-3):
        """
        将 blocks[idx] 的输出通道 +delta，并同步调整下游层的输入通道/FC输入。
        采用 Net2Wider 的保函数初始化思想；所有新层放在原权重同一 device。
        """
        assert 0 <= idx < len(self.blocks), "block idx out of range"
        blk = self.blocks[idx]
        assert isinstance(blk, ConvBNReLU)

        old_conv = blk.conv
        old_bn = blk.bn

        dev = old_conv.weight.device
        dtype = old_conv.weight.dtype

        in_ch = old_conv.in_channels
        out_ch = old_conv.out_channels
        new_out = out_ch + delta

        # 1) expand current conv out_channels
        new_conv = nn.Conv2d(
            in_ch, new_out,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        ).to(dev, dtype)

        new_conv.weight[:out_ch].copy_(old_conv.weight)

        if out_ch > 0:
            import random
            for j in range(out_ch, new_out):
                src = random.randrange(0, out_ch)
                new_conv.weight[j].copy_(old_conv.weight[src])
                new_conv.weight[j].add_(
                    noise_std * torch.randn_like(old_conv.weight[src], device=dev, dtype=dtype)
                )

        blk.conv = new_conv

        # 2) expand BN
        new_bn = nn.BatchNorm2d(new_out).to(dev)
        new_bn.weight[:out_ch].copy_(old_bn.weight)
        new_bn.bias[:out_ch].copy_(old_bn.bias)
        new_bn.running_mean[:out_ch].copy_(old_bn.running_mean)
        new_bn.running_var[:out_ch].copy_(old_bn.running_var)

        new_bn.weight[out_ch:].fill_(0.01)
        new_bn.bias[out_ch:].zero_()

        blk.bn = new_bn

        # 3) adjust downstream input channels
        if idx < len(self.blocks) - 1:
            nxt_blk = self.blocks[idx + 1]
            nxt_conv = nxt_blk.conv
            old_w = nxt_conv.weight.data.to(dev, dtype)  # [out, in, k, k]
            new_in = old_w.shape[1] + delta

            nxt_conv_new = nn.Conv2d(
                new_in, nxt_conv.out_channels,
                kernel_size=nxt_conv.kernel_size,
                stride=nxt_conv.stride,
                padding=nxt_conv.padding,
                bias=False
            ).to(dev, dtype)

            nxt_conv_new.weight.data.zero_()
            nxt_conv_new.weight.data[:, :old_w.shape[1]].copy_(old_w)
            nxt_blk.conv = nxt_conv_new
        else:
            # expand classifier in_features
            fc = self.classifier
            old_w = fc.weight.data.to(dev, dtype)  # [num_classes, in]
            old_b = fc.bias.data.to(dev, dtype)
            in_f = old_w.shape[1]
            new_in_f = in_f + delta

            new_fc = nn.Linear(new_in_f, old_w.shape[0]).to(dev, dtype)
            new_fc.weight.data.zero_()
            new_fc.weight.data[:, :in_f].copy_(old_w)
            new_fc.bias.data.copy_(old_b)
            self.classifier = new_fc

    def channel_layout(self) -> List[Tuple[int, int]]:
        arr = []
        for b in self.blocks:
            arr.append((b.conv.in_channels, b.conv.out_channels))
        return arr
