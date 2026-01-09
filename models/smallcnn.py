# siestapp/models/smallcnn.py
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

class SmallCNN(nn.Module):
    """
    Plain CNN: [32] -> pool -> [64] -> pool -> [128] -> GAP -> FC(10)
    仅3个Conv块，便于通道加宽和调参。
    """
    def __init__(self, c1=32, c2=64, c3=128, num_classes=10):
        super().__init__()
        self.blocks = nn.ModuleList([
            ConvBNReLU(3, c1),
            ConvBNReLU(c1, c2),
            ConvBNReLU(c2, c3)
        ])
        self.pool = nn.MaxPool2d(2)
        self.classifier = nn.Linear(c3, num_classes)
        print("this is SmallCNN")

    def forward(self, x):
        x = self.blocks[0](x)
        x = self.pool(x)
        x = self.blocks[1](x)
        x = self.pool(x)
        x = self.blocks[2](x)
        x = F.adaptive_avg_pool2d(x, 1).squeeze(-1).squeeze(-1)
        logits = self.classifier(x)
        return logits

    # -------- 扩张原语：对指定block进行“通道加宽” --------
    @torch.no_grad()
    def widen_block(self, idx: int, delta: int = 16, noise_std: float = 1e-3):
        """
        将 blocks[idx] 的输出通道 +delta，并同步调整下游层的输入通道/FC输入。
        采用 Net2Wider 的保函数初始化思想；**所有新层放在原权重同一 device**。
        """
        assert 0 <= idx < len(self.blocks), "block idx out of range"
        blk = self.blocks[idx]
        assert isinstance(blk, ConvBNReLU)

        old_conv = blk.conv
        old_bn = blk.bn

        # 关键：拿到原层所在设备/数据类型
        dev = old_conv.weight.device
        dtype = old_conv.weight.dtype

        in_ch = old_conv.in_channels
        out_ch = old_conv.out_channels
        new_out = out_ch + delta

        # 1) 扩大当前 conv 的 out_channels
        new_conv = nn.Conv2d(in_ch, new_out,
                             kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride,
                             padding=old_conv.padding,
                             bias=False).to(dev, dtype)
        # 拷贝旧权重
        new_conv.weight[:out_ch].copy_(old_conv.weight)
        # 新通道=随机挑选旧通道复制+微扰
        if out_ch > 0:
            import random
            for j in range(out_ch, new_out):
                src = random.randrange(0, out_ch)
                new_conv.weight[j].copy_(old_conv.weight[src])
                new_conv.weight[j].add_(noise_std * torch.randn_like(old_conv.weight[src], device=dev, dtype=dtype))
        blk.conv = new_conv

        # 2) 扩大 BN
        new_bn = nn.BatchNorm2d(new_out).to(dev)
        new_bn.weight[:out_ch].copy_(old_bn.weight)
        new_bn.bias[:out_ch].copy_(old_bn.bias)
        new_bn.running_mean[:out_ch].copy_(old_bn.running_mean)
        new_bn.running_var[:out_ch].copy_(old_bn.running_var)
        # 新增通道初始化更“轻声”介入
        new_bn.weight[out_ch:].fill_(0.01)
        new_bn.bias[out_ch:].zero_()
        blk.bn = new_bn

        # 3) 同步调整“下游”层的输入通道
        if idx < len(self.blocks) - 1:
            nxt_blk = self.blocks[idx + 1]
            nxt_conv = nxt_blk.conv
            old_w = nxt_conv.weight.data.to(dev, dtype)  # [out, in, k, k]
            new_in = old_w.shape[1] + delta

            nxt_conv_new = nn.Conv2d(new_in, nxt_conv.out_channels,
                                     kernel_size=nxt_conv.kernel_size,
                                     stride=nxt_conv.stride,
                                     padding=nxt_conv.padding,
                                     bias=False).to(dev, dtype)
            nxt_conv_new.weight.data.zero_()
            nxt_conv_new.weight.data[:, :old_w.shape[1]].copy_(old_w)
            nxt_blk.conv = nxt_conv_new
        else:
            # 扩大 classifier in_features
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

    # 返回每个卷积块的 (in_ch, out_ch)
    def channel_layout(self) -> List[Tuple[int, int]]:
        arr = []
        for b in self.blocks:
            arr.append((b.conv.in_channels, b.conv.out_channels))
        return arr
