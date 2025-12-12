# siestapp/sleep/pruning.py
from typing import Dict
import torch
import torch.nn as nn

def bn_l1_regularizer(model: nn.Module, lmbd: float = 1e-4):
    reg = 0.0
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            reg = reg + m.weight.abs().sum()
    return lmbd * reg

@torch.no_grad()
def mask_prune_by_bn_gamma(model: nn.Module, percentile: float = 20.0) -> Dict[str, int]:
    """
    不改shape，只把小gamma的通道mask为0（通过BN权重=0达到“关闭”效果）。
    真实算量不会降，但有效容量被“释放”（为扩张做准备）；便于工程先跑通。
    """
    gammas = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            gammas.append(m.weight.abs().detach().view(-1))
    if not gammas:
        return {}
    allg = torch.cat(gammas)
    thr = torch.quantile(allg, percentile/100.0).item()

    pruned = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            mask = (m.weight.abs() < thr)
            n = int(mask.sum().item())
            if n > 0:
                m.weight[mask] = 0.0
            pruned[name] = n
    return pruned
