# siestapp/sleep/diagnostics.py
from typing import Dict, List, Tuple
import torch
import torch.nn as nn

def collect_activation_stats(model: nn.Module, sample_batch: torch.Tensor) -> Dict[int, Dict[str, float]]:
    """
    计算每个ConvBNReLU块的激活“死区率”（ReLU为0占比）
    """
    stats = {}
    hooks = []
    idx = -1
    def make_hook(i):
        def _hook(_m, _in, out):
            with torch.no_grad():
                zeros = (out <= 0).float().mean().item()
                stats[i] = stats.get(i, {})
                stats[i]["dead_relu"] = zeros
        return _hook

    # 只hook blocks[i].relu 后的输出
    for i, b in enumerate(model.blocks):
        if hasattr(b, "relu"):
            hooks.append(b.relu.register_forward_hook(make_hook(i)))

    model.eval()
    with torch.no_grad():
        _ = model(sample_batch)

    for h in hooks:
        h.remove()
    return stats

def collect_grad_stats(model: nn.Module, loss: torch.Tensor) -> Dict[int, Dict[str, float]]:
    """
    反向一次后，统计每个卷积块的grad范数
    """
    for p in model.parameters():  # 清梯度不是必须，但更干净
        if p.grad is not None:
            p.grad = None
    loss.backward(retain_graph=True)

    stats = {}
    for i, b in enumerate(model.blocks):
        g = 0.0
        if b.conv.weight.grad is not None:
            g += float(b.conv.weight.grad.detach().norm().item())
        if b.bn.weight.grad is not None:
            g += float(b.bn.weight.grad.detach().norm().item())
        stats[i] = stats.get(i, {})
        stats[i]["grad_norm"] = g
    return stats

def bn_usage(model: nn.Module) -> Dict[int, Dict[str, float]]:
    stats = {}
    for i, b in enumerate(model.blocks):
        w = b.bn.weight.detach().abs()
        stats[i] = {"bn_gamma_mean": float(w.mean().item())}
    return stats

def aggregate_bottleneck_score(act: Dict[int, Dict[str,float]],
                               grd: Dict[int, Dict[str,float]],
                               bnu: Dict[int, Dict[str,float]],
                               alpha=1.0, beta=1.0, gamma=1.0) -> List[Tuple[int, float]]:
    """
    Score(L) = alpha*grad_norm + beta*dead_relu + gamma*(1 - norm_bn_gamma)
    """
    # normalize terms
    import numpy as np
    keys = sorted(set(act.keys()) | set(grd.keys()) | set(bnu.keys()))
    G = np.array([grd.get(k,{}).get("grad_norm",0.0) for k in keys], dtype=float)
    A = np.array([act.get(k,{}).get("dead_relu",0.0) for k in keys], dtype=float)
    B = np.array([bnu.get(k,{}).get("bn_gamma_mean",0.0) for k in keys], dtype=float)

    def nz_norm(x):
        return (x - x.min())/(x.max()-x.min()+1e-8)

    Gn, An, Bn = nz_norm(G), nz_norm(A), nz_norm(B)
    score = alpha*Gn + beta*An + gamma*(1.0 - Bn)
    return list(zip(keys, score.tolist()))
