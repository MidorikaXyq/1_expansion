# siestapp/sleep/expansion.py
import sys
from typing import Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.no_grad()
def propose_and_expand(model: nn.Module,
                       bottleneck_ranking: List[tuple],
                       topk: int = 1,
                       delta: int = 16) -> List[int]:
    """
    选择Top-K瓶颈层进行通道加宽（每层+delta）。返回实际扩张的层索引列表。
    """
    chosen = [i for i,_ in sorted(bottleneck_ranking, key=lambda x: x[1], reverse=True)[:topk]]
    for idx in chosen:
        try:
            model.widen_block(idx, delta=delta)
        except Exception as e:
            print(f"[WARN] expand layer {idx} failed: {e}")
    return chosen

def short_finetune(model: nn.Module, optimizer: torch.optim.Optimizer,
                   replay_sampler, steps: int = 200, device: str = "cuda"):
    """
    对难例/回放做短微调，帮助新通道“接住”困难模式。
    """
    model.train()
    for _ in range(steps):
        batch = replay_sampler()
        if batch is None:
            break
        x, y, _ = batch
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

@torch.no_grad()
def acceptance_test(model: nn.Module, val_loader, device: str = "cuda") -> Tuple[float, int]:
    model.eval()
    correct, total = 0, 0
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(-1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    acc = correct / max(total, 1)
    params = sum(p.numel() for p in model.parameters())
    return acc, params
