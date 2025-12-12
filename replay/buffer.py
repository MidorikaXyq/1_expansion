# siestapp/replay/buffer.py
from typing import Optional, Tuple
import torch
import torch.nn.functional as F
import random

class ReplayBuffer:
    """
    存储 (x, y, probs)；DER++需要存过去的预测概率（或logits）。
    使用简洁的reservoir策略；后续可换 MIR/PCR。
    """
    def __init__(self, capacity: int = 2000, num_classes: int = 10, device: str = "cuda"):
        self.capacity = capacity
        self.device = device
        self.num_classes = num_classes
        self.storage = []  # list of (x, y, probs)
        self.seen = 0

    def add_batch(self, x: torch.Tensor, y: torch.Tensor, probs: Optional[torch.Tensor] = None):
        # x: [B, C, H, W]; y: [B]; probs: [B, num_classes]
        B = x.size(0)
        for i in range(B):
            self._add_one(x[i].cpu(), y[i].cpu(), None if probs is None else probs[i].cpu())

    def _add_one(self, x, y, probs):
        self.seen += 1
        if len(self.storage) < self.capacity:
            self.storage.append((x, y, probs))
        else:
            j = random.randint(0, self.seen - 1)
            if j < self.capacity:
                self.storage[j] = (x, y, probs)

    def set_capacity(self, new_capacity: int) -> None:
        """
        动态调整缓冲区容量，用于保持 buffer_size ≈ buffer_ratio * seen。
        - 只要 new_capacity > 0 即可；
        - 如果缩小容量，会随机丢弃一部分已有样本。
        """
        if new_capacity <= 0:
            return
        if new_capacity == self.capacity:
            return

        # 如果缩小，需要丢样本
        if new_capacity < self.capacity and len(self.storage) > new_capacity:
            self.storage = random.sample(self.storage, new_capacity)

        self.capacity = new_capacity

    def sample(self, size: int) -> Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        if len(self.storage) == 0:
            return None
        size = min(size, len(self.storage))
        batch = random.sample(self.storage, size)
        xs, ys, ps = zip(*batch)
        xs = torch.stack(xs, 0).to(self.device)
        ys = torch.stack(ys, 0).to(self.device)
        if ps[0] is None:
            return xs, ys, None
        probs = torch.stack(ps, 0).to(self.device)
        return xs, ys, probs

    def sample_balanced(self, batch_size: int):
        """
        尽量按类别均衡地从 buffer 里采一个 batch。
        - 如果 buffer 太小 / 只有一个类，就退化为原来的 sample。
        """
        if len(self.storage) == 0:
            return None, None, None

        # buffer 太小或者类别过少时，直接用原来的 sample
        if len(self.storage) <= batch_size or self.num_classes <= 1:
            return self.sample(batch_size)

        # 1. 先按 label 把索引分桶
        by_class = {c: [] for c in range(self.num_classes)}
        for idx, (_, y, _) in enumerate(self.storage):
            # y 可能是 int 或 torch.Tensor，两种都兼容
            if torch.is_tensor(y):
                label = int(y.item())
            else:
                label = int(y)
            if label in by_class:
                by_class[label].append(idx)

        # 可能有些 class 当前一个样本都没有，只保留非空的
        available_classes = [c for c, idxs in by_class.items() if idxs]
        if not available_classes:
            return self.sample(batch_size)

        # 2. 先给每个“有数据的类”分一个配额
        per_class = max(1, batch_size // len(available_classes))
        chosen_idx = []

        for c in available_classes:
            idxs = by_class[c]
            k = min(per_class, len(idxs))
            chosen_idx.extend(random.sample(idxs, k))

        # 3. 如果还没凑够 batch_size，用全局随机补齐（避免重复）
        remaining = batch_size - len(chosen_idx)
        if remaining > 0:
            all_indices = list(set(range(len(self.storage))) - set(chosen_idx))
            if len(all_indices) <= remaining:
                chosen_idx.extend(all_indices)
            else:
                chosen_idx.extend(random.sample(all_indices, remaining))

        # 4. 根据最终索引构建 batch
        xs, ys, ps = zip(*[self.storage[i] for i in chosen_idx])
        xs = torch.stack(xs, 0).to(self.device)
        ys = torch.stack(ys, 0).to(self.device)

        if ps[0] is None:
            return xs, ys, None
        probs = torch.stack(ps, 0).to(self.device)
        return xs, ys, probs


    @torch.no_grad()
    def update_probs_from_model(self, model: torch.nn.Module, x: torch.Tensor):
        model.eval()
        logits = model(x)
        probs = F.softmax(logits, dim=-1)
        return probs
