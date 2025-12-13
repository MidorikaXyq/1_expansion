# siestapp/awake/trainer.py
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from replay.buffer import ReplayBuffer
from sleep.saturation import SaturationTracker

def derpp_loss(current_logits, current_y, buf_logits=None, buf_y=None, alpha=0.5, beta=0.5, T=1.0):
    """
    DER++近似实现：
    - 当前样本：CE
    - 回放样本：CE(buf) + KD(buf_probs || current_logits)
    """
    loss = F.cross_entropy(current_logits, current_y)
    if buf_y is not None:
        loss += alpha * F.cross_entropy(buf_logits, buf_y)
    if buf_logits is not None:
        with torch.no_grad():
            # 使用缓冲中存过的概率作为teacher；若缓冲未存，就跳过此项
            pass
    return loss

def kd_logit_mse(p_old: torch.Tensor, logits_new: torch.Tensor):
    # 用MSE对齐概率分布（DER++常用）
    p_new = F.softmax(logits_new, dim=-1)
    return F.mse_loss(p_new, p_old)

class AwakeTrainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 buffer: ReplayBuffer, device: str = "cuda",
                 use_derpp: bool = True, alpha: float = 0.5, beta: float = 0.5,
                 tracker: Optional[SaturationTracker] = None,   # <<< 新增
                 track_g_new: bool = True):                     # <<< 新增
        self.model = model
        self.opt = optimizer
        self.buffer = buffer
        self.device = device
        self.use_derpp = use_derpp
        self.alpha = alpha
        self.beta = beta
        self.tracker = tracker
        self.track_g_new = track_g_new

    def step(self, x: torch.Tensor, y: torch.Tensor, replay_ratio: float = 1.0) -> Dict[str, float]:
        self.model.train()
        x = x.to(self.device)
        y = y.to(self.device)

        # 取回放
        buf = self.buffer.sample(int(x.size(0) * replay_ratio))
        bx = by = bprobs = None
        if buf is not None:
            bx, by, bprobs = buf

        # 前向（当前流）
        logits = self.model(x)
        loss_cur = F.cross_entropy(logits, y)

        # 组装总 loss（含 replay/DER++）
        loss = loss_cur
        if buf is not None:
            blogits = self.model(bx)
            loss = loss + self.alpha * F.cross_entropy(blogits, by)
            if self.use_derpp and bprobs is not None:
                loss = loss + self.beta * kd_logit_mse(bprobs, blogits)

        # ========= 反向 =========
        self.opt.zero_grad(set_to_none=True)

        # (A) 只用当前流梯度更新 G_new（retain_graph 保留图）
        if self.tracker is not None and self.track_g_new:
            loss_cur.backward(retain_graph=True)
            self.tracker.update_from_model_grads(self.model, kind="g_new")
            self.opt.zero_grad(set_to_none=True)

        # (B) 正常用总 loss 更新参数
        loss.backward()
        self.opt.step()

        # 更新缓冲区（存概率）
        with torch.no_grad():
            probs = F.softmax(self.model(x), dim=-1)
            self.buffer.add_batch(x.detach().cpu(), y.detach().cpu(), probs.detach().cpu())

        # 统计
        with torch.no_grad():
            acc = (logits.argmax(-1) == y).float().mean().item()
        return {"loss": float(loss.item()), "acc": acc}
