# siestapp/sleep/orchestrator.py
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from sleep.pruning import mask_prune_by_bn_gamma
from sleep.diagnostics import collect_activation_stats, collect_grad_stats, bn_usage, aggregate_bottleneck_score
from sleep.expansion import propose_and_expand, short_finetune, acceptance_test
from sleep.saturation import SaturationTracker

class SleepOrchestrator:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 replay_buffer, device: str = "cuda",
                 compress_pct: float = 20.0,
                 expand_topk: int = 1, expand_delta: int = 16,
                 ft_steps: int = 300,
                 logger: Optional[any] = None,
                 commit_with_acceptance: bool = False,
                 enable_expansion: bool = False,
                 enable_compacting: bool = False,
                 buffer_ratio: float = 0.03,
                 min_buffer_size: int = 256,
                 max_buffer_size: Optional[int] = None,
                 base_sleep_lr: float = 0.02,
                 sleep_weight_decay: float = 5e-4,
                 sleep_lr_decay: float = 0.5,
                 sleep_interval_steps: int = 5000,
                 tracker: Optional[SaturationTracker] = None,   # <<< 新增
                 sat_qI: float = 0.7,                            # <<< 新增（观测阈值）
                 sat_qG: float = 0.7                             # <<< 新增（观测阈值）
                 ):
        self.model = model
        self.opt = optimizer
        self.buffer = replay_buffer
        self.device = device
        self.compress_pct = compress_pct
        self.expand_topk = expand_topk
        self.expand_delta = expand_delta
        self.ft_steps = ft_steps
        self.logger = logger
        self.commit_with_acceptance = commit_with_acceptance
        self.enable_expansion = enable_expansion
        self.enable_compacting = enable_compacting

        self.buffer_ratio = buffer_ratio
        self.min_buffer_size = min_buffer_size
        self.max_buffer_size = max_buffer_size
        self.base_sleep_lr = base_sleep_lr
        self.sleep_weight_decay = sleep_weight_decay
        self.sleep_lr_decay = sleep_lr_decay
        self.sleep_interval_steps = int(sleep_interval_steps)

        self.tracker = tracker
        self.sat_qI = float(sat_qI)
        self.sat_qG = float(sat_qG)


    def _log(self, msg: str):
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)

    def _maybe_resize_buffer(self):
        """
        在进入一次 sleep 之前调用：
        按 buffer_ratio * seen 动态增大 buffer.capacity。
        """
        # ReplayBuffer 里我们前面加过 self.seen
        num_seen = getattr(self.buffer, "seen", None)
        if num_seen is None or num_seen <= 0:
            return

        # 理想容量 = ratio * seen
        target = int(num_seen * self.buffer_ratio)
        target = max(target, self.min_buffer_size)
        if self.max_buffer_size is not None:
            target = min(target, self.max_buffer_size)

        # 目前我们只“增大”，不主动缩小（避免无谓丢样本）
        cur = getattr(self.buffer, "capacity", None)
        if cur is None:
            return
        if target > cur:
            if hasattr(self.buffer, "set_capacity"):
                old = self.buffer.capacity
                self.buffer.set_capacity(target)
                self._log(f"[SLEEP] Resize buffer: {old} -> {self.buffer.capacity} (seen={num_seen})")
            else:
                # 理论上不会走到这；只是防御
                self._log(f"[SLEEP] want to resize buffer to {target} but ReplayBuffer has no set_capacity")

    def _build_sleep_optimizer(self) -> torch.optim.Optimizer:
        """
        构建 Sleep 专用 optimizer：
        - 采用 SGD(momentum, weight_decay)
        - 对靠后的层使用更大的 LR，前面的层逐层衰减。
        """
        # 先把所有需要训练的参数拉出来，并反转顺序：
        # 一般 named_parameters() 的顺序是从前到后，所以反转后
        # classifier 层 / 最后几层会先被遍历。
        named_params = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        named_params = list(reversed(named_params))

        params = []
        lr = self.base_sleep_lr  # 从最后一层开始的 lr
        for name, p in named_params:
            params.append({"params": [p], "lr": lr})
            lr *= self.sleep_lr_decay  # 每往前一层 lr 衰减一倍（或其它系数）

        opt = torch.optim.SGD(
            params,
            lr=self.base_sleep_lr,       # 实际使用的是每个 param group 里的 lr
            momentum=0.9,
            weight_decay=self.sleep_weight_decay,
        )
        return opt


    def consolidate(self, steps: int = 300, batch_size: int = 128, *args, **kwargs):
        self._log("SLEEP: Consolidation (short replay fine-tune) .")
        self._maybe_resize_buffer()

        self.model.to(self.device)
        self.model.train()

        sleep_opt = self._build_sleep_optimizer()

        for t in range(steps):
            x, y, _ = self.buffer.sample_balanced(batch_size)
            if x is None:
                break

            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)

            sleep_opt.zero_grad(set_to_none=True)
            loss.backward()

            # <<< 用 replay 的梯度更新 I_old（重要度 EMA）
            if self.tracker is not None:
                self.tracker.update_from_model_grads(self.model, kind="i_old")

            sleep_opt.step()


    def compress(self):
        self._log(f"SLEEP: Compression via BN-gamma masking (percentile={self.compress_pct}%) ...")
        pruned = mask_prune_by_bn_gamma(self.model, percentile=self.compress_pct)
        total_pruned = sum(pruned.values())
        self._log(f"SLEEP: Pruned channels (masked) total={total_pruned}")
        return pruned

    def diagnose(self, val_batch):
        x, y = val_batch
        x, y = x.to(self.device), y.to(self.device)
        act = collect_activation_stats(self.model, x)
        logits = self.model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        grd = collect_grad_stats(self.model, loss)
        bnu = bn_usage(self.model)
        rank = aggregate_bottleneck_score(act, grd, bnu, alpha=1.0, beta=1.0, gamma=1.0)

        rank_sorted = sorted(rank, key=lambda x: x[1], reverse=True)
        return {"act": act, "grd": grd, "bnu": bnu, "rank": rank_sorted}

    def _expand_and_ft(self, model_to_use, rank_sorted):
        chosen = propose_and_expand(model_to_use, rank_sorted, topk=self.expand_topk, delta=self.expand_delta)
        self._log(f"SLEEP: Expansion proposal -> topk={self.expand_topk}, delta={self.expand_delta}, chosen_layers={chosen}")
        model_to_use.to(self.device)
        def sampler():
            return self.buffer.sample(64)
        short_finetune(model_to_use, self.opt, sampler, steps=self.ft_steps, device=self.device)
        return chosen

    def run(self, val_loader, accept_eps=0.004, accept_tau=0.8):
        mode = (
            ("Consolidation" if True else "") +
            (" + Compacting" if self.enable_compacting else "") +
            (" + Expansion" if self.enable_expansion else "")
        )
        self._log(f"MODE: {mode}")

        acc0, p0 = acceptance_test(self.model, val_loader, device=self.device)
        self._log(f"BASELINE: acc={acc0:.4f}, params={p0}")

        # 1) 巩固
        self.consolidate()

        acc_cons, p_cons = acceptance_test(self.model, val_loader, device=self.device)
        self._log(f"POST-CONSOLIDATION: acc={acc_cons:.4f}, params={p_cons}")

        # 2) compacting（可关）
        if self.enable_compacting:
            pruned = self.compress()
        else:
            pruned = []

        # 3) 诊断（旧的瓶颈诊断还保留）
        val_batch = next(iter(val_loader))
        diag = self.diagnose(val_batch)

        # <<< 4) 新增：双指标四象限观测日志（不触发任何动作）
        sat_rows = []
        if self.tracker is not None:
            sat_rows = []
            if self.tracker is not None:
                # (1) 四象限观测（用于解释/调度，不用于触发）
                for layer_idx, s in self.tracker.summarize_quads(self.model, qI=self.sat_qI, qG=self.sat_qG):
                    self._log(
                        f"[SAT] L{layer_idx}: "
                        f"HI&HG={s.hiI_hiG:.2f}, HI&LG={s.hiI_loG:.2f}, "
                        f"LI&HG={s.loI_hiG:.2f}, LI&LG={s.loI_loG:.2f}, "
                        f"pressure={s.pressure:.2f}"
                    )
                    sat_rows.append({
                        "layer": layer_idx,
                        "hiI_hiG": s.hiI_hiG,
                        "hiI_loG": s.hiI_loG,
                        "loI_hiG": s.loI_hiG,
                        "loI_loG": s.loI_loG,
                        "pressure": s.pressure,
                    })

                # (2) 稳定度量 + multiplier 计算（Step-1: 只打印，不施加）
                seen = int(getattr(self.buffer, "seen", 0))
                self.tracker.update_stable_metrics(self.model, qI=self.sat_qI, qG=self.sat_qG, ema_beta=0.25)
                self.tracker.recompute_multipliers(
                    self.model,
                    qI=self.sat_qI,
                    qG=self.sat_qG,
                    seen=seen,
                    horizon_steps=self.sleep_interval_steps,
                    protect_min_hi_lg=0.10,
                    protect_min_hi_hg=0.50,
                    boost_loi_hg=1.15,
                    boost_idle_max=3.0,
                    clip=(0.05, 3.0),
                )
                blocks = getattr(self.model, "blocks", [])
                for li in range(len(blocks)):
                    self._log(self.tracker.debug_layer_report(
                        li,
                        seen=seen,
                        horizon_steps=self.sleep_interval_steps,
                        qI=self.sat_qI,
                        qG=self.sat_qG,
                        topk=4,
                        print_full=True,
                    ))

        # —— 如果扩张关闭：不做扩张 ——（原逻辑不变）
        if not self.enable_expansion:
            acc1, p1 = acceptance_test(self.model, val_loader, device=self.device)
            delta_acc, delta_p = acc1 - acc0, p1 - p0
            return {
                "pre_acc": acc0, "post_acc": acc1,
                "pre_params": p0, "post_params": p1,
                "delta_acc": delta_acc, "delta_params": delta_p,
                "accepted": False,
                "pruned_channels": pruned,
                "expanded_layers": [],
                "rank_top": diag["rank"][:3],
                "sat": sat_rows,              # <<< 新增：把观测结果带回去（可选）
            }

        # —— 扩张开启：走既有流程（试验/直接应用，取决于 commit_with_acceptance） ——
        if self.commit_with_acceptance:
            from copy import deepcopy
            self._log("SLEEP: Try expansion on a cloned model, will commit only if accepted.")
            model_try = deepcopy(self.model).to(self.device)
            _ = self._expand_and_ft(model_try, diag["rank"])
            acc1, p1 = acceptance_test(model_try, val_loader, device=self.device)
            delta_acc, delta_p = acc1 - acc0, p1 - p0
            accept = (delta_acc >= accept_eps) and ((delta_acc / max(delta_p, 1)) >= accept_tau)
            self._log(f"ACCEPTANCE: acc {acc0:.4f} -> {acc1:.4f} (Δ{delta_acc:.4f}); params {p0} -> {p1} (Δ{delta_p}); commit={accept}")

            if accept:
                self.model.load_state_dict(model_try.state_dict())
                self.opt = type(self.opt)(self.model.parameters(), **self.opt.defaults)
                chosen_layers = [i for i,_ in diag["rank"][:self.expand_topk]]
            else:
                chosen_layers = []
        else:
            chosen_layers = self._expand_and_ft(self.model, diag["rank"])
            acc1, p1 = acceptance_test(self.model, val_loader, device=self.device)
            delta_acc, delta_p = acc1 - acc0, p1 - p0
            accept = (delta_acc >= accept_eps) and ((delta_acc / max(delta_p, 1)) >= accept_tau)
            self._log(f"POST-EXPAN: acc {acc0:.4f} -> {acc1:.4f} (Δ{delta_acc:.4f}); params {p0} -> {p1} (Δ{delta_p}); (no-rollback mode)")

        return {
            "pre_acc": acc0, "post_acc": acc1,
            "pre_params": p0, "post_params": p1,
            "delta_acc": delta_acc, "delta_params": delta_p,
            "accepted": accept,
            "pruned_channels": pruned,
            "expanded_layers": chosen_layers,
            "rank_top": diag["rank"][:3],
            "sat": sat_rows,
        }
