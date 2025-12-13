# siestapp/sleep/saturation.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, List, Tuple

import torch
import torch.nn as nn


@dataclass
class QuadStats:
    """Four-quadrant proportions using layer-wise HI/LO cut on *normalized* I/G."""

    hiI_hiG: float
    hiI_loG: float
    loI_hiG: float
    loI_loG: float
    # among high-G channels, how many are also high-I
    pressure: float


@dataclass
class LayerStableMetrics:
    """Stable continuous metrics for expansion triggering (A/B/C in the plan)."""

    P: float
    S: float
    P_ema: float
    S_ema: float


class SaturationTracker:
    """Track per-channel (per out-channel) stats and derive multipliers.

    Stored raw EMA stats:
      - g_new[layer][C_out]: grad-energy (online stream)
      - i_old[layer][C_out]: importance proxy (sleep/replay)

    Step-1 goal:
      - compute stable continuous layer metrics (P,S) + EMA
      - compute per-neuron multipliers (m_protect, m_boost) and print them
      - DO NOT apply scaling yet (that will be step-2)
    """

    def __init__(self, ema: float = 0.99, eps: float = 1e-8):
        assert 0.0 < ema < 1.0
        self.ema = float(ema)
        self.eps = float(eps)

        # layer_idx -> tensor [C_out]
        self.g_new: Dict[int, torch.Tensor] = {}
        self.i_old: Dict[int, torch.Tensor] = {}

        # stable continuous metrics (episode-level EMA updated in sleep)
        self.p_ema: Dict[int, float] = {}
        self.s_ema: Dict[int, float] = {}
        self._ps_updates: int = 0

        # per-neuron multipliers computed at sleep end
        self.m_protect: Dict[int, torch.Tensor] = {}  # <= 1
        self.m_boost: Dict[int, torch.Tensor] = {}    # >= 1

        # one-cycle style schedule for boost decay during online
        self.last_reset_seen: int = 0
        self.horizon_steps: int = 1

        # counters (debug)
        self._g_updates = 0
        self._i_updates = 0

    # ------------------------- raw stat collection -------------------------

    def _ensure_shape(self, store: Dict[int, torch.Tensor], layer_idx: int, c_out: int, device: torch.device):
        if layer_idx not in store:
            store[layer_idx] = torch.zeros(c_out, device=device)
            return

        t = store[layer_idx]
        if t.numel() == c_out and t.device == device:
            return

        # resize (e.g., after widen); keep old prefix
        new_t = torch.zeros(c_out, device=device)
        m = min(t.numel(), c_out)
        new_t[:m] = t.detach().to(device)[:m]
        store[layer_idx] = new_t

    @torch.no_grad()
    def _ema_update(self, store: Dict[int, torch.Tensor], layer_idx: int, value: torch.Tensor):
        self._ensure_shape(store, layer_idx, value.numel(), value.device)
        store[layer_idx].mul_(self.ema).add_(value * (1.0 - self.ema))

    @staticmethod
    def _per_out_channel_grad_norm(conv: nn.Conv2d) -> Optional[torch.Tensor]:
        if conv.weight.grad is None:
            return None
        g = conv.weight.grad.detach()
        return g.view(g.shape[0], -1).norm(p=2, dim=1)

    @torch.no_grad()
    def update_from_model_grads(self, model: nn.Module, kind: str):
        """kind: 'g_new' or 'i_old'"""
        assert kind in ("g_new", "i_old")
        blocks = getattr(model, "blocks", None)
        if blocks is None:
            return

        for i, b in enumerate(blocks):
            conv = getattr(b, "conv", None)
            if conv is None:
                continue
            vec = self._per_out_channel_grad_norm(conv)
            if vec is None:
                continue

            if kind == "g_new":
                self._ema_update(self.g_new, i, vec)
            else:
                self._ema_update(self.i_old, i, vec)

        if kind == "g_new":
            self._g_updates += 1
        else:
            self._i_updates += 1

    # ------------------------- normalization + stable metrics -------------------------

    @staticmethod
    @torch.no_grad()
    def _rank_normalize(x: torch.Tensor) -> torch.Tensor:
        """Map a vector to [0,1] by rank. Robust + stable for triggering."""
        n = int(x.numel())
        if n <= 1:
            return torch.zeros_like(x)

        order = torch.argsort(x)
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks[order] = torch.arange(n, device=x.device, dtype=torch.float32)
        return ranks / float(n - 1)

    @torch.no_grad()
    def _aligned_layer(self, layer_idx: int, use_log: bool = True) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        I = self.i_old.get(layer_idx, None)
        G = self.g_new.get(layer_idx, None)
        if I is None or G is None:
            return None
        m = min(I.numel(), G.numel())
        if m <= 0:
            return None
        I = I[:m]
        G = G[:m]

        if use_log:
            I = torch.log(I + self.eps)
            G = torch.log(G + self.eps)
        return I, G

    @torch.no_grad()
    def layer_continuous(self, layer_idx: int, qI: float = 0.7, qG: float = 0.7, use_log: bool = True):
        """Return normalized (I_hat, G_hat) in [0,1] + HI/LO masks + continuous P,S."""
        aligned = self._aligned_layer(layer_idx, use_log=use_log)
        if aligned is None:
            return None
        I, G = aligned
        I_hat = self._rank_normalize(I)
        G_hat = self._rank_normalize(G)

        hiI = I_hat >= float(qI)
        hiG = G_hat >= float(qG)

        P = float((I_hat * G_hat).mean().item())
        S = float(((1.0 - I_hat) * (1.0 - G_hat)).mean().item())
        return I_hat, G_hat, hiI, hiG, P, S

    @torch.no_grad()
    def update_stable_metrics(self, model: nn.Module, qI: float = 0.7, qG: float = 0.7, ema_beta: float = 0.25) -> Dict[int, LayerStableMetrics]:
        """Update per-layer episode EMA for (P,S). Call once per sleep."""
        blocks = getattr(model, "blocks", None)
        if blocks is None:
            return {}

        out: Dict[int, LayerStableMetrics] = {}
        for i in range(len(blocks)):
            res = self.layer_continuous(i, qI=qI, qG=qG)
            if res is None:
                continue
            _, _, _, _, P, S = res

            if i not in self.p_ema:
                self.p_ema[i] = P
                self.s_ema[i] = S
            else:
                b = float(ema_beta)
                self.p_ema[i] = (1.0 - b) * self.p_ema[i] + b * P
                self.s_ema[i] = (1.0 - b) * self.s_ema[i] + b * S

            out[i] = LayerStableMetrics(P=P, S=S, P_ema=self.p_ema[i], S_ema=self.s_ema[i])

        self._ps_updates += 1
        return out

    # ------------------------- multiplier computation (step-1 only) -------------------------

    @torch.no_grad()
    def recompute_multipliers(
        self,
        model: nn.Module,
        qI: float = 0.7,
        qG: float = 0.7,
        *,
        seen: Optional[int] = None,
        horizon_steps: Optional[int] = None,
        protect_min_hi_lg: float = 0.10,
        protect_min_hi_hg: float = 0.50,
        boost_loi_hg: float = 1.15,
        boost_idle_max: float = 3.0,
        clip: Tuple[float, float] = (0.05, 3.0),
    ) -> None:
        """Compute and store per-layer vectors:

        - m_protect <= 1 (long-term, does NOT decay)
        - m_boost >= 1 (short-term, decays to 1 during online)

        IMPORTANT: This does not apply scaling. It only prepares & stores multipliers.
        """
        blocks = getattr(model, "blocks", None)
        if blocks is None:
            return

        for i in range(len(blocks)):
            res = self.layer_continuous(i, qI=qI, qG=qG)
            if res is None:
                continue
            I_hat, G_hat, hiI, hiG, _, _ = res

            C = int(I_hat.numel())
            device = I_hat.device
            m_prot = torch.ones(C, device=device)
            m_boost = torch.ones(C, device=device)

            # Quadrants
            mask_hiI_hiG = hiI & hiG
            mask_hiI_loG = hiI & (~hiG)
            mask_loI_hiG = (~hiI) & hiG
            mask_loI_loG = (~hiI) & (~hiG)

            # Protect (long-term): depends on I_hat (higher I -> smaller)
            # Use a simple linear form in [min, 1]: min + (1-min)*(1-I_hat)
            if mask_hiI_loG.any():
                minv = float(protect_min_hi_lg)
                prot = minv + (1.0 - minv) * (1.0 - I_hat)
                m_prot[mask_hiI_loG] = prot[mask_hiI_loG]

            if mask_hiI_hiG.any():
                minv = float(protect_min_hi_hg)
                prot = minv + (1.0 - minv) * (1.0 - I_hat)
                m_prot[mask_hiI_hiG] = prot[mask_hiI_hiG]

            # Boost (short-term): encourage lowI channels; strongest for (lowI, lowG)
            if mask_loI_hiG.any():
                m_boost[mask_loI_hiG] = float(boost_loi_hg)

            if mask_loI_loG.any():
                slack = (1.0 - I_hat) * (1.0 - G_hat)  # in [0,1]
                m_boost[mask_loI_loG] = 1.0 + (float(boost_idle_max) - 1.0) * slack[mask_loI_loG]

            lo, hi = float(clip[0]), float(clip[1])
            m_prot = m_prot.clamp(lo, 1.0)
            m_boost = m_boost.clamp(1.0, hi)

            self.m_protect[i] = m_prot.detach()
            self.m_boost[i] = m_boost.detach()

        if seen is not None:
            self.last_reset_seen = int(seen)
        if horizon_steps is not None:
            self.horizon_steps = max(int(horizon_steps), 1)

    # ------------------------- helper: one-cycle decay + debug printing -------------------------

    def decay_factor(self, seen: int, mode: str = "cosine") -> float:
        """d(t) in [0,1], with d=1 right after reset, decaying to 0 at horizon."""
        h = max(int(self.horizon_steps), 1)
        t = int(seen) - int(self.last_reset_seen)
        if t <= 0:
            return 1.0
        if t >= h:
            return 0.0

        x = float(t) / float(h)
        if mode == "linear":
            return max(0.0, 1.0 - x)

        # cosine
        return 0.5 * (1.0 + float(torch.cos(torch.tensor(torch.pi * x)).item()))

    @torch.no_grad()
    def current_multiplier(self, layer_idx: int, seen: int, mode: str = "cosine") -> Optional[torch.Tensor]:
        mp = self.m_protect.get(layer_idx, None)
        mb = self.m_boost.get(layer_idx, None)
        if mp is None or mb is None:
            return None
        d = self.decay_factor(seen, mode=mode)
        return mp * (1.0 + (mb - 1.0) * d)

    @torch.no_grad()
    def quad_stats_normalized(self, layer_idx: int, qI: float = 0.7, qG: float = 0.7) -> Optional[QuadStats]:
        res = self.layer_continuous(layer_idx, qI=qI, qG=qG)
        if res is None:
            return None
        _, _, hiI, hiG, _, _ = res

        hiI_hiG = float((hiI & hiG).float().mean().item())
        hiI_loG = float((hiI & (~hiG)).float().mean().item())
        loI_hiG = float(((~hiI) & hiG).float().mean().item())
        loI_loG = float(((~hiI) & (~hiG)).float().mean().item())

        denom = float(hiG.float().sum().item())
        num = float((hiG & hiI).float().sum().item())
        pressure = num / (denom + self.eps)

        return QuadStats(
            hiI_hiG=hiI_hiG,
            hiI_loG=hiI_loG,
            loI_hiG=loI_hiG,
            loI_loG=loI_loG,
            pressure=pressure,
        )

    @staticmethod
    def _summ_stats(x: torch.Tensor) -> Tuple[float, float, float, float]:
        return (
            float(x.min().item()),
            float(x.median().item()),
            float(x.mean().item()),
            float(x.max().item()),
        )

    @staticmethod
    def _format_vec(x: torch.Tensor, precision: int = 3) -> str:
        vals = [f"{v:.{precision}f}" for v in x.detach().cpu().tolist()]
        return "[" + ", ".join(vals) + "]"

    @torch.no_grad()
    def debug_layer_report(
        self,
        layer_idx: int,
        *,
        seen: int,
        horizon_steps: Optional[int] = None,
        qI: float = 0.7,
        qG: float = 0.7,
        topk: int = 4,
        print_full: bool = True,
    ) -> str:
        """Human-readable report for one layer.

        Includes:
          - quad stats (normalized)
          - stable (P,S) and EMA
          - multiplier summaries + top/bottom-k
          - full vectors if print_full
        """
        if horizon_steps is not None:
            self.horizon_steps = max(int(horizon_steps), 1)

        quad = self.quad_stats_normalized(layer_idx, qI=qI, qG=qG)
        mp = self.m_protect.get(layer_idx, None)
        mb = self.m_boost.get(layer_idx, None)
        m0 = self.current_multiplier(layer_idx, seen, mode="cosine")
        mend = self.current_multiplier(layer_idx, seen + self.horizon_steps, mode="cosine")

        parts: List[str] = []
        parts.append(f"[MULT] L{layer_idx}: seen={seen}, horizon={self.horizon_steps}, d0={self.decay_factor(seen):.2f}")

        if quad is not None:
            parts.append(
                f"  quad: HI&HG={quad.hiI_hiG:.2f}, HI&LG={quad.hiI_loG:.2f}, "
                f"LI&HG={quad.loI_hiG:.2f}, LI&LG={quad.loI_loG:.2f}, pressure={quad.pressure:.2f}"
            )

        p = self.p_ema.get(layer_idx, None)
        s = self.s_ema.get(layer_idx, None)
        res = self.layer_continuous(layer_idx, qI=qI, qG=qG)
        if res is not None:
            _, _, _, _, P, S = res
            if p is not None and s is not None:
                parts.append(f"  stable: P={P:.3f} (ema={p:.3f}), S={S:.3f} (ema={s:.3f})")
            else:
                parts.append(f"  stable: P={P:.3f}, S={S:.3f}")

        if mp is None or mb is None or m0 is None or mend is None:
            parts.append("  multipliers: <not available>")
            return "\n".join(parts)

        mp_min, mp_med, mp_mean, mp_max = self._summ_stats(mp)
        mb_min, mb_med, mb_mean, mb_max = self._summ_stats(mb)
        m0_min, m0_med, m0_mean, m0_max = self._summ_stats(m0)
        me_min, me_med, me_mean, me_max = self._summ_stats(mend)

        parts.append(f"  m_protect: min/med/mean/max = {mp_min:.2f}/{mp_med:.2f}/{mp_mean:.2f}/{mp_max:.2f}")
        parts.append(f"  m_boost:   min/med/mean/max = {mb_min:.2f}/{mb_med:.2f}/{mb_mean:.2f}/{mb_max:.2f}")
        parts.append(f"  m(t=0):    min/med/mean/max = {m0_min:.2f}/{m0_med:.2f}/{m0_mean:.2f}/{m0_max:.2f}")
        parts.append(f"  m(t=end):  min/med/mean/max = {me_min:.2f}/{me_med:.2f}/{me_mean:.2f}/{me_max:.2f}  (should equal protect)")

        # top/bottom channels by m(t=0)
        k = min(int(topk), int(m0.numel()))
        topv, topi = torch.topk(m0, k=k)
        botv, boti = torch.topk(-m0, k=k)
        botv = (-botv)

        parts.append("  top channels by m(t=0): " + ", ".join([f"c{int(i)}={float(v):.2f}" for i, v in zip(topi, topv)]))
        parts.append("  bot channels by m(t=0): " + ", ".join([f"c{int(i)}={float(v):.2f}" for i, v in zip(boti, botv)]))

        if print_full:
            parts.append("  m_protect vec: " + self._format_vec(mp))
            parts.append("  m_boost   vec: " + self._format_vec(mb))
            parts.append("  m(t=0)    vec: " + self._format_vec(m0))
            parts.append("  m(t=end)  vec: " + self._format_vec(mend))

        return "\n".join(parts)

    @torch.no_grad()
    def summarize_quads(self, model: nn.Module, qI: float = 0.7, qG: float = 0.7) -> List[Tuple[int, QuadStats]]:
        blocks = getattr(model, "blocks", None)
        if blocks is None:
            return []
        out: List[Tuple[int, QuadStats]] = []
        for i in range(len(blocks)):
            s = self.quad_stats_normalized(i, qI=qI, qG=qG)
            if s is not None:
                out.append((i, s))
        return out
