# siestapp/sleep/saturation.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Any, List
import torch
import torch.nn as nn


@dataclass
class QuadStats:
    # fractions in [0,1]
    hiI_hiG: float
    hiI_loG: float
    loI_hiG: float
    loI_loG: float
    # "pressure": among high-G channels, how many are also high-I
    pressure: float
    # thresholds used
    thI: float
    thG: float


class SaturationTracker:
    """
    Track two per-channel metrics (EMA) for each Conv block:
      - G_new: gradient-energy observed during ONLINE (new stream)
      - I_old: importance observed during SLEEP (replay consolidation)

    We track per-output-channel stats for each conv in model.blocks[i].conv.
    This is step-1 instrumentation only (no decisions here).
    """

    def __init__(self, ema: float = 0.99, eps: float = 1e-8):
        assert 0.0 < ema < 1.0
        self.ema = float(ema)
        self.eps = float(eps)

        # layer_idx -> tensor [C_out]
        self.g_new: Dict[int, torch.Tensor] = {}
        self.i_old: Dict[int, torch.Tensor] = {}

        # optional: step counters
        self._g_updates = 0
        self._i_updates = 0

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
        # value: [C_out], device already correct
        self._ensure_shape(store, layer_idx, value.numel(), value.device)
        store[layer_idx].mul_(self.ema).add_(value * (1.0 - self.ema))

    @staticmethod
    def _per_out_channel_grad_norm(conv: nn.Conv2d) -> Optional[torch.Tensor]:
        if conv.weight.grad is None:
            return None
        g = conv.weight.grad.detach()
        # [C_out, C_in, k, k] -> [C_out]
        return g.view(g.shape[0], -1).norm(p=2, dim=1)

    @torch.no_grad()
    def update_from_model_grads(self, model: nn.Module, kind: str):
        """
        kind: "g_new" or "i_old"
        """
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

    @torch.no_grad()
    def quad_stats(self, layer_idx: int, qI: float = 0.7, qG: float = 0.7) -> Optional[QuadStats]:
        """
        Four quadrants by quantile thresholds (layer-wise):
          hiI_hiG, hiI_loG, loI_hiG, loI_loG
        plus pressure = P(hiI | hiG)
        """
        I = self.i_old.get(layer_idx, None)
        G = self.g_new.get(layer_idx, None)
        if I is None or G is None:
            return None
        if I.numel() == 0 or G.numel() == 0:
            return None

        # keep aligned length if something drifted
        m = min(I.numel(), G.numel())
        I = I[:m]
        G = G[:m]

        thI = float(torch.quantile(I, qI).item())
        thG = float(torch.quantile(G, qG).item())

        hiI = I >= thI
        hiG = G >= thG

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
            thI=thI,
            thG=thG,
        )

    def summarize(self, model: nn.Module, qI: float = 0.7, qG: float = 0.7) -> List[tuple[int, QuadStats]]:
        blocks = getattr(model, "blocks", None)
        if blocks is None:
            return []
        out = []
        for i in range(len(blocks)):
            s = self.quad_stats(i, qI=qI, qG=qG)
            if s is not None:
                out.append((i, s))
        return out
