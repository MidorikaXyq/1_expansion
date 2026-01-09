# siestapp/sleep/expansion_trigger.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


RankItem = Tuple[int, float]  # (layer_idx, score)


@dataclass
class ExpansionTriggerConfig:
    """Dual-metric / four-quadrant trigger.

    **Two indicators** (per layer):
      - `pressure`  (P): higher => more likely saturated / bottleneck.
      - `free`      (F): higher => more unused capacity / freedom left.

    **Trigger quadrant**:
      - High P + Low F  => candidate for expansion.

    To avoid “never trigger” when metrics have small absolute scale or low
    fluctuation (common when you only have a handful of sleeps), thresholds are
    *adaptive* and based on **current cross-layer distribution** (median + MAD)
    plus a **rank-based fallback** (top-P & bottom-F) when the distribution is
    too tight.

    Notes:
      - We deliberately DO NOT gate on replay-buffer length or min buffer size.
      - `min_seen` and `min_buffer_len` are kept only for backward-compat with
        existing configs; they are ignored.
    """

    # --- legacy / backward-compat (IGNORED) ---
    min_seen: int = 0
    min_buffer_len: int = 0

    # --- persistence / stability ---
    patience: int = 1  # consecutive sleeps needed before firing
    cooldown: int = 1  # sleeps to wait after a trigger
    max_layers: int = 2  # at most expand top-K layers per trigger

    # --- bottleneck rank (optional) ---
    require_rank: bool = True
    rank_top_m: int = 4  # must be within top-m bottleneck scores to be eligible
    allow_rank_only: bool = False  # if True, can trigger even without quadrant match

    # --- adaptive thresholds (cross-layer robust stats) ---
    # If MAD is not tiny, we form dynamic thresholds around median.
    # We intentionally make P-threshold *easier* (lower) and F-threshold *easier*
    # (higher) so that small-scale metrics can still qualify.
    p_abs_thr: float = 0.35
    f_abs_thr: float = 0.25
    p_mad_k: float = 1.0
    f_mad_k: float = 1.0

    # When distribution is too tight, we fallback to ranks.
    rank_fallback_top_p: float = 0.25  # top 25% by P
    rank_fallback_bottom_f: float = 0.25  # bottom 25% by F
    spread_eps: float = 1e-4


class ExpansionTrigger:
    """Stateful expansion trigger evaluated once per sleep."""

    def __init__(self, cfg: ExpansionTriggerConfig):
        self.cfg = cfg
        self._sleep_idx: int = 0
        self._cooldown_left: int = 0
        self._streak: Dict[int, int] = {}

    # -------------------------- public API --------------------------
    def decide(
        self,
        tracker: Any,
        bottleneck_rank: Optional[Sequence[RankItem]] = None,
        *,
        logger: Optional[Any] = None,
        # kept for call-site compatibility; intentionally unused
        buffer: Optional[Any] = None,
    ) -> Tuple[bool, List[int], Dict[str, Any]]:
        """Return (ok, allowed_layers, info).

        `tracker` is expected to provide per-layer EMA stats:
          - tracker.pressure_ema: Dict[int, float]
          - tracker.free_ema: Dict[int, float]
        (If your tracker uses different attribute names, adjust `_read_metrics`.)
        """

        self._sleep_idx += 1

        # cooldown
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            ok = False
            info = {
                "sleep_idx": self._sleep_idx,
                "cooldown_left": self._cooldown_left,
                "reason": "cooldown",
                "allowed": [],
            }
            self._log(logger, ok, info)
            return ok, [], info

        P, F = self._read_metrics(tracker)
        layer_ids = sorted(set(P.keys()) & set(F.keys()))

        if not layer_ids:
            ok = False
            info = {
                "sleep_idx": self._sleep_idx,
                "reason": "no_metrics",
                "allowed": [],
            }
            self._log(logger, ok, info)
            return ok, [], info

        p_list = [float(P[i]) for i in layer_ids]
        f_list = [float(F[i]) for i in layer_ids]
        p_med, p_mad, p_min, p_max = _robust_stats(p_list)
        f_med, f_mad, f_min, f_max = _robust_stats(f_list)

        # dynamic thresholds
        use_rank_fallback = (p_max - p_min) < self.cfg.spread_eps and (f_max - f_min) < self.cfg.spread_eps
        if not use_rank_fallback and (p_mad > self.cfg.spread_eps):
            p_thr_dyn = min(self.cfg.p_abs_thr, p_med + self.cfg.p_mad_k * p_mad)
        else:
            p_thr_dyn = self.cfg.p_abs_thr
        if not use_rank_fallback and (f_mad > self.cfg.spread_eps):
            f_thr_dyn = max(self.cfg.f_abs_thr, f_med - self.cfg.f_mad_k * f_mad)
        else:
            f_thr_dyn = self.cfg.f_abs_thr

        # rank-based fallback thresholds (percentiles)
        p_top_set, f_bottom_set = set(), set()
        if not use_rank_fallback:
            p_top_set = _top_percent_set(P, layer_ids, self.cfg.rank_fallback_top_p)
            f_bottom_set = _bottom_percent_set(F, layer_ids, self.cfg.rank_fallback_bottom_f)

        # bottleneck rank constraint
        rank_allowed = set(layer_ids)
        if self.cfg.require_rank:
            rank_allowed = set(_top_m_layers(bottleneck_rank or [], self.cfg.rank_top_m))

        # evaluate quadrant and update streak
        sat_now: Dict[int, bool] = {}
        quadrant: Dict[int, str] = {}
        for i in layer_ids:
            p_i = float(P[i])
            f_i = float(F[i])

            high_p = p_i >= p_thr_dyn
            low_f = f_i <= f_thr_dyn
            q = ("H" if high_p else "L") + ("L" if low_f else "H")  # HL is saturated target
            quadrant[i] = q

            # saturated condition: strict quadrant OR rank-fallback match
            sat = (high_p and low_f)
            if not sat and (i in p_top_set and i in f_bottom_set):
                sat = True
            sat_now[i] = sat

            if sat and (i in rank_allowed or (not self.cfg.require_rank and True)):
                self._streak[i] = self._streak.get(i, 0) + 1
            else:
                self._streak[i] = 0

        # collect eligible layers by streak
        eligible: List[int] = [
            i for i in layer_ids
            if self._streak.get(i, 0) >= max(1, self.cfg.patience)
            and (i in rank_allowed or not self.cfg.require_rank)
        ]

        # optional: rank-only mode
        if not eligible and self.cfg.allow_rank_only and bottleneck_rank:
            eligible = _top_m_layers(bottleneck_rank, self.cfg.max_layers)

        # order by bottleneck score if present, otherwise by pressure descending
        eligible_sorted: List[int] = self._sort_layers(eligible, bottleneck_rank, P)
        allowed = eligible_sorted[: max(0, int(self.cfg.max_layers))]

        ok = len(allowed) > 0
        if ok:
            self._cooldown_left = max(0, int(self.cfg.cooldown))
            # reset streak for fired layers (prevents repeated firing on same layer every sleep)
            for i in allowed:
                self._streak[i] = 0

        info: Dict[str, Any] = {
            "sleep_idx": self._sleep_idx,
            "allowed": allowed,
            "ok": ok,
            "p_thr_dyn": float(p_thr_dyn),
            "f_thr_dyn": float(f_thr_dyn),
            "p_median": float(p_med),
            "p_mad": float(p_mad),
            "f_median": float(f_med),
            "f_mad": float(f_mad),
            "use_rank_fallback": bool(use_rank_fallback),
            "rank_allowed": sorted(rank_allowed) if self.cfg.require_rank else None,
            "quadrant": {i: quadrant[i] for i in layer_ids},
            "streak": {i: int(self._streak.get(i, 0)) for i in layer_ids},
        }

        if not ok:
            info["reason"] = "no_layer_meets_patience"

        self._log(logger, ok, info)
        return ok, allowed, info

    # -------------------------- internal --------------------------
    def _read_metrics(self, tracker):
        """
        Read stable per-layer metrics from tracker.

        Supported attribute names (for backward/forward compatibility):
          - P (pressure): pressure_ema / pressure / p_ema / p
          - F (free capacity): free_ema / free / f_ema / f
        """
        if tracker is None:
            return {}, {}

        def _get_first_dict(*names: str):
            # prefer non-empty dict if available
            for n in names:
                v = getattr(tracker, n, None)
                if isinstance(v, dict) and len(v) > 0:
                    out = {}
                    for k, x in v.items():
                        try:
                            out[int(k)] = float(x)
                        except Exception:
                            continue
                    return out
            # otherwise allow empty dict (exists but empty)
            for n in names:
                v = getattr(tracker, n, None)
                if isinstance(v, dict):
                    out = {}
                    for k, x in v.items():
                        try:
                            out[int(k)] = float(x)
                        except Exception:
                            continue
                    return out
            return {}

        P = _get_first_dict("pressure_ema", "pressure", "p_ema", "p")
        F = _get_first_dict("free_ema", "free", "f_ema", "f")
        return P, F

    def _sort_layers(
        self,
        layers: Sequence[int],
        bottleneck_rank: Optional[Sequence[RankItem]],
        P: Dict[int, float],
    ) -> List[int]:
        if not layers:
            return []
        if bottleneck_rank:
            score = {int(i): float(s) for i, s in bottleneck_rank}
            return sorted(layers, key=lambda i: score.get(int(i), float("-inf")), reverse=True)
        return sorted(layers, key=lambda i: float(P.get(int(i), float("-inf"))), reverse=True)

    def _log(self, logger: Optional[Any], ok: bool, info: Dict[str, Any]) -> None:
        if logger is None:
            return
        try:
            logger.info(f"[EXP_TRIGGER] ok={ok}, allowed={info.get('allowed', [])}, reason={info.get('reason', '')}")
        except Exception:
            pass


def _top_m_layers(rank: Sequence[RankItem], m: int) -> List[int]:
    if not rank or m <= 0:
        return []
    return [int(i) for i, _ in list(rank)[:m]]


def _robust_stats(xs: List[float]) -> Tuple[float, float, float, float]:
    """Return (median, MAD, min, max)."""
    xs_sorted = sorted(xs)
    n = len(xs_sorted)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    med = xs_sorted[n // 2] if n % 2 == 1 else 0.5 * (xs_sorted[n // 2 - 1] + xs_sorted[n // 2])
    abs_dev = sorted([abs(x - med) for x in xs_sorted])
    mad = abs_dev[n // 2] if n % 2 == 1 else 0.5 * (abs_dev[n // 2 - 1] + abs_dev[n // 2])
    return float(med), float(mad), float(xs_sorted[0]), float(xs_sorted[-1])


def _top_percent_set(P: Dict[int, float], layer_ids: Sequence[int], frac: float) -> set:
    if not layer_ids:
        return set()
    frac = float(frac)
    if frac <= 0:
        return set()
    k = max(1, int(round(frac * len(layer_ids))))
    order = sorted(layer_ids, key=lambda i: float(P.get(int(i), float("-inf"))), reverse=True)
    return set(order[:k])


def _bottom_percent_set(F: Dict[int, float], layer_ids: Sequence[int], frac: float) -> set:
    if not layer_ids:
        return set()
    frac = float(frac)
    if frac <= 0:
        return set()
    k = max(1, int(round(frac * len(layer_ids))))
    order = sorted(layer_ids, key=lambda i: float(F.get(int(i), float("inf"))))
    return set(order[:k])
