"""Causal high-frequency streaming microstructure operators and Tier-2 L2 fail-closed guards.

Implements REQ-GH-12 (#14) for `helix` with four non-negotiable anti-lookahead iron laws:
1. Session Delta Accounting: monotonic intraday cumulative volume/amount differences; any
   intraday regression (< -1e-9) raises ``MicrostructureAccountingError``.
2. Channel + BizIndex Monotonicity: strict monotonic ordering on ``(channel_no, biz_index)``;
   any out-of-order or duplicate raises ``MicrostructureOrderError``.
3. Strict Causal AS-OF Snapshot Alignment: aligns snapshots only with
   ``snapshot_ts_ns <= decision_ts_ns - lag_ns`` (``lag_ns >= 0``); missing priors become ``NaN``.
4. Trailing Same-Slot Z-Score: day ``d``, minute slot ``s`` is normalized strictly against past
   days ``[max(0, d - W), d)`` at the exact same slot ``s`` (never full-day or future slots).

Tier-2 native L2 operators (``sweep_impact``, ``pose``, ``fcsa``, ``front_cancel_ratio``) run
strictly fail-closed: if native L2 fields are absent, all vectors return ``NaN`` together with
``status == UNAVAILABLE_L2_TICK_REQUIRED``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np

__all__ = [
    "UNAVAILABLE_L2_TICK_REQUIRED",
    "MicrostructureOrderError",
    "MicrostructureAccountingError",
    "RADIBResult",
    "L2TickEvent",
    "L2FactorsResult",
    "L2StreamingMicrostructureState",
    "session_delta_accounting",
    "validate_channel_biz_index_order",
    "causal_asof_align_snapshots",
    "trailing_same_slot_zscore",
    "compute_ra_dib",
    "compute_r_path",
    "compute_zrga",
    "compute_e_depth",
    "compute_crash_hazard",
    "compute_l2_tick_factors",
]

UNAVAILABLE_L2_TICK_REQUIRED: Final = "UNAVAILABLE_L2_TICK_REQUIRED"


class MicrostructureOrderError(ValueError):
    """Raised when exchange (channel_no, biz_index) or timestamp monotonicity is violated."""


class MicrostructureAccountingError(ValueError):
    """Raised when intraday cumulative volume/amount regresses within the same session."""


@dataclass(frozen=True)
class RADIBResult:
    """Result container for online Risk-Adjusted Dollar Imbalance Bars (RA-DIB)."""

    bar_end_indices: np.ndarray
    bar_imbalances: np.ndarray
    bar_thresholds: np.ndarray
    sample_bar_ids: np.ndarray


@dataclass(frozen=True)
class L2TickEvent:
    """Single native L2 tick/order/cancel event."""

    channel_no: int
    biz_index: int
    event_type: Literal["order", "trade", "cancel"]
    side: Literal["B", "S"]
    price: float
    volume: float
    order_id: int
    levels_penetrated: int = 0
    lifetime_ns: int | None = None
    queue_rank: int | None = None
    queue_total: int | None = None
    is_best_bid_level: bool = False


@dataclass(frozen=True)
class L2FactorsResult:
    """Tier-2 native L2 factor vectors with fail-closed availability status."""

    status: Literal["OK", "UNAVAILABLE_L2_TICK_REQUIRED"]
    sweep_impact: np.ndarray
    pose: np.ndarray
    fcsa: np.ndarray
    front_cancel_ratio: np.ndarray


def session_delta_accounting(
    cumulative: Sequence[float] | np.ndarray,
    *,
    session_ids: Sequence[Any] | np.ndarray | None = None,
    tol: float = 1e-9,
) -> np.ndarray:
    """Differentiate intraday cumulative counters and reject negative regressions.

    First observation of each session keeps its initial value; subsequent ticks in the same
    session compute ``cum[i] - cum[i - 1]``. Any negative step ``< -tol`` or negative initial
    value ``< -tol`` raises ``MicrostructureAccountingError``.
    """
    arr = np.asarray(cumulative, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("cumulative must be 1D")
    n = arr.shape[0]
    if session_ids is not None and len(session_ids) != n:
        raise ValueError("session_ids length must match cumulative")
    if n == 0:
        return np.empty(0, dtype=np.float64)

    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        val = float(arr[i])
        if not math.isfinite(val):
            raise MicrostructureAccountingError(f"Non-finite cumulative value at index {i}: {val}")
        new_session = i == 0 or (session_ids is not None and session_ids[i] != session_ids[i - 1])
        if new_session:
            if val < -tol:
                raise MicrostructureAccountingError(
                    f"Negative session start cumulative value at index {i}: {val}"
                )
            out[i] = max(0.0, val)
        else:
            diff = val - float(arr[i - 1])
            if diff < -tol:
                raise MicrostructureAccountingError(
                    f"Intraday cumulative regression at index {i}: prev={arr[i - 1]}, curr={val}"
                )
            out[i] = max(0.0, diff)
    return out


def validate_channel_biz_index_order(
    channel_no: Sequence[int] | np.ndarray,
    biz_index: Sequence[int] | np.ndarray,
    *,
    session_ids: Sequence[Any] | np.ndarray | None = None,
    allow_channel_interleave: bool = False,
) -> None:
    """Verify strict monotonicity on ``(channel_no, biz_index)`` within each session."""
    ch_arr = np.asarray(channel_no, dtype=np.int64)
    biz_arr = np.asarray(biz_index, dtype=np.int64)
    if ch_arr.ndim != 1 or biz_arr.ndim != 1:
        raise ValueError("channel_no and biz_index must be 1D")
    n = ch_arr.shape[0]
    if biz_arr.shape[0] != n:
        raise ValueError("channel_no and biz_index must have equal length")
    if session_ids is not None and len(session_ids) != n:
        raise ValueError("session_ids length must match channel_no")
    if n == 0:
        return

    if allow_channel_interleave:
        last_by_ch: dict[int, int] = {}
        for i in range(n):
            if i > 0 and session_ids is not None and session_ids[i] != session_ids[i - 1]:
                last_by_ch.clear()
            ch = int(ch_arr[i])
            bz = int(biz_arr[i])
            prev_bz = last_by_ch.get(ch)
            if prev_bz is not None and bz <= prev_bz:
                raise MicrostructureOrderError(
                    f"Out-of-order/duplicate biz_index on channel {ch} at index {i}: "
                    f"{bz} <= {prev_bz}"
                )
            last_by_ch[ch] = bz
        return

    prev_key: tuple[int, int] | None = None
    for i in range(n):
        if i > 0 and session_ids is not None and session_ids[i] != session_ids[i - 1]:
            prev_key = None
        curr_key = (int(ch_arr[i]), int(biz_arr[i]))
        if prev_key is not None and curr_key <= prev_key:
            raise MicrostructureOrderError(
                f"Strict (channel_no, biz_index) monotonicity violated at index {i}: "
                f"{curr_key} <= {prev_key}"
            )
        prev_key = curr_key


def causal_asof_align_snapshots(
    decision_ts_ns: Sequence[int] | np.ndarray,
    snapshot_ts_ns: Sequence[int] | np.ndarray,
    snapshot_values: Sequence[float] | np.ndarray,
    *,
    lag_ns: int = 0,
) -> np.ndarray:
    """Strictly causal AS-OF alignment: ``snapshot_ts_ns <= decision_ts_ns - lag_ns``.

    Missing prior snapshots yield ``np.nan``. Raises ``MicrostructureOrderError`` if
    ``snapshot_ts_ns`` is not sorted non-decreasingly.
    """
    if lag_ns < 0:
        raise ValueError("lag_ns must be non-negative")
    dec_ts = np.asarray(decision_ts_ns, dtype=np.int64)
    snap_ts = np.asarray(snapshot_ts_ns, dtype=np.int64)
    snap_vals = np.asarray(snapshot_values, dtype=np.float64)
    if dec_ts.ndim != 1 or snap_ts.ndim != 1:
        raise ValueError("decision_ts_ns and snapshot_ts_ns must be 1D")
    if snap_vals.shape[0] != snap_ts.shape[0]:
        raise ValueError("snapshot_values first dimension must match snapshot_ts_ns")
    if snap_vals.ndim not in (1, 2):
        raise ValueError("snapshot_values must be 1D or 2D")
    if snap_ts.shape[0] > 1 and np.any(np.diff(snap_ts) < 0):
        raise MicrostructureOrderError("snapshot_ts_ns must be non-decreasing")

    out_shape = (dec_ts.shape[0],) if snap_vals.ndim == 1 else (dec_ts.shape[0], snap_vals.shape[1])
    out = np.full(out_shape, np.nan, dtype=np.float64)
    if dec_ts.shape[0] == 0 or snap_ts.shape[0] == 0:
        return out

    cutoffs = dec_ts - np.int64(lag_ns)
    idx = np.searchsorted(snap_ts, cutoffs, side="right") - 1
    valid_mask = idx >= 0
    if np.any(valid_mask):
        out[valid_mask] = snap_vals[idx[valid_mask]]
    return out


def trailing_same_slot_zscore(
    panel: np.ndarray,
    *,
    window_days: int = 20,
    min_history: int = 5,
    eps: float = 1e-12,
) -> np.ndarray:
    """Normalize ``(D, S)`` or ``(D, S, N)`` panel using strictly past days ``[d-W, d)`` at slot ``s``.

    For day ``d`` and slot ``s``, only days ``max(0, d - window_days) .. d - 1`` at the exact same
    minute slot ``s`` contribute to mean and sample standard deviation (``ddof=1``). Days with fewer
    than ``min_history`` finite historical observations emit ``NaN``.
    """
    arr = np.asarray(panel, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError("panel must have shape (D, S) or (D, S, N)")
    if window_days < 1 or min_history < 2:
        raise ValueError("window_days >= 1 and min_history >= 2 required")

    n_days, n_slots = arr.shape[0], arr.shape[1]
    out = np.full_like(arr, np.nan, dtype=np.float64)

    for d in range(min_history, n_days):
        start_d = max(0, d - window_days)
        hist = arr[start_d:d]  # (H, S, ...)
        finite_hist = np.isfinite(hist)
        counts = np.sum(finite_hist, axis=0)
        enough = counts >= min_history

        sum_vals = np.sum(np.where(finite_hist, hist, 0.0), axis=0)
        safe_counts = np.where(enough, counts, 1)
        mean = sum_vals / safe_counts

        diff_sq = np.where(finite_hist, (hist - mean[None, ...]) ** 2, 0.0)
        var = np.sum(diff_sq, axis=0) / np.where(enough, counts - 1, 1)
        std = np.sqrt(np.maximum(var, 0.0))

        cur = arr[d]
        cur_ok = np.isfinite(cur) & enough
        # Zero-variance baseline maps equal values cleanly to 0.0
        zero_std = std <= eps
        z_raw = np.where(zero_std, 0.0, (cur - mean) / np.where(zero_std, 1.0, std))
        out[d] = np.where(cur_ok, z_raw, np.nan)

    _ = n_slots  # shape sanity documented via (D, S, ...)
    return out


def compute_ra_dib(
    signed_dollar_vol: Sequence[float] | np.ndarray,
    *,
    init_threshold: float,
    ewma_alpha: float = 0.1,
    volatility: Sequence[float] | np.ndarray | None = None,
    min_vol_scale: float = 0.25,
) -> RADIBResult:
    """Compute Risk-Adjusted Dollar Imbalance Bars (RA-DIB) in a single causal forward pass.

    EWMA threshold ``theta`` updates ONLY upon bar closure from closed bars ``<= t - 1``.
    """
    if not math.isfinite(init_threshold) or init_threshold <= 0.0:
        raise ValueError("init_threshold must be finite and positive")
    if not (0.0 < ewma_alpha <= 1.0):
        raise ValueError("ewma_alpha must lie in (0, 1]")

    sdv = np.asarray(signed_dollar_vol, dtype=np.float64)
    if sdv.ndim != 1:
        raise ValueError("signed_dollar_vol must be 1D")
    n = sdv.shape[0]

    vol_arr: np.ndarray | None = None
    if volatility is not None:
        vol_arr = np.asarray(volatility, dtype=np.float64)
        if vol_arr.shape != sdv.shape:
            raise ValueError("volatility must match signed_dollar_vol shape")

    bar_ends: list[int] = []
    bar_imbs: list[float] = []
    bar_thetas: list[float] = []
    sample_bar_ids = np.empty(n, dtype=np.int64)

    theta = float(init_threshold)
    cum_imb = 0.0
    cur_bar_id = 0

    for i in range(n):
        val = float(sdv[i])
        if math.isfinite(val):
            cum_imb += val

        risk_scale = 1.0
        if vol_arr is not None:
            v = float(vol_arr[i])
            if math.isfinite(v) and v > 0.0:
                risk_scale = max(min_vol_scale, v)

        eff_threshold = theta * risk_scale
        sample_bar_ids[i] = cur_bar_id

        if abs(cum_imb) >= eff_threshold:
            bar_ends.append(i)
            bar_imbs.append(cum_imb)
            bar_thetas.append(eff_threshold)
            theta = max(1e-12, (1.0 - ewma_alpha) * theta + ewma_alpha * abs(cum_imb))
            cum_imb = 0.0
            cur_bar_id += 1

    return RADIBResult(
        bar_end_indices=np.asarray(bar_ends, dtype=np.int64),
        bar_imbalances=np.asarray(bar_imbs, dtype=np.float64),
        bar_thresholds=np.asarray(bar_thetas, dtype=np.float64),
        sample_bar_ids=sample_bar_ids,
    )


def compute_r_path(
    prices: Sequence[float] | np.ndarray,
    *,
    window: int = 12,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute backward-only price path efficiency ``|P_t - P_{t-w}| / (sum |dP| + eps) in [0, 1]``."""
    if window < 1:
        raise ValueError("window must be >= 1")
    arr = np.asarray(prices, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("prices must be 1D")
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return out

    abs_diffs = np.abs(np.diff(arr))
    for t in range(window, n):
        window_diffs = abs_diffs[t - window : t]
        net_move = abs(arr[t] - arr[t - window])
        if not (math.isfinite(net_move) and np.all(np.isfinite(window_diffs))):
            continue
        path_len = float(np.sum(window_diffs))
        if path_len <= 0.0:
            out[t] = 0.0
        else:
            out[t] = min(1.0, float(net_move) / (path_len + eps))
    return out


def compute_zrga(
    prices: Sequence[float] | np.ndarray,
    volumes: Sequence[float] | np.ndarray,
    *,
    session_ids: Sequence[Any] | np.ndarray | None = None,
    zero_tol: float = 1e-9,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute causal Zero-Return Grinding Activity (ZRGA) weighted by running session ``loc_{<=t}``.

    Strictly uses running min/max up to time ``t`` within the current session — never uses
    full-day ``day_high`` or ``day_low``.
    """
    p_arr = np.asarray(prices, dtype=np.float64)
    v_arr = np.asarray(volumes, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.shape != v_arr.shape:
        raise ValueError("prices and volumes must be 1D arrays of equal length")
    n = p_arr.shape[0]
    if session_ids is not None and len(session_ids) != n:
        raise ValueError("session_ids length must match prices")

    out = np.full(n, np.nan, dtype=np.float64)
    run_min = math.inf
    run_max = -math.inf
    run_loc_zero_vol = 0.0
    run_total_vol = 0.0

    for i in range(n):
        p = float(p_arr[i])
        v = float(v_arr[i])
        if not (math.isfinite(p) and math.isfinite(v) and p > 0.0 and v >= 0.0):
            continue

        new_session = i == 0 or (session_ids is not None and session_ids[i] != session_ids[i - 1])
        if new_session:
            run_min = p
            run_max = p
            run_loc_zero_vol = 0.0
            run_total_vol = v
            out[i] = 0.0
            continue

        run_min = min(run_min, p)
        run_max = max(run_max, p)
        loc = (p - run_min) / (run_max - run_min + eps)
        prev_p = float(p_arr[i - 1])
        is_zero_ret = math.isfinite(prev_p) and abs(p - prev_p) <= zero_tol
        if is_zero_ret:
            run_loc_zero_vol += loc * v
        run_total_vol += v
        out[i] = run_loc_zero_vol / (run_total_vol + eps) if run_total_vol > 0.0 else 0.0

    return out


def compute_e_depth(
    prices: Sequence[float] | np.ndarray,
    delta_amount: Sequence[float] | np.ndarray,
    aligned_depth: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute order-book depth impact elasticity using causally aligned lagged depth ``t-1``.

    Formula: ``|ln(P_t / P_{t-1})| / ln(1 + delta_amount_t / aligned_depth_{t-1})``.
    """
    p_arr = np.asarray(prices, dtype=np.float64)
    amt_arr = np.asarray(delta_amount, dtype=np.float64)
    depth_arr = np.asarray(aligned_depth, dtype=np.float64)
    if not (p_arr.ndim == 1 and p_arr.shape == amt_arr.shape == depth_arr.shape):
        raise ValueError("prices, delta_amount, and aligned_depth must be 1D with identical shape")

    n = p_arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(1, n):
        p_cur = float(p_arr[t])
        p_prev = float(p_arr[t - 1])
        amt = float(amt_arr[t])
        depth_prev = float(depth_arr[t - 1])
        if (
            not math.isfinite(p_cur)
            or not math.isfinite(p_prev)
            or not math.isfinite(amt)
            or not math.isfinite(depth_prev)
        ):
            continue
        if p_cur <= 0.0 or p_prev <= 0.0 or amt <= 0.0 or depth_prev <= 0.0:
            continue
        denom = math.log1p(amt / depth_prev)
        if denom <= eps:
            continue
        out[t] = abs(math.log(p_cur / p_prev)) / denom
    return out


def compute_crash_hazard(
    prices: Sequence[float] | np.ndarray,
    volume_slot_z: Sequence[float] | np.ndarray,
    zrga: Sequence[float] | np.ndarray,
    *,
    session_ids: Sequence[Any] | np.ndarray | None = None,
    sensitivity: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute causal crash/unpin hazard in ``[0, 1)`` from running drawdown × slot-Z × ZRGA."""
    if not math.isfinite(sensitivity) or sensitivity <= 0.0:
        raise ValueError("sensitivity must be positive and finite")
    p_arr = np.asarray(prices, dtype=np.float64)
    z_arr = np.asarray(volume_slot_z, dtype=np.float64)
    zrga_arr = np.asarray(zrga, dtype=np.float64)
    if not (p_arr.ndim == 1 and p_arr.shape == z_arr.shape == zrga_arr.shape):
        raise ValueError("prices, volume_slot_z, and zrga must be 1D with identical shape")
    n = p_arr.shape[0]
    if session_ids is not None and len(session_ids) != n:
        raise ValueError("session_ids length must match prices")

    out = np.full(n, np.nan, dtype=np.float64)
    run_peak = -math.inf

    for i in range(n):
        p = float(p_arr[i])
        z = float(z_arr[i])
        zg = float(zrga_arr[i])
        new_session = i == 0 or (session_ids is not None and session_ids[i] != session_ids[i - 1])
        if math.isfinite(p) and p > 0.0:
            run_peak = p if new_session else max(run_peak, p)
        if not (math.isfinite(p) and math.isfinite(z) and math.isfinite(zg) and p > 0.0 and run_peak > 0.0):
            continue

        drawdown = max(0.0, (run_peak - p) / max(run_peak, eps))
        vol_surge = max(0.0, z)
        raw = sensitivity * drawdown * vol_surge * max(0.0, zg)
        out[i] = min(1.0 - eps, raw / (1.0 + raw))

    return out


class L2StreamingMicrostructureState:
    """O(1)-update streaming state machine for Tier-2 native L2 microstructure operators."""

    def __init__(
        self,
        *,
        window: int = 20,
        max_flash_ns: int = 1_000_000_000,
        front_queue_cutoff: float = 0.30,
        allow_channel_interleave: bool = False,
    ) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.max_flash_ns = max_flash_ns
        self.front_queue_cutoff = front_queue_cutoff
        self.allow_channel_interleave = allow_channel_interleave
        self._prev_key: tuple[int, int] | None = None
        self._last_by_channel: dict[int, int] = {}
        self._trades: deque[tuple[float, float]] = deque(maxlen=window)  # (levels_penetrated, vol)
        self._cancels: deque[tuple[str, float, bool, bool, bool]] = deque(maxlen=window)
        # (side, vol, is_flash, is_best_bid, is_front_30pct)

    def step(self, event: L2TickEvent) -> tuple[float, float, float, float]:
        """Validate monotonic exchange key and emit ``(sweep_impact, pose, fcsa, front_cancel_ratio)``."""
        if self.allow_channel_interleave:
            prev_bz = self._last_by_channel.get(event.channel_no)
            if prev_bz is not None and event.biz_index <= prev_bz:
                raise MicrostructureOrderError(
                    f"Duplicate/out-of-order biz_index on channel {event.channel_no}: "
                    f"{event.biz_index} <= {prev_bz}"
                )
            self._last_by_channel[event.channel_no] = event.biz_index
        else:
            key = (int(event.channel_no), int(event.biz_index))
            if self._prev_key is not None and key <= self._prev_key:
                raise MicrostructureOrderError(
                    f"Strict (channel_no, biz_index) monotonicity violated: {key} <= {self._prev_key}"
                )
            self._prev_key = key

        vol = float(event.volume)
        if event.event_type == "trade":
            self._trades.append((float(event.levels_penetrated), max(0.0, vol)))
        elif event.event_type == "cancel":
            is_flash = event.lifetime_ns is not None and event.lifetime_ns <= self.max_flash_ns
            is_front = False
            if (
                event.is_best_bid_level
                and event.queue_rank is not None
                and event.queue_total is not None
                and event.queue_total > 0
            ):
                is_front = (event.queue_rank / event.queue_total) <= self.front_queue_cutoff
            self._cancels.append(
                (event.side, max(0.0, vol), is_flash, event.is_best_bid_level, is_front)
            )

        sweep_impact = (
            sum(lvl for lvl, _ in self._trades) / len(self._trades)
            if self._trades
            else 0.0
        )

        # POSE: Shannon entropy of child trade sizes in trailing window
        total_trade_vol = sum(v for _, v in self._trades)
        if total_trade_vol > 0.0 and self._trades:
            pose = 0.0
            for _, v in self._trades:
                if v > 0.0:
                    prob = v / total_trade_vol
                    pose -= prob * math.log(prob)
        else:
            pose = 0.0

        # FCSA: flash-cancel speed asymmetry (bid flash vs ask flash)
        bid_flash = 0.0
        ask_flash = 0.0
        bid1_cancel_total = 0.0
        bid1_cancel_front = 0.0
        for side, c_vol, is_flash, is_best_bid, is_front in self._cancels:
            if is_flash:
                if side == "B":
                    bid_flash += c_vol
                else:
                    ask_flash += c_vol
            if is_best_bid and side == "B":
                bid1_cancel_total += c_vol
                if is_front:
                    bid1_cancel_front += c_vol

        flash_tot = bid_flash + ask_flash
        fcsa = (bid_flash - ask_flash) / flash_tot if flash_tot > 0.0 else 0.0
        front_cancel_ratio = (
            bid1_cancel_front / bid1_cancel_total if bid1_cancel_total > 0.0 else 0.0
        )
        return sweep_impact, pose, fcsa, front_cancel_ratio


def compute_l2_tick_factors(
    events: Sequence[L2TickEvent] | None,
    *,
    n_fallback: int = 0,
    has_l2_tick: bool = True,
    window: int = 20,
    max_flash_ns: int = 1_000_000_000,
    allow_channel_interleave: bool = False,
) -> L2FactorsResult:
    """Compute Tier-2 L2 factors or fail closed with ``NaN`` + ``UNAVAILABLE_L2_TICK_REQUIRED``.

    Never fabricates L2 microstructure metrics from L1/minute bars when L2 data is missing.
    """
    if not has_l2_tick or events is None or len(events) == 0:
        size = max(0, n_fallback if events is None else len(events))
        nan_vec = np.full(size, np.nan, dtype=np.float64)
        return L2FactorsResult(
            status=UNAVAILABLE_L2_TICK_REQUIRED,
            sweep_impact=nan_vec.copy(),
            pose=nan_vec.copy(),
            fcsa=nan_vec.copy(),
            front_cancel_ratio=nan_vec.copy(),
        )

    n = len(events)
    sweep = np.empty(n, dtype=np.float64)
    pose = np.empty(n, dtype=np.float64)
    fcsa = np.empty(n, dtype=np.float64)
    front = np.empty(n, dtype=np.float64)

    state = L2StreamingMicrostructureState(
        window=window,
        max_flash_ns=max_flash_ns,
        allow_channel_interleave=allow_channel_interleave,
    )
    for i, ev in enumerate(events):
        s_val, p_val, f_val, fr_val = state.step(ev)
        sweep[i] = s_val
        pose[i] = p_val
        fcsa[i] = f_val
        front[i] = fr_val

    return L2FactorsResult(
        status="OK",
        sweep_impact=sweep,
        pose=pose,
        fcsa=fcsa,
        front_cancel_ratio=front,
    )
