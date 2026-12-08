"""Unit and property tests for causal microstructure operators and CGM two-way clustered SE (#14)."""

from __future__ import annotations

import numpy as np
import pytest

from helix.eval.clustered_se import two_way_clustered_mean_test, two_way_clustered_ols
from helix.features.microstructure import (
    UNAVAILABLE_L2_TICK_REQUIRED,
    L2StreamingMicrostructureState,
    L2TickEvent,
    MicrostructureAccountingError,
    MicrostructureOrderError,
    causal_asof_align_snapshots,
    compute_crash_hazard,
    compute_e_depth,
    compute_l2_tick_factors,
    compute_r_path,
    compute_ra_dib,
    compute_zrga,
    session_delta_accounting,
    trailing_same_slot_zscore,
    validate_channel_biz_index_order,
)


def test_session_delta_accounting_and_regression_guard() -> None:
    cum = np.array([100.0, 150.0, 220.0, 50.0, 90.0])
    sess = ["2026-12-01", "2026-12-01", "2026-12-01", "2026-12-02", "2026-12-02"]
    deltas = session_delta_accounting(cum, session_ids=sess)
    assert np.allclose(deltas, [100.0, 50.0, 70.0, 50.0, 40.0])

    with pytest.raises(MicrostructureAccountingError):
        session_delta_accounting(np.array([100.0, 95.0]), session_ids=["D1", "D1"])


def test_channel_biz_index_strict_monotonicity_guard() -> None:
    validate_channel_biz_index_order([101, 101, 102], [1, 2, 1])

    with pytest.raises(MicrostructureOrderError):
        validate_channel_biz_index_order([101, 101], [5, 5])

    with pytest.raises(MicrostructureOrderError):
        validate_channel_biz_index_order([101, 101], [5, 4])

    with pytest.raises(MicrostructureOrderError):
        validate_channel_biz_index_order([102, 101], [1, 2])


def test_causal_asof_snapshot_alignment_zero_future_leak() -> None:
    snap_ts = np.array([100, 200, 300, 400], dtype=np.int64)
    snap_vals = np.array([10.0, 20.0, 30.0, 40.0])
    dec_ts = np.array([90, 100, 250, 305, 500], dtype=np.int64)

    aligned_lag10 = causal_asof_align_snapshots(dec_ts, snap_ts, snap_vals, lag_ns=10)
    assert np.isnan(aligned_lag10[0])
    assert np.isnan(aligned_lag10[1])  # 100 - 10 = 90 < 100 -> must NOT read snapshot at t=100
    assert aligned_lag10[2] == pytest.approx(20.0)  # 250 - 10 = 240 >= 200
    assert aligned_lag10[3] == pytest.approx(20.0)  # 305 - 10 = 295 < 300 -> stays at 20.0
    assert aligned_lag10[4] == pytest.approx(40.0)

    # Perturb future snapshot value at t=400; earlier decisions <= 405 remain identical
    snap_vals_perturbed = np.array([10.0, 20.0, 30.0, 9999.0])
    aligned_perturbed = causal_asof_align_snapshots(dec_ts[:4], snap_ts, snap_vals_perturbed, lag_ns=10)
    assert np.allclose(aligned_lag10[:4], aligned_perturbed, equal_nan=True)


def test_trailing_same_slot_zscore_zero_lookahead() -> None:
    rng = np.random.default_rng(7)
    panel = rng.normal(loc=100.0, scale=5.0, size=(12, 4, 3))
    z_orig = trailing_same_slot_zscore(panel, window_days=5, min_history=4)

    # First min_history days must be NaN
    assert np.all(np.isnan(z_orig[:4]))

    # Corrupt future day 11 and later slots s=2,3 on day 6; z_orig[6, 0:2] must not budge
    panel_mod = panel.copy()
    panel_mod[7:, :, :] = 9_999.0
    panel_mod[6, 2:, :] = -9_999.0
    z_mod = trailing_same_slot_zscore(panel_mod, window_days=5, min_history=4)
    assert np.allclose(z_orig[:6], z_mod[:6], equal_nan=True)
    assert np.allclose(z_orig[6, :2], z_mod[6, :2], equal_nan=True)


def test_tier1_operators_future_perturbation_invariance() -> None:
    n = 40
    rng = np.random.default_rng(42)
    prices = 10.0 + np.cumsum(rng.normal(0.0, 0.02, size=n))
    volumes = rng.uniform(100.0, 500.0, size=n)
    # Inject flat high-level grinding segment at indices 15..22
    peak_p = float(np.max(prices[:15]) + 0.05)
    prices[15:23] = peak_p
    volumes[15:23] = 900.0
    sdv = np.where(rng.random(n) > 0.4, volumes * prices, -volumes * prices)
    depth = np.full(n, 50_000.0)
    slot_z = np.full(n, 2.5)
    slot_z[:5] = np.nan

    ra_a = compute_ra_dib(sdv, init_threshold=15_000.0)
    rp_a = compute_r_path(prices, window=6)
    zrga_a = compute_zrga(prices, volumes)
    edepth_a = compute_e_depth(prices, volumes * prices, depth)
    hazard_a = compute_crash_hazard(prices, slot_z, zrga_a, sensitivity=10.0)

    # Perturb everything strictly after cutoff index t_cut = 24
    t_cut = 24
    prices_b = prices.copy()
    volumes_b = volumes.copy()
    sdv_b = sdv.copy()
    depth_b = depth.copy()
    slot_z_b = slot_z.copy()

    prices_b[t_cut + 1 :] *= 3.0
    volumes_b[t_cut + 1 :] *= 10.0
    sdv_b[t_cut + 1 :] *= -5.0
    depth_b[t_cut + 1 :] = 1.0
    slot_z_b[t_cut + 1 :] = 100.0

    ra_b = compute_ra_dib(sdv_b, init_threshold=15_000.0)
    rp_b = compute_r_path(prices_b, window=6)
    zrga_b = compute_zrga(prices_b, volumes_b)
    edepth_b = compute_e_depth(prices_b, volumes_b * prices_b, depth_b)
    hazard_b = compute_crash_hazard(prices_b, slot_z_b, zrga_b, sensitivity=10.0)

    assert np.array_equal(ra_a.sample_bar_ids[: t_cut + 1], ra_b.sample_bar_ids[: t_cut + 1])
    assert np.max(np.abs(np.nan_to_num(rp_a[: t_cut + 1] - rp_b[: t_cut + 1]))) == 0.0
    assert np.max(np.abs(zrga_a[: t_cut + 1] - zrga_b[: t_cut + 1])) == 0.0
    assert np.max(np.abs(np.nan_to_num(edepth_a[: t_cut + 1] - edepth_b[: t_cut + 1]))) == 0.0
    assert np.max(np.abs(np.nan_to_num(hazard_a[: t_cut + 1] - hazard_b[: t_cut + 1]))) == 0.0
    # Hazard stays cleanly inside [0, 1)
    valid_h = hazard_a[np.isfinite(hazard_a)]
    assert np.all((valid_h >= 0.0) & (valid_h < 1.0))


def test_tier2_l2_fail_closed_and_streaming_equivalence() -> None:
    missing = compute_l2_tick_factors(None, n_fallback=15, has_l2_tick=False)
    assert missing.status == UNAVAILABLE_L2_TICK_REQUIRED
    assert missing.sweep_impact.shape == (15,)
    assert np.all(np.isnan(missing.sweep_impact))
    assert np.all(np.isnan(missing.pose))
    assert np.all(np.isnan(missing.fcsa))
    assert np.all(np.isnan(missing.front_cancel_ratio))

    events = [
        L2TickEvent(101, 1, "trade", "B", 10.0, 200.0, order_id=1, levels_penetrated=2),
        L2TickEvent(101, 2, "trade", "B", 10.02, 500.0, order_id=2, levels_penetrated=3),
        L2TickEvent(
            101,
            3,
            "cancel",
            "B",
            10.0,
            400.0,
            order_id=3,
            lifetime_ns=50_000_000,
            queue_rank=2,
            queue_total=20,
            is_best_bid_level=True,
        ),
        L2TickEvent(
            101,
            4,
            "cancel",
            "S",
            10.03,
            100.0,
            order_id=4,
            lifetime_ns=2_000_000_000,
        ),
        L2TickEvent(101, 5, "trade", "S", 10.01, 350.0, order_id=5, levels_penetrated=1),
    ]
    batch = compute_l2_tick_factors(events, window=10)
    assert batch.status == "OK"

    streamer = L2StreamingMicrostructureState(window=10)
    stream_rows = np.array([streamer.step(ev) for ev in events], dtype=np.float64)
    batch_rows = np.column_stack([batch.sweep_impact, batch.pose, batch.fcsa, batch.front_cancel_ratio])
    assert np.max(np.abs(stream_rows - batch_rows)) <= 1e-12
    assert batch.front_cancel_ratio[-1] == pytest.approx(1.0)
    assert batch.fcsa[-1] == pytest.approx(1.0)
    assert batch.pose[-1] > 0.0


def test_two_way_clustered_se_deflates_inflated_iid_tstat() -> None:
    rng = np.random.default_rng(123)
    n_days, n_stocks = 30, 40
    # Common market shock + persistent stock shock, ZERO true alpha (H0 true!)
    day_shocks = rng.normal(0.0, 0.03, size=n_days)
    stock_shocks = rng.normal(0.0, 0.02, size=n_stocks)
    noise = rng.normal(0.0, 0.005, size=(n_days, n_stocks))

    t_ids = np.repeat(np.arange(n_days), n_stocks)
    e_ids = np.tile(np.arange(n_stocks), n_days)
    panel = day_shocks[:, None] + stock_shocks[None, :] + noise

    res = two_way_clustered_mean_test(panel.ravel(), t_ids, e_ids)
    assert abs(res.t_two_way) < abs(res.t_iid)
    assert res.se_two_way > res.se_iid

    # Verify OLS two-way clustering also scales SE up and keeps PSD covariance
    x = rng.normal(0.0, 1.0, size=(n_days * n_stocks, 1))
    # Persistent regressor per stock interacts with stock shock under error correlation
    ols_res = two_way_clustered_ols(panel.ravel(), x, t_ids, e_ids)
    eigvals = np.linalg.eigvalsh(ols_res.cov_two_way)
    assert np.all(eigvals >= -1e-12)
    assert ols_res.se_two_way[0] > ols_res.se_iid[0]
