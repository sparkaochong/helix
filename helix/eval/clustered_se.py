r"""Cameron-Gelbach-Miller (2011) two-way clustered standard error evaluation helpers.

Prevents inflated t-statistics from simultaneous cross-sectional market co-movement
(time cluster T) and serial autocorrelation within individual assets (entity cluster E):

    V_2way = V_T + V_E - V_{T \cap E}

with finite-sample cluster adjustments and symmetric PSD eigenvalue clipping.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "ClusteredMeanResult",
    "ClusteredOLSResult",
    "two_way_clustered_mean_test",
    "two_way_clustered_ols",
]


@dataclass(frozen=True)
class ClusteredMeanResult:
    """Two-way clustered hypothesis test summary for panel mean (e.g., factor IC / L/S return)."""

    n_obs: int
    n_time_clusters: int
    n_entity_clusters: int
    n_intersection_clusters: int
    mean: float
    se_iid: float
    se_two_way: float
    t_iid: float
    t_two_way: float
    p_two_way_normal: float


@dataclass(frozen=True)
class ClusteredOLSResult:
    """Two-way clustered OLS covariance and parameter t-statistics."""

    n_obs: int
    n_params: int
    n_time_clusters: int
    n_entity_clusters: int
    n_intersection_clusters: int
    coefficients: np.ndarray
    se_iid: np.ndarray
    se_two_way: np.ndarray
    t_iid: np.ndarray
    t_two_way: np.ndarray
    cov_two_way: np.ndarray
    psd_clipped: bool


def _encode_groups(ids: Sequence[Any] | np.ndarray) -> tuple[np.ndarray, int]:
    """Encode arbitrary hashable cluster keys into contiguous integer codes ``[0, G)``."""
    mapping: dict[Any, int] = {}
    codes = np.empty(len(ids), dtype=np.int64)
    for i, val in enumerate(ids):
        key = val.item() if isinstance(val, np.generic) else val
        code = mapping.get(key)
        if code is None:
            code = len(mapping)
            mapping[key] = code
        codes[i] = code
    return codes, len(mapping)


def _scalar_cluster_variance(residuals: np.ndarray, codes: np.ndarray, n_clusters: int) -> float:
    n = residuals.shape[0]
    if n_clusters < 2 or n < 2:
        return math.nan
    cluster_sums = np.bincount(codes, weights=residuals, minlength=n_clusters)
    dof_adj = n_clusters / (n_clusters - 1.0)
    return float(dof_adj * np.sum(cluster_sums**2) / (n * n))


def _matrix_cluster_meat(scores: np.ndarray, codes: np.ndarray, n_clusters: int, n_params: int) -> np.ndarray:
    n = scores.shape[0]
    if n_clusters < 2 or n <= n_params:
        return np.full((n_params, n_params), np.nan, dtype=np.float64)
    p = n_params
    cluster_sums = np.zeros((n_clusters, p), dtype=np.float64)
    np.add.at(cluster_sums, codes, scores)
    dof_adj = (n_clusters / (n_clusters - 1.0)) * ((n - 1.0) / (n - p))
    return dof_adj * (cluster_sums.T @ cluster_sums)


def two_way_clustered_mean_test(
    values: Sequence[float] | np.ndarray,
    time_ids: Sequence[Any] | np.ndarray,
    entity_ids: Sequence[Any] | np.ndarray,
) -> ClusteredMeanResult:
    """Compute Cameron-Gelbach-Miller (2011) two-way clustered SE and t-stat for panel mean."""
    y_raw = np.asarray(values, dtype=np.float64)
    if y_raw.ndim != 1:
        raise ValueError("values must be 1D")
    n_raw = y_raw.shape[0]
    if len(time_ids) != n_raw or len(entity_ids) != n_raw:
        raise ValueError("time_ids and entity_ids must match values length")

    valid = np.isfinite(y_raw)
    y = y_raw[valid]
    n = y.shape[0]
    t_list = [time_ids[i] for i in range(n_raw) if valid[i]]
    e_list = [entity_ids[i] for i in range(n_raw) if valid[i]]

    if n < 2:
        return ClusteredMeanResult(
            n_obs=n,
            n_time_clusters=len(set(t_list)),
            n_entity_clusters=len(set(e_list)),
            n_intersection_clusters=n,
            mean=math.nan,
            se_iid=math.nan,
            se_two_way=math.nan,
            t_iid=math.nan,
            t_two_way=math.nan,
            p_two_way_normal=math.nan,
        )

    t_codes, n_t = _encode_groups(t_list)
    e_codes, n_e = _encode_groups(e_list)
    te_pairs = list(zip(t_codes.tolist(), e_codes.tolist(), strict=True))
    te_codes, n_te = _encode_groups(te_pairs)

    mean = float(np.mean(y))
    resid = y - mean
    v_iid = float(np.sum(resid**2) / (n * (n - 1.0)))
    se_iid = math.sqrt(max(0.0, v_iid))
    t_iid = mean / se_iid if se_iid > 1e-15 else math.nan

    v_t = _scalar_cluster_variance(resid, t_codes, n_t)
    v_e = _scalar_cluster_variance(resid, e_codes, n_e)
    v_te = _scalar_cluster_variance(resid, te_codes, n_te)

    if any(math.isnan(v) for v in (v_t, v_e, v_te)):
        return ClusteredMeanResult(
            n_obs=n,
            n_time_clusters=n_t,
            n_entity_clusters=n_e,
            n_intersection_clusters=n_te,
            mean=mean,
            se_iid=se_iid,
            se_two_way=math.nan,
            t_iid=t_iid,
            t_two_way=math.nan,
            p_two_way_normal=math.nan,
        )

    v_2way = max(0.0, v_t + v_e - v_te)
    se_2way = math.sqrt(v_2way)
    if se_2way > 1e-15:
        t_2way = mean / se_2way
        p_val = math.erfc(abs(t_2way) / math.sqrt(2.0))
    else:
        t_2way = math.nan
        p_val = math.nan

    return ClusteredMeanResult(
        n_obs=n,
        n_time_clusters=n_t,
        n_entity_clusters=n_e,
        n_intersection_clusters=n_te,
        mean=mean,
        se_iid=se_iid,
        se_two_way=se_2way,
        t_iid=t_iid,
        t_two_way=t_2way,
        p_two_way_normal=p_val,
    )


def two_way_clustered_ols(
    y: Sequence[float] | np.ndarray,
    X: Sequence[Sequence[float]] | np.ndarray,
    time_ids: Sequence[Any] | np.ndarray,
    entity_ids: Sequence[Any] | np.ndarray,
    *,
    add_intercept: bool = True,
) -> ClusteredOLSResult:
    """Compute OLS estimates with Cameron-Gelbach-Miller two-way clustered SE & PSD clipping."""
    y_raw = np.asarray(y, dtype=np.float64)
    x_raw = np.asarray(X, dtype=np.float64)
    if x_raw.ndim == 1:
        x_raw = x_raw[:, None]
    if y_raw.ndim != 1 or x_raw.ndim != 2 or y_raw.shape[0] != x_raw.shape[0]:
        raise ValueError("y must be 1D and X must be 2D with matching row count")
    n_raw = y_raw.shape[0]
    if len(time_ids) != n_raw or len(entity_ids) != n_raw:
        raise ValueError("time_ids and entity_ids must match observation count")

    valid = np.isfinite(y_raw) & np.all(np.isfinite(x_raw), axis=1)
    y_clean = y_raw[valid]
    x_clean = x_raw[valid]
    if add_intercept:
        x_clean = np.column_stack([np.ones(x_clean.shape[0], dtype=np.float64), x_clean])

    n, p = x_clean.shape
    t_list = [time_ids[i] for i in range(n_raw) if valid[i]]
    e_list = [entity_ids[i] for i in range(n_raw) if valid[i]]
    if n <= p:
        raise ValueError(f"Insufficient valid observations ({n}) for {p} parameters")

    t_codes, n_t = _encode_groups(t_list)
    e_codes, n_e = _encode_groups(e_list)
    te_codes, n_te = _encode_groups(list(zip(t_codes.tolist(), e_codes.tolist(), strict=True)))

    beta, _, _, _ = np.linalg.lstsq(x_clean, y_clean, rcond=None)
    resid = y_clean - x_clean @ beta
    xtx_inv = np.linalg.pinv(x_clean.T @ x_clean)

    sigma2_iid = float(resid @ resid) / (n - p)
    cov_iid = sigma2_iid * xtx_inv
    se_iid = np.sqrt(np.maximum(np.diag(cov_iid), 0.0))

    scores = x_clean * resid[:, None]
    meat_t = _matrix_cluster_meat(scores, t_codes, n_t, p)
    meat_e = _matrix_cluster_meat(scores, e_codes, n_e, p)
    meat_te = _matrix_cluster_meat(scores, te_codes, n_te, p)

    cov_t = xtx_inv @ meat_t @ xtx_inv
    cov_e = xtx_inv @ meat_e @ xtx_inv
    cov_te = xtx_inv @ meat_te @ xtx_inv
    cov_raw = cov_t + cov_e - cov_te

    if np.any(np.isnan(cov_raw)):
        cov_2way = cov_raw
        se_2way = np.full(p, math.nan, dtype=np.float64)
        psd_clipped = False
    else:
        cov_sym = 0.5 * (cov_raw + cov_raw.T)
        eigvals, eigvecs = np.linalg.eigh(cov_sym)
        psd_clipped = bool(np.any(eigvals < -1e-12))
        clipped_vals = np.maximum(eigvals, 0.0)
        cov_2way = (eigvecs * clipped_vals) @ eigvecs.T
        cov_2way = 0.5 * (cov_2way + cov_2way.T)
        se_2way = np.sqrt(np.maximum(np.diag(cov_2way), 0.0))

    t_iid = np.where(se_iid > 1e-15, beta / np.where(se_iid > 1e-15, se_iid, 1.0), np.nan)
    t_2way = np.where(se_2way > 1e-15, beta / np.where(se_2way > 1e-15, se_2way, 1.0), np.nan)

    return ClusteredOLSResult(
        n_obs=n,
        n_params=p,
        n_time_clusters=n_t,
        n_entity_clusters=n_e,
        n_intersection_clusters=n_te,
        coefficients=beta,
        se_iid=se_iid,
        se_two_way=se_2way,
        t_iid=t_iid,
        t_two_way=t_2way,
        cov_two_way=cov_2way,
        psd_clipped=psd_clipped,
    )
