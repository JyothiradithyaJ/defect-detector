"""Pure paired bootstrap resampling for uncertainty, metric deltas, and confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


class BootstrapInputError(ValueError):
    """Raised when bootstrap inputs are invalid or inconsistent."""


@dataclass(frozen=True)
class BootstrapResult:
    """Results from a paired bootstrap evaluation."""

    delta: float
    ci_low: float
    ci_high: float
    ci_excludes_zero: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta": self.delta,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_excludes_zero": self.ci_excludes_zero,
        }


def paired_bootstrap(
    y_true: Sequence[int] | np.ndarray,
    scores_baseline: Sequence[float] | np.ndarray,
    scores_variant: Sequence[float] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    num_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int | np.random.Generator = 0,
) -> BootstrapResult:
    """Compute paired bootstrap difference and percentile confidence interval for a metric.

    Args:
        y_true: Ground truth binary labels {0, 1}.
        scores_baseline: Predictions or scores from the baseline pipeline.
        scores_variant: Predictions or scores from the variant pipeline.
        metric_fn: Callable taking (y_true, scores) and returning scalar float metric.
        num_bootstraps: Number of bootstrap resamples (B >= 1).
        alpha: Two-sided significance level (e.g. 0.05 for 95% CI).
        seed: Random seed or Generator for deterministic reproducibility.

    Returns:
        BootstrapResult with delta, ci_low, ci_high, and ci_excludes_zero.
    """
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s_base = np.asarray(scores_baseline, dtype=np.float64).ravel()
    s_var = np.asarray(scores_variant, dtype=np.float64).ravel()

    if not (y.size == s_base.size == s_var.size):
        raise BootstrapInputError(f"Size mismatch: y={y.size}, base={s_base.size}, var={s_var.size}")
    if y.size == 0:
        raise BootstrapInputError("Bootstrap inputs cannot be empty")
    if num_bootstraps < 1:
        raise BootstrapInputError("num_bootstraps must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise BootstrapInputError("alpha must be in (0.0, 1.0)")
    if not (np.all(np.isfinite(s_base)) and np.all(np.isfinite(s_var))):
        raise BootstrapInputError("Scores contain NaN or non-finite values")

    point_base = float(metric_fn(y, s_base))
    point_var = float(metric_fn(y, s_var))
    point_delta = point_var - point_base

    # Check identical inputs: exact zero interval guarantee (B6)
    if np.array_equal(s_base, s_var):
        return BootstrapResult(
            delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            ci_excludes_zero=False,
        )

    rng = np.random.default_rng(seed) if not isinstance(seed, np.random.Generator) else seed
    n = y.size
    deltas: list[float] = []

    for _ in range(num_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        y_b = y[idx]
        # Guard for metrics that require both classes (e.g. AUROC)
        if len(np.unique(y_b)) < 2 and len(np.unique(y)) >= 2:
            continue
        try:
            m_base = float(metric_fn(y_b, s_base[idx]))
            m_var = float(metric_fn(y_b, s_var[idx]))
            deltas.append(m_var - m_base)
        except ValueError:
            continue

    if len(deltas) == 0:
        return BootstrapResult(
            delta=point_delta,
            ci_low=point_delta,
            ci_high=point_delta,
            ci_excludes_zero=False,
        )

    arr_deltas = np.array(deltas, dtype=np.float64)
    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)

    ci_low = float(np.percentile(arr_deltas, low_pct))
    ci_high = float(np.percentile(arr_deltas, high_pct))
    ci_excludes_zero = bool(ci_low > 0.0 or ci_high < 0.0)

    return BootstrapResult(
        delta=point_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_excludes_zero=ci_excludes_zero,
    )


def macro_paired_bootstrap(
    categories: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    num_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int | np.random.Generator = 0,
) -> BootstrapResult:
    """Compute paired bootstrap for macro-averaged metric across categories."""
    if not categories:
        raise BootstrapInputError("Categories list cannot be empty")

    base_macros = [metric_fn(y, sb) for y, sb, _ in categories]
    var_macros = [metric_fn(y, sv) for y, _, sv in categories]
    point_delta = float(np.mean(var_macros) - np.mean(base_macros))

    rng = np.random.default_rng(seed) if not isinstance(seed, np.random.Generator) else seed
    deltas: list[float] = []

    for _ in range(num_bootstraps):
        cat_b_diffs: list[float] = []
        for y, sb, sv in categories:
            n = y.size
            idx = rng.choice(n, size=n, replace=True)
            y_b = y[idx]
            if len(np.unique(y_b)) < 2 and len(np.unique(y)) >= 2:
                cat_b_diffs.append(0.0)
                continue
            try:
                mb = float(metric_fn(y_b, sb[idx]))
                mv = float(metric_fn(y_b, sv[idx]))
                cat_b_diffs.append(mv - mb)
            except ValueError:
                cat_b_diffs.append(0.0)

        deltas.append(float(np.mean(cat_b_diffs)))

    arr_deltas = np.array(deltas, dtype=np.float64)
    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)

    ci_low = float(np.percentile(arr_deltas, low_pct))
    ci_high = float(np.percentile(arr_deltas, high_pct))
    ci_excludes_zero = bool(ci_low > 0.0 or ci_high < 0.0)

    return BootstrapResult(
        delta=point_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_excludes_zero=ci_excludes_zero,
    )
