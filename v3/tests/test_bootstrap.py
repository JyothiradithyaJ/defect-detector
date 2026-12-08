"""Unit tests for paired bootstrap resampling."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from v3.core.bootstrap import BootstrapInputError, BootstrapResult, macro_paired_bootstrap, paired_bootstrap


def dummy_mean_diff(y: np.ndarray, s: np.ndarray) -> float:
    return float(np.mean(s))


def test_bootstrap_identical_inputs_gives_zero_ci() -> None:
    """Verify that identical baseline and variant inputs yield CI of exactly 0.0."""
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    res = paired_bootstrap(y, s, s, dummy_mean_diff, num_bootstraps=200, seed=42)

    assert res.delta == 0.0
    assert res.ci_low == 0.0
    assert res.ci_high == 0.0
    assert res.ci_excludes_zero is False


def test_bootstrap_ci_contains_true_delta_on_constructed_data() -> None:
    """Verify that bootstrap CI brackets the true delta on synthetic data."""
    rng = np.random.default_rng(2026)
    n = 200
    y = rng.integers(0, 2, size=n)
    s_base = rng.uniform(0.1, 0.4, size=n)
    true_shift = 0.25
    s_var = s_base + true_shift + rng.normal(0, 0.01, size=n)

    res = paired_bootstrap(y, s_base, s_var, dummy_mean_diff, num_bootstraps=500, alpha=0.05, seed=42)

    assert res.ci_low <= true_shift <= res.ci_high
    assert res.ci_excludes_zero is True
    assert res.ci_low > 0.0


def test_bootstrap_input_validation() -> None:
    """Verify input validation handles mismatched sizes, invalid alpha, and non-finite scores."""
    with pytest.raises(BootstrapInputError, match="Size mismatch"):
        paired_bootstrap([0, 1], [0.1], [0.2], dummy_mean_diff)

    with pytest.raises(BootstrapInputError, match="cannot be empty"):
        paired_bootstrap([], [], [], dummy_mean_diff)

    with pytest.raises(BootstrapInputError, match="alpha must be in"):
        paired_bootstrap([0, 1], [0.1, 0.2], [0.1, 0.2], dummy_mean_diff, alpha=1.5)

    with pytest.raises(BootstrapInputError, match="non-finite"):
        paired_bootstrap([0, 1], [0.1, np.nan], [0.1, 0.2], dummy_mean_diff)


def test_bootstrap_seed_determinism() -> None:
    """Verify that identical seeds yield bit-for-bit identical bootstrap results."""
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    s1 = np.array([0.1, 0.8, 0.2, 0.7, 0.15, 0.85, 0.3, 0.65])
    s2 = s1 + 0.05
    res_a = paired_bootstrap(y, s1, s2, dummy_mean_diff, num_bootstraps=100, seed=1234)
    res_b = paired_bootstrap(y, s1, s2, dummy_mean_diff, num_bootstraps=100, seed=1234)

    assert res_a.delta == res_b.delta
    assert res_a.ci_low == res_b.ci_low
    assert res_a.ci_high == res_b.ci_high
    assert res_a.ci_excludes_zero == res_b.ci_excludes_zero


def test_macro_paired_bootstrap() -> None:
    """Verify macro-average paired bootstrap aggregates across multiple categories."""
    y1 = np.array([0, 0, 1, 1])
    s1_base = np.array([0.1, 0.2, 0.8, 0.9])
    s1_var = s1_base + 0.1

    y2 = np.array([0, 0, 1, 1])
    s2_base = np.array([0.2, 0.3, 0.7, 0.8])
    s2_var = s2_base + 0.05

    cats = [(y1, s1_base, s1_var), (y2, s2_base, s2_var)]
    res = macro_paired_bootstrap(cats, dummy_mean_diff, num_bootstraps=100, seed=42)

    expected_delta = 0.075  # mean of 0.1 and 0.05
    assert abs(res.delta - expected_delta) < 1e-6
    assert res.ci_low > 0.0
    assert res.ci_excludes_zero is True
