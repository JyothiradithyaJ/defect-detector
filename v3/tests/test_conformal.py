"""Unit tests for v3.core.conformal conformal_threshold and exchangeable coverage guarantee."""

from __future__ import annotations

import math

import numpy as np
import pytest

from v3.core.conformal import ConformalError, ConformalResult, conformal_threshold


def test_conformal_k_and_n_edge_cases() -> None:
    """Verify exact behavior of k, n, and status for sample size edge cases at alpha=0.05.

    For alpha = 0.05:
    - n = 18 -> (18 + 1) * 0.95 = 18.05 -> ceil(18.05) = 19 > 18 -> insufficient
    - n = 19 -> (19 + 1) * 0.95 = 19.0 -> ceil(19.0) = 19 <= 19 -> valid (threshold is max score)
    - n = 39 -> (39 + 1) * 0.95 = 38.0 -> k = 38 <= 39 -> valid (threshold is 38th smallest)
    """
    scores_18 = list(range(1, 19))
    res_18 = conformal_threshold(scores_18, alpha=0.05)
    assert res_18.n == 18
    assert res_18.k == 19
    assert res_18.threshold is None
    assert res_18.status == "insufficient_calibration_normals"

    scores_19 = list(range(1, 20))
    res_19 = conformal_threshold(scores_19, alpha=0.05)
    assert res_19.n == 19
    assert res_19.k == 19
    assert res_19.status == "valid"
    assert res_19.threshold == 19.0

    scores_39 = list(range(1, 40))
    res_39 = conformal_threshold(scores_39, alpha=0.05)
    assert res_39.n == 39
    assert res_39.k == 38
    assert res_39.status == "valid"
    assert res_39.threshold == 38.0


def test_conformal_ties_and_constants() -> None:
    """Verify that arrays with repeated tied scores are handled deterministically."""
    scores_ties = [1.0] * 25
    res = conformal_threshold(scores_ties, alpha=0.05)
    assert res.status == "valid"
    assert res.threshold == 1.0


def test_conformal_input_validation() -> None:
    """Verify typed error handling on invalid alpha and non-finite scores."""
    with pytest.raises(ConformalError, match="alpha"):
        conformal_threshold([1.0, 2.0], alpha=0.0)

    with pytest.raises(ConformalError, match="alpha"):
        conformal_threshold([1.0, 2.0], alpha=1.0)

    with pytest.raises(ConformalError, match="NaN"):
        conformal_threshold([1.0, float("nan"), 2.0], alpha=0.05)


def test_empirical_false_reject_rate_guarantee() -> None:
    """Verify empirical false-reject rate <= alpha over 2000 synthetic exchangeable trials.

    Theoretical Justification for Assert Margin:
    Under standard exchangeability (i.i.d. random variables), the split conformal prediction theorem
    guarantees marginal coverage P(Y_test > threshold) <= alpha.
    Over M = 2000 independent Monte Carlo trials, the number of false rejects follows a Binomial(M, alpha)
    distribution. For alpha = 0.05 and M = 2000:
        Standard Error = sqrt(alpha * (1 - alpha) / M) = sqrt(0.05 * 0.95 / 2000) = 0.004873.
    A conservative 3.5-sigma margin allows a sampling variation of 3.5 * 0.004873 ~= 0.017.
    Therefore, the empirical false reject rate is bounded by alpha + 0.017 = 0.067 with probability > 99.9%.
    """
    rng = np.random.default_rng(2026)
    num_trials = 2000
    n_calib = 40  # k = ceil(41 * 0.95) = ceil(38.95) = 39 <= 40 (valid)
    alpha = 0.05

    false_rejects = 0
    for _ in range(num_trials):
        # Draw calibration normals and test normal exchangeably from Standard Normal
        samples = rng.standard_normal(n_calib + 1)
        calib_normals = samples[:n_calib]
        test_normal = samples[n_calib]

        conf_res = conformal_threshold(calib_normals, alpha=alpha)
        assert conf_res.threshold is not None
        if test_normal > conf_res.threshold:
            false_rejects += 1

    empirical_frr = false_rejects / num_trials
    # Assert empirical false-reject rate is bounded within the 3.5-sigma sampling margin
    assert empirical_frr <= alpha + 0.017, f"Empirical FRR {empirical_frr:.4f} exceeded upper bound 0.067"
