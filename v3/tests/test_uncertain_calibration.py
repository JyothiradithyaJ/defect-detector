"""Unit tests for v3.core.uncertain_calibration UncertainCalibrator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from v3.core.calibrate import LogisticCalibrator
from v3.core.uncertain_calibration import (
    CalibrationError,
    UncertainCalibrator,
    compute_nll,
)


def test_gamma_zero_equals_logistic_calibrator_exactly() -> None:
    """Verify that with gamma=0, UncertainCalibrator reproduces LogisticCalibrator bit-for-bit."""
    base = LogisticCalibrator(temperature=1.35, bias=-0.42, is_calibrated=True)
    calibrator = UncertainCalibrator(base=base, gamma=0.0)

    for score in [-3.0, -1.0, 0.0, 1.5, 4.0]:
        for u in [0.0, 0.25, 0.5, 0.8, 1.0]:
            p_base = base.predict_proba(score)
            p_unc = calibrator.predict_proba(score, uncertainty=u)
            assert p_unc == p_base


def test_nll_is_non_increasing_after_fitting_gamma() -> None:
    """Verify that fitting gamma on synthetic validation data never increases NLL compared to gamma=0."""
    rng = np.random.default_rng(42)
    n = 200

    # Synthetic scores and labels
    scores = rng.normal(loc=0.0, scale=1.5, size=n)
    labels = (scores > 0.3).astype(int)
    # Uncertainties higher for borderline samples
    borderline = np.exp(-np.abs(scores))
    uncertainties = np.clip(borderline + rng.normal(0, 0.05, size=n), 0.0, 1.0)

    base = LogisticCalibrator(temperature=1.0, bias=0.0, is_calibrated=True)
    calibrator = UncertainCalibrator(base=base)

    # Initial NLL at gamma=0
    probs_init = np.array([calibrator.predict_proba(s, u) for s, u in zip(scores, uncertainties)])
    nll_init = compute_nll(probs_init, labels)

    fitted_gamma = calibrator.fit(scores, labels, uncertainties)
    assert fitted_gamma >= 0.0
    assert calibrator.is_fitted is True

    # NLL with fitted gamma
    probs_fitted = np.array([calibrator.predict_proba(s, u) for s, u in zip(scores, uncertainties)])
    nll_fitted = compute_nll(probs_fitted, labels)

    # Fitted NLL must be less than or equal to initial NLL
    assert nll_fitted <= nll_init + 1e-9


def test_effective_temperature_scaling() -> None:
    """Verify that effective temperature scales linearly with uncertainty and is bounded."""
    base = LogisticCalibrator(temperature=2.0, bias=0.0)
    calibrator = UncertainCalibrator(base=base, gamma=1.5)

    # u = 0 -> T * (1 + 0) = 2.0
    assert math.isclose(calibrator.effective_temperature(0.0), 2.0)

    # u = 0.5 -> 2.0 * (1 + 1.5 * 0.5) = 2.0 * 1.75 = 3.5
    assert math.isclose(calibrator.effective_temperature(0.5), 3.5)

    # u = 1.0 -> 2.0 * (1 + 1.5 * 1.0) = 2.0 * 2.5 = 5.0
    assert math.isclose(calibrator.effective_temperature(1.0), 5.0)


def test_input_validation_errors() -> None:
    """Verify typed error handling on size mismatch and non-finite inputs."""
    base = LogisticCalibrator()
    calibrator = UncertainCalibrator(base=base)

    # Size mismatch
    with pytest.raises(CalibrationError, match="Size mismatch"):
        calibrator.fit([1.0, 2.0], [0, 1], [0.1])

    # Non-finite values
    with pytest.raises(CalibrationError, match="NaN or infinite"):
        calibrator.fit([1.0, float("nan")], [0, 1], [0.1, 0.2])
