"""Unit tests for v3.core.uncertainty signals and UncertaintyScaler."""

from __future__ import annotations

import math

import numpy as np
import pytest

from v3.core.uncertainty import (
    UncertaintyError,
    UncertaintyInputError,
    UncertaintyNotFittedError,
    UncertaintyScaler,
    augmentation_dispersion,
    branch_disagreement,
    prompt_dispersion,
)


def test_constant_inputs_give_zero_dispersion() -> None:
    """Verify that constant inputs across all signals yield exactly zero dispersion."""
    # Constant prompt probabilities
    assert prompt_dispersion(np.array([0.5, 0.5, 0.5, 0.5])) == 0.0
    assert prompt_dispersion([0.2, 0.2]) == 0.0
    assert prompt_dispersion([0.7]) == 0.0  # single phrase has zero dispersion

    # Constant augmentation scores
    assert augmentation_dispersion(np.array([1.25, 1.25, 1.25])) == 0.0
    assert augmentation_dispersion([0.0, 0.0]) == 0.0

    # Identical branch scores
    assert branch_disagreement(1.5, 1.5) == 0.0
    assert branch_disagreement(0.0, 0.0) == 0.0
    assert branch_disagreement(-2.3, -2.3) == 0.0


def test_known_variance_gives_exact_value() -> None:
    """Verify that inputs with known standard deviation yield the exact theoretical value."""
    # For values [-1.0, 1.0], mean = 0, std = sqrt((1 + 1)/2) = 1.0
    arr = np.array([-1.0, 1.0])
    assert augmentation_dispersion(arr) == 1.0

    # Values [0.0, 2.0], mean = 1, variance = ((1)^2 + (1)^2)/2 = 1.0 -> std = 1.0
    assert prompt_dispersion([0.0, 2.0]) == 1.0

    # Branch disagreement: abs(3.5 - 1.0) = 2.5
    assert branch_disagreement(3.5, 1.0) == 2.5
    assert branch_disagreement(-1.0, 2.0) == 3.0


def test_augmentation_dispersion_requires_at_least_two_samples() -> None:
    """Verify that augmentation_dispersion with A < 2 raises UncertaintyInputError."""
    with pytest.raises(UncertaintyInputError, match="requires A >= 2"):
        augmentation_dispersion(np.array([1.0]))

    with pytest.raises(UncertaintyInputError, match="requires A >= 2"):
        augmentation_dispersion([])


@pytest.mark.parametrize(
    "invalid_input",
    [
        np.array([1.0, np.nan]),
        np.array([np.inf, 2.0]),
        np.array([[1.0, 2.0], [3.0, 4.0]]),  # 2D
        "invalid_string",
        True,
    ],
)
def test_invalid_inputs_raise_typed_error(invalid_input: object) -> None:
    """Verify that NaN, Inf, non-1D or non-numeric inputs raise UncertaintyInputError."""
    with pytest.raises(UncertaintyInputError):
        prompt_dispersion(invalid_input)  # type: ignore[arg-type]

    with pytest.raises(UncertaintyInputError):
        augmentation_dispersion(invalid_input)  # type: ignore[arg-type]


def test_branch_disagreement_input_validation() -> None:
    """Verify that branch_disagreement validates numerical and finite inputs."""
    with pytest.raises(UncertaintyInputError):
        branch_disagreement(float("nan"), 1.0)

    with pytest.raises(UncertaintyInputError):
        branch_disagreement(1.0, float("inf"))

    with pytest.raises(UncertaintyInputError):
        branch_disagreement(True, 1.0)  # type: ignore[arg-type]


def test_scaler_fitted_on_normals_gives_values_in_unit_interval() -> None:
    """Verify that a fitted UncertaintyScaler maps in-distribution normal signals to [0, 1]."""
    scaler = UncertaintyScaler()
    normal_signals = {
        "prompt_disp": [0.05, 0.10, 0.15, 0.20],
        "aug_disp": [0.01, 0.05, 0.08, 0.12],
        "branch_dis": [0.10, 0.30, 0.50, 0.90],
    }
    scaler.fit(normal_signals)
    assert scaler.fitted is True

    # Transform in-distribution values
    sample = {"prompt_disp": 0.10, "aug_disp": 0.05, "branch_dis": 0.50}
    scaled = scaler.transform(sample)
    assert isinstance(scaled, dict)
    for k, v in scaled.items():
        assert 0.0 <= v <= 1.0

    # Min maps to 0, max maps to 1
    assert math.isclose(scaler.transform_scalar(0.05, "prompt_disp"), 0.0)
    assert math.isclose(scaler.transform_scalar(0.20, "prompt_disp"), 1.0)


def test_out_of_range_test_value_clips_at_one_and_zero() -> None:
    """Verify that values above the fitted maximum clip to 1.0 and below minimum clip to 0.0."""
    scaler = UncertaintyScaler()
    scaler.fit({"signal": [1.0, 2.0, 3.0]})

    # Value above maximum (3.0) clips to 1.0
    assert scaler.transform_scalar(5.0, "signal") == 1.0
    assert scaler.transform_scalar(100.0, "signal") == 1.0

    # Value below minimum (1.0) clips to 0.0
    assert scaler.transform_scalar(0.0, "signal") == 0.0
    assert scaler.transform_scalar(-10.0, "signal") == 0.0


def test_unfitted_scaler_raises_typed_error() -> None:
    """Verify that attempting to transform or combine on an unfitted scaler raises UncertaintyNotFittedError."""
    scaler = UncertaintyScaler()
    assert scaler.fitted is False

    with pytest.raises(UncertaintyNotFittedError):
        scaler.transform_scalar(1.0, "0")

    with pytest.raises(UncertaintyNotFittedError):
        scaler.transform([1.0, 2.0])

    with pytest.raises(UncertaintyNotFittedError):
        scaler.combine([0.5, 0.5])


def test_scaler_combine_calculates_mean_of_enabled_signals() -> None:
    """Verify that combine accurately calculates the arithmetic mean of enabled signals."""
    scaler = UncertaintyScaler()
    scaler.fit(np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]))

    # All signals combined
    scaled_dict = {"0": 0.2, "1": 0.4, "2": 0.6}
    combined_all = scaler.combine(scaled_dict)
    assert math.isclose(combined_all, (0.2 + 0.4 + 0.6) / 3.0)

    # Subset of enabled signals
    combined_subset = scaler.combine(scaled_dict, enabled_keys=["0", "2"])
    assert math.isclose(combined_subset, (0.2 + 0.6) / 2.0)

    # Empty enabled keys raises UncertaintyInputError
    with pytest.raises(UncertaintyInputError):
        scaler.combine(scaled_dict, enabled_keys=[])


def test_determinism_and_reproducibility() -> None:
    """Verify that repeated uncertainty calculations on identical inputs yield exact bit-for-bit results."""
    p_probs = np.array([0.12, 0.45, 0.67, 0.89, 0.23], dtype=np.float64)
    scores = np.array([1.2, 1.5, 1.1, 1.8], dtype=np.float64)

    assert prompt_dispersion(p_probs) == prompt_dispersion(p_probs)
    assert augmentation_dispersion(scores) == augmentation_dispersion(scores)
    assert branch_disagreement(1.456, 0.892) == branch_disagreement(1.456, 0.892)
