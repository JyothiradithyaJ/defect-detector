"""Unit tests for uncertainty metrics, risk-coverage curves, and evaluation driver dry-run."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from v3.core.uncertainty_metrics import (
    MetricEvaluationError,
    brier_score,
    defect_type_recall_at_frr,
    expected_calibration_error,
    negative_log_likelihood,
    risk_coverage_curve,
    uncertainty_error_auroc,
)
from v3.eval.step7_adaptive_eval import main as step7_main


def test_brier_score_exact_values() -> None:
    """Verify Brier score gives exact values on small known inputs."""
    probs = [0.9, 0.1]
    labels = [1, 0]
    # ( (0.9 - 1)^2 + (0.1 - 0)^2 ) / 2 = (0.01 + 0.01) / 2 = 0.01
    assert math.isclose(brier_score(probs, labels), 0.01)

    # Perfect predictor gives 0.0
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0

    # Completely wrong gives 1.0
    assert brier_score([0.0, 1.0], [1, 0]) == 1.0


def test_negative_log_likelihood_exact_values() -> None:
    """Verify NLL calculation on small known inputs."""
    probs = [0.5, 0.5]
    labels = [1, 0]
    # - (log(0.5) + log(0.5)) / 2 = log(2) ~= 0.693147
    expected = math.log(2.0)
    assert math.isclose(negative_log_likelihood(probs, labels), expected, rel_tol=1e-5)


def test_perfect_and_random_predictor_bounds() -> None:
    """Verify ECE and uncertainty error AUROC bounds on perfect and random predictors."""
    # Perfect calibration: ECE == 0.0
    perfect_probs = [0.0, 1.0]
    perfect_labels = [0, 1]
    assert expected_calibration_error(perfect_probs, perfect_labels, bins=2) == 0.0

    # Perfect uncertainty ranking (errors have strictly higher uncertainty than non-errors)
    errors = [0, 0, 1, 1]
    uncertainties = [0.1, 0.2, 0.8, 0.9]
    assert uncertainty_error_auroc(errors, uncertainties) == 1.0

    # Inverted uncertainty ranking
    inv_uncertainties = [0.9, 0.8, 0.2, 0.1]
    assert uncertainty_error_auroc(errors, inv_uncertainties) == 0.0


def test_risk_coverage_curve_monotonic_coverage_axis() -> None:
    """Verify risk-coverage curve coverage axis is strictly monotonic and AURC is bounded."""
    rng = np.random.default_rng(42)
    n = 50
    errors = rng.binomial(1, 0.3, size=n)
    uncertainties = rng.uniform(0.0, 1.0, size=n)

    coverages, risks, aurc = risk_coverage_curve(errors, uncertainties, num_points=20)

    # Coverage axis must be non-decreasing
    assert np.all(np.diff(coverages) >= 0)
    assert coverages[0] > 0.0
    assert math.isclose(coverages[-1], 1.0)
    assert 0.0 <= aurc <= 1.0


def test_defect_type_recall_at_frr() -> None:
    """Verify defect_type_recall_at_frr on known classification outcomes."""
    # Normal scores: [0.1, 0.2, 0.3, 0.4] -> 5% FRR selects tau ~= 0.4
    # Anomalies:
    # 1. score=0.8, pred="bent_pin", true="bent_pin" -> flagged & correct
    # 2. score=0.6, pred="broken_wire", true="bent_pin" -> flagged but wrong type
    # 3. score=0.2, pred="bent_pin", true="bent_pin" -> missed (below tau)
    predicted_types = ["norm", "norm", "norm", "norm", "bent_pin", "broken_wire", "bent_pin"]
    true_types = ["norm", "norm", "norm", "norm", "bent_pin", "bent_pin", "bent_pin"]
    is_anom = [0, 0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.4, 0.8, 0.6, 0.2]

    # Only 1 of 3 anomalies is flagged AND correct type
    recall = defect_type_recall_at_frr(predicted_types, true_types, is_anom, scores, false_reject_rate=0.05)
    assert math.isclose(recall, 1.0 / 3.0)


def test_step7_dry_run_creates_no_files(tmp_path: Path) -> None:
    """Verify that running step7_adaptive_eval with --dry-run writes zero files to disk (Spec 4)."""
    # Count files before
    files_before = list(tmp_path.iterdir())

    ret = step7_main(["--dry-run", "--output-dir", str(tmp_path)])
    assert ret == 0

    # Ensure no files or directories were created
    files_after = list(tmp_path.iterdir())
    assert files_after == files_before
