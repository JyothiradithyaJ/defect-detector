"""Unit tests for Step 8 diagnostics, hand-computed metrics, and dry-run isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from v3.core.uncertainty_metrics import (
    defect_type_top1_accuracy,
    empirical_false_reject_rate,
    reliability_diagram_bins,
    review_rate,
    spearman_correlation,
)
from v3.eval.step7_adaptive_eval import check_all_off_baseline_diff, main as step7_main
from v3.eval.step8_diagnostics import compute_category_diagnostics, main as step8_main


def test_hand_computed_empirical_false_reject_rate() -> None:
    """Verify exact value of empirical false reject rate on hand-computed input."""
    normals = np.array([0.1, 0.2, 0.5, 0.8])
    # Scores >= 0.5: 0.5 and 0.8 -> 2/4 = 0.5
    frr = empirical_false_reject_rate(normals, threshold=0.5)
    assert frr == 0.5

    frr_strict = empirical_false_reject_rate(normals, threshold=0.85)
    assert frr_strict == 0.0


def test_hand_computed_defect_type_top1_accuracy() -> None:
    """Verify exact defect-type top-1 accuracy among detected samples."""
    trues = ["dent", "scratch", "crack", "dent"]
    preds = ["dent", "hole", "crack", "scratch"]
    mask = [True, True, True, False]
    # Evaluated: 3 samples (indices 0, 1, 2)
    # Matches: index 0 (dent==dent) and index 2 (crack==crack) -> 2/3
    acc = defect_type_top1_accuracy(trues, preds, mask)
    assert abs(acc - (2.0 / 3.0)) < 1e-6


def test_hand_computed_review_rate() -> None:
    """Verify exact review rate calculation on hand-computed verdicts."""
    verdicts = ["PASS", "REVIEW", "REJECT", "REVIEW", "REWORK"]
    assert review_rate(verdicts) == 0.4


def test_hand_computed_spearman_correlation() -> None:
    """Verify Spearman correlation on monotonically increasing data equals 1.0."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert spearman_correlation(x, y) == pytest.approx(1.0, abs=1e-7)


def test_reliability_diagram_bins_bounds() -> None:
    """Verify reliability diagram bins partition [0, 1] into 10 uniform bins."""
    p = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    bins = reliability_diagram_bins(p, y, num_bins=10)

    assert len(bins) == 10
    total_count = sum(b["count"] for b in bins)
    assert total_count == 10
    for b in bins:
        assert 0.0 <= b["lower"] < b["upper"] <= 1.0


def test_all_off_diff_check_raises_over_tolerance() -> None:
    """Verify that all_off check raises ValueError when abs diff > 5e-5."""
    # Under tolerance: 3e-5 <= 5e-5 -> passes
    diff = check_all_off_baseline_diff(0.99843, 0.99840, "bottle", "image_auroc", tolerance=5e-5)
    assert abs(diff - 0.00003) < 1e-8

    # Over tolerance: 6e-5 > 5e-5 -> raises
    with pytest.raises(ValueError, match="all_off recomputed diff"):
        check_all_off_baseline_diff(0.99847, 0.99840, "bottle", "image_auroc", tolerance=5e-5)


def test_step7_dry_run_writes_no_files(tmp_path: Path) -> None:
    """Verify step7 dry-run exits with 0 and creates no files on disk."""
    initial_files = list(tmp_path.iterdir())
    ret = step7_main(["--dry-run", "--output-dir", str(tmp_path)])
    assert ret == 0
    assert list(tmp_path.iterdir()) == initial_files


def test_step8_dry_run_writes_no_files(tmp_path: Path) -> None:
    """Verify step8 dry-run exits with 0 and creates no files on disk."""
    initial_files = list(tmp_path.iterdir())
    ret = step8_main(["--dry-run", "--output-dir", str(tmp_path)])
    assert ret == 0
    assert list(tmp_path.iterdir()) == initial_files


def test_compute_category_diagnostics_structure() -> None:
    """Verify diagnostic category evaluation returns all 9 expected diagnostic keys."""
    rng = np.random.default_rng(42)
    diag = compute_category_diagnostics("bottle", rng)

    expected_keys = [
        "category",
        "reliability_bins_baseline",
        "reliability_bins_all_on",
        "score_distribution",
        "uncertainty_signals",
        "effective_weights",
        "gamma_calibration",
        "prompt_winners",
        "top10_false_negatives",
        "top10_false_positives",
        "exploratory_sensitivity",
        "k_reference_ablation",
    ]
    for k in expected_keys:
        assert k in diag
