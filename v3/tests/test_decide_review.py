"""Unit tests for v3.core.decide_review decide_with_review wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from v3.core.contracts import Mismatch, Result
from v3.core.decide import DecisionOutcome
from v3.core.decide_review import decide_with_review
from v3.core.report import validate_result_contract


def _make_mismatch(roi_id: str, severity: int = 1, hard: bool = False) -> Mismatch:
    return Mismatch(
        roi_id=roi_id,
        kind="surface",
        severity=severity,
        hard=hard,
        confidence=0.9,
        evidence={},
    )


def test_flag_off_returns_base_outcome_unchanged() -> None:
    """Verify that when enabled=False, base decide_verdict outcome is returned without change."""
    # Under high uncertainty, flag off preserves PASS
    res = decide_with_review(
        qc_passed=True,
        mismatches=[],
        image_score=0.2,
        tau=1.0,
        uncertainty=0.95,
        review_u=0.5,
        enabled=False,
    )
    assert res.verdict == "PASS"
    assert res.reason == "within_normal_tolerances"


def test_pass_with_high_uncertainty_routes_to_review() -> None:
    """Verify that a base PASS outcome routes to REVIEW when uncertainty > review_u."""
    res = decide_with_review(
        qc_passed=True,
        mismatches=[],
        image_score=0.4,
        tau=1.0,
        uncertainty=0.75,
        review_u=0.5,
        enabled=True,
    )
    assert isinstance(res, DecisionOutcome)
    assert res.verdict == "REVIEW"
    assert res.reason == "high_uncertainty"


def test_score_rework_with_high_uncertainty_routes_to_review() -> None:
    """Verify that REWORK triggered by image_score > tau routes to REVIEW under high uncertainty."""
    res = decide_with_review(
        qc_passed=True,
        mismatches=[],
        image_score=1.5,
        tau=1.0,
        uncertainty=0.8,
        review_u=0.5,
        enabled=True,
    )
    assert res.verdict == "REVIEW"
    assert res.reason == "high_uncertainty"
    assert res.rework_level == 2


def test_qc_failure_recapture_is_never_overridden() -> None:
    """Verify that RECAPTURE due to QC failure is never overridden by uncertainty."""
    res = decide_with_review(
        qc_passed=False,
        mismatches=[],
        image_score=0.1,
        tau=1.0,
        uncertainty=0.99,
        review_u=0.1,
        enabled=True,
    )
    assert res.verdict == "RECAPTURE"
    assert res.reason == "qc_failed"


def test_hard_mismatch_reject_is_never_overridden() -> None:
    """Verify that hard REJECT is never overridden by high uncertainty."""
    hard_mm = _make_mismatch("connector_housing", severity=1, hard=True)
    res = decide_with_review(
        qc_passed=True,
        mismatches=[hard_mm],
        image_score=0.1,
        tau=1.0,
        uncertainty=0.99,
        review_u=0.1,
        enabled=True,
    )
    assert res.verdict == "REJECT"
    assert "hard_or_sev0_mismatch" in res.reason


def test_soft_mismatch_rework_is_not_overridden() -> None:
    """Verify that REWORK caused by structural soft mismatches is preserved even with high uncertainty."""
    soft_mm = _make_mismatch("wire_position", severity=1, hard=False)
    res = decide_with_review(
        qc_passed=True,
        mismatches=[soft_mm],
        image_score=0.2,
        tau=1.0,
        uncertainty=0.9,
        review_u=0.5,
        enabled=True,
    )
    assert res.verdict == "REWORK"
    assert "soft_mismatch" in res.reason


def test_validate_result_contract_accepts_review_verdict() -> None:
    """Verify that validate_result_contract accepts a Result instance with verdict='REVIEW'."""
    review_result = Result(
        verdict="REVIEW",
        mismatches=[],
        image_score=1.2,
        anomaly_map=np.zeros((64, 64), dtype=np.float32),
        meta={"reason": "high_uncertainty"},
    )
    # Should validate without raising ValueError
    validate_result_contract(review_result)
