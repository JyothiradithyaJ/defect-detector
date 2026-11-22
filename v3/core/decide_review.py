"""Stage 4 decision wrapper routing uncertain borderline cases to REVIEW."""

from __future__ import annotations

from typing import Any

import numpy as np

from v3.core.contracts import Mismatch, Recipe
from v3.core.decide import DecisionOutcome, decide_verdict


def decide_with_review(
    qc_passed: bool,
    mismatches: list[Mismatch],
    image_score: float,
    tau: float,
    uncertainty: float = 0.0,
    review_u: float = 0.5,
    enabled: bool = True,
    anomaly_map: np.ndarray | None = None,
    recipe: Recipe | None = None,
    surface_pixel_threshold: float | None = None,
) -> DecisionOutcome:
    """Wrap decide_verdict to return REVIEW when score-rule outcome has high uncertainty.

    Rules:
    1. If enabled=False, return base decide_verdict outcome unchanged.
    2. RECAPTURE (QC failure) and hard REJECT (hard/sev-0 mismatches or non-reversible surface defects)
       are safety-critical and are NEVER overridden by uncertainty.
    3. If base verdict is PASS or REWORK triggered by the score rule (image_score > tau) and
       uncertainty > review_u, return verdict='REVIEW' with reason='high_uncertainty'.
    4. Otherwise, return base outcome unchanged.
    """
    base_outcome = decide_verdict(
        qc_passed=qc_passed,
        mismatches=mismatches,
        image_score=image_score,
        tau=tau,
        anomaly_map=anomaly_map,
        recipe=recipe,
        surface_pixel_threshold=surface_pixel_threshold,
    )

    if not enabled:
        return base_outcome

    # Safety-critical invariant: RECAPTURE and hard REJECT cannot be overridden
    if base_outcome.verdict in ("RECAPTURE", "REJECT"):
        return base_outcome

    u_val = float(uncertainty)
    thresh_val = float(review_u)

    # Check if verdict was PASS or REWORK derived from the continuous score rule
    is_score_rule = (
        base_outcome.verdict == "PASS"
        or base_outcome.reason.startswith("image_score_exceeded_tau")
    )

    if is_score_rule and u_val > thresh_val:
        return DecisionOutcome(
            verdict="REVIEW",
            rework_level=base_outcome.rework_level,
            reason="high_uncertainty",
        )

    return base_outcome
