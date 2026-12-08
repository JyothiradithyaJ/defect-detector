"""Unit tests for server.app recommendation schema validation and privacy guard."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from server.app import (
    get_recommendation,
    load_checklist,
    rules_fallback_recommendation,
    validate_recommendation,
)


def test_validate_recommendation_rejects_off_list_candidate() -> None:
    allowed = load_checklist()
    valid = {
        "summary": "High score near connector region.",
        "issue_candidates": [allowed[0]],
        "check_steps": ["Inspect top-left corner."],
        "urgency": "high",
    }
    res = validate_recommendation(valid, allowed)
    assert res["issue_candidates"] == [allowed[0]]

    bad = {**valid, "issue_candidates": ["invented_defect_not_in_checklist"]}
    with pytest.raises(ValueError, match="Off-list issue_candidates"):
        validate_recommendation(bad, allowed)


def test_privacy_guard_refuses_non_visa_unless_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_ALLOW_PRIVATE", "0")
    meta = {"trace_id": "loco_001", "dataset": "loco_sc", "verdict": "REVIEW", "tau": 1.37, "scores": {"fused": 1.35}}
    with pytest.raises(HTTPException) as exc:
        get_recommendation(meta, None, use_cache=False)
    assert exc.value.status_code == 403

    rec = rules_fallback_recommendation({"dataset": "visa_pcb4", "verdict": "REVIEW", "tau": 2.21, "scores": {"fused": 2.20}})
    assert rec["source"] == "rules_fallback"
    assert "AI suggestion, verify visually" in rec["disclaimer"]
