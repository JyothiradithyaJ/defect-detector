"""Synthetic-only unit tests for v3.eval.final_report and v3.eval.final_report_stats."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from v3.eval.final_report import main, render_markdown
from v3.eval.final_report_stats import (
    IntegrityError,
    check_integrity,
    eval_conformal_and_percentile,
    eval_h3_error_prediction,
    eval_review_band,
    load_run,
    paired_bootstrap_auroc_delta,
)


def _write_synthetic_run(
    directory: Path,
    stem: str,
    meta: dict,
    labels: np.ndarray,
    dino: np.ndarray,
    clip: np.ndarray,
    fused: np.ndarray,
    paths: np.ndarray | None = None,
    calib_fused: np.ndarray | None = None,
    defect_types: np.ndarray | None = None,
) -> Path:
    """Write a synthetic .npz + .json sidecar pair for testing."""
    directory.mkdir(parents=True, exist_ok=True)
    npz_path = directory / f"{stem}.npz"
    arrays: dict[str, np.ndarray] = {
        "labels": labels,
        "paths": paths if paths is not None else np.array([f"img_{i}.png" for i in range(len(labels))]),
        "dino_scores": dino,
        "clip_scores": clip,
        "fused_scores": fused,
    }
    if calib_fused is not None:
        arrays["calib_fused_scores"] = calib_fused
    if defect_types is not None:
        arrays["defect_types"] = defect_types
    np.savez(npz_path, **arrays)
    (directory / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")
    return npz_path


def test_paired_bootstrap_ci_synthetic() -> None:
    """Verify paired bootstrap over images (seeds pooled, seed 0) on synthetic scores."""
    rng = np.random.default_rng(42)
    labels = np.array([0] * 60 + [1] * 60, dtype=np.int64)
    # Synthetic baseline vs improved scores across 2 seeds
    a_s0 = np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(0.8, 1.0, 60)])
    a_s1 = np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(0.85, 1.0, 60)])
    b_s0 = np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(2.2, 1.0, 60)])
    b_s1 = np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(2.3, 1.0, 60)])

    res1 = paired_bootstrap_auroc_delta(labels, [a_s0, a_s1], [b_s0, b_s1], n_boot=2000, seed=0)
    res2 = paired_bootstrap_auroc_delta(labels, [a_s0, a_s1], [b_s0, b_s1], n_boot=2000, seed=0)
    assert res1 == res2
    assert res1["delta"] > 0.10
    assert res1["ci_low"] > 0.0
    assert res1["ci_low"] <= res1["delta"] <= res1["ci_high"]


def test_conformal_threshold_frr_and_percentile_synthetic() -> None:
    """Verify conformal threshold, realised FRR, recall, error, and percentile baseline."""
    rng = np.random.default_rng(7)
    calib = rng.normal(0.0, 1.0, size=200)
    test_norm = rng.normal(0.0, 1.0, size=200)
    test_anom = rng.normal(3.0, 1.0, size=100)
    labels = np.array([0] * 200 + [1] * 100, dtype=np.int64)
    scores = np.concatenate([test_norm, test_anom])

    rows = eval_conformal_and_percentile(calib, labels, scores, alphas=(0.01, 0.02, 0.05, 0.10))
    assert [r["alpha"] for r in rows] == [0.01, 0.02, 0.05, 0.10]
    for r in rows:
        assert r["calibration_status"] in {"nominal met", "exceeds nominal"}
        assert r["conformal"]["threshold"] >= r["percentile"]["threshold"]
        assert 0.0 <= r["conformal"]["frr"] <= r["alpha"] + 0.05
        assert r["conformal"]["recall"] > 0.70
        assert 0.0 <= r["conformal"]["error"] <= 1.0

    # Insufficient calibration normals for alpha=0.01 (needs n >= 99)
    small_rows = eval_conformal_and_percentile(calib[:20], labels, scores, alphas=(0.01,))
    assert small_rows[0]["calibration_status"] == "insufficient_calibration_normals"
    assert small_rows[0]["conformal"]["threshold"] is None


def test_review_band_500_draw_abstention_synthetic() -> None:
    """Verify 10%/20% margin-based abstention beats 500-draw random abstention when errors cluster near tau."""
    tau = 0.5
    # Confident normals (0.1), uncertain errors near tau (0.48, 0.52), confident anomalies (0.9)
    labels = np.array([0] * 40 + [1] * 10 + [0] * 10 + [1] * 40, dtype=np.int64)
    scores = np.array([0.1] * 40 + [0.48] * 10 + [0.52] * 10 + [0.9] * 40, dtype=np.float64)

    res = eval_review_band(labels, scores, tau=tau, abstention_fracs=(0.10, 0.20), n_draws=500, seed=0)
    assert len(res) == 2
    assert res[0]["abstention_frac"] == 0.10 and res[0]["n_abstained"] == 10
    assert res[1]["abstention_frac"] == 0.20 and res[1]["n_abstained"] == 20
    # Removing the 20% near-tau samples eliminates all errors
    assert res[1]["margin_error"] == 0.0
    assert res[1]["error_reduction_vs_random"] > 0.10
    assert res[1]["ci_low"] > 0.0

    h3 = eval_h3_error_prediction(labels, scores, scores, scores, tau=tau)
    assert h3["margin_auroc"] == pytest.approx(1.0)


def test_integrity_failure_on_label_mismatch_and_invalid_sidecar_synthetic(tmp_path: Path) -> None:
    """Verify integrity check flags label/path mismatches, openai clip_source, mixed topk, and missing fields."""
    base_meta = {
        "dataset": "visa",
        "category": "pcb1",
        "seed": 0,
        "layers": [24],
        "ref_rot": "off",
        "topk_frac": 0.01,
        "clip_source": "laion2b_s34b_b79k_snapshot",
        "clip_weights_id": "test_wid",
        "git_commit": "fb54496",
        "config_hash": "deadbeef",
    }
    labels0 = np.array([0, 0, 1, 1], dtype=np.int64)
    labels1 = np.array([0, 1, 0, 1], dtype=np.int64)  # Mismatched labels!
    s = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)

    p0 = _write_synthetic_run(tmp_path, "pcb1_s0", base_meta, labels0, s, s, s)
    meta1 = dict(base_meta, seed=1, clip_source="openai", topk_frac=0.05)
    del meta1["config_hash"]
    p1 = _write_synthetic_run(tmp_path, "pcb1_s1", meta1, labels1, s, s, s)

    errors = check_integrity([load_run(p0), load_run(p1)])
    joined = "\n".join(errors)
    assert "Label mismatch" in joined
    assert "clip_source is 'openai'" in joined
    assert "Mixed topk_frac" in joined
    assert "config_hash" in joined

    with pytest.raises(IntegrityError):
        main(["--dirs", str(tmp_path), "--out", str(tmp_path / "R.md"), "--json", str(tmp_path / "r.json"), "--no-verify-clip"])


def test_end_to_end_synthetic_report_cli(tmp_path: Path) -> None:
    """Verify CLI generates all 8 markdown sections and JSON from synthetic sidecars."""
    runs_dir = tmp_path / "runs"
    inv_dir = tmp_path / "proxy_invalid"
    inv_dir.mkdir(parents=True)
    (inv_dir / "bad_run.npz").write_bytes(b"invalid")

    rng = np.random.default_rng(123)
    labels = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    base_norm = rng.normal(0.0, 0.5, 30)
    weak_anom = rng.normal(0.5, 0.5, 30)
    strong_anom = rng.normal(2.5, 0.5, 30)
    s_weak = np.concatenate([base_norm, weak_anom])
    s_strong = np.concatenate([base_norm, strong_anom])
    calib = rng.normal(0.0, 0.5, 100)

    for cat in ("pcb1", "pcb2", "pcb3", "pcb4"):
        for layers in ([24], [20, 24]):
            s = s_strong if layers == [20, 24] else s_weak
            _write_synthetic_run(
                runs_dir,
                f"{cat}_L{'_'.join(map(str, layers))}",
                {
                    "dataset": "visa", "category": cat, "seed": 0, "layers": layers,
                    "ref_rot": "off", "topk_frac": 0.01, "clip_source": "local_snapshot",
                    "clip_weights_id": "test_wid", "git_commit": "fb54496", "config_hash": "hash1",
                },
                labels, s, s_weak, s, calib_fused=calib,
            )

    out_md = tmp_path / "RESULTS_FINAL.md"
    out_json = tmp_path / "results_final.json"
    rc = main([
        "--dirs", str(runs_dir), "--invalid-dir", str(inv_dir),
        "--out", str(out_md), "--json", str(out_json),
        "--no-verify-clip", "--bootstrap-n", "200", "--review-draws", "100",
    ])
    assert rc == 0
    md = out_md.read_text(encoding="utf-8")
    for heading in (
        "## 1. Data Integrity", "## 2. VisA pcb1..4", "## 3. MVTec Dev Regression",
        "## 4. Rotation", "## 5. External Benchmarks", "## 6. Decision Layer",
        "## 7. Limits Table", "## 8. Criteria Summary", "## 9. Contribution of Each Part",
    ):
        assert heading in md
    assert "margin is distance from tau" in md
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["integrity"]["passed"] is True
    assert parsed["visa"]["m1_pass"] is True
    assert str(inv_dir / "bad_run.npz") in parsed["integrity"]["excluded_invalid"]


def test_hard_clip_gate_and_pre_fix_commit_rejected(tmp_path: Path) -> None:
    """Verify pre-CLIP-fix commits and clip_scores diffs >= 1e-3 fail integrity."""
    from v3.eval.final_report import build_report_data

    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    s = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    bad_clip = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    _write_synthetic_run(
        tmp_path,
        "pcb1_bad",
        {
            "dataset": "visa", "category": "pcb1", "seed": 0, "layers": [24],
            "ref_rot": "off", "topk_frac": 0.003, "clip_source": "local_snapshot",
            "clip_weights_id": "wid1", "git_commit": "9f98b26", "config_hash": "h1",
        },
        labels, s, bad_clip, s,
    )
    data = build_report_data(
        [tmp_path], verify_clip=True, clip_ref_dir=None,
        clip_cache_free_fn=lambda paths, key: s, n_boot=50, review_draws=20,
    )
    assert data["integrity"]["passed"] is False
    joined = "\n".join(data["integrity"]["errors"])
    assert "predates CLIP fix commit" in joined
    assert "CLIP score max diff" in joined
    assert len(data["integrity"]["files_read"]) == 0
