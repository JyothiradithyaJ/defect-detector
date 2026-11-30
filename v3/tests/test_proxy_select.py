"""Synthetic unit tests for v3.eval.proxy_select (Amendment A1 & fixed H2/H3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from v3.core.qc import compute_robust_median_mad
from v3.eval.proxy_analysis import conformal_tau
from v3.eval.proxy_select import (
    BASELINE_VARIANT,
    VARIANT_GRID,
    VISA_BOARDS,
    Variant,
    check_baseline_gate,
    evaluate_all_variants,
    h2_margin_vs_random,
    h3_error_auroc,
    loo_select_visa,
    main,
    score_variant,
    select_global_variant,
)


def _make_synthetic_entry(
    seed: int,
    n_norm: int = 30,
    n_def: int = 30,
    n_cal: int = 25,
    top16_signal: float = 0.0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.array([0] * n_norm + [1] * n_def, dtype=np.int8)

    def _top64(n: int, base: float, boost_16: float = 0.0) -> np.ndarray:
        arr = np.sort(rng.normal(base, 0.05, size=(n, 64)), axis=1)[:, ::-1].copy()
        if boost_16 != 0.0:
            arr[:, :16] += boost_16
            arr = np.sort(arr, axis=1)[:, ::-1]
        return arr

    dino_top64 = np.vstack([_top64(n_norm, 0.2), _top64(n_def, 0.7, top16_signal)])
    cal_top64 = _top64(n_cal, 0.2)
    ref_top64 = _top64(4, 0.2)
    pos_dino_top64 = np.vstack([_top64(n_norm, 0.15), _top64(n_def, 0.85, top16_signal)])
    pos_cal_top64 = _top64(n_cal, 0.15)
    pos_ref_top64 = _top64(4, 0.15)

    clip_score = np.concatenate([rng.normal(0.2, 0.05, n_norm), rng.normal(0.7, 0.05, n_def)])
    calib_clip = rng.normal(0.2, 0.05, n_cal)

    raw_dino = np.mean(dino_top64[:, :2], axis=1)
    med_d, mad_d = compute_robust_median_mad(np.mean(ref_top64[:, :2], axis=1), min_mad=1e-3)
    med_c, mad_c = compute_robust_median_mad(calib_clip, min_mad=1e-3)
    z_dino = (raw_dino - med_d) / mad_d
    z_clip = (clip_score - med_c) / mad_c
    fused = 0.7 * z_dino + 0.3 * z_clip
    calib_fused = 0.7 * ((np.mean(cal_top64[:, :2], axis=1) - med_d) / mad_d) + 0.3 * (
        (calib_clip - med_c) / mad_c
    )

    return {
        "labels": labels,
        "dino_top64": dino_top64,
        "calib_dino_top64": cal_top64,
        "ref_dino_loo_top64": ref_top64,
        "pos_dino_top64": pos_dino_top64,
        "pos_calib_dino_top64": pos_cal_top64,
        "pos_ref_dino_loo_top64": pos_ref_top64,
        "clip_score": clip_score,
        "calib_clip": calib_clip,
        "dino_score": raw_dino,
        "fused_score": fused,
        "calib_fused": calib_fused,
    }


def test_baseline_gate_pass_and_fail() -> None:
    entry = _make_synthetic_entry(seed=10)
    ds = {("visa_pcb1", 0): {"knn_global": entry}}
    check_baseline_gate(ds, tol=1e-9)

    bad_entry = dict(entry)
    bad_entry["fused_score"] = entry["fused_score"] + 1e-6
    with pytest.raises(AssertionError, match="Baseline gate failed"):
        check_baseline_gate({("visa_pcb1", 0): {"knn_global": bad_entry}}, tol=1e-9)

    bad_dino = dict(entry)
    bad_dino["dino_score"] = entry["dino_score"] + 1e-5
    with pytest.raises(AssertionError, match="Baseline gate failed"):
        check_baseline_gate({("visa_pcb1", 0): {"knn_global": bad_dino}}, tol=1e-9)


def test_all_16_variants_and_k_patch_mapping() -> None:
    assert len(VARIANT_GRID) == 16
    assert BASELINE_VARIANT in VARIANT_GRID

    entry = _make_synthetic_entry(seed=11)
    for var in VARIANT_GRID:
        raw_d, fused, cal_f = score_variant(entry, var)
        assert raw_d.shape == (60,)
        assert fused.shape == (60,)
        assert cal_f.shape == (25,)
        assert np.all(np.isfinite(fused))

    # Check fallback when calib_clip is absent in ref4 mode
    no_clip_cal = {k: v for k, v in entry.items() if k != "calib_clip"}
    _, fused_raw_clip, _ = score_variant(no_clip_cal, Variant(0.01, "knn_global", "ref4"))
    assert np.all(np.isfinite(fused_raw_clip))


def test_loo_selection_and_cli_transfer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    keys = list(VISA_BOARDS) + ["loco_sc", "autovi_ew"]
    for i, key in enumerate(keys):
        for s in (0, 1, 2):
            entry = _make_synthetic_entry(seed=100 * i + s, top16_signal=0.3)
            np.savez(tmp_path / f"scores_{key}_k4_s{s}.npz", **entry)

    main(["--dir", str(tmp_path), "--k", "4", "--seeds", "0", "1", "2", "--n-boot", "100"])
    out = capsys.readouterr().out
    assert "Baseline-equality gate: PASSED" in out
    for key in keys:
        assert f"### {key} (All 16 Variants)" in out
    assert "### VisA LOO Selection" in out
    assert "Global VisA variant:" in out
    assert "Frozen transfer `loco_sc`" in out
    assert "Frozen transfer `autovi_ew`" in out
    assert "Fixed H2 (500-draw random)" in out

    # Also verify loo_select_visa and select_global_variant directly
    ds = {
        (k, s): {"knn_global": _make_synthetic_entry(seed=200 + idx * 10 + s)}
        for idx, k in enumerate(VISA_BOARDS)
        for s in (0, 1, 2)
    }
    res = evaluate_all_variants(ds, VISA_BOARDS, seeds=(0, 1, 2), n_boot=50)
    folds = loo_select_visa(res)
    assert len(folds) == 4
    assert {f["held_out"] for f in folds} == set(VISA_BOARDS)
    gvar = select_global_variant(res)
    assert gvar in VARIANT_GRID


def test_h2_margin_vs_random_500_draws() -> None:
    tau = 0.5
    # Errors are clustered right near tau (0.48, 0.52); far predictions are correct
    scores = np.array(
        [0.05, 0.1, 0.15, 0.2, 0.25, 0.48, 0.52, 0.75, 0.8, 0.85, 0.9, 0.95],
        dtype=np.float64,
    )
    labels = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    res1 = h2_margin_vs_random(labels, scores, tau, q=0.20, n_draws=500, seed=0)
    res2 = h2_margin_vs_random(labels, scores, tau, q=0.20, n_draws=500, seed=0)
    assert res1 == res2
    assert res1["err_margin"] == pytest.approx(0.0)
    assert res1["err_random_mean"] > 0.0
    assert res1["diff_mean"] > 0.0


def test_h3_error_prediction_auroc() -> None:
    calib_fused = np.linspace(0.0, 0.5, 25)
    tau = conformal_tau(calib_fused)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1], dtype=np.int64)
    # 2 errors at indices 8 (FP: score >= tau, label=0) and 9 (FN: score < tau, label=1)
    fused = np.array([0.1, 0.1, 0.2, 0.2, 0.8, 0.9, 0.8, 0.9, tau + 0.1, tau - 0.1])
    disagree = np.array([0.1, 0.1, 0.2, 0.15, 0.1, 0.2, 0.15, 0.1, 0.95, 0.90])
    est, lo, hi = h3_error_auroc(labels, fused, calib_fused, disagree, n_boot=100, seed=0)
    assert est == pytest.approx(1.0)
    assert lo <= est <= hi

    # Zero errors -> single class -> (nan, nan, nan)
    perfect_fused = np.where(labels == 1, tau + 0.2, tau - 0.2)
    est_p, lo_p, hi_p = h3_error_auroc(labels, perfect_fused, calib_fused, disagree, n_boot=50)
    assert np.isnan(est_p) and np.isnan(lo_p) and np.isnan(hi_p)
