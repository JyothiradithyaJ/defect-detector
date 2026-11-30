"""Unit tests for v3.eval.proxy_analysis using synthetic arrays only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from v3.eval.proxy_analysis import (
    bootstrap_ci,
    conformal_tau,
    ece,
    load_scores,
    main,
    paired_bootstrap_diff,
    percentile_tau,
    realised_frr,
    review_band,
)


def test_conformal_tau_ranks_and_inf_safe() -> None:
    scores_19 = np.arange(1, 20, dtype=np.float64)
    # n=19 -> default alpha=0.05, k=ceil(20*0.95)=19 -> 19.0
    assert conformal_tau(scores_19) == 19.0

    scores_10 = np.arange(1, 11, dtype=np.float64)
    # n=10 -> default alpha=0.10, k=ceil(11*0.90)=10 -> 10.0
    assert conformal_tau(scores_10) == 10.0
    # n=10 with explicit alpha=0.05 -> k=ceil(11*0.95)=11 > 10 -> inf (no IndexError)
    assert math.isinf(conformal_tau(scores_10, alpha=0.05))
    assert math.isinf(conformal_tau(np.array([], dtype=np.float64)))


def test_percentile_tau_and_realised_frr() -> None:
    cal = np.linspace(0.0, 1.0, 21)
    tau_p = percentile_tau(cal, alpha=0.05)
    assert pytest.approx(tau_p, abs=1e-9) == 0.95
    normals = np.array([0.1, 0.2, 0.96, 0.99], dtype=np.float64)
    assert realised_frr(normals, tau_p) == pytest.approx(0.5)
    assert realised_frr(normals, float("inf")) == 0.0
    with pytest.raises(ValueError):
        realised_frr(np.array([]), 0.5)


def test_ece_values_and_validation() -> None:
    prob = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0, 0, 1, 1])
    assert ece(prob, y, bins=10) == pytest.approx(0.0)
    assert ece(np.array([1.0, 1.0]), np.array([0, 0]), bins=10) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ece(np.array([1.2, 0.5]), np.array([1, 0]))
    with pytest.raises(ValueError):
        ece(np.array([0.5]), np.array([0, 1]))


def test_bootstrap_ci_and_paired_diff_deterministic() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    s_a = np.concatenate([rng.normal(0.2, 0.1, 30), rng.normal(0.8, 0.1, 30)])
    s_b = np.concatenate([rng.normal(0.4, 0.2, 30), rng.normal(0.5, 0.2, 30)])

    fn_mean = lambda arr: float(np.mean(arr))
    c1 = bootstrap_ci(fn_mean, s_a, n=200, seed=0)
    c2 = bootstrap_ci(fn_mean, s_a, n=200, seed=0)
    assert c1 == c2
    assert c1[1] <= c1[0] <= c1[2]

    diff = paired_bootstrap_diff(
        lambda yy, a, _b: float(np.mean((a >= 0.5) == yy)),
        lambda yy, _a, b: float(np.mean((b >= 0.5) == yy)),
        y,
        s_a,
        s_b,
        n=200,
        seed=0,
    )
    assert diff[0] > 0.0
    assert diff[1] > 0.0


def test_review_band_abstains_closest_to_tau() -> None:
    tau = 0.5
    # Errors are right next to tau (0.49, 0.51); confident predictions are far from tau
    scores = np.array([0.1, 0.15, 0.49, 0.51, 0.85, 0.9, 0.2, 0.3, 0.7, 0.8])
    y = np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1])
    cov, err = review_band(scores, tau, y, q=0.20)
    assert cov == pytest.approx(0.8)
    assert err == pytest.approx(0.0)


def _write_synthetic_npz(
    path: Path,
    n_norm: int,
    types_def: list[tuple[str, int]],
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    n_def = sum(c for _, c in types_def)
    labels = np.array([0] * n_norm + [1] * n_def, dtype=np.int8)
    t_list = ["good"] * n_norm
    for t_name, cnt in types_def:
        t_list.extend([t_name] * cnt)
    types = np.array(t_list, dtype="U32")
    dino = np.concatenate([rng.normal(0.2, 0.08, n_norm), rng.normal(0.8, 0.08, n_def)])
    clip = np.concatenate([rng.normal(0.25, 0.1, n_norm), rng.normal(0.75, 0.1, n_def)])
    fused = 0.7 * dino + 0.3 * clip
    calib_fused = rng.normal(0.2, 0.08, 25)
    np.savez(
        path,
        labels=labels,
        types=types,
        dino_score=dino,
        clip_score=clip,
        fused_score=fused,
        stage_a_score=dino,
        paths_sha256=np.array([f"h{i}" for i in range(n_norm + n_def)], dtype="U64"),
        calib_dino=calib_fused,
        calib_clip=calib_fused,
        calib_fused=calib_fused,
        ref_dino_loo=rng.normal(0.2, 0.05, 4),
    )
    path.with_suffix(".json").write_text(json.dumps({"seed": seed}), encoding="utf-8")


def test_load_scores_and_cli_tables(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_synthetic_npz(tmp_path / "scores_visa_pcb1_k4_s0.npz", 30, [("defect", 30)], seed=1)
    _write_synthetic_npz(tmp_path / "scores_visa_pcb1_k8_s0.npz", 30, [("defect", 30)], seed=2)
    _write_synthetic_npz(
        tmp_path / "scores_loco_sc_k4_s0.npz",
        30,
        [("logical", 25), ("structural", 25)],
        seed=3,
    )
    _write_synthetic_npz(
        tmp_path / "scores_autovi_ew_k4_s0.npz",
        30,
        [("fastening", 25), ("blue_hoop", 5)],
        seed=4,
    )

    loaded = load_scores(tmp_path / "scores_visa_pcb1_k4_s0.npz")
    assert loaded["meta"]["seed"] == 1
    assert loaded["labels"].dtype == np.int8

    main(["--dir", str(tmp_path), "--k", "4", "--seed", "0"])
    out = capsys.readouterr().out
    assert "H1:" in out
    assert "H2:" in out
    assert "H3:" in out
    assert "H5:" in out
    assert "H6:" in out
    assert "<20 examples" in out
    assert "blue_hoop (n=5)" in out
