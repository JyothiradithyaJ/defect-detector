"""Unit tests for v3.eval.proxy_dump_adaptive (Lane D / T10)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from v3.core.adaptive_config import AdaptiveConfig
from v3.core.calibrate import LogisticCalibrator
from v3.core.fusion import BranchFuser
from v3.eval.proxy_dump_adaptive import (
    ProxyScoreBundle,
    compute_base_arrays,
    disable_all_flags,
    dump_adaptive_scores,
    main,
)

PRIMARY_KEYS = (
    "labels",
    "types",
    "dino_score",
    "clip_score",
    "fused_score",
    "stage_a_score",
    "paths_sha256",
    "calib_dino",
    "calib_clip",
    "calib_fused",
    "ref_dino_loo",
)

ADAPTIVE_KEYS = (
    "prompt_disp",
    "aug_disp",
    "disagree",
    "w_d_eff",
    "w_c_eff",
    "t_eff",
    "per_prompt",
    "prompt_names",
)

SIDECAR_KEYS = {
    "key",
    "k",
    "seed",
    "commit",
    "config_hash",
    "frozen_sha256",
    "protocol_sha256",
    "n_test",
    "n_calib",
    "created_utc",
    "adaptive",
}


class StubProxyScorer:
    """Deterministic stub scorer producing L2-normalised embeddings and scores."""

    def score_category(self, key: str, k: int, seed: int) -> ProxyScoreBundle:
        rng = np.random.default_rng(seed)
        n_test, n_calib, n_prompts, dim, n_aug = 8, 5, 4, 16, 3

        def _norm_rows(arr: np.ndarray) -> np.ndarray:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return arr / np.maximum(norms, 1e-8)

        return ProxyScoreBundle(
            labels=np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8),
            types=np.array(["good"] * 4 + ["crack", "crack", "scratch", "hole"], dtype="U32"),
            dino_score=rng.normal(0.6, 0.25, size=n_test).astype(np.float64),
            clip_score=rng.normal(0.3, 0.15, size=n_test).astype(np.float64),
            stage_a_score=rng.normal(0.1, 0.05, size=n_test).astype(np.float64),
            paths_sha256=np.array(
                [hashlib.sha256(f"{key}_{seed}_{i}".encode()).hexdigest() for i in range(n_test)],
                dtype="U64",
            ),
            calib_dino=rng.normal(0.4, 0.1, size=n_calib).astype(np.float64),
            calib_clip=rng.normal(0.2, 0.05, size=n_calib).astype(np.float64),
            ref_dino_loo=rng.normal(0.4, 0.1, size=k).astype(np.float64),
            prompt_names=("crack", "scratch", "dent", "hole"),
            test_image_embs=_norm_rows(rng.normal(size=(n_test, dim)).astype(np.float64)),
            calib_image_embs=_norm_rows(rng.normal(size=(n_calib, dim)).astype(np.float64)),
            normal_prompt_embs=_norm_rows(rng.normal(size=(2, dim)).astype(np.float64)),
            defect_prompt_embs=_norm_rows(rng.normal(size=(n_prompts, dim)).astype(np.float64)),
            test_aug_scores=rng.normal(0.6, 0.1, size=(n_test, n_aug)).astype(np.float64),
            calib_aug_scores=rng.normal(0.4, 0.05, size=(n_calib, n_aug)).astype(np.float64),
        )


def _make_fuser_and_calibrator(bundle: ProxyScoreBundle) -> tuple[BranchFuser, LogisticCalibrator]:
    fuser = BranchFuser(w_d=0.7, w_c=0.3)
    fuser.fit(bundle.calib_dino.tolist(), bundle.calib_clip.tolist())
    cal = LogisticCalibrator(temperature=1.1, bias=-1.0, is_calibrated=True)
    return fuser, cal


def test_flags_off_matches_lane_b_identically(tmp_path: Path) -> None:
    bundle = StubProxyScorer().score_category("mvtec_bottle", k=4, seed=0)
    fuser, cal = _make_fuser_and_calibrator(bundle)
    expected_base = compute_base_arrays(bundle, fuser)

    cfg_off = AdaptiveConfig()
    npz_path, json_path = dump_adaptive_scores(
        key="mvtec_bottle",
        k=4,
        seed=0,
        bundle=bundle,
        config=cfg_off,
        base_fuser=fuser,
        base_calibrator=cal,
        out_dir=tmp_path,
    )

    assert npz_path.name == "scores_mvtec_bottle_k4_s0_adaptive.npz"
    assert json_path.name == "scores_mvtec_bottle_k4_s0_adaptive.json"

    with np.load(npz_path) as data:
        for k_name in PRIMARY_KEYS:
            assert k_name in data
            assert np.array_equal(data[k_name], expected_base[k_name]), f"Mismatch on {k_name}"
        assert data["labels"].dtype == np.int8
        assert data["dino_score"].dtype == np.float64

    sidecar = json.loads(json_path.read_text(encoding="utf-8"))
    assert SIDECAR_KEYS.issubset(sidecar.keys())
    assert sidecar["adaptive"] is False
    assert sidecar["n_test"] == 8
    assert sidecar["n_calib"] == 5


def test_flags_on_produces_finite_adaptive_arrays(tmp_path: Path) -> None:
    bundle = StubProxyScorer().score_category("mvtec_cable", k=4, seed=1)
    fuser, cal = _make_fuser_and_calibrator(bundle)

    cfg_on = AdaptiveConfig(
        per_prompt_scoring=True,
        uncertainty=True,
        adaptive_fusion=True,
        uncertainty_temperature=True,
        conformal_threshold=True,
        review_verdict=True,
        seed=1,
    )
    npz_path, json_path = dump_adaptive_scores(
        key="mvtec_cable",
        k=4,
        seed=1,
        bundle=bundle,
        config=cfg_on,
        base_fuser=fuser,
        base_calibrator=cal,
        out_dir=tmp_path,
        gamma=0.5,
        commit="abc1234",
    )

    n_test, n_prompts = 8, 4
    with np.load(npz_path) as data:
        for k_name in PRIMARY_KEYS + ADAPTIVE_KEYS:
            assert k_name in data
        for k_1d in ("prompt_disp", "aug_disp", "disagree", "w_d_eff", "w_c_eff", "t_eff"):
            arr = data[k_1d]
            assert arr.shape == (n_test,)
            assert arr.dtype == np.float64
            assert np.all(np.isfinite(arr))
        assert data["per_prompt"].shape == (n_test, n_prompts)
        assert data["per_prompt"].dtype == np.float64
        assert np.all(np.isfinite(data["per_prompt"]))
        assert data["prompt_names"].shape == (n_prompts,)
        assert np.allclose(data["w_d_eff"] + data["w_c_eff"], 1.0)
        assert np.all(data["t_eff"] >= cal.temperature)

    sidecar = json.loads(json_path.read_text(encoding="utf-8"))
    assert sidecar["adaptive"] is True
    assert sidecar["commit"] == "abc1234"


def test_disable_all_flags_and_cli_dry_run() -> None:
    cfg_on = AdaptiveConfig(per_prompt_scoring=True, uncertainty=True, adaptive_fusion=True)
    cfg_off = disable_all_flags(cfg_on)
    assert cfg_off == AdaptiveConfig()
    assert main(["--key", "mvtec_bottle", "--k", "4", "--seed", "0", "--all-off", "--dry-run"]) == 0
