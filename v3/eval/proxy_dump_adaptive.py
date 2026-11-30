"""Adaptive proxy score dumper (Lane D / T10) implementing Section 0.2 contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from v3.core.adaptive_config import DEFAULT_ADAPTIVE_CONFIG_PATH, AdaptiveConfig, load_adaptive_config
from v3.core.adaptive_fusion import AdaptiveFuser, uncertainties_to_reliabilities
from v3.core.calibrate import LogisticCalibrator
from v3.core.fusion import BranchFuser
from v3.core.prompt_scoring import score_phrases
from v3.core.uncertain_calibration import UncertainCalibrator
from v3.core.uncertainty import UncertaintyScaler, augmentation_dispersion, branch_disagreement, prompt_dispersion

DEFAULT_PROXY_DIR = Path(r"D:\defect_cache\proxy")
DEFAULT_FROZEN_SETTINGS = Path(__file__).resolve().parents[1] / "config" / "frozen_settings.json"


@dataclass(frozen=True)
class ProxyScoreBundle:
    """Raw inputs produced by a backbone scorer for one (key, k, seed) run."""

    labels: np.ndarray  # (N,) int8
    types: np.ndarray  # (N,) U32
    dino_score: np.ndarray  # (N,) float64
    clip_score: np.ndarray  # (N,) float64
    stage_a_score: np.ndarray  # (N,) float64
    paths_sha256: np.ndarray  # (N,) U64
    calib_dino: np.ndarray  # (M,) float64
    calib_clip: np.ndarray  # (M,) float64
    ref_dino_loo: np.ndarray  # (R,) float64
    prompt_names: tuple[str, ...] = ()
    test_image_embs: np.ndarray | None = None  # (N, D)
    calib_image_embs: np.ndarray | None = None  # (M, D)
    normal_prompt_embs: np.ndarray | None = None  # (Nn, D)
    defect_prompt_embs: np.ndarray | None = None  # (P, D)
    test_aug_scores: np.ndarray | None = None  # (N, A)
    calib_aug_scores: np.ndarray | None = None  # (M, A)


class ProxyScorer(Protocol):
    """Protocol for base/stub scorers consumed by the proxy dumper."""

    def score_category(self, key: str, k: int, seed: int) -> ProxyScoreBundle:
        """Compute raw DINO/CLIP/Stage-A scores and optional embeddings for a category."""


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config_hash(config: AdaptiveConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def is_adaptive_enabled(config: AdaptiveConfig) -> bool:
    """Return True if any adaptive feature flag is enabled."""
    return any((
        config.per_prompt_scoring, config.uncertainty, config.adaptive_fusion,
        config.uncertainty_temperature, config.conformal_threshold, config.review_verdict,
    ))


def disable_all_flags(config: AdaptiveConfig) -> AdaptiveConfig:
    """Return a copy of AdaptiveConfig with all adaptive feature flags turned OFF."""
    return replace(
        config, per_prompt_scoring=False, uncertainty=False, adaptive_fusion=False,
        uncertainty_temperature=False, conformal_threshold=False, review_verdict=False,
    )


def compute_base_arrays(bundle: ProxyScoreBundle, base_fuser: BranchFuser) -> dict[str, np.ndarray]:
    """Compute Lane B primary arrays (identical when adaptive flags are OFF)."""
    n_test, n_calib = int(bundle.labels.shape[0]), int(bundle.calib_dino.shape[0])
    fused_score = np.array(
        [base_fuser.fuse_score(float(bundle.dino_score[i]), float(bundle.clip_score[i])) for i in range(n_test)],
        dtype=np.float64,
    )
    calib_fused = np.array(
        [base_fuser.fuse_score(float(bundle.calib_dino[j]), float(bundle.calib_clip[j])) for j in range(n_calib)],
        dtype=np.float64,
    )
    return {
        "labels": np.asarray(bundle.labels, dtype=np.int8),
        "types": np.asarray(bundle.types, dtype="U32"),
        "dino_score": np.asarray(bundle.dino_score, dtype=np.float64),
        "clip_score": np.asarray(bundle.clip_score, dtype=np.float64),
        "fused_score": fused_score,
        "stage_a_score": np.asarray(bundle.stage_a_score, dtype=np.float64),
        "paths_sha256": np.asarray(bundle.paths_sha256, dtype="U64"),
        "calib_dino": np.asarray(bundle.calib_dino, dtype=np.float64),
        "calib_clip": np.asarray(bundle.calib_clip, dtype=np.float64),
        "calib_fused": calib_fused,
        "ref_dino_loo": np.asarray(bundle.ref_dino_loo, dtype=np.float64),
    }


def _compute_prompt_matrix(
    image_embs: np.ndarray | None,
    normal_embs: np.ndarray | None,
    defect_embs: np.ndarray | None,
    n_samples: int,
    n_prompts: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    if image_embs is None or normal_embs is None or defect_embs is None or n_prompts == 0:
        return np.zeros((n_samples, n_prompts), dtype=np.float64), None
    per_prompt = np.zeros((n_samples, n_prompts), dtype=np.float64)
    pooled = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        res = score_phrases(image_embs[i], normal_embs, defect_embs)
        per_prompt[i] = res.p_defect_per_phrase
        pooled[i] = res.pooled_score
    return per_prompt, pooled


def _raw_uncertainties(
    dino_scores: np.ndarray,
    clip_scores: np.ndarray,
    per_prompt: np.ndarray,
    aug_scores: np.ndarray | None,
    base_fuser: BranchFuser,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(dino_scores.shape[0])
    p_disp = np.zeros(n, dtype=np.float64)
    a_disp = np.zeros(n, dtype=np.float64)
    disagree = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if per_prompt.shape[1] >= 1:
            p_disp[i] = prompt_dispersion(per_prompt[i])
        if aug_scores is not None and aug_scores.shape[1] >= 2:
            a_disp[i] = augmentation_dispersion(aug_scores[i])
        zd = base_fuser.dino_img_norm.transform_scalar(float(dino_scores[i]))
        zc = base_fuser.clip_img_norm.transform_scalar(float(clip_scores[i]))
        disagree[i] = branch_disagreement(zd, zc)
    return p_disp, a_disp, disagree


def compute_adaptive_arrays(
    bundle: ProxyScoreBundle,
    config: AdaptiveConfig,
    base_fuser: BranchFuser,
    base_calibrator: LogisticCalibrator,
    gamma: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute primary + adaptive arrays according to AdaptiveConfig flags."""
    arrays = compute_base_arrays(bundle, base_fuser)
    n_test = int(arrays["labels"].shape[0])
    n_calib = int(arrays["calib_dino"].shape[0])
    n_prompts = len(bundle.prompt_names)
    prompt_names_arr = np.asarray(bundle.prompt_names, dtype="U64")

    per_prompt = np.zeros((n_test, n_prompts), dtype=np.float64)
    calib_per_prompt = np.zeros((n_calib, n_prompts), dtype=np.float64)
    if config.per_prompt_scoring:
        per_prompt, pooled_test = _compute_prompt_matrix(
            bundle.test_image_embs, bundle.normal_prompt_embs, bundle.defect_prompt_embs, n_test, n_prompts
        )
        calib_per_prompt, pooled_calib = _compute_prompt_matrix(
            bundle.calib_image_embs, bundle.normal_prompt_embs, bundle.defect_prompt_embs, n_calib, n_prompts
        )
        if pooled_test is not None:
            arrays["clip_score"] = pooled_test
        if pooled_calib is not None:
            arrays["calib_clip"] = pooled_calib

    p_disp = np.zeros(n_test, dtype=np.float64)
    a_disp = np.zeros(n_test, dtype=np.float64)
    disagree = np.zeros(n_test, dtype=np.float64)
    u_combined = np.zeros(n_test, dtype=np.float64)
    u_scaled_p = np.zeros(n_test, dtype=np.float64)
    u_scaled_a = np.zeros(n_test, dtype=np.float64)
    u_scaled_d = np.zeros(n_test, dtype=np.float64)

    if config.uncertainty:
        c_p, c_a, c_d = _raw_uncertainties(
            arrays["calib_dino"], arrays["calib_clip"], calib_per_prompt, bundle.calib_aug_scores, base_fuser
        )
        p_disp, a_disp, disagree = _raw_uncertainties(
            arrays["dino_score"], arrays["clip_score"], per_prompt, bundle.test_aug_scores, base_fuser
        )
        scaler = UncertaintyScaler().fit({"prompt": c_p, "aug": c_a, "disagree": c_d})
        for i in range(n_test):
            scaled = scaler.transform({"prompt": p_disp[i], "aug": a_disp[i], "disagree": disagree[i]})
            assert isinstance(scaled, dict)
            u_scaled_p[i], u_scaled_a[i], u_scaled_d[i] = scaled["prompt"], scaled["aug"], scaled["disagree"]
            u_combined[i] = scaler.combine(scaled)

    w_d_eff = np.full(n_test, float(base_fuser.w_d), dtype=np.float64)
    w_c_eff = np.full(n_test, float(base_fuser.w_c), dtype=np.float64)
    if config.adaptive_fusion:
        afuser = AdaptiveFuser(base_fuser, config)
        fused = np.zeros(n_test, dtype=np.float64)
        for i in range(n_test):
            r_d, r_c = uncertainties_to_reliabilities(u_scaled_p[i], u_scaled_a[i], u_scaled_d[i])
            res = afuser.fuse_score(float(arrays["dino_score"][i]), float(arrays["clip_score"][i]), r_d=r_d, r_c=r_c)
            fused[i], w_d_eff[i], w_c_eff[i] = res.fused_score, res.w_d_eff, res.w_c_eff
        arrays["fused_score"] = fused

    ucal = UncertainCalibrator(base=base_calibrator, gamma=gamma if config.uncertainty_temperature else 0.0)
    t_eff = np.array(
        [ucal.effective_temperature(float(u_combined[i]) if config.uncertainty_temperature else 0.0) for i in range(n_test)],
        dtype=np.float64,
    )

    arrays.update({
        "prompt_disp": p_disp, "aug_disp": a_disp, "disagree": disagree,
        "w_d_eff": w_d_eff, "w_c_eff": w_c_eff, "t_eff": t_eff,
        "per_prompt": per_prompt, "prompt_names": prompt_names_arr,
    })
    return arrays


def dump_adaptive_scores(
    key: str, k: int, seed: int, bundle: ProxyScoreBundle, config: AdaptiveConfig,
    base_fuser: BranchFuser, base_calibrator: LogisticCalibrator,
    out_dir: Path = DEFAULT_PROXY_DIR, gamma: float = 0.0, commit: str = "unknown",
    frozen_settings_path: Path = DEFAULT_FROZEN_SETTINGS,
    protocol_path: Path = DEFAULT_ADAPTIVE_CONFIG_PATH,
) -> tuple[Path, Path]:
    """Compute and save compressed NPZ + JSON sidecar per Section 0.2 contract."""
    arrays = compute_adaptive_arrays(bundle, config, base_fuser, base_calibrator, gamma=gamma)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"scores_{key}_k{k}_s{seed}_adaptive.npz"
    json_path = npz_path.with_suffix(".json")
    np.savez_compressed(npz_path, **arrays)
    sidecar: dict[str, Any] = {
        "key": key, "k": int(k), "seed": int(seed), "commit": commit,
        "config_hash": _config_hash(config),
        "frozen_sha256": _sha256_file(frozen_settings_path),
        "protocol_sha256": _sha256_file(protocol_path),
        "n_test": int(arrays["labels"].shape[0]),
        "n_calib": int(arrays["calib_dino"].shape[0]),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "adaptive": is_adaptive_enabled(config),
    }
    json_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return npz_path, json_path


def _build_dry_run_bundle(key: str, k: int, seed: int) -> ProxyScoreBundle:
    rng = np.random.default_rng(seed)
    n_test, n_calib, n_prompts, dim, n_aug = 6, 4, 3, 8, 2
    return ProxyScoreBundle(
        labels=np.array([0, 0, 0, 1, 1, 1], dtype=np.int8),
        types=np.array(["good", "good", "good", "crack", "crack", "hole"], dtype="U32"),
        dino_score=rng.normal(0.5, 0.2, size=n_test).astype(np.float64),
        clip_score=rng.normal(0.2, 0.1, size=n_test).astype(np.float64),
        stage_a_score=rng.normal(0.1, 0.05, size=n_test).astype(np.float64),
        paths_sha256=np.array([hashlib.sha256(f"{key}_{i}".encode()).hexdigest() for i in range(n_test)], dtype="U64"),
        calib_dino=rng.normal(0.4, 0.1, size=n_calib).astype(np.float64),
        calib_clip=rng.normal(0.15, 0.05, size=n_calib).astype(np.float64),
        ref_dino_loo=rng.normal(0.4, 0.1, size=max(k, 2)).astype(np.float64),
        prompt_names=("surface scratch", "surface crack", "missing part"),
        test_image_embs=rng.normal(size=(n_test, dim)).astype(np.float64),
        calib_image_embs=rng.normal(size=(n_calib, dim)).astype(np.float64),
        normal_prompt_embs=rng.normal(size=(2, dim)).astype(np.float64),
        defect_prompt_embs=rng.normal(size=(n_prompts, dim)).astype(np.float64),
        test_aug_scores=rng.normal(0.5, 0.1, size=(n_test, n_aug)).astype(np.float64),
        calib_aug_scores=rng.normal(0.4, 0.05, size=(n_calib, n_aug)).astype(np.float64),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dump adaptive proxy scores (Section 0.2).")
    parser.add_argument("--key", required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adaptive-config", type=Path, default=DEFAULT_ADAPTIVE_CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROXY_DIR)
    parser.add_argument("--all-off", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cfg = disable_all_flags(load_adaptive_config(args.adaptive_config)) if args.all_off else load_adaptive_config(args.adaptive_config)
    if not args.dry_run:
        raise NotImplementedError("Live backbone scoring must be wired via ProxyScorer; use --dry-run for stub.")
    bundle = _build_dry_run_bundle(args.key, args.k, args.seed)
    fuser = BranchFuser(w_d=0.7, w_c=0.3)
    fuser.fit(bundle.calib_dino.tolist(), bundle.calib_clip.tolist())
    arrays = compute_adaptive_arrays(bundle, cfg, fuser, LogisticCalibrator())
    print(f"DRY-RUN OK key={args.key} adaptive={is_adaptive_enabled(cfg)} n_test={arrays['labels'].shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
