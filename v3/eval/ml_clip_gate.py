"""Verified CLIP loader (via features.py + Phase2Scorer) and CLIP-only AUROC gate."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from v3.config import DEFAULT_CONFIG_PATH, load_v3_config
from v3.core.defect.knn import GlobalKNNScorer
from v3.core.dino_multilayer import MultiLayerDINOExtractor
from v3.core.features import CLIPFeatureExtractor
from v3.eval.metrics import image_auroc
from v3.eval.phase2_engine import Phase2Scorer
from v3.eval.proxy_datasets import (
    KEYS as PROXY_KEYS,
    load_dataset,
    sample_references_and_calibration,
    sha256_file,
    to_step5_samples,
)
from v3.eval.splits import DatasetSample, discover_mvtec_samples
from v3.eval.step3_cache_dino import discover_train_normals

_WEIGHTS_ID_CACHE: dict[str, str] = {}

ROUND2_CLIP_TARGETS: dict[str, float] = {
    "visa_pcb1": 0.6662,
    "visa_pcb2": 0.7523,
    "visa_pcb3": 0.6911,
    "visa_pcb4": 0.8831,
    "loco_sc": 0.5676,
    "autovi_ew": 0.4515,
    "screw": 0.8918,
}

GATE_TARGETS: dict[str, dict[str, float]] = {
    "clip": {
        # VisA CLIP-only (tol=1e-3): seed 0, round-2 verified dumps
        "visa_pcb1": 0.6662,
        "visa_pcb3": 0.6911,
        "visa_pcb4": 0.8831,
        # MVTec CLIP-only (tol=1e-3): phase_5_compare.csv clip_only_img_auroc
        "bottle": 0.9079,
        "screw": 0.8918,
    },
    "dino": {
        # MVTec DINO-only (layers=(24,), topk_frac=0.001, ref_rot='off', k=4, seed=0, tol=1e-3):
        # phase_5_compare.csv dino_only_img_auroc
        "bottle": 0.9952,
        "screw": 0.7883,
    },
}


class _NoPretrainedWeightsHandler(logging.Handler):
    """Fail hard if open_clip logs that no pretrained weights were loaded."""

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        if "no pretrained weights loaded" in msg.lower():
            raise RuntimeError(f"CLIP pretrained weights failed to load: {msg}")


def build_verified_clip_scorer(
    device: str | None = None,
    cache_dir: Path | None = None,
) -> Phase2Scorer:
    """Build Phase2Scorer using repo's CLIPFeatureExtractor with strict local-weights check."""
    cfg = load_v3_config(DEFAULT_CONFIG_PATH)
    ext = CLIPFeatureExtractor(
        backbone_id="clip_l14_336",
        device=device,
        precision=str(cfg.raw.get("precision", "fp16")),
        cache_dir=cache_dir or cfg.cache_dir,
        lazy_load=True,
    )
    ckpt = Path(str(ext.pretrained_source))
    if not ckpt.is_file():
        raise RuntimeError(
            f"Local CLIP checkpoint not found (pretrained_source={ext.pretrained_source!r}). "
            "Refusing random initialization."
        )

    orig_ensure = ext._ensure_model_loaded

    def _guarded_ensure() -> None:
        root_logger = logging.getLogger()
        handler = _NoPretrainedWeightsHandler()
        root_logger.addHandler(handler)
        try:
            orig_ensure()
        finally:
            root_logger.removeHandler(handler)

    ext._ensure_model_loaded = _guarded_ensure  # type: ignore[method-assign]
    return Phase2Scorer(
        extractor=ext,
        vocabulary_mode="domain_generic",
        polarity_mode="intermediate_inverted",
    )


def _load_gate_samples(key: str, data_root: str, loader_fn: Any) -> list[Any]:
    if loader_fn is load_dataset and key not in PROXY_KEYS:
        return discover_mvtec_samples(Path(data_root) / "mvtec_ad", categories=[key])
    raw_test = list(loader_fn(key, data_root, 4, 0).test)
    if raw_test and (hasattr(raw_test[0], "image_id") or hasattr(raw_test[0], "sample_id")):
        return raw_test
    return to_step5_samples(raw_test)


def run_clip_gate(
    clip_scorer: Any,
    data_root: str = "D:/data",
    tol: float = 1e-3,
    loader_fn: Any = load_dataset,
    keys: tuple[str, ...] = ("visa_pcb1", "visa_pcb3", "visa_pcb4"),
) -> dict[str, float]:
    """Verify CLIP-only AUROC reproduces frozen targets within tolerance."""
    results: dict[str, float] = {}
    clip_targets = GATE_TARGETS["clip"]
    for key in keys:
        expected = clip_targets[key]
        samples = _load_gate_samples(key, data_root, loader_fn)
        labels = np.array([1 if s.label else 0 for s in samples], dtype=int)
        scores = np.array(
            [
                float(clip_scorer.score_sample(s, metric_max_side=256, need_heatmap=False)[0])
                for s in samples
            ],
            dtype=np.float32,
        )
        auc = float(image_auroc(labels, scores))
        diff = abs(auc - expected)
        status = "PASS" if diff <= tol else "FAIL"
        print(f"[CLIP GATE {status}] {key}: auroc={auc:.4f} (expected {expected:.4f}, diff={diff:.5f})")
        if diff > tol:
            raise AssertionError(
                f"CLIP gate failed on {key}: got {auc:.4f}, expected {expected:.4f} (diff={diff:.5f} > {tol})"
            )
        results[key] = auc
    return results


def run_mvtec_gate(
    clip_scorer: Any = None,
    dino_extractor: MultiLayerDINOExtractor | None = None,
    data_root: str = "D:/data",
    device: str = "cuda",
    tol: float = 1e-3,
    keys: tuple[str, ...] = ("bottle", "screw"),
) -> dict[str, dict[str, float]]:
    """Verify BOTH CLIP-only and DINO-only raw AUROC on MVTec gate categories."""
    clip_sc = clip_scorer or build_verified_clip_scorer(device=device)
    clip_res = run_clip_gate(clip_sc, data_root=data_root, tol=tol, keys=keys)

    ext = dino_extractor or MultiLayerDINOExtractor(layers=(24,), device=device)
    mvtec_root = Path(data_root) / "mvtec_ad"
    dino_targets = GATE_TARGETS["dino"]
    dino_res: dict[str, float] = {}
    for key in keys:
        expected = dino_targets[key]
        pool = discover_train_normals(mvtec_root, key, max_refs=32)
        refs, _ = sample_references_and_calibration(pool, k=4, ref_seed=0, cal_seed=42)
        samples = discover_mvtec_samples(mvtec_root, categories=[key])
        scorer = GlobalKNNScorer(agg_radius=1, topk_frac=0.001)
        scorer.fit_features([ext.get_features(p)[24] for p in refs])
        labels = np.array([1 if s.label else 0 for s in samples], dtype=int)
        scores = np.array(
            [scorer.score_patch_grid(ext.get_features(s.image_path)[24].patch_tokens)[0] for s in samples],
            dtype=np.float32,
        )
        auc = float(image_auroc(labels, scores))
        diff = abs(auc - expected)
        status = "PASS" if diff <= tol else "FAIL"
        print(f"[MVTEC DINO GATE {status}] {key}: auroc={auc:.4f} (expected {expected:.4f}, diff={diff:.5f})")
        if diff > tol:
            raise AssertionError(
                f"MVTec DINO gate failed on {key}: got {auc:.4f}, expected {expected:.4f} (diff={diff:.5f} > {tol})"
            )
        dino_res[key] = auc
    return {"clip": clip_res, "dino": dino_res}


def run_clip_verify(
    data_root: str = "D:/data",
    proxy_dir: Path = Path("D:/defect_cache/proxy"),
    device: str | None = None,
    keys: tuple[str, ...] = ("visa_pcb1", "visa_pcb3"),
) -> None:
    """Bypass visual_embeddings cache and compare 20-image CLIP scores against T9 and Round-2 dumps."""
    from PIL import Image
    from scipy.stats import spearmanr
    from v3.core.features import CachedVisualFeatures

    clip_sc = build_verified_clip_scorer(device=device)
    ext = clip_sc.extractor
    ext._ensure_model_loaded()

    first_name, first_param = next(ext.model.visual.named_parameters())
    w_std = float(first_param.detach().float().std().item())
    print(f"[CLIP MODEL] pretrained_source={ext.pretrained_source} | no_pretrained_warning=False | early_tensor={first_name} std={w_std:.6f}")

    def _nocache_get_features(image_path: Path) -> CachedVisualFeatures:
        with Image.open(image_path) as img:
            orig = img.convert("RGB")
            flip = orig.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            g, p, f = ext._extract_visual_features_raw(orig)
            gf, pf, ff = ext._extract_visual_features_raw(flip)
        grid, dim = ext.spec["patch_grid"], ext.spec["embedding_dim"]
        dt = np.float16 if ext.precision == "fp16" else np.float32
        return CachedVisualFeatures(
            global_embedding=g.squeeze(0).float().cpu().numpy().astype(dt).astype(np.float32),
            global_embedding_flipped=gf.squeeze(0).float().cpu().numpy().astype(dt).astype(np.float32),
            patch_embeddings=p.squeeze(0).reshape(grid, grid, dim).float().cpu().numpy().astype(dt).astype(np.float32),
            patch_embeddings_flipped=pf.squeeze(0).reshape(grid, grid, dim).float().cpu().numpy().astype(dt).astype(np.float32),
            final_patch_tokens=f.squeeze(0).reshape(grid, grid, dim).float().cpu().numpy().astype(dt).astype(np.float32),
            final_patch_tokens_flipped=ff.squeeze(0).reshape(grid, grid, dim).float().cpu().numpy().astype(dt).astype(np.float32),
        )

    ext.get_features = _nocache_get_features  # type: ignore[method-assign]

    for key in keys:
        split = load_dataset(key, data_root, 4, 0)
        samples = to_step5_samples(list(split.test))
        norm_idx = [i for i, s in enumerate(samples) if s.label == 0][:10]
        anom_idx = [i for i, s in enumerate(samples) if s.label == 1][:10]
        sel_idx = norm_idx + anom_idx

        t9_path = proxy_dir / f"scores_{key}_k4_s0.npz"
        r2_path = proxy_dir / f"scores_{key}_k4_s0_scorer-knn_global.npz"
        t9 = np.load(t9_path)["clip_score"] if t9_path.is_file() else None
        r2 = np.load(r2_path)["clip_score"]
        cf_scores = np.array([float(clip_sc.score_sample(samples[i], metric_max_side=256, need_heatmap=False)[0]) for i in sel_idx], dtype=np.float64)
        t9_sel = t9[sel_idx].astype(np.float64) if t9 is not None else None
        r2_sel = r2[sel_idx].astype(np.float64)

        print(f"\n=== {key} (20 images: 10 normal + 10 anomalous, cache bypassed) ===")
        print(f"{'idx':>5} | {'lbl':>3} | {'cache_free':>10} | {'T9_orig':>10} | {'round2':>10}")
        for idx, cf, v_r2, j in zip(sel_idx, cf_scores, r2_sel, range(len(sel_idx))):
            t9_str = f"{t9_sel[j]:10.6f}" if t9_sel is not None else f"{'N/A':>10}"
            print(f"{idx:5d} | {samples[idx].label:3d} | {cf:10.6f} | {t9_str} | {v_r2:10.6f}")

        rho_r2 = float(spearmanr(cf_scores, r2_sel).statistic)
        max_r2 = float(np.max(np.abs(cf_scores - r2_sel)))
        if t9_sel is not None:
            rho_t9 = float(spearmanr(cf_scores, t9_sel).statistic)
            max_t9 = float(np.max(np.abs(cf_scores - t9_sel)))
            print(f"Spearman vs T9_orig={rho_t9:.6f} (max|diff|={max_t9:.3e}) | vs round2={rho_r2:.6f} (max|diff|={max_r2:.3e})")
            agree = "both (T9 & round-2)" if (max_t9 < 1e-3 and max_r2 < 1e-3) else ("T9 original" if max_t9 < 1e-3 else ("round-2" if max_r2 < 1e-3 else "neither"))
        else:
            print(f"T9_orig=missing | Spearman vs round2={rho_r2:.6f} (max|diff|={max_r2:.3e})")
            agree = "round-2" if max_r2 < 1e-3 else "neither"
        print(f"CONCLUSION ({key}): cache-free scores agree with {agree}.")


def compute_clip_weights_id(clip_scorer: Any) -> str:
    """Return a deterministic weights identifier for the loaded CLIP checkpoint."""
    src = str(getattr(getattr(clip_scorer, "extractor", None), "pretrained_source", "none"))
    if src in _WEIGHTS_ID_CACHE:
        return _WEIGHTS_ID_CACHE[src]
    p = Path(src)
    wid = f"{p.name}:{sha256_file(p)[:12]}" if p.is_file() else src
    _WEIGHTS_ID_CACHE[src] = wid
    return wid


def reference_sample_category(image_path: Path, fallback_key: str) -> str:
    """Match Path A (_load_gate_samples): to_step5_samples for PROXY_KEYS, category name for MVTec."""
    if fallback_key in PROXY_KEYS:
        return image_path.parent.parent.name or fallback_key
    return fallback_key


def _score_paths_cache_free_impl(
    paths: list[Path],
    key: str,
    use_reference_category: bool = True,
    device: str | None = None,
    clip_scorer: Any = None,
) -> np.ndarray:
    """Score a list of image paths with CLIP, bypassing any visual_embeddings cache."""
    from PIL import Image
    from v3.core.features import CachedVisualFeatures

    sc = clip_scorer or build_verified_clip_scorer(device=device)
    ext = sc.extractor
    ext._ensure_model_loaded()
    orig_get = ext.get_features

    def _nocache(image_path: Path) -> CachedVisualFeatures:
        with Image.open(image_path) as img:
            orig = img.convert("RGB")
            flip = orig.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            g, p, f = ext._extract_visual_features_raw(orig)
            gf, pf, ff = ext._extract_visual_features_raw(flip)
        grid, dim = ext.spec["patch_grid"], ext.spec["embedding_dim"]
        dt = np.float16 if ext.precision == "fp16" else np.float32
        return CachedVisualFeatures(
            global_embedding=g.squeeze(0).float().cpu().numpy().astype(dt).astype(np.float32),
            global_embedding_flipped=gf.squeeze(0).float().cpu().numpy().astype(dt).astype(np.float32),
            patch_embeddings=p.squeeze(0).reshape(grid, grid, dim).float().cpu().numpy().astype(dt).astype(np.float32),
            patch_embeddings_flipped=pf.squeeze(0).reshape(grid, grid, dim).float().cpu().numpy().astype(dt).astype(np.float32),
            final_patch_tokens=f.squeeze(0).reshape(grid, grid, dim).float().cpu().numpy().astype(dt).astype(np.float32),
            final_patch_tokens_flipped=ff.squeeze(0).reshape(grid, grid, dim).float().cpu().numpy().astype(dt).astype(np.float32),
        )

    ext.get_features = _nocache  # type: ignore[method-assign]
    try:
        scores = [
            float(
                sc.score_sample(
                    DatasetSample(
                        f"{key}/{i}_{p.name}",
                        reference_sample_category(p, key) if use_reference_category else key,
                        "unknown",
                        0,
                        p,
                        None,
                    ),
                    metric_max_side=256,
                    need_heatmap=False,
                )[0]
            )
            for i, p in enumerate(paths)
        ]
    finally:
        ext.get_features = orig_get  # type: ignore[method-assign]
    return np.asarray(scores, dtype=np.float64)


def score_paths_cache_free(
    paths: list[Path],
    key: str,
    device: str | None = None,
    clip_scorer: Any = None,
) -> np.ndarray:
    """Cache-free wrapper around the reference production CLIP path (to_step5_samples category)."""
    return _score_paths_cache_free_impl(paths, key=key, use_reference_category=True, device=device, clip_scorer=clip_scorer)


def score_paths_cache_free_by_key(
    paths: list[Path],
    key: str,
    device: str | None = None,
    clip_scorer: Any = None,
) -> np.ndarray:
    """Legacy cross-check only: cache-free CLIP scoring with category=key."""
    return _score_paths_cache_free_impl(paths, key=key, use_reference_category=False, device=device, clip_scorer=clip_scorer)


def verify_dumps_cache_free(
    dump_dir: Path,
    baseline_dir: Path = Path("D:/defect_cache/proxy"),
    device: str | None = None,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Recompute CLIP scores cache-free once per set and verify every dump in dump_dir."""
    npz_files = sorted(dump_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz dumps found in {dump_dir}")

    by_key: dict[str, list[Path]] = {}
    for p in npz_files:
        # e.g. scores_visa_pcb1_k4_s0_layers-24_rot-off.npz -> visa_pcb1
        stem = p.stem.removeprefix("scores_")
        key = stem.split("_k")[0]
        by_key.setdefault(key, []).append(p)

    clip_sc = build_verified_clip_scorer(device=device)
    summary: dict[str, Any] = {}
    print(f"{'set':12s} | {'N':>4s} | {'cf_auroc':>8s} | {'dump_auroc':>10s} | {'max|cf_diff|':>12s} | {'r2_auroc':>8s} | {'max|r2_diff|':>12s} | status")
    for key, files in sorted(by_key.items()):
        with np.load(files[0], allow_pickle=False) as z0:
            paths = [Path(str(x)) for x in z0["paths"]]
            labels = np.asarray(z0["labels"], dtype=np.int64)
        cf_scores = score_paths_cache_free(paths, key=key, device=device, clip_scorer=clip_sc)
        cf_auroc = float(image_auroc(labels, cf_scores)) if len(np.unique(labels)) >= 2 else float("nan")

        r2_path = baseline_dir / f"scores_{key}_k4_s0_scorer-knn_global.npz"
        r2_scores = np.asarray(np.load(r2_path, allow_pickle=False)["clip_score"], dtype=np.float64) if r2_path.is_file() else None
        r2_auroc = float(image_auroc(labels, r2_scores)) if (r2_scores is not None and len(np.unique(labels)) >= 2) else None

        worst_cf, worst_r2, clip_auroc = 0.0, 0.0, float("nan")
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                cs = np.asarray(z["clip_scores"], dtype=np.float64)
                lbl = np.asarray(z["labels"], dtype=np.int64)
            if cs.shape != cf_scores.shape:
                raise AssertionError(f"{f.name}: shape mismatch {cs.shape} vs {cf_scores.shape}")
            worst_cf = max(worst_cf, float(np.max(np.abs(cs - cf_scores))))
            if r2_scores is not None and r2_scores.shape == cs.shape:
                worst_r2 = max(worst_r2, float(np.max(np.abs(cs - r2_scores))))
            if len(np.unique(lbl)) >= 2:
                clip_auroc = float(image_auroc(lbl, cs))

        ok = worst_cf < tol
        r2_au_str = f"{r2_auroc:8.4f}" if r2_auroc is not None else f"{'N/A':>8s}"
        r2_str = f"{worst_r2:12.3e}" if r2_scores is not None else f"{'N/A':>12s}"
        print(f"{key:12s} | {len(labels):4d} | {cf_auroc:8.4f} | {clip_auroc:10.4f} | {worst_cf:12.3e} | {r2_au_str} | {r2_str} | {'PASS' if ok else 'FAIL'}")
        summary[key] = {
            "n": len(labels), "cf_auroc": cf_auroc, "clip_auroc": clip_auroc, "max_cf_diff": worst_cf,
            "r2_auroc": r2_auroc, "max_r2_diff": (worst_r2 if r2_scores is not None else None), "passed": ok,
        }
        if not ok:
            raise AssertionError(f"CLIP dump verification failed for {key}: max|cf_diff|={worst_cf:.3e} >= {tol}")
    return summary
