"""Statistical, conformal, review-band, and integrity helpers for final_report."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from v3.core.conformal import conformal_threshold

REQUIRED_SIDECAR_FIELDS: tuple[str, ...] = (
    "layers",
    "ref_rot",
    "topk_frac",
    "clip_source",
    "clip_weights_id",
    "git_commit",
    "config_hash",
)

PRE_CLIP_FIX_COMMITS: frozenset[str] = frozenset({"9f98b26", "0b8ebbd", "36c64b4", "994fcc2"})


class IntegrityError(ValueError):
    """Raised when evaluation sidecars or arrays fail integrity checks."""


@dataclass(frozen=True)
class RunRecord:
    """Loaded evaluation run from an .npz array file and its .json sidecar."""

    npz_path: Path
    json_path: Path | None
    dataset: str
    category: str
    seed: int
    layers: tuple[int, ...]
    ref_rot: str
    topk_frac: float | None
    clip_source: str | None
    clip_weights_id: str | None
    git_commit: str | None
    config_hash: str | None
    missing_fields: tuple[str, ...]
    labels: np.ndarray
    paths: np.ndarray
    dino_scores: np.ndarray
    clip_scores: np.ndarray
    fused_scores: np.ndarray
    defect_types: np.ndarray | None
    calib_fused_scores: np.ndarray | None


def normalize_layers(raw: Any) -> tuple[int, ...]:
    """Normalize layer specification to a sorted tuple of ints."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.strip("[]").split(",") if p.strip()]
        return tuple(sorted(int(p) for p in parts))
    if isinstance(raw, (list, tuple)):
        return tuple(sorted(int(x) for x in raw))
    return (int(raw),)


def normalize_ref_rot(raw: Any) -> str:
    """Normalize ref_rot flag to 'off', '90', or lowercase string."""
    if raw is None:
        return "missing"
    if isinstance(raw, bool):
        return "90" if raw else "off"
    s = str(raw).strip().lower()
    return "off" if s in {"false", "0", "off", "none"} else ("90" if s in {"true", "90"} else s)


def _infer_dataset(category: str, npz_path: Path) -> str:
    cat, stem = category.lower(), npz_path.stem.lower()
    if cat in {"pcb1", "pcb2", "pcb3", "pcb4"}:
        return "visa"
    if cat in {"carpet", "hazelnut", "metal_nut", "transistor", "wood", "screw"}:
        return "mvtec"
    if "loco" in cat or "loco" in stem:
        return "loco_sc"
    return "autovi_ew" if ("autovi" in cat or "autovi" in stem) else "unknown"


def _get_arr(npz: Any, keys: tuple[str, ...], required: bool = True) -> np.ndarray | None:
    for k in keys:
        if k in npz.files:
            return np.asarray(npz[k])
    if required:
        raise KeyError(f"Missing required array key (tried {keys})")
    return None


def load_run(npz_path: Path) -> RunRecord:
    """Load one .npz file and its matching .json sidecar."""
    json_path = npz_path.with_suffix(".json")
    meta: dict[str, Any] = {}
    if json_path.is_file():
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        missing = tuple(k for k in REQUIRED_SIDECAR_FIELDS if k not in meta or meta[k] is None)
    else:
        json_path = None
        missing = REQUIRED_SIDECAR_FIELDS

    raw_cat = str(meta.get("category") or meta.get("dataset") or npz_path.stem.split("_")[0])
    category = raw_cat.removeprefix("visa_") if raw_cat.startswith("visa_pcb") else raw_cat
    dataset = str(meta.get("dataset") or _infer_dataset(category, npz_path))
    seed = int(meta.get("seed", 0))
    layers = normalize_layers(meta.get("layers"))
    ref_rot = normalize_ref_rot(meta.get("ref_rot"))
    topk_raw = meta.get("topk_frac")
    topk_frac = float(topk_raw) if topk_raw is not None else None

    with np.load(npz_path, allow_pickle=False) as npz:
        labels = np.asarray(_get_arr(npz, ("labels", "test_labels")), dtype=np.int64)
        paths_arr = _get_arr(npz, ("paths", "image_paths", "image_ids"), required=False)
        paths = np.asarray([f"idx_{i}" for i in range(len(labels))] if paths_arr is None else [str(x) for x in paths_arr])
        dino = np.asarray(_get_arr(npz, ("dino_scores", "test_dino_scores", "image_scores")), dtype=np.float64)
        clip = np.asarray(_get_arr(npz, ("clip_scores", "test_clip_scores")), dtype=np.float64)
        fused = np.asarray(_get_arr(npz, ("fused_scores", "test_fused_scores")), dtype=np.float64)
        dt_arr = _get_arr(npz, ("defect_types", "defect_type", "anomaly_types"), required=False)
        defect_types = np.asarray([str(x) for x in dt_arr]) if dt_arr is not None else None
        calib_arr = _get_arr(npz, ("calib_fused_scores", "calib_scores"), required=False)
        calib_fused = np.asarray(calib_arr, dtype=np.float64) if calib_arr is not None else None

    return RunRecord(
        npz_path=npz_path, json_path=json_path, dataset=dataset, category=category, seed=seed,
        layers=layers, ref_rot=ref_rot, topk_frac=topk_frac,
        clip_source=str(meta["clip_source"]) if meta.get("clip_source") is not None else None,
        clip_weights_id=str(meta["clip_weights_id"]) if meta.get("clip_weights_id") is not None else None,
        git_commit=str(meta["git_commit"]) if meta.get("git_commit") is not None else None,
        config_hash=str(meta["config_hash"]) if meta.get("config_hash") is not None else None,
        missing_fields=missing, labels=labels, paths=paths, dino_scores=dino, clip_scores=clip,
        fused_scores=fused, defect_types=defect_types, calib_fused_scores=calib_fused,
    )


def _is_pre_clip_fix_commit(commit: str | None) -> bool:
    if not commit:
        return False
    c = commit.strip()
    if c in PRE_CLIP_FIX_COMMITS:
        return True
    try:
        res = subprocess.run(
            ["git", "merge-base", "--is-ancestor", c, "9f98b26"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def check_integrity(runs: list[RunRecord]) -> list[str]:
    """Validate sidecar fields, clip_source, git_commit, topk_frac consistency, and label/path alignment."""
    errors: list[str] = []
    for r in runs:
        if r.json_path is None:
            errors.append(f"Missing JSON sidecar for {r.npz_path}")
        elif r.missing_fields:
            errors.append(f"{r.json_path.name} missing required fields: {list(r.missing_fields)}")
        if r.clip_source is not None and r.clip_source.strip().lower() == "openai":
            errors.append(f"{r.npz_path.name}: clip_source is 'openai' (must be pretrained snapshot)")
        if _is_pre_clip_fix_commit(r.git_commit):
            errors.append(f"{r.npz_path.name}: git_commit {r.git_commit!r} predates CLIP fix commit")

    topk_vals = {r.topk_frac for r in runs if r.topk_frac is not None}
    if len(topk_vals) > 1:
        errors.append(f"Mixed topk_frac across runs: {sorted(topk_vals)}")

    by_cat: dict[tuple[str, str], list[RunRecord]] = {}
    for r in runs:
        by_cat.setdefault((r.dataset, r.category), []).append(r)

    for (ds, cat), group in sorted(by_cat.items()):
        ref = group[0]
        for other in group[1:]:
            if ref.labels.shape != other.labels.shape or not np.array_equal(ref.labels, other.labels):
                errors.append(f"Label mismatch in ({ds}, {cat}): {ref.npz_path.name} vs {other.npz_path.name}")
            if ref.paths.shape != other.paths.shape or not np.array_equal(ref.paths, other.paths):
                errors.append(f"Path mismatch in ({ds}, {cat}): {ref.npz_path.name} vs {other.npz_path.name}")
    return errors


def verify_runs_clip_scores(
    runs: list[RunRecord],
    clip_ref_dir: Path | None = None,
    tol: float = 1e-3,
    cache_free_fn: Any = None,
) -> tuple[list[RunRecord], list[str], list[dict[str, Any]]]:
    """Verify clip_scores per set against round-2 cache or cache-free recompute; exclude & fail if diff >= tol."""
    if not runs:
        return [], [], []
    by_set: dict[tuple[str, str], list[RunRecord]] = {}
    for r in runs:
        by_set.setdefault((r.dataset, r.category), []).append(r)

    if cache_free_fn is None:
        from v3.eval.ml_clip_gate import score_paths_cache_free
        cache_free_fn = score_paths_cache_free

    passed: list[RunRecord] = []
    errors: list[str] = []
    clip_table: list[dict[str, Any]] = []
    for (ds, cat), grp in sorted(by_set.items()):
        key = f"visa_{cat}" if cat in {"pcb1", "pcb2", "pcb3", "pcb4"} else cat
        ref_paths = [Path(str(p)) for p in grp[0].paths]
        cf_scores = np.asarray(cache_free_fn(ref_paths, key), dtype=np.float64)
        cf_auroc = safe_auroc(grp[0].labels, cf_scores)

        r2_path = (clip_ref_dir / f"scores_{key}_k4_s0_scorer-knn_global.npz") if clip_ref_dir else None
        r2_scores: np.ndarray | None = None
        r2_auroc: float | None = None
        if r2_path is not None and r2_path.is_file():
            with np.load(r2_path, allow_pickle=False) as z:
                r2_scores = np.asarray(z["clip_score"], dtype=np.float64)
            r2_auroc = safe_auroc(grp[0].labels, r2_scores) if r2_scores.shape == grp[0].labels.shape else None

        worst_diff = 0.0
        worst_r2_diff = 0.0 if r2_scores is not None else None
        set_ok = True
        for r in grp:
            if r.clip_scores.shape != cf_scores.shape:
                errors.append(f"{r.npz_path.name}: CLIP score length {r.clip_scores.shape} != {cf_scores.shape} (cache-free)")
                set_ok = False
                continue
            diff = float(np.max(np.abs(r.clip_scores - cf_scores)))
            worst_diff = max(worst_diff, diff)
            if r2_scores is not None and r2_scores.shape == r.clip_scores.shape:
                worst_r2_diff = max(float(worst_r2_diff or 0.0), float(np.max(np.abs(r.clip_scores - r2_scores))))
            if diff >= tol:
                errors.append(f"{r.npz_path.name}: CLIP score max diff {diff:.6f} >= {tol} vs cache-free")
                set_ok = False
            else:
                passed.append(r)

        rep = grp[0]
        has_missing_meta = any(
            ("clip_weights_id" in r.missing_fields) or _is_pre_clip_fix_commit(r.git_commit)
            for r in grp
        )
        status_str = (
            "FAIL" if not set_ok
            else ("PASS (metadata missing, arrays verified)" if has_missing_meta else "PASS")
        )
        clip_table.append({
            "set": key,
            "n": int(len(rep.labels)),
            "n_normals": int(np.sum(rep.labels == 0)),
            "n_anomalies": int(np.sum(rep.labels == 1)),
            "clip_auroc": safe_auroc(rep.labels, rep.clip_scores),
            "cf_auroc": cf_auroc,
            "max_diff": worst_diff,
            "r2_auroc": r2_auroc,
            "r2_max_diff": worst_r2_diff,
            "ref_kind": "cache-free",
            "status": status_str,
        })
    return passed, errors, clip_table


def safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Compute binary AUROC, returning None if only one class is present."""
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def paired_bootstrap_auroc_delta(
    labels: np.ndarray,
    scores_a_by_seed: list[np.ndarray],
    scores_b_by_seed: list[np.ndarray],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap over images (seeds pooled) for mean AUROC(B) - mean AUROC(A)."""
    if len(scores_a_by_seed) != len(scores_b_by_seed) or not scores_a_by_seed:
        raise ValueError("scores_a_by_seed and scores_b_by_seed must be non-empty and equal length")
    n = len(labels)
    point_a = float(np.mean([roc_auc_score(labels, s) for s in scores_a_by_seed]))
    point_b = float(np.mean([roc_auc_score(labels, s) for s in scores_b_by_seed]))
    point_delta = point_b - point_a

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    filled = 0
    attempts = 0
    max_attempts = n_boot * 10
    while filled < n_boot and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        y_b = labels[idx]
        if len(np.unique(y_b)) < 2:
            continue
        auroc_a = np.mean([roc_auc_score(y_b, s[idx]) for s in scores_a_by_seed])
        auroc_b = np.mean([roc_auc_score(y_b, s[idx]) for s in scores_b_by_seed])
        deltas[filled] = auroc_b - auroc_a
        filled += 1

    valid = deltas[:filled]
    ci_low, ci_high = np.percentile(valid, [2.5, 97.5])
    return {"delta": point_delta, "ci_low": float(ci_low), "ci_high": float(ci_high)}


def eval_conformal_and_percentile(
    calib_scores: np.ndarray,
    test_labels: np.ndarray,
    test_scores: np.ndarray,
    alphas: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10),
) -> list[dict[str, Any]]:
    """Evaluate split conformal and percentile baseline thresholds at each alpha."""
    normals = test_scores[test_labels == 0]
    anomalies = test_scores[test_labels == 1]
    n_normals = int(len(normals))
    tol_margin = (1.0 / float(np.sqrt(n_normals))) if n_normals > 0 else 0.0
    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        cres = conformal_threshold(calib_scores, alpha=alpha)
        pct_tau = float(np.percentile(calib_scores, 100.0 * (1.0 - alpha))) if len(calib_scores) else None
        row: dict[str, Any] = {"alpha": float(alpha), "n_normals": n_normals}
        for prefix, tau in (("conformal", cres.threshold), ("percentile", pct_tau)):
            if tau is None:
                row[prefix] = {"threshold": None, "frr": None, "recall": None, "error": None}
            else:
                frr = float(np.mean(normals > tau)) if n_normals else None
                rec = float(np.mean(anomalies > tau)) if len(anomalies) else None
                err = float(np.mean((test_scores > tau).astype(np.int64) != test_labels))
                row[prefix] = {"threshold": float(tau), "frr": frr, "recall": rec, "error": err}
        conf_frr = row["conformal"]["frr"]
        if cres.status != "valid":
            row["calibration_status"] = cres.status
        elif conf_frr is not None and n_normals > 0 and conf_frr <= float(alpha) + tol_margin:
            row["calibration_status"] = "nominal met"
        else:
            row["calibration_status"] = "exceeds nominal"
        rows.append(row)
    return rows


def eval_review_band(
    test_labels: np.ndarray,
    test_scores: np.ndarray,
    tau: float,
    abstention_fracs: tuple[float, ...] = (0.10, 0.20),
    n_draws: int = 500,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Compare margin-based REVIEW abstention against random abstention (paired CI)."""
    n = len(test_labels)
    margins = np.abs(test_scores - tau)
    preds = (test_scores > tau).astype(np.int64)
    errors = (preds != test_labels).astype(np.float64)
    order = np.argsort(margins)  # smallest margin = most uncertain -> abstain first
    rng = np.random.default_rng(seed)

    results: list[dict[str, Any]] = []
    for frac in abstention_fracs:
        n_abstain = int(round(frac * n))
        keep_idx = order[n_abstain:]
        margin_err = float(np.mean(errors[keep_idx])) if len(keep_idx) else 0.0
        n_keep = len(keep_idx)
        rand_errs = np.empty(n_draws, dtype=np.float64)
        for d in range(n_draws):
            r_idx = rng.choice(n, size=n_keep, replace=False) if n_keep > 0 else np.array([], dtype=np.int64)
            rand_errs[d] = float(np.mean(errors[r_idx])) if n_keep > 0 else 0.0
        diffs = rand_errs - margin_err  # positive means margin abstention has lower error
        ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
        results.append({
            "abstention_frac": float(frac), "n_abstained": n_abstain, "margin_error": margin_err,
            "random_error_mean": float(np.mean(rand_errs)), "error_reduction_vs_random": float(np.mean(diffs)),
            "ci_low": float(ci_low), "ci_high": float(ci_high),
        })
    return results


def eval_h3_error_prediction(
    test_labels: np.ndarray,
    dino_scores: np.ndarray,
    clip_scores: np.ndarray,
    fused_scores: np.ndarray,
    tau: float,
) -> dict[str, float | None]:
    """Compute H3 error-prediction AUROC for margin and DINO-CLIP disagreement."""
    is_error = ((fused_scores > tau).astype(np.int64) != test_labels).astype(np.int64)
    if len(np.unique(is_error)) < 2:
        return {"margin_auroc": None, "disagreement_auroc": None, "error_rate": float(np.mean(is_error))}
    neg_margin = -np.abs(fused_scores - tau)
    d_std = float(np.std(dino_scores)) or 1.0
    c_std = float(np.std(clip_scores)) or 1.0
    z_dino = (dino_scores - np.mean(dino_scores)) / d_std
    z_clip = (clip_scores - np.mean(clip_scores)) / c_std
    disagreement = np.abs(z_dino - z_clip)
    return {
        "margin_auroc": float(roc_auc_score(is_error, neg_margin)),
        "disagreement_auroc": float(roc_auc_score(is_error, disagreement)),
        "error_rate": float(np.mean(is_error)),
    }
