"""T9: Proxy score dumper (.npz + .json sidecar) and --repro MVTec verification gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from v3.config import DEFAULT_CONFIG_PATH, V3Config, get_git_commit, load_v3_config
from v3.core.bank import DINOFeatureExtractor
from v3.core.calibrate import LogisticCalibrator
from v3.core.features import CLIPFeatureExtractor
from v3.core.fusion import BranchFuser
from v3.eval.metrics import image_auroc
from v3.eval.phase2_engine import Phase2Scorer
from v3.eval.proxy_datasets import load_dataset, to_step5_samples
from v3.eval.splits import DatasetSample, assert_disjoint_references_and_negatives, create_v3_category_splits
from v3.eval.step3_cache_dino import discover_train_normals
from v3.eval.step3_fewshot import build_scorer
from v3.eval.step5_compare import compute_category_branch_outputs

REPRO_CATEGORIES = ("bottle", "screw")
REPRO_TOL = 1e-9
ScorerFn = Callable[[str, list[DatasetSample], list[Path], bool], dict[str, Any]]
LoaderFn = Callable[[str, str, int, int], Any]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _paths_sha256(paths: list[Path]) -> str:
    return hashlib.sha256("\n".join(sorted(p.as_posix() for p in paths)).encode("utf-8")).hexdigest()


def _unpack_split(split: Any) -> tuple[str, list[Path], list[Path], list[DatasetSample]]:
    if hasattr(split, "test_samples"):
        return str(split.category), [Path(p) for p in split.references], [Path(p) for p in split.calibration_normals], list(split.test_samples)
    return str(split.key), [Path(p) for p in split.refs], [Path(p) for p in split.calib_normals], to_step5_samples(list(split.test))


def _top64_from_patch_map(patch_map: np.ndarray, n: int = 64) -> np.ndarray:
    """Return descending top-n values from a 2D smoothed patch map as float64."""
    flat = np.asarray(patch_map, dtype=np.float64).ravel()
    k = min(n, flat.size)
    out = np.zeros(n, dtype=np.float64)
    if k > 0:
        out[:k] = np.sort(np.partition(flat, -k)[-k:])[::-1]
    return out


def _build_stem(key: str, k: int, seed: int, scorer: str, adaptive: bool) -> str:
    return f"scores_{key}_k{k}_s{seed}_scorer-{scorer}{'_adaptive' if adaptive else ''}"


def _build_default_scorer(cfg: V3Config, frozen: dict[str, Any], scorer_override: str | None = None) -> ScorerFn:
    dino_cfg = cfg.raw.get("dino", {})
    dino_ext = DINOFeatureExtractor(
        backbone_id=str(frozen.get("dino_backbone", dino_cfg.get("model", "dinov2_vitl14_reg"))),
        short_side=int(frozen.get("dino_short_side", dino_cfg.get("short_side", 560))),
        patch_size=int(dino_cfg.get("patch_size", 14)), embed_dim=int(dino_cfg.get("embed_dim", 1024)),
        precision=str(cfg.raw.get("precision", "fp16")), cache_dir=cfg.dino_cache_dir, torch_home=cfg.torch_home, lazy_load=True,
    )
    clip_scorer = Phase2Scorer(extractor=CLIPFeatureExtractor(backbone_id="clip_l14_336", device=None, precision="fp16", cache_dir=cfg.cache_dir, lazy_load=True), vocabulary_mode="domain_generic", polarity_mode="intermediate_inverted")
    default_scorer = scorer_override or str(frozen.get("scorer", "knn_global"))
    pos_radius = int(cfg.raw.get("match", {}).get("radius", frozen.get("positional_radius", 2)))
    agg_radius, topk_frac = int(frozen.get("agg_radius", 1)), float(frozen.get("dino_topk_frac", 0.001))
    chunk_size, min_mad = int(dino_cfg.get("chunk_size", 4096)), float(frozen.get("tau_rule", {}).get("min_mad", 1e-3))
    clip_mem: dict[str, float] = {}
    dino_mem: dict[str, tuple[str, Any]] = {}

    def _get_dino(p: Path, cat: str) -> Any:
        kp = str(p.resolve())
        if kp not in dino_mem or dino_mem[kp][0] != cat:
            if len(dino_mem) > 1500:
                dino_mem.clear()
            dino_mem[kp] = (cat, dino_ext.get_features(p))
        return dino_mem[kp][1]

    def _score(cat: str, samples: list[DatasetSample], ref_paths: list[Path], need_maps: bool = True, scorer_name: str | None = None) -> dict[str, Any]:
        s_name = scorer_name or default_scorer
        if need_maps and scorer_override is None and scorer_name is None:
            return compute_category_branch_outputs(cat, samples, ref_paths, dino_ext, clip_scorer, s_name, pos_radius, agg_radius, topk_frac, chunk_size, min_mad, need_maps=True)
        ref_ids = [str(p.resolve()) for p in ref_paths]
        assert_disjoint_references_and_negatives(ref_ids, [str(s.image_path.resolve()) for s in samples if s.label == 0])
        ref_feats = [_get_dino(p, cat) for p in ref_paths]
        dino_scorer = build_scorer(s_name, dino_ext, pos_radius, agg_radius, topk_frac, chunk_size)
        dino_scorer.fit_features(ref_feats, reference_ids=ref_ids)
        ref_dino_scores, ref_top64_rows = [], []
        for i, rf in enumerate(ref_feats):
            sc = dino_scorer
            if len(ref_feats) > 1:
                sc = build_scorer(s_name, dino_ext, pos_radius, agg_radius, topk_frac, chunk_size)
                sc.fit_features([f for j, f in enumerate(ref_feats) if j != i])
            r_sc, r_map = sc.score_patch_grid(rf.patch_tokens)
            ref_dino_scores.append(r_sc)
            ref_top64_rows.append(_top64_from_patch_map(r_map))
        clip_scores, dino_scores, top64_rows = [], [], []
        for s in samples:
            ks = str(s.image_path.resolve())
            if ks not in clip_mem:
                clip_mem[ks] = float(clip_scorer.score_sample(s, metric_max_side=256, need_heatmap=False)[0])
            clip_scores.append(clip_mem[ks])
            d_score, d_patch_map = dino_scorer.score_patch_grid(_get_dino(s.image_path, cat).patch_tokens)
            dino_scores.append(d_score)
            top64_rows.append(_top64_from_patch_map(d_patch_map))
        stage_a_scores = compute_category_branch_outputs(cat, samples, ref_paths, dino_ext, clip_scorer, s_name, pos_radius, agg_radius, topk_frac, chunk_size, min_mad, need_maps=True)["stage_a_scores"] if need_maps else []
        return {
            "labels": [s.label for s in samples], "ref_dino_scores": ref_dino_scores,
            "clip_scores": clip_scores, "dino_scores": dino_scores, "stage_a_scores": stage_a_scores,
            "dino_top64": np.stack(top64_rows) if top64_rows else np.zeros((0, 64), dtype=np.float64),
            "ref_dino_loo_top64": np.stack(ref_top64_rows) if ref_top64_rows else np.zeros((0, 64), dtype=np.float64),
        }

    return _score


def _load_frozen(cfg: V3Config, frozen_path: Path | None = None) -> tuple[dict[str, Any], Path]:
    path = frozen_path or cfg.frozen_settings_json
    return json.loads(path.read_text(encoding="utf-8")), path


def dump_proxy_scores(
    key: str, data_root: Path, out_dir: Path, k: int = 4, seed: int = 0, adaptive: bool = False,
    scorer: str = "knn_global", cfg: V3Config | None = None, loader_fn: LoaderFn = load_dataset,
    scorer_fn: ScorerFn | None = None, frozen_path: Path | None = None, protocol_path: Path | None = None,
    need_maps: bool = False,
) -> tuple[Path, Path]:
    """Score a proxy dataset split and write compressed .npz arrays + .json sidecar."""
    cfg = cfg or load_v3_config(DEFAULT_CONFIG_PATH)
    frozen, resolved_frozen = _load_frozen(cfg, frozen_path)
    resolved_protocol = protocol_path or (PROJECT_ROOT / "v3" / "docs" / "PROTOCOL_PROXY_V1.md")
    weights = frozen.get("fusion_weights", {})
    w_d, w_c = float(weights.get("w_d", 0.7)), float(weights.get("w_c", 0.3))
    min_mad = float(frozen.get("tau_rule", {}).get("min_mad", 1e-3))

    split = loader_fn(key, str(data_root), k, seed)
    category, ref_paths, calib_paths, test_samples = _unpack_split(split)
    if not ref_paths:
        raise ValueError(f"Proxy split {key!r} has no reference normals; cannot fit BranchFuser.")

    score = scorer_fn or _build_default_scorer(cfg, frozen, scorer_override=scorer)
    test_out = score(category, test_samples, ref_paths, need_maps)
    ref_dino, test_dino, test_clip = [float(x) for x in test_out["ref_dino_scores"]], [float(x) for x in test_out["dino_scores"]], [float(x) for x in test_out["clip_scores"]]
    test_stage_a = [float(x) for x in (test_out.get("stage_a_scores") or [0.0] * len(test_samples))]
    test_top64 = np.asarray(test_out.get("dino_top64") if test_out.get("dino_top64") is not None else np.zeros((len(test_samples), 64)), dtype=np.float64)
    ref_top64 = np.asarray(test_out.get("ref_dino_loo_top64") if test_out.get("ref_dino_loo_top64") is not None else np.zeros((len(ref_paths), 64)), dtype=np.float64)

    calib_dino, calib_clip, calib_top64 = [], [], np.zeros((0, 64), dtype=np.float64)
    if calib_paths:
        calib_out = score(category, [DatasetSample(f"{key}/calib/{i}_{p.name}", category, "good", 0, p, None) for i, p in enumerate(calib_paths)], ref_paths, False)
        calib_dino, calib_clip = [float(x) for x in calib_out["dino_scores"]], [float(x) for x in calib_out["clip_scores"]]
        if calib_out.get("dino_top64") is not None:
            calib_top64 = np.asarray(calib_out["dino_top64"], dtype=np.float64)

    fuser = BranchFuser(w_d=w_d, w_c=w_c, min_mad=min_mad)
    fuser.fit(ref_dino, calib_clip if calib_clip else None)
    test_fused = [fuser.fuse_score(ds, cs) for ds, cs in zip(test_dino, test_clip, strict=True)]
    calib_fused = [fuser.fuse_score(ds, cs) for ds, cs in zip(calib_dino, calib_clip, strict=True)]

    stem = _build_stem(key, k, seed, scorer, adaptive)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path, json_path = out_dir / f"{stem}.npz", out_dir / f"{stem}.json"
    np.savez_compressed(
        npz_path, labels=np.asarray([s.label for s in test_samples], dtype=np.int8),
        types=np.asarray([s.defect_type for s in test_samples], dtype="U32"),
        dino_score=np.asarray(test_dino, dtype=np.float64), clip_score=np.asarray(test_clip, dtype=np.float64),
        fused_score=np.asarray(test_fused, dtype=np.float64), stage_a_score=np.asarray(test_stage_a, dtype=np.float64),
        paths_sha256=np.asarray(_paths_sha256([s.image_path for s in test_samples])),
        calib_dino=np.asarray(calib_dino, dtype=np.float64), calib_clip=np.asarray(calib_clip, dtype=np.float64),
        calib_fused=np.asarray(calib_fused, dtype=np.float64), ref_dino_loo=np.asarray(ref_dino, dtype=np.float64),
        dino_top64=test_top64, calib_dino_top64=calib_top64, ref_dino_loo_top64=ref_top64,
    )
    sidecar = {
        "key": key, "k": int(k), "seed": int(seed), "scorer": scorer, "commit": get_git_commit(),
        "config_hash": cfg.config_hash, "frozen_sha256": _sha256_file(resolved_frozen),
        "protocol_sha256": _sha256_file(resolved_protocol), "n_test": len(test_samples),
        "n_calib": len(calib_paths), "created_utc": datetime.now(timezone.utc).isoformat(), "adaptive": bool(adaptive),
    }
    json_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return npz_path, json_path


def _resolve_repro_csv(cfg: V3Config, csv_path: Path | None) -> Path:
    if csv_path is not None: return csv_path
    repo_csv = cfg.repo_results_dir / "phase_5_compare.csv"
    return repo_csv if repo_csv.is_file() else cfg.results_dir / "phase_5_compare.csv"


def run_repro(
    cfg: V3Config | None = None, scorer_fn: ScorerFn | None = None, csv_path: Path | None = None,
    frozen_path: Path | None = None, val_cache_path: Path | None = None,
    splits_fn: Callable[..., tuple[list[str], list[str], list[DatasetSample], list[DatasetSample]]] = create_v3_category_splits,
    refs_fn: Callable[[Path, str, int], list[Path]] = discover_train_normals,
) -> int:
    """Re-score MVTec bottle & screw with frozen 0.7/0.3 weights and verify AUROC/ECE to 1e-9."""
    cfg = cfg or load_v3_config(DEFAULT_CONFIG_PATH)
    frozen, _ = _load_frozen(cfg, frozen_path)
    target_csv = _resolve_repro_csv(cfg, csv_path)
    if not target_csv.is_file(): raise FileNotFoundError(f"Reference CSV not found: {target_csv}")
    with open(target_csv, "r", encoding="utf-8", newline="") as f:
        expected = {r["category"]: (float(r["fused_ab_img_auroc"]), float(r["fused_ab_ece"])) for r in csv.DictReader(f) if r["category"] in REPRO_CATEGORIES}
    if set(expected) != set(REPRO_CATEGORIES): raise ValueError(f"Missing {REPRO_CATEGORIES} rows in {target_csv}")

    score = scorer_fn or _build_default_scorer(cfg, frozen)
    weights = frozen.get("fusion_weights", {})
    w_d, w_c = float(weights.get("w_d", 0.7)), float(weights.get("w_c", 0.3))
    min_mad, k_refs = float(frozen.get("tau_rule", {}).get("min_mad", 1e-3)), int(frozen.get("refs_k", 4))
    cal_cfg = frozen.get("calibration", {})
    calibrator = LogisticCalibrator(temperature=float(cal_cfg["temperature"]), bias=float(cal_cfg["bias"]), is_calibrated=True)
    val_cats, _, val_samples, eval_samples = splits_fn(data_root=cfg.data_root, manifest_dir=cfg.manifest_dir, seed=42)
    vc_path = val_cache_path or (cfg.results_dir / "step5_val_cache.json")
    if vc_path.is_file():
        val_normal_clip_scores = [float(x) for x in json.loads(vc_path.read_text(encoding="utf-8"))["val_normal_clip_scores"]]
    else:
        val_normal_clip_scores = []
        for cat in val_cats:
            refs = random.Random(0).sample(pool := refs_fn(cfg.data_root, cat, 32), min(k_refs, len(pool)))
            vc = score(cat, [s for s in val_samples if s.category == cat], refs, False)
            val_normal_clip_scores.extend(float(cs) for cs, lbl in zip(vc["clip_scores"], vc["labels"], strict=True) if lbl == 0)
    all_ok = True
    for cat in REPRO_CATEGORIES:
        refs = random.Random(0).sample(pool := refs_fn(cfg.data_root, cat, 32), min(k_refs, len(pool)))
        ec = score(cat, [s for s in eval_samples if s.category == cat], refs, True)
        fuser = BranchFuser(w_d=w_d, w_c=w_c, min_mad=min_mad)
        fuser.fit(ec["ref_dino_scores"], val_normal_clip_scores)
        fused = [fuser.fuse_score(ds, cs) for ds, cs in zip(ec["dino_scores"], ec["clip_scores"], strict=True)]
        got_auroc, got_ece = image_auroc(ec["labels"], fused), calibrator.evaluate_ece(fused, ec["labels"])
        exp_auroc, exp_ece = expected[cat]
        ok = abs(got_auroc - exp_auroc) <= REPRO_TOL and abs(got_ece - exp_ece) <= REPRO_TOL
        all_ok = all_ok and ok
        print(f"[REPRO {'PASS' if ok else 'FAIL'}] {cat}: auroc={got_auroc:.12f} (exp {exp_auroc:.12f}), ece={got_ece:.12f} (exp {exp_ece:.12f})")
    return 0 if all_ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump proxy evaluation branch scores or run MVTec --repro gate.")
    for args_t, kw in [
        (("--key",), {"type": str}), (("--keys",), {"nargs": "+"}), (("--all",), {"action": "store_true"}),
        (("--k",), {"type": int, "default": 4}), (("--seed",), {"type": int, "default": 0}),
        (("--seeds",), {"nargs": "+", "type": int}), (("--scorer",), {"choices": ["knn_global", "knn_positional"], "default": "knn_global"}),
        (("--scorers",), {"nargs": "+", "choices": ["knn_global", "knn_positional"]}), (("--data-root",), {"type": Path, "default": Path("D:/data")}),
        (("--out-dir",), {"type": Path, "default": Path("D:/defect_cache/proxy")}), (("--adaptive",), {"action": "store_true"}),
        (("--with-maps",), {"action": "store_true"}), (("--skip-existing",), {"action": "store_true"}),
        (("--repro",), {"action": "store_true"}), (("--dry-run",), {"action": "store_true"}),
    ]:
        parser.add_argument(*args_t, **kw)
    args = parser.parse_args(argv)
    if not args.repro and not args.key and not args.keys and not args.all:
        parser.error("--key, --keys, or --all is required unless --repro is specified.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    all_keys = ("visa_pcb1", "visa_pcb2", "visa_pcb3", "visa_pcb4", "loco_sc", "autovi_ew")
    keys = list(all_keys) if args.all else (list(args.keys) if args.keys else ([args.key] if args.key else []))
    seeds = list(args.seeds) if args.seeds else [args.seed]
    scorers = list(args.scorers) if args.scorers else [args.scorer]
    if args.dry_run:
        msg = f"[DRY-RUN] proxy_dump.py --repro: categories={REPRO_CATEGORIES}, weights=0.7/0.3, tol={REPRO_TOL}" if args.repro else f"[DRY-RUN] proxy_dump.py: keys={keys}, k={args.k}, seeds={seeds}, scorers={scorers}, need_maps={args.with_maps} -> {args.out_dir}"
        print(msg)
        return 0
    if args.repro:
        return run_repro()
    cfg = load_v3_config(DEFAULT_CONFIG_PATH)
    frozen, _ = _load_frozen(cfg)
    shared_scorer = _build_default_scorer(cfg, frozen)
    for k_name in keys:
        for sc_name in scorers:
            for sd in seeds:
                stem = _build_stem(k_name, args.k, sd, sc_name, args.adaptive)
                if args.skip_existing and (args.out_dir / f"{stem}.npz").is_file() and (args.out_dir / f"{stem}.json").is_file():
                    print(f"[SKIP] {stem} already exists")
                    continue
                fn = (lambda c, sm, rf, nm, _s=sc_name: shared_scorer(c, sm, rf, nm, scorer_name=_s))
                npz_path, json_path = dump_proxy_scores(k_name, args.data_root, args.out_dir, k=args.k, seed=sd, adaptive=args.adaptive, scorer=sc_name, cfg=cfg, scorer_fn=fn, need_maps=args.with_maps)
                print(f"Wrote {npz_path} and {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
