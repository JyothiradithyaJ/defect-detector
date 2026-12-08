"""Multi-layer DINOv2 scoring and evaluation CLI with pose-aware rotation and gate check."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import time

import numpy as np
from PIL import Image

from v3.config import DEFAULT_CONFIG_PATH, get_git_commit, load_v3_config
from v3.core.defect.knn import GlobalKNNScorer
from v3.core.dino_multilayer import (
    MultiLayerDINOExtractor,
    generate_rotated_views,
    is_free_pose,
    load_pose_classes,
)
from v3.core.fusion import BranchFuser
from v3.eval.metrics import image_auroc
from v3.eval.ml_clip_gate import (
    build_verified_clip_scorer,
    compute_clip_weights_id,
    reference_sample_category,
    run_clip_gate,
    run_clip_verify,
    run_mvtec_gate,
    verify_dumps_cache_free,
)
from v3.eval.proxy_datasets import KEYS as PROXY_KEYS, load_dataset, sample_references_and_calibration
from v3.eval.splits import DatasetSample, discover_mvtec_samples
from v3.eval.step3_cache_dino import discover_train_normals

DEFAULT_OUT_DIR = Path("D:/defect_cache/proxy_ml")
DEFAULT_BASELINE_DIR = Path("D:/defect_cache/proxy")


def run_ml_eval_for_dataset(
    key: str, k: int, seed: int, layers: tuple[int, ...],
    ref_rot: str = "off", topk_frac: float = 0.003, agg_radius: int = 1,
    data_root: str = "D:/data", out_dir: Path = DEFAULT_OUT_DIR, baseline_dir: Path = DEFAULT_BASELINE_DIR,
    device: str = "cuda", limit: int | None = None, gate: bool = False,
    extractor: MultiLayerDINOExtractor | None = None, clip_scorer: Any = None, clip_mem: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute multi-layer extraction, scoring, normalization, and evaluation for a dataset."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = extractor or MultiLayerDINOExtractor(layers=layers, device=device)

    # 1. Load dataset split
    if key in PROXY_KEYS:
        split = load_dataset(key, data_root=data_root, k=k, seed=seed)
        ref_paths, cal_paths = [Path(p) for p in split.refs], [Path(p) for p in split.calib_normals]
        test_samples = list(split.test)
    else:
        mvtec_root = Path(data_root) / "mvtec_ad"
        train_normals = discover_train_normals(mvtec_root, key, max_refs=32)
        refs, cals = sample_references_and_calibration(train_normals, k=k, ref_seed=seed, cal_seed=seed + 42)
        ref_paths, cal_paths = [Path(p) for p in refs], [Path(p) for p in cals]
        test_samples = discover_mvtec_samples(mvtec_root, categories=[key])

    if limit is not None and 0 < limit < len(test_samples):
        normals = [s for s in test_samples if not getattr(s, "is_anomaly", getattr(s, "label", 0))]
        anoms = [s for s in test_samples if getattr(s, "is_anomaly", getattr(s, "label", 0))]
        n_norm = min(len(normals), limit // 2)
        n_anom = min(len(anoms), limit - n_norm)
        n_norm = min(len(normals), limit - n_anom)
        test_samples = normals[:n_norm] + anoms[:n_anom]

    test_paths = [Path(getattr(s, "image_path", getattr(s, "path", ""))) for s in test_samples]
    labels = np.array([1 if getattr(s, "is_anomaly", getattr(s, "label", 0)) else 0 for s in test_samples], dtype=int)
    defect_types = [
        "normal" if lbl == 0 else (str(getattr(s, "defect_type", getattr(s, "dtype", "normal"))) or "normal")
        for s, lbl in zip(test_samples, labels)
    ]

    # 2. Extract multi-layer reference features with rotation & pose constraints
    ref_views: list[tuple[int, int, dict[int, Any]]] = []  # (ref_idx, angle, feats_dict)
    ref_unrot: dict[int, dict[int, Any]] = {}  # ref_idx -> feats_dict at angle 0
    pose_map = load_pose_classes()

    for idx, rpath in enumerate(ref_paths):
        with Image.open(rpath) as img:
            views = generate_rotated_views(img, category=key, ref_rot=ref_rot, mapping=pose_map)
            for rot_img, ang in views:
                feats = ext.extract_pil(rot_img)
                ref_views.append((idx, ang, feats))
                if ang == 0:
                    ref_unrot[idx] = feats

    # 3. Extract calibration normals and test features
    t_extract_start = time.perf_counter()
    cal_feats = [ext.get_features(p) for p in cal_paths]
    test_feats = [ext.get_features(p) for p in test_paths]
    extract_sec = time.perf_counter() - t_extract_start

    # 4. Score each layer independently
    t_score_start = time.perf_counter()
    n_layers = len(layers)
    per_layer_test = np.zeros((n_layers, len(test_samples)), dtype=np.float32)
    per_layer_cal = np.zeros((n_layers, len(cal_paths)), dtype=np.float32)
    per_layer_ref_loo = np.zeros((n_layers, len(ref_paths)), dtype=np.float32)

    norm_test = np.zeros((n_layers, len(test_samples)), dtype=np.float32)
    norm_cal = np.zeros((n_layers, len(cal_paths)), dtype=np.float32)
    norm_ref_loo = np.zeros((n_layers, len(ref_paths)), dtype=np.float32)

    for l_idx, layer in enumerate(layers):
        scorer = GlobalKNNScorer(agg_radius=agg_radius, topk_frac=topk_frac)
        scorer.fit_features([view_feats[layer] for _, _, view_feats in ref_views])
        per_layer_test[l_idx] = [scorer.score_patch_grid(tf[layer].patch_tokens)[0] for tf in test_feats]
        per_layer_cal[l_idx] = [scorer.score_patch_grid(cf[layer].patch_tokens)[0] for cf in cal_feats]

        # Leave-one-out reference scores with LEAKAGE GUARD: exclude all rotations of ref_idx
        for r_i in range(len(ref_paths)):
            loo_scorer = GlobalKNNScorer(agg_radius=agg_radius, topk_frac=topk_frac)
            loo_scorer.fit_features([f[layer] for idx, _, f in ref_views if idx != r_i])
            per_layer_ref_loo[l_idx, r_i] = loo_scorer.score_patch_grid(ref_unrot[r_i][layer].patch_tokens)[0]

        med = float(np.median(per_layer_cal[l_idx]))
        mad = max(float(np.median(np.abs(per_layer_cal[l_idx] - med))), 1e-6)
        norm_test[l_idx] = (per_layer_test[l_idx] - med) / mad
        norm_cal[l_idx] = (per_layer_cal[l_idx] - med) / mad
        norm_ref_loo[l_idx] = (per_layer_ref_loo[l_idx] - med) / mad

    score_sec = time.perf_counter() - t_score_start

    # 5. Average normalized scores across layers + CLIP & Fused (0.7 DINO / 0.3 CLIP)
    combined_test = np.mean(norm_test, axis=0)
    combined_cal = np.mean(norm_cal, axis=0)
    combined_ref_loo = np.mean(norm_ref_loo, axis=0)

    cmem = clip_mem if clip_mem is not None else {}
    if clip_scorer is None and ext.feature_fn is None:
        clip_scorer = build_verified_clip_scorer(device=device)

    def _clip_for_paths(paths: list[Path], lbls: list[int], dtypes: list[str]) -> np.ndarray:
        out = np.zeros(len(paths), dtype=np.float32)
        if clip_scorer is None:
            return out
        for idx_p, (p, lb, dt) in enumerate(zip(paths, lbls, dtypes)):
            kp = f"{key}:{p.resolve()}"
            if kp not in cmem:
                smp = DatasetSample(f"{key}/{idx_p}_{p.name}", reference_sample_category(p, key), dt, lb, p, None)
                cmem[kp] = float(clip_scorer.score_sample(smp, metric_max_side=256, need_heatmap=False)[0])
            out[idx_p] = cmem[kp]
        return out

    test_clip = _clip_for_paths(test_paths, labels.tolist(), defect_types)
    calib_clip = _clip_for_paths(cal_paths, [0] * len(cal_paths), ["good"] * len(cal_paths))
    fuser = BranchFuser(w_d=0.7, w_c=0.3, min_mad=1e-3)
    fuser.fit(combined_cal.tolist(), calib_clip.tolist() if len(calib_clip) else None)
    fused_test = np.array([fuser.fuse_score(float(d), float(c)) for d, c in zip(combined_test, test_clip)], dtype=np.float32)
    fused_cal = np.array([fuser.fuse_score(float(d), float(c)) for d, c in zip(combined_cal, calib_clip)], dtype=np.float32)

    has_two_classes = len(np.unique(labels)) >= 2
    auroc = float(image_auroc(labels, combined_test)) if has_two_classes else float("nan")
    clip_auroc = float(image_auroc(labels, test_clip)) if (clip_scorer is not None and has_two_classes) else float("nan")
    fused_auroc = float(image_auroc(labels, fused_test)) if has_two_classes else float("nan")
    clip_source = str(getattr(getattr(clip_scorer, "extractor", None), "pretrained_source", "none"))
    clip_weights_id = compute_clip_weights_id(clip_scorer) if clip_scorer is not None else "none"
    total_sec = time.perf_counter() - t0

    # 6. Baseline Gate Check if requested
    if gate:
        if limit is not None:
            raise ValueError("--gate requires the full test set (do not combine --gate with --limit).")
        bfile = baseline_dir / f"scores_{key}_k{k}_s{seed}_scorer-knn_global.npz"
        if not bfile.is_file():
            raise FileNotFoundError(f"Baseline file for gate check not found: {bfile}")
        with np.load(bfile) as bdata:
            base_auroc = float(image_auroc(labels, bdata["dino_score"])) if has_two_classes else float("nan")
            diff = abs(auroc - base_auroc)
            if diff > 1e-4:
                raise AssertionError(
                    f"Gate failed on {key} (seed {seed}): auroc={auroc:.6f}, base={base_auroc:.6f}, diff={diff:.6e} > 1e-4"
                )

    # 7. Persist .npz and .json
    stem = f"scores_{key}_k{k}_s{seed}_layers-{'_'.join(str(l) for l in layers)}_rot-{ref_rot}"
    npz_path, json_path = out_dir / f"{stem}.npz", out_dir / f"{stem}.json"
    np.savez(
        npz_path,
        image_scores=combined_test, clip_scores=test_clip, fused_scores=fused_test, labels=labels,
        paths=np.array([p.as_posix() for p in test_paths]), defect_types=np.array(defect_types),
        calib_scores=combined_cal, calib_clip_scores=calib_clip, calib_fused_scores=fused_cal,
        ref_loo_scores=combined_ref_loo, layers=np.array(layers), ref_rot=np.array(ref_rot),
        per_layer_image_scores=per_layer_test, per_layer_calib_scores=per_layer_cal, per_layer_ref_loo_scores=per_layer_ref_loo,
    )
    summary = {
        "dataset": key, "k": k, "seed": seed, "layers": list(layers), "ref_rot": ref_rot,
        "is_free_pose": is_free_pose(key, pose_map), "topk_frac": topk_frac,
        "clip_source": clip_source, "clip_weights_id": clip_weights_id,
        "clip_path_id": "ref_to_step5_category_v1", "git_commit": get_git_commit(),
        "config_hash": load_v3_config(DEFAULT_CONFIG_PATH).config_hash,
        "auroc": auroc, "clip_auroc": clip_auroc, "fused_auroc": fused_auroc,
        "weights": {"w_d": 0.7, "w_c": 0.3},
        "timing": {
            "extract_sec": round(extract_sec, 3), "score_sec": round(score_sec, 3),
            "total_sec": round(total_sec, 3),
            "ms_per_image": round((extract_sec + score_sec) / max(len(test_samples), 1) * 1000.0, 1),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def should_skip_existing(npz_path: Path, json_path: Path, expected: dict[str, Any], force: bool = False) -> bool:
    """Return True iff --skip-existing may skip; refuse and print differing field on mismatch."""
    if force or not npz_path.is_file():
        return False
    if not json_path.is_file():
        print(f"[NO-SKIP] {npz_path.stem}: missing sidecar {json_path.name}")
        return False
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[NO-SKIP] {npz_path.stem}: unreadable sidecar ({exc})")
        return False
    fields = ["layers", "ref_rot", "topk_frac", "clip_source"]
    if "clip_weights_id" in expected:
        fields.append("clip_weights_id")
    for field in fields:
        if field not in meta:
            print(f"[NO-SKIP] {npz_path.stem}: sidecar missing '{field}'")
            return False
        got, exp = meta[field], expected[field]
        mismatch = (abs(float(got) - float(exp)) > 1e-12) if field == "topk_frac" else (got != exp)
        if mismatch:
            print(f"[NO-SKIP] {npz_path.stem}: sidecar mismatch on '{field}' (got {got!r}, expected {exp!r})")
            return False
    print(f"[SKIP] {npz_path.stem} exists and sidecar matches")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-layer DINOv2 scoring and gate evaluation.")
    parser.add_argument("--key", "--dataset", dest="key", type=str, default="visa_pcb1")
    parser.add_argument("--keys", type=str, nargs="+", default=["visa_pcb1", "visa_pcb3"], help="Keys for --clip-verify.")
    parser.add_argument("--all", action="store_true", help="Run all 6 proxy datasets.")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--layers", type=int, nargs="+", default=[24])
    parser.add_argument("--ref-rot", choices=["off", "90", "45"], default="off")
    parser.add_argument("--topk-frac", type=float, default=0.003)
    parser.add_argument("--data-root", type=str, default="D:/data")
    parser.add_argument("--dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gate", action="store_true", help="Verify baseline equality within 1e-4 tolerance.")
    parser.add_argument("--clip-gate", action="store_true", help="Verify CLIP-only AUROC on pcb1/pcb3/pcb4 within 1e-3.")
    parser.add_argument("--mvtec-gate", action="store_true", help="Verify MVTec CLIP+DINO AUROC on bottle/screw within 1e-3.")
    parser.add_argument("--clip-verify", action="store_true", help="Read-only cache-free 20-image CLIP verification vs T9/round-2.")
    parser.add_argument("--verify-dumps", action="store_true", help="Verify all dumps in --dir cache-free once per set (max diff < 1e-3).")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run even if existing sidecar matches.")
    args = parser.parse_args()

    if args.clip_verify:
        run_clip_verify(data_root=args.data_root, proxy_dir=args.baseline_dir, device=args.device, keys=tuple(args.keys))
        return
    if args.verify_dumps:
        verify_dumps_cache_free(dump_dir=args.dir, baseline_dir=args.baseline_dir, device=args.device)
        return

    clip_sc = build_verified_clip_scorer(device=args.device)
    if args.clip_gate:
        run_clip_gate(clip_sc, data_root=args.data_root)
    if args.mvtec_gate:
        run_mvtec_gate(clip_scorer=clip_sc, data_root=args.data_root, device=args.device)
    if (args.clip_gate or args.mvtec_gate) and not args.all and "--key" not in sys.argv and "--dataset" not in sys.argv:
        return

    targets = list(PROXY_KEYS) if args.all else [args.key]
    layers = tuple(sorted(args.layers))
    ext = MultiLayerDINOExtractor(layers=layers, device=args.device)
    clip_mem: dict[str, float] = {}
    clip_source = str(getattr(getattr(clip_sc, "extractor", None), "pretrained_source", "none"))
    clip_weights_id = compute_clip_weights_id(clip_sc)
    expected_meta = {"layers": list(layers), "ref_rot": args.ref_rot, "topk_frac": args.topk_frac, "clip_source": clip_source, "clip_weights_id": clip_weights_id}

    for target in targets:
        for seed in args.seeds:
            stem = f"scores_{target}_k{args.k}_s{seed}_layers-{'_'.join(str(l) for l in layers)}_rot-{args.ref_rot}"
            if args.skip_existing and should_skip_existing(args.dir / f"{stem}.npz", args.dir / f"{stem}.json", expected_meta, force=args.force):
                continue
            res = run_ml_eval_for_dataset(
                key=target, k=args.k, seed=seed, layers=layers, ref_rot=args.ref_rot, topk_frac=args.topk_frac,
                data_root=args.data_root, out_dir=args.dir, baseline_dir=args.baseline_dir, device=args.device,
                limit=args.limit, gate=args.gate, extractor=ext, clip_scorer=clip_sc, clip_mem=clip_mem,
            )
            print(f"[{res['dataset']}] seed={seed} layers={layers} rot={args.ref_rot} DINO={res['auroc']:.4f} FUSED={res['fused_auroc']:.4f} ({res['timing']['ms_per_image']} ms/img)")


if __name__ == "__main__":
    main()
