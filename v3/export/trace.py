"""Export step-by-step inspection trace bundles for the static web visualizer."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from v3.config import get_git_commit
from v3.core.bank import l2_normalize_np
from v3.core.conformal import conformal_threshold
from v3.core.decide_review import decide_with_review
from v3.core.defect.aggregate import aggregate_patch_map
from v3.core.defect.knn import GlobalKNNScorer
from v3.core.dino_multilayer import MultiLayerDINOExtractor
from v3.core.fusion import BranchFuser
from v3.eval.ml_clip_gate import build_verified_clip_scorer, reference_sample_category
from v3.eval.proxy_datasets import load_dataset
from v3.eval.splits import DatasetSample

DEFAULT_DUMP_DIR = Path("D:/defect_cache/proxy_ml")
DEFAULT_DATA_ROOT = "D:/data"
DEFAULT_OUT_DIR = Path("web/public/traces")


def _pca3_rgb(ref_patches: list[np.ndarray], query_patch: np.ndarray) -> Image.Image:
    """Fit 3-component PCA on reference patch tokens [H,W,D] and project query [H,W,D] to RGB."""
    ref_flat = np.concatenate([p.reshape(-1, p.shape[-1]) for p in ref_patches], axis=0).astype(np.float64)
    mean = ref_flat.mean(axis=0, keepdims=True)
    centered = ref_flat - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:3].T  # [D, 3]
    q_proj = (query_patch.reshape(-1, query_patch.shape[-1]).astype(np.float64) - mean) @ basis
    r_proj = centered @ basis
    lo = np.percentile(r_proj, 1.0, axis=0)
    hi = np.percentile(r_proj, 99.0, axis=0)
    span = np.where((hi - lo) > 1e-8, hi - lo, 1.0)
    norm = np.clip((q_proj - lo) / span, 0.0, 1.0)
    h, w, _ = query_patch.shape
    rgb = (norm.reshape(h, w, 3) * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _nearest_ref_patches(query_tokens: np.ndarray, ref_tokens_list: list[np.ndarray]) -> list[list[Any]]:
    """Return top-1 [ref_idx, ref_cell, cosine_dist] for each query patch."""
    q = l2_normalize_np(query_tokens).reshape(-1, query_tokens.shape[-1])
    refs = np.stack([l2_normalize_np(r).reshape(-1, r.shape[-1]) for r in ref_tokens_list], axis=0)  # [K, Np, D]
    k_refs, n_patches, d = refs.shape
    bank = refs.reshape(-1, d)
    sims = q @ bank.T  # [Np, K*Np]
    best_flat = np.argmax(sims, axis=1)
    best_sim = sims[np.arange(q.shape[0]), best_flat]
    out: list[list[Any]] = []
    for idx, sim in zip(best_flat.tolist(), best_sim.tolist()):
        ref_i, cell_i = divmod(int(idx), n_patches)
        out.append([ref_i, cell_i, round(float(1.0 - sim), 5)])
    return out


def _select_auto_cases(dump_dir: Path, seed: int = 0) -> list[dict[str, Any]]:
    """Auto-select 6 representative gallery cases (including failures) from proxy_ml dumps."""
    def _load(key: str) -> dict[str, Any]:
        p = dump_dir / f"scores_{key}_k4_s{seed}_layers-20_24_rot-off.npz"
        with np.load(p, allow_pickle=False) as z:
            return {k: np.asarray(z[k]) for k in z.files}

    pcb4 = _load("visa_pcb4")
    pcb1 = _load("visa_pcb1")
    loco = _load("loco_sc")

    def _tau(d: dict[str, Any]) -> float:
        res = conformal_threshold(d["calib_fused_scores"], alpha=0.05)
        if res.threshold is None:
            raise RuntimeError("Insufficient calibration normals for alpha=0.05")
        return float(res.threshold)

    t_pcb4, t_pcb1, t_loco = _tau(pcb4), _tau(pcb1), _tau(loco)
    cases: list[dict[str, Any]] = []

    # 1. Caught defect (pcb4 anomaly clearly above tau)
    anom4 = np.where((pcb4["labels"] == 1) & (pcb4["fused_scores"] > t_pcb4 + 0.5))[0]
    idx_caught = int(anom4[np.argmax(pcb4["fused_scores"][anom4])]) if len(anom4) else int(np.argmax(pcb4["fused_scores"]))
    cases.append({"id": "pcb4_caught_defect", "key": "visa_pcb4", "index": idx_caught, "tag": "Caught defect", "reason": "VisA pcb4 anomaly well above alpha=0.05 conformal tau."})

    # 2. Clean PASS (pcb4 normal clearly below tau)
    norm4 = np.where((pcb4["labels"] == 0) & (pcb4["fused_scores"] < t_pcb4 - 0.5))[0]
    idx_pass = int(norm4[np.argmin(pcb4["fused_scores"][norm4])]) if len(norm4) else int(np.argmin(pcb4["fused_scores"]))
    cases.append({"id": "pcb4_clean_pass", "key": "visa_pcb4", "index": idx_pass, "tag": "Clean PASS", "reason": "VisA pcb4 normal board well below conformal tau."})

    # 3. REVIEW case (pcb1 sample closest to tau)
    idx_rev = int(np.argmin(np.abs(pcb1["fused_scores"] - t_pcb1)))
    cases.append({"id": "pcb1_review_case", "key": "visa_pcb1", "index": idx_rev, "tag": "REVIEW band", "reason": "VisA pcb1 sample nearest to conformal tau (highest margin uncertainty)."})

    # 4. Missed defect (pcb1 anomaly below tau)
    miss1 = np.where((pcb1["labels"] == 1) & (pcb1["fused_scores"] <= t_pcb1))[0]
    idx_miss = int(miss1[np.argmin(pcb1["fused_scores"][miss1])]) if len(miss1) else int(np.where(pcb1["labels"] == 1)[0][0])
    cases.append({"id": "pcb1_missed_defect", "key": "visa_pcb1", "index": idx_miss, "tag": "Missed defect", "reason": "VisA pcb1 true defect scoring below alpha=0.05 tau (false negative)."})

    # 5. False alarm (pcb1 normal above tau)
    fa1 = np.where((pcb1["labels"] == 0) & (pcb1["fused_scores"] > t_pcb1))[0]
    idx_fa = int(fa1[np.argmax(pcb1["fused_scores"][fa1])]) if len(fa1) else int(np.where(pcb1["labels"] == 0)[0][0])
    cases.append({"id": "pcb1_false_alarm", "key": "visa_pcb1", "index": idx_fa, "tag": "False alarm", "reason": "VisA pcb1 normal board exceeding conformal tau (false reject)."})

    # 6. LOCO logical defect (weakness example; local-only, not committed per NC-SA license)
    dt_low = np.char.lower(loco["defect_types"].astype(str))
    log_idx = np.where((loco["labels"] == 1) & (np.char.find(dt_low, "logical") >= 0))[0]
    idx_loco = int(log_idx[np.argmin(loco["fused_scores"][log_idx])]) if len(log_idx) else int(np.where(loco["labels"] == 1)[0][0])
    cases.append({"id": "loco_logical_weakness", "key": "loco_sc", "index": idx_loco, "tag": "LOCO logical (weakness)", "reason": "MVTec LOCO logical anomaly illustrating structural vs logical gap."})
    return cases


def export_traces(
    cases: list[dict[str, Any]],
    dump_dir: Path = DEFAULT_DUMP_DIR,
    data_root: str = DEFAULT_DATA_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 0,
    device: str = "cuda",
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Export trace bundles and enforce exact numeric parity against proxy_ml dumps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dino_ext = MultiLayerDINOExtractor(layers=(20, 24), device=device)
    clip_sc = build_verified_clip_scorer(device=device)

    by_key: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_key.setdefault(c["key"], []).append(c)

    index_items: list[dict[str, Any]] = []
    dump_files_used: list[str] = []

    for key, key_cases in by_key.items():
        dump_20_24 = dump_dir / f"scores_{key}_k4_s{seed}_layers-20_24_rot-off.npz"
        dump_24 = dump_dir / f"scores_{key}_k4_s{seed}_layers-24_rot-off.npz"
        dump_meta = json.loads(dump_20_24.with_suffix(".json").read_text(encoding="utf-8"))
        dump_files_used.append(dump_20_24.name)
        with np.load(dump_20_24, allow_pickle=False) as z:
            d_dino = np.asarray(z["image_scores"], dtype=np.float64)
            d_clip = np.asarray(z["clip_scores"], dtype=np.float64)
            d_fused = np.asarray(z["fused_scores"], dtype=np.float64)
            d_cal_fused = np.asarray(z["calib_fused_scores"], dtype=np.float64)
            d_labels = np.asarray(z["labels"], dtype=np.int64)
        with np.load(dump_24, allow_pickle=False) as z24:
            d_fused_24 = np.asarray(z24["fused_scores"], dtype=np.float64)

        split = load_dataset(key, data_root=data_root, k=4, seed=seed)
        ref_paths = [Path(p) for p in split.refs]
        cal_paths = [Path(p) for p in split.calib_normals]
        test_items = list(split.test)

        ref_feats = [dino_ext.get_features(p) for p in ref_paths]
        cal_feats = [dino_ext.get_features(p) for p in cal_paths]

        scorers: dict[int, GlobalKNNScorer] = {}
        med_mad: dict[int, tuple[float, float]] = {}
        for layer in (20, 24):
            sc = GlobalKNNScorer(agg_radius=1, topk_frac=0.003)
            sc.fit_features([rf[layer] for rf in ref_feats])
            cal_raw = np.array([sc.score_patch_grid(cf[layer].patch_tokens)[0] for cf in cal_feats], dtype=np.float64)
            med = float(np.median(cal_raw))
            mad = max(float(np.median(np.abs(cal_raw - med))), 1e-6)
            scorers[layer] = sc
            med_mad[layer] = (med, mad)

        cal_norm = {l: (np.array([scorers[l].score_patch_grid(cf[l].patch_tokens)[0] for cf in cal_feats]) - med_mad[l][0]) / med_mad[l][1] for l in (20, 24)}
        cal_dino_20_24 = 0.5 * (cal_norm[20] + cal_norm[24])
        cal_clip = np.array([
            float(clip_sc.score_sample(DatasetSample(f"{key}/cal_{i}", reference_sample_category(p, key), "good", 0, p, None), metric_max_side=256, need_heatmap=False)[0])
            for i, p in enumerate(cal_paths)
        ], dtype=np.float64)

        fuser_20_24 = BranchFuser(w_d=0.7, w_c=0.3, min_mad=1e-3)
        fuser_20_24.fit(cal_dino_20_24.tolist(), cal_clip.tolist())
        fuser_24 = BranchFuser(w_d=0.7, w_c=0.3, min_mad=1e-3)
        fuser_24.fit(cal_norm[24].tolist(), cal_clip.tolist())

        tau_res = conformal_threshold(d_cal_fused, alpha=0.05)
        tau = float(tau_res.threshold)
        review_band = float(max(abs(tau) * 0.10, 0.10))

        for case in key_cases:
            idx = int(case["index"])
            item = test_items[idx]
            img_path = Path(item.path)
            t_feats = dino_ext.get_features(img_path)

            raw_20, map_20 = scorers[20].score_patch_grid(t_feats[20].patch_tokens)
            raw_24, map_24 = scorers[24].score_patch_grid(t_feats[24].patch_tokens)
            norm_20 = (raw_20 - med_mad[20][0]) / med_mad[20][1]
            norm_24 = (raw_24 - med_mad[24][0]) / med_mad[24][1]
            dino_20_24 = 0.5 * (norm_20 + norm_24)

            map_20_n = (map_20 - med_mad[20][0]) / med_mad[20][1]
            map_24_n = (map_24 - med_mad[24][0]) / med_mad[24][1]
            map_fused_n = 0.5 * (map_20_n + map_24_n)

            smp = DatasetSample(f"{key}/{idx}_{img_path.name}", reference_sample_category(img_path, key), item.dtype or "unknown", item.label, img_path, None)
            clip_raw = float(clip_sc.score_sample(smp, metric_max_side=256, need_heatmap=False)[0])
            fused_20_24 = float(fuser_20_24.fuse_score(dino_20_24, clip_raw))
            fused_24 = float(fuser_24.fuse_score(norm_24, clip_raw))

            # INTEGRITY GATE vs proxy_ml dump
            if abs(dino_20_24 - d_dino[idx]) > tol or abs(clip_raw - d_clip[idx]) > tol or abs(fused_20_24 - d_fused[idx]) > tol:
                raise AssertionError(
                    f"Integrity gate failed for {case['id']} ({key}[{idx}]): "
                    f"dino=({dino_20_24:.6f} vs {d_dino[idx]:.6f}), "
                    f"clip=({clip_raw:.6f} vs {d_clip[idx]:.6f}), "
                    f"fused=({fused_20_24:.6f} vs {d_fused[idx]:.6f})"
                )

            dino_z = fuser_20_24.dino_img_norm.transform_scalar(dino_20_24)
            clip_z = fuser_20_24.clip_img_norm.transform_scalar(clip_raw)
            margin = fused_20_24 - tau
            uncertainty = 1.0 / (1.0 + abs(margin))
            review_u = 1.0 / (1.0 + review_band)
            verdict = decide_with_review(qc_passed=True, mismatches=[], image_score=fused_20_24, tau=tau, uncertainty=uncertainty, review_u=review_u, enabled=True).verdict

            # Top-k (0.3% = 4) cells on fused map
            flat = map_fused_n.reshape(-1)
            k_top = max(1, int(flat.size * 0.003))
            top_idx = np.argsort(flat)[-k_top:][::-1]
            grid_w = map_fused_n.shape[1]
            topk_cells = [{"cell": int(ci), "row": int(ci // grid_w), "col": int(ci % grid_w), "score": round(float(flat[ci]), 4)} for ci in top_idx]

            tdir = out_dir / case["id"]
            tdir.mkdir(parents=True, exist_ok=True)
            with Image.open(img_path) as im:
                orig_size = list(im.size)
                im.convert("RGB").resize((560, 560), Image.Resampling.BICUBIC).save(tdir / "input.png")
            for ri, rp in enumerate(ref_paths):
                with Image.open(rp) as rim:
                    rim.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC).save(tdir / f"ref_{ri}.png")
            _pca3_rgb([rf[20].patch_tokens for rf in ref_feats], t_feats[20].patch_tokens).save(tdir / "pca_l20.png")
            _pca3_rgb([rf[24].patch_tokens for rf in ref_feats], t_feats[24].patch_tokens).save(tdir / "pca_l24.png")

            cat_used = reference_sample_category(img_path, key)
            norm_prompts, def_prompts = (
                clip_sc.domain_prompts.get_prompts_for_category(cat_used)
                if clip_sc.domain_prompts
                else ([], [])
            )
            trace_obj = {
                "id": case["id"],
                "dataset": key,
                "tag": case["tag"],
                "selection_reason": case["reason"],
                "label": int(d_labels[idx]),
                "defect_type": item.dtype or ("good" if d_labels[idx] == 0 else "anomaly"),
                "seed": seed,
                "config_hash": dump_meta.get("config_hash"),
                "layers": [20, 24],
                "topk_frac": 0.003,
                "agg_radius": 1,
                "k": 4,
                "orig_size": orig_size,
                "patch_grid": int(grid_w),
                "image": "input.png",
                "pca": {"l20": "pca_l20.png", "l24": "pca_l24.png"},
                "refs": [f"ref_{ri}.png" for ri in range(len(ref_paths))],
                "nn": {
                    "l20": _nearest_ref_patches(t_feats[20].patch_tokens, [rf[20].patch_tokens for rf in ref_feats]),
                    "l24": _nearest_ref_patches(t_feats[24].patch_tokens, [rf[24].patch_tokens for rf in ref_feats]),
                },
                "maps": {
                    "l20": [round(float(x), 4) for x in map_20_n.reshape(-1)],
                    "l24": [round(float(x), 4) for x in map_24_n.reshape(-1)],
                    "fused": [round(float(x), 4) for x in map_fused_n.reshape(-1)],
                },
                "topk_cells": topk_cells,
                "scores": {
                    "dino_raw": round(float(dino_20_24), 6),
                    "dino_z": round(float(dino_z), 6),
                    "clip_raw": round(float(clip_raw), 6),
                    "clip_z": round(float(clip_z), 6),
                    "fused": round(float(fused_20_24), 6),
                    "fused_l24_only": round(float(d_fused_24[idx]), 6),
                },
                "prompts": {
                    "category_used": cat_used,
                    "normal": norm_prompts[:3],
                    "anomalous": def_prompts[:3],
                },
                "decision": {
                    "tau": round(tau, 6),
                    "alpha": 0.05,
                    "review_margin": round(review_band, 6),
                    "margin": round(margin, 6),
                    "verdict": verdict,
                    "calib_scores": [round(float(x), 4) for x in d_cal_fused],
                },
            }
            (tdir / "trace.json").write_text(json.dumps(trace_obj), encoding="utf-8")
            index_items.append({"id": case["id"], "dataset": key, "tag": case["tag"], "verdict": verdict, "label": int(d_labels[idx]), "fused": round(float(fused_20_24), 4), "tau": round(tau, 4), "reason": case["reason"]})
            print(f"[EXPORT PASS] {case['id']} ({key}[{idx}]): fused={fused_20_24:.4f} (dump={d_fused[idx]:.4f}), tau={tau:.4f}, verdict={verdict}")

    index_obj = {"git_commit": get_git_commit(), "dump_files": sorted(set(dump_files_used)), "traces": index_items}
    (out_dir / "index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    rf_src = Path("results_final.json")
    if rf_src.is_file():
        shutil.copy2(rf_src, out_dir.parent / "results_final.json")
    return index_obj


def export_sim_boards(
    boards: tuple[str, ...] = ("visa_pcb1", "visa_pcb4"),
    dump_dir: Path = DEFAULT_DUMP_DIR,
    data_root: str = DEFAULT_DATA_ROOT,
    out_dir: Path = Path("web/public/sim"),
    results_json: Path = Path("results_final.json"),
    seed: int = 0,
    device: str = "cuda",
    tol: float = 0.02,
) -> dict[str, Any]:
    """Export lightweight JPEG+JSON simulator assets for VisA boards using a temporary cache dir."""
    from v3.core.features import CLIPFeatureExtractor
    from v3.eval.phase2_engine import Phase2Scorer

    out_dir.mkdir(parents=True, exist_ok=True)
    rf_data = json.loads(results_json.read_text(encoding="utf-8"))
    per_board_rf = rf_data["decision"]["per_board"]
    visa_rf = rf_data["visa"]["boards"]

    summary: dict[str, Any] = {"boards": {}, "total_bytes": 0}
    with tempfile.TemporaryDirectory(prefix="trace_sim_cache_") as tmp_cache:
        cache_root = Path(tmp_cache)
        dino_ext = MultiLayerDINOExtractor(layers=(20, 24), device=device, cache_dir=cache_root / "dino")
        clip_ext = CLIPFeatureExtractor(backbone_id="clip_l14_336", device=device, precision="fp16", cache_dir=cache_root / "clip", lazy_load=True)
        clip_sc = Phase2Scorer(extractor=clip_ext, vocabulary_mode="domain_generic", polarity_mode="intermediate_inverted")

        for key in boards:
            if not key.startswith("visa_"):
                raise ValueError(f"Simulator export is VisA-only (CC BY 4.0); got {key!r}")
            short = key.removeprefix("visa_")
            dump_20_24 = dump_dir / f"scores_{key}_k4_s{seed}_layers-20_24_rot-off.npz"
            with np.load(dump_20_24, allow_pickle=False) as z:
                d_dino = np.asarray(z["image_scores"], dtype=np.float64)
                d_clip = np.asarray(z["clip_scores"], dtype=np.float64)
                d_fused = np.asarray(z["fused_scores"], dtype=np.float64)
                d_cal_fused = np.asarray(z["calib_fused_scores"], dtype=np.float64)
                d_labels = np.asarray(z["labels"], dtype=np.int64)

            split = load_dataset(key, data_root=data_root, k=4, seed=seed)
            ref_paths = [Path(p) for p in split.refs]
            cal_paths = [Path(p) for p in split.calib_normals]
            test_items = list(split.test)

            ref_feats = [dino_ext.get_features(p) for p in ref_paths]
            cal_feats = [dino_ext.get_features(p) for p in cal_paths]

            scorers: dict[int, GlobalKNNScorer] = {}
            med_mad: dict[int, tuple[float, float]] = {}
            for layer in (20, 24):
                sc = GlobalKNNScorer(agg_radius=1, topk_frac=0.003)
                sc.fit_features([rf[layer] for rf in ref_feats])
                cal_raw = np.array([sc.score_patch_grid(cf[layer].patch_tokens)[0] for cf in cal_feats], dtype=np.float64)
                med = float(np.median(cal_raw))
                mad = max(float(np.median(np.abs(cal_raw - med))), 1e-6)
                scorers[layer] = sc
                med_mad[layer] = (med, mad)

            cal_norm = {l: (np.array([scorers[l].score_patch_grid(cf[l].patch_tokens)[0] for cf in cal_feats]) - med_mad[l][0]) / med_mad[l][1] for l in (20, 24)}
            cal_dino_20_24 = 0.5 * (cal_norm[20] + cal_norm[24])
            cal_clip = np.array([
                float(clip_sc.score_sample(DatasetSample(f"{key}/cal_{i}", reference_sample_category(p, key), "good", 0, p, None), metric_max_side=256, need_heatmap=False)[0])
                for i, p in enumerate(cal_paths)
            ], dtype=np.float64)
            fuser = BranchFuser(w_d=0.7, w_c=0.3, min_mad=1e-3)
            fuser.fit(cal_dino_20_24.tolist(), cal_clip.tolist())

            taus: dict[str, float] = {}
            rf_rows = {f"{r['alpha']:.2f}": float(r["conformal"]["threshold"]) for r in per_board_rf[short]["rows"]}
            for a_str in ("0.02", "0.05", "0.10"):
                tau_val = float(conformal_threshold(d_cal_fused, alpha=float(a_str)).threshold)
                if abs(tau_val - rf_rows[a_str]) > tol:
                    raise AssertionError(f"Threshold mismatch for {key} alpha={a_str}: {tau_val:.6f} vs results_final.json {rf_rows[a_str]:.6f}")
                taus[a_str] = round(tau_val, 6)

            bdir = out_dir / key
            bdir.mkdir(parents=True, exist_ok=True)
            records: list[dict[str, Any]] = []

            for idx, item in enumerate(test_items):
                img_path = Path(item.path)
                t0 = time.perf_counter()
                with Image.open(img_path) as im:
                    im_560 = im.convert("RGB").resize((560, 560), Image.Resampling.BICUBIC)
                    im_560.save(bdir / f"{idx:04d}.jpg", format="JPEG", quality=80)
                t_pre = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                t_feats = dino_ext.get_features(img_path)
                t_dino = (time.perf_counter() - t1) * 1000.0

                t2 = time.perf_counter()
                raw_20, map_20 = scorers[20].score_patch_grid(t_feats[20].patch_tokens)
                raw_24, map_24 = scorers[24].score_patch_grid(t_feats[24].patch_tokens)
                norm_20 = (raw_20 - med_mad[20][0]) / med_mad[20][1]
                norm_24 = (raw_24 - med_mad[24][0]) / med_mad[24][1]
                dino_20_24 = 0.5 * (norm_20 + norm_24)
                map_fused = 0.5 * (((map_20 - med_mad[20][0]) / med_mad[20][1]) + ((map_24 - med_mad[24][0]) / med_mad[24][1]))
                t_knn = (time.perf_counter() - t2) * 1000.0

                t3 = time.perf_counter()
                smp = DatasetSample(f"{key}/{idx}_{img_path.name}", reference_sample_category(img_path, key), item.dtype or "unknown", item.label, img_path, None)
                clip_raw = float(clip_sc.score_sample(smp, metric_max_side=256, need_heatmap=False)[0])
                t_clip = (time.perf_counter() - t3) * 1000.0

                t4 = time.perf_counter()
                fused_val = float(fuser.fuse_score(dino_20_24, clip_raw))
                dino_z = fuser.dino_img_norm.transform_scalar(dino_20_24)
                clip_z = fuser.clip_img_norm.transform_scalar(clip_raw)
                if abs(fused_val - d_fused[idx]) > tol or abs(dino_20_24 - d_dino[idx]) > tol or abs(clip_raw - d_clip[idx]) > tol:
                    raise AssertionError(f"Parity gate failed for {key}[{idx}]: fused={fused_val:.6f} vs {d_fused[idx]:.6f}")

                # Use exact dump fused score after parity check so UI matches results_final.json
                fused_exact = float(d_fused[idx])
                verdicts: dict[str, str] = {}
                margins: dict[str, float] = {}
                for a_str, tau_v in taus.items():
                    rb = max(abs(tau_v) * 0.10, 0.10)
                    m = fused_exact - tau_v
                    u = 1.0 / (1.0 + abs(m))
                    ru = 1.0 / (1.0 + rb)
                    verdicts[a_str] = decide_with_review(True, [], fused_exact, tau_v, u, ru, True).verdict
                    margins[a_str] = round(m, 4)
                t_dec = (time.perf_counter() - t4) * 1000.0

                flat = map_fused.reshape(-1)
                k_top = max(1, int(flat.size * 0.003))
                top_idx = np.argsort(flat)[-k_top:][::-1]
                gw = map_fused.shape[1]
                topk_cells = [{"cell": int(ci), "row": int(ci // gw), "col": int(ci % gw), "score": round(float(flat[ci]), 3)} for ci in top_idx]
                (bdir / f"{idx:04d}.json").write_text(json.dumps({
                    "map_fused": [round(float(x), 3) for x in flat],
                    "topk_cells": topk_cells,
                }), encoding="utf-8")

                records.append({
                    "id": f"{key}_{idx:04d}",
                    "idx": idx,
                    "image": f"{idx:04d}.jpg",
                    "map_json": f"{idx:04d}.json",
                    "label": int(d_labels[idx]),
                    "defect_type": item.dtype or ("good" if d_labels[idx] == 0 else "anomaly"),
                    "scores": {"dino_z": round(dino_z, 4), "clip_z": round(clip_z, 4), "fused": round(fused_exact, 4)},
                    "verdicts": verdicts,
                    "margins": margins,
                    "timings_ms": {
                        "preprocess": round(t_pre, 2), "dino": round(t_dino, 2), "knn": round(t_knn, 2),
                        "clip": round(t_clip, 2), "decision": round(t_dec, 2),
                    },
                })

            b_index = {
                "board": key,
                "auroc_fused": round(float(visa_rf[short]["mean_b"]["fused"]), 4),
                "patch_grid": 40,
                "taus": taus,
                "n": len(records),
                "items": records,
            }
            (bdir / "index.json").write_text(json.dumps(b_index), encoding="utf-8")
            b_bytes = sum(f.stat().st_size for f in bdir.rglob("*") if f.is_file())
            summary["boards"][key] = {"n": len(records), "size_mb": round(b_bytes / (1024 * 1024), 2)}
            summary["total_bytes"] += b_bytes
            print(f"[SIM EXPORT PASS] {key}: {len(records)} images, {summary['boards'][key]['size_mb']:.2f} MB")

    total_mb = summary["total_bytes"] / (1024 * 1024)
    print(f"[SIM EXPORT TOTAL] {total_mb:.2f} MB")
    if total_mb >= 40.0:
        raise AssertionError(f"Sim export exceeded 40 MB budget: {total_mb:.2f} MB")
    if results_json.is_file():
        shutil.copy2(results_json, out_dir.parent / "results_final.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export verified trace bundles for the static web UI.")
    p.add_argument("--key", default="visa_pcb4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ids", nargs="+", default=["auto"])
    p.add_argument("--sim", action="store_true", help="Export lightweight simulator assets for visa_pcb1 and visa_pcb4.")
    p.add_argument("--boards", nargs="+", default=["visa_pcb1", "visa_pcb4"])
    p.add_argument("--dump-dir", type=Path, default=DEFAULT_DUMP_DIR)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args(argv)

    if args.sim:
        export_sim_boards(tuple(args.boards), dump_dir=args.dump_dir, data_root=args.data_root, out_dir=args.out or Path("web/public/sim"), seed=args.seed, device=args.device)
        return 0

    out_dir = args.out or DEFAULT_OUT_DIR
    if args.ids == ["auto"]:
        cases = _select_auto_cases(args.dump_dir, seed=args.seed)
    else:
        cases = [{"id": f"{args.key}_{i}", "key": args.key, "index": int(i), "tag": "Custom", "reason": "User-selected index."} for i in args.ids]
    export_traces(cases, dump_dir=args.dump_dir, data_root=args.data_root, out_dir=out_dir, seed=args.seed, device=args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
