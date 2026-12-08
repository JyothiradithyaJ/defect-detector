"""Station inspection runner for v3 defect detection.

Note: The ``--watch`` folder stands in for PLC-triggered camera capture
(no camera hardware or driver code is used).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from v3.core.calibrate import LogisticCalibrator
from v3.core.conformal import ConformalError, conformal_threshold
from v3.core.contracts import Recipe, Result, Scorer
from v3.core.decide_review import decide_with_review
from v3.core.defect.knn import GlobalKNNScorer
from v3.core.fusion import BranchFuser
from v3.core.report import validate_result_contract

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]

def _list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _cast(val: str) -> Any:
    v = val.strip().strip('"').strip("'")
    if v.lower() in {"true", "false"}:
        return v.lower() == "true"
    for fn in (int, float):
        try:
            return fn(v)
        except ValueError:
            pass
    return v


def load_recipe(recipe_path: Path) -> dict[str, Any]:
    """Load station YAML recipe deterministically without requiring external YAML deps."""
    text = Path(recipe_path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
        if isinstance(data, dict):
            return data
    except ImportError:
        pass
    return {
        ln.split(":", 1)[0].strip(): _cast(ln.split(":", 1)[1])
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and ":" in ln
    }


def fit_conformal_tau(normal_scores: list[float] | np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Fit conformal tau from calibration normals; fall back to alpha=0.10 with notice when n < 19."""
    arr = np.asarray(normal_scores, dtype=np.float64).ravel()
    n = int(arr.size)
    eff_alpha = float(alpha)
    if n < 19:
        eff_alpha = 0.10
        print(f"Notice: n={n} < 19 calibration normals; using alpha=0.10 instead of {alpha}.")
    res = conformal_threshold(arr, alpha=eff_alpha)
    if res.threshold is None:
        raise ConformalError(f"Insufficient calibration normals (n={res.n}, k={res.k}, alpha={eff_alpha}).")
    return float(res.threshold), eff_alpha


class StationRunner:
    """Folder-watching inspection station using v3 core conformal & review logic."""

    def __init__(
        self,
        recipe_cfg: dict[str, Any],
        watch_dir: Path,
        out_dir: Path,
        scorer: Scorer | None = None,
        calibrator: LogisticCalibrator | None = None,
    ) -> None:
        self.recipe_cfg = dict(recipe_cfg)
        self.watch_dir, self.out_dir = Path(watch_dir), Path(out_dir)
        self.calibrator = calibrator or LogisticCalibrator()
        self.fuser = BranchFuser(w_d=1.0, w_c=0.0)
        layers = tuple(int(x) for x in self.recipe_cfg.get("dino_layers", [24]))
        self.layers: list[int] = list(layers)
        agg_r, topk_f = int(self.recipe_cfg.get("agg_radius", 1)), float(self.recipe_cfg.get("topk_frac", 0.001))
        if scorer is not None:
            self.scorer: Scorer = scorer
        elif layers == (24,):
            self.scorer = GlobalKNNScorer(agg_radius=agg_r, topk_frac=topk_f)
        else:
            from v3.core.dino_multilayer import MultiLayerKNNScorer
            self.scorer = MultiLayerKNNScorer(layers=layers, agg_radius=agg_r, topk_frac=topk_f)
        self.recipe_hash = _stable_hash(self.recipe_cfg)
        self.config_hash = _stable_hash({"scorer": self.recipe_cfg.get("scorer", "knn_global"), "recipe": self.recipe_hash})
        self.tau, self.alpha = 0.0, float(self.recipe_cfg.get("alpha", 0.05))
        self.calib_scores: list[float] = []
        self._seen_files: set[str] = {str(r.get("file", "")) for r in _read_jsonl(self.out_dir / "log.jsonl")}
        self._manifest: dict[str, dict[str, Any]] = {}
        for mpath in (self.watch_dir / "watch_manifest.json", self.watch_dir.parent / "watch_manifest.json"):
            if mpath.is_file():
                self._manifest = json.loads(mpath.read_text(encoding="utf-8"))
                break

    def initialize(self) -> float:
        """Fit scorer, normalizer, and conformal threshold tau from recipe refs and calib dirs."""
        ref_paths = _list_images(Path(str(self.recipe_cfg["refs_dir"])))
        calib_paths = _list_images(Path(str(self.recipe_cfg["calib_dir"])))
        if not ref_paths or not calib_paths:
            raise FileNotFoundError("Both refs_dir and calib_dir must contain at least one image.")
        with Image.open(ref_paths[0]) as im0:
            res_size = im0.convert("RGB").size
        ref_imgs = [Image.open(p).convert("RGB") for p in ref_paths]
        core_recipe = Recipe(name=str(self.recipe_cfg.get("name", "station")), template_path=str(ref_paths[0]), resolution=res_size, view="fixed", symmetry="none", stable_roi=[], rois=[])
        self.scorer.fit(ref_imgs, core_recipe)
        ref_raw = [float(self.scorer.score(im).image_score) for im in ref_imgs]
        calib_imgs = [Image.open(p).convert("RGB") for p in calib_paths]
        if hasattr(self.scorer, "fit_calibration"):
            self.scorer.fit_calibration(calib_imgs)
        calib_raw = [float(self.scorer.score(cim).image_score) for cim in calib_imgs]
        norm_mode = str(self.recipe_cfg.get("normaliser", "ref4"))
        self.fuser.fit(dino_normal_scores=calib_raw if (norm_mode == "calib" and calib_raw) else (ref_raw or calib_raw))
        self.calib_scores = [self.fuser.fuse_score(s, 0.0) for s in calib_raw]
        self.tau, self.alpha = fit_conformal_tau(self.calib_scores, alpha=float(self.recipe_cfg.get("alpha", 0.05)))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        state = {"tau": self.tau, "alpha": self.alpha, "calib_scores": self.calib_scores, "config_hash": self.config_hash, "recipe_hash": self.recipe_hash}
        (self.out_dir / "tau_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        return self.tau

    def process_once(self) -> list[dict[str, Any]]:
        """Process all unseen images in watch_dir and return logged records."""
        for sub in ("pass", "reject", "review"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)
        review_band_q = float(self.recipe_cfg.get("review_band_q", 0.10))
        review_u = 1.0 / (1.0 + max(abs(self.tau) * review_band_q, review_band_q))
        records: list[dict[str, Any]] = []
        log_path = self.out_dir / "log.jsonl"

        for img_path in _list_images(self.watch_dir):
            if img_path.name in self._seen_files:
                continue
            t0 = time.perf_counter()
            with Image.open(img_path) as im:
                raw_res = self.scorer.score(im.convert("RGB"))
            validate_result_contract(raw_res)
            fused_score = float(self.fuser.fuse_score(raw_res.image_score, 0.0))
            probability = float(self.calibrator.predict_proba(fused_score))
            margin = float(fused_score - self.tau)
            uncertainty = 1.0 / (1.0 + abs(margin))
            dec = decide_with_review(
                qc_passed=(raw_res.verdict != "RECAPTURE"), mismatches=raw_res.mismatches,
                image_score=fused_score, tau=self.tau, uncertainty=uncertainty, review_u=review_u, enabled=True,
            )
            final_res = Result(
                verdict=dec.verdict, mismatches=raw_res.mismatches, image_score=fused_score,  # type: ignore[arg-type]
                anomaly_map=raw_res.anomaly_map, meta={**raw_res.meta, "tau": self.tau, "margin": margin, "reason": dec.reason},
            )
            validate_result_contract(final_res)
            record = {
                "timestamp": _utc_now(), "file": img_path.name, "fused_score": fused_score,
                "probability": probability, "tau": self.tau, "margin": margin,
                "verdict": final_res.verdict, "config_hash": self.config_hash, "recipe_hash": self.recipe_hash,
                "layers": self.layers, "clip_weights_source": "disabled (w_c=0.0)",
                "seconds_per_image": float(time.perf_counter() - t0),
            }
            if img_path.name in self._manifest:
                record["is_defect"] = bool(self._manifest[img_path.name]["is_defect"])
            bucket = "pass" if final_res.verdict == "PASS" else ("review" if final_res.verdict == "REVIEW" else "reject")
            shutil.copy2(img_path, self.out_dir / bucket / img_path.name)
            if final_res.verdict == "REVIEW":
                (self.out_dir / "review" / f"{img_path.stem}.json").write_text(
                    json.dumps({**record, "reason": dec.reason, "uncertainty": uncertainty}, indent=2), encoding="utf-8"
                )
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            self._seen_files.add(img_path.name)
            records.append(record)
        return records

def apply_review_labels(out_dir: Path) -> list[dict[str, Any]]:
    """Read human-sorted files from out/review_labelled/{normal,defect}/ and append to out/review_labels.jsonl."""
    out = Path(out_dir)
    labels_path = out / "review_labels.jsonl"
    score_by_file = {str(r["file"]): float(r["fused_score"]) for r in _read_jsonl(out / "log.jsonl")}
    existing = {(str(r["file"]), str(r["label"])) for r in _read_jsonl(labels_path)}
    appended: list[dict[str, Any]] = []
    for label in ("normal", "defect"):
        for img_path in _list_images(out / "review_labelled" / label):
            if (img_path.name, label) in existing:
                continue
            rec = {"timestamp": _utc_now(), "file": img_path.name, "label": label, "fused_score": score_by_file.get(img_path.name)}
            with labels_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            existing.add((img_path.name, label))
            appended.append(rec)
    return appended


def recalibrate_tau(recipe_path: Path, out_dir: Path) -> tuple[float, float, float]:
    """Refit conformal tau from review_labels.jsonl normals + original calibration normals."""
    recipe_cfg = load_recipe(recipe_path)
    out = Path(out_dir)
    state_path = out / "tau_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing {state_path}; run station once before recalibrate.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    old_tau = float(state["tau"])
    calib_scores = [float(x) for x in state.get("calib_scores", [])]
    review_normals = [float(r["fused_score"]) for r in _read_jsonl(out / "review_labels.jsonl") if r.get("label") == "normal" and r.get("fused_score") is not None]
    combined = calib_scores + review_normals
    new_tau, eff_alpha = fit_conformal_tau(combined, alpha=float(recipe_cfg.get("alpha", 0.05)))
    expected_frr = float(np.mean(np.asarray(combined, dtype=np.float64) > new_tau)) if combined else eff_alpha
    state.update({"tau": new_tau, "alpha": eff_alpha, "calib_scores": combined, "expected_frr": expected_frr})
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"Recalibrated tau: old={old_tau:.6f} -> new={new_tau:.6f} | expected_frr={expected_frr:.4f} (alpha={eff_alpha})")
    return old_tau, new_tau, expected_frr


def prepare_demo_dataset(visa_root: Path, out_dir: Path, category: str = "pcb1", k_refs: int = 4) -> dict[str, int]:
    """Copy-only helper building refs/ (k=4), calib/, and watch/ from split_csv/1cls.csv."""
    root = Path(visa_root)
    csv_path = root / "split_csv" / "1cls.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"VisA split CSV not found: {csv_path}")
    train_normals: list[Path] = []
    test_images: list[tuple[Path, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("object", "")).strip() != category:
                continue
            split = str(row.get("split", row.get("set", ""))).strip().lower()
            label = str(row.get("label", "")).strip().lower()
            rel_img = Path(str(row.get("image", "")).strip())
            if split == "train" and label == "normal":
                train_normals.append(root / rel_img)
            elif split == "test":
                test_images.append((root / rel_img, label))
    train_normals.sort(key=lambda p: p.as_posix())
    test_images.sort(key=lambda item: item[0].as_posix())
    if len(train_normals) <= k_refs:
        raise ValueError(f"Need > {k_refs} train normal images for {category}, found {len(train_normals)}.")
    out = Path(out_dir)
    for sub, srcs in (("refs", train_normals[:k_refs]), ("calib", train_normals[k_refs:])):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for idx, src in enumerate(srcs):
            shutil.copy2(src, out / sub / f"{idx:04d}_{src.name}")
    (out / "watch").mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, Any]] = {}
    for idx, (src, lbl) in enumerate(test_images):
        fname = f"{idx:04d}_{src.name}"
        shutil.copy2(src, out / "watch" / fname)
        manifest[fname] = {"is_defect": lbl not in {"normal", "good", "0"}, "label": lbl}
    (out / "watch_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"refs": k_refs, "calib": len(train_normals) - k_refs, "watch": len(test_images)}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting default watch mode, review-apply, recalibrate, and prepare-demo."""
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else ""
    p = argparse.ArgumentParser(prog="v3.station.run")
    if cmd in {"review-apply", "recalibrate"}:
        if cmd == "recalibrate":
            p.add_argument("--recipe", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        ns = p.parse_args(args[1:])
        recalibrate_tau(ns.recipe, ns.out) if cmd == "recalibrate" else apply_review_labels(ns.out)
        return 0
    if cmd == "prepare-demo":
        p.add_argument("--visa-root", type=Path, default=Path("D:/data/VisA_20220922"))
        p.add_argument("--out-dir", type=Path, default=Path("D:/defect_cache/station_demo"))
        ns = p.parse_args(args[1:])
        prepare_demo_dataset(ns.visa_root, ns.out_dir)
        return 0
    for flag in ("--recipe", "--watch", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--once", action="store_true")
    p.add_argument("--poll-interval", type=float, default=1.0)
    ns = p.parse_args(args)
    runner = StationRunner(load_recipe(ns.recipe), ns.watch, ns.out)
    runner.initialize()
    while True:
        recs = runner.process_once()
        if ns.once:
            counts = {v: sum(1 for r in recs if r.get("verdict") == v) for v in ("PASS", "REVIEW", "REWORK", "REJECT")}
            labeled = [r for r in recs if "is_defect" in r]
            if labeled:
                defs = [r for r in labeled if r["is_defect"]]
                norms = [r for r in labeled if not r["is_defect"]]
                rec_rate = sum(1 for r in defs if r["verdict"] in {"REWORK", "REJECT"}) / len(defs) if defs else float("nan")
                frr = sum(1 for r in norms if r["verdict"] != "PASS") / len(norms) if norms else float("nan")
                lbl_str = f" | recall={rec_rate:.4f} frr={frr:.4f} (n={len(labeled)})"
            else:
                lbl_str = ""
            print(f"[STATION ONCE] tau={runner.tau:.6f} | counts={counts}{lbl_str} | config_hash={runner.config_hash} | recipe_hash={runner.recipe_hash}")
            return 0
        time.sleep(ns.poll_interval)


if __name__ == "__main__": raise SystemExit(main())
