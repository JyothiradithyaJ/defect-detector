"""Proxy dataset loaders matching step5 DatasetSample format (NO scoring, NO model calls)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from v3.eval.splits import DatasetSample, assert_disjoint_references_and_negatives

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VISA_EXPECTED_COUNTS: dict[str, tuple[int, int]] = {"pcb1": (1004, 100), "pcb2": (1001, 100), "pcb3": (1006, 100), "pcb4": (1005, 100)}
KEYS: tuple[str, ...] = ("visa_pcb1", "visa_pcb2", "visa_pcb3", "visa_pcb4", "loco_sc", "autovi_ew")


@dataclass(frozen=True)
class Sample:
    """Contract 0.1 sample record."""
    path: str
    label: int  # 0 normal, 1 anomalous
    dtype: str = ""  # defect type or "good"; "" if unknown


@dataclass
class ProxySplit:
    """Contract 0.1 split container."""
    key: str
    k: int
    seed: int
    refs: list[str]
    calib_normals: list[str]
    test: list[Sample]
    excluded: list[str]


@dataclass(frozen=True)
class ProxyDatasetSplit:
    """Loaded proxy dataset split compatible with step5_compare.py."""
    key: str
    kind: str
    category: str
    train_normals: list[Path]
    references: list[Path]
    calibration_normals: list[Path]
    test_samples: list[DatasetSample]
    excluded_duplicates: list[dict[str, str]] = field(default_factory=list)
    crop_boxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    all_files: list[Path] = field(default_factory=list)


def load_datasets_config(config_path: Path) -> dict[str, Any]:
    """Load dataset roots and keys from v3/config/datasets.yaml."""
    if not config_path.is_file(): raise FileNotFoundError(f"Datasets config not found: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "datasets" not in data: raise ValueError(f"Invalid datasets.yaml structure in {config_path}")
    return data


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading all bytes into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""): h.update(chunk)
    return h.hexdigest()


def sample_references_and_calibration(
    train_normals: Sequence[Path], k: int = 4, ref_seed: int = 0, cal_seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Sample k reference normals (ref_seed) and disjoint 50% calibration normals (cal_seed)."""
    sorted_normals = sorted(train_normals, key=lambda p: p.as_posix())
    if k < 0 or k > len(sorted_normals):
        raise ValueError(f"Requested k={k} references, but only {len(sorted_normals)} train normals exist.")
    references = random.Random(ref_seed).sample(sorted_normals, k)
    ref_set = set(references)
    remaining = [p for p in sorted_normals if p not in ref_set]
    calibration = random.Random(cal_seed).sample(remaining, len(remaining) // 2)
    if set(references).intersection(set(calibration)): raise AssertionError("Reference and calibration normal sets overlap.")
    return references, calibration


def _iter_images(folder: Path) -> list[Path]:
    if not folder.is_dir(): return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _require_dir(path: Path, label: str) -> None:
    if not path.is_dir(): raise FileNotFoundError(f"Missing required {label} folder: {path}")


def _resolve_rel_posix(root: Path, rel_str: str) -> Path:
    parts = PurePosixPath(rel_str.replace("\\", "/").strip()).parts
    return root.joinpath(*parts)


def _finalize_normal_split(
    key: str, kind: str, category: str, train_normals: list[Path], test_samples: list[DatasetSample],
    k: int, ref_seed: int, cal_seed: int, excluded: list[dict[str, str]] | None = None,
) -> ProxyDatasetSplit:
    train_sorted = sorted(train_normals, key=lambda p: p.as_posix())
    assert_disjoint_references_and_negatives([str(p.resolve()) for p in train_sorted], [str(s.image_path.resolve()) for s in test_samples if s.label == 0])
    refs, cal = sample_references_and_calibration(train_sorted, k=k, ref_seed=ref_seed, cal_seed=cal_seed)
    all_files = sorted(train_sorted + [s.image_path for s in test_samples], key=lambda p: p.as_posix())
    return ProxyDatasetSplit(key, kind, category, train_sorted, refs, cal, test_samples, excluded or [], all_files=all_files)


def load_visa_board(
    visa_root: Path, board: str, split_csv_rel: str = "split_csv/1cls.csv",
    k: int = 4, ref_seed: int = 0, cal_seed: int = 42,
    expected_counts: dict[str, tuple[int, int]] | None = VISA_EXPECTED_COUNTS,
) -> ProxyDatasetSplit:
    """Load a VisA board strictly from split_csv/1cls.csv and assert board counts."""
    _require_dir(visa_root, "VisA root")
    csv_path = _resolve_rel_posix(visa_root, split_csv_rel)
    if not csv_path.is_file(): raise FileNotFoundError(f"Missing VisA split CSV: {csv_path}")

    train_normals, test_samples, total_norm, total_anom = [], [], 0, 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["object"].strip() != board: continue
            split_name, lbl_str = row["split"].strip().lower(), row["label"].strip().lower()
            is_anom = lbl_str not in {"normal", "good", "0"}
            label = 1 if is_anom else 0
            img_path = _resolve_rel_posix(visa_root, row["image"])
            if not img_path.is_file(): raise FileNotFoundError(f"VisA image listed in 1cls.csv not found: {img_path}")
            mask_rel = (row.get("mask") or "").strip()
            mask_path = _resolve_rel_posix(visa_root, mask_rel) if (is_anom and mask_rel) else None
            total_norm += int(label == 0)
            total_anom += int(label == 1)
            if split_name == "train" and label == 0: train_normals.append(img_path)
            elif split_name == "test":
                defect_type = "anomaly" if label == 1 else "good"
                test_samples.append(DatasetSample(f"{board}/{split_name}/{defect_type}/{img_path.name}", board, defect_type, label, img_path, mask_path))

    if expected_counts is not None and board in expected_counts and (total_norm, total_anom) != expected_counts[board]:
        exp_norm, exp_anom = expected_counts[board]
        raise AssertionError(f"VisA {board} count mismatch: got normal={total_norm}, anom={total_anom}; expected {exp_norm}/{exp_anom}")
    return _finalize_normal_split(f"visa_{board}", "visa", board, train_normals, test_samples, k, ref_seed, cal_seed)


def _find_loco_mask(gt_dir: Path, defect_type: str, img_path: Path) -> Path | None:
    if not gt_dir.is_dir(): return None
    cand_dir = gt_dir / defect_type / img_path.stem
    if cand_dir.is_dir():
        masks = _iter_images(cand_dir)
        if masks: return masks[0]
    for suffix in (f"{img_path.stem}_mask{img_path.suffix}", f"{img_path.stem}.png"):
        cand = gt_dir / defect_type / suffix
        if cand.is_file(): return cand
    return None


def _load_folder_dataset(root: Path, key: str, kind: str, category: str, k: int, ref_seed: int, cal_seed: int, dedupe: bool) -> ProxyDatasetSplit:
    """Shared loader for folder-structured datasets (LOCO, AutoVI) with optional SHA-256 dedupe."""
    _require_dir(root, f"{kind} root")
    train_dir, test_dir, gt_dir = root / "train" / "good", root / "test", root / "ground_truth"
    _require_dir(train_dir, f"{kind} train/good"); _require_dir(test_dir, f"{kind} test")
    train_normals = _iter_images(train_dir)
    train_hashes = {sha256_file(p): p for p in reversed(train_normals)} if dedupe else {}
    excluded, test_samples, kept_hashes = [], [], set()

    for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        defect_type, label = sub.name, (0 if sub.name == "good" else 1)
        for img_path in _iter_images(sub):
            if dedupe:
                h = sha256_file(img_path)
                if h in train_hashes:
                    excluded.append({"test_path": img_path.as_posix(), "matched_train_path": train_hashes[h].as_posix(), "sha256": h})
                    continue
                kept_hashes.add(h)
            mask_path = _find_loco_mask(gt_dir, defect_type, img_path) if label == 1 else None
            test_samples.append(DatasetSample(f"{category}/{defect_type}/{img_path.name}", category, defect_type, label, img_path, mask_path))

    if dedupe and kept_hashes.intersection(train_hashes.keys()): raise AssertionError("Train/test hash overlap remains after dedupe")
    return _finalize_normal_split(key, kind, category, train_normals, test_samples, k, ref_seed, cal_seed, excluded)


def load_loco_dataset(loco_root: Path, category: str = "splicing_connectors", k: int = 4, ref_seed: int = 0, cal_seed: int = 42) -> ProxyDatasetSplit:
    """Load MVTec LOCO category (train/good + test/{good,logical_anomalies,structural_anomalies})."""
    return _load_folder_dataset(loco_root, "loco_sc", "loco", category, k, ref_seed, cal_seed, dedupe=False)


def load_autovi_dataset(autovi_root: Path, category: str = "engine_wiring", k: int = 4, ref_seed: int = 0, cal_seed: int = 42) -> ProxyDatasetSplit:
    """Load AutoVI category with SHA-256 deduplication between train/good and test."""
    return _load_folder_dataset(autovi_root, "autovi_ew", "autovi", category, k, ref_seed, cal_seed, dedupe=True)


def load_dataset(key: str, data_root: str, k: int, seed: int) -> ProxySplit:
    """Load a proxy dataset by contract key into a ProxySplit."""
    if key not in KEYS: raise ValueError(f"Unknown dataset key '{key}'. Expected one of {KEYS}")
    root, cal_seed = Path(data_root), seed + 42
    if key.startswith("visa_"):
        visa_dir = root / "VisA_20220922"
        if not visa_dir.is_dir() and (root / "split_csv" / "1cls.csv").is_file(): visa_dir = root
        split = load_visa_board(visa_dir, board=key.removeprefix("visa_"), k=k, ref_seed=seed, cal_seed=cal_seed, expected_counts=VISA_EXPECTED_COUNTS)
    elif key == "loco_sc":
        nested = root / "splicing_connectors" / "splicing_connectors"
        loco_dir = nested if (nested / "train" / "good").is_dir() else (root / "splicing_connectors")
        split = load_loco_dataset(loco_dir, k=k, ref_seed=seed, cal_seed=cal_seed)
    else:
        split = load_autovi_dataset(root / "engine_wiring", k=k, ref_seed=seed, cal_seed=cal_seed)
    return ProxySplit(
        key=key, k=k, seed=seed,
        refs=[p.as_posix() for p in split.references], calib_normals=[p.as_posix() for p in split.calibration_normals],
        test=[Sample(path=s.image_path.as_posix(), label=s.label, dtype=s.defect_type) for s in split.test_samples],
        excluded=[d["test_path"] for d in split.excluded_duplicates],
    )


def to_step5_samples(samples: list[Sample]) -> list[DatasetSample]:
    """Convert contract Sample records to DatasetSample objects for step5_compare."""
    return [
        DatasetSample((p := Path(s.path)).as_posix(), p.parent.parent.name or "proxy", s.dtype or ("good" if s.label == 0 else "anomaly"), int(s.label), p, None)
        for s in samples
    ]


def _extract_axis_aligned_bbox(ann: dict[str, Any], img_w: int | None, img_h: int | None) -> tuple[int, int, int, int]:
    """Convert COCO polygon/OBB or bbox annotation into axis-aligned (xmin, ymin, xmax, ymax)."""
    seg, obb, bbox = ann.get("segmentation"), ann.get("obb"), ann.get("bbox")
    if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
        pts = seg[0]; x0, y0, x1, y1 = min(pts[0::2]), min(pts[1::2]), max(pts[0::2]), max(pts[1::2])
    elif isinstance(obb, list) and len(obb) == 8: x0, y0, x1, y1 = min(obb[0::2]), min(obb[1::2]), max(obb[0::2]), max(obb[1::2])
    elif isinstance(bbox, list) and len(bbox) == 4: x0, y0, x1, y1 = bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]
    elif isinstance(bbox, list) and len(bbox) == 5:
        cx, cy, bw, bh, ang = bbox
        c, s = abs(math.cos(ang)), abs(math.sin(ang))
        hw, hh = 0.5 * (bw * c + bh * s), 0.5 * (bw * s + bh * c)
        x0, y0, x1, y1 = cx - hw, cy - hh, cx + hw, cy + hh
    else: raise ValueError(f"Unsupported annotation geometry in {ann.get('id')}")
    ix0, iy0, ix1, iy1 = int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1))
    if img_w is not None: ix0, ix1 = max(0, ix0), min(img_w, ix1)
    if img_h is not None: iy0, iy1 = max(0, iy0), min(img_h, iy1)
    return ix0, iy0, max(ix0 + 1, ix1), max(iy0 + 1, iy1)


def _load_pcb_yolo_obb(yaml_path: Path, category: str) -> ProxyDatasetSplit:
    """Load YOLO OBB dataset from data.yaml + split/images + split/labels/*.txt."""
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names_raw = cfg.get("names", {})
    names = {int(k): str(v) for k, v in (enumerate(names_raw) if isinstance(names_raw, list) else names_raw.items())}
    base = yaml_path.parent
    test_samples, crop_boxes, seen_files = [], {}, set()
    for split_key in ("train", "valid", "val", "test"):
        rel_img = cfg.get(split_key)
        split_dir = _resolve_rel_posix(base, str(rel_img)).parent if rel_img else base / split_key
        img_dir, lbl_dir = split_dir / "images", split_dir / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir(): continue
        imgs_by_stem = {p.stem: p for p in _iter_images(img_dir)}
        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            img_path = imgs_by_stem.get(lbl_file.stem)
            if img_path is None: continue
            seen_files.add(img_path)
            for idx, line in enumerate(lbl_file.read_text(encoding="utf-8").splitlines()):
                parts = line.strip().split()
                if len(parts) < 5: continue
                cls_id, coords = int(parts[0]), [float(x) for x in parts[1:]]
                bbox = (min(coords[0::2]), min(coords[1::2]), max(coords[0::2]), max(coords[1::2])) if len(coords) >= 8 else (coords[0] - 0.5 * coords[2], coords[1] - 0.5 * coords[3], coords[0] + 0.5 * coords[2], coords[1] + 0.5 * coords[3])
                sid = f"{category}/{split_dir.name}/{img_path.stem}_ann{idx}"
                crop_boxes[sid] = bbox
                test_samples.append(DatasetSample(sid, category, names[cls_id], 1, img_path, None))
    return ProxyDatasetSplit("pcb_type", "pcb_type", category, [], [], [], test_samples, crop_boxes=crop_boxes, all_files=sorted(seen_files, key=lambda p: p.as_posix()))


def load_pcb_type_dataset(pcb_root: Path, category: str = "pcb_defect") -> ProxyDatasetSplit:
    """Load PCB-Defect reannotated YOLO-OBB (data.yaml) or COCO/OBB JSON as axis-aligned crops."""
    _require_dir(pcb_root, "PCB-Defect root")
    yaml_files = sorted(pcb_root.rglob("data.yaml"))
    if yaml_files: return _load_pcb_yolo_obb(yaml_files[0], category=category)
    json_files = sorted(pcb_root.rglob("*.json"))
    if not json_files: raise FileNotFoundError(f"No data.yaml or COCO/OBB JSON annotations found under {pcb_root}")
    test_samples, crop_boxes, seen_files = [], {}, set()
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        cats = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}
        imgs = {int(im["id"]): im for im in data.get("images", [])}
        split_tag = jf.parent.name if jf.parent != pcb_root else jf.stem
        for ann in data.get("annotations", []):
            im_info = imgs[int(ann["image_id"])]
            img_path = _resolve_rel_posix(jf.parent, str(im_info["file_name"]))
            if not img_path.is_file(): img_path = _resolve_rel_posix(pcb_root, str(im_info["file_name"]))
            if not img_path.is_file(): raise FileNotFoundError(f"PCB-Defect image not found: {img_path}")
            seen_files.add(img_path)
            sid = f"{category}/{split_tag}/{img_path.stem}_ann{ann['id']}"
            crop_boxes[sid] = _extract_axis_aligned_bbox(ann, im_info.get("width"), im_info.get("height"))
            test_samples.append(DatasetSample(sid, category, cats[int(ann["category_id"])], 1, img_path, None))
    return ProxyDatasetSplit("pcb_type", "pcb_type", category, [], [], [], test_samples, crop_boxes=crop_boxes, all_files=sorted(seen_files, key=lambda p: p.as_posix()))
