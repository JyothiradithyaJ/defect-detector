"""CLI to build proxy dataset manifest JSONs outside the repo (NO scoring, NO model calls)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v3.eval.proxy_datasets import (
    ProxyDatasetSplit,
    load_autovi_dataset,
    load_datasets_config,
    load_loco_dataset,
    load_pcb_type_dataset,
    load_visa_board,
    sha256_file,
)

DEFAULT_DATASETS_YAML = PROJECT_ROOT / "v3" / "config" / "datasets.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build proxy dataset manifest JSON files.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DATASETS_YAML, help="Path to datasets.yaml.")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset key to build (e.g. visa_pcb1).")
    parser.add_argument("--all", action="store_true", help="Build manifests for all datasets in config.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to datasets.yaml).")
    parser.add_argument("--k", type=int, default=4, help="Number of reference normals (default 4).")
    parser.add_argument("--ref-seed", type=int, default=0, help="Reference sampling seed (default 0).")
    parser.add_argument("--cal-seed", type=int, default=42, help="Calibration sampling seed (default 42).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned manifest output without writing.")
    return parser.parse_args(argv)


def load_split_by_key(
    cfg: dict[str, Any],
    key: str,
    k: int = 4,
    ref_seed: int = 0,
    cal_seed: int = 42,
) -> ProxyDatasetSplit:
    """Dispatch dataset loader based on key and entry kind in datasets.yaml."""
    datasets = cfg["datasets"]
    if key not in datasets:
        raise KeyError(f"Unknown dataset key '{key}'. Available: {sorted(datasets.keys())}")
    entry = datasets[key]
    data_root = Path(cfg["data_root"])
    ds_root = data_root / Path(entry["root"])
    kind = str(entry["kind"])
    cat = str(entry["category"])

    if kind == "visa":
        return load_visa_board(
            visa_root=ds_root,
            board=cat,
            split_csv_rel=str(entry.get("split_csv", "split_csv/1cls.csv")),
            k=k,
            ref_seed=ref_seed,
            cal_seed=cal_seed,
        )
    if kind == "loco":
        return load_loco_dataset(loco_root=ds_root, category=cat, k=k, ref_seed=ref_seed, cal_seed=cal_seed)
    if kind == "autovi":
        return load_autovi_dataset(autovi_root=ds_root, category=cat, k=k, ref_seed=ref_seed, cal_seed=cal_seed)
    if kind == "pcb_type":
        return load_pcb_type_dataset(pcb_root=ds_root, category=cat)
    raise ValueError(f"Unsupported dataset kind '{kind}' for key '{key}'")


def build_manifest_dict(
    split: ProxyDatasetSplit,
    protocol_path: Path,
    k: int,
    ref_seed: int,
    cal_seed: int,
) -> dict[str, Any]:
    """Build manifest dictionary containing counts, SHA-256 digests, and excluded duplicates."""
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Protocol file not found: {protocol_path}")
    protocol_sha = sha256_file(protocol_path)

    sorted_paths = sorted(p.as_posix() for p in split.all_files)
    file_list_sha = hashlib.sha256("\n".join(sorted_paths).encode("utf-8")).hexdigest()

    n_test_norm = sum(1 for s in split.test_samples if s.label == 0)
    n_test_anom = sum(1 for s in split.test_samples if s.label == 1)
    by_type = dict(sorted(Counter(s.defect_type for s in split.test_samples).items()))

    sample_entries: list[dict[str, Any]] = []
    for s in split.test_samples:
        item: dict[str, Any] = {
            "image_id": s.image_id,
            "defect_type": s.defect_type,
            "label": s.label,
            "image_path": s.image_path.as_posix(),
            "mask_path": s.mask_path.as_posix() if s.mask_path is not None else None,
        }
        if s.image_id in split.crop_boxes:
            item["crop_bbox"] = list(split.crop_boxes[s.image_id])
        sample_entries.append(item)

    return {
        "dataset_key": split.key,
        "kind": split.kind,
        "category": split.category,
        "protocol_path": protocol_path.as_posix(),
        "protocol_sha256": protocol_sha,
        "k_refs": k,
        "ref_seed": ref_seed,
        "cal_seed": cal_seed,
        "sorted_file_list_sha256": file_list_sha,
        "counts": {
            "train_normals_total": len(split.train_normals),
            "references": len(split.references),
            "calibration_normals": len(split.calibration_normals),
            "test_total": len(split.test_samples),
            "test_normal": n_test_norm,
            "test_anomalous": n_test_anom,
            "test_by_defect_type": by_type,
            "excluded_duplicates": len(split.excluded_duplicates),
        },
        "excluded_duplicates": split.excluded_duplicates,
        "references": [p.as_posix() for p in split.references],
        "calibration_normals": [p.as_posix() for p in split.calibration_normals],
        "test_samples": sample_entries,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_datasets_config(args.config)
    keys = list(cfg["datasets"].keys()) if args.all else ([args.dataset] if args.dataset else [])
    if not keys:
        raise ValueError("Specify --dataset <key> or --all.")

    out_dir = args.output_dir or Path(cfg["manifest_dir"])
    proto_raw = Path(cfg["protocol_path"])
    protocol_path = proto_raw if proto_raw.is_absolute() else (PROJECT_ROOT / proto_raw)

    if args.dry_run:
        print(f"[DRY-RUN] proxy_manifest.py: keys={keys}, out_dir={out_dir}, k={args.k}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for key in keys:
        split = load_split_by_key(cfg, key, k=args.k, ref_seed=args.ref_seed, cal_seed=args.cal_seed)
        manifest = build_manifest_dict(split, protocol_path, k=args.k, ref_seed=args.ref_seed, cal_seed=args.cal_seed)
        out_path = out_dir / f"manifest_{key}.json"
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Wrote {out_path} (test={manifest['counts']['test_total']}, deduped={manifest['counts']['excluded_duplicates']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
