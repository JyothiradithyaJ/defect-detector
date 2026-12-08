"""Unit tests for proxy dataset loaders and manifest CLI using synthetic tmp_path trees."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from v3.eval.proxy_datasets import (
    KEYS,
    VISA_EXPECTED_COUNTS,
    ProxySplit,
    Sample,
    load_autovi_dataset,
    load_dataset,
    load_loco_dataset,
    load_pcb_type_dataset,
    load_visa_board,
    sample_references_and_calibration,
    to_step5_samples,
)
from v3.eval.proxy_manifest import main as manifest_main
from v3.eval.splits import DatasetSample


def _touch_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_sampling_determinism_and_disjointness(tmp_path: Path) -> None:
    """Verify reference sampling and 50% calibration split are deterministic and disjoint."""
    normals = [_touch_bytes(tmp_path / f"img_{i:02d}.png", f"n{i}".encode()) for i in range(12)]
    refs_a, cal_a = sample_references_and_calibration(normals, k=4, ref_seed=0, cal_seed=42)
    refs_b, cal_b = sample_references_and_calibration(normals, k=4, ref_seed=0, cal_seed=42)

    assert refs_a == refs_b
    assert cal_a == cal_b
    assert len(refs_a) == 4
    assert len(cal_a) == 4  # 50% of remaining 8
    assert set(refs_a).isdisjoint(set(cal_a))


def test_autovi_dedupe_and_overlap_guard(tmp_path: Path) -> None:
    """Verify SHA-256 duplicates in test are dropped and recorded in manifest."""
    root = tmp_path / "engine_wiring"
    _touch_bytes(root / "train" / "good" / "t0.png", b"train_unique_0")
    _touch_bytes(root / "train" / "good" / "t1.png", b"train_dup_bytes")
    _touch_bytes(root / "train" / "good" / "t2.png", b"train_unique_2")
    _touch_bytes(root / "train" / "good" / "t3.png", b"train_unique_3")

    _touch_bytes(root / "test" / "good" / "dup.png", b"train_dup_bytes")
    _touch_bytes(root / "test" / "good" / "clean.png", b"test_clean_good")
    _touch_bytes(root / "test" / "fastening" / "bad.png", b"test_fastening_bad")

    split = load_autovi_dataset(root, k=2)
    assert len(split.excluded_duplicates) == 1
    assert split.excluded_duplicates[0]["test_path"].endswith("test/good/dup.png")
    assert len(split.test_samples) == 2
    assert all(isinstance(s, DatasetSample) for s in split.test_samples)
    assert {s.defect_type for s in split.test_samples} == {"good", "fastening"}


def test_visa_csv_windows_paths_and_board_count_assertion(tmp_path: Path) -> None:
    """Verify VisA reads 1cls.csv with forward slashes and checks board counts."""
    visa_root = tmp_path / "VisA_20220922"
    rows = [
        ("pcb1", "train", "normal", "pcb1/Data/Images/Normal/0000.JPG", ""),
        ("pcb1", "train", "normal", "pcb1/Data/Images/Normal/0001.JPG", ""),
        ("pcb1", "test", "normal", "pcb1/Data/Images/Normal/0002.JPG", ""),
        ("pcb1", "test", "anomaly", "pcb1/Data/Images/Anomaly/000.JPG", "pcb1/Data/Masks/Anomaly/000.png"),
    ]
    for _, _, _, im_rel, mk_rel in rows:
        _touch_bytes(visa_root / im_rel, im_rel.encode())
        if mk_rel:
            _touch_bytes(visa_root / mk_rel, mk_rel.encode())

    csv_path = visa_root / "split_csv" / "1cls.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object", "split", "label", "image", "mask"])
        w.writerows(rows)

    split = load_visa_board(visa_root, "pcb1", k=1, expected_counts={"pcb1": (3, 1)})
    assert len(split.train_normals) == 2
    assert len(split.references) == 1
    assert len(split.test_samples) == 2
    assert split.test_samples[1].mask_path is not None

    with pytest.raises(AssertionError, match="count mismatch"):
        load_visa_board(visa_root, "pcb1", k=1)  # default expects 1004/100


def test_loco_and_pcb_type_and_missing_folder_errors(tmp_path: Path) -> None:
    """Verify LOCO loader, PCB OBB/COCO crop extraction, and missing-folder errors."""
    loco_root = tmp_path / "splicing_connectors"
    for i in range(4):
        _touch_bytes(loco_root / "train" / "good" / f"g{i}.png", f"lg{i}".encode())
    _touch_bytes(loco_root / "test" / "good" / "tg0.png", b"tg0")
    _touch_bytes(loco_root / "test" / "logical_anomalies" / "la0.png", b"la0")
    _touch_bytes(loco_root / "test" / "structural_anomalies" / "sa0.png", b"sa0")

    loco_split = load_loco_dataset(loco_root, k=2)
    assert len(loco_split.test_samples) == 3
    assert {s.defect_type for s in loco_split.test_samples} == {"good", "logical_anomalies", "structural_anomalies"}

    pcb_root = tmp_path / "pcb_defect_v2" / "reannotated"
    _touch_bytes(pcb_root / "test" / "board1.jpg", b"pcb_img")
    coco = {
        "images": [{"id": 1, "file_name": "board1.jpg", "width": 100, "height": 80}],
        "categories": [{"id": 1, "name": "missing_hole"}],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "segmentation": [[10, 20, 30, 25, 28, 45, 8, 40]]}],
    }
    (pcb_root / "test" / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
    pcb_split = load_pcb_type_dataset(pcb_root)
    assert len(pcb_split.test_samples) == 1
    assert pcb_split.crop_boxes[pcb_split.test_samples[0].image_id] == (8, 20, 30, 45)
    assert pcb_split.references == []

    with pytest.raises(FileNotFoundError, match="Missing required"):
        load_loco_dataset(tmp_path / "nonexistent")


def test_pcb_type_yolo_obb_loader(tmp_path: Path) -> None:
    """Verify YOLO OBB loader reads data.yaml + labels/*.txt into axis-aligned normalized crops."""
    pcb_root = tmp_path / "pcb_defect_v2" / "reannotated" / "PCB-Defect-Reannotated"
    _touch_bytes(pcb_root / "train" / "images" / "50-1-1.jpg", b"pcb_yolo")
    (pcb_root / "data.yaml").write_text(
        "train: train/images\nnames:\n  0: missing_pad\n  4: spur\n", encoding="utf-8"
    )
    lbl = pcb_root / "train" / "labels" / "50-1-1.txt"
    lbl.parent.mkdir(parents=True, exist_ok=True)
    lbl.write_text("4 0.50 0.10 0.40 0.10 0.40 0.20 0.50 0.20\n", encoding="utf-8")

    split = load_pcb_type_dataset(tmp_path / "pcb_defect_v2" / "reannotated")
    assert len(split.test_samples) == 1
    assert split.test_samples[0].defect_type == "spur"
    assert split.crop_boxes[split.test_samples[0].image_id] == (0.40, 0.10, 0.50, 0.20)


def test_manifest_cli_writes_json_and_dry_run_writes_nothing(tmp_path: Path) -> None:
    """Verify manifest CLI creates manifest_<key>.json outside repo and --dry-run writes nothing."""
    data_root = tmp_path / "data"
    ew_root = data_root / "engine_wiring"
    for i in range(4):
        _touch_bytes(ew_root / "train" / "good" / f"t{i}.png", f"ew_t{i}".encode())
    _touch_bytes(ew_root / "test" / "good" / "tg.png", b"ew_tg")

    cfg_path = tmp_path / "datasets.yaml"
    out_dir = tmp_path / "proxy_out"
    cfg_path.write_text(
        f"data_root: {data_root.as_posix()}\n"
        f"manifest_dir: {out_dir.as_posix()}\n"
        f"protocol_path: v3/docs/PROTOCOL_PROXY_V1.md\n"
        f"datasets:\n"
        f"  autovi_ew:\n"
        f"    kind: autovi\n"
        f"    root: engine_wiring\n"
        f"    category: engine_wiring\n",
        encoding="utf-8",
    )
    assert manifest_main(["--config", str(cfg_path), "--dataset", "autovi_ew", "--k", "2", "--dry-run"]) == 0
    assert not out_dir.exists()

    assert manifest_main(["--config", str(cfg_path), "--dataset", "autovi_ew", "--k", "2"]) == 0
    mfile = out_dir / "manifest_autovi_ew.json"
    assert mfile.is_file()
    mdata = json.loads(mfile.read_text(encoding="utf-8"))
    assert mdata["counts"]["references"] == 2
    assert mdata["counts"]["calibration_normals"] == 1
    assert len(mdata["protocol_sha256"]) == 64


def test_load_dataset_contract_and_to_step5_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 0.1 contract: KEYS, load_dataset(autovi_ew/loco_sc/visa_pcb1), and to_step5_samples."""
    assert KEYS == ("visa_pcb1", "visa_pcb2", "visa_pcb3", "visa_pcb4", "loco_sc", "autovi_ew")
    ew_root = tmp_path / "engine_wiring"
    for i in range(4):
        _touch_bytes(ew_root / "train" / "good" / f"t{i}.png", f"ew_{i}".encode())
    _touch_bytes(ew_root / "train" / "good" / "dup.png", b"dup_bytes")
    _touch_bytes(ew_root / "test" / "good" / "dup_t.png", b"dup_bytes")
    _touch_bytes(ew_root / "test" / "good" / "ok.png", b"ew_ok")
    _touch_bytes(ew_root / "test" / "fastening" / "bad.png", b"ew_bad")

    sp1 = load_dataset("autovi_ew", str(tmp_path), k=2, seed=0)
    sp2 = load_dataset("autovi_ew", str(tmp_path), k=2, seed=0)
    assert isinstance(sp1, ProxySplit) and sp1 == sp2
    assert sp1.key == "autovi_ew" and sp1.k == 2 and sp1.seed == 0
    assert len(sp1.refs) == 2 and len(sp1.calib_normals) == 1
    assert set(sp1.refs).isdisjoint(set(sp1.calib_normals))
    assert len(sp1.excluded) == 1 and sp1.excluded[0].endswith("test/good/dup_t.png")
    assert all(isinstance(s, Sample) for s in sp1.test)
    assert {(s.label, s.dtype) for s in sp1.test} == {(0, "good"), (1, "fastening")}

    loco_nested = tmp_path / "splicing_connectors" / "splicing_connectors"
    for i in range(4):
        _touch_bytes(loco_nested / "train" / "good" / f"g{i}.png", f"l_{i}".encode())
    _touch_bytes(loco_nested / "test" / "good" / "tg.png", b"ltg")
    _touch_bytes(loco_nested / "test" / "logical_anomalies" / "la.png", b"lla")
    loco_sp = load_dataset("loco_sc", str(tmp_path), k=2, seed=3)
    assert len(loco_sp.refs) == 2 and len(loco_sp.test) == 2

    visa_root = tmp_path / "VisA_20220922"
    rows = [
        ("pcb1", "train", "normal", "pcb1/Data/Images/Normal/0.JPG", ""),
        ("pcb1", "train", "normal", "pcb1/Data/Images/Normal/1.JPG", ""),
        ("pcb1", "test", "normal", "pcb1/Data/Images/Normal/2.JPG", ""),
        ("pcb1", "test", "anomaly", "pcb1/Data/Images/Anomaly/0.JPG", ""),
    ]
    for _, _, _, im_rel, _ in rows:
        _touch_bytes(visa_root / im_rel, im_rel.encode())
    csv_path = visa_root / "split_csv" / "1cls.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object", "split", "label", "image", "mask"])
        w.writerows(rows)
    monkeypatch.setitem(VISA_EXPECTED_COUNTS, "pcb1", (3, 1))
    visa_sp = load_dataset("visa_pcb1", str(tmp_path), k=1, seed=0)
    assert len(visa_sp.refs) == 1 and len(visa_sp.test) == 2

    with pytest.raises(ValueError, match="Unknown dataset key"):
        load_dataset("unknown_key", str(tmp_path), k=1, seed=0)

    step5 = to_step5_samples(sp1.test + [Sample(path=str(ew_root / "test" / "good" / "x.png"), label=0, dtype="")])
    assert len(step5) == 3
    assert all(isinstance(d, DatasetSample) and isinstance(d.image_path, Path) for d in step5)
    assert step5[-1].defect_type == "good"
