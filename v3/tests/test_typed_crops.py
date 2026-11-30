"""Unit tests for v3.eval.typed_crops using synthetic PIL images and stub CLIP scorer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from v3.core.prompt_scoring import load_vocabulary_yaml
from v3.eval.proxy_datasets import load_pcb_type_dataset
from v3.eval.typed_crops import (
    PCB_CLASSES,
    bootstrap_accuracy_ci,
    crop_box_with_margin,
    evaluate_typed_crops,
    extract_crop,
    main as typed_crops_main,
    select_prompts_on_train_val,
    split_instances_by_tag,
)

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "missing_pad": (220, 30, 30),
    "mouse_bite": (30, 220, 30),
    "open_circuit": (30, 30, 220),
    "short": (220, 220, 30),
    "spur": (220, 30, 220),
    "spurious_copper": (30, 220, 220),
}


def _write_vocab_yaml(path: Path) -> Path:
    lines = ["normal:", "  - clean pcb surface"]
    lines.append("defects:")
    for cls_name in PCB_CLASSES:
        lines.append(f"  {cls_name}:")
        lines.append(f"    - {cls_name} defect")
        lines.append(f"    - pcb {cls_name} anomaly")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_synthetic_board(
    img_path: Path,
    cls_name: str,
    box_norm: tuple[float, float, float, float] = (0.40, 0.40, 0.60, 0.60),
    size: tuple[int, int] = (100, 100),
) -> None:
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(128, 128, 128))
    arr = np.array(img)
    x0 = int(box_norm[0] * size[0])
    y0 = int(box_norm[1] * size[1])
    x1 = int(box_norm[2] * size[0])
    y1 = int(box_norm[3] * size[1])
    arr[y0:y1, x0:x1] = CLASS_COLORS[cls_name]
    Image.fromarray(arr).save(img_path)


def _stub_color_scorer(crops: Sequence[Image.Image], texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic CPU stub scorer mapping crop center color and class text to 6D unit vectors."""
    cls_list = list(PCB_CLASSES)
    d = len(cls_list)

    img_embs = np.zeros((len(crops), d), dtype=np.float64)
    for i, crop in enumerate(crops):
        arr = np.asarray(crop, dtype=np.float64)
        mean_rgb = arr.mean(axis=(0, 1))
        dists = [float(np.linalg.norm(mean_rgb - np.array(CLASS_COLORS[c], dtype=np.float64))) for c in cls_list]
        best = int(np.argmin(dists))
        img_embs[i, best] = 1.0

    txt_embs = np.zeros((len(texts), d), dtype=np.float64)
    for j, txt in enumerate(texts):
        low = txt.lower()
        matched = False
        for c in sorted(cls_list, key=len, reverse=True):
            if c in low:
                k = cls_list.index(c)
                txt_embs[j, k] = 1.0 if not low.startswith("pcb ") else 0.9
                matched = True
                break
        if not matched:
            txt_embs[j, :] = 1.0 / np.sqrt(d)
        norm = float(np.linalg.norm(txt_embs[j]))
        if norm > 0.0:
            txt_embs[j] /= norm
    return img_embs, txt_embs


def _build_synthetic_yolo_dataset(root: Path, include_test: bool = True) -> Path:
    pcb_root = root / "pcb_defect_v2" / "reannotated"
    splits = ["train", "valid", "test"] if include_test else ["train"]
    yaml_lines = [f"{s}: {s}/images" for s in splits]
    yaml_lines.append("names:")
    for idx, name in enumerate(PCB_CLASSES):
        yaml_lines.append(f"  {idx}: {name}")
    pcb_root.mkdir(parents=True, exist_ok=True)
    (pcb_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    for split_name in splits:
        for idx, cls_name in enumerate(PCB_CLASSES):
            stem = f"{split_name}_{idx}_{cls_name}"
            img_p = pcb_root / split_name / "images" / f"{stem}.png"
            lbl_p = pcb_root / split_name / "labels" / f"{stem}.txt"
            lbl_p.parent.mkdir(parents=True, exist_ok=True)
            _make_synthetic_board(img_p, cls_name)
            lbl_p.write_text(f"{idx} 0.40 0.40 0.60 0.40 0.60 0.60 0.40 0.60\n", encoding="utf-8")
    return pcb_root


def test_crop_box_with_10pct_margin_and_clamping(tmp_path: Path) -> None:
    """Verify 10% margin expansion and clamping to [0, W] x [0, H], never full-board."""
    assert crop_box_with_margin((0.40, 0.40, 0.60, 0.60), 100, 100, margin_frac=0.10) == (38, 38, 62, 62)
    assert crop_box_with_margin((0.0, 0.0, 0.20, 0.20), 100, 100, margin_frac=0.10) == (0, 0, 22, 22)
    assert crop_box_with_margin((0.80, 0.80, 1.0, 1.0), 100, 100, margin_frac=0.10) == (78, 78, 100, 100)

    img_p = tmp_path / "board.png"
    _make_synthetic_board(img_p, "spur", size=(100, 100))
    crop = extract_crop(img_p, (0.40, 0.40, 0.60, 0.60), margin_frac=0.10)
    assert crop.size == (24, 24)


def test_evaluate_typed_crops_disjoint_selection_and_exploratory_row(tmp_path: Path) -> None:
    """Verify train+val-only prompt selection, test 95% CI, confusion matrix, and EXPLORATORY row."""
    pcb_root = _build_synthetic_yolo_dataset(tmp_path, include_test=True)
    vocab = load_vocabulary_yaml(_write_vocab_yaml(tmp_path / "vocab.yaml"))
    split = load_pcb_type_dataset(pcb_root)

    train_val, test_samples = split_instances_by_tag(split.test_samples)
    assert len(train_val) == 12
    assert len(test_samples) == 6
    assert {s.image_id for s in train_val}.isdisjoint({s.image_id for s in test_samples})

    # Verify prompt selection never touches test samples
    seen_crops: list[tuple[int, int]] = []

    def _tracking_scorer(crops: Sequence[Image.Image], texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        seen_crops.extend(c.size for c in crops)
        return _stub_color_scorer(crops, texts)

    selected_vocab, sel_info = select_prompts_on_train_val(train_val, split.crop_boxes, vocab, _tracking_scorer)
    assert len(seen_crops) == len(train_val)
    assert sel_info["train_val_acc"] == 1.0
    assert list(selected_vocab.defects.keys()) == list(PCB_CLASSES)

    report = evaluate_typed_crops(split, vocab, _stub_color_scorer, margin_frac=0.10, n_resamples=1000, seed=0)
    rows = {r["split_name"]: r for r in report["rows"]}
    assert "test" in rows
    assert "all instances" in rows
    assert rows["test"]["status"] == "CONFIRMATORY"
    assert rows["test"]["n_instances"] == 6
    assert rows["test"]["top1_accuracy"] == 1.0
    assert rows["test"]["above_chance_ci"] is True
    assert len(rows["test"]["confusion_matrix"]) == 6
    assert rows["all instances"]["status"] == "EXPLORATORY"
    assert rows["all instances"]["n_instances"] == 18


def test_bootstrap_determinism_and_no_test_split(tmp_path: Path) -> None:
    """Verify deterministic bootstrap CI (seed 0) and handling when dataset has only train/."""
    acc_a = bootstrap_accuracy_ci(["a", "b", "a", "b"], ["a", "a", "a", "b"], n_resamples=1000, seed=0)
    acc_b = bootstrap_accuracy_ci(["a", "b", "a", "b"], ["a", "a", "a", "b"], n_resamples=1000, seed=0)
    assert acc_a == acc_b
    assert acc_a[0] == 0.75

    pcb_root = _build_synthetic_yolo_dataset(tmp_path, include_test=False)
    vocab = load_vocabulary_yaml(_write_vocab_yaml(tmp_path / "vocab.yaml"))
    split = load_pcb_type_dataset(pcb_root)
    report = evaluate_typed_crops(split, vocab, _stub_color_scorer)
    rows = {r["split_name"]: r for r in report["rows"]}
    assert rows["test"]["n_instances"] == 0
    assert rows["test"]["top1_accuracy"] is None
    assert rows["all instances"]["status"] == "EXPLORATORY"
    assert rows["all instances"]["n_instances"] == 6


def test_cli_dry_run_and_output_with_stub_scorer(tmp_path: Path) -> None:
    """Verify --dry-run writes nothing and live CLI with stub scorer writes JSON report."""
    _build_synthetic_yolo_dataset(tmp_path, include_test=True)
    vocab_path = _write_vocab_yaml(tmp_path / "vocab.yaml")
    cfg_path = tmp_path / "datasets.yaml"
    out_path = tmp_path / "out" / "typed_crops.json"
    cfg_path.write_text(
        f"data_root: {tmp_path.as_posix()}\n"
        f"datasets:\n"
        f"  pcb_type:\n"
        f"    kind: pcb_type\n"
        f"    root: pcb_defect_v2/reannotated\n"
        f"    category: pcb_defect\n",
        encoding="utf-8",
    )

    rc_dry = typed_crops_main(
        ["--config", str(cfg_path), "--vocab", str(vocab_path), "--output", str(out_path), "--dry-run"]
    )
    assert rc_dry == 0
    assert not out_path.exists()

    rc_live = typed_crops_main(
        ["--config", str(cfg_path), "--vocab", str(vocab_path), "--output", str(out_path)],
        scorer=_stub_color_scorer,
    )
    assert rc_live == 0
    assert out_path.is_file()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert any(r["split_name"] == "all instances" and r["status"] == "EXPLORATORY" for r in payload["rows"])
