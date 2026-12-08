"""Zero-shot CLIP classification on typed defect crops (PROTOCOL_PROXY_V1 H7)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

from v3.core.prompt_scoring import (
    DefectTypeResult,
    VocabularyData,
    aggregate_defect_types,
    load_vocabulary_yaml,
    score_phrases,
)
from v3.eval.proxy_datasets import ProxyDatasetSplit, load_datasets_config, load_pcb_type_dataset
from v3.eval.splits import DatasetSample

DEFAULT_DATASETS_YAML = PROJECT_ROOT / "v3" / "config" / "datasets.yaml"
PCB_CLASSES: tuple[str, ...] = ("missing_pad", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper")

# Callable(crops, texts) -> (image_embs [N, D], text_embs [M, D]), both L2-normalized.
ClipEmbedScorer = Callable[[Sequence[Image.Image], Sequence[str]], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class CropEvalRow:
    """Evaluation summary for a split (test or EXPLORATORY all-instances)."""

    split_name: str
    status: str
    n_instances: int
    top1_accuracy: float | None
    ci_95_low: float | None
    ci_95_high: float | None
    chance_level: float
    above_chance_ci: bool | None
    confusion_matrix: list[list[int]]
    class_names: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_name": self.split_name,
            "status": self.status,
            "n_instances": self.n_instances,
            "top1_accuracy": self.top1_accuracy,
            "ci_95": [self.ci_95_low, self.ci_95_high] if self.ci_95_low is not None else None,
            "chance_level": self.chance_level,
            "above_chance_ci": self.above_chance_ci,
            "class_names": self.class_names,
            "confusion_matrix": self.confusion_matrix,
        }


def crop_box_with_margin(
    box: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    margin_frac: float = 0.10,
    normalized: bool | None = None,
) -> tuple[int, int, int, int]:
    """Expand an axis-aligned box by margin_frac on each side and clamp to [0, W] x [0, H]."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h})")
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if normalized is None:
        normalized = 0.0 <= x0 <= x1 <= 1.0 and 0.0 <= y0 <= y1 <= 1.0
    if normalized:
        x0, x1, y0, y1 = x0 * img_w, x1 * img_w, y0 * img_h, y1 * img_h
    mx, my = margin_frac * max(0.0, x1 - x0), margin_frac * max(0.0, y1 - y0)
    ix0 = max(0, min(img_w - 1, int(math.floor(x0 - mx))))
    iy0 = max(0, min(img_h - 1, int(math.floor(y0 - my))))
    ix1 = max(ix0 + 1, min(img_w, int(math.ceil(x1 + mx))))
    iy1 = max(iy0 + 1, min(img_h, int(math.ceil(y1 + my))))
    return ix0, iy0, ix1, iy1


def extract_crop(image_path: Path, box: tuple[float, float, float, float], margin_frac: float = 0.10) -> Image.Image:
    """Load image and return RGB crop for the given box with margin (never full-board)."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        return rgb.crop(crop_box_with_margin(box, w, h, margin_frac=margin_frac))


def split_instances_by_tag(samples: Sequence[DatasetSample]) -> tuple[list[DatasetSample], list[DatasetSample]]:
    """Partition samples into disjoint (train_val, test) lists from image_id split tag."""
    train_val, test = [], []
    for sample in samples:
        parts = sample.image_id.split("/")
        tag = parts[1].lower() if len(parts) >= 2 else ""
        (test if tag == "test" else train_val).append(sample)
    overlap = {s.image_id for s in train_val}.intersection({s.image_id for s in test})
    if overlap:
        raise AssertionError(f"Train+val and test splits overlap on {len(overlap)} sample IDs")
    return train_val, test


def _classify_embeddings(
    img_embs: np.ndarray, normal_embs: np.ndarray, defect_embs: np.ndarray, vocab: VocabularyData, temperature: float
) -> list[DefectTypeResult]:
    return [
        aggregate_defect_types(vocab.defects, score_phrases(img_embs[i], normal_embs, defect_embs, temperature))
        for i in range(img_embs.shape[0])
    ]


def score_samples_zero_shot(
    samples: Sequence[DatasetSample],
    crop_boxes: dict[str, tuple[float, float, float, float]],
    vocab: VocabularyData,
    scorer: ClipEmbedScorer,
    margin_frac: float = 0.10,
    temperature: float = 1.0,
) -> list[str]:
    """Crop each sample with margin and return predicted defect_type labels."""
    if not samples:
        return []
    crops = [extract_crop(s.image_path, crop_boxes[s.image_id], margin_frac=margin_frac) for s in samples]
    img_embs, text_embs = scorer(crops, list(vocab.normal) + vocab.all_defect_phrases)
    n_norm = len(vocab.normal)
    preds = _classify_embeddings(img_embs, text_embs[:n_norm], text_embs[n_norm:], vocab, temperature)
    return [r.predicted_type for r in preds]


def select_prompts_on_train_val(
    train_val_samples: Sequence[DatasetSample],
    crop_boxes: dict[str, tuple[float, float, float, float]],
    vocab: VocabularyData,
    scorer: ClipEmbedScorer,
    margin_frac: float = 0.10,
    temperature: float = 1.0,
) -> tuple[VocabularyData, dict[str, Any]]:
    """Tune prompt vocabulary on train+val instances only (full vocab vs per-class best phrase)."""
    if not train_val_samples:
        return vocab, {"strategy": "full_vocab_no_train_val", "train_val_acc": None}
    crops = [extract_crop(s.image_path, crop_boxes[s.image_id], margin_frac=margin_frac) for s in train_val_samples]
    img_embs, text_embs = scorer(crops, list(vocab.normal) + vocab.all_defect_phrases)
    n_norm = len(vocab.normal)
    normal_embs, defect_embs = text_embs[:n_norm], text_embs[n_norm:]
    y_true = [s.defect_type for s in train_val_samples]

    full_preds = [r.predicted_type for r in _classify_embeddings(img_embs, normal_embs, defect_embs, vocab, temperature)]
    full_acc = float(np.mean([yt == yp for yt, yp in zip(y_true, full_preds)]))

    best_defects: dict[str, list[str]] = {}
    best_indices: list[int] = []
    cursor = 0
    for dtype, phrases in vocab.defects.items():
        k = len(phrases)
        cls_mask = np.array([yt == dtype for yt in y_true], dtype=bool)
        local_best = int(np.argmax(np.mean(img_embs[cls_mask] @ defect_embs[cursor : cursor + k].T, axis=0))) if np.any(cls_mask) else 0
        best_defects[dtype] = [phrases[local_best]]
        best_indices.append(cursor + local_best)
        cursor += k

    pruned_vocab = VocabularyData(normal=list(vocab.normal), defects=best_defects)
    pruned_preds = [
        r.predicted_type for r in _classify_embeddings(img_embs, normal_embs, defect_embs[best_indices], pruned_vocab, temperature)
    ]
    pruned_acc = float(np.mean([yt == yp for yt, yp in zip(y_true, pruned_preds)]))
    if pruned_acc > full_acc:
        return pruned_vocab, {"strategy": "best_phrase_per_class", "train_val_acc": pruned_acc, "full_acc": full_acc}
    return vocab, {"strategy": "full_vocab", "train_val_acc": full_acc, "pruned_acc": pruned_acc}


def bootstrap_accuracy_ci(
    y_true: Sequence[str], y_pred: Sequence[str], n_resamples: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Compute top-1 accuracy and 95% percentile bootstrap CI (deterministic seed)."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    correct = np.array([a == b for a, b in zip(y_true, y_pred)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_resamples, len(correct)))
    low, high = np.percentile(np.mean(correct[idx], axis=1), [2.5, 97.5])
    return float(np.mean(correct)), float(low), float(high)


def compute_confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], class_names: Sequence[str]) -> list[list[int]]:
    """Compute [C, C] confusion matrix ordered by class_names (rows=true, cols=pred)."""
    idx_map = {name: i for i, name in enumerate(class_names)}
    mat = [[0 for _ in class_names] for _ in class_names]
    for yt, yp in zip(y_true, y_pred):
        if yt in idx_map and yp in idx_map:
            mat[idx_map[yt]][idx_map[yp]] += 1
    return mat


def _build_eval_row(
    split_name: str, status: str, samples: Sequence[DatasetSample], y_pred: Sequence[str],
    class_names: list[str], n_resamples: int, seed: int,
) -> CropEvalRow:
    chance = 1.0 / len(class_names) if class_names else 0.0
    if not samples:
        return CropEvalRow(split_name, status, 0, None, None, None, chance, None, [], class_names)
    y_true = [s.defect_type for s in samples]
    acc, lo, hi = bootstrap_accuracy_ci(y_true, y_pred, n_resamples=n_resamples, seed=seed)
    return CropEvalRow(split_name, status, len(samples), acc, lo, hi, chance, lo > chance, compute_confusion_matrix(y_true, y_pred, class_names), class_names)


def evaluate_typed_crops(
    split: ProxyDatasetSplit,
    vocab: VocabularyData,
    scorer: ClipEmbedScorer,
    margin_frac: float = 0.10,
    temperature: float = 1.0,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run H7 typed-crop evaluation: tune on train+val, evaluate test + EXPLORATORY all-instances."""
    class_names = list(vocab.defects.keys())
    train_val, test_samples = split_instances_by_tag(split.test_samples)
    selected_vocab, selection_info = select_prompts_on_train_val(
        train_val, split.crop_boxes, vocab, scorer, margin_frac=margin_frac, temperature=temperature
    )
    test_preds = score_samples_zero_shot(test_samples, split.crop_boxes, selected_vocab, scorer, margin_frac, temperature)
    all_preds = score_samples_zero_shot(split.test_samples, split.crop_boxes, selected_vocab, scorer, margin_frac, temperature)
    test_row = _build_eval_row("test", "CONFIRMATORY", test_samples, test_preds, class_names, n_resamples, seed)
    all_row = _build_eval_row("all instances", "EXPLORATORY", split.test_samples, all_preds, class_names, n_resamples, seed)
    return {
        "dataset_key": split.key,
        "margin_frac": margin_frac,
        "prompt_selection": selection_info,
        "selected_defects": selected_vocab.defects,
        "rows": [test_row.to_dict(), all_row.to_dict()],
    }


def make_open_clip_scorer(backbone_id: str = "clip_l14_336", device: str | None = None) -> ClipEmbedScorer:
    """Create a live CLIP scorer using local weights from v3.core.features (no network)."""
    import open_clip
    import torch
    from v3.core.features import BACKBONE_SPECS, resolve_local_checkpoint

    spec = BACKBONE_SPECS[backbone_id]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _, preprocess = open_clip.create_model_and_transforms(spec["model_name"], pretrained=resolve_local_checkpoint(backbone_id), device=dev)
    tokenizer = open_clip.get_tokenizer(spec["model_name"])
    model.eval()

    def _score(crops: Sequence[Image.Image], texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            ie = model.encode_image(torch.stack([preprocess(c) for c in crops]).to(dev))
            te = model.encode_text(tokenizer(list(texts)).to(dev))
            ie, te = ie / ie.norm(dim=-1, keepdim=True), te / te.norm(dim=-1, keepdim=True)
            return ie.cpu().numpy().astype(np.float64), te.cpu().numpy().astype(np.float64)

    return _score


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate zero-shot CLIP on typed PCB defect crops (H7).")
    parser.add_argument("--config", type=Path, default=DEFAULT_DATASETS_YAML, help="Path to datasets.yaml.")
    parser.add_argument("--dataset", type=str, default="pcb_type", help="Dataset key in datasets.yaml.")
    parser.add_argument("--vocab", type=Path, required=True, help="Path to prompt vocabulary YAML.")
    parser.add_argument("--backbone", type=str, default="clip_l14_336", help="CLIP backbone ID.")
    parser.add_argument("--margin", type=float, default=0.10, help="Crop margin fraction (default 0.10).")
    parser.add_argument("--temperature", type=float, default=1.0, help="Prompt scoring temperature.")
    parser.add_argument("--n-resamples", type=int, default=1000, help="Bootstrap resamples (default 1000).")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed (default 0).")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print plan without loading CLIP.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, scorer: ClipEmbedScorer | None = None) -> int:
    args = parse_args(argv)
    vocab = load_vocabulary_yaml(args.vocab)
    cfg = load_datasets_config(args.config)
    entry = cfg["datasets"][args.dataset]
    split = load_pcb_type_dataset(Path(cfg["data_root"]) / Path(entry["root"]), category=str(entry.get("category", "pcb_defect")))
    train_val, test_samples = split_instances_by_tag(split.test_samples)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "dataset": args.dataset, "train_val_instances": len(train_val), "test_instances": len(test_samples), "all_instances": len(split.test_samples), "classes": list(vocab.defects.keys()), "margin_frac": args.margin}, indent=2))
        return 0
    active_scorer = scorer if scorer is not None else make_open_clip_scorer(args.backbone)
    report = evaluate_typed_crops(split, vocab, active_scorer, args.margin, args.temperature, args.n_resamples, args.seed)
    print(json.dumps(report, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
