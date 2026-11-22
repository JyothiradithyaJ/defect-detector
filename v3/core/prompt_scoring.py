"""Pure functions and YAML loader for open-vocabulary per-prompt text scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp


class PromptScoringError(ValueError):
    """Raised when scoring input validation fails."""


class VocabularyError(ValueError):
    """Raised when vocabulary YAML loading or validation fails."""


class VocabularyFileNotFoundError(VocabularyError, FileNotFoundError):
    """Raised when a vocabulary YAML file cannot be found."""


@dataclass(frozen=True)
class PhraseScores:
    """Per-phrase scoring outputs for unpooled text prompt evaluation."""

    defect_logits: np.ndarray
    normal_logits: np.ndarray
    p_defect_per_phrase: np.ndarray
    best_defect_index: int
    pooled_score: float
    mean_pooled_score: float


@dataclass(frozen=True)
class VocabularyData:
    """Loaded domain vocabulary specification."""

    normal: list[str]
    defects: dict[str, list[str]]

    @property
    def all_defect_phrases(self) -> list[str]:
        """Flat list of all defect phrases preserved in defect dictionary insertion order."""
        phrases: list[str] = []
        for p_list in self.defects.values():
            phrases.extend(p_list)
        return phrases


@dataclass(frozen=True)
class DefectTypeResult:
    """Aggregated defect-type prediction across individual phrases."""

    predicted_type: str
    best_score: float
    per_type_scores: dict[str, float]


def compute_mean_pooled_score(
    image_emb: np.ndarray,
    normal_embs: np.ndarray,
    defect_embs: np.ndarray,
    temperature: float = 1.0,
) -> float:
    """Compute legacy mean-embedding score: (cos(img, mean_def) - cos(img, mean_norm)) / temp."""
    if temperature <= 0.0:
        raise PromptScoringError(f"Temperature must be positive, got {temperature}")

    mean_n = np.mean(normal_embs, axis=0)
    norm_n = float(np.linalg.norm(mean_n))
    if norm_n > 0.0:
        mean_n = mean_n / norm_n

    mean_d = np.mean(defect_embs, axis=0)
    norm_d = float(np.linalg.norm(mean_d))
    if norm_d > 0.0:
        mean_d = mean_d / norm_d

    cos_n = float(np.dot(image_emb, mean_n))
    cos_d = float(np.dot(image_emb, mean_d))
    return float((cos_d - cos_n) / temperature)


def score_phrases(
    image_emb: np.ndarray,
    normal_embs: np.ndarray,
    defect_embs: np.ndarray,
    temperature: float = 1.0,
) -> PhraseScores:
    """Score individual defect and normal prompt phrases against an image embedding.

    Args:
        image_emb: L2-normalised image feature vector of shape (D,).
        normal_embs: L2-normalised normal prompt embeddings of shape (Nn, D).
        defect_embs: L2-normalised defect prompt embeddings of shape (Nd, D).
        temperature: Positive logit scaling temperature.

    Returns:
        PhraseScores dataclass with per-phrase defect logits, probabilities, best index,
        and log-sum-exp pooled score.
    """
    if temperature <= 0.0:
        raise PromptScoringError(f"Temperature must be positive, got {temperature}")

    img = np.asarray(image_emb, dtype=np.float64)
    norm = np.asarray(normal_embs, dtype=np.float64)
    defect = np.asarray(defect_embs, dtype=np.float64)

    if img.ndim != 1:
        raise PromptScoringError(f"image_emb must be 1-dimensional (D,), got shape {img.shape}")
    if norm.ndim != 2 or norm.shape[0] < 1:
        raise PromptScoringError(f"normal_embs must have shape (Nn, D) with Nn >= 1, got shape {norm.shape}")
    if defect.ndim != 2 or defect.shape[0] < 1:
        raise PromptScoringError(f"defect_embs must have shape (Nd, D) with Nd >= 1, got shape {defect.shape}")
    if norm.shape[1] != img.shape[0] or defect.shape[1] != img.shape[0]:
        raise PromptScoringError(
            f"Embedding dimension mismatch: image has D={img.shape[0]}, "
            f"normal has D={norm.shape[1]}, defect has D={defect.shape[1]}"
        )
    if not (np.all(np.isfinite(img)) and np.all(np.isfinite(norm)) and np.all(np.isfinite(defect))):
        raise PromptScoringError("Inputs contain NaN or infinite values")

    # Dot-product similarities scaled by temperature
    normal_sims = norm @ img
    defect_sims = defect @ img

    normal_logits = (normal_sims / temperature).astype(np.float64)
    defect_logits = (defect_sims / temperature).astype(np.float64)

    # Log-sum-exp pooling
    normal_pooled = float(logsumexp(normal_logits))
    defect_pooled = float(logsumexp(defect_logits))
    pooled_score = float(defect_pooled - normal_pooled)

    # Softmax over [normal_pooled, defect_i] for each defect phrase i
    logits_diff = defect_logits - normal_pooled
    clipped_diff = np.clip(logits_diff, -60.0, 60.0)
    p_defect_per_phrase = (1.0 / (1.0 + np.exp(-clipped_diff))).astype(np.float64)

    best_defect_index = int(np.argmax(defect_logits))
    mean_pooled = compute_mean_pooled_score(img, norm, defect, temperature=temperature)

    return PhraseScores(
        defect_logits=defect_logits,
        normal_logits=normal_logits,
        p_defect_per_phrase=p_defect_per_phrase,
        best_defect_index=best_defect_index,
        pooled_score=pooled_score,
        mean_pooled_score=mean_pooled,
    )


def load_vocabulary_yaml(yaml_path: Path | str) -> VocabularyData:
    """Load and validate domain vocabulary from a YAML file.

    Schema:
        normal: list[str] (1 to 64 non-empty unique strings)
        defects: dict[str, list[str]] (defect_type -> 1 to 64 non-empty unique strings)
    """
    path = Path(yaml_path)
    if not path.is_file():
        raise VocabularyFileNotFoundError(f"Vocabulary YAML file not found: {path}")

    import yaml

    raw_text = path.read_text(encoding="utf-8")
    parsed: Any = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise VocabularyError(f"Vocabulary YAML root must be a mapping, got {type(parsed).__name__}")

    extra_keys = set(parsed.keys()) - {"normal", "defects"}
    if extra_keys:
        raise VocabularyError(f"Unexpected top-level key(s) in vocabulary YAML: {sorted(extra_keys)}")

    if "normal" not in parsed:
        raise VocabularyError("Vocabulary YAML missing required 'normal' key")
    if "defects" not in parsed:
        raise VocabularyError("Vocabulary YAML missing required 'defects' key")

    # Validate 'normal' phrases
    normal_raw = parsed["normal"]
    if not isinstance(normal_raw, list):
        raise VocabularyError(f"'normal' must be a list of strings, got {type(normal_raw).__name__}")
    if len(normal_raw) == 0:
        raise VocabularyError("'normal' phrase list cannot be empty")
    if len(normal_raw) > 64:
        raise VocabularyError(f"'normal' list exceeds maximum 64 phrases (got {len(normal_raw)})")

    validated_normal: list[str] = []
    seen_normal: set[str] = set()
    for item in normal_raw:
        if not isinstance(item, str) or not item.strip():
            raise VocabularyError(f"Each normal phrase must be a non-empty string, got {item!r}")
        cleaned = item.strip()
        if cleaned in seen_normal:
            raise VocabularyError(f"Duplicate phrase found in normal list: {cleaned!r}")
        seen_normal.add(cleaned)
        validated_normal.append(cleaned)

    # Validate 'defects'
    defects_raw = parsed["defects"]
    if not isinstance(defects_raw, dict):
        raise VocabularyError(f"'defects' must be a mapping of defect_type -> phrases, got {type(defects_raw).__name__}")
    if len(defects_raw) == 0:
        raise VocabularyError("'defects' mapping cannot be empty")

    validated_defects: dict[str, list[str]] = {}
    for dtype, phrases in defects_raw.items():
        if not isinstance(dtype, str) or not dtype.strip():
            raise VocabularyError(f"Defect type key must be a non-empty string, got {dtype!r}")
        dtype_clean = dtype.strip()
        if not isinstance(phrases, list):
            raise VocabularyError(f"Phrases for defect type '{dtype_clean}' must be a list, got {type(phrases).__name__}")
        if len(phrases) == 0:
            raise VocabularyError(f"Phrase list for defect type '{dtype_clean}' cannot be empty")
        if len(phrases) > 64:
            raise VocabularyError(f"Phrase list for '{dtype_clean}' exceeds maximum 64 phrases (got {len(phrases)})")

        valid_p_list: list[str] = []
        seen_phrases: set[str] = set()
        for p in phrases:
            if not isinstance(p, str) or not p.strip():
                raise VocabularyError(f"Phrase in '{dtype_clean}' must be a non-empty string, got {p!r}")
            p_clean = p.strip()
            if p_clean in seen_phrases:
                raise VocabularyError(f"Duplicate phrase in defect type '{dtype_clean}': {p_clean!r}")
            seen_phrases.add(p_clean)
            valid_p_list.append(p_clean)
        validated_defects[dtype_clean] = valid_p_list

    return VocabularyData(normal=validated_normal, defects=validated_defects)


def aggregate_defect_types(
    defect_type_map: dict[str, list[str]],
    phrase_scores: PhraseScores | np.ndarray,
) -> DefectTypeResult:
    """Aggregate per-phrase scores into defect-type scores via max-pooling across phrases.

    Args:
        defect_type_map: Mapping of defect_type to its list of phrases.
        phrase_scores: Either PhraseScores dataclass or a 1D ndarray of phrase scores,
            ordered to match the flattened phrase list of defect_type_map.

    Returns:
        DefectTypeResult with argmax defect type, best score, and per-type scores dict.
    """
    if not defect_type_map:
        raise PromptScoringError("defect_type_map cannot be empty")

    scores_arr = (
        phrase_scores.p_defect_per_phrase
        if isinstance(phrase_scores, PhraseScores)
        else np.asarray(phrase_scores, dtype=np.float64)
    )
    if scores_arr.ndim != 1:
        raise PromptScoringError(f"scores array must be 1D, got shape {scores_arr.shape}")

    total_phrases = sum(len(plist) for plist in defect_type_map.values())
    if scores_arr.shape[0] != total_phrases:
        raise PromptScoringError(
            f"Phrase count mismatch: defect_type_map has {total_phrases} phrases "
            f"across {len(defect_type_map)} types, but scores array has {scores_arr.shape[0]} elements."
        )

    per_type_scores: dict[str, float] = {}
    curr_idx = 0
    for dtype, phrases in defect_type_map.items():
        k = len(phrases)
        chunk = scores_arr[curr_idx : curr_idx + k]
        per_type_scores[dtype] = float(np.max(chunk))
        curr_idx += k

    predicted_type = max(per_type_scores, key=per_type_scores.get)  # type: ignore[arg-type]
    best_score = per_type_scores[predicted_type]

    return DefectTypeResult(
        predicted_type=predicted_type,
        best_score=best_score,
        per_type_scores=per_type_scores,
    )
