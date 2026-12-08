"""Unit tests for v3.core.prompt_scoring per-prompt scoring, vocabulary loader, and aggregation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from v3.core.prompt_scoring import (
    DefectTypeResult,
    PhraseScores,
    PromptScoringError,
    VocabularyData,
    VocabularyError,
    VocabularyFileNotFoundError,
    aggregate_defect_types,
    compute_mean_pooled_score,
    load_vocabulary_yaml,
    score_phrases,
)


def _make_l2_norm(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def test_mean_pooling_equals_legacy_score() -> None:
    """Verify that mean_pooled_score reproduces the legacy mean-embedding score within 1e-6."""
    rng = np.random.default_rng(42)
    d, n_norm, n_def = 128, 5, 8

    img_emb = _make_l2_norm(rng.standard_normal(d))
    norm_embs = _make_l2_norm(rng.standard_normal((n_norm, d)), axis=1)
    def_embs = _make_l2_norm(rng.standard_normal((n_def, d)), axis=1)

    scores = score_phrases(img_emb, norm_embs, def_embs, temperature=1.0)

    # Legacy baseline computation
    legacy_norm_mean = np.mean(norm_embs, axis=0)
    legacy_norm_mean = legacy_norm_mean / np.linalg.norm(legacy_norm_mean)
    legacy_def_mean = np.mean(def_embs, axis=0)
    legacy_def_mean = legacy_def_mean / np.linalg.norm(legacy_def_mean)

    legacy_score = float(np.dot(img_emb, legacy_def_mean) - np.dot(img_emb, legacy_norm_mean))

    assert isinstance(scores, PhraseScores)
    assert abs(scores.mean_pooled_score - legacy_score) < 1e-6


def test_best_defect_index_identifies_nearest_phrase() -> None:
    """Verify that a hand-built embedding where phrase 2 is nearest results in best_defect_index == 2."""
    d = 4
    # Image aligned with the 3rd basis vector (index 2)
    img_emb = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)

    # Defect phrases: index 2 has maximum similarity (1.0)
    def_embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],  # nearest phrase
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    norm_embs = np.array([[0.5, 0.5, 0.0, 0.0]], dtype=np.float64)
    norm_embs = _make_l2_norm(norm_embs, axis=1)

    scores = score_phrases(img_emb, norm_embs, def_embs, temperature=1.0)

    assert scores.best_defect_index == 2
    assert scores.defect_logits[2] > scores.defect_logits[0]
    assert scores.defect_logits[2] > scores.defect_logits[1]
    assert scores.defect_logits[2] > scores.defect_logits[3]
    assert scores.p_defect_per_phrase[2] == float(np.max(scores.p_defect_per_phrase))


def test_unseen_phrase_list_of_different_length() -> None:
    """Verify scoring functions correctly on unseen phrase lists of arbitrary varying lengths."""
    rng = np.random.default_rng(101)
    d = 64
    img_emb = _make_l2_norm(rng.standard_normal(d))

    # Evaluate with 3 normal and 7 defect phrases
    n_embs_1 = _make_l2_norm(rng.standard_normal((3, d)), axis=1)
    d_embs_1 = _make_l2_norm(rng.standard_normal((7, d)), axis=1)
    res_1 = score_phrases(img_emb, n_embs_1, d_embs_1)
    assert res_1.normal_logits.shape == (3,)
    assert res_1.defect_logits.shape == (7,)
    assert res_1.p_defect_per_phrase.shape == (7,)

    # Evaluate with 12 normal and 19 defect phrases
    n_embs_2 = _make_l2_norm(rng.standard_normal((12, d)), axis=1)
    d_embs_2 = _make_l2_norm(rng.standard_normal((19, d)), axis=1)
    res_2 = score_phrases(img_emb, n_embs_2, d_embs_2)
    assert res_2.normal_logits.shape == (12,)
    assert res_2.defect_logits.shape == (19,)
    assert res_2.p_defect_per_phrase.shape == (19,)


@pytest.mark.parametrize(
    "bad_yaml_content",
    [
        "- a\n- b\n",                                        # not a mapping
        "normal: ['good']\n",                                # missing defects
        "defects: {broken: ['broken wire']}\n",              # missing normal
        "normal: []\ndefects: {broken: ['broken wire']}\n",   # empty normal
        "normal: ['good']\ndefects: {}\n",                   # empty defects
        "normal: ['a', 'a']\ndefects: {b: ['c']}\n",         # duplicate in normal
        "normal: ['a']\ndefects: {b: ['c', 'c']}\n",         # duplicate in defect
        "normal: [123]\ndefects: {b: ['c']}\n",              # non-string normal item
        "normal: ['a']\ndefects: {b: [456]}\n",              # non-string defect item
        "normal: ['a']\ndefects: {'': ['c']}\n",             # empty defect type key
        "normal: ['a']\ndefects: {b: []}\n",                 # empty phrase list
        "extra: true\nnormal: ['a']\ndefects: {b: ['c']}\n", # unexpected key
    ],
)
def test_invalid_yaml_cases_raise(tmp_path: Path, bad_yaml_content: str) -> None:
    """Verify that all invalid vocabulary YAML cases raise VocabularyError."""
    p = tmp_path / "invalid_vocab.yaml"
    p.write_text(bad_yaml_content, encoding="utf-8")
    with pytest.raises(VocabularyError):
        load_vocabulary_yaml(p)


def test_missing_vocabulary_file_raises(tmp_path: Path) -> None:
    """Verify that a missing vocabulary file raises VocabularyFileNotFoundError."""
    non_existent = tmp_path / "missing.yaml"
    with pytest.raises(VocabularyFileNotFoundError):
        load_vocabulary_yaml(non_existent)


def test_vocabulary_max_64_phrases_limit(tmp_path: Path) -> None:
    """Verify that exceeding the 64-phrase limit in normal or defects raises VocabularyError."""
    over_limit = [f"phrase_{i}" for i in range(65)]

    p_norm = tmp_path / "over_limit_norm.yaml"
    p_norm.write_text(yaml.dump({"normal": over_limit, "defects": {"d": ["valid"]}}), encoding="utf-8")
    with pytest.raises(VocabularyError, match="exceeds maximum 64 phrases"):
        load_vocabulary_yaml(p_norm)

    p_def = tmp_path / "over_limit_def.yaml"
    p_def.write_text(yaml.dump({"normal": ["valid"], "defects": {"d": over_limit}}), encoding="utf-8")
    with pytest.raises(VocabularyError, match="exceeds maximum 64 phrases"):
        load_vocabulary_yaml(p_def)


def test_load_example_vocabulary_yaml() -> None:
    """Verify that the repository example vocabulary file loads and conforms to schema."""
    repo_root = Path(__file__).resolve().parents[2]
    example_path = repo_root / "v3" / "config" / "vocabulary" / "_example.yaml"
    vocab = load_vocabulary_yaml(example_path)
    assert isinstance(vocab, VocabularyData)
    assert len(vocab.normal) >= 1
    assert "surface_scratch" in vocab.defects
    assert "structural_dent" in vocab.defects
    assert len(vocab.all_defect_phrases) == sum(len(p) for p in vocab.defects.values())


def test_load_splicing_connectors_vocabulary() -> None:
    """Verify that splicing_connectors.yaml contains all required defect types with {object} placeholders."""
    repo_root = Path(__file__).resolve().parents[2]
    conn_path = repo_root / "v3" / "config" / "vocabulary" / "splicing_connectors.yaml"
    vocab = load_vocabulary_yaml(conn_path)

    expected_types = {
        "wrong_cable_colour",
        "missing_connector",
        "broken_cable",
        "misrouted_cable",
        "bent_pin",
        "loose_terminal",
    }
    assert expected_types.issubset(set(vocab.defects.keys()))

    # Verify {object} placeholder presence in all defect and normal phrases
    for phrase in vocab.normal:
        assert "{object}" in phrase
    for dtype, phrases in vocab.defects.items():
        for phrase in phrases:
            assert "{object}" in phrase, f"Phrase in {dtype} missing {{object}}: {phrase}"


def test_per_type_aggregation_picks_right_type() -> None:
    """Verify that aggregate_defect_types picks the argmax defect type across multi-phrase defect groups."""
    defect_map = {
        "wrong_cable_colour": ["phrase_1", "phrase_2"],
        "bent_pin": ["phrase_3", "phrase_4", "phrase_5"],
        "loose_terminal": ["phrase_6"],
    }
    # 6 total phrases; assign highest score to phrase_4 (index 3, which is in bent_pin)
    scores = np.array([0.1, 0.2, 0.15, 0.85, 0.3, 0.4], dtype=np.float64)
    res = aggregate_defect_types(defect_map, scores)

    assert isinstance(res, DefectTypeResult)
    assert res.predicted_type == "bent_pin"
    assert res.best_score == 0.85
    assert res.per_type_scores["wrong_cable_colour"] == 0.2
    assert res.per_type_scores["bent_pin"] == 0.85
    assert res.per_type_scores["loose_terminal"] == 0.4


def test_scoring_identical_output_for_repeated_calls() -> None:
    """Verify that score_phrases is strictly deterministic and identical on repeated calls."""
    rng = np.random.default_rng(2026)
    d = 32
    img = _make_l2_norm(rng.standard_normal(d))
    norm = _make_l2_norm(rng.standard_normal((4, d)), axis=1)
    defect = _make_l2_norm(rng.standard_normal((6, d)), axis=1)

    r1 = score_phrases(img, norm, defect, temperature=1.1)
    r2 = score_phrases(img, norm, defect, temperature=1.1)

    assert np.array_equal(r1.defect_logits, r2.defect_logits)
    assert np.array_equal(r1.normal_logits, r2.normal_logits)
    assert np.array_equal(r1.p_defect_per_phrase, r2.p_defect_per_phrase)
    assert r1.best_defect_index == r2.best_defect_index
    assert r1.pooled_score == r2.pooled_score
    assert r1.mean_pooled_score == r2.mean_pooled_score


def test_scoring_input_validation_errors() -> None:
    """Verify typed errors on invalid shapes, non-positive temperatures, or non-finite inputs."""
    d = 16
    img = np.ones(d, dtype=np.float64)
    norm = np.ones((2, d), dtype=np.float64)
    defect = np.ones((3, d), dtype=np.float64)

    # Temperature <= 0
    with pytest.raises(PromptScoringError, match="Temperature"):
        score_phrases(img, norm, defect, temperature=0.0)

    # Dimension mismatch
    with pytest.raises(PromptScoringError, match="dimension mismatch"):
        score_phrases(img, np.ones((2, d + 1)), defect)

    # Non-finite values
    bad_img = img.copy()
    bad_img[0] = np.nan
    with pytest.raises(PromptScoringError, match="NaN"):
        score_phrases(bad_img, norm, defect)
