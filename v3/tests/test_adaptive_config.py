"""Tests for v3.core.adaptive_config loader, dataclass invariants, and validation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from v3.core.adaptive_config import (
    AdaptiveConfig,
    AdaptiveConfigError,
    AdaptiveConfigFileNotFoundError,
    load_adaptive_config,
)


def test_load_default_adaptive_config_file() -> None:
    """Verify that the repository default v3/config/adaptive.yaml loads with all flags off."""
    cfg = load_adaptive_config()
    assert isinstance(cfg, AdaptiveConfig)
    assert cfg.per_prompt_scoring is False
    assert cfg.uncertainty is False
    assert cfg.adaptive_fusion is False
    assert cfg.uncertainty_temperature is False
    assert cfg.conformal_threshold is False
    assert cfg.review_verdict is False
    assert cfg.alpha == 0.05
    assert cfg.weight_clamp == (0.5, 1.5)
    assert cfg.seed == 0


def test_missing_file_raises_typed_error(tmp_path: Path) -> None:
    """Verify that a non-existent config path raises AdaptiveConfigFileNotFoundError, not defaults."""
    non_existent = tmp_path / "does_not_exist.yaml"
    with pytest.raises(AdaptiveConfigFileNotFoundError, match="not found"):
        load_adaptive_config(non_existent)


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    """Verify that non-dict YAML content (e.g. string or list) raises AdaptiveConfigError."""
    p = tmp_path / "list_config.yaml"
    p.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(AdaptiveConfigError, match="must be a YAML mapping"):
        load_adaptive_config(p)


def test_unknown_key_rejected(tmp_path: Path) -> None:
    """Verify that unknown keys in the YAML file are strictly rejected."""
    p = tmp_path / "unknown_key.yaml"
    p.write_text("extra_parameter: 123\nalpha: 0.05\n", encoding="utf-8")
    with pytest.raises(AdaptiveConfigError, match="Unknown configuration key"):
        load_adaptive_config(p)


@pytest.mark.parametrize(
    ("key", "invalid_value"),
    [
        ("per_prompt_scoring", "true"),
        ("uncertainty", 1),
        ("adaptive_fusion", "yes"),
        ("uncertainty_temperature", None),
        ("conformal_threshold", [True]),
        ("review_verdict", "False"),
        ("seed", "0"),
        ("seed", 1.5),
        ("seed", True),  # bool is subclass of int in Python but not a valid seed here
    ],
)
def test_invalid_types_raise(tmp_path: Path, key: str, invalid_value: object) -> None:
    """Verify that non-boolean or non-integer fields raise typed errors."""
    p = tmp_path / f"invalid_type_{key}.yaml"
    data = {key: invalid_value}
    p.write_text(yaml.dump(data), encoding="utf-8")
    with pytest.raises(AdaptiveConfigError, match=f"Field '{key}'"):
        load_adaptive_config(p)


@pytest.mark.parametrize("bad_alpha", [0.0, 1.0, -0.05, 1.5, "0.05", False])
def test_alpha_out_of_bounds_raises(tmp_path: Path, bad_alpha: object) -> None:
    """Verify that alpha values outside (0, 1) or of wrong types raise AdaptiveConfigError."""
    p = tmp_path / "bad_alpha.yaml"
    p.write_text(yaml.dump({"alpha": bad_alpha}), encoding="utf-8")
    with pytest.raises(AdaptiveConfigError, match="alpha"):
        load_adaptive_config(p)


@pytest.mark.parametrize(
    "bad_clamp",
    [
        [1.5, 0.5],       # lo > hi
        [0.0, 1.5],       # lo <= 0
        [-0.5, 1.5],      # lo < 0
        [0.5],            # len != 2
        [0.5, 1.0, 1.5],  # len != 2
        "0.5, 1.5",       # string instead of list
        ["0.5", 1.5],     # non-numeric element
        [True, 1.5],      # bool element
    ],
)
def test_weight_clamp_invalid_raises(tmp_path: Path, bad_clamp: object) -> None:
    """Verify that invalid weight_clamp configurations raise AdaptiveConfigError."""
    p = tmp_path / "bad_clamp.yaml"
    p.write_text(yaml.dump({"weight_clamp": bad_clamp}), encoding="utf-8")
    with pytest.raises(AdaptiveConfigError, match="weight_clamp"):
        load_adaptive_config(p)


def test_defaults_all_off() -> None:
    """Verify that AdaptiveConfig instantiates with all feature flags off and correct defaults."""
    cfg = AdaptiveConfig()
    assert cfg.per_prompt_scoring is False
    assert cfg.uncertainty is False
    assert cfg.adaptive_fusion is False
    assert cfg.uncertainty_temperature is False
    assert cfg.conformal_threshold is False
    assert cfg.review_verdict is False
    assert cfg.alpha == 0.05
    assert cfg.weight_clamp == (0.5, 1.5)
    assert cfg.seed == 0


def test_adaptive_config_frozen() -> None:
    """Verify that AdaptiveConfig is an immutable frozen dataclass."""
    cfg = AdaptiveConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.per_prompt_scoring = True  # type: ignore[misc]
