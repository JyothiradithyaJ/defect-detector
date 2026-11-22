"""Loader and validation for v3 adaptive prompt and uncertainty configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ADAPTIVE_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "adaptive.yaml"

KNOWN_CONFIG_KEYS = frozenset(
    {
        "per_prompt_scoring",
        "uncertainty",
        "adaptive_fusion",
        "uncertainty_temperature",
        "conformal_threshold",
        "review_verdict",
        "alpha",
        "weight_clamp",
        "seed",
    }
)


class AdaptiveConfigError(ValueError):
    """Raised when configuration validation fails."""


class AdaptiveConfigFileNotFoundError(AdaptiveConfigError, FileNotFoundError):
    """Raised when the specified configuration file does not exist."""


@dataclass(frozen=True)
class AdaptiveConfig:
    """Immutable configuration for adaptive prompt fusion and uncertainty calibration."""

    per_prompt_scoring: bool = False
    uncertainty: bool = False
    adaptive_fusion: bool = False
    uncertainty_temperature: bool = False
    conformal_threshold: bool = False
    review_verdict: bool = False
    alpha: float = 0.05
    weight_clamp: tuple[float, float] = (0.5, 1.5)
    seed: int = 0


def _validate_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise AdaptiveConfigError(f"Field '{name}' must be a bool, got {type(value).__name__}: {value!r}")
    return value


def _validate_alpha(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdaptiveConfigError(f"Field 'alpha' must be numeric, got {type(value).__name__}: {value!r}")
    val = float(value)
    if not (0.0 < val < 1.0):
        raise AdaptiveConfigError(f"Field 'alpha' must be strictly between 0 and 1, got {val}")
    return val


def _validate_weight_clamp(value: Any) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise AdaptiveConfigError(f"Field 'weight_clamp' must be a sequence of 2 floats, got {value!r}")
    lo_raw, hi_raw = value[0], value[1]
    if isinstance(lo_raw, bool) or not isinstance(lo_raw, (int, float)):
        raise AdaptiveConfigError(f"weight_clamp lower bound must be numeric, got {lo_raw!r}")
    if isinstance(hi_raw, bool) or not isinstance(hi_raw, (int, float)):
        raise AdaptiveConfigError(f"weight_clamp upper bound must be numeric, got {hi_raw!r}")
    lo, hi = float(lo_raw), float(hi_raw)
    if lo <= 0.0:
        raise AdaptiveConfigError(f"weight_clamp lower bound must be positive (> 0), got {lo}")
    if lo > hi:
        raise AdaptiveConfigError(f"weight_clamp lower bound cannot exceed upper bound ({lo} > {hi})")
    return lo, hi


def _validate_seed(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AdaptiveConfigError(f"Field 'seed' must be an integer, got {type(value).__name__}: {value!r}")
    return int(value)


def load_adaptive_config(config_path: Path | str | None = None) -> AdaptiveConfig:
    """Load and validate AdaptiveConfig from a YAML file.

    Raises:
        AdaptiveConfigFileNotFoundError: If the specified file does not exist.
        AdaptiveConfigError: If unknown keys, wrong types, or invalid ranges are detected.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_ADAPTIVE_CONFIG_PATH
    if not path.is_file():
        raise AdaptiveConfigFileNotFoundError(f"Adaptive configuration file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise AdaptiveConfigError(f"Configuration content must be a YAML mapping, got {type(parsed).__name__}")

    unknown_keys = sorted(set(parsed.keys()) - KNOWN_CONFIG_KEYS)
    if unknown_keys:
        raise AdaptiveConfigError(f"Unknown configuration key(s) rejected: {unknown_keys}")

    # Build kwargs applying defaults if key omitted
    default_cfg = AdaptiveConfig()
    per_prompt_scoring = (
        _validate_bool("per_prompt_scoring", parsed["per_prompt_scoring"])
        if "per_prompt_scoring" in parsed
        else default_cfg.per_prompt_scoring
    )
    uncertainty = (
        _validate_bool("uncertainty", parsed["uncertainty"])
        if "uncertainty" in parsed
        else default_cfg.uncertainty
    )
    adaptive_fusion = (
        _validate_bool("adaptive_fusion", parsed["adaptive_fusion"])
        if "adaptive_fusion" in parsed
        else default_cfg.adaptive_fusion
    )
    uncertainty_temperature = (
        _validate_bool("uncertainty_temperature", parsed["uncertainty_temperature"])
        if "uncertainty_temperature" in parsed
        else default_cfg.uncertainty_temperature
    )
    conformal_threshold = (
        _validate_bool("conformal_threshold", parsed["conformal_threshold"])
        if "conformal_threshold" in parsed
        else default_cfg.conformal_threshold
    )
    review_verdict = (
        _validate_bool("review_verdict", parsed["review_verdict"])
        if "review_verdict" in parsed
        else default_cfg.review_verdict
    )
    alpha = _validate_alpha(parsed["alpha"]) if "alpha" in parsed else default_cfg.alpha
    weight_clamp = (
        _validate_weight_clamp(parsed["weight_clamp"])
        if "weight_clamp" in parsed
        else default_cfg.weight_clamp
    )
    seed = _validate_seed(parsed["seed"]) if "seed" in parsed else default_cfg.seed

    return AdaptiveConfig(
        per_prompt_scoring=per_prompt_scoring,
        uncertainty=uncertainty,
        adaptive_fusion=adaptive_fusion,
        uncertainty_temperature=uncertainty_temperature,
        conformal_threshold=conformal_threshold,
        review_verdict=review_verdict,
        alpha=alpha,
        weight_clamp=weight_clamp,
        seed=seed,
    )
