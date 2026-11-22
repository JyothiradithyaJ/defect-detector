"""Stage B3: Adaptive DINO and CLIP weighted fusion with reliability-adjusted weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from v3.core.adaptive_config import AdaptiveConfig
from v3.core.fusion import BranchFuser


class AdaptiveFusionError(ValueError):
    """Raised when adaptive fusion inputs or reliabilities are invalid."""


@dataclass(frozen=True)
class FusedScoreResult:
    """Structured result of adaptive branch score fusion."""

    fused_score: float
    w_d_eff: float
    w_c_eff: float
    r_d: float
    r_c: float

    def __float__(self) -> float:
        return float(self.fused_score)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, float, np.floating)):
            return bool(self.fused_score == float(other))
        if isinstance(other, FusedScoreResult):
            return (
                self.fused_score == other.fused_score
                and self.w_d_eff == other.w_d_eff
                and self.w_c_eff == other.w_c_eff
                and self.r_d == other.r_d
                and self.r_c == other.r_c
            )
        return False


def uncertainties_to_reliabilities(
    u_prompt: float = 0.0,
    u_aug: float = 0.0,
    u_disagree: float = 0.0,
) -> tuple[float, float]:
    """Map label-free uncertainty signals to branch reliabilities r_d and r_c in (0, 1].

    Mapping specification (documented per README/decisions.md):
    - DINO branch reliability r_d is primarily sensitive to photometric/acquisition noise (u_aug).
    - CLIP branch reliability r_c is primarily sensitive to semantic prompt dispersion (u_prompt).
    - Both incorporate branch disagreement (u_disagree) as a secondary shared penalty.

    Args:
        u_prompt: Prompt dispersion uncertainty in [0, 1].
        u_aug: Augmentation dispersion uncertainty in [0, 1].
        u_disagree: Cross-branch disagreement uncertainty in [0, 1].

    Returns:
        tuple[float, float]: (r_d, r_c) clamped to (1e-4, 1.0].
    """
    for name, val in [("u_prompt", u_prompt), ("u_aug", u_aug), ("u_disagree", u_disagree)]:
        if isinstance(val, bool) or not isinstance(val, (int, float, np.floating)):
            raise AdaptiveFusionError(f"{name} must be numeric, got {type(val).__name__}: {val!r}")
        if not np.isfinite(val):
            raise AdaptiveFusionError(f"{name} must be finite, got {val}")

    # Clip raw uncertainties into [0, 1]
    u_p = float(np.clip(u_prompt, 0.0, 1.0))
    u_a = float(np.clip(u_aug, 0.0, 1.0))
    u_d = float(np.clip(u_disagree, 0.0, 1.0))

    # Composite uncertainty per branch
    u_dino = float(np.clip(0.7 * u_a + 0.3 * u_d, 0.0, 1.0))
    u_clip = float(np.clip(0.7 * u_p + 0.3 * u_d, 0.0, 1.0))

    # Reliability is inverse of uncertainty, bounded in (1e-4, 1.0]
    r_d = float(np.clip(1.0 - u_dino, 1e-4, 1.0))
    r_c = float(np.clip(1.0 - u_clip, 1e-4, 1.0))

    return r_d, r_c


class AdaptiveFuser:
    """Wraps BranchFuser to provide dynamic per-image reliability weighting."""

    def __init__(self, base: BranchFuser, config: AdaptiveConfig) -> None:
        if not isinstance(base, BranchFuser):
            raise AdaptiveFusionError(f"base must be an instance of BranchFuser, got {type(base).__name__}")
        if not isinstance(config, AdaptiveConfig):
            raise AdaptiveFusionError(f"config must be an instance of AdaptiveConfig, got {type(config).__name__}")

        self.base = base
        self.config = config

    def _compute_effective_weights(self, r_d: float, r_c: float) -> tuple[float, float]:
        """Compute reliability-adjusted weights clamped and rescaled to preserve baseline sum."""
        for name, r in [("r_d", r_d), ("r_c", r_c)]:
            if isinstance(r, bool) or not isinstance(r, (int, float, np.floating)):
                raise AdaptiveFusionError(f"{name} must be numeric, got {type(r).__name__}: {r!r}")
            if not np.isfinite(r):
                raise AdaptiveFusionError(f"{name} must be finite, got {r}")
            if not (0.0 < float(r) <= 1.0):
                raise AdaptiveFusionError(f"{name} must be in (0, 1], got {r}")

        w_d = float(self.base.w_d)
        w_c = float(self.base.w_c)
        base_sum = w_d + w_c

        if base_sum == 0.0 or not self.config.adaptive_fusion:
            return w_d, w_c

        lo, hi = self.config.weight_clamp

        # Linear scaling function f(r) mapped across [lo, hi]
        f_d = float(np.clip(lo + float(r_d) * (hi - lo), lo, hi))
        f_c = float(np.clip(lo + float(r_c) * (hi - lo), lo, hi))

        w_d_raw = w_d * f_d
        w_c_raw = w_c * f_c
        raw_sum = w_d_raw + w_c_raw

        if raw_sum <= 0.0:
            return w_d, w_c

        # Rescale so w_d' + w_c' == w_d + w_c exactly
        scale = base_sum / raw_sum
        w_d_eff = float(w_d_raw * scale)
        w_c_eff = float(w_c_raw * scale)

        return w_d_eff, w_c_eff

    def fuse_score(
        self,
        dino_score: float,
        clip_score: float = 0.0,
        r_d: float = 1.0,
        r_c: float = 1.0,
    ) -> FusedScoreResult:
        """Compute fused image anomaly score using adaptive or baseline weights.

        Args:
            dino_score: Raw DINO anomaly score.
            clip_score: Raw CLIP anomaly score.
            r_d: DINO reliability in (0, 1].
            r_c: CLIP reliability in (0, 1].

        Returns:
            FusedScoreResult with fused score, effective weights, and reliabilities.
        """
        # If feature flag is OFF, return exact baseline fusion output
        if not self.config.adaptive_fusion:
            base_score = self.base.fuse_score(dino_score, clip_score)
            return FusedScoreResult(
                fused_score=base_score,
                w_d_eff=float(self.base.w_d),
                w_c_eff=float(self.base.w_c),
                r_d=float(r_d),
                r_c=float(r_c),
            )

        w_d_eff, w_c_eff = self._compute_effective_weights(r_d, r_c)
        zd = self.base.dino_img_norm.transform_scalar(dino_score)

        if w_c_eff == 0.0:
            score = float(w_d_eff * zd)
        else:
            zc = self.base.clip_img_norm.transform_scalar(clip_score)
            score = float(w_d_eff * zd + w_c_eff * zc)

        return FusedScoreResult(
            fused_score=score,
            w_d_eff=w_d_eff,
            w_c_eff=w_c_eff,
            r_d=float(r_d),
            r_c=float(r_c),
        )

    def fuse_map(
        self,
        dino_map: np.ndarray,
        clip_map: np.ndarray | None = None,
        r_d: float = 1.0,
        r_c: float = 1.0,
    ) -> np.ndarray:
        """Compute fused pixel anomaly map using adaptive or baseline weights."""
        if not self.config.adaptive_fusion:
            return self.base.fuse_map(dino_map, clip_map)

        w_d_eff, w_c_eff = self._compute_effective_weights(r_d, r_c)
        md = self.base.dino_map_norm.transform_map(dino_map)

        if w_c_eff == 0.0 or clip_map is None:
            return (w_d_eff * md).astype(np.float32)

        mc = self.base.clip_map_norm.transform_map(clip_map)
        return (w_d_eff * md + w_c_eff * mc).astype(np.float32)
