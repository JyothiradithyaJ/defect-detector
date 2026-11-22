"""Unit tests for v3.core.adaptive_fusion AdaptiveFuser and reliability mapping."""

from __future__ import annotations

import math

import numpy as np
import pytest

from v3.core.adaptive_config import AdaptiveConfig
from v3.core.adaptive_fusion import (
    AdaptiveFuser,
    AdaptiveFusionError,
    FusedScoreResult,
    uncertainties_to_reliabilities,
)
from v3.core.fusion import BranchFuser


def _make_fitted_base_fuser(w_d: float = 0.7, w_c: float = 0.3) -> BranchFuser:
    """Create a BranchFuser fitted on synthetic normal scores."""
    base = BranchFuser(w_d=w_d, w_c=w_c)
    rng = np.random.default_rng(42)
    dino_normals = rng.normal(0.5, 0.1, size=20).tolist()
    clip_normals = rng.normal(0.2, 0.05, size=20).tolist()
    base.fit(dino_normal_scores=dino_normals, clip_normal_scores=clip_normals)
    return base


def test_flag_off_equals_branch_fuser_bit_for_bit() -> None:
    """Verify that with adaptive_fusion=False, fuse_score matches BranchFuser bit-for-bit."""
    base = _make_fitted_base_fuser(w_d=0.7, w_c=0.3)
    cfg_off = AdaptiveConfig(adaptive_fusion=False)
    fuser = AdaptiveFuser(base=base, config=cfg_off)

    rng = np.random.default_rng(123)
    for _ in range(25):
        s_d = float(rng.uniform(-2.0, 5.0))
        s_c = float(rng.uniform(-1.0, 3.0))
        r_d = float(rng.uniform(0.1, 1.0))
        r_c = float(rng.uniform(0.1, 1.0))

        res = fuser.fuse_score(s_d, s_c, r_d=r_d, r_c=r_c)
        base_score = base.fuse_score(s_d, s_c)

        assert isinstance(res, FusedScoreResult)
        assert res.fused_score == base_score
        assert float(res) == base_score
        assert res == base_score
        assert res.w_d_eff == base.w_d
        assert res.w_c_eff == base.w_c


def test_equal_reliabilities_reproduce_baseline_weights() -> None:
    """Verify that when r_d == r_c, effective weights equal baseline weights exactly."""
    base = _make_fitted_base_fuser(w_d=0.7, w_c=0.3)
    cfg_on = AdaptiveConfig(adaptive_fusion=True)
    fuser = AdaptiveFuser(base=base, config=cfg_on)

    for r in [0.05, 0.2, 0.5, 0.8, 1.0]:
        res = fuser.fuse_score(1.0, 0.5, r_d=r, r_c=r)
        assert math.isclose(res.w_d_eff, base.w_d, rel_tol=1e-9)
        assert math.isclose(res.w_c_eff, base.w_c, rel_tol=1e-9)
        assert math.isclose(res.fused_score, base.fuse_score(1.0, 0.5), rel_tol=1e-9)


def test_effective_weights_always_sum_to_baseline_sum() -> None:
    """Verify that for arbitrary reliabilities, w_d_eff + w_c_eff == base.w_d + base.w_c."""
    base = _make_fitted_base_fuser(w_d=0.7, w_c=0.3)
    cfg_on = AdaptiveConfig(adaptive_fusion=True, weight_clamp=(0.5, 1.5))
    fuser = AdaptiveFuser(base=base, config=cfg_on)

    rng = np.random.default_rng(999)
    base_sum = base.w_d + base.w_c
    for _ in range(50):
        r_d = float(rng.uniform(1e-4, 1.0))
        r_c = float(rng.uniform(1e-4, 1.0))
        res = fuser.fuse_score(1.5, -0.5, r_d=r_d, r_c=r_c)

        assert math.isclose(res.w_d_eff + res.w_c_eff, base_sum, rel_tol=1e-9)
        assert res.w_d_eff > 0.0
        assert res.w_c_eff > 0.0


def test_weight_clamp_respected_at_extremes() -> None:
    """Verify that extreme reliability ratios are bounded by weight_clamp."""
    base = _make_fitted_base_fuser(w_d=0.5, w_c=0.5)
    lo, hi = 0.5, 1.5
    cfg_on = AdaptiveConfig(adaptive_fusion=True, weight_clamp=(lo, hi))
    fuser = AdaptiveFuser(base=base, config=cfg_on)

    # Extreme 1: DINO minimally reliable (1e-6), CLIP fully reliable (1.0)
    res_min_d = fuser.fuse_score(1.0, 1.0, r_d=1e-6, r_c=1.0)
    # Ratio w_c / w_d should be at most hi / lo = 1.5 / 0.5 = 3.0
    weight_ratio_c = res_min_d.w_c_eff / res_min_d.w_d_eff
    assert weight_ratio_c <= (hi / lo) + 1e-6

    # Extreme 2: CLIP minimally reliable (1e-6), DINO fully reliable (1.0)
    res_min_c = fuser.fuse_score(1.0, 1.0, r_d=1.0, r_c=1e-6)
    weight_ratio_d = res_min_c.w_d_eff / res_min_c.w_c_eff
    assert weight_ratio_d <= (hi / lo) + 1e-6


@pytest.mark.parametrize(
    ("bad_rd", "bad_rc"),
    [
        (float("nan"), 0.5),
        (0.5, float("nan")),
        (float("inf"), 0.5),
        (0.5, float("-inf")),
        (0.0, 0.5),     # r <= 0
        (-0.2, 0.5),    # r < 0
        (1.5, 0.5),     # r > 1
        (0.5, 1.01),    # r > 1
        ("0.5", 0.5),   # string
        (True, 0.5),    # bool
    ],
)
def test_invalid_and_nan_reliability_raises(bad_rd: object, bad_rc: object) -> None:
    """Verify that non-numeric, non-finite, or out-of-(0, 1] reliabilities raise AdaptiveFusionError."""
    base = _make_fitted_base_fuser()
    cfg_on = AdaptiveConfig(adaptive_fusion=True)
    fuser = AdaptiveFuser(base=base, config=cfg_on)

    with pytest.raises(AdaptiveFusionError):
        fuser.fuse_score(1.0, 0.0, r_d=bad_rd, r_c=bad_rc)  # type: ignore[arg-type]


def test_uncertainties_to_reliabilities_mapping() -> None:
    """Verify uncertainty to reliability mapping maps [0, 1] into (0, 1]."""
    # Zero uncertainty gives maximum reliability 1.0
    r_d, r_c = uncertainties_to_reliabilities(u_prompt=0.0, u_aug=0.0, u_disagree=0.0)
    assert r_d == 1.0
    assert r_c == 1.0

    # High prompt uncertainty penalizes CLIP reliability r_c more than DINO
    r_d_p, r_c_p = uncertainties_to_reliabilities(u_prompt=0.9, u_aug=0.0, u_disagree=0.0)
    assert r_c_p < r_d_p

    # High augmentation uncertainty penalizes DINO reliability r_d more than CLIP
    r_d_a, r_c_a = uncertainties_to_reliabilities(u_prompt=0.0, u_aug=0.9, u_disagree=0.0)
    assert r_d_a < r_c_a

    # Maximum uncertainty yields bounded positive reliability
    r_d_max, r_c_max = uncertainties_to_reliabilities(u_prompt=1.0, u_aug=1.0, u_disagree=1.0)
    assert 0.0 < r_d_max <= 1.0
    assert 0.0 < r_c_max <= 1.0


def test_fuse_map_adaptive_vs_baseline() -> None:
    """Verify that fuse_map applies effective weights and respects the adaptive_fusion flag."""
    base = _make_fitted_base_fuser(w_d=0.7, w_c=0.3)
    cfg_off = AdaptiveConfig(adaptive_fusion=False)
    fuser_off = AdaptiveFuser(base=base, config=cfg_off)

    d_map = np.ones((8, 8), dtype=np.float32)
    c_map = np.ones((8, 8), dtype=np.float32) * 2.0

    map_off = fuser_off.fuse_map(d_map, c_map, r_d=0.2, r_c=0.9)
    base_map = base.fuse_map(d_map, c_map)
    assert np.array_equal(map_off, base_map)

    cfg_on = AdaptiveConfig(adaptive_fusion=True)
    fuser_on = AdaptiveFuser(base=base, config=cfg_on)
    map_on = fuser_on.fuse_map(d_map, c_map, r_d=0.2, r_c=0.9)
    assert map_on.shape == (8, 8)
    assert not np.array_equal(map_on, base_map)
