"""Unit tests for multi-layer DINOv2 feature extractor and pose classification."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from v3.core.dino_multilayer import (
    MultiLayerDINOExtractor,
    default_synthetic_ml_feature_fn,
    generate_rotated_views,
    is_free_pose,
    load_pose_classes,
)


def test_pose_classification_rules() -> None:
    mapping = load_pose_classes()
    assert len(mapping) > 10

    # Fixed-pose categories must NEVER be free-pose
    fixed_cats = ["visa_pcb1", "visa_pcb2", "cable", "transistor", "autovi_ew", "loco_sc", "carpet", "zipper"]
    for cat in fixed_cats:
        assert not is_free_pose(cat, mapping), f"{cat} must be fixed_pose"

    # Free-pose categories must be recognized
    free_cats = ["screw", "hazelnut", "metal_nut", "bottle", "capsule", "pill"]
    for cat in free_cats:
        assert is_free_pose(cat, mapping), f"{cat} must be free_pose"


def test_generate_rotated_views_fixed_vs_free() -> None:
    img = Image.new("RGB", (100, 100), color=(128, 64, 32))

    # Fixed-pose: should remain single view even if ref_rot is 90 or 45
    v_pcb = generate_rotated_views(img, category="visa_pcb1", ref_rot="90")
    assert len(v_pcb) == 1
    assert v_pcb[0][1] == 0

    v_wire = generate_rotated_views(img, category="autovi_ew", ref_rot="45")
    assert len(v_wire) == 1
    assert v_wire[0][1] == 0

    # Free-pose: rotation applied according to ref_rot
    v_screw_off = generate_rotated_views(img, category="screw", ref_rot="off")
    assert len(v_screw_off) == 1

    v_screw_90 = generate_rotated_views(img, category="screw", ref_rot="90")
    assert len(v_screw_90) == 4
    angles_90 = [ang for _, ang in v_screw_90]
    assert angles_90 == [0, 90, 180, 270]

    v_screw_45 = generate_rotated_views(img, category="screw", ref_rot="45")
    assert len(v_screw_45) == 8
    angles_45 = [ang for _, ang in v_screw_45]
    assert angles_45 == [0, 45, 90, 135, 180, 225, 270, 315]


def test_extractor_cache_key_includes_layers() -> None:
    dummy_bytes = b"fake_image_bytes_12345"
    ext_24 = MultiLayerDINOExtractor(layers=(24,), lazy_load=True, feature_fn=default_synthetic_ml_feature_fn)
    ext_20_24 = MultiLayerDINOExtractor(layers=(20, 24), lazy_load=True, feature_fn=default_synthetic_ml_feature_fn)

    key_24 = ext_24.get_cache_key_from_bytes(dummy_bytes)
    key_20_24 = ext_20_24.get_cache_key_from_bytes(dummy_bytes)

    assert key_24 != key_20_24
    assert len(key_24) == 64
    assert len(key_20_24) == 64


def test_extractor_synthetic_features_and_caching() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        layers = (16, 20, 24)
        ext = MultiLayerDINOExtractor(
            layers=layers,
            cache_dir=tmp_path / "cache",
            lazy_load=True,
            feature_fn=default_synthetic_ml_feature_fn,
        )

        test_img_path = tmp_path / "test.png"
        img = Image.new("RGB", (200, 200), color=(10, 20, 30))
        img.save(test_img_path)

        feats1 = ext.get_features(test_img_path)
        assert set(feats1.keys()) == set(layers)
        for layer in layers:
            p = feats1[layer].patch_tokens
            c = feats1[layer].cls_token
            assert p.shape == (40, 40, 1024)
            assert c.shape == (1024,)
            # Check L2 normalization
            norms = np.linalg.norm(p, axis=-1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-5)

        # Ensure cache file was created
        key = ext.get_cache_key(test_img_path)
        cfile = tmp_path / "cache" / f"{key}.npz"
        assert cfile.is_file()

        # Load again from cache (fp16 round-trip tolerance)
        feats2 = ext.get_features(test_img_path)
        for layer in layers:
            np.testing.assert_allclose(feats1[layer].patch_tokens, feats2[layer].patch_tokens, atol=1e-4)
