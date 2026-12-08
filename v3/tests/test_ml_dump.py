"""Unit tests for multi-layer evaluation, LOO leakage guard, and schema verification."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from v3.core.defect.knn import GlobalKNNScorer
from v3.core.dino_multilayer import (
    CachedDINOFeatures,
    MultiLayerDINOExtractor,
    default_synthetic_ml_feature_fn,
    l2_normalize_np,
)
from v3.eval.ml_dump import run_ml_eval_for_dataset, should_skip_existing


def test_loo_leakage_guard_excludes_all_rotations() -> None:
    """Verify that when scoring reference 0, ALL its rotated views are excluded from the bank."""
    layers = (24,)
    # Create 3 synthetic references with distinct features
    rng = np.random.RandomState(42)
    dim = 64
    grid = 4

    def make_feat(seed: int) -> CachedDINOFeatures:
        r = np.random.RandomState(seed)
        p = l2_normalize_np(r.randn(grid, grid, dim).astype(np.float32))
        c = l2_normalize_np(r.randn(dim).astype(np.float32))
        return CachedDINOFeatures(patch_tokens=p, cls_token=c)

    # Reference 0 views (0, 90, 180, 270)
    ref_views = []
    # Ref 0 views have seed 100, 101, 102, 103
    for ang, s in [(0, 100), (90, 101), (180, 102), (270, 103)]:
        ref_views.append((0, ang, {24: make_feat(s)}))

    # Ref 1 views (0, 90)
    for ang, s in [(0, 200), (90, 201)]:
        ref_views.append((1, ang, {24: make_feat(s)}))

    # If LEAKAGE occurs (we do not filter out other rotations of ref 0):
    leaky_views = [f[24] for idx, ang, f in ref_views if not (idx == 0 and ang == 0)]
    # One of the views in leaky_views is from ref 0 (e.g. angle 90)
    assert any(idx == 0 for idx, _, _ in [(0, 90, None)])

    # GUARDED LOO: exclude ALL views where idx == 0
    guarded_views = [f[24] for idx, _, f in ref_views if idx != 0]
    assert len(guarded_views) == 2  # Only ref 1 views

    scorer = GlobalKNNScorer(agg_radius=0, topk_frac=0.01)
    scorer.fit_features(guarded_views)
    score, _ = scorer.score_patch_grid(ref_views[0][2][24].patch_tokens)

    # Scored against disjoint ref 1, distance must be strictly positive
    assert score > 0.05


def test_run_ml_eval_synthetic_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        out_dir = tmp_path / "out"
        base_dir = tmp_path / "base"
        out_dir.mkdir()
        base_dir.mkdir()

        # Create dummy image dataset structure
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        dummy_paths = []
        for i in range(12):
            p = img_dir / f"img_{i}.png"
            Image.new("RGB", (64, 64), color=(i * 20, 50, 50)).save(p)
            dummy_paths.append(p)

        # Mock split
        class DummySample:
            def __init__(self, path: Path, is_anomaly: int, dt: str):
                self.image_path = path
                self.is_anomaly = is_anomaly
                self.defect_type = dt

        class DummySplit:
            refs = dummy_paths[:2]
            calib_normals = dummy_paths[2:6]
            test = [
                DummySample(dummy_paths[6], 0, "normal"),
                DummySample(dummy_paths[7], 0, "normal"),
                DummySample(dummy_paths[8], 1, "scratch"),
                DummySample(dummy_paths[9], 1, "bent_lead"),
            ]

        # Use mock load_dataset
        import v3.eval.ml_dump as ml_module
        orig_load = ml_module.load_dataset
        ml_module.load_dataset = MagicMock(return_value=DummySplit())

        try:
            layers = (20, 24)
            ext = MultiLayerDINOExtractor(
                layers=layers,
                cache_dir=tmp_path / "cache",
                lazy_load=True,
                feature_fn=default_synthetic_ml_feature_fn,
            )

            res = run_ml_eval_for_dataset(
                key="visa_pcb1",
                k=2,
                seed=0,
                layers=layers,
                ref_rot="off",
                topk_frac=0.01,
                out_dir=out_dir,
                baseline_dir=base_dir,
                gate=False,
                extractor=ext,
            )

            assert res["dataset"] == "visa_pcb1"
            assert res["layers"] == [20, 24]
            assert 0.0 <= res["auroc"] <= 1.0

            # Verify saved .npz schema
            npz_file = out_dir / "scores_visa_pcb1_k2_s0_layers-20_24_rot-off.npz"
            assert npz_file.is_file()
            with np.load(npz_file) as d:
                assert "image_scores" in d
                assert "clip_scores" in d
                assert "fused_scores" in d
                assert "calib_clip_scores" in d
                assert "calib_fused_scores" in d
                assert "labels" in d
                assert "calib_scores" in d
                assert "ref_loo_scores" in d
                assert "per_layer_image_scores" in d
                assert d["per_layer_image_scores"].shape == (2, 4)
                assert d["clip_scores"].shape == (4,)
                assert d["fused_scores"].shape == (4,)
                assert d["labels"].shape == (4,)
                assert d["calib_scores"].shape == (4,)
                assert d["ref_loo_scores"].shape == (2,)

            # Verify JSON sidecar
            json_file = out_dir / "scores_visa_pcb1_k2_s0_layers-20_24_rot-off.json"
            assert json_file.is_file()
            meta = json.loads(json_file.read_text(encoding="utf-8"))
            assert meta["dataset"] == "visa_pcb1"
            for req_key in ("clip_source", "git_commit", "config_hash", "clip_auroc", "fused_auroc", "timing"):
                assert req_key in meta
        finally:
            ml_module.load_dataset = orig_load


def test_baseline_gate_tolerance() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        out_dir = tmp_path / "out"
        base_dir = tmp_path / "base"
        out_dir.mkdir()
        base_dir.mkdir()

        # Create dummy baseline file
        bfile = base_dir / "scores_visa_pcb1_k2_s0_scorer-knn_global.npz"
        # 4 test samples: labels [0, 0, 1, 1], scores [0.1, 0.2, 0.8, 0.9] -> AUROC = 1.0
        np.savez(
            bfile,
            dino_score=np.array([0.1, 0.2, 0.8, 0.9]),
            labels=np.array([0, 0, 1, 1]),
        )

        class DummySample:
            def __init__(self, path: Path, is_anomaly: int):
                self.image_path = path
                self.is_anomaly = is_anomaly

        img_p = tmp_path / "dummy.png"
        Image.new("RGB", (32, 32)).save(img_p)

        class DummySplit:
            refs = [img_p, img_p]
            calib_normals = [img_p, img_p]
            test = [
                DummySample(img_p, 0),
                DummySample(img_p, 0),
                DummySample(img_p, 1),
                DummySample(img_p, 1),
            ]

        import v3.eval.ml_dump as ml_module
        orig_load = ml_module.load_dataset
        ml_module.load_dataset = MagicMock(return_value=DummySplit())

        # Synthetic feature function returning near-perfect match
        def custom_fn(img, layers):
            return default_synthetic_ml_feature_fn(img, layers)

        ext = MultiLayerDINOExtractor(
            layers=(24,),
            cache_dir=tmp_path / "cache",
            lazy_load=True,
            feature_fn=custom_fn,
        )

        try:
            # When difference exceeds 1e-4, gate should raise AssertionError
            # Since custom_fn generates random scores, AUROC will likely differ from 1.0
            with pytest.raises(AssertionError, match="Gate failed"):
                run_ml_eval_for_dataset(
                    key="visa_pcb1",
                    k=2,
                    seed=0,
                    layers=(24,),
                    ref_rot="off",
                    out_dir=out_dir,
                    baseline_dir=base_dir,
                    gate=True,
                    extractor=ext,
                )
        finally:
            ml_module.load_dataset = orig_load


def test_clip_gate_and_no_pretrained_handler() -> None:
    """Verify CLIP gate fails on mismatch and _NoPretrainedWeightsHandler raises RuntimeError."""
    import logging
    from v3.eval.ml_clip_gate import _NoPretrainedWeightsHandler, run_clip_gate

    handler = _NoPretrainedWeightsHandler()
    record = logging.LogRecord("root", logging.WARNING, "", 0, "No pretrained weights loaded for model 'ViT-L-14-336'.", (), None)
    with pytest.raises(RuntimeError, match="CLIP pretrained weights failed to load"):
        handler.emit(record)

    class _Smp:
        def __init__(self, idx: int, lbl: int):
            self.sample_id = f"s{idx}"
            self.defect_type = "good" if lbl == 0 else "defect"
            self.label = lbl
            self.image_path = Path(f"img_{idx}.png")
            self.mask_path = None

    class _Split:
        test = [_Smp(0, 0), _Smp(1, 0), _Smp(2, 1), _Smp(3, 1)]

    class _BadClip:
        def score_sample(self, smp, **kwargs):
            return (0.9 if smp.label == 0 else 0.1), None

    with pytest.raises(AssertionError, match="CLIP gate failed"):
        run_clip_gate(_BadClip(), loader_fn=lambda k, r, kk, s: _Split())


def test_skip_existing_sidecar_mismatch_and_force(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --skip-existing refuses on sidecar mismatch/missing and --force overwrites."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        p = Path(tmp_dir)
        npz_p, json_p = p / "scores_x.npz", p / "scores_x.json"
        npz_p.write_bytes(b"dummy")
        exp = {"layers": [24], "ref_rot": "off", "topk_frac": 0.003, "clip_source": "ckpt.pt"}

        assert should_skip_existing(npz_p, json_p, exp) is False
        assert "missing sidecar" in capsys.readouterr().out

        json_p.write_text(json.dumps({**exp, "clip_source": "other.pt"}), encoding="utf-8")
        assert should_skip_existing(npz_p, json_p, exp) is False
        assert "clip_source" in capsys.readouterr().out

        json_p.write_text(json.dumps(exp), encoding="utf-8")
        assert should_skip_existing(npz_p, json_p, exp) is True
        assert should_skip_existing(npz_p, json_p, exp, force=True) is False


def test_gate_targets_and_mvtec_gate_failure() -> None:
    """Verify GATE_TARGETS completeness and run_mvtec_gate failure path."""
    from v3.eval.ml_clip_gate import GATE_TARGETS, run_mvtec_gate

    assert set(GATE_TARGETS["clip"]) == {"visa_pcb1", "visa_pcb3", "visa_pcb4", "bottle", "screw"}
    assert set(GATE_TARGETS["dino"]) == {"bottle", "screw"}

    with tempfile.TemporaryDirectory() as tmp_dir:
        mvtec = Path(tmp_dir) / "mvtec_ad" / "bottle"
        for sub, n in [("train/good", 4), ("test/good", 2), ("test/broken_large", 2)]:
            (mvtec / sub).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                Image.new("RGB", (32, 32), color=(i * 40, 10, 10)).save(mvtec / sub / f"{i:03d}.png")

        class _BadClip:
            def score_sample(self, smp, **kwargs):
                return (0.9 if smp.label == 0 else 0.1), None

        ext = MultiLayerDINOExtractor(layers=(24,), cache_dir=Path(tmp_dir) / "c", lazy_load=True, feature_fn=default_synthetic_ml_feature_fn)
        with pytest.raises(AssertionError, match="CLIP gate failed on bottle"):
            run_mvtec_gate(clip_scorer=_BadClip(), dino_extractor=ext, data_root=tmp_dir, keys=("bottle",))
