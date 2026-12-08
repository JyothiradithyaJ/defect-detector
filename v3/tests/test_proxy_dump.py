"""Unit tests for v3.eval.proxy_dump using stub splits and stub scorers (no real data)."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from v3.config import load_v3_config
from v3.core.calibrate import LogisticCalibrator
from v3.core.fusion import BranchFuser
from v3.eval.metrics import image_auroc
from v3.eval.proxy_dump import _top64_from_patch_map, dump_proxy_scores, main, parse_args, run_repro
from v3.eval.splits import DatasetSample


@dataclass(frozen=True)
class _StubSample:
    path: str
    label: int
    dtype: str


@dataclass
class _StubSplit:
    key: str
    k: int
    seed: int
    refs: list[str]
    calib_normals: list[str]
    test: list[_StubSample]
    excluded: list[str]


def _make_stub_scorer(score_map: dict[str, tuple[float, float, float]], ref_dino: list[float]):
    def _scorer(cat: str, samples: list[DatasetSample], ref_paths: list[Path], need_maps: bool = True) -> dict[str, Any]:
        d_scores = [score_map[s.image_path.name][0] for s in samples]
        c_scores = [score_map[s.image_path.name][1] for s in samples]
        a_scores = [score_map[s.image_path.name][2] for s in samples] if need_maps else []
        return {
            "labels": [s.label for s in samples],
            "ref_dino_scores": list(ref_dino),
            "dino_scores": d_scores,
            "clip_scores": c_scores,
            "stage_a_scores": a_scores,
        }

    return _scorer


def test_dump_proxy_scores_npz_and_sidecar(tmp_path: Path) -> None:
    """Verify .npz arrays, dtypes, paths_sha256, BranchFuser output, and all 11 sidecar keys."""
    test_items = [
        _StubSample(str(tmp_path / "test_b.png"), 0, "good"),
        _StubSample(str(tmp_path / "test_a.png"), 1, "bent"),
        _StubSample(str(tmp_path / "test_c.png"), 1, "scratch"),
    ]
    calib_items = [str(tmp_path / "cal_0.png"), str(tmp_path / "cal_1.png"), str(tmp_path / "cal_2.png")]
    ref_items = [str(tmp_path / "ref_0.png"), str(tmp_path / "ref_1.png")]
    split = _StubSplit(key="stub_pcb", k=2, seed=3, refs=ref_items, calib_normals=calib_items, test=test_items, excluded=[])

    score_map = {
        "test_b.png": (0.10, -0.20, 0.50),
        "test_a.png": (0.90, 0.80, 2.50),
        "test_c.png": (0.75, 0.60, 1.80),
        "cal_0.png": (0.12, -0.10, 0.0),
        "cal_1.png": (0.15, -0.05, 0.0),
        "cal_2.png": (0.18, 0.00, 0.0),
    }
    ref_dino = [0.11, 0.14]
    out_dir = tmp_path / "proxy_out"

    npz_path, json_path = dump_proxy_scores(
        key="stub_pcb",
        data_root=tmp_path,
        out_dir=out_dir,
        k=2,
        seed=3,
        adaptive=False,
        loader_fn=lambda key, root, k, seed: split,
        scorer_fn=_make_stub_scorer(score_map, ref_dino),
    )

    assert npz_path == out_dir / "scores_stub_pcb_k2_s3_scorer-knn_global.npz"
    assert json_path == out_dir / "scores_stub_pcb_k2_s3_scorer-knn_global.json"

    with np.load(npz_path) as data:
        assert data["labels"].dtype == np.int8
        assert data["labels"].tolist() == [0, 1, 1]
        assert data["types"].dtype == np.dtype("<U32")
        assert data["types"].tolist() == ["good", "bent", "scratch"]
        for arr_key in ("dino_score", "clip_score", "fused_score", "stage_a_score", "calib_dino", "calib_clip", "calib_fused", "ref_dino_loo", "dino_top64", "calib_dino_top64", "ref_dino_loo_top64"):
            assert data[arr_key].dtype == np.float64
        assert data["calib_dino"].shape == (3,)
        assert data["dino_top64"].shape == (3, 64)
        assert data["calib_dino_top64"].shape == (3, 64)
        assert data["ref_dino_loo_top64"].shape == (2, 64)
        assert data["ref_dino_loo"].tolist() == pytest.approx(ref_dino)

        expected_sha = hashlib.sha256("\n".join(sorted(Path(t.path).as_posix() for t in test_items)).encode("utf-8")).hexdigest()
        assert str(data["paths_sha256"]) == expected_sha

        fuser = BranchFuser(w_d=0.7, w_c=0.3, min_mad=1e-3)
        fuser.fit(ref_dino, [-0.10, -0.05, 0.00])
        exp_fused = [fuser.fuse_score(score_map[Path(t.path).name][0], score_map[Path(t.path).name][1]) for t in test_items]
        assert data["fused_score"].tolist() == pytest.approx(exp_fused, abs=1e-12)

    sidecar = json.loads(json_path.read_text(encoding="utf-8"))
    expected_keys = {"key", "k", "seed", "scorer", "commit", "config_hash", "frozen_sha256", "protocol_sha256", "n_test", "n_calib", "created_utc", "adaptive"}
    assert set(sidecar.keys()) == expected_keys
    assert sidecar["scorer"] == "knn_global"
    assert sidecar["n_test"] == 3
    assert sidecar["n_calib"] == 3
    assert sidecar["adaptive"] is False


def test_repro_gate_pass_and_mismatch(tmp_path: Path) -> None:
    """Verify --repro passes within 1e-9 and returns non-zero on mismatch."""
    cfg = load_v3_config()
    frozen = json.loads(cfg.frozen_settings_json.read_text(encoding="utf-8"))
    cal = LogisticCalibrator(temperature=float(frozen["calibration"]["temperature"]), bias=float(frozen["calibration"]["bias"]), is_calibrated=True)

    eval_samples = [
        DatasetSample("b0", "bottle", "good", 0, tmp_path / "b0.png", None),
        DatasetSample("b1", "bottle", "broken", 1, tmp_path / "b1.png", None),
        DatasetSample("s0", "screw", "good", 0, tmp_path / "s0.png", None),
        DatasetSample("s1", "screw", "scratch", 1, tmp_path / "s1.png", None),
    ]
    score_map = {
        "b0.png": (0.10, -0.50, 0.2),
        "b1.png": (0.95, 0.90, 2.0),
        "s0.png": (0.20, -0.30, 0.3),
        "s1.png": (0.60, 0.40, 1.1),
    }
    ref_dino = [0.10, 0.12]
    val_clip = [-0.40, -0.20, 0.00]
    val_cache = tmp_path / "step5_val_cache.json"
    val_cache.write_text(json.dumps({"val_normal_clip_scores": val_clip}), encoding="utf-8")

    fuser = BranchFuser(w_d=0.7, w_c=0.3, min_mad=1e-3)
    fuser.fit(ref_dino, val_clip)
    csv_path = tmp_path / "phase_5_compare.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["category", "fused_ab_img_auroc", "fused_ab_ece"])
        w.writeheader()
        for cat, names in (("bottle", ("b0.png", "b1.png")), ("screw", ("s0.png", "s1.png"))):
            fused = [fuser.fuse_score(score_map[n][0], score_map[n][1]) for n in names]
            w.writerow({"category": cat, "fused_ab_img_auroc": image_auroc([0, 1], fused), "fused_ab_ece": cal.evaluate_ece(fused, [0, 1])})

    rc_pass = run_repro(
        cfg=cfg,
        scorer_fn=_make_stub_scorer(score_map, ref_dino),
        csv_path=csv_path,
        val_cache_path=val_cache,
        splits_fn=lambda **_: (["carpet"], ["bottle", "screw"], [], eval_samples),
        refs_fn=lambda root, cat, max_refs: [tmp_path / f"{cat}_r0.png", tmp_path / f"{cat}_r1.png"],
    )
    assert rc_pass == 0

    bad_csv = tmp_path / "bad_compare.csv"
    with open(bad_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["category", "fused_ab_img_auroc", "fused_ab_ece"])
        w.writeheader()
        w.writerow({"category": "bottle", "fused_ab_img_auroc": 0.5, "fused_ab_ece": 0.5})
        w.writerow({"category": "screw", "fused_ab_img_auroc": 0.5, "fused_ab_ece": 0.5})

    rc_fail = run_repro(
        cfg=cfg,
        scorer_fn=_make_stub_scorer(score_map, ref_dino),
        csv_path=bad_csv,
        val_cache_path=val_cache,
        splits_fn=lambda **_: (["carpet"], ["bottle", "screw"], [], eval_samples),
        refs_fn=lambda root, cat, max_refs: [tmp_path / f"{cat}_r0.png", tmp_path / f"{cat}_r1.png"],
    )
    assert rc_fail == 1


def test_cli_dry_run_modes(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --dry-run exits 0 for both dump and --repro modes."""
    assert main(["--key", "visa_pcb1", "--dry-run"]) == 0
    assert "[DRY-RUN]" in capsys.readouterr().out
    assert main(["--key", "visa_pcb1", "--scorer", "knn_positional", "--dry-run"]) == 0
    assert "scorer=knn_positional" in capsys.readouterr().out
    assert main(["--repro", "--dry-run"]) == 0
    assert "--repro" in capsys.readouterr().out


def test_top64_shapes_order_and_positional_scorer(tmp_path: Path) -> None:
    """Verify top64 shapes, descending order, top-2 mean consistency, and knn_positional naming."""
    rng = np.random.default_rng(7)
    test_items = [_StubSample(str(tmp_path / f"t_{i}.png"), i % 2, "good" if i % 2 == 0 else "cut") for i in range(4)]
    calib_items = [str(tmp_path / f"c_{i}.png") for i in range(3)]
    ref_items = [str(tmp_path / f"r_{i}.png") for i in range(2)]
    split = _StubSplit(key="stub_pos", k=2, seed=1, refs=ref_items, calib_normals=calib_items, test=test_items, excluded=[])

    def _top64_stub_scorer(cat: str, samples: list[DatasetSample], ref_paths: list[Path], need_maps: bool = True) -> dict[str, Any]:
        top64_rows = np.stack([_top64_from_patch_map(rng.uniform(0.0, 1.0, size=(40, 40))) for _ in samples])
        ref_rows = np.stack([_top64_from_patch_map(rng.uniform(0.0, 0.5, size=(40, 40))) for _ in ref_paths])
        return {
            "labels": [s.label for s in samples],
            "ref_dino_scores": ref_rows[:, :2].mean(axis=1).tolist(),
            "dino_scores": top64_rows[:, :2].mean(axis=1).tolist(),
            "clip_scores": [0.1 * i for i in range(len(samples))],
            "stage_a_scores": [0.0] * len(samples),
            "dino_top64": top64_rows,
            "ref_dino_loo_top64": ref_rows,
        }

    assert parse_args(["--key", "stub_pos", "--scorer", "knn_positional"]).scorer == "knn_positional"
    out_dir = tmp_path / "pos_out"
    npz_path, json_path = dump_proxy_scores(
        key="stub_pos", data_root=tmp_path, out_dir=out_dir, k=2, seed=1, scorer="knn_positional",
        loader_fn=lambda key, root, k, seed: split, scorer_fn=_top64_stub_scorer,
    )
    assert npz_path == out_dir / "scores_stub_pos_k2_s1_scorer-knn_positional.npz"
    sidecar = json.loads(json_path.read_text(encoding="utf-8"))
    assert sidecar["scorer"] == "knn_positional"

    with np.load(npz_path) as data:
        assert data["dino_top64"].shape == (4, 64)
        assert data["calib_dino_top64"].shape == (3, 64)
        assert data["ref_dino_loo_top64"].shape == (2, 64)
        for arr_key in ("dino_top64", "calib_dino_top64", "ref_dino_loo_top64"):
            arr = data[arr_key]
            assert arr.dtype == np.float64
            assert np.all(np.diff(arr, axis=1) <= 0.0)
        assert np.allclose(data["dino_score"], data["dino_top64"][:, :2].mean(axis=1), atol=1e-12, rtol=0.0)
        assert np.allclose(data["calib_dino"], data["calib_dino_top64"][:, :2].mean(axis=1), atol=1e-12, rtol=0.0)
        assert np.allclose(data["ref_dino_loo"], data["ref_dino_loo_top64"][:, :2].mean(axis=1), atol=1e-12, rtol=0.0)
