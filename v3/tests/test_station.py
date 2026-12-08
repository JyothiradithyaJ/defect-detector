"""Synthetic CPU unit tests for v3.station.run."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from v3.core.contracts import Recipe, Result
from v3.station.run import (
    StationRunner,
    apply_review_labels,
    fit_conformal_tau,
    load_recipe,
    main,
    prepare_demo_dataset,
    recalibrate_tau,
)


class _StubScorer:
    """Deterministic CPU stub scorer returning mean pixel intensity as image_score."""

    def fit(self, normals: list[Image.Image], recipe: Recipe) -> None:
        self.fitted = True

    def score(self, image: Image.Image) -> Result:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        score = float(np.mean(arr))
        amap = np.full((16, 16), score, dtype=np.float32)
        return Result(verdict="PASS", mismatches=[], image_score=score, anomaly_map=amap, meta={})


def _write_solid_png(path: Path, value: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(value, value, value)).save(path)
    return path


def _write_recipe(path: Path, refs_dir: Path, calib_dir: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "name: test_station",
                f"refs_dir: {refs_dir.as_posix()}",
                f"calib_dir: {calib_dir.as_posix()}",
                "alpha: 0.05",
                "scorer: knn_global",
                "topk_frac: 0.001",
                "normaliser: ref4",
                "review_band_q: 0.10",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_once_routing_sidecar_and_log(tmp_path: Path) -> None:
    """Verify --once routes PASS, REVIEW (+ .json sidecar), and REJECT/REWORK, and writes log.jsonl."""
    refs_dir = tmp_path / "refs"
    calib_dir = tmp_path / "calib"
    watch_dir = tmp_path / "watch"
    out_dir = tmp_path / "out"

    for i, val in enumerate((10, 12, 14, 16)):
        _write_solid_png(refs_dir / f"ref_{i}.png", val)
    for i in range(20):
        _write_solid_png(calib_dir / f"cal_{i:02d}.png", 13)

    _write_solid_png(watch_dir / "01_normal.png", 0)
    _write_solid_png(watch_dir / "02_borderline.png", 13)
    _write_solid_png(watch_dir / "03_defect.png", 100)

    recipe_path = _write_recipe(tmp_path / "recipe.yaml", refs_dir, calib_dir)
    runner = StationRunner(load_recipe(recipe_path), watch_dir, out_dir, scorer=_StubScorer())
    runner.initialize()
    records = runner.process_once()

    assert [r["file"] for r in records] == ["01_normal.png", "02_borderline.png", "03_defect.png"]
    assert (out_dir / "pass" / "01_normal.png").exists()
    assert (out_dir / "review" / "02_borderline.png").exists()
    assert (out_dir / "review" / "02_borderline.json").exists()
    assert (out_dir / "reject" / "03_defect.png").exists()

    sidecar = json.loads((out_dir / "review" / "02_borderline.json").read_text(encoding="utf-8"))
    assert sidecar["verdict"] == "REVIEW"
    assert sidecar["reason"] == "high_uncertainty"

    log_lines = (out_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 3
    required_keys = {
        "timestamp",
        "file",
        "fused_score",
        "probability",
        "tau",
        "margin",
        "verdict",
        "config_hash",
        "recipe_hash",
        "layers",
        "clip_weights_source",
        "seconds_per_image",
    }
    for line in log_lines:
        rec = json.loads(line)
        assert required_keys.issubset(rec.keys())
        assert rec["layers"] == [24]
        assert rec["clip_weights_source"] == "disabled (w_c=0.0)"
        assert isinstance(rec["config_hash"], str) and len(rec["config_hash"]) > 0
        assert isinstance(rec["seconds_per_image"], float) and rec["seconds_per_image"] >= 0.0


def test_n_lt_19_alpha_notice(capsys: object) -> None:
    """Verify n < 19 calibration normals falls back to alpha=0.10 with a printed notice."""
    tau, eff_alpha = fit_conformal_tau([float(i) for i in range(1, 11)], alpha=0.05)
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert eff_alpha == 0.10
    assert tau == 10.0
    assert "alpha=0.10" in captured.out
    assert "n=10 < 19" in captured.out


def test_review_apply_and_recalibrate(tmp_path: Path, capsys: object) -> None:
    """Verify review-apply appends review_labels.jsonl and recalibrate updates tau."""
    refs_dir = tmp_path / "refs"
    calib_dir = tmp_path / "calib"
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = _write_recipe(tmp_path / "recipe.yaml", refs_dir, calib_dir)

    (out_dir / "tau_state.json").write_text(
        json.dumps({"tau": 0.0, "alpha": 0.05, "calib_scores": [0.0] * 19}),
        encoding="utf-8",
    )
    (out_dir / "log.jsonl").write_text(
        json.dumps({"file": "rev_norm.png", "fused_score": 5.0}) + "\n"
        + json.dumps({"file": "rev_def.png", "fused_score": 12.0}) + "\n",
        encoding="utf-8",
    )
    _write_solid_png(out_dir / "review_labelled" / "normal" / "rev_norm.png", 15)
    _write_solid_png(out_dir / "review_labelled" / "defect" / "rev_def.png", 80)

    appended = apply_review_labels(out_dir)
    assert len(appended) == 2
    labels_lines = (out_dir / "review_labels.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(labels_lines) == 2
    assert json.loads(labels_lines[0])["label"] == "normal"
    assert json.loads(labels_lines[1])["label"] == "defect"

    # Re-running review-apply should be idempotent
    assert apply_review_labels(out_dir) == []

    old_tau, new_tau, expected_frr = recalibrate_tau(recipe_path, out_dir)
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert old_tau == 0.0
    assert new_tau == 5.0
    assert expected_frr == 0.0
    assert "old=0.000000 -> new=5.000000" in captured.out
    assert "expected_frr=" in captured.out


def test_prepare_demo_copy_only(tmp_path: Path) -> None:
    """Verify prepare-demo builds refs/ (k=4), calib/, and watch/ without modifying visa_root."""
    visa_root = tmp_path / "VisA"
    out_dir = tmp_path / "station_demo"
    csv_path = visa_root / "split_csv" / "1cls.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[list[str]] = [["object", "split", "label", "image"]]
    for i in range(7):
        rel = f"pcb1/Data/Images/Normal/{i:04d}.png"
        _write_solid_png(visa_root / rel, 10 + i)
        rows.append(["pcb1", "train", "normal", rel])
    for i in range(2):
        rel = f"pcb1/Data/Images/Anomaly/{i:04d}.png"
        _write_solid_png(visa_root / rel, 90 + i)
        rows.append(["pcb1", "test", "anomaly", rel])
    rows.append(["candle", "train", "normal", "candle/0000.png"])

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)

    counts = prepare_demo_dataset(visa_root, out_dir)
    assert counts == {"refs": 4, "calib": 3, "watch": 2}
    assert len(list((out_dir / "refs").iterdir())) == 4
    assert len(list((out_dir / "calib").iterdir())) == 3
    assert len(list((out_dir / "watch").iterdir())) == 2
    # Source files remain intact
    assert (visa_root / "pcb1/Data/Images/Normal/0000.png").exists()
    assert main(["review-apply", "--out", str(tmp_path / "unused_out")]) == 0


def test_station_dino_layers_default_and_multilayer(tmp_path: Path) -> None:
    """Verify dino_layers defaults to [24] (GlobalKNNScorer) and switches to MultiLayerKNNScorer for [20, 24]."""
    from v3.core.defect.knn import GlobalKNNScorer
    from v3.core.dino_multilayer import MultiLayerKNNScorer

    r_default = StationRunner({"name": "default"}, tmp_path / "w1", tmp_path / "o1")
    assert isinstance(r_default.scorer, GlobalKNNScorer)
    assert r_default.layers == [24]

    r_ml = StationRunner({"name": "ml", "dino_layers": [20, 24]}, tmp_path / "w2", tmp_path / "o2")
    assert isinstance(r_ml.scorer, MultiLayerKNNScorer)
    assert r_ml.scorer.layers == (20, 24)
    assert r_ml.layers == [20, 24]
