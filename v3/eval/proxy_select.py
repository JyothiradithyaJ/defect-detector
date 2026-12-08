"""Offline variant selection & fixed H2/H3 analysis (PROTOCOL_PROXY_V1 Amendment A1)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from v3.core.qc import compute_robust_median_mad
from v3.eval.proxy_analysis import (
    _auroc, _fmt_ci, bootstrap_ci, conformal_tau, load_scores,
    paired_bootstrap_diff, realised_frr, review_band,
)

TOPK_FRACS: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03)
SCORERS: tuple[str, ...] = ("knn_global", "knn_positional")
NORMALISERS: tuple[str, ...] = ("ref4", "calib")
VISA_BOARDS: tuple[str, ...] = ("visa_pcb1", "visa_pcb2", "visa_pcb3", "visa_pcb4")
TRANSFER_KEYS: tuple[str, ...] = ("loco_sc", "autovi_ew")
SEEDS: tuple[int, ...] = (0, 1, 2)


class Variant(NamedTuple):
    """Single configuration in the 16-variant Amendment A1 grid."""

    topk_frac: float
    scorer: str
    normaliser: str

    @property
    def label(self) -> str:
        return f"{self.topk_frac:.3f}|{self.scorer}|{self.normaliser}"


VARIANT_GRID: tuple[Variant, ...] = tuple(
    Variant(f, s, n) for f in TOPK_FRACS for s in SCORERS for n in NORMALISERS
)
BASELINE_VARIANT = Variant(0.001, "knn_global", "ref4")


def _extract_top64(
    data: dict[str, Any], scorer: str, from_separate_file: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if scorer == "knn_global" or from_separate_file:
        keys = ("dino_top64", "calib_dino_top64", "ref_dino_loo_top64")
    elif scorer == "knn_positional":
        prefix = next((p for p in ("pos_", "knn_positional_") if f"{p}dino_top64" in data), None)
        if prefix is None:
            raise KeyError(f"Missing top64 arrays for scorer={scorer!r}.")
        keys = (f"{prefix}dino_top64", f"{prefix}calib_dino_top64", f"{prefix}ref_dino_loo_top64")
    else:
        raise KeyError(f"Missing top64 arrays for scorer={scorer!r}.")
    return tuple(np.asarray(data[k], dtype=np.float64) for k in keys)  # type: ignore[return-value]


def score_variant(
    data: dict[str, Any], variant: Variant, from_separate_file: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (raw_dino, fused_score, calib_fused) for a single variant."""
    dino_t64, cal_t64, ref_t64 = _extract_top64(data, variant.scorer, from_separate_file)
    k_patch = max(1, round(1600 * variant.topk_frac))
    raw_dino = np.mean(dino_t64[:, :k_patch], axis=1)
    raw_cal = np.mean(cal_t64[:, :k_patch], axis=1)
    raw_ref = np.mean(ref_t64[:, :k_patch], axis=1)

    if variant.normaliser == "ref4":
        med_d, mad_d = compute_robust_median_mad(raw_ref, min_mad=1e-3)
    elif variant.normaliser == "calib":
        med_d, mad_d = compute_robust_median_mad(raw_cal, min_mad=1e-3)
    else:
        raise ValueError(f"Unknown normaliser: {variant.normaliser!r}")

    z_dino = (raw_dino - med_d) / mad_d
    z_cal_dino = (raw_cal - med_d) / mad_d
    clip_raw = np.asarray(data["clip_score"], dtype=np.float64)
    if "calib_clip" in data and len(data["calib_clip"]) > 0:
        cal_clip = np.asarray(data["calib_clip"], dtype=np.float64)
        med_c, mad_c = compute_robust_median_mad(cal_clip, min_mad=1e-3)
        z_clip, z_cal_clip = (clip_raw - med_c) / mad_c, (cal_clip - med_c) / mad_c
    else:
        z_clip, z_cal_clip = clip_raw, np.zeros_like(z_cal_dino)

    return raw_dino, 0.7 * z_dino + 0.3 * z_clip, 0.7 * z_cal_dino + 0.3 * z_cal_clip


def check_baseline_gate(
    dataset: dict[tuple[str, int], dict[str, dict[str, Any]]], tol: float = 1e-9
) -> None:
    """Fail loudly if baseline (0.001, knn_global, ref4) differs from stored arrays."""
    for (key, seed), scorer_map in sorted(dataset.items()):
        d = scorer_map["knn_global"]
        raw_dino, fused, _ = score_variant(d, BASELINE_VARIANT)
        dd = float(np.max(np.abs(raw_dino - np.asarray(d["dino_score"], dtype=np.float64))))
        df = float(np.max(np.abs(fused - np.asarray(d["fused_score"], dtype=np.float64))))
        if dd > tol or df > tol:
            raise AssertionError(
                f"Baseline gate failed on {key} seed={seed}: max|dino|={dd:.3e}, max|fused|={df:.3e}"
            )


def _score_entry(
    scorer_map: dict[str, dict[str, Any]], variant: Variant
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if variant.scorer == "knn_positional" and "knn_positional" in scorer_map:
        return score_variant(scorer_map["knn_positional"], variant, from_separate_file=True)
    return score_variant(scorer_map["knn_global"], variant, from_separate_file=False)


def evaluate_all_variants(
    dataset: dict[tuple[str, int], dict[str, dict[str, Any]]],
    keys: tuple[str, ...] | list[str],
    seeds: tuple[int, ...] = SEEDS,
    n_boot: int = 1000,
    boot_seed: int = 0,
) -> dict[str, dict[Variant, dict[str, Any]]]:
    """Evaluate all 16 variants per key with paired bootstrap delta vs baseline."""
    results: dict[str, dict[Variant, dict[str, Any]]] = {}
    for key in keys:
        avail = [s for s in seeds if (key, s) in dataset]
        if not avail:
            continue
        ref_map = dataset[(key, avail[0])]
        y_ref = np.asarray(ref_map["knn_global"]["labels"], dtype=np.int64)
        _, base_ref, _ = _score_entry(ref_map, BASELINE_VARIANT)

        key_res: dict[Variant, dict[str, Any]] = {}
        for var in VARIANT_GRID:
            aucs = [_auroc(np.asarray(dataset[(key, s)]["knn_global"]["labels"], dtype=np.int64), _score_entry(dataset[(key, s)], var)[1]) for s in avail]
            _, fused_ref, cal_ref = _score_entry(ref_map, var)
            tau = conformal_tau(cal_ref)
            delta_ci = paired_bootstrap_diff(
                lambda yy, sv, _sb: _auroc(yy, sv), lambda yy, _sv, sb: _auroc(yy, sb),
                y_ref, fused_ref, base_ref, n=n_boot, seed=boot_seed,
            )
            key_res[var] = {
                "auroc_mean": float(np.mean(aucs)), "delta_ci": delta_ci, "tau": tau,
                "frr": realised_frr(fused_ref[y_ref == 0], tau),
                "recall": float(np.mean(fused_ref[y_ref == 1] >= tau)),
            }
        results[key] = key_res
    return results


def loo_select_visa(
    results: dict[str, dict[Variant, dict[str, Any]]], boards: tuple[str, ...] = VISA_BOARDS
) -> list[dict[str, Any]]:
    """Leave-one-board-out selection on visa_pcb1..4."""
    present = [b for b in boards if b in results]
    folds: list[dict[str, Any]] = []
    for held_out in present:
        train = [b for b in present if b != held_out]
        if not train:
            continue
        best = max(VARIANT_GRID, key=lambda v: float(np.mean([results[b][v]["auroc_mean"] for b in train])))
        folds.append({
            "held_out": held_out, "variant": best,
            "train_auroc": float(np.mean([results[b][best]["auroc_mean"] for b in train])),
            "test_auroc": results[held_out][best]["auroc_mean"],
            "test_delta_ci": results[held_out][best]["delta_ci"],
            "test_frr": results[held_out][best]["frr"], "test_recall": results[held_out][best]["recall"],
        })
    return folds


def select_global_variant(
    results: dict[str, dict[Variant, dict[str, Any]]], boards: tuple[str, ...] = VISA_BOARDS
) -> Variant:
    """Select ONE global variant maximizing mean AUROC across VisA boards."""
    present = [b for b in boards if b in results]
    if not present:
        raise ValueError("No VisA boards available for global variant selection.")
    return max(VARIANT_GRID, key=lambda v: float(np.mean([results[b][v]["auroc_mean"] for b in present])))


def h3_error_auroc(
    labels: np.ndarray, fused_score: np.ndarray, calib_fused: np.ndarray,
    disagree: np.ndarray, n_boot: int = 1000, seed: int = 0,
) -> tuple[float, float, float]:
    """Fixed H3: AUROC of disagreement predicting error (pred != labels) at tau."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(fused_score, dtype=np.float64)
    tau = conformal_tau(calib_fused)
    err_target = ((s >= tau).astype(np.int64) != y).astype(np.int64)
    if len(np.unique(err_target)) < 2:
        return float("nan"), float("nan"), float("nan")
    return bootstrap_ci(_auroc, err_target, np.asarray(disagree, dtype=np.float64), n=n_boot, seed=seed)


def h2_margin_vs_random(
    labels: np.ndarray, scores: np.ndarray, tau: float, q: float,
    n_draws: int = 500, seed: int = 0,
) -> dict[str, float]:
    """Fixed H2: margin abstention vs random abstention at coverage (1-q) over n_draws."""
    y, s = np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)
    cov, err_margin = review_band(s, tau, y, q)
    n = len(s)
    n_keep = n - min(max(int(round(q * n)), 0), n - 1)
    pred = (s >= tau).astype(np.int64)
    rng = np.random.default_rng(seed)
    rand_errs = np.array(
        [np.mean(pred[idx] != y[idx]) for idx in (rng.choice(n, size=n_keep, replace=False) for _ in range(n_draws))],
        dtype=np.float64,
    )
    diffs = rand_errs - err_margin
    return {
        "coverage": cov, "err_margin": err_margin, "err_random_mean": float(np.mean(rand_errs)),
        "diff_mean": float(np.mean(diffs)), "diff_ci_lo": float(np.quantile(diffs, 0.025)), "diff_ci_hi": float(np.quantile(diffs, 0.975)),
    }


def _load_dataset(
    cache_dir: Path, pos_dir: Path | None, keys: list[str], seeds: tuple[int, ...], k: int
) -> dict[tuple[str, int], dict[str, dict[str, Any]]]:
    dataset: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for key in keys:
        for s in seeds:
            p_glob = next((c for c in (cache_dir / f"scores_{key}_k{k}_s{s}_scorer-knn_global.npz", cache_dir / f"scores_{key}_k{k}_s{s}.npz") if c.exists()), None)
            if p_glob is None:
                continue
            entry: dict[str, dict[str, Any]] = {"knn_global": load_scores(p_glob)}
            for cand in [
                cache_dir / f"scores_{key}_k{k}_s{s}_scorer-knn_positional.npz",
                (pos_dir / p_glob.name) if pos_dir else None,
                cache_dir / f"scores_{key}_k{k}_s{s}_knn_positional.npz",
                cache_dir / f"scores_{key}_k{k}_s{s}_pos.npz",
            ]:
                if cand is not None and cand.exists():
                    entry["knn_positional"] = load_scores(cand)
                    break
            dataset[(key, s)] = entry
    return dataset


def _format_variant_table(key: str, key_res: dict[Variant, dict[str, Any]]) -> str:
    lines = [
        f"\n### {key} (All 16 Variants)",
        "| topk_frac | scorer | normaliser | AUROC (mean) | Delta vs Base [95% CI] | FRR | Recall |",
        "|---:|---|---|---:|---|---:|---:|",
    ]
    for var in VARIANT_GRID:
        r = key_res[var]
        lines.append(f"| {var.topk_frac:.3f} | {var.scorer} | {var.normaliser} | {r['auroc_mean']:.4f} | {_fmt_ci(r['delta_ci'])} | {r['frr']:.3f} | {r['recall']:.3f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Amendment A1 variant selection and fixed H2/H3."""
    parser = argparse.ArgumentParser(description="Amendment A1 offline variant selection.")
    parser.add_argument("--dir", type=Path, default=Path(r"D:\defect_cache\proxy"))
    parser.add_argument("--pos-dir", type=Path, default=None)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args(argv)

    all_keys, seeds = list(VISA_BOARDS) + list(TRANSFER_KEYS), tuple(args.seeds)
    dataset = _load_dataset(args.dir, args.pos_dir, all_keys, seeds, args.k)
    if not dataset:
        raise FileNotFoundError(f"No score files found in {args.dir} for k={args.k}, seeds={seeds}")

    check_baseline_gate(dataset, tol=args.tol)
    print(f"Baseline-equality gate: PASSED (tol={args.tol:.1e})")

    results = evaluate_all_variants(dataset, all_keys, seeds=seeds, n_boot=args.n_boot)
    for key in all_keys:
        if key in results:
            print(_format_variant_table(key, results[key]))

    folds = loo_select_visa(results)
    if folds:
        print("\n### VisA LOO Selection")
        for f in folds:
            print(f"- Held-out `{f['held_out']}` -> `{f['variant'].label}` (train={f['train_auroc']:.4f}, test={f['test_auroc']:.4f}, delta={_fmt_ci(f['test_delta_ci'])}, FRR={f['test_frr']:.3f}, Recall={f['test_recall']:.3f})")
        gvar = select_global_variant(results)
        sig = sum(1 for b in VISA_BOARDS if b in results and results[b][gvar]["delta_ci"][1] > 0.0)
        verdict = "PASS (>=3 boards)" if sig >= 3 else "NULL (<3 boards with CI > 0)"
        print(f"\nGlobal VisA variant: `{gvar.label}` -> {verdict} ({sig}/4 boards)")
        for tk in TRANSFER_KEYS:
            if tk in results:
                tr = results[tk][gvar]
                print(f"- Frozen transfer `{tk}`: AUROC={tr['auroc_mean']:.4f}, delta={_fmt_ci(tr['delta_ci'])}, FRR={tr['frr']:.3f}, Recall={tr['recall']:.3f}")

    print("\n### Fixed H2 (500-draw random) & Fixed H3 (Error Prediction)")
    for key in all_keys:
        if (key, seeds[0]) not in dataset:
            continue
        d = dataset[(key, seeds[0])]["knn_global"]
        y, s, cal = np.asarray(d["labels"], dtype=np.int64), np.asarray(d["fused_score"], dtype=np.float64), np.asarray(d["calib_fused"], dtype=np.float64)
        dis = np.asarray(d["disagree"], dtype=np.float64) if "disagree" in d else np.abs(np.asarray(d["dino_score"], dtype=np.float64) - np.asarray(d["clip_score"], dtype=np.float64))
        h3 = h3_error_auroc(y, s, cal, dis, n_boot=args.n_boot)
        h2 = h2_margin_vs_random(y, s, conformal_tau(cal), q=0.10, n_draws=500, seed=0)
        print(f"- {key}: H3={_fmt_ci(h3)} | H2(q=0.10) err_m={h2['err_margin']:.3f}, err_r={h2['err_random_mean']:.3f}, diff={h2['diff_mean']:.3f} [{h2['diff_ci_lo']:.3f}, {h2['diff_ci_hi']:.3f}]")


if __name__ == "__main__":
    main()
