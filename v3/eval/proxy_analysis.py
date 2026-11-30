"""Proxy evaluation analysis library and CLI (PROTOCOL_PROXY_V1).

Pure numpy/sklearn analysis functions (no torch) for conformal calibration,
review-band abstention, ECE, paired bootstrap CIs, and H1/H2/H3/H5/H6 tables.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import roc_auc_score

_FILE_RE = re.compile(r"^scores_(.+)_k(\d+)_s(\d+)(_adaptive)?\.npz$")


def load_scores(path: str | Path) -> dict[str, Any]:
    """Load a proxy score .npz file and its optional .json sidecar."""
    npz_path = Path(path)
    with np.load(npz_path, allow_pickle=False) as z:
        data: dict[str, Any] = {k: z[k] for k in z.files}
    json_path = npz_path.with_suffix(".json")
    if json_path.exists():
        data["meta"] = json.loads(json_path.read_text(encoding="utf-8"))
    return data


def _default_alpha(n: int) -> float:
    return 0.05 if n >= 19 else 0.10


def conformal_tau(calib_scores: np.ndarray, alpha: float | None = None) -> float:
    """Conformal threshold: k-th smallest calibration score, k=ceil((n+1)(1-alpha))."""
    scores = np.asarray(calib_scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return float("inf")
    a = _default_alpha(n) if alpha is None else float(alpha)
    k = math.ceil((n + 1) * (1.0 - a))
    if k > n:
        return float("inf")
    if k <= 0:
        return float("-inf")
    return float(np.sort(scores)[k - 1])


def percentile_tau(calib_scores: np.ndarray, alpha: float | None = None) -> float:
    """Percentile baseline threshold at (1 - alpha) * 100."""
    scores = np.asarray(calib_scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return float("inf")
    a = _default_alpha(n) if alpha is None else float(alpha)
    return float(np.percentile(scores, 100.0 * (1.0 - a)))


def realised_frr(scores_normal: np.ndarray, tau: float) -> float:
    """Fraction of held-out normal scores >= tau."""
    s = np.asarray(scores_normal, dtype=np.float64)
    if len(s) == 0:
        raise ValueError("scores_normal must not be empty.")
    return float(np.mean(s >= tau))


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Binary Expected Calibration Error (matching v3/eval/metrics.py)."""
    if bins < 1:
        raise ValueError("bins must be at least 1.")
    p = np.asarray(prob, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    if p.shape != labels.shape:
        raise ValueError("prob and y must have identical shapes.")
    if len(p) == 0:
        raise ValueError("prob must not be empty.")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("prob must be in [0.0, 1.0].")
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    total = len(p)
    err = 0.0
    for i in range(bins):
        lo, hi = boundaries[i], boundaries[i + 1]
        in_bin = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            err += (cnt / total) * abs(float(p[in_bin].mean()) - float(labels[in_bin].mean()))
    return float(err)


def _auroc(y: np.ndarray, scores: np.ndarray) -> float:
    y_arr = np.asarray(y, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y_arr)) < 2:
        raise ValueError("AUROC requires both classes.")
    return float(roc_auc_score(y_arr, s_arr))


def bootstrap_ci(
    fn: Callable[..., float], *arrays: np.ndarray, n: int = 1000, seed: int = 0, ci: float = 0.95
) -> tuple[float, float, float]:
    """Bootstrap (point_estimate, ci_low, ci_high) over axis 0 of arrays."""
    arrs = [np.asarray(a) for a in arrays]
    size = len(arrs[0])
    if any(len(a) != size for a in arrs):
        raise ValueError("All arrays must have the same length.")
    est = float(fn(*arrs))
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n):
        idx = rng.integers(0, size, size=size)
        try:
            v = float(fn(*(a[idx] for a in arrs)))
        except ValueError:
            continue
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return est, float("nan"), float("nan")
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(vals, [alpha, 1.0 - alpha])
    return est, float(lo), float(hi)


def paired_bootstrap_diff(
    fn_a: Callable[..., float], fn_b: Callable[..., float], *arrays: np.ndarray,
    n: int = 1000, seed: int = 0, ci: float = 0.95,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for fn_a(*arrays) - fn_b(*arrays)."""
    return bootstrap_ci(lambda *xs: float(fn_a(*xs)) - float(fn_b(*xs)), *arrays, n=n, seed=seed, ci=ci)


def review_band(scores: np.ndarray, tau: float, y: np.ndarray, q: float) -> tuple[float, float]:
    """Abstain on closest-to-tau q fraction; return (coverage, error_rate)."""
    s = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    if s.shape != labels.shape or len(s) == 0:
        raise ValueError("scores and y must be non-empty with identical shapes.")
    if not 0.0 <= q < 1.0:
        raise ValueError("q must be in [0.0, 1.0).")
    n = len(s)
    k_abstain = min(max(int(round(q * n)), 0), n - 1)
    margin = np.abs(s - tau) if not math.isinf(tau) else np.zeros(n, dtype=np.float64)
    kept = np.argsort(margin, kind="mergesort")[k_abstain:]
    pred = (s[kept] >= tau).astype(np.int64)
    return float(len(kept) / n), float(np.mean(pred != labels[kept]))


def _fmt_ci(res: tuple[float, float, float]) -> str:
    return f"{res[0]:.3f} [{res[1]:.3f}, {res[2]:.3f}]"


def _discover_files(
    cache_dir: Path,
    keys: list[str] | None,
    adaptive: bool,
) -> dict[tuple[str, int, int], Path]:
    found: dict[tuple[str, int, int], Path] = {}
    for p in sorted(cache_dir.glob("scores_*.npz")):
        m = _FILE_RE.match(p.name)
        if not m:
            continue
        key, k_str, s_str, adap = m.groups()
        if bool(adap) != adaptive:
            continue
        if keys and key not in keys:
            continue
        found[(key, int(k_str), int(s_str))] = p
    return found


def _print_h1(loaded: dict[str, dict[str, Any]]) -> None:
    print("\n=== H1: Conformal vs Percentile Calibration (FRR) ===")
    print(f"{'Key':<14} {'n_cal':>5} {'alpha':>5} {'Conf FRR [95% CI]':>24} {'Pct FRR [95% CI]':>24}")
    for key, d in loaded.items():
        y = np.asarray(d["labels"], dtype=np.int64)
        norm_s = np.asarray(d["fused_score"], dtype=np.float64)[y == 0]
        cal = np.asarray(d["calib_fused"], dtype=np.float64)
        alpha = _default_alpha(len(cal))
        tau_c, tau_p = conformal_tau(cal, alpha), percentile_tau(cal, alpha)
        ci_c = bootstrap_ci(lambda s: realised_frr(s, tau_c), norm_s)
        ci_p = bootstrap_ci(lambda s: realised_frr(s, tau_p), norm_s)
        print(f"{key:<14} {len(cal):>5} {alpha:>5.2f} {_fmt_ci(ci_c):>24} {_fmt_ci(ci_p):>24}")


def _print_h2(loaded: dict[str, dict[str, Any]]) -> None:
    print("\n=== H2: Review Band Abstention vs Random ===")
    print(f"{'Key':<14} {'q':>4} {'Cov':>6} {'Err_rev':>8} {'Err_full':>8} {'Diff (Full-Rev) [95% CI]':>26}")
    for key, d in loaded.items():
        y = np.asarray(d["labels"], dtype=np.int64)
        s = np.asarray(d["fused_score"], dtype=np.float64)
        tau = conformal_tau(d["calib_fused"])
        for q in (0.10, 0.20):
            cov, err_rev = review_band(s, tau, y, q)
            diff_ci = paired_bootstrap_diff(
                lambda yy, ss: float(np.mean((ss >= tau) != yy)),
                lambda yy, ss: review_band(ss, tau, yy, q)[1],
                y,
                s,
            )
            err_full = float(np.mean((s >= tau) != y))
            print(f"{key:<14} {q:>4.2f} {cov:>6.3f} {err_rev:>8.3f} {err_full:>8.3f} {_fmt_ci(diff_ci):>26}")


def _print_h3(loaded: dict[str, dict[str, Any]]) -> None:
    print("\n=== H3: Disagreement Signal AUROC ===")
    print(f"{'Key':<14} {'AUROC [95% CI]':>24}")
    for key, d in loaded.items():
        y = np.asarray(d["labels"], dtype=np.int64)
        dis = np.asarray(d["disagree"], dtype=np.float64) if "disagree" in d else np.abs(
            np.asarray(d["dino_score"], dtype=np.float64) - np.asarray(d["clip_score"], dtype=np.float64)
        )
        print(f"{key:<14} {_fmt_ci(bootstrap_ci(_auroc, y, dis)):>24}")


def _print_h5(loaded: dict[str, dict[str, Any]]) -> None:
    print("\n=== H5: Transfer Breakdown (LOCO structural/logical & AutoVI per-type) ===")
    for key in ("loco_sc", "autovi_ew"):
        if key not in loaded:
            continue
        d = loaded[key]
        y = np.asarray(d["labels"], dtype=np.int64)
        s = np.asarray(d["fused_score"], dtype=np.float64)
        types = np.asarray(d["types"]).astype(str)
        norm_mask = y == 0
        examples: list[tuple[str, int]] = []
        for t in sorted(set(types[y == 1])):
            t_mask = (types == t) & (y == 1)
            cnt = int(t_mask.sum())
            if key == "autovi_ew" and cnt < 20:
                examples.append((t, cnt))
                continue
            sub = norm_mask | t_mask
            ci = bootstrap_ci(_auroc, y[sub], s[sub])
            print(f"  {key} | {t:<14} (n_def={cnt:>3}): AUROC {_fmt_ci(ci)}")
        if examples:
            ex_str = ", ".join(f"{t} (n={c})" for t, c in examples)
            print(f"  {key} | <20 examples (not results): {ex_str}")


def _print_h6(files: dict[tuple[str, int, int], Path]) -> None:
    print("\n=== H6: Few-Shot k Curve (AUROC) ===")
    by_key_k: dict[tuple[str, int], list[float]] = {}
    for (key, k, _seed), path in sorted(files.items()):
        d = load_scores(path)
        try:
            auc = _auroc(d["labels"], d["fused_score"])
        except ValueError:
            continue
        by_key_k.setdefault((key, k), []).append(auc)
    for (key, k), aucs in sorted(by_key_k.items()):
        print(f"  {key:<14} k={k:>2} (seeds={len(aucs)}): mean={np.mean(aucs):.3f} std={np.std(aucs):.3f}")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for proxy score analysis."""
    parser = argparse.ArgumentParser(description="Analyze proxy evaluation scores.")
    parser.add_argument("--dir", type=Path, default=Path(r"D:\defect_cache\proxy"))
    parser.add_argument("--keys", nargs="+", default=None)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args(argv)

    files = _discover_files(args.dir, args.keys, args.adaptive)
    headline = {
        key: load_scores(path)
        for (key, k, seed), path in sorted(files.items())
        if k == args.k and seed == args.seed
    }
    if headline:
        _print_h1(headline)
        _print_h2(headline)
        _print_h3(headline)
        _print_h5(headline)
    else:
        print(f"No headline files found for k={args.k}, seed={args.seed} in {args.dir}")
    if files:
        _print_h6(files)


if __name__ == "__main__":
    main()
