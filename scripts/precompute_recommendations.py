"""Precompute offline recommendations for all gallery cases and 25 stratified sim REVIEW/REWORK items."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.app import (  # noqa: E402
    FIXED_DISCLAIMER,
    call_gemini_structured,
    load_checklist,
    rules_fallback_recommendation,
)

TRACES_DIR = PROJECT_ROOT / "web" / "public" / "traces"
SIM_DIR = PROJECT_ROOT / "web" / "public" / "sim"
OUT_PATH = PROJECT_ROOT / "web" / "public" / "recommendations.json"


def select_stratified_sim_items(limit: int = 25) -> list[tuple[dict[str, Any], Path]]:
    """Deterministically select stratified REVIEW/REWORK/missed/false-alarm VisA sim items."""
    buckets: dict[str, list[tuple[dict[str, Any], Path]]] = {
        "caught_rework": [],
        "false_alarm": [],
        "review": [],
        "missed_defect": [],
    }
    for key in ("visa_pcb4", "visa_pcb1"):
        idx_file = SIM_DIR / key / "index.json"
        if not idx_file.is_file():
            continue
        idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        tau = idx_data["taus"]["0.05"]
        for item in idx_data.get("items", []):
            v = item["verdicts"]["0.05"]
            lbl = int(item["label"])
            m_data = json.loads((SIM_DIR / key / item["map_json"]).read_text(encoding="utf-8"))
            meta = {
                "trace_id": item["id"],
                "dataset": key,
                "verdict": v,
                "tau": tau,
                "scores": item["scores"],
                "topk_cells": m_data.get("topk_cells", []),
            }
            img_path = SIM_DIR / key / item["image"]
            if v == "REVIEW":
                buckets["review"].append((meta, img_path))
            elif v in {"REWORK", "REJECT"} and lbl == 1:
                buckets["caught_rework"].append((meta, img_path))
            elif v in {"REWORK", "REJECT"} and lbl == 0:
                buckets["false_alarm"].append((meta, img_path))
            elif v == "PASS" and lbl == 1:
                buckets["missed_defect"].append((meta, img_path))

    selected: list[tuple[dict[str, Any], Path]] = []
    pos = 0
    order = ("caught_rework", "review", "false_alarm", "missed_defect")
    while len(selected) < limit and any(pos < len(buckets[k]) for k in order):
        for k in order:
            if pos < len(buckets[k]) and len(selected) < limit:
                selected.append(buckets[k][pos])
        pos += 1
    return selected


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Precompute offline recommendations for web/public/recommendations.json.")
    p.add_argument("--limit", type=int, default=25, help="Number of stratified sim items (plus all VisA gallery items).")
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--dry-run", action="store_true", help="Use mock/rules fallback without calling Gemini.")
    args = p.parse_args(argv)

    existing: dict[str, Any] = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    items: list[tuple[dict[str, Any], Path | None]] = []

    # Gallery items (VisA only on free tier)
    idx_file = TRACES_DIR / "index.json"
    if idx_file.is_file():
        for entry in json.loads(idx_file.read_text(encoding="utf-8")).get("traces", []):
            if not str(entry["dataset"]).startswith("visa_"):
                continue
            t = json.loads((TRACES_DIR / entry["id"] / "trace.json").read_text(encoding="utf-8"))
            items.append(({
                "trace_id": entry["id"],
                "dataset": t["dataset"],
                "verdict": t["decision"]["verdict"],
                "tau": t["decision"]["tau"],
                "scores": t["scores"],
                "topk_cells": t.get("topk_cells", []),
            }, TRACES_DIR / entry["id"] / t["image"]))

    items.extend(select_stratified_sim_items(limit=args.limit))
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model_name = os.environ.get("GEMINI_MODEL", "").strip()
    allowed = load_checklist()

    out_map = dict(existing)
    for meta, img_path in items:
        tid = meta["trace_id"]
        if tid in out_map and not args.dry_run:
            continue
        if args.dry_run or not api_key or not model_name:
            rec = rules_fallback_recommendation(meta)
            if args.dry_run:
                rec["source"] = "dry_run_mock"
                rec["disclaimer"] = FIXED_DISCLAIMER
        else:
            try:
                rec = call_gemini_structured(meta, img_path, allowed, api_key=api_key, model_name=model_name)
            except Exception:  # noqa: BLE001
                rec = rules_fallback_recommendation(meta)
        out_map[tid] = rec
        print(f"[RECOMMEND] {tid} ({meta['verdict']}): {rec['source']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_map, indent=2), encoding="utf-8")
    print(f"Wrote {len(out_map)} recommendations to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
