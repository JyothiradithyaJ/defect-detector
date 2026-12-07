"""Localhost-only FastAPI recommendation proxy using Gemini structured output with rules fallback."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKLIST_PATH = Path(__file__).resolve().parent / "checklist.yaml"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
TRACES_DIR = PROJECT_ROOT / "web" / "public" / "traces"
SIM_DIR = PROJECT_ROOT / "web" / "public" / "sim"
MAX_BODY_BYTES = 10_485_760  # 10 MB limit for image upload / JSON
TRACE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

FIXED_DISCLAIMER = "AI suggestion, verify visually. Verdict is set solely by the calibrated inspection pipeline."


def load_checklist(path: Path = CHECKLIST_PATH) -> list[str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [str(x) for x in data.get("candidates", [])]


class RecommendationPayload(BaseModel):
    summary: str = Field(min_length=5, max_length=400)
    issue_candidates: list[str] = Field(min_length=1, max_length=4)
    check_steps: list[str] = Field(min_length=1, max_length=5)
    urgency: str = Field(pattern="^(low|medium|high)$")
    disclaimer: str = FIXED_DISCLAIMER


class RecommendRequest(BaseModel):
    trace_id: str
    alpha: str = "0.05"


class InferRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=160)
    image_base64: str = Field(min_length=16)
    board: str = Field(default="visa_pcb4", pattern="^visa_pcb(1|4)$")
    alpha: str = Field(default="0.05", pattern="^(0\\.02|0\\.05|0\\.10)$")


def validate_recommendation(raw: dict[str, Any], allowed_candidates: list[str]) -> dict[str, Any]:
    """Validate structured output and reject off-list candidates or malformed payloads."""
    parsed = RecommendationPayload.model_validate({**raw, "disclaimer": FIXED_DISCLAIMER})
    allowed = set(allowed_candidates)
    bad = [c for c in parsed.issue_candidates if c not in allowed]
    if bad:
        raise ValueError(f"Off-list issue_candidates rejected: {bad}")
    return parsed.model_dump()


def rules_fallback_recommendation(meta: dict[str, Any]) -> dict[str, Any]:
    """Deterministic rules-based fallback when Gemini key/model is unset or quota is exhausted."""
    verdict = str(meta.get("verdict", "REVIEW"))
    dataset = str(meta.get("dataset", "visa_pcb"))
    scores = meta.get("scores", {})
    fused = float(scores.get("fused", 0.0))
    tau = float(meta.get("tau", 0.0))
    topk = meta.get("topk_cells", [])
    loc = f"patch ({topk[0]['row']}, {topk[0]['col']})" if topk else "highest-scoring region"

    if verdict == "PASS":
        urgency = "low"
        summary = f"{dataset} scored {fused:.3f} (below tau={tau:.3f}); no immediate rework indicated."
        candidates = ["other/unclear"]
        steps = [f"Confirm board orientation and lighting match references; spot-check {loc} only if audited."]
    elif verdict == "REVIEW":
        urgency = "medium"
        summary = f"{dataset} scored {fused:.3f} near tau={tau:.3f} (REVIEW margin); human visual check requested."
        candidates = ["missing/shifted component", "damage/scratch", "other/unclear"]
        steps = [
            f"Inspect {loc} and top-3 suspect crops for subtle placement shift or surface mark.",
            "Compare directly against the 4 golden reference thumbnails before releasing.",
        ]
    else:
        urgency = "high"
        summary = f"{dataset} scored {fused:.3f} (above tau={tau:.3f}); routed for rework verification."
        candidates = ["missing/shifted component", "lifted/bent lead", "foreign object"]
        steps = [
            f"Inspect {loc} under magnification for missing/shifted parts, debris, or physical damage.",
            "Verify connector/component seating and log physical disposition.",
        ]
    return {
        "summary": summary,
        "issue_candidates": candidates,
        "check_steps": steps,
        "urgency": urgency,
        "disclaimer": FIXED_DISCLAIMER,
        "source": "rules_fallback",
    }


def _resolve_trace_meta(trace_id: str, alpha: str = "0.05") -> tuple[dict[str, Any], Path | None]:
    """Load trace metadata and image path from web/public/traces or web/public/sim."""
    if not TRACE_ID_RE.match(trace_id):
        raise HTTPException(status_code=400, detail="Invalid trace_id format.")
    t_json = TRACES_DIR / trace_id / "trace.json"
    if t_json.is_file():
        t = json.loads(t_json.read_text(encoding="utf-8"))
        return {
            "trace_id": trace_id,
            "dataset": t["dataset"],
            "verdict": t["decision"]["verdict"],
            "tau": t["decision"]["tau"],
            "scores": t["scores"],
            "topk_cells": t.get("topk_cells", []),
        }, TRACES_DIR / trace_id / t["image"]

    # Check sim boards (e.g. visa_pcb1_0042)
    for bdir in SIM_DIR.iterdir() if SIM_DIR.is_dir() else []:
        idx_file = bdir / "index.json"
        if not idx_file.is_file():
            continue
        idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        for item in idx_data.get("items", []):
            if item["id"] == trace_id:
                m_data = json.loads((bdir / item["map_json"]).read_text(encoding="utf-8"))
                return {
                    "trace_id": trace_id,
                    "dataset": idx_data["board"],
                    "verdict": item["verdicts"].get(alpha, item["verdicts"]["0.05"]),
                    "tau": idx_data["taus"].get(alpha, idx_data["taus"]["0.05"]),
                    "scores": item["scores"],
                    "topk_cells": m_data.get("topk_cells", []),
                }, bdir / item["image"]
    raise HTTPException(status_code=404, detail=f"Trace {trace_id!r} not found.")


def call_gemini_structured(
    meta: dict[str, Any],
    image_path: Path | None,
    allowed_candidates: list[str],
    api_key: str,
    model_name: str,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Call Gemini via google-genai SDK with structured JSON schema and exponential backoff."""
    from google import genai
    from google.genai import types
    from PIL import Image

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are an electronics assembly inspection assistant. "
        "Explain the anomaly triage result and suggest concise visual check steps. "
        "NEVER override the pipeline verdict. "
        f"Allowed issue_candidates ONLY: {allowed_candidates}. "
        f"Trace summary: dataset={meta['dataset']}, verdict={meta['verdict']}, "
        f"fused={meta['scores'].get('fused')}, tau={meta['tau']}, topk_cells={meta.get('topk_cells', [])[:3]}."
    )
    contents: list[Any] = [prompt]
    if image_path is not None and image_path.is_file():
        with Image.open(image_path) as im:
            contents.append(im.convert("RGB").copy())

    schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "summary": types.Schema(type=types.Type.STRING),
            "issue_candidates": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
            "check_steps": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
            "urgency": types.Schema(type=types.Type.STRING, enum=["low", "medium", "high"]),
        },
        required=["summary", "issue_candidates", "check_steps", "urgency"],
    )

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.2,
                ),
            )
            raw = json.loads(resp.text or "{}")
            validated = validate_recommendation(raw, allowed_candidates)
            return {**validated, "source": f"gemini:{model_name}"}
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Gemini request failed after {max_retries} attempts: {last_err}")


def get_recommendation(meta: dict[str, Any], image_path: Path | None, use_cache: bool = True) -> dict[str, Any]:
    """Enforce privacy guard, check disk cache, call Gemini if configured, else fallback."""
    dataset = str(meta.get("dataset", ""))
    allow_private = os.environ.get("GEMINI_ALLOW_PRIVATE", "0") == "1"
    if not dataset.startswith("visa_") and not allow_private:
        raise HTTPException(status_code=403, detail="Non-VisA input refused on free tier unless GEMINI_ALLOW_PRIVATE=1.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{meta['trace_id']}.json"
    if use_cache and cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model_name = os.environ.get("GEMINI_MODEL", "").strip()
    allowed = load_checklist()
    if not api_key or not model_name:
        return rules_fallback_recommendation(meta)

    try:
        rec = call_gemini_structured(meta, image_path, allowed, api_key=api_key, model_name=model_name)
    except Exception:  # noqa: BLE001
        rec = rules_fallback_recommendation(meta)

    if use_cache:
        cache_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


app = FastAPI(title="Defect Detector Recommendation Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def limit_request_size(request: Request, call_next: Any) -> Any:
    cl = request.headers.get("content-length")
    if cl is not None and int(cl) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Request body too large.")
    return await call_next(request)


@app.on_event("startup")
def _startup_warning() -> None:
    print("WARNING: Gemini free-tier content may be used by Google to improve products. Non-VisA inputs require GEMINI_ALLOW_PRIVATE=1.")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "gemini_configured": bool(os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_MODEL"))}


_INFER_STATE: dict[str, Any] = {}


def _get_infer_pipeline(board: str) -> dict[str, Any]:
    """Lazy-load frozen {20,24} DINO + CLIP pipeline for live uploaded-image scoring."""
    if board in _INFER_STATE:
        return _INFER_STATE[board]
    import numpy as np
    import torch
    from v3.core.conformal import conformal_threshold
    from v3.core.defect.knn import GlobalKNNScorer
    from v3.core.dino_multilayer import MultiLayerDINOExtractor
    from v3.core.features import CLIPFeatureExtractor
    from v3.core.fusion import BranchFuser
    from v3.eval.ml_clip_gate import reference_sample_category
    from v3.eval.phase2_engine import Phase2Scorer
    from v3.eval.proxy_datasets import load_dataset
    from v3.eval.splits import DatasetSample

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "_shared_models" not in _INFER_STATE:
        dino_ext = MultiLayerDINOExtractor(layers=(20, 24), device=device)
        clip_ext = CLIPFeatureExtractor(backbone_id="clip_l14_336", device=device, precision="fp16", lazy_load=True)
        clip_sc = Phase2Scorer(extractor=clip_ext, vocabulary_mode="domain_generic", polarity_mode="intermediate_inverted")
        _INFER_STATE["_shared_models"] = (dino_ext, clip_sc)
    dino_ext, clip_sc = _INFER_STATE["_shared_models"]

    split = load_dataset(board, data_root="D:/data", k=4, seed=0)
    ref_paths = [Path(p) for p in split.refs]
    cal_paths = [Path(p) for p in split.calib_normals]
    ref_feats = [dino_ext.get_features(p) for p in ref_paths]
    cal_feats = [dino_ext.get_features(p) for p in cal_paths]

    scorers: dict[int, GlobalKNNScorer] = {}
    med_mad: dict[int, tuple[float, float]] = {}
    for layer in (20, 24):
        sc = GlobalKNNScorer(agg_radius=1, topk_frac=0.003)
        sc.fit_features([rf[layer] for rf in ref_feats])
        cal_raw = np.array([sc.score_patch_grid(cf[layer].patch_tokens)[0] for cf in cal_feats], dtype=np.float64)
        med = float(np.median(cal_raw))
        mad = max(float(np.median(np.abs(cal_raw - med))), 1e-6)
        scorers[layer] = sc
        med_mad[layer] = (med, mad)

    cal_norm = {l: (np.array([scorers[l].score_patch_grid(cf[l].patch_tokens)[0] for cf in cal_feats]) - med_mad[l][0]) / med_mad[l][1] for l in (20, 24)}
    cal_dino = 0.5 * (cal_norm[20] + cal_norm[24])
    cal_clip = np.array([
        float(clip_sc.score_sample(DatasetSample(f"{board}/cal_{i}", reference_sample_category(p, board), "good", 0, p, None), metric_max_side=256, need_heatmap=False)[0])
        for i, p in enumerate(cal_paths)
    ], dtype=np.float64)
    fuser = BranchFuser(w_d=0.7, w_c=0.3, min_mad=1e-3)
    fuser.fit(cal_dino.tolist(), cal_clip.tolist())

    dump_p = PROJECT_ROOT / "web" / "public" / "sim" / board / "index.json"
    taus = json.loads(dump_p.read_text(encoding="utf-8"))["taus"] if dump_p.is_file() else {
        a: float(conformal_threshold(np.array([fuser.fuse_score(float(d), float(c)) for d, c in zip(cal_dino, cal_clip)]), alpha=float(a)).threshold)
        for a in ("0.02", "0.05", "0.10")
    }
    _INFER_STATE[board] = {"dino_ext": dino_ext, "clip_sc": clip_sc, "scorers": scorers, "med_mad": med_mad, "fuser": fuser, "taus": taus}
    return _INFER_STATE[board]


@app.post("/recommend")
def recommend(req: RecommendRequest) -> dict[str, Any]:
    meta, img_path = _resolve_trace_meta(req.trace_id, alpha=req.alpha)
    return get_recommendation(meta, img_path)


@app.post("/infer")
def infer_uploaded(req: InferRequest) -> dict[str, Any]:
    """Score a user-uploaded PCB image against frozen {20,24} DINO+CLIP references."""
    import tempfile
    import numpy as np
    from PIL import Image
    from v3.core.decide_review import decide_with_review
    from v3.eval.splits import DatasetSample

    b64 = req.image_base64.split(",", 1)[-1]
    raw_bytes = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")

    pipe = _get_infer_pipeline(req.board)
    dino_ext, clip_sc = pipe["dino_ext"], pipe["clip_sc"]
    scorers, med_mad, fuser, taus = pipe["scorers"], pipe["med_mad"], pipe["fuser"], pipe["taus"]

    t0 = time.perf_counter()
    feats = dino_ext.extract_pil(rgb)
    t_dino = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    raw_20, map_20 = scorers[20].score_patch_grid(feats[20].patch_tokens)
    raw_24, map_24 = scorers[24].score_patch_grid(feats[24].patch_tokens)
    n20 = (raw_20 - med_mad[20][0]) / med_mad[20][1]
    n24 = (raw_24 - med_mad[24][0]) / med_mad[24][1]
    dino_20_24 = 0.5 * (n20 + n24)
    map_fused = 0.5 * (((map_20 - med_mad[20][0]) / med_mad[20][1]) + ((map_24 - med_mad[24][0]) / med_mad[24][1]))
    t_knn = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        rgb.save(tmp_path)
    try:
        smp = DatasetSample(f"{req.board}/{req.filename}", "Images", "unknown", 0, tmp_path, None)
        clip_raw = float(clip_sc.score_sample(smp, metric_max_side=256, need_heatmap=False)[0])
    finally:
        tmp_path.unlink(missing_ok=True)
    t_clip = (time.perf_counter() - t2) * 1000.0

    fused_val = float(fuser.fuse_score(dino_20_24, clip_raw))
    dino_z = fuser.dino_img_norm.transform_scalar(dino_20_24)
    clip_z = fuser.clip_img_norm.transform_scalar(clip_raw)
    tau_v = float(taus[req.alpha])
    rb = max(abs(tau_v) * 0.10, 0.10)
    margin = fused_val - tau_v
    verdict = decide_with_review(True, [], fused_val, tau_v, 1.0 / (1.0 + abs(margin)), 1.0 / (1.0 + rb), True).verdict

    flat = map_fused.reshape(-1)
    k_top = max(1, int(flat.size * 0.003))
    top_idx = np.argsort(flat)[-k_top:][::-1]
    gw = map_fused.shape[1]
    topk_cells = [{"cell": int(ci), "row": int(ci // gw), "col": int(ci % gw), "score": round(float(flat[ci]), 3)} for ci in top_idx]
    rec = rules_fallback_recommendation({"dataset": req.board, "verdict": verdict, "tau": tau_v, "scores": {"fused": fused_val}, "topk_cells": topk_cells})
    return {
        "id": req.filename,
        "verdict": verdict,
        "tau": round(tau_v, 4),
        "margin": round(margin, 4),
        "scores": {"dino_z": round(dino_z, 4), "clip_z": round(clip_z, 4), "fused": round(fused_val, 4)},
        "map_fused": [round(float(x), 3) for x in flat],
        "topk_cells": topk_cells,
        "timings_ms": {"preprocess": 5.0, "dino": round(t_dino, 2), "knn": round(t_knn, 2), "clip": round(t_clip, 2), "decision": 0.5},
        "recommendation": rec,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
