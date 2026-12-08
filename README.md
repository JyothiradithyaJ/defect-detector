# Defect Detector v3 — Final Summary & Reproduction Guide

## What the System Does
Defect Detector v3 is a training-free industrial visual anomaly detection and inspection station pipeline. It extracts frozen DINOv2 (`dinov2_vitl14_reg`) patch representations across single or multiple transformer layers (`{24}` or `{20, 24}`), scores query images against a few-shot normal reference bank via `GlobalKNNScorer` / `MultiLayerKNNScorer`, optionally fuses with a frozen OpenCLIP (`ViT-L-14-336`) branch (`BranchFuser`), and routes inspection outcomes (`PASS`, `REVIEW`, `REJECT`) using split-conformal thresholding (`tau`) with human-in-the-loop recalibration (`v3/station/run.py`).

## What Is Measured
- **Image-level anomaly discrimination**: AUROC and AUPRC across few-shot reference budgets, single-layer vs. multi-layer DINOv2 representations, and pose-aware reference rotation (`free_pose` vs. `fixed_pose` in `v3/config/pose_classes.yaml`).
- **Branch fusion & integrity gates**: Standalone CLIP vs. DINOv2 vs. fused scoring, plus cache-free CLIP and MVTec DINO/CLIP regression gates (`v3/docs/PROTOCOL_STRONG_V1.md`).
- **Conformal operating points & station throughput**: Nominal vs. realised false-reject rate (FRR), `REVIEW` band routing, and per-image station latency (`seconds_per_image` in `log.jsonl`).

## Public Proxy Datasets & Data Disclosure
**No proprietary or real production wire-harness data was used in this project.** All evaluations and station demonstrations use public proxy datasets under their respective licenses:
- **VisA PCB** (`pcb1`–`pcb4`): CC BY 4.0
- **MVTec AD**: CC BY-NC-SA 4.0
- **MVTec LOCO AD** (`splicing_connectors`): CC BY-NC-SA 4.0
- **AutoVI** (`engine_wiring`): CC BY-NC-SA 4.0

## Claims vs. Evidence
All quantitative metrics are reported in [`RESULTS_FINAL.md`](RESULTS_FINAL.md); no result numbers are duplicated here.

| Claim | Evidence Reference |
| :--- | :--- |
| Multi-layer DINOv2 (`{20, 24}`) improves over single-layer (`{24}`) on fixed-pose VisA PCBs | `RESULTS_FINAL.md` — Multi-Layer DINO Ablation & VisA PCB Summary |
| Pose-aware reference rotation lifts isotropic `free_pose` objects without breaking `fixed_pose` parts | `RESULTS_FINAL.md` — Pose-Aware Rotation Evaluation (`screw`, `hazelnut`, `metal_nut`) |
| MVTec dev categories show no regression under `{20, 24}` | `RESULTS_FINAL.md` — MVTec Dev Regression Check |
| Round-2 OpenCLIP weights and MVTec DINO/CLIP gates pass cache-free verification | `RESULTS_FINAL.md` — CLIP Gate & Cache-Free Verification |
| DINO-only vs. DINO+CLIP fusion trade-offs across proxy domains | `RESULTS_FINAL.md` — Branch Fusion Comparison |
| Station demo (`--once` on `visa_pcb1`) logs conformal verdicts, hashes, layers, and latency | `RESULTS_FINAL.md` — Station Demo & Conformal Calibration |

## Known Limitations
1. **Logical / semantic defects**: Patch-level k-NN scoring targets local appearance anomalies and does not enforce global structural or logical rules (e.g., component count or wiring topology invariants).
2. **AutoVI fastening & overall performance**: Complex multi-part engine-wiring scenes with fastening variations remain challenging for training-free few-shot matching.
3. **CLIP branch weak alone**: Zero-shot OpenCLIP alone underperforms DINOv2 patch k-NN on fine-grained PCB and surface defects.
4. **DINO–CLIP disagreement**: The DINOv2 and OpenCLIP branches can disagree on borderline or domain-shifted samples, limiting fixed-weight fusion gains.
5. **Adaptive weighting headroom**: Static fusion weights (`w_d`, `w_c`) leave headroom compared to category- or regime-adaptive weighting.
6. **Conformal exchangeability shift**: On VisA, calibrating `tau` on `train` normals while evaluating on `test` normals violates exchangeability and shifts realised FRR relative to the nominal target; production deployments must calibrate on recent target-line normals and recalibrate via `review-apply` + `recalibrate` (`PROTOCOL_STRONG_V1.md` Amendment S0-A5).

## How to Reproduce
Run the end-to-end gated reproduction script from the repository root in PowerShell:

```powershell
.\scripts\reproduce_final.ps1
```

This script runs all unit tests, quarantines the invalidated round-1 CLIP artifact, verifies the round-2 CLIP and MVTec gates, runs full GPU score dumps (`{24}` and `{20, 24}`, MVTec dev, and rotation checks), regenerates `v3/docs/results/RESULTS_FINAL.md` via `python -m v3.eval.final_report`, and executes the `visa_pcb1` station `--once` demo.

## Interactive Line Simulator & Recommendations (`web/` + `server/`)
A static Vite/TypeScript conveyor-line simulator (`web/`) paired with a localhost-only FastAPI service (`server/app.py`) for live image uploads and Gemini/rules-based operator recommendations. Architecture and stage-by-stage walkthrough notes are in [`docs/WORKFLOW_ARCHITECTURE.md`](docs/WORKFLOW_ARCHITECTURE.md).

### Quick Start
1. **Export VisA simulator boards** (`CC BY 4.0`, optional if `web/public/sim/` is already present):
   ```text
   python -m v3.export.trace --sim --boards visa_pcb1 visa_pcb4 --device cuda
   ```
2. **Precompute offline recommendations** (copy `.env.example` to `.env` with `GEMINI_API_KEY` and `GEMINI_MODEL`, or pass `--dry-run` for rules-based fallback):
   ```text
   python scripts/precompute_recommendations.py --limit 25 --dry-run
   ```
3. **Start the local inference & recommendation server** (optional, required for custom image uploads):
   ```text
   python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
   ```
4. **Build or run the frontend:**
   ```text
   cd web
   npm install
   npm run build
   npm run dev
   ```
   Open `http://localhost:5173/`. You can run the built-in VisA sample queue (`Sample PCB-A` / `Sample PCB-B`) or select **`My Own Board (1–4 Normals)`** to upload 1–4 normal reference photos and inspect new boards.
