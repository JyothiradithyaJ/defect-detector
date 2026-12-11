# Defect Detector — Complete Textbook Guide for Teammates

> **Who this is for:** Any teammate seeing this project for the first time. No prior background in Vision Transformers, conformal prediction, or anomaly detection is assumed. Every dataset, preprocessing step, and technical term is explained from scratch, with an A–Z glossary at the end.

---

## Chapter 1: What Problem Are We Solving?

Imagine an electronics factory making Printed Circuit Boards (PCBs). Every hour, thousands of boards move along a conveyor belt. Some have defects: a missing chip, a bent pin, a solder bridge, or a scratched copper trace.

Why can't we just train a normal image classifier (`Normal` vs. `Defective`)?
1. **Defects are rare and unpredictable:** You might have 1,000 good boards, but you haven't seen every possible scratch, burn, or missing part yet.
2. **New products appear constantly:** Every time a factory changes a PCB layout, collecting and labeling hundreds of defective examples would delay production by weeks.

### Our Solution: "Few-Shot, Zero-Training" Inspection
Instead of training a model on defective examples, we only show the system **a few normal ("golden") photos** (`k = 4` in our benchmark evaluation, or `1–4` uploaded references in custom mode).
- **0 training steps:** No backpropagation, no weight updates, no GPU training run.
- **Anomaly detection:** When a new board arrives, the system compares it patch-by-patch against those golden boards and checks whether anything looks structurally or semantically abnormal.
- **Human-in-the-loop safety (`REVIEW` band):** Instead of blindly guessing `PASS` or `REWORK` on borderline boards, it routes uncertain cases to a human inspector with an exact statistical error rate.

### Gaps in Existing Systems & How We Solve Them

| Existing System / Approach | Gap / Limitation | How Our System Solves It |
|---|---|---|
| **Standard Supervised Classifiers** | Need hundreds of labeled defect photos and retraining for every new PCB layout. | **Training-free few-shot detection:** Works from `1–4` normal ("golden") photos with zero gradient training. |
| **PatchCore** | Weak when given very few normal samples (VisA few-shot mean AUROC `85.3`); vision-only. | **DINOv2 (`vitl14_reg`) + CLIP fusion:** Stronger self-supervised patch features plus a `0.3` semantic text branch (`0.930` mean AUROC on VisA PCB1–4). |
| **WinCLIP / AnomalyCLIP** | Hand-written prompts give coarse localization (`87.3`) or require prompt training (`82.1`). | **Training-free multi-layer patch kNN:** Uses CLIP only as a lightweight helper (`0.3` weight) while DINOv2 patch matching localizes small PCB defects accurately. |
| **AnomalyDINO (single-layer)** | Uses only the final layer (`{24}`), losing fine copper-trace/pad detail; gives no rule on when to trust a score. | **Multi-layer `{20, 24}` fusion + conformal `REVIEW`:** Layer `20` preserves fine detail (`0.852 -> 0.930` AUROC) and split-conformal $\tau$ quantifies uncertainty. |
| **Fixed Thresholds & Heatmaps Alone** | Arbitrary cutoffs lead to unpredictable false rejects; operator-assist studies show heatmaps help humans but give no abstention rule. | **Split-conformal `PASS / REVIEW / REWORK` + checklist:** Sets $\tau$ from normal boards (`alpha=0.05`), routes borderline scores to `REVIEW` (cutting errors by `2.7` pts), and attaches Gemini / rules operator advice. |

---

## Chapter 2: Datasets & Image Preprocessing (Step-by-Step)

### Which Datasets Did We Use and How?
All evaluation uses **12 public industrial datasets** (`2,342` test images total) with **zero private images** and **zero gradient training** on defective boards:

| Dataset | What It Contains | How It Was Split | Where Used |
|---|---|---|---|
| **VisA (`pcb1..pcb4`)** *(CC BY 4.0)* | 4 electronics PCB products (`200–201` test images each: ~100 normal, 100 defective) | 4 random normal refs + ~450 disjoint normal calibration boards from `train`; evaluated on `test` | Primary target domain & live line simulator (`pcb1`, `pcb4`) |
| **MVTec AD (`carpet`, `hazelnut`, `metal_nut`, `transistor`, `wood`, `screw`)** | 6 classic texture & object categories (`79–160` test images each) | 4 normal refs + 14 calibration normals from `train/good`; evaluated on `test` | External regression & rotation check (`screw` held-out) |
| **MVTec LOCO (`loco_sc`)** | Splicing connector (`312` test images: 119 normal, 108 logical, 85 structural) | 4 normal refs + 178 calibration normals from `train/good` | External stress test for logical/wiring-rule defects |
| **AutoVI (`autovi_ew`)** | Automotive wire harness (`547` test images: 225 normal, 322 defective) | 4 normal refs + 140 calibration normals; **60 exact SHA-256 duplicates** between `train` and `test` removed | External stress test for complex multi-part assemblies |

**Why three disjoint roles (`Reference`, `Calibration`, `Test`)?**
1. **Reference ("Golden") Images (`1–4` normal boards):** Only these form the memory bank of what a normal board looks like.
2. **Calibration Normals (disjoint normal boards):** Used to measure normal score variation (Median/MAD) and set the split-conformal decision threshold $\tau$. Never mixed with reference or test boards.
3. **Test Images (normal + defective):** Completely unseen during bank building and calibration; used strictly to measure final AUROC, FRR, and recall.

---

### Image Preprocessing Pipeline (Before AI Inference)

Before any neural network sees a board, every image passes through these exact deterministic steps:

1. **Decode & Color Standardization:**
   Open the image file (`.png` / `.jpg`) and convert it to standard **3-channel `RGB`** (`uint8`, `0–255` per channel) so grayscale or RGBA alpha channels don't break tensor shapes.
2. **DINOv2 Branch Preprocessing (`v3/core/dino_multilayer.py`):**
   - **Resize:** Force dimensions to **`560 × 560`** using **Bicubic interpolation** (`Image.Resampling.BICUBIC`).
   - **Rescale:** Divide pixel values by `255.0` (`float32` in `[0.0, 1.0]`).
   - **ImageNet Channel Normalization:** Subtract mean `[0.485, 0.456, 0.406]` and divide by std `[0.229, 0.224, 0.225]`.
   - **Precision Cast:** Convert to `fp16` on CUDA GPU (or keep `fp32` on CPU).
   - **Patchify:** The ViT slices `560 × 560` into a **`40 × 40` grid** of `14 × 14`-pixel patches ($1,600$ patches total).
3. **OpenCLIP Branch Preprocessing (`v3/core/features.py`):**
   - **Resize / Crop:** OpenCLIP's preprocessor maps the `RGB` image to **`336 × 336`** (`24 × 24` patch grid).
   - **Horizontal Flip Augmentation:** We also pass a **horizontally flipped (`FLIP_LEFT_RIGHT`)** copy of the image, un-flip its patch similarity map, and average both (`0.5 × (orig + unflipped)`) to reduce orientation sensitivity.
4. **Live Web Upload Preprocessing (`web/src/components/LineSimulator.ts`):**
   - When a user uploads a photo in the browser, the frontend resizes it to **`560 × 560` JPEG** (`quality = 0.85`) on an offscreen canvas before sending it to `POST /infer` (capped at `25 MB` request size).

---

## Chapter 3: End-to-End Pipeline & The Two "Eyes"

```mermaid
flowchart LR
    A["Input Board Image"] --> B["Resize 560x560 (40x40 Patch Grid)"]
    B --> C["Eye 1: DINOv2 ViT-L/14-reg (Layers 20 & 24)"]
    B --> D["Eye 2: CLIP ViT-L-14-336 (Domain Prompts)"]
    C --> E["Few-Shot Patch kNN + MAD Norm & Avg"]
    E --> F["Fusion: 0.7 * DINO_z + 0.3 * CLIP_z"]
    D --> F
    F --> G["Split-Conformal Threshold tau (alpha = 0.05)"]
    G --> H{"Verdict"}
    H -->|"below tau - band"| I["PASS"]
    H -->|"near tau (uncertain)"| J["REVIEW (Human Check)"]
    H -->|"above tau + band"| K["REWORK"]
    J --> L["Operator Card + Gemini / Rules Checklist"]
    K --> L
```

---

## Chapter 3: The Two "Eyes" (Details) — DINOv2 + OpenCLIP

Why use **two** different AI models instead of one? Because they see different things.

### Eye 1: DINOv2 (`dinov2_vitl14_reg`) — Structure & Geometry
- **What is DINOv2?** A **Vision Transformer (ViT)** trained by Meta using self-supervised learning on 142 million images. It was never taught defect names — it simply learned how physical objects, edges, textures, and parts look.
- **How it reads an image:**
  1. We resize the input board to **`560 × 560` pixels**.
  2. The ViT slices the image into a **`40 × 40` grid of small `14 × 14` pixel squares** called **patches** ($560 / 14 = 40$, so $1,600$ patches total).
  3. Each patch becomes a **1,024-number vector** (an **embedding** or **patch token**) describing what is inside that tiny square.
  4. **`_reg` (4 Registers):** Extra dummy tokens inside the transformer that absorb global background noise so the 1,600 patch vectors stay clean and localized.
- **Why Layers `{20, 24}` instead of just Layer `24`?**
  A Vision Transformer has 24 stacked blocks (layers).
  - **Layer 24 (the final layer)** understands *high-level semantics* ("this is a resistor, this is an IC chip"), which can blur over tiny defects.
  - **Layer 20 (an earlier layer)** preserves *fine spatial detail* ("thin copper trace, small solder pad, edge notch").
  - Combining `{20, 24}` jumped our VisA PCB1–4 average AUROC from **`0.852` $\to$ `0.930`** (`+0.079` gain!).

### Eye 2: OpenCLIP (`ViT-L-14-336`) — Semantic Language Prompts
- **What is CLIP?** Contrastive Language–Image Pretraining. It maps **both images and English text** into the same 768-dimensional vector space.
- **How we use it (`Phase2Scorer`):**
  We give CLIP two sets of English prompts from `DomainPromptBank`:
  - *Normal prompts* (e.g., *"a photo of a normal printed circuit board without defects"*)
  - *Defect prompts* (e.g., *"a photo of a damaged printed circuit board"*, *"missing component"*, *"solder bridge"*)
  - CLIP measures whether the board looks closer to the **defect text** than the **normal text** (`0.95 × global_score + 0.05 × local_top10%_patch_score`).
- **Role in our system:** CLIP alone is noisy on complex PCBs (AUROC `0.666–0.883`), so it acts as a **`0.3` auxiliary helper** alongside **`0.7` DINOv2**.

---

## Chapter 4: How a Board Gets Scored (The Math in Plain English)

1. **Building the Few-Shot Memory Bank (`GlobalKNNScorer`):**
   Take the golden normal boards (e.g., $k=4$ boards $\to 4 \times 1,600 = 6,400$ patch vectors per layer). That's our "memory of normal."
2. **Patch-by-Patch Nearest Neighbor (`k=1` Cosine Distance):**
   For each of the 1,600 patches on a new test board, find its **single closest match** in the golden patch memory bank using **Cosine Distance**:
   $$\text{distance} = 1 - \cos(\theta) = 1 - \text{dot}(q, b_{\text{nearest}})$$
   - `0.0` = identical to a normal patch. Higher = never seen on any golden board!
3. **Spatial Smoothing (`3×3` box filter, `agg_radius=1`):**
   Average each patch with its immediate 8 neighbors so single-pixel camera noise doesn't cause false alarms.
4. **Top-`0.3%` Pooling (`topk_frac=0.003`):**
   Instead of averaging all 1,600 patches (which would hide a tiny scratch!), we average only the **top 5 hottest patches** ($\lceil 1600 \times 0.003 \rceil = 5$).
5. **Why Median & MAD Normalization?**
   DINO scores and CLIP logits live on completely different numeric scales. Before mixing them (`0.7 × DINO + 0.3 × CLIP`), we convert each branch into **robust Z-scores** using calibration normal boards:
   $$z = \frac{\text{score} - \text{median}_{\text{cal}}}{\text{MAD}_{\text{cal}}}$$
   *(MAD = Median Absolute Deviation — unlike standard deviation, one weird outlier board won't ruin it!)*

---

## Chapter 5: Conformal Uncertainty Calibration & `REVIEW` Routing

Getting a score like `11.997` or `2.598` is useless unless you know **where to draw the line**.

### Split-Conformal Threshold ($\tau$)
Instead of guessing a cutoff like `2.0`, we take $n$ held-out **normal** calibration boards, sort their fused scores from lowest to highest, and pick the $k$-th score where:
$$k = \lceil (n + 1)(1 - \alpha) \rceil$$
At $\alpha = 0.05$, this theoretically guarantees **at most 5% False-Reject Rate (FRR)** if new boards come from the same distribution as the calibration boards.

### The `REVIEW` Band (`review_band_q = 0.10`)
Boards far below $\tau$ are clearly **PASS**. Boards far above $\tau$ are clearly **REWORK**.
Boards **right next to $\tau$** are uncertain:
$$\text{margin} = \text{score} - \tau, \qquad \text{uncertainty} = \frac{1}{1 + |\text{margin}|}$$
If uncertainty exceeds the `10%` band around $\tau$, the system flags **`REVIEW`** and sends the board + heatmap + AI checklist to a human operator.
- **Measured impact:** Routing the borderline 10% to `REVIEW` cuts decision errors by **2.7 percentage points** (`20.1% -> 17.4%`; a 20% band cuts them by **6.2 points** to `13.9%`).

---

## Chapter 6: Live Line Simulator & Gemini Advice (`server/` + `web/`)

- **Frontend (`web/` — TypeScript + Vite):** Animates PCBs moving down a factory conveyor belt (`entering` $\to$ `scanning` $\to$ `analyzing` $\to$ `routing`), renders the `40×40` Turbo heatmap + top-$k$ white boxes, and supports single or batch image uploads as well as deterministic VisA simulation (`mulberry32` PRNG).
- **Backend (`server/app.py` — FastAPI on `127.0.0.1:8000`):**
  - `POST /infer` runs live DINOv2 `{20,24}` + CLIP scoring on uploaded VisA boards (`visa_pcb1` / `visa_pcb4`) or DINO-only custom inspection (`1–4` uploaded reference photos).
  - **Advisory Recommendations:** Calls Google **Gemini** (constrained to valid defect categories in `server/checklist.yaml`), or falls back automatically to deterministic zone-aware rules if offline or on private custom boards (`visa_` privacy guard).

---

## Chapter 7: Verified Results & Honest Limits

### Frozen Baseline (`RESULTS_FINAL.md`, 12 Datasets, 2,342 Test Images)
- **M1 (VisA PCB1–4 `{24}` $\to$ `{20,24}`): PASS** (`4/4` boards improved: `0.852 -> 0.930` mean fused AUROC; PCB4 reached `0.973`).
- **M2 (MVTec AD Dev Regression): PASS** (`0.994–1.000` AUROC).
- **R1 (90° Reference Rotation on `screw`): FAIL** (DINO improved `+0.108`, but CLIP `0.892` capped fused gain at `+0.026`; rotation stays off).
- **Pooled VisA ($\alpha = 0.05$):** `67.8%` recall, `8.0%` FRR (exceeds 5% due to `train` $\to$ `test` distribution shift).
- **Known Weaknesses:** Logical/wiring-rule defects (`MVTec LOCO`: `0.811`) and multi-part automotive harnesses (`AutoVI`: `0.617`).

---

## Chapter 8: A–Z Keyword Glossary (Quick Viva Reference)

| Term | Plain-English Meaning |
|---|---|
| **Anomaly Detection** | Finding anything unusual compared to normal examples, without needing labeled defect photos during training. |
| **AUROC** | *Area Under the ROC Curve* (`0.5` = random guessing, `1.0` = perfect ranking). Measures how well scores separate defective boards above normal boards across all thresholds. |
| **Bicubic Interpolation** | A smooth image-resizing method that uses a `4×4` pixel neighborhood so fine PCB traces stay sharp when resizing to `560×560`. |
| **CLIP (`ViT-L-14-336`)** | An AI model trained to match images with English descriptions; used here with normal/defect text prompts. |
| **Conformal Prediction** | A distribution-free statistical method that picks threshold $\tau$ from normal calibration boards to bound false rejects ($\alpha$). |
| **Cosine Distance** | $1 - \cos(\theta)$ between two unit vectors; measures angle difference regardless of brightness/magnitude. |
| **Data Split (Ref / Cal / Test)** | Keeping golden reference boards, calibration normals, and evaluation test boards strictly separate so there is zero data leakage. |
| **DINOv2 (`dinov2_vitl14_reg`)** | Self-supervised Vision Transformer that extracts rich structural patch features (`40×40` grid, 1,024 dims). |
| **Embedding / Token** | A fixed-length list of numbers (vector) representing an image patch or text prompt. |
| **Exchangeability** | Assumption that new production boards come from the same distribution as calibration boards (violated when `train` and `test` lighting/splits differ). |
| **Few-Shot** | Requiring only a handful of normal reference ("golden") images per product (`1–4` in live upload, `4` in benchmark eval) and zero gradient training. |
| **fp16 / fp32** | 16-bit vs. 32-bit floating point numbers. `fp16` doubles speed and halves GPU memory on CUDA; CPU falls back to `fp32`. |
| **FRR (False-Reject Rate)** | Fraction of *good* boards wrongly flagged as defective (`PASS` boards wrongly sent to `REWORK`). |
| **ImageNet Normalization** | Subtracting `[0.485, 0.456, 0.406]` and dividing by `[0.229, 0.224, 0.225]` so pixel values match what DINOv2 saw during pretraining. |
| **kNN (k-Nearest Neighbors)** | Comparing each query patch to its closest ($k=1$) matching patch in the few-shot memory bank. |
| **MAD (Median Absolute Deviation)** | Robust spread metric $\text{median}(|x - \text{median}(x)|)$; used to normalize DINO and CLIP scores safely despite outliers. |
| **Margin** | $\text{score} - \tau$. Small $|\text{margin}|$ means the board sits right on the decision boundary $\to$ trigger `REVIEW`. |
| **PCA (Principal Component Analysis)** | Compresses 1,024-dimensional patch vectors down to 3 RGB colors (`pca_l20.png`, `pca_l24.png`) so humans can visualize what each layer sees. |
| **Recall** | Fraction of *actual defective* boards successfully caught by the detector. |
| **Registers (`_reg`)** | 4 extra learnable tokens in DINOv2 that soak up global background clutter so patch tokens stay sharp. |
| **Top-$k$ Pooling (`0.3%`)** | Averaging only the top 5 most anomalous patches (`topk_frac=0.003`) so tiny defects aren't diluted by clean board area. |
| **Zero-Shot** | Running on a brand-new product or prompt without any gradient training or fine-tuning. |
