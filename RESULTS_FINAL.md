# Final Evaluation Report

## 1. Data Integrity
- Files read: 78
- Excluded invalid files: 0
- Integrity status: **PASS**
- **Amendment A6 (2026-12-01, revoking 2026-11-30 draft):** D1 proved Path A (production `to_step5_samples`, ViT-L-14-336 openai safetensors `fbc415c3d0d7b79f`, no missing/random weights) is valid. The non-square discrepancy (pcb1..4, loco_sc, autovi_ew) was caused by `ml_dump` passing `sample.category=key` instead of `p.parent.parent.name` (`Images`/`test`) to `DomainPromptBank`. Round-2 `autovi_ew` (`0.4515`) is valid and remains the reference; `ml_dump` is aligned to Path A.

| Set | N (norm/anom) | Dump CLIP AUROC | Cache-Free AUROC | Max Diff (vs CF) | Round-2 AUROC | Max Diff (vs R2) | Status |
|---|---|---|---|---|---|---|---|
| autovi_ew | 547 (225/322) | 0.4515 | 0.4515 | 4.657e-10 | 0.4515 | 4.657e-10 | PASS |
| carpet | 117 (28/89) | 0.9811 | 0.9811 | 1.863e-09 | N/A | N/A | PASS (metadata missing, arrays verified) |
| hazelnut | 110 (40/70) | 0.8336 | 0.8336 | 1.863e-09 | N/A | N/A | PASS (metadata missing, arrays verified) |
| loco_sc | 312 (119/193) | 0.5676 | 0.5676 | 7.451e-10 | 0.5676 | 7.451e-10 | PASS |
| metal_nut | 115 (22/93) | 0.7014 | 0.7014 | 9.313e-10 | N/A | N/A | PASS (metadata missing, arrays verified) |
| screw | 160 (41/119) | 0.8918 | 0.8918 | 7.451e-10 | N/A | N/A | PASS |
| transistor | 100 (60/40) | 0.7479 | 0.7479 | 1.770e-09 | N/A | N/A | PASS (metadata missing, arrays verified) |
| visa_pcb1 | 200 (100/100) | 0.6662 | 0.6661 | 7.172e-05 | 0.6662 | 4.657e-10 | PASS |
| visa_pcb2 | 200 (100/100) | 0.7523 | 0.7523 | 4.657e-10 | 0.7523 | 4.657e-10 | PASS |
| visa_pcb3 | 201 (101/100) | 0.6911 | 0.6911 | 4.657e-10 | 0.6911 | 4.657e-10 | PASS |
| visa_pcb4 | 201 (101/100) | 0.8831 | 0.8831 | 9.313e-10 | 0.8831 | 9.313e-10 | PASS |
| wood | 79 (19/60) | 0.9868 | 0.9868 | 1.770e-09 | N/A | N/A | PASS (metadata missing, arrays verified) |

## 2. VisA pcb1..4 ({24} vs {20,24})
| Board | DINO {24}->{20,24} | DINO Delta [95% CI] | Fused {24}->{20,24} | Fused Delta [95% CI] |
|---|---|---|---|---|
| pcb1 | 0.8147->0.9086 | +0.0939 [+0.0689, +0.1217] | 0.8310->0.9162 | +0.0851 [+0.0615, +0.1112] |
| pcb2 | 0.8044->0.8873 | +0.0829 [+0.0567, +0.1107] | 0.8270->0.8988 | +0.0718 [+0.0473, +0.0992] |
| pcb3 | 0.8189->0.9266 | +0.1077 [+0.0773, +0.1400] | 0.8401->0.9327 | +0.0926 [+0.0630, +0.1234] |
| pcb4 | 0.8317->0.9629 | +0.1312 [+0.0964, +0.1679] | 0.9079->0.9731 | +0.0651 [+0.0415, +0.0929] |
- Criterion M1: **PASS** (4/4 boards >= +0.02 with CI > 0)

## 3. MVTec Dev Regression ({24} vs {20,24})
| Category | DINO Delta | Fused {24}->{20,24} | Fused Delta [95% CI] |
|---|---|---|---|
| carpet | +0.0001 | 1.0000->1.0000 | +0.0000 [+0.0000, +0.0000] |
| hazelnut | +0.0010 | 0.9952->0.9971 | +0.0019 [-0.0004, +0.0056] |
| metal_nut | +0.0034 | 0.9972->0.9995 | +0.0023 [+0.0000, +0.0070] |
| transistor | +0.0021 | 0.9935->0.9944 | +0.0010 [-0.0033, +0.0064] |
| wood | -0.0023 | 0.9997->1.0000 | +0.0003 [+0.0000, +0.0017] |
- Criterion M2: **PASS**

## 4. Rotation (ref-rot off vs 90, {20,24})
| Category | Fused off->90 | Fused Delta [95% CI] |
|---|---|---|
| screw | 0.8860->0.9125 | +0.0264 [-0.0031, +0.0563] |
| hazelnut | 0.9971->0.9998 | +0.0026 [+0.0001, +0.0065] |
| metal_nut | 0.9995->0.9998 | +0.0003 [+0.0000, +0.0015] |
- Criterion R1: **FAIL** (Note: `screw` is a held-out single confirmatory run)
- DINO-only screw +0.108 [+0.074,+0.143]; fused +0.026 [-0.003,+0.056]; CLIP-only 0.892 caps the fused gain.

## 5. External Benchmarks (LOCO & AutoVI)
- LOCO `overall`: {"24": {"dino": 0.8593779480704198, "clip": 0.5675534462489659, "fused": 0.8577088866634738}, "20_24": {"dino": 0.8731803602269923, "clip": 0.5675534462489659, "fused": 0.8674910378659235}}
- LOCO `structural`: {"24": {"dino": 0.9058329214038556, "clip": 0.6177953534354919, "fused": 0.9022573735376503}, "20_24": {"dino": 0.9433185038721371, "clip": 0.6177953534354919, "fused": 0.9392651178118306}}
- LOCO `logical`: {"24": {"dino": 0.8228161635024381, "clip": 0.5280112044817927, "fused": 0.8226475775495383}, "20_24": {"dino": 0.8179790434692396, "clip": 0.5280112044817927, "fused": 0.8110021786492374}}
- AutoVI overall: {"dino": 0.6393742811134117, "clip": 0.45151138716356104, "fused": 0.6166413618587532}
- AutoVI scored defect types: {"fastening": {"count": 277, "dino": 0.6040968043856131, "fused": 0.5820296831127155}, "multiple": {"count": 33, "dino": 0.879057239057239, "fused": 0.8574186307519641}}
- AutoVI excluded (<20 images, not scored): [{"defect_type": "blue_hoop", "count": 5}, {"defect_type": "cardboard", "count": 5}, {"defect_type": "obstruction", "count": 2}]
- Note (A6, 2026-12-01): AutoVI CLIP-only reference is production Path A / round-2 (`0.4515`).

## 6. Decision Layer ({20,24} Fused)
- alpha=0.01: conformal FRR=0.0182 recall=0.4108 err=0.3030 | percentile FRR=0.0182 | status=nominal met
- alpha=0.02: conformal FRR=0.0390 recall=0.5083 err=0.2648 | percentile FRR=0.0390 | status=nominal met
- alpha=0.05: conformal FRR=0.0804 recall=0.6783 err=0.2007 | percentile FRR=0.0804 | status=exceeds nominal
- alpha=0.10: conformal FRR=0.1385 recall=0.8125 err=0.1629 | percentile FRR=0.1385 | status=exceeds nominal
- pcb1 realised-minus-nominal: {"0.01": 0.01, "0.02": 0.02, "0.05": 0.06999999999999999, "0.1": 0.13} | calibration_status: {"0.01": "nominal met", "0.02": "nominal met", "0.05": "nominal met", "0.1": "exceeds nominal"}
- pcb2 realised-minus-nominal: {"0.01": 0.01, "0.02": 0.0, "0.05": 0.009999999999999995, "0.1": 0.009999999999999995} | calibration_status: {"0.01": "nominal met", "0.02": "nominal met", "0.05": "nominal met", "0.1": "nominal met"}
- pcb3 realised-minus-nominal: {"0.01": -9.90099009900991e-05, "0.02": -0.0100990099009901, "0.05": -0.010396039603960398, "0.1": -0.020792079207920797} | calibration_status: {"0.01": "nominal met", "0.02": "nominal met", "0.05": "nominal met", "0.1": "nominal met"}
- pcb4 realised-minus-nominal: {"0.01": 0.009801980198019802, "0.02": 0.019603960396039604, "0.05": 0.04900990099009901, "0.1": 0.0188118811881188} | calibration_status: {"0.01": "nominal met", "0.02": "nominal met", "0.05": "nominal met", "0.1": "nominal met"}
- Note: Per-board deviations from nominal alpha reflect calibration/test exchangeability shift.
- REVIEW 10%: margin_err=0.1737, random_err=0.2007, reduction=+0.0271 [+0.0217, +0.0323]
- REVIEW 20%: margin_err=0.1392, random_err=0.2009, reduction=+0.0616 [+0.0535, +0.0696]
- H3 error-prediction AUROC: margin=0.7941, disagreement=0.5259
- Note: margin is distance from tau, so margin AUROC is not independent evidence of calibrated uncertainty.

## 7. Limits Table
| Limit | Measured Value |
|---|---|
| LOCO logical (fused / DINO) | 0.8110 / 0.8180 |
| AutoVI fastening (fused) | 0.5820 |
| AutoVI overall (fused / DINO) | 0.6166 / 0.6394 |
| CLIP-only on LOCO / AutoVI | 0.5676 / 0.4515 |
| H3 disagreement AUROC | 0.5259 |

## 8. Criteria Summary
- M1: **PASS** | M2: **PASS** | R1: **FAIL**
- `{20,24}` recipe scope: **all recipes**
- `ref-rot=90` enabled for free-pose: **False**

## 9. Contribution of Each Part
| Board | {24} Fused - DINO [95% CI] | {20,24} Fused - DINO [95% CI] |
|---|---|---|
| pcb1 | +0.0163 [-0.0065, +0.0388] | +0.0076 [-0.0077, +0.0242] |
| pcb2 | +0.0226 [+0.0079, +0.0372] | +0.0114 [+0.0022, +0.0208] |
| pcb3 | +0.0212 [+0.0004, +0.0432] | +0.0061 [-0.0040, +0.0177] |
| pcb4 | +0.0762 [+0.0441, +0.1070] | +0.0102 [+0.0004, +0.0206] |
- screw (off) Fused - CLIP: -0.0057 [-0.0643, +0.0547]
- screw (90) Fused - CLIP: +0.0207 [-0.0543, +0.0967]
