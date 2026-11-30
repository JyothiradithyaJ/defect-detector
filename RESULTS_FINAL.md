# Final Evaluation Report

## 1. Data Integrity
- Files read: 78
- Excluded invalid files: 0
- Integrity status: **PASS**

## 2. VisA pcb1..4 ({24} vs {20,24})
| Board | DINO {24}->{20,24} | DINO Delta [95% CI] | Fused {24}->{20,24} | Fused Delta [95% CI] |
|---|---|---|---|---|
| pcb1 | 0.8147->0.9086 | +0.0939 [+0.0689, +0.1217] | 0.8326->0.9148 | +0.0822 [+0.0587, +0.1094] |
| pcb2 | 0.8044->0.8873 | +0.0829 [+0.0567, +0.1107] | 0.8154->0.8915 | +0.0761 [+0.0504, +0.1041] |
| pcb3 | 0.8189->0.9266 | +0.1077 [+0.0773, +0.1400] | 0.8324->0.9342 | +0.1018 [+0.0710, +0.1342] |
| pcb4 | 0.8317->0.9629 | +0.1312 [+0.0964, +0.1679] | 0.8831->0.9695 | +0.0864 [+0.0588, +0.1182] |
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

## 5. External Benchmarks (LOCO & AutoVI)
- LOCO `overall`: {"24": {"dino": 0.8593779480704198, "clip": 0.5350285191796926, "fused": 0.8549948476800046}, "20_24": {"dino": 0.8731803602269923, "clip": 0.5350285191796926, "fused": 0.8676942279502473}}
- LOCO `structural`: {"24": {"dino": 0.9058329214038556, "clip": 0.5742956005931785, "fused": 0.8922722029988467}, "20_24": {"dino": 0.9433185038721371, "clip": 0.5742956005931785, "fused": 0.9332015159004778}}
- LOCO `logical`: {"24": {"dino": 0.8228161635024381, "clip": 0.5041238717709307, "fused": 0.8256561884012865}, "20_24": {"dino": 0.8179790434692396, "clip": 0.5041238717709307, "fused": 0.816137566137566}}
- AutoVI overall: {"dino": 0.6393742811134117, "clip": 0.5656728778467909, "fused": 0.6531216931216931}
- AutoVI scored defect types: {"fastening": {"count": 277, "dino": 0.6040968043856131, "fused": 0.6222275705308196}, "multiple": {"count": 33, "dino": 0.879057239057239, "fused": 0.8750168350168351}}
- AutoVI excluded (<20 images, not scored): [{"defect_type": "blue_hoop", "count": 5}, {"defect_type": "cardboard", "count": 5}, {"defect_type": "obstruction", "count": 2}]

## 6. Decision Layer ({20,24} Fused)
- alpha=0.01: conformal FRR=0.0158 recall=0.3833 err=0.3155 | percentile FRR=0.0174
- alpha=0.02: conformal FRR=0.0332 recall=0.4817 err=0.2751 | percentile FRR=0.0340
- alpha=0.05: conformal FRR=0.0837 recall=0.6667 err=0.2082 | percentile FRR=0.0837
- alpha=0.10: conformal FRR=0.1385 recall=0.7900 err=0.1741 | percentile FRR=0.1385
- pcb1 realised-minus-nominal: {"0.01": 0.01, "0.02": 0.05, "0.05": 0.06999999999999999, "0.1": 0.09}
- pcb2 realised-minus-nominal: {"0.01": 0.01, "0.02": 0.0, "0.05": 0.03, "0.1": 0.009999999999999995}
- pcb3 realised-minus-nominal: {"0.01": -9.90099009900991e-05, "0.02": -0.0100990099009901, "0.05": -0.0202970297029703, "0.1": -0.020792079207920797}
- pcb4 realised-minus-nominal: {"0.01": 0.009801980198019802, "0.02": 0.009702970297029701, "0.05": 0.04900990099009901, "0.1": 0.02871287128712871}
- Note: Per-board deviations from nominal alpha reflect calibration/test exchangeability shift.
- REVIEW 10%: margin_err=0.1824, random_err=0.2082, reduction=+0.0258 [+0.0208, +0.0309]
- REVIEW 20%: margin_err=0.1491, random_err=0.2083, reduction=+0.0592 [+0.0509, +0.0675]
- H3 error-prediction AUROC: margin=0.7923, disagreement=0.4812

## 7. Limits Table
| Limit | Measured Value |
|---|---|
| LOCO logical (fused / DINO) | 0.8161 / 0.8180 |
| AutoVI fastening (fused) | 0.6222 |
| AutoVI overall (fused / DINO) | 0.6531 / 0.6394 |
| CLIP-only on LOCO / AutoVI | 0.5350 / 0.5657 |
| H3 disagreement AUROC | 0.4812 |

## 8. Criteria Summary
- M1: **PASS** | M2: **PASS** | R1: **FAIL**
- `{20,24}` recipe scope: **all recipes**
- `ref-rot=90` enabled for free-pose: **False**
