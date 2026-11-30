# Final reproduction script for v3 defect-detector (stops on any gate or command failure).
$ErrorActionPreference = "Stop"

function Invoke-Checked {
    param([string]$Label, [scriptblock]$Cmd)
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    & $Cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED ($LASTEXITCODE): $Label" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

# 1. Unit tests
Invoke-Checked "Unit tests" {
    python -m pytest v3/tests/test_dino_multilayer.py v3/tests/test_ml_dump.py v3/tests/test_final_report.py v3/tests/test_station.py -q
}

# 2. Quarantine invalid T9 pcb1 file (Move-Item, never delete)
Write-Host "`n=== Quarantine invalid T9 pcb1 dump ===" -ForegroundColor Cyan
$invDir = "D:\defect_cache\proxy_invalid"
New-Item -ItemType Directory -Force $invDir | Out-Null
$badT9 = "D:\defect_cache\proxy\scores_visa_pcb1_k4_s0.npz"
if (Test-Path $badT9) { Move-Item -Path $badT9 -Destination $invDir -Force }
$badT9Json = "D:\defect_cache\proxy\scores_visa_pcb1_k4_s0.json"
if (Test-Path $badT9Json) { Move-Item -Path $badT9Json -Destination $invDir -Force }

# 3. CLIP & MVTec DINO/CLIP gates
Invoke-Checked "CLIP gate (visa_pcb1, visa_pcb3, visa_pcb4)" {
    python -m v3.eval.ml_dump --clip-gate --device cuda
}
Invoke-Checked "MVTec DINO/CLIP gate (bottle, screw)" {
    python -m v3.eval.ml_dump --mvtec-gate --device cuda
}

# 4. Cache-free CLIP verify on visa_pcb2 and loco_sc
Invoke-Checked "CLIP verify (visa_pcb2, loco_sc)" {
    python -m v3.eval.ml_dump --clip-verify --keys visa_pcb2 loco_sc --device cuda
}

# 5. Move aside old proxy_ml to proxy_ml_badclip
Write-Host "`n=== Rename proxy_ml -> proxy_ml_badclip ===" -ForegroundColor Cyan
if (Test-Path "D:\defect_cache\proxy_ml") {
    Rename-Item -Path "D:\defect_cache\proxy_ml" -NewName "proxy_ml_badclip"
}

# 6. Full GPU dumps
Invoke-Checked "Proxy {24} (all, k=4, seeds 0..2, topk 0.003)" {
    python -m v3.eval.ml_dump --all --k 4 --seeds 0 1 2 --layers 24 --ref-rot off --topk-frac 0.003 --device cuda --skip-existing
}
Invoke-Checked "Proxy {20, 24} (all, k=4, seeds 0..2, topk 0.003)" {
    python -m v3.eval.ml_dump --all --k 4 --seeds 0 1 2 --layers 20 24 --ref-rot off --topk-frac 0.003 --device cuda --skip-existing
}
foreach ($c in @("carpet", "hazelnut", "metal_nut", "transistor", "wood")) {
    Invoke-Checked "MVTec dev {24}: $c" {
        python -m v3.eval.ml_dump --key $c --k 4 --seeds 0 1 2 --layers 24 --ref-rot off --topk-frac 0.003 --device cuda --skip-existing
    }
    Invoke-Checked "MVTec dev {20, 24}: $c" {
        python -m v3.eval.ml_dump --key $c --k 4 --seeds 0 1 2 --layers 20 24 --ref-rot off --topk-frac 0.003 --device cuda --skip-existing
    }
}
foreach ($c in @("screw", "hazelnut", "metal_nut")) {
    Invoke-Checked "Rotation off {20, 24}: $c" {
        python -m v3.eval.ml_dump --key $c --k 4 --seeds 0 1 2 --layers 20 24 --ref-rot off --topk-frac 0.003 --device cuda --skip-existing
    }
    Invoke-Checked "Rotation 90 {20, 24}: $c" {
        python -m v3.eval.ml_dump --key $c --k 4 --seeds 0 1 2 --layers 20 24 --ref-rot 90 --topk-frac 0.003 --device cuda --skip-existing
    }
}

# 7. Final report generation
Invoke-Checked "Generate RESULTS_FINAL.md and results_final.json" {
    python -m v3.eval.final_report --dirs D:\defect_cache\proxy_ml --out RESULTS_FINAL.md --json results_final.json --invalid-dir D:\defect_cache\proxy_invalid
}

# 8. Station demo --once on visa_pcb1
Invoke-Checked "Station demo --once (visa_pcb1)" {
    python -m v3.station.run prepare-demo --visa-root D:\data\VisA_20220922 --out-dir D:\defect_cache\station_demo
    python -m v3.station.run --recipe v3\station\recipes\electronics_demo.yaml --watch D:\defect_cache\station_demo\watch --out D:\defect_cache\station_demo\out --once
}
