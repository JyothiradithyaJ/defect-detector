$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting Defect Detector (localhost only: 127.0.0.1)..." -ForegroundColor Cyan

# Start FastAPI backend bound strictly to 127.0.0.1:8000
Start-Process -FilePath "D:\envs\anomaly_v3\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "server.app:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root

# Start production frontend preview bound strictly to 127.0.0.1:5173
Start-Process -FilePath (Join-Path $Root "web\node_modules\.bin\vite.cmd") `
    -ArgumentList "preview", "--host", "127.0.0.1", "--port", "5173" `
    -WorkingDirectory (Join-Path $Root "web")

Start-Sleep -Seconds 3
Start-Process "http://127.0.0.1:5173"
Write-Host "Opened http://127.0.0.1:5173 (bound to your device only)." -ForegroundColor Green
