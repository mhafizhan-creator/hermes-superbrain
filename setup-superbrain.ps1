# ==============================================================================
# SUPERBRAIN ONE-STEP SETUP
# Runs: start server → bind key → get auth token → test NVIDIA call
# ==============================================================================

$ErrorActionPreference = "Stop"

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  SUPERBRAIN ONE-STEP SETUP" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

# --- Step 0: Get API key (from env var or prompt) ---
$apiKey = $env:CLOUD_API_KEY
if (-not $apiKey) {
    $apiKey = Read-Host "Enter your superbrain API key"
}
if ([string]::IsNullOrWhiteSpace($apiKey)) { $apiKey = "***" }

# Mask the key for display
$maskedKey = if ($apiKey -eq "***") { "***" } else { $apiKey.Substring(0,8) + "..." + $apiKey.Substring(-4) }
Write-Host "  Using API key: $maskedKey" -ForegroundColor Gray

# --- Step 1: Kill any existing server ---
Write-Host "`n[1/5] Stopping any existing superbrain server..." -ForegroundColor Yellow
Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "*superbrain*" -or $_.Modules.FileName -like "*superbrain*" } | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

# --- Step 2: Start the server ---
Write-Host "`n[2/5] Starting superbrain API server on port 8765..." -ForegroundColor Cyan
Set-Location "C:\Users\User\hermes-superbrain-work"
$env:HERMES_SUPERBRAIN_DEV_MODE = "1"

$serverProc = Start-Process python -ArgumentList "-m", "superbrain.api_server", "--port", "8765", "--host", "127.0.0.1" -WindowStyle Hidden -PassThru

# Wait for server to be ready
Write-Host "  Waiting for server to be ready..." -ForegroundColor Gray
for ($i = 0; $i -lt 30; $i++) {
    try {
        $response = Invoke-RestMethod -Uri "http://127.0.0.1:8765/health" -Method GET -TimeoutSec 2 -ErrorAction Stop
        if ($response.status -eq "ok") {
            Write-Host "  Server is READY!" -ForegroundColor Green
            break
        }
    } catch {}
    Start-Sleep -Seconds 1
}

# --- Step 3: Bind API key to machine fingerprint ---
Write-Host "`n[3/5] Binding API key to machine fingerprint..." -ForegroundColor Cyan

# Get an auth token (dev mode accepts any api_key)
$authResp = Invoke-RestMethod -Uri "http://127.0.0.1:8765/auth/token" -Method POST -ContentType "application/json" -Body (@{api_key = $apiKey} | ConvertTo-Json)
$authToken = $authResp.access_token
Write-Host "  Auth token obtained" -ForegroundColor Green

# Bind the key
$bindResp = Invoke-RestMethod -Uri "http://127.0.0.1:8765/license/bind" -Method POST -ContentType "application/json" -Headers @{Authorization = "Bearer $authToken"} -Body (@{api_key = $apiKey; fingerprint = "auto-bound"} | ConvertTo-Json)
Write-Host "  License bound: $($bindResp.success)" -ForegroundColor Green

# --- Step 4: Test NVIDIA cloud call ---
Write-Host "`n[4/5] Testing NVIDIA cloud API call..." -ForegroundColor Cyan

$testBody = @{
    model = "gpt-3.5-turbo"
    messages = @(@{role = "user"; content = "Explain quantum computing in one sentence"})
    max_tokens = 100
    temperature = 0.7
    provider = "nvidia"
} | ConvertTo-Json

try {
    $testResp = Invoke-RestMethod -Uri "http://127.0.0.1:8765/v1/chat/completions" -Method POST -ContentType "application/json" -Headers @{Authorization = "Bearer $authToken"} -Body $testBody
    Write-Host "  NVIDIA call: SUCCESS!" -ForegroundColor Green
    Write-Host "  Response: $($testResp.choices[0].message.content)" -ForegroundColor Gray
    Write-Host "  Tokens used: $($testResp.usage.total_tokens)" -ForegroundColor Gray
} catch {
    $errBody = $_.Exception.Response.GetReader().ReadToEnd()
    Write-Host "  Test call response: $errBody" -ForegroundColor Yellow
}

# --- Step 5: Save token for reuse ---
Write-Host "`n[5/5] Saving auth token..." -ForegroundColor Cyan
$tokenFile = "C:\Users\User\hermes-superbrain-work\.superbrain-token"
$authToken | Out-File -FilePath $tokenFile -Encoding utf8
Write-Host "  Token saved to: $tokenFile" -ForegroundColor Green

# --- Summary ---
Write-Host "`n========================================================" -ForegroundColor Cyan
Write-Host "  SETUP COMPLETE!" -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Server URL:   http://127.0.0.1:8765" -ForegroundColor Yellow
Write-Host "  Token file:   $tokenFile" -ForegroundColor Yellow
Write-Host "  Cloud API key: $maskedKey (from CLOUD_API_KEY env var)" -ForegroundColor Yellow
Write-Host ""
Write-Host "  To call the API again in a new PowerShell session:" -ForegroundColor Gray
Write-Host "    \$token = Get-Content C:\Users\User\hermes-superbrain-work\.superbrain-token" -ForegroundColor Gray
Write-Host "    Invoke-RestMethod -Uri 'http://127.0.0.1:8765/v1/chat/completions' -Method POST -ContentType 'application/json' -Headers @{Authorization = \"Bearer \$token\"} -Body <your-json>" -ForegroundColor Gray
Write-Host ""
Write-Host "  Or set env var for AI SDKs (auto-configured by plugin):" -ForegroundColor Gray
Write-Host "    \$env:OPENAI_BASE_URL='http://127.0.0.1:8765/v1/chat/completions'" -ForegroundColor Gray
Write-Host ""
Write-Host "  To restart the server later:" -ForegroundColor Gray
Write-Host "    python -m superbrain.api_server --port 8765 --host 127.0.0.1" -ForegroundColor Gray
Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan

# Keep server running
Write-Host "`nServer is running in background. Press Ctrl+C to stop." -ForegroundColor Yellow
while ($true) { Start-Sleep -Seconds 60 }
