# Start superbrain API server on Windows
# Usage: .\start-superbrain.ps1

$ErrorActionPreference = "Continue"

# Set environment variables
$env:SUPERBRAIN_URL = "http://127.0.0.1:8765"
$env:HERMES_SUPERBRAIN_DEV_MODE = "1"
$env:HERMES_SUPERBRAIN_LOCAL_URL = "http://127.0.0.1:1234"

# Uncomment and set your cloud API key:
# $env:CLOUD_API_KEY = "your-nvidia-or-openai-key"

# Change to the project directory
Push-Location (PSScriptRoot)

# Start superbrain-api in the background
Write-Host "Starting superbrain API server on http://127.0.0.1:8765 ..." -ForegroundColor Cyan
Start-Process python -ArgumentList "-m", "superbrain.api_server", "--port", "8765", "--host", "127.0.0.1" -WindowStyle Hidden

# Wait for server to be ready
Write-Host "Waiting for server to be ready..." -ForegroundColor Cyan
for ($i = 0; $i -lt 30; $i++) {
    $response = try { Invoke-RestMethod -Uri "http://127.0.0.1:8765/health" -TimeoutSec 2 -ErrorAction Stop } catch { $null }
    if ($response) {
        Write-Host "Server is ready!" -ForegroundColor Green
        break
    }
    Start-Sleep -Seconds 1
}

if (-not $response) {
    Write-Host "Server did not start in time. Check for errors." -ForegroundColor Red
    exit 1
}

Write-Host "`nUsage examples:" -ForegroundColor Yellow
Write-Host "  # Local AI (LM Studio / Ollama)" -ForegroundColor Green
Write-Host "  python superbrain_client.py --issue ""Plan a product launch"" --provider local --model qwen3.5-9b"
Write-Host ""
Write-Host "  # NVIDIA cloud API" -ForegroundColor Green
Write-Host "  python superbrain_client.py --issue ""Summarize this document"" --provider nvidia --model nvidia/nemotron --cloud-api-key YOUR_KEY"
Write-Host ""
Write-Host "  # OpenAI cloud API" -ForegroundColor Green
Write-Host "  python superbrain_client.py --issue ""Explain quantum computing"" --provider openai --model gpt-4 --cloud-api-key YOUR_KEY"
Write-Host ""
Write-Host "  # DeepSeek cloud API" -ForegroundColor Green
Write-Host "  python superbrain_client.py --issue ""Write a Python script"" --provider deepseek --model deepseek-v3 --cloud-api-key YOUR_KEY"
Write-Host ""
Write-Host "  # Generic OpenAI-compatible endpoint" -ForegroundColor Green
Write-Host "  python superbrain_client.py --issue ""Hello"" --provider generic --model my-model --base-url http://127.0.0.1:8000/v1 --cloud-api-key YOUR_KEY"
Write-Host ""
Write-Host "Server running. Press Ctrl+C to stop." -ForegroundColor Yellow

# Keep the script running so the server stays alive
while ($true) {
    Start-Sleep -Seconds 60
}
