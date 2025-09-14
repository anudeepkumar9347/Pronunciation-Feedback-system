#!/usr/bin/env pwsh
#requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ------------------------
# Config
# ------------------------
$PROJECT_ROOT = (Resolve-Path (Split-Path -Parent $MyInvocation.MyCommand.Path)).Path
$VENV = Join-Path $PROJECT_ROOT ".venv"
$PY = Join-Path $VENV "Scripts\python.exe"

if (-not $env:PORT) { $env:PORT = "7860" }
if (-not $env:HOST) { $env:HOST = "127.0.0.1" }
if (-not $env:RELOAD) { $env:RELOAD = "1" }
if (-not $env:OPEN_BROWSER) { $env:OPEN_BROWSER = "0" }
$MODEL_DIR_DEFAULT = Join-Path $PROJECT_ROOT "vosk-model-small-en-us-0.15"
if (-not $env:VOSK_MODEL_PATH) { $env:VOSK_MODEL_PATH = $MODEL_DIR_DEFAULT }

function msg($m) { Write-Host "[run.ps1] $m" }
function err($m) { Write-Host "[run.ps1][error] $m" -ForegroundColor Red }

function usage {
@"
Pronunciation Feedback System runner (PowerShell)

Commands:
  install   Create venv and install dependencies
  test      Run the unit tests
  serve     Start the API server (serves frontend at /app)
  doctor    Check environment (ffmpeg, model, deps)
  wait      Wait until /health is ready (usage: wait [HOST] [PORT] [TIMEOUT_SEC])
  help      Show this help

Env overrides:
  HOST (default: 127.0.0.1)
  PORT (default: 7860)
  VOSK_MODEL_PATH (default: ./vosk-model-small-en-us-0.15)
  RELOAD (1 to enable uvicorn reload, 0 to disable; default: 1)
  SKIP_INSTALL (1 to skip pip install; default: 0)
  OPEN_BROWSER (1 to auto-open http://localhost:PORT/app; default: 0)
"@
}

function ensure_venv {
    if (-not (Test-Path $VENV)) {
        msg "Creating virtual environment at $VENV"
        python -m venv $VENV
    }
    if (-not (Test-Path $PY)) {
        err "Python executable not found in venv at $PY"
        exit 1
    }
}

function ensure_deps {
    if ($env:SKIP_INSTALL -eq "1") {
        msg "Skipping dependency install (SKIP_INSTALL=1)"
        return
    }
    msg "Installing dependencies"
    & $PY -m pip install --upgrade pip
    & $PY -m pip install -r (Join-Path $PROJECT_ROOT "requirements.txt")
}

function ensure_ffmpeg {
    if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
        msg "Warning: ffmpeg not found. MP3/WEBM decoding may fail. Install ffmpeg."
    }
}

function ensure_model {
    if (Test-Path $env:VOSK_MODEL_PATH) { return }
    msg "Vosk model not found at $env:VOSK_MODEL_PATH"
    $ZIP_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
    $ZIP_PATH = Join-Path $PROJECT_ROOT "vosk-model-small-en-us-0.15.zip"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        msg "Downloading Vosk model ..."
        curl.exe -L $ZIP_URL -o $ZIP_PATH
        msg "Unzipping model ..."
        Expand-Archive -Path $ZIP_PATH -DestinationPath $PROJECT_ROOT -Force
        msg "Model ready at $MODEL_DIR_DEFAULT"
        $env:VOSK_MODEL_PATH = $MODEL_DIR_DEFAULT
    } else {
        msg "curl.exe not found. Please download manually from: $ZIP_URL"
    }
}

function cmd_install {
    ensure_venv
    ensure_deps
    ensure_ffmpeg
    ensure_model
    msg "Install complete."
}

function cmd_test {
    ensure_venv
    ensure_deps
    msg "Running tests"
    & $PY -m pytest -q
}

function cmd_serve {
    param($hostArg, $portArg)
    if ($hostArg) { $env:HOST = $hostArg }
    if ($portArg) { $env:PORT = $portArg }
    ensure_venv
    ensure_deps
    ensure_ffmpeg
    ensure_model
    $LOCAL_LINK = "http://localhost:$($env:PORT)/app"
    msg "Starting server at http://$($env:HOST):$($env:PORT)"
    msg "Website:     $LOCAL_LINK"
    msg "- API health: http://$($env:HOST):$($env:PORT)/health"
    msg "- Model path: $env:VOSK_MODEL_PATH"

    if ($env:OPEN_BROWSER -eq "1") {
        Start-Process $LOCAL_LINK
    }

    if ($env:RELOAD -eq "1") {
        & $PY -m uvicorn backend.server:APP --host $env:HOST --port $env:PORT --reload
    } else {
        & $PY -m uvicorn backend.server:APP --host $env:HOST --port $env:PORT
    }
}

function cmd_doctor {
    msg "Python: $( & $PY --version 2>$null )"
    if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
        msg "ffmpeg: $(ffmpeg -version | Select-String -First 1)"
    } else {
        msg "ffmpeg: NOT FOUND"
    }
    if (Test-Path $env:VOSK_MODEL_PATH) {
        msg "Model: OK at $env:VOSK_MODEL_PATH"
    } else {
        msg "Model: MISSING at $env:VOSK_MODEL_PATH"
    }
    if (Test-Path (Join-Path $PROJECT_ROOT "requirements.txt")) {
        msg "Deps file: requirements.txt present"
    }
}

function cmd_wait {
    param($localHost, $localPort, $timeout)
    if (-not $localHost) { $localHost = $env:HOST }
    if (-not $localPort) { $localPort = $env:PORT }
    if (-not $timeout) { $timeout = 20 }
    msg "Waiting for http://$($localHost):$($localPort)/health (timeout $($timeout)s)"
    $start = Get-Date
    while ($true) {
        try {
            $resp = Invoke-WebRequest -Uri "http://${localHost}:${localPort}/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                msg "Server is ready"
                return
            }
        } catch {}
        if ((Get-Date) - $start -gt (New-TimeSpan -Seconds $timeout)) {
            err "Timed out waiting for server"
            exit 1
        }
        Start-Sleep -Seconds 1
    }
}

# ------------------------
# Dispatcher
# ------------------------
$ACTION = if ($args.Count -gt 0) { $args[0] } else { "serve" }

switch ($ACTION) {
    "help" { usage }
    "-h" { usage }
    "--help" { usage }
    "install" { cmd_install }
    "test" { cmd_test }
    "serve" {
        $hostArg = if ($args.Count -ge 2) { $args[1] } else { $null }
        $portArg = if ($args.Count -ge 3) { $args[2] } else { $null }
        cmd_serve $hostArg $portArg
    }
    "doctor" { cmd_doctor }
    "wait" { cmd_wait $args[1] $args[2] $args[3] }
    default { err "Unknown command: $ACTION"; usage; exit 1 }
}
