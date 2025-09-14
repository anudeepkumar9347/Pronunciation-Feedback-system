#!/usr/bin/env pwsh
#requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Simple runner for setup, tests, and server (Windows PowerShell)
# Usage:
#   .\run.ps1 help            # show usage
#   .\run.ps1 install         # create venv and install deps
#   .\run.ps1 test            # run pytest
#   .\run.ps1 serve                 # start server (default)
#   .\run.ps1 serve 0.0.0.0 7999    # start on given HOST and PORT
#   $env:PORT=7999 .\run.ps1 serve  # override port via env
#   $env:HOST='0.0.0.0' .\run.ps1 serve
#   $env:VOSK_MODEL_PATH='...'

# Paths and defaults
$PROJECT_ROOT = Split-Path -LiteralPath $PSCommandPath -Parent
$VENV = Join-Path $PROJECT_ROOT '.venv'
$PY = Join-Path $VENV 'Scripts/python.exe'
$PIP = Join-Path $VENV 'Scripts/pip.exe'
$PORT = if ($env:PORT) { [string]$env:PORT } else { '7860' }
$HOST = if ($env:HOST) { [string]$env:HOST } else { '127.0.0.1' }
$RELOAD = if ($env:RELOAD) { [string]$env:RELOAD } else { '1' }
$OPEN_BROWSER = if ($env:OPEN_BROWSER) { [string]$env:OPEN_BROWSER } else { '0' }
$MODEL_DIR_DEFAULT = Join-Path $PROJECT_ROOT 'vosk-model-small-en-us-0.15'
$env:VOSK_MODEL_PATH = if ($env:VOSK_MODEL_PATH) { $env:VOSK_MODEL_PATH } else { $MODEL_DIR_DEFAULT }

function msg { param([Parameter(ValueFromRemainingArguments)]$m) Write-Host "[run.ps1] $m" }
function err { param([Parameter(ValueFromRemainingArguments)]$m) Write-Host "[run.ps1][error] $m" -ForegroundColor Red }

function usage {
@"
Pronunciation Feedback System runner (Windows)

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

function Ensure-Venv {
  if (-not (Test-Path -LiteralPath $VENV)) {
    msg "Creating virtual environment at $VENV"
    & python -m venv $VENV
  }
}

function Ensure-Deps {
  if ($env:SKIP_INSTALL -eq '1') { msg 'Skipping dependency install (SKIP_INSTALL=1)'; return }
  msg 'Installing dependencies'
  & $PIP install -U pip | Out-Host
  & $PIP install -r (Join-Path $PROJECT_ROOT 'requirements.txt') | Out-Host
}

function Ensure-FFmpeg {
  if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    msg 'Warning: ffmpeg not found. MP3/WEBM decoding may fail. Install ffmpeg (e.g., winget install Gyan.FFmpeg or download from ffmpeg.org).'
  }
}

function Ensure-Model {
  if (Test-Path -LiteralPath $env:VOSK_MODEL_PATH) { return }
  msg "Vosk model not found at $($env:VOSK_MODEL_PATH)"
  $zipUrl = 'https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip'
  $zipPath = Join-Path $PROJECT_ROOT 'vosk-model-small-en-us-0.15.zip'
  try {
    msg 'Downloading Vosk model (small en-us) ...'
    Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing
    msg 'Unzipping model ...'
    Expand-Archive -Path $zipPath -DestinationPath $PROJECT_ROOT -Force
    msg "Model ready at $MODEL_DIR_DEFAULT"
    $env:VOSK_MODEL_PATH = $MODEL_DIR_DEFAULT
  } catch {
    err "Automatic download failed: $($_.Exception.Message)"
    msg "Please download manually from: $zipUrl"
    msg "Then unzip into: $PROJECT_ROOT and set VOSK_MODEL_PATH accordingly."
  }
}

function Cmd-Install {
  Ensure-Venv
  Ensure-Deps
  Ensure-FFmpeg
  try { Ensure-Model } catch { }
  msg 'Install complete.'
}

function Cmd-Test {
  Ensure-Venv
  Ensure-Deps
  msg 'Running tests'
  & $PY -m pytest -q
}

function Cmd-Serve {
  param([string]$HostArg, [string]$PortArg)
  if ($HostArg) { $script:HOST = $HostArg }
  if ($PortArg) { $script:PORT = $PortArg }
  Ensure-Venv
  Ensure-Deps
  Ensure-FFmpeg
  try { Ensure-Model } catch { }
  $env:VOSK_MODEL_PATH = $env:VOSK_MODEL_PATH
  $localLink = "http://localhost:$PORT/app"
  msg "Starting server at http://$HOST:$PORT"
  msg "Website:     $localLink"
  msg "- API health: http://$HOST:$PORT/health"
  msg "- Model path: $($env:VOSK_MODEL_PATH)"
  if ($OPEN_BROWSER -eq '1') {
    try { Start-Process $localLink | Out-Null } catch { }
  }
  if ($RELOAD -eq '1') {
    & $PY -m uvicorn backend.server:APP --host $HOST --port $PORT --reload
  } else {
    & $PY -m uvicorn backend.server:APP --host $HOST --port $PORT
  }
}

function Cmd-Doctor {
  if (Test-Path -LiteralPath $PY) { msg "Python: $(& $PY --version 2>$null)" } else { msg 'Python: venv not created yet' }
  if (Get-Command ffmpeg -ErrorAction SilentlyContinue) { msg "ffmpeg: $((ffmpeg -version 2>$null | Select-Object -First 1))" } else { msg 'ffmpeg: NOT FOUND' }
  if (Test-Path -LiteralPath $env:VOSK_MODEL_PATH) { msg "Model: OK at $($env:VOSK_MODEL_PATH)" } else { msg "Model: MISSING at $($env:VOSK_MODEL_PATH)" }
  if (Test-Path -LiteralPath (Join-Path $PROJECT_ROOT 'requirements.txt')) { msg 'Deps file: requirements.txt present' }
}

function Cmd-Wait {
  param([string]$WaitHost, [string]$WaitPort, [int]$TimeoutSec = 20)
  if (-not $WaitHost) { $WaitHost = $HOST }
  if (-not $WaitPort) { $WaitPort = $PORT }
  msg "Waiting for http://$WaitHost:$WaitPort/health (timeout ${TimeoutSec}s)"
  $start = Get-Date
  while ($true) {
    try {
      $r = Invoke-WebRequest -Uri "http://$WaitHost:$WaitPort/health" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
      if ($r.StatusCode -ge 200 -and $r.StatusCode -lt 300) { msg 'Server is ready'; return }
    } catch { }
    if ((Get-Date) - $start -gt [TimeSpan]::FromSeconds($TimeoutSec)) { err 'Timed out waiting for server'; exit 1 }
    Start-Sleep -Seconds 1
  }
}

# Entry
$action = if ($args.Count -gt 0) { $args[0] } else { 'serve' }
switch ($action) {
  'help' { usage }
  '-h' { usage }
  '--help' { usage }
  'install' { Cmd-Install }
  'test' { Cmd-Test }
  'serve' { $hostArg = if ($args.Count -ge 2) { $args[1] } else { $null }; $portArg = if ($args.Count -ge 3) { $args[2] } else { $null }; Cmd-Serve -HostArg $hostArg -PortArg $portArg }
  'doctor' { Cmd-Doctor }
  'wait' { $h = if ($args.Count -ge 2) { $args[1] } else { $null }; $p = if ($args.Count -ge 3) { $args[2] } else { $null }; $t = if ($args.Count -ge 4) { [int]$args[3] } else { 20 }; Cmd-Wait -WaitHost $h -WaitPort $p -TimeoutSec $t }
  Default { err "Unknown command: $action"; usage; exit 1 }
}
