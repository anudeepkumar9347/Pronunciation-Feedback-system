#!/usr/bin/env bash
set -euo pipefail

# Simple runner for setup, tests, and server
# Usage:
#   ./run.sh help           # show usage
#   ./run.sh install        # create venv and install deps
#   ./run.sh test           # run pytest
#   ./run.sh serve                # start server (default)
#   ./run.sh serve 0.0.0.0 7999   # start on given HOST and PORT
#   PORT=7999 ./run.sh serve      # override port via env
#   HOST=0.0.0.0 ./run.sh serve   # override host via env
#   VOSK_MODEL_PATH=./vosk-model-small-en-us-0.15 ./run.sh serve

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$PROJECT_ROOT/.venv"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
PORT="${PORT:-7860}"
HOST="${HOST:-127.0.0.1}"
RELOAD="${RELOAD:-1}"
OPEN_BROWSER="${OPEN_BROWSER:-0}"
MODEL_DIR_DEFAULT="$PROJECT_ROOT/vosk-model-small-en-us-0.15"
VOSK_MODEL_PATH="${VOSK_MODEL_PATH:-$MODEL_DIR_DEFAULT}"

msg() { echo -e "[run.sh] $*"; }
err() { echo -e "[run.sh][error] $*" >&2; }

usage() {
  cat <<USAGE
Pronunciation Feedback System runner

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
USAGE
}

ensure_venv() {
  if [[ ! -d "$VENV" ]]; then
    msg "Creating virtual environment at $VENV"
    python3 -m venv "$VENV"
  fi
}

ensure_deps() {
  if [[ "${SKIP_INSTALL:-0}" == "1" ]]; then
    msg "Skipping dependency install (SKIP_INSTALL=1)"
    return
  fi
  msg "Installing dependencies"
  "$PIP" install -U pip >/dev/null
  "$PIP" install -r "$PROJECT_ROOT/requirements.txt"
}

ensure_ffmpeg() {
  if ! command -v ffmpeg >/dev/null 2>&1; then
    msg "Warning: ffmpeg not found. MP3/WEBM decoding may fail. Install ffmpeg via your package manager."
  fi
}

ensure_model() {
  if [[ -d "$VOSK_MODEL_PATH" ]]; then
    return
  fi
  msg "Vosk model not found at $VOSK_MODEL_PATH"
  local ZIP_URL="https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
  local ZIP_PATH="$PROJECT_ROOT/vosk-model-small-en-us-0.15.zip"
  if command -v wget >/dev/null 2>&1; then
    msg "Downloading Vosk model (small en-us) ..."
    wget -q -O "$ZIP_PATH" "$ZIP_URL" || { err "Download failed"; return; }
    msg "Unzipping model ..."
    unzip -q -o "$ZIP_PATH" -d "$PROJECT_ROOT" || { err "Unzip failed"; return; }
    msg "Model ready at $MODEL_DIR_DEFAULT"
    VOSK_MODEL_PATH="$MODEL_DIR_DEFAULT"
  else
    msg "wget not found. Please download manually from: $ZIP_URL"
    msg "Then unzip into: $PROJECT_ROOT and set VOSK_MODEL_PATH accordingly."
  fi
}

cmd_install() {
  ensure_venv
  ensure_deps
  ensure_ffmpeg
  ensure_model || true
  msg "Install complete."
}

cmd_test() {
  ensure_venv
  ensure_deps
  msg "Running tests"
  "$PY" -m pytest -q
}

cmd_serve() {
  # allow positional overrides: ./run.sh serve [HOST] [PORT]
  local host_arg="${1:-}"
  local port_arg="${2:-}"
  if [[ -n "$host_arg" ]]; then HOST="$host_arg"; fi
  if [[ -n "$port_arg" ]]; then PORT="$port_arg"; fi
  ensure_venv
  ensure_deps
  ensure_ffmpeg
  ensure_model || true
  export VOSK_MODEL_PATH
  LOCAL_LINK="http://localhost:$PORT/app"
  msg "Starting server at http://$HOST:$PORT"
  msg "Website:     $LOCAL_LINK"
  msg "- API health: http://$HOST:$PORT/health"
  # Optionally open the browser on Linux/macOS
  if [[ "$OPEN_BROWSER" == "1" ]]; then
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$LOCAL_LINK" >/dev/null 2>&1 || true
    elif command -v open >/dev/null 2>&1; then
      open "$LOCAL_LINK" >/dev/null 2>&1 || true
    else
      "$PY" - <<'PY'
import webbrowser
webbrowser.open("REPLACE_LINK")
PY
    fi
  fi
  msg "- Model path: $VOSK_MODEL_PATH"
  if [[ "$RELOAD" == "1" ]]; then
    exec "$PY" -m uvicorn backend.server:APP --host "$HOST" --port "$PORT" --reload
  else
    exec "$PY" -m uvicorn backend.server:APP --host "$HOST" --port "$PORT"
  fi
}

cmd_doctor() {
  msg "Python: $("$PY" --version 2>/dev/null || echo 'venv not created yet')"
  if command -v ffmpeg >/dev/null 2>&1; then
    msg "ffmpeg: $(ffmpeg -version 2>/dev/null | head -n1)"
  else
    msg "ffmpeg: NOT FOUND"
  fi
  if [[ -d "$VOSK_MODEL_PATH" ]]; then
    msg "Model: OK at $VOSK_MODEL_PATH"
  else
    msg "Model: MISSING at $VOSK_MODEL_PATH"
  fi
  if [[ -f "$PROJECT_ROOT/requirements.txt" ]]; then
    msg "Deps file: requirements.txt present"
  fi
}

ACTION="${1:-serve}"
case "$ACTION" in
  help|-h|--help) usage ;;
  install)        cmd_install ;;
  test)           cmd_test ;;
  serve)          shift || true; cmd_serve "$@" ;;
  doctor)         cmd_doctor ;;
  wait)
    shift || true
    local_host="${1:-$HOST}"; shift || true
    local_port="${1:-$PORT}"; shift || true
    timeout="${1:-20}"
    msg "Waiting for http://$local_host:$local_port/health (timeout ${timeout}s)"
    start_ts=$(date +%s)
    while true; do
      if curl -fsS "http://$local_host:$local_port/health" >/dev/null 2>&1; then
        msg "Server is ready"
        exit 0
      fi
      now=$(date +%s)
      if (( now - start_ts >= timeout )); then
        err "Timed out waiting for server"
        exit 1
      fi
      sleep 1
    done
    ;;
  *)              err "Unknown command: $ACTION"; usage; exit 1 ;;
esac
