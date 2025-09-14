# Pronunciation Feedback System (Web)

A clean backend + frontend: upload an audio file (MP3/WAV/WEBM), get feedback with transcript, phoneme alignment score, differences, and tips.

## Features
- Backend API (FastAPI) with offline ASR (Vosk)
- Static web frontend (vanilla HTML/CSS/JS)
- CMUdict-based phoneme sequences with naive fallback for OOV words
- Alignment-based scoring and human-friendly tips
- Unit tests for core logic

## Requirements
- Python 3.9+
- ffmpeg installed (required by pydub for mp3/webm)
- A Vosk English model: https://alphacephei.com/vosk/models
  - Recommended: `vosk-model-small-en-us-0.15`

## Install
```bash
pip install -r requirements.txt
```

Download and unpack a Vosk English model.
```bash
wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip vosk-model-small-en-us-0.15.zip
```

Export the model path for the server (or ensure the default folder exists):
```bash
export VOSK_MODEL_PATH=./vosk-model-small-en-us-0.15
```

## Run
Start the API server (serves frontend at /app):
```bash
uvicorn backend.server:APP --host 0.0.0.0 --port 7860 --reload
```

Open http://localhost:7860/app

Windows (PowerShell) helper:
```powershell
# From repo root
./run.ps1 install     # create venv + install deps
./run.ps1 serve       # start server (defaults to http://127.0.0.1:7860/app)
# Optional overrides
$env:PORT=7999; ./run.ps1 serve
$env:HOST='0.0.0.0'; ./run.ps1 serve
```

## API
- POST /analyze (multipart)
  - form fields: `target` (str), `audio` (file)
  - returns: { transcript, score, alignment, tips }

## Tests
```bash
pytest -q
```

## Notes
- This tool uses dictionary-based phonemes for feedback, not acoustic phoneme recognition.
- If you get mp3 decoding errors, install ffmpeg.

## License
MIT
