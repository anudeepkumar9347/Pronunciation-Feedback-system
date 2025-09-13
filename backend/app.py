from __future__ import annotations

import io
import json
import os
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydub import AudioSegment
from vosk import Model, KaldiRecognizer  # type: ignore


# ---------- Phoneme utils (CMUdict + fallback) ----------
try:
    import nltk
    from nltk.corpus import cmudict  # type: ignore
except Exception:
    nltk = None
    cmudict = None  # type: ignore

_SIMPLE_G2P = {
    'a': ['AH'], 'b': ['B'], 'c': ['K'], 'd': ['D'], 'e': ['EH'], 'f': ['F'], 'g': ['G'],
    'h': ['HH'], 'i': ['IH'], 'j': ['JH'], 'k': ['K'], 'l': ['L'], 'm': ['M'], 'n': ['N'],
    'o': ['AO'], 'p': ['P'], 'q': ['K'], 'r': ['R'], 's': ['S'], 't': ['T'], 'u': ['UH'],
    'v': ['V'], 'w': ['W'], 'x': ['K', 'S'], 'y': ['Y'], 'z': ['Z']
}

class PhonemeUtils:
    def __init__(self) -> None:
        self._cmu: Dict[str, List[List[str]]] | None = None
        self._ensure_cmudict()

    def _ensure_cmudict(self) -> None:
        if nltk is None:
            return
        try:
            nltk.data.find('corpora/cmudict')
        except LookupError:
            nltk.download('cmudict', quiet=True)
        try:
            self._cmu = cmudict.dict()  # type: ignore[attr-defined]
        except Exception:
            self._cmu = None

    @staticmethod
    def strip_stress(self_or_p, phoneme: str | None = None):
        # Backwards compat for accidental calls
        p = self_or_p if isinstance(self_or_p, str) else phoneme
        if not p:
            return ''
        return p[:-1] if p[-1].isdigit() else p

    def word_to_phonemes(self, word: str) -> List[str]:
        w = word.lower()
        if self._cmu and w in self._cmu:
            seq = self._cmu[w][0]
            return [self.strip_stress(p) for p in seq]
        phones: List[str] = []
        for ch in w:
            phones.extend(_SIMPLE_G2P.get(ch, []))
        return phones

    def text_to_phonemes(self, text: str) -> List[str]:
        tokens = [t for t in ''.join(ch.lower() if ch.isalpha() or ch.isspace() else ' ' for ch in text).split() if t]
        out: List[str] = []
        for t in tokens:
            out.extend(self.word_to_phonemes(t))
        return out


# ---------- Alignment and feedback ----------
@dataclass
class AlignmentResult:
    score: float
    ref: List[str]
    hyp: List[str]
    ops: List[Tuple[str, str | None, str | None]]

def _edit_distance_ops(ref: List[str], hyp: List[str]) -> List[Tuple[str, str | None, str | None]]:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    i, j = n, m
    ops: List[Tuple[str, str | None, str | None]] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                ops.append(("=", ref[i - 1], hyp[j - 1]))
            else:
                ops.append(("~", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("-", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("+", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def align_phonemes(ref: List[str], hyp: List[str]) -> AlignmentResult:
    ops = _edit_distance_ops(ref, hyp)
    matches = sum(1 for op, _, _ in ops if op == "=")
    score = matches / max(1, len(ref))
    return AlignmentResult(score=float(score), ref=ref, hyp=hyp, ops=ops)


def summarize_alignment(result_or_ops: Union[AlignmentResult, List[Tuple[str, str | None, str | None]]]) -> str:
    ops: List[Tuple[str, str | None, str | None]]
    if isinstance(result_or_ops, AlignmentResult):
        ops = result_or_ops.ops
    elif isinstance(result_or_ops, list):
        ops = result_or_ops
    else:
        # Fallback for unexpected input types
        return ""
    parts: List[str] = []
    for op, r, h in ops:
        if op == "=":
            parts.append(f" {r} ")
        elif op == "~":
            parts.append(f"[{r}->{h}]")
        elif op == "+":
            parts.append(f"(+{h})")
        else:
            parts.append(f"(-{r})")
    return " ".join(parts)


_TIPS: Dict[Tuple[str, str], str] = {
    ("IH", "IY"): "Relax the tongue a bit; 'IH' is shorter than 'IY'.",
    ("IY", "IH"): "Smile and lengthen slightly; 'IY' is longer than 'IH'.",
    ("AE", "EH"): "Open the jaw more for 'AE' (as in 'cat').",
    ("EH", "AE"): "Close the jaw slightly for 'EH' (as in 'bed').",
    ("AA", "AO"): "Round lips more for 'AO' (as in 'caught').",
    ("S", "Z"): "Voice the 'Z' by vibrating vocal cords.",
    ("Z", "S"): "Devoice to 'S' by stopping vocal cord vibration.",
    ("T", "D"): "'D' is voiced; add vibration.",
    ("D", "T"): "'T' is voiceless; reduce vibration.",
    ("R", "L"): "For 'R', curl the tongue slightly back, don't touch the alveolar ridge.",
    ("L", "R"): "For 'L', touch the tongue tip to the alveolar ridge.",
}


def tips_for_alignment(ops: List[Tuple[str, str | None, str | None]]) -> List[str]:
    tips: List[str] = []
    for op, r, h in ops:
        if op == "~" and r and h:
            tips.append(_TIPS.get((r, h), f"Consider distinction: {r} vs {h}."))
        elif op == "-" and r:
            tips.append(f"You may have missed {r}; try emphasizing it.")
        elif op == "+" and h:
            tips.append(f"Extra sound {h}; try reducing insertions.")
    # de-dupe
    seen = set(); out = []
    for t in tips:
        if t not in seen:
            seen.add(t); out.append(t)
    return out


# ---------- Audio decode (pydub) ----------

def decode_to_mono16k(data: bytes, mime: str | None) -> Tuple[int, np.ndarray]:
    fileobj = io.BytesIO(data)
    if mime == 'audio/wav' or (mime is None and data[:4] == b'RIFF'):
        seg = AudioSegment.from_wav(fileobj)
    elif mime == 'audio/mpeg':
        if shutil.which('ffmpeg') is None:
            raise RuntimeError("ffmpeg is required to decode MP3. Install it (e.g., apt install ffmpeg) or upload WAV.")
        seg = AudioSegment.from_mp3(fileobj)
    else:
        # Likely webm/ogg/others -> requires ffmpeg
        if shutil.which('ffmpeg') is None:
            raise RuntimeError("ffmpeg is required to decode this audio format (e.g., WEBM/OGG/MP3). Install ffmpeg or upload WAV.")
        seg = AudioSegment.from_file(fileobj)
    seg = seg.set_channels(1).set_frame_rate(16000)
    samples = np.array(seg.get_array_of_samples()).astype(np.float32)
    if seg.sample_width == 2:
        samples /= 32768.0
    elif seg.sample_width == 1:
        samples = (samples - 128.0) / 128.0
    else:
        maxv = np.max(np.abs(samples)) or 1.0
        samples /= maxv
    return 16000, samples


# ---------- Batch ASR (Vosk) ----------

def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample float32 audio to 16 kHz and return int16 PCM.

    Expects `audio` in float32 range [-1.0, 1.0]. We resample with linear
    interpolation when needed, then scale and clip to 16-bit PCM.
    """
    # Ensure float32 for math
    audio_f32 = audio.astype(np.float32, copy=False)
    if sr != 16000:
        ratio = 16000 / float(sr)
        x_old = np.arange(len(audio_f32), dtype=np.float32)
        x_new = np.arange(0, len(audio_f32), 1.0 / ratio, dtype=np.float32)
        audio_f32 = np.interp(x_new, x_old, audio_f32).astype(np.float32, copy=False)
    # Scale to int16 range
    audio_f32 = np.clip(audio_f32, -1.0, 1.0)
    audio_i16 = (audio_f32 * 32767.0).astype(np.int16)
    return audio_i16


@dataclass
class BatchASRConfig:
    model_path: str


class BatchASR:
    def __init__(self, cfg: BatchASRConfig) -> None:
        self.cfg = cfg
        self._model: Model | None = None

    def _ensure_model(self):
        if self._model is None:
            self._model = Model(self.cfg.model_path)

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        if audio.ndim > 1:
            audio = audio[:, 0]
        audio = audio.astype(np.float32)
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        audio16 = _resample_to_16k(audio, sample_rate)
        self._ensure_model()
        assert self._model is not None
        rec = KaldiRecognizer(self._model, 16000)
        rec.SetWords(True)
        block = 4000
        for i in range(0, len(audio16), block):
            chunk = audio16[i:i+block].tobytes()
            rec.AcceptWaveform(chunk)
        return json.loads(rec.FinalResult())


# ---------- FastAPI app ----------
APP = FastAPI(title="Pronunciation Feedback API")

MODEL_PATH = os.environ.get("VOSK_MODEL_PATH", "./vosk-model-small-en-us-0.15")
PH = PhonemeUtils()
ASR = BatchASR(BatchASRConfig(model_path=MODEL_PATH))

FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.isdir(FRONTEND_DIR):
    APP.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="app")


@APP.get("/")
async def root():
    return RedirectResponse(url="/app")


@APP.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_path": MODEL_PATH,
        "ffmpeg": shutil.which('ffmpeg') is not None,
    }


@APP.post("/analyze")
async def analyze(target: str = Form(...), audio: UploadFile = File(...)):
    try:
        raw = await audio.read()
        sr, samples = decode_to_mono16k(raw, audio.content_type)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Audio decode failed: {e}")
    try:
        res = ASR.transcribe(samples, sr)
        hyp_text = (res.get('text') or '').strip()
        target_phones = PH.text_to_phonemes(target)
        hyp_phones = PH.text_to_phonemes(hyp_text)
        result = align_phonemes(target_phones, hyp_phones)
        summary = summarize_alignment(result)
        tips = tips_for_alignment(result.ops)
        return JSONResponse({
            "transcript": hyp_text,
            "score": result.score,
            "alignment": summary,
            "tips": tips,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")
