const form = document.getElementById('form');
const targetEl = document.getElementById('target');
const audioEl = document.getElementById('audio');
const fileInfo = document.getElementById('fileInfo');
const previewWrap = document.getElementById('previewWrap');
const audioPreview = document.getElementById('audioPreview');
const formatNote = document.getElementById('formatNote');
const analyzeBtn = document.getElementById('analyzeBtn');
const analyzeStatus = document.getElementById('analyzeStatus');
const resultWrap = document.getElementById('result');
const transcriptEl = document.getElementById('transcript');
const scoreEl = document.getElementById('score');
const alignmentEl = document.getElementById('alignment');
const tipsEl = document.getElementById('tips');
const transcriptWords = document.getElementById('transcriptWords');
const phonemeOpsEl = document.getElementById('phonemeOps');
const tipsRichEl = document.getElementById('tipsRich');
const recStartBtn = document.getElementById('recStart');
const recStopBtn = document.getElementById('recStop');
const recStatus = document.getElementById('recStatus');
const recFormatSel = document.getElementById('recFormat');

let mediaRecorder = null;
let recordedChunks = [];
let recordedMime = null; // actual mime from MediaRecorder or 'audio/wav' for WAV path
let recordedBlobUrl = null;
// WAV recording (Web Audio API) state
let wavCtx = null;           // AudioContext
let wavProcessor = null;     // { stream, src, processor }
let wavBuffers = [];         // Float32Array chunks

function resetPreview() {
  if (recordedBlobUrl) {
    URL.revokeObjectURL(recordedBlobUrl);
    recordedBlobUrl = null;
  }
  audioPreview.src = '';
  previewWrap.classList.add('hidden');
  formatNote.textContent = '';
}

function showBlobPreview(blob) {
  resetPreview();
  recordedBlobUrl = URL.createObjectURL(blob);
  audioPreview.src = recordedBlobUrl;
  previewWrap.classList.remove('hidden');
}

recStartBtn.addEventListener('click', async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    const choice = recFormatSel ? recFormatSel.value : 'webm';
    if (choice === 'wav') {
      // Web Audio API path for WAV capture at 16kHz mono
      wavCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      const src = wavCtx.createMediaStreamSource(stream);
      const processor = wavCtx.createScriptProcessor(4096, 1, 1);
      wavBuffers = [];
      processor.onaudioprocess = (e) => {
        const ch = e.inputBuffer.getChannelData(0);
        wavBuffers.push(new Float32Array(ch));
      };
      src.connect(processor);
      processor.connect(wavCtx.destination);
      wavProcessor = { stream, src, processor };
      recordedMime = 'audio/wav';
      recStatus.textContent = 'Recording… (WAV)';
      recStatus.classList.add('active');
    } else {
      // Prefer an Opus in WebM/OGG mime; fall back to default if not supported
      const preferredTypes = [
        'audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/ogg'
      ];
      let mimeType = '';
      for (const t of preferredTypes) {
        if (window.MediaRecorder && MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(t)) { mimeType = t; break; }
      }
      mediaRecorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      recordedMime = mediaRecorder.mimeType || mimeType || 'audio/webm';
      mediaRecorder.ondataavailable = e => { if (e.data.size > 0) recordedChunks.push(e.data); };
      mediaRecorder.onstop = () => {
        recStatus.textContent = 'Idle';
        recStatus.classList.remove('active');
        if (recordedChunks.length > 0) {
          const blob = new Blob(recordedChunks, { type: recordedMime });
          showBlobPreview(blob);
          if (!/^audio\/wav/.test(recordedMime)) {
            formatNote.textContent = 'Note: recorded format is ' + recordedMime + '. Server requires ffmpeg to decode non-WAV formats.';
          }
        }
      };
      mediaRecorder.start();
      recStatus.textContent = 'Recording…';
      recStatus.classList.add('active');
    }
    recStartBtn.disabled = true;
    recStopBtn.disabled = false;
  } catch (err) {
    alert('Microphone access denied or unsupported: ' + err);
  }
});

recStopBtn.addEventListener('click', async () => {
  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    mediaRecorder.stop();
    mediaRecorder.stream.getTracks().forEach(t => t.stop());
  }
  if (wavProcessor) {
    try { wavProcessor.src.disconnect(); wavProcessor.processor.disconnect(); } catch {}
    const stream = wavProcessor.stream;
    stream.getTracks().forEach(t => t.stop());
    // Build WAV Blob from captured float buffers (16kHz mono)
    const wavBlob = buildWavFromFloat32(wavBuffers, 16000);
    showBlobPreview(wavBlob);
    recordedChunks = [wavBlob];
    recordedMime = 'audio/wav';
    try { await wavCtx.close(); } catch {}
    wavCtx = null; wavProcessor = null; wavBuffers = [];
    recStatus.textContent = 'Idle';
    recStatus.classList.remove('active');
  }
  recStartBtn.disabled = false;
  recStopBtn.disabled = true;
});

function interleaveFloat32(buffers) {
  if (!buffers || !buffers.length) return new Float32Array();
  const total = buffers.reduce((a,b)=>a + b.length, 0);
  const out = new Float32Array(total);
  let off = 0;
  for (const b of buffers) { out.set(b, off); off += b.length; }
  return out;
}

function floatTo16BitPCM(float32) {
  const len = float32.length;
  const out = new DataView(new ArrayBuffer(len * 2));
  let offset = 0;
  for (let i=0;i<len;i++) {
    let s = Math.max(-1, Math.min(1, float32[i]));
    out.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    offset += 2;
  }
  return out.buffer;
}

function encodeWavPCM16(float32, sampleRate) {
  const pcm = floatTo16BitPCM(float32);
  const buffer = new ArrayBuffer(44 + pcm.byteLength);
  const view = new DataView(buffer);
  function writeString(off, str) { for (let i=0;i<str.length;i++) view.setUint8(off+i, str.charCodeAt(i)); }
  let off = 0;
  writeString(off, 'RIFF'); off += 4;
  view.setUint32(off, 36 + pcm.byteLength, true); off += 4;
  writeString(off, 'WAVE'); off += 4;
  writeString(off, 'fmt '); off += 4;
  view.setUint32(off, 16, true); off += 4; // PCM chunk size
  view.setUint16(off, 1, true); off += 2; // PCM
  view.setUint16(off, 1, true); off += 2; // mono
  view.setUint32(off, sampleRate, true); off += 4;
  view.setUint32(off, sampleRate * 2, true); off += 4; // byte rate (mono 16-bit)
  view.setUint16(off, 2, true); off += 2; // block align
  view.setUint16(off, 16, true); off += 2; // bits per sample
  writeString(off, 'data'); off += 4;
  view.setUint32(off, pcm.byteLength, true); off += 4;
  new Uint8Array(buffer, 44).set(new Uint8Array(pcm));
  return new Blob([buffer], { type: 'audio/wav' });
}

function buildWavFromFloat32(buffers, sampleRate) {
  const mono = interleaveFloat32(buffers);
  return encodeWavPCM16(mono, sampleRate);
}

audioEl.addEventListener('change', () => {
  resetPreview();
  if (audioEl.files && audioEl.files[0]) {
    fileInfo.textContent = `Selected: ${audioEl.files[0].name} (${audioEl.files[0].type || 'unknown type'})`;
    showBlobPreview(audioEl.files[0]);
    if (!/^audio\/wav/.test(audioEl.files[0].type)) {
      formatNote.textContent = 'Tip: WAV uploads work without ffmpeg; MP3/WEBM require ffmpeg on the server.';
    }
  } else {
    fileInfo.textContent = '';
  }
});

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const fd = new FormData();
  fd.append('target', targetEl.value);

  if (audioEl.files && audioEl.files.length > 0) {
    fd.append('audio', audioEl.files[0]);
  } else if (recordedChunks.length > 0) {
    const blob = (recordedChunks.length === 1 && recordedChunks[0] instanceof Blob)
      ? recordedChunks[0]
      : new Blob(recordedChunks, { type: recordedMime || 'audio/webm' });
    // Derive extension from mime
    let ext = 'webm';
    if (/wav/.test(blob.type)) ext = 'wav';
    else if (/ogg/.test(blob.type)) ext = 'ogg';
    else if (/mpeg|mp3/.test(blob.type)) ext = 'mp3';
    fd.append('audio', blob, `recording.${ext}`);
  } else {
    alert('Please upload or record audio');
    return;
  }

  // UX: disable controls during analysis
  analyzeBtn.disabled = true;
  analyzeStatus.classList.remove('hidden');
  recStartBtn.disabled = true;
  recStopBtn.disabled = true;
  audioEl.disabled = true;
  targetEl.disabled = true;
  // Skeletons
  alignmentEl.textContent = '';
  transcriptEl.textContent = '';
  scoreEl.textContent = '';
  tipsEl.innerHTML = '';
  if (transcriptWords) transcriptWords.innerHTML = '';
  if (phonemeOpsEl) phonemeOpsEl.innerHTML = '';
  if (tipsRichEl) tipsRichEl.innerHTML = '';
  const skel = document.createElement('div'); skel.className = 'skeleton block'; skel.style.width = '60%'; skel.style.marginTop = '.5rem';
  if (transcriptWords) transcriptWords.appendChild(skel.cloneNode());
  if (phonemeOpsEl) phonemeOpsEl.appendChild(skel.cloneNode());
  let res;
  try {
    res = await fetch('/analyze', { method: 'POST', body: fd });
  } catch (err) {
    alert('Network error: ' + err);
    return;
  } finally {
    analyzeBtn.disabled = false;
    analyzeStatus.classList.add('hidden');
    recStartBtn.disabled = false;
    recStopBtn.disabled = true;
    audioEl.disabled = false;
    targetEl.disabled = false;
  }
  if (!res.ok) {
    const msg = await res.text();
    // Highlight common server-side decode issue (missing ffmpeg)
    if (/ffmpeg is required/i.test(msg)) {
      alert('Analysis failed: server needs ffmpeg to decode this audio. Try uploading a WAV or install ffmpeg on the server.\n\nDetails: ' + msg);
    } else {
      alert('Analysis failed: ' + msg);
    }
    return;
  }
  const data = await res.json();
  transcriptEl.textContent = data.transcript || '';
  scoreEl.textContent = (data.score ?? 0).toFixed(2);
  alignmentEl.textContent = data.alignment || '';
  tipsEl.innerHTML = '';
  if (transcriptWords) transcriptWords.innerHTML = '';
  if (phonemeOpsEl) phonemeOpsEl.innerHTML = '';
  if (tipsRichEl) tipsRichEl.innerHTML = '';
  if (Array.isArray(data.tips) && data.tips.length) {
    data.tips.forEach(t => {
      const li = document.createElement('li');
      li.textContent = t;
      tipsEl.appendChild(li);
    });
  } else {
    const li = document.createElement('li');
    li.textContent = 'No issues detected. Nice!';
    tipsEl.appendChild(li);
  }
  resultWrap.classList.remove('hidden');

  // Render words with mismatch highlighting
  if (Array.isArray(data.words) && transcriptWords) {
    data.words.forEach(w => {
      const span = document.createElement('span');
      span.className = 'word' + (w.mismatch ? ' bad' : '');
      span.textContent = w.word;
      const t = document.createElement('span'); t.className = 'time';
      const dur = Math.max(0, (w.end ?? 0) - (w.start ?? 0));
      t.textContent = ` ${dur.toFixed(2)}s`;
      span.appendChild(t);
      transcriptWords.appendChild(span);
    });
  }

  // Render per-phoneme ops
  if (Array.isArray(data.phoneme_ops) && phonemeOpsEl) {
    data.phoneme_ops.forEach(op => {
      const div = document.createElement('span');
      let cls = 'ph ';
      if (op.op === '=') cls += 'eq';
      else if (op.op === '~') cls += 'sub';
      else if (op.op === '-') cls += 'del';
      else cls += 'ins';
      div.className = cls;
      const label = op.op === '=' ? (op.hyp || op.ref) : `${op.ref || ''}${op.op}${op.hyp || ''}`;
      div.textContent = label;
      if (op.start != null && op.end != null) {
        const t = document.createElement('span'); t.className = 't';
        t.textContent = ` (${(op.start).toFixed(2)}–${(op.end).toFixed(2)}s)`;
        div.appendChild(t);
      }
      phonemeOpsEl.appendChild(div);
    });
  }

  // Render rich tips
  if (Array.isArray(data.tips_rich) && tipsRichEl) {
    data.tips_rich.forEach(tr => {
      const card = document.createElement('div'); card.className = 'tip-card';
      const h = document.createElement('h4'); h.textContent = tr.text || 'Tip'; card.appendChild(h);
      if (Array.isArray(tr.examples) && tr.examples.length) {
        const ex = document.createElement('div'); ex.className = 'examples';
        ex.textContent = 'Examples: ' + tr.examples.join(', ');
        card.appendChild(ex);
      }
      if (tr.demo) {
        const a = document.createElement('a'); a.href = tr.demo; a.target = '_blank'; a.rel = 'noreferrer';
        a.textContent = 'Watch short demo'; card.appendChild(a);
      }
      tipsRichEl.appendChild(card);
    });
  }
});

// Drag-and-drop upload
const dropZone = document.getElementById('dropZone');
if (dropZone) {
  const prevent = e => { e.preventDefault(); e.stopPropagation(); };
  ['dragenter','dragover','dragleave','drop'].forEach(ev => dropZone.addEventListener(ev, prevent));
  dropZone.addEventListener('dragover', () => dropZone.classList.add('hover'));
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('hover'));
  dropZone.addEventListener('drop', (e) => {
    dropZone.classList.remove('hover');
    const files = e.dataTransfer.files;
    if (files && files[0]) {
      audioEl.files = files;
      audioEl.dispatchEvent(new Event('change'));
    }
  });
}
