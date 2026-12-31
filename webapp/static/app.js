'use strict';

// Squad Transcript — page logic: upload/poll a clip, render the speaker-colored transcript and keep it
// in sync with the <video>/<audio> player. No dependencies, no build step.

const PALETTE = ['#4ea1ff', '#ff8a4c', '#3ddc99', '#e879f9', '#facc15', '#22d3ee', '#fb7185', '#a78bfa', '#f472b6', '#84cc16'];
const LANG_NAMES = {
  en: 'English', mn: 'Mongolian', ru: 'Russian', zh: 'Chinese', ja: 'Japanese', ko: 'Korean',
  de: 'German', fr: 'French', es: 'Spanish', it: 'Italian', pt: 'Portuguese', tr: 'Turkish', kk: 'Kazakh',
};

const $ = (sel) => document.querySelector(sel);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const state = {
  phase: 'idle',
  jobId: null,
  upload: null,
  pollToken: 0,
  result: null,
  names: {},          // speaker index -> current display name
  colors: {},         // speaker index -> hex color
  muted: new Set(),   // speaker indices dimmed in the transcript
  follow: true,
  player: null,
  turnEls: [],        // turn index -> element
  turnWords: [],      // turn index -> [{el, start, end}]
  activeTurn: -1,
  activeWordEl: null,
  rafId: 0,
  toastTimer: 0,
};

// ---------------------------------------------------------------------------------------------------------------
// Small formatters
// ---------------------------------------------------------------------------------------------------------------

function pad(n, w) { return String(n).padStart(w, '0'); }

function fmtClock(t) {
  t = Math.max(0, t || 0);
  const m = Math.floor(t / 60), s = Math.floor(t % 60);
  return `${m}:${pad(s, 2)}`;
}

function fmtDur(s) {
  s = Math.max(0, s || 0);
  if (s < 60) return `${s.toFixed(1)}s`;
  return `${Math.floor(s / 60)}m ${pad(Math.round(s % 60), 2)}s`;
}

function fmtSrt(t) {
  const ms = Math.max(0, Math.round(t * 1000));
  return `${pad(Math.floor(ms / 3600000), 2)}:${pad(Math.floor(ms / 60000) % 60, 2)}:${pad(Math.floor(ms / 1000) % 60, 2)},${pad(ms % 1000, 3)}`;
}
function fmtVtt(t) { return fmtSrt(t).replace(',', '.'); }

function hexToRgba(hex, alpha) {
  let h = String(hex || '#8fa1bd').replace('#', '');
  if (h.length === 3) h = h.split('').map((c) => c + c).join('');
  const n = parseInt(h, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

function langLabel(code) {
  if (!code) return 'Unknown language';
  return LANG_NAMES[code] || code.toUpperCase();
}

function speakerName(spk) {
  if (spk == null) return '';
  return state.names[spk] || `Speaker ${spk + 1}`;
}

function toast(msg) {
  const el = $('#toast');
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { el.hidden = true; }, 1900);
}

// ---------------------------------------------------------------------------------------------------------------
// Phase switching
// ---------------------------------------------------------------------------------------------------------------

function setPhase(phase) {
  state.phase = phase;
  $('#dropSection').hidden = phase !== 'idle';
  $('#statusSection').hidden = phase !== 'working';
  $('#errorSection').hidden = phase !== 'error';
  $('#resultSection').hidden = phase !== 'result';
  $('#newClipBtn').textContent = phase === 'working' ? 'Cancel clip' : 'Delete & start over';
  $('#newClipBtn').hidden = phase === 'idle';
  $('.follow-toggle').hidden = phase !== 'result';
}

function showStatus(title, sub, progress) {
  $('#statusTitle').textContent = title;
  $('#statusSub').textContent = sub || '';
  const bar = $('#progress'), fill = $('#progressBar');
  if (typeof progress === 'number') {
    bar.classList.remove('indeterminate');
    fill.style.width = `${Math.max(3, Math.min(100, progress * 100))}%`;
  } else {
    bar.classList.add('indeterminate');
    fill.style.width = '';
  }
}

function showError(message) {
  stopPlayback();
  $('#errorText').textContent = message || 'Something went wrong.';
  state.pollToken++;
  setPhase('error');
}

// ---------------------------------------------------------------------------------------------------------------
// Upload / job polling
// ---------------------------------------------------------------------------------------------------------------

function uploadFile(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    state.upload = xhr;
    xhr.onabort = () => reject(new Error('Upload cancelled'));
    xhr.onloadend = () => { if (state.upload === xhr) state.upload = null; };
    xhr.open('POST', '/api/clips');
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));
    xhr.setRequestHeader('X-Choose-Track', '1');
    xhr.setRequestHeader('X-Language', $('#language').value);
    xhr.setRequestHeader('X-Hotwords', encodeURIComponent($('#hotwords').value));
    xhr.setRequestHeader('X-Model', $('#model').value || 'auto');
    xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText || '{}'); } catch { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error(body.error || `Upload failed (HTTP ${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error('Upload failed — is the local server still running?'));
    xhr.send(file);
  });
}

async function deleteClip(id) {
  if (!id) return;
  try {
    const res = await fetch('/api/clips/' + encodeURIComponent(id), {method:'DELETE'});
    if (!res.ok && res.status !== 404) throw new Error();
  } catch { toast('Could not confirm deletion. The server will expire inactive clips.'); }
}

function startClip() {
  // invalidate any in-flight upload/poll from the previous clip
  state.pollToken++;
  if (state.upload) state.upload.abort();
  deleteClip(state.jobId);
  $('#tracks').hidden = true;
  state.jobId = null;
  stopPlayback();
  state.player = null;
  state.result = null;
  state.turnEls = [];
  state.turnWords = [];
  state.muted.clear();
  $('#videoWrap').innerHTML = '';
  $('#transcript').innerHTML = '';
  $('#legend').innerHTML = '';
  setPhase('working');
}

async function handleFiles(files) {
  const file = files && files[0];
  if (!file) return;
  startClip();
  const token = state.pollToken;
  showStatus('Uploading…', file.name, 0);
  try {
    const { id } = await uploadFile(file, (frac) => {
      if (token !== state.pollToken) return;
      showStatus('Uploading…', `${file.name} — ${Math.round(frac * 100)}%`, frac);
    });
    if (token !== state.pollToken) return deleteClip(id);
    state.jobId = id;
    await pollJob(id, token);
  } catch (e) {
    if (token === state.pollToken) showError(e.message || String(e));
  }
}

async function handleDemo() {
  startClip();
  const token = state.pollToken;
  showStatus('Queued…', 'gaming-clip-demo.mp4', null);
  try {
    const res = await fetch('/api/demo', { method: 'POST' });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `Request failed (HTTP ${res.status})`);
    if (token !== state.pollToken) return deleteClip(body.id);
    state.jobId = body.id;
    await pollJob(body.id, token);
  } catch (e) {
    if (token === state.pollToken) showError(e.message || String(e));
  }
}

async function pollJob(id, token) {
  while (token === state.pollToken) {
    let res;
    try {
      res = await fetch(`/api/clips/${encodeURIComponent(id)}`, { cache: 'no-store' });
    } catch {
      throw new Error('Lost connection to the local server. Is it still running?');
    }
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.error || `Server error (HTTP ${res.status})`);
    }
    const job = await res.json();
    if (token !== state.pollToken) return;
    if (job.status === 'select') {
      showStatus('Choose the voice track', job.filename, null);
      const choices = $('#tracks');
      choices.replaceChildren();
      choices.hidden = false;
      job.tracks.forEach((label, index) => {
        const button = document.createElement('button');
        button.className = 'btn ghost';
        button.textContent = label;
        button.onclick = async () => {
          if (token !== state.pollToken) return;
          choices.hidden = true;
          try {
            const response = await fetch(`/api/clips/${id}/track/${index}`, {method:'POST'});
            if (!response.ok) throw new Error('Could not select this track.');
            await pollJob(id, token);
          } catch (error) { if (token === state.pollToken) showError(error.message); }
        };
        choices.append(button);
      });
      return;
    }
    if (job.status === 'done') { showResult(job.result); return; }
    if (job.status === 'error') { showError(job.error || 'Transcription failed.'); return; }
    if (job.status === 'queued') {
      showStatus('Queued…', `${job.filename} — waiting for the clip ahead of it to finish`, null);
    } else {
      const hasPct = typeof job.progress === 'number';
      const pct = hasPct ? ` — ${Math.round(job.progress * 100)}%` : '';
      showStatus(job.stage || 'Working…', `${job.filename}${pct}`, hasPct ? job.progress : null);
    }
    await sleep(300);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Result rendering
// ---------------------------------------------------------------------------------------------------------------

function showResult(result) {
  state.jobId = result.id;
  state.result = result;
  state.names = {};
  state.colors = {};
  state.muted = new Set();
  (result.speakers || []).forEach((s) => {
    state.names[s.index] = `Speaker ${s.index + 1}`;
    state.colors[s.index] = PALETTE[s.index % PALETTE.length];
  });

  setupPlayer(result);
  renderMeta(result);
  renderLegend();
  renderTranscript();
  setPhase('result');
}

function setupPlayer(result) {
  const wrap = $('#videoWrap');
  wrap.innerHTML = '';
  wrap.classList.remove('audio-only', 'no-player');
  let el;
  if (result.has_video) {
    el = document.createElement('video');
    el.playsInline = true;
    el.setAttribute('playsinline', '');
  } else {
    wrap.classList.add('audio-only');
    const badge = document.createElement('div');
    badge.className = 'audio-badge';
    const ic = document.createElement('span'); ic.textContent = '♪';
    const tx = document.createElement('span'); tx.textContent = 'Audio only — no video track in this clip';
    badge.append(ic, tx);
    wrap.appendChild(badge);
    el = document.createElement('audio');
  }
  el.id = 'player';
  el.controls = true;
  el.preload = 'metadata';
  el.src = `/media/${encodeURIComponent(result.id)}`;

  el.addEventListener('timeupdate', syncPlayback);
  el.addEventListener('seeked', syncPlayback);
  el.addEventListener('play', startRaf);
  el.addEventListener('pause', stopRaf);
  el.addEventListener('ended', () => { stopRaf(); syncPlayback(); });
  el.addEventListener('error', () => {
    if (state.player !== el) return;
    stopRaf();
    wrap.classList.remove('audio-only');
    wrap.classList.add('no-player');
    wrap.innerHTML = '<div class="player-fallback">Browser preview isn’t available for this file’s format —<br>the colored transcript still works.</div>';
  });

  state.player = el;
  wrap.appendChild(el);
}

function renderMeta(result) {
  $('#clipName').textContent = result.filename;
  $('#clipName').title = result.filename;
  const modelPill = $('#modelPill');
  if (result.model_label) {
    modelPill.hidden = false;
    modelPill.textContent = result.model_label;
    modelPill.title = `ASR model: ${result.model}`;
  } else {
    modelPill.hidden = true;
  }
  const langPill = $('#langPill');
  langPill.textContent = langLabel(result.lang);
  langPill.title = `Language: ${result.lang || 'unknown'}${result.automatic ? ' (detected automatically)' : ''}`;
  $('#durPill').textContent = fmtDur(result.duration);
  const spkCount = (result.speakers || []).length;
  $('#countPill').textContent = `${result.turns.length} lines · ${result.words} words` + (spkCount ? ` · ${spkCount} speaker${spkCount === 1 ? '' : 's'}` : '');

  const wbox = $('#warnings');
  wbox.innerHTML = '';
  const warnings = result.warnings || [];
  wbox.hidden = warnings.length === 0;
  warnings.forEach((w) => {
    const d = document.createElement('div');
    d.textContent = `⚠ ${w}`;
    wbox.appendChild(d);
  });
}

function renderLegend() {
  const box = $('#legend');
  box.innerHTML = '';
  const r = state.result;
  if (!r.speakers || !r.speakers.length) return;
  r.speakers.forEach((s) => {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'legend-chip';
    chip.dataset.spk = s.index;
    chip.style.setProperty('--spk', state.colors[s.index]);
    chip.title = 'Dim this speaker in the transcript';
    chip.setAttribute('aria-pressed', String(state.muted.has(s.index)));
    const dot = document.createElement('span'); dot.className = 'dot';
    const name = document.createElement('span'); name.className = 'lname'; name.textContent = speakerName(s.index);
    const meta = document.createElement('span'); meta.className = 'lmeta';
    meta.textContent = `${s.turns} line${s.turns === 1 ? '' : 's'} · ${fmtDur(s.seconds)}`;
    chip.append(dot, name, meta);
    if (state.muted.has(s.index)) chip.classList.add('off');
    box.appendChild(chip);
  });
}

function autosizeName(inp) {
  const n = Math.max(8, Math.min(30, inp.value.length + 1.5));
  inp.style.width = `${n}ch`;
}

function renderTranscript() {
  const box = $('#transcript');
  const result = state.result;
  box.innerHTML = '';
  state.turnEls = [];
  state.turnWords = [];
  state.activeTurn = -1;
  state.activeWordEl = null;

  const frag = document.createDocumentFragment();
  result.turns.forEach((turn, i) => {
    const spk = turn.speaker;
    const color = spk == null ? '#8fa1bd' : state.colors[spk];
    const el = document.createElement('div');
    el.className = 'turn';
    el.dataset.i = String(i);
    el.style.setProperty('--spk', color);
    el.style.setProperty('--spk-soft', hexToRgba(color, 0.13));
    el.style.setProperty('--spk-line', hexToRgba(color, 0.42));
    if (spk != null && state.muted.has(spk)) el.classList.add('muted');

    const gutter = document.createElement('div');
    gutter.className = 'turn-gutter';
    const ts = document.createElement('button');
    ts.type = 'button';
    ts.className = 'ts';
    ts.textContent = fmtClock(turn.start);
    ts.title = `Jump to ${fmtClock(turn.start)}`;
    gutter.appendChild(ts);

    const main = document.createElement('div');
    main.className = 'turn-main';
    const head = document.createElement('div');
    head.className = 'turn-head';
    if (spk == null) {
      const nm = document.createElement('span');
      nm.className = 'spk-name static';
      nm.textContent = 'Unknown speaker';
      head.appendChild(nm);
    } else {
      const dot = document.createElement('span');
      dot.className = 'spk-dot';
      const name = document.createElement('input');
      name.type = 'text';
      name.className = 'spk-name';
      name.value = speakerName(spk);
      name.dataset.spk = String(spk);
      name.setAttribute('aria-label', 'Speaker name');
      name.setAttribute('spellcheck', 'false');
      name.autocomplete = 'off';
      head.append(dot, name);
    }

    const text = document.createElement('div');
    text.className = 'turn-text';
    const words = (turn.words && turn.words.length) ? turn.words : [{ text: turn.text, start: turn.start, end: turn.end, join: false }];
    const ws = [];
    words.forEach((w, k) => {
      if (k > 0 && !w.join) text.appendChild(document.createTextNode(' '));
      const span = document.createElement('span');
      span.className = 'w';
      span.textContent = w.text;
      span.dataset.start = String(w.start);
      span.title = `${fmtClock(w.start)} · click to jump`;
      text.appendChild(span);
      ws.push({ el: span, start: w.start, end: w.end });
    });

    const edit = document.createElement('button');
    edit.type = 'button';
    edit.className = 'edit-turn';
    edit.textContent = 'Edit';
    edit.setAttribute('aria-label', 'Edit turn ' + (i + 1));
    edit.onclick = (event) => { event.stopPropagation(); editTurn(i); };
    head.append(edit);
    main.append(head, text);
    el.append(gutter, main);
    frag.appendChild(el);
    state.turnEls.push(el);
    state.turnWords.push(ws);
  });

  box.appendChild(frag);
  box.scrollTop = 0;
  box.querySelectorAll('input.spk-name').forEach(autosizeName);
}

// ---------------------------------------------------------------------------------------------------------------
// Playback sync: active turn, word highlight, auto-scroll, click-to-seek
// ---------------------------------------------------------------------------------------------------------------

function startRaf() {
  stopRaf();
  const tick = () => {
    if (!state.player || state.player.paused) { state.rafId = 0; return; }
    syncPlayback();
    state.rafId = requestAnimationFrame(tick);
  };
  state.rafId = requestAnimationFrame(tick);
}

function stopRaf() {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = 0;
  }
}

function stopPlayback() {
  stopRaf();
  if (state.player) {
    try { state.player.pause(); } catch { /* ignore */ }
    try { state.player.removeAttribute('src'); state.player.load(); } catch { /* ignore */ }
  }
  state.activeTurn = -1;
  state.activeWordEl = null;
}

function scrollTurnIntoView(i) {
  const box = $('#transcript'), el = state.turnEls[i];
  if (!box || !el) return;
  const top = el.offsetTop, bottom = top + el.offsetHeight;
  const viewTop = box.scrollTop, viewBottom = viewTop + box.clientHeight;
  if (top >= viewTop + 16 && bottom <= viewBottom - 16) return; // already fully visible
  const target = Math.max(0, top - box.clientHeight * 0.32);
  box.scrollTo({ top: target, behavior: 'smooth' });
}

function syncPlayback() {
  const p = state.player;
  if (!p || !p.isConnected || !state.result || state.phase !== 'result') return;
  const t = p.currentTime || 0;
  const turns = state.result.turns;

  // which turn is being spoken right now (small tail after the last word so it doesn't flicker off)
  let idx = -1;
  for (let i = 0; i < turns.length; i++) {
    const tr = turns[i];
    if (t + 1e-6 >= tr.start && t <= tr.end + 0.35) idx = i;
    else if (tr.start > t + 0.02) break;
  }
  if (idx !== state.activeTurn) {
    if (state.activeTurn >= 0 && state.turnEls[state.activeTurn]) state.turnEls[state.activeTurn].classList.remove('active');
    state.activeTurn = idx;
    if (idx >= 0 && state.turnEls[idx]) {
      state.turnEls[idx].classList.add('active');
      if (state.follow) scrollTurnIntoView(idx);
    }
  }

  // word highlight: each word stays lit from its start until the next word starts (or its end + a short hold);
  // TinyASR word timestamps mark the onset, so this reads like a karaoke sweep.
  let wordEl = null;
  if (idx >= 0) {
    const ws = state.turnWords[idx] || [];
    // A later onset always wins, including after seeking backwards.
    for (let k = ws.length - 1; k >= 0; k--) {
      if (t + 1e-6 >= ws[k].start) { wordEl = ws[k].el; break; }
    }
  }
  if (wordEl !== state.activeWordEl) {
    if (state.activeWordEl) state.activeWordEl.classList.remove('now');
    state.activeWordEl = wordEl;
    if (wordEl) wordEl.classList.add('now');
  }
}

function seekTo(t) {
  const p = state.player;
  if (p && p.isConnected) {
    try { p.currentTime = Math.max(0, t - 0.05); } catch { /* ignore */ }
    const r = p.play();
    if (r && typeof r.catch === 'function') r.catch(() => { /* autoplay may be blocked; the user can press play */ });
  } else {
    toast('Preview isn’t available for this clip — timestamps are still exact.');
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Export builders
// ---------------------------------------------------------------------------------------------------------------

function baseName() {
  const f = (state.result && state.result.filename) || 'clip';
  return f.replace(/\.[^.\\/]+$/, '') || 'clip';
}

function turnLineText(turn) {
  const nm = speakerName(turn.speaker);
  const text = turn.text.replace(/\s*\n\s*/g, ' ');
  return nm ? `${nm}: ${text}` : text;
}

function cueEnd(i) {
  const turns = state.result.turns, t = turns[i];
  let e = t.end + 0.35;
  if (i + 1 < turns.length) {
    const n = turns[i + 1].start;
    if (n > t.start + 0.1) e = Math.min(e, n - 0.02);
  }
  return Math.max(e, t.start + 0.2, t.end);
}

function buildTxt() {
  return state.result.turns.map((t) => `[${fmtClock(t.start)}] ${turnLineText(t)}`).join('\n') + '\n';
}

function buildSrt() {
  return state.result.turns.map((t, i) =>
    `${i + 1}\n${fmtSrt(t.start)} --> ${fmtSrt(cueEnd(i))}\n${turnLineText(t)}\n`).join('\n');
}

function buildVtt() {
  const out = ['WEBVTT', ''];
  state.result.turns.forEach((t, i) => {
    const nm = speakerName(t.speaker).replace(/[<>&]/g, '').trim();
    const txt = escHtml(t.text).replace(/\s*\n\s*/g, ' ');
    out.push(`${fmtVtt(t.start)} --> ${fmtVtt(cueEnd(i))}`);
    out.push(nm ? `<v ${nm}>${txt}` : txt);
    out.push('');
  });
  return out.join('\n');
}

function buildJson() {
  const r = state.result;
  return JSON.stringify({
    file: r.filename,
    lang: r.lang,
    duration: r.duration,
    speakers: (r.speakers || []).map((s) => ({
      index: s.index, name: speakerName(s.index), color: state.colors[s.index],
      seconds: s.seconds, turns: s.turns, words: s.words,
    })),
    turns: r.turns.map((t) => ({
      start: t.start, end: t.end, speaker: t.speaker,
      speaker_name: speakerName(t.speaker) || null, text: t.text, words: t.words,
    })),
  }, null, 2) + '\n';
}

function escHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function buildHtml() {
  const r = state.result;
  const legend = (r.speakers || []).map((s) =>
    `<span class="chip" style="--spk:${state.colors[s.index]}"><i></i>${escHtml(speakerName(s.index))} <em>${s.turns} line${s.turns === 1 ? '' : 's'}</em></span>`).join('');
  const turns = r.turns.map((t) => {
    const color = t.speaker == null ? '#8fa1bd' : state.colors[t.speaker];
    const nm = speakerName(t.speaker) || 'Unknown speaker';
    return `<div class="turn" style="--spk:${color}"><div class="head"><span class="dot"></span><span class="name">${escHtml(nm)}</span><span class="ts">${fmtClock(t.start)}</span></div><p>${escHtml(t.text)}</p></div>`;
  }).join('\n');
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escHtml(r.filename)} — transcript</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#0e141f;color:#e6edf7;font:16px/1.55 "Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif}
header{max-width:820px;margin:0 auto;padding:34px 22px 8px}
h1{font-size:21px;margin:0 0 6px;overflow-wrap:anywhere}
header p{margin:0 0 14px;color:#8fa1bd;font-size:13px}
.legend{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:6px}
.chip{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;background:#151e2d;border:1px solid #26354f;font-size:13px;color:var(--spk)}
.chip i{width:9px;height:9px;border-radius:50%;background:var(--spk)}
.chip em{font-style:normal;color:#7d8eaa;font-size:12px}
main{max-width:820px;margin:0 auto;padding:10px 22px 60px}
.turn{border-left:3px solid var(--spk);padding:8px 0 8px 16px;margin:14px 0;background:linear-gradient(90deg,color-mix(in srgb,var(--spk) 9%,transparent),transparent 70%);border-radius:0 10px 10px 0}
.head{display:flex;align-items:center;gap:8px;font-size:13px;font-weight:650;color:var(--spk)}
.dot{width:9px;height:9px;border-radius:50%;background:var(--spk)}
.ts{color:#6f80a0;font-weight:400;font:12px ui-monospace,Consolas,monospace}
.turn p{margin:3px 0 0;overflow-wrap:anywhere}
</style>
</head>
<body>
<header>
<h1>${escHtml(r.filename)}</h1>
<p>${escHtml(langLabel(r.lang))} · ${fmtDur(r.duration)} · ${r.turns.length} lines · ${r.words} words · generated with TinyASR + sherpa-onnx</p>
<div class="legend">${legend}</div>
</header>
<main>
${turns}
</main>
</body>
</html>
`;
}

function download(name, text, mime) {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}

function doExport(kind) {
  if (!state.result) return;
  const base = baseName();
  if (kind === 'html') { download(`${base}.transcript.html`, buildHtml(), 'text/html'); toast('Saved standalone HTML transcript'); }
  else if (kind === 'srt') { download(`${base}.srt`, buildSrt(), 'application/x-subrip'); toast('Saved SRT subtitles'); }
  else if (kind === 'vtt') { download(`${base}.vtt`, buildVtt(), 'text/vtt'); toast('Saved WebVTT subtitles'); }
  else if (kind === 'txt') { download(`${base}.txt`, buildTxt(), 'text/plain'); toast('Saved plain-text transcript'); }
  else if (kind === 'json') { download(`${base}.speakers.json`, buildJson(), 'application/json'); toast('Saved JSON (speakers + word timings)'); }
}

async function copyText() {
  if (!state.result) return;
  const text = buildTxt();
  try {
    await navigator.clipboard.writeText(text);
    toast('Transcript copied to clipboard');
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); toast('Transcript copied to clipboard'); }
    catch { toast('Copy failed — select the text and copy manually'); }
    ta.remove();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Events & init
// ---------------------------------------------------------------------------------------------------------------

function reviseTurn(result, index, texts, speaker, split, merge) {
  const original = result.turns[index];
  const words = original.words.map((word, k) => ({...word, text: texts[k]}));
  if (merge) words.push(...result.turns[index + 1].words);
  const groups = split ? [words.slice(0, split), words.slice(split)] : [words];
  const turns = groups.map(group => ({
    speaker, words: group, start: group[0].start, end: Math.max(...group.map(w => w.end)),
    text: group.map((w, k) => (k && !w.join ? ' ' : '') + w.text).join(''),
  }));
  result.turns.splice(index, merge ? 2 : 1, ...turns);
  for (const s of result.speakers) {
    const own = result.turns.filter(t => t.speaker === s.index);
    s.words = own.reduce((sum, t) => sum + t.words.length, 0);
    s.turns = own.length;
    s.seconds = Number(own.reduce((sum, t) => sum + t.end - t.start, 0).toFixed(2));
  }
}

function editTurn(index) {
  const result = state.result, turn = result.turns[index];
  if (state.player) state.player.pause();
  const dialog = $('#editor'), speaker = $('#assignment'), action = $('#grouping');
  speaker.replaceChildren(new Option('Unknown speaker', ''));
  for (const s of result.speakers) speaker.add(new Option(speakerName(s.index), s.index));
  speaker.add(new Option('New speaker', 'new'));
  speaker.value = turn.speaker ?? '';
  action.replaceChildren(new Option('Keep turn', '0'));
  if (index + 1 < result.turns.length) action.add(new Option('Merge next turn into this speaker', 'merge'));
  const fields = turn.words.map((word, k) => {
    if (k) action.add(new Option('Split before ' + (k + 1) + ' · ' + word.text, k));
    const field = document.createElement('input');
    field.value = word.text;
    field.required = true;
    field.pattern = '.*\\S.*';
    field.maxLength = 100;
    field.setAttribute('aria-label', 'Word ' + (k + 1));
    field.size = Math.max(4, Math.min(25, word.text.length + 2));
    return field;
  });
  $('#wordFields').replaceChildren(...fields);
  $('#editForm').onsubmit = e => {
    e.preventDefault();
    if (result !== state.result) return dialog.close();
    let id = speaker.value === '' ? null : Number(speaker.value);
    if (speaker.value === 'new') {
      id = result.speakers.length;
      result.speakers.push({index:id});
      state.colors[id] = PALETTE[id % PALETTE.length];
      state.names[id] = 'Speaker ' + (id + 1);
    }
    reviseTurn(result, index, fields.map(f => f.value.trim()), id, Number(action.value) || 0, action.value === 'merge');
    dialog.close();
    const scroll = $('#transcript').scrollTop;
    renderMeta(result);
    renderLegend();
    renderTranscript();
    syncPlayback();
    $('#transcript').scrollTop = scroll;
    toast('Transcript updated for all exports');
  };
  dialog.showModal();
}

function onNameInput(e) {
  const inp = e.target.closest('input.spk-name');
  if (!inp) return;
  const spk = Number(inp.dataset.spk);
  state.names[spk] = inp.value.replace(/\s+/g, ' ').trim() || `Speaker ${spk + 1}`;
  autosizeName(inp);
  document.querySelectorAll('input.spk-name[data-spk="' + spk + '"]').forEach(other => {
    if (other !== inp) { other.value = speakerName(spk); autosizeName(other); }
  });
  const chipName = document.querySelector(`.legend-chip[data-spk="${spk}"] .lname`);
  if (chipName) chipName.textContent = state.names[spk];
}

function onNameBlur(e) {
  const inp = e.target.closest('input.spk-name');
  if (!inp) return;
  const spk = Number(inp.dataset.spk);
  inp.value = speakerName(spk);
  autosizeName(inp);
}

function init() {
  const dz = $('#dropzone'), input = $('#fileInput');

  dz.addEventListener('click', () => input.click());
  dz.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
  });
  input.addEventListener('change', () => {
    const f = input.files && input.files[0];
    input.value = '';
    if (f) handleFiles([f]);
  });

  // drag & drop anywhere on the page
  let dragDepth = 0;
  const hasFiles = (e) => !!(e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files'));
  window.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth++;
    dz.classList.add('dragover');
  });
  window.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  });
  window.addEventListener('dragleave', () => {
    if (dragDepth > 0) {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) dz.classList.remove('dragover');
    }
  });
  window.addEventListener('drop', (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (!files || !files.length) return; // let normal text drops (e.g. into the name fields) through
    e.preventDefault();
    dragDepth = 0;
    dz.classList.remove('dragover');
    handleFiles([files[0]]);
  });

  $('#discardEdit').onclick = () => $('#editor').close();
  $('#demoBtn').addEventListener('click', handleDemo);
  function resetClip() {
    startClip();
    setPhase('idle');
  }
  $('#newClipBtn').addEventListener('click', resetClip);
  $('#errorRetry').addEventListener('click', resetClip);
  $('#follow').addEventListener('change', (e) => {
    state.follow = e.target.checked;
    if (state.follow && state.activeTurn >= 0) scrollTurnIntoView(state.activeTurn);
  });

  // transcript: click to seek, rename speakers
  const box = $('#transcript');
  box.addEventListener('click', (e) => {
    if (e.target.closest('input.spk-name')) return;
    const turnEl = e.target.closest('.turn');
    if (!turnEl) return;
    const wordEl = e.target.closest('.w');
    if (wordEl && wordEl.dataset.start != null) seekTo(Number(wordEl.dataset.start));
    else seekTo(state.result.turns[Number(turnEl.dataset.i)].start);
  });
  box.addEventListener('input', onNameInput);
  box.addEventListener('focusout', onNameBlur);
  box.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.target.closest('input.spk-name')) e.target.blur();
  });

  // legend: mute / unmute speakers
  $('#legend').addEventListener('click', (e) => {
    const chip = e.target.closest('.legend-chip');
    if (!chip || !state.result) return;
    const spk = Number(chip.dataset.spk);
    if (state.muted.has(spk)) state.muted.delete(spk); else state.muted.add(spk);
    const off = state.muted.has(spk);
    chip.classList.toggle('off', off);
    chip.setAttribute('aria-pressed', String(off));
    state.turnEls.forEach((el, i) => {
      if (state.result.turns[i].speaker === spk) el.classList.toggle('muted', off);
    });
  });

  document.querySelectorAll('[data-export]').forEach((btn) => {
    btn.addEventListener('click', () => doExport(btn.dataset.export));
  });
  $('#copyBtn').addEventListener('click', copyText);

  checkHealth();
}

async function checkHealth() {
  const note = $('#engineNote');
  try {
    const h = await (await fetch('/api/health', { cache: 'no-store' })).json();
    $('#retention').textContent = 'Inactive clips expire after ' + Math.ceil(h.retention / 60) + ' min. Replacing a clip deletes it.';
    $('#privacy').textContent = h.hosted ? 'Media uploads to this server.' : 'Processed on this PC.';
    const problems = [];
    if (!h.engine) problems.push('recognizer binary missing — run "cargo build --release"');
    if (!h.ffmpeg) problems.push('FFmpeg or ffprobe unavailable');
    if (!h.numpy) problems.push('NumPy missing — run bootstrap.py');
    if (!h.models) problems.push('recognition models missing — run bootstrap.py');
    if (!h.diarization) problems.push('speaker models missing in models/diarization');
    else if (!h.sherpa_onnx) problems.push('speaker detection off — run "pip install sherpa-onnx numpy"');
    note.textContent = problems.length ? problems.join(' · ') : `Ready · ${(h.languages || []).join(' / ')} · speakers on`;
    const modelSelect = $('#model');
    const current = modelSelect.value;
    modelSelect.innerHTML = '<option value="auto">Server default</option>';
    for (const m of h.whisper_models || []) {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = m.label;
      modelSelect.appendChild(opt);
    }
    const tiny = document.createElement('option');
    tiny.value = 'tinyasr';
    tiny.textContent = 'TinyASR (fast, English)';
    modelSelect.appendChild(tiny);
    modelSelect.value = [...modelSelect.options].some((o) => o.value === current) ? current : 'auto';
    const demoBtn = $('#demoBtn');
    if (!h.demo) {
      demoBtn.disabled = true;
      demoBtn.title = 'demo/gaming-clip-demo.mp4 not found';
    }
  } catch {
    note.textContent = '';
  }
}

document.addEventListener('DOMContentLoaded', init);
