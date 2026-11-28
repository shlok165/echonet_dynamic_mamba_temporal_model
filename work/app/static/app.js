/* EchoSync front end. Every number and image comes from the local server, which runs the final Sync model:
   frames and pixel attribution (video), frame attribution and the learned clock period (timeline),
   the 10-seed / 4-clip predictions (result panel). */

const $ = (s) => document.querySelector(s);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const STAGES = ['decode', 'encode', 'sync', 'explain'];
const params = new URLSearchParams(location.search);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const ACCENT = css('--accent'), TEXT2 = css('--text-2'), TEXT3 = css('--text-3'), BORDER = css('--border');

window.addEventListener('error', (e) => toast(`Interface error: ${e.message}`));
window.addEventListener('unhandledrejection', (e) => toast(`Interface error: ${(e.reason && e.reason.message) || e.reason}`));

// ------------------------------------------------------------------ inferno colour map (matplotlib, 11 stops)
const INFERNO = ['#000004', '#160b39', '#420a68', '#6a176e', '#932667', '#bc3754', '#dd513a', '#f37819', '#fca50a', '#f6d746', '#fcffa4']
  .map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
const LUT = new Uint8ClampedArray(256 * 3);
for (let i = 0; i < 256; i++) {
  const x = i / 255 * 10, k = Math.min(9, Math.floor(x)), f = x - k;
  for (let c = 0; c < 3; c++) LUT[i * 3 + c] = INFERNO[k][c] * (1 - f) + INFERNO[k + 1][c] * f;
}

// ------------------------------------------------------------------ state
let R = null, frames = [], overlays = [], nValid = 32, playT = 0, playing = true, speed = 0.5, busy = false;
let overlayOn = true, overlayOp = 0.7, hoverJ = -1, last = performance.now();

// ------------------------------------------------------------------ video canvas
const vid = $('#vid'), vctx = vid.getContext('2d');
function drawVideo(j) {
  const dpr = Math.min(devicePixelRatio, 2), w = vid.clientWidth, h = vid.clientHeight;
  if (vid.width !== Math.round(w * dpr)) { vid.width = Math.round(w * dpr); vid.height = Math.round(h * dpr); }
  vctx.setTransform(1, 0, 0, 1, 0, 0);
  vctx.imageSmoothingEnabled = true; vctx.imageSmoothingQuality = 'high';
  vctx.fillStyle = '#111418'; vctx.fillRect(0, 0, vid.width, vid.height);
  if (!frames[j]) return;
  const s = Math.min(vid.width, vid.height), x0 = (vid.width - s) / 2, y0 = (vid.height - s) / 2;   // square frame, letterboxed
  vctx.drawImage(frames[j], x0, y0, s, s);
  if (overlayOn && overlays[j]) { vctx.globalAlpha = overlayOp; vctx.drawImage(overlays[j], x0, y0, s, s); vctx.globalAlpha = 1; }
}

// saliency map (grey JPEG) -> RGBA inferno overlay; alpha rises with attribution so low values stay transparent
function makeOverlay(img) {
  const c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext('2d'); g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height), p = d.data;
  for (let i = 0; i < p.length; i += 4) {
    const s = p[i];
    p[i] = LUT[s * 3]; p[i + 1] = LUT[s * 3 + 1]; p[i + 2] = LUT[s * 3 + 2];
    p[i + 3] = Math.max(0, Math.min(255, (s - 30) * 2.2));
  }
  g.putImageData(d, 0, 0);
  return c;
}

// ------------------------------------------------------------------ attribution timeline
const att = $('#att'), actx = att.getContext('2d');
function drawTimeline() {
  const dpr = Math.min(devicePixelRatio, 2), w = att.clientWidth, h = att.clientHeight;
  if (att.width !== Math.round(w * dpr) || att.height !== Math.round(h * dpr)) { att.width = Math.round(w * dpr); att.height = Math.round(h * dpr); }
  const g = actx; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  g.font = '11px "JetBrains Mono", ui-monospace, monospace';
  if (!R) {
    g.fillStyle = TEXT3; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(busy ? 'Computing attribution…' : 'No video analysed yet.', w / 2, h / 2); g.textAlign = 'left';
    return;
  }
  const a = R.attribution.slice(0, nValid), top = Math.max(...a, 1.2) * 1.1;
  const pl = 0, pr = 40, pt = 8, pb = 16;
  const X = (i) => pl + (nValid > 1 ? i / (nValid - 1) : 0) * (w - pl - pr), Y = (v) => pt + (1 - v / top) * (h - pt - pb);
  // cardiac clock: a dashed marker at every learned period, phase measured from the clip start
  g.strokeStyle = TEXT2; g.lineWidth = 1; g.setLineDash([2, 3]);
  for (let k = 0; k * R.clock_period_sampled <= nValid - 1; k++) {
    const x = Math.round(X(k * R.clock_period_sampled)) + 0.5;
    g.beginPath(); g.moveTo(x, pt); g.lineTo(x, h - pb); g.stroke();
  }
  // uniform reference
  g.strokeStyle = BORDER; g.beginPath(); g.moveTo(pl, Math.round(Y(1)) + 0.5); g.lineTo(w - pr, Math.round(Y(1)) + 0.5); g.stroke(); g.setLineDash([]);
  g.fillStyle = TEXT3; g.textBaseline = 'middle'; g.fillText('1×', w - pr + 8, Y(1));
  // baseline + frame ticks
  g.strokeStyle = BORDER; g.beginPath(); g.moveTo(pl, h - pb + 0.5); g.lineTo(w - pr, h - pb + 0.5); g.stroke();
  g.textBaseline = 'top'; g.textAlign = 'center';
  [0, Math.floor((nValid - 1) / 2), nValid - 1].forEach((i) => g.fillText(String(R.clip_frames[i]), X(i), h - pb + 4));
  g.textAlign = 'left';
  // attribution line
  g.strokeStyle = ACCENT; g.lineWidth = 1.5; g.lineJoin = 'round'; g.beginPath();
  a.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)))); g.stroke();
  // playhead
  const xp = X(Math.min(playT, nValid - 1)), j = Math.floor(playT) % nValid;
  g.strokeStyle = '#1f2328'; g.lineWidth = 1; g.beginPath(); g.moveTo(Math.round(xp) + 0.5, pt); g.lineTo(Math.round(xp) + 0.5, h - pb); g.stroke();
  g.fillStyle = '#1f2328'; g.beginPath(); g.arc(X(j), Y(a[j]), 3, 0, Math.PI * 2); g.fill();
  if (hoverJ >= 0) { g.strokeStyle = ACCENT; g.lineWidth = 1.5; g.beginPath(); g.arc(X(hoverJ), Y(a[hoverJ]), 4, 0, Math.PI * 2); g.stroke(); }
  att._X = X;
}
att.addEventListener('pointermove', (e) => {
  if (!R || !att._X) return;
  const x = e.clientX - att.getBoundingClientRect().left;
  let best = 0; for (let i = 0; i < nValid; i++) if (Math.abs(att._X(i) - x) < Math.abs(att._X(best) - x)) best = i;
  hoverJ = best; const tip = $('#tip'); tip.hidden = false; tip.style.left = `${att._X(best)}px`;
  tip.textContent = `frame ${R.clip_frames[best]} · ${R.attribution[best].toFixed(2)}×`;
});
att.addEventListener('pointerleave', () => { hoverJ = -1; $('#tip').hidden = true; });
att.addEventListener('click', () => { if (hoverJ >= 0) { playT = hoverJ + 0.01; setPlaying(false); } });

// ------------------------------------------------------------------ loop
function tick(now) {
  const dt = Math.min((now - last) / 1000, 0.1); last = now;
  if (R && frames.length) {
    if (playing) playT = (playT + dt * speed * (R.fps > 0 ? R.fps / 2 : 25)) % nValid;
    const j = Math.floor(playT) % nValid;
    drawVideo(j);
    const phase = ((playT / R.clock_period_sampled) % 1) * 360;
    $('#frame-read').textContent = `frame ${R.clip_frames[j]} · clock phase ${phase.toFixed(0).padStart(3, ' ')}°`;
  }
  drawTimeline();
  requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ controls
function setPlaying(p) { playing = p; $('#play').textContent = p ? 'Pause' : 'Play'; }
$('#play').addEventListener('click', () => setPlaying(!playing));
$('#ov').addEventListener('change', (e) => { overlayOn = e.target.checked; });
$('#ov-op').addEventListener('input', (e) => { overlayOp = e.target.value / 100; });
$('#speed').addEventListener('change', (e) => { speed = +e.target.value; });
addEventListener('keydown', (e) => {
  if (['INPUT', 'SELECT'].includes(e.target.tagName) || !R) return;
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); }
  if (e.key === 'o') { const c = $('#ov'); c.checked = !c.checked; overlayOn = c.checked; }
});

// ------------------------------------------------------------------ input
const fileIn = $('#file');
fileIn.addEventListener('change', () => { if (fileIn.files[0]) analyse('file', fileIn.files[0]); fileIn.value = ''; });
let dragDepth = 0;
addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; $('#dropfull').classList.add('on'); });
addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('#dropfull').classList.remove('on'); } });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => {
  e.preventDefault(); dragDepth = 0; $('#dropfull').classList.remove('on');
  const f = e.dataTransfer.files[0]; if (f) analyse('file', f);
});

function toast(msg) { const t = $('#toast'); t.textContent = msg; t.hidden = false; clearTimeout(toast.h); toast.h = setTimeout(() => { t.hidden = true; }, 6000); }
function setBusy(b) { busy = b; $('#drop').classList.toggle('busy', b); document.querySelectorAll('.ex').forEach((x) => { x.disabled = b; }); }

const stepEls = Object.fromEntries(STAGES.map((s) => [s, document.querySelector(`[data-stage="${s}"]`)]));
const stepDefault = Object.fromEntries(STAGES.map((s) => [s, stepEls[s].querySelector('.detail').textContent]));
let stepStart = {};
function resetSteps() {
  STAGES.forEach((s) => { stepEls[s].className = ''; stepEls[s].querySelector('.time').textContent = ''; stepEls[s].querySelector('.detail').textContent = stepDefault[s]; });
  stepStart = {};
}
function updateSteps(stage) {
  const k = stage === 'render' || stage === 'done' ? STAGES.length : STAGES.indexOf(stage);
  STAGES.forEach((s, i) => {
    const el = stepEls[s];
    if (i < k) el.className = 'done';
    else if (i === k) {
      if (el.className !== 'run') { el.className = 'run'; stepStart[s] = performance.now(); }
      el.querySelector('.time').textContent = `${((performance.now() - stepStart[s]) / 1000).toFixed(1)} s`;
    }
  });
}

async function analyse(kind, payload) {
  if (busy) return;
  setBusy(true); resetSteps();
  $('#file-info').hidden = kind !== 'file';
  if (kind === 'file') $('#file-info').textContent = `${payload.name} (${(payload.size / 1048576).toFixed(1)} MB)`;
  if (!R) $('#video-empty').textContent = 'Processing…';
  try {
    const r = kind === 'file'
      ? await fetch('/api/predict', { method: 'POST', headers: { 'X-Filename': payload.name }, body: payload })
      : await fetch(`/api/predict?example=${payload}`, { method: 'POST' });
    const js = await r.json(); if (!js.job) throw new Error(js.error || 'request failed');
    for (;;) {
      await sleep(150);
      const s = await (await fetch(`/api/job/${js.job}`)).json();
      if (s.stage === 'loading') { await sleep(500); continue; }
      updateSteps(s.stage);
      if (s.stage === 'error') throw new Error(s.error);
      if (s.stage === 'done') { await showResult(js.job, s.result); break; }
    }
  } catch (e) {
    toast(`Analysis failed: ${e.message}`); resetSteps();
    if (!R) $('#video-empty').textContent = 'Upload an echo video to begin.';
  } finally { setBusy(false); }
}

const loadImg = (url) => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error(`could not load ${url}`)); i.src = url; });

async function showResult(job, res) {
  const n = res.clip_frames.length;
  const [fr, sa] = await Promise.all([
    Promise.all([...Array(n).keys()].map((i) => loadImg(`/api/job/${job}/frame/${i}.jpg`))),
    Promise.all([...Array(n).keys()].map((i) => loadImg(`/api/job/${job}/sal/${i}.jpg`))),
  ]);
  frames = fr; overlays = sa.map(makeOverlay); R = res;
  nValid = Math.max(1, res.valid.filter(Boolean).length); playT = 0; setPlaying(true);
  $('#video-empty').hidden = true; $('#play').disabled = false;

  // pipeline: real timings and shapes
  STAGES.forEach((s) => { stepEls[s].className = 'done'; stepEls[s].querySelector('.time').textContent = `${res.timings[s].toFixed(1)} s`; });
  const det = (s, t) => { stepEls[s].querySelector('.detail').textContent = t; };
  det('decode', `${res.n_frames} frames at ${res.fps.toFixed(0)} fps`);
  det('encode', `${res.n_frames} × 3072 features`);
  det('sync', `${res.per_seed.length} seeds × ${res.per_clip.length} clips = ${res.per_seed.length * res.per_clip.length} passes`);
  det('explain', `${n} frames, gradient × input`);

  // video header + timeline
  $('#clip-meta').textContent = `clip 1 · frames ${res.clip_frames[0]}–${res.clip_frames[nValid - 1]} (stride 2) · ${res.fps.toFixed(0)} fps`;
  $('#clock-p').textContent = ` (${res.clock_period_frames.toFixed(0)} frames${res.clock_period_s ? `, ${res.clock_period_s.toFixed(2)} s` : ''})`;

  // EF
  $('#ef-empty').hidden = true; $('#ef-result').hidden = false;
  $('#ef-num').textContent = res.ef.toFixed(1);
  const cat = res.ef < 40 ? ['reduced', 'Reduced (below 40%)'] : res.ef < 50 ? ['mild', 'Mildly reduced (40–49%)'] : ['normal', 'Normal (50% or above)'];
  $('#ef-cat').className = `ef-cat ${cat[0]}`; $('#ef-cat').textContent = cat[1];
  $('#pin-pred').style.left = `${Math.min(Math.max(res.ef, 0), 100)}%`;
  const pl = $('#pin-label');
  if (res.label_ef != null) { pl.hidden = false; pl.style.left = `${Math.min(Math.max(res.label_ef, 0), 100)}%`; } else pl.hidden = true;
  const kv = [['Mean, 10 seeds × 4 clips', `${res.ef.toFixed(2)}%`], ['SD across seeds', res.ef_seed_sd.toFixed(2)]];
  if (res.label_ef != null) kv.push(['Labelled EF (dashed)', `${res.label_ef.toFixed(1)}%`], ['Absolute error', Math.abs(res.ef - res.label_ef).toFixed(1)]);
  else kv.push(['Labelled EF', 'not available']);
  kv.push(['Per clip', res.per_clip.map((v) => v.toFixed(1)).join(' / ')]);
  $('#ef-kv').innerHTML = kv.map(([k, v], i) => `<div${i === kv.length - 1 ? ` title="4 clips of 32 frames, starting at frames ${res.clip_starts.join(', ')}"` : ''}><dt>${k}</dt><dd>${v}</dd></div>`).join('');

  // per-seed: dot plot (mean line, ±1 SD band) + table
  const ps = res.per_seed, mean = res.ef, sd = res.ef_seed_sd;
  const lo = Math.min(...ps, mean - sd) - 0.3, hi = Math.max(...ps, mean + sd) + 0.3, W = 280;
  const X = (v) => 8 + (v - lo) / (hi - lo) * (W - 16);
  $('#dotplot').innerHTML =
    `<rect x="${X(mean - sd)}" y="8" width="${X(mean + sd) - X(mean - sd)}" height="24" fill="#e8eef4"/>`
    + `<line x1="8" x2="${W - 8}" y1="20" y2="20" stroke="${BORDER}"/>`
    + `<line x1="${X(mean)}" x2="${X(mean)}" y1="6" y2="34" stroke="#1f2328" stroke-width="1.5"/>`
    + ps.map((v, i) => `<circle cx="${X(v)}" cy="20" r="3.5" fill="${ACCENT}" fill-opacity=".85"><title>seed ${i}: ${v.toFixed(2)}%</title></circle>`).join('');
  const half = Math.ceil(ps.length / 2);
  let rows = '<thead><tr><th>Seed</th><th>EF (%)</th><th class="sep">Seed</th><th>EF (%)</th></tr></thead><tbody>';
  for (let i = 0; i < half; i++) {
    const k = i + half;
    rows += `<tr><td>${i}</td><td>${ps[i].toFixed(2)}</td><td class="sep">${k < ps.length ? k : ''}</td><td>${k < ps.length ? ps[k].toFixed(2) : ''}</td></tr>`;
  }
  rows += `</tbody><tfoot><tr><td colspan="2">Mean ${mean.toFixed(2)}</td><td class="sep" colspan="2">SD ${sd.toFixed(2)}</td></tr></tfoot>`;
  $('#seed-table').innerHTML = rows; $('#seeds-block').hidden = false;
}

// ------------------------------------------------------------------ server status
async function pollInfo() {
  for (;;) {
    try {
      const s = await (await fetch('/api/info')).json();
      if (s.error) { $('#sys').textContent = `Model error: ${s.error}`; return; }
      if (s.ready) {
        $('#sys').className = 'sys ready';
        $('#sys').textContent = `${s.device} · Sync, ${s.seeds} seeds · ${(s.n_params / 1e6).toFixed(2)} M parameters`;
        $('#examples').innerHTML = s.examples.map((x, i) => `<button class="btn ex" data-ex="${x.id}"><span>Example ${i + 1}</span><span class="num">label ${x.label_ef.toFixed(1)}%</span></button>`).join('')
          || '<span class="muted">None available.</span>';
        document.querySelectorAll('.ex').forEach((b) => b.addEventListener('click', () => analyse('example', b.dataset.ex)));
        if (params.get('demo')) setTimeout(() => analyse('example', params.get('demo')), 300);
        return;
      }
      $('#sys').textContent = 'Loading model (10 seeds) and PanEcho encoder…';
    } catch { $('#sys').textContent = 'Local model server is not running (start app/server.py).'; }
    await sleep(1000);
  }
}

requestAnimationFrame(tick);
pollInfo();
