// Scaling demo with variable H.
//
// Uses the same fixed multi-resolution noise while H changes, so the path
// morphs from rough to smooth. Each midpoint receives bridge noise with the
// fBM midpoint scale T^H sqrt(2^{-2H} - 1/4), which vanishes at H = 1.
// The zoom panel rescales the selected time window by a^H.

const N = 8192;
const DISPLAY_POINTS = 500;
const TAU = 2 * Math.PI;
const LEVELS = Math.log2(N);

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
}

function reseed() {
  const levels = [];
  for (let level = 0; level < LEVELS; level++) {
    const count = 1 << level;
    const values = new Float64Array(count);
    for (let i = 0; i < count; i++) values[i] = randn();
    levels.push(values);
  }
  return { end: randn(), levels };
}

function synthesize(noise, H) {
  const path = new Float64Array(N + 1);
  path[0] = 0;
  path[N] = noise.end;

  if (H >= 1) {
    for (let t = 1; t < N; t++) path[t] = noise.end * t / N;
    return path;
  }

  for (let level = 0; level < LEVELS; level++) {
    const segments = 1 << level;
    const step = N >> level;
    const half = step >> 1;
    const bridgeStd = Math.sqrt(Math.max(0, Math.pow(2, -2 * H) - 0.25));
    const scale = Math.pow(step / N, H) * bridgeStd;
    const values = noise.levels[level];

    for (let segment = 0; segment < segments; segment++) {
      const left = segment * step;
      const mid = left + half;
      const right = left + step;
      path[mid] = 0.5 * (path[left] + path[right]) + scale * values[segment];
    }
  }

  let min = +Infinity;
  let max = -Infinity;
  for (let t = 0; t <= N; t++) {
    if (path[t] < min) min = path[t];
    if (path[t] > max) max = path[t];
  }
  const mid = (min + max) / 2;
  const span = max - min || 1;
  for (let t = 0; t <= N; t++) path[t] = (path[t] - mid) / span;
  return path;
}

function drawAxes(ctx, W, H, label) {
  ctx.strokeStyle = '#d1d5db';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, H / 2);
  ctx.lineTo(W, H / 2);
  ctx.stroke();

  ctx.fillStyle = '#6b7280';
  ctx.font = '11px sans-serif';
  ctx.fillText(label, 10, 17);
}

function formatH(H) {
  return H < 0.01 ? H.toFixed(3) : H.toFixed(2);
}

function drawPath(ctx, path, W, Hc, opts = {}) {
  const {
    end = N,
    amp = 1,
    yScale = 0.75,
    stroke = '#1d4e89',
    lineWidth = 1.6,
  } = opts;
  const span = Math.max(1, end);
  const shown = Math.min(DISPLAY_POINTS, span + 1);

  ctx.strokeStyle = stroke;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  for (let j = 0; j < shown; j++) {
    const alpha = shown === 1 ? 0 : j / (shown - 1);
    const i = Math.round(alpha * span);
    const x = alpha * W;
    const y = Hc / 2 - (path[i] - path[0]) * amp / yScale * (Hc / 2);
    if (j === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

export function initHScaling(slide) {
  const fullCanvas = slide.querySelector('#h-scaling-full');
  const zoomCanvas = slide.querySelector('#h-scaling-zoom');
  const Hel = slide.querySelector('#h-scaling-H');
  const Hval = slide.querySelector('#h-scaling-H-val');
  const factorEl = slide.querySelector('#h-scaling-factor');
  const factorVal = slide.querySelector('#h-scaling-factor-val');
  const reseedBtn = slide.querySelector('#h-scaling-reseed');
  const full = fullCanvas.getContext('2d');
  const zoom = zoomCanvas.getContext('2d');

  let noise = reseed();

  function draw() {
    const H = +Hel.value;
    const a = +factorEl.value;
    Hval.textContent = formatH(H);
    factorVal.textContent = `${a}x`;

    const path = synthesize(noise, H);
    const cut = Math.floor(N / a);
    const amp = Math.pow(a, H);
    const yScale = H >= 1 ? 2.8 : 0.75;

    const W1 = fullCanvas.width;
    const H1 = fullCanvas.height;
    const W2 = zoomCanvas.width;
    const H2 = zoomCanvas.height;

    full.clearRect(0, 0, W1, H1);
    drawAxes(full, W1, H1, `full path, H = ${formatH(H)}`);

    const xCut = (cut / N) * W1;
    full.fillStyle = 'rgba(29, 78, 137, 0.10)';
    full.fillRect(0, 0, xCut, H1);
    full.strokeStyle = 'rgba(29, 78, 137, 0.45)';
    full.setLineDash([4, 4]);
    full.beginPath();
    full.moveTo(xCut, 0);
    full.lineTo(xCut, H1);
    full.stroke();
    full.setLineDash([]);

    const hue = 220 - 200 * H;
    drawPath(full, path, W1, H1, { end: N, yScale, stroke: `hsl(${hue}, 80%, 42%)` });

    zoom.clearRect(0, 0, W2, H2);
    drawAxes(zoom, W2, H2, `zoomed window, vertical x a^H = ${amp.toFixed(2)}`);
    drawPath(zoom, path, W2, H2, {
      end: cut,
      amp,
      yScale,
      stroke: '#b85450',
      lineWidth: 1.8,
    });
  }

  Hel.addEventListener('input', draw);
  factorEl.addEventListener('input', draw);
  reseedBtn.addEventListener('click', () => { noise = reseed(); draw(); });

  draw();
}
