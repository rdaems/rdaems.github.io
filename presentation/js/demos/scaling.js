// Wiener self-similarity demo.
//
// Show one Brownian path, zoom into the first 1/a of time, and rescale the
// vertical axis by sqrt(a). The zoomed segment has the same law as the full
// path: W_{at} =_d sqrt(a) W_t.

const N = 16384;
const DISPLAY_POINTS = 500;
const T_MAX = 1;
const TAU = 2 * Math.PI;

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
}

function makePath() {
  const dt = T_MAX / N;
  const sigma = Math.sqrt(dt);
  const path = new Float64Array(N + 1);
  for (let i = 1; i <= N; i++) path[i] = path[i - 1] + sigma * randn();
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

function drawPath(ctx, path, W, H, opts = {}) {
  const {
    start = 0,
    end = N,
    amp = 1,
    yScale = 2.8,
    stroke = '#1d4e89',
    lineWidth = 1.6,
  } = opts;
  const span = Math.max(1, end - start);
  const shown = Math.min(DISPLAY_POINTS, span + 1);

  ctx.strokeStyle = stroke;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  for (let j = 0; j < shown; j++) {
    const alpha = shown === 1 ? 0 : j / (shown - 1);
    const i = Math.round(start + alpha * span);
    const x = alpha * W;
    const y = H / 2 - (path[i] - path[start]) * amp / yScale * (H / 2);
    if (j === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

export function initScaling(slide) {
  const fullCanvas = slide.querySelector('#scaling-full');
  const zoomCanvas = slide.querySelector('#scaling-zoom');
  const factorEl = slide.querySelector('#scaling-factor');
  const factorVal = slide.querySelector('#scaling-factor-val');
  const reseedBtn = slide.querySelector('#scaling-reseed');
  const full = fullCanvas.getContext('2d');
  const zoom = zoomCanvas.getContext('2d');

  let path = makePath();

  function draw() {
    const a = +factorEl.value;
    factorVal.textContent = `${a}x`;
    const cut = Math.floor(N / a);
    const amp = Math.sqrt(a);

    const W1 = fullCanvas.width, H1 = fullCanvas.height;
    const W2 = zoomCanvas.width, H2 = zoomCanvas.height;

    full.clearRect(0, 0, W1, H1);
    drawAxes(full, W1, H1, 'full path');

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
    drawPath(full, path, W1, H1, { end: N, yScale: 2.8, stroke: '#1d4e89' });

    full.fillStyle = '#6b7280';
    full.font = '11px sans-serif';
    full.fillText(`window = 1/a = 1/${a}`, Math.min(xCut + 8, W1 - 118), H1 - 12);

    zoom.clearRect(0, 0, W2, H2);
    drawAxes(zoom, W2, H2, `zoomed window, vertical x sqrt(a) = ${Math.sqrt(a).toFixed(2)}`);
    drawPath(zoom, path, W2, H2, {
      end: cut,
      amp,
      yScale: 2.8,
      stroke: '#b85450',
      lineWidth: 1.8,
    });
  }

  factorEl.addEventListener('input', draw);
  reseedBtn.addEventListener('click', () => { path = makePath(); draw(); });

  draw();
}
