// fBM via spectral synthesis.
//
// We fix one batch of standard-normal coefficients {a_k, b_k} for all k, then
// build the fractional Gaussian noise as the inverse-DFT-style sum
//     n[t] = Σ_k (a_k cos θ + b_k sin θ) / k^(H + 1/2),    θ = 2π k t / N
// and cumulate to obtain B_H. Because the noise is fixed across H, dragging
// the slider morphs *the same realization* from rough to smooth — that's the
// punchline the spectral picture is trying to deliver.
//
// O(N · K) per redraw. N=512, K=256 → ~130k mults per redraw: fine for a slider.

const N = 512;
const K = N / 2;
const TAU = 2 * Math.PI;

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
}

function reseed() {
  const a = new Float64Array(K), b = new Float64Array(K);
  for (let k = 0; k < K; k++) { a[k] = randn(); b[k] = randn(); }
  return { a, b };
}

function synthesize(noise, H) {
  if (H >= 1) {
    const path = new Float64Array(N);
    const endpoint = noise.a[1];
    for (let t = 0; t < N; t++) path[t] = endpoint * t / (N - 1);
    return path;
  }

  // Filter white noise by 1/|k|^{H-1/2} to get fractional Gaussian noise (fGn),
  // then cumulate to get fractional Brownian motion. Discrete cumulation supplies
  // an extra ~1/k in amplitude, so the resulting path has energy 1/|k|^{2H+1}
  // — i.e., the Mandelbrot–Van Ness spectral profile.
  const fgn = new Float64Array(N);
  for (let t = 0; t < N; t++) {
    let s = 0;
    const phase0 = TAU * t / N;
    for (let k = 1; k < K; k++) {
      const theta = phase0 * k;
      s += (noise.a[k] * Math.cos(theta) + noise.b[k] * Math.sin(theta)) / Math.pow(k, H - 0.5);
    }
    fgn[t] = s;
  }
  const path = new Float64Array(N);
  let acc = 0;
  for (let t = 0; t < N; t++) { acc += fgn[t]; path[t] = acc; }
  // Normalize to roughly fit the canvas
  let min = +Infinity, max = -Infinity;
  for (let t = 0; t < N; t++) { if (path[t] < min) min = path[t]; if (path[t] > max) max = path[t]; }
  const span = max - min || 1;
  for (let t = 0; t < N; t++) path[t] = (path[t] - (min + max) / 2) / span;
  return path;
}

function spectrum(noise, H) {
  // |X_k|² where X_k = (a_k + i b_k) / k^{H+1/2}
  const psd = new Float64Array(K);
  for (let k = 1; k < K; k++) {
    const amp2 = (noise.a[k] * noise.a[k] + noise.b[k] * noise.b[k]) / Math.pow(k, 2 * H + 1);
    psd[k] = amp2;
  }
  return psd;
}

function formatH(H) {
  return H < 0.01 ? H.toFixed(3) : H.toFixed(2);
}

export function initFbm(slide) {
  const pathCanvas = slide.querySelector('#fbm-path');
  const psdCanvas = slide.querySelector('#fbm-psd');
  const Hel = slide.querySelector('#fbm-H');
  const Hval = slide.querySelector('#fbm-H-val');
  const reseedBtn = slide.querySelector('#fbm-reseed');
  const pctx = pathCanvas.getContext('2d');
  const sctx = psdCanvas.getContext('2d');

  let noise = reseed();

  function drawPath() {
    const H = +Hel.value;
    const path = synthesize(noise, H);
    const W = pathCanvas.width, Hc = pathCanvas.height;
    pctx.clearRect(0, 0, W, Hc);

    // baseline
    pctx.strokeStyle = '#e5e7eb';
    pctx.lineWidth = 1;
    pctx.beginPath();
    pctx.moveTo(0, Hc / 2);
    pctx.lineTo(W, Hc / 2);
    pctx.stroke();

    // path: color shifts subtly with H (cold → warm as H grows)
    const hue = 220 - 200 * H;
    pctx.strokeStyle = `hsl(${hue}, 80%, 45%)`;
    pctx.lineWidth = 1.5;
    pctx.beginPath();
    for (let t = 0; t < N; t++) {
      const xv = (t / (N - 1)) * W;
      const yv = Hc / 2 - path[t] * (Hc * 0.45);
      if (t === 0) pctx.moveTo(xv, yv); else pctx.lineTo(xv, yv);
    }
    pctx.stroke();

    // annotation
    pctx.fillStyle = '#374151';
    pctx.font = '12px sans-serif';
    pctx.fillText(`H = ${formatH(H)}`, 10, 16);
  }

  function drawPsd() {
    const H = +Hel.value;
    const psd = spectrum(noise, H);
    const W = psdCanvas.width, Hc = psdCanvas.height;
    const margin = { l: 36, r: 8, t: 14, b: 28 };
    const innerW = W - margin.l - margin.r;
    const innerH = Hc - margin.t - margin.b;

    sctx.clearRect(0, 0, W, Hc);

    // collect log-log points
    const pts = [];
    for (let k = 1; k < K; k++) if (psd[k] > 0) pts.push([Math.log10(k), Math.log10(psd[k])]);
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    const xmin = Math.min(...xs), xmax = Math.max(...xs);
    const ymin = Math.min(...ys), ymax = Math.max(...ys);

    const sx = (lx) => margin.l + ((lx - xmin) / (xmax - xmin)) * innerW;
    const sy = (ly) => margin.t + (1 - (ly - ymin) / (ymax - ymin)) * innerH;

    // axes
    sctx.strokeStyle = '#9ca3af';
    sctx.lineWidth = 1;
    sctx.beginPath();
    sctx.moveTo(margin.l, margin.t);
    sctx.lineTo(margin.l, margin.t + innerH);
    sctx.lineTo(margin.l + innerW, margin.t + innerH);
    sctx.stroke();

    sctx.fillStyle = '#6b7280';
    sctx.font = '10px sans-serif';
    sctx.fillText('log |k|', margin.l + innerW / 2 - 16, Hc - 8);
    sctx.save();
    sctx.translate(12, margin.t + innerH / 2 + 16);
    sctx.rotate(-Math.PI / 2);
    sctx.fillText('log S(k)', 0, 0);
    sctx.restore();

    // scatter
    sctx.fillStyle = 'rgba(42, 110, 245, 0.35)';
    for (const [lx, ly] of pts) {
      sctx.beginPath();
      sctx.arc(sx(lx), sy(ly), 1.7, 0, Math.PI * 2);
      sctx.fill();
    }

    // theoretical slope: log S = -(2H+1) log k + const, fit const to median.
    const slope = -(2 * H + 1);
    // Pick intercept so the line passes through the median of the points
    const medY = ys.slice().sort((a, b) => a - b)[Math.floor(ys.length / 2)];
    const medX = xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];
    const intercept = medY - slope * medX;
    sctx.strokeStyle = '#ef4444';
    sctx.lineWidth = 1.8;
    sctx.beginPath();
    sctx.moveTo(sx(xmin), sy(slope * xmin + intercept));
    sctx.lineTo(sx(xmax), sy(slope * xmax + intercept));
    sctx.stroke();

    sctx.fillStyle = '#ef4444';
    sctx.font = '11px sans-serif';
    sctx.fillText(`slope = -(2H+1) = ${slope.toFixed(2)}`, margin.l + 8, margin.t + 12);
  }

  function redraw() {
    Hval.textContent = formatH(+Hel.value);
    drawPath();
    drawPsd();
  }

  Hel.addEventListener('input', redraw);
  reseedBtn.addEventListener('click', () => { noise = reseed(); redraw(); });

  redraw();
}
