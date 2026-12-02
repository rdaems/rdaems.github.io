// Heat-equation / diffusion viz. Particles start at the origin; each takes
// independent Brownian increments per frame. Overlay: the analytical
// N(0, t) bell from the heat equation. Side panel: σ(t) = √t growth curve.
//
// "The density of the cloud IS the heat-equation solution" — bridge from the
// Gaussian's Fourier characterization to the Wiener process slides.

const N_PARTICLES = 300;
const T_MAX = 4.0;
const X_DOMAIN = [-6, 6];
const SIGMA_MAX = Math.sqrt(T_MAX);

const TAU = 2 * Math.PI;
const SQRT2PI = Math.sqrt(TAU);

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
}

export function initHeat(slide) {
  const densCanvas = slide.querySelector('#heat-dens');
  const growCanvas = slide.querySelector('#heat-grow');
  const playBtn = slide.querySelector('#heat-play');
  const resetBtn = slide.querySelector('#heat-reset');
  const readout = slide.querySelector('#heat-readout');

  const dens = densCanvas.getContext('2d');
  const grow = growCanvas.getContext('2d');

  const W = densCanvas.width;
  const H = densCanvas.height;
  const W2 = growCanvas.width;
  const H2 = growCanvas.height;

  const m = { l: 40, r: 16, t: 16, b: 28 };
  const innerW = W - m.l - m.r;
  const innerH = H - m.t - m.b;
  const stripH = 32;
  const plotH = innerH - stripH - 8;
  const stripTop = m.t + plotH + 8;
  const stripBot = m.t + innerH;
  const Y_MAX = 0.85;

  const m2 = { l: 36, r: 12, t: 18, b: 28 };
  const innerW2 = W2 - m2.l - m2.r;
  const innerH2 = H2 - m2.t - m2.b;

  const particles = new Float64Array(N_PARTICLES);
  const jitter = new Float64Array(N_PARTICLES);
  let t = 0;
  let history = [];
  let playing = false;
  let rafId = null;
  let lastT = 0;

  const xToPx = (x) => m.l + (x - X_DOMAIN[0]) / (X_DOMAIN[1] - X_DOMAIN[0]) * innerW;
  const yToPx = (y) => m.t + plotH - y / Y_MAX * plotH;
  const tToPx = (tv) => m2.l + tv / T_MAX * innerW2;
  const sToPy = (sv) => m2.t + innerH2 - sv / SIGMA_MAX * innerH2;

  function reset() {
    stop();
    for (let i = 0; i < N_PARTICLES; i++) {
      particles[i] = 0;
      jitter[i] = Math.random();
    }
    t = 0;
    history = [{ t: 0, sigma: 0 }];
    lastT = 0;
    draw();
  }

  function step(dtSec) {
    const dt = Math.min(0.04, dtSec);
    const sqrtDt = Math.sqrt(dt);
    for (let i = 0; i < N_PARTICLES; i++) {
      particles[i] += sqrtDt * randn();
    }
    t = Math.min(T_MAX, t + dt);
    history.push({ t, sigma: Math.sqrt(t) });
  }

  function drawAxes(ctx, ml, mt, w, h) {
    ctx.strokeStyle = '#d1d5db';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(ml, mt);
    ctx.lineTo(ml, mt + h);
    ctx.lineTo(ml + w, mt + h);
    ctx.stroke();
  }

  function drawDirac() {
    // δ(x) at x=0: tall narrow arrow with label.
    const px = xToPx(0);
    const yTop = yToPx(Y_MAX);
    const yBot = yToPx(0);
    dens.strokeStyle = '#ef4444';
    dens.lineWidth = 2;
    dens.setLineDash([]);
    dens.beginPath();
    dens.moveTo(px, yBot);
    dens.lineTo(px, yTop);
    dens.stroke();
    // arrowhead
    dens.beginPath();
    dens.moveTo(px, yTop);
    dens.lineTo(px - 5, yTop + 8);
    dens.lineTo(px + 5, yTop + 8);
    dens.closePath();
    dens.fillStyle = '#ef4444';
    dens.fill();
    // label
    dens.fillStyle = '#ef4444';
    dens.font = 'italic 12px system-ui';
    dens.textAlign = 'left';
    dens.textBaseline = 'top';
    dens.fillText('δ(x)', px + 8, yTop + 2);
  }

  function drawDensity() {
    dens.clearRect(0, 0, W, H);
    drawAxes(dens, m.l, m.t, innerW, innerH);

    dens.fillStyle = '#6b7280';
    dens.font = '10px system-ui';
    dens.textAlign = 'center';
    dens.textBaseline = 'top';
    for (let xv = X_DOMAIN[0]; xv <= X_DOMAIN[1]; xv += 2) {
      dens.fillText(String(xv), xToPx(xv), m.t + innerH + 4);
    }
    dens.textAlign = 'right';
    dens.textBaseline = 'middle';
    for (let yv = 0; yv <= Y_MAX; yv += 0.2) {
      dens.fillText(yv.toFixed(1), m.l - 6, yToPx(yv));
    }

    if (t < 0.005) {
      drawDirac();
    } else {
      const sigma = Math.sqrt(t);
      const norm = 1 / (sigma * SQRT2PI);
      dens.strokeStyle = '#ef4444';
      dens.lineWidth = 2;
      dens.setLineDash([4, 3]);
      dens.beginPath();
      const G = 240;
      for (let i = 0; i <= G; i++) {
        const x = X_DOMAIN[0] + (i / G) * (X_DOMAIN[1] - X_DOMAIN[0]);
        const y = norm * Math.exp(-x * x / (2 * sigma * sigma));
        const px = xToPx(x);
        const py = yToPx(Math.min(y, Y_MAX));
        if (i === 0) dens.moveTo(px, py); else dens.lineTo(px, py);
      }
      dens.stroke();
      dens.setLineDash([]);
    }

    dens.fillStyle = 'rgba(42, 110, 245, 0.55)';
    for (let i = 0; i < N_PARTICLES; i++) {
      const x = particles[i];
      if (x < X_DOMAIN[0] || x > X_DOMAIN[1]) continue;
      const py = stripTop + jitter[i] * (stripBot - stripTop);
      dens.beginPath();
      dens.arc(xToPx(x), py, 1.6, 0, TAU);
      dens.fill();
    }

    dens.fillStyle = '#6b7280';
    dens.font = '10px system-ui';
    dens.textAlign = 'left';
    dens.textBaseline = 'top';
    dens.fillText('p(x, t)', m.l + 6, m.t + 2);
  }

  function drawGrowth() {
    grow.clearRect(0, 0, W2, H2);
    drawAxes(grow, m2.l, m2.t, innerW2, innerH2);

    grow.fillStyle = '#6b7280';
    grow.font = '10px system-ui';
    grow.textAlign = 'center';
    grow.textBaseline = 'top';
    for (let tv = 0; tv <= T_MAX; tv += 1) {
      grow.fillText(String(tv), tToPx(tv), m2.t + innerH2 + 4);
    }
    grow.textAlign = 'right';
    grow.textBaseline = 'middle';
    for (let sv = 0; sv <= SIGMA_MAX; sv += 0.5) {
      grow.fillText(sv.toFixed(1), m2.l - 6, sToPy(sv));
    }

    grow.strokeStyle = '#9ca3af';
    grow.lineWidth = 1;
    grow.setLineDash([3, 3]);
    grow.beginPath();
    const G = 120;
    for (let i = 0; i <= G; i++) {
      const tv = (i / G) * T_MAX;
      const px = tToPx(tv);
      const py = sToPy(Math.sqrt(tv));
      if (i === 0) grow.moveTo(px, py); else grow.lineTo(px, py);
    }
    grow.stroke();
    grow.setLineDash([]);

    grow.strokeStyle = '#2a6ef5';
    grow.lineWidth = 2;
    grow.beginPath();
    for (let i = 0; i < history.length; i++) {
      const { t: tv, sigma } = history[i];
      const px = tToPx(tv);
      const py = sToPy(sigma);
      if (i === 0) grow.moveTo(px, py); else grow.lineTo(px, py);
    }
    grow.stroke();

    if (history.length > 0) {
      const last = history[history.length - 1];
      grow.fillStyle = '#2a6ef5';
      grow.beginPath();
      grow.arc(tToPx(last.t), sToPy(last.sigma), 3, 0, TAU);
      grow.fill();
    }

    grow.fillStyle = '#6b7280';
    grow.font = 'italic 10px system-ui';
    grow.textAlign = 'left';
    grow.textBaseline = 'top';
    grow.fillText('σ(t) = √t', m2.l + 6, m2.t + 2);
    grow.font = '10px system-ui';
    grow.textAlign = 'center';
    grow.fillText('t', m2.l + innerW2 / 2, m2.t + innerH2 + 16);
  }

  function draw() {
    drawDensity();
    drawGrowth();
    if (readout) {
      readout.textContent = `t = ${t.toFixed(2)},   σ = ${Math.sqrt(t).toFixed(3)}`;
    }
  }

  function tick(now) {
    if (!playing) return;
    const dt = lastT ? (now - lastT) / 1000 : 1 / 60;
    lastT = now;
    step(dt);
    draw();
    if (t >= T_MAX) {
      stop();
      return;
    }
    rafId = requestAnimationFrame(tick);
  }

  function play() {
    if (playing) return;
    if (t >= T_MAX) reset();
    playing = true;
    playBtn.textContent = 'Pause';
    lastT = 0;
    rafId = requestAnimationFrame(tick);
  }

  function stop() {
    playing = false;
    playBtn.textContent = 'Play';
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  playBtn.addEventListener('click', () => {
    if (playing) stop(); else play();
  });
  resetBtn.addEventListener('click', reset);

  reset();
}
