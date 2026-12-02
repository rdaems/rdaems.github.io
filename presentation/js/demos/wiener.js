// Wiener process viz. Left: five sample paths with the ±2√t envelope. Right:
// a static 2D Brownian trail (two independent W components).

const PATHS = 5;
const PALETTE = ['#2a6ef5', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6'];
const T_MAX = 1.0;       // total simulated time

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(Math.PI * 2 * v);
}

export function initWiener(slide) {
  const tsCanvas = slide.querySelector('#wiener-ts');
  const dCanvas = slide.querySelector('#wiener-2d');
  const restartBtn = slide.querySelector('#wiener-restart');

  const ts = tsCanvas.getContext('2d');
  const dx2 = dCanvas.getContext('2d');

  const W = tsCanvas.width;
  const H = tsCanvas.height;
  const W2 = dCanvas.width;
  const H2 = dCanvas.height;

  // Time-series state
  const N = 1000;                          // steps for the full sweep
  const dt = T_MAX / N;
  const sigma = Math.sqrt(dt);
  let paths;                                // PATHS × N
  // 2D particle state
  const trail = [];                          // recent positions
  const TRAIL_MAX = 1200;

  const yScale = 2.4;                       // visible vertical range = [-2.4, 2.4]

  function reset() {
    paths = Array.from({ length: PATHS }, () => {
      const p = new Float64Array(N + 1);
      for (let i = 1; i <= N; i++) p[i] = p[i - 1] + sigma * randn();
      return p;
    });
    trail.length = 0;
    let px = 0;
    let py = 0;
    for (let i = 0; i < TRAIL_MAX; i++) {
      const s = 0.012;
      px += s * randn();
      py += s * randn();
      if (px > 1) px = 2 - px;
      if (px < -1) px = -2 - px;
      if (py > 1) py = 2 - py;
      if (py < -1) py = -2 - py;
      trail.push([px, py]);
    }
    draw();
  }

  function drawEnvelope() {
    ts.save();
    ts.strokeStyle = '#9ca3af';
    ts.setLineDash([4, 4]);
    ts.lineWidth = 1;
    for (const sign of [+1, -1]) {
      ts.beginPath();
      for (let i = 0; i <= N; i++) {
        const t = (i / N) * T_MAX;
        const xv = (i / N) * W;
        const yv = H / 2 - sign * 2 * Math.sqrt(t) / yScale * (H / 2);
        if (i === 0) ts.moveTo(xv, yv); else ts.lineTo(xv, yv);
      }
      ts.stroke();
    }
    ts.restore();
  }

  function drawAxis() {
    ts.save();
    ts.strokeStyle = '#d1d5db';
    ts.lineWidth = 1;
    ts.beginPath();
    ts.moveTo(0, H / 2);
    ts.lineTo(W, H / 2);
    ts.stroke();
    ts.restore();
  }

  function drawTs() {
    ts.clearRect(0, 0, W, H);
    drawAxis();
    drawEnvelope();

    for (let k = 0; k < PATHS; k++) {
      ts.beginPath();
      ts.strokeStyle = PALETTE[k];
      ts.lineWidth = 1.6;
      const p = paths[k];
      for (let i = 0; i <= N; i++) {
        const xv = (i / N) * W;
        const yv = H / 2 - p[i] / yScale * (H / 2);
        if (i === 0) ts.moveTo(xv, yv); else ts.lineTo(xv, yv);
      }
      ts.stroke();
    }
  }

  function drawParticle() {
    dx2.fillStyle = '#0b1020';
    dx2.fillRect(0, 0, W2, H2);
    // trail
    dx2.strokeStyle = 'rgba(124, 196, 255, 0.65)';
    dx2.lineWidth = 1.5;
    dx2.beginPath();
    for (let i = 0; i < trail.length; i++) {
      const [tx, ty] = trail[i];
      const cx = (tx + 1) / 2 * W2;
      const cy = (1 - (ty + 1) / 2) * H2;
      if (i === 0) dx2.moveTo(cx, cy); else dx2.lineTo(cx, cy);
    }
    dx2.stroke();
    // head
    const [px, py] = trail[trail.length - 1] || [0, 0];
    const hx = (px + 1) / 2 * W2;
    const hy = (1 - (py + 1) / 2) * H2;
    dx2.fillStyle = '#fff';
    dx2.beginPath();
    dx2.arc(hx, hy, 5, 0, Math.PI * 2);
    dx2.fill();
  }

  function draw() {
    drawTs();
    drawParticle();
  }

  restartBtn.addEventListener('click', reset);

  reset();
}
