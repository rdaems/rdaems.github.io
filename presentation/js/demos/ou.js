// Ornstein–Uhlenbeck demo, iterative-reveal style (matches Rembert's
// Potsdam/ESANN sequence: 1 path → many paths → analytical mean ± σ envelope).
//
// Parameterization: dX_t = θ(μ − X_t) dt + σ dW_t.
//   Analytical mean:     m(t) = x₀ e^{−θt} + μ(1 − e^{−θt})
//   Analytical variance: v(t) = (σ² / 2θ)(1 − e^{−2θt})
//
// Re-sampling and changing θ / μ / σ / x₀ clear the path set. Toggling the
// envelope keeps it.

const T = 2.0;
const N = 400;
const dt = T / N;

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function initOu(slide) {
  const canvas = slide.querySelector('#ou-canvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  const thetaEl = slide.querySelector('#ou-theta');
  const muEl    = slide.querySelector('#ou-mu');
  const sigmaEl = slide.querySelector('#ou-sigma');
  const x0El    = slide.querySelector('#ou-x0');
  const addBtn   = slide.querySelector('#ou-add');
  const manyBtn  = slide.querySelector('#ou-many');
  const envBtn   = slide.querySelector('#ou-env');
  const resetBtn = slide.querySelector('#ou-reset');
  const readout  = slide.querySelector('#ou-readout');

  let paths = [];
  let showEnv = false;
  let lastParams = '';

  function params() {
    return {
      theta: +thetaEl.value,
      mu:    +muEl.value,
      sigma: +sigmaEl.value,
      x0:    +x0El.value,
    };
  }

  function paramsKey() {
    return `${thetaEl.value}|${muEl.value}|${sigmaEl.value}|${x0El.value}`;
  }

  function sample() {
    const { theta, mu, sigma, x0 } = params();
    const s = Math.sqrt(dt);
    const p = new Float64Array(N + 1);
    p[0] = x0;
    for (let i = 0; i < N; i++) {
      p[i + 1] = p[i] + theta * (mu - p[i]) * dt + sigma * s * randn();
    }
    return p;
  }

  function range() {
    const { theta, mu, sigma, x0 } = params();
    const sInf = sigma / Math.sqrt(2 * theta);
    const top = Math.max(x0, mu) + 4 * sInf;
    const bot = Math.min(x0, mu) - 4 * sInf;
    return { yLo: bot, yHi: top };
  }

  function draw() {
    // If params changed, drop the old paths (they belong to a different process).
    const key = paramsKey();
    if (key !== lastParams) {
      paths = [];
      lastParams = key;
    }

    const { theta, mu, sigma, x0 } = params();
    const { yLo, yHi } = range();
    const tToPx = (t) => (t / T) * W;
    const yToPx = (y) => H - ((y - yLo) / (yHi - yLo)) * H;

    ctx.clearRect(0, 0, W, H);

    // μ baseline
    ctx.strokeStyle = '#e5e7eb';
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(0, yToPx(mu));
    ctx.lineTo(W, yToPx(mu));
    ctx.stroke();
    ctx.setLineDash([]);

    // Sample paths
    const alpha = Math.max(0.08, Math.min(0.55, 1.6 / Math.sqrt(Math.max(1, paths.length))));
    ctx.lineWidth = 1.1;
    ctx.strokeStyle = `rgba(20, 25, 40, ${alpha})`;
    for (const p of paths) {
      ctx.beginPath();
      for (let i = 0; i <= N; i++) {
        const x = tToPx(i * dt), y = yToPx(p[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Analytical mean + ±σ envelope
    if (showEnv) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#ef4444';
      // mean
      ctx.beginPath();
      for (let i = 0; i <= N; i++) {
        const t = i * dt;
        const m = x0 * Math.exp(-theta * t) + mu * (1 - Math.exp(-theta * t));
        const x = tToPx(t), y = yToPx(m);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // ±σ
      ctx.setLineDash([5, 4]);
      for (const sign of [+1, -1]) {
        ctx.beginPath();
        for (let i = 0; i <= N; i++) {
          const t = i * dt;
          const m = x0 * Math.exp(-theta * t) + mu * (1 - Math.exp(-theta * t));
          const v = (sigma * sigma) / (2 * theta) * (1 - Math.exp(-2 * theta * t));
          const yv = m + sign * Math.sqrt(v);
          const x = tToPx(t), y = yToPx(yv);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    // Annotations
    ctx.fillStyle = '#374151';
    ctx.font = '12px sans-serif';
    ctx.fillText(`paths: ${paths.length}`, 10, 18);
    if (showEnv) {
      ctx.fillStyle = '#ef4444';
      ctx.fillText('μ(t) ± σ(t)  (analytical)', 10, 34);
    }

    readout.textContent =
      `θ = ${theta.toFixed(2)},  μ = ${mu.toFixed(2)},  σ = ${sigma.toFixed(2)},  x₀ = ${x0.toFixed(2)}`;
  }

  addBtn.addEventListener('click', () => { paths.push(sample()); draw(); });
  manyBtn.addEventListener('click', () => {
    for (let i = 0; i < 30; i++) paths.push(sample());
    draw();
  });
  envBtn.addEventListener('click', () => {
    showEnv = !showEnv;
    envBtn.textContent = showEnv ? 'Hide μ ± σ' : 'Show μ ± σ';
    draw();
  });
  resetBtn.addEventListener('click', () => { paths = []; showEnv = false; envBtn.textContent = 'Show μ ± σ'; draw(); });
  [thetaEl, muEl, sigmaEl, x0El].forEach((el) => el.addEventListener('input', draw));

  // Start with a single sample, like Potsdam's first frame.
  lastParams = paramsKey();
  paths.push(sample());
  draw();
}
