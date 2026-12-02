const POINTS = 900;
const LEVELS = 12;
const TAU = 2 * Math.PI;

function randn() {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
}

function makeNoise() {
  const end = randn();
  const levels = [];
  for (let level = 0; level < LEVELS; level++) {
    const values = new Float64Array(1 << level);
    for (let i = 0; i < values.length; i++) values[i] = randn();
    levels.push(values);
  }
  return { end, levels };
}

function synthesize(noise, H) {
  const n = 1 << LEVELS;
  const path = new Float64Array(n + 1);
  path[n] = noise.end;

  if (H >= 1) {
    for (let i = 1; i < n; i++) path[i] = noise.end * i / n;
    return path;
  }

  const bridgeStd = Math.sqrt(Math.max(0, Math.pow(2, -2 * H) - 0.25));
  for (let level = 0; level < LEVELS; level++) {
    const step = n >> level;
    const half = step >> 1;
    const scale = Math.pow(step / n, H) * bridgeStd;
    const values = noise.levels[level];

    for (let segment = 0; segment < values.length; segment++) {
      const left = segment * step;
      const mid = left + half;
      const right = left + step;
      path[mid] = 0.5 * (path[left] + path[right]) + scale * values[segment];
    }
  }
  return path;
}

function formatH(H) {
  return H < 0.01 ? H.toFixed(3) : H.toFixed(2);
}

function sample(path, x) {
  const n = path.length - 1;
  const pos = Math.max(0, Math.min(n, x * n));
  const i = Math.floor(pos);
  const frac = pos - i;
  if (i >= n) return path[n];
  return path[i] * (1 - frac) + path[i + 1] * frac;
}

function zoomedValue(path, x01, zoom, H) {
  const center = 0.5;
  const sourceX = center + (x01 - center) / zoom;
  const centerY = sample(path, center);
  return (sample(path, sourceX) - centerY) * Math.pow(zoom, H);
}

function promoteZoom(path, H) {
  const n = path.length - 1;
  const next = new Float64Array(n + 1);
  const centerY = sample(path, 0.5);
  const amp = Math.pow(2, H);

  for (let i = 0; i <= n; i += 2) {
    const sourceIndex = n / 4 + i / 2;
    next[i] = (path[sourceIndex] - centerY) * amp;
  }

  if (H >= 1) {
    for (let i = 1; i < n; i += 2) next[i] = 0.5 * (next[i - 1] + next[i + 1]);
    return next;
  }

  const bridgeStd = Math.sqrt(Math.max(0, Math.pow(2, -2 * H) - 0.25));
  const scale = Math.pow(1 / n, H) * bridgeStd;
  for (let i = 1; i < n; i += 2) {
    next[i] = 0.5 * (next[i - 1] + next[i + 1]) + scale * randn();
  }
  return next;
}

function draw(ctx, canvas, path, mix, H) {
  const W = canvas.width;
  const Hc = canvas.height;
  const hue = 220 - 200 * H;
  const zoom = Math.pow(2, mix);

  ctx.clearRect(0, 0, W, Hc);
  ctx.fillStyle = '#fafbff';
  ctx.fillRect(0, 0, W, Hc);

  ctx.strokeStyle = '#e5e7eb';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, Hc / 2);
  ctx.lineTo(W, Hc / 2);
  ctx.stroke();

  ctx.strokeStyle = `hsl(${hue}, 80%, 42%)`;
  ctx.lineWidth = 2.1;
  ctx.beginPath();

  const yScale = H >= 1 ? 3.5 : 1.35;
  for (let j = 0; j < POINTS; j++) {
    const x01 = j / (POINTS - 1);
    const yValue = zoomedValue(path, x01, zoom, H);
    const x = x01 * W;
    const y = Hc / 2 - (yValue / yScale) * Hc;
    if (j === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = '#374151';
  ctx.font = '15px sans-serif';
  ctx.fillText(`H = ${formatH(H)}`, 16, 24);
}

export function initFractalZoom(slide) {
  const canvas = slide.querySelector('#fractal-zoom-canvas');
  const Hel = slide.querySelector('#fractal-zoom-H');
  const Hval = slide.querySelector('#fractal-zoom-H-val');
  const ctx = canvas.getContext('2d');

  let H = +Hel.value;
  let noise = makeNoise();
  let path = synthesize(noise, H);
  let startTime = null;
  let lastStep = -1;

  function rebuild() {
    H = +Hel.value;
    Hval.textContent = formatH(H);
    noise = makeNoise();
    path = synthesize(noise, H);
    startTime = null;
    lastStep = -1;
  }

  function frame(now) {
    if (startTime === null) startTime = now;

    if (slide.classList.contains('present')) {
      const phase = ((now - startTime) / 1000) * 0.22;
      const step = Math.floor(phase);
      const mix = phase - step;

      if (step !== lastStep) {
        while (lastStep >= 0 && lastStep < step) {
          path = promoteZoom(path, H);
          lastStep++;
        }
        lastStep = step;
      }

      draw(ctx, canvas, path, mix, H);
    }
    requestAnimationFrame(frame);
  }

  Hel.addEventListener('input', rebuild);
  rebuild();
  requestAnimationFrame(frame);
}
