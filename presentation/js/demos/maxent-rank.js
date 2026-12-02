// Max-entropy demo via rank-coupled (1-D optimal transport) interpolation.
//
// Draw N samples from a candidate q (all with mean 0 and variance 1) and N
// samples from the standard Gaussian phi. Sort both. The slider alpha
// interpolates each particle linearly between its rank-position in q and its
// rank-position in phi:
//
//   x_i(alpha) = (1 - alpha) * sorted_q[i] + alpha * sorted_phi[i].
//
// Because the same rank stays paired, particles never cross — this is the
// 1-D Wasserstein interpolation. The empirical density slides smoothly from
// the candidate shape to the bell curve.

const TAU = 2 * Math.PI;
const SQRT2PI = Math.sqrt(TAU);

const phi = (x) => Math.exp(-0.5 * x * x) / SQRT2PI;

function randn() {
  const u1 = Math.random() || 1e-12;
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(TAU * u2);
}

const samplers = {
  uniform: () => Math.sqrt(3) * (2 * Math.random() - 1),
  laplace: () => {
    const b = 1 / Math.sqrt(2);
    const u = Math.random() - 0.5;
    return -b * Math.sign(u) * Math.log(1 - 2 * Math.abs(u));
  },
  twoPeaks: () => {
    const sigma = 0.35;
    const a = Math.sqrt(1 - sigma * sigma);
    const sign = Math.random() < 0.5 ? -1 : 1;
    return sign * a + sigma * randn();
  },
};

function kde(samples, grid, h) {
  const N = samples.length;
  const norm = 1 / (N * h * SQRT2PI);
  return grid.map((xv) => {
    let s = 0;
    for (let i = 0; i < N; i++) {
      const z = (xv - samples[i]) / h;
      s += Math.exp(-0.5 * z * z);
    }
    return s * norm;
  });
}

function entropyOnGrid(density, dx) {
  let H = 0;
  for (const p of density) if (p > 1e-12) H -= p * Math.log(p) * dx;
  return H;
}

export function initMaxentRank(slide) {
  const container = slide.querySelector('#maxent-rank');
  const alphaEl = slide.querySelector('#maxent-rank-alpha');
  const reseedBtn = slide.querySelector('#maxent-rank-reseed');
  const readout = slide.querySelector('#maxent-rank-readout');
  const radios = slide.querySelectorAll('input[name="maxent-rank-q"]');

  const { width, height } = container.getBoundingClientRect();
  const margin = { top: 14, right: 24, bottom: 30, left: 44 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const svg = d3.select(container).append('svg').attr('viewBox', `0 0 ${width} ${height}`);
  const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

  const DOMAIN = [-5, 5];
  const N = 300;
  const BANDWIDTH = 0.3;
  const STRIP_H = 40;
  const plotH = innerH - STRIP_H;

  const x = d3.scaleLinear().domain(DOMAIN).range([0, innerW]);
  const y = d3.scaleLinear().domain([0, 0.55]).range([plotH, 0]);

  g.append('g').attr('class', 'axis')
    .attr('transform', `translate(0,${innerH})`)
    .call(d3.axisBottom(x));
  g.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(5));

  const line = d3.line().x((d) => x(d.x)).y((d) => y(d.p));
  const area = d3.area().x((d) => x(d.x)).y0(plotH).y1((d) => y(d.p));

  const grid = d3.range(DOMAIN[0], DOMAIN[1] + 0.01, 0.1);
  const dx = 0.1;

  const empPath = g.append('path').attr('class', 'candidate');
  g.append('path').attr('class', 'gaussian')
    .datum(grid.map((xv) => ({ x: xv, p: phi(xv) }))).attr('d', line);

  const stripTop = plotH + 6;
  const stripBot = innerH - 4;
  const dotsG = g.append('g').attr('class', 'particles');

  const gauge = g.append('g').attr('transform', `translate(${innerW - 140}, 8)`);
  gauge.append('rect').attr('width', 140).attr('height', 46)
    .attr('fill', '#fff').attr('stroke', '#e5e7eb').attr('rx', 4);
  const entropyText = gauge.append('text').attr('class', 'entropy-text')
    .attr('x', 8).attr('y', 18);
  const entropyMax = gauge.append('text').attr('class', 'entropy-text')
    .attr('x', 8).attr('y', 36).attr('fill', '#6b7280');

  const Hmax = 0.5 * Math.log(TAU * Math.E);

  let qKey = 'uniform';
  const sortedQ = new Float64Array(N);
  const sortedG = new Float64Array(N);
  const positions = new Float64Array(N);
  const jitter = new Float64Array(N);
  let dots = null;

  function resample() {
    const s = samplers[qKey];
    const qSamples = new Array(N), gSamples = new Array(N);
    for (let i = 0; i < N; i++) {
      qSamples[i] = s();
      gSamples[i] = randn();
      jitter[i] = Math.random();
    }
    qSamples.sort((a, b) => a - b);
    gSamples.sort((a, b) => a - b);
    for (let i = 0; i < N; i++) {
      sortedQ[i] = qSamples[i];
      sortedG[i] = gSamples[i];
    }
    redraw();
  }

  function redraw() {
    const alpha = +alphaEl.value;
    for (let i = 0; i < N; i++) {
      positions[i] = (1 - alpha) * sortedQ[i] + alpha * sortedG[i];
    }
    const density = kde(positions, grid, BANDWIDTH);
    const empPts = grid.map((xv, i) => ({ x: xv, p: density[i] }));
    empPath.datum(empPts).attr('d', area);

    const H = entropyOnGrid(density, dx);
    entropyText.text(`H = ${H.toFixed(4)}`);
    entropyMax.text(`H_max = ${Hmax.toFixed(4)}`);
    const gap = Hmax - H;
    readout.textContent = gap < 0.02
      ? `alpha = ${alpha.toFixed(2)} — at the maximum-entropy distribution.`
      : `alpha = ${alpha.toFixed(2)} — entropy is ${gap.toFixed(3)} nats below the Gaussian.`;

    if (!dots) {
      dots = dotsG.selectAll('circle').data(d3.range(N)).join('circle')
        .attr('r', 1.6).attr('class', 'particle');
    }
    dots.attr('cx', (_, i) => x(positions[i]))
        .attr('cy', (_, i) => stripTop + jitter[i] * (stripBot - stripTop));
  }

  radios.forEach((r) => r.addEventListener('change', (e) => {
    qKey = e.target.value;
    resample();
  }));
  reseedBtn.addEventListener('click', resample);
  alphaEl.addEventListener('input', redraw);

  resample();
}
