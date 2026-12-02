// Dynamic histogram: samples from N(mu, sigma^2), bins, and overlays the true PDF.
// D3 is loaded globally via <script>.

const BIN_COUNT = 40;
const DOMAIN = [-6, 6];

function randn() {
  // Box–Muller
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function normalPdf(x, mu, sigma) {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

export function initHistogram(slide) {
  const container = slide.querySelector('#histogram');
  const muEl = slide.querySelector('#hist-mu');
  const sigmaEl = slide.querySelector('#hist-sigma');
  const sampleBtn = slide.querySelector('#hist-sample');
  const resetBtn = slide.querySelector('#hist-reset');

  const { width, height } = container.getBoundingClientRect();
  const margin = { top: 10, right: 20, bottom: 30, left: 40 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const svg = d3.select(container).append('svg')
    .attr('viewBox', `0 0 ${width} ${height}`);
  const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);

  const x = d3.scaleLinear().domain(DOMAIN).range([0, innerW]);
  const y = d3.scaleLinear().range([innerH, 0]);

  const xAxis = g.append('g').attr('class', 'axis')
    .attr('transform', `translate(0,${innerH})`)
    .call(d3.axisBottom(x));
  const yAxis = g.append('g').attr('class', 'axis');

  const barsG = g.append('g');
  const pdfPath = g.append('path').attr('class', 'pdf');

  const samples = [];

  function getParams() {
    return { mu: +muEl.value, sigma: +sigmaEl.value };
  }

  function addSamples(n) {
    const { mu, sigma } = getParams();
    for (let i = 0; i < n; i++) samples.push(mu + sigma * randn());
    redraw();
  }

  function redraw() {
    const { mu, sigma } = getParams();

    const bins = d3.bin().domain(DOMAIN).thresholds(BIN_COUNT)(samples);
    const binWidth = bins.length ? (bins[0].x1 - bins[0].x0) : 0;
    const total = samples.length || 1;

    // Density-scale so bars and PDF share the y-axis.
    const densities = bins.map((b) => b.length / total / binWidth);
    const maxDensity = Math.max(0.5, d3.max(densities) || 0, normalPdf(mu, mu, sigma));
    y.domain([0, maxDensity * 1.1]);

    yAxis.call(d3.axisLeft(y).ticks(5));

    const bars = barsG.selectAll('rect').data(bins);
    bars.enter().append('rect').attr('class', 'bar')
      .merge(bars)
      .attr('x', (d) => x(d.x0) + 1)
      .attr('width', (d) => Math.max(0, x(d.x1) - x(d.x0) - 1))
      .attr('y', (d) => y(d.length / total / binWidth))
      .attr('height', (d) => innerH - y(d.length / total / binWidth));
    bars.exit().remove();

    const line = d3.line().x((d) => x(d)).y((d) => y(normalPdf(d, mu, sigma)));
    const xs = d3.range(DOMAIN[0], DOMAIN[1] + 0.05, 0.05);
    pdfPath.datum(xs).attr('d', line);
  }

  muEl.addEventListener('input', redraw);
  sigmaEl.addEventListener('input', redraw);
  sampleBtn.addEventListener('click', () => addSamples(200));
  resetBtn.addEventListener('click', () => { samples.length = 0; redraw(); });

  addSamples(400);
}
