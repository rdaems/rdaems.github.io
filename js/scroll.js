// Everything that moves on the homepage is a function of how far it has been
// scrolled — no clocks. Scroll back and it is undrawn again. Without this script
// the page is the same, minus the drawing. All of it is pen work after Tolkien's
// maps: outlines only, no shading.
//  · a sketch beside each paper and project, drawn stroke by stroke as it comes
//    up (img/draw/*.svg), and a flourish under each title;
//  · section titles lettered by pen, letter by letter, outline first, then inked;
//  · the pen mountains at the foot of the page, drawn as it comes up.
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NS = "http://www.w3.org/2000/svg";
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const f1 = v => v.toFixed(1);
const here = p => new URL(p, import.meta.url);
const parts = [];               // each: update(scrollY, viewportHeight)
let svgCache = {};
// the drawings carry this script's version (tools/stamp.sh hashes them into it)
const loadSvg = name => svgCache[name] ??= fetch(here(`../img/draw/${name}.svg${new URL(import.meta.url).search}`)).then(r => r.text());
// near the bottom of the page nothing can scroll any higher: there everything finishes
const finish = (y, vh) => clamp(1 - (document.documentElement.scrollHeight - vh - y) / (vh * 0.5));

// A stroke drawn "up to" a length: setup once, then set(len).
function strokes(paths) {
  const list = [...paths].map(p => {
    const len = p.getTotalLength();
    // a dot (a stroke of almost no length) cannot be half drawn: it takes its turn and appears whole
    if (len < .5) { p.style.opacity = 0; return { p, len: 3, dot: true }; }
    p.style.strokeDasharray = `${len} ${len}`;
    p.style.strokeDashoffset = len;
    return { p, len };
  });
  let total = 0;
  for (const s of list) { s.start = total; total += s.len; }
  return { total, draw(t) {           // t in 0..1: draw the first t of all the ink, in order
    const L = t * total;
    for (const s of list) {
      if (s.dot) s.p.style.opacity = L > s.start ? 1 : 0;
      else s.p.style.strokeDashoffset = s.len - clamp(L - s.start, 0, s.len);
    }
  } };
}

// ── A sketch beside every paper and project ──────────────────────────────
async function sketches() {
  // each is an <img> of the drawing (so it shows without this script); inline it to draw it
  for (const img of document.querySelectorAll('img.sketch[src*="img/draw/"]')) {
    const name = img.getAttribute("src").match(/draw\/([\w-]+)\.svg/)[1];
    const div = document.createElement("div");
    div.className = "sketch";
    div.setAttribute("role", "img"); div.setAttribute("aria-label", img.alt);
    div.innerHTML = await loadSvg(name);
    img.replaceWith(div);
    drawOnScroll(div, .9, .35);
  }
}
function drawOnScroll(el, from, span) {
  const s = strokes(el.querySelectorAll("path"));
  parts.push((y, vh) => s.draw(still ? 1 : Math.max(finish(y, vh), clamp((vh * from - el.getBoundingClientRect().top) / (vh * span)))));
}

// ── Titles lettered by pen ────────────────────────────────────────────────
// Each title becomes an SVG line of the same letters in the same face; a letter's
// outline is drawn first, then it is inked in, one letter after the other.
async function lettering() {
  await document.fonts?.ready;
  for (const h of document.querySelectorAll("h2")) {
    const text = h.textContent, cs = getComputedStyle(h);
    const label = document.createElement("span");
    label.className = "visually-hidden"; label.textContent = text;
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "lettered"); svg.setAttribute("aria-hidden", "true");
    const size = parseFloat(cs.fontSize), spacing = parseFloat(cs.letterSpacing) || 0;
    const T = document.createElementNS(NS, "text");
    T.textContent = cs.textTransform === "uppercase" ? text.toUpperCase() : text;
    T.setAttribute("y", size); T.setAttribute("x", 0);
    T.style.font = `${cs.fontWeight} ${size}px ${cs.fontFamily}`;
    T.style.letterSpacing = spacing + "px";
    svg.append(T);
    h.replaceChildren(svg, label);
    const n = T.getNumberOfChars(), H = size * 1.3;
    const pos = [...Array(n).keys()].map(i => T.getStartPositionOfChar(i).x);
    const glyphs = [...T.textContent].map((ch, i) => {
      const g = document.createElementNS(NS, "text");
      g.textContent = ch; g.setAttribute("x", pos[i]); g.setAttribute("y", size);
      g.style.font = T.style.font;
      g.style.strokeDasharray = "60 60"; g.style.strokeDashoffset = 60;
      svg.append(g);
      return g;
    });
    T.remove();
    // frame the ink itself, so the title is centred on what you see
    const inked = glyphs.filter(g => g.textContent.trim()), a = inked[0].getBBox(), z = inked.at(-1).getBBox();
    const x0 = a.x - 1, w = z.x + z.width - a.x + 2;
    svg.setAttribute("viewBox", `${f1(x0)} 0 ${f1(w)} ${H}`);
    svg.style.width = w + "px"; svg.style.maxWidth = "100%"; svg.style.height = "auto";   // a long title shrinks to fit a phone
    const letters = glyphs.filter(g => g.textContent.trim());
    parts.push((y, vh) => {
      const t = still ? 1 : Math.max(finish(y, vh), clamp((vh * .9 - svg.getBoundingClientRect().top) / (vh * .3)));
      letters.forEach((g, i) => {
        const u = clamp(t * (letters.length + 2) - i, 0, 3) / 3;          // each letter: outline, then ink
        g.style.strokeDashoffset = 60 * (1 - clamp(u * 1.6));
        g.style.fillOpacity = clamp((u - .55) / .45);
      });
    });
  }
}

// ── The mountains at the end of the page ──────────────────────────────────
// The same pen range the other pages close with, drawn peak by peak as the foot
// of the page comes up, the thin rules on either side running out from it.
async function ending() {
  const hr = document.querySelector("hr.end");
  if (!hr) return;
  const div = document.createElement("div");
  div.className = "range"; div.setAttribute("role", "separator");
  div.innerHTML = await loadSvg("mountains");
  hr.replaceWith(div);
  const s = strokes(div.querySelectorAll("path"));
  parts.push((y, vh) => {
    const t = still ? 1 : Math.max(finish(y, vh), clamp((vh * .98 - div.getBoundingClientRect().top) / (vh * .4)));
    s.draw(t);
    div.style.setProperty("--p", clamp(t * 1.3));
  });
}

// ── A flourish under every section title, from the middle outwards ────────
function flourishes() {
  for (const h of document.querySelectorAll("h2")) {
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "flourish");
    svg.setAttribute("viewBox", "0 0 200 16");
    svg.setAttribute("aria-hidden", "true");
    const side = k => `M${100 + k * 7},8 C${100 + k * 30},8 ${100 + k * 46},3 ${100 + k * 66},7 C${100 + k * 76},9 ${100 + k * 82},13 ${100 + k * 88},9 ` +
                      `C${100 + k * 92},6 ${100 + k * 88},2 ${100 + k * 84},5 C${100 + k * 82},7 ${100 + k * 86},9 ${100 + k * 88},7`;
    svg.innerHTML = `<path d="M100,4 L104,8 L100,12 L96,8 Z" class="diamond"/><path d="${side(1)}"/><path d="${side(-1)}"/>` +
                    `<path d="M${100 + 18},11 C130,12 140,10 150,12"/><path d="M${100 - 18},11 C70,12 60,10 50,12"/>`;
    h.after(svg);
    const ps = [...svg.querySelectorAll("path")].map(p => { const len = p.getTotalLength(); p.style.strokeDasharray = `${len} ${len}`; p.style.strokeDashoffset = len; return [p, len]; });
    parts.push((y, vh) => {
      const t = still ? 1 : Math.max(finish(y, vh), clamp((vh * .92 - svg.getBoundingClientRect().top) / (vh * .3)));
      ps.forEach(([p, len], i) => { const ti = clamp((t - (i === 0 ? 0 : i < 3 ? .1 : .45)) / (i === 0 ? .15 : .55)); p.style.strokeDashoffset = len * (1 - ti); });
    });
  }
}

function debounce(f, ms) { let t; return () => { clearTimeout(t); t = setTimeout(f, ms); }; }

let queued = false;
function update() {
  queued = false;
  const y = scrollY, vh = innerHeight;
  for (const p of parts) p(y, vh);
}
addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(update); } }, { passive: true });
addEventListener("resize", () => requestAnimationFrame(update));

(async () => {
  await sketches();
  await lettering();
  flourishes();
  await ending();
  update();
})();
