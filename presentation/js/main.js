import { initMaxent } from './demos/maxent.js';
import { initMaxentRank } from './demos/maxent-rank.js';
import { initHistogram } from './demos/histogram.js';
import { initHeat } from './demos/heat.js';
import { initWiener } from './demos/wiener.js';
import { initScaling } from './demos/scaling.js';
import { initHScaling } from './demos/h-scaling.js';
import { initOu } from './demos/ou.js';
import { initFbm } from './demos/fbm.js';
import { initFractalZoom } from './demos/fractal-zoom.js';

// ---- Fullscreen toggle -----------------------------------------------------
const fsBtn = document.getElementById('fullscreen-btn');
fsBtn?.addEventListener('click', () => {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen();
  else document.exitFullscreen();
});

// ---- Markdown shorthand preprocessor ---------------------------------------
// Two conventions, rewritten in source before Reveal's markdown plugin parses:
//   `>` blockquote → muted caption (handled purely by CSS in style.css).
//   trailing ` ++` on a line, or a bare `++` line, → fragment.
//
// Trailing form expansions:
//   `Para text ++`        → paragraph + comment-on-next-line attaches fragment
//   `- Bullet ++`         → list-item gets inline trailing fragment comment
//   `> Caption ++`        → blockquote gets fragment
//   `$$ ... $$ ++`        → display math (a paragraph to marked) gets fragment
//   bare `++` on a line   → fragment-wraps whatever block precedes it
//
// Each `[data-markdown]` section is fetched, rewritten, and inlined as a
// `<script type="text/template">` so Reveal can keep using its standard plugin.

const FRAG_TAIL = / \+\+\s*$/;
const FRAG_ONLY = /^\+\+\s*$/;
const LIST_ITEM = /^\s*([-*+]|\d+\.)\s/;
const FRAG_COMMENT = '<!-- .element: class="fragment" -->';

// CommonMark eats a backslash before ASCII punctuation (so `\,`, `\!`, `\;`,
// `\.` inside inline/display math get mangled before MathJax sees them).
// Double every backslash inside `$...$` and `$$...$$` so marked emits the
// original LaTeX intact. Doubling non-punctuation escapes like `\int` is a
// no-op for marked, so this is safe to apply blindly.
function protectMathBackslashes(src) {
  const blocks = [];
  // Stash display math out of the way first; otherwise the inline-math regex
  // re-matches the inner `$…$` left over from a `$$…$$` and doubles again.
  src = src.replace(/\$\$([\s\S]*?)\$\$/g, (_, inner) => {
    const idx = blocks.length;
    blocks.push('$$' + inner.replace(/\\/g, '\\\\') + '$$');
    return `\x00MATH${idx}\x00`;
  });
  src = src.replace(/\$([^$\n]+)\$/g, (_, inner) => '$' + inner.replace(/\\/g, '\\\\') + '$');
  return src.replace(/\x00MATH(\d+)\x00/g, (_, i) => blocks[+i]);
}

function applyFragmentMarkers(src) {
  return src.split('\n').flatMap((line) => {
    if (FRAG_ONLY.test(line)) return [FRAG_COMMENT];
    if (!FRAG_TAIL.test(line)) return [line];
    const stripped = line.replace(FRAG_TAIL, '');
    return LIST_ITEM.test(stripped)
      ? [stripped + ' ' + FRAG_COMMENT]
      : [stripped, FRAG_COMMENT];
  }).join('\n');
}

async function preprocessMarkdownSections() {
  const sections = [...document.querySelectorAll('section[data-markdown]')];
  await Promise.all(sections.map(async (section) => {
    const src = section.getAttribute('data-markdown');
    if (!src) return;
    const resp = await fetch(src);
    const md = applyFragmentMarkers(protectMathBackslashes(await resp.text()));
    const script = document.createElement('script');
    script.type = 'text/template';
    script.textContent = md;
    section.appendChild(script);
    section.setAttribute('data-markdown', '');
  }));
}

// ---- Reveal init -----------------------------------------------------------
const deck = new Reveal({
  hash: true,
  center: false,
  slideNumber: 'c/t',
  controlsLayout: 'edges',
  plugins: [RevealMarkdown, RevealMath.MathJax3, RevealNotes],
  markdown: {
    smartypants: true,
  },
  mathjax3: {
    mathjax: 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js',
    tex: {
      inlineMath: [['$', '$'], ['\\(', '\\)']],
      displayMath: [['$$', '$$'], ['\\[', '\\]']],
      // Semantic wrappers used in the slides. Keep these deliberately plain so
      // the deck stays close to default MathJax behavior.
      macros: {
        drift:  ['{#1}', 1],
        diff:   ['{#1}', 1],
        ctrl:   ['{#1}', 1],
        lin:    ['{#1}', 1],
        nlin:   ['{#1}', 1],
        dd:     '\\mathrm{d}',
        dt:     '\\mathrm{d}t',
        dWt:    '\\mathrm{d}W_t',
        dBt:    '\\mathrm{d}B_t',
        dXt:    '\\mathrm{d}X_t',
        E:      '\\mathbb{E}',
        R:      '\\mathbb{R}',
        Var:    '\\operatorname{Var}',
        Cov:    '\\operatorname{Cov}',
        KL:     'D_{\\mathrm{KL}}',
      },
    },
    options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre'] },
  },
});

preprocessMarkdownSections().then(() => deck.initialize()).then(() => {
  const inits = {
    maxent: initMaxent,
    maxentRank: initMaxentRank,
    histogram: initHistogram,
    heat: initHeat,
    wiener: initWiener,
    scaling: initScaling,
    hScaling: initHScaling,
    ou: initOu,
    fbm: initFbm,
    fractalZoom: initFractalZoom,
  };
  const started = new Set();

  const maybeStart = (slide) => {
    if (!slide) return;
    const key = slide.dataset?.demo;
    if (!key || started.has(key)) return;
    const fn = inits[key];
    if (fn) { fn(slide); started.add(key); }
  };

  maybeStart(deck.getCurrentSlide());
  deck.on('slidechanged', (e) => maybeStart(e.currentSlide));
});
