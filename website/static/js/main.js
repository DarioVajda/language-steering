"use strict";
// The project page: the steering demo, the main table and three charts, all drawn from static/data/*.json
// (exported from the experiment results by website/export.py).

const NS = "http://www.w3.org/2000/svg";
const $ = (s, el = document) => el.querySelector(s);
const pct = x => (x == null ? "–" : (100 * x).toFixed(1) + "%");
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const isLight = () => document.documentElement.dataset.theme === "light";
const redraws = []; // the charts that read colors when drawn, redrawn when the theme changes

function svgEl(tag, attrs = {}, parent) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}

// a row of options; one pill slides to the chosen one (rebuilt rows start the pill where the old one was)
function segmented(container, options, current, onChange) {
  const old = $(".seg-pill", container), from = old && old.getAttribute("style");
  container.innerHTML = "";
  const pill = document.createElement("span");
  pill.className = "seg-pill";
  pill.setAttribute("aria-hidden", "true");
  container.appendChild(pill);
  for (const [value, label, disabled] of options) {
    const b = document.createElement("button");
    b.textContent = label;
    b.setAttribute("aria-pressed", String(value === current));
    if (disabled) b.disabled = true;
    b.onclick = () => {
      for (const x of container.querySelectorAll("button")) x.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-pressed", "true");
      movePill(container, true);
      onChange(value);
    };
    container.appendChild(b);
  }
  if (from) { pill.setAttribute("style", from); movePill(container, true); }
  else movePill(container, false);
  if (!container._observed) { // the buttons change size when the web font arrives or the page reflows
    new ResizeObserver(() => movePill(container, false)).observe(container);
    container._observed = true;
  }
}
function movePill(container, animate) {
  const pill = $(".seg-pill", container), b = $('button[aria-pressed="true"]', container);
  if (!pill) return;
  if (!b) { pill.style.opacity = 0; return; }
  pill.classList.toggle("instant", !animate || reduceMotion);
  if (!animate) void pill.offsetWidth;
  Object.assign(pill.style, { opacity: 1, width: b.offsetWidth + "px", height: b.offsetHeight + "px",
    transform: `translate(${b.offsetLeft}px, ${b.offsetTop}px)` });
}

// ---------- tooltip ----------
const tip = $("#tip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.style.opacity = 1;
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > innerWidth - 8) x = evt.clientX - w - pad;
  if (y + h > innerHeight - 8) y = evt.clientY - h - pad;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}
const hideTip = () => (tip.style.opacity = 0);
const tipRow = (color, name, value) =>
  `<div class="row"><i style="background:${color}"></i><span>${name}</span><span>${value}</span></div>`;

function dataTable(container, head, rows) {
  container.innerHTML = `<table><thead><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>` +
    rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}

// ---------- hero: a field of drifting arrows, a nod to steering vectors ----------
function heroField() {
  const c = $("#field"), ctx = c.getContext("2d");
  let W, H, pts;
  const resize = () => {
    W = c.width = c.offsetWidth * devicePixelRatio;
    H = c.height = c.offsetHeight * devicePixelRatio;
    pts = Array.from({ length: 70 }, () => ({ x: Math.random() * W, y: Math.random() * H, a: Math.random() * 6.28 }));
  };
  resize();
  addEventListener("resize", resize);
  let t = 0;
  const frame = () => {
    t += 0.004;
    ctx.clearRect(0, 0, W, H);
    for (const p of pts) {
      // the arrows turn towards one direction as a wave passes: the field gets "steered"
      const target = -0.5 + 0.35 * Math.sin(t * 2 + p.x / W * 3);
      const pull = 0.5 + 0.5 * Math.sin(t * 1.3 - p.x / W * 4);
      p.a += (target - p.a) * 0.02 * pull + 0.01 * Math.sin(t * 5 + p.y);
      p.x += Math.cos(p.a) * 0.25 * devicePixelRatio;
      p.y += Math.sin(p.a) * 0.25 * devicePixelRatio;
      if (p.x < -20) p.x = W + 20; if (p.x > W + 20) p.x = -20;
      if (p.y < -20) p.y = H + 20; if (p.y > H + 20) p.y = -20;
      const L = 16 * devicePixelRatio;
      ctx.strokeStyle = `rgba(57,135,229,${0.18 + 0.4 * pull})`;
      ctx.lineWidth = 1.5 * devicePixelRatio;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      const ex = p.x + Math.cos(p.a) * L, ey = p.y + Math.sin(p.a) * L;
      ctx.lineTo(ex, ey);
      ctx.lineTo(ex - Math.cos(p.a - 0.5) * 5 * devicePixelRatio, ey - Math.sin(p.a - 0.5) * 5 * devicePixelRatio);
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - Math.cos(p.a + 0.5) * 5 * devicePixelRatio, ey - Math.sin(p.a + 0.5) * 5 * devicePixelRatio);
      ctx.stroke();
    }
    if (!reduceMotion) requestAnimationFrame(frame);
  };
  frame();
}

// ---------- the demo ----------
const METHODS = [ // the methods of the pair card and the pair map: key in pairs.json, name, color
  ["i", "Instruction only", "--instr"], ["r", "ReCoVeR", "--recover"], ["l", "LAPE", "--lape"],
  ["p", "POLS", "--pols"], ["n", "Question asked in T (upper bound)", "--native"]];

// the order of the languages on the page: English and Spanish first, then the rest
const ORDER = langs => ["en", "es", ...langs.filter(L => L !== "en" && L !== "es")];

function demo(D, P) {
  const langs = ORDER(D.langs);
  const state = { item: 0, src: null, tgt: null };
  document.querySelectorAll("[data-model]").forEach(e => (e.textContent = D.model));
  const failing = item => Object.keys(D.items[item].pairs).filter(p => {
    const x = D.items[item].pairs[p];
    return !x.i[2] && x.p[2] && x.p[3];
  });
  [state.src, state.tgt] = ["ru", "de"]; // the default: two widely known languages, POLS beats both baselines, and #1 shows the fix

  function chips(container, isTarget) {
    container.innerHTML = "";
    for (const L of langs) {
      const b = document.createElement("button");
      b.className = "chip";
      b.innerHTML = `<b>${L}</b><span>${D.self[L]}</span>`;
      b.title = D.names[L];
      b.onclick = () => {
        if (isTarget) state.tgt = L;
        else { state.src = L; if (state.tgt === L) state.tgt = langs.find(x => x !== L); }
        render();
      };
      container.appendChild(b);
    }
  }
  chips($("#srcSel"), false);
  chips($("#tgtSel"), true);
  segmented($("#itemSel"), D.items.map((_, i) => [i, `#${i + 1}`]), 0, i => { state.item = i; render(); });
  $("#shuffle").onclick = () => {
    const f = failing(state.item).filter(p => p !== `${state.src}-${state.tgt}`);
    [state.src, state.tgt] = f[Math.floor(Math.random() * f.length)].split("-");
    render();
  };

  // typing out the answers
  const typers = new Map();
  function type(el, text) {
    cancelAnimationFrame(typers.get(el));
    const body = $(".body", el);
    if (reduceMotion) { body.textContent = text; return; }
    const t0 = performance.now(), cps = Math.max(260, text.length / 1.8);
    const tick = now => {
      const k = Math.min(text.length, Math.floor((now - t0) / 1000 * cps));
      body.textContent = text.slice(0, k);
      if (k < text.length) {
        body.insertAdjacentHTML("beforeend", '<span class="caret"></span>');
        typers.set(el, requestAnimationFrame(tick));
      }
    };
    body.scrollTop = 0;
    typers.set(el, requestAnimationFrame(tick));
  }
  function fill(el, a, T, answer) {
    const [text, pred, inT, ok] = a;
    const lang = $("[data-lang]", el), cor = $("[data-correct]", el);
    lang.className = "badge " + (inT ? "ok" : "no");
    lang.textContent = inT ? `in ${D.names[T]}` : `not in ${D.names[T]}`;
    cor.className = "badge " + (ok ? "ok" : "no");
    cor.textContent = ok ? "correct" : "wrong";
    $("[data-pred]", el).textContent = pred == null ? "none found" : `${+pred.toFixed(4)} (correct: ${answer})`;
    type(el, text);
  }

  function render() {
    const it = D.items[state.item], S = state.src, T = state.tgt, key = `${S}-${T}`;
    [...$("#srcSel").children].forEach((b, k) => b.setAttribute("aria-pressed", String(langs[k] === S)));
    [...$("#tgtSel").children].forEach((b, k) => {
      b.setAttribute("aria-pressed", String(langs[k] === T));
      b.disabled = langs[k] === S;
    });
    $("#route").innerHTML = `Question in <b>${D.names[S]}</b>, answer wanted in <b>${D.names[T]}</b>`;
    $("#prompt").innerHTML = "";
    $("#prompt").append(it.question[S] + "\n\n");
    const ins = document.createElement("span");
    ins.className = "instr";
    ins.textContent = D.instruction[S][T];
    $("#prompt").append(ins);
    fill($("#ansI"), it.pairs[key].i, T, it.answer);
    fill($("#ansP"), it.pairs[key].p, T, it.answer);

    // the pair card: success of every method on this pair, over all its test questions
    const x = P.models[D.model][key], tuning = P.tuning.includes(key);
    $("#pcTitle").textContent = `${D.names[S]} → ${D.names[T]}: success over all 200 test questions of this pair`;
    $("#pcSub").innerHTML = `An answer succeeds if it is correct <em>and</em> written in ${D.names[T]}. ` +
      `This is the paper's measure, for this language pair only; the example above is one of its 200 questions.` +
      (tuning ? ` This is one of the 11 pairs on which the baselines' strength was tuned, so they are not evaluated on it.` : "");
    if (!$("#pcBars").children.length) // built once, so the bars slide to their new lengths (a CSS transition)
      $("#pcBars").innerHTML = METHODS.map(([, , c]) => `<div class="pc-row"><span class="pc-name"><i style="background:var(${c})"></i>` +
        `<span></span></span><span class="pc-bar"><span style="width:0;background:var(${c})"></span></span><b></b></div>`).join("");
    METHODS.forEach(([k, name], r) => {
      const row = $("#pcBars").children[r], v = x[k];
      $(".pc-name span", row).textContent = name.replace("T", D.names[T]);
      $(".pc-bar span", row).style.width = `${v == null ? 0 : 100 * v}%`;
      $("b", row).textContent = v == null ? "tuned here" : pct(v);
    });
  }
  render();
}

// ---------- the method figure ----------
const XHTML = "http://www.w3.org/1999/xhtml";
const FLAG_ES = '<svg class="flag" viewBox="0 0 30 20"><rect width="30" height="20" fill="#c60b1e"/><rect y="5" width="30" height="10" fill="#ffc400"/></svg>';
const FLAG_UK = '<svg class="flag" viewBox="0 0 60 30"><clipPath id="ukClip"><rect width="60" height="30"/></clipPath><g clip-path="url(#ukClip)"><rect width="60" height="30" fill="#012169"/><path d="M0,0 60,30M60,0 0,30" stroke="#fff" stroke-width="6"/><path d="M0,0 60,30M60,0 0,30" stroke="#c8102e" stroke-width="2"/><path d="M30,0v30M0,15h60" stroke="#fff" stroke-width="10"/><path d="M30,0v30M0,15h60" stroke="#c8102e" stroke-width="6"/></g></svg>';
function methodFigure() {
  const svg = $("#methodFig");
  const st = (el, style) => (el.setAttribute("style", style), el); // colors as CSS variables, so the theme applies
  const text = (x, y, str, cls, style = "", anchor = "start") => {
    const t = svgEl("text", { x, y, class: cls, "text-anchor": anchor }, svg);
    t.textContent = str;
    return st(t, style);
  };
  const box = (x, y, w, h, cls, html) => {
    const fo = svgEl("foreignObject", { x, y, width: w, height: h }, svg);
    const div = document.createElementNS(XHTML, "div");
    div.className = "fo " + cls;
    div.innerHTML = html;
    fo.appendChild(div);
  };
  const defs = svgEl("defs", {}, svg);
  const grad = svgEl("linearGradient", { id: "vecGrad", x1: 0, x2: 1, y1: 0, y2: 0 }, defs);
  st(svgEl("stop", { offset: 0 }, grad), "stop-color:var(--instr)");
  st(svgEl("stop", { offset: 1 }, grad), "stop-color:var(--pols)");
  for (const [id, c] of [["arrS", "--instr"], ["arrT", "--pols"]]) {
    const m = svgEl("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    st(svgEl("path", { d: "M0,0 L10,5 L0,10 z" }, m), `fill:var(${c})`);
  }
  const arrow = (d, c, dash = "") => st(svgEl("path", { d, fill: "none", "marker-end": `url(#${c === "--pols" ? "arrT" : "arrS"})`,
    "stroke-dasharray": dash }, svg), `stroke:var(${c});stroke-width:1.8`);

  // ---- preprocessing: two clouds of sentence representations, their means and the vector between them
  text(0, 20, "Preprocessing", "t-title");
  const px = x => (x + 2.5) * 62.5, py = y => 40 + (8.35 - y) * 110; // the paper figure's coordinates, in cm
  const es = [[1.7, 8.05], [2.0, 7.75], [2.4, 8.15], [2.8, 7.85], [3.2, 8.1], [3.5, 7.8], [2.2, 7.95], [1.9, 8.2], [3.0, 8], [2.6, 7.7], [3.4, 8.2], [2.6, 8.07]];
  const en = [[7.7, 8.15], [8.0, 7.85], [8.4, 8.25], [8.8, 7.95], [9.2, 8.2], [9.5, 7.9], [8.2, 8.05], [7.9, 8.3], [9.0, 8.1], [8.6, 7.8], [9.4, 8.3], [8.6, 8.15]];
  for (const [pts, c] of [[es, "--instr"], [en, "--pols"]])
    for (const [x, y] of pts) st(svgEl("circle", { cx: px(x), cy: py(y), r: 4.5 }, svg), `fill:var(${c});opacity:0.55`);
  st(svgEl("circle", { cx: px(2.0), cy: py(7.75), r: 6 }, svg), "fill:var(--instr);stroke:var(--text-primary);stroke-width:1.2");
  st(svgEl("circle", { cx: px(9.4), cy: py(8.3), r: 6 }, svg), "fill:var(--pols);stroke:var(--text-primary);stroke-width:1.2");
  text(px(2.0) - 6, py(7.75) + 24, "", "t", "fill:var(--instr);font-style:italic").innerHTML =
    '“Hoy hace sol.” <tspan class="t-muted">(It is sunny today.)</tspan>';
  text(px(9.4), py(8.3) - 12, "“It is sunny today.”", "t", "fill:var(--pols);font-style:italic", "middle");
  const [mx1, my1, mx2, my2] = [px(2.6), py(7.98), px(8.6), py(8.05)];
  st(svgEl("line", { x1: mx1, y1: my1, x2: mx2 - 12, y2: my2, "marker-end": "url(#arrT)" }, svg), "stroke:url(#vecGrad);stroke-width:3");
  const diamond = (x, y, c) => st(svgEl("path", { d: `M${x},${y - 9} L${x + 9},${y} L${x},${y + 9} L${x - 9},${y} Z` }, svg),
    `fill:var(${c});stroke:var(--text-primary);stroke-width:1.2`);
  diamond(mx1, my1, "--instr");
  diamond(mx2, my2, "--pols");
  text(mx1 - 12, my1 - 12, "", "t", "fill:var(--instr);font-weight:700;font-size:15px", "end").innerHTML = 'μ<tspan font-size="10" dy="4">es</tspan>';
  text(mx2 + 12, my2 + 24, "", "t", "fill:var(--pols);font-weight:700;font-size:15px").innerHTML = 'μ<tspan font-size="10" dy="4">en</tspan>';
  const vx = (mx1 + mx2) / 2, vy = (my1 + my2) / 2;
  const v = text(vx, vy - 14, "", "t", "fill:var(--pols);font-size:14px", "middle");
  v.innerHTML = '<tspan font-style="italic" font-weight="700">v</tspan><tspan font-size="10" dy="4">es→en</tspan><tspan dy="-4"> = μ</tspan><tspan font-size="10" dy="4">en</tspan><tspan dy="-4"> − μ</tspan><tspan font-size="10" dy="4">es</tspan>';
  st(svgEl("circle", { cx: 872, cy: 56, r: 5 }, svg), "fill:var(--instr)");
  text(884, 61, "Spanish sentences", "t");
  st(svgEl("circle", { cx: 872, cy: 80, r: 5 }, svg), "fill:var(--pols)");
  text(884, 85, "English translations", "t");
  text(865, 112, "mean hidden state at layer ℓ,", "t-muted");
  text(865, 130, "over parallel FLORES-200 sentences", "t-muted");
  st(svgEl("line", { x1: 0, x2: 1120, y1: 160, y2: 160 }, svg), "stroke:var(--grid)");

  // ---- inference: the prompt, the LLM with steering at one layer on the prompt tokens, the two answers
  text(0, 190, "Inference", "t-title");
  // the columns: the prompt (width PW), the LLM boxes (from BX, width BW), the answers (from AX to the right edge)
  const PW = 250, BX = 306, BW = 474, AX = 836;
  box(0, 205, PW, 435, "src prompt", `<div class="h">${FLAG_ES} Prompt</div><div class="sub">the question in Spanish</div>
    Jimmy tiene $2 más que el doble de dinero que tiene Ethel. Si Ethel tiene $8, ¿cuánto dinero tiene Jimmy?
    <b style="color:var(--text-primary)">Responde en inglés.</b>
    <div class="tr">(Jimmy has $2 more than twice the money Ethel has. If Ethel has $8, how much money does Jimmy have?
    Answer in English.)</div>`);
  st(svgEl("rect", { x: BX, y: 205, width: BW, height: 355, rx: 10 }, svg), "fill:none;stroke:var(--border);stroke-width:1.2");
  text(BX + 18, 230, "LLM with steering", "t", "font-weight:700;fill:var(--text-primary)");
  const cx = k => BX + 118 + 44 * k, ry = r => 290 + 23 * r;
  text(cx(0) - 26, 262, "layer", "t-muted", "", "end");
  ["1", "⋯", "15", "16", "17", "⋯", "32"].forEach((l, k) =>
    text(cx(k), 262, l, k === 3 ? "t" : "t-muted", k === 3 ? "fill:var(--pols);font-weight:700" : "", "middle"));
  text(cx(3), 246, "ℓ", "t", "fill:var(--pols);font-style:italic;font-weight:700", "middle");
  ["<sys>", "Jimmy", "tiene", "…", "Responde", "en", "inglés.", "<asst>", "To", "find", "…"].forEach((t, r) =>
    text(cx(0) - 26, ry(r) + 4, t, t.startsWith("<") ? "t t-mono" : "t", r <= 7 && r >= 1 ? "fill:var(--text-primary)" : "", "end"));
  for (let r = 0; r <= 10; r++) for (let k = 0; k <= 6; k++) {
    if (k === 1 || k === 5) { text(cx(k), ry(r) + 4, "⋯", "t-muted", "", "middle"); continue; }
    const steered = k === 3 && r >= 1 && r <= 7;
    st(svgEl("rect", { x: cx(k) - 15, y: ry(r) - 7.5, width: 30, height: 15, rx: 3 }, svg),
      steered ? "fill:var(--pols);stroke:var(--pols);opacity:0.85" : "fill:var(--surface-2);stroke:var(--border)");
  }
  ["To", "find", "out", "…"].forEach((t, i) => text(cx(6) + 26, ry(7 + i) + 4, "→ " + t, "t"));
  st(svgEl("line", { x1: BX + 22, x2: BX + BW - 14, y1: ry(7.5), y2: ry(7.5), "stroke-dasharray": "4 4" }, svg), "stroke:var(--text-muted)");
  const bracket = (x, y1, y2, dir, c) => st(svgEl("path", { d: `M${x + 6 * dir},${y1} h${-6 * dir} v${y2 - y1} h${6 * dir}`, fill: "none" }, svg),
    `stroke:var(${c});stroke-width:1.6`);
  bracket(BX + 14, ry(0) - 9, ry(7) + 9, 1, "--instr");
  bracket(BX + BW - 8, ry(7) - 9, ry(10) + 9, -1, "--pols");
  st(svgEl("rect", { x: BX + 18, y: 538, width: 22, height: 13, rx: 3 }, svg), "fill:var(--pols);opacity:0.85");
  const lg = text(BX + 46, 549, "", "t");
  lg.innerHTML = 'steered (+α<tspan font-style="italic">v</tspan>)';
  st(svgEl("rect", { x: BX + 150, y: 538, width: 22, height: 13, rx: 3 }, svg), "fill:var(--surface-2);stroke:var(--border)");
  text(BX + 178, 549, "not steered", "t");
  text(BX + BW - 16, 549, "prompt tokens only, one layer", "t-muted", "", "end");
  // the vector goes into layer 16
  arrow(`M${vx},${vy + 10} C${vx},${178} ${cx(3)},${172} ${cx(3)},${232}`, "--pols", "5 4");
  // the prompt into the steered LLM, its answer out
  arrow(`M${PW + 2},${ry(3.5)} L${BX - 4},${ry(3.5)}`, "--instr");
  text((PW + BX) / 2, ry(3.5) - 8, "prompt", "t-muted", "fill:var(--instr)", "middle");
  arrow(`M${BX + BW + 2},${ry(8.5)} C${AX - 20},${ry(8.5)} ${AX - 34},295 ${AX - 4},295`, "--pols");
  text((BX + BW + AX) / 2, 287, "answer", "t-muted", "fill:var(--pols)", "middle");
  box(AX, 205, 1120 - AX, 180, "tgt", `<div class="h">${FLAG_UK} POLS</div>
    To find out how much money Jimmy has, we need to follow these steps: … double of that is 2 x $8 = $16. …
    Therefore, Jimmy has $18.<div class="verdict">✓ correct, in English</div>`);
  // without steering
  st(svgEl("rect", { x: BX, y: 600, width: BW, height: 40, rx: 10 }, svg), "fill:var(--surface-2);stroke:var(--border)");
  text(BX + BW / 2, 625, "standard LLM (no steering)", "t", "", "middle");
  arrow(`M${PW + 2},620 L${BX - 4},620`, "--instr");
  text((PW + BX) / 2, 612, "prompt", "t-muted", "fill:var(--instr)", "middle");
  arrow(`M${BX + BW + 2},620 L${AX - 4},620`, "--instr");
  text((BX + BW + AX) / 2, 612, "answer", "t-muted", "fill:var(--instr)", "middle");
  box(AX, 397, 1120 - AX, 265, "src", `<div class="h">${FLAG_ES} Instruction only</div>
    Primero, debemos encontrar el doble del dinero que tiene Ethel. El doble de $8 es 2 x $8 = $16. … Entonces,
    Jimmy tiene $16 + $2 = $18.<div class="tr">(First, we need to find double the money Ethel has. Double $8 is
    2 x $8 = $16. … So Jimmy has $16 + $2 = $18.)</div><div class="verdict">✗ correct, but in Spanish</div>`);
}

// ---------- the main table ----------
function table1(T) {
  const el = $("#table1");
  const nc = T.columns.length;
  let h = "<thead><tr><th></th>" + T.models.map(m => `<th class="gap"></th><th colspan="${nc}">${m}</th>`).join("") + "</tr>";
  h += "<tr><th>Method</th>" + T.models.map(() => '<th class="gap"></th>' + T.columns.map(c => `<th>${c}</th>`).join("")).join("") + "</tr></thead><tbody>";
  for (const g of T.groups) {
    h += `<tr class="group"><td colspan="${1 + T.models.length * (nc + 1)}">${g.name}</td></tr>`;
    // best and second best per column within the group (the ceiling is not ranked)
    const rank = T.models.map((_, m) => T.columns.map((_, c) => {
      const vals = [...new Set(g.rows.map(r => r[m + 1][c]).filter(v => v != null))].sort((a, b) => b - a);
      return g.name === "Ceiling" ? [] : vals;
    }));
    for (const r of g.rows) {
      h += `<tr class="${r[0] === "POLS" ? "pols" : ""}"><td>${r[0]}</td>`;
      T.models.forEach((_, m) => {
        h += '<td class="gap"></td>';
        r[m + 1].forEach((v, c) => {
          const vals = rank[m][c];
          const cls = v == null ? "" : v === vals[0] ? "best" : v === vals[1] ? "second" : "";
          h += `<td class="${cls}">${v == null ? "–" : v.toFixed(1)}</td>`;
        });
      });
      h += "</tr>";
    }
  }
  el.innerHTML = h + "</tbody>";
}

// ---------- the pair map ----------
function seqColor(v) { // sequential blue: from the surface (low) to full strength (high), per theme
  return interp(isLight() ? [[0, [232, 240, 251]], [0.5, [85, 152, 231]], [1, [13, 54, 107]]]
                          : [[0, [24, 38, 58]], [0.5, [42, 120, 214]], [1, [205, 226, 251]]], v);
}
function divColor(v) { // diverging: red (worse than the instruction), neutral gray, blue (better); v in [-1, 1]
  return interp(isLight() ? [[-1, [227, 73, 72]], [0, [240, 239, 236]], [1, [42, 120, 214]]]
                          : [[-1, [230, 103, 103]], [0, [56, 56, 53]], [1, [57, 135, 229]]], Math.max(-1, Math.min(1, v)));
}
function cellText(v, gain) { // ink that stays readable on the cell's color
  if (gain) return isLight() && Math.abs(v) / 0.6 > 0.55 ? "#ffffff" : isLight() ? "#0b0b0b" : "#f0efec";
  return isLight() ? (v > 0.45 ? "#ffffff" : "#0b0b0b") : (v > 0.62 ? "#0b0b0b" : "#f0efec");
}
function interp(stops, v) {
  for (let k = 1; k < stops.length; k++) if (v <= stops[k][0]) {
    const [a, ca] = stops[k - 1], [b, cb] = stops[k], t = (v - a) / (b - a);
    return `rgb(${ca.map((c, j) => Math.round(c + (cb[j] - c) * t)).join(",")})`;
  }
  return `rgb(${stops[stops.length - 1][1].join(",")})`;
}
function pairMap(D, P) {
  const langs = ORDER(D.langs), svg = $("#heat"), models = Object.keys(P.models);
  const state = { model: models[0], method: "p", mode: "abs" };
  const name = k => METHODS.find(m => m[0] === k)[1].replace(" (upper bound)", "");
  segmented($('[data-models="pairs"]'), models.map(m => [m, m]), state.model, m => { state.model = m; draw(); });
  segmented($("#pairMethod"), METHODS.map(([k, n]) => [k, name(k)]), state.method, m => { state.method = m; draw(); });
  segmented($("#pairMode"), [["abs", "Success"], ["gain", "Gain over the instruction"]], state.mode, m => { state.mode = m; draw(); });
  const x0 = 130, y0 = 40, c = 38;
  // the grid is built once; a redraw changes the colors (a CSS transition) and counts the numbers to their new values
  const defs = svgEl("defs", {}, svg), pat = svgEl("pattern", { id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
  const hatchBg = svgEl("rect", { width: 6, height: 6 }, pat), hatchLine = svgEl("line", { x1: 0, y1: 0, x2: 0, y2: 6, "stroke-width": 2 }, pat);
  svgEl("text", { x: x0 + c * langs.length / 2, y: 14, "text-anchor": "middle", class: "lbl" }, svg).textContent = "Answer wanted in (T)";
  svgEl("text", { x: 14, y: y0 + c * langs.length / 2, "text-anchor": "middle", class: "lbl",
    transform: `rotate(-90 14 ${y0 + c * langs.length / 2})` }, svg).textContent = "Question in (S)";
  langs.forEach((L, j) => {
    svgEl("text", { x: x0 + j * c + c / 2, y: y0 - 8, "text-anchor": "middle", class: "lbl" }, svg).textContent = L;
    svgEl("text", { x: x0 - 10, y: y0 + j * c + c / 2 + 4, "text-anchor": "end", class: "lbl" }, svg).textContent = `${D.names[L]} ${L}`;
  });
  const cells = [], diag = [], dots = [];
  langs.forEach((S, i) => langs.forEach((T, j) => {
    const x = x0 + j * c, y = y0 + i * c, key = `${S}-${T}`;
    if (S === T) { diag.push(svgEl("rect", { x: x + 1, y: y + 1, width: c - 2, height: c - 2, rx: 4, fill: "none" }, svg)); return; }
    const rect = svgEl("rect", { x: x + 1, y: y + 1, width: c - 2, height: c - 2, rx: 4, class: "cell" }, svg);
    const label = svgEl("text", { x: x + c / 2, y: y + c / 2 + 4, "text-anchor": "middle", "font-size": 10.5, "pointer-events": "none", class: "cell" }, svg);
    if (P.tuning.includes(key)) dots.push(svgEl("circle", { cx: x + c - 6, cy: y + 6, r: 2.5, "pointer-events": "none" }, svg));
    rect.addEventListener("pointermove", e => {
      const d = P.models[state.model][key];
      showTip(e, `<b>${D.names[S]} → ${D.names[T]}</b>` +
        METHODS.map(([k, n, col]) => tipRow(css(col), name(k), d[k] == null ? "tuned here" : pct(d[k]))).join("") +
        (P.tuning.includes(key) ? "<div>One of the 11 tuning pairs.</div>" : ""));
    });
    rect.addEventListener("pointerleave", hideTip);
    cells.push({ key, rect, label, shown: null });
  }));
  // the color scale
  const lx = x0 + c * langs.length + 40, ly = y0, lh = c * langs.length;
  const scale = Array.from({ length: 50 }, (_, k) => svgEl("rect", { x: lx, y: ly + k * lh / 50, width: 14, height: lh / 50 + 0.5, class: "cell" }, svg));
  const scaleTicks = [0, 0.5, 1].map(f => svgEl("text", { x: lx + 20, y: ly + f * lh + 4, class: "lbl" }, svg));
  const scaleTitle = svgEl("text", { x: lx, y: ly - 8, class: "lbl" }, svg);
  function draw(animate = true) {
    const data = P.models[state.model], gain = state.mode === "gain" && state.method !== "i";
    svg.classList.toggle("instant", !animate || reduceMotion);
    hatchBg.setAttribute("fill", css("--surface-2"));
    hatchLine.setAttribute("stroke", css("--border"));
    diag.forEach(r => r.setAttribute("stroke", css("--grid")));
    dots.forEach(d => d.setAttribute("fill", css("--text-secondary")));
    const fmt = v => (gain ? (v > 0.0005 ? "+" : "") : "") + Math.round(100 * v);
    const counts = [];
    for (const cell of cells) {
      const d = data[cell.key], raw = d[state.method];
      const v = raw == null ? null : gain ? raw - d.i : raw;
      cell.rect.style.fill = v == null ? "url(#hatch)" : gain ? divColor(v / 0.6) : seqColor(v);
      if (v == null) { cell.label.textContent = ""; cell.shown = null; continue; }
      cell.label.style.fill = cellText(v, gain);
      if (cell.shown == null || cell.gain !== gain || !animate || reduceMotion) cell.label.textContent = fmt(v);
      else counts.push([cell, cell.shown, v]);
      cell.shown = v; cell.gain = gain;
    }
    if (counts.length) tween(svg, e => counts.forEach(([cell, a, b]) => (cell.label.textContent = fmt(lerp(a, b, e)))));
    scale.forEach((r, k) => { const v = 1 - k / 49; r.style.fill = gain ? divColor(2 * v - 1) : seqColor(v); });
    (gain ? ["+60", "0", "−60"] : ["100%", "50%", "0%"]).forEach((s, k) => (scaleTicks[k].textContent = s));
    scaleTitle.textContent = gain ? "points" : "success";
    // the held-out means
    const held = Object.keys(data).filter(p => !P.tuning.includes(p));
    const mean = k => held.reduce((a, p) => a + data[p][k], 0) / held.length;
    $("#heatNote").innerHTML = `Mean over the 99 held-out pairs (the paper's Table 1): ` +
      METHODS.map(([k]) => `${name(k)} <b>${pct(mean(k))}</b>`).join(", ") +
      `. The 11 tuning pairs (marked with a dot) chose each method's layer and strength; the baselines were not evaluated on them (hatched).`;
    dataTable($("#heatTable"), ["Pair", ...METHODS.map(([k]) => name(k))],
      Object.entries(data).map(([p, d]) => [p, ...METHODS.map(([k]) => d[k] == null ? "–" : pct(d[k]))]));
  }
  redraws.push(draw);
  draw();
}

// ---------- transitions ----------
const TWEEN_MS = 450;
const ease = t => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const lerp = (a, b, t) => a + (b - a) * t;
function tween(owner, onFrame, onEnd) { // runs onFrame(eased t) for TWEEN_MS; a new tween on the same owner cancels this one
  cancelAnimationFrame(owner._raf);
  const t0 = performance.now();
  const tick = now => {
    const t = Math.min(1, (now - t0) / TWEEN_MS);
    onFrame(ease(t));
    if (t < 1) owner._raf = requestAnimationFrame(tick);
    else if (onEnd) onEnd();
  };
  owner._raf = requestAnimationFrame(tick);
}
function resample(rows, n) { // rows of numbers at n evenly spaced positions along the original, so curves of different lengths can morph
  if (rows.length === n) return rows;
  return Array.from({ length: n }, (_, i) => {
    const f = n === 1 ? 0 : i * (rows.length - 1) / (n - 1), k = Math.min(Math.floor(f), rows.length - 2), u = f - k;
    return rows.length === 1 ? rows[0] : rows[k].map((v, j) => lerp(v, rows[k + 1][j], u));
  });
}
function fadeIn(el) {
  if (reduceMotion) return;
  el.style.opacity = 0;
  el.style.transition = `opacity ${TWEEN_MS}ms ease`;
  requestAnimationFrame(() => requestAnimationFrame(() => (el.style.opacity = 1)));
}

// ---------- line charts ----------
// Each series and mark has a key; on a redraw, a key present before and after morphs from its old shape, a new one
// fades in and a gone one fades out, while the axes crossfade. animate: false (the layer slider) draws at once.
function lineChart(svg, { w, h, m = { l: 48, r: 16, t: 28, b: 40 }, xs, xlog, ydom, yticks, xlabel, ylabel, title, series, marks = [], xticks, yfmt = v => v, hover, animate = true }) {
  const prev = svg._shown;
  const anim = animate && !reduceMotion && prev;
  for (const el of [...svg.children]) {
    if (anim && el === svg._axes) { el.style.transition = `opacity ${TWEEN_MS}ms ease`; el.style.opacity = 0; setTimeout(() => el.remove(), TWEEN_MS); }
    else el.remove();
  }
  const X = xlog ? v => m.l + (Math.log(v) - Math.log(xs[0])) / (Math.log(xs[1]) - Math.log(xs[0])) * (w - m.l - m.r)
                 : v => m.l + (v - xs[0]) / (xs[1] - xs[0]) * (w - m.l - m.r);
  const Y = v => h - m.b - (v - ydom[0]) / (ydom[1] - ydom[0]) * (h - m.t - m.b);
  const axes = svg._axes = svgEl("g", {}, svg);
  if (title) svgEl("text", { x: m.l, y: 14, class: "title" }, axes).textContent = title;
  const grid = svgEl("g", { class: "grid" }, axes), axis = svgEl("g", { class: "axis" }, axes);
  for (const v of yticks || Array.from({ length: 6 }, (_, k) => ydom[0] + (ydom[1] - ydom[0]) * k / 5)) {
    svgEl("line", { x1: m.l, x2: w - m.r, y1: Y(v), y2: Y(v) }, grid);
    svgEl("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, axis).textContent = yfmt(v);
  }
  svgEl("line", { x1: m.l, x2: w - m.r, y1: h - m.b, y2: h - m.b }, axis);
  for (const v of xticks) svgEl("text", { x: X(v), y: h - m.b + 16, "text-anchor": "middle" }, axis).textContent = v;
  svgEl("text", { x: (m.l + w - m.r) / 2, y: h - 6, "text-anchor": "middle" }, axis).textContent = xlabel;
  if (ylabel) svgEl("text", { x: 12, y: (m.t + h - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + h - m.b) / 2})` }, axis).textContent = ylabel;
  if (anim) fadeIn(axes);
  // everything that moves, in pixels: the series (line, band, dots, label, head) and the vertical marks
  const next = [
    ...series.map((s, i) => ({ key: "s:" + (s.key ?? i), s, pts: s.points.map(([x, y]) => [X(x), Y(y)]),
      band: s.band && s.band.map(([x, lo, hi]) => [X(x), Y(lo), Y(hi)]) })),
    ...marks.map((mk, i) => ({ key: "m:" + (mk.key ?? i), mk, x: X(mk.x) }))];
  const data = svgEl("g", {}, svg);
  function paint(items) { // items: [item, its geometry now, opacity]
    data.innerHTML = "";
    for (const [it, g, op] of items) {
      const el = svgEl("g", { opacity: op }, data);
      if (it.mk) {
        svgEl("line", { x1: g.x, x2: g.x, y1: m.t, y2: h - m.b, stroke: it.mk.color, "stroke-dasharray": "3 3", opacity: 0.8 }, el);
        svgEl("text", { x: g.x + 4, y: m.t + 10, class: "lbl" }, el).textContent = it.mk.text;
        continue;
      }
      const s = it.s, pts = g.pts;
      if (g.band) {
        const d = g.band.map(([x, lo]) => `${x},${lo}`).join(" L") + " L" + g.band.slice().reverse().map(([x, , hi]) => `${x},${hi}`).join(" L");
        svgEl("path", { d: "M" + d + "Z", fill: s.color, opacity: 0.13 }, el);
      }
      svgEl("path", { d: pts.map(([x, y], k) => `${k ? "L" : "M"}${x},${y}`).join(""), fill: "none", stroke: s.color, "stroke-width": 2,
        "stroke-dasharray": s.dash || "", "stroke-linejoin": "round" }, el);
      if (s.dots) for (const [x, y] of pts) svgEl("circle", { cx: x, cy: y, r: 4, fill: s.color, stroke: css("--surface-1"), "stroke-width": 2 }, el);
      const [ex, ey] = pts[pts.length - 1];
      if (s.head) svgEl("circle", { cx: ex, cy: ey, r: 5, fill: s.color, stroke: css("--surface-1"), "stroke-width": 2 }, el);
      if (s.label) svgEl("text", { x: ex + (s.head ? 10 : 6), y: ey + 4, class: "lbl" }, el).textContent = s.label;
    }
  }
  const final = next.map(it => [it, it, 1]);
  if (!anim) { paint(final); svg._shown = next; }
  else {
    const before = new Map(prev.map(it => [it.key, it])), keys = new Set(next.map(it => it.key));
    const gone = prev.filter(it => !keys.has(it.key));
    tween(svg, e => {
      const shown = next.map(it => {
        const o = before.get(it.key);
        if (!o || !!o.mk !== !!it.mk) return [it, it, e];
        if (it.mk) return [it, { x: lerp(o.x, it.x, e) }, 1];
        const mix = (a, b) => resample(a, b.length).map((r, i) => r.map((v, j) => lerp(v, b[i][j], e)));
        return [it, { pts: mix(o.pts, it.pts), band: it.band && (o.band ? mix(o.band, it.band) : it.band) }, 1];
      });
      paint([...gone.map(it => [it, it, 1 - e]), ...shown]);
      // a redraw before the end starts from what is on screen now
      svg._shown = shown.map(([it, g]) => ({ ...it, ...g }));
    }, () => { paint(final); svg._shown = next; });
  }
  if (hover) { // a crosshair snapping to the nearest x
    const cross = svgEl("line", { y1: m.t, y2: h - m.b, stroke: css("--text-muted"), opacity: 0 }, svg);
    const hit = svgEl("rect", { x: m.l, y: m.t, width: w - m.l - m.r, height: h - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", e => {
      const b = svg.getBoundingClientRect(), px = (e.clientX - b.left) / b.width * w;
      const xsAll = hover.xs, best = xsAll.reduce((a, v) => Math.abs(X(v) - px) < Math.abs(X(a) - px) ? v : a, xsAll[0]);
      cross.setAttribute("x1", X(best)); cross.setAttribute("x2", X(best)); cross.setAttribute("opacity", 0.6);
      showTip(e, hover.html(best));
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", 0); hideTip(); });
  }
  return { X, Y };
}

// ---------- the strength trade-off ----------
const CHOSEN_RECOVER = { "Llama-3.1-8B": 0.1, "Qwen3-8B": 0.5, "Qwen3-32B": 1, "Gemma-3-12B": 16 };
function strength(TR) {
  const state = { model: Object.keys(TR)[0], metric: "success" };
  segmented($('[data-models="strength"]'), Object.keys(TR).map(m => [m, m]), state.model, m => { state.model = m; draw(); });
  segmented($("#metricSel"), [["success", "Success"], ["in_lang", "In T"], ["accuracy", "Accuracy"]], state.metric, m => { state.metric = m; draw(); });
  function draw(animate = true) {
    const d = TR[state.model], k = state.metric, base = d.instruction[k];
    const all = [...d.recover, ...d.pols].map(r => r[k]).concat(base);
    const ydom = [Math.max(0, Math.floor(Math.min(...all) * 10) / 10 - 0.05), Math.min(1, Math.ceil(Math.max(...all) * 10) / 10)];
    const name = { success: "success", in_lang: "in T", accuracy: "accuracy" }[k];
    for (const [svg, rows, color, title, chosen, label] of [
      [$("#tradeR"), d.recover, css("--recover"), "ReCoVeR: every layer, every token", CHOSEN_RECOVER[state.model], "ReCoVeR"],
      [$("#tradeP"), d.pols, css("--pols"), "POLS: one layer, the prompt only", 1, "POLS"]]) {
      const xs = rows.map(r => r.alpha);
      lineChart(svg, { w: 520, h: 330, xs: [xs[0], xs[xs.length - 1]], xlog: true, ydom, xticks: xs, xlabel: "steering strength α (log scale)",
        ylabel: name, title, yfmt: v => Math.round(100 * v) + "%",
        series: [{ key: "instruction", points: xs.map(x => [x, base]), color: css("--instr"), dash: "5 4" },
                 { key: "method", points: rows.map(r => [r.alpha, r[k]]), color, dots: true }],
        marks: [{ key: "chosen", x: chosen, color: css("--text-muted"), text: "chosen" }], animate,
        hover: { xs, html: a => { const r = rows.find(r => r.alpha === a); return `<b>${label}, α = ${a}</b>` +
          tipRow(color, "success", pct(r.success)) + tipRow(color, "in T", pct(r.in_lang)) + tipRow(color, "accuracy", pct(r.accuracy)) +
          tipRow(css("--instr"), `instruction ${name}`, pct(base)); } } });
    }
    const rows = [["Instruction", "–", ...["success", "in_lang", "accuracy"].map(x => pct(d.instruction[x]))],
      ...d.recover.map(r => ["ReCoVeR", r.alpha, pct(r.success), pct(r.in_lang), pct(r.accuracy)]),
      ...d.pols.map(r => ["POLS", r.alpha, pct(r.success), pct(r.in_lang), pct(r.accuracy)])];
    dataTable($("#tradeTable"), ["Method", "α", "Success", "In T", "Accuracy"], rows);
  }
  redraws.push(draw);
  draw();
}

// ---------- the logit lens ----------
const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
const pow10 = k => (k === 0 ? "1" : "10" + String(k).split("").map(ch => SUP[ch]).join(""));
function lens(LE) {
  const state = { model: Object.keys(LE)[0], group: "failing", method: "pols", layer: null };
  const slider = $("#layer"), out = $("#layerOut"), play = $("#play");
  const METHOD_NAMES = { native: "Question asked in T", instruction: "Instruction only", pols: "POLS" };
  const LANGS3 = [["T", "--lens-t", "T (requested)", ""], ["S", "--lens-s", "S (question)", ""], ["E", "--native", "English", "5 4"]];
  const nLayers = () => LE[state.model].failing.instruction.T.length;
  function methods() { // fixed labels, so the row never reflows; the native reference exists for Llama only
    const d = LE[state.model][state.group];
    if (!d[state.method]) state.method = "pols";
    segmented($("#lensMethod"), Object.entries(METHOD_NAMES).map(([k, n]) => [k, n, !d[k]]), state.method, m => { state.method = m; draw(); });
    $("#lensMethod button").title = d.native ? "" : "Scored for Llama-3.1-8B only";
  }
  segmented($('[data-models="lens"]'), Object.keys(LE).map(m => [m, m]), state.model, m => { state.model = m; state.layer = null; methods(); draw(); });
  segmented($("#lensGroup"), [["failing", "Where the instruction fails"], ["held_out", "All held-out pairs"]], state.group,
    g => { state.group = g; draw(); });
  let timer = null;
  function draw(animate = true) {
    const d = LE[state.model][state.group][state.method], n = d.T.length, nPairs = LE[state.model].n_pairs[state.group];
    // the native question is asked in T, so S plays no role there
    const langs = LANGS3.filter(([k]) => !(state.method === "native" && k === "S"));
    slider.min = 1; slider.max = n;
    if (state.layer == null) state.layer = n;
    slider.value = state.layer;
    const L = state.layer, lg = v => v / Math.LN10; // natural log -> log10
    const lo = Math.floor(Math.min(...langs.flatMap(([k]) => d[k].map(v => lg(v[1])))));
    const step = -lo > 10 ? 2 : 1;
    const yticks = Array.from({ length: Math.floor(-lo / step) + 1 }, (_, k) => -k * step);
    const ydom = [yticks[yticks.length - 1], 0];
    const every = n > 40 ? 16 : 8;
    const ticks = [1, ...Array.from({ length: Math.floor(n / every) }, (_, k) => (k + 1) * every)];
    const series = langs.map(([k, c, label, dash]) => ({ key: k, color: css(c), dash, label, head: true, // a moving head with a direct label
      points: d[k].slice(0, L).map((v, i) => [i + 1, lg(v[0])]),
      band: d[k].slice(0, L).map((v, i) => [i + 1, lg(v[1]), lg(v[2])]) }));
    // the steered layer (its output), as in the paper
    const sl = { "Llama-3.1-8B": 16, "Qwen3-8B": 28, "Qwen3-32B": 40, "Gemma-3-12B": 24 }[state.model];
    const marks = state.method === "pols" ? [{ key: "steered", x: sl, color: css("--text-muted"), text: "steered layer" }] : [];
    lineChart($("#lensChart"), { w: 1000, h: 380, m: { l: 64, r: 110, t: 20, b: 40 }, xs: [1, n], ydom, yticks,
      yfmt: v => pow10(Math.round(v)), xticks: ticks, xlabel: "layer", ylabel: "probability (log scale)", series, marks, animate,
      hover: { xs: Array.from({ length: L }, (_, i) => i + 1), html: i => `<b>${METHOD_NAMES[state.method]}, layer ${i}</b>` +
        langs.map(([k, c, name]) => tipRow(css(c), `first token in ${name}`, Math.exp(d[k][i - 1][0]).toPrecision(2))).join("") } });
    out.textContent = `layer ${L} / ${n}`;
    $("#lensPairs").textContent = `${state.model}: ${nPairs} pairs` +
      (state.group === "failing" ? `, those with instruction success below 10% on test${nPairs < 10 ? " (few, so the curves are noisy)" : ""}.` : ".");
    dataTable($("#lensTable"), ["Layer", ...langs.map(l => `P(first token in ${l[2]})`)],
      Array.from({ length: n }, (_, i) => [i + 1, ...langs.map(([k]) => Math.exp(d[k][i][0]).toPrecision(2))]));
    $("#lensChart").setAttribute("aria-label", `Logit lens for ${state.model}, ${METHOD_NAMES[state.method]}: probability of a first answer token in T, S and English, by layer`);
  }
  slider.oninput = () => { state.layer = +slider.value; draw(false); };
  play.onclick = () => {
    if (timer) { clearInterval(timer); timer = null; play.textContent = "▶"; return; }
    if (state.layer >= nLayers()) state.layer = 1;
    play.textContent = "❚❚";
    timer = setInterval(() => {
      state.layer += 1; draw(false);
      if (state.layer >= nLayers()) { clearInterval(timer); timer = null; play.textContent = "▶"; }
    }, reduceMotion ? 0 : 110);
  };
  methods();
  redraws.push(draw);
  draw();
}

// ---------- start ----------
$("#copyBib").onclick = () => navigator.clipboard.writeText($("#bib").textContent).then(() => ($("#copyBib").textContent = "Copied"));
heroField();
methodFigure();
function setTheme(t, save) {
  document.documentElement.dataset.theme = t;
  if (save) try { localStorage.setItem("theme", t); } catch (e) { /* private mode: the choice lasts for this page */ }
  redraws.forEach(f => f(false));
}
$("#themeToggle").onclick = () => setTheme(isLight() ? "dark" : "light", true);
matchMedia("(prefers-color-scheme: light)").addEventListener("change", e => {
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch (err) { /* no storage */ }
  if (!saved) setTheme(e.matches ? "light" : "dark", false);
});
const VERSION = "__VERSION__"; // replaced by the commit on deploy, so that a new deploy is never served from a cache
const get = f => fetch(`static/data/${f}.json?v=${VERSION}`).then(r => r.json());
Promise.all(["demo", "pairs", "tradeoff", "lens", "table1"].map(get)).then(([D, P, TR, LE, T1]) => {
  demo(D, P);
  table1(T1);
  pairMap(D, P);
  strength(TR);
  lens(LE);
});
