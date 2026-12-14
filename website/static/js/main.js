"use strict";
// The project page: the steering demo, the main table and three charts, all drawn from static/data/*.json
// (exported from the experiment results by website/export.py).

const NS = "http://www.w3.org/2000/svg";
const $ = (s, el = document) => el.querySelector(s);
const pct = x => (x == null ? "–" : (100 * x).toFixed(1) + "%");
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

function svgEl(tag, attrs = {}, parent) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}

function segmented(container, options, current, onChange) {
  container.innerHTML = "";
  for (const [value, label, disabled] of options) {
    const b = document.createElement("button");
    b.textContent = label;
    b.setAttribute("aria-pressed", String(value === current));
    if (disabled) b.disabled = true;
    b.onclick = () => {
      for (const x of container.children) x.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-pressed", "true");
      onChange(value);
    };
    container.appendChild(b);
  }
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
function demo(D, P) {
  const langs = D.langs, n = langs.length, step = 360 / n;
  const state = { item: 0, src: null, tgt: null, rot: 0 };
  document.querySelectorAll("[data-model]").forEach(e => (e.textContent = D.model));

  // the default: the first pair of the first question where the instruction misses T and POLS succeeds
  const pick = item => {
    for (const p of Object.keys(D.items[item].pairs)) {
      const x = D.items[item].pairs[p];
      if (!x.i[2] && x.p[2] && x.p[3]) return p.split("-");
    }
    return [langs[1], langs[0]];
  };
  [state.src, state.tgt] = pick(0);

  segmented($("#itemSel"), D.items.map((_, i) => [i, `#${i + 1}`]), 0, i => { state.item = i; render(); });
  const srcButtons = () => segmented($("#srcSel"), langs.map(L => [L, D.names[L]]), state.src, L => {
    state.src = L;
    if (state.tgt === L) turnTo(langs[(langs.indexOf(L) + 1) % n]);
    else render();
  });
  srcButtons();

  // the wheel: a rim with three spokes and a hub; the languages sit on a dial that turns with it, the pointer at
  // the top marks the target
  const W = $("#wheel");
  const defs = svgEl("defs", {}, W);
  const grad = svgEl("linearGradient", { id: "rim", x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
  svgEl("stop", { offset: "0", "stop-color": "#4a4a46" }, grad);
  svgEl("stop", { offset: "1", "stop-color": "#262624" }, grad);
  const glow = svgEl("radialGradient", { id: "hub" }, defs);
  svgEl("stop", { offset: "0", "stop-color": "#3987e5" }, glow);
  svgEl("stop", { offset: "1", "stop-color": "#1c5cab" }, glow);
  svgEl("path", { d: "M0,-163 l-9,-1 l9,15 l9,-15 z", fill: css("--pols") }, W); // the pointer
  const turn = svgEl("g", {}, W);
  svgEl("circle", { r: 150, fill: "none", stroke: "#2c2c2a", "stroke-width": 26 }, turn); // the dial
  svgEl("circle", { r: 104, fill: "none", stroke: "url(#rim)", "stroke-width": 20 }, turn); // the rim
  for (let k = 0; k < 24; k++) { // grips
    const a = (k / 24) * 2 * Math.PI;
    svgEl("line", { x1: 96 * Math.cos(a), y1: 96 * Math.sin(a), x2: 112 * Math.cos(a), y2: 112 * Math.sin(a),
      stroke: "#1a1a19", "stroke-width": 2, opacity: 0.6 }, turn);
  }
  for (const a of [90, 210, 330]) { // spokes
    const r = a * Math.PI / 180;
    svgEl("path", { d: `M${22 * Math.cos(r - 0.5)},${22 * Math.sin(r - 0.5)} L${96 * Math.cos(r - 0.12)},${96 * Math.sin(r - 0.12)} L${96 * Math.cos(r + 0.12)},${96 * Math.sin(r + 0.12)} L${22 * Math.cos(r + 0.5)},${22 * Math.sin(r + 0.5)} Z`,
      fill: "#33332f", stroke: "#45453f" }, turn);
  }
  svgEl("circle", { r: 34, fill: "url(#hub)" }, turn);
  const labels = langs.map((L, i) => {
    const a = (i * step - 90) * Math.PI / 180;
    const g = svgEl("g", { class: "lang" }, turn);
    g.pos = [(150 * Math.cos(a)).toFixed(2), (150 * Math.sin(a)).toFixed(2)];
    g.setAttribute("transform", `translate(${g.pos})`);
    svgEl("circle", { r: 15 }, g);
    const t = svgEl("text", { "text-anchor": "middle", "dominant-baseline": "central" }, g);
    t.textContent = L;
    g.addEventListener("click", e => { e.stopPropagation(); if (L !== state.src) turnTo(L); });
    return g;
  });
  const hubText = svgEl("text", { "text-anchor": "middle", "dominant-baseline": "central", fill: "#fff",
    "font-size": 13, "font-weight": 700 }, W);

  const angleOf = L => -langs.indexOf(L) * step; // the rotation that puts L under the pointer
  const norm = a => ((a % 360) + 540) % 360 - 180;
  let anim = null;
  function setRot(r) {
    state.rot = r;
    turn.setAttribute("transform", `rotate(${r})`);
    labels.forEach(g => { // keep the labels upright
      g.setAttribute("transform", `translate(${g.pos}) rotate(${-r})`);
    });
  }
  function turnTo(L) {
    const target = state.rot + norm(angleOf(L) - state.rot);
    state.tgt = L;
    render();
    cancelAnimationFrame(anim);
    if (reduceMotion) return setRot(target);
    const from = state.rot, t0 = performance.now(), dur = 550;
    const ease = x => 1 - Math.pow(1 - x, 3) * Math.cos(x * 4.5) * (1 - x); // a little overshoot, like a wheel
    const tick = now => {
      const x = Math.min(1, (now - t0) / dur);
      setRot(from + (target - from) * ease(x));
      if (x < 1) anim = requestAnimationFrame(tick);
    };
    anim = requestAnimationFrame(tick);
  }
  function nearest(r) { // the closest language to the pointer, skipping S
    const order = langs.map(L => [L, Math.abs(norm(angleOf(L) - r))]).filter(([L]) => L !== state.src);
    return order.sort((a, b) => a[1] - b[1])[0][0];
  }

  // dragging turns the wheel freely; on release it snaps to the nearest language
  let drag = null;
  const ang = e => { const b = W.getBoundingClientRect(); return Math.atan2(e.clientY - b.top - b.height / 2, e.clientX - b.left - b.width / 2) * 180 / Math.PI; };
  W.addEventListener("pointerdown", e => { drag = { a: ang(e), r: state.rot, moved: false }; W.setPointerCapture(e.pointerId); W.classList.add("dragging"); cancelAnimationFrame(anim); });
  W.addEventListener("pointermove", e => {
    if (!drag) return;
    const d = norm(ang(e) - drag.a);
    if (Math.abs(d) > 2) drag.moved = true;
    drag.a = ang(e); drag.r += d; setRot(drag.r);
    const L = nearest(drag.r);
    if (L !== state.tgt) { state.tgt = L; render(); }
  });
  const end = () => { if (!drag) return; const moved = drag.moved; drag = null; W.classList.remove("dragging"); if (moved) turnTo(nearest(state.rot)); };
  W.addEventListener("pointerup", end);
  W.addEventListener("pointercancel", end);
  W.addEventListener("keydown", e => {
    const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    let i = langs.indexOf(state.tgt);
    do i = (i + d + n) % n; while (langs[i] === state.src);
    turnTo(langs[i]);
  });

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
    $("[data-pred]", el).textContent = pred == null ? "none found" : `${+pred.toFixed(4)} (gold: ${answer})`;
    type(el, text);
  }

  function render() {
    const it = D.items[state.item], S = state.src, T = state.tgt, key = `${S}-${T}`;
    labels.forEach((g, i) => g.setAttribute("class", "lang" + (langs[i] === S ? " src" : "") + (langs[i] === T ? " on" : "")));
    hubText.textContent = `${S}→${T}`;
    W.setAttribute("aria-valuetext", `Answer in ${D.names[T]}`);
    $("#wheelCaption").innerHTML = `Asked in <b>${D.names[S]}</b>, answer wanted in <b>${D.names[T]}</b>.<br>Drag the wheel, click a language, or use the arrow keys.`;
    $("#prompt").innerHTML = "";
    $("#prompt").append(it.question[S] + "\n\n");
    const ins = document.createElement("span");
    ins.className = "instr";
    ins.textContent = D.instruction[S][T];
    $("#prompt").append(ins);
    fill($("#ansI"), it.pairs[key].i, T, it.answer);
    fill($("#ansP"), it.pairs[key].p, T, it.answer);
    const [si, sp, sn] = P[D.model][key];
    const bar = (color, name, v) => `<span>${name}<span class="bar"><span style="width:${100 * v}%;background:${color}"></span></span><b>${pct(v)}</b></span>`;
    $("#pairStats").innerHTML = `<span style="color:var(--text-muted)">${S}→${T}, all 200 test questions:</span>` +
      bar(css("--instr"), "Instruction", si) + bar(css("--pols"), "POLS", sp) + bar(css("--native"), "Native (ceiling)", sn);
  }
  setRot(angleOf(state.tgt));
  render();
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
function seqColor(v) { // sequential blue, light to dark on the dark surface: dark = low, bright = high
  const stops = [[0, [24, 38, 58]], [0.5, [42, 120, 214]], [1, [205, 226, 251]]];
  return interp(stops, v);
}
function divColor(v) { // diverging: red (POLS worse) - gray - blue (POLS better), v in [-1, 1]
  const stops = [[-1, [230, 103, 103]], [0, [56, 56, 53]], [1, [57, 135, 229]]];
  return interp(stops, Math.max(-1, Math.min(1, v)));
}
function interp(stops, v) {
  for (let k = 1; k < stops.length; k++) if (v <= stops[k][0]) {
    const [a, ca] = stops[k - 1], [b, cb] = stops[k], t = (v - a) / (b - a);
    return `rgb(${ca.map((c, j) => Math.round(c + (cb[j] - c) * t)).join(",")})`;
  }
  return `rgb(${stops[stops.length - 1][1].join(",")})`;
}
function pairMap(D, P) {
  const langs = D.langs, svg = $("#heat");
  const state = { model: Object.keys(P)[0], mode: "p" };
  segmented($('[data-models="pairs"]'), Object.keys(P).map(m => [m, m]), state.model, m => { state.model = m; draw(); });
  segmented($("#pairMode"), [["i", "Instruction"], ["p", "POLS"], ["d", "POLS − Instruction"]], state.mode, m => { state.mode = m; draw(); });
  const x0 = 120, y0 = 40, c = 38;
  function draw() {
    svg.innerHTML = "";
    const data = P[state.model];
    svgEl("text", { x: x0 + c * langs.length / 2, y: 14, "text-anchor": "middle", class: "lbl" }, svg).textContent = "Answer wanted in (T)";
    const ylab = svgEl("text", { x: 14, y: y0 + c * langs.length / 2, "text-anchor": "middle", class: "lbl", transform: `rotate(-90 14 ${y0 + c * langs.length / 2})` }, svg);
    ylab.textContent = "Question in (S)";
    langs.forEach((L, j) => {
      svgEl("text", { x: x0 + j * c + c / 2, y: y0 - 8, "text-anchor": "middle", class: "lbl" }, svg).textContent = L;
      svgEl("text", { x: x0 - 10, y: y0 + j * c + c / 2 + 4, "text-anchor": "end", class: "lbl" }, svg).textContent = `${D.names[L]} ${L}`;
    });
    langs.forEach((S, i) => langs.forEach((T, j) => {
      const x = x0 + j * c, y = y0 + i * c;
      if (S === T) { svgEl("rect", { x: x + 1, y: y + 1, width: c - 2, height: c - 2, rx: 4, fill: "none", stroke: css("--grid") }, svg); return; }
      const [si, sp, sn] = data[`${S}-${T}`];
      const v = state.mode === "i" ? si : state.mode === "p" ? sp : sp - si;
      const r = svgEl("rect", { x: x + 1, y: y + 1, width: c - 2, height: c - 2, rx: 4,
        fill: state.mode === "d" ? divColor(v / 0.6) : seqColor(v) }, svg);
      const t = svgEl("text", { x: x + c / 2, y: y + c / 2 + 4, "text-anchor": "middle", "font-size": 10.5, "pointer-events": "none",
        fill: (state.mode !== "d" && v > 0.62) ? "#0b0b0b" : "#f0efec" }, svg);
      t.textContent = state.mode === "d" ? (v > 0 ? "+" : "") + Math.round(100 * v) : Math.round(100 * v);
      r.addEventListener("pointermove", e => showTip(e, `<b>${D.names[S]} → ${D.names[T]}</b>` +
        tipRow(css("--instr"), "Instruction", pct(si)) + tipRow(css("--pols"), "POLS", pct(sp)) + tipRow(css("--native"), "Native (ceiling)", pct(sn))));
      r.addEventListener("pointerleave", hideTip);
    }));
    // the color scale
    const lx = x0 + c * langs.length + 40, ly = y0, lh = c * langs.length;
    const g = svgEl("g", {}, svg);
    for (let k = 0; k < 50; k++) {
      const v = 1 - k / 49;
      svgEl("rect", { x: lx, y: ly + k * lh / 50, width: 14, height: lh / 50 + 0.5, fill: state.mode === "d" ? divColor(2 * v - 1) : seqColor(v) }, g);
    }
    const ticks = state.mode === "d" ? [["+60", 0], ["0", 0.5], ["−60", 1]] : [["100%", 0], ["50%", 0.5], ["0%", 1]];
    for (const [s, f] of ticks) svgEl("text", { x: lx + 20, y: ly + f * lh + 4, class: "lbl" }, g).textContent = s;
    svgEl("text", { x: lx, y: ly - 8, class: "lbl" }, g).textContent = state.mode === "d" ? "points" : "success";
    // the means
    const vals = Object.values(data);
    const mean = k => vals.reduce((a, v) => a + v[k], 0) / vals.length;
    const failing = vals.filter(v => v[0] < 0.3).length, fixed = vals.filter(v => v[0] < 0.3 && v[1] >= 0.3).length;
    svgEl("text", { x: lx - 4, y: ly + lh + 40, class: "lbl" }, svg).textContent = "";
    const note = svgEl("text", { x: x0, y: y0 + c * langs.length + 30, class: "lbl" }, svg);
    note.textContent = `Mean over all 110 pairs: instruction ${pct(mean(0))}, POLS ${pct(mean(1))}, native ${pct(mean(2))}. ` +
      `Pairs below 30% with the instruction: ${failing}, of which POLS lifts ${fixed} above 30%.`;
    dataTable($("#heatTable"), ["Pair", "Instruction", "POLS", "Native"], Object.entries(data).map(([k, v]) => [k, ...v.map(pct)]));
  }
  draw();
}

// ---------- line charts ----------
function lineChart(svg, { w, h, m = { l: 48, r: 16, t: 28, b: 40 }, xs, xlog, ydom, xlabel, ylabel, title, series, marks = [], xticks, yfmt = v => v, hover }) {
  svg.innerHTML = "";
  const X = xlog ? v => m.l + (Math.log(v) - Math.log(xs[0])) / (Math.log(xs[1]) - Math.log(xs[0])) * (w - m.l - m.r)
                 : v => m.l + (v - xs[0]) / (xs[1] - xs[0]) * (w - m.l - m.r);
  const Y = v => h - m.b - (v - ydom[0]) / (ydom[1] - ydom[0]) * (h - m.t - m.b);
  if (title) svgEl("text", { x: m.l, y: 14, class: "title" }, svg).textContent = title;
  const grid = svgEl("g", { class: "grid" }, svg), axis = svgEl("g", { class: "axis" }, svg);
  const yt = 5;
  for (let k = 0; k <= yt; k++) {
    const v = ydom[0] + (ydom[1] - ydom[0]) * k / yt;
    svgEl("line", { x1: m.l, x2: w - m.r, y1: Y(v), y2: Y(v) }, grid);
    svgEl("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, axis).textContent = yfmt(v);
  }
  svgEl("line", { x1: m.l, x2: w - m.r, y1: h - m.b, y2: h - m.b }, axis);
  for (const v of xticks) svgEl("text", { x: X(v), y: h - m.b + 16, "text-anchor": "middle" }, axis).textContent = v;
  svgEl("text", { x: (m.l + w - m.r) / 2, y: h - 6, "text-anchor": "middle" }, axis).textContent = xlabel;
  if (ylabel) svgEl("text", { x: 12, y: (m.t + h - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + h - m.b) / 2})` }, axis).textContent = ylabel;
  for (const s of series) {
    if (s.band) {
      const d = s.band.map(([x, lo]) => `${X(x)},${Y(lo)}`).join(" L") + " L" + s.band.slice().reverse().map(([x, , hi]) => `${X(x)},${Y(hi)}`).join(" L");
      svgEl("path", { d: "M" + d + "Z", fill: s.color, opacity: 0.13 }, svg);
    }
    const d = s.points.map(([x, y], k) => `${k ? "L" : "M"}${X(x)},${Y(y)}`).join("");
    svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash || "", "stroke-linejoin": "round" }, svg);
    if (s.dots) for (const [x, y] of s.points) svgEl("circle", { cx: X(x), cy: Y(y), r: 4, fill: s.color, stroke: css("--surface-1"), "stroke-width": 2 }, svg);
    if (s.label) {
      const [x, y] = s.points[s.points.length - 1];
      svgEl("text", { x: X(x) + 6, y: Y(y) + 4, class: "lbl" }, svg).textContent = s.label;
    }
  }
  for (const mk of marks) {
    svgEl("line", { x1: X(mk.x), x2: X(mk.x), y1: m.t, y2: h - m.b, stroke: mk.color, "stroke-dasharray": "3 3", opacity: 0.8 }, svg);
    svgEl("text", { x: X(mk.x) + 4, y: m.t + 10, class: "lbl" }, svg).textContent = mk.text;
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
  function draw() {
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
        series: [{ points: xs.map(x => [x, base]), color: css("--instr"), dash: "5 4" },
                 { points: rows.map(r => [r.alpha, r[k]]), color, dots: true }],
        marks: [{ x: chosen, color: css("--text-muted"), text: "chosen" }],
        hover: { xs, html: a => { const r = rows.find(r => r.alpha === a); return `<b>${label}, α = ${a}</b>` +
          tipRow(color, "success", pct(r.success)) + tipRow(color, "in T", pct(r.in_lang)) + tipRow(color, "accuracy", pct(r.accuracy)) +
          tipRow(css("--instr"), `instruction ${name}`, pct(base)); } } });
    }
    const rows = [["Instruction", "–", ...["success", "in_lang", "accuracy"].map(x => pct(d.instruction[x]))],
      ...d.recover.map(r => ["ReCoVeR", r.alpha, pct(r.success), pct(r.in_lang), pct(r.accuracy)]),
      ...d.pols.map(r => ["POLS", r.alpha, pct(r.success), pct(r.in_lang), pct(r.accuracy)])];
    dataTable($("#tradeTable"), ["Method", "α", "Success", "In T", "Accuracy"], rows);
  }
  draw();
}

// ---------- the logit lens ----------
function lens(LE) {
  const state = { model: Object.keys(LE)[0], which: "T", layer: null };
  const slider = $("#layer"), out = $("#layerOut"), play = $("#play");
  segmented($('[data-models="lens"]'), Object.keys(LE).map(m => [m, m]), state.model, m => { state.model = m; state.layer = null; draw(); });
  segmented($("#lensSel"), [["T", "T (requested)"], ["S", "S (question)"], ["E", "English"]], state.which, v => { state.which = v; draw(); });
  const ARMS = [["instruction", "--instr", "Instruction", ""], ["pols", "--pols", "Instruction + POLS", ""], ["native", "--native", "Native question", "5 4"]];
  let timer = null;
  function draw() {
    const d = LE[state.model], n = d.instruction.T.length;
    const arms = ARMS.filter(([a]) => d[a]);
    $("#lensNative").style.display = d.native ? "" : "none";
    slider.max = n - 1;
    if (state.layer == null) state.layer = n - 1;
    slider.value = state.layer;
    const L = state.layer;
    const vals = arms.flatMap(([a]) => d[a][state.which].flatMap(v => v));
    const ydom = [Math.floor(Math.min(...vals)), Math.max(0, Math.ceil(Math.max(...vals)))];
    const ticks = Array.from({ length: n }, (_, k) => k).filter(k => k % (n > 40 ? 8 : 4) === 0 || k === n - 1);
    const series = arms.map(([a, c, name, dash]) => ({
      color: css(c), dash, points: d[a][state.which].slice(0, L + 1).map((v, k) => [k, v[0]]),
      band: d[a][state.which].slice(0, L + 1).map((v, k) => [k, v[1], v[2]]) }));
    const lbl = { T: "the requested language T", S: "the question's language S", E: "English" }[state.which];
    const { X, Y } = lineChart($("#lensChart"), { w: 1000, h: 380, m: { l: 58, r: 20, t: 20, b: 40 }, xs: [0, n - 1], ydom, xticks: ticks,
      xlabel: "layer", ylabel: "log-prob. of a first token in " + state.which, series,
      hover: { xs: Array.from({ length: L + 1 }, (_, k) => k), html: k => `<b>Layer ${k}</b>` +
        arms.map(([a, c, name]) => tipRow(css(c), name, d[a][state.which][k][0].toFixed(2))).join("") } });
    for (const s of series) { // the moving heads
      const [x, y] = s.points[s.points.length - 1];
      svgEl("circle", { cx: X(x), cy: Y(y), r: 5, fill: s.color, stroke: css("--surface-1"), "stroke-width": 2 }, $("#lensChart"));
    }
    out.textContent = `layer ${L} / ${n - 1}`;
    dataTable($("#lensTable"), ["Layer", ...arms.map(a => a[2])], Array.from({ length: n }, (_, k) => [k, ...arms.map(([a]) => d[a][state.which][k][0].toFixed(2))]));
    $("#lensChart").setAttribute("aria-label", `Logit lens for ${state.model}: log-probability of a first answer token in ${lbl}, by layer`);
  }
  slider.oninput = () => { state.layer = +slider.value; draw(); };
  play.onclick = () => {
    if (timer) { clearInterval(timer); timer = null; play.textContent = "▶"; return; }
    const n = LE[state.model].instruction.T.length;
    if (state.layer >= n - 1) state.layer = 0;
    play.textContent = "❚❚";
    timer = setInterval(() => {
      state.layer += 1; draw();
      if (state.layer >= n - 1) { clearInterval(timer); timer = null; play.textContent = "▶"; }
    }, reduceMotion ? 0 : 110);
  };
  draw();
}

// ---------- start ----------
$("#copyBib").onclick = () => navigator.clipboard.writeText($("#bib").textContent).then(() => ($("#copyBib").textContent = "Copied"));
heroField();
const get = f => fetch(`static/data/${f}.json`).then(r => r.json());
Promise.all(["demo", "pairs", "tradeoff", "lens", "table1"].map(get)).then(([D, P, TR, LE, T1]) => {
  demo(D, P);
  table1(T1);
  pairMap(D, P);
  strength(TR);
  lens(LE);
});
