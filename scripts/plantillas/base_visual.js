/* Piezas comunes de las páginas visuales: colores, celdas, vectores, plano de flechas,
   bloques con las seis preguntas y el mapa lateral. Necesita `D` (los datos) definido antes. */
const W = D.palabras.map(w => w.trim()), N = W.length, LAST = N - 1;
const fmt = (n, d = 2) => (n === null ? "−∞" : (n >= 0 ? "+" : "") + n.toFixed(d));
const pct = n => Math.round(n * 100) + " %";
const root = document.querySelector(".viz-root");
const css = name => getComputedStyle(root).getPropertyValue(name).trim();
const sleep = ms => new Promise(r => setTimeout(r, ms));
const WC = () => [css("--w0"), css("--w1"), css("--w2"), css("--w3")];

function mix(a, b, t) {
  const pa = [1, 3, 5].map(i => parseInt(a.slice(i, i + 2), 16)), pb = [1, 3, 5].map(i => parseInt(b.slice(i, i + 2), 16));
  return "#" + pa.map((v, i) => Math.round(v + (pb[i] - v) * t).toString(16).padStart(2, "0")).join("");
}
const diverging = (v, m = 2) => v === null ? css("--masked") : mix(css("--mid"), css(v >= 0 ? "--pos" : "--neg"), Math.min(1, Math.abs(v) / m) * .85);
const sequential = v => mix(css("--mid"), css("--seq-strong"), Math.min(1, v));
function textOn(bg) { const [r, g, b] = [1, 3, 5].map(i => parseInt(bg.slice(i, i + 2), 16)); return (.299 * r + .587 * g + .114 * b) > 150 ? "#191919" : "#ffffff"; }
function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === "style") Object.assign(n.style, v); else if (k === "html") n.innerHTML = v; else n.setAttribute(k, v); }
  for (const c of kids) n.append(c); return n;
}
function cell(v, o = {}) {
  const bg = o.bg ?? diverging(v, o.max ?? 2);
  return el("div", { class: "cell" + (o.s ? " s" : ""), title: o.title ?? fmt(v, 4), style: { background: bg, color: textOn(bg) } }, o.text ?? fmt(v));
}
const vector = (vals, o = {}) => el("div", { class: "vec" }, ...vals.map(v => cell(v, o)));
function tensor(rows, values, o = {}) {           // una fila por palabra
  const box = el("div");
  rows.forEach((label, i) => box.append(el("div", { class: "row" }, el("span", { class: "word", style: { color: o.colorWords ? WC()[i] : "" } }, label), vector(values[i], { s: true }))));
  return box;
}
function headsTensor(values) {                    // [cabeza][palabra][2]
  return el("div", { class: "heads" }, ...[0, 1].map(h => el("div", {}, el("div", { class: `headtitle h${h}` }, `cabeza ${h}`), tensor(W, values[h]))));
}

/* --- plano 2D: un vector de 2 números es una flecha --- */
function plane(size, range) {
  const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg");
  svg.setAttribute("width", size); svg.setAttribute("height", size); svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
  const c = size / 2, s = (size / 2 - 22) / range, X = x => c + x * s, Y = y => c - y * s;
  const add = (t, a) => { const n = document.createElementNS(NS, t); for (const [k, v] of Object.entries(a)) n.setAttribute(k, v); svg.append(n); return n; };
  add("line", { x1: 6, y1: c, x2: size - 6, y2: c, class: "axis" }); add("line", { x1: c, y1: 6, x2: c, y2: size - 6, class: "axis" });
  const defs = add("defs", {}); let mk = 0;
  function arrow(x, y, color, o = {}) {
    const id = "a" + (++mk) + Math.random().toString(36).slice(2, 7);
    const m = document.createElementNS(NS, "marker");
    for (const [k, v] of Object.entries({ id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" })) m.setAttribute(k, v);
    const p = document.createElementNS(NS, "path"); p.setAttribute("d", "M0,0 L10,5 L0,10 z"); p.setAttribute("fill", color); m.append(p); defs.append(m);
    let ox = o.ox ?? 0, oy = o.oy ?? 0;
    const line = add("line", { stroke: color, "stroke-width": o.width ?? 2.5, "marker-end": `url(#${id})`, "stroke-dasharray": o.dash ?? "", opacity: o.opacity ?? 1, "stroke-linecap": "round" });
    const label = o.label ? add("text", {}) : null; if (label) label.textContent = o.label;
    const api = { line, label, set(nx, ny, nox = ox, noy = oy) {
      line.setAttribute("x1", X(nox)); line.setAttribute("y1", Y(noy)); line.setAttribute("x2", X(nox + nx)); line.setAttribute("y2", Y(noy + ny));
      if (label) { label.setAttribute("x", X(nox + nx) + 6); label.setAttribute("y", Y(noy + ny) - 6); } } };
    api.set(x, y); return api;
  }
  function arc(r, fromDeg, toDeg, color) {
    const R = r * s, a0 = fromDeg * Math.PI / 180, a1 = toDeg * Math.PI / 180, big = Math.abs(toDeg - fromDeg) > 180 ? 1 : 0;
    return add("path", { d: `M ${c + R * Math.cos(a0)} ${c - R * Math.sin(a0)} A ${R} ${R} 0 ${big} 0 ${c + R * Math.cos(a1)} ${c - R * Math.sin(a1)}`, fill: "none", stroke: color, "stroke-width": 1.5, "stroke-dasharray": "2 3" });
  }
  function text(x, y, t) { const n = add("text", { x: X(x), y: Y(y) }); n.textContent = t; return n; }
  return { svg, arrow, arc, text };
}
const rot = ([x, y], r) => [x * Math.cos(r) - y * Math.sin(r), x * Math.sin(r) + y * Math.cos(r)];
function animate(ms, fn, alive) {
  const t0 = performance.now();
  return new Promise(res => { function f(now) { if (!alive()) return res(); const t = Math.min(1, (now - t0) / ms), e = t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; fn(e); t < 1 ? requestAnimationFrame(f) : res(); } requestAnimationFrame(f); });
}

/* --- un bloque: las seis preguntas + la animación del «cómo» --- */
const main = document.getElementById("main"), map = document.getElementById("map");
let blockCount = 0;
function part(title, group) { main.append(el("h2", { class: "part" }, title)); map.append(el("div", { class: "grp" }, group)); }
function block(b) {
  const id = "b" + (++blockCount);
  const node = el("section", { class: "block", id });
  node.append(el("div", { class: "kicker" }, b.kicker ?? ""), el("h3", {}, b.title));
  const six = el("div", { class: "six" });
  const q = (t, html, wide) => el("div", { class: "q6" + (wide ? " wide" : "") }, el("div", { class: "qt" }, t), el("div", { html }));
  if (b.que) six.append(q("Qué es", b.que));
  if (b.porque) six.append(q("Por qué (el problema)", b.porque));
  if (b.paraque) six.append(q("Para qué (lo que queremos lograr)", b.paraque));
  if (b.nuevas) six.append(q("Palabras nuevas en este bloque", b.nuevas));
  node.append(six);
  if (b.input || b.output) {
    const io = el("div", { class: "io" });
    const side = (t, d, content) => el("div", { class: "side" }, el("div", { class: "qt" }, t), el("div", { class: "desc", html: d }), content);
    io.append(side("Entrada", b.inputDesc, b.input()), el("div", { class: "mid" }, "→"), side("Salida", b.outputDesc, b.output()));
    node.append(io);
  }
  if (b.como) {
    const stage = el("div", { class: "stage" }), replay = el("button", { class: "ctl" }, "↻ repetir");
    const how = el("div", { class: "q6 wide how" }, el("div", { class: "how-head" }, el("div", { class: "qt" }, "Cómo (míralo moverse)"), replay),
      el("div", { html: b.comoTexto ?? "" }), stage);
    node.append(how);
    let generation = 0;
    const play = () => { const g = ++generation; stage.innerHTML = ""; b.como(stage, () => g === generation); };
    replay.onclick = play;
    node._play = play; node._played = false;
  }
  if (b.extra) node.append(b.extra());
  main.append(node);
  if (b.arrowAfter !== false) main.append(el("div", { class: "flow-arrow" }, "↓"));
  map.append(el("a", { href: "#" + id, "data-id": id }, b.map ?? b.title));
  return node;
}

/* Arranca la animación de cada bloque al llegar a él y marca el mapa lateral. */
function startObserving() {
  const observer = new IntersectionObserver(entries => entries.forEach(entry => {
    const link = map.querySelector(`a[data-id="${entry.target.id}"]`);
    if (!entry.isIntersecting) return;
    map.querySelectorAll("a").forEach(a => a.classList.remove("on"));
    if (link) link.classList.add("on");
    if (entry.target._play && !entry.target._played) { entry.target._played = true; entry.target._play(); }
  }), { threshold: 0.35 });
  document.querySelectorAll(".block").forEach(node => observer.observe(node));
}

/* Gráfica de una línea (una sola serie: el título la nombra, sin leyenda). Línea de 2px,
   rejilla discreta, cruceta + tooltip al pasar el ratón, y se dibuja de izquierda a derecha. */
function lineChart(points, o = {}) {
  const NS = "http://www.w3.org/2000/svg";
  const width = o.width ?? 640, height = o.height ?? 260, pad = { l: 56, r: 16, t: 14, b: 38 };
  const xs = points.map(p => p.x), ys = points.map(p => p.y);
  const xMin = o.xMin ?? Math.min(...xs), xMax = o.xMax ?? Math.max(...xs);
  const yMin = o.yMin ?? Math.min(0, ...ys), yMax = o.yMax ?? Math.max(...ys) * 1.05;
  const X = x => pad.l + (x - xMin) / (xMax - xMin) * (width - pad.l - pad.r);
  const Y = y => height - pad.b - (y - yMin) / (yMax - yMin) * (height - pad.t - pad.b);
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("width", width); svg.setAttribute("height", height); svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.style.maxWidth = "100%"; svg.style.height = "auto";
  const add = (tag, attrs, parent = svg) => { const n = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); parent.append(n); return n; };
  const yFormat = o.yFormat ?? (v => v.toFixed(2)), xFormat = o.xFormat ?? (v => String(Math.round(v)));
  for (let i = 0; i <= 4; i++) {
    const value = yMin + (yMax - yMin) * i / 4, y = Y(value);
    add("line", { x1: pad.l, x2: width - pad.r, y1: y, y2: y, stroke: css("--border"), "stroke-width": 1 });
    const label = add("text", { x: pad.l - 8, y: y + 4, "text-anchor": "end", fill: css("--text-secondary") }); label.textContent = yFormat(value);
  }
  for (let i = 0; i <= 5; i++) {
    const value = xMin + (xMax - xMin) * i / 5;
    const label = add("text", { x: X(value), y: height - pad.b + 16, "text-anchor": "middle", fill: css("--text-secondary") }); label.textContent = xFormat(value);
  }
  if (o.xLabel) { const t = add("text", { x: (pad.l + width - pad.r) / 2, y: height - 4, "text-anchor": "middle", fill: css("--text-secondary") }); t.textContent = o.xLabel; }
  if (o.yLabel) { const t = add("text", { x: 12, y: pad.t + 2, fill: css("--text-secondary") }); t.textContent = o.yLabel; }
  for (const mark of o.marks ?? []) {   // líneas verticales de referencia con su etiqueta
    add("line", { x1: X(mark.x), x2: X(mark.x), y1: pad.t, y2: height - pad.b, stroke: css("--text-secondary"), "stroke-dasharray": "3 4" });
    const t = add("text", { x: X(mark.x) + 4, y: pad.t + 12, fill: css("--text-secondary") }); t.textContent = mark.label;
  }
  const path = add("path", { d: points.map((p, i) => `${i ? "L" : "M"}${X(p.x)},${Y(p.y)}`).join(" "), fill: "none",
    stroke: o.color ?? css("--seq-strong"), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
  // Segunda serie opcional (p. ej. validación): línea con puntos, leyenda y etiqueta directa al final.
  if (o.second) {
    const color2 = o.second.color ?? css("--k");
    add("path", { d: o.second.points.map((p, i) => `${i ? "L" : "M"}${X(p.x)},${Y(p.y)}`).join(" "), fill: "none", stroke: color2, "stroke-width": 2, "stroke-dasharray": "6 4" });
    o.second.points.forEach(p => add("circle", { cx: X(p.x), cy: Y(p.y), r: 4, fill: color2, stroke: css("--surface-1"), "stroke-width": 2 }));
    const lastPoint = o.second.points[o.second.points.length - 1];
    const label2 = add("text", { x: Math.min(X(lastPoint.x) + 6, width - pad.r - 80), y: Y(lastPoint.y) + 16, fill: css("--text-primary") }); label2.textContent = o.second.label;
    const legend = add("g", {});
    [[o.label ?? "serie 1", o.color ?? css("--seq-strong"), ""], [o.second.label, color2, "6 4"]].forEach(([text, color, dash], i) => {
      add("line", { x1: width - pad.r - 170, x2: width - pad.r - 146, y1: pad.t + 10 + i * 18, y2: pad.t + 10 + i * 18, stroke: color, "stroke-width": 2, "stroke-dasharray": dash }, legend);
      const t = add("text", { x: width - pad.r - 140, y: pad.t + 14 + i * 18, fill: css("--text-primary") }, legend); t.textContent = text;
    });
  }
  const crossLine = add("line", { y1: pad.t, y2: height - pad.b, stroke: css("--text-secondary"), opacity: 0 });
  const dot = add("circle", { r: 4, fill: o.color ?? css("--seq-strong"), stroke: css("--surface-1"), "stroke-width": 2, opacity: 0 });
  const tipBox = add("rect", { rx: 4, fill: css("--surface-1"), stroke: css("--border"), opacity: 0 });
  const tip = add("text", { opacity: 0 });
  const hit = add("rect", { x: pad.l, y: pad.t, width: width - pad.l - pad.r, height: height - pad.t - pad.b, fill: "transparent" });
  hit.addEventListener("mousemove", event => {
    const box = svg.getBoundingClientRect(), mouseX = (event.clientX - box.left) * width / box.width;
    let nearest = points[0];
    for (const p of points) if (Math.abs(X(p.x) - mouseX) < Math.abs(X(nearest.x) - mouseX)) nearest = p;
    crossLine.setAttribute("x1", X(nearest.x)); crossLine.setAttribute("x2", X(nearest.x)); crossLine.setAttribute("opacity", 1);
    dot.setAttribute("cx", X(nearest.x)); dot.setAttribute("cy", Y(nearest.y)); dot.setAttribute("opacity", 1);
    tip.textContent = (o.tooltip ?? (p => `${xFormat(p.x)} → ${yFormat(p.y)}`))(nearest);
    const tx = Math.min(X(nearest.x) + 10, width - 170), ty = Math.max(Y(nearest.y) - 12, pad.t + 12);
    tip.setAttribute("x", tx + 6); tip.setAttribute("y", ty); tip.setAttribute("opacity", 1);
    const bb = tip.getBBox ? tip.getBBox() : { width: 120, height: 14 };
    tipBox.setAttribute("x", tx); tipBox.setAttribute("y", ty - bb.height + 2); tipBox.setAttribute("width", bb.width + 12); tipBox.setAttribute("height", bb.height + 6); tipBox.setAttribute("opacity", 1);
  });
  hit.addEventListener("mouseleave", () => [crossLine, dot, tip, tipBox].forEach(n => n.setAttribute("opacity", 0)));
  return {
    svg,
    async draw(ms, alive) {
      const length = path.getTotalLength ? path.getTotalLength() : 1000;
      path.style.strokeDasharray = length; path.style.strokeDashoffset = length;
      await animate(ms, e => path.style.strokeDashoffset = length * (1 - e), alive);
    },
  };
}
