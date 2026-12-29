import { STRINGS, EXAMPLES, SAMPLE } from "./i18n.js";
import { buildGraph, drawMap } from "./map.js";

const $ = (id) => document.getElementById(id);
const TYPES = ["PER", "ORG", "LOC", "DATE"];
const UNSURE = 0.8;
let max = 10000;
let lang = localStorage.getItem("lang") === "am" ? "am" : "en";
let result = null; // last response; entities also carry .label edits and .original
let problem = null, howProblem = null, howResult = null;
const hidden = new Set();
const t = () => STRINGS[lang];

/** Create an element. Text always goes through textContent, never innerHTML. */
function el(tag, props = {}, ...children) {
  const { data, ...rest } = props;
  const node = Object.assign(document.createElement(tag), rest);
  Object.assign(node.dataset, data);
  node.append(...children);
  return node;
}

async function post(path, text) {
  let res;
  try {
    res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
  } catch { throw "errNet"; }
  if (res.ok) return res.json();
  throw { 413: "errLong", 422: "errLong", 429: "errBusy" }[res.status] ?? "errServer";
}

function say(node, key) {
  const s = key && t()[key];
  node.textContent = s ? (typeof s === "function" ? s(max) : s) : "";
  node.hidden = !key;
}

// ---------------------------------------------------------------- analyze
const active = () => result.entities.filter((e) => e.label);
const relations = () => {
  const on = new Set(active().map((e) => e.token_start));
  return result.relations.filter((r) => on.has(r.head_span[0]) && (r.tail_span[0] < 0 || on.has(r.tail_span[0])));
};

function updateCount() {
  const n = $("text").value.length;
  $("count").textContent = t().count(n, max);
  $("count").classList.toggle("over", n > max);
  $("stale").hidden = !result || $("text").value === result.input;
}

function setProblem(key) {
  problem = key;
  say($("problem"), key);
  $("text").setAttribute("aria-invalid", key ? "true" : "false");
}

function check(text) {
  if (!text.trim()) return "errEmpty";
  if (text.length > max) return "errLong";
  if (!/[\u1200-\u137F]/.test(text)) return "errNoAmharic";
  return null;
}

async function analyze() {
  if ($("go").disabled) return;
  const text = $("text").value;
  setProblem(check(text));
  if (problem) return $("text").focus();
  $("go").disabled = true;
  $("go").textContent = t().working;
  $("empty").hidden = $("results").hidden = true;
  $("skeleton").hidden = false;
  try {
    result = await post("analyze", text);
    result.entities.forEach((e) => { e.original = e.label; });
    hidden.clear();
    render();
    $("status").textContent = t().done(active().length, relations().length);
  } catch (key) {
    if (typeof key !== "string") console.error(key);
    setProblem(typeof key === "string" ? key : "errServer");
  } finally {
    $("skeleton").hidden = true;
    $("results").hidden = !result;
    $("empty").hidden = !!result;
    renderMap(); // needs the width of the panel, so only once it is visible
    $("go").disabled = false;
    $("go").textContent = t().analyze;
    updateCount();
  }
  if (!problem && matchMedia("(max-width: 59.99rem)").matches) { // results sit below the form
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.querySelector(".output").scrollIntoView({ behavior: calm ? "auto" : "smooth" });
  }
}

function render() {
  if (!result) return;
  const s = t(), ents = active(), text = result.input;

  $("filters").replaceChildren(...TYPES.filter((k) => ents.some((e) => e.label === k)).map((k) => {
    const b = el("button", { type: "button", data: { t: k } }, `${s.types[k]} ${ents.filter((e) => e.label === k).length}`);
    b.setAttribute("aria-pressed", String(!hidden.has(k)));
    b.onclick = () => {
      hidden.has(k) ? hidden.delete(k) : hidden.add(k);
      render();
      $("filters").querySelector(`[data-t=${k}]`)?.focus();
    };
    return b;
  }));

  // The API counts code points, JavaScript strings count UTF-16 units (emoji!).
  const cp = Array.from(text), cut = (a, b) => cp.slice(a, b).join("");
  const parts = [];
  let pos = 0;
  result.entities.forEach((e, i) => {
    parts.push(cut(pos, e.raw_start));
    const off = !e.label || hidden.has(e.label);
    const b = el("button", { type: "button", className: "mark", data: { t: e.label || "none", i } }, cut(e.raw_start, e.raw_end));
    if (e.label) b.append(el("small", {}, s.types[e.label]));
    b.classList.toggle("off", off);
    b.classList.toggle("unsure", !off && e.score < UNSURE && e.label === e.original);
    b.onclick = () => openDetails(e, b);
    parts.push(b);
    pos = e.raw_end;
  });
  parts.push(cut(pos));
  $("marked").replaceChildren(...parts);

  renderRelations(cut);
  if (!$("results").hidden) renderMap();
  renderTable(ents);
}

function arrow() {
  const make = (tag, attrs) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };
  const svg = make("svg", { width: 22, height: 12, viewBox: "0 0 22 12", fill: "none", stroke: "currentColor", "stroke-width": 1.75, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" });
  svg.append(make("path", { d: "M1 6h19M15 1l5 5-5 5" }));
  return svg;
}

/** The empty page shows a finished example, so a visitor sees what to expect. */
function renderSample() {
  const s = t(), name = (text, type) => el("b", { lang: "am", data: { t: type } }, text);
  $("sample").replaceChildren(
    el("p", { className: "marked", lang: "am" }, ...SAMPLE.parts.map(([text, type]) =>
      type ? el("span", { className: "mark", data: { t: type } }, text, el("small", {}, s.types[type])) : text)),
    ...SAMPLE.relations.map(([head, ht, rel, tail, tt]) => el("div", { className: "triple" },
      name(head, ht), el("span", {}, s.rel[rel]), arrow(), name(tail, tt))));
}

/** One entry per sentence: the sentence itself, then everything read from it. */
function renderRelations(cut) {
  const s = t(), labels = new Map(result.entities.map((e) => [e.token_start, e.label]));
  const name = (text, span) => el("b", { lang: "am", data: { t: labels.get(span[0]) || "" } }, text);
  const bySentence = Map.groupBy(relations(), (r) => r.sentence);
  const items = [...bySentence].sort((a, b) => a[0] - b[0]).map(([id, rels]) => {
    const sent = result.sentences[id];
    return el("li", {},
      el("p", { className: "evidence", lang: "am" }, cut(sent.raw_start, sent.raw_end)),
      ...rels.map((r) => el("div", { className: "triple" },
        name(r.head_display, r.head_span), el("span", {}, s.rel[r.relation] ?? r.relation), arrow(), name(r.tail_display, r.tail_span))));
  });
  $("relations").replaceChildren(...(items.length ? items : [el("li", { className: "hint" }, s.noRelations)]));
}

function renderMap() {
  if (!result) return;
  const s = t(), labels = new Map(result.entities.map((e) => [e.token_start, e.label]));
  const graph = buildGraph(relations(), (start) => labels.get(start), $("map").clientWidth);
  $("map-part").hidden = !graph.boxes.length;
  $("map-more").hidden = !graph.dropped;
  $("map-more").textContent = s.mapMore(graph.dropped);
  drawMap($("map"), graph, s.rel, s.mapLabel);
}

function table(heads, rows) {
  const tr = (cells, tag) => el("tr", {}, ...cells.map((c, i) => {
    const td = c instanceof Node ? c : el(tag, {}, String(c));
    if (tag === "th") td.scope = "col";
    if (i === heads.length - 1) td.classList.add("num");
    return td;
  }));
  return el("table", {}, el("thead", {}, tr(heads, "th")), el("tbody", {}, ...rows.map((r) => tr(r, "td"))));
}

function renderTable(ents) {
  const s = t(), groups = new Map();
  for (const e of ents) {
    const key = `${e.label}|${e.lemma}`;
    groups.has(key) ? groups.get(key).n++ : groups.set(key, { e, n: 1 });
  }
  const rows = [...groups.values()].sort((a, b) => b.n - a.n)
    .map(({ e, n }) => [el("td", { lang: "am" }, e.display), el("td", { data: { t: e.label } }, s.types[e.label]), n]);
  $("entities").replaceChildren(rows.length ? table([s.colName, s.colType, s.colCount], rows) : el("p", { className: "hint" }, s.noEntities));
}

// ---------------------------------------------------------------- details and correction
function openDetails(e, button) {
  const s = t(), pop = $("pop"), index = button.dataset.i;
  $("pop-name").textContent = e.display;
  const facts = [[s.written, e.raw_text], [s.base, e.lemma], [s.score, e.score.toFixed(2) + (e.score < UNSURE ? ` (${s.unsure})` : "")]];
  $("pop-facts").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
  $("pop-type").replaceChildren(...TYPES.map((k) => new Option(s.types[k], k)), new Option(s.none, ""));
  $("pop-type").value = e.label;
  $("pop-type").onchange = (ev) => { e.label = ev.target.value; render(); };
  pop.showPopover();
  const r = button.getClientRects()[0], w = pop.offsetWidth, h = pop.offsetHeight;
  pop.style.left = `${Math.max(16, Math.min(r.left, innerWidth - w - 16))}px`;
  pop.style.top = `${r.bottom + h + 8 < innerHeight ? r.bottom + 8 : Math.max(8, r.top - h - 8)}px`;
  $("pop-type").focus({ preventScroll: true });
  pop.ontoggle = (ev) => {
    if (ev.newState === "closed" && (document.activeElement === document.body || pop.contains(document.activeElement)))
      $("marked").querySelector(`[data-i="${index}"]`)?.focus({ preventScroll: true });
  };
}

// ---------------------------------------------------------------- export
const relRows = () => relations().map((r) => ({ head: r.head_display, relation: r.relation, tail: r.tail_display, sentence: result.sentences[r.sentence].raw_text }));

function save(name, type, content) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  el("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Quote for CSV; a leading = + - @ would run as a formula in a spreadsheet. */
const csvCell = (v) => `"${String(v).replace(/^[=+\-@\t\r]/, "'$&").replaceAll('"', '""')}"`;

$("csv").onclick = () => {
  const rows = [["kind", "text", "type", "base_form_or_target", "score", "start", "end", "sentence"],
    ...active().map((e) => ["entity", e.raw_text, e.label, e.lemma, e.score, e.raw_start, e.raw_end, ""]),
    ...relRows().map((r) => ["relation", r.head, r.relation, r.tail, "", "", "", r.sentence])];
  save("amharic-names.csv", "text/csv", "\ufeff" + rows.map((r) => r.map(csvCell).join(",")).join("\r\n"));
};
$("json").onclick = () => save("amharic-names.json", "application/json", JSON.stringify({
  text: result.input,
  entities: result.entities.map((e) => ({ text: e.raw_text, base_form: e.lemma, type: e.label || null, model_type: e.original, corrected: e.label !== e.original, score: e.score, start: e.raw_start, end: e.raw_end })),
  relations: relRows(),
}, null, 2));
$("copy").onclick = async () => {
  const s = t(), lines = [...active().map((e) => `${e.display}\t${s.types[e.label]}`), "", ...relRows().map((r) => `${r.head}\t${s.rel[r.relation] ?? r.relation}\t${r.tail}`)];
  try { await navigator.clipboard.writeText(lines.join("\n").trim()); $("copy").textContent = s.copied; } catch { $("copy").textContent = s.copyFailed; }
  setTimeout(() => { $("copy").textContent = t().copy; }, 1800);
};

// ---------------------------------------------------------------- how it works
async function showSteps() {
  const text = $("how-text").value;
  howProblem = check(text);
  say($("how-problem"), howProblem);
  if (howProblem) return;
  try {
    const [norm, tok] = await Promise.all([post("normalize", text), post("tokenize", text)]);
    howResult = { norm, tok };
    renderSteps();
  } catch (key) {
    howProblem = typeof key === "string" ? key : "errServer";
    say($("how-problem"), howProblem);
  }
}

function renderSteps() {
  if (!howResult) return;
  const { norm, tok } = howResult, s = t();
  $("diff").replaceChildren(...norm.segments.map(([text, label]) =>
    !label ? text : label === "removed" ? el("del", {}, text) : el("span", { data: { change: "" } }, label)));
  $("normal").textContent = norm.normalized;
  $("split").replaceChildren(...tok.morphology.map((m) => el("li", {},
    ...(m.prefix ? [el("span", {}, `${m.prefix} + `)] : []), el("b", {}, m.stem), ...(m.suffix ? [el("span", {}, ` + ${m.suffix}`)] : []))));
  $("toks").replaceChildren(table([s.colTok, s.colPieces, s.colN],
    tok.tokenizers.map((x) => [x.tokenizer, el("td", { className: "pieces", lang: "am" }, x.pieces.join("  ")), x.n_pieces])));
  $("how-out").hidden = false;
}

// ---------------------------------------------------------------- language, routing, wiring
function applyLanguage() {
  const s = t();
  document.documentElement.lang = lang;
  document.title = s.pageTitle;
  for (const n of document.querySelectorAll("[data-i18n]")) n.textContent = s[n.dataset.i18n];
  for (const n of document.querySelectorAll("[data-i18n-placeholder]")) n.placeholder = s[n.dataset.i18nPlaceholder];
  for (const n of document.querySelectorAll("[data-i18n-label]")) n.ariaLabel = s[n.dataset.i18nLabel];
  $("lang").textContent = s.other;
  $("lang").lang = lang === "en" ? "am" : "en";
  $("lang").ariaLabel = `${s.other}: ${s.otherLabel}`;
  if ($("go").disabled) $("go").textContent = s.working;
  say($("problem"), problem);
  say($("how-problem"), howProblem);
  updateCount();
  renderSample();
  render();
  renderSteps();
}

function route() {
  if (!["", "#how", "#analyze"].includes(location.hash)) return; // e.g. the skip link
  const how = location.hash === "#how";
  $("view-how").hidden = !how;
  $("view-analyze").hidden = how;
  for (const a of document.querySelectorAll(".top nav a"))
    (a.hash === "#how") === how ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  if (how && !howResult) showSteps();
}

$("lang").onclick = () => { lang = lang === "en" ? "am" : "en"; localStorage.setItem("lang", lang); applyLanguage(); };
$("form").onsubmit = (e) => { e.preventDefault(); analyze(); };
$("how-form").onsubmit = (e) => { e.preventDefault(); showSteps(); };
$("text").oninput = () => { if (problem) setProblem(null); updateCount(); };
$("text").onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze(); };
$("clear").onclick = () => {
  $("text").value = "";
  result = null;
  $("results").hidden = true;
  $("empty").hidden = false;
  setProblem(null);
  updateCount();
  $("text").focus();
};
$("open").onclick = () => $("file").click();
$("file").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  if (file.size > 1e6) return setProblem("errLong");
  try {
    $("text").value = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
    setProblem(null);
    updateCount();
  } catch { setProblem("errFile"); }
};
$("examples").append(...EXAMPLES.map((x) => el("button", { type: "button", lang: "am", onclick: () => { $("text").value = x; analyze(); } }, x)));
let mapWidth = 0;
new ResizeObserver(([entry]) => { // first shown, or the window changed size
  const w = Math.floor(entry.contentRect.width);
  if (w && w !== mapWidth) renderMap();
  mapWidth = w;
}).observe($("map"));
addEventListener("hashchange", route);
applyLanguage();
route();
fetch("health").then((r) => r.json()).then((h) => { max = h.max_chars; updateCount(); }).catch(() => {});
