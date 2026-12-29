// The relationship map. A country or organisation is a box with its office holders
// inside; meetings, agreements and conflicts are labelled lines between boxes.
// Layout and drawing only; app.js decides which relations go in.

const PAD = 12;          // free space kept around every box and label
const MAX_BOXES = [9, 16]; // on a phone, on a wide screen: beyond this only the best connected
const SYMMETRIC = new Set(["MET_WITH", "AGREEMENT_WITH", "CONFLICT_WITH"]);
const OFFICE = new Set(["LEADER_OF", "SPOKESPERSON_OF", "MEMBER_OF"]);

/** Turn relations into { boxes, edges, dropped }. */
export function buildGraph(relations, labelOf, width) {
  const names = new Map(), edges = new Map();
  const get = (lemma, display, start) => {
    const type = labelOf(start), id = `${type}|${lemma}`;
    if (!names.has(id)) names.set(id, { id, type, name: display, title: "", dates: [], inside: null, members: [], degree: 0 });
    return names.get(id);
  };
  const pairs = relations.map((r) => ({
    r, head: get(r.head, r.head_display, r.head_span[0]),
    tail: r.tail_span[0] < 0 ? null : r.relation === "EVENT_DATE" ? null : get(r.tail, r.tail_display, r.tail_span[0]),
  }));
  for (const { r, head, tail } of pairs) {
    if (r.relation === "HOLDS_TITLE") head.title ||= r.tail_display;
    else if (r.relation === "EVENT_DATE") { if (!head.dates.includes(r.tail_display)) head.dates.push(r.tail_display); }
    else if (OFFICE.has(r.relation) && !head.inside && !head.members.length && !tail.inside && head !== tail) {
      head.inside = tail;
      tail.members.push(head);
    }
  }
  for (const { r, head, tail } of pairs) {
    if (!tail || head === tail || (OFFICE.has(r.relation) && head.inside === tail)) continue;
    const both = SYMMETRIC.has(r.relation);
    const key = [...(both ? [head.id, tail.id].sort() : [head.id, tail.id]), r.relation].join("|");
    if (edges.has(key) || (head.inside ?? head) === (tail.inside ?? tail)) continue;
    edges.set(key, { from: head, to: tail, relation: r.relation, both });
    (head.inside ?? head).degree++;
    (tail.inside ?? tail).degree++;
  }
  const all = [...names.values()].filter((n) => !n.inside && (n.degree || n.members.length));
  const boxes = all.toSorted((a, b) => b.degree - a.degree).slice(0, MAX_BOXES[width < 500 ? 0 : 1]);
  const shown = new Set(boxes);
  return {
    boxes, dropped: all.length - boxes.length,
    edges: [...edges.values()].filter((e) => shown.has(e.from.inside ?? e.from) && shown.has(e.to.inside ?? e.to)),
  };
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/** Push overlapping boxes apart along the shorter way out. */
function separate(boxes, width) {
  let moved = false;
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
    const a = boxes[i], b = boxes[j], dx = b.x - a.x, dy = b.y - a.y;
    const ox = (a.w + b.w) / 2 + PAD - Math.abs(dx), oy = (a.h + b.h) / 2 + PAD - Math.abs(dy);
    if (ox <= 0.5 || oy <= 0.5) continue;
    moved = true;
    if (ox < oy && a.w + b.w + PAD < width) { const s = (dx < 0 ? -1 : 1) * ox / 2; a.x -= s; b.x += s; }
    else { const s = (dy < 0 ? -1 : 1) * oy / 2; a.y -= s; b.y += s; }
  }
  for (const b of boxes) b.x = clamp(b.x, b.w / 2 + 1, width - b.w / 2 - 1);
  return moved;
}

/** Does the segment p-q run through box b? */
function hits(p, q, b) {
  let t0 = 0, t1 = 1;
  for (const [d, lo, hi] of [[q.x - p.x, b.x - b.w / 2 - p.x, b.x + b.w / 2 - p.x], [q.y - p.y, b.y - b.h / 2 - p.y, b.y + b.h / 2 - p.y]]) {
    if (Math.abs(d) < 1e-6) { if (lo > 0 || hi < 0) return false; continue; }
    const u = lo / d, v = hi / d;
    t0 = Math.max(t0, Math.min(u, v));
    t1 = Math.min(t1, Math.max(u, v));
  }
  return t0 < t1;
}
const side = (a, b, c) => Math.sign((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
const cross = (a, b, c, d) => side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;

/** A line points at the name it is about, not at the middle of the box around it. */
const aim = (box, name) => ({ x: box.x, y: box.y + (box.rows.get(name.id) ?? 0) });

/** Lines bend at their label: if one runs behind a box, look for a free spot that avoids it. */
function detour(e, boxes, width) {
  const others = boxes.filter((b) => b !== e), p = aim(e.a, e.from), q = aim(e.b, e.to);
  const behind = (at) => others.filter((b) => (b !== e.a && hits(p, at, b)) || (b !== e.b && hits(at, q, b))).length;
  let best = { x: e.x, y: e.y }, least = behind(best) * 100;
  if (!least) return;
  for (let y = e.y - 200; y <= e.y + 200; y += 20) for (let x = e.w / 2 + 1; x <= width - e.w / 2 - 1; x += 20) {
    if (others.some((b) => Math.abs(b.x - x) < (b.w + e.w) / 2 + 4 && Math.abs(b.y - y) < (b.h + e.h) / 2 + 4)) continue;
    const score = behind({ x, y }) * 100 + (Math.hypot(p.x - x, p.y - y) + Math.hypot(q.x - x, q.y - y)) / 20;
    if (score < least) { best = { x, y }; least = score; }
  }
  Object.assign(e, best);
}

function attempt(nodes, edges, width, turn) {
  // Every label is a box as well, so text can never sit on top of other text.
  const N = nodes.map((n, i) => {
    const angle = turn + i * 2.4, r = 45 * Math.sqrt(i + 0.5);
    return { ...n, x: width / 2 + r * Math.cos(angle) * Math.min(2, width / 300), y: r * Math.sin(angle) };
  });
  const at = new Map(N.map((n) => [n.id, n]));
  const E = edges.map((e) => {
    const a = at.get((e.from.inside ?? e.from).id), b = at.get((e.to.inside ?? e.to).id);
    return { ...e, a, b, w: e.w, h: e.h, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  });
  const boxes = [...N, ...E];
  for (let step = 0; step < 260; step++) {
    const heat = 1 - step / 260;
    for (let i = 0; i < N.length; i++) for (let j = i + 1; j < N.length; j++) {
      const a = N[i], b = N[j], dx = b.x - a.x || 0.1, dy = b.y - a.y || 0.1, d2 = dx * dx + dy * dy;
      const f = Math.min(6, 2600 / d2) * heat;
      const d = Math.sqrt(d2);
      a.x -= f * dx / d; b.x += f * dx / d; a.y -= f * dy / d; b.y += f * dy / d;
    }
    for (const e of E) {
      for (const n of [e.a, e.b]) {
        const dx = e.x - n.x, dy = e.y - n.y, d = Math.hypot(dx, dy) || 1;
        const reach = Math.min((n.w / 2) / (Math.abs(dx) / d || 1e-6), (n.h / 2) / (Math.abs(dy) / d || 1e-6))
          + Math.min((e.w / 2) / (Math.abs(dx) / d || 1e-6), (e.h / 2) / (Math.abs(dy) / d || 1e-6)) + 24;
        const f = 0.12 * (d - reach) * heat;
        n.x += f * dx / d; n.y += f * dy / d;
      }
      e.x += ((e.a.x + e.b.x) / 2 - e.x) * 0.5;
      e.y += ((e.a.y + e.b.y) / 2 - e.y) * 0.5;
    }
    for (const n of N) { n.x += (width / 2 - n.x) * 0.01 * heat; n.y -= n.y * 0.015 * heat; }
    separate(boxes, width);
  }
  let tries = 0;
  while (separate(boxes, width) && tries++ < 400);

  for (let pass = 0; pass < 2; pass++) for (const e of E) detour(e, boxes, width);

  const top = Math.min(...boxes.map((b) => b.y - b.h / 2)), bottom = Math.max(...boxes.map((b) => b.y + b.h / 2));
  for (const b of boxes) b.y += 2 - top;
  const lines = E.flatMap((e) => [[aim(e.a, e.from), e, e], [e, aim(e.b, e.to), e]]);
  let cost = (bottom - top) / 60 + (tries > 400 ? 1000 : 0);
  for (const [p, q, e] of lines) {
    for (const b of boxes) if (b !== e && b !== e.a && b !== e.b && hits(p, q, b)) cost += 40;
    cost += Math.hypot(p.x - q.x, p.y - q.y) / 250;
  }
  for (let i = 0; i < lines.length; i++) for (let j = i + 1; j < lines.length; j++)
    if (lines[i][2] !== lines[j][2] && cross(lines[i][0], lines[i][1], lines[j][0], lines[j][1])) cost += 3;
  return { N, E, height: bottom - top + 4, cost };
}

/** Try several starting positions and keep the tidiest. No randomness: same text, same map. */
function tidiest(nodes, edges, width) {
  let best = null;
  const turns = nodes.length > 10 ? 16 : 40;
  for (let k = 0; k < turns; k++) {
    const l = attempt(nodes, edges, width, k * Math.PI * 2 / turns);
    if (!best || l.cost < best.cost) best = l;
  }
  return best;
}

/** Lay out every connected group on its own, then set the groups side by side in rows. */
export function layout(nodes, edges, width) {
  const group = new Map(nodes.map((n) => [n.id, n.id])), ends = (e) => [e.from, e.to].map((n) => (n.inside ?? n).id);
  for (const e of edges) {
    const [a, b] = ends(e).map((id) => group.get(id));
    if (a !== b) for (const [k, v] of group) if (v === b) group.set(k, a);
  }
  const parts = [...new Set(group.values())].map((g) => {
    const l = tidiest(nodes.filter((n) => group.get(n.id) === g), edges.filter((e) => group.get(ends(e)[0]) === g), width);
    const all = [...l.N, ...l.E], left = Math.min(...all.map((b) => b.x - b.w / 2)), right = Math.max(...all.map((b) => b.x + b.w / 2));
    return { ...l, all, left, w: right - left };
  });
  const rows = [];
  for (const p of parts) {
    const row = rows.at(-1);
    if (row && row.w + 24 + p.w <= width - 2) { row.parts.push(p); row.w += 24 + p.w; row.h = Math.max(row.h, p.height); }
    else rows.push({ parts: [p], w: p.w, h: p.height });
  }
  let y = 0;
  for (const row of rows) {
    let x = (width - row.w) / 2;
    for (const p of row.parts) {
      for (const b of p.all) { b.x += x - p.left; b.y += y + (row.h - p.height) / 2; }
      x += p.w + 24;
    }
    y += row.h + 20;
  }
  return { N: parts.flatMap((p) => p.N), E: parts.flatMap((p) => p.E), height: y - 20 };
}

const svg = (tag, attrs = {}, ...children) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  n.append(...children);
  return n;
};

const pen = document.createElement("canvas").getContext("2d");
const measure = (text, font) => { pen.font = font; return pen.measureText(text).width; };

/** Break a long name into lines of at most `max` pixels, at spaces. */
function wrap(text, font, max) {
  const lines = [];
  for (const word of text.split(" ")) {
    const last = lines.at(-1);
    if (last !== undefined && measure(`${last} ${word}`, font) <= max) lines[lines.length - 1] = `${last} ${word}`;
    else lines.push(word);
  }
  return lines;
}

/** Where the line from `from` to the target inside `box` meets the border of the box. */
function border(box, target, from, gap) {
  const dx = from.x - target.x, dy = from.y - target.y, d = Math.hypot(dx, dy) || 1;
  const tx = dx ? ((dx > 0 ? box.x + box.w / 2 + gap : box.x - box.w / 2 - gap) - target.x) / dx : Infinity;
  const ty = dy ? ((dy > 0 ? box.y + box.h / 2 + gap : box.y - box.h / 2 - gap) - target.y) / dy : Infinity;
  const t = Math.min(tx, ty, 1);
  return { x: target.x + dx * t, y: target.y + dy * t, ux: dx / d, uy: dy / d };
}

/** Draw the graph into `holder`. `words` maps a relation to its text in the site language. */
export function drawMap(holder, { boxes, edges }, words, label) {
  const width = Math.floor(holder.clientWidth);
  if (!width || !boxes.length) return holder.replaceChildren();
  const family = getComputedStyle(holder).fontFamily;
  const big = `700 16px ${family}`, small = `400 13px ${family}`, room = Math.min(200, width * 0.44);
  const block = (n) => {
    const lines = wrap(n.name, big, room);
    const sub = [n.title, ...n.dates].filter(Boolean).flatMap((x, i) => wrap(x, small, room).map((text) => ({ text, date: i > 0 || !n.title })));
    return { n, lines, sub, w: Math.max(...lines.map((l) => measure(l, big)), ...sub.map((l) => measure(l.text, small))) + 20, h: lines.length * 21 + sub.length * 18 + 12 };
  };
  const sized = boxes.map((n) => {
    const head = block(n), members = n.members.map(block);
    const w = Math.max(head.w, ...members.map((m) => m.w + 16));
    const h = head.h + members.reduce((sum, m) => sum + m.h + 8, 0);
    const rows = new Map([[n.id, head.h / 2 - h / 2]]);
    let y = head.h;
    for (const m of members) { rows.set(m.n.id, y + m.h / 2 - h / 2); y += m.h + 8; }
    return { id: n.id, type: n.type, head, members, rows, w: Math.min(w, width - 4), h };
  });
  const tagged = edges.map((e) => ({ ...e, text: words[e.relation] ?? e.relation, w: measure(words[e.relation] ?? e.relation, small) + 8, h: 20 }));
  const { N, E, height } = layout(sized, tagged, width);

  const lines = [], tags = [];
  for (const e of E) {
    const ta = aim(e.a, e.from), tb = aim(e.b, e.to);
    const a = border(e.a, ta, e, 0), b = border(e.b, tb, e, e.both ? 0 : 3), a2 = border(e, e, ta, 0), b2 = border(e, e, tb, 0);
    lines.push(svg("path", { class: "link", d: `M${a.x} ${a.y}L${a2.x} ${a2.y}M${b2.x} ${b2.y}L${b.x} ${b.y}` }));
    if (!e.both) {
      const { x, y, ux, uy } = b; // ux, uy point away from the box: the arrow head opens that way
      lines.push(svg("path", { class: "link", d: `M${x + 8 * ux - 5 * uy} ${y + 8 * uy + 5 * ux}L${x} ${y}L${x + 8 * ux + 5 * uy} ${y + 8 * uy - 5 * ux}` }));
    }
    tags.push(svg("text", { class: "tag", x: e.x, y: e.y + 4.5 }, e.text));
  }
  const write = (part, x, top) => {
    let y = top + 6;
    const out = [];
    for (const l of part.lines) { out.push(svg("text", { x, y: y + 16 }, l)); y += 21; }
    for (const l of part.sub) { out.push(svg("text", { class: "sub", ...(l.date ? { "data-t": "DATE" } : {}), x, y: y + 13 }, l.text)); y += 18; }
    return out;
  };
  const drawn = N.map((b) => {
    const top = b.y - b.h / 2, left = b.x - b.w / 2;
    const g = svg("g", { class: "name", "data-t": b.type }, svg("rect", { x: left, y: top, width: b.w, height: b.h, rx: 8 }), ...write(b.head, b.x, top));
    for (const m of b.members) {
      const y = b.y + b.rows.get(m.n.id) - m.h / 2;
      g.append(svg("g", { class: "name", "data-t": m.n.type }, svg("rect", { class: "inner", x: left + 8, y, width: b.w - 16, height: m.h, rx: 5 }), ...write(m, b.x, y)));
    }
    return g;
  });
  holder.replaceChildren(svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label }, ...lines, ...tags, ...drawn));
}
