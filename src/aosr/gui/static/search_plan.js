// 02 喇叭和座位的平面（#1342 定稿）：照表單現在填的畫出程式能動的範圍，只畫、不改值。
// 左喇叭一個框（離前牆最近～最遠 × 半個間距最窄～最寬），右喇叭是它的鏡像；主位是中線上一段（喇叭離前牆＋喇叭到主位）；
// 座位不能搬時畫原方案的主位一點；禁區斜線、喇叭可用區虛線。房間、主位讀方案事實（search_start.js 的 facts）。
// 座標：x 往右、y 往上，跟 01 的平面圖同一個方向。
(() => {
const byId = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
function node(tag, attrs, text) {
  const item = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, String(value));
  if (text !== undefined) item.textContent = text;
  return item;
}
function number(id) {
  const box = byId(id);
  if (!box || box.value.trim() === "") return null;
  const value = Number(box.value);
  return Number.isFinite(value) ? value : null;
}
function span(low, high) {
  const a = number(low), b = number(high);
  return a !== null && b !== null && a < b ? [a, b] : null;
}
// 前牆座標（d 離前牆、a 沿牆離中軸）換成房間的 x、y。
function frame(room, wall, offset) {
  const along = wall[0] === "x" ? room.Ly : room.Lx, axis = along / 2 + offset;
  return {
    x0: (d, a) => [d, axis + a], xL: (d, a) => [room.Lx - d, axis + a],
    y0: (d, a) => [axis + a, d], yL: (d, a) => [axis + a, room.Ly - d],
  }[wall];
}
function draw() {
  const svg = byId("ss-plan");
  if (!svg) return;
  svg.replaceChildren();
  const facts = typeof window.searchFacts === "function" ? window.searchFacts() : null;
  const width = svg.clientWidth;
  if (!facts || !width) { byId("plan-note").textContent = facts ? "" : "先讀一份方案"; return; }
  const room = facts.room_m, wall = byId("front-wall").value || facts.front_wall_guess;
  const offset = number("axis-offset") ?? 0, at = frame(room, wall, offset);
  const pad = 36, scale = Math.min((width - 2 * pad) / room.Lx, 520 / room.Ly);
  const height = room.Ly * scale + 2 * pad;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.style.height = `${height}px`;
  const px = ([x, y]) => [pad + x * scale, pad + (room.Ly - y) * scale];
  const box = (corners, attrs) => svg.append(node("polygon", {points: corners.map(px).map(p => p.join(",")).join(" "), ...attrs}));
  const text = (point, words, attrs = {}) => { const [x, y] = px(point); svg.append(node("text", {x, y, ...attrs}, words)); };
  const pattern = node("pattern", {id: "hatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
  pattern.append(node("line", {x1: 0, y1: 0, x2: 0, y2: 7, stroke: "currentColor", "stroke-width": 1.2}));
  const defs = node("defs", {});
  defs.append(pattern);
  svg.append(defs, node("rect", {x: pad, y: pad, width: room.Lx * scale, height: room.Lx > 0 ? room.Ly * scale : 0, class: "room"}));
  // 前牆那一邊加粗、寫字；中軸一條點劃線。
  const deep = wall[0] === "x" ? room.Lx : room.Ly, along = wall[0] === "x" ? room.Ly : room.Lx;
  const half = along / 2;
  const [f1, f2] = [at(0, -half - offset), at(0, half - offset)];
  svg.append(node("line", {x1: px(f1)[0], y1: px(f1)[1], x2: px(f2)[0], y2: px(f2)[1], class: "front"}));
  const [m1, m2] = [at(0, 0), at(deep, 0)];
  svg.append(node("line", {x1: px(m1)[0], y1: px(m1)[1], x2: px(m2)[0], y2: px(m2)[1], class: "axis"}));
  text(at(0.12, half - offset - 0.3), "前牆", {class: "word"});
  const front = span("front-low", "front-high"), spacing = span("spacing-low", "spacing-high");
  if (front && spacing) {
    // 面向前牆時的左手邊（同 wall_words.py 的 LEFT_OF）：x0 往 −y、xL 往 +y、y0 往 +x、yL 往 −x。
    const left = {x0: -1, xL: 1, y0: 1, yL: -1}[wall];
    for (const [side, name] of [[left, "左"], [-left, "右"]]) {
      const [s1, s2] = [side * spacing[0] / 2, side * spacing[1] / 2];
      box([at(front[0], s1), at(front[1], s1), at(front[1], s2), at(front[0], s2)], {class: side === left ? "range" : "range mirror"});
      text(at((front[0] + front[1]) / 2, side * spacing[1] / 2 + side * 0.25), name, {class: "word", "text-anchor": "middle"});
    }
  }
  const locked = byId("seat-locked").checked, listen = span("listen-low", "listen-high");
  if (locked) {
    const [x, y] = px(facts.primary_m);
    svg.append(node("circle", {cx: x, cy: y, r: 5, class: "seat"}));
    text(facts.primary_m, "主位（不搬）", {class: "word", dx: 9, dy: -8});
  } else if (front && listen) {
    const [s1, s2] = [at(front[0] + listen[0], 0), at(front[1] + listen[1], 0)];
    svg.append(node("line", {x1: px(s1)[0], y1: px(s1)[1], x2: px(s2)[0], y2: px(s2)[1], class: "seat-range"}));
    text(at((front[0] + listen[0] + front[1] + listen[1]) / 2, 0), "主位", {class: "word", dy: -10, "text-anchor": "middle"});
  }
  for (const [list, kind] of [["keep-out", "keep-out"], ["speaker-areas", "area"]]) {
    for (const row of byId(list)?.querySelectorAll(".box-row") ?? []) {
      const values = [...row.querySelectorAll("input")].map(input => input.value.trim() === "" ? NaN : Number(input.value));
      if (values.length < 4 || values.slice(0, 4).some(value => !Number.isFinite(value))) continue;
      const [x1, x2, y1, y2] = values;
      box([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], {class: kind});
    }
  }
  byId("plan-note").textContent = front && spacing ? "" : "填了喇叭離前牆與間距就畫出能動的範圍";
}
let queued = 0;
function later() { cancelAnimationFrame(queued); queued = requestAnimationFrame(draw); }
window.drawSearchPlan = later;
window.addEventListener("DOMContentLoaded", () => {
  for (const id of ["form-block", "scheme-block"]) {
    byId(id)?.addEventListener("input", later);
    byId(id)?.addEventListener("change", later);
  }
  byId("form-block")?.addEventListener("click", later);
  window.addEventListener("resize", later);
});
})();
