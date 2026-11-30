/* 01 圖上拖喇叭與主位（#1342 設計稿 IA01）：平面圖拖前後左右、側面圖拖高度；拖的時候就守對稱，不事後調回來。
   - 喇叭：拖一支，另一支照房間中線鏡像跟著動（前後一樣、左右對稱）；側面圖兩支一起換高度。
   - 主位：只能沿中線前後拖（左右釘在中線）；側面圖換耳朵高度。周圍那幾點照輸入頁原本的規則跟著主位平移。
   放開才把公尺數（到公分）寫進「座標輸入」那幾格，照手打同一條路走（input、change → 右欄摘要與自動檢查）。
   中線：兩支喇叭左右差得多的那一軸是寬，中線在房間那一軸的正中間。 */
(() => {
const byId = (id) => document.getElementById(id);
const AXES = ["x", "y", "z"];
const STEP = 0.01;
let drag = null;

function metres(svg, event) {
  const map = JSON.parse(svg.dataset.map || "null");
  const matrix = svg.getScreenCTM();
  if (!map || !matrix) return null;
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  return {u: (point.x - map.left) / map.scale + map.u0, v: (map.base - point.y) / map.scale + map.v0};
}
function snap(value, high) { return Math.min(high, Math.max(0, Math.round(value / STEP) * STEP)); }
function primaryId() { return scheme.receiver_set.points.find(point => point.role === "primary")?.receiver_id ?? null; }
// 圖上那一點是誰：喇叭（左、右）或主位；其他座位與周圍點不拖。
function target(group) {
  const keys = (group?.dataset.keys || "").split(" ");
  const speaker = keys.find(key => key.startsWith("speaker:"));
  if (speaker) return {kind: "speaker", id: speaker.slice(8)};
  const primary = primaryId();
  return primary && keys.includes(`receiver:${primary}`) ? {kind: "primary", id: primary} : null;
}
function widthAxis() {
  const [a, b] = Object.values(scheme.speakers);
  if (!a || !b) return "y";
  return Math.abs(a.y - b.y) >= Math.abs(a.x - b.x) ? "y" : "x";
}
function fieldId(who, id, axis) { return who === "speaker" ? `speaker-${id}-${axis}` : `receiver-${id}-${axis}`; }
function current(who, id) {
  return Object.fromEntries(AXES.map(axis => [axis, numericInput(fieldId(who, id, axis))]));
}
// 拖到這裡時每一格要寫的值（{格子 id: 公尺}）。
function moves(state, at) {
  const room = scheme.scene.room_m, width = state.width, depth = width === "y" ? "x" : "y";
  const limit = {x: room.Lx, y: room.Ly, z: room.Lz};
  const out = {};
  if (state.vertical) {
    const z = snap(at.v, limit.z);
    const names = state.who.kind === "speaker" ? Object.keys(scheme.speakers) : [state.who.id];
    for (const name of names) out[fieldId(state.who.kind, name, "z")] = z;
    return out;
  }
  const point = {x: at.u, y: at.v};
  if (state.who.kind === "primary") {
    out[fieldId("primary", state.who.id, depth)] = snap(point[depth], limit[depth]);
    out[fieldId("primary", state.who.id, width)] = limit[width] / 2;
    return out;
  }
  const mine = snap(point[width], limit[width]), ahead = snap(point[depth], limit[depth]);
  out[fieldId("speaker", state.who.id, width)] = mine;
  out[fieldId("speaker", state.who.id, depth)] = ahead;
  for (const other of Object.keys(scheme.speakers).filter(name => name !== state.who.id)) {
    out[fieldId("speaker", other, width)] = snap(limit[width] - mine, limit[width]);
    out[fieldId("speaker", other, depth)] = ahead;
  }
  return out;
}
// 拖的當下先把圖上那幾點挪過去（只是畫面），放開才寫進格子、重畫整張圖。
function preview(state, values) {
  const map = JSON.parse(state.svg.dataset.map);
  for (const group of state.svg.querySelectorAll("g[data-keys]")) {
    const who = target(group);
    if (!who || (who.kind !== state.who.kind)) continue;
    const name = who.id, base = state.start[name];
    const read = (axis) => values[fieldId(who.kind, name, axis)] ?? base[axis];
    const du = read("x") - base.x, dv = read(state.vertical ? "z" : "y") - base[state.vertical ? "z" : "y"];
    group.setAttribute("transform", `translate(${du * map.scale} ${-dv * map.scale})`);
  }
}
function commit(values) {
  for (const [id, value] of Object.entries(values)) {
    const input = byId(id);
    if (!input || numericInput(id) === value) continue;
    input.value = String(Math.round(value * 1000) / 1000);
    input.dataset.originalValue = JSON.stringify(value);
    input.dispatchEvent(new Event("input", {bubbles: true}));
    input.dispatchEvent(new Event("change", {bubbles: true}));
  }
}

function start(event) {
  if (event.button !== 0 || typeof inputBusy === "undefined" || inputBusy || !scheme?.scene) return;
  const svg = event.currentTarget, who = target(event.target.closest?.("g[data-keys]"));
  if (!who) return;
  const names = who.kind === "speaker" ? Object.keys(scheme.speakers) : [who.id];
  const startAt = Object.fromEntries(names.map(name => [name, current(who.kind, name)]));
  if (Object.values(startAt).some(point => AXES.some(axis => !Number.isFinite(point[axis])))) return;
  drag = {svg, who, vertical: svg.id === "plan-xz", width: widthAxis(), start: startAt, pointer: event.pointerId,
          from: [event.clientX, event.clientY], moved: false, values: {}};
  svg.setPointerCapture(event.pointerId);
  event.preventDefault();
}
function move(event) {
  if (!drag || event.pointerId !== drag.pointer) return;
  if (!drag.moved && Math.hypot(event.clientX - drag.from[0], event.clientY - drag.from[1]) < 3) return;
  const at = metres(drag.svg, event);
  if (!at) return;
  drag.moved = true;
  drag.values = moves(drag, at);
  preview(drag, drag.values);
}
function stop(event) {
  if (!drag || event.pointerId !== drag.pointer) return;
  const done = drag;
  drag = null;
  if (done.moved) commit(done.values);
}
window.addEventListener("DOMContentLoaded", () => {
  for (const id of ["plan-xy", "plan-xz"]) {
    const svg = byId(id);
    if (!svg) continue;
    svg.classList.add("draggable");
    svg.addEventListener("pointerdown", start);
    svg.addEventListener("pointermove", move);
    for (const kind of ["pointerup", "pointercancel"]) svg.addEventListener(kind, stop);
  }
});
})();
