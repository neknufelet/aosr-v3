/* 01「多角形」的六個切角格：左右對稱；兩格一樣是固定值，不同就是搜房型的範圍。
   方案只收目前的固定值；範圍照 room_range.js 記在這個分頁的 sessionStorage，由 window.planRanges() 另外交出。 */
(() => {
const byId = (id) => document.getElementById(id);
const ROWS = [
  ["side_front", "側牆前端內縮"],
  ["side_back", "側牆後端內縮"],
  ["front_end", "前角沿前牆"],
  ["front_side", "前角沿側牆"],
  ["back_end", "後角沿後牆"],
  ["back_side", "後角沿側牆"],
];
const CORNERS = ["front_left", "front_right", "back_left", "back_right"];
const ENGINE = {side_front: "side_front_inset_m", side_back: "side_back_inset_m", front_end: "front_corner_end_m",
  front_side: "front_corner_side_m", back_end: "back_corner_end_m", back_side: "back_corner_side_m"};
const memory = new Map();
let shownFor = null, selected = false, bad = null, base = null;
const schemeName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");

function emptyPlan(frontWall) {
  return {
    front_wall: frontWall,
    left: {front_inset_m: 0, back_inset_m: 0},
    right: {front_inset_m: 0, back_inset_m: 0},
    ...Object.fromEntries(CORNERS.map(name => [name, {along_end_m: 0, along_side_m: 0}])),
  };
}
function input(key, end) { return byId(`plan-${key.replaceAll("_", "-")}-${end}`); }
function put(plan, key, value) {
  if (key === "side_front" || key === "side_back") {
    const field = key === "side_front" ? "front_inset_m" : "back_inset_m";
    plan.left[field] = plan.right[field] = value;
    return;
  }
  const [end, axis] = key.split("_");
  for (const name of CORNERS.filter(name => name.startsWith(end)))
    plan[name][axis === "end" ? "along_end_m" : "along_side_m"] = value;
}
function get(plan, key) {
  if (key === "side_front") return plan.left.front_inset_m;
  if (key === "side_back") return plan.left.back_inset_m;
  const [end, axis] = key.split("_");
  return plan[`${end}_left`][axis === "end" ? "along_end_m" : "along_side_m"];
}
const current = (key) => scheme?.scene?.plan ? get(scheme.scene.plan, key) : 0;
function read(name = schemeName()) {
  if (memory.has(name)) return {...memory.get(name)};
  try { return JSON.parse(sessionStorage.getItem(`plan-range:${name}`) || "{}"); } catch { return {}; }
}
function write(value, name = schemeName()) {
  memory.set(name, value);
  try {
    if (Object.keys(value).length) sessionStorage.setItem(`plan-range:${name}`, JSON.stringify(value));
    else sessionStorage.removeItem(`plan-range:${name}`);
  } catch { /* 存不了就只記在這一頁 */ }
}
const number = (box) => {
  const value = Number(box?.value);
  return box && box.value !== "" && !box.validity?.badInput && Number.isFinite(value) && value >= 0 ? value : null;
};
function typed(key) {
  const min = input(key, "min"), max = input(key, "max"), low = number(min), high = number(max);
  if (low !== null && high !== null && high >= low) return {low, high};
  const target = document.activeElement?.id;
  return {bad: low === null ? min.id : high === null ? max.id : [min.id, max.id].includes(target) ? target : max.id};
}
function spanOf(saved, key) {
  const span = saved[key];
  return Number.isFinite(span?.low) && Number.isFinite(span?.high) && span.low >= 0 && span.high >= span.low
    ? {low: span.low, high: span.high} : null;
}
function ranges() {
  const saved = read(), out = {};
  for (const [key] of ROWS) {
    const span = spanOf(saved, key);
    if (span && span.high > span.low) out[ENGINE[key]] = span;
  }
  return out;
}
function showState() {
  for (const [key] of ROWS) for (const end of ["min", "max"])
    input(key, end).toggleAttribute("aria-invalid", bad === input(key, end).id);
  const state = byId("plan-range-state");
  state.textContent = bad ? "兩格都要填 0 以上的數字，右邊不比左邊小（一樣就是固定）" : "";
  state.classList.toggle("notice", Boolean(bad));
}
function showPlan() {
  const saved = read();
  for (const [key] of ROWS) {
    const span = spanOf(saved, key), value = current(key);
    for (const end of ["min", "max"]) {
      const box = input(key, end);
      if (document.activeElement === box || bad === box.id) continue;
      box.value = String(span ? span[end === "min" ? "low" : "high"] : value);
    }
  }
  showState();
}
function redraw() {
  markStale();
  action(() => refreshPlan());
}
function ensurePlan() {
  if (scheme.scene.plan) return scheme.scene.plan;
  const frontWall = inputPreview?.room_facts?.front_wall;
  if (!frontWall) return null;
  scheme.scene.plan = emptyPlan(frontWall);
  return scheme.scene.plan;
}
// 側牆有矩形分區時，新切出來的斜牆要明寫那一側的初始材質才存得過；已選過的斜牆材質不覆蓋。
function cornerMaterials(plan) {
  let changed = false;
  for (const corner of CORNERS) {
    if (!(plan[corner].along_end_m > 0 && plan[corner].along_side_m > 0) || plan.corner_materials?.[corner]) continue;
    const material = window.initialCornerMaterial?.(corner, plan);
    if (!material) continue;
    (plan.corner_materials ??= {})[corner] = {material};
    changed = true;
  }
  return changed;
}
function changed() {
  if (document.body.hasAttribute("data-custom-room")) return;
  bad = null;
  const saved = read();
  for (const [key] of ROWS) {
    const span = typed(key);
    if (span.bad) { bad ??= span.bad; continue; }
    if (span.high > span.low) saved[key] = {low: span.low, high: span.high}; else delete saved[key];
  }
  write(saved);
  showState();
}
// 打字只改範圍；改定才把目前的固定值夾進範圍。六格全零不是一個 plan，但仍停在「多角形」。
function committed(event) {
  if (document.body.hasAttribute("data-custom-room")) return;
  const key = event.target.closest?.("[data-key]")?.dataset.key;
  if (!key) return;
  const span = typed(key);
  if (span.bad) { bad ??= span.bad; showState(); return; }
  const from = base?.[key] ?? current(key);
  const value = Math.min(span.high, Math.max(span.low, from));
  let moved = false, plan = scheme?.scene?.plan;
  if (value !== current(key)) {
    plan = value !== 0 ? ensurePlan() : plan;
    if (plan) { put(plan, key, value); moved = true; }
  }
  if (plan && cornerMaterials(plan)) moved = true;
  if (plan && ROWS.every(([name]) => get(plan, name) === 0)) { delete scheme.scene.plan; moved = true; }
  if (base) base[key] = value;
  if (moved) redraw();
}
function build() {
  const box = document.createElement("div");
  box.id = "plan-shape";
  box.hidden = true;
  box.setAttribute("role", "group");
  box.setAttribute("aria-label", "多角形切角（左右對稱）");
  for (const [key, label] of ROWS) {
    const row = document.createElement("div");
    row.className = "plan-shape-row";
    const title = document.createElement("span");
    title.className = "k";
    title.textContent = label;
    row.append(title);
    for (const end of ["min", "max"]) {
      if (end === "max") {
        const tilde = document.createElement("span");
        tilde.className = "plan-shape-to";
        tilde.textContent = "～";
        row.append(tilde);
      }
      const cell = document.createElement("span");
      cell.className = `room-${end}`;
      cell.dataset.key = key;
      const field = document.createElement("input");
      field.id = `plan-${key.replaceAll("_", "-")}-${end}`;
      field.type = "number";
      field.min = "0";
      field.step = "0.1";
      field.setAttribute("aria-label", `${label}${end === "min" ? "最少" : "最多"}（公尺；兩格一樣＝固定）`);
      cell.append(field);
      if (end === "max") cell.append("m");
      row.append(cell);
    }
    box.append(row);
  }
  const state = document.createElement("p");
  state.id = "plan-range-state";
  state.className = "room-range-state";
  state.setAttribute("aria-live", "polite");
  box.append(state);
  box.addEventListener("input", changed);
  box.addEventListener("change", committed);
  box.addEventListener("focusin", () => {
    if (!document.body.hasAttribute("data-custom-room")) base ??= Object.fromEntries(ROWS.map(([key]) => [key, current(key)]));
  });
  box.addEventListener("focusout", (event) => {
    if (!box.contains(event.relatedTarget)) { base = null; showPlan(); }
  });
  byId("fact-room").after(box);
}
function setPlanShape(on) {
  selected = on;
  byId("plan-shape").hidden = !on;
  if (typeof scheme === "undefined" || !scheme) return;
  shownFor = schemeName();
  bad = null;
  base = null;
  let changedShape = false;
  if (!on && scheme.scene.plan) { delete scheme.scene.plan; changedShape = true; }
  if (on) showPlan(); else showState();
  if (changedShape) redraw();
  else if (on) action(() => refreshPlan());  // 全零不改方案，但平面仍換成多角形這一種外框畫法
}
// 全零不送 plan 時伺服器只畫長方形底框；畫面上仍是一般房間外框，但不為了這個顯示把空 plan 寫進方案。
function zeroOutline() {
  const svg = byId("plan-xy");
  if (!selected || scheme.scene.plan || svg.querySelector("polygon.plan-outline")) return;
  const rect = svg.querySelector(":scope > rect:not(.plan-box)");
  if (!rect) return;
  const x = Number(rect.getAttribute("x")), y = Number(rect.getAttribute("y"));
  const width = Number(rect.getAttribute("width")), height = Number(rect.getAttribute("height"));
  const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
  polygon.setAttribute("class", "plan-outline");
  polygon.setAttribute("points", `${x},${y + height} ${x},${y} ${x + width},${y} ${x + width},${y + height}`);
  polygon.setAttribute("fill", "none");
  polygon.setAttribute("stroke", rect.getAttribute("stroke") ?? "#334b58");
  polygon.setAttribute("stroke-width", rect.getAttribute("stroke-width") ?? "1");
  rect.after(polygon);
}
// 同一份方案換物件（例如換初始材質）不洗掉範圍；開另一份才照它有沒有 plan 選房型。
function sync() {
  if (typeof scheme === "undefined" || !scheme || document.body.hasAttribute("data-custom-room")) return;
  if (shownFor !== schemeName()) {
    shownFor = schemeName();
    selected = Boolean(scheme.scene.plan);
    bad = null;
    base = null;
  }
  byId("room-box").setAttribute("aria-pressed", String(!selected));
  byId("room-plan").setAttribute("aria-pressed", String(selected));
  byId("room-upload").setAttribute("aria-pressed", "false");
  byId("plan-shape").hidden = !selected;
  if (base) showState(); else showPlan();
  zeroOutline();
}
function renamed(from, to) {
  if (from === to) return;
  write(read(from), to);
  if (schemeName() === to) { shownFor = null; sync(); }
}
// 錯值不默默當成固定：同 room_range.js，下一步與搜房型先擋下、指回那一格。
document.addEventListener("click", (event) => {
  if (!event.target.closest?.("#to-step-02, #room-search") || !bad) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  window.showSetupTab?.("room");
  byId(bad)?.focus();
}, true);
build();
document.addEventListener("plan-drawn", sync);
window.setPlanShape = setPlanShape;
window.planRanges = ranges;
window.planRangeRenamed = renamed;
const roomRangeRenamed = window.roomRangeRenamed;
window.roomRangeRenamed = (from, to) => { roomRangeRenamed?.(from, to); renamed(from, to); };
})();
