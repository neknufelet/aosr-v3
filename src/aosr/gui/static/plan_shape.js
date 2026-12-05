/* 01「多角形」的六個切角格：左右對稱；兩格一樣是固定值，不同就是範圍。
   方案只收一間實際的房間，所以 scene.plan 寫右格（最多）；有範圍的格由 window.planRanges() 另外交出。 */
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
let shownScheme = null;

function emptyPlan(frontWall) {
  return {
    front_wall: frontWall,
    left: {front_inset_m: 0, back_inset_m: 0},
    right: {front_inset_m: 0, back_inset_m: 0},
    ...Object.fromEntries(CORNERS.map(name => [name, {along_end_m: 0, along_side_m: 0}])),
  };
}
function input(key, end) {
  return byId(`plan-${key.replaceAll("_", "-")}-${end}`);
}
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
function pair(key) {
  const low = Number(input(key, "min").value), high = Number(input(key, "max").value);
  const valid = [input(key, "min"), input(key, "max")].every(box => box.value !== "" && !box.validity.badInput) &&
    Number.isFinite(low) && Number.isFinite(high) && low >= 0 && high >= low;
  return valid ? {low, high} : null;
}
function showPlan() {
  const plan = scheme?.scene?.plan;
  if (!plan) return;
  for (const [key] of ROWS) for (const end of ["min", "max"]) input(key, end).value = String(get(plan, key));
}
function redraw() {
  markStale();
  action(() => refreshPlan());
}
function changed() {
  const plan = scheme?.scene?.plan;
  if (!plan) return;
  let moved = false;
  for (const [key] of ROWS) {
    const span = pair(key);
    if (span && get(plan, key) !== span.high) { put(plan, key, span.high); moved = true; }
  }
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
      field.addEventListener("input", changed);
      cell.append(field);
      if (end === "max") cell.append("m");
      row.append(cell);
    }
    box.append(row);
  }
  byId("fact-room").after(box);
}
function setPlanShape(on) {
  const box = byId("plan-shape");
  box.hidden = !on;
  if (typeof scheme === "undefined" || !scheme) return;
  let changedShape = false;
  if (on && !scheme.scene.plan) {
    const frontWall = inputPreview?.room_facts?.front_wall;
    if (!frontWall) return;
    scheme.scene.plan = emptyPlan(frontWall);
    changedShape = true;
  } else if (!on && scheme.scene.plan) {
    delete scheme.scene.plan;
    changedShape = true;
  }
  if (changedShape || shownScheme !== scheme) showPlan();
  shownScheme = scheme;
  if (changedShape) redraw();
}
// 開檔或重開一份已有多角形的方案：照 scene.plan 選房型；正在填的這一份不被回覆洗掉範圍格。
function sync() {
  if (typeof scheme === "undefined" || !scheme || document.body.hasAttribute("data-custom-room")) return;
  const on = Boolean(scheme.scene.plan);
  byId("room-box").setAttribute("aria-pressed", String(!on));
  byId("room-plan").setAttribute("aria-pressed", String(on));
  byId("room-upload").setAttribute("aria-pressed", "false");
  byId("plan-shape").hidden = !on;
  if (shownScheme !== scheme) {
    if (on) showPlan();
    shownScheme = scheme;
  }
}
// 交給搜房型的名字照引擎 room_range.plan 的六格（layout_settings.PlanRange）。
const ENGINE = {side_front: "side_front_inset_m", side_back: "side_back_inset_m", front_end: "front_corner_end_m",
  front_side: "front_corner_side_m", back_end: "back_corner_end_m", back_side: "back_corner_side_m"};
function ranges() {
  if (byId("plan-shape").hidden) return {};
  const out = {};
  for (const [key] of ROWS) {
    const span = pair(key);
    if (span && span.high > span.low) out[ENGINE[key]] = span;
  }
  return out;
}
build();
document.addEventListener("plan-drawn", sync);
window.setPlanShape = setPlanShape;
window.planRanges = ranges;
})();
