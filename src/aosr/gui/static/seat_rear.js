/* 「座位離後牆至少」（#1414，Florian 2026-11-30 選 A：主位離後牆最少 1.0 m、可改）：01 搜房型與 02 喇叭和座位共用的一格。
   預設只住進階參數清單（seat_range.rear_wall_min_m）；人改過的記在這台瀏覽器、以方案名分開（同自訂模式那一組），兩頁讀寫同一份，
   另存新名字跟著走。空白或 0＝不限：記得的是「不限」，跟沒設過（照預設）分開存。
   上半是兩頁共用的：記憶、讀格子、量主位正後方那面牆；下半是 01 那一格與平面圖上的界線（02 的在 search_start.js、search_plan.js）。 */
(() => {
const byId = (id) => document.getElementById(id);
const memory = new Map();  // 瀏覽器存不了時以這裡為準
// 這份方案記著的：undefined＝沒設過、null＝不限、數字＝公尺。
function read(name) {
  let state = memory.get(name);
  if (!state) { try { state = JSON.parse(localStorage.getItem(`seat-rear:${name}`) || "null"); } catch { state = null; } }
  const value = state?.min_m;
  return !state ? undefined : typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}
function write(name, value) {
  if (!name) return;
  const state = {min_m: value};
  memory.set(name, state);
  try { localStorage.setItem(`seat-rear:${name}`, JSON.stringify(state)); } catch { /* 存不了就只記在這一頁 */ }
}
function renamed(from, to) {
  if (from === to) return;
  const value = read(from);
  if (value !== undefined) write(to, value);
  else { memory.delete(to); try { localStorage.removeItem(`seat-rear:${to}`); } catch { /* 存不了就算了 */ } }
  window.renderSeatRear?.();
}
// 格子裡的字：{value: 公尺或 null（不限）, problem: 一句話或 ""}。瀏覽器看不懂的字在 value 裡是空的，不准當成不限。
function typed(input) {
  if (input.validity.badInput) return {value: null, problem: "要填數字"};
  const value = input.value.trim() === "" ? 0 : Number(input.value);
  if (!Number.isFinite(value)) return {value: null, problem: "要填數字"};
  return value < 0 ? {value: null, problem: "不能小於 0"} : {value: value || null, problem: ""};
}
// ---- 主位正後方那面牆（同 search/constraints.py 的 seat_rear_distance_m） ----
const axisOf = (wall) => (wall[0] === "x" ? 0 : 1);
const sideOf = (room, axis) => (axis === 0 ? room.Lx : room.Ly);
const depthOf = (room, wall, point) => (wall[1] === "0" ? point[axisOf(wall)] : sideOf(room, axisOf(wall)) - point[axisOf(wall)]);
// 前牆正中的橫向位置：有地板輪廓照前牆實際那一段，沒有就是外框的一半。
function centre(room, wall, outline) {
  const axis = axisOf(wall), on = (outline || []).filter((point) => Math.abs(depthOf(room, wall, point)) < 1e-6).map((point) => point[1 - axis]);
  return on.length > 1 ? (Math.min(...on) + Math.max(...on)) / 2 : sideOf(room, 1 - axis) / 2;
}
// 橫向位置 across 那條線上最後面的牆離前牆多遠：長方形是外框的深，有輪廓就是斜牆、切角真的在那裡的深度。
function wallBehind(room, wall, outline, across) {
  const axis = axisOf(wall);
  if (!outline?.length) return sideOf(room, axis);
  const sides = outline.map((point) => point[1 - axis]), at = Math.min(Math.max(across, Math.min(...sides)), Math.max(...sides));
  const depths = outline.flatMap((start, index) => {
    const end = outline[(index + 1) % outline.length], [a, b] = [start[1 - axis], end[1 - axis]];
    if (at < Math.min(a, b) || at > Math.max(a, b)) return [];
    const [da, db] = [depthOf(room, wall, start), depthOf(room, wall, end)];
    return [a === b ? Math.max(da, db) : da + (at - a) / (b - a) * (db - da)];
  });
  return Math.max(...depths);
}
const exact = (value) => String(Number(value.toFixed(3)));
// 最近那一端（離前牆最近＋離喇叭最近＋這一格）都放不下就是整場放不下；放得下回空字串。
function tooShort(front, listen, rear, depth, longest = false) {
  const need = front + listen + rear;
  return need > depth + 1e-9 ? `房間太短，座位放不下：離前牆 ${exact(front)}、離喇叭 ${exact(listen)}、離後牆 ${exact(rear)}，`
    + `加起來要 ${exact(need)} m，前後${longest ? "最長" : ""}只有 ${exact(depth)} m` : "";
}
window.seatRear = {read, write, renamed, typed, centre, wallBehind, depthOf, tooShort, exact};

// ---- 01 那一格（「用途」那一頁，三種模式都看得到） ----
const SVG = "http://www.w3.org/2000/svg";
const schemeName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");
const preview = () => (typeof inputPreview === "undefined" ? null : inputPreview);
let defaults = null, filledFor = null, unit = 1;
const onInput = () => Boolean(byId("seat-rear-01"));
const wanted = () => { const value = read(schemeName()); return value === undefined ? defaults?.["seat_range.rear_wall_min_m"] : value; };
const onPlan = () => (typeof scheme === "undefined" ? null : scheme?.scene?.room_m);
// 前後方向的房型範圍（room_range.js）：固定就沒有。搜房型每一間的後牆各在自己的深度，量的也是自己那一面。
const depthSpan = (wall) => window.roomRanges?.()[axisOf(wall) === 0 ? "Lx" : "Ly"];
// {problem: 擋下的那一句, skips: 只講一聲的那一句}：最長那一間都放不下才擋；只有短的放不下，那些題會記成不合法跳過。
function verdict() {
  const now = typed(byId("seat-rear"));
  if (now.problem) return {problem: `座位離後牆至少：${now.problem}`};
  const facts = preview()?.room_facts, wall = facts?.front_wall, room = onPlan(), rear = wanted();
  if (!wall || !room || !rear) return {};
  const least = defaults?.["room_search.min_distance_m"];
  const table = window.customRanges?.() || inputDefaults?.mode_ranges?.[facts.posture]
    || {front_distance_m: {low: least}, listening_distance_m: {low: least}};
  const front = table.front_distance_m?.low, listen = table.listening_distance_m?.low;
  const span = depthSpan(wall), depth = span?.high ?? sideOf(room, axisOf(wall));
  if (![front, listen, depth].every(Number.isFinite)) return {};
  const words = tooShort(front, listen, rear, depth, Boolean(span)), need = front + listen + rear;
  if (words) return {problem: words};
  return span && need > span.low + 1e-9 ? {skips: `短於 ${exact(need)} m 的房間放不下，會跳過`} : {};
}
// 平面圖上要畫的後牆：長度固定是這一間那一面；開了範圍是最短與最長兩面（前牆對齊，切角、斜牆只照這一間示意）。
// 圖上畫的是搜出來的別一間時不畫。
function rearWalls() {
  const wall = preview()?.room_facts?.front_wall, room = onPlan();
  if (!wall || !room || window.searchShownPlan?.()) return null;
  const outline = (typeof shownPlan === "undefined" ? null : shownPlan)?.outline, across = centre(room, wall, outline);
  const depth = sideOf(room, axisOf(wall)), behind = wallBehind(room, wall, outline, across), span = depthSpan(wall);
  const ends = span ? [{name: "最短", depth: span.low}, {name: "最長", depth: span.high}] : [{name: "", depth}];
  return {wall, room, across, depth, outline, ranged: Boolean(span), ends: ends.map((end) => ({...end, behind: end.depth + behind - depth}))};
}
// 座位最遠能到離前牆幾公尺（有範圍時是最長那一間的）；沒有限制、量不準時沒有這條。
function farthest() {
  const rear = wanted(), at = rear ? (rearWalls()?.ends.at(-1).behind ?? 0) - rear : 0;
  return at > 0 ? at : Infinity;
}
const onScreen = (svg, {wall, room}, depth, side) => {
  const along = wall[1] === "0" ? depth : sideOf(room, axisOf(wall)) - depth;
  return window.planMap.toScreen(svg, axisOf(wall) === 0 ? [along, side] : [side, along]);
};
// 最長那一間比圖上這一間長：plan.js 畫之前問這裡，畫布撐到那面牆（房間座標兩點）。
let reached = null;  // 現在這張圖撐到多深
function reach() {
  const found = onInput() ? rearWalls() : null, far = found?.ends.at(-1).depth;
  return found && far > found.depth ? {...found, far} : null;
}
function planReach() {
  const found = reach();
  reached = found?.far ?? null;
  if (!found) return [];
  const axis = axisOf(found.wall), along = found.wall[1] === "0" ? found.far : found.depth - found.far;
  return [0, sideOf(found.room, 1 - axis)].map((side) => (axis === 0 ? [along, side] : [side, along]));
}
function draw() {
  const svg = byId("plan-xy");
  svg?.querySelector(".seat-rear")?.remove();
  const found = svg?.dataset.map && onInput() ? rearWalls() : null, rear = wanted();
  if (!found || (!found.ranged && !rear)) return;
  const {across, ranged} = found, wide = sideOf(found.room, 1 - axisOf(found.wall));
  const point = (depth, side) => onScreen(svg, found, depth, side);
  const group = document.createElementNS(SVG, "g");
  group.setAttribute("class", "seat-rear"); group.setAttribute("pointer-events", "none");
  const add = (tag, attrs, words) => {
    const item = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, String(value));
    if (words) item.textContent = words;
    group.append(item);
  };
  const line = (from, to, extra) => add("line", {x1: from[0], y1: from[1], x2: to[0], y2: to[1], stroke: "#c4c7cb", "stroke-width": unit, ...extra});
  const middle = point(0, across)[0];
  // 最長那一間比圖上這一間長：兩邊側牆也用虛線接過去（有切角、斜牆時不知道接在哪，只畫後牆）。
  const longest = found.ends.at(-1).depth;
  if (longest > found.depth && !found.outline) for (const side of [0, wide])
    line(point(found.depth, side), point(longest, side), {class: "seat-rear-side", "stroke-width": 1.5 * unit});
  found.ends.forEach(({name, depth, behind}, index) => {
    // 有範圍時兩組分開站中線左右，不然兩段量線會疊在同一條上。
    const side = ranged ? across + (index ? 1 : -1) * wide / 6 : across, half = ranged ? Math.min(0.6, wide / 8) : 0.6;
    const foot = point(behind, side), left = foot[0] < middle - 1e-6;
    const label = (x, y, words) => add("text", {x: x + (left ? -8 : 8) * unit, y, "font-size": 16 * unit, fill: "#c4c7cb",
      ...(left ? {"text-anchor": "end"} : {})}, words);
    if (ranged) {
      line(point(depth, 0), point(depth, wide), {class: index ? "seat-rear-wall" : "seat-rear-wall shortest", "stroke-width": 1.5 * unit});
      label(foot[0], foot[1] + 18 * unit, `${name} ${exact(depth)} m`);
    }
    if (!rear || behind - rear <= 0) return;
    line(point(behind - rear, side - half), point(behind - rear, side + half), {class: "seat-rear-limit", "stroke-width": 1.5 * unit});
    const from = point(behind - rear, side);
    line(from, foot, {});
    label(foot[0], (from[1] + foot[1]) / 2 + 4 * unit, `離後牆 ${exact(rear)} m`);
  });
  svg.append(group);
}
function render() {
  const input = byId("seat-rear"), name = schemeName();
  if (!onInput() || !input) return;
  input.disabled = !name;
  // 打字中、或打錯還沒改好的那一格不換字；換了方案就照新那一份。
  if (filledFor !== name || (input !== document.activeElement && !typed(input).problem)) {
    const value = wanted();
    input.value = typeof value === "number" ? exact(value) : "";
    filledFor = name;
  }
  const {problem = "", skips = ""} = name ? verdict() : {}, state = byId("seat-rear-state");
  state.textContent = problem || skips;
  state.classList.toggle("skips", !problem && Boolean(skips));
  if (problem) input.setAttribute("aria-invalid", "true"); else input.removeAttribute("aria-invalid");
  byId("seat-rear-note").textContent = wanted() && rearWalls()?.ranged ? "每間房從它自己的後牆量" : "";
  // 範圍改了、最長那面牆落在現在的畫布外（或不必再撐）：先整張重畫，再畫這一層。
  if (byId("plan-xy")?.dataset.map && (reach()?.far ?? null) !== reached) window.drawShownPlan?.();
  draw();
}
// 搜房型送的那一個數字：null＝不限；清單讀不到又沒設過就不送（伺服器照同一份清單）。
window.seatRearWanted = () => wanted();
window.seatRearLimit = farthest;
window.planReach = planReach;
window.renderSeatRear = render;
window.addEventListener("DOMContentLoaded", async () => {
  if (!onInput()) return;
  const input = byId("seat-rear");
  input.addEventListener("input", () => {
    const now = typed(input);
    if (!now.problem) write(schemeName(), now.value);
    render();
    window.renderCustomMode?.();  // 自訂模式座位那一段收到界線
  });
  for (const kind of ["input", "change"]) document.addEventListener(kind, (event) => { if (event.target !== input) render(); });
  byId("plan-xy")?.addEventListener("plan-drawn", (event) => { unit = event.detail?.unit || 1; draw(); });
  // 這一格有問題：搜房型先擋下、換回「用途」那一頁、游標回那一格（固定房只是算這一間，不擋）。
  document.addEventListener("click", (event) => {
    if (!event.target.closest?.("#room-search") || !verdict().problem) return;
    if (!Object.keys(window.roomRanges?.() || {}).length && !Object.keys(window.planRanges?.() || {}).length) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    window.showSetupTab?.("mode");
    render();
    input.focus();
  }, true);
  try {
    const reply = await fetch("/api/params", {cache: "no-store"});
    defaults = Object.fromEntries(((await reply.json()).params || []).map((param) => [param.key, param.default]));
  } catch { defaults = {}; }
  filledFor = null;
  render();
});
})();
