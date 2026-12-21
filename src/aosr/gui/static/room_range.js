// 01 房間的長寬高（#1264 IA01c 第四刀）：每一邊兩格「最少 ～ 最多」都只是搜房型的範圍，兩格一樣＝固定；地板面積下限選填。
// 房間本身（方案的 room_m）住在藏起來的 #room-Lx／Ly／Lz（app.js 照舊讀寫它）：改範圍不會把房間改小到把喇叭擠出去，
// 房間只跟著夾進範圍裡（比最少小就變最少、比最多大就變最多）；改定（離開那一格、按 Enter）才夾，從開始改那時的尺寸夾：
// 打字打到一半（例如最多打 60 時先出現的 6）不會把房間一路縮了又放回來、讓自動存檔把沒變的房間另存一份。
// 範圍不是方案的一部分（方案只放一間房）：記在這個分頁（以方案名分開；分頁存不了就只記在這一頁），
// 頁底「確認，開始搜房型」（room_search.js）照它開整間房搜；「下一步」的連結也帶著它去 02（?Lx=7.5&Lx_low=5&area=40）。
(() => {
const byId = (id) => document.getElementById(id);
const KEYS = ["Lx", "Ly", "Lz"];
const DIMENSION_NAMES = ["長", "寬", "高"];
const memory = new Map();  // 方案名 → {Lx: {low, high}, …, area}；分頁存不了時以這裡為準
let bad = null;  // 填錯的那一格（空的、不是正數、最多比最少小）的 id，下一步先擋下
// 地板面積那一格填了、但不是正數（打錯、負的）：記著的那一個不動、下一步先擋下；只有清空才是不限
// （逐塊審主線第五步 Astra 5a L2：修前不是正數就當成清空，原本的下限直接刪掉、下一步照走）。
let areaBad = false;
let base = null;  // 開始改範圍那一刻的房間尺寸：房間從這一份夾進範圍
let spansBefore = null;  // 開始改範圍那一刻記著的範圍（改房高被斜牆分區擋下時改回這一份，見 restore）
let shownFor = null;  // 格子現在畫的是哪一份方案：換了方案，上一份填錯的那一格、開始改那時的尺寸都不算數
const schemeName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");
const roomFrontWall = () => scheme?.scene?.plan?.front_wall ?? inputPreview?.room_facts?.front_wall;
// 示意圖前牆朝上，所以長是前後距離，會隨前牆換軸。
const dimensionKeys = (front = roomFrontWall()) => front?.[0] === "y" ? ["Ly", "Lx", "Lz"] : KEYS;
function read(name = schemeName()) {
  if (memory.has(name)) return {...memory.get(name)};
  try { return JSON.parse(sessionStorage.getItem(`room-range:${name}`) || "{}"); } catch { return {}; }
}
function write(value, name = schemeName()) {
  memory.set(name, value);
  try {
    if (Object.keys(value).length) sessionStorage.setItem(`room-range:${name}`, JSON.stringify(value));
    else sessionStorage.removeItem(`room-range:${name}`);
  } catch { /* 存不了就只記在這一頁 */ }
}
const positive = (input) => {
  const value = Number(input?.value);
  return input && input.value !== "" && !input.validity?.badInput && Number.isFinite(value) && value > 0 ? value : null;
};
const roomOf = (key) => positive(byId(`room-${key}`));
// 記著的那一邊範圍；舊的記法只有「最多」（那時最少就是房間本身）。
function spanOf(saved, key) {
  const value = saved[key];
  if (Number.isFinite(value?.low) && Number.isFinite(value?.high)) return {low: value.low, high: value.high};
  const room = roomOf(key);
  return Number.isFinite(value) && room !== null ? {low: room, high: value} : null;
}
// 真的是範圍的那幾邊：{Lx: {low, high}}；兩格一樣就是固定，不在這裡。
function ranges() {
  const saved = read(), out = {};
  for (const key of KEYS) {
    const span = spanOf(saved, key);
    if (span && span.high > span.low) out[key] = span;
  }
  return out;
}
// 連結要帶的那一段（「&Lx=7.5&Lx_low=5&area=40」；沒有範圍就是空字串）：app.js 重寫連結時也接上它。
function query() {
  const open = ranges(), params = new URLSearchParams();
  for (const [key, span] of Object.entries(open)) { params.set(key, String(span.high)); params.set(`${key}_low`, String(span.low)); }
  const area = read().area;
  if (Object.keys(open).length && Number.isFinite(area) && area > 0) params.set("area", String(area));
  const text = params.toString();
  return text ? `&${text}` : "";
}
function refreshLink() {
  const link = byId("to-step-02");
  if (!link) return;
  const url = new URL(link.href, location.href);
  for (const key of ["Lx", "Ly", "Lz", "Lx_low", "Ly_low", "Lz_low", "area"]) url.searchParams.delete(key);
  link.href = url.pathname + url.search + (url.search ? query() : query().replace(/^&/, "?"));
}
function box(kind, key) {
  const input = document.createElement("input");
  input.id = `room-${kind}-${key}`; input.type = "number"; input.step = "0.1";  // 公尺：上下鍵一次 0.1 m，打兩位小數照收
  const cell = document.createElement("span");
  cell.className = `room-${kind}`; cell.dataset.key = key;
  cell.append(input);
  if (kind === "max") cell.append("m");
  return cell;
}
function build(where) {
  for (const key of KEYS) where.append(box("min", key), box("max", key));
  const area = document.createElement("label");
  area.className = "room-area";
  area.append("地板最少");
  const input = document.createElement("input");
  input.id = "room-min-area"; input.type = "number"; input.step = "any"; input.min = "0";
  input.placeholder = "不限";  // 選填：空著就是不限地板面積
  input.setAttribute("aria-label", "地板最少（平方公尺）");
  area.append(input, "m²");
  const state = document.createElement("p");
  state.id = "room-range-state"; state.className = "room-range-state"; state.setAttribute("aria-live", "polite");
  where.append(area, state);
  where.addEventListener("input", changed);
  where.addEventListener("change", committed);
  where.addEventListener("focusin", () => {
    if (!base) spansBefore = read();
    base ??= Object.fromEntries(KEYS.map(key => [key, roomOf(key)]));
  });
  // 離開這幾格：改定已經做完（change 先到），補畫一次中途略過的重畫。
  where.addEventListener("focusout", (event) => { if (!where.contains(event.relatedTarget)) { base = null; render(); } });
}
function labelDimensions(where) {
  const keys = dimensionKeys();
  if (where.dataset.lengthKey === keys[0]) return;
  where.dataset.lengthKey = keys[0];
  const area = byId("room-min-area").parentElement;
  for (const [index, key] of keys.entries()) {
    const word = DIMENSION_NAMES[index];
    const min = byId(`room-min-${key}`), max = byId(`room-max-${key}`);
    min.parentElement.dataset.label = word;
    min.setAttribute("aria-label", `${word} ${key} 最少（公尺）`);
    max.setAttribute("aria-label", `${word} ${key} 最多（公尺；兩格一樣＝固定）`);
    // 只移動既有格子，Tab 順序跟畫面的長、寬、高一致。
    where.insertBefore(min.parentElement, area);
    where.insertBefore(max.parentElement, area);
  }
}
function showState() {
  const open = Object.keys(ranges()).length > 0, state = byId("room-range-state");
  for (const key of KEYS) for (const kind of ["min", "max"])
    byId(`room-${kind}-${key}`).toggleAttribute("aria-invalid", bad === `room-${kind}-${key}`);
  byId("room-min-area").toggleAttribute("aria-invalid", areaBad);
  state.textContent = bad ? "兩格都要填正數，右邊不比左邊小（一樣就是固定）" : areaWrong(open) ? "地板最少要填正數；空著就是不限" : "";
  state.classList.toggle("notice", Boolean(state.textContent));
  byId("room-min-area").closest("label").hidden = !open;
  refreshLink();
  window.renderTopRoomSize?.();  // 圖下那一行尺寸：有範圍的那一邊寫範圍（room_facts.js）
}
// 重畫（換方案、房間被別處改了）：房間已經不在記著的範圍裡就丟掉那一邊的範圍（變固定），不留著等它又冒出來。
function render() {
  const where = byId("room-range");
  if (!where || typeof scheme === "undefined" || !scheme) return;
  if (!where.childElementCount) build(where);
  if (shownFor !== schemeName()) { shownFor = schemeName(); bad = null; base = null; areaBad = false; }
  // 正在改範圍（游標在這幾格裡，base 記著）：房間要等改定才夾進去，這一段房間本來就可能在範圍外。
  // 中途來的重畫（預覽回覆、分區縮放、另存新名字）不丟範圍、不改格子，只更新狀態（Fable 審查第 1 條）。
  if (base) { showState(); return; }
  labelDimensions(where);
  const saved = read();
  let rewritten = false;
  for (const key of KEYS) {
    if (!(key in saved)) continue;
    const span = spanOf(saved, key), room = roomOf(key);
    if (room === null) continue;  // 房間那一格空著（還沒填好）：量不出在不在範圍裡，範圍先留著
    if (bad?.endsWith(`-${key}`)) continue;  // 這一邊填錯還沒改好：記著的是打到一半的範圍，房間沒夾進去，不算被別處改掉
    if (!span || span.high <= span.low || room < span.low || room > span.high) delete saved[key];
    else if (!Number.isFinite(saved[key]?.low)) saved[key] = span;  // 舊記法換成新記法
    else continue;
    rewritten = true;
  }
  if (rewritten) write(saved);
  for (const key of KEYS) {
    const span = spanOf(saved, key), room = roomOf(key);
    for (const kind of ["min", "max"]) {
      const input = byId(`room-${kind}-${key}`);
      if (document.activeElement === input || bad === input.id) continue;
      input.value = span ? span[kind === "min" ? "low" : "high"] : room ?? "";
    }
  }
  if (document.activeElement !== byId("room-min-area") && !areaBad) byId("room-min-area").value = saved.area ?? "";
  showState();
}
// 房間那一格換成新尺寸，照一格一格改的路發 input（自動存、預覽、立面圖都聽這個）。
function moveRoom(key, value, kind) {
  const input = byId(`room-${key}`);
  input.value = String(value);
  input.dispatchEvent(new Event(kind, {bubbles: true}));
}
// 房間那一邊改回 ``value``（01 改房高、斜牆分區縮不過去被拒時 elevation.js 叫；#2063 R1 第 7 項）：範圍照開始改之前記的那一份，
// 兩格與房間那一格都回去，照一格一格改的路發 input（預覽、自動存聽這個），不發 change（不再縮一次分區）。
function restore(key, value) {
  const saved = read(), was = spansBefore?.[key];
  if (was) saved[key] = was; else delete saved[key];
  write(saved);
  if (base) base[key] = value;
  const span = spanOf(saved, key);
  for (const kind of ["min", "max"]) byId(`room-${kind}-${key}`).value = String(span ? span[kind === "min" ? "low" : "high"] : value);
  moveRoom(key, value, "input");
  showState();
}
function changed(event) {
  const saved = read();
  if (event.target.id === "room-min-area") {
    const input = event.target, area = Number(input.value);
    areaBad = Boolean(input.validity?.badInput) || (input.value !== "" && !(area > 0));
    if (!areaBad) {
      if (input.value !== "") saved.area = area; else delete saved.area;
      write(saved);
    }
    showState();
    return;
  }
  bad = null;
  for (const key of KEYS) {
    const span = typed(key);
    if (span.bad) { bad ??= span.bad; continue; }
    if (span.high > span.low) saved[key] = {low: span.low, high: span.high}; else delete saved[key];
  }
  write(saved);
  showState();
}
// 那一邊兩格現在填的：{low, high}，或填錯時 {bad: 該指著的那一格 id}。
function typed(key) {
  const min = byId(`room-min-${key}`), max = byId(`room-max-${key}`), low = positive(min), high = positive(max);
  if (low !== null && high !== null && high >= low) return {low, high};
  const target = document.activeElement?.id;
  return {bad: low === null ? min.id : high === null ? max.id : [min.id, max.id].includes(target) ? target : max.id};
}
// 改定（離開那一格、按 Enter）：只動改的那一邊；房間從開始改那時的尺寸夾進範圍，真的變了才照一格一格改的路發 input 再發 change
// （預覽、立面圖聽 input；喇叭跟著挪、分區縮放、自動檢查等 change）。填錯的那一邊不動房間。
function committed(event) {
  const key = event.target.closest?.("[data-key]")?.dataset.key;
  if (!key) return;
  const span = typed(key);
  if (span.bad) { bad ??= span.bad; showState(); return; }  // 改定時才看出填錯（例如格子被程式換過）：照樣講、擋下一步
  const from = base?.[key] ?? roomOf(key), room = from === null ? span.low : Math.min(span.high, Math.max(span.low, from));
  if (room !== roomOf(key)) { moveRoom(key, room, "input"); byId(`room-${key}`).dispatchEvent(new Event("change", {bubbles: true})); }
  if (base) base[key] = room;
}
// 地板面積那一格只在有範圍時露出來：藏著時填錯的那一個不擋（看不到、也改不到）。
function areaWrong(open = Object.keys(ranges()).length > 0) { return areaBad && open; }
// 有一格填錯：下一步與搜房型先擋下，游標回那一格，不默默當成固定。
document.addEventListener("click", (event) => {
  const wrong = bad ?? (areaWrong() ? "room-min-area" : null);
  if (!event.target.closest?.("#to-step-02, #room-search") || !wrong) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  window.showSetupTab?.("room");  // 右欄在別頁時那一格與那一句都藏著：先換回「房間」，不然按了沒反應也看不到為什麼
  byId(wrong)?.focus();
}, true);
// 另存新名字（app.js）：範圍跟著新名字走，舊名字那一份留著不動。
function renamed(from, to) {
  if (from === to) return;
  write(read(from), to);
  render();
}
window.addEventListener("DOMContentLoaded", () => {
  byId("room-fields")?.addEventListener("input", () => render());
});
window.renderRoomRange = render;
window.restoreRoomSize = restore;
window.inputRoomFrontWall = roomFrontWall;
window.roomPlanDimensionKeys = dimensionKeys;
window.roomRanges = ranges;
window.roomRangeQuery = query;
window.roomRangeRenamed = renamed;
})();
