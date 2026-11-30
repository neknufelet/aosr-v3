// 01 房間的房型範圍（#1342 定稿）：長寬高各自「到多少」，跟方案那一格一樣＝固定，比它大＝這一邊要搜；地板面積下限選填。
// 範圍不是方案的一部分（方案只放一間房）：記在這個分頁（以方案名分開；分頁存不了就只記在這一頁），
// 「確認，下一步」的連結一直帶著它去 02（?Lx=7.5&area=40，只帶「最多」）：下限由 02 照它讀到的那一份方案的尺寸定，
// 所以「不存走」、顯示捨入都不會讓下限跟方案對不上。搜房型也要 02 的三個距離，所以從 02 開始，不在這裡開。
(() => {
const byId = (id) => document.getElementById(id);
const KEYS = [["Lx", "長"], ["Ly", "寬"], ["Lz", "高"]];
const memory = new Map();  // 方案名 → {Lx, Ly, Lz, area}；分頁存不了時以這裡為準
let bad = null;  // 填了但不比現在大的那一格（id），下一步先擋下
const schemeName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");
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
function low(key) {
  const value = Number(byId(`room-${key}`)?.value);
  return byId(`room-${key}`)?.value !== "" && Number.isFinite(value) && value > 0 ? value : null;
}
// 真的是範圍的那幾邊：{Lx: 最多}；最多那一格不比方案那一格大就是固定。
function ranges() {
  const saved = read(), out = {};
  for (const [key] of KEYS) {
    const lo = low(key), hi = saved[key];
    if (lo !== null && Number.isFinite(hi) && hi > lo) out[key] = hi;
  }
  return out;
}
// 連結要帶的那一段（「&Lx=7.5&area=40」；沒有範圍就是空字串）：app.js 重寫連結時也接上它（存了再走、右鍵複製都帶得到）。
function query() {
  const open = ranges(), params = new URLSearchParams();
  for (const [key, hi] of Object.entries(open)) params.set(key, String(hi));
  const area = read().area;
  if (Object.keys(open).length && Number.isFinite(area) && area > 0) params.set("area", String(area));
  const text = params.toString();
  return text ? `&${text}` : "";
}
function refreshLink() {
  const link = byId("to-step-02");
  if (!link) return;
  const url = new URL(link.href, location.href);
  for (const key of ["Lx", "Ly", "Lz", "area"]) url.searchParams.delete(key);
  link.href = url.pathname + url.search + (url.search ? query() : query().replace(/^&/, "?"));
}
function build(box) {
  for (const [key, word] of KEYS) {
    const input = document.createElement("input");
    input.id = `room-max-${key}`; input.type = "number"; input.step = "any";
    input.setAttribute("aria-label", `${word} ${key} 最多（公尺；跟上面一樣＝固定）`);
    // 一列「長 [方案] ～ [最多] m」（home.css 照輸入代號排到同一列）。
    const cell = document.createElement("span");
    cell.className = "room-max"; cell.dataset.key = key;
    cell.append(input, "m");
    box.append(cell);
  }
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
  box.append(area, state);
  box.addEventListener("input", changed);
}
function showState() {
  const open = Object.keys(ranges()).length > 0, state = byId("room-range-state");
  for (const [key] of KEYS) byId(`room-max-${key}`).toggleAttribute("aria-invalid", bad === `room-max-${key}`);
  state.textContent = bad ? "「最多」要比上面的尺寸大（一樣就是固定）" : open ? "有一邊是範圍：下一步先搜房型" : "";
  state.classList.toggle("notice", Boolean(bad));
  byId("room-min-area").closest("label").hidden = !open;
  refreshLink();
}
// 重畫（換方案、改了上面的尺寸）：不再比現在大的「最多」直接丟掉，不留著等尺寸改小又冒出來。
function render() {
  const box = byId("room-range");
  if (!box || typeof scheme === "undefined" || !scheme) return;
  if (!box.childElementCount) build(box);
  const saved = read();
  let pruned = false;
  for (const [key] of KEYS) {
    const lo = low(key);
    if (key in saved && !(lo !== null && saved[key] > lo)) { delete saved[key]; pruned = true; }
  }
  if (pruned) write(saved);
  for (const [key] of KEYS) {
    const input = byId(`room-max-${key}`), lo = low(key);
    if (document.activeElement === input || bad === input.id) continue;
    input.value = key in saved ? saved[key] : lo ?? "";
  }
  if (document.activeElement !== byId("room-min-area")) byId("room-min-area").value = saved.area ?? "";
  showState();
}
function changed() {
  const saved = {};
  bad = null;
  for (const [key] of KEYS) {
    const input = byId(`room-max-${key}`), text = input.value, value = Number(text), lo = low(key);
    if (input.validity.badInput || (text !== "" && !(Number.isFinite(value) && lo !== null && value >= lo))) bad ??= input.id;
    else if (text !== "" && value > lo) saved[key] = value;
  }
  const area = Number(byId("room-min-area").value);
  if (byId("room-min-area").value !== "" && area > 0) saved.area = area;
  write(saved);
  showState();
}
// 有一格填錯（比現在小、不是數字）：下一步先擋下，游標回那一格，不默默當成固定。
document.addEventListener("click", (event) => {
  if (!event.target.closest?.("#to-step-02") || !bad) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  byId(bad)?.focus();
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
window.roomRanges = ranges;
window.roomRangeQuery = query;
window.roomRangeRenamed = renamed;
})();
