// 01 房間的房型範圍（#1342 定稿）：長寬高各自「到多少」，跟方案那一格一樣＝固定，比它大＝這一邊要搜；地板面積下限選填。
// 範圍不是方案的一部分（方案只放一間房）：記在這個分頁（sessionStorage，以方案名分開），按「確認，下一步」帶去 02，
// 那一頁有範圍就是第一階段（搜房型，只算低頻）；搜房型也要 02 的三個距離，所以從 02 開始，不在這裡開。
(() => {
const byId = (id) => document.getElementById(id);
const KEYS = [["Lx", "長"], ["Ly", "寬"], ["Lz", "高"]];
const storeKey = () => `room-range:${typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? ""}`;
function read() {
  try { return JSON.parse(sessionStorage.getItem(storeKey()) || "{}"); } catch { return {}; }
}
function write(value) {
  try { sessionStorage.setItem(storeKey(), JSON.stringify(value)); } catch { /* 存不了就只活在這一頁 */ }
}
function low(key) {
  const value = Number(byId(`room-${key}`)?.value);
  return Number.isFinite(value) && value > 0 ? value : null;
}
// 真的是範圍的那幾邊：{Lx: [低, 高]}；最多那一格不比方案那一格大就是固定。
function ranges() {
  const saved = read(), out = {};
  for (const [key] of KEYS) {
    const lo = low(key), hi = saved[key];
    if (lo !== null && Number.isFinite(hi) && hi > lo) out[key] = [lo, hi];
  }
  return out;
}
function build(box) {
  for (const [key, word] of KEYS) {
    const input = document.createElement("input");
    input.id = `room-max-${key}`; input.type = "number"; input.step = "any";
    input.setAttribute("aria-label", `${word} ${key} 最多（公尺；跟上面一樣＝固定）`);
    box.append(input);
  }
  const area = document.createElement("label");
  area.className = "room-area";
  area.append("地板最少");
  const input = document.createElement("input");
  input.id = "room-min-area"; input.type = "number"; input.step = "any"; input.min = "0";
  input.setAttribute("aria-label", "地板最少（平方公尺）");
  area.append(input, "平方公尺");
  const state = document.createElement("p");
  state.id = "room-range-state"; state.className = "room-range-state";
  box.append(area, state);
  box.addEventListener("input", changed);
}
function showState() {
  const open = Object.keys(ranges()).length > 0;
  byId("room-range-state").textContent = open ? "有一邊是範圍：下一步先搜房型" : "";
  byId("room-min-area").closest("label").hidden = !open;
}
function render() {
  const box = byId("room-range");
  if (!box || typeof scheme === "undefined" || !scheme) return;
  if (!box.childElementCount) build(box);
  const saved = read();
  for (const [key] of KEYS) {
    const input = byId(`room-max-${key}`), lo = low(key);
    if (document.activeElement === input) continue;
    input.value = lo !== null && saved[key] > lo ? saved[key] : lo ?? "";
  }
  if (document.activeElement !== byId("room-min-area")) byId("room-min-area").value = saved.area ?? "";
  showState();
}
function changed() {
  const saved = {};
  for (const [key] of KEYS) {
    const text = byId(`room-max-${key}`).value, value = Number(text), lo = low(key);
    if (text !== "" && Number.isFinite(value) && lo !== null && value > lo) saved[key] = value;
  }
  const area = Number(byId("room-min-area").value);
  if (byId("room-min-area").value !== "" && area > 0) saved.area = area;
  write(saved);
  showState();
}
// 「確認，下一步」帶走範圍：?Lx=5~7&area=20（沒有範圍就不帶，02 照第二階段開）。
document.addEventListener("click", (event) => {
  const link = event.target.closest?.("#to-step-02");
  if (!link) return;
  const url = new URL(link.href, location.href), open = ranges();
  for (const key of ["Lx", "Ly", "Lz", "area"]) url.searchParams.delete(key);
  for (const [key, [lo, hi]] of Object.entries(open)) url.searchParams.set(key, `${lo}~${hi}`);
  if (Object.keys(open).length && read().area) url.searchParams.set("area", String(read().area));
  link.href = url.pathname + url.search;
}, true);
window.addEventListener("DOMContentLoaded", () => {
  byId("room-fields")?.addEventListener("input", () => render());
});
window.renderRoomRange = render;
window.roomRanges = ranges;
})();
