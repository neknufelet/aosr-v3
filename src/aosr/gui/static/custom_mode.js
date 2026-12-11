/* 01 自訂模式（老闆 12-05：「多一個自訂模式，我可以指定喇叭和聆聽的高度距離」）：用途那一排工作、聆聽旁邊第三顆。
   按下去，右欄出四個範圍「最少 ～ 最多」（喇叭離前牆、喇叭間距、座位離喇叭、夾角）與兩個高度（喇叭高、耳高，老闆 12-05 選
   「固定一個數字」）；平面圖上同一組範圍畫成虛線框，白方塊拖了就改那幾格（02 同一種畫法）。頁底「確認，開始搜房型」
   （room_search.js）照這四個範圍搜，不照工作／聆聽那張表（room_search.py :: _custom_ranges）。
   範圍不是方案的一部分（跟長寬高的範圍一樣）：記在這台瀏覽器、以方案名分開，另存新名字跟著走。高度直接改方案
   （喇叭、主位那幾格藏著的座標，app.js 照舊讀寫、預覽、自動存）。 */
(() => {
const byId = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const ROWS = [["front_distance_m", "喇叭離前牆", "m"], ["spacing_m", "喇叭間距", "m"],
              ["listening_distance_m", "座位離喇叭", "m"], ["base_angle_deg", "夾角", "度"]];
const STEP = 0.05;  // 圖上拖一下的格距（公尺）
const memory = new Map();  // 方案名 → {on, ranges}；瀏覽器存不了時以這裡為準
const schemeName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");
function read(name = schemeName()) {
  if (memory.has(name)) return structuredClone(memory.get(name));
  try { return JSON.parse(localStorage.getItem(`custom-mode:${name}`) || "null"); } catch { return null; }
}
function write(value, name = schemeName()) {
  memory.set(name, structuredClone(value));
  try { localStorage.setItem(`custom-mode:${name}`, JSON.stringify(value)); } catch { /* 存不了就只記在這一頁 */ }
}
const isOn = () => Boolean(schemeName() && read()?.on);
// 第一次打開：從現在那個模式的表抄起（認不出模式就工作模式），之後照自己改的。
function seed() {
  const tables = (typeof inputDefaults === "undefined" ? null : inputDefaults?.mode_ranges) || {};
  const posture = (typeof inputPreview === "undefined" ? null : inputPreview?.room_facts?.posture) || "working";
  const table = tables[posture] || tables.working || {};
  return Object.fromEntries(ROWS.map(([key]) => [key, {low: table[key]?.low ?? null, high: table[key]?.high ?? null}]));
}
// 一格的問題（空的、不是正數、右邊不比左邊大、夾角 180 度以上）；沒問題回 null。
function problem(key, span) {
  const {low, high} = span || {};
  if (![low, high].every(value => typeof value === "number" && Number.isFinite(value))) return "兩格都要填";
  if (!(low > 0 && high > low)) return "要大於 0，右邊比左邊大";
  if (key === "base_angle_deg" && high >= 180) return "要小於 180 度";
  return null;
}
const firstBad = (ranges) => ROWS.find(([key]) => problem(key, ranges[key]));
// 頁底搜房型送的那四個範圍；沒開自訂模式回 undefined（照模式表）。
function customRanges() {
  if (!isOn()) return undefined;
  return structuredClone(read().ranges);
}
const fmt = (value) => (typeof value === "number" && Number.isFinite(value) ? String(Number(value.toFixed(3))) : "");
const primaryPoint = () => scheme?.receiver_set?.points?.find(point => point.role === "primary");
const speakerIds = () => Object.keys(scheme?.speakers || {});

function field(id, label, value, onchange) {  // value：null＝之後 refresh 填
  const input = document.createElement("input");
  input.id = id; input.type = "number"; input.step = "0.05"; input.setAttribute("aria-label", label);
  input.value = fmt(value);
  input.addEventListener("change", () => onchange(input.value.trim() === "" ? null : Number(input.value)));
  return input;
}
function line(name, unit, ...boxes) {
  const row = document.createElement("div");
  row.className = "custom-row";
  const title = document.createElement("span"); title.className = "k"; title.textContent = name;
  const tail = document.createElement("span"); tail.className = "unit"; tail.textContent = unit;
  row.append(title);
  boxes.forEach((box, i) => { if (i) { const dash = document.createElement("span"); dash.className = "dash"; dash.textContent = "～"; row.append(dash); } row.append(box); });
  row.append(tail);
  return row;
}
function setRange(key, end, value) {
  const state = read() || {on: true, ranges: seed()};
  state.ranges[key] = {...state.ranges[key], [end]: value};
  write(state);
  render();
}
// 高度改方案本身：照藏著的座標格那一條路改（app.js 讀那幾格、預覽、自動存），兩支喇叭一起改。
let heightSaid = "";  // 高度填錯那一句（不改方案，格子放回方案的數字）
function setHeight(ids, value, name) {
  heightSaid = typeof value === "number" && Number.isFinite(value) && value > 0 ? "" : `${name}：要大於 0`;
  if (heightSaid) { render(true); return; }
  for (const id of ids) {
    const box = byId(id);
    if (!box) continue;
    box.value = String(value);
    box.dispatchEvent(new Event("input", {bubbles: true}));
    box.dispatchEvent(new Event("change", {bubbles: true}));
  }
}
// 格子只在換了方案、或第一次打開時整排重做；平常只換數字，打字中那一格不動（整排重做會把 Tab 要去的那一格換掉，焦點掉回頁面本身）。
function build(box) {
  box.replaceChildren(
    ...ROWS.map(([key, name, unit]) => line(name, unit,
      field(`custom-${key}-low`, `${name}最少`, null, value => setRange(key, "low", value)),
      field(`custom-${key}-high`, `${name}最多`, null, value => setRange(key, "high", value)))),
    line("喇叭高", "m", field("custom-speaker-z", "喇叭高（兩支一起）", null,
      value => setHeight(speakerIds().map(id => `speaker-${id}-z`), value, "喇叭高"))),
    line("耳高", "m", field("custom-ear-z", "耳高（主位）", null,
      value => { const point = primaryPoint(); setHeight(point ? [`receiver-${point.receiver_id}-z`] : [], value, "耳高"); })));
  const note = document.createElement("p"); note.id = "custom-ranges-state"; note.className = "note bad"; note.setAttribute("aria-live", "polite");
  box.append(note);
  box.dataset.for = schemeName();
}
// 數字照存的（範圍）與方案現在那一份（高度）寫回格子；正在打字的那一格不動，除非 force（填錯放回原數字）。
function refresh(box, force) {
  const ranges = read().ranges, speakers = speakerIds(), primary = primaryPoint();
  const values = {...Object.fromEntries(ROWS.flatMap(([key]) => [[`custom-${key}-low`, ranges[key]?.low], [`custom-${key}-high`, ranges[key]?.high]])),
                  "custom-speaker-z": speakers.length ? scheme.speakers[speakers[0]].z : null,
                  "custom-ear-z": primary?.position_m?.[2]};
  for (const [id, value] of Object.entries(values)) {
    const input = byId(id);
    if (input && (force || input !== document.activeElement)) input.value = fmt(value);
  }
  // 還沒設喇叭（開新房間）：喇叭高沒有東西可改，喇叭在 02 設。
  const speakerBox = byId("custom-speaker-z");
  if (speakerBox) { speakerBox.disabled = !speakers.length; speakerBox.title = speakers.length ? "" : "還沒設喇叭（在 02 設）"; }
}

function render(force = false) {
  const button = byId("shortcut-custom"), box = byId("custom-ranges");
  if (!button || !box) return;
  button.disabled = !schemeName();  // 還沒開方案：範圍沒地方記
  const on = isOn();
  button.setAttribute("aria-pressed", String(on));
  if (on) {
    for (const other of document.querySelectorAll("#fact-mode [id^=shortcut-]:not(#shortcut-custom)")) other.setAttribute("aria-pressed", "false");
    byId("fact-mode-text").textContent = "搜房型照下面的範圍找喇叭和座位（超出房間的部分裁掉）；高度照填的數字";
  }
  box.hidden = !on;
  if (on) {
    if (box.dataset.for !== schemeName() || !box.childElementCount) build(box);
    refresh(box, force);
  }
  const state = byId("custom-ranges-state"), bad = on ? firstBad(read().ranges) : null;
  if (state) state.textContent = bad ? `${bad[1]}：${problem(bad[0], read().ranges[bad[0]])}` : heightSaid;
  drawRanges();
}

// 平面圖上的範圍框：左喇叭一框（離前牆最近～最遠 × 半個間距最窄～最寬）、右喇叭鏡像、主位一段（中線上，喇叭離前牆＋座位離喇叭）。
// 喇叭搜尋框以房間中線為基準；主位範圍沿方案上兩支喇叭的中線畫。
function frame(room, wall) {
  const axis = (wall[0] === "x" ? room.Ly : room.Lx) / 2;
  return {x0: (d, a) => [d, axis + a], xL: (d, a) => [room.Lx - d, axis + a],
          y0: (d, a) => [axis + a, d], yL: (d, a) => [axis + a, room.Ly - d]}[wall];
}
let drag = null, unit = 1;  // unit：plan.js 量的畫框換算（圖畫得比 600 大時線與方塊不跟著放大）
function drawRanges() {
  const svg = byId("plan-xy");
  svg?.querySelector(".custom-ranges")?.remove();
  const preview = typeof inputPreview === "undefined" ? null : inputPreview;
  const wall = preview?.room_facts?.front_wall, room = scheme?.scene?.room_m;
  // 搜房型中／點了前 5 間的別一間：圖上畫的是那一間（room_search.js），不是表單這一間，框量不準就不畫。
  if (!svg?.dataset.map || !isOn() || !wall || !room || window.searchShownPlan?.()) return;
  const ranges = read().ranges;
  if (["front_distance_m", "spacing_m", "listening_distance_m"].some(key => problem(key, ranges[key]))) return;
  const at = frame(room, wall), px = point => window.planMap.toScreen(svg, point);
  const group = document.createElementNS(SVG, "g");
  group.setAttribute("class", "custom-ranges");
  const add = (tag, attrs) => { const item = document.createElementNS(SVG, tag); for (const [k, v] of Object.entries(attrs)) item.setAttribute(k, String(v)); group.append(item); return item; };
  const fd = ranges.front_distance_m, sp = ranges.spacing_m, ld = ranges.listening_distance_m;
  const box = (d0, d1, a0, a1) => {
    const corners = [at(d0, a0), at(d1, a1)].map(px);
    const x = Math.min(corners[0][0], corners[1][0]), y = Math.min(corners[0][1], corners[1][1]);
    add("rect", {x, y, width: Math.abs(corners[0][0] - corners[1][0]), height: Math.abs(corners[0][1] - corners[1][1]),
                 fill: "none", stroke: "#f4f5f7", "stroke-width": 1.2 * unit, "stroke-dasharray": `${5 * unit} ${4 * unit}`, "pointer-events": "none"});
  };
  box(fd.low, fd.high, sp.low / 2, sp.high / 2);
  box(fd.low, fd.high, -sp.low / 2, -sp.high / 2);
  const lateral = wall[0] === "x" ? "y" : "x";
  const ids = Object.fromEntries((scheme.channel_group?.channels ?? []).map(channel => [channel.role, channel.speaker_id]));
  const left = scheme.speakers?.[ids.left], right = scheme.speakers?.[ids.right];
  const seatOffset = Number.isFinite(left?.[lateral]) && Number.isFinite(right?.[lateral])
    ? (left[lateral] + right[lateral]) / 2 - at(0, 0)[lateral === "x" ? 0 : 1]
    : 0;
  const seatNear = at(fd.low + ld.low, seatOffset), seatFar = at(fd.high + ld.high, seatOffset);
  const near = px(seatNear), far = px(seatFar);
  add("line", {x1: near[0], y1: near[1], x2: far[0], y2: far[1], stroke: "#f4f5f7", "stroke-width": 2.5 * unit, "stroke-dasharray": `${6 * unit} ${4 * unit}`, "pointer-events": "none"});
  // 白方塊：拖哪一個改哪一格（離前牆最近／最遠、間距最窄／最寬、座位離喇叭最近／最遠）。
  const mid = (sp.low + sp.high) / 4;
  const handles = [["front_distance_m", "low", at(fd.low, mid)], ["front_distance_m", "high", at(fd.high, mid)],
                   ["spacing_m", "low", at((fd.low + fd.high) / 2, sp.low / 2)], ["spacing_m", "high", at((fd.low + fd.high) / 2, sp.high / 2)],
                   ["listening_distance_m", "low", seatNear], ["listening_distance_m", "high", seatFar]];
  for (const [key, end, point] of handles) {
    const [x, y] = px(point);
    const half = 4.5 * unit;
    const handle = add("rect", {x: x - half, y: y - half, width: 2 * half, height: 2 * half, fill: "#f4f5f7", stroke: "#2f3135", "stroke-width": unit,
                                class: "custom-handle", "data-range": key, "data-end": end, style: "cursor:grab"});
    handle.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      event.preventDefault(); event.stopPropagation();
      // 某一格打到一半：先離開它（算改定），拖完格子才照存的那一份換數字，不留一格沒送的舊字。
      if (byId("custom-ranges")?.contains(document.activeElement)) document.activeElement.blur();
      drag = {key, end, wall, room, pointer: event.pointerId};
      svg.setPointerCapture?.(event.pointerId);
    });
  }
  svg.append(group);
}
// 拖：滑鼠在房間裡的位置換回「離前牆」「離中線」，照拖的是哪一格換成那一格的數字（0.05 m 一格，不越過另一端）。
function metres(event) {
  const svg = byId("plan-xy"), matrix = svg.getScreenCTM();
  if (!matrix || !svg.dataset.map) return null;
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  return window.planMap.toRoom(svg, [point.x, point.y]);
}
function along(wall, room, [x, y]) {
  const axis = (wall[0] === "x" ? room.Ly : room.Lx) / 2;
  return {x0: [x, y - axis], xL: [room.Lx - x, y - axis], y0: [y, x - axis], yL: [room.Ly - y, x - axis]}[wall];
}
function dragTo(event) {
  if (!drag || event.pointerId !== drag.pointer) return;
  const where = metres(event);
  if (!where) return;
  const [d, a] = along(drag.wall, drag.room, where), state = read(), ranges = state.ranges;
  const snap = (value) => Math.round(value / STEP) * STEP;
  let value = drag.key === "spacing_m" ? snap(Math.abs(a) * 2)
    : drag.key === "front_distance_m" ? snap(d)
    : snap(d - ranges.front_distance_m[drag.end]);
  const span = ranges[drag.key];
  // 最遠拖到房間（範圍裡最大那一間）那一邊為止：搜尋本來就裁到那裡，框不畫到房外。
  const sizes = window.roomRanges?.() || {}, deep = drag.wall[0] === "x" ? "Lx" : "Ly", wide = deep === "Lx" ? "Ly" : "Lx";
  const most = (key) => sizes[key]?.high ?? drag.room[key];
  const cap = drag.key === "spacing_m" ? most(wide) : drag.key === "front_distance_m" ? most(deep) : most(deep) - ranges.front_distance_m[drag.end];
  value = drag.end === "low" ? Math.min(Math.max(STEP, value), span.high - STEP) : Math.min(Math.max(value, span.low + STEP), Math.max(cap, span.low + STEP));
  value = Number(value.toFixed(3));
  if (value === span[drag.end]) return;
  span[drag.end] = value;
  write(state);
  render();
}
function drop(event) {
  if (!drag || event.pointerId !== drag.pointer) return;
  drag = null;
}

// 有一格填錯：搜房型先擋下，換回「用途」那一頁、游標回那一格。
document.addEventListener("click", (event) => {
  if (!event.target.closest?.("#room-search") || !isOn()) return;
  const bad = firstBad(read().ranges);
  if (!bad) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  window.showSetupTab?.("mode");
  render();
  const span = read().ranges[bad[0]] || {};
  byId(`custom-${bad[0]}-${typeof span.low === "number" && Number.isFinite(span.low) ? "high" : "low"}`)?.focus();
}, true);
function renamed(from, to) {
  if (from === to) return;
  const state = read(from);
  if (state) write(state, to);
  else { memory.delete(to); try { localStorage.removeItem(`custom-mode:${to}`); } catch { /* 存不了就算了 */ } }
  render();
}
window.addEventListener("DOMContentLoaded", () => {
  byId("shortcut-custom")?.addEventListener("click", () => {
    if (!schemeName() || isOn()) return;
    const state = read() || {ranges: seed()};
    write({...state, on: true});
    render();
  });
  // 按工作或聆聽：自訂模式關掉（自己填的數字留著，下次按自訂模式照舊）；那兩顆本身照 app.js 換耳高與家具。
  byId("fact-mode")?.addEventListener("click", (event) => {
    const preset = event.target.closest?.("[id^=shortcut-]:not(#shortcut-custom)");
    if (!preset || !isOn()) return;
    write({...read(), on: false});
    const facts = typeof inputPreview === "undefined" ? null : inputPreview?.room_facts, posture = facts?.posture;
    for (const other of document.querySelectorAll("#fact-mode [id^=shortcut-]:not(#shortcut-custom)"))
      other.setAttribute("aria-pressed", String(other.id === `shortcut-${posture}`));
    byId("fact-mode-text").textContent = facts?.mode ?? "";
    render();
  }, true);
  byId("plan-xy")?.addEventListener("plan-drawn", event => { unit = event.detail?.unit || 1; drawRanges(); });
  byId("plan-xy")?.addEventListener("pointermove", dragTo);
  byId("plan-xy")?.addEventListener("pointerup", drop);
  byId("plan-xy")?.addEventListener("pointercancel", drop);
});
window.renderCustomMode = render;
window.customRanges = customRanges;
window.customModeRenamed = renamed;
})();
