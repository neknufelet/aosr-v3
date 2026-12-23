"use strict";
/* 02 搜完的結果區（#2009，第 2／3 波預覽稿；Florian 2026-12-16 拍板）：
   - 第 1～N 組單選卡片（#pr-list，search_results.js 畫），選哪一組下面整塊跟著換；方向鍵換組。
   - 上排：那一組的小平面、低頻三項拆項、四區各自最強的早期反射（對照現在看的那一套用途門檻）。
   - 整寬一張圖、標題列兩個分頁（低頻曲線／早期反射 0–20 ms），兩頁同高；滑過讀頻率、是誰、幾 dB。
   - 並排比、01 帶過來的提醒。
   - 用途或門窗處置改過、還沒重新搜：黃框、頁底一句、採用鈕停用是同一個狀態（placementStale，search_results.js 的 renderGo 照它停用）。
   數字只照伺服器給的畫，不在這裡重算分數、不改排序與門檻；平面和曲線的座位點數各自照實際點數寫。
   第 1 輪審查返工（PR #2011）：存檔途中的用途門窗、側檔讀不回、門窗拿掉或換過、構造不在材料庫都算要重新搜（F1、F4）；
   達標與顏色照沒取整的超標判（F5）；那一組的圖分「讀取中／讀不到（給重試）／讀到」三態（F6）；小平面的左右字避開每一段牆（F7）。 */
(() => {
const byId = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const ZONES = [["front", "前"], ["lateral", "側"], ["rear", "後"], ["vertical", "上下"]];
const SEATS = {front: "前", back: "後", left: "左", right: "右", up: "上", down: "下"};
const NB = "\u00a0";  // 數字跟單位之間：不准斷行拆開
const MINUS = "\u2212";
const finite = (value) => typeof value === "number" && Number.isFinite(value);
const fixed = (value, digits = 1) => (finite(value) ? value.toFixed(digits).replace("-", MINUS) : "—");
const metres = (value) => (finite(value) ? String(Number(value.toFixed(2))) : "—");
const signed = (value, digits = 1) => (finite(value) ? (value > 0 ? `+${value.toFixed(digits)}` : fixed(value, digits)) : "—");
const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  node.append(...children.filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}
function svg(width, height, label) {
  const node = document.createElementNS(SVG, "svg");
  node.setAttribute("viewBox", `0 0 ${width} ${height}`);
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", label);
  node.add = (tag, attrs, text, parent = node) => {
    const item = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, String(value));
    if (text !== undefined) item.textContent = text;
    parent.append(item);
    return item;
  };
  return node;
}
const wait = (text) => el("p", {class: "pv-wait", text});
// 那一組的圖讀不到（F6）：在圖區直接講原因、給「重試」，不准一直停在「讀這一組的圖…」。
const failedBox = (problem) => el("div", {class: "pv-wait pv-failed", role: "alert"},
  el("span", {text: `這一組的圖讀不到：${problem}`}), el("button", {type: "button", class: "pv-retry"}, "重試"));
const pending = (state, loading) => (state.failure ? failedBox(state.failure) : wait(loading));
// 超過門檻多少：比顯示的最小刻度還小也照講「小於 0.1」，不准取整成 0.0（F5）。
const overWords = (value) => (value > 0 && value < 0.05 ? `<${NB}0.1` : fixed(value));
const GONE = "存著的構造已不在材料庫，請重選";

let view = "results";   // 有結果時左邊看結果還是調擺位
let tab = "low";        // 圖看哪一頁；換組不換頁
let roomTab = false;    // 第一次出結果時右欄換到「用途門窗」一次（之後照人點的）
let lastStale = {stale: false, reasons: []};

// ---- 現在看的用途與「要重新搜」 ----

function purposes() { return window.searchFacts?.()?.purposes || []; }
function viewing(state) {
  const facts = window.searchFacts?.(), searched = state?.data?.searched_purpose;
  const purpose = window.searchPurposeNow?.() ?? facts?.purpose;
  const found = !state?.historyMode && purpose ? purposes().find((item) => item.name === purpose) : null;
  if (found) return {name: found.name, label: found.label, thresholds: found.thresholds_db, window: found.window_ms};
  return {name: searched?.name ?? null, label: searched?.label ?? "搜尋時的用途", thresholds: searched?.thresholds_db ?? null, window: null};
}
function treatmentWord(item, treatment) {
  const choice = item.choices?.find((one) => one.kind === (treatment?.kind ?? "original"));
  const entry = treatment?.panel_entry && Object.values(item.materials || {}).flat().find((one) => one.id === treatment.panel_entry);
  return [choice?.label ?? "原樣", entry?.label].filter(Boolean).join("：");
}
// 用途、門窗處置跟那一場搜尋時不一樣就要重新搜。伺服器沒給那一場用的（舊考卷、舊回覆）就不判，不准把採用鈕無故鎖住；
// 方案正在重讀（searchFacts 暫時是空的）照上一次的判斷，採用鈕不准在那一小段閃成能按。
// 「現在選的」連存檔還在路上的那一筆一起算（F1）；側檔讀不回、門窗拿掉或換過、存著的構造用不了都判成不能採用（F4）。
const nowChoice = (item) => window.searchOpeningNow?.(item) ?? item.chosen ?? {kind: "original"};
const unusable = (item, now) => (["sliding_panel", "door_face_absorber"].includes(now.kind)
  && !(item.materials?.[now.kind] || []).some((entry) => entry.id === now.panel_entry));
function openingReasons(state, facts) {
  const reasons = [], found = facts.openings, asked = state.data?.searched_openings, places = state.data?.searched_places;
  if (found && found.state !== "done") reasons.push(found.reason || "現在的門窗處置讀不回");
  const broken = [asked, places].some((record) => record?.state === "failed");
  if (broken) reasons.push("那一場搜尋記的門窗處置讀不回，比不出改了什麼");
  const items = found?.state === "done" && Array.isArray(found.items) ? found.items : [];
  for (const item of items) {
    const now = nowChoice(item), same = now.kind === (item.chosen?.kind ?? "original") && (now.panel_entry ?? null) === (item.chosen?.panel_entry ?? null);
    const problem = (same && item.problem) || (unusable(item, now) ? GONE : "");
    if (problem) reasons.push(`${item.wall_name}${item.kind_name}${problem}`);
  }
  if (broken || asked?.state !== "done" || found?.state !== "done") return reasons;
  // 雙向比：那一場記的每一扇（含原樣的與指紋）跟現在這幾扇；舊搜尋沒記（absent）只比處置。
  const key = (item) => `${item.wall}:${item.key}`, before = new Map((asked.openings || []).map((item) => [key(item), item]));
  const marks = places?.state === "done" ? new Map(places.places.map((item) => [key(item), item.original_mark])) : null;
  const here = new Set(items.map(key));
  for (const place of new Set([...before.keys(), ...(marks?.keys() ?? [])])) {
    if (!here.has(place)) reasons.push(`搜尋時${found.wall_names?.[place.split(":")[0]] ?? ""}的一扇門窗現在找不到了`);
  }
  for (const item of items) {
    const name = `${item.wall_name}${item.kind_name}`;
    if (marks && !marks.has(key(item))) { reasons.push(`${name}是搜尋之後才有的`); continue; }
    if (marks && marks.get(key(item)) !== item.original_mark) { reasons.push(`${name}換過了`); continue; }
    const was = before.get(key(item)) ?? {kind: "original"}, now = nowChoice(item);
    if (was.kind !== now.kind || (was.panel_entry ?? null) !== (now.panel_entry ?? null)) reasons.push(`${name}改成${treatmentWord(item, now)}`);
  }
  return reasons;
}
function stale() {
  const state = window.placementBoardState?.();
  if (!state?.on || state.historyMode || state.running) { lastStale = {stale: false, reasons: []}; return lastStale; }
  const facts = window.searchFacts?.();
  if (!facts) return lastStale;
  if (state.job?.scheme_id && state.job.scheme_id !== window.searchSchemeName?.()) { lastStale = {stale: false, reasons: []}; return lastStale; }
  const reasons = [], searched = state.data?.searched_purpose, purpose = window.searchPurposeNow?.() ?? facts.purpose;
  if (searched?.name && purpose && searched.name !== purpose) {
    reasons.push(`用途改成${purposes().find((item) => item.name === purpose)?.label ?? facts.purpose_label ?? "別的用途"}`);
  }
  reasons.push(...openingReasons(state, facts));
  lastStale = {stale: reasons.length > 0, reasons};
  return lastStale;
}
window.placementStale = stale;

function drawStale(state) {
  const box = byId("pr-stale"), {stale: on, reasons} = stale();
  box.hidden = !on || !state?.on;
  box.textContent = on ? `${reasons.join("、")}；下面是改之前搜的，只供比較，要重新搜才能用。` : "";
  window.renderPlacementGo?.();
}

// ---- 左邊看結果／調擺位 ----

function setView(next) {
  view = next;
  if (next === "edit") { window.showSearchTab?.("place"); }
  draw();
  if (next === "edit") window.drawSearchPlan?.();
}
window.showPlacementView = setView;

// ---- 小平面 ----

// 房間座標 → 畫面：前牆在上、人面向前牆時的左手在左（同 search_plan.js 的 left：x0 往 −y、xL 往 +y、y0 往 +x、yL 往 −x）。
function planFrame(room, wall) {
  return {
    x0: {wide: room.Ly, deep: room.Lx, at: ([x, y]) => [y, x]},
    xL: {wide: room.Ly, deep: room.Lx, at: ([x, y]) => [room.Ly - y, room.Lx - x]},
    y0: {wide: room.Lx, deep: room.Ly, at: ([x, y]) => [room.Lx - x, y]},
    yL: {wide: room.Lx, deep: room.Ly, at: ([x, y]) => [x, room.Ly - y]},
  }[wall] ?? {wide: room.Lx, deep: room.Ly, at: ([x, y]) => [x, y]};
}
function wallEnds(room, wall, [u0, u1]) {
  return {x0: [[0, u0], [0, u1]], xL: [[room.Lx, u0], [room.Lx, u1]], y0: [[u0, 0], [u1, 0]], yL: [[u0, room.Ly], [u1, room.Ly]]}[wall] ?? null;
}
// 平面上看得到幾個周圍點：上、下兩點跟主位疊在一起，平面只看得到其餘幾點（點數照實際座標算，不寫死）。
function seatCounts(state) {
  const placed = state.detail?.placed, curves = state.detail?.curves || [];
  const primary = placed?.receiver_set?.primary_receiver_id ?? curves.find((curve) => curve.primary)?.receiver;
  const main = placed?.primary_m, shown = [];
  for (const [id, point] of Object.entries(placed?.receivers || {})) {
    if (id === primary || !main) continue;
    const flat = [point[0], point[1]];
    if (Math.hypot(flat[0] - main[0], flat[1] - main[1]) < 0.005) continue;
    if (shown.some((other) => Math.hypot(other[0] - flat[0], other[1] - flat[1]) < 0.005)) continue;
    shown.push(flat);
  }
  return {plan: shown, curve: curves.filter((curve) => !curve.primary && curve.points?.length).length};
}

function drawPlan(state, label) {
  const box = byId("pv-plan"), side = byId("pv-plan-side"), row = state.rows[state.chosen], placed = state.detail?.placed;
  byId("pv-plan-title").textContent = `${label}擺位`;
  side.replaceChildren();
  const room = placed?.scene?.room_m;
  if (!placed || !room) {
    box.replaceChildren(wait(state.detail ? "這一組沒有存下擺法" : state.failure ? "這一組的擺法讀不到" : "讀這一組的擺法…"));
    return;
  }
  const wall = placed.front_wall, frame = planFrame(room, wall);
  const width = Math.max(180, Math.min(320, box.clientWidth || 260)), pad = 22;
  const scale = Math.min((width - 2 * pad) / frame.wide, 150 / frame.deep);
  const height = frame.deep * scale + 2 * pad + 4, left = (width - frame.wide * scale) / 2;
  const px = (point) => { const [u, v] = frame.at(point); return [left + u * scale, pad + v * scale]; };
  const plan = svg(width, height, `${label}的擺位平面：喇叭、主位與周圍座位`);
  plan.classList.add("pv-plan-svg");
  const outline = placed.plan?.outline?.length >= 3 ? placed.plan.outline : [[0, 0], [room.Lx, 0], [room.Lx, room.Ly], [0, room.Ly]];
  plan.add("polygon", {points: outline.map(px).map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "), class: "room"});
  plan.add("line", {x1: left, x2: left + frame.wide * scale, y1: pad, y2: pad, class: "front"});
  plan.add("text", {x: width / 2, y: pad - 7, class: "word", "text-anchor": "middle"}, "前牆");
  // 門窗：照現在選的處置畫（改了還沒重新搜也看得到改成什麼）；名字寫在旁邊那一欄，不擠在圖上。
  const items = window.searchFacts?.()?.openings?.items || [];
  for (const item of items) {
    const ends = item.u_m ? wallEnds(room, item.wall, item.u_m) : null;
    if (!ends) continue;
    const [a, b] = ends.map(px), treated = nowChoice(item).kind !== "original";
    plan.add("line", {x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: `opening ${item.kind ?? "window"}${treated ? " treated" : ""}`,
      "data-opening": `${item.wall}:${item.key}`});
  }
  const counts = seatCounts(state);
  for (const point of counts.plan) { const [x, y] = px(point); plan.add("circle", {cx: x, cy: y, r: 2.6, class: "around"}); }
  const main = placed.primary_m;
  const speakers = Object.entries(placed.speakers || {});
  const centre = main ? px(main)[0] : width / 2;
  // 先放進頁面，字框才量得到（F7）；牆段照實際外框（不一定是長方形）加前牆那一條。
  box.replaceChildren(plan);
  const corners = outline.map(px), walls = corners.map((point, index) => [point, corners[(index + 1) % corners.length]]);
  walls.push([[left, pad], [left + frame.wide * scale, pad]]);
  const taken = [{x: width / 2 - 16, y: pad - 19, width: 32, height: 15}];  // 「前牆」那兩個字
  if (main) { const [x, y] = px(main); taken.push({x: x - 14, y: y - 6, width: 28, height: 31}); }  // 主位圓點與字
  const marks = speakers.map(([key, point]) => {
    const [x, y] = px([point.x, point.y]), half = Math.max(5, 0.125 * scale);
    plan.add("rect", {x: x - half, y: y - half, width: 2 * half, height: 2 * half, class: "speaker", "data-speaker": key});
    taken.push({x: x - half, y: y - half, width: 2 * half, height: 2 * half});
    return {key, x, y, half};
  });
  for (const {key, x, y, half} of marks) {
    // 左、右兩個字不壓方塊、不壓任何一段牆（PR #2011 F7：只看圖邊會壓到右牆）：先寫方塊內側（朝中間），
    // 不行換下面、上面、外側；四處都不行才照內側寫。
    const word = {left: "左", right: "右"}[key] ?? key, inward = x < centre ? 1 : -1;
    const spots = [[x + inward * (half + 4), y + 4, inward > 0 ? "start" : "end"], [x, y + half + 13, "middle"],
      [x, y - half - 5, "middle"], [x - inward * (half + 4), y + 4, inward > 0 ? "end" : "start"]];
    const text = plan.add("text", {class: "word"}, word);
    let chosenBox = null;
    for (const [tx, ty, anchor] of [...spots, spots[0]]) {
      text.setAttribute("x", tx); text.setAttribute("y", ty); text.setAttribute("text-anchor", anchor);
      chosenBox = wordBox(text, tx, ty, anchor);
      if (clear(chosenBox, width, height, walls, taken)) break;
    }
    taken.push(chosenBox);
  }
  if (main) {
    const [x, y] = px(main);
    plan.add("circle", {cx: x, cy: y, r: 5, class: "seat"});
    plan.add("text", {x, y: Math.min(height - 4, y + 19), class: "word", "text-anchor": "middle"}, "主位");
  }
  const params = row.params || {};
  const facts = [["離前牆", params.front_distance], ["間距", params.spacing], ["離喇叭", params.listening_distance]];
  const list = el("dl", {class: "pv-dims num"});
  for (const [word, value] of facts) list.append(el("dt", {text: word}), el("dd", {text: finite(value) ? `${metres(value)}${NB}m` : "—"}));
  side.append(list);
  const seats = counts.plan.length === counts.curve ? `周圍 ${counts.plan.length}${NB}個座位點` : `周圍座位：平面顯示 ${counts.plan.length}${NB}點`;
  side.append(el("p", {class: "pv-key-line"}, el("i", {class: "pv-dot", "aria-hidden": "true"}), seats));
  if (counts.plan.length !== counts.curve) side.append(el("p", {class: "pv-note", text: "上下兩點與主位重疊"}));
  if (items.length) {
    const openings = el("ul", {class: "pv-openings"});
    for (const item of items) {
      openings.append(el("li", {"data-opening": `${item.wall}:${item.key}`},
        el("i", {class: `pv-swatch ${item.kind ?? "window"}${nowChoice(item).kind !== "original" ? " treated" : ""}`, "aria-hidden": "true"}),
        `${item.wall_name}${item.kind_name}：${item.choices?.find((one) => one.kind === nowChoice(item).kind)?.label ?? "原樣"}`));
    }
    side.append(openings);
  }
}

// 字框（量得到就照量的，量不到照 11.5 px 一個字估）；跟圖邊、牆段（Liang–Barsky 裁線）、已經佔掉的框都不相交才算清楚。
function wordBox(text, tx, ty, anchor) {
  const found = text.getBBox?.();
  if (found?.width) return {x: found.x, y: found.y, width: found.width, height: found.height};
  const wide = 13 * [...text.textContent].length;
  return {x: anchor === "start" ? tx : anchor === "end" ? tx - wide : tx - wide / 2, y: ty - 12, width: wide, height: 16};
}
function crosses(b, [[x1, y1], [x2, y2]]) {
  let t0 = 0, t1 = 1;
  const dx = x2 - x1, dy = y2 - y1;
  for (const [p, q] of [[-dx, x1 - b.x], [dx, b.x + b.width - x1], [-dy, y1 - b.y], [dy, b.y + b.height - y1]]) {
    if (p === 0) { if (q < 0) return false; continue; }
    const t = q / p;
    if (p < 0) { if (t > t1) return false; t0 = Math.max(t0, t); } else { if (t < t0) return false; t1 = Math.min(t1, t); }
  }
  return true;
}
function clear(b, width, height, walls, taken) {
  const grown = {x: b.x - 1, y: b.y - 1, width: b.width + 2, height: b.height + 2};
  if (grown.x < 0 || grown.y < 0 || grown.x + grown.width > width || grown.y + grown.height > height) return false;
  if (walls.some((wall) => crosses(grown, wall))) return false;
  return !taken.some((o) => grown.x < o.x + o.width && o.x < grown.x + grown.width && grown.y < o.y + o.height && o.y < grown.y + grown.height);
}

// ---- 低頻三項、四區反射 ----

function bandText(band) { return Array.isArray(band) ? `${band[0]}–${band[1]}${NB}Hz` : ""; }
function drawSplit(row) {
  const box = byId("pv-split"), axes = row.axes;
  if (axes?.state !== "scored") {
    box.replaceChildren(el("p", {class: "pv-note", text: axes?.reason || "這一組沒有三項拆項"}));
    return;
  }
  const cell = (name, value, small, extra = "") => el("div", {class: `pv-axis${extra}`}, el("span", {class: "k", text: name}),
    el("b", {text: fixed(value)}), el("small", {text: small}));
  box.replaceChildren(cell("超低頻", axes.low, bandText(axes.bands_hz?.low)), el("span", {class: "op", "aria-hidden": "true", text: "＋"}),
    cell("中低頻", axes.mid, bandText(axes.bands_hz?.mid)), el("span", {class: "op", "aria-hidden": "true", text: "＋"}),
    cell("座位穩定度", axes.seat, bandText(axes.bands_hz?.seat)), el("span", {class: "op", "aria-hidden": "true", text: "＝"}),
    cell("低頻合計", axes.total, "越低越好", " total"));
}
const passes = (found, limit) => !found || !finite(limit) || found.level_db <= limit;
function drawZones(row, look) {
  const box = byId("pv-zones"), zones = row.zones;
  byId("pv-zone-title").textContent = `各區最強的一條，對照${look.label}門檻`;
  if (!zones) { box.replaceChildren(el("p", {class: "pv-note", text: "這一組沒有存反射資料"})); return; }
  const window = Math.round(zones.window_ms ?? 20);
  box.replaceChildren(...ZONES.map(([key, word]) => {
    const found = zones.zones?.[key], limit = look.thresholds?.[key], ok = passes(found, limit);
    // 一行狀態加門檻（綠字只表示達標、黃字只表示超過），一行哪一面、幾毫秒；窗內沒有就照講「20 ms 內沒有」。
    const status = !finite(limit) ? el("span", {class: "pv-status", text: "門檻讀不到"})
      : el("span", {class: "pv-status"}, ok ? el("span", {class: "ok", text: "達標"}) : el("span", {class: "over", text: `超過 ${overWords(found.level_db - limit)}`}),
        " ", el("small", {class: "num", text: `門檻 ${fixed(limit, 0)}`}));
    const where = found ? `${found.walls?.[0] ?? ""} ${fixed(found.delay_ms)}${NB}ms`.trim() : `${window}${NB}ms 內沒有`;
    return el("div", {class: "pv-zone", "data-zone": key, "data-ok": String(ok)}, el("span", {class: "k", text: word}),
      el("b", {class: "num", text: found ? `${fixed(found.level_db)}${NB}dB` : "沒有"}), status, el("small", {class: "num where", text: where}));
  }));
}

// ---- 兩分頁圖 ----

const tip = () => byId("pv-tip");
function showTip(chart, x, y, text) {
  const node = tip(), area = chart.getBoundingClientRect(), frame = chart.closest(".pv-chart-box").getBoundingClientRect();
  const view = chart.viewBox.baseVal, sx = area.width / view.width, sy = area.height / view.height;
  node.textContent = text;
  node.hidden = false;
  const leftPx = area.left - frame.left + x * sx, topPx = area.top - frame.top + y * sy;
  node.style.left = `${Math.min(Math.max(leftPx, 70), frame.width - 70)}px`;
  node.style.top = `${Math.max(topPx - 8, 18)}px`;
}
function hideTip() { if (tip()) tip().hidden = true; }

function lowChart(state, label, counts) {
  const box = byId("pv-low"), curves = state.detail?.curves, row = state.rows[state.chosen];
  const usable = (curves || []).filter((curve) => curve.points?.some(([, db]) => finite(db)));
  if (!usable.length) { box.replaceChildren(state.detail ? wait("這一組沒有存頻響") : pending(state, "讀這一組的圖…")); return null; }
  const primary = usable.find((curve) => curve.primary) || usable[0];
  const original = state.detail?.original?.points?.some(([, db]) => finite(db)) ? state.detail.original : null;
  const all = [...usable, ...(original ? [original] : [])].flatMap((curve) => curve.points).filter(([, db]) => finite(db));
  const freqs = all.map(([f]) => f), low = Math.min(...freqs), high = Math.max(...freqs);
  const reference = primary.points.filter(([, db]) => finite(db));
  const mean = reference.reduce((sum, [, db]) => sum + db, 0) / reference.length;
  const W = Math.max(480, box.clientWidth || 800), H = Math.max(120, box.clientHeight || 240), L = 40, R = 12, T = 24, B = 24;
  const lo = Math.log10(low), hi = Math.log10(high);
  const x = (f) => L + (Math.log10(f) - lo) / (hi - lo || 1) * (W - L - R);
  const shifted = all.map(([, db]) => db - mean);
  const top = Math.max(10, Math.ceil(Math.max(...shifted) / 10) * 10), bottom = Math.min(-10, Math.floor(Math.min(...shifted) / 10) * 10);
  const y = (db) => T + (top - db) / (top - bottom) * (H - T - B);
  const chart = svg(W, H, `${label}低頻頻率曲線：主位與周圍 ${counts.curve} 個座位點，${Math.round(low)}–${Math.round(high)} Hz`);
  chart.classList.add("pv-svg");
  for (let db = bottom; db <= top; db += 10) {
    chart.add("line", {x1: L, x2: W - R, y1: y(db), y2: y(db), class: db === 0 ? "grid zero" : "grid"});
    chart.add("text", {x: L - 6, y: y(db) + 4, class: "tick", "text-anchor": "end"}, signed(db, 0).replace("+0", "0"));
  }
  const ticks = [20, 30, 40, 50, 70, 100, 150, 200, 300].filter((f) => f >= low - 1e-9 && f <= high + 1e-9);
  for (const f of ticks) {
    const last = f === ticks.at(-1);
    chart.add("text", {x: x(f), y: H - 7, class: "tick", "text-anchor": last ? "end" : f === ticks[0] && x(f) < L + 8 ? "start" : "middle"}, last ? `${f}${NB}Hz` : String(f));
  }
  // 頻段括號（照登記簿的頻段，畫到圖有的範圍為止；被圖切掉的寫明到哪裡）。
  const bands = row.axes?.bands_hz;
  for (const [key, word] of [["low", "超低頻"], ["mid", "中低頻"]]) {
    const band = bands?.[key];
    if (!Array.isArray(band)) continue;
    const a = Math.max(band[0], low), b = Math.min(band[1], high);
    if (!(b > a)) continue;
    chart.add("line", {x1: x(a) + 2, x2: x(b) - 2, y1: T - 8, y2: T - 8, class: "band"});
    chart.add("text", {x: (x(a) + x(b)) / 2, y: T - 12, class: "tick band-word", "text-anchor": "middle"}, b < band[1] ? `${word}（圖到 ${Math.round(b)}${NB}Hz）` : word);
  }
  const draw = (curve, cls) => {
    let segment = [];
    const finish = () => {
      if (segment.length > 1) chart.add("polyline", {points: segment.join(" "), class: cls, "data-seat": curve.receiver ?? "original"});
      else if (segment.length === 1) { const [cx, cy] = segment[0].split(","); chart.add("circle", {cx, cy, r: 2, class: `${cls} dot`}); }
      segment = [];
    };
    for (const [f, db] of curve.points) {
      if (finite(db)) segment.push(`${x(f).toFixed(1)},${y(db - mean).toFixed(1)}`);
      else finish();
    }
    finish();
  };
  for (const curve of usable.filter((item) => item !== primary)) draw(curve, "curve around");
  if (original) draw(original, "curve original");
  draw(primary, "curve main");
  const marker = chart.add("circle", {cx: -10, cy: -10, r: 3.5, class: "hover-dot"});
  const hit = chart.add("rect", {x: L, y: T, width: W - L - R, height: H - T - B, class: "hit"});
  const who = (curve) => curve === original ? "原本位置的主位" : curve.primary ? "主位" : `${SEATS[curve.receiver] ?? curve.receiver}座位`;
  // 滑過：最近那一個頻率上，離游標最近的那一條（誰、幾 dB，對主位平均）。
  hit.addEventListener("pointermove", (event) => {
    const area = chart.getBoundingClientRect(), mx = (event.clientX - area.left) / area.width * W, my = (event.clientY - area.top) / area.height * H;
    let best = null;
    for (const curve of [...usable, ...(original ? [original] : [])]) {
      for (const [f, db] of curve.points) {
        if (!finite(db)) continue;
        const d = Math.abs(x(f) - mx) * 3 + Math.abs(y(db - mean) - my);
        if (!best || d < best.d) best = {d, f, db, curve};
      }
    }
    if (!best) return;
    marker.setAttribute("cx", x(best.f)); marker.setAttribute("cy", y(best.db - mean));
    showTip(chart, x(best.f), y(best.db - mean), `${fixed(best.f, best.f < 100 ? 1 : 0)}${NB}Hz · ${who(best.curve)} · ${signed(best.db - mean)}${NB}dB`);
  });
  hit.addEventListener("pointerleave", () => { marker.setAttribute("cx", -10); hideTip(); });
  box.replaceChildren(chart);
  return {low, high, original: Boolean(original)};
}

// 早期反射（04 那一張的豎線樣子）：直達為 0 dB，往下到 −30 dB；0 到時間窗；門檻照現在看的用途，一個數字一條虛線。
const SHORT = {天花: "天", 地板: "地", 家具: "家"};
const shortWalls = (walls) => (walls || []).map((name) => SHORT[name] ?? (name.length === 2 && name.endsWith("牆") ? name[0] : name)).join("＋");
function reflChart(state, label, look) {
  const box = byId("pv-refl"), found = state.detail?.reflections;
  if (!found || found.error) {
    box.replaceChildren(state.detail ? wait(found?.error || "這一次沒有存下早期反射") : pending(state, "讀這一組的圖…"));
    return;
  }
  const W = Math.max(480, box.clientWidth || 800), H = Math.max(120, box.clientHeight || 240), L = 40, R = 12, T = 14, B = 24;
  const end = Math.max(5, Math.round(found.window_ms ?? 20)), minDb = -30;
  const x = (ms) => L + ms / end * (W - L - R), y = (db) => T + Math.min(1, Math.max(0, db / minDb)) * (H - T - B);
  const chart = svg(W, H, `${label}主位早期反射：0–${end} ms，比直達聲低多少`);
  chart.classList.add("pv-svg");
  for (let db = 0; db >= minDb; db -= 10) {
    chart.add("line", {x1: L, x2: W - R, y1: y(db), y2: y(db), class: "grid"});
    chart.add("text", {x: L - 6, y: y(db) + 4, class: "tick", "text-anchor": "end"}, fixed(db, 0));
  }
  for (let ms = 0; ms <= end; ms += end > 20 ? 5 : 2) {
    const last = ms + (end > 20 ? 5 : 2) > end;
    chart.add("text", {x: x(ms), y: H - 7, class: "tick", "text-anchor": last ? "end" : ms === 0 ? "start" : "middle"}, last ? `${ms}${NB}ms` : String(ms));
  }
  const limits = new Map();
  for (const [key, word] of ZONES) {
    const value = look.thresholds?.[key];
    if (!finite(value)) continue;
    if (!limits.has(value)) limits.set(value, []);
    limits.get(value).push(word);
  }
  const words = [];
  for (const [value, names] of [...limits].sort((a, b) => b[0] - a[0])) {
    chart.add("line", {x1: L, x2: W - R, y1: y(value), y2: y(value), class: "limit"});
    // 兩條門檻靠太近：第二個字寫在線下面，不疊在一起。
    let ty = y(value) - 5;
    if (words.some((other) => Math.abs(other - ty) < 13)) ty = y(value) + 14;
    words.push(ty);
    chart.add("text", {x: W - R - 2, y: ty, class: "tick limit-word", "text-anchor": "end"}, `${names.join("／")} 門檻 ${fixed(value, 0)}${NB}dB`);
  }
  chart.add("line", {x1: x(0), x2: x(0), y1: y(minDb), y2: y(0), class: "stem direct"});
  chart.add("text", {x: x(0) + 6, y: y(0) + 4, class: "tick direct-word"}, "直達");
  // 比直達聲低 30 dB 以下的不畫（同 04）：擠在底線上看不出是哪一條，滑過也點不到。
  const paths = (found.paths || []).filter((path) => finite(path.delay_ms) && finite(path.level_db) && path.delay_ms <= end && path.level_db >= minDb)
    .map((path, index) => ({...path, index, over: finite(look.thresholds?.[path.zone]) ? path.level_db > look.thresholds[path.zone] : Boolean(path.over)}));
  const zoneWord = Object.fromEntries(ZONES);
  for (const path of [...paths].sort((a, b) => b.order - a.order)) {
    const group = chart.add("g", {class: `stem-group${path.over ? " over" : ""}${path.order === 1 ? " first" : ""}`, "data-over": String(path.over)});
    chart.add("line", {x1: x(path.delay_ms), x2: x(path.delay_ms), y1: y(minDb), y2: y(path.level_db), class: "stem"}, undefined, group);
    chart.add("circle", {cx: x(path.delay_ms), cy: y(path.level_db), r: path.order === 1 ? 3.2 : 2.4, class: "stem-dot"}, undefined, group);
    chart.add("line", {x1: x(path.delay_ms), x2: x(path.delay_ms), y1: y(minDb), y2: y(0), class: "stem-hit"}, undefined, group);
    group.addEventListener("pointerenter", () => showTip(chart, x(path.delay_ms), y(path.level_db),
      `${(path.walls || []).join(" → ")} · ${fixed(path.delay_ms)}${NB}ms · ${fixed(path.level_db)}${NB}dB${zoneWord[path.zone] ? ` · ${zoneWord[path.zone]}區` : ""}${path.over ? " · 超過門檻" : ""}`));
    group.addEventListener("pointerleave", hideTip);
  }
  // 最強的五條寫一字縮寫；跟已寫的字或門檻字疊到就換邊，兩邊都疊就不寫，滑過再看（同 04）。
  const boxes = words.map((ty) => ({l: W - R - 180, r: W - R, t: ty - 12, b: ty + 3}));
  boxes.push({l: x(0), r: x(0) + 30, t: y(0) - 8, b: y(0) + 8});
  for (const path of [...paths].sort((a, b) => b.level_db - a.level_db || a.delay_ms - b.delay_ms).slice(0, 5)) {
    const text = shortWalls(path.walls), wide = 13.2 * [...text].length, px = x(path.delay_ms), py = y(path.level_db);
    for (const [tx, ty, anchor] of [[px + 6, py - 6, "start"], [px - 6, py - 6, "end"], [px + 6, py + 16, "start"], [px - 6, py + 16, "end"]]) {
      const area = {l: anchor === "start" ? tx : tx - wide, r: anchor === "start" ? tx + wide : tx, t: ty - 12, b: ty + 3};
      if (area.l < L || area.r > W - R || area.t < 0 || area.b > y(minDb)) continue;
      if (boxes.some((other) => area.l < other.r && other.l < area.r && area.t < other.b && other.t < area.b)) continue;
      boxes.push(area);
      chart.add("text", {x: tx, y: ty, class: `tick stem-word${path.over ? " over" : ""}`, "text-anchor": anchor}, text);
      break;
    }
  }
  box.replaceChildren(chart);
}

function legend(state, counts, low) {
  const box = byId("pv-legend"), note = byId("pv-chart-note");
  const key = (cls, text) => el("span", {class: "pv-key"}, el("i", {class: cls, "aria-hidden": "true"}), text);
  if (tab === "low" && !state.detail) { note.textContent = ""; box.replaceChildren(); return; }  // 讀取中、讀不到：不寫「周圍 0 點」（F6）
  if (tab === "low") {
    const curves = counts.curve === counts.plan.length ? `周圍 ${counts.curve}${NB}點` : `周圍座位（曲線共 ${counts.curve}${NB}點）`;
    note.textContent = low ? `${Math.round(low.low)}–${Math.round(low.high)}${NB}Hz，dB 對主位平均` : "";
    box.replaceChildren(...[key("line main", "主位"), key("line around", curves), low?.original ? key("line original", "原本位置") : null].filter(Boolean));
  } else {
    const look = viewing(state);
    note.textContent = [`照${look.label}門檻`, window.placementFlutterText?.(state.detail?.reflections)].filter(Boolean).join("，");
    box.replaceChildren(key("stem", "一次反射"), key("stem faint", "二次以上"), key("limit", "門檻"), key("stem over", "超過門檻"));
  }
}

function showTab(next, focus = false) {
  tab = next;
  for (const [name, id] of [["low", "pv-tab-low"], ["refl", "pv-tab-refl"]]) {
    const button = byId(id), on = name === tab;
    button.setAttribute("aria-selected", String(on));
    button.tabIndex = on ? 0 : -1;
    if (on && focus) button.focus();
  }
  byId("pv-low").hidden = tab !== "low";
  byId("pv-refl").hidden = tab !== "refl";
  hideTip();
  draw();
}

// ---- 並排比 ----

function excess(row, look) {
  if (!row.zones?.zones || !look.thresholds) return null;
  let sum = 0;
  const over = [];
  for (const [key, word] of ZONES) {
    const found = row.zones.zones[key], limit = look.thresholds[key];
    if (!finite(limit)) return null;
    if (found && found.level_db > limit) { sum += found.level_db - limit; over.push(word); }
  }
  // 達標、顏色照沒取整的超標判（F5）；比「最低」照顯示的刻度比（顯示一樣的不分高下），微量超標（< 0.05）自成一格、不跟 0 同格。
  return {value: over.length ? Math.max(Math.round(sum * 10) / 10, 0.05) : 0, raw: sum, over};
}
function axisValue(row, key) {
  if (row.axes?.state === "scored") return {value: row.axes[key]};
  return {empty: row.axes?.state === "none" ? "量不到" : "未提供"};
}
function measuredValue(row, key) {
  const value = row.measured?.[key];
  return finite(value) ? {value} : {empty: row.measured ? "量不到" : "未提供"};
}
function drawCompare(state, look) {
  const rows = state.rows, searched = state.data?.searched_purpose, table = byId("pv-compare");
  byId("pv-compare-title").textContent = `${rows.length} 組並排比`;
  byId("pv-purposes").replaceChildren(el("span", {class: "pv-chip", text: `搜尋時用${searched?.label ?? "（沒有記）"}門檻`}),
    el("span", {class: "pv-chip now", text: `目前用${look.label}門檻檢視`}));
  const bands = rows.find((row) => row.axes?.bands_hz)?.axes?.bands_hz;
  const lines = [
    {name: "超低頻", unit: bandText(bands?.low), get: (row) => axisValue(row, "low"), show: (v) => fixed(v), lowest: true},
    {name: "中低頻", unit: bandText(bands?.mid), get: (row) => axisValue(row, "mid"), show: (v) => fixed(v), lowest: true},
    {name: "座位穩定度", unit: bandText(bands?.seat), get: (row) => axisValue(row, "seat"), show: (v) => fixed(v), lowest: true},
    {name: "早期反射", unit: "超過門檻 dB，四區加起來", get: (row) => excess(row, look) ?? {empty: "未提供"},
      show: (v, cell) => (cell.over.length ? `${cell.over.join("、")} 超過 ${overWords(cell.raw)}${NB}dB` : "全部達標"), tone: true, lowest: true},
    {name: "殘響時間", unit: "量測值：500 與 1000 Hz 的 T20 平均，秒；有目標區間，不標最低", get: (row) => measuredValue(row, "reverb_s"), show: (v) => fixed(v, 2), lowest: false},
    {name: "音色平衡", unit: "量測值：扣掉斜率後的殘差 RMS，左右平均，dB", get: (row) => measuredValue(row, "timbre_db"), show: (v) => fixed(v), lowest: true},
    {name: "左右聲道匹配", unit: "量測值：兩聲道全頻位準差，加權平均，dB", get: (row) => measuredValue(row, "channel_db"), show: (v) => fixed(v, 2), lowest: true},
    {name: "總代價", unit: `照${searched?.label ?? "搜尋時的用途"}搜的，越低越好`, get: (row) => (finite(row.total) ? {value: row.total} : {empty: "未提供"}), show: (v) => fixed(v, 3), lowest: true, strong: true},
  ];
  const head = el("tr", {}, el("th", {scope: "col", class: "pv-line-head", text: "項目"}),
    ...rows.map((_, index) => el("th", {scope: "col", class: `n${index === state.chosen ? " on" : ""}`, text: window.placementChoiceLabel?.(index) ?? `第 ${index + 1} 組`})));
  const body = lines.map((line) => {
    const cells = rows.map(line.get), values = cells.map((cell) => cell.value).filter(finite);
    const min = values.length ? Math.min(...values) : null, same = values.length > 1 && values.every((value) => value === min) && values.length === rows.length;
    const mark = line.lowest && values.length > 1 && !same;
    return el("tr", {"data-line": line.name, class: line.strong ? "strong" : null},
      el("th", {scope: "row"}, line.name, el("small", {text: [line.unit, same ? `${rows.length} 組一樣` : ""].filter(Boolean).join("；")})),
      ...cells.map((cell, index) => {
        const low = mark && finite(cell.value) && cell.value === min;
        const tone = line.tone && finite(cell.value) ? (cell.over?.length ? " over" : " ok") : "";
        return el("td", {class: `n num${index === state.chosen ? " on" : ""}${low ? " lowest" : ""}${tone}${finite(cell.value) ? "" : " empty"}`},
          finite(cell.value) ? line.show(cell.value, cell) : cell.empty, low ? el("small", {class: "pv-low-mark", text: "最低"}) : null);
      }));
  });
  table.replaceChildren(el("thead", {}, head), el("tbody", {}, ...body));
}

// ---- 01 帶過來的提醒 ----

function drawCarry(state) {
  const facts = window.searchFacts?.(), section = byId("pv-carry");
  const source = facts?.finalist_source, early = facts?.early_reflections;
  section.hidden = state.historyMode || (!source && !early);
  if (section.hidden) return;
  const same = byId("pv-same");
  if (!source) { same.className = "pv-same"; same.textContent = "這份方案不是從 01 決賽帶過來的，沒有附近擺位可以參考"; }
  else if (source.state === "failed") { same.className = "pv-same old"; same.textContent = source.reason || "追不回 01 的來源"; }
  else {
    // 帶入之後改過房間、擺位或牆材（#1993）：照伺服器那一句寫，附近擺位那一塊變灰、標明是原決賽那間的。
    same.className = `pv-same ${source.matches ? "ok" : "old"}`;
    same.replaceChildren(source.note || "", source.matches ? "" : el("small", {text: "下面附近擺位的數字是原決賽那一間的，不是現在這一份"}));
  }
  const nearby = byId("pv-nearby"), found = source?.nearby_placements;
  nearby.classList.toggle("past", Boolean(source && !source.matches));
  nearby.replaceChildren(el("div", {class: "pv-head"}, el("h3", {text: "附近 3 組擺位"}), el("small", {text: source ? (source.matches ? "01 決賽那一間" : "原決賽那一間的") : ""})));
  if (!found) nearby.append(el("p", {class: "pv-note", text: source?.reason || "沒有附近擺位可以參考"}));
  else {
    const table = el("table", {class: "pv-near num"});
    table.append(el("thead", {}, el("tr", {}, el("th", {text: "擺哪裡"}), el("th", {text: "超低頻"}), el("th", {text: "中低頻"}), el("th", {text: "座位穩定度"}))));
    const body = el("tbody");
    if (found.baseline) body.append(el("tr", {}, el("th", {text: "原擺位"}), ...["low", "mid", "seat"].map((key) => el("td", {text: fixed(found.baseline[key])}))));
    for (const point of found.points || []) {
      const cells = point.state === "scored" ? [["low", point.axis_low], ["mid", point.axis_mid], ["seat", point.axis_seat]].map(([key, value]) => {
        const change = point.change?.[key];
        return el("td", {}, fixed(value), finite(change) ? el("small", {text: Math.abs(change) < 0.05 ? "沒變" : `${change > 0 ? "變差" : "變好"} ${fixed(Math.abs(change))}`}) : null);
      }) : [el("td", {colspan: 3, class: "empty", text: point.reason || "這一組沒有數字"})];
      body.append(el("tr", {}, el("th", {}, point.label, el("small", {text: point.offset_text})), ...cells));
    }
    const worst = found.summary?.worst_change;
    if (worst) body.append(el("tr", {class: "sum"}, el("th", {text: "三組裡最多變差"}), ...["low", "mid", "seat"].map((key) => el("td", {text: fixed(Math.max(0, worst[key]))}))));
    table.append(body);
    nearby.append(table);
  }
  const box = byId("pv-early");
  box.replaceChildren(el("div", {class: "pv-head"}, el("h3", {text: "1–2 階早反射"}), el("small", {text: "照現在存著的擺位、只算距離；不是上面那幾組"})));
  if (!early || early.state !== "done") { box.append(el("p", {class: "pv-note", text: early?.reason || "這份方案沒有早反射提醒"})); return; }
  const total = early.summary?.total;
  if (total) {
    box.append(el("p", {}, `一階 ${total.first_order} 條（${total.first_order_on_opening} 條打在門窗上）、二階 ${total.second_order} 條（${total.second_order_on_opening} 條打在門窗上）`,
      finite(total.earliest_delay_ms) ? `，最早 ${fixed(total.earliest_delay_ms)}${NB}ms` : ""));
  }
  const items = facts?.openings?.items || [];
  if (items.length) {
    const list = el("ul", {class: "pv-openings"});
    for (const item of items) list.append(el("li", {}, el("b", {text: `${item.wall_name}${item.kind_name}`}), ` 現在：${treatmentWord(item, item.chosen)}`));
    box.append(list);
  }
  const both = early.ceiling?.both;
  if (both) box.append(el("p", {class: "pv-note", text: `天雲：一片蓋住兩支的天花反射點約 ${metres(both.width_m)} × ${metres(both.depth_m)}${NB}m，${both.fits_ceiling ? "天花放得下" : "天花放不下"}`}));
  const cuts = early.corners?.cut_walls || [];
  box.append(el("p", {class: "pv-note", text: cuts.length ? `切角 ${cuts.length} 處會多出一階反射` : "這間沒有切角"}));
  if (early.unrecognized_zones?.length) box.append(el("p", {class: "pv-note warn", text: `有 ${early.unrecognized_zones.length} 區看不出是不是門窗，先當一般牆算；是門窗的話回 01 的門窗清單改`}));
}

// ---- 整塊 ----

function draw() {
  const state = window.placementBoardState?.(), main = document.querySelector(".ss-main");
  const on = Boolean(state?.on);
  document.body.toggleAttribute("data-pr-board", on);
  // 有結果時進度那一塊收成一行、放進「‹ 搜過的紀錄」那一列（把畫面留給結果區）；沒有結果照原本放在下面。
  const top = byId("pr-top"), nav = document.querySelector(".placement-nav");
  if (top && nav && (top.parentElement === nav) !== on) {
    if (on) nav.insertBefore(top, byId("pr-restart"));
    else nav.after(top);
  }
  byId("pv-board").hidden = !on;
  byId("ss-mode").hidden = !on || state.historyMode;
  if (!on) {
    if (main) delete main.dataset.view;
    drawStale(state);
    return;
  }
  if (state.historyMode) view = "results";
  main.dataset.view = view;
  byId("mode-results").setAttribute("aria-pressed", String(view === "results"));
  byId("mode-edit").setAttribute("aria-pressed", String(view === "edit"));
  if (!roomTab && !state.historyMode && view === "results" && window.searchFacts?.()) {
    roomTab = true;
    window.showSearchTab?.("room");
  }
  drawStale(state);
  if (view !== "results") return;
  const row = state.rows[state.chosen];
  if (!row) return;
  const label = window.placementChoiceLabel?.(state.chosen) ?? `第 ${state.chosen + 1} 組`, look = viewing(state);
  const counts = seatCounts(state);
  drawPlan(state, label);
  drawSplit(row);
  drawZones(row, look);
  const low = tab === "low" ? lowChart(state, label, counts) : null;
  if (tab === "refl") reflChart(state, label, look);
  legend(state, counts, low);
  drawCompare(state, look);
  drawCarry(state);
}
let queued = 0;
window.drawPlacementBoard = () => { cancelAnimationFrame(queued); queued = requestAnimationFrame(draw); };

window.addEventListener("DOMContentLoaded", () => {
  byId("mode-results")?.addEventListener("click", () => setView("results"));
  byId("mode-edit")?.addEventListener("click", () => setView("edit"));
  byId("pv-tab-low")?.addEventListener("click", () => showTab("low"));
  byId("pv-tab-refl")?.addEventListener("click", () => showTab("refl"));
  // 分頁：左右鍵、Home／End 換頁（WAI-ARIA tabs 那一套）；換頁不換選的那一組。
  document.querySelector(".pv-tabs")?.addEventListener("keydown", (event) => {
    const next = {ArrowRight: "other", ArrowLeft: "other", Home: "low", End: "refl"}[event.key];
    if (!next) return;
    event.preventDefault();
    showTab(next === "other" ? (tab === "low" ? "refl" : "low") : next, true);
  });
  // 卡片：方向鍵換組，焦點跟著到新那一張。
  byId("pr-list")?.addEventListener("keydown", (event) => {
    const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[event.key];
    const state = window.placementBoardState?.();
    if (!step || !state?.on || !event.target.closest?.("button")) return;
    event.preventDefault();
    const count = state.rows.length, next = (Math.max(0, state.chosen) + step + count) % count;
    window.choosePlacement?.(next);
    byId("pr-list").querySelectorAll("button")[next]?.focus();
  });
  byId("pv-board")?.addEventListener("click", (event) => { if (event.target.closest?.(".pv-retry")) window.retryPlacement?.(); });
  let width = window.innerWidth;
  window.addEventListener("resize", () => { if (window.innerWidth !== width) { width = window.innerWidth; window.drawPlacementBoard(); } });
});
})();
