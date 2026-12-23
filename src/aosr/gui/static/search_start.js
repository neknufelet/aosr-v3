"use strict";
// 開始擺位搜尋頁（#700）：選方案 → 設定（可從之前一場帶入）→ 預覽 → 開始 → 清單、停止、接續、放進結果清單。
// #1342 設計稿 IA02：設定收進「更多設定」；沒搜過的方案照進階參數清單填好（最多 150 題、整間房、細算 5 組），
// 頁底橘鈕按一次就檢查加開跑（「只檢查設定」留在更多設定裡）。
// 判斷全交給伺服器（gui/search_jobs.py）；這裡只把表單排成搜尋設定、把回話照實印出來。
// 所有 POST 都帶 content-type: application/json（網頁中介層不收別的）。

const POLL_MS = 5000;
const WALLS = {x0: "x 起點牆", xL: "x 終點牆", y0: "y 起點牆", yL: "y 終點牆"};
const RUNNING = new Set(["starting", "searching", "finishing", "stopping"]);

const byId = (id) => document.getElementById(id);
const params = new URLSearchParams(window.location.search);
let schemeId = params.get("scheme");
let selectedJob = params.get("job") || params.get("run");
// 02 只搜擺位（老闆 12-01：搜房型只在 01 按「開始搜房型」）：01 下一步連結帶來的房型範圍（?Lx=…）不再接，第一階段那幾格收著不顯示。
let roomFromInput = null;
const rangeLink = "";
let facts = null;
window.searchFacts = () => facts;  // 02 的平面圖（search_plan.js）讀房間與主位
window.searchSchemeName = () => (facts ? schemeId : null);  // 方案檔的名字（頂列與天雲照這個讀、存）
window.searchMinDistance = () => advancedDefaults?.["room_search.min_distance_m"];  // 平面圖拖框的最近距離
let previous = [];
// 最後一次預覽成功送出的設定（JSON 字串）與它是哪一份方案的：開始只把這一份送到那一份方案；
// 表單改過或換方案就要重新預覽，畫面上的預覽才是真的會跑的。
let previewedBody = null;
let previewedScheme = null;
let previewedVersion = null;  // 檢查時伺服器讀到的方案檔版本：開跑帶回去核，中間被改存就不跑（Astra 補審 #1130 r1-1）
let schemeRead = 0;           // 第幾次按「讀這份方案」：晚到的舊回覆不准蓋掉新的（同名也算，#1130 r1-4）
// 表單每改一次加一：預覽回覆回來時表單已經又改過，那一份回覆就丟掉。
let formVersion = 0;
// 帶入的那一場的時間上限（秒）與表單上那一格當時的字：沒改過就原樣送回，不經過小時來回換算。
let loadedTime = null;
// 畫面上正在畫的那一跑：換看另一跑時清掉上一跑的結果連結與訊息。
let drawnJob = null;
// 上一次讀成功的方案：重讀同一份（例如回輸入頁改完喇叭再回來）不清掉已經填的表單。
let loadedScheme = null;
let loadedVersion = null;  // 頁面讀進來的方案檔是哪一版（讀方案的回覆帶的）：檢查時核，讀進來之後被改存過就不檢查、不開跑
let knownJobs = [];
let machineBusy = null;
let busyProblem = null;
let polling = false;

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value === false || value === null || value === undefined) continue;
    if (name === "text") node.textContent = value;
    else if (name === "on") for (const [event, handler] of Object.entries(value)) node.addEventListener(event, handler);
    else node.setAttribute(name, value === true ? "" : String(value));
  }
  for (const child of children) if (child !== null && child !== undefined) node.append(child);
  return node;
}

function say(id, text, bad = false) {
  const node = byId(id);
  node.textContent = text || "";
  node.classList.toggle("notice", bad);
}

async function api(path, body = undefined) {
  const options = body === undefined ? {} :
    {method: "POST", headers: {"content-type": "application/json"}, body: typeof body === "string" ? body : JSON.stringify(body)};
  try {
    const reply = await fetch(path, {cache: "no-store", ...options});
    let data;
    try { data = await reply.json(); } catch {
      data = {error: `伺服器出錯（狀態 ${reply.status}），回的不是 JSON；請把這一行交給維護的人`};
    }
    return {ok: reply.ok, status: reply.status, body: data};
  } catch (error) {
    return {ok: false, status: 0, body: {error: `連不到網頁伺服器：${error}`}};
  }
}

function shortDay(epoch) {
  const day = new Date(epoch * 1000);
  return `${String(day.getMonth() + 1).padStart(2, "0")}-${String(day.getDate()).padStart(2, "0")}`;
}

function when(epoch) {
  return new Date(epoch * 1000).toLocaleString("zh-TW", {hour12: false});
}

// ---- 表單 → 搜尋設定 ----

// field：出問題的那一格（或那一組）的 id，收在「更多設定」裡就打開它。
class FormProblem extends Error {
  constructor(message, field = null) { super(message); this.field = field; }
}

function label(id) {
  const named = byId(id).getAttribute("aria-label");
  if (named) return named;
  const node = byId(id).closest("label");
  return node ? node.firstChild.textContent.trim() : id;
}

function num(id, {integer = false, required = false} = {}) {
  const input = byId(id);
  // 瀏覽器解析不了的字（例如 1-2、0.3e）在 value 裡是空字串，不准當成空白省略。
  if (input.validity.badInput) throw new FormProblem(`「${label(id)}」要是${integer ? "整數" : "數字"}`, id);
  const raw = input.value.trim();
  if (raw === "") {
    if (required) throw new FormProblem(`「${label(id)}」要填`, id);
    return null;
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || (integer && !Number.isInteger(value))) {
    throw new FormProblem(`「${label(id)}」要是${integer ? "整數" : "數字"}`, id);
  }
  return value;
}

function span(lowId, highId, {required = false} = {}) {
  const low = num(lowId);
  const high = num(highId);
  if (low === null && high === null) {
    if (required) throw new FormProblem(`「${label(lowId)}」兩格都要填`, lowId);
    return null;
  }
  if (low === null || high === null) throw new FormProblem(`「${label(lowId)}」要兩格都填，或兩格都空白`, lowId);
  return {low, high};
}

const AXES = ["x", "y", "z"];

function boxRow(container, box = null) {
  const row = el("div", {class: "box-row"});
  for (const axis of AXES) {
    row.append(el("span", {text: `${axis}`}),
      el("input", {type: "number", step: "0.1", "aria-label": `${axis} 最小`, value: box ? box[axis].low : null}),
      el("span", {text: "～"}),
      el("input", {type: "number", step: "0.1", "aria-label": `${axis} 最大`, value: box ? box[axis].high : null}));
  }
  row.append(el("button", {type: "button", class: "quiet", text: "刪掉這一塊", on: {click: () => { row.remove(); changed(); }}}));
  row.addEventListener("input", changed);
  byId(container).append(row);
}

function boxes(container, word) {
  return [...byId(container).querySelectorAll(".box-row")].map((row, index) => {
    const inputs = [...row.querySelectorAll("input")];
    const values = inputs.map((input) => input.value.trim());
    if (inputs.some((input) => input.validity.badInput) || values.some((value) => value === "" || !Number.isFinite(Number(value)))) {
      throw new FormProblem(`第 ${index + 1} 塊${word}的六格都要填數字`, container);
    }
    const numbers = values.map(Number);
    return {x: {low: numbers[0], high: numbers[1]}, y: {low: numbers[2], high: numbers[3]}, z: {low: numbers[4], high: numbers[5]}};
  });
}

function stageOne() {
  return document.querySelector("input[name=stage]:checked").value === "one";
}

function readForm() {
  const one = stageOne();
  const layout = {front_wall: byId("front-wall").value, axis_offset_m: num("axis-offset") ?? 0,
    front_distance_m: span("front-low", "front-high", {required: true}),
    spacing_m: span("spacing-low", "spacing-high", {required: true}), wall_gap_m: num("wall-gap") ?? 0};
  if (byId("seat-locked").checked) layout.seat_locked = true;
  else {
    layout.listening_distance_m = span("listen-low", "listen-high", {required: true});
    // 耳高沒手改（還是照方案取到公分顯示的那個數）就送方案原值：顯示取位不是輸入（主線審查第一步第 35 條）。
    const ear = num("ear-height", {required: true});
    layout.ear_height_m = facts && ear === nowShown["ear-height"] ? facts.primary_m[2] : ear;
  }
  if (facts && !facts.has_speaker_setup) {
    layout.speaker_height_m = num("speaker-height", {required: true});
    layout.cabinet = {width_m: num("cabinet-width", {required: true}), depth_m: num("cabinet-depth", {required: true}),
      height_m: num("cabinet-height", {required: true}), acoustic_center_behind_front_m: num("cabinet-behind") ?? 0,
      acoustic_center_above_bottom_m: num("cabinet-above")};
  }
  const rear = searchSeatRear();
  if (!rear.custom && rear.value === null) throw new FormProblem("模式預設值讀不到，請重新整理再試");
  if (rear.problem) throw new FormProblem(`「座位離後牆至少」${rear.problem}`, "seat-rear");
  if (rear.value !== null) layout.seat_rear_wall_min_m = rear.value;  // 空白或 0＝不限：不送
  const range = span("range-low", "range-high");
  if (range) layout.listening_range_m = range;
  const angle = span("angle-low", "angle-high");
  if (angle) layout.base_angle_deg = angle;
  if (!one && facts && facts.has_cloud) {
    const tilt = span("cloud-tilt-low", "cloud-tilt-high");
    if (tilt) layout.cloud_tilt_deg = tilt;
  }
  layout.keep_out = boxes("keep-out", "禁區");
  const areas = boxes("speaker-areas", "可用區");
  if (areas.length) layout.speaker_areas = areas;
  const body = {layout, budget: num("budget", {integer: true, required: true}),
    convergence_run: num("convergence", {integer: true, required: true}),
    seed: num("seed", {integer: true, required: true}), n_startup_trials: num("startup", {integer: true, required: true}),
    batch_size: num("batch", {integer: true, required: true}), max_workers: num("workers", {integer: true, required: true}),
    constant_liar: byId("liar").checked};
  const hours = num("time-budget");
  if (hours !== null) {
    body.search_time_budget_s = loadedTime && byId("time-budget").value === loadedTime.text ? loadedTime.seconds
      : Math.round(hours * 3600 * 1e6) / 1e6;
  }
  if (one) {
    body.stage = "stage_one_fem_only";
    const room = {Lx: span("room-x-low", "room-x-high"), Ly: span("room-y-low", "room-y-high"), Lz: span("room-z-low", "room-z-high")};
    const area = num("room-area");
    if (room.Lx || room.Ly || room.Lz || area !== null) {
      layout.room_range = Object.fromEntries(Object.entries(room).filter(([, value]) => value));
      if (area !== null) layout.room_range.min_floor_area_m2 = area;
    }
    const cap = num("candidate-cap");
    if (cap !== null) body.stage_one_candidate_cap_s = cap;
    const top = num("top-n", {integer: true});
    if (top !== null) {
      body.stage_one_refine = {top_n: top, far_control_min_front_distance_m: num("far-control", {required: true})};
      const spread = num("area-spread");
      const difference = num("area-difference");
      if (spread !== null || difference !== null) {
        body.stage_one_refine.area_control_max_spread = spread;
        body.stage_one_refine.area_control_min_difference = difference;
      }
    }
  } else {
    const refineBudget = num("refine-budget", {integer: true});
    if (refineBudget !== null) body.refine = {budget: refineBudget, convergence_run: num("refine-convergence", {integer: true, required: true})};
    const offset = num("feedback-offset");
    if (offset !== null) body.feedback = {offset};
  }
  return body;
}

function put(id, value) {
  byId(id).value = value === null || value === undefined ? "" : String(value);
}

function putSpan(lowId, highId, value) {
  put(lowId, value ? value.low : null);
  put(highId, value ? value.high : null);
}

// 換方案時表單回到空白（只留方案自己給的預設），不留上一份方案的距離、禁區、可用區。
function clearForm() {
  for (const input of byId("form-block").querySelectorAll("input[type=number]")) input.value = "";
  put("budget", null);
  put("axis-offset", 0);
  document.querySelector("input[name=stage][value=two]").checked = true;
  byId("seat-locked").checked = false;
  byId("keep-out").replaceChildren();
  byId("speaker-areas").replaceChildren();
  loadedTime = null;
  pickedRear = false;
  carriedRear = null;
  delete byId("form-block").dataset.previous;
  byId("front-wall").value = facts.front_wall_guess;
  rangesTouched = false;
  angleTouched = false;
  rangesFrom = null;
  fillNow();
  if (!facts.has_speaker_setup) put("speaker-height", facts.speaker_height_m);
  if (facts.has_cloud) putSpan("cloud-tilt-low", "cloud-tilt-high", facts.cloud_tilt_default);
}

// 手動沿用或重跑的場次若不是內建距離，就以自訂顯示（舊場沒設＝不限）。
// 只影響這份表單，按任一模式即回到該模式的設定，不覆蓋另存的自訂值。
let pickedRear = false;
// 自訂開著、這台瀏覽器沒記過這份方案的數字：開頁自動帶入的那一場有這一格就照那一場，範圍重放、切換模式再回來也照它。
// 只在這一頁；人改過才記住。
let carriedRear = null;
const rearDefault = () => advancedDefaults?.["seat_range.rear_wall_min_m"] ?? null;
function fillRear(layout = {}, picked = false) {
  const then = layout.seat_rear_wall_min_m ?? null, stored = window.seatRear.read(schemeId);
  if (!picked && then !== null && customTable()) carriedRear = then;
  const kept = stored === undefined && carriedRear !== null ? carriedRear : stored;
  pickedRear = picked && then !== rearDefault();
  const custom = pickedRear || Boolean(customTable());
  put("seat-rear", picked ? then : custom && kept !== undefined ? kept : rearDefault());
  drawPosture();
}
// 送出、檢查與圖面讀同一個值，工作／聆聽不讀隱藏的自訂欄位。
function searchSeatRear() {
  const custom = !byId("seat-rear-02").hidden;
  return custom ? {custom, ...window.seatRear.typed(byId("seat-rear"))} : {custom, value: rearDefault()};
}

// 之前一場的設定填回表單；表單沒有的格不偷偷帶，回傳帶不進來的那幾樣（照講給人看）。
function fillForm(settings, {picked = false} = {}) {
  const layout = settings.layout;
  const dropped = [];
  if (facts && facts.has_speaker_setup) dropped.push("喇叭高與箱體（這份方案自己有喇叭設定，照方案）");
  if (facts && !layout.seat_locked && layout.ear_height_m !== facts.primary_m[2]) dropped.push("耳高（照現在的座位）");
  if (settings.stage && settings.refine) dropped.push("細算上限（第一階段不用）");
  if (settings.stage && settings.feedback) dropped.push("回饋偏移（第一階段不用）");
  // 02 只搜擺位（搜房型在 01）：第一階段那一場的範圍照帶，「搜什麼」不跟著切過去（Astra 審包三＋四第 1 條：切過去畫面上切不回來）。
  if (settings.stage) dropped.push("搜房型（02 只搜擺位；搜房型回 01）");
  document.querySelector("input[name=stage][value=two]").checked = true;
  byId("front-wall").value = layout.front_wall;
  if (facts) fillNow();  // 「現在」那幾格照這一場的前牆量
  put("axis-offset", layout.axis_offset_m);
  putSpan("front-low", "front-high", layout.front_distance_m);
  putSpan("spacing-low", "spacing-high", layout.spacing_m);
  byId("seat-locked").checked = Boolean(layout.seat_locked);
  putSpan("listen-low", "listen-high", layout.listening_distance_m);
  rangesTouched = true;  // 帶入的範圍是那一場的，現在位置改了也不跟著搬
  const modeAngle = facts ? modeTable()?.base_angle_deg : undefined;  // 那一場的夾角就是模式預設：不算手改（複審第 8 條）
  angleTouched = Boolean(layout.base_angle_deg) && !(modeAngle && layout.base_angle_deg.low === modeAngle.low && layout.base_angle_deg.high === modeAngle.high);
  rangesFrom = facts ? modeName() : null;
  if (facts && !facts.has_speaker_setup) {
    put("speaker-height", layout.speaker_height_m);
    put("cabinet-width", layout.cabinet.width_m);
    put("cabinet-depth", layout.cabinet.depth_m);
    put("cabinet-height", layout.cabinet.height_m);
    put("cabinet-behind", layout.cabinet.acoustic_center_behind_front_m);
    put("cabinet-above", layout.cabinet.acoustic_center_above_bottom_m);
  }
  put("wall-gap", layout.wall_gap_m);
  fillRear(layout, picked);
  putSpan("range-low", "range-high", layout.listening_range_m);
  putSpan("angle-low", "angle-high", layout.base_angle_deg);
  // 天雲角度照那一場：那一場有搜就帶它的範圍，沒搜就清空（空白＝這次也不搜），不偷偷換成預設範圍。
  let tiltNote = "";
  if (facts && facts.has_cloud) {
    putSpan("cloud-tilt-low", "cloud-tilt-high", layout.cloud_tilt_deg);
    if (!settings.stage && !layout.cloud_tilt_deg) tiltNote = "；天雲角度：那一場沒搜，這次也不搜（要搜就按程式搜角度）";
  }
  byId("keep-out").replaceChildren();
  for (const box of layout.keep_out || []) boxRow("keep-out", box);
  byId("speaker-areas").replaceChildren();
  for (const box of layout.speaker_areas || []) boxRow("speaker-areas", box);
  const room = layout.room_range || {};
  putSpan("room-x-low", "room-x-high", room.Lx);
  putSpan("room-y-low", "room-y-high", room.Ly);
  putSpan("room-z-low", "room-z-high", room.Lz);
  put("room-area", room.min_floor_area_m2);
  put("budget", settings.budget);
  put("convergence", settings.convergence_run);
  put("time-budget", settings.search_time_budget_s ? settings.search_time_budget_s / 3600 : null);
  loadedTime = settings.search_time_budget_s ? {seconds: settings.search_time_budget_s, text: byId("time-budget").value} : null;
  put("refine-budget", settings.refine ? settings.refine.budget : null);
  put("refine-convergence", settings.refine ? settings.refine.convergence_run : null);
  put("feedback-offset", settings.feedback ? settings.feedback.offset : null);
  put("candidate-cap", settings.stage_one_candidate_cap_s);
  const refined = settings.stage_one_refine;
  put("top-n", refined ? refined.top_n : null);
  put("far-control", refined ? refined.far_control_min_front_distance_m : null);
  put("area-spread", refined ? refined.area_control_max_spread : null);
  put("area-difference", refined ? refined.area_control_min_difference : null);
  put("startup", settings.n_startup_trials);
  put("batch", settings.batch_size);
  put("workers", settings.max_workers);
  put("seed", settings.seed);
  byId("liar").checked = settings.constant_liar !== false;
  showStage();
  changed();
  return (dropped.length ? `；這幾樣沒帶入：${dropped.join("、")}` : "") + tiltNote;
}

function showStage() {
  const one = stageOne();
  byId("room-fields").hidden = !one;
  byId("stage-one-budget").hidden = !one;
  byId("stage-two-budget").hidden = one;
  window.drawSearchCloud?.();  // 天雲角度：固定或程式搜，照兩格有沒有填
  byId("free-seat").hidden = byId("seat-locked").checked;
  byId("seat-range-title").hidden = byId("seat-locked").checked && byId("seat-rear-02").hidden;
  byId("start").textContent = one ? "開始搜房型" : "開始搜擺位";
  window.drawSearchPlan?.();
}

function changed() {
  formVersion += 1;
  previewedBody = null;
  previewedScheme = null;
  previewedVersion = null;
  byId("preview-block").hidden = true;
  say("start-message", "");
  showStage();
  checkRanges();
}

// ---- 方案與之前的場次 ----

async function loadSchemes() {
  const reply = await api("/api/schemes");
  const pick = byId("scheme-pick");
  pick.replaceChildren();
  if (!reply.ok) { say("scheme-message", reply.body.error, true); return; }
  for (const name of reply.body.schemes) pick.append(el("option", {value: name, text: name}));
  // 正在算的那一份加字（#1735 第 5 條）：value 不動；問到了才補字，讀方案不等它（審查 #1735 第 8 條）。
  window.aosrRunning?.().then((running) => {
    for (const option of pick.options) {
      option.textContent = running && running.scheme === option.value ? `${option.value}　· 正在${running.doing}` : option.value;
    }
  });
  if (!reply.body.schemes.length) say("scheme-message", "還沒有存過的方案：先到方案輸入頁存一份");
  if (schemeId && reply.body.schemes.includes(schemeId)) { pick.value = schemeId; await loadScheme(); }
  else {  // 網址沒帶方案或那一份不在：頂列的框先開著讓人選一份；左邊不放空白（#1735 第 3 條）
    window.openSearchSource?.();
    showEmpty(reply.body.schemes);
  }
}

// 沒讀到方案：左邊藏平面圖與執行紀錄，改放「還沒打開方案。」與三顆按鈕（#1735 第 3 條）。
// 網址指名了某一跑（舊的 /search-start?job=… 連結）：執行紀錄照舊露出來，只藏平面圖（審查 #1735 第 6 條）。
function showEmpty(schemes) {
  document.body.dataset.ssEmpty = new URLSearchParams(location.search).get("job") ? "job" : "1";
  const row = byId("ss-empty-buttons");
  row.replaceChildren();
  const last = window.lastSchemeName?.();
  if (last && schemes.includes(last)) {
    row.append(el("a", {href: `/search-start?scheme=${encodeURIComponent(last)}`, text: `打開上次的 ${last} ▸`}));
  }
  // 按了不准被整頁「點外面就收起來」那一下接著收掉（search_source.js，審查 #1735 第 5 條）。
  row.append(el("button", {type: "button", text: "選一份方案 ▾", on: {click: (event) => {
    event.stopPropagation();
    window.openSearchSource?.();
  }}}));
  byId("ss-empty").hidden = false;
  // 正在搜擺位的那一份：問到了才補在最前面，不等它（審查 #1735 第 8 條）。
  window.aosrRunning?.().then((now) => {
    if (!now || now.stage !== "02" || !document.body.dataset.ssEmpty || row.querySelector(".ss-running")) return;
    row.prepend(el("a", {class: "ss-running", href: now.href, text: `打開正在算的 ${now.scheme} ▸`}));
  });
}

function hideEmpty() {
  delete document.body.dataset.ssEmpty;
  byId("ss-empty").hidden = true;
}

// 這一頁這一份正在搜擺位：右欄三塊的欄位與按鈕停用、最上面放一行說明（#1735 第 4 條）；停止或算完就解開。
const LOCK_BLOCKS = ["form-block", "cloud-block", "furniture-block"];
function lockBlock(block, first) {
  if (!block.querySelector(".ss-locked")) {
    const note = el("p", {class: "ss-locked", id: first ? "ss-locked" : null});
    note.append(el("b", {text: "正在搜擺位"}), "：下面是這一跑用的設定，先鎖住。要改設定，先按頁底「停止」。");
    block.prepend(note);
  }
  for (const node of block.querySelectorAll("input, select, textarea, button")) {
    if (node.disabled) continue;  // 本來就停用的不動它，解開時也不會被我們打開
    node.disabled = true;
    node.dataset.ssLocked = "1";
  }
}
function applyLock() {
  if (document.body.dataset.ssRunning === "1") {
    LOCK_BLOCKS.forEach((id, index) => lockBlock(byId(id), index === 0));
    const add = byId("add-keep-out");
    if (!add.disabled) { add.disabled = true; add.dataset.ssLocked = "1"; }
    return;
  }
  const notes = document.querySelectorAll(".ss-locked"), locked = document.querySelectorAll("[data-ss-locked]");
  // 沒有鎖著的就不動：下面重算會改到「停用」，盯著它的觀察者又叫回這裡，一直有東西可改就停不下來。
  if (!notes.length && !locked.length) return;
  for (const note of notes) note.remove();
  for (const node of locked) { node.disabled = false; delete node.dataset.ssLocked; }
  // 解開之後照頁面自己的規矩重算該停用的（沒讀到方案時「＋ 禁區」與預算停用、量不出前牆時「現在」三格停用），
  // 不准一律打開（審查 #1736 第 4 條）。右欄正在載入或切換方案時的姿勢鈕／喇叭類型鈕也同步重算（#2050 B1）。
  if (facts) checkRanges(); else showForm(false);
  window.drawSearchModes?.();
  window.drawSearchSpeakerKind?.();
}

// 方案事實只給人看：公尺取到公釐（表單與送出的設定照原值，不經過這裡）。
const mm = (value) => String(Number(value.toFixed(3)));

function factLines(data) {
  const room = data.room_m;
  const [x, y, z] = data.primary_m.map(mm);
  return [`房間：x ${mm(room.Lx)} × y ${mm(room.Ly)} × 高 ${mm(room.Lz)} 公尺`, `主位（耳朵）：x ${x}、y ${y}、高 ${z} 公尺`,
    data.speaker_setup || "喇叭：這份方案沒有設喇叭類型與擺法",
    data.furniture ? `家具：${data.furniture} 件（跟著主位一起移動${data.has_cloud ? "；天雲角度可搜" : "，不是搜尋變數"}）` : "家具：沒有",
    `前牆預設：${WALLS[data.front_wall_guess]}（主位面向這一面；可以改）`];
}

// 每一次讀方案帶流水號，只收最新那一次：晚到的舊回覆一律丟掉（Astra 審 #1485 五審高 1：新的先到、舊的後到，
// 舊的把畫面帶回舊模式）。模式存好後等「最新那一次」讀完才換範圍；被取代的舊讀檔掛著不回來也不等它（六審高 4）。
let readSeq = 0;
let readDone = readSeq;  // 讀完的最新那一次是第幾次
let waitingForRead = [];
function settledRead() {
  return readDone === readSeq ? Promise.resolve() : new Promise((resolve) => waitingForRead.push(resolve));
}
// 等「讀完哪一份」（PR #2011 F2）：按下那一刻正在讀的是哪一份就記哪一份；等的時候換讀了別份，當下回 "switched"（不等別份讀完、
// 不准把這一按移到別份方案上）；讀完同一份回 "read"，讀不成回 "failed"。
let readingName = null;
let readWatchers = [];
function settledReadOf(target) {
  return new Promise((resolve) => {
    if (readDone === readSeq) resolve(schemeId === target ? "read" : "failed");
    else readWatchers.push({target, resolve});
  });
}
// 頁底「用第 N 組」與橘鈕在方案讀到一半時等它讀完（#1994：那一小段方案名字是空的，按了默默沒反應）。
window.searchSettledRead = settledRead;
window.searchSettledReadOf = settledReadOf;
window.searchReading = () => readDone !== readSeq;
window.searchReadingName = () => readingName;
async function loadScheme() {
  const wanted = byId("scheme-pick").value;
  if (!wanted) return;
  readWatchers = readWatchers.filter((watch) => watch.target === wanted || void watch.resolve("switched"));
  readingName = wanted;
  const mine = ++readSeq;
  try { await readScheme(wanted, mine); } finally {
    if (mine === readSeq) {
      readDone = mine;
      const waiting = waitingForRead, watchers = readWatchers;
      waitingForRead = [];
      readWatchers = [];
      for (const resolve of waiting) resolve();
      for (const watch of watchers) watch.resolve(schemeId === watch.target ? "read" : "failed");
    }
  }
}
async function readScheme(wanted, mine) {
  const switching = wanted !== loadedScheme;  // 換讀別份（不是存好之後重讀同一份）
  // 一換方案先作廢預覽、收起表單：讀失敗或還在讀時，不准拿上一份方案預覽過的設定開在這一份上。
  changed();
  schemeId = null;
  facts = null;
  showForm(false);
  byId("scheme-facts").hidden = true;
  say("scheme-message", `正在讀方案「${wanted}」…`);
  const savesAtSend = window.searchSaveCount?.();
  const read = ++schemeRead;
  const reply = await api(`/api/search-jobs/schemes/${encodeURIComponent(wanted)}`);
  // 等的時候又按了一次「讀這份方案」（同名也算：別的分頁可能剛改存過）：這一次的回覆是舊的，整個不用（#1130 r1-4；Astra 審 #1485 五審高 1）。
  if (mine !== readSeq || read !== schemeRead) return;
  // 換讀別份讀不成：天雲那一塊也收起來（留著上一份的格子給人改，會默默存回上一份）。存好之後重讀同一份失敗不收：
  // 排在後面的改動照樣要存回這一份，收起來會把它們丟掉（12-02 Fable 審查第 1 條）。
  if (byId("scheme-pick").value !== wanted) {
    say("scheme-message", "讀的時候下拉換過了，請再按「讀這份方案」", true);
    if (switching) window.loadSearchCloud?.();
    return;
  }
  // 讀的路上右欄存好過一次（例如換了模式）：這一份是存之前的，重讀（Astra 審 #1485 高 1：舊回覆把畫面帶回舊模式）。
  if (savesAtSend !== window.searchSaveCount?.()) { await loadScheme(); return; }
  // 讀失敗：表單收起來，但裡面打的字還是這一份的（loadedScheme 不動）；再讀成功就照你填的留著，不換回上一場設定（#1130 r1-3）。
  if (!reply.ok) {
    say("scheme-message", reply.body.error, true);
    if (switching) window.loadSearchCloud?.();
    return;
  }
  facts = reply.body;
  loadedVersion = reply.body.scheme_version ?? null;
  schemeId = wanted;
  window.rememberLastScheme?.(schemeId);  // 記住上次打開的方案（#1735 第 2 條）
  hideEmpty();
  say("scheme-message", `已讀方案「${schemeId}」`);
  byId("facts-list").replaceChildren(...factLines(facts).map((line) => el("li", {text: line})));
  if (facts.zoned) byId("facts-list").append(el("li", {class: "notice", text: facts.zoned}));
  byId("scheme-facts").hidden = false;
  byId("speaker-fields").hidden = facts.has_speaker_setup;
  if (loadedScheme === schemeId) {
    fillNow();
    followMode();
    showForm(true);
    say("scheme-message", `已重讀方案「${schemeId}」；表單照你填的留著`);
  } else {
    // 表單等上一場設定（沒搜過或讀失敗時是進階四格的預設）填好才亮出來：先亮的話，人一打字，
    // 晚到的那一份就把剛打的字蓋掉（#1188 第 3 條）。
    // 表單清掉的那一刻起就不算「讀過這一份」：等的時候改讀回上一份，要重新帶入，不是「表單照你填的留著」。
    loadedScheme = null;
    clearForm();
    await Promise.all([loadPrevious(reply.body), fillCabinetDefaults(reply.body)]);
    // 等的時候又讀了一次方案（或讀失敗）：表單亮不亮歸後來那一次管，這一次到此為止。
    if (facts !== reply.body || mine !== readSeq) return;
    // 代表箱體跟範圍一起到：範圍放的時候箱寬還沒填，間距最寬再照箱寬放一次（Astra 審 #1485 中 13）。
    if (!rangesTouched && !facts.has_speaker_setup) { defaultRanges(advancedDefaults); checkRanges(); }
    loadedScheme = schemeId;
    showForm(true);
    applyRoomFromInput();
  }
  // 01 帶來的範圍留在網址上（重新整理照樣是那一組）；換讀別份方案就不留。
  const kept = rangeLink && params.get("scheme") === schemeId ? rangeLink : "";
  history.replaceState(null, "", `?scheme=${encodeURIComponent(schemeId)}${kept}${selectedJob ? `&job=${selectedJob}` : ""}`);
  changed();
  window.drawSearchSource?.();
  window.loadSearchCloud?.();
  window.followPlacementSearch?.();
  // 這一份正在別一步算（搜房型或最佳化材料）：講明並給一條連過去（#1735 第 5 條）；不等它（審查 #1735 第 8 條）。
  const asked = schemeId;
  window.aosrRunning?.().then((running) => {
    if (!running || running.scheme !== asked || schemeId !== asked || running.stage === "02") return;
    const node = byId("scheme-message");
    node.classList.remove("notice");
    // 跳頁前先等右欄排隊的存檔（審查 #1736 第 2 條），跟頂列「回去看 ▸」同一支。
    node.replaceChildren(`這份方案正在${running.doing}：`, window.aosrGoLink?.(running.href, "去看 ▸") ?? el("a", {href: running.href, text: "去看 ▸"}));
  });
}
window.reloadSearchScheme = () => loadScheme();

// 表單亮不亮：「＋ 禁區」在平面圖上（不在表單裡），表單收著（還在等上一場設定）時一起停用——那時加的那一塊，
// 上一場設定回來就會被整排換掉（Astra 補審 #1130 r2-C）。頁底「最多幾題」也不在表單裡，一樣停用：那時打的字，
// 晚到的上一場設定或進階預設會蓋掉（主線審查第一步第 37 條）。
function showForm(on) {
  byId("form-block").hidden = !on;
  byId("ss-tabs").hidden = !on;  // 右欄那排分頁跟表單一起亮（search_tabs.js）
  byId("add-keep-out").disabled = !on;
  byId("budget").disabled = !on;
  window.drawSearchRoom?.();  // 右欄「用途門窗」那一格跟著方案讀到才亮（search_openings.js，#2009）
  window.drawSearchModes?.();  // 表單亮起時方案文件可能尚未讀回，先更新姿勢鈕停用狀態（#2050）
}

function applyRoomFromInput() {
  if (!roomFromInput) return;
  const wanted = roomFromInput;
  roomFromInput = null;
  if (facts?.scheme_id !== wanted.scheme) return;  // 讀的不是 01 那一份：範圍不套到別間房
  const spans = [["Lx", "x"], ["Ly", "y"], ["Lz", "z"]].map(([key, axis]) => {
    const lo = wanted[`${key}_low`] ?? facts.room_m?.[key], hi = wanted[key];
    return [axis, Number.isFinite(lo) && hi !== null && hi > lo ? {low: lo, high: hi} : null];
  });
  if (!spans.some(([, span]) => span)) return;
  document.querySelector("input[name=stage][value=one]").checked = true;
  // 上一場帶入的房型範圍整組換掉：01 說固定的那一邊就是固定，地板下限也照 01（沒填就空）。
  for (const [axis, span] of spans) putSpan(`room-${axis}-low`, `room-${axis}-high`, span);
  put("room-area", wanted.area);
}

async function loadPrevious(read) {
  const [reply, defaults] = await Promise.all([api("/api/search-jobs/previous"), readAdvancedDefaults()]);
  if (read !== facts) return;  // 等回覆時又讀了別份方案：這一份回覆不用，連選單都不碰（#1358 審查：晚回的會清掉新那份的選單）
  const pick = byId("previous-pick");
  pick.replaceChildren();
  byId("previous-list").replaceChildren();
  byId("previous-menu").hidden = true;
  fillRear();
  byId("form-block").dataset.previous = "read";  // 這一份方案的「之前的搜尋」處理完了（考卷等這個，不等那一行字）
  // 回 200 但內容不是清單（例如不是 JSON）也當讀失敗：照講一句、補預設，表單照樣亮得出來。
  if (!reply.ok || !Array.isArray(reply.body.searches) || !Array.isArray(reply.body.skipped)) {
    say("previous-message", reply.body.error || "之前的搜尋讀不懂（伺服器回的內容不對），預算與停止那幾格要自己填", true);
    defaultAdvanced(defaults);
    return;
  }
  previous = reply.body.searches;
  byId("previous-row").hidden = !previous.length;
  for (const item of previous) {
    pick.append(el("option", {value: item.search_id,
      text: `${when(item.created_at)}　方案「${item.scheme_id}」${item.stage_one ? "（第一階段）" : "（第二階段）"}`}));
  }
  // 右欄頂上一行小字「沿用之前的設定 ▾」（老闆 12-01）：新的在上，每列只寫月-日與方案名，點了就帶入；一場都沒有就整行不出現。
  byId("previous-menu").hidden = !previous.length;
  byId("previous-list").replaceChildren(...previous.map((item) => el("li", {}, el("button", {type: "button", class: "quiet",
    text: `${shortDay(item.created_at)}　${item.scheme_id}`, on: {click: () => {
      pick.value = item.search_id;
      loadPreviousChoice();
      byId("previous-menu").open = false;
    }}}))));
  const skipped = reply.body.skipped.length ? `；${reply.body.skipped.length} 場讀不懂、沒列出來` : "";
  const restart = new URLSearchParams(location.search).get("restart");
  const requested = restart && previous.find((item) => item.search_id === restart && item.scheme_id === read.scheme_id && !item.stage_one);
  if (requested) {
    pick.value = requested.search_id;
    loadPreviousChoice();
    return;
  }
  const same = previous.find((item) => item.scheme_id === read.scheme_id && !item.stage_one);
  if (same) {
    pick.value = same.search_id;
    let dropped = fillForm(same.settings);
    // 那一場是另一個模式搜的（耳高是另一個模式的）：距離與夾角照現在的模式，不拿那一場的（Astra 審 #1485 中 5）。
    const thenMode = Object.keys(facts.mode_ears ?? {}).find((name) => Math.abs(facts.mode_ears[name] - same.settings.layout.ear_height_m) < 0.005);
    if (customTable()) {  // 01 開著自訂模式：範圍照那一組，不照那一場（亮著的是自訂，Fable 審 #1683 第 1 條）
      followMode(true);
      dropped += "；範圍照 01 自訂模式那一組";
    } else if (facts.posture && thenMode && thenMode !== facts.posture) {
      followMode(true);
      dropped += `；範圍照現在的${facts.posture === "working" ? "工作" : "聆聽"}模式`;
    }
    say("previous-message", `已帶入 ${when(same.created_at)} 那一場（同一份方案）的設定，可以再改${dropped}${skipped}`);
  } else {
    say("previous-message", "");
    defaultAdvanced(defaults);
  }
}

// 取樣與工作行程的預設（工程值，非產品規格）住進階參數清單（#1343，/api/params）；這裡不另寫一份數字。
// 清單讀一次就留著；讀不到時那幾格留空、講一句，不退回寫死的數字。種子沒有固定值：取今天日期。
let advancedDefaults = null;

async function readAdvancedDefaults() {
  if (advancedDefaults) return advancedDefaults;
  const reply = await api("/api/params");
  if (!reply.ok || !Array.isArray(reply.body.params)) return null;
  advancedDefaults = Object.fromEntries(reply.body.params.map((param) => [param.key, param.default]));
  return advancedDefaults;
}

// 方案沒設喇叭類型：喇叭高照方案、箱體照書架的代表箱體（/api/input-defaults，同 representative_speakers.toml），
// 人一格都不用填就能開跑（老闆 12-01「箱寬要填」）；之前一場帶入的照那一場。
let defaultCabinet = null;
window.searchDefaultCabinet = () => defaultCabinet;
async function fillCabinetDefaults(read) {
  if (read.has_speaker_setup) return;
  const reply = await api("/api/input-defaults");
  if (read !== facts || !reply.ok) return;
  defaultCabinet = reply.body.representative_speakers?.bookshelf?.cabinet ?? null;
  if (!defaultCabinet) return;
  const fields = {"cabinet-width": "width_m", "cabinet-depth": "depth_m", "cabinet-height": "height_m",
    "cabinet-behind": "acoustic_center_behind_front_m", "cabinet-above": "acoustic_center_above_bottom_m"};
  // 上一場已經帶入箱體（哪怕只填幾格、聲學中心留白＝箱高一半）就不補：補了會跟那一場的箱高對不上（Astra 審包三＋四第 4 條）。
  if (Object.keys(fields).some((id) => byId(id).value.trim() !== "")) return;
  for (const [id, key] of Object.entries(fields)) put(id, defaultCabinet[key]);
  window.drawSearchCloud?.();
}

// 喇叭與主位現在在哪（老闆 12-01：喇叭、座位改在 02 設；數字就在平面圖旁邊，不用打開座標）：改了就搬方案裡的兩支喇叭與座位、存回去，
// 範圍沒手動改過就跟著現在位置重新放。正在打字的那一格不蓋掉。
const NOW = [["now-front", "front_distance_m", "front"], ["now-spacing", "spacing_m", "spacing"],
  ["now-listen", "listening_distance_m", "listen"]];
let rangesTouched = false;  // 三組距離人手改過（夾角另記：只改夾角不讓距離停止跟著現在位置，Astra 審 #1485 中 9）
let angleTouched = false;
let rangesFrom = null;  // 範圍格子是照哪個模式放的（null＝照現在位置或那一場；"custom"＝01 自訂模式那一組）
// 01 自訂模式（老闆 12-05：「02 也用同一組」）：01 開了自訂模式，02 的距離與夾角範圍照那一組（custom_mode.js 記在這台瀏覽器、
// 以方案名分開），模式鈕亮「自訂模式」；02 只讀不寫回，按工作／聆聽就關掉它（跟 01 按工作／聆聽一樣）。
const CUSTOM_KEYS = ["front_distance_m", "spacing_m", "listening_distance_m", "base_angle_deg"];
function customState() {
  if (!schemeId) return null;
  try { return JSON.parse(localStorage.getItem(`custom-mode:${schemeId}`) || "null"); } catch { return null; }
}
// 開著、四組都是「0 < 最少 < 最多」的數字才算；缺一組就不照它（01 那邊會擋著叫人補）。
function customTable() {
  const state = customState();
  if (!state?.on || !state.ranges) return null;
  const good = CUSTOM_KEYS.every((key) => {
    const span = state.ranges[key];
    return span && Number.isFinite(span.low) && Number.isFinite(span.high) && span.low > 0 && span.high > span.low
      && (key !== "base_angle_deg" || span.high < 180);  // 同 01 custom_mode.js 的 problem()
  });
  return good ? state.ranges : null;
}
const modeTable = () => customTable() ?? facts.mode_ranges;
const modeName = () => (customTable() ? "custom" : facts.posture ?? null);
function drawPosture() {
  const name = pickedRear ? "custom" : facts ? modeName() : null;
  byId("seat-rear-02").hidden = name !== "custom";
  for (const button of document.querySelectorAll("#posture button")) button.setAttribute("aria-pressed", String(name === button.dataset.posture));
}
window.searchCustomOff = () => {
  const state = customState();
  if (!state?.on) return;
  try { localStorage.setItem(`custom-mode:${schemeId}`, JSON.stringify({...state, on: false})); } catch { /* 存不了就算了 */ }
};
// 按自訂模式：01 還沒設過就從現在這個模式的表抄起，範圍整組換成這一組，不動方案。認不出模式又沒設過（沒有表可抄）、
// 或 01 那一組還沒填好，就講要回 01，不開（不替 01 打開一組半套的，Fable 審 #1683 第 4 條）。
function pickCustom() {
  if (!facts || window.searchStarting?.()) return;
  const state = customState();
  const table = facts.mode_ranges;
  const ranges = state?.ranges ?? (table ? Object.fromEntries(CUSTOM_KEYS.map((key) => [key, {...table[key]}])) : null);
  if (!ranges) { say("range-message", "這間認不出模式：回 01 用途那一格按自訂模式、填範圍"); return; }
  const before = localStorage.getItem(`custom-mode:${schemeId}`);
  try { localStorage.setItem(`custom-mode:${schemeId}`, JSON.stringify({ranges, on: true})); } catch { return; }
  if (!customTable()) {
    if (before === null) localStorage.removeItem(`custom-mode:${schemeId}`); else localStorage.setItem(`custom-mode:${schemeId}`, before);
    say("range-message", "01 自訂模式那一組還沒填好：回 01 用途那一格補齊");
    return;
  }
  followMode(true);
  changed();
}
// 按了模式鈕、存成了（search_cloud.js 只在存成、這一頁還是那一份時叫）：等最新那一次讀檔落定，方案還是這一份、認得出是這個模式，
// 範圍整組換成這個模式的（手改過的也換：按模式就是用那一組）。沒存成、換了方案就不叫，不留任何記號（五審高 3、4）。
window.searchModeSaved = async (scheme, name) => {
  await settledRead();
  if (schemeId !== scheme || facts?.posture !== name) return;
  window.searchCustomOff();  // 存成了才關自訂：存不成什麼都不換（Fable 審 #1683 第 2 條）
  followMode(true);
  changed();
};
window.searchChanged = () => changed();
// 量法照伺服器 search_jobs.current_layout（layout.py 的 place 倒推）：離前牆取兩支的平均、間距是兩支沿前牆的距離、
// 離喇叭是主位到兩支連線。讀（這幾格）跟寫（search_cloud.js 搬喇叭）用同一條式子、同一面前牆（Astra 審包三第 3 條：
// 讀照猜的前牆、寫照表單選的前牆，只改耳高就把整組搬到對面）。left、right、primary 是 [x, y, z]。
function measureLayout(room, left, right, primary, wall) {
  const axis = wall[0] === "x" ? 0 : 1, inward = wall[1] === "0" ? 1 : -1;
  const plane = inward > 0 ? 0 : (axis === 0 ? room.Lx : room.Ly);
  const along = ((left[axis] - plane) * inward + (right[axis] - plane) * inward) / 2;
  return {front_distance_m: along, spacing_m: Math.abs(left[1 - axis] - right[1 - axis]),
          listening_distance_m: (primary[axis] - plane) * inward - along};
}
window.measureLayout = measureLayout;
const frontWall = () => byId("front-wall").value || facts.front_wall_guess;
window.searchFrontWall = frontWall;
// 兩支喇叭照選的前牆量，各比平均淺多少、深多少（同 search_plan.js 拖「現在的喇叭」用的 view.now.spread）；不是兩支就當一樣深。
function nowSpread() {
  if (facts?.speakers_m?.length !== 2) return [0, 0];
  const wall = frontWall(), axis = wall[0] === "x" ? 0 : 1, inward = wall[1] === "0" ? 1 : -1;
  const plane = inward > 0 ? 0 : (axis === 0 ? facts.room_m.Lx : facts.room_m.Ly);
  const own = facts.speakers_m.map((speaker) => (speaker[axis] - plane) * inward), mean = (own[0] + own[1]) / 2;
  return [Math.min(...own) - mean, Math.max(...own) - mean];
}
function nowFor() {
  if (!facts) return null;
  if (facts.speakers_m?.length !== 2) return facts.now ?? null;
  return measureLayout(facts.room_m, facts.speakers_m[0], facts.speakers_m[1], facts.primary_m, frontWall());
}
// 每一格上一次照方案填的值（公分）：「改過」是跟這個比，不是跟剛讀回的那份比——01 或別的分頁剛存的值，
// 這一頁沒動的格子不准拿舊的蓋回去（Astra 審包三第 4 條）。正在打字的那一格不蓋字，基準照樣更新。
let nowShown = {};
function fillNow(force = false) {
  const now = nowFor();
  const show = (id, value) => {
    const shown = value === null || value === undefined ? null : cm(value);
    nowShown[id] = shown;
    if (force || document.activeElement !== byId(id)) put(id, shown);
  };
  for (const [id, key] of NOW) show(id, now?.[key]);
  show("ear-height", facts.primary_m[2]);
  drawPosture();
  // 周圍點離主位：每一點一樣遠才寫數字，不一樣就空著（改了全部照同一個距離放）。
  const lengths = (facts.surrounding_m ?? []).map((item) => Math.hypot(...item.offset_m));
  const same = lengths.length > 0 && lengths.every((length) => Math.abs(length - lengths[0]) < 0.005);
  show("around-distance", same ? lengths[0] : null);
  byId("around-distance").placeholder = lengths.length && !same ? "各點不同" : "";
  // 周圍點整組不在主位旁邊（12-01 以前改主位時周圍點不跟著走留下的，老闆 12-04「中間哪五顆球」）：講出來、給一顆鈕搬回去。
  const shift = aroundShift((facts.surrounding_m ?? []).map((item) => item.offset_m));
  byId("around-away").hidden = !shift;
  byId("around-away-text").textContent = shift ? `周圍點不在主位旁邊：整組離主位 ${Math.hypot(...shift).toFixed(1)} m` : "";
}
// 周圍點（位移＝周圍點減主位）整組有沒有圍著主位：主位離這組的外框（各軸最小～最大圍成的盒子）比這組自己最寬的那一邊還遠，
// 才算整組不在主位旁邊——跟這組自己的大小比，不另訂門檻：只在主位一側的一排（沙發前的弧）離主位不比自己寬，不算（Fable 審第 2 條）。
// 判出來時回「整組要平移多少」：主位落在外面的那幾軸，把那一軸的最小～最大正中對到主位（彼此間距不變）；沒判出來回 null。
// 邊上 1 微米內算在裡面（方案存到微米）。
const AROUND_TIDY = 1e-6;
function aroundShift(offsets) {
  if (offsets.length < 2) return null;
  const spans = [0, 1, 2].map((axis) => {
    const values = offsets.map((offset) => offset[axis]);
    return [Math.min(...values), Math.max(...values)];
  });
  const outside = spans.map(([low, high]) => (low > AROUND_TIDY ? low : high < -AROUND_TIDY ? -high : 0));
  const widest = Math.max(...spans.map(([low, high]) => high - low));
  if (!(Math.hypot(...outside) > widest)) return null;
  return spans.map(([low, high], axis) => (outside[axis] ? -(low + high) / 2 : 0));
}
window.searchAroundShift = aroundShift;
function moveAround() {
  const distance = Number(byId("around-distance").value);
  if (byId("around-distance").value.trim() === "" || !(distance > 0)) { say("now-message", "周圍點離主位要大於 0", true); return; }
  const room = [facts.room_m.Lx, facts.room_m.Ly, facts.room_m.Lz];
  const outside = (facts.surrounding_m ?? []).some((item) => {
    const length = Math.hypot(...item.offset_m);
    return length > 0 && item.offset_m.some((value, axis) => {
      const at = facts.primary_m[axis] + value * distance / length;
      return at < 0 || at > room[axis];
    });
  });
  if (outside) { say("now-message", "這麼遠周圍點會超出房間", true); return; }
  window.moveSearchAround?.(distance);
}
// 存不成：四格照存著的填回去（連正在打字的那格），畫面不留沒存進去的位置（Astra 審包三第 2 條）。
// 「現在」那幾格有沒存進方案的數字（紅框擋下、或還沒存完）：檢查與開跑都不送，不拿方案裡沒有的耳高去搜（五審高 2）。
const NOW_FIELDS = ["now-front", "now-spacing", "now-listen", "ear-height"];
// 周圍點離主位、天雲固定角度也一樣：右欄報錯、沒存的那一格還留著，開跑就照方案裡舊的值搜（主線審查第一步第 36 條）。
// 天雲角照右欄的顯示比（search_cloud.js 的 drawAngle：伺服器換算好的 cloud_tilt_deg、沒有就當 0、取到千分位）；清空會照方案填回，不算改了。
const tiltShown = (value) => Number(Number(value).toFixed(3));
function unsavedNow() {
  const typed = [...NOW_FIELDS, "around-distance"].filter((id) => !byId(id).disabled).some((id) => {
    const text = byId(id).value.trim();
    return (text === "" ? null : Number(text)) !== (nowShown[id] ?? null);
  });
  const angle = byId("cloud-angle").value.trim();
  return typed || (Boolean(facts?.has_cloud) && !byId("cloud-angle-fields").hidden && angle !== ""
    && tiltShown(angle) !== tiltShown(facts.cloud_tilt_deg ?? 0));
}
const UNSAVED_NOW = "喇叭與座位「現在」那幾格、周圍點或天雲角度改了還沒存（紅框或右欄講的那一格先改好），先不檢查";
window.searchRefillNow = () => { if (facts) { fillNow(true); checkRanges(); window.drawSearchPlan?.(); } };
// 照選的前牆量出來的「現在」用不了（間距或離喇叭照顯示取到公分不大於 0：選了垂直的牆、或座位在喇叭跟這面牆之間）：
// 那三格改不好也不必改——停用、不擋存也不送，耳高照存（主線審查第一步包二審查 M2：修前那幾格紅框擋住 moveNow，
// 耳高默默沒存，開跑又被「先改好」擋下）。看的是方案現在的位置（不是格子裡打的字），也不看前牆是不是離喇叭最近的那面：
// 喇叭搬過半寬、最近的牆換了，或上一場選的前牆本來就不是最近那面，量得出來就照樣可改（包二複查 M-A）。
// 判準只有這一份：search_cloud.js 只改耳高的存檔也用它決定要不要照這面牆對齊左右（#2001）。
const layoutAway = (now) => cm(now.spacing_m) <= 0 || cm(now.listening_distance_m) <= 0;
window.searchLayoutAway = layoutAway;
const nowAway = () => {
  const now = facts ? nowFor() : null;
  return Boolean(now) && layoutAway(now);
};
const NOW_AWAY = "現在位置是照另一面牆量的，不影響開跑";
function moveNow() {
  checkRanges();
  const fields = nowAway() ? ["ear-height"] : NOW_FIELDS;
  if (!nowFor() || fields.some((id) => byId(id).getAttribute("aria-invalid") === "true")) return;
  const value = (id) => Number(byId(id).value);
  if (fields.some((id) => byId(id).value.trim() === "" || !Number.isFinite(value(id)))) return;
  // 只送人改過的那幾格：沒動的不重算、不取位（不對稱的兩支喇叭只改耳高不會被拉成對稱）。
  const changes = {};
  for (const [id, , key] of [...NOW, ["ear-height", null, "ear"]]) if (fields.includes(id) && value(id) !== nowShown[id]) changes[key] = value(id);
  if (Object.keys(changes).length) window.moveSearchLayout?.({wall: frontWall(), changes});
}

// 沒搜過的方案：認得出工作／聆聽模式就照那個模式的範圍（老闆 12-01：工作近、聆聽遠；伺服器 input_setup.SHORTCUTS 給，
// 這裡不另寫數字），連主位看兩支的夾角一起填；認不出模式才從喇叭與主位現在的位置往前後各放 SPREAD 公尺（老闆 12-01 稍早定的 ±0.5 m）。
// 兩種都是最近不小於清單的最近距離，最遠不超出房間（間距再扣一個箱寬，兩支箱體都在牆內）；方案沒有兩支喇叭與主位就照整間房。
const SPREAD = 0.5;
const STEP = 0.1;  // 公尺格一格（同平面圖拖曳）
const cm = (value) => Math.round(value * 100) / 100;
const cmUp = (value) => Math.ceil(value * 100 - 1e-9) / 100;     // 最近往裡收到公分，不越過下限
const cmDown = (value) => Math.floor(value * 100 + 1e-9) / 100;  // 最遠往裡收到公分，不推回牆外（Astra 審 #1485 中 12）
function around(now, low, high) {
  return {low: cm(Math.max(low, now - SPREAD)), high: cm(Math.min(high, now + SPREAD))};
}
// 箱寬：方案的喇叭設定，沒有就是搜尋會用的代表箱體（進階那一格）；兩樣都還沒有才當 0（Astra 審 #1485 中 13）。
function cabinetWidth() {
  const typed = Number(byId("cabinet-width").value);
  return facts.cabinet_m?.width_m ?? (byId("cabinet-width").value.trim() !== "" && typed > 0 ? typed : 0);
}
// 模式的範圍裁進房間。房間淺時先讓座位放得下最近的聆聽距離：離前牆最遠往前收（Astra 審 #1485 中 10、11）；
// 座位不能搬時，離前牆最遠停在主位前一格（中 14）。還是放不下就照實填，checkRanges 當場紅框，不偷偷換成別的數字。
function modeRanges(mode, low) {
  const {deep, wide} = roomSides(), now = nowFor(), locked = byId("seat-locked").checked;
  const listen = mode.listening_distance_m;
  let frontTop = Math.min(mode.front_distance_m.high, deep);
  if (locked && now) frontTop = Math.min(frontTop, now.front_distance_m + now.listening_distance_m - STEP);
  else {  // 座位留一格的範圍；房間連一格都留不下，就把剩下的對半分給喇叭與座位（複審第 10 條：淺房不准裁成倒過來）
    const room = deep - Math.max(low, listen.low) - Math.max(low, mode.front_distance_m.low);
    frontTop = Math.min(frontTop, deep - Math.max(low, listen.low) - Math.min(STEP, Math.max(room, 0) / 2));
  }
  const front = {low: cmUp(Math.max(low, mode.front_distance_m.low)), high: cmDown(frontTop)};
  return {front,
    spacing: {low: cmUp(Math.max(low, mode.spacing_m.low)), high: cmDown(Math.min(mode.spacing_m.high, wide - cabinetWidth()))},
    listen: {low: cmUp(Math.max(low, listen.low)), high: cmDown(Math.min(listen.high, deep - front.high))}};
}
// 重讀回來：模式換了（耳高或家具改過）——沒手改的夾角跟著模式（進模式帶入、離開清掉，中 8），沒手改的距離照新的模式或現在位置放；
// 手改過的留著（只改耳高剛好變成某個模式不算按鈕，複審新中 2）。模式沒換：沒手改過就照現在重放。
// force＝按了模式鈕（存成之後，或按亮著的那一顆）：不管手改過沒有，整組照現在的模式重放（存檔途中手填的也換，Astra 審 #1485 高 4）。
function followMode(force = false) {
  if (!facts) return;
  const mode = modeName();
  if (force) { rangesTouched = false; angleTouched = false; fillRear(); }
  else if (mode !== rangesFrom && !angleTouched) {
    // 只改耳高進出模式：手改的距離留著；夾角沒手改過就跟著模式（進模式帶入、離開清掉）。
    putSpan("angle-low", "angle-high", mode ? modeTable().base_angle_deg : null);
  }
  if (!rangesTouched) defaultRanges(advancedDefaults);
  rangesFrom = mode;
  drawPosture();  // 自訂模式剛開或剛關：亮著的那一顆跟著範圍
  checkRanges();
}
// 按已亮的那一顆模式鈕：範圍放回模式預設（手改過的也換掉），不動方案。
window.searchRangesFollowMode = () => { followMode(true); changed(); };
function defaultRanges(defaults) {
  const floor = defaults?.["room_search.min_distance_m"];
  const mode = modeTable();
  rangesFrom = modeName();
  if (mode) {  // 模式範圍不靠進階參數清單：清單讀不到照樣換（Astra 審 #1485 中 15）
    const ranges = modeRanges(mode, Number.isFinite(floor) ? floor : 0);
    putSpan("front-low", "front-high", ranges.front);
    putSpan("spacing-low", "spacing-high", ranges.spacing);
    putSpan("listen-low", "listen-high", ranges.listen);
    if (!angleTouched) putSpan("angle-low", "angle-high", mode.base_angle_deg);
    return;
  }
  const low = floor;
  if (!Number.isFinite(low)) {  // 清單讀不到又沒有模式：留白、擋下，不拿上一個模式的數字當這一次的（複審新中 6）
    for (const [a, b] of [["front-low", "front-high"], ["spacing-low", "spacing-high"], ["listen-low", "listen-high"]]) putSpan(a, b, null);
    return;
  }
  const {deep, wide} = roomSides();
  const now = nowFor();
  if (!now) {
    putSpan("front-low", "front-high", {low, high: deep});
    putSpan("spacing-low", "spacing-high", {low, high: wide});
    putSpan("listen-low", "listen-high", {low, high: deep});
    return;
  }
  const front = around(now.front_distance_m, low, deep);
  putSpan("front-low", "front-high", front);
  putSpan("spacing-low", "spacing-high", around(now.spacing_m, low, wide - cabinetWidth()));
  // 離喇叭最遠扣的是剛放的離前牆最遠，跟 checkRanges 同一條式子（主線審查第一步第 47 條：扣現在的離前牆，同一頁自己判越界）。
  putSpan("listen-low", "listen-high", around(now.listening_distance_m, low, deep - front.high));
}

// 前牆那一軸多深、沿前牆多寬（照表單選的前牆）。
function roomSides() {
  const room = facts.room_m, wall = frontWall();
  return wall[0] === "x" ? {deep: room.Lx, wide: room.Ly} : {deep: room.Ly, wide: room.Lx};
}

// 範圍超出房間：那一格當場紅框、右欄一句、橘鈕不能按（灰稿 02；搜到一半才被伺服器退回太晚）。搜房型時房間會變，不在這裡判。
let rangeProblem = "";
function checkRanges() {
  const marks = ["front-low", "front-high", "spacing-low", "spacing-high", "listen-low", "listen-high", "ear-height", "seat-rear",
    "now-front", "now-spacing", "now-listen"];
  const bad = new Set(), words = [];
  if (facts && !stageOne()) {
    const {deep, wide} = roomSides(), cabinet = cabinetWidth();
    const value = (id) => { const text = byId(id).value.trim(); return text === "" ? null : Number(text); };
    const flag = (ids, word) => { ids.forEach((id) => bad.add(id)); if (!words.includes(word)) words.push(word); };
    const pair = (lowId, highId, top, word) => {
      const lo = value(lowId), hi = value(highId);
      if (lo !== null && lo < 0) flag([lowId], word);
      if (hi !== null && hi > top + 1e-9) flag([highId], word);
      if (lo !== null && hi !== null && lo > hi) flag([lowId, highId], "最近比最遠大");
      else if (lo !== null && hi !== null && lo === hi) flag([lowId, highId], "最近和最遠一樣");  // 搜尋要一段，不收一個點
    };
    // 「現在」那幾格是取到公分顯示的：比的時候讓半公分（複審新中 5：真的間距沒出界，顯示的 3.80 比 3.796 大就擋）。
    // 只放過沒動過的那一格（照方案填的）；人手打的照實比（三審：手填 3.80 越過 3.796 不准放行）。
    // 照選的前牆量不出能用的「現在」（nowAway）：那幾格出界照樣紅框，但不算進開跑的判準——開跑看候選範圍，伺服器也只核範圍
    // （主線審查第一步第 33 條：選垂直的那面牆，現況量出間距 0，合法的範圍被擋）。量得出來就跟喇叭靠的那面牆一樣判（包二複查 M-A）。
    const nowWall = !nowAway();
    const one = (id, top, word) => {
      const v = value(id), slack = v === nowShown[id] ? 0.005 : 1e-9;
      if (v !== null && (v <= 0 || v > top + slack)) { if (nowWall) flag([id], word); else bad.add(id); }
    };
    one("now-front", deep, "喇叭超出房間");
    // 打的離前牆只核平均時，兩支不一樣深的較淺那支會被搬到前牆外、較深那支會被搬到後牆外，存檔才被伺服器拒收：
    // 每一支自己的離前牆（取到公分）都要大於 0、不超過後牆，同平面圖拖曳每一支各自夾的上下界（主線審查第一步包二複查 L2 補）。
    // 只核人打的值；照方案填的那一格是方案現在的位置。
    const typedFront = value("now-front"), spread = nowSpread();
    const typed = !bad.has("now-front") && typedFront !== null && typedFront !== nowShown["now-front"];
    const ownWord = !typed ? "" : cm(typedFront + spread[0]) <= 0 ? "有一支喇叭會超出前牆"
      : cm(typedFront + spread[1]) > deep ? "有一支喇叭會超出後牆" : "";
    if (ownWord) { if (nowWall) flag(["now-front"], ownWord); else bad.add("now-front"); }
    one("now-spacing", wide - cabinet, "兩支喇叭超出側牆");
    // 離前牆那一格沒動過就拿存著的原值算後牆（四審高 2：顯示取到公分的 1.01 比原值 1.006 大，合法的座位被擋）。
    const front = value("now-front") === nowShown["now-front"] ? nowFor()?.front_distance_m ?? 0 : value("now-front") ?? 0;
    if (!bad.has("now-front")) one("now-listen", deep - front, "座位超出後牆");
    pair("front-low", "front-high", deep, "喇叭超出房間");
    pair("spacing-low", "spacing-high", wide - cabinet, "兩支喇叭超出側牆");
    if (!byId("seat-locked").checked && !bad.has("front-high")) {  // 喇叭已經出界就先講喇叭，不連座位一起紅
      const front = value("front-high") ?? 0;
      pair("listen-low", "listen-high", deep - front, "座位超出後牆");
      const ear = value("ear-height");
      if (ear !== null && (ear <= 0 || ear >= facts.room_m.Lz)) flag(["ear-height"], "耳高不在房間裡");
    }
    const rear = searchSeatRear();
    if (rear.problem) flag(["seat-rear"], `座位離後牆至少：${rear.problem}`);
    else if (rear.value !== null && !words.length) {  // 別的格先改好再核這一條：它要用離前牆、離喇叭最近那一端
      const word = rearProblem(rear, value("front-low"), value("listen-low"));
      if (word) flag(["seat-rear"], word);
    }
  }
  for (const id of marks) {
    if (bad.has(id)) byId(id).setAttribute("aria-invalid", "true");
    else byId(id).removeAttribute("aria-invalid");
  }
  drawNowAway();
  rangeProblem = words.join("、");
  byId("range-message").textContent = rangeProblem;
  drawBusy();
}

// 座位離後牆至少（#1414）放不放得下：座位不能搬就量它現在離正後方那面牆多遠、只講差多少（不搬）；
// 不然看範圍最近那一端。最遠那一端超過界線不擋，搜尋自己跳過那幾題。伺服器開跑前核同一件事（seat_lock.py :: check_seat_rear）。
function rearProblem({value: rear, custom}, front, listen) {
  const {wallBehind, centre, depthOf, tooShort, exact, apart} = window.seatRear;
  const room = facts.room_m, wall = frontWall(), outline = facts.plan_m;
  if (byId("seat-locked").checked) {
    const now = wallBehind(room, wall, outline, facts.primary_m[wall[0] === "x" ? 1 : 0]) - depthOf(room, wall, facts.primary_m);
    if (rear - now <= 1e-9) return "";
    const metres = apart(rear, now);
    return custom
      ? `座位鎖定，現在離後牆 ${metres(now)} 公尺，少於要求的 ${metres(rear)} 公尺（差 ${metres(rear - now)} 公尺）；座位不會自動搬`
      : `座位已鎖定，離後牆只有 ${metres(now)} m，至少要留 ${metres(rear)} m。`;
  }
  if (front === null || listen === null) return "";
  const words = tooShort(front, listen, rear, wallBehind(room, wall, outline, centre(room, wall, outline) + (Number(byId("axis-offset").value) || 0)), custom);
  // 02 改不了房長：工作、聆聽模式請人改範圍，不叫人加長房間。
  return words && !custom ? `座位離後牆要留 ${exact(rear)} m，現在放不下；請把離前牆或離喇叭的範圍改小。` : words;
}

// 「現在」那三格停用時，喇叭那兩格底下一句白話（M2）；節點第一次要講時才建，換回量得出來的前牆就清空（空的不佔位）。
function drawNowAway() {
  const away = nowAway();
  for (const [id] of NOW) byId(id).disabled = away;
  let note = byId("now-away");
  if (!note && away) {
    note = document.createElement("p");
    note.id = "now-away";
    note.className = "ss-small";
    byId("now-front").closest(".ss-now").after(note);
  }
  if (note) note.textContent = away ? NOW_AWAY : "";
}

function defaultAdvanced(defaults) {
  const today = new Date();
  put("seed", today.getFullYear() * 10000 + (today.getMonth() + 1) * 100 + today.getDate());
  if (!defaults) {
    for (const id of ["startup", "batch", "workers", "budget", "convergence", "refine-budget", "refine-convergence"]) put(id, null);
    byId("liar").checked = false;
    say("advanced-message", "進階參數清單讀不到，題數、停止、取樣與工作行程那幾格要自己填", true);
    if (facts) defaultRanges(null);  // 模式的範圍不靠清單（Astra 審 #1485 中 15）
    return;
  }
  say("advanced-message", "");
  put("startup", defaults["search.n_startup_trials"]);
  put("batch", defaults["search.batch_size"]);
  put("workers", defaults["search.max_workers"]);
  byId("liar").checked = defaults["search.constant_liar"] !== false;
  put("budget", defaults["placement_search.budget"]);
  put("convergence", defaults["placement_search.convergence_run"]);
  put("refine-budget", defaults["placement_search.refine_budget"]);
  put("refine-convergence", defaults["placement_search.refine_convergence"]);
  if (facts) defaultRanges(defaults);
}

function loadPreviousChoice() {
  const item = previous.find((entry) => entry.search_id === byId("previous-pick").value);
  if (!item) { say("previous-message", "沒有選到一場", true); return; }
  const dropped = fillForm(item.settings, {picked: true});
  say("previous-message", `已帶入 ${when(item.created_at)} 那一場（方案「${item.scheme_id}」）的設定，可以再改${dropped}`);
}

// ---- 預覽與開始 ----

function spanText(value, unit) {
  return value ? `${value.low}～${value.high} ${unit}` : "不限";
}

function previewLines(scheme, settings) {
  const layout = settings.layout;
  const lines = [`方案：「${scheme}」`, settings.stage ? "第一階段：只看低頻" : "第二階段：擺位（低頻、反射、殘響）",
    `前牆：${WALLS[layout.front_wall]}，中軸偏移 ${layout.axis_offset_m} 公尺`,
    `離前牆 ${spanText(layout.front_distance_m, "公尺")}；間距 ${spanText(layout.spacing_m, "公尺")}`,
    layout.seat_locked ? facts.seat_locked_note : `聆聽距離 ${spanText(layout.listening_distance_m, "公尺")}；耳高 ${layout.ear_height_m} 公尺`,
    `喇叭聲學中心高 ${layout.speaker_height_m} 公尺；箱體 寬 ${layout.cabinet.width_m} × 深 ${layout.cabinet.depth_m} × 高 ${layout.cabinet.height_m} 公尺`,
    ...(searchSeatRear().custom ? [`座位離後牆${layout.seat_rear_wall_min_m ? `至少 ${layout.seat_rear_wall_min_m} 公尺` : "不限"}`] : []),
    `離牆至少 ${layout.wall_gap_m} 公尺；禁區 ${layout.keep_out.length} 塊；喇叭可用區 ${layout.speaker_areas ? `${layout.speaker_areas.length} 塊` : "不限"}`,
    `型號適用聆聽距離 ${spanText(layout.listening_range_m, "公尺")}；水平夾角 ${spanText(layout.base_angle_deg, "度")}`,
    ...(layout.cloud_tilt_deg ? [`天雲前後傾角 ${spanText(layout.cloud_tilt_deg, "度")}（靠喇叭那端往下為正）`] : []),
    `搜尋 ${settings.budget} 題為上限、連續 ${settings.convergence_run} 個沒改善就停` +
      (settings.search_time_budget_s ? `、搜尋最多 ${settings.search_time_budget_s / 3600} 小時` : "")];
  if (layout.room_range) {
    const room = layout.room_range;
    lines.push(`房間尺寸：x ${spanText(room.Lx, "公尺")}、y ${spanText(room.Ly, "公尺")}、高 ${spanText(room.Lz, "公尺")}` +
      (room.min_floor_area_m2 ? `、地板至少 ${room.min_floor_area_m2} 平方公尺` : ""));
  }
  if (settings.refine) lines.push(`細算最多 ${settings.refine.budget} 個、第一名連續 ${settings.refine.convergence_run} 個沒換就停`);
  else if (!settings.stage) lines.push("不細算");
  if (settings.stage) {
    lines.push(`每個候選最多算 ${settings.stage_one_candidate_cap_s ?? 600} 秒`);
    const refined = settings.stage_one_refine;
    if (!refined) lines.push("不細算");
    else {
      lines.push(`細算保留前 ${refined.top_n} 名，加較遠對照（離前牆至少 ${refined.far_control_min_front_distance_m} 公尺）` +
        (refined.area_control_max_spread !== null && refined.area_control_max_spread !== undefined
          ? `、面積對照（前幾名跨度不超過 ${refined.area_control_max_spread}、明顯不同至少差 ${refined.area_control_min_difference}）` : ""));
    }
  }
  if (settings.feedback) lines.push(`回饋偏移 ${settings.feedback.offset}`);
  lines.push(`同時算 ${settings.max_workers} 個、每批 ${settings.batch_size} 題、起點隨機 ${settings.n_startup_trials} 題、種子 ${settings.seed}`);
  return lines;
}

function withoutNulls(key, value) {
  return value === null ? undefined : value;
}

async function preview() {
  // 右欄剛改的（例如換了模式）還在存：等存好、重讀完再檢查，不先給一份舊模式的預覽（Astra 審 #1485 中 7）。
  // 等的時候換讀了別份方案：這一下作廢，不拿別份的表單在別份上報成功（複審新中 4）。
  const saving = window.pendingSaves?.(), asked = schemeId;
  if (saving) {
    say("form-message", "等右欄改的存好…");
    const stored = await saving;
    if (asked !== schemeId) { say("form-message", "等的時候換了方案，要再按一次", true); return; }
    if (!stored) { say("form-message", "右欄改的沒存成；格子已照存著的填回", true); return; }
    say("form-message", "");
  }
  if (unsavedNow()) { say("form-message", UNSAVED_NOW, true); return; }
  let body;
  try {
    body = readForm();
    // 右欄「用途與門窗」選的門窗處置（search_openings.js）：一起送，伺服器套在交給搜尋的方案快照上（#2009）。
    // 讀不回或存著的構造用不了：不檢查、不開跑，照講去哪裡重設（PR #2011 F4，不准默默當成全部原樣）。
    const blocked = window.searchOpeningProblem?.();
    if (blocked) { say("form-message", blocked, true); window.showSearchTab?.("room"); return; }
    const openings = window.searchOpeningChoices?.();
    if (openings) body.openings = openings;
  } catch (error) {
    if (!(error instanceof FormProblem)) throw error;
    say("form-message", error.message, true);
    // 說的那一格住在右欄哪一格分頁就換過去（收在「進階」裡的就打開它），讓人看得到（Fable 審 #1683 第 3 條）。
    const name = error.message.match(/「(.+?)」/)?.[1];
    const holder = error.field ? byId(error.field)
      : name ? [...document.querySelectorAll(".ss-panel [data-ss-panel] label")].find((label) => label.textContent.includes(name)) : null;
    const panel = holder?.closest("[data-ss-panel]");
    if (panel) window.showSearchTab?.(panel.dataset.ssPanel);
    return;
  }
  say("form-message", "檢查中…");
  const text = JSON.stringify(body);
  const scheme = schemeId;
  const version = formVersion;
  const reply = await api(`/api/search-jobs/schemes/${encodeURIComponent(scheme)}/preview`, text);
  if (version !== formVersion || scheme !== schemeId) { say("form-message", "檢查期間表單或方案改過了，要再按一次", true); return; }
  if (!reply.ok) { say("form-message", reply.status === 400 ? `設定過不了：${reply.body.error}` : reply.body.error, true); return; }
  // 檢查讀到的方案不是頁面讀進來的那一版（還沒檢查過，別的分頁就改存了）：不拿畫面上沒出現過的那一份檢查、開跑，
  // 照現在的內容重讀給人看過再按（逐塊審主線第一步 #4：修前橘鈕直接用新的那一份開跑）。
  if (loadedVersion && reply.body.scheme_version !== loadedVersion) {
    await loadScheme();
    say("form-message", "方案在讀進來之後改存過（可能是別的分頁存的），這次沒有檢查、也沒有開跑；已照現在的內容重讀，看過再按一次", true);
    return;
  }
  say("form-message", "");
  say("start-message", "");
  previewedBody = text;
  previewedScheme = scheme;
  previewedVersion = reply.body.scheme_version;
  byId("preview-list").replaceChildren(...previewLines(scheme, reply.body.settings).map((line) => el("li", {text: line})));
  byId("preview-json").textContent = JSON.stringify(reply.body.settings, withoutNulls, 1);
  byId("preview-block").hidden = false;
  machineBusy = reply.body.busy;
  drawBusy();
}

// 頁底橘鈕：還沒檢查過（或改過）就先檢查，過了直接開跑；檢查沒過照講哪一格。
// 開跑從按下到伺服器收下這一段，模式鈕不收（search_cloud.js 的 pickPosture 問這個）：開跑複製的方案跟送出去的設定要是同一個模式
// （Astra 審 #1485 高 2）。
let starting = false;
window.searchStarting = () => starting;
function holdModes(on) {  // 開跑那一段模式鈕灰掉（複審新低 7：看起來能按、按了卻沒反應）
  starting = on;
  window.drawSearchModes?.();
}
async function start() {
  if (starting) return;
  holdModes(true);
  try { await startNow(); } finally { holdModes(false); }
}
async function startNow() {
  // 按下去那一刻是哪一份方案：等存檔、等檢查的時候換讀了別份，就不拿那一份開跑（Astra 補審 #1130 r2-B）。
  // 右欄剛存好、正在重讀同一份的那一小段 schemeId 暫時是 null：照表單現在裝的那一份記，下面等它存好讀完再開跑；
  // 當成沒選方案的話，那一句又被讀完清掉，這一按就無聲不見（#1993 雲端紅）。
  // 人按了「讀這份」（或採用之後重讀）、方案還在讀：等它讀完照讀到的那一份開跑；不等的話這一句會被讀完時清掉，
  // 這一按就無聲不見（#1994）。等的那一段橘鈕停用，讀不到照講。
  // 等的時候換讀了別份方案：當下取消、請人再按一次，不准照別份開跑（PR #2011 F2）；同一份讀完照舊接著開跑。
  if (!schemeId && !window.pendingSaves?.() && readDone !== readSeq) {
    const target = readingName;
    byId("start").disabled = true;
    say("start-message", "等方案讀完…");
    const read = await settledReadOf(target);
    drawBusy();
    if (read === "switched") {
      // 當下就講；別份讀完時 readScheme 會清掉這一行（changed），讀完再講一次，不讓這一按無聲不見（#1994 原本的毛病）。
      const words = `等的時候換讀了別份方案，「${target}」這次沒有開跑；要跑現在這一份就再按一次`;
      say("start-message", words, true);
      await settledRead();
      drawBusy();
      say("start-message", words, true);
      return;
    }
    if (read !== "read") { say("start-message", "方案沒讀到，沒有開跑；請在頂列再按「讀這份」", true); return; }
    say("start-message", "");
  }
  const wanted = schemeId ?? (window.pendingSaves?.() ? loadedScheme : null);
  if (!wanted) { say("start-message", "先在頂列選一份方案", true); return; }
  const switched = () => {
    if (schemeId === wanted) return false;
    say("start-message", `等的時候換讀了別份方案，「${wanted}」這次沒有開跑；要跑現在這一份就再按一次`, true);
    drawBusy();
    return true;
  };
  // 右欄剛改的位置、喇叭類型、天雲還在存：等存好（存好會重讀方案、作廢舊預覽）再開跑，存不成就不跑
  // （Astra 審包三第 2 條：開跑複製的是當下的方案，先跑後存，這一跑就永遠是舊位置）。等的時候又排進來的也等完。
  for (let saving = window.pendingSaves?.(); saving; saving = window.pendingSaves?.()) {
    byId("start").disabled = true;
    say("start-message", "等右欄改的存好…");
    const stored = await saving;
    say("start-message", "");
    drawBusy();
    if (!stored) { say("start-message", "右欄改的沒存成，沒有開跑；格子已照存著的填回", true); return; }
    if (!schemeId) {
      // 存好之後正在重讀：等重讀完再往下（#1994）；讀不到照講，不默默收掉這一按。
      await settledRead();
      drawBusy();
      if (!schemeId) { say("start-message", "方案沒讀到，沒有開跑；請在頂列再按「讀這份」", true); return; }
    }
    if (switched()) return;
  }
  if (unsavedNow()) { say("start-message", UNSAVED_NOW, true); return; }
  if (rangeProblem) return;
  if (previewedBody === null || previewedScheme === null || previewedScheme !== schemeId) {
    byId("start").disabled = true;
    await preview();
    drawBusy();
    if (switched()) return;
    if (previewedBody === null || previewedScheme !== schemeId || machineBusy || busyProblem) return;
  }
  byId("start").disabled = true;
  say("start-message", "開跑中…");
  const checked = previewedVersion ? `?checked=${encodeURIComponent(previewedVersion)}` : "";
  const previewedSchemeAtStart = previewedScheme;
  const reply = await api(`/api/search-jobs/schemes/${encodeURIComponent(previewedSchemeAtStart)}/start${checked}`, previewedBody);
  if (!reply.ok) {
    // 方案在檢查之後被改存（409）：舊的檢查作廢，再按一次就照現在的方案重新檢查。
    if (reply.status === 409 && !reply.body.busy) {
      // 方案在檢查之後被改存：舊的檢查先作廢（下面重讀不成也不准再拿它送）；開跑的那一份還是畫面上、下拉選的那一份才重讀
      // （同名重讀表單照你填的留著，房間事實與「現在」那幾格換成新的），人看過再按一次。下拉換過別份就不替人讀那一份。
      // 預覽已經換成別份方案的（人在等的時候讀了別份、按了檢查）就不作廢那一份，訊息寫明是哪一份被拒。
      if (previewedScheme === previewedSchemeAtStart) changed();
      if (schemeId !== previewedSchemeAtStart) {
        say("start-message", `方案「${previewedSchemeAtStart}」沒有開跑：${reply.body.error}`, true);
        drawBusy();
        return;
      }
      if (byId("scheme-pick").value === previewedSchemeAtStart) await loadScheme();
      say("start-message", reply.body.error, true);
      drawBusy();
      return;
    }
    say("start-message", reply.body.error, true);
    drawBusy();
    return;
  }
  selectedJob = reply.body.job_id;
  changed();
  say("form-message", "");
  await refresh();
  window.followPlacementSearch?.();
}

function busyWho(busy) {
  const job = knownJobs.find((item) => item.job_id === busy);
  if (job) return `方案「${job.scheme_id}」的擺位搜尋（${job.state_text}）`;
  if (busy.startsWith("aosr-gradient-")) return `第三階段搜尋或建替身（服務 ${busy}）`;
  if (busy.startsWith("aosr-search-")) return `別的網頁開的擺位搜尋（服務 ${busy}）`;
  if (busy.startsWith("搜尋 ")) return `命令列開的${busy}（資料夾正被計算行程拿著）`;
  return busy;
}

function drawBusy() {
  const line = byId("busy-line");
  // 忙的就是這一頁這一份正在搜擺位那一場：不寫紅字，頁底進度條已經講了（#1735 第 3 條）。
  const own = knownJobs.find((item) => item.job_id === machineBusy);
  if (own && own.scheme_id === schemeId && !own.stage_one && RUNNING.has(own.state)) {
    line.textContent = "";
    line.hidden = true;
    byId("start").disabled = true;  // 機器正被這一跑佔著：照舊不准再開一跑，只是不重複寫紅字
    return;
  }
  const problem = busyProblem || (machineBusy ? `整台機器正在算：${busyWho(machineBusy)}；等它做完或先停掉才能開新的一跑` : "");
  line.textContent = problem;
  line.hidden = !problem;
  byId("start").disabled = Boolean(problem) || Boolean(rangeProblem) || !schemeId;
}

// ---- 清單與這一跑 ----

function drawList() {
  const box = byId("job-list");
  if (!knownJobs.length) { box.replaceChildren(el("p", {text: "還沒有從網頁開的擺位搜尋。"})); return; }
  const table = el("table", {}, el("tr", {}, el("th", {text: "開始"}), el("th", {text: "方案"}), el("th", {text: "階段"}),
    el("th", {text: "狀態"}), el("th", {text: ""})));
  for (const job of knownJobs) {
    const row = el("tr", {class: job.job_id === selectedJob ? "selected" : null}, el("td", {text: when(job.created_at)}),
      el("td", {text: job.scheme_id}), el("td", {text: job.stage_one ? "第一階段" : "第二階段"}), el("td", {text: job.state_text}),
      el("td", {}, el("button", {type: "button", class: "quiet", text: "到這一跑 ▸", on: {click: async () => {
        // 換頁過去（#1735 第 6 條）：第一階段回 01，第二階段到 02 這一跑（網址的 job 會打開執行紀錄那一段）。
        // 右欄排隊的存檔先等它做完，存不成就留在這一頁（審查 #1735 第 3 條）。
        const name = encodeURIComponent(job.scheme_id);
        const went = await window.aosrGo(job.stage_one ? `/?scheme=${name}`
          : `/search-start?scheme=${name}&job=${encodeURIComponent(job.job_id)}`);
        if (went === false) say("go-message", "右欄有改動沒存成，先處理再換頁", true);  // 寫在清單底下：#job-block 可能藏著（審查 #1736 第 8 條）
      }}})));
    table.append(row);
  }
  box.replaceChildren(table);
}

function drawJob() {
  const job = knownJobs.find((item) => item.job_id === selectedJob);
  byId("job-block").hidden = !job;
  if (!job) return;
  if (drawnJob !== job.job_id) {
    drawnJob = job.job_id;
    byId("job-result").replaceChildren();
    byId("job-result").hidden = true;
    say("job-message", "");
  }
  byId("job-title").textContent = `這一跑：方案「${job.scheme_id}」（${when(job.created_at)} 開始）`;
  byId("job-state").textContent = `狀態：${job.state_text}`;
  byId("job-state").className = ["failed", "interrupted", "paused_time_limit"].includes(job.state) ? "notice" : "";
  byId("job-summary").textContent = job.summary ? `進度：${job.summary}` : "進度：搜尋資料夾還沒建好";
  byId("job-summary").hidden = Boolean(job.resume_refusal);
  byId("job-outer").textContent = job.outer ? `外圈結論：${job.outer}` : "";
  byId("job-resume-refusal").textContent = job.resume_refusal || "";
  byId("job-resume-refusal").hidden = !job.resume_refusal;
  byId("job-progress-link").hidden = !job.search_url;
  if (job.search_url) byId("job-progress").href = job.search_url;
  byId("job-stop").hidden = !job.actions.stop;
  byId("job-resume").hidden = !(job.stage_one ? job.actions.resume : window.placementProgress.canResume(job));
  byId("job-select").hidden = !job.actions.select;
  // 沒完成的那幾種結論（細算用完上限、使用者停止…）細算第一名照樣拿得出來，但要講清楚是未完成的結果。
  byId("job-select").textContent = job.state === "done" ? "把細算第一名放進結果清單、打開結果頁"
    : "把細算第一名放進結果清單（這場沒有完成，是未完成的結果）、打開結果頁";
  const steps = byId("job-steps");
  steps.replaceChildren(...job.steps.map((step, index) => el("div", {},
    el("p", {text: `第 ${index + 1} 步（${step.kind === "start" ? "開跑：搜尋再細算與收尾" : "接續：細算與收尾"}）` +
      `${step.exit_code === null ? "" : `，離開碼 ${step.exit_code}`}${step.error ? `：${step.error}` : ""}`}),
    // 搜尋命令列平常不印東西（進度寫在搜尋資料夾的狀態檔），空的不代表卡住（#700 示範時看到）。
    el("pre", {text: step.log_tail.join("\n") || "（沒有輸出：搜尋命令列平常不印東西，進度看上面幾行與進度頁；出錯時這裡會有原文）"}))));
}

// 按鈕打到畫面上那一跑（drawnJob），不是 selectedJob：開跑之後 selectedJob 先換成新的那一跑，清單回來重畫之前畫面還是上一跑
// 的按鈕，按下去不准打到剛開的那一跑（Astra 補審 #1130 r1-2）。
async function act(action) {
  const job = drawnJob;
  if (!job) return;
  say("job-message", "送出中…");
  const reply = await api(`/api/search-jobs/${job}/${action}`, {});
  if (job !== drawnJob) return;  // 回覆到之前換看了另一跑：不把這一跑的結果寫到那一跑底下
  if (!reply.ok) { say("job-message", reply.body.error, true); return; }
  if (action === "select") {
    const result = byId("job-result");
    result.replaceChildren(`${reply.body.is_new ? "已放進" : "早就在"}結果清單（細算第一名：${reply.body.candidate}）：`,
      el("a", {href: reply.body.url, text: "打開結果頁"}));
    result.hidden = false;
    say("job-message", "");
    return;
  }
  say("job-message", action === "stop" ? "已送出停止" : "已接續");
  await refresh();
}

async function refresh() {
  if (polling) return;
  polling = true;
  try {
    const reply = await api("/api/search-jobs");
    if (!reply.ok) { say("connection", reply.body.error, true); return; }
    knownJobs = reply.body.jobs;
    machineBusy = reply.body.busy;
    busyProblem = reply.body.busy_problem;
    if (!selectedJob && knownJobs.length && RUNNING.has(knownJobs[0].state)) selectedJob = knownJobs[0].job_id;
    // 頁底那一場做完就不再自己輪詢；別的分頁對同一份方案開了新的一場，整頁輪詢看得到，要叫頁底換過去，
    // 不然「用第 N 組」還是舊場的座標（逐塊審主線第一步 #8）。
    const newest = window.placementNewest(knownJobs, schemeId);
    // 頁底那一場不在清單上了（方案封存後建了同名的新方案）也要換：不然頁底還能把封存前那一場寫進新方案。
    // 同一場被「接續」又算起來（job id 沒變）也要叫頁底重追：不然頁底停在中斷、右欄也不鎖（審查 #1735 第 4 條）。
    const resumed = Boolean(newest && RUNNING.has(newest.state) && !window.placementRunning?.());
    if (!params.has("run") && !params.has("saved") && facts && ((newest?.job_id ?? null) !== (window.placementJobId?.() ?? null) || resumed)) window.followPlacementSearch?.();
    drawList();
    drawJob();
    drawBusy();
    say("connection", `資料讀取於 ${new Date().toLocaleTimeString("zh-TW", {hour12: false})}；每 5 秒更新`);
  } finally {
    polling = false;
  }
}

// 頂列右端照「開新房間、目前方案、材料庫」排（#2009 全站一致）：共用頂列先把頁面的方案那一塊放在開新房間前面，這一頁換過來。
function orderTopBar() {
  const top = document.querySelector(".app-top"), tools = top?.querySelector("[data-top-tools]"), fresh = top?.querySelector(".top-new");
  if (!tools || !fresh || fresh.compareDocumentPosition(tools) & Node.DOCUMENT_POSITION_FOLLOWING) return;
  const why = fresh.nextElementSibling?.matches(".notice") ? fresh.nextElementSibling : null;
  top.insertBefore(fresh, tools);
  if (why) top.insertBefore(why, tools);
}

window.addEventListener("DOMContentLoaded", () => {
  orderTopBar();
  byId("placement-history-link").addEventListener("click", async (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const query = schemeId ? `?scheme=${encodeURIComponent(schemeId)}` : "";
    if (await window.aosrGo(`/search-start/runs${query}`) === false) {
      say("start-message", "右欄有改動沒存成，先處理再換頁", true);
    }
  });
  byId("load-scheme").addEventListener("click", loadScheme);
  byId("load-previous").addEventListener("click", loadPreviousChoice);
  // ＋ 禁區：先放一塊 1 × 1 m、整個高度的在房間一角（畫得出來、拖得動），人再拖到門口、拉大小。
  byId("add-keep-out").addEventListener("click", () => {
    if (window.placementRunning?.()) return;  // 這一頁這一份正在搜擺位：先鎖住（#1735 第 4 條）
    const room = facts?.room_m;
    boxRow("keep-out", room ? {x: {low: Math.max(0, room.Lx - 1), high: room.Lx}, y: {low: 0, high: Math.min(1, room.Ly)},
      z: {low: 0, high: room.Lz}} : null);
    changed();
  });
  byId("add-speaker-area").addEventListener("click", () => { boxRow("speaker-areas"); changed(); });
  for (const id of ["front-low", "front-high", "spacing-low", "spacing-high", "listen-low", "listen-high"])
    byId(id).addEventListener("input", () => { rangesTouched = true; });
  byId("seat-rear").addEventListener("input", () => {  // 改了就記住：重新整理、回 01 都是這個數字
    const rear = window.seatRear.typed(byId("seat-rear"));
    if (schemeId && !rear.problem) window.seatRear.write(schemeId, rear.value);
  });
  for (const id of ["angle-low", "angle-high"]) byId(id).addEventListener("input", () => { angleTouched = true; });
  // 勾「座位不能搬」：模式的離前牆最遠要停在主位前面，沒手改過就重放（複審第 14 條）。
  byId("seat-locked").addEventListener("change", () => { if (facts && !rangesTouched) defaultRanges(advancedDefaults); });
  for (const id of ["now-front", "now-spacing", "now-listen", "ear-height"]) byId(id).addEventListener("change", moveNow);
  byId("around-distance").addEventListener("change", moveAround);
  byId("around-back").addEventListener("click", () => window.moveSearchAroundBack?.());
  // 換前牆：「現在」那幾格改從新的前牆量；範圍沒手改過就跟著重放。
  byId("front-wall").addEventListener("change", () => {
    if (!facts) return;
    fillNow(true);
    if (!rangesTouched) { defaultRanges(advancedDefaults); checkRanges(); }
  });
  document.querySelector("#posture [data-posture=custom]")?.addEventListener("click", pickCustom);
  byId("form-block").addEventListener("input", changed);
  byId("form-block").addEventListener("change", changed);
  // 天雲傾角那兩格住在右欄天雲那一塊（不在表單裡）：改了一樣算表單改過，要重新檢查才開跑。
  for (const id of ["cloud-tilt-low", "cloud-tilt-high"]) for (const type of ["input", "change"]) byId(id).addEventListener(type, changed);
  byId("budget").addEventListener("input", changed);
  byId("preview").addEventListener("click", preview);
  byId("start").addEventListener("click", start);
  byId("job-stop").addEventListener("click", () => act("stop"));
  byId("job-resume").addEventListener("click", () => act("resume"));
  byId("job-select").addEventListener("click", () => act("select"));
  if (params.has("job")) byId("run-log").open = true;  // 從別頁點「這一跑」進來：執行紀錄打開
  // 鎖著的時候右欄重畫（例：喇叭類型按鈕晚一點回來又被放開）也要再鎖回去：盯著三塊裡的節點與停用狀態（審查 #1735 第 2 條）。
  const lockWatch = new MutationObserver(applyLock);
  lockWatch.observe(document.body, {attributes: true, attributeFilter: ["data-ss-running"]});
  for (const id of [...LOCK_BLOCKS, "add-keep-out"]) {
    lockWatch.observe(byId(id), {subtree: true, childList: true, attributes: true, attributeFilter: ["disabled"]});
  }
  applyLock();
  loadSchemes();
  refresh();
  setInterval(refresh, POLL_MS);
});
