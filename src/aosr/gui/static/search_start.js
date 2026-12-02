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
let selectedJob = params.get("job");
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
  if (input.validity.badInput) throw new FormProblem(`「${label(id)}」要是${integer ? "整數" : "數字"}`);
  const raw = input.value.trim();
  if (raw === "") {
    if (required) throw new FormProblem(`「${label(id)}」要填`);
    return null;
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || (integer && !Number.isInteger(value))) {
    throw new FormProblem(`「${label(id)}」要是${integer ? "整數" : "數字"}`);
  }
  return value;
}

function span(lowId, highId, {required = false} = {}) {
  const low = num(lowId);
  const high = num(highId);
  if (low === null && high === null) {
    if (required) throw new FormProblem(`「${label(lowId)}」兩格都要填`);
    return null;
  }
  if (low === null || high === null) throw new FormProblem(`「${label(lowId)}」要兩格都填，或兩格都空白`);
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
    layout.ear_height_m = num("ear-height", {required: true});
  }
  if (facts && !facts.has_speaker_setup) {
    layout.speaker_height_m = num("speaker-height", {required: true});
    layout.cabinet = {width_m: num("cabinet-width", {required: true}), depth_m: num("cabinet-depth", {required: true}),
      height_m: num("cabinet-height", {required: true}), acoustic_center_behind_front_m: num("cabinet-behind") ?? 0,
      acoustic_center_above_bottom_m: num("cabinet-above")};
  }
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
  delete byId("form-block").dataset.previous;
  byId("front-wall").value = facts.front_wall_guess;
  rangesTouched = false;
  fillNow();
  if (!facts.has_speaker_setup) put("speaker-height", facts.speaker_height_m);
  if (facts.has_cloud) putSpan("cloud-tilt-low", "cloud-tilt-high", facts.cloud_tilt_default);
}

// 之前一場的設定填回表單；表單沒有的格不偷偷帶，回傳帶不進來的那幾樣（照講給人看）。
function fillForm(settings) {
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
  if (facts && !facts.has_speaker_setup) {
    put("speaker-height", layout.speaker_height_m);
    put("cabinet-width", layout.cabinet.width_m);
    put("cabinet-depth", layout.cabinet.depth_m);
    put("cabinet-height", layout.cabinet.height_m);
    put("cabinet-behind", layout.cabinet.acoustic_center_behind_front_m);
    put("cabinet-above", layout.cabinet.acoustic_center_above_bottom_m);
  }
  put("wall-gap", layout.wall_gap_m);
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
  byId("seat-range-title").hidden = byId("seat-locked").checked;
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
  if (!reply.body.schemes.length) say("scheme-message", "還沒有存過的方案：先到方案輸入頁存一份");
  if (schemeId && reply.body.schemes.includes(schemeId)) { pick.value = schemeId; await loadScheme(); }
  else window.openSearchSource?.();  // 網址沒帶方案或那一份不在：頂列的框先開著，讓人選一份按「讀這份」
}

// 方案事實只給人看：公尺取到公釐（表單與送出的設定照原值，不經過這裡）。
const mm = (value) => String(Number(value.toFixed(3)));

function factLines(data) {
  const room = data.room_m;
  const [x, y, z] = data.primary_m.map(mm);
  return [`房間：x ${mm(room.Lx)} × y ${mm(room.Ly)} × 高 ${mm(room.Lz)} 公尺`, `主位（耳朵）：x ${x}、y ${y}、高 ${z} 公尺`,
    data.speaker_setup || "喇叭：這份方案沒有設喇叭類型與擺法",
    data.furniture ? `家具：${data.furniture} 件（跟著主位一起移動${data.has_cloud ? "；天雲角度可搜" : "，不是搜尋變數"}）` : "家具：沒有",
    `前牆預設：${WALLS[data.front_wall_guess]}（兩支喇叭離這面牆最近；可以改）`];
}

async function loadScheme() {
  const wanted = byId("scheme-pick").value;
  if (!wanted) return;
  const switching = wanted !== loadedScheme;  // 換讀別份（不是存好之後重讀同一份）
  // 一換方案先作廢預覽、收起表單：讀失敗或還在讀時，不准拿上一份方案預覽過的設定開在這一份上。
  changed();
  schemeId = null;
  facts = null;
  showForm(false);
  byId("scheme-facts").hidden = true;
  say("scheme-message", `正在讀方案「${wanted}」…`);
  const read = ++schemeRead;
  const reply = await api(`/api/search-jobs/schemes/${encodeURIComponent(wanted)}`);
  // 等的時候又按了一次「讀這份方案」（同名也算：別的分頁可能剛改存過）：這一次的回覆是舊的，整個不用（#1130 r1-4）。
  if (read !== schemeRead) return;
  // 換讀別份讀不成：天雲那一塊也收起來（留著上一份的格子給人改，會默默存回上一份）。存好之後重讀同一份失敗不收：
  // 排在後面的改動照樣要存回這一份，收起來會把它們丟掉（12-02 Fable 審查第 1 條）。
  if (byId("scheme-pick").value !== wanted) {
    say("scheme-message", "讀的時候下拉換過了，請再按「讀這份方案」", true);
    if (switching) window.loadSearchCloud?.();
    return;
  }
  // 讀失敗：表單收起來，但裡面打的字還是這一份的（loadedScheme 不動）；再讀成功就照你填的留著，不換回上一場設定（#1130 r1-3）。
  if (!reply.ok) {
    say("scheme-message", reply.body.error, true);
    if (switching) window.loadSearchCloud?.();
    return;
  }
  facts = reply.body;
  schemeId = wanted;
  say("scheme-message", `已讀方案「${schemeId}」`);
  byId("facts-list").replaceChildren(...factLines(facts).map((line) => el("li", {text: line})));
  if (facts.zoned) byId("facts-list").append(el("li", {class: "notice", text: facts.zoned}));
  byId("scheme-facts").hidden = false;
  byId("speaker-fields").hidden = facts.has_speaker_setup;
  if (loadedScheme === schemeId) {
    fillNow();
    if (!rangesTouched && advancedDefaults) defaultRanges(advancedDefaults);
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
    if (facts !== reply.body) return;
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
}
window.reloadSearchScheme = () => loadScheme();

// 表單亮不亮：「＋ 禁區」在平面圖上（不在表單裡），表單收著（還在等上一場設定）時一起停用——那時加的那一塊，
// 上一場設定回來就會被整排換掉（Astra 補審 #1130 r2-C）。
function showForm(on) {
  byId("form-block").hidden = !on;
  byId("add-keep-out").disabled = !on;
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
  const same = previous.find((item) => item.scheme_id === read.scheme_id && !item.stage_one);
  if (same) {
    pick.value = same.search_id;
    const dropped = fillForm(same.settings);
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
let rangesTouched = false;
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
  for (const button of document.querySelectorAll("#posture button")) button.setAttribute("aria-pressed", String(facts.posture === button.dataset.posture));
  // 周圍點離主位：每一點一樣遠才寫數字，不一樣就空著（改了全部照同一個距離放）。
  const lengths = (facts.surrounding_m ?? []).map((item) => Math.hypot(...item.offset_m));
  const same = lengths.length > 0 && lengths.every((length) => Math.abs(length - lengths[0]) < 0.005);
  show("around-distance", same ? lengths[0] : null);
  byId("around-distance").placeholder = lengths.length && !same ? "各點不同" : "";
}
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
window.searchRefillNow = () => { if (facts) { fillNow(true); checkRanges(); window.drawSearchPlan?.(); } };
function moveNow() {
  checkRanges();
  if (!nowFor() || ["now-front", "now-spacing", "now-listen", "ear-height"].some((id) => byId(id).getAttribute("aria-invalid") === "true")) return;
  const value = (id) => Number(byId(id).value);
  if (["now-front", "now-spacing", "now-listen", "ear-height"].some((id) => byId(id).value.trim() === "" || !Number.isFinite(value(id)))) return;
  // 只送人改過的那幾格：沒動的不重算、不取位（不對稱的兩支喇叭只改耳高不會被拉成對稱）。
  const changes = {};
  for (const [id, , key] of [...NOW, ["ear-height", null, "ear"]]) if (value(id) !== nowShown[id]) changes[key] = value(id);
  if (Object.keys(changes).length) window.moveSearchLayout?.({wall: frontWall(), changes});
}

// 沒搜過的方案：範圍從喇叭與主位現在的位置往前後各放 SPREAD 公尺（老闆 12-01：喇叭和座位整組搬到 02，從現在位置 ±0.5 m 起算），
// 最近不小於清單的最近距離，最遠不超出房間（間距再扣一個箱寬，兩支箱體都在牆內）；方案沒有兩支喇叭與主位就照整間房。
const SPREAD = 0.5;
const cm = (value) => Math.round(value * 100) / 100;
function around(now, low, high) {
  return {low: cm(Math.max(low, now - SPREAD)), high: cm(Math.min(high, now + SPREAD))};
}
function defaultRanges(defaults) {
  const low = defaults["room_search.min_distance_m"];
  if (!Number.isFinite(low)) return;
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
  putSpan("spacing-low", "spacing-high", around(now.spacing_m, low, wide - (facts.cabinet_m?.width_m ?? 0)));
  putSpan("listen-low", "listen-high", around(now.listening_distance_m, low, deep - now.front_distance_m));
}

// 前牆那一軸多深、沿前牆多寬（照表單選的前牆）。
function roomSides() {
  const room = facts.room_m, wall = frontWall();
  return wall[0] === "x" ? {deep: room.Lx, wide: room.Ly} : {deep: room.Ly, wide: room.Lx};
}

// 範圍超出房間：那一格當場紅框、右欄一句、橘鈕不能按（灰稿 02；搜到一半才被伺服器退回太晚）。搜房型時房間會變，不在這裡判。
let rangeProblem = "";
function checkRanges() {
  const marks = ["front-low", "front-high", "spacing-low", "spacing-high", "listen-low", "listen-high", "ear-height",
    "now-front", "now-spacing", "now-listen"];
  const bad = new Set(), words = [];
  if (facts && !stageOne()) {
    const {deep, wide} = roomSides(), cabinet = facts.cabinet_m?.width_m ?? 0;
    const value = (id) => { const text = byId(id).value.trim(); return text === "" ? null : Number(text); };
    const flag = (ids, word) => { ids.forEach((id) => bad.add(id)); if (!words.includes(word)) words.push(word); };
    const pair = (lowId, highId, top, word) => {
      const lo = value(lowId), hi = value(highId);
      if (lo !== null && lo < 0) flag([lowId], word);
      if (hi !== null && hi > top + 1e-9) flag([highId], word);
      if (lo !== null && hi !== null && lo > hi) flag([lowId, highId], "最近比最遠大");
    };
    const one = (id, top, word) => { const v = value(id); if (v !== null && (v <= 0 || v > top + 1e-9)) flag([id], word); };
    one("now-front", deep, "喇叭超出房間");
    one("now-spacing", wide - cabinet, "兩支喇叭超出側牆");
    if (!bad.has("now-front")) one("now-listen", deep - (value("now-front") ?? 0), "座位超出後牆");
    pair("front-low", "front-high", deep, "喇叭超出房間");
    pair("spacing-low", "spacing-high", wide - cabinet, "兩支喇叭超出側牆");
    if (!byId("seat-locked").checked && !bad.has("front-high")) {  // 喇叭已經出界就先講喇叭，不連座位一起紅
      const front = value("front-high") ?? 0;
      pair("listen-low", "listen-high", deep - front, "座位超出後牆");
      const ear = value("ear-height");
      if (ear !== null && (ear <= 0 || ear >= facts.room_m.Lz)) flag(["ear-height"], "耳高不在房間裡");
    }
  }
  for (const id of marks) {
    if (bad.has(id)) byId(id).setAttribute("aria-invalid", "true");
    else byId(id).removeAttribute("aria-invalid");
  }
  rangeProblem = words.join("、");
  byId("range-message").textContent = rangeProblem;
  drawBusy();
}

function defaultAdvanced(defaults) {
  const today = new Date();
  put("seed", today.getFullYear() * 10000 + (today.getMonth() + 1) * 100 + today.getDate());
  if (!defaults) {
    for (const id of ["startup", "batch", "workers", "budget", "convergence", "refine-budget", "refine-convergence"]) put(id, null);
    byId("liar").checked = false;
    say("advanced-message", "進階參數清單讀不到，題數、停止、取樣與工作行程那幾格要自己填", true);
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
  const dropped = fillForm(item.settings);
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
  let body;
  try { body = readForm(); } catch (error) {
    if (!(error instanceof FormProblem)) throw error;
    say("form-message", error.message, true);
    // 說的那一格收在「更多設定」裡：打開讓人看得到。
    const name = error.message.match(/「(.+?)」/)?.[1];
    const inMore = error.field ? byId("more").contains(byId(error.field))
      : Boolean(name) && [...byId("more").querySelectorAll("label")].some((label) => label.textContent.includes(name));
    if (inMore) byId("more").open = true;
    return;
  }
  say("form-message", "檢查中…");
  const text = JSON.stringify(body);
  const scheme = schemeId;
  const version = formVersion;
  const reply = await api(`/api/search-jobs/schemes/${encodeURIComponent(scheme)}/preview`, text);
  if (version !== formVersion || scheme !== schemeId) { say("form-message", "檢查期間表單或方案改過了，要再按一次", true); return; }
  if (!reply.ok) { say("form-message", reply.status === 400 ? `設定過不了：${reply.body.error}` : reply.body.error, true); return; }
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
async function start() {
  if (!schemeId) { say("start-message", "先在頂列選一份方案", true); return; }
  // 按下去那一刻是哪一份方案：等存檔、等檢查的時候換讀了別份，就不拿那一份開跑（Astra 補審 #1130 r2-B）。
  const wanted = schemeId;
  const switched = () => {
    if (schemeId === wanted) return false;
    say("start-message", `等的時候換讀了別份方案，「${wanted}」這次沒有開跑；要跑現在這一份就再按一次`, true);
    drawBusy();
    return true;
  };
  // 右欄剛改的位置、喇叭類型、天雲還在存：等存好（存好會重讀方案、作廢舊預覽）再開跑，存不成就不跑
  // （Astra 審包三第 2 條：開跑複製的是當下的方案，先跑後存，這一跑就永遠是舊位置）。
  const saving = window.pendingSaves?.();
  if (saving) {
    byId("start").disabled = true;
    say("start-message", "等右欄改的存好…");
    const stored = await saving;
    say("start-message", "");
    drawBusy();
    if (!stored) { say("start-message", "右欄改的沒存成，沒有開跑；格子已照存著的填回", true); return; }
    if (!schemeId) return;
    if (switched()) return;
  }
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
      el("td", {}, el("button", {type: "button", class: "quiet", text: "看這一跑", on: {click: () => { selectedJob = job.job_id; drawJob(); drawList(); }}})));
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
  byId("job-outer").textContent = job.outer ? `外圈結論：${job.outer}` : "";
  byId("job-progress-link").hidden = !job.search_url;
  if (job.search_url) byId("job-progress").href = job.search_url;
  byId("job-stop").hidden = !job.actions.stop;
  byId("job-resume").hidden = !job.actions.resume;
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
    drawList();
    drawJob();
    drawBusy();
    say("connection", `資料讀取於 ${new Date().toLocaleTimeString("zh-TW", {hour12: false})}；每 5 秒更新`);
  } finally {
    polling = false;
  }
}

window.addEventListener("DOMContentLoaded", () => {
  byId("load-scheme").addEventListener("click", loadScheme);
  byId("load-previous").addEventListener("click", loadPreviousChoice);
  // ＋ 禁區：先放一塊 1 × 1 m、整個高度的在房間一角（畫得出來、拖得動），人再拖到門口、拉大小。
  byId("add-keep-out").addEventListener("click", () => {
    const room = facts?.room_m;
    boxRow("keep-out", room ? {x: {low: Math.max(0, room.Lx - 1), high: room.Lx}, y: {low: 0, high: Math.min(1, room.Ly)},
      z: {low: 0, high: room.Lz}} : null);
    changed();
  });
  byId("add-speaker-area").addEventListener("click", () => { boxRow("speaker-areas"); changed(); });
  for (const id of ["front-low", "front-high", "spacing-low", "spacing-high", "listen-low", "listen-high"])
    byId(id).addEventListener("input", () => { rangesTouched = true; });
  for (const id of ["now-front", "now-spacing", "now-listen", "ear-height"]) byId(id).addEventListener("change", moveNow);
  byId("around-distance").addEventListener("change", moveAround);
  // 換前牆：「現在」那幾格改從新的前牆量；範圍沒手改過就跟著重放。
  byId("front-wall").addEventListener("change", () => {
    if (!facts) return;
    fillNow(true);
    if (!rangesTouched && advancedDefaults) defaultRanges(advancedDefaults);
  });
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
  if (selectedJob) byId("run-log").open = true;  // 從別頁點「這一跑」進來：執行紀錄打開
  loadSchemes();
  refresh();
  setInterval(refresh, POLL_MS);
});
