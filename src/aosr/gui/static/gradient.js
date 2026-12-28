"use strict";
// 最佳化材料頁（#1082 段 1-6b；#2110 起跟 03 同一個固定骨架）：先核對這一間要最佳化哪一區、從哪裡開始 → 開始 → 完整重算 → 放進 04 結果。
// 右下角永遠只有一顆，照 finish_steps.js 那張表；進度、停止、紀錄都在同一頁。舊流程留下的工作只能看，能另算一份 04（#2208）。
// 判斷全交給伺服器（gradient_jobs、gradient_direct、gradient_follow）；這裡只把選項排成請求、照實顯示。
// 所有 POST 都帶 content-type: application/json，沒有內容就送 {}（網頁中介層不收別的）。

const POLL_MS = 5000;
const SLOW_MS = 15000;
// 牆名先用座標名，讀到方案後換成伺服器依喇叭與主位排的前後左右（#1134，預覽回話的 wall_names）。
const WALLS = {floor: "地板", ceiling: "天花", x0: "x 起點牆", xL: "x 終點牆", y0: "y 起點牆", yL: "y 終點牆"};
const WHOLE_WALL = "whole_wall";
const PAGE_VIEW = {"X-AOSR-View": "1"};  // 這一頁專用的格式：開跑選項、開跑、舊紀錄
const PLAN_BLOCKS = ["form-block", "plan-block", "start-block"];
const RUN_WORDS = {running: "正在整理結果", done: "結果整理好了", failed: "整理結果沒做完", stopped: "整理結果停了",
  interrupted: "整理結果中斷了", unknown: "整理到哪讀不到"};

document.body.classList.add("zone-page-open");  // 跟 03 同一份樣式：整頁一欄、不捲
const byId = (id) => document.getElementById(id);
const params = new URLSearchParams(window.location.search);
let schemeId = params.get("scheme");
let selectedJob = params.get("job");
// 按「看這一跑」時記下工作所屬的方案，重整後不用等工作詳情回來就能點返回。
const restoredJobScheme = selectedJob && params.get("jobScheme");
// 04 頁底按了「另開一次」過來：清單讀到之後直接回到開始前（只做一次）。
let openAnew = Boolean(schemeId) && params.get("again") === "1";
// 舊書籤只記開跑方案與工作。除非使用者明確讀了開跑方案，返回就跟工作。
let returnToJob = Boolean(selectedJob && !(schemeId && params.get("returnTo") === "scheme"));
// 每次明確選擇開跑方案或工作都加一，還在等回覆的開跑用它辨認後來的選擇。
let selectionSeq = 0;
let defaults = null;
let lastPreview = null;
// 最後一次預覽送出的選項（JSON 字串）：開跑只送這一份；表單改過就要先重新預覽，畫面上的預覽才是真的會跑的。
let previewedRequest = null;
// 每按一次「讀這份方案的開跑選項」加一：換方案那一刻起，之前的預覽與還在路上的回覆都不算數（#1188 第 1 條）。
let planSeq = 0;
let previewSeq = 0;
let previewedFor = null;
// 伺服器最後一次說的整機忙碌（一跑代號或服務名）。
let machineBusy = null;
let busyProblem = null;
let jobsReqSeq = 0;
let stateEpoch = 0;
let busyEpoch = 0;
let knownJobs = [];
let oldJobs = [];  // 舊流程留下的：只能看，能另算一份 04
const pageJobs = new Map();  // 這一頁專用格式的每一筆：檢到第幾項、哪裡沒算成、兩份的 04 比到哪
let polling = false;
let pollAgain = false;

// 骨架（#2110）：view 怎麼看、wall 單面看哪一面、only 圖例只看哪一類、runs 看紀錄、all 全部房間、by 右欄清單怎麼排；
// mapJob：進紀錄之前圖這邊看著的那一次，離開紀錄時放回去。
const look = {view: "flat", wall: null, lastWall: null, only: null, runs: false, all: false, by: "how", mapJob: null};
let listingState = "wait", listingMisses = 0;
// 現在選著的那一次讀到的樣子（{view} 或讀不到的 {failed}）；每一次另外要知道的：細節（放進 04 了沒）、03 之後改過沒有。
let shownJob = null;
// 每一次各自最近那一趟單筆查詢讀到沒有（{at: 第幾趟, lost}）：沒讀到就擋住它的鈕，切去看別份、重讀途中都算，它自己讀到了才放開。
const lastReads = new Map();
let readSeq = 0;
const jobFacts = new Map();
const skipped = new Map();  // 按過「另開一次」：這一間這個時間以前開始的都留在紀錄裡，頁底從頭開始
// 按過「回去核對分區」的那一次：記在這個分頁，從 03 回來就是新的一次（舊的留在紀錄），不會一直被叫回去核對。
const reviewed = {
  has(id) { try { return sessionStorage.getItem(`aosr-gradient-reviewed:${id}`) !== null; } catch { return false; } },
  add(id) { try { sessionStorage.setItem(`aosr-gradient-reviewed:${id}`, "1"); } catch { /* 記不住還有「另開一次」 */ } },
};
const startFoot = {off: true, busy: false, sending: null, problem: ""};
let sendingJob = null;  // 頁底那一顆正在送的那一次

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

// 方案裡有「鋼板直接貼在棉上」的構造（#1208 第 3 支）：伺服器給的那一格（reference_only）有才畫——一句＋點開才有的原因。
function referenceNote(tag, id, reference) {
  return el(tag, {class: "ref-note", id}, el("span", {class: "ref-say", text: reference.sentence}),
    el("details", {}, el("summary", {text: reference.why_label}), el("p", {text: reference.why})));
}

// 伺服器與命令列的用詞換成畫面上的用詞；「每一步的紀錄」裡的原文不經過這一支。
const WORDS_OF_PAGE = [["開跑前核對中（切網格、試解）", "檢查中"], ["開跑前核對中", "檢查中"], ["第三階段搜尋", "最佳化材料"], ["梯度搜尋", "最佳化材料"], ["開始挑材料", "開始最佳化材料"], ["挑材料", "最佳化材料"], ["程式挑", "最佳化材料"],
  ["要先建替身", "要先準備資料"], ["替身", "先準備的資料"],
  ["接續", "接著跑"], ["這一跑", "這一次"], ["那一跑", "那一次"], ["開一跑", "開一次"], ["搜尋中", "最佳化中"], ["搜尋做完", "最佳化好"], ["搜尋失敗", "沒算成"],
  ["搜尋本體", "程式"], ["一般計算", "整理結果"]];
function plainWords(text) { return WORDS_OF_PAGE.reduce((said, [inside, shown]) => said.replaceAll(inside, shown), window.finishSteps.stepWords(text)); }

function say(id, text, bad = false) {
  const node = byId(id);
  node.textContent = text || "";
  node.className = bad ? "notice" : "";
}

// 伺服器回的錯誤一律照原文；不是 JSON（例如 500）時說狀態碼。等太久先說在等什麼（開跑鎖沒有逾時）。
async function api(path, body = undefined, messageId = null, wanted = () => true, headers = {}) {
  const options = body === undefined ? {headers} :
    {method: "POST", headers: {"content-type": "application/json", ...headers}, body: JSON.stringify(body)};
  const slow = messageId ? setTimeout(() => {
    if (wanted()) say(messageId, "還在等伺服器回應（可能在等開跑鎖：別的網頁正在開一次）…");
  }, SLOW_MS) : null;
  try {
    const reply = await fetch(path, options);
    let data;
    try { data = await reply.json(); } catch {
      data = {error: `伺服器出錯（狀態 ${reply.status}），回的不是 JSON；可能是開跑鎖或服務那一層出問題，請把這一行交給維護的人`};
    }
    return {ok: reply.ok, status: reply.status, body: data};
  } catch (error) {
    return {ok: false, status: 0, body: {error: `連不到網頁伺服器：${error}`}};
  } finally {
    if (slow) clearTimeout(slow);
  }
}

// 一行裡只留狀態本身，括號裡的細節在那一次的紀錄。
function brief(text) { return String(text).replace(/（[^（）]*）$/, ""); }

// 忙碌時伺服器只給代號（一跑的代號，或別處開的服務名）：照清單翻成白話，不把英文服務代號印上畫面。
function busyWho(busy) {
  const job = knownJobs.find((item) => item.job_id === busy);
  const where = (owner) => owner === schemeId ? "" : `「${owner}」`;
  if (job) return {text: `「${job.scheme_id}」的最佳化材料（${plainWords(job.state_text)}）`, job: job.job_id,
    short: `${where(job.scheme_id)}正在跑・${plainWords(brief(job.state_text))}`};
  if (busy.startsWith("aosr-gradient-")) return {text: "別處的最佳化材料", short: "別處正在最佳化材料"};
  if (busy.startsWith("aosr-search-")) return {text: "網頁開的擺位搜尋", short: "喇叭座位搜尋正在跑"};
  if (busy.startsWith("搜尋 ")) return {text: "命令列開的擺位搜尋（資料夾正被計算行程拿著）", short: "命令列的擺位搜尋正在跑"};
  return {text: "別處的計算", short: "別處的計算正在跑"};
}

function busyText(body) {
  if (!body.busy) return plainWords(body.error);
  if (body.busy_text) return plainWords(body.busy_text);
  // 擋住的那一件在哪張卡由伺服器講：接續用的是原來那張，不是現在下拉選的那張（#2081）。
  const where = Number.isInteger(body.busy_card) ? `卡 ${body.busy_card + 1} 同時只跑一件` : "整台機器同時只跑一件";
  return `${where}：${busyWho(body.busy).text}正在算，等它做完或先停掉`;
}

// 會開哪幾份：哪張卡從哪種材料開始，由伺服器排好；兩張卡只開一份時講原因。用處理器算很久，那一句放在這裡，進階設定折起來也看得到。
function showStarts() {
  const line = byId("one-run-line"), runs = previewHolds() ? lastPreview.runs || [] : [], why = runs.length ? lastPreview.fewer_reason : null;
  line.hidden = !runs.length;
  line.textContent = !runs.length ? "" : runs.length > 1 ? runsLine(runs) : `只開一份：${runsLine(runs)}${why ? `（${why}）` : ""}`;
  byId("slow-hint").textContent = execution()?.warning || "";
  byId("start-notes").replaceChildren(...(previewHolds() ? lastPreview.warnings || [] : []).map((text) => el("p", {class: "hint", text})));
}
function execution() { return defaults?.executions.find((item) => item.id === byId("device").value) || null; }
// 選卡那一格：現在選的那個算法有兩張卡以上才出現；選項與代號都由伺服器給。
function showCards() {
  const cards = execution()?.cards || [], pick = byId("card");
  byId("card-field").hidden = !cards.length;
  pick.replaceChildren(...cards.map(({id, label}) => el("option", {value: id ?? "", text: label})));
}
// 一區在圖上的叫法（A-1）；現在的圖沒有那一區時照牆名。
function zoneName(surface) {
  const {wall, zone} = surfaceParts(surface), item = window.zoneMapItems(mapData() ?? {faces: []}).find((one) => one.wall === wall && one.key === zone);
  return item ? item.label.numberText : WALLS[wall] || wall;
}

// 機器在忙是狀態、不是錯：一般顏色、一小行；忙的正是這份方案在搜尋就收起按鈕。
function showBusy(busy) {
  const line = byId("busy-line");
  line.hidden = !busy && !busyProblem;
  line.className = busy || !busyProblem ? "status-line" : "notice";
  startFoot.busy = Boolean(busy);
  if (!busy) { line.replaceChildren(...(busyProblem ? [busyProblem] : [])); return; }
  const who = busyWho(busy);
  line.replaceChildren(el("span", {class: "dot", "aria-hidden": "true"}), el("span", {class: "grow", text: who.short}));
  if (who.job) line.append(el("button", {type: "button", class: "quiet", id: "busy-open", text: "看那一次",
    on: {click: () => openRecords(who.job)}}));
}

function errorText(reply) {
  const said = reply.body.error;
  if (said && typeof said === "object") {  // 這一頁專用的格式：原因，再加一句下一步
    return [said.message, said.next_step].filter(Boolean).map((text) => plainWords(text).replace(/。$/, "")).join("；") || `失敗（狀態 ${reply.status}）`;
  }
  if (reply.status === 409 && reply.body.busy) return busyText(reply.body);
  return plainWords(said) || `失敗（狀態 ${reply.status}）`;
}

// 整頁的時間都經過這一支、照看網頁那台電腦的時區印。
const ZONED = /(Z|[+-]\d\d:?\d\d)$/;
function when(value) {
  if (value === null || value === undefined || value === "") return "";
  if (typeof value === "string" && !ZONED.test(value)) return `${value}（沒寫時區）`;
  const date = typeof value === "number" ? new Date(value * 1000) : new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString("zh-TW", {hour12: false});
}

function rangeMillimetres(metres) { return shownNumber(Math.round(metres * 1000)); }
function spanWords(pair) { return pair[0] === pair[1] ? rangeMillimetres(pair[0]) : `${rangeMillimetres(pair[0])}～${rangeMillimetres(pair[1])}`; }
function rangeLines(surface) {
  const found = ((lastPreview && lastPreview.ranges) || {})[surface] || {};
  return Object.entries(found).map(([code, used]) => el("span", {class: "range-line block", "data-family": code,
    text: `${materialLabel(code)}：${[`棉 ${spanWords(used.porous_m)} mm`, ...(used.cavity_m ? [`空腔 ${spanWords(used.cavity_m)} mm`] : [])].join("、")}`}));
}

function materialLabel(id) {
  return (lastPreview && lastPreview.labels && lastPreview.labels[id]) || id;
}

function surfaceParts(surface) {
  const [wall, zone] = surface.split("@");
  return {wall, zone: zone === undefined ? WHOLE_WALL : zone};
}

function zoneText(zone) {
  return zone === WHOLE_WALL ? "整面一區" : zone;
}

// ---- 1. 方案 ----
function linkToInput(name) {
  backLink.href = name ? `/?scheme=${encodeURIComponent(name)}&step=03` : "/?step=03";
}

// 換一間在右上角的房間選單；這一頁只讀網址上那一間。
async function loadSchemes() {
  const reply = await api("/api/schemes");
  if (!reply.ok) { say("connection", `讀不到房間清單：${errorText(reply)}`, true); return; }
  say("connection", reply.body.schemes.length ? "" : "還沒有存好的房間；先開一間，到 03 把要最佳化材料的區選好。");
  if (schemeId && reply.body.schemes.includes(schemeId)) { await readPlan(); return; }
  byId("plan-wait").textContent = schemeId ? `找不到「${schemeId}」這一間，在右上角選一間。` : "在右上角選一間。";
}

function request() {
  const value = {family: byId("family").value || null, execution: byId("device").value || defaults.execution};
  for (const [id, name] of [["max-steps", "max_steps"], ["template-hours", "template_hours"]]) {
    const typed = byId(id).value.trim();
    if (typed !== "") value[name] = Number(typed);
  }
  if (byId("card").value !== "") value.card = Number(byId("card").value);
  return value;
}

// 畫面上的預覽還算不算數：是現在這份方案、這一次讀出來的才算。
function previewHolds() {
  return previewedRequest !== null && Boolean(lastPreview) && previewedFor !== null &&
    previewedFor.scheme === schemeId && previewedFor.seq === planSeq;
}

function markDefault(id, value) {
  for (const option of byId(id).options) {
    option.textContent = option.textContent.replace(/（預設）$/, "") + (option.value === value ? "（預設）" : "");
  }
}

let planTrouble = false;
function planPath() { return `/api/gradient/schemes/${encodeURIComponent(schemeId)}/plan`; }
async function readPlan() {
  if (!schemeId) return false;
  const seq = ++planSeq;
  clearTimeout(previewTimer);
  for (const id of PLAN_BLOCKS) byId(id).hidden = true;
  showZoneCard(null);
  say("form-message", "");
  say("start-message", "");
  refreshStart();
  planTrouble = false;
  byId("plan-wait").textContent = "正在讀這一間…";
  say("scheme-message", "");
  paintPage();
  const bEpoch = busyEpoch;
  const reply = await api(planPath(), {}, "scheme-message", () => seq === planSeq, PAGE_VIEW);
  if (seq !== planSeq) return false;
  if (!reply.ok) {
    planTrouble = true;
    say("scheme-message", `這一間還不能最佳化材料：${errorText(reply)}`, true);
    byId("plan-wait").textContent = "圖還畫不出來，原因在右邊。";
    paintPage();
    return false;
  }
  for (const id of PLAN_BLOCKS) byId(id).hidden = false;
  say("scheme-message", "");
  Object.assign(WALLS, reply.body.wall_names);
  defaults = reply.body.defaults;
  byId("max-steps").value = defaults.max_steps;
  byId("template-hours").value = defaults.template_hours;
  byId("family").replaceChildren(...defaults.families.map((id) => el("option", {value: id, text: (defaults.family_names || {})[id] || id})));
  byId("family").value = defaults.family;
  // 用哪個算：選項、代號與說明都由伺服器給，原樣送回。
  byId("device").replaceChildren(...defaults.executions.map(({id, label}) => el("option", {value: id, text: label})));
  defaults.device = defaults.execution;
  byId("device").value = defaults.device;
  markDefault("device", defaults.device);
  showCards();
  showPreview(reply.body, request(), bEpoch);
  return true;
}

function shownNumber(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return String(value);
  return Number(value.toPrecision(6)).toLocaleString("en-US", {maximumFractionDigits: 20});
}

const DEPTH_SOURCES = {zone: "這一塊", wall: "這面牆", room: "房間預設", request: "這一次另填"};
function depthText(plan, surface, mode) {
  const depth = plan.max_depths[surface];
  if (depth === undefined) return mode === "search" ? "照材料自己的限制" : "不加層";
  const source = (plan.depth_sources || {})[surface];
  return source ? `${shownNumber(depth)} 公尺（${DEPTH_SOURCES[source] || source}）` : `${shownNumber(depth)} 公尺`;
}

// ---- 3. 預覽 ----

async function preview() {
  if (!previewHolds()) return false;
  clearTimeout(previewTimer);  // 排著要送的就是這一筆
  const body = request();
  const read = planSeq, seq = ++previewSeq, bEpoch = busyEpoch;
  const wanted = () => read === planSeq && seq === previewSeq;
  const reply = await api(planPath(), {parameters: body}, "form-message", wanted, PAGE_VIEW);
  if (!wanted()) return false;
  if (!reply.ok) { say("form-message", errorText(reply), true); return false; }
  say("form-message", "");
  showPreview(reply.body, body, bEpoch);
  markStale();
  return true;
}

// 擋住這一次的那一件：選了卡就只看那張卡；自動分卡時有一張空著就不擋；其餘整台一次一件。
let cardBusy = null;
function busyFor() {
  const card = byId("card").value;
  if (!cardBusy || !execution()?.cards?.length) return machineBusy;
  if (card !== "") return cardBusy[Number(card)] ?? null;
  return cardBusy.every(Boolean) ? machineBusy || cardBusy[0] : null;
}
// 伺服器這一刻沒有給按得下去的動作（例如同樣的正在跑、又沒有別種起點）：回原因，頁底不給按。
function nothingToStart() { return previewHolds() && !(lastPreview.actions || []).length ? `${lastPreview.fewer_reason || "現在沒有可以開的"}。` : ""; }
function refreshStart() {
  const busy = busyFor(), blocked = Boolean(busy) || Boolean(busyProblem);
  showBusy(busy);
  showStarts();
  if (!previewHolds()) { startFoot.off = true; paintPage(); return; }
  // 只在別的在算、沒有可以開的、或畫面上的預覽跟表單對不上時灰。
  startFoot.off = JSON.stringify(request()) !== previewedRequest || blocked || Boolean(nothingToStart());
  paintPage();
}

let previewTimer = null;
function markStale() {
  if (!previewHolds()) return;
  const stale = JSON.stringify(request()) !== previewedRequest;
  refreshStart();
  clearTimeout(previewTimer);
  if (stale) { hideRepeat(); previewTimer = setTimeout(preview, 300); }
}

function showPreview(data, sent, bEpoch = busyEpoch) {
  lastPreview = data;
  previewedRequest = JSON.stringify(sent);
  previewedFor = {scheme: schemeId, seq: planSeq};
  // 預覽只說忙不忙；是誰在忙由清單說，已經知道就留著。
  if (bEpoch === busyEpoch) { machineBusy = data.busy ? machineBusy || "?" : null; busyProblem = data.busy_problem || null; }
  hideRepeat();
  say("start-message", "");
  if (byId("plan-reference")) byId("plan-reference").remove();
  if (data.reference_only) byId("scheme-message").after(referenceNote("div", "plan-reference", data.reference_only));
  drawMap();
  if (shownJob?.view) paintJobWords();  // 圖讀到了，沒算成的那幾區才有圖上的叫法
  refreshStart();
}

// ---- 骨架：標頭、圖例、畫布、右欄（#2110；格子、圖例、小俯視圖跟 03 同一支：zone_frame.js、zone_mini_plan.js） ----

const backLink = el("a", {id: "back-to-input", class: "g-back"}, "‹ 回 03 改貼法");
{
  const page = byId("zone-page"), foot = byId("plan-foot");
  const {main} = window.zoneFrame.shell({head: byId("plan-head"), keys: byId("plan-keys"), canvas: byId("plan-canvas"), nav: byId("plan-nav"), body: byId("plan-side")});
  page.replaceChildren(main, foot);
  for (const button of byId("plan-views").children) button.addEventListener("click", () => showView(button.dataset.view));
  byId("plan-runs").addEventListener("click", () => (look.runs ? leaveRecords() : openRecords()));
  for (const button of byId("zones-by").children) button.addEventListener("click", () => { look.by = button.dataset.by; drawZones(); });
  byId("again").addEventListener("click", () => askAgain());
  const ask = byId("again-ask");
  // 這一問不能順手按掉：Esc 不作用，要按兩顆之一（keydown 擋住，瀏覽器才不會自己關）。
  ask.addEventListener("cancel", (event) => event.preventDefault());
  ask.addEventListener("keydown", (event) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); } });
  byId("again-no").addEventListener("click", () => { ask.close(); (byId("again-line").hidden ? page.querySelector(".finish-go") : byId("again")).focus({preventScroll: true}); });
  byId("again-yes").addEventListener("click", startOver);
}

function mapData() { return previewHolds() ? lastPreview.zone_map || null : null; }

// 每一面在平面上的那一段：伺服器給的；舊的回覆沒有那一格時照房間長寬排四面牆。
function faceLabels(data = mapData()) {
  if (!data) return {};
  if (lastPreview.face_labels) return lastPreview.face_labels;
  const {Lx, Ly} = data.room, box = {x0: [[0, Ly], [0, 0]], xL: [[Lx, 0], [Lx, Ly]], y0: [[0, 0], [Lx, 0]], yL: [[Lx, Ly], [0, Ly]]};
  return Object.fromEntries(data.faces.map(({wall, letter, name}) => [wall, {letter, name, ...(box[wall] ? {edge: box[wall]} : {})}]));
}
// 3D 那一支（zone_3d.js）與斜牆那一支（zone_corners.js）照這幾個名字問面，跟 03 同一套。
function zoneFaces() { return faceLabels(); }
function zoneFaceKeys() { return Object.keys(faceLabels()); }
function zoneFaceLetter(wall) { return faceLabels()[wall]?.letter ?? ""; }
function zoneFaceNaturalName(wall) { return faceLabels()[wall]?.name ?? WALLS[wall] ?? ""; }
function zoneCorner(wall) { return Boolean(faceLabels()[wall]?.edge) && !Object.hasOwn(ZONE_VIEWS, wall); }
function faceWords(wall) { return [zoneFaceLetter(wall), zoneFaceNaturalName(wall)].filter(Boolean).join(" "); }

// 換看法：從紀錄按進來就回到圖。單面從上次看的那一面開始，還沒看過就從前牆。
function showView(view, wall = null) {
  if (look.runs) leaveRecords();
  look.view = view;
  look.wall = view === "face" ? wall ?? look.wall ?? look.lastWall ?? zoneFaceKeys()[0] ?? null : null;
  if (look.wall) look.lastWall = look.wall;
  paintPage();
  drawMap();
}

// 標頭、圖例列與右欄各塊露不露：全部照現在的狀態重畫，重複叫沒關係。
function paintPage() {
  const data = mapData(), ready = Boolean(data), runs = look.runs;
  byId("zone-page").classList.toggle("runs", runs);
  byId("plan-runs").setAttribute("aria-pressed", String(runs));
  for (const button of byId("plan-views").children) {
    button.setAttribute("aria-pressed", String(!runs && look.view === button.dataset.view));
    button.disabled = !ready;
  }
  const seen = paintFoot(), at = runs ? null : followed(), edited = at && jobFacts.get(at)?.edited;
  const face = !runs && ready && look.view === "face" && look.wall;
  byId("zone-head-title").textContent = runs ? "最佳化過的紀錄" : face ? faceWords(look.wall) : "最佳化材料";
  byId("plan-sub").textContent = runs ? "點一筆，右邊看內容。" : face ? `${window.zoneFaceSize(data, look.wall).map((size) => size.toFixed(2)).join(" × ")} m` :
    !ready ? "" : !at && !seen.running ? "先核對，按右下角才會開始算。" : edited ? "03 後來改過，這張圖是現在的貼法。" : "這次照這張圖最佳化。";
  byId("plan-summary").hidden = runs;
  byId("runs-filter").hidden = !runs;
  if (!runs) drawKeys(data); else drawRunsFilter();
  byId("plan-wait").hidden = runs || (ready && !byId("plan-block").hidden);
  byId("plan-table").hidden = runs;
  byId("jobs-block").hidden = !runs;
  drawNav(data);
  // 還沒開始才有「會開哪幾份」那一塊。
  byId("start-block").hidden = runs || planTrouble || !previewHolds() || seen.where !== "none";
  byId("job-block").hidden = !selectedJob;
  // 沒點進紀錄也看得到算到哪（#2137）；點進那一筆、或兩份並排時，那邊自己有這幾句。
  const now = !runs && !selectedJob && at && !pairOf(at).length && viewOf(at) ? nowLines(viewOf(at)) : [];
  byId("now-block").hidden = !now.length;
  byId("now-lines").replaceChildren(...now.map((text) => el("p", {text})));
  byId("run-options").hidden = runs;
  drawZones();
  const before = runs ? earlierHere() : Boolean(at);
  byId("again-line").hidden = !schemeId || !previewHolds() || !before || seen.button?.act === "again";  // 頁底那一顆就是這條路時不放第二顆
}

function drawKeys(data) {
  const box = byId("plan-summary");
  if (!data) { box.replaceChildren(); return; }
  const {items, total} = window.zoneMapLegend(data);
  if (!items.some((item) => item.only === look.only && item.count)) look.only = null;
  const tools = look.view === "3d" && window.zone3d ? window.zone3d.tools(() => { drawMap(); paintPage(); }) : look.view === "face" ? stepTools() : [];
  for (const tool of tools) tool.classList.add("zf-tool");
  const held = box.contains(document.activeElement) ? document.activeElement.id : "";
  const row = window.zoneFrame.keyRow({items, total, totalId: "plan-count-total", tools, only: items.find((item) => item.only === look.only)?.kind ?? null,
    pick: (kind) => { look.only = items.find((item) => item.kind === kind)?.only ?? null; paintPage(); drawMap(); }});
  const mark = row.innerHTML;
  if (box.dataset.mark === mark) return;  // 每 5 秒的更新：字沒變就不重建，正在按的那一顆不會不見
  box.dataset.mark = mark;
  box.replaceChildren(...row.childNodes);
  if (held) byId(held)?.focus({preventScroll: true});
}
// 單面時順著字母看上一面、下一面。
function stepTools() {
  const keys = zoneFaceKeys(), at = keys.indexOf(look.wall);
  return [["plan-face-prev", "‹ 上一面", -1], ["plan-face-next", "下一面 ›", 1]].map(([id, text, step]) => {
    const wall = keys[(at + step + keys.length) % keys.length];
    return el("button", {type: "button", id, text, title: faceWords(wall), on: {click: () => { showView("face", wall); byId(id)?.focus({preventScroll: true}); }}});
  });
}

let navMark = "";
function drawNav(data) {
  const nav = byId("plan-nav"), wall = look.view === "face" ? look.wall : null;
  const mark = data ? JSON.stringify([previewSeq, planSeq, wall, previewedRequest]) : "";
  if (mark === navMark && nav.firstChild) return;
  navMark = mark;
  if (!data) { nav.replaceChildren(); return; }
  const labels = faceLabels(data), keys = Object.keys(labels), all = window.zoneMapItems(data).filter((item) => !wall || item.wall === wall);
  const built = window.zoneMiniPlan.build({faces: keys.map((key) => ({key, letter: labels[key].letter, name: labels[key].name, edge: labels[key].edge ?? null})),
    marks: data.markers.map(({kind, point}) => ({kind, point})), current: wall, whole: !wall, prefix: "plan-tab-", title: wall ? faceWords(wall) : "選一面",
    note: `${wall ? "" : `${keys.length} 面，`}${all.filter((item) => item.kind === "search").length} / ${all.length} 區最佳化材料`,
    pick: (key) => { showView("face", key); byId(`plan-tab-${key}`)?.focus({preventScroll: true}); }, all: () => showView("flat")});
  nav.replaceChildren(...built.childNodes);
}

// ---- 房間圖與右欄那張卡 ----

let pickedZone = null;
function canvasSize() {
  const box = byId("plan-canvas").getBoundingClientRect();
  return {W: Math.max(300, Math.floor(box.width)), H: Math.max(200, Math.floor(box.height))};
}
function drawMap() {
  const data = lastPreview && lastPreview.zone_map, box = byId("plan-table");
  if (!data || !previewHolds()) { box.replaceChildren(); showZoneCard(null); return; }
  const items = window.zoneMapItems(data);
  if (!items.some((item) => item.id === pickedZone)) pickedZone = null;
  const pick = (id) => { pickedZone = pickedZone === id ? null : id; drawMap(); paintPage(); refocusZone(id); };
  if (look.view === "face" && !data.faces.some((face) => face.wall === look.wall)) { look.view = "flat"; look.wall = null; }
  const shape = {...canvasSize(), selected: pickedZone, only: look.only, labels: faceLabels(data), onPick: (item) => pick(item.id)};
  if (look.view === "3d") {
    const {W, H} = shape, kinds = new Map(items.map((item) => [item.id, item.kind]));
    box.replaceChildren(window.zone3d.view({faces: window.zoneMapSolid(data), room: data.room, selected: pickedZone ? [pickedZone] : [], toggle: pick,
      words: (item) => item.words, markers: data.markers.map(({kind, point}) => ({point, label: kind === "seat" ? "主位" : "喇叭"})),
      scene: {scene: {plan: data.faces.some((face) => face.width_m !== undefined) ? {} : null}}, size: {W, H},
      dim: (item) => Boolean(look.only) && kinds.get(item.id) !== look.only}));
  } else box.replaceChildren(look.view === "face" ? window.drawZoneFace(data, look.wall, shape) : window.drawZoneMap(data, shape));
  showZoneCard(items.find((item) => item.id === pickedZone) || null);
}
function refocusZone(id) { byId("plan-table").querySelector(`.zm-zone[data-zone="${CSS.escape(id)}"]`)?.focus({preventScroll: true}); }

function showZoneCard(item) {
  const card = byId("zone-card");
  card.hidden = !item || look.runs;
  if (!item) return;
  const rows = [["做法", {search: "最佳化材料", fixed: "指定", keep: "初始材質", opening: "門窗", unknown: "待確認"}[item.kind]]];
  let section = null;
  if (item.mode === "search") {
    rows.push(["可用", el("span", {}, ...(item.allowed || ["全部可調材料", "不貼"]).map((word) => el("span", {class: "block", text: brief(word)})),
      ...(item.blocked || []).map((word) => el("span", {class: "block blocked", text: `${brief(word)}（放不下）`})))]);
    const surface = item.key === WHOLE_WALL ? item.wall : `${item.wall}@${item.key}`;
    const ranges = rangeLines(surface);
    if (ranges.length) rows.push(["範圍", el("span", {}, ...ranges)]);
    if (item.backing) rows.push(["背後", brief(item.backing)]);
    const front = item.front_m, backingM = item.backing ? item.backing_m : 0;
    const used = Object.values(((lastPreview && lastPreview.ranges) || {})[surface] || {})
      .map((range) => range.porous_m[1] + (range.cavity_m ? range.cavity_m[1] : 0));
    const reach = front ?? (used.length ? Math.max(...used) : 0.1);
    section = window.drawZoneSection({backing: item.backing ? {m: backingM, layers: item.backing_layers, name: item.backing_short} : null,
      band: {to: reach}, limit: front === undefined ? null : front + backingM});
  } else if (item.mode === "fixed") {
    rows.push(["材料", item.words || item.special || "—"]);
    if (item.layers && item.layers.length) section = window.drawZoneSection({layers: item.layers, limit: item.cap_m ?? null});
  }
  const list = el("dl", {});
  for (const [term, value] of rows) list.append(el("dt", {text: term}), el("dd", {}, value));
  card.replaceChildren(el("div", {class: "g-head"}, el("h3", {id: "zone-card-title", text: `${item.wallName} ${item.label.numberText}`}),
    el("button", {type: "button", class: "g-link", id: "zone-card-close", text: "關掉", on: {click: () => { pickedZone = null; drawMap(); paintPage(); refocusZone(item.id); }}})),
    el("p", {class: "hint", text: item.label.name}), ...(section ? [el("div", {id: "zone-section"}, section)] : []), list,
    el("p", {}, el("a", {id: "zone-card-edit", href: `/?zones=${encodeURIComponent(schemeId)}`, text: "回 03 改這一區 ›"})));
}

// 「這次要最佳化的 N 區」：只能看。照貼法＝同一種做法的排一起；照牆面＝一面一列。
function wallCounts(items) {
  const counts = new Map();
  for (const item of items) { const name = /斜牆/.test(item.wallName) ? "斜牆" : item.wallName; counts.set(name, (counts.get(name) || 0) + 1); }
  return [...counts].map(([name, count]) => `${name} ${count}`).join("、");
}
function methodWords(item) {
  const list = (item.allowed || ["全部可調材料", "不貼"]).map((word) => brief(word)), some = list.filter((word) => word !== "不貼");
  const said = some.length > 3 ? `${some.slice(0, 3).join("、")} 等 ${some.length} 種` : some.join("、");
  return [said, ...(list.includes("不貼") ? ["可不貼"] : [])].filter(Boolean).join("，") + (item.backing ? `；背後 ${brief(item.backing)}` : "");
}
function depthWords(item) { return item.front_m === undefined ? "" : `最深 ${rangeMillimetres(item.front_m + (item.backing ? item.backing_m : 0))}`; }
function drawZones() {
  const data = mapData(), block = byId("zones-block");
  block.hidden = !data || look.runs || Boolean(pickedZone);
  if (block.hidden) return;
  const items = window.zoneMapItems(data).filter((item) => item.kind === "search");
  const mark = JSON.stringify([look.by, items.map((item) => [item.id, methodWords(item), depthWords(item)])]);
  if (block.dataset.mark === mark) return;
  block.dataset.mark = mark;
  byId("zones-title").textContent = `這次要最佳化的 ${items.length} 區`;
  for (const button of byId("zones-by").children) button.setAttribute("aria-pressed", String(button.dataset.by === look.by));
  const groups = new Map();
  for (const item of items) { const key = look.by === "wall" ? item.wall : `${methodWords(item)}\n${depthWords(item)}`; groups.set(key, [...(groups.get(key) || []), item]); }
  const row = (title, side, under) => el("div", {class: "g-zone"}, window.zoneFrame.swatch("search"),
    el("div", {}, el("p", {class: "g-zone-top"}, el("b", {text: title}), el("span", {text: side})), el("p", {class: "g-zone-under", text: under})));
  byId("zones-list").replaceChildren(...[...groups.values()].map((found) => look.by === "wall"
    ? row(faceWords(found[0].wall), `${found.length} 區`, found.map((item) => item.label.numberText).join("、"))
    : row(wallCounts(found), [found.length > 1 ? `共 ${found.length} 區` : "", depthWords(found[0])].filter(Boolean).join("・"), methodWords(found[0]))));
}
window.addEventListener("resize", () => requestAnimationFrame(() => { if (previewHolds()) drawMap(); }));

// ---- 頁底：三步與那一顆（判定同 04、房間選單：finish_steps.js 的 judge） ----

// 這一次會不會被別的在算擋住：整台一次只算一件。
function blockedBy(job) {
  const other = (busy) => Boolean(busy) && busy !== job.job_id && !String(busy).includes(job.job_id);
  return other(machineBusy);
}
function judgeJob(job) {
  const facts = jobFacts.get(job.job_id);
  const seen = window.finishSteps.judge({listing: "ok", job, detail: facts?.detail ?? null, detailState: facts?.state ?? "wait", busy: blockedBy(job)});
  if (job.state !== "done" || job.carry?.state !== "waiting" || seen.button?.act !== "adopt") return seen;
  // 這一份的 04 算好了、另一份還在算：都算完才比、才放進 04，先不叫人按。
  return {...seen, kind: "running", head: "04 算好了，等另一份", note: PAIR_WAITS, button: {...seen.button, act: "none", disabled: true},
    steps: seen.steps.map((step) => step.state === "wait" ? {...step, state: "todo", word: "還沒"} : step)};
}
function viewOf(id) {
  if (id !== selectedJob) return knownJobs.find((job) => job.job_id === id) || null;
  return shownJob?.id === id ? shownJob.view || null : null;  // 選著的那一次等它自己讀到，不拿清單的舊樣子給人按
}
function hereJobs() {
  const from = skipped.get(schemeId) ?? -Infinity;
  return knownJobs.filter((job) => job.scheme_id === schemeId && job.created_at > from).sort((a, b) => b.created_at - a.created_at);
}
function earlierHere() { return knownJobs.some((job) => job.scheme_id === schemeId); }
// 做完、也進 04 了，或走不下去而 03 已經改過、已經回去核對過：不用收尾，進來就是新的一次。
function settled(job) {
  const seen = judgeJob(job);
  return seen.kind === "done" || ((seen.kind === "bad" && seen.button?.act === "zones" || seen.button?.act === "again") && (jobFacts.get(job.job_id)?.edited === true || reviewed.has(job.job_id)));
}
// 圖這邊頁底跟著哪一次：選著的（這一間的）；沒選就是這一間最近那一次，兩份一起開的先看還在跑的、再看較好的。
function followed() {
  if (selectedJob && (!schemeId || (jobOwner(selectedJob) || shownJob?.view?.scheme_id || restoredJobScheme || schemeId) === schemeId)) {
    const carry = viewOf(selectedJob)?.carry;  // 自動接著做的是另一份、或在等另一份：頁底跟那一份
    return carry?.state === "waiting" && viewOf(carry.follow) ? carry.follow : selectedJob;
  }
  const [newest] = hereJobs();
  if (!newest) return null;
  const members = pairOf(newest.job_id), better = betterOf(members);
  const job = viewOf(newest.carry?.follow) || members.find((item) => judgeJob(item).kind === "running") || members.find((item) => item.job_id === better) || window.finishSteps.partnerOf(newest, members) || newest;
  return settled(job) ? null : job.job_id;
}
// 還沒開始：幾區要做、按不下去時講原因。
function readySeen() {
  const count = previewHolds() ? window.zoneMapItems(lastPreview.zone_map ?? {faces: []}).filter((item) => item.kind === "search").length : null;
  const seen = window.finishSteps.judge({listing: "ok", prepare: null, job: null, count});
  const busy = busyFor(), who = busy ? busyWho(busy).short : "";
  const head = planTrouble ? "這一間還不能最佳化材料" : count === null ? (schemeId ? "讀取中…" : "先選一間") :
    count === 0 && lastPreview.zone_map ? "沒有要最佳化材料的地方" : lastPreview.zone_map && !earlierHere() ? seen.head : `${count || ""} 區要最佳化材料`.trim();
  const note = planTrouble ? "原因在右邊。" : count === null ? "" : busyProblem ? "一時查不到機器忙不忙，等一下再按。" :
    busy ? `${who}，做完才能開始。` : nothingToStart() || seen.note;
  return {...seen, head, note, where: "none", button: {...seen.button, disabled: startFoot.off || startFoot.sending === schemeId}};
}
function footSeen() {
  if (look.runs) {
    if (!selectedJob) return {where: "record", kind: "none", head: byId("job-list").querySelector("tr") ? "點一筆看內容" : "還沒有最佳化過的紀錄", note: "", steps: null,
      button: {act: "map", text: "回去最佳化材料", disabled: false}};
    return jobSeen(selectedJob);
  }
  if (listingState === "wait") return {...window.finishSteps.judge({listing: "wait"}), where: "job"};
  const at = followed();
  if (at) return jobSeen(at);
  if (listingState === "failed" && !previewHolds()) return {...window.finishSteps.judge({listing: "failed"}), where: "job"};
  return readySeen();
}
function jobSeen(id) {
  if (oldOf(id)) return oldSeen(id);
  // 跟並排的卡片看同一個記錄，不等細節回來（#2125）；沒選著的那一次讀不到，清單上的舊樣子也不拿來給人按。
  const lost = jobLost(id) || (id === selectedJob && shownJob?.failed);
  const job = lost ? null : viewOf(id), facts = jobFacts.get(id);
  if (!job) return {...window.finishSteps.judge({listing: lost ? "failed" : "wait"}), where: "job", job: id};
  const seen = judgeJob(job), going = seen.pending && facts?.edited === true && !seen.bad && !job.cannot_resume;
  const problem = job.cannot_resume ? "" : facts?.problem;  // 接不起來的那一次不說「再按一次」
  const note = sendingJob === id ? "送出中…" : problem ? `${problem}　可以再按一次。` :
    going && !seen.running ? `03 後來改過，這次照當時的貼法收尾。${blockedBy(job) ? seen.note : ""}` : seen.note;
  // 兩份一起開的：下一步接的是哪一份要講明。
  const pair = pairOf(id), which = pair.length && seen.button && !seen.button.disabled && !seen.running ? `${runName(job, pair)}${betterOf(pair) === id ? "（較好的那份）" : ""}：` : "";
  const back = seen.button?.act === "zones" && sendingJob !== id && !problem ? "　核對完回來就能重新開始。" : "";
  const wall = seen.kind === "done" ? wallWords(id) : "", [broke] = seen.bad && !problem && !job.cannot_resume && sendingJob !== id ? reasonsOf(job) : [];
  const said = broke ? `${broke.said}${seen.button?.act !== "zones" && blockedBy(job) ? "　等正在跑的那一次做完，才能接這一次。" : ""}` : note;
  return {...seen, note: `${which}${wall}${said}${back}`, where: "job", sending: sendingJob === id, trouble: Boolean(problem) && sendingJob !== id};
}
const OLD_IDS = {start: "start", resume: "job-resume", endpoint: "job-endpoint", adopt: "job-adopt"};
function paintFoot() {
  const seen = footSeen(), home = byId("plan-foot");
  const owner = viewOf(seen.job)?.scheme_id || jobOwner(seen.job) || schemeId;
  window.finishSteps.renderFoot(home, {...seen, of: owner}, {start: () => start(), endpoint: () => jobAction("endpoint", seen.job), resume: () => jobAction("resume", seen.job),
    adopt: () => adopt(seen.job), again: () => anew(seen.job, owner), reread: () => { poll(); }, map: () => leaveRecords(), zones: () => { reviewed.add(seen.job); window.finishSteps.goStep("03", owner); }});
  // 頁底由 finish_steps.js 畫；回 03 那一顆、停止與紀錄連到這一頁自己的地方（重複叫沒關係）。
  const foot = home.firstElementChild, go = foot.querySelector(".finish-go"), stop = foot.querySelector(".finish-stop"), log = foot.querySelector(".finish-log");
  if (foot.firstElementChild !== backLink) foot.prepend(backLink);
  backLink.onclick = seen.job && seen.button?.act === "zones" ? () => reviewed.add(seen.job) : null;  // 從左邊那一顆回去核對也算
  const act = seen.button?.act, paired = seen.job && pairOf(seen.job).length > 0;
  // 說明太長時縮的是那一句，停止與看出錯紀錄永遠看得到。
  const link = stop || log;
  if (link && link.previousSibling?.nodeType === Node.TEXT_NODE) {
    const words = [...link.parentNode.childNodes].filter((node) => node.nodeType === Node.TEXT_NODE);
    link.before(el("span", {class: "g-note", text: words.map((node) => node.data).join("").trim()})); for (const node of words) node.remove();
  }
  if (go) {
    if (OLD_IDS[act] && !(act === "start" ? startFoot.busy && previewHolds() : paired)) go.id = OLD_IDS[act]; else go.id = "foot-go";
  }
  if (stop) {
    stop.id = paired ? "foot-stop" : "job-stop";
    stop.textContent = paired ? `停止${runName(viewOf(seen.job), pairOf(seen.job))}` : "停止";
    stop.onclick = () => jobAction("stop", seen.job);
  }
  if (seen.old) oldLinks(foot.querySelector(".finish-say small"), oldOf(seen.job));
  if (log) log.onclick = (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (selectedJob !== seen.job) selectJob(seen.job, owner);
    openLog = true; showLog();
  };
  return seen;
}
let openLog = false;
function showLog() {
  const log = byId("job-log");
  if (!openLog || !shownJob || shownJob.id !== selectedJob) return;
  openLog = false; log.open = true; log.scrollIntoView({block: "nearest"});
}

// 清單裡沒有的兩件事（放進 04 了沒、03 之後改過沒有）：頁底跟著的那一次各問一次；看紀錄時重算好的那幾筆一起問，同時最多兩份。
let asking = 0;
async function askFact(id, path, keep) {
  asking += 1;
  const reply = await api(path);
  asking -= 1;
  jobFacts.set(id, {...jobFacts.get(id), ...keep(reply)});
  askFacts(); paintPage(); drawRecords();
}
function detailDue(job) {
  if (job.state !== "done" || job.job_id === selectedJob) return false;
  const facts = jobFacts.get(job.job_id), age = Date.now() - (facts?.at ?? 0), status = facts?.detail?.adopted?.run_status;
  if (facts?.asked) return false;
  return !facts?.state || (facts.state === "failed" && age > 4000) || (facts.state === "ok" && (status === undefined ? age > (job.carry?.state === "adopted" ? 1500 : 30000) : ["running", "unknown"].includes(status) && age > 1500));
}
// 跟原牆比的那一句（#2166）：放進 04 而且算好之後，拿結果頁同一支入口給的字照印，這裡不比、不改寫。
// 重讀結果要好幾秒，所以一份只讀一次；原牆還在算時跟結果頁一樣只輪詢原牆那一筆，算完才再讀。沒讀到隔 30 秒再試，結果檔不在或讀不出來就不再問。
// 每一次重讀都換掉上一句：沒有結論（原牆沒在算）或沒讀到就不印，不留著「還在算」。
const wallSaid = new Map();  // 哪一筆結果 → {text, waiting, baseline, asking, at}
function wallRun(id) {
  const put = jobFacts.get(id)?.detail?.adopted;
  return put?.run_status === "done" ? put.run_id : null;
}
function wallWords(id) {
  const text = wallSaid.get(wallRun(id))?.text;
  return text ? `${text}。` : "";
}
async function askWall(id) {
  const run = wallRun(id), kept = wallSaid.get(run);
  if (!run || kept?.asking || (kept && !kept.waiting)) return;
  if (kept && !kept.baseline && Date.now() - kept.at < 30000) return;
  wallSaid.set(run, {...kept, asking: true});
  if (kept?.baseline) {
    const state = await api(`/api/runs/${kept.baseline}`);
    if (state.ok ? state.body.status === "running" : ![400, 404].includes(state.status)) { wallSaid.set(run, kept); return; }
  }
  const reply = await api(`/api/results/${run}/zones`), said = reply.ok ? reply.body.verdict : null;
  wallSaid.set(run, {text: said?.text ?? "", waiting: reply.ok ? Boolean(said?.waiting) : ![400, 404].includes(reply.status), at: Date.now(),
    baseline: said?.waiting && reply.body.running ? reply.body.baseline_run_id : null, asking: false});
  showWall();
  paintFoot();
}
function showWall() {
  const text = selectedJob ? wallWords(selectedJob) : "";
  say("job-verdict", text);
  byId("job-verdict").hidden = !text;
}
function askFacts() {
  const [newest] = hereJobs(), near = newest ? [newest, ...pairOf(newest.job_id)] : [];
  for (const job of near) askWall(job.job_id);
  for (const job of look.runs ? [...near, ...recordJobs()] : near) {
    if (asking >= 2) return;
    const id = job.job_id, facts = jobFacts.get(id);
    if (detailDue(job)) {
      jobFacts.set(id, {...facts, asked: true});
      askFact(id, `/api/gradient/runs/${id}/detail`, (reply) => ({asked: false, state: reply.ok ? "ok" : "failed", detail: reply.ok ? reply.body : null, at: Date.now()}));
    } else if (near.includes(job) && id !== selectedJob && facts?.editedFor !== `${planSeq}:${job.state}`) {
      jobFacts.set(id, {...facts, editedFor: `${planSeq}:${job.state}`});
      askFact(id, `/api/gradient/jobs/${id}`, (reply) => ({edited: reply.ok ? reply.body.edited_since ?? null : null}));
    }
  }
}

// ---- 另開一次：先問，預設留著這次；按了也只是回到開始前那一頁，看過從哪裡開始才按開始 ----

// 頁底那一顆（這一次接不起來）：沒有東西好留就不問，直接回到開始前；同一次的另一份還有路才先問。別間的那一次到它自己那一間開。
function anew(id, owner) {
  if (owner !== schemeId) return window.finishSteps.press({of: owner, button: {act: "again"}});
  return window.finishSteps.partnerOf(viewOf(id), pairOf(id)) ? askAgain(id) : startOver();
}
function askAgain(id = null) {
  const [newest] = hereJobs(), at = id || (look.runs ? null : followed()) || newest?.job_id, job = at && (viewOf(at) || knownJobs.find((item) => item.job_id === at));
  const seen = job ? judgeJob(job) : null, time = job ? dayWords(job.created_at) : "";
  const other = job && window.finishSteps.partnerOf(job, pairOf(at)), left = !other ? "了" : other.completion_unknown ? "，另一份說不定已經算完了" : "，另一份還能接著做";
  byId("again-kept").textContent = seen?.button?.act === "again" ? `${time} 那一次會留在「最佳化過的紀錄」。這一份接不下去${left}。` :
    job?.completion_unknown ? `${time} 那一次會留在「最佳化過的紀錄」。它說不定已經算完了，只是完成狀態一時核不出來。` :
    !job || seen.kind === "done" ? "已經放進 04 的結果不會動。" : seen.running ? `${time} 那一次照樣繼續跑，也會留在「最佳化過的紀錄」。` :
    `${time} 那一次（${recordWords(seen)}）會留在「最佳化過的紀錄」，之後還能接著做。`;
  byId("again-ask").showModal();
  byId("again-no").focus();
}
function startOver() {
  byId("again-ask").close();
  const times = knownJobs.filter((job) => job.scheme_id === schemeId).map((job) => job.created_at);
  skipped.set(schemeId, Math.max(skipped.get(schemeId) ?? 0, ...times));
  look.runs = false; look.mapJob = null;
  forgetJob();
  say("start-message", "");
  refreshStart();
  drawMap();
  byId("plan-foot").querySelector(".finish-go")?.focus({preventScroll: true});
}
// 不再選著哪一次（紀錄還在）：網址也拿掉。
function forgetJob() {
  ++selectionSeq;
  selectedJob = null; shownJob = null; returnToJob = false;
  linkToInput(schemeId);
  history.replaceState(null, "", schemeId ? `/gradient?scheme=${encodeURIComponent(schemeId)}` : "/gradient");
  say("job-message", "");
  clearJobView();
  byId("job-block").hidden = true;
  showPair();
}

// ---- 最佳化過的紀錄 ----

function recordJobs() { return knownJobs.filter((job) => look.all || !schemeId || job.scheme_id === schemeId); }
function openRecords(jobId = null) {
  if (!look.runs) look.mapJob = selectedJob;
  const other = selectedJob && ![null, schemeId].includes(jobOwner(selectedJob)) ? selectedJob : null;  // 正在看別間的那一次：打開紀錄不准把它換掉
  const at = jobId || other || followed();
  look.runs = true;
  if (other || (jobId && jobOwner(jobId) !== schemeId)) look.all = true;
  showZoneCard(null);
  const listed = recordJobs(), pick = listed.find((job) => job.job_id === at) || listed.find((job) => job.job_id === selectedJob) || listed.at(-1);
  const lead = !jobId && listed.find((job) => job.job_id === pick?.carry?.follow) || pick;  // 兩份一起開、自動接著做的是另一份：先看那一份
  if (lead) selectJob(lead.job_id, lead.scheme_id); else if (selectedJob) forgetJob();
  askFacts(); paintPage(); drawRecords(); showPair();
}
function leaveRecords() {
  look.runs = false;
  const back = look.mapJob;
  look.mapJob = null;
  if (back) { if (back !== selectedJob) selectJob(back); } else if (selectedJob) forgetJob();
  paintPage(); drawMap(); showPair();
}
function drawRunsFilter() {
  const here = groupRows(knownJobs.filter((job) => job.scheme_id === schemeId)).length + oldJobs.filter((job) => job.scheme_id === schemeId).length;
  const every = groupRows(knownJobs).length + oldJobs.length, box = byId("runs-filter");
  const mark = `${here}/${every}/${look.all}/${schemeId}`;
  if (box.dataset.mark === mark) return;
  box.dataset.mark = mark;
  const held = box.contains(document.activeElement) ? document.activeElement.id : "";
  const one = (id, text, all) => el("button", {type: "button", id, text, "aria-pressed": String(look.all === all), disabled: !all && !schemeId, on: {click: () => {
    look.all = all;
    const listed = recordJobs();
    if (![...listed, ...oldListed()].some((job) => job.job_id === selectedJob)) { if (listed.length) selectJob(listed.at(-1).job_id, listed.at(-1).scheme_id); else if (selectedJob) forgetJob(); }
    askFacts(); paintPage(); drawRecords();
  }}});
  box.replaceChildren(one("runs-here", `只看這一間 ${here}`, false), one("runs-all", `全部房間 ${every}`, true));
  if (held) byId(held)?.focus({preventScroll: true});
}
function crossIcon() { const cross = window.finishSteps.icon("bad"); cross.classList.add("g-cross"); return cross; }
function dayWords(value) {
  const date = new Date(typeof value === "number" ? value * 1000 : value);
  if (Number.isNaN(date.getTime())) return when(value);
  const day = (item) => new Date(item.getFullYear(), item.getMonth(), item.getDate()).getTime(), ago = Math.round((day(new Date()) - day(date)) / 86400000);
  const clock = `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
  return `${["今天", "昨天", "前天"][ago] || `${date.getFullYear() === new Date().getFullYear() ? "" : `${date.getFullYear()}/`}${date.getMonth() + 1}/${date.getDate()}`} ${clock}`;
}
// 舊流程留下的那幾筆（#2208）：排在紀錄最下面自己一組，只能看；能做的只有看報告、另算一份 04（存成新的，舊檔不動）、另開一次。
const OLD_NOTE = "舊紀錄，只能看。";
const OLD_BROKE = ["failed", "surrogate_refused", "endpoint_failed", "endpoint_blocked"];
function oldOf(id) { return oldJobs.find((job) => job.job_id === id) || (shownJob?.id === id && shownJob.view?.read_only ? shownJob.view : null); }
function oldListed() { return oldJobs.filter((job) => look.all || !schemeId || job.scheme_id === schemeId || job.scheme_id === null); }
function oldWords(job) {
  if (job.state === "done") return {text: "算完了", sign: "done"};
  if (OLD_BROKE.includes(job.state)) return {text: "沒算成", sign: "bad"};
  return job.state === "unknown" ? {text: brief(job.state_text), sign: "stop"} : {text: "停在一半", sign: "stop"};
}
function oldRows() {
  const rows = oldListed().sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0)).map((job) => {
    const {text, sign} = oldWords(job);
    return {members: [job], lead: 0, sign, words: [{text, bad: sign === "bad"}], time: job.created_at ? dayWords(job.created_at) : "",
      spent: Number.isFinite(job.spent_s) ? spentText(job.spent_s) : ""};
  });
  return rows.length ? [{key: "old", title: "舊紀錄（只能看）", rows}] : [];
}
function oldSeen(id) {
  return {kind: "none", head: "舊流程停下，請重新開始", note: "舊紀錄還在，只能看。", steps: null, bad: false, stop: false, running: false, pending: false,
    button: {act: "again", text: "另開一次最佳化材料", disabled: false, href: ""}, where: "job", job: id, old: true};
}
let recomputing = null;
// 頁底那兩個連結：沒有報告、資料不夠另算的就不放。
function oldLinks(note, job) {
  const url = job.result_url || null, can = job.actions?.recompute === true, mark = JSON.stringify([url, can, recomputing]);
  if (note.dataset.links === mark) return;
  note.dataset.links = mark;
  for (const link of note.querySelectorAll(".finish-link")) link.remove();
  if (url) note.append(el("a", {href: url, class: "finish-link", id: "old-report", text: "看報告"}));
  if (can) note.append(el("button", {type: "button", class: "finish-link", id: "old-recompute", text: "另算 04", disabled: recomputing !== null, on: {click: () => recompute(job.job_id)}}));
}
async function recompute(id) {
  if (recomputing) return;
  recomputing = id;
  say("job-message", "正在另算一份 04…");
  paintFoot();
  const reply = await api(`/api/gradient/runs/${id}/recompute`, {});
  recomputing = null;
  ++stateEpoch;
  await refreshJobs();
  paintFoot();
  if (selectedJob === id) say("job-message", reply.ok ? "另算了一份 04，舊的沒有動。算好了按「看報告」。" : errorText(reply), !reply.ok);
}
let recordsMark = "";
function drawRecords() {
  const rows = [...arrangeRecords(groupRows(recordJobs()).map((members) => ({members, seen: members.map(judgeJob)}))), ...oldRows()];
  const box = byId("job-list"), mark = JSON.stringify([look.all, selectedJob, rows.map(({key, rows: list}) => [key, list.map((row) => [row.members.map((job) => job.job_id), row.words, row.time, row.spent])])]);
  if (mark === recordsMark && box.firstChild) return;
  recordsMark = mark;
  const held = box.contains(document.activeElement) ? document.activeElement.closest("tr")?.dataset.job : null;
  if (!rows.length) { box.replaceChildren(el("p", {class: "zv-need", text: look.all ? "還沒有最佳化過的紀錄。" : "這一間還沒有最佳化過的紀錄。"})); return; }
  box.replaceChildren(...rows.map(({key, title, rows: list}) => el("table", {"data-group": key}, el("caption", {text: title}), el("tbody", {}, ...list.map((row) => {
    const chosen = row.members.find((job) => job.job_id === selectedJob), job = chosen || row.members[row.lead];
    const open = () => selectJob(job.job_id, job.scheme_id);
    return el("tr", {"data-job": job.job_id, class: chosen ? "selected" : null, on: {click: open}},
      el("td", {class: `g-sign${(row.sign ?? key) === "bad" ? " bad-word" : ""}`}, window.finishSteps.icon({wait: "wait", running: "run", stop: "stop", done: "done", bad: "bad"}[row.sign ?? key] || "wait")),
      el("td", {}, el("button", {type: "button", class: "g-row", "aria-current": chosen ? "true" : null, on: {click: (event) => { event.stopPropagation(); open(); }}},
        ...row.words.map(({text, bad}) => el("span", {class: bad ? "block bad-word" : "block", text})))),
      ...(look.all ? [el("td", {text: job.scheme_id || "認不出是哪一間"})] : []),
      el("td", {text: row.time}), el("td", {text: row.spent}));
  })))));
  if (held) box.querySelector(`tr[data-job="${CSS.escape(held)}"] button`)?.focus({preventScroll: true});
}

// ---- 4. 開跑 ----

// 伺服器給了哪個動作就送哪個（actions）；有跑完過的先問要開哪幾份，按了哪一個（chosen）才帶它的確認碼送。整個計畫由伺服器存著，這裡只送它的代號。
// 預覽過期（409）時伺服器一起回現在的預覽：換上去、講原因，不自己再送。
async function start(chosen = null) {
  hideRepeat();
  if (startFoot.sending === schemeId) return;  // 這一間的上一次還在路上：同一瞬間連按只送一次
  if (!previewHolds() || JSON.stringify(request()) !== previewedRequest) { markStale(); return; }
  const actions = lastPreview.actions || [], action = chosen || actions[0];
  if (!action) return;
  if (action.confirm && !chosen) { askRerun(actions); return; }
  const target = schemeId, seq = selectionSeq, plan = planSeq, sent = JSON.parse(previewedRequest);
  const wanted = () => target === schemeId && seq === selectionSeq;
  ++stateEpoch;
  say("start-message", "正在開跑…");
  startFoot.sending = target;
  paintFoot();
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(target)}/start?checked=${encodeURIComponent(lastPreview.input_version)}`,
    {plan_id: lastPreview.plan_id, action: action.id, parameters: {carry_on: byId("carry-on").checked}, confirmation_id: action.confirmation_id},
    "start-message", wanted, PAGE_VIEW);
  if (startFoot.sending === target) startFoot.sending = null;
  paintFoot();  // 等回覆時換了別間：那一間的開始鈕也要跟著恢復，不等下一次更新
  if (!reply.ok) {
    if (target !== schemeId) return;
    refreshStart();
    if (plan !== planSeq) return;
    if (reply.body.plan) { ++previewSeq; showPreview(reply.body.plan, sent); markStale(); }
    else if (reply.body.error?.code === "plan_changed") await preview();
    if (plan === planSeq) say("start-message", errorText(reply), true);
    return;
  }
  ++stateEpoch;
  ++busyEpoch;
  if (!wanted()) { refreshJobs(); return; }
  say("start-message", "");
  selectJob(reply.body.job_id, reply.body.scheme_id);
}

// ---- 清單與這一跑 ----

const GOING = ["checking", "searching", "stopping"];
async function refreshJobs() {
  const epoch = stateEpoch;
  const req = ++jobsReqSeq;
  const [reply, page] = await Promise.all([api("/api/gradient/jobs"), api("/api/gradient/jobs", undefined, null, undefined, PAGE_VIEW)]);
  if (req !== jobsReqSeq || epoch !== stateEpoch) return;
  if (page.ok) {
    oldJobs = page.body.jobs.filter((job) => job.read_only);
    pageJobs.clear();
    for (const job of page.body.jobs) pageJobs.set(job.job_id, job);
  }
  if (!reply.ok) {
    say("connection", `讀不到紀錄清單：${errorText(reply)}`, true);
    if ((listingMisses += 1) >= 2 || listingState !== "ok") listingState = "failed";
    paintFoot();
    return;
  }
  say("connection", "");
  listingState = "ok"; listingMisses = 0;
  const jobs = reply.body.jobs, was = knownJobs, cards = reply.body.gpu_cards?.busy || null;
  // 這一間有一次剛結束（手上的預覽還是它開跑時的那一份，送出去只會回到它）、或哪張卡空著變了（會開哪幾份跟著變）：
  // 重新預覽好之前不給按。
  const ended = was.some((job) => job.scheme_id === schemeId && GOING.includes(job.state) && !GOING.includes(jobs.find((now) => now.job_id === job.job_id)?.state));
  const moved = JSON.stringify(cards?.map(Boolean) ?? null) !== JSON.stringify(cardBusy?.map(Boolean) ?? null);
  knownJobs = jobs;
  cardBusy = cards;
  if ((ended || moved) && previewHolds()) { previewedRequest = ""; markStale(); }
  rememberJobOwner(jobOwner(selectedJob));
  machineBusy = reply.body.busy || null;
  busyProblem = reply.body.busy_problem || null;
  ++busyEpoch;
  refreshStart();
  if (openAnew) { openAnew = false; startOver(); }
  showPair();
  askFacts();
  if (shownJob?.view) paintJobWords();
  paintPage();
  drawRecords();
}

function jobOwner(jobId) {
  return (knownJobs.find((job) => job.job_id === jobId) || oldJobs.find((job) => job.job_id === jobId))?.scheme_id || null;
}

function rememberJobOwner(owner) {
  if (!returnToJob || !owner) return;
  linkToInput(owner);
  const url = new URL(window.location.href);
  if (url.searchParams.get("jobScheme") === owner) return;
  url.searchParams.set("jobScheme", owner);
  history.replaceState(null, "", url);
}

const JOB_PANELS = ["job-failures", "job-notes", "job-depths", "job-template-tries", "job-verdict", "job-adopted"];
function clearJobView() {
  const block = byId("job-block");
  block.dataset.state = "";
  block.dataset.shown = "";
  byId("job-title").textContent = "";
  byId("job-head").textContent = "讀取中…";
  byId("job-facts").replaceChildren();
  shownJob = null;
  for (const id of JOB_PANELS) byId(id).hidden = true;
  byId("job-progress").replaceChildren();
  byId("job-notes").querySelector("ul").replaceChildren();
  byId("job-steps").replaceChildren();
}

function selectJob(jobId, jobScheme = jobOwner(jobId) || schemeId) {
  ++selectionSeq;
  say("start-message", "");
  if (byId("job-block").dataset.shown !== jobId) clearJobView();
  selectedJob = jobId;
  returnToJob = true;
  linkToInput(jobScheme);
  const query = new URLSearchParams();
  if (schemeId) query.set("scheme", schemeId);
  query.set("job", jobId);
  if (jobScheme) query.set("jobScheme", jobScheme);
  history.replaceState(null, "", `/gradient?${query}`);
  say("job-message", "");
  showPair();
  paintPage();
  drawRecords();
  refreshJob();
  refreshJobs();
}

function jobLost(id) { return lastReads.get(id)?.lost === true; }
// 比較晚送出的那一趟說了算；變了就把並排那一塊與頁底的鈕一起收掉或放回來。
function noteRead(id, at, ok) {
  if (lastReads.get(id)?.at > at) return;
  const before = jobLost(id);
  lastReads.set(id, {at, lost: !ok});
  if (before === ok) { showPair(); paintFoot(); }
}
// 沒讀到、現在又沒選著的那幾次：輪詢時各自重讀，不然它的鈕回不來；不等它，卡住了也不拖住正在看的那一次。
const rereading = new Set();
async function reread(id) {
  if (rereading.has(id)) return;
  rereading.add(id);
  const at = ++readSeq, reply = await api(`/api/gradient/jobs/${id}`);
  rereading.delete(id);
  noteRead(id, at, reply.ok);
}
function rereadLost() {
  for (const job of knownJobs) if (job.job_id !== selectedJob && jobLost(job.job_id)) reread(job.job_id);
}

// 回有沒有真的換上畫面：被比較晚的那一趟搶先（或換看別份了）是 false。
async function refreshJob() {
  if (!selectedJob) return false;
  const job = selectedJob, at = ++readSeq;
  const viewRequest = api(`/api/gradient/jobs/${job}`);
  const detailRequest = api(`/api/gradient/runs/${job}/detail`);
  // 換看別份了，或同一份比較晚送出的那一趟已經先回來：這一趟晚到的不寫上畫面（#2125）。
  const late = () => job !== selectedJob || lastReads.get(job).at > at;
  const view = await viewRequest;
  noteRead(job, at, view.ok);
  if (late()) return false;
  if (view.ok) rememberJobOwner(view.body.scheme_id);
  const detail = await detailRequest;
  if (late()) return false;
  byId("job-block").hidden = false;
  if (!view.ok) {
    clearJobView();
    if (oldOf(job)) {  // 認不出版本的舊紀錄讀不出細節，清單上有的照樣講
      byId("job-head").textContent = oldWords(oldOf(job)).text;
      say("job-state", OLD_NOTE);
      paintPage();
      return true;
    }
    shownJob = {id: job, failed: true};
    byId("job-head").textContent = "還沒取得進度";
    say("job-state", `讀不到這一次：${errorText(view)}`, true);
    if (!backLink.hasAttribute("href")) linkToInput(jobOwner(job) || schemeId);
    paintPage();
    return true;
  }
  jobFacts.set(job, {...jobFacts.get(job), state: detail.ok ? "ok" : "failed", detail: detail.ok ? detail.body : null, at: Date.now(), edited: view.body.edited_since ?? null});
  showJob(view.body, detail.ok ? detail.body : null);
  askWall(job);
  return true;
}

const FAILED_STATES = ["failed", "surrogate_refused", "endpoint_failed", "endpoint_blocked"];
const PROGRESS_LOST = "正在算，進度暫時讀不到。";
const NO_REASON = [{surfaces: [], said: "計算途中出錯，沒算成。", todo: "重新開始一次。"}];
// 沒算成的每一種原因：哪裡不對、怎麼做，各一句。原因由伺服器分好，這裡只把面片代號換成圖上的叫法（A-1）。
function reasonsOf(job) {
  if (!FAILED_STATES.includes(job.state)) return [];
  if (job.cannot_resume) return [{said: `${job.cannot_resume}。`, todo: job.completion_unknown ? "先別重開，等一下再看。" : "按右下角另開一次。"}];
  const names = (surfaces) => [...new Set(surfaces.map((surface) => job.scheme_id === schemeId ? zoneName(surface) : placeName(surface, job.wall_names)))];
  return (pageJobs.get(job.job_id)?.error?.reasons || NO_REASON).map(({surfaces, said, todo}) => ({said: [names(surfaces).join("、"), said].filter(Boolean).join(" "), todo}));
}
function placeName(surface, names) {
  const {wall, zone} = surfaceParts(surface), said = (names || WALLS)[wall] || wall;
  return zone === WHOLE_WALL ? said : `${said} ${zone}`;
}
// 檢查中：伺服器知道檢到第幾項才寫幾分之幾，不猜。
function checkWords(job) {
  const step = pageJobs.get(job.job_id), at = step?.state === "checking" ? step.progress : null;
  return at?.total ? `檢查中 ${at.done}／${at.total}` : "檢查中";
}
const AFTER_CHECK = "沒問題就會自動開始算。";
function progressLost(job) { return job.state === "searching" && !job.search_now && (!job.progress || Boolean(job.progress_note)); }
function nowLines(job) {
  if (job.state === "checking") return [checkWords(job), AFTER_CHECK];
  return progressLost(job) ? [PROGRESS_LOST] : job.search_now?.lines || [];
}
// 右欄那幾句會跟著清單變的：狀態、進度、沒算成的原因。
function paintJobWords() {
  const {view: job, detail} = shownJob, reasons = job.read_only ? [] : reasonsOf(job), lost = progressLost(job);
  say("job-state", job.read_only ? OLD_NOTE : reasons.length ? "" : job.state === "checking" ? checkWords(job) : lost ? PROGRESS_LOST : plainWords(job.state_text));
  const lines = job.read_only || reasons.length || lost ? [] : job.state === "checking" ? [AFTER_CHECK] : progressLines(job, detail);
  byId("job-progress").replaceChildren(...lines.map((text) => el("li", {text})));
  byId("job-failures").hidden = !reasons.length;
  byId("job-failures").replaceChildren(...reasons.map(({said, todo}) => el("p", {}, said, el("br"), todo)));
}

function searchingWords(job) {
  if (job.state !== "searching") return null;
  const parts = [];
  const progress = job.progress;
  if (progress && Number.isFinite(progress.rounds_done)) parts.push(`做完 ${progress.rounds_done} 輪`);
  if (Number.isFinite(job.elapsed_s)) parts.push(`跑了 ${window.durationWords(job.elapsed_s)}`);
  if (lastValue(job) !== null) parts.push(`目前分數 ${lastValue(job).toFixed(4)}（越小越好）`);
  return parts.length ? parts.join(" · ") : null;
}

function progressLines(job, detail) {
  const summary = searchingWords(job);
  const lines = job.start_from ? [`${whereText(job)}：${startLine(job.start_from)}`] : [];
  if (summary) lines.push(summary);
  const now = job.search_now;  // 這一段現在算到哪（#2137）：每算完一次就更新；舊程式開的那幾次沒有，照舊只看整段算完的
  if (now) lines.push(...now.lines);
  if (now && ["prepare", "descent"].includes(now.phase) && !detail?.descent_steps) {
    lines.push(`第一段最多 ${job.max_steps} 步；走了幾步，這一段算完才知道`);
  } else if (detail && detail.descent_steps === 0 && job.state === "searching") {
    lines.push(`第一段（上限 ${job.max_steps} 步）：正在算，整段算完會直接跳到實際走了幾步`);
  } else if (detail && detail.descent_steps !== null && detail.descent_steps !== undefined) {
    lines.push(`第一段：${detail.descent_steps}／${job.max_steps} 步`);
  } else {
    lines.push(`第一段步數上限：${job.max_steps} 步`);
  }
  const progress = job.progress;
  if (progress) {
    if (now) lines.push(`做完的：調厚度 ${progress.rounds_done} 輪、換材料種類 ${progress.template_rounds_done || 0} 輪`);
    else lines.push(`候選輪做完 ${progress.rounds_done} 輪、累計求值 ${progress.evaluations} 次` +
      (progress.template_rounds_done ? `；換樣板做完 ${progress.template_rounds_done} 輪、求值 ${progress.template_evaluations} 次` : ""));
    if (lastValue(job) !== null) lines.push(`目前合分（越小越好）：${lastValue(job).toFixed(4)}`);
    else if (job.score && job.score.unreadable) lines.push("分數：讀不到結果");
    if (progress.stop_reason) lines.push(`停止原因：${plainWords(progress.stop_reason)}`);
    if (progress.message && !FAILED_STATES.includes(job.state)) lines.push(`搜尋本體的話：${plainWords(progress.message)}`);
    if (!now) lines.push(`最後更新：${when(progress.updated_at)}`);  // 有上一次算完的時間就看那一句
  }
  return lines;
}

function showJobDepths(plan, names) {
  const found = Object.entries((plan && plan.depth_targets) || {});
  byId("job-depths").hidden = !found.length;
  byId("job-depths").querySelector("div").replaceChildren(...found.map(([surface, lines]) => {
    const {wall, zone} = surfaceParts(surface);
    return el("div", {class: "depth-cell", "data-surface": surface},
      el("p", {text: `${(names || WALLS)[wall] || wall}「${zoneText(zone)}」：最深 ${depthText(plan, surface, "search")}`}),
      ...lines.map((line) => el("p", {class: line.usable ? "note" : "limit-warn", text: line.text})));
  }));
}

const TRY_RULER_NOTES = {
  current: "，跟結果頁的總分同一把尺",
  estimated: "，算法跟結果頁的總分一樣，只是用快速模型估，會差一點",  // 舊替身流程留下的紀錄（#2208）
  old: "；這一次用的是舊的低頻分數，不能跟總分比",
};
const TRY_SCALE_NOTE = "快篩是換上去先算一次的粗篩；" +
  "快篩排前面的幾個再重調空腔，換不換是拿重調後跟這一輪現狀（起點配置重調後）比、要好過改善門檻才換。" +
  "表裡「比現狀」有重調的拿重調後比；沒進重調的只能拿快篩比，標「（快篩）」。";
function score(value) { return value === null || value === undefined ? "—" : value.toFixed(4); }
function signed(value) { return `${value >= 0 ? "+" : ""}${value.toFixed(4)}`; }
function showTemplateTries(rounds, names, namesNote, ruler) {
  const box = byId("job-template-tries");
  box.hidden = !rounds.length;
  if (!rounds.length) { box.replaceChildren(); return; }
  const place = (surface) => { const {wall, zone} = surfaceParts(surface); return `${(names || WALLS)[wall] || wall}「${zoneText(zone)}」`; };
  const lines = [];
  for (const round of rounds) {
    const fixed = round.tries.filter((item) => item.fixed);
    if (!fixed.length) continue;
    const tried = fixed.map((item) => `${place(item.surface)}整塊換成「${item.label}」快篩 ${score(item.value)}` +
      (item.retuned !== null ? `、重調後 ${score(item.retuned)}` : "") + (item.chosen ? "（換上了）" : "（沒選）")).join("；");
    lines.push(el("p", {class: "tried-fixed", text: `換樣板第 ${round.round} 輪試過固定材料：${tried}；這一輪現狀 ${score(round.baseline)}。`}));
  }
  const tables = rounds.map((round) => {
    const outcome = round.accepted ? "換上了一個候選" : (round.stop_reason ? `都沒換：${round.stop_reason}` : "都沒換");
    if (!round.tries.length) {
      return el("p", {text: `第 ${round.round} 輪沒開` + (round.stop_reason ? `：${round.stop_reason}` : "")});
    }
    const head = el("tr", {}, ...["牆／區", "換成", "快篩合分", "重調後", "比現狀", "結果"].map((text) => el("th", {text})));
    const body = el("tbody", {}, ...round.tries.map((item) => {
      const value = item.retuned !== null ? item.retuned : item.value;
      return el("tr", {class: item.fixed ? "tried-fixed-row" : null},
        el("td", {text: place(item.surface)}), el("td", {text: item.label}), el("td", {text: score(item.value)}),
        el("td", {text: item.retuned !== null ? score(item.retuned) : "沒進重調"}),
        el("td", {text: round.baseline === null ? "—" : signed(value - round.baseline) + (item.retuned !== null ? "" : "（快篩）")}),
        el("td", {text: item.chosen ? "換上了" : "沒選"}));
    }));
    return el("div", {}, el("p", {text: `第 ${round.round} 輪：現狀 ${score(round.baseline)}；${outcome}`}),
      el("table", {}, el("thead", {}, head), body));
  });
  const named = namesNote ? [el("p", {class: "notice names-note", text: namesNote})] : [];
  box.replaceChildren(el("h3", {text: "換樣板試過什麼"}), ...named, ...lines, el("p", {class: "hint", text: `合分越小越好${TRY_RULER_NOTES[ruler] || ""}。${TRY_SCALE_NOTE}`}),
    el("details", {}, el("summary", {text: "每一輪全部候選的合分"}), ...tables));
}

function showJobNotes(notes, reference) {
  const box = byId("job-notes");
  const list = box.querySelector("ul");
  box.hidden = !notes.length && !reference;
  let note = byId("job-reference");
  const words = reference ? JSON.stringify([reference.sentence, reference.why_label, reference.why]) : null;
  if (note && note.dataset.words !== words) { note.remove(); note = null; }
  if (reference && !note) {
    note = referenceNote("li", "job-reference", reference);
    note.dataset.words = words;
    list.prepend(note);
  }
  for (const line of [...list.children]) if (line !== note) line.remove();
  list.append(...notes.map((text) => el("li", {text: plainWords(text)})));
}

function showJob(job, detail) {
  if (byId("job-block").dataset.state && byId("job-block").dataset.state !== `${job.job_id}:${job.state}`) say("job-message", "");
  byId("job-block").dataset.state = `${job.job_id}:${job.state}`;
  byId("job-block").dataset.shown = job.job_id;
  byId("job-title").textContent = `這一次：${job.scheme_id}（${job.start_from ? `${whereText(job)}，` : ""}開始 ${when(job.created_at)}）`;
  shownJob = {id: job.job_id, view: job, detail};
  const old = job.read_only ? oldWords(job) : null, kept = judgeJob(job), bad = old ? old.sign === "bad" : kept.bad;
  byId("job-head").replaceChildren(...(bad ? [crossIcon()] : []), old ? old.text : recordWords(kept));
  byId("job-head").className = bad ? "bad-word" : "";
  byId("job-facts").replaceChildren(...[["房間", job.scheme_id], ["開始", dayWords(job.created_at)], ["花了", spentWords(job) || "還沒記"],
    ...(job.start_from ? [["用哪個算", whereText(job)]] : [])].flatMap(([term, value]) => [el("dt", {text: term}), el("dd", {text: value})]));
  paintJobWords();
  showJobNotes(detail ? detail.notes : [], detail ? detail.reference_only : null);
  showJobDepths(job.plan, job.wall_names);
  const adopted = detail ? detail.adopted : null;
  showTemplateTries(detail ? (detail.template_tries || []) : [], job.wall_names, detail ? detail.template_names_note : null,
    detail ? (job.read_only && detail.template_ruler === "current" ? "estimated" : detail.template_ruler) : null);
  showWall();
  const adoptedLine = byId("job-adopted");
  adoptedLine.hidden = !adopted;
  if (adopted) {
    const words = RUN_WORDS[adopted.run_status] || adopted.run_status;
    adoptedLine.replaceChildren(`已放進 04，存成「${adopted.scheme_id}」，${words}。`,
      adopted.run_error ? el("span", {class: "bad-word", text: ` ${plainWords(adopted.run_error)}`}) : "",
      " ", el("a", {href: adopted.result_url, id: "result-link", text: "看結果（每一塊貼了什麼、改善多少）"}));
  }
  byId("job-steps").replaceChildren(...job.steps.map((step, index) => el("div", {},
    el("h4", {text: `第 ${index + 1} 步：${{start: "開始", resume: "接著跑", endpoint: "計算完整數據"}[step.kind]}（${when(step.launched_at)}）`}),
    el("pre", {text: [step.error, ...step.log_tail].filter(Boolean).join("\n")}))));
  paintPage();
  showLog();
}

// 頁底那一顆送的是畫它的那一次（id），不是送出那一刻選著的那一次；選著的那一次畫面還沒換好就先不送。
function shownIsSelected(id) {
  if (!jobLost(id) && (id !== selectedJob || (shownJob && shownJob.id === id && !shownJob.failed))) return true;
  say("job-message", "這一次還沒讀到，等畫面換好再按", true);
  return false;
}

// 同一筆又送了一個動作（頁底與並排卡片算同一筆）、或換看別的紀錄，之前那一個就作廢：不再重讀，也不再寫那一句（#2182）。
const sendTurns = new Map();
function newTurn(id) {
  const turn = (sendTurns.get(id) ?? 0) + 1;
  sendTurns.set(id, turn);
  jobFacts.set(id, {...jobFacts.get(id), problem: ""});
  return () => sendTurns.get(id) !== turn;  // 作廢了沒
}
// here：右欄還是送出時那一筆，或已經點進這一次；問過才停的那一趟沿用第一次按的那一份，不照問完時選著的那一筆重認。
async function sendJob(id, path, waiting, done, stopFor = "", from = null) {
  if (!id || sendingJob || !shownIsSelected(id)) return;
  const stale = newTurn(id), looking = selectedJob, since = selectionSeq;
  const here = from ?? (() => selectedJob === id || (selectedJob === looking && selectionSeq === since));
  sendingJob = id;
  if (here()) say("job-message", waiting);
  paintFoot();
  const reply = await api(path + window.finishSteps.agreed(stopFor), {}, "job-message", here);
  sendingJob = null;
  if (reply.body.stop_asks) {  // 會丟掉算到一半的那一段：先問，還沒停（#2137）
    say("job-message", "");
    paintFoot();
    if (here() && !stale() && await window.finishSteps.askStop(reply.body.stop_asks)) await sendJob(id, path, waiting, done, reply.body.stop_for, here);
    return;
  }
  if (!reply.ok && reply.body.cannot_resume) {  // 清單是更新之前的：先照這個回覆換成現在的樣子，再重讀一次
    ++stateEpoch;
    const now = (job) => (job?.job_id === id ? window.finishSteps.refusedWith(job, reply.body) : job);
    knownJobs = knownJobs.map(now);
    if (shownJob?.id === id && shownJob.view) shownJob = {...shownJob, view: now(shownJob.view)};
    say("job-message", "");
    paintPage(); showPair();
    if (id === selectedJob) await refreshJob();
    refreshJobs();
    return;
  }
  if (!reply.ok) {
    // 問的那一步已經結束：先換成現在的樣子再講，不然下一次輪詢看到狀態變了就把話清掉。這一趟被輪詢搶先、還沒換上去就再讀一次（#2182）。
    if (stale() && here()) say("job-message", "");  // 等回覆時同一筆又從並排卡片送了一個：「送出中…」收掉，原因不寫
    const picked = selectionSeq, outdated = () => stale() || picked !== selectionSeq;
    while (stopFor && id === selectedJob && !outdated() && !(await refreshJob())) { /* 再讀 */ }
    if (outdated()) { paintFoot(); return; }
    if (here()) say("job-message", errorText(reply), true);
    if (id !== selectedJob) jobFacts.set(id, {...jobFacts.get(id), problem: errorText(reply)});  // 沒選著那一次時右欄沒有那一句的位置，寫在頁底
    paintFoot();
    return;
  }
  ++stateEpoch;
  ++busyEpoch;
  if (here()) say("job-message", typeof done === "function" ? done(reply.body) : done);
  if (id === selectedJob) await refreshJob();
  else jobFacts.delete(id);
  refreshJobs();
}

function jobAction(action, id = selectedJob) {
  return sendJob(id, `/api/gradient/jobs/${id}/${action}`, "送出中…",
    {stop: window.finishSteps.stopSaid, resume: "接著跑了。", endpoint: "開始計算完整數據了。"}[action]);
}

function adopt(id = selectedJob) {
  return sendJob(id, `/api/gradient/runs/${id}/adopt`, "正在放進 04 結果…", "放好了，正在整理結果；好了按「看結果」。");
}

async function poll() {
  if (polling) { pollAgain = true; return; }
  polling = true;
  try {
    do {
      pollAgain = false;
      await refreshJobs();
      if (selectedJob) await refreshJob();
      rereadLost();
    } while (pollAgain);
  } finally {
    polling = false;
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  if (!returnToJob || restoredJobScheme) linkToInput(returnToJob ? restoredJobScheme : schemeId);
  byId("device").addEventListener("change", showCards);
  for (const type of ["input", "change"]) for (const id of ["form-block", "card"]) byId(id).addEventListener(type, markStale);
  if (!schemeId && selectedJob) { look.runs = true; look.all = true; }  // 只帶了哪一次、沒說哪一間：直接看那一筆紀錄
  paintPage();
  await refreshJobs();
  await loadSchemes();
  await poll();
  setInterval(poll, POLL_MS);
});
