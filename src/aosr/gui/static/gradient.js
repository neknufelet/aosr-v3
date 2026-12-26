"use strict";
// 最佳化材料頁（#1082 段 1-6b、#1742；#2110 起跟 03 同一個固定骨架）：先核對這一間要最佳化哪幾區、會開哪幾份 → 開始（缺資料時伺服器
// 自己先準備再接著開跑）→ 完整重算 → 放進 04 結果。右下角永遠只有一顆，照 finish_steps.js 那張表；進度、停止、紀錄都在同一頁。
// 判斷全交給伺服器（gradient_jobs、gradient_prepare、surrogate_builds、gradient_follow）；這裡只把選項排成請求、照實顯示。
// 所有 POST 都帶 content-type: application/json，沒有內容就送 {}（網頁中介層不收別的）。

const POLL_MS = 5000;
const SLOW_MS = 15000;
// 牆名先用座標名，讀到方案後換成伺服器依喇叭與主位排的前後左右（#1134，預覽回話的 wall_names）。
const WALLS = {floor: "地板", ceiling: "天花", x0: "x 起點牆", xL: "x 終點牆", y0: "y 起點牆", yL: "y 終點牆"};
const WHOLE_WALL = "whole_wall";
const RUNNING_BUILD = new Set(["preparing", "building", "fixed_checking", "validating", "checking", "installing", "stopping"]);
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
let previewing = 0;  // 最新一筆預覽還沒回來時是它的 planSeq：每 5 秒的更新與「替身核不過」先不重問，回來採用後下一輪再比
let installsDuringPlan = null;
let surrogateFor = null;
let previewedFor = null;
// 伺服器最後一次說的整機忙碌（一跑代號或服務名）。
let machineBusy = null;
// 兩張卡以上才有（#2080）：{count, busy: [每張卡要開會被誰擋]}；選了卡就照那張卡的忙碌，沒選照整機。
// 看過兩張卡之後就一直留著：查服務清單失敗、或一時數不到卡的那幾次不清掉使用者選的卡（#2081）。
let gpuCards = null;
// 最後一次預覽時每張卡的忙碌：變了就重新預覽，畫面寫的「哪張卡從哪種材料開始」才跟按下去一樣。
let previewCards = null;
let surrogateDefaults = null;
let busyProblem = null;
let budgetHeldByBuild = false;
// 使用者自己在兩格預算裡打過字（#1082 段 2-9）：重讀預設時不蓋掉；建模結束放回預設時一起清掉。
let budgetTyped = false;
// 伺服器端的自動準備狀態（#1742）與已看過的建模狀態（避免舊回覆倒轉狀態或重複觸發預覽）。
let activePrepare = null;
let shownPrepareKey = null;
const seenPrepareStates = new Map();
const seenBuildStates = new Map();
const refusedRefreshed = new Set();
const refusedRefreshing = new Set();
const refusedTriedCycle = new Map();
let pollCycle = 0;
let jobsReqSeq = 0;
let stateEpoch = 0;
let busyEpoch = 0;
let knownJobs = [];
let knownBuilds = [];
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

// 伺服器與命令列的用詞換成畫面上的用詞；「看出錯紀錄」裡的原文不經過這一支。
const WORDS_OF_PAGE = [["第三階段搜尋", "最佳化材料"], ["梯度搜尋", "最佳化材料"], ["開始挑材料", "開始最佳化材料"], ["挑材料", "最佳化材料"], ["程式挑", "最佳化材料"],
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
async function api(path, body = undefined, messageId = null, wanted = () => true) {
  const options = body === undefined ? {} :
    {method: "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body)};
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
  if (activePrepare && activePrepare.state === "preparing" &&
      (busy === activePrepare.build_id || busy === `aosr-gradient-surrogate-${activePrepare.build_id}`)) {
    return {text: `「${activePrepare.scheme_id}」正在先準備資料`,
      short: `${where(activePrepare.scheme_id)}正在先準備資料`};
  }
  const build = knownBuilds.find((item) => item.unit === busy || item.build_id === busy);
  if (build) return {text: `「${build.scheme_id}」正在先準備資料（${plainWords(build.state_text)}）`,
    short: `${where(build.scheme_id)}正在先準備資料・${plainWords(brief(build.state_text))}`};
  if (busy.startsWith("aosr-gradient-surrogate-")) return {text: "別處的先準備資料", short: "別處正在先準備資料"};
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

// 選了第幾張卡（#2080）：只在伺服器說有兩張卡以上、而且用顯卡算時算數；「自動」與其他情況是 null。
function chosenCard() {
  const value = byId("gpu-index").value;
  return gpuCards && value !== "auto" && byId("device").value === "gpu" ? Number(value) : null;
}

// 「自動」（#2081）：兩張卡以上、用顯卡算、沒指定哪一張。
function autoCards() {
  return Boolean(gpuCards) && byId("device").value === "gpu" && byId("gpu-index").value === "auto";
}

function freeCards() {
  return gpuCards ? gpuCards.busy.map((who, card) => (who ? null : card)).filter((card) => card !== null) : [];
}

// 這一份要先建替身：建的時候要整台空著，選哪張卡都一樣（#2081）。
function mustBuildFirst() { return previewHolds() && !lastPreview.surrogate.found; }

// 選了卡就看那張卡會被誰擋；自動是每張都在用才擋；要先建替身、或沒有兩張卡時照整機忙碌。
function startBusy() {
  if (mustBuildFirst()) return machineBusy;
  const card = chosenCard();
  if (card !== null) return gpuCards.busy[card] || null;
  if (autoCards()) return freeCards().length ? null : machineBusy;
  return machineBusy;
}

// 自動時右欄「會開哪幾份」那一塊（#2081 預覽）：兩張空卡各從哪裡開始；只剩一張空卡或沒有第 2 個起點就講只跑一份在哪張卡。
function materialName(id) {
  return id === "none" ? "不貼" : materialLabel(id).replace(/（.*）$/, "");
}

function startsText(families) { return namesText(families.filter((id) => id !== null).map(materialName)); }

function showTwoRuns() {
  const line = byId("two-runs-line");
  const auto = previewHolds() ? lastPreview.auto : null;
  const show = autoCards() && Boolean(auto) && !startBusy() && !ownPreparing();
  line.hidden = !show;
  // 選了一張卡、或只有一張卡：只開一份，也講清楚從哪裡開始。
  const one = byId("one-run-line"), family = byId("family"), card = chosenCard();
  one.hidden = show || autoCards() || !previewHolds() || !family.value;
  one.textContent = one.hidden ? "" : `只開一份：${card === null ? "" : `卡 ${card + 1} `}從 ${materialName(family.value)} 開始`;
  if (!show) return;
  if (auto.runs.length < 2) {
    const only = auto.runs[0];
    line.replaceChildren(el("span", {class: "grow", text: `${auto.why || ""}，` +
      (only ? `只跑一份：卡 ${only.card + 1} 從 ${startsText(only.start)} 開始` : "不用再開")}));
    return;
  }
  const [first, second] = auto.runs.map((run) => run.start);
  const same = second.filter((id, index) => id !== null && id === first[index]).length;
  line.replaceChildren(el("span", {class: "grow", text: runsLine(auto.runs) + (same ? `（${same} 區兩張一樣）` : "")}));
}

// 會開哪幾份：哪張卡、從哪種材料開始。
function runsLine(runs) { return runs.map((run) => `卡 ${run.card + 1} 從 ${startsText(run.start)}`).join("、") + " 開始"; }

// 兩張卡以上才出現「用哪張卡」；選項照卡數排，已選的留著（卡數變少時選的那張不見了就回到自動）。
// 這一次沒有卡的資料而之前有：選項與選的卡都留著，忙碌照整機算（不猜哪張空著），開跑時伺服器會再數一次卡。
function showCards(info) {
  gpuCards = info || (gpuCards ? {...gpuCards, busy: gpuCards.busy.map(() => machineBusy)} : null);
  const pick = byId("gpu-index");
  byId("gpu-index-field").hidden = !gpuCards;
  if (!gpuCards) { pick.value = "auto"; return; }
  const texts = ["自動"];
  for (let card = 0; card < gpuCards.count; card++) texts.push(gpuCards.busy[card] ? `卡 ${card + 1}（在用）` : `卡 ${card + 1}`);
  pick.disabled = byId("device").value !== "gpu";
  // 每次輪詢都會叫到：字沒變就不重建，免得人正在拉選單時被關掉。
  if ([...pick.options].map((option) => option.textContent).join("\n") === texts.join("\n")) return;
  const kept = pick.value;
  pick.replaceChildren(...texts.map((text, index) => el("option", {value: index ? String(index - 1) : "auto", text})));
  pick.value = kept !== "auto" && Number(kept) < gpuCards.count ? kept : "auto";
}

// 機器在忙是狀態、不是錯：一般顏色、一小行；忙的正是這份方案在搜尋就收起按鈕，先準備中則留著停用按鈕與下一行進度。
function showBusy(busy) {
  const line = byId("busy-line");
  line.hidden = !busy && !busyProblem;
  line.className = busy || !busyProblem ? "status-line" : "notice";
  startFoot.busy = Boolean(busy);
  if (!busy) { line.replaceChildren(...(busyProblem ? [busyProblem] : [])); return; }
  const who = busyWho(busy);
  const waits = mustBuildFirst();
  line.replaceChildren(el("span", {class: "dot", "aria-hidden": "true"}),
    el("span", {class: "grow", text: waits ? `這份要先準備，得等整台空著（${who.short}）` : who.short}));
  if (who.job) line.append(el("button", {type: "button", class: "quiet", id: "busy-open", text: "看那一次",
    on: {click: () => openRecords(who.job)}}));
  // 兩張卡、要開的被擋而另一張空著（#2080）：一鍵改用空著的那張。
  const free = gpuCards && !waits && byId("device").value === "gpu" ? gpuCards.busy.indexOf(null) : -1;
  if (free >= 0) line.append(el("button", {type: "button", class: "quiet", id: "busy-free-card", text: `改用卡 ${free + 1}`,
    on: {click: () => { byId("gpu-index").value = String(free); markStale(); }}}));
}

function errorText(reply) {
  if (reply.status === 409 && reply.body.needs === "surrogate") return plainWords(reply.body.error) || "這份切法需要先準備資料";
  if (reply.status === 409 && reply.body.busy) return busyText(reply.body);
  return plainWords(reply.body.error) || `失敗（狀態 ${reply.status}）`;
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

async function loadSchemes() {
  const reply = await api("/api/schemes");
  if (!reply.ok) { say("connection", `讀不到房間清單：${errorText(reply)}`, true); return; }
  const pick = byId("scheme-pick");
  const prompt = schemeId ? [] : [el("option", {value: "", text: "選一間…"})];
  pick.replaceChildren(...prompt, ...reply.body.schemes.map((name) => el("option", {value: name, text: name})));
  window.aosrRunning?.().then((running) => {
    for (const option of pick.options) {
      if (!option.value) continue;
      option.textContent = running && running.scheme === option.value ? `${option.value}　· 正在${plainWords(running.doing)}` : option.value;
    }
  });
  if (schemeId && reply.body.schemes.includes(schemeId)) pick.value = schemeId;
  say("connection", reply.body.schemes.length ? "" : "還沒有存好的房間；先開一間，到 03 把要最佳化材料的區選好。");
  if (schemeId && reply.body.schemes.includes(schemeId)) { await readPlan(); return; }
  byId("run-options").open = true;  // 還沒說是哪一間：把「哪一間」那一格露出來
  byId("plan-wait").textContent = schemeId ? `找不到「${schemeId}」這一間，在右邊選一間。` : "在右邊選一間。";
}

function request() {
  const value = {family: byId("family").value || null, mount: byId("mount").value, device: byId("device").value};
  const card = chosenCard();
  if (card !== null) value.gpu_index = card;
  const steps = byId("max-steps").value.trim();
  if (steps !== "") value.max_steps = Number(steps);
  const batch = byId("frequency-batch").value.trim();
  if (batch !== "") value.frequency_batch = Number(batch);
  return value;
}

// 畫面上的預覽還算不算數：是現在這份方案、這一次讀出來的才算。
function previewHolds() {
  return previewedRequest !== null && Boolean(lastPreview) && previewedFor !== null &&
    previewedFor.scheme === schemeId && previewedFor.seq === planSeq;
}

function loadPlan() {
  const pick = byId("scheme-pick");
  const name = pick.value;
  if (!name) { pick.value = schemeId || ""; return false; }
  ++selectionSeq;
  hideRepeat();
  if (name !== schemeId) {
    budgetTyped = false;
    shownPrepareKey = null;
  }
  schemeId = name;
  returnToJob = false;
  linkToInput(schemeId);
  const query = new URLSearchParams({scheme: schemeId});
  if (selectedJob) {
    query.set("job", selectedJob);
    query.set("returnTo", "scheme");
  }
  history.replaceState(null, "", `/gradient?${query}`);
  return readPlan();
}

function markDefault(id, value) {
  for (const option of byId(id).options) {
    option.textContent = option.textContent.replace(/（預設）$/, "") + (option.value === value ? "（預設）" : "");
  }
}

let planTrouble = false;
async function readPlan() {
  if (!schemeId) return false;
  const seq = ++planSeq;
  clearTimeout(previewTimer);
  for (const id of PLAN_BLOCKS) byId(id).hidden = true;
  byId("prepare-failure-block").hidden = true;
  surrogateFor = null;
  surrogateDefaults = null;
  releaseBudget();
  if (!budgetTyped) {
    byId("max-full-solves").value = "";
    byId("stop-residual").value = "";
  }
  showZoneCard(null);
  say("form-message", "");
  restoreStartMessage();
  refreshStart();
  planTrouble = false;
  byId("plan-wait").textContent = "正在讀這一間…";
  say("scheme-message", "");
  paintPage();
  const installedSlots = new Set();
  installsDuringPlan = installedSlots;
  const bEpoch = busyEpoch;
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(schemeId)}/plan`, {}, "scheme-message", () => seq === planSeq);
  if (seq !== planSeq) return false;
  installsDuringPlan = null;
  if (!reply.ok) {
    planTrouble = true;
    say("scheme-message", `這一間還不能最佳化材料：${errorText(reply)}`, true);
    byId("plan-wait").textContent = "圖還畫不出來，原因在右邊。";
    byId("run-options").open = true;
    paintPage();
    return false;
  }
  for (const id of PLAN_BLOCKS) byId(id).hidden = false;
  say("scheme-message", "");
  Object.assign(WALLS, reply.body.wall_names);
  defaults = reply.body.defaults;
  byId("max-steps").value = defaults.max_steps;
  byId("family").replaceChildren(...defaults.families.map((id) => el("option", {value: id, text: (reply.body.labels || {})[id] || id})));
  byId("family").value = defaults.family;
  byId("mount").value = defaults.mount;
  byId("device").value = defaults.device;
  byId("gpu-index").value = "auto";
  markDefault("mount", defaults.mount);
  markDefault("device", defaults.device);
  byId("frequency-batch").value = "";
  showPreview(reply.body, request(), bEpoch);
  loadSurrogateDefaults(seq);
  if (activePrepare) applyPrepare(activePrepare);
  const surrogate = reply.body.surrogate;
  if (!surrogate.found && installedSlots.has(surrogate.slot)) preview();
  return true;
}

// 進階裡的「完整解預算」「停止殘差」預設值照 surrogate/plan 回的 defaults；有改才送。
async function loadSurrogateDefaults(seq) {
  const target = schemeId;
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(target)}/surrogate/plan`, {replace: false});
  if (target !== schemeId || seq !== planSeq || !reply.ok) return;
  surrogateFor = {scheme: target, seq};
  surrogateDefaults = reply.body.defaults;
  if (!budgetTyped && !budgetHeldByBuild) {
    byId("max-full-solves").value = surrogateDefaults.max_full_solves;
    byId("stop-residual").value = surrogateDefaults.stop_residual;
  }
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

// ---- 3. 預覽與自動準備 ----

async function preview() {
  if (!previewHolds()) return false;
  clearTimeout(previewTimer);  // 排著要送的就是這一筆
  const body = request();
  const read = previewing = planSeq, seq = ++previewSeq, bEpoch = busyEpoch;
  const wanted = () => read === planSeq && seq === previewSeq;
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(schemeId)}/plan`, body, "form-message", wanted);
  if (seq === previewSeq) previewing = 0;
  if (!wanted()) return false;
  if (!reply.ok) { say("form-message", errorText(reply), true); return false; }
  say("form-message", "");
  showPreview(reply.body, body, bEpoch);
  markStale();
  return true;
}

let afterInstall = {};  // 哪一份替身裝好、裝好後送的預覽從第幾筆起、哪一輪更新看到的
// 替身裝好、接續有結果，兩處都要重問：裝好後送的還沒回來，或同一輪剛答完，就用它；裝好之前送的不算。
function previewInstalled(buildId) {
  if (afterInstall.buildId !== buildId) afterInstall = {buildId, seq: previewSeq + 1, cycle: pollCycle};
  if (previewSeq < afterInstall.seq || !(previewing === planSeq || (afterInstall.cycle === pollCycle && lastPreview.surrogate.found))) preview();
}

function ownPreparing() {
  if (activePrepare && activePrepare.state === "preparing" && activePrepare.scheme_id === schemeId) return activePrepare;
  return null;
}

function prepareNotice(prep = activePrepare) {
  if (!prep || prep.scheme_id !== schemeId) return null;
  if (prep.state === "stale") return plainWords(prep.message) || "資料準備好了，但 03 在準備時改過，看過再按一次";
  if (prep.state === "failed" || prep.state === "interrupted") return plainWords(prep.message) || "先準備資料沒做成，沒有開跑";
  return null;
}

function restoreStartMessage() {
  const notice = prepareNotice();
  if (notice) say("start-message", notice, true);
  else say("start-message", "");
}

function holdBudgetForPrepare(prep) {
  const given = prep.request || {};
  const used = prep.progress || {};
  const solves = given.max_full_solves ?? used.max_full_solves ?? (surrogateDefaults ? surrogateDefaults.max_full_solves : null);
  const residual = given.stop_residual ?? used.stop_residual ?? (surrogateDefaults ? surrogateDefaults.stop_residual : null);
  if (solves !== null) byId("max-full-solves").value = solves;
  if (residual !== null) byId("stop-residual").value = residual;
  byId("max-full-solves").disabled = true;
  byId("stop-residual").disabled = true;
  budgetHeldByBuild = true;
}

function releaseBudget() {
  if (!budgetHeldByBuild) return;
  if (surrogateDefaults) {
    byId("max-full-solves").value = surrogateDefaults.max_full_solves;
    byId("stop-residual").value = surrogateDefaults.stop_residual;
  }
  budgetTyped = false;
  byId("max-full-solves").disabled = false;
  byId("stop-residual").disabled = false;
  budgetHeldByBuild = false;
}

function updateHints() {
  const ownPrep = ownPreparing();
  if (!previewHolds() || ownPrep) {
    byId("prepare-hint").hidden = true;
    byId("rebuild-note").hidden = true;
    showStartReason(false);
    return;
  }
  const surrogate = lastPreview.surrogate;
  const needsRebuild = !surrogate.found && (Boolean(surrogate.needs_rebuild) || (surrogate.missing || []).length === 0);
  byId("prepare-hint").hidden = surrogate.found || needsRebuild;
  byId("rebuild-note").hidden = !needsRebuild;
  showStartReason(!surrogate.found);
}

// 「看原因」那張卡（#2010，surrogate_reason.js）：開始之前要先建或重建計算資料時，在那一句底下給按鈕，點開分開寫已知原因、
// 還不確定的、開始後會做什麼。字由伺服器給；同一份方案、同一次預覽只問一次，晚到的照代號丟掉。
// 預覽說要重建、卡上卻判可以沿用（上一次開始時被准用閘門拒收、材料跟建的時候對不上，只有開始時才核得出），照預覽講要重建。
let reasonAsked = null, reasonCard = null;
const GATE_REFUSED_WORDS = "上一次開始時這份計算資料沒通過檢查，或材料跟建的時候對不上";
function showStartReason(needed) {
  const box = byId("start-reason");
  if (!box || !window.surrogateReason) return;
  if (!needed) { box.replaceChildren(); return; }
  const key = `${schemeId}\n${previewedRequest}`;
  if (reasonAsked !== key) {
    reasonAsked = key; reasonCard = null;
    window.surrogateReason.ask({scheme_id: schemeId}).then(told => {
      // 那張卡上的句子是伺服器給的，用語照這一頁的換；狀態代號不動。
      const card = told && {...told, line: plainWords(told.line), known: (told.known || []).map(plainWords), unsure: (told.unsure || []).map(plainWords), next: plainWords(told.next)};
      if (reasonAsked !== key) return;
      reasonCard = card;
      updateHints();
    });
  }
  if (!reasonCard) { box.replaceChildren(); return; }
  const rebuild = Boolean(lastPreview?.surrogate?.needs_rebuild);
  const card = rebuild && reasonCard.state !== "rebuild"
    ? {...reasonCard, state: "rebuild", known: [GATE_REFUSED_WORDS]} : reasonCard.state === "reuse" ? null : reasonCard;
  box.replaceChildren(...(card ? [window.surrogateReason.line(card, "start-reason-line", {withText: false})] : []));
}

function showPrepareProgress(prep) {
  const line = byId("prepare-progress");
  line.hidden = !prep;
  if (!prep) { line.replaceChildren(); return; }
  const text = plainWords(prep.progress_text) || "先準備資料中";
  line.replaceChildren(el("span", {class: "dot", "aria-hidden": "true"}), el("span", {class: "grow", text}));
}

function showPrepareFailure(prep) {
  const show = Boolean(prep && prep.scheme_id === schemeId && prep.state === "failed" && prep.build_state !== "stopped");
  byId("prepare-failure-block").hidden = !show;
  if (!show) return;
  byId("prepare-failure-reason").textContent = plainWords(prep.message) || "先準備資料沒做成，沒有開跑";
  byId("prepare-log").textContent = (prep.log_tail || []).join("\n");
}

function refreshStart() {
  const ownPrep = ownPreparing();
  const busy = startBusy();
  const blocked = Boolean(busy) || Boolean(busyProblem) || Boolean(ownPrep);
  byId("gpu-index").disabled = byId("device").value !== "gpu";
  showPrepareProgress(ownPrep);
  showBusy(ownPrep ? null : busy);
  showTwoRuns();
  if (ownPrep) holdBudgetForPrepare(ownPrep); else releaseBudget();
  updateHints();
  if (!previewHolds()) { startFoot.off = true; paintPage(); return; }
  const stale = JSON.stringify(request()) !== previewedRequest;
  const nothing = autoCards() && Boolean(lastPreview.auto) && !lastPreview.auto.runs.length;  // 同樣的正在跑、沒有別的起點
  // 沒有準備好的資料也能按「開始最佳化材料」，只在別的在算、正在先準備或預覽過期時灰。
  startFoot.off = stale || blocked || nothing;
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
  previewCards = JSON.stringify(data.gpu_cards || null);
  if (bEpoch === busyEpoch) { machineBusy = data.busy || null; showCards(data.gpu_cards); }
  restoreStartMessage();
  if (byId("plan-reference")) byId("plan-reference").remove();
  if (data.reference_only) byId("scheme-message").after(referenceNote("div", "plan-reference", data.reference_only));
  drawMap();
  byId("plan-arguments").textContent = data.arguments.join(" ");
  refreshStart();
}

function applyPrepare(prep) {
  if (!prep) {
    activePrepare = null;
    showPrepareFailure(null);
    refreshStart();
    return;
  }
  const previous = seenPrepareStates.has(prep.build_id) ? seenPrepareStates.get(prep.build_id) : null;
  // 同一筆準備已經結束：較早送出、晚到的準備中回覆不准倒轉回去鎖預算。
  if (previous !== null && previous !== "preparing" && prep.state === "preparing") return;
  // 已有較新的準備紀錄：更早那一份的晚到回覆不蓋掉它。
  if (activePrepare && activePrepare.build_id !== prep.build_id &&
      (prep.created_at || 0) < (activePrepare.created_at || 0)) return;
  seenPrepareStates.set(prep.build_id, prep.state);
  activePrepare = prep;
  showPrepareFailure(prep);
  refreshStart();
  if (prep.state === "preparing") {
    if (prep.scheme_id === schemeId && previous !== "preparing") shownPrepareKey = null;
    return;
  }
  if (prep.scheme_id !== schemeId) return;
  const key = `${prep.build_id}:${prep.state}`;
  if (shownPrepareKey === key) return;
  shownPrepareKey = key;
  if (prep.state === "started" && prep.job_id) {
    if (previous === "preparing") {
      selectJob(prep.job_id, prep.scheme_id);
      if (previewHolds() && !lastPreview.surrogate.found) previewInstalled(prep.build_id);
    }
    return;
  }
  if (prep.state === "stale") {
    const message = prepareNotice(prep);
    say("start-message", message, true);
    if (previous === "preparing" && previewHolds()) previewInstalled(prep.build_id);  // 回來時原因照樣留著（restoreStartMessage）
    return;
  }
  if (prep.state === "failed" || prep.state === "interrupted") {
    say("start-message", prepareNotice(prep), true);
  }
}

async function stopPrepare(buildId) {
  const target = buildId || (activePrepare && activePrepare.build_id) || "";
  ++stateEpoch;
  const reply = await api("/api/gradient/prepare/stop", {build_id: target}, "start-message");
  if (!reply.ok) {
    say("start-message", errorText(reply), true);
    refreshJobs();
    return;
  }
  ++stateEpoch;
  ++busyEpoch;
  if (reply.body.prepare) applyPrepare(reply.body.prepare);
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
  // 還沒開始才有「會開哪幾份」那一塊；先準備資料也在這裡看進度；準備好的資料核不過時，要重新準備也寫在這裡。
  const refused = viewOf(at)?.state === "surrogate_refused" && viewOf(at).scheme_id === schemeId;
  byId("start-block").hidden = runs || planTrouble || !previewHolds() || !(refused || ["none", "prepare"].includes(seen.where));
  byId("job-block").hidden = !selectedJob;
  // 沒點進紀錄也看得到算到哪（#2137）；點進那一筆、或兩份並排時，那邊自己有這幾句。
  const now = !runs && !selectedJob && at && !pairOf(at).length ? viewOf(at)?.search_now?.lines || [] : [];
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

// 這一次會不會被別的在算擋住：接著跑照它原來那張卡，完整重算要整台空著。
function blockedBy(job) {
  const other = (busy) => Boolean(busy) && busy !== job.job_id && !String(busy).includes(job.job_id);
  const card = cardOf(job);
  if (gpuCards && job.actions?.resume && card !== null) return other(gpuCards.busy[card]);
  return other(machineBusy);
}
function judgeJob(job) {
  const facts = jobFacts.get(job.job_id);
  return window.finishSteps.judge({listing: "ok", job, detail: facts?.detail ?? null, detailState: facts?.state ?? "wait", busy: blockedBy(job)});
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
    return ["waiting", "passed"].includes(carry?.state) && viewOf(carry.follow) ? carry.follow : selectedJob;
  }
  const [newest] = hereJobs();
  if (!newest) return null;
  const members = pairOf(newest.job_id), better = betterOf(members);
  const job = viewOf(newest.carry?.follow) || members.find((item) => judgeJob(item).kind === "running") || members.find((item) => item.job_id === better) || window.finishSteps.partnerOf(newest, members) || newest;
  return settled(job) ? null : job.job_id;
}
function listPrepare(at) {
  const prep = activePrepare;
  if (!prep || prep.scheme_id !== schemeId || prep.created_at <= (skipped.get(schemeId) ?? -Infinity)) return null;
  const job = at && viewOf(at);
  return prep.state === "preparing" || !job || prep.created_at > job.created_at ? prep : null;
}
// 還沒開始：幾區要做、按不下去時講原因。
function readySeen(prep) {
  const count = previewHolds() ? window.zoneMapItems(lastPreview.zone_map ?? {faces: []}).filter((item) => item.kind === "search").length : null;
  const seen = window.finishSteps.judge({listing: "ok", prepare: null, job: null, count});
  const failed = prep && ["failed", "interrupted"].includes(prep.state) && prep.build_state !== "stopped";
  const base = failed ? {...window.finishSteps.judge({listing: "ok", prepare: prep, count}), button: seen.button} : seen;
  const busy = startBusy(), who = busy ? busyWho(busy).short : "";
  const head = failed ? base.head : planTrouble ? "這一間還不能最佳化材料" : count === null ? (schemeId ? "讀取中…" : "先選一間") :
    count === 0 && lastPreview.zone_map ? "沒有要最佳化材料的地方" : lastPreview.zone_map && !earlierHere() ? seen.head : `${count || ""} 區要最佳化材料`.trim();
  const note = failed ? base.note : planTrouble ? "原因在右邊。" : count === null ? "" : busyProblem ? "一時查不到機器忙不忙，等一下再按。" :
    busy ? `${who}，做完才能開始。` : base.note;
  return {...base, head, note, where: "none", button: {...seen.button, disabled: startFoot.off || startFoot.sending === schemeId}};
}
function footSeen() {
  if (look.runs) {
    if (!selectedJob) return {where: "record", kind: "none", head: byId("job-list").querySelector("tr") ? "點一筆看內容" : "還沒有最佳化過的紀錄", note: "", steps: null,
      button: {act: "map", text: "回去最佳化材料", disabled: false}};
    return jobSeen(selectedJob);
  }
  if (listingState === "wait") return {...window.finishSteps.judge({listing: "wait"}), where: "job"};
  const at = followed(), prep = listPrepare(at);
  if (prep?.state === "preparing") return {...window.finishSteps.judge({listing: "ok", prepare: prep}), where: "prepare", stop: Boolean(prep.can_stop), build: prep.build_id};
  if (at && !prep) return jobSeen(at);
  if (listingState === "failed" && !previewHolds()) return {...window.finishSteps.judge({listing: "failed"}), where: "job"};
  return readySeen(prep);
}
function jobSeen(id) {
  // 跟並排的卡片看同一個記錄，不等細節回來（#2125）；沒選著的那一次讀不到，清單上的舊樣子也不拿來給人按。
  const lost = jobLost(id) || (id === selectedJob && shownJob?.failed);
  const job = lost ? null : viewOf(id), facts = jobFacts.get(id);
  if (!job) return {...window.finishSteps.judge({listing: lost ? "failed" : "wait"}), where: "job", job: id};
  const seen = judgeJob(job), going = seen.pending && facts?.edited === true && !seen.bad && !job.cannot_resume;
  const problem = job.cannot_resume ? "" : facts?.problem;  // 接不起來的那一次不說「再按一次」
  const note = sendingJob === id ? "送出中…" : problem ? `${problem}　可以再按一次。` :
    going && !seen.running ? `03 後來改過，這次照當時的貼法收尾。${blockedBy(job) ? seen.note : ""}` : seen.note;
  // 兩份一起開的：下一步接的是哪一份要講明。
  const pair = pairOf(id), which = pair.length && seen.button && !seen.button.disabled && !seen.running ? `${cardText(cardOf(job))}${betterOf(pair) === id ? "（較好的那份）" : ""}：` : "";
  const back = seen.button?.act === "zones" && sendingJob !== id && !problem ? "　核對完回來就能重新開始。" : "";
  const wall = seen.kind === "done" ? wallWords(id) : "";
  return {...seen, note: `${which}${wall}${note}${back}`, where: "job", sending: sendingJob === id, trouble: Boolean(problem) && sendingJob !== id};
}
const OLD_IDS = {start: "start", resume: "job-resume", endpoint: "job-endpoint", adopt: "job-adopt"};
function paintFoot() {
  const seen = footSeen(), home = byId("plan-foot");
  const owner = viewOf(seen.job)?.scheme_id || schemeId;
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
    const card = paired ? cardOf(viewOf(seen.job)) : null;
    stop.id = seen.build ? "stop-prepare" : paired ? "foot-stop" : "job-stop";
    stop.textContent = card === null ? "停止" : `停止${cardText(card)}`;
    stop.onclick = () => (seen.build ? stopPrepare(seen.build) : jobAction("stop", seen.job));
  }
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
  const box = byId("job-failures"), log = box.hidden ? byId("job-log") : box.querySelector("details");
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

// ---- 另開一次：先問，預設留著這次；按了也只是回到開始前那一頁，看過「會開哪幾份」才按開始 ----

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
  if (activePrepare?.scheme_id === schemeId && activePrepare.state !== "preparing") times.push(activePrepare.created_at || 0);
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
  const here = groupRows(knownJobs.filter((job) => job.scheme_id === schemeId)).length, every = groupRows(knownJobs).length, box = byId("runs-filter");
  const mark = `${here}/${every}/${look.all}/${schemeId}`;
  if (box.dataset.mark === mark) return;
  box.dataset.mark = mark;
  const held = box.contains(document.activeElement) ? document.activeElement.id : "";
  const one = (id, text, all) => el("button", {type: "button", id, text, "aria-pressed": String(look.all === all), disabled: !all && !schemeId, on: {click: () => {
    look.all = all;
    const listed = recordJobs();
    if (!listed.some((job) => job.job_id === selectedJob)) { if (listed.length) selectJob(listed.at(-1).job_id, listed.at(-1).scheme_id); else if (selectedJob) forgetJob(); }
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
let recordsMark = "";
function drawRecords() {
  const rows = arrangeRecords(groupRows(recordJobs()).map((members) => ({members, seen: members.map(judgeJob)})));
  const box = byId("job-list"), mark = JSON.stringify([look.all, selectedJob, rows.map(({key, rows: list}) => [key, list.map((row) => [row.members.map((job) => job.job_id), row.words, row.time, row.spent])])]);
  if (mark === recordsMark && box.firstChild) return;
  recordsMark = mark;
  const held = box.contains(document.activeElement) ? document.activeElement.closest("tr")?.dataset.job : null;
  if (!rows.length) { box.replaceChildren(el("p", {class: "zv-need", text: look.all ? "還沒有最佳化過的紀錄。" : "這一間還沒有最佳化過的紀錄。"})); return; }
  box.replaceChildren(...rows.map(({key, title, rows: list}) => el("table", {"data-group": key}, el("caption", {text: title}), el("tbody", {}, ...list.map((row) => {
    const chosen = row.members.find((job) => job.job_id === selectedJob), job = chosen || row.members[row.lead];
    const open = () => selectJob(job.job_id, job.scheme_id);
    return el("tr", {"data-job": job.job_id, class: chosen ? "selected" : null, on: {click: open}},
      el("td", {class: `g-sign${key === "bad" ? " bad-word" : ""}`}, window.finishSteps.icon({wait: "wait", running: "run", stop: "stop", done: "done", bad: "bad"}[key] || "wait")),
      el("td", {}, el("button", {type: "button", class: "g-row", "aria-current": chosen ? "true" : null, on: {click: (event) => { event.stopPropagation(); open(); }}},
        ...row.words.map(({text, bad}) => el("span", {class: bad ? "block bad-word" : "block", text})))),
      ...(look.all ? [el("td", {text: job.scheme_id})] : []),
      el("td", {text: row.time}), el("td", {text: row.spent}));
  })))));
  if (held) box.querySelector(`tr[data-job="${CSS.escape(held)}"] button`)?.focus({preventScroll: true});
}

// ---- 4. 開跑（沒有準備好的資料時伺服器自己先準備再接著開跑） ----

function startPayload(repeat, seen) {
  const body = {...JSON.parse(previewedRequest), prepare: true, repeat, ...(autoCards() ? {auto_cards: true} : {}), ...(byId("carry-on").checked ? {carry_on: true} : {}),
    ...(seen ? {seen} : {})};
  // 預算兩格只有跟這一份的預設值不同時才送；若預設還沒回來但使用者已先打字，仍要照送（#1742 審查 A7）。
  const haveDefaults = Boolean(surrogateFor && surrogateFor.scheme === schemeId && surrogateFor.seq === planSeq && surrogateDefaults);
  if (haveDefaults || budgetTyped) {
    const solves = byId("max-full-solves").value.trim();
    if (solves !== "" && (!haveDefaults || Number(solves) !== surrogateDefaults.max_full_solves)) {
      body.max_full_solves = Number(solves);
    }
    const residual = byId("stop-residual").value.trim();
    if (residual !== "" && (!haveDefaults || Number(residual) !== surrogateDefaults.stop_residual)) {
      body.stop_residual = Number(residual);
    }
  }
  return body;
}

// repeat：同樣的搜尋跑過了怎麼辦（ask 先問、new 只跑沒跑過的、all 照樣再跑）；seen：畫面列給人看的那幾份——提醒那一格的，
// 或自動分卡時「開始」上面那一行的。伺服器這一刻分到的不一樣就不開、照現在的再問（#2097）；讀不到會開哪幾份就不送。
async function start(repeat = "ask", seen = null) {
  hideRepeat();
  if (!previewHolds() || JSON.stringify(request()) !== previewedRequest) { markStale(); return; }
  const target = schemeId, seq = selectionSeq, plan = planSeq;
  const listed = () => lastPreview.auto?.runs?.length ? lastPreview.auto.runs : null;
  if (autoCards() && !(seen ||= listed())) {
    if (await preview()) say("start-message", listed() ? "會開的剛列出來，這次沒有開跑；看過再按一次" :
      "還讀不到會開在哪張卡，這次沒有開跑；等一下再按一次，還是一樣就重新整理這一頁", true);
    return;
  }
  const wanted = () => target === schemeId && seq === selectionSeq;
  ++stateEpoch;
  say("start-message", "正在開跑…");
  startFoot.sending = target;
  paintFoot();
  const version = lastPreview.input_version;
  const checked = version ? `?checked=${encodeURIComponent(version)}` : "";
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(target)}/start${checked}`, startPayload(repeat, seen), "start-message", wanted);
  if (startFoot.sending === target) startFoot.sending = null;
  paintFoot();  // 等回覆時換了別間：那一間的開始鈕也要跟著恢復，不等下一次更新
  if (!reply.ok) {
    if (target !== schemeId) return;
    refreshStart();
    if (plan !== planSeq) return;
    if (reply.body.repeat) {
      say("start-message", "");
      askRepeat(reply.body.error, reply.body.repeat);
      if (seen) preview();  // 空著的卡可能變了：上面那一列也照現在的重列，兩處不各說各話
      return;
    }
    say("start-message", errorText(reply), true);
    if (reply.status === 409 && reply.body.needs !== "surrogate") {
      const shown = selectionSeq;
      await preview();
      if (plan === planSeq && shown === selectionSeq) say("start-message", errorText(reply), true);
    }
    return;
  }
  ++stateEpoch;
  ++busyEpoch;
  if (reply.body.preparing) {
    if (reply.body.build) {
      knownBuilds = [reply.body.build, ...knownBuilds.filter((b) => b.build_id !== reply.body.build.build_id)];
      seenBuildStates.set(reply.body.build.build_id, reply.body.build.state);
      machineBusy = reply.body.build.unit || machineBusy;
      if (gpuCards) gpuCards = {...gpuCards, busy: gpuCards.busy.map(() => machineBusy)};  // 建替身佔每一張卡
    }
    if (target === schemeId) say("start-message", "");
    applyPrepare(reply.body.prepare);
    return;
  }
  if (!wanted()) { refreshJobs(); return; }
  say("start-message", "");
  selectJob(reply.body.job_id, reply.body.scheme_id);
}

// ---- 清單與這一跑 ----

function triggerRefusedPreview(jobId) {
  if (!previewHolds() || !lastPreview.surrogate.found || previewing === planSeq) return;
  if (refusedRefreshed.has(jobId) || refusedRefreshing.has(jobId)) return;
  if (polling && refusedTriedCycle.get(jobId) === pollCycle) return;
  if (polling) refusedTriedCycle.set(jobId, pollCycle);
  refusedRefreshing.add(jobId);
  preview().then((ok) => {
    refusedRefreshing.delete(jobId);
    if (ok) {
      refusedRefreshed.add(jobId);
      refusedTriedCycle.delete(jobId);
    }
  });
}

function maybeRefreshRefusedPreview(jobs) {
  if (!previewHolds() || !lastPreview.surrogate.found) return;
  const refused = jobs.find((job) => job.scheme_id === schemeId && job.state === "surrogate_refused"
    && !refusedRefreshed.has(job.job_id) && !refusedRefreshing.has(job.job_id));
  if (!refused) return;
  triggerRefusedPreview(refused.job_id);
}

async function refreshJobs() {
  const epoch = stateEpoch;
  const req = ++jobsReqSeq;
  const reply = await api("/api/gradient/jobs");
  if (req !== jobsReqSeq || epoch !== stateEpoch) return;
  if (!reply.ok) {
    say("connection", `讀不到紀錄清單：${errorText(reply)}`, true);
    if ((listingMisses += 1) >= 2 || listingState !== "ok") listingState = "failed";
    paintFoot();
    return;
  }
  say("connection", "");
  listingState = "ok"; listingMisses = 0;
  const jobs = reply.body.jobs;
  knownJobs = jobs;
  rememberJobOwner(jobOwner(selectedJob));
  machineBusy = reply.body.busy || null;
  busyProblem = reply.body.busy_problem || null;
  const cardPicked = byId("gpu-index").value;
  if (!busyProblem) showCards(reply.body.gpu_cards);
  ++busyEpoch;
  if ("prepare" in reply.body) applyPrepare(reply.body.prepare);
  else refreshStart();
  if (openAnew) { openAnew = false; startOver(); }
  maybeRefreshRefusedPreview(jobs);
  if (byId("gpu-index").value !== cardPicked) markStale();
  else if (previewHolds() && previewing !== planSeq && reply.body.gpu_cards && JSON.stringify(reply.body.gpu_cards) !== previewCards) preview();
  showPair();
  askFacts();
  paintPage();
  drawRecords();
}

function jobOwner(jobId) {
  return knownJobs.find((job) => job.job_id === jobId)?.scheme_id || null;
}

function rememberJobOwner(owner) {
  if (!returnToJob || !owner) return;
  linkToInput(owner);
  const url = new URL(window.location.href);
  if (url.searchParams.get("jobScheme") === owner) return;
  url.searchParams.set("jobScheme", owner);
  history.replaceState(null, "", url);
}

const JOB_PANELS = ["job-failures", "job-notes", "job-depths", "job-template-tries", "job-verdict", "job-adopted", "job-endpoint-note"];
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
    shownJob = {id: job, failed: true};
    byId("job-head").textContent = "還沒取得進度";
    say("job-state", `讀不到這一次：${errorText(view)}`, true);
    if (!backLink.hasAttribute("href")) linkToInput(jobOwner(job) || schemeId);
    paintPage();
    return true;
  }
  jobFacts.set(job, {...jobFacts.get(job), state: detail.ok ? "ok" : "failed", detail: detail.ok ? detail.body : null, at: Date.now(), edited: view.body.edited_since ?? null});
  showJob(view.body, detail.ok ? detail.body : null, detail.ok ? null : errorText(detail));
  askWall(job);
  return true;
}

const FAILED_STATES = ["failed", "surrogate_refused", "endpoint_failed", "endpoint_blocked"];
const MEMORY_MARKS = ["RESOURCE_EXHAUSTED", "Out of memory", "out of memory", "MemoryError"];
const MEMORY_SUMMARY = "記憶體不夠，沒算成。";
const SEARCH_MEMORY_HINT = "可在「進階設定」把「每批頻點」填小再開一次。";
function failureSummary(raw, state) {
  if (MEMORY_MARKS.some((mark) => raw.some((line) => line.includes(mark)))) {
    return state === "failed" ? `${MEMORY_SUMMARY}${SEARCH_MEMORY_HINT}` : MEMORY_SUMMARY;
  }
  const first = raw[0] || "";
  if (first && first.length <= 160 && /[\u4e00-\u9fff]/.test(first) && !/[{}=]/.test(first)) return plainWords(first);
  return "計算途中出錯，沒算成。";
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
  const lines = job.start_from ? [`${cardText(cardOf(job))}，${startLine(job.start_from)}`] : [];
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
    lines.push(`第一段步數上限：${job.max_steps} 步（帳本還沒開始寫）`);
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
    if (!now) lines.push(`狀態檔最後更新：${when(progress.updated_at)}`);  // 有上一次算完的時間就看那一句
  }
  if (job.progress_note) lines.push(plainWords(job.progress_note));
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
  current: "，算法跟結果頁的總分一樣，只是用快速模型估，會差一點",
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

function showJob(job, detail, detailError) {
  if (byId("job-block").dataset.state && byId("job-block").dataset.state !== `${job.job_id}:${job.state}`) say("job-message", "");
  byId("job-block").dataset.state = `${job.job_id}:${job.state}`;
  byId("job-block").dataset.shown = job.job_id;
  if (job.scheme_id === schemeId && job.state === "surrogate_refused") {
    triggerRefusedPreview(job.job_id);
  }
  byId("job-title").textContent = `這一次：${job.scheme_id}（${job.start_from ? `${cardText(cardOf(job))}，` : ""}${job.job_id.slice(0, 8)}，開始 ${when(job.created_at)}）`;
  shownJob = {id: job.job_id, view: job};
  const kept = judgeJob(job), bad = kept.bad;
  byId("job-head").replaceChildren(...(bad ? [crossIcon()] : []), recordWords(kept));
  byId("job-head").className = bad ? "bad-word" : "";
  byId("job-facts").replaceChildren(...[["房間", job.scheme_id], ["開始", dayWords(job.created_at)], ["花了", spentWords(job) || "還沒記"],
    ...(job.start_from ? [["哪張卡", cardText(cardOf(job))]] : [])].flatMap(([term, value]) => [el("dt", {text: term}), el("dd", {text: value})]));
  byId("job-state").textContent = plainWords(job.state_text);
  byId("job-state").className = "";
  const lines = progressLines(job, detail);
  if (detailError) lines.push(`進度細節讀不到：${detailError}`);
  byId("job-progress").replaceChildren(...lines.map((text) => el("li", {text})));
  showJobNotes(detail ? detail.notes : [], detail ? detail.reference_only : null);
  showJobDepths(job.plan, job.wall_names);
  const lastStep = job.steps[job.steps.length - 1];
  const failures = [...(detail ? detail.failures : [])];
  if (job.state === "endpoint_blocked") failures.unshift(job.state_text);
  if (lastStep && lastStep.error) failures.unshift(`開服務那一層：${lastStep.error}`);
  const failed = FAILED_STATES.includes(job.state);
  if (failed && job.progress && job.progress.state === "failed" && job.progress.message) failures.unshift(job.progress.message);
  if (failed && lastStep) failures.push(...lastStep.log_tail);
  const raw = [...new Set(failures)];
  byId("job-failures").hidden = !raw.length;
  byId("job-failure-summary").textContent = raw.length ? failureSummary(raw, job.state) : "";
  byId("job-failures").querySelector("pre").textContent = raw.join("\n");
  const adopted = detail ? detail.adopted : null;
  byId("job-endpoint-note").hidden = !job.endpoint;
  byId("job-endpoint-note").textContent = job.endpoint ? plainWords(job.endpoint.baseline_note) : "";
  showTemplateTries(detail ? (detail.template_tries || []) : [], job.wall_names, detail ? detail.template_names_note : null, detail ? detail.template_ruler : null);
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
    el("h4", {text: `第 ${index + 1} 步：${{start: "開始", resume: "接著跑", endpoint: "計算完整數據"}[step.kind]}（${when(step.launched_at)}）` +
      (step.exit_code === null || step.exit_code === undefined ? "" : `，離開碼 ${step.exit_code}`)}),
    el("pre", {text: step.log_tail.join("\n")}))));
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

async function refreshBuilds() {
  const reply = await api("/api/gradient/surrogates");
  if (!reply.ok) return;
  knownBuilds = reply.body.builds;
  for (const build of knownBuilds) {
    const before = seenBuildStates.has(build.build_id) ? seenBuildStates.get(build.build_id) : null;
    if (before !== null && !RUNNING_BUILD.has(before) && RUNNING_BUILD.has(build.state)) continue;
    seenBuildStates.set(build.build_id, build.state);
    if (build.state === "installed" && RUNNING_BUILD.has(before)) {
      installsDuringPlan?.add(build.slot);
      if (previewHolds() && !lastPreview.surrogate.found && lastPreview.surrogate.slot === build.slot) previewInstalled(build.build_id);
    }
  }
}

async function poll() {
  if (polling) { pollAgain = true; return; }
  polling = true;
  try {
    do {
      pollAgain = false;
      ++pollCycle;
      await refreshBuilds();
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
  byId("scheme-pick").addEventListener("change", loadPlan);
  for (const id of ["form-block", "gpu-index-field"]) for (const type of ["input", "change"]) byId(id).addEventListener(type, markStale);
  for (const id of ["max-full-solves", "stop-residual"]) byId(id).addEventListener("input", () => { budgetTyped = true; });
  if (!schemeId && selectedJob) { look.runs = true; look.all = true; }  // 只帶了哪一次、沒說哪一間：直接看那一筆紀錄
  paintPage();
  await refreshBuilds();
  await refreshJobs();
  await loadSchemes();
  await poll();
  setInterval(poll, POLL_MS);
});
