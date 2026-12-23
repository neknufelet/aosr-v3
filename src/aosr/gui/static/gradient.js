"use strict";
// 第三階段搜尋頁（#1082 段 1-6b、#1742 左欄收乾淨）：選方案 → 開始挑材料（缺替身時伺服器自動先準備並接續開跑）→
// 進度、停止、接續、終點 → 存成方案算結果頁。
// 判斷全交給伺服器（gradient_jobs、gradient_prepare、surrogate_builds、gradient_follow）；這裡只把選項排成請求、照實顯示。
// 所有 POST 都帶 content-type: application/json，沒有內容就送 {}（網頁中介層不收別的）。

const POLL_MS = 5000;
const SLOW_MS = 15000;
// 牆名先用座標名，讀到方案後換成伺服器依喇叭與主位排的前後左右（#1134，預覽回話的 wall_names）。
const WALLS = {floor: "地板", ceiling: "天花", x0: "x 起點牆", xL: "x 終點牆", y0: "y 起點牆", yL: "y 終點牆"};
const WHOLE_WALL = "whole_wall";
const RUNNING_BUILD = new Set(["preparing", "building", "fixed_checking", "validating", "checking", "installing", "stopping"]);
const PLAN_BLOCKS = ["form-block", "plan-block", "start-block"];
const RUN_WORDS = {running: "一般計算中", done: "一般計算做完了", failed: "一般計算失敗", stopped: "一般計算已停止",
  interrupted: "一般計算中斷", unknown: "一般計算狀態讀不到"};

const byId = (id) => document.getElementById(id);
const params = new URLSearchParams(window.location.search);
let schemeId = params.get("scheme");
let selectedJob = params.get("job");
// 按「看這一跑」時記下工作所屬的方案，重整後不用等工作詳情回來就能點返回。
const restoredJobScheme = selectedJob && params.get("jobScheme");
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
    if (wanted()) say(messageId, "還在等伺服器回應（可能在等開跑鎖：別的網頁正在開一跑）…");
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

// 左欄那一行只留狀態本身，括號裡的細節在這一跑那一塊。
function brief(text) { return String(text).replace(/（[^（）]*）$/, ""); }

// 忙碌時伺服器只給代號（一跑的代號，或別處開的服務名）：照清單翻成白話，不把英文服務代號印上畫面。
function busyWho(busy) {
  const job = knownJobs.find((item) => item.job_id === busy);
  const where = (owner) => owner === schemeId ? "" : `「${owner}」`;
  if (job) return {text: `方案「${job.scheme_id}」的第三階段搜尋（${job.state_text}）`, job: job.job_id,
    short: `${where(job.scheme_id)}正在跑・${brief(job.state_text)}`};
  if (activePrepare && activePrepare.state === "preparing" &&
      (busy === activePrepare.build_id || busy === `aosr-gradient-surrogate-${activePrepare.build_id}`)) {
    return {text: `方案「${activePrepare.scheme_id}」正在先準備`,
      short: `${where(activePrepare.scheme_id)}正在先準備`};
  }
  const build = knownBuilds.find((item) => item.unit === busy || item.build_id === busy);
  if (build) return {text: `方案「${build.scheme_id}」正在先準備（${build.state_text}）`,
    short: `${where(build.scheme_id)}正在先準備・${brief(build.state_text)}`};
  if (busy.startsWith("aosr-gradient-surrogate-")) return {text: "別處的建替身", short: "別處正在建替身"};
  if (busy.startsWith("aosr-gradient-")) return {text: "別處的挑材料", short: "別處正在挑材料"};
  if (busy.startsWith("aosr-search-")) return {text: "網頁開的擺位搜尋", short: "喇叭座位搜尋正在跑"};
  if (busy.startsWith("搜尋 ")) return {text: "命令列開的擺位搜尋（資料夾正被計算行程拿著）", short: "命令列的擺位搜尋正在跑"};
  return {text: "別處的計算", short: "別處的計算正在跑"};
}

function busyText(body) {
  if (!body.busy) return body.error;
  if (body.busy_text) return body.busy_text;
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

// 自動時按鈕上方那一行（#2081 預覽）：兩張空卡各從哪裡開始；只剩一張空卡或沒有第 2 個起點就講只跑一份在哪張卡。
function materialName(id) {
  return id === "none" ? "不貼" : materialLabel(id).replace(/（.*）$/, "");
}

function startsText(families) { return namesText(families.filter((id) => id !== null).map(materialName)); }

function showTwoRuns() {
  const line = byId("two-runs-line");
  const auto = previewHolds() ? lastPreview.auto : null;
  const show = autoCards() && Boolean(auto) && !startBusy() && !ownPreparing();
  line.hidden = !show;
  if (!show) return;
  if (auto.runs.length < 2) {
    const only = auto.runs[0];
    line.replaceChildren(el("span", {class: "grow", text: `${auto.why || ""}，` +
      (only ? `只跑一份：卡 ${only.card + 1} 從 ${startsText(only.start)} 開始` : "不用再開")}));
    return;
  }
  const [one, two] = auto.runs.map((run) => run.start);
  const same = two.filter((id, index) => id !== null && id === one[index]).length;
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
  byId("start").hidden = Boolean(busy);
  if (!busy) { line.replaceChildren(...(busyProblem ? [busyProblem] : [])); return; }
  const who = busyWho(busy);
  const waits = mustBuildFirst();
  line.replaceChildren(el("span", {class: "dot", "aria-hidden": "true"}),
    el("span", {class: "grow", text: waits ? `這份要先準備，得等整台空著（${who.short}）` : who.short}));
  if (who.job) line.append(el("button", {type: "button", class: "quiet", id: "busy-open", text: "看那一跑",
    on: {click: () => selectJob(who.job)}}));
  // 兩張卡、要開的被擋而另一張空著（#2080）：一鍵改用空著的那張（選卡那一格收在「進階」裡，不點開看不到）。
  const free = gpuCards && !waits && byId("device").value === "gpu" ? gpuCards.busy.indexOf(null) : -1;
  if (free >= 0) line.append(el("button", {type: "button", class: "quiet", id: "busy-free-card", text: `改用卡 ${free + 1}`,
    on: {click: () => { byId("gpu-index").value = String(free); markStale(); }}}));
}

function errorText(reply) {
  if (reply.status === 409 && reply.body.needs === "surrogate") return reply.body.error || "這份切法需要先準備模型";
  if (reply.status === 409 && reply.body.busy) return busyText(reply.body);
  return reply.body.error || `失敗（狀態 ${reply.status}）`;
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
  byId("back-to-input").href = name ? `/?scheme=${encodeURIComponent(name)}` : "/";
}

async function loadSchemes() {
  const reply = await api("/api/schemes");
  if (!reply.ok) { say("connection", `讀不到方案清單：${errorText(reply)}`, true); return; }
  const pick = byId("scheme-pick");
  const prompt = schemeId ? [] : [el("option", {value: "", text: "選一份方案…"})];
  pick.replaceChildren(...prompt, ...reply.body.schemes.map((name) => el("option", {value: name, text: name})));
  window.aosrRunning?.().then((running) => {
    for (const option of pick.options) {
      if (!option.value) continue;
      option.textContent = running && running.scheme === option.value ? `${option.value}　· 正在${running.doing}` : option.value;
    }
  });
  if (schemeId && reply.body.schemes.includes(schemeId)) pick.value = schemeId;
  say("connection", reply.body.schemes.length ? "" : "還沒有存好的方案；先在方案輸入頁存一份、在立面圖把要搜尋的區設成「交給搜尋」。");
  if (schemeId && reply.body.schemes.includes(schemeId)) await readPlan();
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
  say("scheme-message", "正在讀這份方案的開跑選項…");
  const installedSlots = new Set();
  installsDuringPlan = installedSlots;
  const bEpoch = busyEpoch;
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(schemeId)}/plan`, {}, "scheme-message", () => seq === planSeq);
  if (seq !== planSeq) return false;
  installsDuringPlan = null;
  if (!reply.ok) { say("scheme-message", `這份方案開不了第三階段搜尋：${errorText(reply)}`, true); return false; }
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

const DEPTH_SOURCES = {zone: "這一塊", wall: "這面牆", room: "房間預設", request: "這一跑另填"};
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
  if (prep.state === "stale") return prep.message || "準備好了，但方案在準備時改過，看過再按一次";
  if (prep.state === "failed" || prep.state === "interrupted") return prep.message || "準備失敗，沒有開跑";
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
    window.surrogateReason.ask({scheme_id: schemeId}).then(card => {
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
  const text = prep.progress_text || "先準備中";
  line.replaceChildren(el("span", {class: "dot", "aria-hidden": "true"}), el("span", {class: "grow", text}));
  if (prep.can_stop) {
    const targetBuildId = prep.build_id;
    line.append(el("button", {type: "button", class: "danger", id: "stop-prepare", text: "停止",
      on: {click: () => stopPrepare(targetBuildId)}}));
  }
}

function showPrepareFailure(prep) {
  const show = Boolean(prep && prep.scheme_id === schemeId && prep.state === "failed" && prep.build_state !== "stopped");
  byId("prepare-failure-block").hidden = !show;
  if (!show) return;
  byId("prepare-failure-reason").textContent = prep.message || "準備失敗，沒有開跑";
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
  if (!previewHolds()) { byId("start").disabled = true; return; }
  const stale = JSON.stringify(request()) !== previewedRequest;
  const nothing = autoCards() && Boolean(lastPreview.auto) && !lastPreview.auto.runs.length;  // 同樣的正在跑、沒有別的起點
  // 沒有替身也能按「開始挑材料」，只在別的在算、正在先準備或預覽過期時灰。
  byId("start").disabled = stale || blocked || nothing;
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
  const plan = data.plan;
  const shown = data.zone_map ? window.zoneMapItems(data.zone_map).map((item) => item.mode) :
    plan.modes.map((mode) => ({keep_original: "keep"}[mode] || mode));
  const count = (mode) => shown.filter((item) => item === mode).length;
  byId("plan-summary").replaceChildren(
    el("span", {class: "sum-item"}, el("i", {class: "sw search"}), `程式挑 ${count("search")} 區`),
    el("span", {class: "sum-item"}, el("i", {class: "sw fixed"}), `指定 ${count("fixed")} 區`),
    el("span", {class: "sum-item"}, el("i", {class: "sw keep"}), `初始材質 ${count("keep")} 區`));
  if (byId("plan-reference")) byId("plan-reference").remove();
  if (data.reference_only) byId("plan-summary").after(referenceNote("div", "plan-reference", data.reference_only));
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
    const message = prep.message || "準備好了，但方案在準備時改過，看過再按一次";
    say("start-message", message, true);
    if (previous === "preparing" && previewHolds()) previewInstalled(prep.build_id);  // 回來時原因照樣留著（restoreStartMessage）
    return;
  }
  if (prep.state === "failed" || prep.state === "interrupted") {
    say("start-message", prep.message || "準備失敗，沒有開跑", true);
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

// ---- 房間圖與右欄那張卡 ----

let pickedZone = null;
function drawMap() {
  const data = lastPreview && lastPreview.zone_map;
  const box = byId("plan-table");
  if (!data) { box.replaceChildren(); showZoneCard(null); return; }
  document.querySelector(".app-cols").classList.add("with-right");
  const items = window.zoneMapItems(data);
  if (!items.some((item) => item.id === pickedZone)) pickedZone = (items.find((item) => item.mode === "search") || items[0] || {}).id || null;
  const width = Math.max(box.clientWidth || 0, 520);
  box.replaceChildren(window.drawZoneMap(data, {width, selected: pickedZone, onPick: (item) => { pickedZone = item.id; drawMap(); }}));
  showZoneCard(items.find((item) => item.id === pickedZone) || null);
}

function showZoneCard(item) {
  const card = byId("zone-card");
  card.hidden = !item;
  document.querySelector(".app-cols").classList.toggle("with-right", Boolean(item));
  if (!item) return;
  const rows = [["做法", el("span", {class: `tag ${item.mode}`, text: {search: "程式挑", fixed: "指定", keep: "初始材質"}[item.mode]})]];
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
  card.replaceChildren(el("h6", {text: "這一區"}),
    el("h3", {id: "zone-card-title", text: `${item.wallName} ${item.label.numberText}`}),
    el("p", {class: "hint", text: item.label.name}), ...(section ? [el("div", {id: "zone-section"}, section)] : []), list,
    el("p", {}, el("a", {id: "zone-card-edit", href: `/?zones=${encodeURIComponent(schemeId)}`, text: "到「這間房貼什麼」改 ›"})));
}
window.addEventListener("resize", () => { if (previewHolds()) drawMap(); });

// ---- 4. 開跑（沒有替身時伺服器自己先準備並接續開跑） ----

function startPayload(repeat, seen) {
  const body = {...JSON.parse(previewedRequest), prepare: true, repeat, ...(autoCards() ? {auto_cards: true} : {}),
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
  byId("start").disabled = true;
  const version = lastPreview.input_version;
  const checked = version ? `?checked=${encodeURIComponent(version)}` : "";
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(target)}/start${checked}`, startPayload(repeat, seen), "start-message", wanted);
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
  if (!reply.ok) { say("connection", `讀不到搜尋清單：${errorText(reply)}`, true); return; }
  say("connection", "");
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
  maybeRefreshRefusedPreview(jobs);
  if (byId("gpu-index").value !== cardPicked) markStale();
  else if (previewHolds() && previewing !== planSeq && reply.body.gpu_cards && JSON.stringify(reply.body.gpu_cards) !== previewCards) preview();
  showPair();
  if (!jobs.length) { byId("job-list").replaceChildren(el("p", {text: "還沒有第三階段搜尋。"})); return; }
  const body = el("tbody");
  const LIST_BAD = ["failed", "surrogate_refused", "interrupted", "endpoint_failed", "endpoint_blocked", "unknown"];
  for (const group of groupRows(jobs)) {
    const shown = group.find((job) => job.job_id === selectedJob);
    const job = shown || group[group.length - 1];
    const missing = group.length === 1 ? job.not_opened : null;  // 另一份沒真的開始：清單也要看得出來
    const alone = group.length === 1 && !missing;
    const states = alone ? [el("td", {text: job.state_text, class: LIST_BAD.includes(job.state) ? "notice" : null})] :
      [el("td", {}, ...pairOf(job.job_id).map((item) => el("span", {class: "block" + (LIST_BAD.includes(item.state) ? " notice" : ""),
        text: `${cardText(cardOf(item))}：${item.state_text}`})),
      missing ? el("span", {class: "block notice", text: `${cardText(missing.card)}：${missingText(missing)}`}) : null)];
    body.append(el("tr", {"data-job": job.job_id, class: shown ? "selected" : null},
      el("td", {text: when(job.created_at)}), el("td", {text: job.scheme_id}), ...states,
      el("td", {}, el("button", {type: "button", text: alone ? "看這一跑" : "看這一次", on: {click: () => selectJob(job.job_id)}}))));
  }
  const head = el("tr", {}, ...["開始", "方案", "狀態", ""].map((text) => el("th", {text})));
  byId("job-list").replaceChildren(el("table", {}, el("thead", {}, head), body));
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

const JOB_BUTTONS = ["job-stop", "job-resume", "job-endpoint", "job-adopt"];
const JOB_PANELS = ["job-failures", "job-notes", "job-depths", "job-template-tries", "job-adopted", "job-endpoint-note"];
function clearJobView() {
  const block = byId("job-block");
  block.dataset.state = "";
  block.dataset.shown = "";
  byId("job-title").textContent = "這一跑";
  for (const id of [...JOB_BUTTONS, ...JOB_PANELS]) byId(id).hidden = true;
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
  refreshJob();
  refreshJobs();
}

async function refreshJob() {
  if (!selectedJob) return;
  const job = selectedJob;
  const viewRequest = api(`/api/gradient/jobs/${job}`);
  const detailRequest = api(`/api/gradient/runs/${job}/detail`);
  const view = await viewRequest;
  if (job !== selectedJob) return;
  if (view.ok) rememberJobOwner(view.body.scheme_id);
  const detail = await detailRequest;
  if (job !== selectedJob) return;
  byId("job-block").hidden = false;
  if (!view.ok) {
    clearJobView();
    say("job-state", `讀不到這一跑：${errorText(view)}`, true);
    if (!byId("back-to-input").hasAttribute("href")) linkToInput(jobOwner(job) || schemeId);
    return;
  }
  showJob(view.body, detail.ok ? detail.body : null, detail.ok ? null : errorText(detail));
}

const FAILED_STATES = ["failed", "surrogate_refused", "endpoint_failed", "endpoint_blocked"];
const MEMORY_MARKS = ["RESOURCE_EXHAUSTED", "Out of memory", "out of memory", "MemoryError"];
const MEMORY_SUMMARY = "記憶體不夠，沒算成。";
const SEARCH_MEMORY_HINT = "可在「進階」把「每批頻點」填小再開跑。";
function failureSummary(raw, state) {
  if (MEMORY_MARKS.some((mark) => raw.some((line) => line.includes(mark)))) {
    return state === "failed" ? `${MEMORY_SUMMARY}${SEARCH_MEMORY_HINT}` : MEMORY_SUMMARY;
  }
  const first = raw[0] || "";
  if (first && first.length <= 160 && /[\u4e00-\u9fff]/.test(first) && !/[{}=]/.test(first)) return first;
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
  if (detail && detail.descent_steps === 0 && job.state === "searching") {
    lines.push(`往下走（上限 ${job.max_steps} 步）：這一段整段算完才一次記帳，正在算；算完會直接跳到實際走了幾步`);
  } else if (detail && detail.descent_steps !== null && detail.descent_steps !== undefined) {
    lines.push(`往下走：${detail.descent_steps}／${job.max_steps} 步`);
  } else {
    lines.push(`往下走步數上限：${job.max_steps} 步（帳本還沒開始寫）`);
  }
  const progress = job.progress;
  if (progress) {
    lines.push(`候選輪做完 ${progress.rounds_done} 輪、累計求值 ${progress.evaluations} 次` +
      (progress.template_rounds_done ? `；換樣板做完 ${progress.template_rounds_done} 輪、求值 ${progress.template_evaluations} 次` : ""));
    if (lastValue(job) !== null) lines.push(`目前合分（越小越好）：${lastValue(job).toFixed(4)}`);
    else if (job.score && job.score.unreadable) lines.push("分數：讀不到結果");
    if (progress.stop_reason) lines.push(`停止原因：${progress.stop_reason}`);
    if (progress.message && !FAILED_STATES.includes(job.state)) lines.push(`搜尋本體的話：${progress.message}`);
    lines.push(`狀態檔最後更新：${when(progress.updated_at)}`);
  }
  if (job.progress_note) lines.push(job.progress_note);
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

const TRY_SCALE_NOTE = "合分是搜尋自己的尺（越小越好），跟結果頁的總分不是同一把尺。快篩是換上去先算一次的粗篩；" +
  "快篩排前面的幾個再重調空腔，換不換是拿重調後跟這一輪現狀（起點配置重調後）比、要好過改善門檻才換。" +
  "表裡「比現狀」有重調的拿重調後比；沒進重調的只能拿快篩比，標「（快篩）」。";
function score(value) { return value === null || value === undefined ? "—" : value.toFixed(4); }
function signed(value) { return `${value >= 0 ? "+" : ""}${value.toFixed(4)}`; }
function showTemplateTries(rounds, names, namesNote) {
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
  box.replaceChildren(el("h3", {text: "換樣板試過什麼"}), ...named, ...lines, el("p", {class: "hint", text: TRY_SCALE_NOTE}),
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
  list.append(...notes.map((text) => el("li", {text})));
}

function showJob(job, detail, detailError) {
  if (byId("job-block").dataset.state && byId("job-block").dataset.state !== `${job.job_id}:${job.state}`) say("job-message", "");
  byId("job-block").dataset.state = `${job.job_id}:${job.state}`;
  byId("job-block").dataset.shown = job.job_id;
  if (job.scheme_id === schemeId && job.state === "surrogate_refused") {
    triggerRefusedPreview(job.job_id);
  }
  byId("job-title").textContent = `這一跑：${job.scheme_id}（${job.start_from ? `${cardText(cardOf(job))}，` : ""}${job.job_id.slice(0, 8)}，開始 ${when(job.created_at)}）`;
  byId("job-state").textContent = job.state_text;
  byId("job-state").className = ["failed", "surrogate_refused", "interrupted", "endpoint_failed", "endpoint_interrupted", "endpoint_blocked"].includes(job.state) ? "notice" : "";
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
  const paired = pairOf(job.job_id).length > 0;  // 並排那一塊已經有這三顆，不放兩份
  byId("job-stop").hidden = paired || !job.actions.stop;
  byId("job-resume").hidden = paired || !job.actions.resume;
  byId("job-endpoint").hidden = paired || !job.actions.endpoint;
  const adopted = detail ? detail.adopted : null;
  byId("job-adopt").hidden = job.state !== "done" || Boolean(adopted);
  byId("job-endpoint-note").hidden = !job.endpoint;
  byId("job-endpoint-note").textContent = job.endpoint ? job.endpoint.baseline_note : "";
  showTemplateTries(detail ? (detail.template_tries || []) : [], job.wall_names, detail ? detail.template_names_note : null);
  const adoptedLine = byId("job-adopted");
  adoptedLine.hidden = !adopted;
  if (adopted) {
    const words = RUN_WORDS[adopted.run_status] || adopted.run_status;
    adoptedLine.replaceChildren(`已存成方案「${adopted.scheme_id}」，${words}。`,
      adopted.run_error ? el("span", {class: "notice", text: ` ${adopted.run_error}`}) : "",
      " ", el("a", {href: adopted.result_url, id: "result-link", text: "看結果頁（每一塊貼了什麼、改善多少）"}));
  }
  byId("job-steps").replaceChildren(...job.steps.map((step, index) => el("div", {},
    el("h4", {text: `第 ${index + 1} 步：${{start: "開跑", resume: "接續", endpoint: "終點"}[step.kind]}（${when(step.launched_at)}）` +
      (step.exit_code === null || step.exit_code === undefined ? "" : `，離開碼 ${step.exit_code}`)}),
    el("pre", {text: step.log_tail.join("\n")}))));
}

function shownIsSelected() {
  if (selectedJob && byId("job-block").dataset.shown === selectedJob) return true;
  say("job-message", "這一跑還沒讀到，等畫面換好再按", true);
  return false;
}

async function jobAction(action) {
  if (!shownIsSelected()) return;
  say("job-message", "送出中…");
  const reply = await api(`/api/gradient/jobs/${selectedJob}/${action}`, {}, "job-message");
  if (!reply.ok) { say("job-message", errorText(reply), true); return; }
  ++stateEpoch;
  ++busyEpoch;
  say("job-message", {stop: "已送出停止（下一次求值之前停）。", resume: "接續了。", endpoint: "終點開跑了。"}[action]);
  await refreshJob();
  refreshJobs();
}

async function adopt() {
  if (!shownIsSelected()) return;
  say("job-message", "正在存成方案、開一般計算…");
  const reply = await api(`/api/gradient/runs/${selectedJob}/adopt`, {}, "job-message");
  if (!reply.ok) { say("job-message", errorText(reply), true); return; }
  say("job-message", "存好了，一般計算開跑；做完點「看結果頁」。");
  await refreshJob();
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
    } while (pollAgain);
  } finally {
    polling = false;
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  if (!returnToJob || restoredJobScheme) linkToInput(returnToJob ? restoredJobScheme : schemeId);
  byId("scheme-pick").addEventListener("change", loadPlan);
  byId("start").addEventListener("click", () => start());
  byId("job-stop").addEventListener("click", () => jobAction("stop"));
  byId("job-resume").addEventListener("click", () => jobAction("resume"));
  byId("job-endpoint").addEventListener("click", () => jobAction("endpoint"));
  byId("job-adopt").addEventListener("click", adopt);
  byId("form-block").addEventListener("input", markStale);
  byId("form-block").addEventListener("change", markStale);
  for (const id of ["max-full-solves", "stop-residual"]) byId(id).addEventListener("input", () => { budgetTyped = true; });
  await refreshBuilds();
  await refreshJobs();
  await loadSchemes();
  await poll();
  setInterval(poll, POLL_MS);
});
