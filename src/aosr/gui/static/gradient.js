"use strict";
// 第三階段搜尋頁（#1082 段 1-6b）：選方案 → 開跑選項 → 預覽 → 替身（沒有就建）→ 開跑 → 進度、停止、接續、終點 → 存成方案算結果頁。
// 判斷全交給伺服器（#1093 開跑後端、#1098 建替身、本頁補的進度細節與接結果頁）；這裡只把選項排成請求、把回話照實印出來。
// 所有 POST 都帶 content-type: application/json，沒有內容就送 {}（網頁中介層不收別的）。

const POLL_MS = 5000;
const SLOW_MS = 15000;
// 牆名先用座標名，讀到方案後換成伺服器依喇叭與主位排的前後左右（#1134，預覽回話的 wall_names）。
const WALLS = {floor: "地板", ceiling: "天花", x0: "x 起點牆", xL: "x 終點牆", y0: "y 起點牆", yL: "y 終點牆"};
const WHOLE_WALL = "whole_wall";
const RUNNING_BUILD = new Set(["preparing", "building", "fixed_checking", "validating", "checking", "installing", "stopping"]);
const PLAN_BLOCKS = ["form-block", "plan-block", "surrogate-block", "start-block"];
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
// 每次明確選擇開跑方案或工作都加一，還在等回覆的開跑與重建用它辨認後來的選擇。
let selectionSeq = 0;
let defaults = null;
let lastPreview = null;
// 最後一次預覽送出的選項（JSON 字串）：開跑只送這一份；表單改過就要先重新預覽，畫面上的預覽才是真的會跑的。
let previewedRequest = null;
// 每按一次「讀這份方案的開跑選項」（含頁面開啟、從舊場次跳去重建）加一：換方案那一刻起，之前的預覽與還在路上的回覆都不算數
// （#1188 第 1 條）。每一份預覽記它是哪一份方案、第幾次讀的（previewedFor）；開跑只認跟現在對得上的那一份。
let planSeq = 0;
let previewSeq = 0;
let installsDuringPlan = null;
// 建替身那一格現在是哪一份、哪一次讀出來的（loadSurrogatePlan 落地才記）。
let surrogateFor = null;
let previewedFor = null;
// 伺服器最後一次說的整機忙碌（一跑代號或服務名）；建替身那一顆按鈕的停用要同時看它，不被建模狀態蓋掉。
let machineBusy = null;
let watchedBuild = null;
let shownBuild = null;  // 畫面上「建替身進度」那一格現在畫的是哪一份建模：停止鈕打它（Astra 補審 #1126 r2-新1）
let surrogateDefaults = null;
let busyProblem = null;
let watchedBuildState = null;
let budgetHeldByBuild = false;
// 使用者自己在兩格預算裡打過字（#1082 段 2-9）：重讀建替身選項時不拿預設值蓋掉；建模結束放回預設時一起清掉。
let budgetTyped = false;
// 這一頁看過的每一份建模（含剛按下開建、輪詢清單還沒帶到的那一份），各記上一次畫到的樣子（#1082 段 2-9）：
// 忙碌行認得是哪份方案在建；只在同一份從建模中變成「已放進格子」那一刻重新預覽一次（原本每次畫到已放進格子、
// 預覽又說沒涵蓋就再預覽，預覽又畫回同一份，幾分鐘送了六千多次）。
const seenBuilds = new Map();
let knownJobs = [];
let knownSchemes = [];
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
// 字都是伺服器定的，這裡不判斷、不寫字。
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
// ``wanted``：這一問還算不算數（換了方案就不算，#1188 第 1 條）；不算數的不寫「還在等」——它的回覆會被丟掉，那一句沒人清。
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

// 左欄那一行只留狀態本身，括號裡的細節在這一跑那一塊（「開跑前核對中（匯出完整模型、核替身）」→「開跑前核對中」）。
function brief(text) { return String(text).replace(/（[^（）]*）$/, ""); }

// 忙碌時伺服器只給代號（一跑的代號，或別處開的服務名）：照清單翻成「哪份方案、在搜尋還是建替身」。
function busyWho(busy) {
  const job = knownJobs.find((item) => item.job_id === busy);
  const where = (owner) => owner === schemeId ? "" : `「${owner}」`;
  if (job) return {text: `方案「${job.scheme_id}」的第三階段搜尋（${job.state_text}）`, job: job.job_id,
    short: `${where(job.scheme_id)}正在跑・${brief(job.state_text)}`};
  const build = [...knownBuilds, ...seenBuilds.values()].find((item) => item.unit === busy || item.build_id === busy);
  if (build) return {text: `方案「${build.scheme_id}」正在建替身（${build.state_text}）`, build: build.build_id,
    short: `${where(build.scheme_id)}正在建替身・${brief(build.state_text)}`};
  if (busy.startsWith("aosr-search-")) return {text: `網頁開的擺位搜尋（服務 ${busy}）`, short: "喇叭座位搜尋正在跑"};
  if (busy.startsWith("搜尋 ")) return {text: `命令列開的${busy}（資料夾正被計算行程拿著）`, short: `命令列的${busy}正在跑`};
  return {text: `別的資料夾或命令列開的第三階段計算（服務 ${busy}）`, short: `別處的計算正在跑（${busy}）`};
}

function busyText(body) {
  return body.busy ? `整台機器同時只跑一件：${busyWho(body.busy).text}正在算，等它做完或先停掉` : body.error;
}

// 機器在忙是狀態、不是錯（老闆 11-29「紅字不是錯誤嗎」）：一般顏色、一小行；忙的正是這份方案就只寫「正在跑」。
// 忙的時候「開始搜尋」整顆收起來（按不下去的鈕旁邊再寫「開跑了」會互相打架）。
function showBusy(busy) {
  const line = byId("busy-line");
  line.hidden = !busy && !busyProblem;
  line.className = busy || !busyProblem ? "status-line" : "notice";
  byId("start").hidden = Boolean(busy);
  if (!busy) { line.replaceChildren(...(busyProblem ? [busyProblem] : [])); return; }
  const who = busyWho(busy);
  line.replaceChildren(el("span", {class: "dot", "aria-hidden": "true"}), el("span", {class: "grow", text: who.short}));
  if (who.job) line.append(el("button", {type: "button", class: "quiet", id: "busy-open", text: "看那一跑",
    on: {click: () => selectJob(who.job)}}));
  if (who.build) line.append(el("button", {type: "button", class: "quiet", id: "busy-open", text: "看建替身進度",
    on: {click: () => {
      watchedBuild = who.build; poll();
      // 這一份有替身時「替身」那一段是收著的：先打開，不然捲過去也看不到進度與停止鈕（審查 #1374）。
      byId("surrogate-block").hidden = false;
      byId("surrogate-block").scrollIntoView();
    }}}));
}

function errorText(reply) {
  if (reply.status === 409 && reply.body.needs === "surrogate") return `${reply.body.error}（替身該放在 ${reply.body.slot}）`;
  if (reply.status === 409 && reply.body.busy) return busyText(reply.body);
  return reply.body.error || `失敗（狀態 ${reply.status}）`;
}

function duration(seconds) {
  if (seconds === null || seconds === undefined) return "還推不出來";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `約 ${minutes} 分`;
  return `約 ${Math.floor(minutes / 60)} 小時 ${minutes % 60} 分`;
}

// 整頁的時間都經過這一支、照看網頁那台電腦的時區印：伺服器給的是秒數（epoch）或帶時區的 ISO 8601 字串
// （搜尋本體寫的是世界時 +00:00）。沒寫時區的字串分不出是哪一區，照原文印、標明沒寫時區，不猜。
const ZONED = /(Z|[+-]\d\d:?\d\d)$/;
function when(value) {
  if (value === null || value === undefined || value === "") return "";
  if (typeof value === "string" && !ZONED.test(value)) return `${value}（沒寫時區）`;
  const date = typeof value === "number" ? new Date(value * 1000) : new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString("zh-TW", {hour12: false});
}

// 這一區自己的可調範圍（#1199，預覽回的 ranges：面片 → 材料代號 → 這一跑實際用的範圍，公尺；沒有一區寫範圍時沒有這一格）：
// 准用材料那一格底下一種一行「48K 玻璃棉…：棉 5～10 cm、空腔 0～15 cm」（材料沒有空腔只寫棉；寫法同分區頁清單卡）。
function centimetres(metres) { return shownNumber(Math.round(metres * 1000) / 10); }
function spanWords(pair) { return pair[0] === pair[1] ? centimetres(pair[0]) : `${centimetres(pair[0])}～${centimetres(pair[1])}`; }
function rangeLines(surface) {
  const found = ((lastPreview && lastPreview.ranges) || {})[surface] || {};
  return Object.entries(found).map(([code, used]) => el("span", {class: "range-line block", "data-family": code,
    text: `${materialLabel(code)}：${[`棉 ${spanWords(used.porous_m)} cm`, ...(used.cavity_m ? [`空腔 ${spanWords(used.cavity_m)} cm`] : [])].join("、")}`}));
}

// 代號照預覽回的材料庫顯示名印（#1119）；對不到就照印代號。代號本身看「交給搜尋命令列的參數」。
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
  knownSchemes = reply.body.schemes;
  const pick = byId("scheme-pick");
  // 沒指定哪一份就開頁（側欄直接點進來）：最上面放一個空的「選一份方案」，選哪一份都會發 change——
  // 不然只有一份時下拉顯示著它、選它卻不會讀（審查 #1374）。
  const prompt = schemeId ? [] : [el("option", {value: "", text: "選一份方案…"})];
  pick.replaceChildren(...prompt, ...reply.body.schemes.map((name) => el("option", {value: name, text: name})));
  // 正在算的那一份加字（#1735 第 5 條）：value 不動；問到了才補字，讀方案不等它（審查 #1735 第 8 條）。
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

// 主動讀開跑方案（含重建替身）才把返回目標切到這一份；開頁還原表單只走 readPlan。
function loadPlan() {
  const pick = byId("scheme-pick");
  const name = pick.value;
  if (!name) { pick.value = schemeId || ""; return false; }
  ++selectionSeq;
  // 換方案：上一份打的預算不帶過去（#1082 段 2-9），這一份照它自己的預設。
  if (name !== schemeId) budgetTyped = false;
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

// 哪一個選項是預設由伺服器給（進階參數清單，#1343），選項字不另寫一份「（預設）」。
function markDefault(id, value) {
  for (const option of byId(id).options) {
    option.textContent = option.textContent.replace(/（預設）$/, "") + (option.value === value ? "（預設）" : "");
  }
}

// 回傳這一次有沒有落地（讀到、而且等的時候沒有再換一份）；重建替身那一條路照它決定要不要往下走。
async function readPlan() {
  if (!schemeId) return false;
  // 新那份回來之前，上一份的表單、預覽、替身、「開始搜尋」都收起來：留著的話按得下去，
  // 開跑會拿新那份的代號配上一份的表單（#1188 第 1 條）。讀不到就一直收著，不退回上一份。
  const seq = ++planSeq;
  // 上一份排好還沒送的自動預覽、「原本的房間」那一格、右欄那張卡都是上一份的：一起收掉（審查 #1374）。
  clearTimeout(previewTimer);
  for (const id of [...PLAN_BLOCKS, "baseline-block"]) byId(id).hidden = true;
  // 建替身那一格也是上一份的（預算、要不要換掉舊替身）：這一份的建模選項回來（loadSurrogatePlan）才再打開
  // （Astra 補審 #1204-1：修前 /plan 先回來就看得到上一份的表單，按下去送這一份卻帶上一份的預算與 replace）。
  byId("surrogate-build-form").hidden = true;
  surrogateFor = null;
  // 上一份按建替身留下的「正在開建…」也是上一份的，不留在這一份底下。
  say("surrogate-message", "");
  // 上一份的建模在建、預算兩格被它鎖著：換方案就放開（這一份的建模選項回來會照這一份重填；Astra 補審 #1126 r1-1）。
  releaseBudget();
  showZoneCard(null);
  say("form-message", "");
  refreshStart();
  say("scheme-message", "正在讀這份方案的開跑選項…");
  const installedSlots = new Set();
  installsDuringPlan = installedSlots;
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(schemeId)}/plan`, {}, "scheme-message", () => seq === planSeq);
  // 等的時候又讀了別份（或同一份再讀一次）：畫面歸後來那一次管，這一份回覆整個丟掉。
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
  markDefault("mount", defaults.mount);
  markDefault("device", defaults.device);
  byId("frequency-batch").value = "";
  showPreview(reply.body, request());
  const surrogate = reply.body.surrogate;
  if (!surrogate.found && installedSlots.has(surrogate.slot)) preview();
  return true;
}

// 只給人看：六位有效數字、千分位，同立面圖 walls.js 的 shownNumber（這一頁不載入那一支）；送伺服器的值不經過這裡。
function shownNumber(value) {
  // 格子清空時表單回 null：照舊原樣印，不丟錯（丟錯會讓整段畫面畫不出來）。
  if (typeof value !== "number" || !Number.isFinite(value)) return String(value);
  return Number(value.toPrecision(6)).toLocaleString("en-US", {maximumFractionDigits: 20});
}

// 深度上限是哪一層擋的（#1111）：設計設定的三層取最嚴，這一跑另填的只能更嚴。
const DEPTH_SOURCES = {zone: "這一塊", wall: "這面牆", room: "房間預設", request: "這一跑另填"};
function depthText(plan, surface, mode) {
  const depth = plan.max_depths[surface];
  if (depth === undefined) return mode === "search" ? "照材料自己的限制" : "不加層";
  const source = (plan.depth_sources || {})[surface];
  return source ? `${shownNumber(depth)} 公尺（${DEPTH_SOURCES[source] || source}）` : `${shownNumber(depth)} 公尺`;
}

// ---- 3. 預覽 ----

async function preview() {
  // 排好的那一次送出時，畫面上已經不是同一份、同一次讀出來的預覽（換了方案、還在讀）：不送（審查 #1374）。
  if (!previewHolds()) return;
  const body = request();
  const read = planSeq, seq = ++previewSeq;
  const wanted = () => read === planSeq && seq === previewSeq;
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(schemeId)}/plan`, body, "form-message", wanted);
  // 換方案或另送了預覽，畫面與提示都歸後來的那一份管。
  if (!wanted()) return;
  if (!reply.ok) { say("form-message", errorText(reply), true); return; }
  say("form-message", "");
  showPreview(reply.body, body);
  // 等的時候表單又改了（例如改回原本的值，那一次沒送）：回來的是舊的那一組，再排一次（審查 #1374）。
  markStale();
}

// 「開始搜尋」與「建替身」亮不亮只由這一支決定（#1119）：開始要有預覽、選項沒改過、這份切法有替身、整台機器現在沒在算；
// 建替身要整台沒在算、看著的那一份也沒在建。忙不忙每次輪詢從清單回應重拿（搜尋、接續、終點、建替身、別處開的
// 第三階段服務都算，同伺服器開跑鎖 active_job），不靠預覽那一刻的舊值；查不到忙不忙也不准開。
function refreshStart() {
  showBusy(machineBusy);
  const blocked = Boolean(machineBusy) || Boolean(busyProblem);
  byId("build-surrogate").disabled = RUNNING_BUILD.has(watchedBuildState) || blocked;
  if (!previewHolds()) { byId("start").disabled = true; return; }
  const stale = JSON.stringify(request()) !== previewedRequest;
  byId("start").disabled = stale || !lastPreview.surrogate.found || blocked || baselineSaving;
}

// 表單改過：舊預覽不再是會跑的那一份，先停用開跑、自己重新預覽一次（沒有「預覽」鈕，老闆 11-29 嫌按鈕與字多）。
let previewTimer = null;
function markStale() {
  if (!previewHolds()) return;
  const stale = JSON.stringify(request()) !== previewedRequest;
  refreshStart();
  clearTimeout(previewTimer);
  if (stale) previewTimer = setTimeout(preview, 300);
}

function showPreview(data, sent) {
  lastPreview = data;
  previewedRequest = JSON.stringify(sent);
  previewedFor = {scheme: schemeId, seq: planSeq};
  machineBusy = data.busy || null;
  say("start-message", "");
  const plan = data.plan;
  // 結論先講（老闆 11-29「這麼多字要幹嘛」）：三種做法各幾區，算法同房間圖的顏色（指定了但沒貼東西的算初始材質）；
  // 家族、步數、背後、用哪個算收在左欄「進階」。
  const shown = data.zone_map ? window.zoneMapItems(data.zone_map).map((item) => item.mode) :
    plan.modes.map((mode) => ({keep_original: "keep"}[mode] || mode));
  const count = (mode) => shown.filter((item) => item === mode).length;
  byId("plan-summary").replaceChildren(
    el("span", {class: "sum-item"}, el("i", {class: "sw search"}), `程式挑 ${count("search")} 區`),
    el("span", {class: "sum-item"}, el("i", {class: "sw fixed"}), `指定 ${count("fixed")} 區`),
    el("span", {class: "sum-item"}, el("i", {class: "sw keep"}), `初始材質 ${count("keep")} 區`));
  if (byId("plan-reference")) byId("plan-reference").remove();
  if (data.reference_only) byId("plan-summary").after(referenceNote("div", "plan-reference", data.reference_only));
  showBaseline(data);
  drawMap();
  byId("plan-arguments").textContent = data.arguments.join(" ");
  const surrogate = data.surrogate;
  // 三件都在、但這一場的材料有替身沒訓練過的（#1082 段 2-3c）：伺服器把原因放在 message，照講、要重建。
  byId("surrogate-state").textContent = surrogate.found ? "這份切法已經有替身，可以直接開搜尋。" :
    surrogate.missing.length === 0 ? `${surrogate.message}。` :
    `這份切法還沒有替身，要先建（缺：${surrogate.missing.join("、")}）。`;
  byId("surrogate-slot").textContent = `替身放在：${surrogate.slot}`;
  byId("surrogate-state").className = surrogate.found ? "" : "notice";
  // 左欄只寫一行；沒有替身時中間「替身」那一段才打開（建替身的預算、進度在那裡）。
  byId("surrogate-line").replaceChildren(surrogate.found ? el("span", {class: "ok", text: "✓ "}) : "",
    surrogate.found ? "這份切法有替身" : surrogate.missing.length === 0 ? "替身要重建" : "還沒有替身，要先建");
  byId("surrogate-line").className = surrogate.found ? "" : "warn-line";
  byId("surrogate-block").hidden = surrogate.found && !RUNNING_BUILD.has(watchedBuildState);
  refreshStart();
  if (!surrogate.found) loadSurrogatePlan(false); else byId("surrogate-build-form").hidden = true;
}

// ---- 房間圖與右欄那張卡 ----

let pickedZone = null;
function drawMap() {
  const data = lastPreview && lastPreview.zone_map;
  const box = byId("plan-table");
  if (!data) { box.replaceChildren(); showZoneCard(null); return; }
  // 右欄先打開再量寬（量完才開右欄，圖會照沒有右欄的寬畫、字被縮小）。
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
    // 上限擋掉、放不下的那幾組照列、劃掉（審查 #1374：不能說成可用）。
    rows.push(["可用", el("span", {}, ...(item.allowed || ["全部可調材料", "不貼"]).map((word) => el("span", {class: "block", text: brief(word)})),
      ...(item.blocked || []).map((word) => el("span", {class: "block blocked", text: `${brief(word)}（放不下）`})))]);
    const surface = item.key === WHOLE_WALL ? item.wall : `${item.wall}@${item.key}`;
    const ranges = rangeLines(surface);
    if (ranges.length) rows.push(["範圍", el("span", {}, ...ranges)]);
    if (item.backing) rows.push(["背後", brief(item.backing)]);
    // 剖面圖：背後那一筆、程式能放的那一段（有最深就到最深；沒設就到准用材料最厚那一種）、最深那條虛線。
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

// ---- 原本的房間（結果頁「改善多少」的基準） ----

// 沒指又會被當成沒動的區（伺服器的 baseline_warning 有字）：一行＋下拉＋「指定」；指了只寫名字。都沒有就整段收起來。
function showBaseline(data) {
  const chosen = data.original_scheme_id || null;
  const missing = !chosen && Boolean(data.baseline_warning);
  byId("baseline-block").hidden = !chosen && !missing;
  byId("baseline-missing").hidden = !missing;
  byId("baseline-chosen").hidden = !chosen;
  byId("baseline-name").textContent = chosen || "";
  if (missing) {
    byId("baseline-missing").title = data.baseline_warning;
    fillBaselinePick(null);
  }
}

// 下拉：除了自己以外的每一份；名字是這一份開頭的那一份（hsin_hsu_v3 對 hsin_hsu_v3_zones）排第一個、標「建議」。
function fillBaselinePick(current) {
  const others = knownSchemes.filter((name) => name !== schemeId);
  const guess = others.filter((name) => schemeId.startsWith(name)).sort((a, b) => b.length - a.length)[0] || null;
  const ordered = guess ? [guess, ...others.filter((name) => name !== guess)] : others;
  byId("baseline-pick").replaceChildren(...ordered.map((name) => el("option", {value: name,
    text: name === guess ? `${name}（建議）` : name})));
  if (current) byId("baseline-pick").value = current;
  // 沒有別份方案可指：空的下拉加一顆按不下去的鈕只是雜訊，整行收掉。
  byId("baseline-pick-row").hidden = !ordered.length;
}

// 只送「原本的房間」這一格，伺服器在存檔那一把鎖裡改（不拿頁面手上那一份設計設定整份蓋回去）；存的時候「開始搜尋」按不下去，
// 等新的預覽回來才放開——開跑那一刻會照當下的設計設定拍快照（審查 #1374）。
let baselineSaving = false;
async function setBaseline() {
  const pick = byId("baseline-pick").value;
  if (!pick || !schemeId) return;
  const target = schemeId;
  baselineSaving = true;
  refreshStart();
  say("baseline-message", "正在存…");
  try {
    const reply = await api(`/api/gradient/schemes/${encodeURIComponent(target)}/baseline`, {original_scheme_id: pick}, "baseline-message");
    if (!reply.ok) { say("baseline-message", errorText(reply), true); return; }
    say("baseline-message", "");
    if (target === schemeId) await preview();
  } finally {
    baselineSaving = false;
    refreshStart();
  }
}

function changeBaseline() {
  byId("baseline-chosen").hidden = true;
  byId("baseline-missing").hidden = false;
  fillBaselinePick(lastPreview && lastPreview.original_scheme_id);
}

// ---- 4. 替身 ----

// 回傳有沒有落地：等的時候換了方案（或同一份重讀），回覆是上一份的，整個丟掉（審查 #1374：不然會在別份底下問「換掉舊替身」）。
async function loadSurrogatePlan(replace) {
  const target = schemeId, seq = planSeq, watching = watchedBuild;
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(target)}/surrogate/plan`, {replace});
  if (target !== schemeId || seq !== planSeq) return false;
  if (!reply.ok) { say("surrogate-message", `建不了替身：${errorText(reply)}`, true); return false; }
  const data = reply.body;
  surrogateFor = {scheme: target, seq};
  byId("surrogate-build-form").hidden = false;
  byId("build-surrogate").dataset.replace = String(Boolean(replace || data.exists));
  surrogateDefaults = data.defaults;
  if (!budgetTyped) {
    byId("max-full-solves").value = data.defaults.max_full_solves;
    byId("stop-residual").value = data.defaults.stop_residual;
  }
  const last = data.history[0];
  byId("surrogate-history").textContent = (last ?
    `這台機器上一次建替身花了 ${duration(last.total_seconds)}（${last.patches} 區、完整解 ${last.full_solves} 次）。` :
    "這台機器還沒建過替身，開建前推不出要多久。") + data.estimate_note;
  // 等回覆的時候這一頁開建了（或改看另一份建模）：這份回覆是開建之前讀的，裡面的「最新一份、機器忙不忙」都舊了，
  // 不拿它把畫面換回上一份建模、也不寫舊的忙碌話；畫面歸開建那一次與之後的輪詢管。
  if (watchedBuild !== watching) return true;
  machineBusy = data.busy || null;
  refreshStart();
  // 忙的正是下面畫的這一份建模：進度就在下面，不另寫一句（舊的那句也清掉，免得留著別份的話）。
  const own = data.latest && data.busy && (data.latest.unit === data.busy || data.latest.build_id === data.busy);
  if (data.busy && !own) say("surrogate-message", busyText({busy: data.busy}), true);
  else if (own) say("surrogate-message", "");
  if (data.latest) { watchedBuild = data.latest.build_id; showBuild(data.latest); }
  return true;
}

async function buildSurrogate() {
  // 表單是這一份、這一次讀出來的建模選項才送；換了方案、還在讀就不送。
  const target = schemeId;
  if (!surrogateFor || surrogateFor.scheme !== schemeId || surrogateFor.seq !== planSeq) {
    say("surrogate-message", "這份方案的建替身選項還沒讀到，等一下再按", true);
    return;
  }
  const body = {replace: byId("build-surrogate").dataset.replace === "true"};
  // 准用清單有固定材料時，建替身照開跑選項的起跑配置先核過才裝（#1082 段 2-8）。送表單上現在的那一份（#1128）：
  // 沒先按預覽、或預覽之後改過選項，也是開跑會用的這一組，不送預設、不送舊預覽。
  body.search = request();
  const solves = byId("max-full-solves").value.trim();
  if (solves !== "" && Number(solves) !== surrogateDefaults.max_full_solves) body.max_full_solves = Number(solves);
  const residual = byId("stop-residual").value.trim();
  if (residual !== "" && Number(residual) !== surrogateDefaults.stop_residual) body.stop_residual = Number(residual);
  say("surrogate-message", "正在開建…");
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(schemeId)}/surrogate`, body, "surrogate-message");
  // 回覆到之前換了方案：這一份的畫面歸後來那一次管，不拿上一份的建模鎖這一份的預算格（Astra 補審 #1126 r1-1）；
  // 那一份照樣在建，頂上「看建替身進度」看得到。同一份方案只是重讀過：建模就是這一份的，照樣接手看它、鎖預算。
  if (target !== schemeId) return;
  if (!reply.ok) { say("surrogate-message", errorText(reply), true); return; }
  say("surrogate-message", "開建了。");
  watchedBuild = reply.body.build_id;
  showBuild(reply.body);
}

// 這一份實際用的完整解上限與停止殘差（#1119）：開建時另填的照它，沒填的照建模進度檔記的那一份（命令列實際用的；
// 非長方形房間的預設跟長方體不同，#1503），進度檔還沒寫才退回這一頁的預設。建模中重開頁面也照這一份印，
// 兩格輸入在建模中換成這一份的值並鎖住；建完放回預設值，下一次開建不會悄悄沿用這一份另填的數字。
function buildBudget(build) {
  const given = build.request || {};
  const used = build.progress || {};
  const fallback = (name) => used[name] ?? (surrogateDefaults ? surrogateDefaults[name] : null);
  const solves = given.max_full_solves ?? fallback("max_full_solves");
  const residual = given.stop_residual ?? fallback("stop_residual");
  const word = (value, unit, own) => `${value === null ? "照設定檔預設" : `${value}${unit}`}（${own ? "這一份另填" : "預設"}）`;
  return {solves, residual,
    text: `完整解上限 ${word(solves, " 次", given.max_full_solves != null)}、停止殘差 ${word(residual, "", given.stop_residual != null)}`};
}
function holdBudget(build, budget) {
  const running = RUNNING_BUILD.has(build.state);
  if (running) {
    if (budget.solves !== null) byId("max-full-solves").value = budget.solves;
    if (budget.residual !== null) byId("stop-residual").value = budget.residual;
  } else if (budgetHeldByBuild && surrogateDefaults) {
    byId("max-full-solves").value = surrogateDefaults.max_full_solves;
    byId("stop-residual").value = surrogateDefaults.stop_residual;
    budgetTyped = false;
  }
  if (running || budgetHeldByBuild) {
    byId("max-full-solves").disabled = running;
    byId("stop-residual").disabled = running;
  }
  budgetHeldByBuild = running;
}

// 不是這一份方案的建模（換方案之前在看的、或從頂上「看建替身進度」點進來的）：兩格預算是這一份的，不鎖、不換數字。
// 鎖著的時候格子裡是那一份建模的數字、不是人填的：放開就放回預設，下一次開建不會悄悄沿用那一份另填的數字（#1119）。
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

function showBuild(build) {
  const before = seenBuilds.has(build.build_id) ? seenBuilds.get(build.build_id).state : null;
  // 同一份建模已經畫過做完的樣子：較早送出、晚到的回覆還寫著建模中，不准倒回去（Astra 補審 #1126 r2-新2）。
  if (before !== null && !RUNNING_BUILD.has(before) && RUNNING_BUILD.has(build.state)) return;
  seenBuilds.set(build.build_id, build);
  shownBuild = build.build_id;
  byId("surrogate-build").hidden = false;
  watchedBuildState = build.state;
  const budget = buildBudget(build);
  const ours = build.scheme_id === schemeId;
  if (ours) holdBudget(build, budget); else releaseBudget();
  // 別份方案的建模照樣畫（停止鈕也在），但寫明是哪一份的，免得以為停的是這一份（Astra 補審 #1143 r2-N1）。
  const owner = ours ? "" : `方案「${build.scheme_id}」的建模：`;
  byId("build-state").textContent = `${owner}${build.state_text}（開建 ${when(build.created_at)}；${budget.text}）`;
  byId("build-state").className = ["failed", "not_validated", "gate_refused", "interrupted"].includes(build.state) ? "notice" : "";
  // 完整解沒用顯卡就寫一句提醒（#1591，老闆 12-03：不然一直用處理器算也沒人發現）；句子由伺服器給。
  byId("build-device").hidden = !build.device_warning;
  byId("build-device").textContent = build.device_warning || "";
  const estimate = build.estimate;
  if (estimate) {
    const left = estimate.remaining_s === null ? "還推不出還要多久" : `還要${duration(estimate.remaining_s)}`;
    byId("build-estimate").textContent = `${estimate.label}：${left}（已經建了${duration(estimate.elapsed_s)}）。${estimate.basis}`;
  } else {
    byId("build-estimate").textContent = build.result ?
      `完整解 ${build.result.full_solves} 次、秩 ${build.result.rank}。${build.result.message}` : "";
  }
  const checks = build.fixed_checks || [];
  byId("build-checks").hidden = !checks.length;
  byId("build-checks").querySelector("ul").replaceChildren(...checks.map((text) => el("li", {text})));
  byId("build-error").hidden = !build.error;
  byId("build-error").textContent = build.error || "";
  byId("build-log").textContent = (build.log_tail || []).join("\n");
  byId("stop-build").hidden = !build.actions.stop;
  refreshStart();
  // 只在替身剛裝好時補一次相同格子的預覽。開跑選項還在讀，就等回來才知道它用哪一格。
  if (build.state !== "installed" || !RUNNING_BUILD.has(before)) return;
  installsDuringPlan?.add(build.slot);
  if (previewHolds() && !lastPreview.surrogate.found && lastPreview.surrogate.slot === build.slot) preview();
}

// 停的是畫面上那一份（shownBuild），不是最後一次要看的那一份：兩者在舊回覆晚到時會不一樣（Astra 補審 #1126 r2-新1）。
async function stopBuild() {
  const build = shownBuild;
  if (!build) return;
  const reply = await api(`/api/gradient/surrogates/${build}/stop`, {}, "surrogate-message");
  if (!reply.ok) { say("surrogate-message", errorText(reply), true); return; }
  if (shownBuild === build) showBuild(reply.body);
}

// ---- 5. 開跑 ----

async function start() {
  // 只認現在這份方案、這一次讀出來、選項沒改過的那一份預覽（#1188 第 1 條）。
  if (!previewHolds() || JSON.stringify(request()) !== previewedRequest) { markStale(); return; }
  const target = schemeId, seq = selectionSeq, plan = planSeq;
  const wanted = () => target === schemeId && seq === selectionSeq;
  say("start-message", "正在開跑…");
  byId("start").disabled = true;
  // 帶回預覽的是方案與設計設定的哪一版：預覽之後別的分頁改存了搜尋區，伺服器就不開跑（Astra 補審第十一批 #1108 r1-2）。
  const version = lastPreview.input_version;
  const checked = version ? `?checked=${encodeURIComponent(version)}` : "";
  const reply = await api(`/api/gradient/schemes/${encodeURIComponent(target)}/start${checked}`, JSON.parse(previewedRequest), "start-message", wanted);
  if (!reply.ok) {
    if (target !== schemeId) return;
    refreshStart();
    // 等回覆時已經換到別份方案：這是上一份被拒的原因，不寫到這一份頁面上、也不替它重新預覽。
    if (plan !== planSeq) return;
    say("start-message", errorText(reply), true);
    if (reply.body.needs === "surrogate") loadSurrogatePlan(false);
    // 被拒（輸入改過、或別處剛開了一跑）：照現在的方案與設計設定重新預覽，畫面上的範圍跟下一次會跑的是同一份。
    // 預覽畫好會清掉開跑那一行，拒收的原因要留著（不然只看到按鈕又亮了、範圍默默變了）。
    // 原因寫上去之後、預覽回來之前按了「看這一跑」，那一下已經把它收起來了，不再寫回（#1523 複查留下）；
    // 回覆到之前就換看工作的照樣寫回（那時原因還沒寫上去、沒人收過），所以記的是寫原因這一刻的選擇。
    else if (reply.status === 409) {
      const shown = selectionSeq;
      await preview();
      if (plan === planSeq && shown === selectionSeq) say("start-message", errorText(reply), true);
    }
    return;
  }
  if (!wanted()) { refreshJobs(); return; }
  say("start-message", "");
  selectJob(reply.body.job_id, reply.body.scheme_id);
}

// ---- 清單與這一跑 ----

async function refreshJobs() {
  const reply = await api("/api/gradient/jobs");
  if (!reply.ok) { say("connection", `讀不到搜尋清單：${errorText(reply)}`, true); return; }
  say("connection", "");
  const jobs = reply.body.jobs;
  knownJobs = jobs;
  rememberJobOwner(jobOwner(selectedJob));
  machineBusy = reply.body.busy || null;
  busyProblem = reply.body.busy_problem || null;
  refreshStart();
  if (!jobs.length) { byId("job-list").replaceChildren(el("p", {text: "還沒有第三階段搜尋。"})); return; }
  const body = el("tbody");
  for (const job of jobs) {
    body.append(el("tr", {"data-job": job.job_id, class: job.job_id === selectedJob ? "selected" : null},
      el("td", {text: when(job.created_at)}), el("td", {text: job.scheme_id}),
      el("td", {text: job.state_text, class: ["failed", "surrogate_refused", "interrupted", "endpoint_failed"].includes(job.state) ? "notice" : null}),
      el("td", {}, el("button", {type: "button", text: "看這一跑", on: {click: () => selectJob(job.job_id)}}))));
  }
  const head = el("tr", {}, ...["開始", "方案", "狀態", ""].map((text) => el("th", {text})));
  byId("job-list").replaceChildren(el("table", {}, el("thead", {}, head), body));
}

// 工作清單裡記的所屬方案；清單還沒讀到或沒有這一筆就回 null。
function jobOwner(jobId) {
  return knownJobs.find(job => job.job_id === jobId)?.scheme_id || null;
}

// 清單或單筆查詢確認了工作的歸屬，就修正暫用的返回連結與網址。
function rememberJobOwner(owner) {
  if (!returnToJob || !owner) return;
  linkToInput(owner);
  const url = new URL(window.location.href);
  if (url.searchParams.get("jobScheme") === owner) return;
  url.searchParams.set("jobScheme", owner);
  history.replaceState(null, "", url);
}

// 換看另一跑或讀不到這一跑：上一跑的標題、進度與動作鈕先收掉，這一跑讀到了才照它自己的 actions 打開
// （Astra 補審 #1284-1：乙讀不到時畫面還是甲、「接續」還能按，送出的卻是乙的接續）。
const JOB_BUTTONS = ["job-stop", "job-resume", "job-endpoint", "job-rebuild", "job-adopt"];
const JOB_PANELS = ["job-failures", "job-notes", "job-depths", "job-template-tries", "job-adopted", "job-endpoint-note",
  "job-baseline-warning"];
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

// 失敗時頁面上只放一句白話，函式庫吐的原文（可能幾十行）收進「原始訊息」。
const FAILED_STATES = ["failed", "surrogate_refused", "endpoint_failed"];
const MEMORY_MARKS = ["RESOURCE_EXHAUSTED", "Out of memory", "out of memory", "MemoryError"];
// 「填小每批頻點」只對搜尋本體有用；終點爆的是完整模型那一段，改批量沒用，只說記憶體不夠。
const MEMORY_SUMMARY = "記憶體不夠，沒算成。";
const SEARCH_MEMORY_HINT = "可在「進階」把「每批頻點」填小再開跑。";
function failureSummary(raw, state) {
  if (MEMORY_MARKS.some((mark) => raw.some((line) => line.includes(mark)))) {
    return state === "failed" ? `${MEMORY_SUMMARY}${SEARCH_MEMORY_HINT}` : MEMORY_SUMMARY;
  }
  // 自己寫的中文短句照原樣放外面；長的、帶程式符號的是原文，只給一句。
  const first = raw[0] || "";
  if (first && first.length <= 160 && /[\u4e00-\u9fff]/.test(first) && !/[{}=]/.test(first)) return first;
  return "計算途中出錯，沒算成。";
}

// 搜尋中進度第一行：做完幾輪、跑了多久、目前分數。這一段沒有固定的題數，算到分數不再進步才停，
// 所以不畫百分比的進度條（畫了也是假的）。跑了多久照伺服器的鐘（gradient_jobs.py 的 elapsed_s）。
function searchingWords(job) {
  if (job.state !== "searching") return null;
  const parts = [];
  const progress = job.progress;
  if (progress && Number.isFinite(progress.rounds_done)) parts.push(`做完 ${progress.rounds_done} 輪`);
  if (Number.isFinite(job.elapsed_s)) parts.push(`跑了 ${window.durationWords(job.elapsed_s)}`);
  if (progress && Number.isFinite(progress.last_value)) parts.push(`目前分數 ${progress.last_value.toFixed(4)}（越小越好）`);
  return parts.length ? parts.join(" · ") : null;
}

function progressLines(job, detail) {
  const summary = searchingWords(job);
  const lines = summary ? [summary] : [];
  if (detail && detail.descent_steps === 0 && job.state === "searching") {
    // 搜尋本體把往下走那一段整段算完才一次寫進帳本，算的途中帳本裡一列都沒有。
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
    if (progress.last_value !== null) lines.push(`目前合分（越小越好）：${progress.last_value.toFixed(4)}`);
    if (progress.stop_reason) lines.push(`停止原因：${progress.stop_reason}`);
    if (progress.message && !FAILED_STATES.includes(job.state)) lines.push(`搜尋本體的話：${progress.message}`);
    lines.push(`狀態檔最後更新：${when(progress.updated_at)}`);
  }
  if (job.progress_note) lines.push(job.progress_note);
  return lines;
}

// 這一跑開跑時每區的深度上限判決（#1082 段 2-4；工作記錄存的那一份計畫）：個案上限是哪一層、每一組生效多少、哪一條擋住。
// 牆名用這一跑自己那份方案的（#1134，伺服器排；清單跨方案，不借頁面上選的那一份）。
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

// 換樣板試過、沒選的（#1128）：固定材料候選一句寫在外面（整塊試過、差多少），每一輪全部候選收在表裡。
// 快篩合分是搜尋自己的梯度目標（越小越好），跟結果頁的總分不是同一把尺；快篩沒重調，換不換照重調後跟現狀比。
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
  // 名字照那一場開跑時的材料庫（#1188）；伺服器說有幾筆只能照現在的材料庫時，那一句印在表上面。
  const named = namesNote ? [el("p", {class: "notice names-note", text: namesNote})] : [];
  box.replaceChildren(el("h3", {text: "換樣板試過什麼"}), ...named, ...lines, el("p", {class: "hint", text: TRY_SCALE_NOTE}),
    el("details", {}, el("summary", {text: "每一輪全部候選的合分"}), ...tables));
}

function showJobNotes(notes, reference) {
  const box = byId("job-notes");
  const list = box.querySelector("ul");
  box.hidden = !notes.length && !reference;
  // 同一跑的提醒沒變就留在原地，輪詢照常更新其他注意事項。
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
  // 狀態換了，上一個動作留下的話（例如「接續了。」）就過期了，不留著誤導。
  if (byId("job-block").dataset.state && byId("job-block").dataset.state !== `${job.job_id}:${job.state}`) say("job-message", "");
  byId("job-block").dataset.state = `${job.job_id}:${job.state}`;
  byId("job-block").dataset.shown = job.job_id;
  byId("job-title").textContent = `這一跑：${job.scheme_id}（${job.job_id.slice(0, 8)}，開始 ${when(job.created_at)}）`;
  byId("job-state").textContent = job.state_text;
  byId("job-state").className = ["failed", "surrogate_refused", "interrupted", "endpoint_failed", "endpoint_interrupted"].includes(job.state) ? "notice" : "";
  const lines = progressLines(job, detail);
  if (detailError) lines.push(`進度細節讀不到：${detailError}`);
  byId("job-progress").replaceChildren(...lines.map((text) => el("li", {text})));
  showJobNotes(detail ? detail.notes : [], detail ? detail.reference_only : null);
  showJobDepths(job.plan, job.wall_names);
  const lastStep = job.steps[job.steps.length - 1];
  const failures = [...(detail ? detail.failures : [])];
  if (lastStep && lastStep.error) failures.unshift(`開服務那一層：${lastStep.error}`);
  const failed = FAILED_STATES.includes(job.state);
  // 狀態檔那句只在它自己也寫失敗時才算（上一次停止留下的話不是這一次的失敗原因）；
  // 原始訊息另附這一步輸出最後幾行，多行錯誤的後半段（例如哪一格驗不過）才不會被濾掉。
  if (failed && job.progress && job.progress.state === "failed" && job.progress.message) failures.unshift(job.progress.message);
  if (failed && lastStep) failures.push(...lastStep.log_tail);
  const raw = [...new Set(failures)];
  byId("job-failures").hidden = !raw.length;
  byId("job-failure-summary").textContent = raw.length ? failureSummary(raw, job.state) : "";
  byId("job-failures").querySelector("pre").textContent = raw.join("\n");
  byId("job-stop").hidden = !job.actions.stop;
  byId("job-resume").hidden = !job.actions.resume;
  byId("job-endpoint").hidden = !job.actions.endpoint;
  byId("job-rebuild").hidden = job.state !== "surrogate_refused";
  const adopted = detail ? detail.adopted : null;
  byId("job-adopt").hidden = job.state !== "done" || Boolean(adopted);
  byId("job-endpoint-note").hidden = !job.endpoint;
  byId("job-endpoint-note").textContent = job.endpoint ? job.endpoint.baseline_note : "";
  showTemplateTries(detail ? (detail.template_tries || []) : [], job.wall_names, detail ? detail.template_names_note : null);
  // 結果頁會把哪幾區當成沒動：一行講結論，原文放在滑過去的說明裡（老闆 11-29「這麼多字要幹嘛」）。
  const warning = detail ? detail.baseline_warning : null;
  byId("job-baseline-warning").hidden = !warning;
  byId("job-baseline-warning").textContent = warning ? "原本的房間沒指，改善多少會算不出來" : "";
  byId("job-baseline-warning").title = warning || "";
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

// 畫面上的那一跑就是要送的那一跑才送；換看別跑、還沒讀到之前一律不送。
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

async function rebuild() {
  const job = selectedJob;
  const seq = selectionSeq;
  const reply = await api(`/api/gradient/jobs/${job}`);
  if (job !== selectedJob || seq !== selectionSeq) return;
  if (!reply.ok) { say("job-message", errorText(reply), true); return; }
  byId("scheme-pick").value = reply.body.scheme_id;
  const loading = loadPlan();
  // 選單沒有這一跑的方案時，loadPlan 會立即還原選擇，回傳 false 表示沒發出讀取請求。
  if (loading === false) {
    say("job-message", "這份方案開不了第三階段搜尋：這一跑的方案已不在清單上。", true);
    return;
  }
  // 這一份沒落地（讀不到，或等的時候人換到別份）就停在這裡：不拿別份方案去問「換掉舊替身」（#1188 第 1 條）。
  if (!await loading) return;
  if (!await loadSurrogatePlan(true)) return;
  byId("surrogate-block").hidden = false;
  byId("surrogate-block").scrollIntoView();
  say("surrogate-message", "這一跑的替身被准用閘門拒收：按「建替身」重建一份（新的建好、核過才換掉舊的）。", true);
}

async function refreshBuilds() {
  const reply = await api("/api/gradient/surrogates");
  if (reply.ok) knownBuilds = reply.body.builds;
}

// 上一次還沒回來又輪到：記一筆、做完立刻補一次，不吞掉（#1128：被吞掉的那一次若剛好是「查得到忙不忙了」，
// 開始鈕要等下一輪才亮；假時鐘的考卷一次只推一格，吞掉就永遠不亮）。
async function poll() {
  if (polling) { pollAgain = true; return; }
  polling = true;
  try {
    do {
      pollAgain = false;
      await refreshBuilds();
      await refreshJobs();
      if (selectedJob) await refreshJob();
      if (watchedBuild) {
        const asked = watchedBuild;
        const reply = await api(`/api/gradient/surrogates/${asked}`);
        // 等的時候改看別份建模了（換方案、開建了新的一份）：這一份的舊回覆不畫（Astra 補審 #1126 r2-新1）。
        if (reply.ok && asked === watchedBuild) showBuild(reply.body);
      }
    } while (pollAgain);
  } finally {
    polling = false;
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  // 舊網址沒有工作的方案代號：等工作回覆才給連結，避免在載入途中先點回另一份方案。
  if (!returnToJob || restoredJobScheme) linkToInput(returnToJob ? restoredJobScheme : schemeId);
  byId("scheme-pick").addEventListener("change", loadPlan);
  byId("baseline-set").addEventListener("click", setBaseline);
  byId("baseline-change").addEventListener("click", changeBaseline);
  byId("build-surrogate").addEventListener("click", buildSurrogate);
  byId("stop-build").addEventListener("click", stopBuild);
  byId("start").addEventListener("click", start);
  byId("job-stop").addEventListener("click", () => jobAction("stop"));
  byId("job-resume").addEventListener("click", () => jobAction("resume"));
  byId("job-endpoint").addEventListener("click", () => jobAction("endpoint"));
  byId("job-adopt").addEventListener("click", adopt);
  byId("job-rebuild").addEventListener("click", rebuild);
  byId("form-block").addEventListener("input", markStale);
  byId("form-block").addEventListener("change", markStale);
  for (const id of ["max-full-solves", "stop-residual"]) byId(id).addEventListener("input", () => { budgetTyped = true; });
  await refreshBuilds();
  await refreshJobs();
  await loadSchemes();
  await poll();
  setInterval(poll, POLL_MS);
});
