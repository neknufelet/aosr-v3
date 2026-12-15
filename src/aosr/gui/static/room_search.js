"use strict";
// 01 頁底「確認，開始搜房型」與「搜房型結果」（#1342 設計稿 v50 起）。
// 有一邊是範圍：存好方案、整間房搜（gui/room_search.py 照進階參數清單補設定），最多幾題那一格旁邊寫約多久；
// 搜尋中每算完一批，3D、平面、側面都換成目前第一名那一間（圖上方一行寫明畫的是哪一間、多大）；搜完列細算的前幾間，
// 點一間三張圖與主位頻響、兩支一起的座位範圍一起換；搜的時候房間圖下面也有這兩張，畫目前第一名那一題，第一名換了才重問；頁底一條進度條：已算幾題、跑了多久、約剩多久（照這一場實際的速度估），細算時寫第幾間；
// 「用第 N 間，下一步」把那一間的長寬高、喇叭、座位填回表單、存好再去 02。
// 三邊都固定：同一顆鈕換成「確認，算這間房」，就是 03 頁底「照現在牆上貼的算一次」那一顆。
(() => {
const byId = (id) => document.getElementById(id);
const POLL_MS = 5000;
const IDLE_MS = 30000;  // 沒在搜時隔多久看一次有沒有別處開的新一場（別的分頁、後台）
const RUNNING = new Set(["starting", "searching", "finishing", "stopping"]);
let defaults = null;   // 進階參數清單：題數預設、每題約幾分鐘
let job = null;        // 這一份方案最新的那一場搜房型（伺服器的工作）
let rooms = null;      // /rooms 的回覆
let chosen = 0;        // 選中第幾間（rooms.rooms 的索引；-1＝搜完後自己改了表單，不選任何一間）
let shown = null;      // 圖上現在畫的那一間（null＝照表單）
let shownLabel = "";   // 那一間叫什麼：「目前第一名」或「第 N 間」
let bestPlan = null;   // 那一間的平面、側面圖（/api/plan 照那一間排的；null＝照表單那一份）
let planFor = null;    // 最近一次問的是哪一間、帶哪一組家具（同一份不重問）
let planRoom = null;   // bestPlan 畫的是哪一間（只換了家具時舊圖先留著）
let planWaiting = false;  // 只換了家具、新圖還在路上：先不重畫（拖過去的那件不彈回舊位置）
let timer = null;
let budgetTyped = false;
let drawnFor = null;   // 清單畫給哪一場、哪一組名次（同一份不重畫，免得點選被洗掉）

const savedName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");
const fixedRoom = () => !Object.keys(window.roomRanges?.() || {}).length
  && !Object.keys(window.planRanges?.() || {}).length;
const metres = (value) => String(Number(value.toFixed(2)));
const close = (a, b) => Math.abs(Number(a) - Number(b)) < 1e-9;
function samePlan(a, b) {
  if (!a && !b) return true;
  if (!a || !b || a.front_wall !== b.front_wall) return false;
  return ["left", "right"].every((side) => ["front_inset_m", "back_inset_m"].every((key) => close(a[side]?.[key], b[side]?.[key])))
    && ["front_left", "front_right", "back_left", "back_right"].every((corner) =>
      ["along_end_m", "along_side_m"].every((key) => close(a[corner]?.[key], b[corner]?.[key])));
}

async function loadDefaults() {
  if (defaults) return defaults;
  try {
    const reply = await fetch("/api/params", {cache: "no-store"});
    const data = await reply.json();
    defaults = Object.fromEntries((data.params || []).map((param) => [param.key, param.default]));
  } catch { defaults = {}; }
  return defaults;
}

function eta(trials) {
  const per = Number(defaults?.["room_search.minutes_per_trial"]);
  if (!Number.isFinite(per) || per <= 0 || !Number.isFinite(trials) || trials < 1) return "";
  const minutes = per * trials;
  if (minutes < 90) return `約 ${Math.max(5, Math.round(minutes / 5) * 5)} 分鐘`;
  return `約 ${Math.round(minutes / 60)} 小時`;
}

function running() {
  return Boolean(job && RUNNING.has(job.state));
}

// 搜尋中頁底那一行與進度條（0～1）：搜的時候是已算幾題、跑了多久、約剩多久；最後細算時是細算到第幾間。
function runningWords() {
  const ran = Number.isFinite(rooms?.elapsed_s) ? ` · 跑了 ${window.durationWords(rooms.elapsed_s)}` : "";
  if (job.state === "stopping") return {text: "停止中", part: null};
  if (job.state === "finishing") {
    const refine = rooms?.refine;
    if (!refine?.total) return {text: `細算前幾間中${ran}`, part: null};
    return {text: `細算 ${refine.done}／${refine.total} 間${ran}`, part: refine.done / refine.total};
  }
  if (!rooms) return {text: "搜房型中", part: null};
  const done = rooms.finished ?? 0, budget = rooms.budget;
  const left = Number.isFinite(rooms.remaining_s) && done < budget ? ` · 約剩 ${window.durationWords(rooms.remaining_s)}` : "";
  return {text: `已算 ${done}／${budget} 題${ran}${left}`, part: budget ? Math.min(1, done / budget) : 0};
}

// 頁底那一組：固定房＝「確認，算這間房」、不寫題數；範圍＝最多幾題、約多久、橘鈕；搜尋中＝進度條與停止。
function renderGo() {
  const fixed = fixedRoom(), go = byId("room-search"), budget = byId("room-search-budget");
  if (!go) return;
  if (!budgetTyped && defaults && budget.value === "") budget.value = defaults["room_search.budget"] ?? "";
  byId("room-search-budget-box").hidden = fixed || running();
  byId("room-search-stop").hidden = !running() || !job.actions?.stop;
  go.hidden = running();
  go.textContent = fixed ? "確認，算這間房" : "確認，開始搜房型";
  const words = running() ? runningWords() : null, bar = byId("room-search-progress");
  bar.hidden = words?.part === null || words?.part === undefined;
  if (!bar.hidden) bar.style.setProperty("--p", String(words.part));
  const line = byId("room-search-eta");
  line.textContent = words ? words.text : fixed ? "" : eta(Number(budget.value));
  line.title = words && job.state === "searching"
    ? "約剩多久照這一場每題實際平均花的時間估，是搜到題數上限的時間；分數一直沒進步會提早停，搜完還要細算前幾間" : "";
  const link = byId("to-step-02"), row = rooms?.rooms?.[chosen];
  link.textContent = row && row.placed ? `用第 ${chosen + 1} 間，下一步` : "下一步";
}

// ---- 搜房型結果 ----

const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

// 一張 20–200 Hz 的線圖：lines＝[{points, stroke, dash, width}]；band＝{upper, lower} 畫成一條淡帶（04 低頻那一種座位範圍）。
// legend＝[[名字, 顏色, 虛線?]]，顏色給 null 就是淡帶那一格。
function plot(box, lines, label, legend, band = null) {
  box.replaceChildren();
  const W = 480, H = 190, L = 34, R = 14, T = 10, B = 24;
  const lo = Math.log10(20), hi = Math.log10(200);
  const x = (f) => L + (Math.log10(f) - lo) / (hi - lo) * (W - L - R);
  const kept = lines.map((line) => ({...line, points: line.points.filter(([f, db]) => f >= 20 && f <= 200 && Number.isFinite(db))}));
  const edges = band ? [band.upper, band.lower].map((edge) => edge.filter(([f, db]) => f >= 20 && f <= 200 && Number.isFinite(db))) : [];
  const values = [...kept, ...edges.map((points) => ({points}))].flatMap((line) => line.points.map((p) => p[1]));
  if (!values.length) return;
  const top = Math.ceil(Math.max(...values) / 5) * 5, bottom = Math.floor(Math.min(...values) / 5) * 5;
  const span = Math.max(5, top - bottom);
  const y = (db) => T + (top - db) / span * (H - T - B);
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", label);
  const add = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
  };
  const grid = css("--line", "#4d5056"), faint = css("--faint", "#a3a7ae"), soft = css("--soft", "#c4c7cb");
  for (const f of [20, 50, 100, 200]) {
    add("line", {x1: x(f), x2: x(f), y1: T, y2: H - B, stroke: grid});
    add("text", {x: x(f), y: H - 8, "font-size": 11, fill: faint, "text-anchor": "middle"}, `${f}`);
  }
  for (let db = bottom; db <= top; db += span > 20 ? 10 : 5) {
    add("line", {x1: L, x2: W - R, y1: y(db), y2: y(db), stroke: grid});
    add("text", {x: L - 6, y: y(db) + 4, "font-size": 11, fill: faint, "text-anchor": "end"}, `${db}`);
  }
  if (edges.length === 2 && edges[0].length > 1) {
    // 淡帶：上緣由低到高、下緣倒回來接成一塊；上下緣各一條細淡線（同 04 低頻：rgba(196,199,203,.18) 底、0.6 線）。
    const xy = ([f, db]) => `${x(f).toFixed(1)},${y(db).toFixed(1)}`;
    add("polygon", {points: [...edges[0].map(xy), ...[...edges[1]].reverse().map(xy)].join(" "), fill: BAND_FILL, stroke: "none", class: "band"});
    for (const edge of edges) add("polyline", {points: edge.map(xy).join(" "), fill: "none", stroke: soft, "stroke-width": 0.6});
  }
  for (const line of kept) {
    add("polyline", {points: line.points.map(([f, db]) => `${x(f).toFixed(1)},${y(db).toFixed(1)}`).join(" "), fill: "none",
      stroke: line.stroke, "stroke-width": line.width ?? 1.4, "stroke-dasharray": line.dash ?? "none"});
  }
  const key = document.createElement("p");
  key.className = "chart-legend";
  for (const [name, stroke, dash] of legend) {
    const item = document.createElement("span"), mark = document.createElement("i");
    if (stroke) mark.style.borderTopColor = stroke;
    else mark.className = "band";
    if (dash) mark.style.borderTopStyle = "dashed";
    item.append(mark, name);
    key.append(item);
  }
  box.append(svg, key);
}

// 主位頻響：左聲道白實線、右聲道灰虛線（橘色只給大步驟鈕）。
function mainChart(box, curves) {
  const ink = css("--ink", "#e4e5e7"), faint = css("--faint", "#a3a7ae");
  const lines = (curves || []).map((curve, index) => ({points: curve.points, stroke: index ? faint : ink, dash: index ? "5 4" : "none", width: 1.6}));
  plot(box, lines, "主位頻響 20 到 200 Hz", [["左聲道", ink, false], ["右聲道", faint, true]]);
}

// 兩支一起：主位一條白線，主位與周圍 6 點每個頻點的最高、最低圍成一條淡帶（04 低頻那一種；老闆 12-05：六條全畫沒意思）。
const BAND_FILL = "rgba(196,199,203,.18)";
function spreadChart(box, together) {
  box.replaceChildren();
  if (!together?.main?.length) return;
  const levels = new Map(together.main.map(([f, db]) => [f, [db]]));
  for (const seat of together.seats || []) for (const [f, db] of seat.points) levels.get(f)?.push(db);
  const rows = [...levels].sort((a, b) => a[0] - b[0]);
  const band = {upper: rows.map(([f, all]) => [f, Math.max(...all)]), lower: rows.map(([f, all]) => [f, Math.min(...all)])};
  const ink = css("--ink", "#e4e5e7");
  plot(box, [{points: together.main, stroke: ink, width: 1.6}], "兩支一起：主位與周圍 6 點的範圍，20 到 200 Hz",
    [["主位", ink, false], ["周圍 6 點範圍", null, false]], band);
}

// 搜完選中那一間：只畫兩支一起那一張（主位白線＋周圍 6 點淡帶）；左右聲道那張重複了，拿掉（老闆 12-05）。
// 搜的時候那兩張（room-search-live）照老闆 12-05 02:13 點頭的樣子不動。
function chart(row) {
  byId("room-search-seats").replaceChildren();
  if (!row.curves) return;
  spreadChart(byId("room-search-seats"), row.together);
}

let adoptSeq = 0;  // 採用請求的序號：送出後若方案、工作或選中的候選換了，晚到回覆一律丟掉。
async function choose(index) {
  adoptSeq += 1;
  chosen = index;
  byId("room-search-result").hidden = false;
  const row = rooms.rooms[index];
  for (const [i, button] of [...byId("room-search-list").querySelectorAll("button")].entries())
    button.setAttribute("aria-pressed", String(i === index));
  const pick = byId("room-search-pick");
  pick.replaceChildren();
  if (!row.placed) {
    pick.textContent = `第 ${index + 1} 間：${row.problem || "讀不回"}`;
    show(null);  // 讀不回的那一間沒有圖可換：回到表單那一間，不留上一間的（審查 #1680）
    byId("room-search-seats").replaceChildren();
  } else {
    const [l, w, h] = row.room_m;
    const name = document.createElement("b");
    name.textContent = `第 ${index + 1} 間 · ${metres(l)} × ${metres(w)} × ${metres(h)} m`;
    const facts = document.createElement("span");
    facts.textContent = `主位離前牆 ${metres(row.seat_from_front_m)} m　低頻起伏 ${row.principal_db.toFixed(1)} dB`;
    pick.append(name, facts);
    show(row.placed, `搜出來的第 ${index + 1} 間`);
    // 回來時還是同一場、同一間才畫或講：只核第幾間的話，前一場同一名次的頻響晚到會蓋掉這一場的（主線審查第一步第 22b 條，同 02 的 22a）。
    const asked = job.job_id;
    const still = () => chosen === index && job?.job_id === asked && rooms?.rooms?.[index]?.trial === row.trial;
    if (!row.curves) {
      try {
        const reply = await fetch(`/api/search-jobs/${job.job_id}/rooms/${row.trial}`, {cache: "no-store"});
        const data = await reply.json();
        if (!reply.ok) throw new Error(data.error || `狀態 ${reply.status}`);
        row.curves = data.curves;
        row.together = data.together;
      } catch (error) {
        if (still()) byId("room-search-note").textContent = `第 ${index + 1} 間的頻響讀不到：${error.message}`;
      }
    }
    if (still()) chart(row);
  }
  renderGo();
}

// 右欄「搜房結果」那一格（setup_tabs.js）：有清單才出現；沒有了而正看著它就回「用途」。
// 這台瀏覽器沒看過的一場（剛搜完、別處開的）清單一出來就換到這一格，看過的不搶（重新整理照記著的那一格）。
// 看過哪一場照方案各記一筆：兩份方案換來換去不會每換一次就被搶過去（Fable 審 #1685 第 6 條）。
const SEEN = "aosr-room-search-seen:";
function searchTab(list, failed = false) {
  const tab = byId("setup-tab-search");
  if (!tab || failed) return;  // 一時讀不到清單不算沒有：不收這一格、不換回「用途」（第 5 條）
  tab.hidden = !list.length;
  if (!list.length) {
    if (tab.getAttribute("aria-pressed") === "true") window.showSetupTab?.("mode");
    return;
  }
  let seen = null, last = null;
  try { seen = localStorage.getItem(SEEN + savedName()); last = localStorage.getItem("aosr-setup-tab"); } catch { /* 記不了就每次都換 */ }
  // 重新整理前看的就是這一格：開頁時它還藏著、setup_tabs.js 沒能照記的開，清單到了補開（Fable 複查 #1685 第 1 條）。
  if (seen === job?.job_id && last !== "search") return;
  window.showSetupTab?.("search");
  try { localStorage.setItem(SEEN + savedName(), job?.job_id ?? ""); } catch { /* 同上 */ }
}

function renderList(failed = false) {
  const section = byId("room-search-result");
  const list = rooms?.rooms || [];
  // 自己改了表單（chosen −1）不選任何一間：圖下面的曲線收掉，圖放回原本大小。
  section.hidden = !list.length || chosen < 0;
  searchTab(list, failed);
  // 清單沒了（換了方案、那一場沒有房型）：右欄那一格裡上一份的清單也清掉，不留著給人點（第 1 條）。
  if (!list.length && !failed) { byId("room-search-list").replaceChildren(); drawnFor = null; }
  const key = job && list.length ? `${job.job_id}:${list.map((row) => row.trial).join(",")}` : null;
  if (!list.length || key === drawnFor) return;
  drawnFor = key;
  byId("room-search-list").replaceChildren(...list.map((row, index) => {
    const item = document.createElement("li"), button = document.createElement("button");
    button.type = "button";
    const name = document.createElement("span"), value = document.createElement("span");
    name.textContent = row.room_m ? `第 ${index + 1} 間 · ${row.room_m.map(metres).join(" × ")} m` : `第 ${index + 1} 間`;
    value.className = "num";
    value.textContent = row.principal_db === undefined ? "讀不回" : `${row.principal_db.toFixed(1)} dB`;
    button.append(name, value);
    button.addEventListener("click", () => choose(index));
    item.append(button);
    return item;
  }));
  byId("room-search-note").textContent = "";
  // 表單現在就是其中一間（用了第 N 間、存好再回 01）：長寬高與平面一起比對，只搜切角時不跳回第 1 間（審查 #1680、#1701）。
  const current = collect()?.scene, room = current?.room_m, plan = current?.plan ?? null;
  const same = list.findIndex((row) => room && row.placed && ["Lx", "Ly", "Lz"].every((key) =>
    close(row.placed.room_m[key], room[key])) && samePlan(row.placed.plan ?? null, plan));
  choose(Math.max(same, 0));
}

// 搜完之後自己改了房間、喇叭或座位：三張圖與頂列回到表單那一間，清單不再選任何一間（下面的曲線收掉、下一步不再寫
// 「用第 N 間」），不然 01 怎麼改平面、側面都卡在搜出來的那一間，按下一步還會把剛改的蓋回那一間（審查 #1680）。
// 搜的時候照樣跟著目前第一名；「用第 N 間」自己填表單的那一段不算自己改。
let filling = false;
function edited() {
  if (filling || running() || chosen < 0 || !rooms?.rooms?.length) return;
  adoptSeq += 1;
  chosen = -1;
  show(null);
  for (const button of byId("room-search-list").querySelectorAll("button")) button.setAttribute("aria-pressed", "false");
  for (const id of ["room-search-pick", "room-search-seats"]) byId(id).replaceChildren();
  byId("room-search-result").hidden = true;
  window.drawShownPlan?.();
  renderGo();
}

// ---- 搜的時候：目前第一名的兩張曲線（房間圖下面） ----

let live = null;      // {job, trial, data}：畫著的那一題
let liveAsked = null; // 正在問哪一場的哪一題（同一題不重問）

function renderLive() {
  const section = byId("room-search-live");
  if (!section) return;
  // 第一名剛換、新那一題的曲線還在路上：先留著舊那一題（上面一行寫明是第幾題），免得房間圖一縮一放；問不到就收起來。
  const pending = liveAsked === `${job?.job_id}:${rooms?.best_trial}`;
  const on = running() && job?.job_id === live?.job && (rooms?.best_trial === live?.trial || pending);
  section.hidden = !on;
  if (!on) return;
  const data = live.data, head = byId("room-search-live-head");
  const facts = document.createElement("span");
  const number = (value) => (Number.isFinite(value) ? `${value.toFixed(1)} dB` : "—");
  facts.textContent = `第 ${live.trial + 1} 題 · 主位起伏 ${number(data.principal_db)} · 跟周圍差 ${number(data.robustness_db)}`;
  const title = document.createElement("b");
  title.textContent = "目前第一名";
  head.replaceChildren(title, facts);
  if (Number.isFinite(data.gain) && data.gain > 0) {
    const gain = document.createElement("span");
    gain.className = "gain";
    gain.textContent = `比上一個第一名好 ${Math.max(1, Math.round(data.gain * 100))}%`;
    head.append(gain);
  }
  mainChart(byId("room-search-live-chart"), data.curves);
  spreadChart(byId("room-search-live-seats"), data.together);
}

// 第一名換了才問一次；問的時候換了一場或又換了第一名，晚到的那一份不畫（同第 21、23 條）。
async function followBest() {
  const trial = rooms?.best_trial;
  if (!running() || !job || !Number.isInteger(trial)) { renderLive(); return; }
  const key = `${job.job_id}:${trial}`;
  if (live && `${live.job}:${live.trial}` === key) { renderLive(); return; }
  if (liveAsked === key) return;
  liveAsked = key;
  renderLive();
  const asked = job.job_id;
  try {
    const data = await getJson(`/api/search-jobs/${asked}/best/${trial}`);
    if (job?.job_id === asked && rooms?.best_trial === trial) live = {job: asked, trial, data};
  } catch {
    // 讀不到就收起來（房間圖照樣換），舊那一題也不留：不然每一輪重問時舊的又冒出來、房間圖一縮一放。下一輪再問一次。
    if (job?.job_id === asked && rooms?.best_trial === trial) live = null;
  } finally {
    if (liveAsked === key) liveAsked = null;
  }
  renderLive();
}

// ---- 跟著那一場 ----

async function getJson(path) {
  const reply = await fetch(path, {cache: "no-store"});
  const data = await reply.json();
  if (!reply.ok) throw new Error(data.error || `狀態 ${reply.status}`);
  return data;
}

let follows = 0;  // follow() 第幾次：只收最新那一次，舊的那次晚到不准寫進排名（主線審查第一步第 21 條）
async function follow() {
  clearTimeout(timer);
  timer = null;
  const name = savedName();
  if (!name || !byId("room-search")) return;
  const turn = ++follows;
  const wasRunning = running();
  let failed = false;
  try {
    const listing = await getJson("/api/search-jobs");
    const mine = (listing.jobs || []).filter((item) => item.scheme_id === name && item.stage_one)
      .sort((a, b) => b.created_at - a.created_at)[0] || null;
    if (savedName() !== name || turn !== follows) return;
    // 找到的是另一場：先丟掉上一場的房型與選的那一間，新那一場的房型讀不到也不准留著給人採用（主線審查第一步第 23 條，
    // 同 02 的 #1137 r2-N1）。
    if (mine?.job_id !== job?.job_id) {
      adoptSeq += 1;
      job = mine; rooms = null; chosen = 0; drawnFor = null;
      show(null);
    }
    const found = mine?.search_id ? await getJson(`/api/search-jobs/${mine.job_id}/rooms`) : null;
    if (savedName() !== name || turn !== follows) return;  // 等房型清單時換了方案或又追了一次：歸後來那一次管，不畫、不留
    job = mine;
    rooms = found;
    byId("room-search-note").textContent = "";  // 讀到了：之前那一句「讀不到」不留（Fable 審 #1685 第 3 條）
  } catch (error) {
    if (turn !== follows) return;
    failed = true;
    byId("room-search-note").textContent = `搜房型的進度讀不到：${error.message}`;
  }
  if (running() && rooms?.best && !rooms.rooms.length) show(rooms.best, "目前第一名");
  if (!rooms?.rooms?.length && !running()) show(null);
  renderList(failed);
  renderGo();
  followBest();
  // 搜完（或又開始搜）：平面、側面與頂列尺寸跟著換回表單那一間（或換成目前第一名），圖上方那一行也改寫。
  if (turn === follows && wasRunning !== running()) { show(shown, shownLabel); window.drawShownPlan?.(); }
  // 讀不到也繼續追（第 23 條）：那一場搜完了也一樣，不然新那一場的房型要等人重新整理才看得到。
  if (running() || failed) timer = setTimeout(follow, POLL_MS);
  else if (turn === follows) timer = setTimeout(peek, IDLE_MS);
}
// 沒在搜時也隔一陣子看一眼（老闆 12-05：後台開的那一場，開著的 01 頁一直沒出現，要重新整理才看得到）：
// 這份方案最新那一場換了（別的分頁、後台開的新一場）或又搜起來了才整個重追，同一場不重畫（不打斷人在點的那一列）。
async function peek() {
  timer = null;
  const name = savedName();
  if (!name || !byId("room-search")) return;
  const turn = follows;
  let latest;
  try {
    const listing = await getJson("/api/search-jobs");
    latest = (listing.jobs || []).filter((item) => item.scheme_id === name && item.stage_one)
      .sort((a, b) => b.created_at - a.created_at)[0] || null;
  } catch { latest = job; }  // 讀不到就下次再看，不清掉畫面上那一場
  if (savedName() !== name || turn !== follows || timer) return;  // 這中間換了方案或又追了一次：歸那一次管
  // 同一場在別處按了「接續」也算換了（工作代號不變、又搜起來了，Fable 審 #1684 第 1 條）。
  if ((latest?.job_id ?? null) !== (job?.job_id ?? null) || RUNNING.has(latest?.state) !== running()) follow();
  else timer = setTimeout(peek, IDLE_MS);
}

// 圖上換成那一間（null＝回到表單那一間）：3D 照 room3dScheme 重畫；平面、側面照那一間向伺服器要一份圖（同一間不重問），
// 要到之前、要不到都先照表單那一份畫（圖上方那一行照樣寫畫的是哪一間）；頂列右邊的尺寸跟著換。
function show(next, label = "") {
  shown = next;
  shownLabel = next ? label : "";
  window.drawRoom3d?.();
  const caption = byId("room-search-shown");
  if (caption) {
    caption.hidden = !shown;
    caption.replaceChildren();
    if (shown) {
      const size = document.createElement("b");
      size.textContent = `${["Lx", "Ly", "Lz"].map((key) => metres(shown.room_m[key])).join(" × ")} m`;
      // 三張圖都換（平面、側面要伺服器排好那一間才換）：搜的時候是目前第一名，搜完是點選的那一間（老闆 12-05：切換前 5 間要看得出差別）。
      const which = bestPlan && planRoom === JSON.stringify(shown) ? "圖上" : "3D 圖";
      caption.append(`${running() ? "搜尋中，" : ""}${which}是${shownLabel}：`, size);
    }
  }
  window.renderTopRoomSize?.();
  followPlan();
}

// 圖上那一間要排的那一份帶表單的家具（老闆 12-05：搜出來那間點「＋ 家具」沒反應，因為家具整個沒帶）：
// 家具照常畫、照常在圖上拖，改了家具就照新的那一組再排一次；「用第 N 間」只填房間與擺位，家具本來就在表單上。
const furnitureNow = () => (typeof scheme === "undefined" ? null : scheme?.furniture ?? null);
const planKey = () => (shown ? JSON.stringify([shown, furnitureNow()]) : null);

async function followPlan() {
  const key = planKey();
  if (key === planFor) return;
  const room = shown ? JSON.stringify(shown) : null;
  // 同一間只換了家具：舊圖留著到新圖排好，不閃回表單那一間。
  const keep = Boolean(room && room === planRoom && bestPlan);
  planFor = key;
  planWaiting = keep;
  if (!keep) { bestPlan = null; planRoom = null; window.drawShownPlan?.(); }
  const drawn = shown ? window.room3dScheme() : null;
  if (!drawn) { planWaiting = false; return; }
  // 牆上分區不帶：分區是照表單那間的牆量的，換了尺寸可能掉到牆外、整張圖要不到。
  // 拿掉分區之後牆要有一個值才驗得過：只為了排圖，圖上不畫牆的材料，這一份也不存、不算（數字是範本牆的阻抗）。
  // 分區那一格整個拿掉，不是設成空值：伺服器看「有沒有這一格」，空值也算給了，跟補上的固定阻抗算兩種寫法都給、退件，
  // 平面就一直停在表單那一間（老闆 12-05「頻率響應有動，但上面圖片就沒動」）。
  const {surface_zones_by_wall: zones, ...rest} = drawn.scene;
  const scene = zones ? {...rest,
    impedance_pa_s_per_m_by_wall: Object.fromEntries(["x0", "xL", "y0", "yL", "floor", "ceiling"].map((wall) => [wall, 1646.4]))}
    : rest;
  const asked = {...drawn, scene};
  let plan = null;
  try {
    const reply = await fetch("/api/plan", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(asked)});
    // 那一間有地方不合（表單上別的點、家具掉到那一間外面…）伺服器回 422，照樣帶排好的圖（超出的標紅）：一樣拿來畫。
    // 之前只收 200，平面就一直停在表單那一間（老闆 12-05「頻率響應有動，但上面圖片就沒動」）。
    if (reply.ok) plan = await reply.json();
    else if (reply.status === 422) plan = (await reply.json()).plan || null;
  } catch { plan = null; }
  if (planFor !== key) return;  // 等的時候又換了一間或又改了家具：歸後來那一次管
  planWaiting = false;
  if (plan) { bestPlan = plan; planRoom = room; }
  else if (!keep) return;
  // 排不到（只換家具那一次）：留著舊那張，重畫一次把拖到一半的那件放回原位。
  window.drawShownPlan?.();
  if (plan) show(shown, shownLabel);  // 圖上方那一行改寫成三張圖都換了
}

// 平面、側面在 01 跟著圖上那一間換（伺服器排好了才給）：搜的時候是目前第一名，搜完是清單點選的那一間（老闆 12-05：
// 切換前 5 間平面、側面不動就看不出差別）。沒有選任何一間（表單那一份）照舊：家具照樣在平面圖上拖、檢查的紅點照樣看得到。
// 03、04 用的是方案自己的房間，不換。
const following = () => Boolean(shown) && document.body.dataset.step === "01";
window.searchShownPlan = () => {
  if (!following()) return null;
  if (planKey() !== planFor) followPlan();  // 表單的家具改了（拖、加、刪、改數字）：照新的那一組再排一次
  return bestPlan;
};
// 圖上那一間的一點換成表單那一間的同一點（furniture_edit.js 寫回拖過的家具用）：照兩份各自的主位與面向，
// 離主位前方、左方一樣遠的那一點。沒有在跟搜出來的那一間、或哪一份定不出面向就是 null（照圖上座標寫）。
// 那一間的圖還沒排好（剛換一間、排不到）時圖上畫的是表單那一份，照圖上座標寫才對，也是 null（Fable 複查第 1 條）。
// 回的那一支帶 .back：表單那一點換回圖上那一間（寫回前捨位之後再查一次有沒有出牆用）。
window.searchToForm = () => {
  const drawn = following() && bestPlan && planRoom === JSON.stringify(shown) ? window.room3dScheme() : null;
  const from = drawn && window.seatFrame?.(drawn), to = drawn && window.seatFrame?.(scheme);
  if (!from || !to) return null;
  const across = (a, b) => ([x, y]) => {
    const away = [x - a.seat[0], y - a.seat[1]];
    const ahead = away[0] * a.forward[0] + away[1] * a.forward[1];
    const aside = away[0] * a.left[0] + away[1] * a.left[1];
    return [0, 1].map((i) => b.seat[i] + ahead * b.forward[i] + aside * b.left[i]);
  };
  return Object.assign(across(from, to), {back: across(to, from)});
};
// 只換了家具、新圖還在路上（app.js 的 drawShownPlan 問這裡）：先不重畫。
window.searchPlanWaiting = () => following() && planWaiting;
// 頂列右邊那一行（room_facts.js 問這裡）：同上，在 01 寫圖上那一間（目前第一名或點選的第 N 間）。
window.roomSearchShown = () => (following() ? {room_m: shown.room_m, label: shownLabel} : null);
// 候選圖現在畫的那一間自己的平面、牆段對應與門窗分區（opening_elevation.js、plan.js 問這裡）。
window.searchShownMeta = () => (following() ? {
  plan: shown.plan ?? null,
  wall_segments: shown.wall_segments ?? null,
  surface_zones_by_wall: shown.surface_zones_by_wall ?? null,
} : null);

// 3D 要畫的那一份（room3d.js 問這裡）：選了一間或搜尋中的第一名就換成那一間，平面與座位點跟著那一間走；不然照表單。
window.room3dScheme = () => {
  if (!shown || typeof scheme === "undefined" || !scheme) return null;
  const points = (scheme.receiver_set?.points || []).map((point) =>
    ({...point, position_m: shown.receivers?.[point.receiver_id] ?? point.position_m}));
  const nextScene = {...scheme.scene, room_m: shown.room_m};
  if (Object.hasOwn(shown, "plan")) {
    if (shown.plan) nextScene.plan = structuredClone(shown.plan);
    else delete nextScene.plan;
  }
  return {...scheme, scene: nextScene, speakers: {...scheme.speakers, ...shown.speakers},
    receiver_set: {...scheme.receiver_set, points}};
};

function roomRangeBody() {
  const range = {...window.roomRanges()};
  const plan = window.planRanges?.() || {};
  if (Object.keys(plan).length) range.plan = plan;
  const area = Number(new URLSearchParams((window.roomRangeQuery?.() || "").replace(/^&/, "")).get("area"));
  if (Number.isFinite(area) && area > 0) range.min_floor_area_m2 = area;
  return range;
}

function showPlanCaps(caps) {
  let box = byId("room-search-plan-caps");
  if (!box) {
    box = document.createElement("div");
    box.id = "room-search-plan-caps";
    box.setAttribute("aria-live", "polite");
    byId("room-search-go").after(box);
  }
  const lines = Object.values(caps || {}).map((value) => {
    const line = document.createElement("p");
    line.textContent = `切角上限縮到 ${metres(Number(value))} 公尺，門才放得下`;
    return line;
  });
  box.replaceChildren(...lines);
  box.hidden = !lines.length;
}

async function start() {
  if (fixedRoom()) {
    // 頁底那顆一般計算鈕算著時只是藏起來：這一份還在算就不再按它，免得同一份再開一筆（第 1 組 2-29）。
    if (typeof formRunning === "function" && formRunning()) {
      say("這一份正在算，這一次沒有再開一筆；等它算完，或先按「停止」", "notice");
      return;
    }
    byId("calculate")?.click();
    return;
  }
  const press = bottomPressed();
  if (inputBusy) { say(`${busyWords}，這一次沒有開始搜房型；等它做完再按一次`, "notice"); return; }
  const budget = Number(byId("room-search-budget").value);
  if (!Number.isInteger(budget) || budget < 1) { say("「最多幾題」要是 1 以上的整數", "notice"); byId("room-search-budget").focus(); return; }
  const range = roomRangeBody();
  const custom = window.customRanges?.();  // 自訂模式（custom_mode.js）開著才有：照自己填的四個範圍搜，不照模式表
  const rear = window.seatRearWanted?.();  // 座位離後牆至少（seat_rear.js）：null＝不限；undefined（清單讀不到）就不送、伺服器照預設
  const started = await storeThen(press, async (stored) => {
    await refreshAfterSave(stored.message);
    return api(`/api/search-jobs/schemes/${encodeURIComponent(stored.id)}/room-search`, "POST",
               {room_range: range, budget, seat_rear_min_m: rear, ...(custom ? {custom_ranges: custom} : {})});
  });
  if (!started) return;
  showPlanCaps(started.plan_caps);
  say(`已開始搜房型（最多 ${budget} 題，${eta(budget)}）`);
  drawnFor = null;
  await follow();
}

async function stop() {
  if (!job) return;
  try { await api(`/api/search-jobs/${job.job_id}/stop`, "POST", {}); } catch (error) { say(errorText(error), "notice"); }
  await follow();
}

// 「用第 N 間，下一步」：前端只寫回伺服器算好的那一間（房間、平面、分區／固定阻抗、擺位），不在前端重算；
// 房間定了就不再帶範圍去 02。
function fill(adopted, fallback) {
  // 候選圖顯示中回來的舊表單預覽不能在 show(null) 重畫時蓋回剛採用的斜牆材質，先標成已採用。
  window.planShapeAdopted?.(typeof shownPlan === "undefined" ? null : shownPlan);
  window.fillPlanShape(adopted.plan ?? null);
  if (adopted.surface_zones_by_wall) {
    scheme.scene.surface_zones_by_wall = structuredClone(adopted.surface_zones_by_wall);
    delete scheme.scene.impedance_pa_s_per_m_by_wall;
    if (typeof renderWalls === "function") renderWalls();
  } else if (adopted.impedance_pa_s_per_m_by_wall) {
    scheme.scene.impedance_pa_s_per_m_by_wall = structuredClone(adopted.impedance_pa_s_per_m_by_wall);
    delete scheme.scene.surface_zones_by_wall;
    if (typeof renderWalls === "function") renderWalls();
  }
  const set = (id, value, fireChange = true) => {
    const input = byId(id);
    if (!input || value === undefined) return;
    input.value = String(value);
    input.dispatchEvent(new Event("input", {bubbles: true}));
    if (fireChange) input.dispatchEvent(new Event("change", {bubbles: true}));
  };
  // 三邊先一起寫進格子再發 change：免得只改了 Lx 就觸發 elevation.js 照 (新Lx, 舊Ly, 舊Lz) 重縮分區。
  for (const key of ["Lx", "Ly", "Lz"]) set(`room-${key}`, adopted.room_m[key], false);
  for (const key of ["Lx", "Ly", "Lz"]) byId(`room-${key}`)?.dispatchEvent(new Event("change", {bubbles: true}));
  for (const [id, point] of Object.entries(adopted.speakers || {}))
    for (const axis of ["x", "y", "z"]) set(`speaker-${id}-${axis}`, point[axis]);
  // 主位先填：表單改主位時周圍點跟著平移，周圍點先填會被主位再搬一次（第 1 組 2-06）；主位填好再把每個周圍點填成那一間的。
  const primary = collect().receiver_set?.points?.find((point) => point.role === "primary")?.receiver_id;
  const serverReceivers = adopted.receivers || {};
  const hasMatchingReceiver = Object.keys(serverReceivers).some((id) => byId(`receiver-${id}-x`));
  const sourceReceivers = hasMatchingReceiver || !fallback?.receivers ? serverReceivers : fallback.receivers;
  const receivers = Object.entries(sourceReceivers).sort(([a], [b]) => (b === primary) - (a === primary));
  for (const [id, point] of receivers) ["x", "y", "z"].forEach((axis, i) => set(`receiver-${id}-${axis}`, point[i]));
}

document.addEventListener("click", (event) => {
  const link = event.target.closest?.("#to-step-02");
  const row = rooms?.rooms?.[chosen];
  if (!link || !row?.placed || document.body.dataset.step !== "01" || job?.scheme_id !== savedName()) return;
  if (window.planShapeInvalid?.()) { event.preventDefault(); event.stopImmediatePropagation(); return; }
  event.preventDefault();
  event.stopImmediatePropagation();
  // 這幾間是照另一個模式（另一個耳高）搜的：不把那個模式的座位、耳高存回方案（Astra 審 #1557 第 1 條）。
  const primary = collect().receiver_set?.points?.find((point) => point.role === "primary")?.position_m?.[2];
  if (Number.isFinite(rooms.ear_height_m) && !(Math.abs(Number(primary) - rooms.ear_height_m) < 1e-6)) {
    say("這幾間是照另一個模式搜的：換回那個模式再用，或重新搜房型", "notice");
    return;
  }
  const editStamp = () => [
    typeof editRevision === "number" ? editRevision : 0,
    typeof formEditRevision === "number" ? formEditRevision : 0,
    typeof zoneDesignGeneration === "number" ? zoneDesignGeneration : 0,
    window.zoneEditMark?.() ?? 0,
  ].join("|");
  const seq = ++adoptSeq, startedScheme = scheme, startedName = savedName();
  const startedJob = job.job_id, startedTrial = row.trial, startedEdit = editStamp();
  const still = () => seq === adoptSeq && scheme === startedScheme && savedName() === startedName
    && job?.job_id === startedJob && rooms?.rooms?.[chosen]?.trial === startedTrial
    && editStamp() === startedEdit;
  action(async () => {
    // 採用前再對一次清單：頁底那一場做完就不再追，別的分頁開了新的一場、或方案封存後建了同名的新方案，
    // 這一場就不是這份方案現在的那一場（逐塊審主線第一步 #8 複查，01 這一頁）。
    const listing = await getJson("/api/search-jobs");
    if (!still()) return;
    const newest = (listing.jobs || []).filter((item) => item.scheme_id === startedName && item.stage_one)
      .sort((a, b) => b.created_at - a.created_at)[0];
    if (newest?.job_id !== startedJob) {
      byId("room-search-note").textContent = "這份方案有更新的一場搜房型（可能是別的分頁開的），已換過去；看過再按";
      follow();
      return;
    }
    const sentScheme = collect();
    const withDesign = typeof planWithDesign === "function" ? planWithDesign(sentScheme) : sentScheme;
    const adoptBody = {scheme_id: startedName, job_id: startedJob, scheme: sentScheme};
    if (withDesign.zone_design) adoptBody.zone_design = withDesign.zone_design;
    const adopted = await api(`/api/search-jobs/${encodeURIComponent(startedJob)}/rooms/${startedTrial}/adopt`, "POST",
                              adoptBody);
    if (!still()) return;
    const press = bottomPressed();
    filling = true;
    try { fill(adopted, row.placed); } finally { filling = false; }
    show(null);
    const stored = await storeThen(press, async (saved) => saved);
    if (!stored) return;
    const url = new URL(link.href, location.href);
    for (const key of ["Lx", "Ly", "Lz", "Lx_low", "Ly_low", "Lz_low", "area"]) url.searchParams.delete(key);
    window.leavingAsked = true;  // 剛存好才走：app.js 的離頁那一問不跳
    location.href = url.pathname + url.search;
  });
}, true);

window.addEventListener("DOMContentLoaded", async () => {
  if (!byId("room-search")) return;
  byId("room-search").addEventListener("click", () => action(start));
  byId("room-search-stop").addEventListener("click", () => action(stop));
  byId("room-search-budget").addEventListener("input", () => { budgetTyped = true; renderGo(); });
  // 範圍那一排自己的聽者（room_range.js）可能比這裡晚掛：等它記好了再換字。
  for (const id of ["room-fields", "room-range", "plan-shape"]) byId(id)?.addEventListener("input", () => setTimeout(renderGo));
  // 房間那幾格（範圍改定時夾進去的也走這裡）、多角形六格、喇叭與座位座標
  for (const id of ["room-fields", "plan-shape", "speakers", "receivers"]) byId(id)?.addEventListener("input", edited);
  await loadDefaults();
  renderGo();
});
let followedName = null;
// room_facts.js 每重畫一次就叫這裡：換了方案才重新找那一場，其餘只換頁底那幾個字。
window.renderRoomSearch = () => {
  if (savedName() !== followedName) {
    adoptSeq += 1;
    followedName = savedName();
    job = null; rooms = null; drawnFor = null;
    live = null; liveAsked = null;  // 換了方案：上一份那一場的曲線不留（新方案沒存過名字時 follow 不會再畫）
    show(null);
    renderLive();
    byId("room-search-note").textContent = "";
    renderList();  // 右欄「搜房結果」那一格與圖下面的曲線一起收（新方案沒存過名字時 follow 不會再畫，Fable 審 #1685 第 1 條）
    follow();
  }
  renderGo();
};
})();
