"use strict";
// 01 頁底「確認，開始搜房型」與「搜房型結果」（#1342 設計稿 v50 起）。
// 有一邊是範圍：存好方案、整間房搜（gui/room_search.py 照進階參數清單補設定），最多幾題那一格旁邊寫約多久；
// 搜尋中每算完一批，3D 換成目前第一名那一間；搜完列細算的前幾間，點一間 3D 與主位頻響一起換，
// 「用第 N 間，下一步」把那一間的長寬高、喇叭、座位填回表單、存好再去 02。
// 三邊都固定：同一顆鈕換成「確認，算這間房」，就是 03 頁底「照現在牆上貼的算一次」那一顆。
(() => {
const byId = (id) => document.getElementById(id);
const POLL_MS = 5000;
const RUNNING = new Set(["starting", "searching", "finishing", "stopping"]);
let defaults = null;   // 進階參數清單：題數預設、每題約幾分鐘
let job = null;        // 這一份方案最新的那一場搜房型（伺服器的工作）
let rooms = null;      // /rooms 的回覆
let chosen = 0;        // 選中第幾間（rooms.rooms 的索引）
let shown = null;      // 3D 現在畫的那一間（null＝照表單）
let timer = null;
let budgetTyped = false;
let drawnFor = null;   // 清單畫給哪一場、哪一組名次（同一份不重畫，免得點選被洗掉）

const savedName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");
const fixedRoom = () => !Object.keys(window.roomRanges?.() || {}).length;
const metres = (value) => String(Number(value.toFixed(2)));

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

// 頁底那一組：固定房＝「確認，算這間房」、不寫題數；範圍＝最多幾題、約多久、橘鈕；搜尋中＝進度與停止。
function renderGo() {
  const fixed = fixedRoom(), go = byId("room-search"), budget = byId("room-search-budget");
  if (!go) return;
  if (!budgetTyped && defaults && budget.value === "") budget.value = defaults["room_search.budget"] ?? "";
  byId("room-search-budget-box").hidden = fixed || running();
  byId("room-search-stop").hidden = !running() || !job.actions?.stop;
  go.hidden = running();
  go.textContent = fixed ? "確認，算這間房" : "確認，開始搜房型";
  const text = running()
    ? `${job.state === "finishing" ? "細算前幾間中" : job.state === "stopping" ? "停止中" : "搜房型中"}` +
      (rooms ? ` · 已算 ${rooms.asked}／${rooms.budget} 題` : "")
    : fixed ? "" : eta(Number(budget.value));
  byId("room-search-eta").textContent = text;
  const link = byId("to-step-02"), row = rooms?.rooms?.[chosen];
  link.textContent = row && row.placed ? `用第 ${chosen + 1} 間，下一步` : "下一步";
}

// ---- 搜房型結果 ----

function chart(row) {
  const box = byId("room-search-chart");
  box.replaceChildren();
  if (!row.curves) return;
  const W = 640, H = 200, L = 40, R = 10, T = 10, B = 26;
  const lo = Math.log10(20), hi = Math.log10(200);
  const x = (f) => L + (Math.log10(f) - lo) / (hi - lo) * (W - L - R);
  const points = row.curves.flatMap((curve) => curve.points.filter(([f]) => f >= 20 && f <= 200));
  if (!points.length) return;
  const top = Math.ceil(Math.max(...points.map((p) => p[1])) / 5) * 5, bottom = Math.floor(Math.min(...points.map((p) => p[1])) / 5) * 5;
  const span = Math.max(5, top - bottom);
  const y = (db) => T + (top - db) / span * (H - T - B);
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "主位頻響 20 到 200 Hz");
  const add = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
  };
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const grid = css("--line") || "#4d5056", faint = css("--faint") || "#a3a7ae";
  for (const f of [20, 50, 100, 200]) {
    add("line", {x1: x(f), x2: x(f), y1: T, y2: H - B, stroke: grid});
    add("text", {x: x(f), y: H - 8, "font-size": 11, fill: faint, "text-anchor": "middle"}, `${f}`);
  }
  for (let db = bottom; db <= top; db += span > 20 ? 10 : 5) {
    add("line", {x1: L, x2: W - R, y1: y(db), y2: y(db), stroke: grid});
    add("text", {x: L - 6, y: y(db) + 4, "font-size": 11, fill: faint, "text-anchor": "end"}, `${db}`);
  }
  row.curves.forEach((curve, index) => {
    const line = curve.points.filter(([f]) => f >= 20 && f <= 200).map(([f, db]) => `${x(f).toFixed(1)},${y(db).toFixed(1)}`);
    // 橘色只給大步驟鈕：左聲道白實線、右聲道灰虛線。
    add("polyline", {points: line.join(" "), fill: "none", stroke: index ? (css("--faint") || "#a3a7ae") : (css("--ink") || "#e4e5e7"),
      "stroke-width": 1.6, "stroke-dasharray": index ? "5 4" : "none"});
  });
  box.append(svg);
}

async function choose(index) {
  chosen = index;
  const row = rooms.rooms[index];
  for (const [i, button] of [...byId("room-search-list").querySelectorAll("button")].entries())
    button.setAttribute("aria-pressed", String(i === index));
  const pick = byId("room-search-pick");
  pick.replaceChildren();
  if (!row.placed) {
    pick.textContent = `第 ${index + 1} 間：${row.problem || "讀不回"}`;
    byId("room-search-chart").replaceChildren();
  } else {
    const [l, w, h] = row.room_m;
    const name = document.createElement("b");
    name.textContent = `第 ${index + 1} 間 · ${metres(l)} × ${metres(w)} × ${metres(h)} m`;
    const facts = document.createElement("span");
    facts.textContent = `主位離前牆 ${metres(row.seat_from_front_m)} m　低頻起伏 ${row.principal_db.toFixed(1)} dB`;
    pick.append(name, facts);
    shown = row.placed;
    window.drawRoom3d?.();
    // 回來時還是同一場、同一間才畫或講：只核第幾間的話，前一場同一名次的頻響晚到會蓋掉這一場的（主線審查第一步第 22b 條，同 02 的 22a）。
    const asked = job.job_id;
    const still = () => chosen === index && job?.job_id === asked && rooms?.rooms?.[index]?.trial === row.trial;
    if (!row.curves) {
      try {
        const reply = await fetch(`/api/search-jobs/${job.job_id}/rooms/${row.trial}`, {cache: "no-store"});
        const data = await reply.json();
        if (!reply.ok) throw new Error(data.error || `狀態 ${reply.status}`);
        row.curves = data.curves;
      } catch (error) {
        if (still()) byId("room-search-note").textContent = `第 ${index + 1} 間的頻響讀不到：${error.message}`;
      }
    }
    if (still()) chart(row);
  }
  renderGo();
}

function renderList() {
  const section = byId("room-search-result");
  const list = rooms?.rooms || [];
  section.hidden = !list.length;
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
  choose(0);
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
  let failed = false;
  try {
    const listing = await getJson("/api/search-jobs");
    const mine = (listing.jobs || []).filter((item) => item.scheme_id === name && item.stage_one)
      .sort((a, b) => b.created_at - a.created_at)[0] || null;
    if (savedName() !== name || turn !== follows) return;
    // 找到的是另一場：先丟掉上一場的房型與選的那一間，新那一場的房型讀不到也不准留著給人採用（主線審查第一步第 23 條，
    // 同 02 的 #1137 r2-N1）。
    if (mine?.job_id !== job?.job_id) {
      job = mine; rooms = null; chosen = 0; shown = null; drawnFor = null;
      window.drawRoom3d?.();
    }
    const found = mine?.search_id ? await getJson(`/api/search-jobs/${mine.job_id}/rooms`) : null;
    if (savedName() !== name || turn !== follows) return;  // 等房型清單時換了方案或又追了一次：歸後來那一次管，不畫、不留
    job = mine;
    rooms = found;
  } catch (error) {
    if (turn !== follows) return;
    failed = true;
    byId("room-search-note").textContent = `搜房型的進度讀不到：${error.message}`;
  }
  if (running() && rooms?.best && !rooms.rooms.length) { shown = rooms.best; window.drawRoom3d?.(); }
  if (!rooms?.rooms?.length && !running()) shown = null;
  renderList();
  renderGo();
  // 讀不到也繼續追（第 23 條）：那一場搜完了也一樣，不然新那一場的房型要等人重新整理才看得到。
  if (running() || failed) timer = setTimeout(follow, POLL_MS);
}

// 3D 要畫的那一份（room3d.js 問這裡）：選了一間或搜尋中的第一名就換成那一間，座位點跟著那一間走；不然照表單。
window.room3dScheme = () => {
  if (!shown || typeof scheme === "undefined" || !scheme) return null;
  const points = (scheme.receiver_set?.points || []).map((point) =>
    ({...point, position_m: shown.receivers?.[point.receiver_id] ?? point.position_m}));
  return {...scheme, scene: {...scheme.scene, room_m: shown.room_m}, speakers: {...scheme.speakers, ...shown.speakers},
    receiver_set: {...scheme.receiver_set, points}};
};

function roomRangeBody() {
  const range = {...window.roomRanges()};
  const area = Number(new URLSearchParams((window.roomRangeQuery?.() || "").replace(/^&/, "")).get("area"));
  if (Number.isFinite(area) && area > 0) range.min_floor_area_m2 = area;
  return range;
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
  const started = await storeThen(press, async (stored) => {
    await refreshAfterSave(stored.message);
    return api(`/api/search-jobs/schemes/${encodeURIComponent(stored.id)}/room-search`, "POST", {room_range: range, budget});
  });
  if (!started) return;
  say(`已開始搜房型（最多 ${budget} 題，${eta(budget)}）`);
  drawnFor = null;
  await follow();
}

async function stop() {
  if (!job) return;
  try { await api(`/api/search-jobs/${job.job_id}/stop`, "POST", {}); } catch (error) { say(errorText(error), "notice"); }
  await follow();
}

// 「用第 N 間，下一步」：那一間的長寬高、喇叭、每一個座位點填回表單（照一格一格改的路走），存好才去 02；
// 房間定了就不再帶範圍去 02。
function fill(row) {
  const set = (id, value) => {
    const input = byId(id);
    if (!input || value === undefined) return;
    input.value = String(value);
    input.dispatchEvent(new Event("input", {bubbles: true}));
    input.dispatchEvent(new Event("change", {bubbles: true}));
  };
  for (const key of ["Lx", "Ly", "Lz"]) set(`room-${key}`, row.placed.room_m[key]);
  for (const [id, point] of Object.entries(row.placed.speakers)) for (const axis of ["x", "y", "z"]) set(`speaker-${id}-${axis}`, point[axis]);
  // 主位先填：表單改主位時周圍點跟著平移，周圍點先填會被主位再搬一次（第 1 組 2-06）；主位填好再把每個周圍點填成那一間的。
  const primary = collect().receiver_set?.points?.find((point) => point.role === "primary")?.receiver_id;
  const receivers = Object.entries(row.placed.receivers).sort(([a], [b]) => (b === primary) - (a === primary));
  for (const [id, point] of receivers) ["x", "y", "z"].forEach((axis, i) => set(`receiver-${id}-${axis}`, point[i]));
}

document.addEventListener("click", (event) => {
  const link = event.target.closest?.("#to-step-02");
  const row = rooms?.rooms?.[chosen];
  if (!link || !row?.placed || document.body.dataset.step !== "01" || job?.scheme_id !== savedName()) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  // 這幾間是照另一個模式（另一個耳高）搜的：不把那個模式的座位、耳高存回方案（Astra 審 #1557 第 1 條）。
  const primary = collect().receiver_set?.points?.find((point) => point.role === "primary")?.position_m?.[2];
  if (Number.isFinite(rooms.ear_height_m) && !(Math.abs(Number(primary) - rooms.ear_height_m) < 1e-6)) {
    say("這幾間是照另一個模式搜的：換回那個模式再用，或重新搜房型", "notice");
    return;
  }
  action(async () => {
    // 採用前再對一次清單：頁底那一場做完就不再追，別的分頁開了新的一場、或方案封存後建了同名的新方案，
    // 這一場就不是這份方案現在的那一場（逐塊審主線第一步 #8 複查，01 這一頁）。
    const listing = await getJson("/api/search-jobs");
    const newest = (listing.jobs || []).filter((item) => item.scheme_id === job.scheme_id && item.stage_one)
      .sort((a, b) => b.created_at - a.created_at)[0];
    if (newest?.job_id !== job.job_id) {
      byId("room-search-note").textContent = "這份方案有更新的一場搜房型（可能是別的分頁開的），已換過去；看過再按";
      follow();
      return;
    }
    const press = bottomPressed();
    fill(row);
    shown = null;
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
  for (const id of ["room-fields", "room-range"]) byId(id)?.addEventListener("input", () => setTimeout(renderGo));
  await loadDefaults();
  renderGo();
});
let followedName = null;
// room_facts.js 每重畫一次就叫這裡：換了方案才重新找那一場，其餘只換頁底那幾個字。
window.renderRoomSearch = () => {
  if (savedName() !== followedName) {
    followedName = savedName();
    job = null; rooms = null; shown = null; drawnFor = null;
    follow();
  }
  renderGo();
};
})();
