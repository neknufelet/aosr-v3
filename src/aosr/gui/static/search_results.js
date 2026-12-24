"use strict";
// 02 搜擺位：顯示選定的一場，或跟著這份方案最近的搜尋。
(() => {
const byId = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const POLL_MS = 5000;
const summary = window.placementProgress;
const query = new URLSearchParams(window.location?.search);
const pinned = query.get("run");
const saved = query.get("saved");
const historyMode = Boolean(pinned || saved);
let restart = query.has("restart");
if (historyMode) document.body.dataset.placementDetail = "";
const RUNNING = new Set(["starting", "searching", "finishing", "stopping"]);
let job = null;
let data = null;
let chosen = 0;
let drawnFor = null;
let timer = null;
let followed = null;  // 頁底最後追的是哪一份方案（頁面方案名字暫時是空的時候，停止照這一份核）
let follows = 0;      // follow() 第幾次：只收最新那一次，舊的那次晚到不准寫進排名（主線審查第一步第 21 條）
let applying = false; // 正在把選的那一組寫回方案（等完右欄存檔之後、到進 03 為止）：右欄這段時間不收新改動（包一複查 L-b）
const WRITING = "寫回方案中…";  // 寫回那一段頁底那一句：去 03 沒成、放下旗子時只清這一句，別的訊息不動（Fable 複查第 1 點）
const details = new Map();
// 第 1 輪審查返工（PR #2011）：
// - adopting：按下採用那一刻凍結的那一組（第幾組、哪一場、哪一題、總代價、用途）；寫回、網址與 sessionStorage 都照它，
//   這段時間卡片不換組（F3）。進 03 之前不放下（同 applying）。
// - chooseTurn：每讀一次那一組的圖就加一（同一組重入也算）；晚回的舊成功或舊失敗一律不畫（F6）。failures：讀不到的那幾組。
let adopting = null;
let chooseTurn = 0;
const failures = new Map();
const READ_FAILED = "方案沒讀到，這一組沒有寫回；請在頂列再按「讀這份」";
let rereadFor = null;  // 上面那一句是替哪一份方案講的：同一份重讀成了就換成「讀回來了、可以再採用」（F11）
// 等右欄那一串存檔做完：另開一個 Promise 接結果，不把這一按直接掛在那一串後面。只有一個人在等時，瀏覽器的非同步堆疊會把右欄存好之後
// 自己的重讀算成「這一按開的」（第二下早就擋掉、不再跟著等）；晚回覆考卷照堆疊數這一按開了幾次寫回。
// resolve 包一層再交出去：直接交 resolve，瀏覽器照樣順著接回這一按。
const apart = (promise) => new Promise((resolve) => { promise.then((value) => resolve(value), () => resolve(false)); });
const STALE_WORDS = "用途或門窗處置改過，這一組沒有寫回；要重新搜才能用";
let preview = null;
let latestJobId = null;
const rowsUrl = () => saved ? `/api/placement-runs/${encodeURIComponent(saved)}/placements`
  : `/api/search-jobs/${encodeURIComponent(job.job_id)}/placements`;
const showPreview = () => Number.isInteger(data?.best_trial)
  && (running() || (!data?.rows?.length && !data?.read_errors?.length));
const jobKey = (item) => item?.job_id ?? item?.search_id;


const fixed = (value, digits = 1) => (Number.isFinite(value) ? value.toFixed(digits) : "—");
const metres = (value) => (Number.isFinite(value) ? String(Number(value.toFixed(2))) : "—");
const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

async function getJson(path, options = {}) {
  const reply = await fetch(path, {cache: "no-store", ...options});
  const body = await reply.json().catch(() => ({error: `伺服器出錯（狀態 ${reply.status}）`}));
  // 方案存不進去（422）時原因放在 problems（每一條有 text），不在 error：照那幾句講，不准只剩「狀態 422」（老闆 12-06）。
  const problems = Array.isArray(body.problems) ? body.problems.map((item) => item?.text).filter(Boolean).join("；") : "";
  if (!reply.ok) throw new Error(body.error || problems || `伺服器出錯（狀態 ${reply.status}）`);
  return body;
}

function svg(width, height, label) {
  const node = document.createElementNS(SVG, "svg");
  node.setAttribute("viewBox", `0 0 ${width} ${height}`);
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", label);
  node.add = (tag, attrs, text) => {
    const item = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, String(value));
    if (text !== undefined) item.textContent = text;
    node.append(item);
    return item;
  };
  return node;
}

function note(text) { byId("pr-note").textContent = text; note.last = text; }

// ---- 收斂 ----

function convergence() {
  const trials = data?.trials || [];
  const box = byId("pr-conv-chart");
  box.replaceChildren();
  if (!Number.isInteger(data?.best_trial) || trials.length < 2) return;
  const W = 300, H = 40, scores = trials.map(([, score]) => score);
  const low = Math.min(...scores), high = Math.max(...scores), span = high - low || 1;
  const last = Math.max(...trials.map(([n]) => n), (data.finished || 1) - 1, 1);
  const x = (n) => 2 + n / last * (W - 4), y = (score) => 4 + (score - low) / span * (H - 8);   // 分數越低越好：好的在上面
  const chart = svg(W, H, "收斂：每一題的分數與到目前最好");
  const faint = css("--faint", "#a3a7ae"), ink = css("--ink", "#e4e5e7");
  chart.add("line", {x1: 0, x2: W, y1: H - 1, y2: H - 1, stroke: css("--line-strong", "#6b6f76")});
  for (const [n, score] of trials) chart.add("circle", {cx: x(n), cy: y(score), r: 1.3, fill: faint});
  let best = Infinity;
  const line = [];
  for (const [n, score] of [...trials].sort((a, b) => a[0] - b[0])) {
    if (score < best) { if (line.length) line.push(`${x(n).toFixed(1)},${y(best).toFixed(1)}`); best = score; }
    line.push(`${x(n).toFixed(1)},${y(best).toFixed(1)}`);
  }
  line.push(`${x(last).toFixed(1)},${y(best).toFixed(1)}`);
  chart.add("polyline", {points: line.join(" "), fill: "none", stroke: ink, "stroke-width": 1.4});
  chart.add("line", {x1: x(data.best_trial), x2: x(data.best_trial), y1: 0, y2: H, stroke: ink, "stroke-dasharray": "2 2"});
  box.append(chart);
}

// ---- 前 5 組 ----

const winnerUnreadable = () => data?.read_errors?.[0]?.rank === 1;
const choiceLabel = (index) => winnerUnreadable() ? `備選 ${index + 1}` : `第 ${index + 1} 組`;

// 卡片上那三格（#2009）：數字與單位綁在一起不斷行，量不到寫「—」。
function rowWhere(row) {
  const params = row.params, where = document.createElement("span");
  where.className = "where num";
  const parts = params ? [["離前牆", params.front_distance], ["間距", params.spacing], ["離喇叭", params.listening_distance]] : [];
  for (const [word, value] of parts) {
    const cell = document.createElement("span"), name = document.createElement("small");
    name.textContent = word;
    cell.append(name, Number.isFinite(value) ? `${metres(value)}\u00a0m` : "—");
    where.append(cell);
  }
  if (!params) where.textContent = "原方案位置";
  return where;
}

function rowPosition(row) {
  const params = row.params;
  const distance = (value) => Number.isFinite(value) ? `${metres(value)} m` : "—";
  return params ? `離前牆 ${distance(params.front_distance)} · 間距 ${distance(params.spacing)} · 聆聽 ${distance(params.listening_distance)}`
    : "原方案位置";
}

function renderReadErrors(errors) {
  const list = byId("pr-read-errors");
  list.hidden = !errors.length;
  list.replaceChildren(...errors.map(({rank, trial, problem}) => {
    const item = document.createElement("li");
    const name = rank === 1 ? "細算第一名" : `細算第 ${rank} 名`;
    item.textContent = `${name}（${trial === null ? "原方案" : `試算 ${trial}`}）：${problem}`;
    return item;
  }));
}

function renderList() {
  const raw = showPreview(), rows = (raw ? data.search_rows : data.rows) || [];
  const key = JSON.stringify([jobKey(job), raw, winnerUnreadable(), rows]);
  if (key === drawnFor) return;
  drawnFor = key;
  chosen = winnerUnreadable() ? -1 : Math.max(0, Math.min(chosen, rows.length - 1));
  byId("pr-ranking-title").textContent = running() ? "目前前幾名" : raw ? "前幾名" : `這間房搜出的擺位（第 1～${rows.length} 組）`;
  byId("pr-list").replaceChildren(...rows.map((row, index) => {
    const item = document.createElement("li"), button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(index === chosen));
    const name = document.createElement("span"), numbers = document.createElement("span");
    const label = raw ? `第 ${index + 1} 組` : choiceLabel(index);
    name.textContent = `${label} · ${rowPosition(row)}` + (Number.isInteger(row.trial) ? ` · 第 ${row.trial + 1} 題` : "");
    numbers.className = "num cost";
    numbers.textContent = row.problem ? "這組資料暫時無法顯示" : `總代價 ${fixed(row.total, 3)}`;
    if (raw) item.append(name, numbers);
    else {
      // 卡片（#2009）：第一行「第 N 組 · 總代價」，第二行離前牆、間距、離喇叭三格；完整那一句留給讀屏與滑過。
      name.textContent = label;
      name.className = "name";
      button.title = `${label} · ${rowPosition(row)}` + (Number.isInteger(row.trial) ? ` · 第 ${row.trial + 1} 題` : "");
      button.append(name, numbers, rowWhere(row));
      button.onclick = () => { if (!adopting) choose(index); };
      item.append(button);
    }
    return item;
  }));
  if (raw) return;
  if (rows[chosen]) choose(chosen);
  else renderPlacement({problem: "請先選一組備選。"}, "");
}

function lowChart(curves, original = null) {
  const box = byId("pr-lf");
  box.replaceChildren();
  if (!curves?.some((curve) => curve.points.length)) {
    box.textContent = curves ? "這一組沒有存頻響" : "這一次沒有存下頻率曲線";
    return;
  }
  const points = [...curves, ...(original ? [original] : [])].flatMap((curve) => curve.points).filter(([, db]) => Number.isFinite(db));
  if (!points.length) { box.textContent = "這一組頻響量不到"; return; }
  const W = 640, H = 330, L = 40, R = 10, T = 10, B = 26;
  const lo = Math.log10(20), hi = Math.log10(200);
  const x = (f) => L + (Math.log10(f) - lo) / (hi - lo) * (W - L - R);
  // 主位可量時用主位平均當 0 dB；否則用可量點的平均，並標明主位量不到。
  const primary = curves.find((curve) => curve.primary) || curves[0];
  const primaryPoints = primary.points.filter(([, db]) => Number.isFinite(db));
  const reference = primaryPoints.length ? primaryPoints : points;
  const mean = reference.reduce((sum, [, db]) => sum + db, 0) / reference.length;
  if (!primaryPoints.length) box.textContent = "主位量不到";
  const shifted = points.map(([, db]) => db - mean);
  const top = Math.max(10, Math.ceil(Math.max(...shifted) / 5) * 5), bottom = Math.min(-10, Math.floor(Math.min(...shifted) / 5) * 5);
  const y = (db) => T + (top - db) / (top - bottom) * (H - T - B);
  const chart = svg(W, H, "主位與周圍座位頻率曲線 20 到 200 Hz");
  const grid = css("--line", "#4d5056"), faint = css("--faint", "#a3a7ae"), ink = css("--ink", "#e4e5e7");
  for (const f of [20, 50, 100, 200]) chart.add("text", {x: x(f), y: H - 8, "font-size": 11, fill: faint, "text-anchor": f === 200 ? "end" : "middle"}, f === 200 ? "200 Hz" : `${f}`);
  for (let db = bottom; db <= top; db += 10) {
    chart.add("line", {x1: L, x2: W - R, y1: y(db), y2: y(db), stroke: grid});
    chart.add("text", {x: L - 6, y: y(db) + 4, "font-size": 11, fill: faint, "text-anchor": "end"}, db > 0 ? `+${db}` : `${db}`);
  }
  const draw = (curve, attrs) => {
    let segment = [];
    const finish = () => {
      if (!segment.length) return;
      chart.add("polyline", {points: segment.join(" "), fill: "none", ...attrs, "data-seat": curve.receiver});
      if (segment.length === 1) {
        const [cx, cy] = segment[0].split(",");
        chart.add("circle", {cx, cy, r: 2, fill: attrs.stroke, "data-seat": curve.receiver});
      }
      segment = [];
    };
    for (const [f, db] of curve.points) {
      if (Number.isFinite(db)) segment.push(`${x(f).toFixed(1)},${y(db - mean).toFixed(1)}`);
      else finish();
    }
    finish();
  };
  for (const curve of curves.filter((item) => !item.primary))
    draw(curve, {stroke: faint, "stroke-width": 1, "stroke-opacity": 0.75});
  if (original) draw(original, {stroke: faint, "stroke-width": 1.6, "stroke-dasharray": "4 4"});
  draw(primary, {stroke: ink, "stroke-width": 2});
  box.append(chart);
}

// 顫動那一句：有警報列牆；只有部分頻帶量得到時要講還有幾個沒判，不准寫「無」（#1843）。
function flutterText({flutter, flutter_evaluated: judged, flutter_unassessed_bands: missing = 0}) {
  if (flutter.length) return flutter.join("、") + (missing ? `（另有 ${missing} 個頻帶量不到）` : "");
  if (judged === false) return "量不到";
  return missing ? `部分未判（還有 ${missing} 個頻帶量不到）` : "無";
}
// 搜完的結果區只在有事要講時接這一句（placement_view.js）；沒存反射、沒有警報也沒有沒判的，回空字串。
window.placementFlutterText = (reflections) => {
  const text = reflections?.flutter ? flutterText(reflections) : "無";
  return text === "無" ? "" : `顫動回音 ${text}`;
};

function reflectionChart(reflections) {
  const box = byId("pr-refl");
  box.replaceChildren();
  const summary = byId("pr-refl-sum");
  if (reflections.error) { summary.textContent = ""; box.textContent = reflections.error; return; }
  const paths = reflections.paths;
  const strongest = paths.reduce((best, path) => (!best || path.level_db > best.level_db ? path : best), null);
  summary.textContent = `最強 ${strongest ? `${fixed(strongest.level_db)} dB（${strongest.walls.join("→")}）` : "—"}　` +
    `顫動回音 ${flutterText(reflections)}`;
  const W = 640, H = 200, L = 40, R = 10, T = 22, B = 26, span = 20;
  const end = Math.max(span, Math.ceil(reflections.window_ms / 5) * 5);
  const x = (ms) => L + ms / end * (W - L - R), y = (db) => T + -db / 30 * (H - T - B);
  const chart = svg(W, H, "主位早期反射，比直達聲低多少");
  const grid = css("--line", "#4d5056"), faint = css("--faint", "#a3a7ae"), ink = css("--ink", "#e4e5e7"), acc = css("--acc", "#f39a5b");
  for (const db of [0, -10, -20, -30]) {
    chart.add("line", {x1: L, x2: W - R, y1: y(db), y2: y(db), stroke: grid});
    chart.add("text", {x: L - 6, y: y(db) + 4, "font-size": 11, fill: faint, "text-anchor": "end"}, `${db}`);
  }
  for (let ms = 0; ms <= end; ms += 5) {
    chart.add("text", {x: x(ms), y: H - 8, "font-size": 11, fill: faint, "text-anchor": ms + 5 > end ? "end" : "middle"}, ms + 5 > end ? `${ms} ms` : `${ms}`);
  }
  const thresholds = new Map();
  for (const [zone, value] of Object.entries(reflections.thresholds_db || {all: reflections.threshold_db})) {
    if (!thresholds.has(value)) thresholds.set(value, []);
    const label = reflections.threshold_labels?.[zone];
    if (label) thresholds.get(value).push(label);
  }
  for (const [threshold, labels] of thresholds) {
    chart.add("line", {x1: L, x2: W - R, y1: y(threshold), y2: y(threshold), stroke: acc, "stroke-dasharray": "5 4"});
    const label = thresholds.size === 1 ? "要低於這條" : `${labels.join("／")} · 要低於這條`;
    chart.add("text", {x: W - R, y: y(threshold) - 5, "font-size": 11, fill: acc, "text-anchor": "end"}, label);
  }
  chart.add("line", {x1: x(0), x2: x(0), y1: y(-30), y2: y(0), stroke: ink, "stroke-width": 1.6});
  chart.add("circle", {cx: x(0), cy: y(0), r: 2.6, fill: ink});
  chart.add("text", {x: x(0) + 6, y: y(0) + 4, "font-size": 11.5, fill: ink}, "直達");
  const clip = (db) => Math.max(-30, Math.min(0, db));
  // 一次反射每一面牆只寫一次名字（兩支喇叭各有一條，寫在較強那一條上）。
  const named = new Map();
  for (const path of paths) if (path.order === 1 && !(named.get(path.walls[0])?.level_db >= path.level_db)) named.set(path.walls[0], path);
  for (const path of [...paths].sort((a, b) => b.order - a.order)) {
    const first = path.order === 1, colour = path.over ? acc : first ? ink : faint;
    chart.add("line", {x1: x(path.delay_ms), x2: x(path.delay_ms), y1: y(-30), y2: y(clip(path.level_db)),
                       stroke: colour, "stroke-width": first ? 1.6 : 1, "data-over": String(path.over)});
    if (first) chart.add("circle", {cx: x(path.delay_ms), cy: y(clip(path.level_db)), r: 2.6, fill: colour});
  }
  // 牆名照時間排，跟前一個字擠在一起就往上疊一行。
  const placed = [];
  for (const path of [...named.values()].sort((a, b) => a.delay_ms - b.delay_ms)) {
    const at = x(path.delay_ms);
    let top = y(clip(path.level_db)) - 7;
    while (placed.some((other) => Math.abs(other.x - at) < 34 && Math.abs(other.y - top) < 13)) top -= 13;
    placed.push({x: at, y: top});
    chart.add("text", {x: at, y: top, "font-size": 11.5, fill: path.over ? acc : css("--soft", "#c4c7cb"), "text-anchor": "middle"}, path.walls[0]);
  }
  box.append(chart);
}

function renderPlacement(detail, caption, facts = detail) {
  byId("pr-pick").textContent = caption;
  const metrics = [["主位低頻起伏", facts?.ripple_db], ["座位之間差多少", facts?.seats_db],
    ["最強早期反射", facts?.reflection_db]];
  const measured = metrics.filter(([, value]) => Number.isFinite(value))
    .map(([label, value]) => `${label} ${fixed(value)} dB`);
  if (Number.isFinite(facts?.total)) measured.unshift(`合分 ${fixed(facts.total, 2)}`);
  byId("pr-facts").textContent = measured.join("　");
  byId("pr-detail").hidden = !detail && !facts;
  byId("pr-original-note").textContent = detail?.original ? "灰虛線為原本的位置。" :
    detail?.curves?.some((curve) => curve.points.length) ? "這一次沒有存下原本位置的頻率曲線。" : "";
  const empty = byId("pr-room-empty");
  empty.hidden = Boolean(detail?.placed);
  empty.textContent = detail?.problem || "這一次沒有存下擺法。";
  byId("room-3d").hidden = !detail?.placed;
  lowChart(detail?.curves, detail?.original);
  if (detail?.reflections) reflectionChart(detail.reflections);
  else {
    byId("pr-refl").textContent = "這一次沒有存下早期反射";
    byId("pr-refl-sum").textContent = "";
  }
  window.drawSearchPlan?.();
  window.drawRoom3d?.();
  window.drawPlacementBoard?.();
}

async function choose(index) {
  const turn = ++chooseTurn;
  chosen = index;
  const row = data.rows[index];
  for (const [i, button] of [...byId("pr-list").querySelectorAll("button")].entries())
    button.setAttribute("aria-pressed", String(i === index));
  const caption = `${choiceLabel(index)} · ${rowPosition(row)}`;
  renderGo();
  if (row.problem) {
    renderPlacement(null, caption, row);
    showIssue(row.problem);
    return;
  }
  const trial = row.trial ?? "baseline", asked = jobKey(job), key = `${asked}:${trial}`;
  const still = () => turn === chooseTurn && chosen === index && jobKey(job) === asked && !showPreview()
    && (data?.rows?.[index]?.trial ?? "baseline") === trial;
  if (!details.has(key)) {
    failures.delete(key);
    renderPlacement(null, caption, row);
    let found;
    try {
      found = await getJson(`${rowsUrl()}/${trial}`);
    } catch (error) {
      // 讀不到：只有最新那一次才記、才講（圖區直接寫原因、給「重試」；placement_view.js）。
      if (still()) { failures.set(key, error.message); showIssue(error.message); window.drawPlacementBoard?.(); }
      return;
    }
    if (!still()) return;
    details.set(key, found);
  }
  if (still()) {
    const detail = details.get(key);
    showIssue(detail?.detail || "");
    renderPlacement(detail, caption, row);
  }
}

function showIssue(text) {
  byId("pr-read-issue").textContent = text;
}

async function drawSearchBest(turn) {
  const trial = data.best_trial, best = data.search_rows?.find((row) => row.trial === trial);
  const distances = best?.params ? rowPosition(best) : "";
  const caption = [`第 ${trial + 1} 題`, distances].filter(Boolean).join(" · ");
  try {
    const found = await getJson(`${rowsUrl()}/search-${trial}`);
    if (turn !== follows) return;
    preview = found;
    showIssue(found.detail || "");
  } catch (error) {
    if (turn !== follows) return;
    preview = null;
    showIssue(error.message);
  }
  renderPlacement(preview, caption);
}

// ---- 頁底：搜的時候進度與停止；搜完「用第 N 組，下一步」 ----

function running() { return Boolean(job && RUNNING.has(job.state)); }

// 頁面現在是哪一份方案。名字暫時是空的（重讀方案那一段，重讀失敗就一直空著）時，頂列下拉還是頁底最後追的那一份
// 才照那一份算（包一審查 M1）；下拉已換成別份（換讀的路上、或換讀失敗）就算沒有，不准退回上一份（包一複查 N1）。
const pageScheme = () => window.searchSchemeName?.() ?? (byId("scheme-pick")?.value === followed ? followed : null);

function renderGo() {
  const go = byId("use-first"), rows = data?.rows || [];
  const usable = !saved && !restart && !running() && rows[chosen] && !rows[chosen].problem
    && (!pinned || job?.job_id === latestJobId);
  const pendingLabel = rows.length ? "選一組備選後繼續" : "沒有可採用的擺位";
  go.textContent = usable ? `用${choiceLabel(chosen)}，下一步` : winnerUnreadable() ? pendingLabel : "用第 1 組，下一步";
  // 用途或門窗處置改過、還沒重新搜（#2009 P0）：卡片照樣能點來比，採用鈕原生停用（滑鼠、Enter 都不會走），頁底那一句跟黃框同一個狀態。
  const stale = Boolean(usable && window.placementStale?.()?.stale);
  go.disabled = stale;
  go.setAttribute("aria-disabled", String(!usable || stale));
  const foot = byId("pr-stale-foot");
  if (foot) foot.hidden = !stale;
  byId("budget-box").hidden = running();
  byId("start").hidden = running();
  byId("pr-stop").hidden = !running() || !job.actions?.stop;
  byId("pr-resume").hidden = !summary.canResume(job);
}

function renderProgress() {
  const top = byId("pr-top"), visuals = byId("pr-visuals"), canvas = byId("room-3d");
  const show = Boolean(job && (!restart || running()));
  top.hidden = !show && !historyMode;
  if (visuals.hidden === show) {
    visuals.hidden = !show;
    byId(show ? "pr-room-picture" : "ss-room-picture").append(canvas);
    canvas.hidden = show ? !window.searchChosenPlacement() : byId("view-3d").getAttribute("aria-pressed") !== "true";
  }
  if (!show) {
    byId("pr-run-name").textContent = "";
    byId("pr-restart").hidden = true;
    if (historyMode) {
      byId("pr-title").textContent = "暫時無法顯示這次搜尋";
      byId("pr-meter").hidden = true;
      for (const id of ["pr-conv", "pr-reason", "pr-end-count", "pr-conv-chart"]) byId(id).textContent = "";
    }
    return;
  }
  const progressData = data || job.progress;
  const info = summary.describe(job, progressData);
  const meter = byId("pr-meter");
  meter.max = data?.budget || job.progress?.budget || 1;
  if (Number.isInteger(progressData?.finished)) meter.value = progressData.finished;
  else meter.removeAttribute("value");
  meter.hidden = !Number.isInteger(progressData?.budget) && !info.isRunning;
  top.dataset.tone = info.ended ? "stopped" : info.isRunning ? (info.settled ? "settled" : "live") : "done";
  byId("pr-title").textContent = info.heading;
  byId("pr-conv").textContent = info.verdict;
  const refusal = job.state === "interrupted" && query.get("job") !== job.job_id ? job.resume_refusal : null;
  byId("pr-reason").textContent = [info.reason, refusal].filter(Boolean).join("。");
  const ran = info.isRunning && Number.isFinite(data?.elapsed_s) ? ` · 跑了 ${window.durationWords(data.elapsed_s)}` : "";
  const left = info.isRunning && Number.isFinite(data?.remaining_s) && data.finished < data.budget
    ? ` · 約剩 ${window.durationWords(data.remaining_s)}` : "";
  const finishing = job.state === "finishing" ? " · 正在仔細重新算" : "";
  byId("pr-progress").hidden = !info.isRunning;
  byId("pr-progress-text").textContent = [info.count, ran, left, finishing].join("");
  const endedAt = summary.date(job.steps?.at(-1)?.finished_at);
  const duration = Number.isFinite(data?.search_seconds) ? `搜尋共 ${window.durationWords(data.search_seconds)}` : "";
  byId("pr-end-count").textContent = info.isRunning ? "" :
    [info.count, endedAt && `${endedAt} 結束`, duration].filter(Boolean).join(" · ");
  byId("pr-room-title").textContent = info.ended ? "停之前最好的擺法" : info.isRunning ? "目前最好的擺法" : "最好的擺法";
  byId("pr-run-name").textContent = [job.scheme_id, summary.date(job.created_at)].filter(Boolean).join(" · ");
  if (saved && job.search_id) {
    byId("pr-saved-details").hidden = false;
    byId("pr-saved-details-link").href = `/searches/${encodeURIComponent(job.search_id)}`;
  }
  byId("pr-restart").href = summary.restartUrl(job);
  byId("pr-restart").hidden = info.isRunning || !job.scheme_id;
  convergence();
}

async function use(event) {
  event.preventDefault();
  // 連按兩下：前一次已經在等或在寫回，這一下不收。要在任何 await 之前、同一個同步段裡擋（Fable 複查第 3 點）。
  if (applying || adopting) return;
  const go = byId("use-first");
  if (!data?.rows?.[chosen] || go.disabled || go.getAttribute("aria-disabled") === "true") return;
  if (window.placementStale?.()?.stale) return;
  // 按下那一刻就凍結是哪一組（PR #2011 F3）：之後換卡、輪詢換了清單，寫回、網址與 sessionStorage 照樣指同一組。
  const row = data.rows[chosen];
  adopting = {index: chosen, trial: row.trial ?? null, total: row.total ?? null, job_id: job?.job_id ?? null,
    purpose: data?.searched_purpose?.name ?? null};
  // 這一按的全部（等讀方案、等存檔、寫回）都在 use 這一層，凍結的那一組用 try／finally 收掉；不拆成另一支函式
  // （晚回覆考卷照堆疊裡 use 那一層數這一按開了幾次寫回）。
  const pick = adopting;
  try {
    // 方案正在讀（人按了「讀這份」、或右欄存好後重讀）那一小段頁面方案名字是空的：等它讀完再照讀到的那一份寫回，
    // 不准這一按默默不見（#1994）。等的時候換讀了別份：當下取消，不准寫進別份（PR #2011 F2 同一個根）。
    if (!window.searchSchemeName?.() && window.searchReading?.()) {
      note("等方案讀完…");
      const target = window.searchReadingName?.() ?? null, read = await window.searchSettledReadOf?.(target);
      if (note.last === "等方案讀完…") note("");
      if (read === "switched") { note("等的時候換讀了別份方案，這一組沒有寫回；請再按一次"); return; }
    }
    const name = window.searchSchemeName?.();
    if (!name) { rereadFor = window.searchReadingName?.() ?? null; note(READ_FAILED); return; }
    // 頁上換了方案、這一份的搜尋清單還沒回來：畫著的是上一份的結果，不准寫進這一份。
    if (job?.scheme_id !== name) { note("搜尋結果還在換成這一份方案的，等一下再按"); return; }
    note(WRITING);
    // 右欄改的（擺法、天雲、位置、用途、門窗）還在排隊存：等它們都存好再讀方案、套這一組，不然晚到的那一筆整份存檔把候選座標蓋回去
    // （主線審查第一步第 10 條）。等的時候又排進來的也等完；沒存成就不套。存好會重讀方案：等完再核還是同一份、同一場、同一組。
    for (let saving = window.pendingSaves?.(); saving; saving = window.pendingSaves?.()) {
      // 沒存成的是別份方案排著的那一筆：講明是哪一份（包一複查 L-c）。
      if (!(await apart(saving))) { note(`${window.savesProblem?.() ?? "右欄改的沒存成"}，這一組沒有寫回；請再按一次`); return; }
    }
    const same = () => window.searchSchemeName?.() === name && job?.job_id === pick.job_id
      && (data?.rows?.[pick.index]?.trial ?? null) === pick.trial;
    if (!same()) { note("等存檔的時候換了方案或搜尋結果，這一組沒有寫回；請再按一次"); return; }
    // 等存檔的時候用途或門窗改了（或剛存好的那一筆就是改用途門窗）：舊擺位只供比較，不寫回（PR #2011 F1）。
    if (window.placementStale?.()?.stale) { note(STALE_WORDS); return; }
    // 等完到寫回之間右欄又排進一筆：它讀的是寫回前的方案，晚一步存回去就把候選座標蓋回舊的（或被寫回蓋掉、默默不見）。
    // 這段時間右欄一律不收、講原因（search_cloud.js 的 refuse、search_openings.js 都問 searchApplying），不在寫回前再查一次排隊：
    // 查完到寫回落地之間排進來的那一筆照樣會蓋（包一複查 L-b）。跟上面的等待迴圈同一個同步段裡立起來，中間沒有空檔。進 03 之前不放下。
    if (applying) return;
    applying = true;
    window.drawSearchRoom?.();  // 用途與門窗的鈕當下停用（寫回期間不准反向改動，F1）
    let leaving = false;
    try {
      // 寫回前再對一次清單：別的分頁剛開了新的一場、或方案封存後建了同名的新方案，頁底這一場就不是這份方案現在的那一場
      // （整頁輪詢最慢 5 秒才看得到；逐塊審主線第一步 #8 複查）。
      const listing = await getJson("/api/search-jobs");
      // 跟頁底同一支判斷（newestOf：正在算的那一場優先）：舊的一場被接續了，不准照已做完的新一場寫回（審查 #1736 第 1 條）。
      const newest = newestOf(listing.jobs, name);
      if (newest?.job_id !== pick.job_id) {
        note(newest && newest.created_at < job.created_at ? "這份方案有另一場正在搜擺位（可能是別的分頁接續的），已換過去；看過再按"
          : "這份方案有更新的一場搜擺位（可能是別的分頁開的），已換過去；看過再按");
        follow();
        return;
      }
      const trial = pick.trial ?? "baseline";
      const detail = details.get(`${pick.job_id}:${trial}`) || await getJson(`/api/search-jobs/${pick.job_id}/placements/${trial}`);
      const {scheme} = await getJson(`/api/schemes/${encodeURIComponent(name)}`);
      const placed = detail.placed;
      scheme.speakers = Object.fromEntries(Object.entries(scheme.speakers).map(([key, point]) => [key, placed.speakers[key] ?? point]));
      for (const point of scheme.receiver_set.points) point.position_m = placed.receivers[point.receiver_id] ?? point.position_m;
      // 沙發、茶几跟著主位走（座位點寫回就跟著動）；家具清單照現在這一份，只帶回那一組搜出來的天雲位置與傾角
      // （那一組的整份清單是開跑那時的，照抄會把之後刪掉的家具救回來、改過的尺寸改回去）。
      // 位置跟傾角是同一組算的：天雲跟著主位挪、斜了往下降（src/aosr/search/layout.py 的 cloud_tilt_pose）；只帶傾角，
      // 斜的天雲留在原本的高度、一端穿出天花板，整份存不進去（老闆 12-06「寫不回方案：狀態 422」）。
      const searched = new Map(placed.furniture.map((item) => [item.furniture_id, item]));
      for (const item of scheme.furniture || []) {
        const found = searched.get(item.furniture_id);
        if (item.kind !== "ceiling_cloud" || !found?.placement || !item.placement) continue;
        if (found.placement.bottom_center_m) item.placement.bottom_center_m = [...found.placement.bottom_center_m];
        if (found.placement.tilt_deg) item.placement.tilt_deg = found.placement.tilt_deg; else delete item.placement.tilt_deg;
      }
      await window.alignSearchPlacement(scheme, name, placed.front_wall);
      // 寫回前最後再核一次：還是同一份方案、同一場、同一組，用途門窗沒變（PR #2011 F1）。
      if (!same() || window.placementStale?.()?.stale) { note("寫回之前方案、搜尋結果或用途門窗換過了，這一組沒有寫回；請再按一次"); return; }
      await getJson(`/api/schemes/${encodeURIComponent(name)}`,
        {method: "PUT", headers: {"content-type": "application/json"}, body: JSON.stringify(scheme)});
      leaving = true;
      // 去 03 的導覽可能沒成（載入時按 Esc／停止、回 204）：頁面留在原地，旗子不能只靠快取還回的 pageshow 放下。等
      // window.LEAVE_WAIT_MS（app_shell.js，跟輸入頁「開始最佳化材料」離頁沒成同一個）還在這一頁就照 settle 收尾；
      // 候選已經存進方案，之後右欄的改動由 current() 重讀伺服器那一份再改，不會蓋回舊座標（Fable 複查第 1 點）。
      // 頁面進了快取，計時器跟著凍住，還回來會接著數：還回那一刻先拿掉，不准它在下一次寫回中途把旗子放下。
      const stuck = setTimeout(settle, window.LEAVE_WAIT_MS);
      window.addEventListener("pageshow", () => clearTimeout(stuck), {once: true});
      // 交給 03（#2010）：網址帶第幾組（從 1 起），sessionStorage 另記一份這一組是哪一場、哪一題、照哪一套用途搜的；
      // 全部照按下那一刻凍結的那一組（F3）。
      const handed = {scheme: name, placement: pick.index + 1, job_id: pick.job_id, trial: pick.trial, purpose: pick.purpose, total: pick.total};
      try { sessionStorage.setItem("aosr.placementPick", JSON.stringify(handed)); } catch { /* 存不了只少一份備查，網址照樣帶 */ }
      location.href = `/?step=03&scheme=${encodeURIComponent(name)}&placement=${pick.index + 1}`;
    } catch (error) { note(`寫不回方案（方案沒有改）：${error.message}`); } finally {
      if (!leaving) { applying = false; window.drawSearchRoom?.(); }
    }
  } finally { if (!applying) adopting = null; }
}
// 寫回之後人還在這一頁（去 03 沒成、或從快取還回）：寫回那一段早就結束，放下旗子讓右欄照常收改動；「寫回方案中…」還是那一句
// 才清（別的訊息不動）；畫著的還是寫回前的位置（右欄、「現在」幾格），重讀方案換成寫回之後的（Fable 複查第 1、2 點與補修）。
function settle() {
  applying = false;
  adopting = null;
  window.drawSearchRoom?.();
  if (byId("pr-note").textContent === WRITING) note("");
  window.reloadSearchScheme?.();
}
window.searchApplying = () => applying;
// 進了 03 又按上一頁、瀏覽器把這一頁從快取原樣還回來：照 settle 收尾，不准一直拒收、不准還掛著「寫回方案中…」。
window.addEventListener("pageshow", (event) => { if (event.persisted) settle(); });

async function stop() {
  if (!job?.job_id) return;
  // 頁上換了方案、這一份的搜尋清單還沒回來：記著的還是上一份那一場，不准停到它（主線審查第一步第 20 條）。
  // 頁面方案名字暫時是空的時照 pageScheme 的規矩：重讀同一份才退回頁底最後追的那一份（包一審查 M1、包一複查 N1）。
  if (!historyMode && job.scheme_id !== pageScheme()) { note("搜尋結果還在換成這一份方案的，等一下再按"); return; }
  try { await getJson(`/api/search-jobs/${job.job_id}/stop`, {method: "POST", headers: {"content-type": "application/json"}, body: "{}"}); }
  catch (error) { showIssue(error.message); note("暫時停不下來，原因放在詳細。"); }
  follow();
}

// 頁底追哪一場：這一份方案的擺位搜尋裡正在算的那一場優先（接續了較舊的一場也追得到，審查 #1735 第 4 條），沒有就最新的一場。
// 02 整頁輪詢（search_start.js 的 refresh）用同一支判斷要不要叫頁底換。
function newestOf(jobs, name) {
  const mine = (jobs || []).filter((item) => item.scheme_id === name && !item.stage_one)
    .sort((a, b) => b.created_at - a.created_at);
  return mine.find((item) => RUNNING.has(item.state)) || mine[0] || null;
}
window.placementNewest = newestOf;

async function follow() {
  clearTimeout(timer);
  timer = null;
  const name = pageScheme();
  // 採用時方案沒讀到、人又按「讀這份」讀成了（F11）：同一份就講讀回來了、剛才那一組沒寫回、可以再按；換了別份就收掉那一句。
  if (rereadFor !== null && window.searchSchemeName?.()) {
    if (note.last === READ_FAILED) note(window.searchSchemeName() === rereadFor ? `方案「${rereadFor}」已讀回來；剛才那一組沒有寫回，要用請再按一次` : "");
    rereadFor = null;
  }
  if (!name && !historyMode) return;
  followed = name;
  const turn = ++follows;
  try {
    const list = saved ? null : (await getJson("/api/search-jobs")).jobs;
    const latest = newestOf(list, name);
    const mine = saved ? await getJson(`/api/placement-runs/${encodeURIComponent(saved)}`)
      : pinned ? list.find((item) => item.job_id === pinned && !item.stage_one) : latest;
    if (turn !== follows || (!historyMode && pageScheme() !== name)) return;
    latestJobId = latest?.job_id;
    if (jobKey(mine) !== jobKey(job)) {
      drawnFor = null;
      chosen = 0;
      data = null;
      preview = null;
      showIssue("");
      window.drawSearchPlan?.();
    }
    job = mine;
    if (running()) restart = false;
    const rows = await rowsForJob(turn);
    if (turn !== follows || (!historyMode && pageScheme() !== name)) return;
    data = rows;
  } catch (error) {
    if (turn !== follows) return;
    showIssue(error.message);
  }
  const raw = showPreview(), ranking = raw ? data.search_rows : data?.rows;
  const showRows = Boolean(!restart && job && ranking?.length);
  const errors = !restart ? data?.read_errors || [] : [];
  const alternatives = !restart ? data?.alternatives_note || "" : "";
  byId("placement-result").hidden = !(showRows || raw || errors.length || alternatives);
  byId("pr-ranking").hidden = !showRows;
  byId("pr-alternatives-note").textContent = alternatives;
  byId("pr-alternatives-note").hidden = !alternatives;
  renderReadErrors(errors);
  if (!historyMode && running() && job.scheme_id === name) document.body.dataset.ssRunning = "1";
  else delete document.body.dataset.ssRunning;
  if (running() || historyMode) timer = setTimeout(follow, POLL_MS);
  if (showRows) renderList();
  renderGo();
  renderProgress();
  window.drawPlacementBoard?.();
  if (job && raw) await drawSearchBest(turn);
  else if (job && !restart && !showRows) renderPlacement(null, "");
}

async function rowsForJob(turn) {
  if (!job?.search_id) return null;
  try {
    const found = await getJson(rowsUrl());
    return found;
  } catch (error) {
    if (turn === follows) showIssue(error.message);
    return null;
  }
}

window.followPlacementSearch = follow;
// 結果區（placement_view.js，#2009）讀的：這一場、細算那幾組、選第幾組、那一組的圖；有細算列、不是只看搜尋中那一題才畫。
window.placementBoardState = () => {
  const rows = !restart && job && !showPreview() ? data?.rows || [] : [];
  const row = rows[chosen];
  const key = row && job ? `${jobKey(job)}:${row.trial ?? "baseline"}` : null;
  return {on: rows.length > 0, rows, chosen, data, job, historyMode, running: running(),
    detail: key ? details.get(key) ?? null : null, failure: key ? failures.get(key) ?? null : null};
};
window.choosePlacement = (index) => { if (data?.rows?.[index] && !adopting) choose(index); };
window.retryPlacement = () => { if (data?.rows?.[chosen] && !adopting) choose(chosen); };  // 圖區「重試」（F6）
window.placementChoiceLabel = (index) => choiceLabel(index);
window.renderPlacementGo = () => { if (data) renderGo(); };
window.placementJobId = () => job?.job_id ?? null;  // 頁底追的是哪一場：整頁輪詢看到更新的一場就叫它換（逐塊審主線第一步 #8）
window.placementRunning = () => Boolean(job && RUNNING.has(job.state) && job.scheme_id === pageScheme());  // 02 這一頁這一份正在搜擺位（#1735）
// 平面圖畫選中那一組的喇叭與主位（實線；能動的範圍照舊畫框）。
window.searchChosenPlacement = () => {
  if (restart) return null;
  const row = data?.rows?.[chosen];
  if (showPreview()) return preview?.placed ?? null;
  return row && job ? details.get(`${jobKey(job)}:${row.trial ?? "baseline"}`)?.placed ?? null : null;
};

window.addEventListener("DOMContentLoaded", () => {
  byId("use-first").addEventListener("click", use);
  byId("pr-stop").addEventListener("click", stop);
  byId("pr-resume").addEventListener("click", async () => {
    const button = byId("pr-resume");
    if (!summary.canResume(job)) return;
    if (!historyMode && job.scheme_id !== pageScheme()) {
      note("搜尋結果還在換成這一份方案，等一下再按。");
      return;
    }
    button.disabled = true;
    try {
      await summary.resume(job);
      follow();
    } catch (error) {
      note("這次接不起來，原因放在詳細。");
      showIssue(error.message);
    } finally {
      button.disabled = false;
    }
  });
  if (historyMode) follow();
});
})();
