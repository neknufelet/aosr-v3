"use strict";
// 02「搜擺位結果」（#1342 設計稿 IA02）：跟著這份方案最近一場搜擺位；搜的時候頁底換成進度與停止，
// 搜完列收斂一行（小圖：灰點每一題、白線到目前最好、虛線找到第 1 名那一題）、細算前 5 組，點一組看兩張圖：
// 主位（白）與周圍座位（灰）20～200 Hz 頻響、主位早期反射（每一根一道，超過門檻的用強調色）。
// 「用第 N 組，下一步」把那一組的喇叭、座位、天雲位置寫回方案、存好再去 03。數字都是伺服器讀細算結果檔給的。
(() => {
const byId = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const POLL_MS = 5000;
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

function note(text) { byId("pr-note").textContent = text; }

// ---- 收斂 ----

function convergence() {
  const trials = data.trials || [];
  const words = byId("pr-conv");
  const box = byId("pr-conv-chart");
  box.replaceChildren();
  if (data.best_trial === null || data.best_trial === undefined) { words.textContent = trials.length ? "" : "還沒有算完的題"; return; }
  words.textContent = `收斂 · 第 ${data.best_trial + 1} 題找到第 1 名，之後 ${data.streak} 題沒更好`;
  if (trials.length < 2) return;
  const W = 300, H = 40, scores = trials.map(([, score]) => score);
  const low = Math.min(...scores), high = Math.max(...scores), span = high - low || 1;
  const last = Math.max(...trials.map(([n]) => n), 1);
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
  chart.add("polyline", {points: line.join(" "), fill: "none", stroke: ink, "stroke-width": 1.4});
  chart.add("line", {x1: x(data.best_trial), x2: x(data.best_trial), y1: 0, y2: H, stroke: ink, "stroke-dasharray": "2 2"});
  box.append(chart);
}

// ---- 前 5 組 ----

const winnerUnreadable = () => data?.read_errors?.[0]?.rank === 1;
const choiceLabel = (index) => winnerUnreadable() ? `備選 ${index + 1}` : `第 ${index + 1} 組`;

function rowPosition(row) {
  const params = row.params;
  return params ? `離前牆 ${metres(params.front_distance)} · 間距 ${metres(params.spacing)} · 聆聽 ${metres(params.listening_distance)}`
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
  const rows = data.rows || [];
  const key = `${job.job_id}:${winnerUnreadable()}:${rows.map((row) => row.trial ?? "baseline").join(",")}`;
  if (key === drawnFor) return;
  drawnFor = key;
  // 第一名讀不到時，名單換了就等使用者選備選。
  chosen = winnerUnreadable() ? -1 : Math.max(0, Math.min(chosen, rows.length - 1));
  byId("pr-list").replaceChildren(...rows.map((row, index) => {
    const item = document.createElement("li"), button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(index === chosen));
    const name = document.createElement("span"), numbers = document.createElement("span");
    name.textContent = `${choiceLabel(index)} · ${rowPosition(row)}`;
    numbers.className = "num";
    numbers.textContent = `${fixed(row.total, 2)} · ${fixed(row.ripple_db)} dB · ${fixed(row.reflection_db)} dB`;
    button.append(name, numbers);
    button.onclick = () => choose(index);
    item.append(button);
    return item;
  }));
  if (rows[chosen]) choose(chosen);
  else {
    byId("pr-detail").hidden = true;
    window.drawSearchPlan?.();
    window.drawRoom3d?.();
  }
}

function lowChart(curves) {
  const box = byId("pr-lf");
  box.replaceChildren();
  if (!curves.some((curve) => curve.points.length)) { box.textContent = "這一組沒有存頻響"; return; }
  const points = curves.flatMap((curve) => curve.points).filter(([, db]) => Number.isFinite(db));
  if (!points.length) { box.textContent = "這一組頻響量不到"; return; }
  const W = 640, H = 190, L = 40, R = 10, T = 10, B = 26;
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
  const chart = svg(W, H, "主位與周圍座位頻響 20 到 200 Hz");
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
  draw(primary, {stroke: ink, "stroke-width": 2});
  box.append(chart);
}

function reflectionChart(reflections) {
  const box = byId("pr-refl");
  box.replaceChildren();
  const summary = byId("pr-refl-sum");
  if (reflections.error) { summary.textContent = ""; box.textContent = reflections.error; return; }
  const paths = reflections.paths;
  const strongest = paths.reduce((best, path) => (!best || path.level_db > best.level_db ? path : best), null);
  summary.textContent = `最強 ${strongest ? `${fixed(strongest.level_db)} dB（${strongest.walls.join("→")}）` : "—"}　` +
    `顫動回音 ${reflections.flutter.length ? reflections.flutter.join("、") : reflections.flutter_evaluated === false ? "量不到" : "無"}`;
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

async function choose(index) {
  chosen = index;
  const row = data.rows[index];
  for (const [i, button] of [...byId("pr-list").querySelectorAll("button")].entries())
    button.setAttribute("aria-pressed", String(i === index));
  byId("pr-detail").hidden = false;
  byId("pr-pick").textContent = `${rowPosition(row)}${row.params ? " m" : ""}`;
  byId("pr-pick").dataset.index = choiceLabel(index);
  byId("pr-facts").textContent =
    `合分 ${fixed(row.total, 2)}　主位起伏 ${fixed(row.ripple_db)} dB　座位間差異 ${fixed(row.seats_db)} dB　最強反射 ${fixed(row.reflection_db)} dB`;
  renderGo();
  const key = `${job.job_id}:${row.trial ?? "baseline"}`, asked = job.job_id;
  // 回來時還是同一場、同一組才畫或講：只核第幾組的話，前一場同一名次的圖晚到會蓋掉這一場的（主線審查第一步第 22 條）。
  const still = () => chosen === index && job?.job_id === asked && (data?.rows?.[index]?.trial ?? "baseline") === (row.trial ?? "baseline");
  try {
    if (!details.has(key)) details.set(key, await getJson(`/api/search-jobs/${job.job_id}/placements/${row.trial ?? "baseline"}`));
  } catch (error) { if (still()) note(`${choiceLabel(index)}的圖讀不到：${error.message}`); return; }
  if (!still()) return;
  const detail = details.get(key);
  window.drawSearchPlan?.();
  window.drawRoom3d?.();
  lowChart(detail.curves);
  reflectionChart(detail.reflections);
}

// ---- 頁底：搜的時候進度與停止；搜完「用第 N 組，下一步」 ----

function running() { return Boolean(job && RUNNING.has(job.state)); }

// 頁面現在是哪一份方案。名字暫時是空的（重讀方案那一段，重讀失敗就一直空著）時，頂列下拉還是頁底最後追的那一份
// 才照那一份算（包一審查 M1）；下拉已換成別份（換讀的路上、或換讀失敗）就算沒有，不准退回上一份（包一複查 N1）。
const pageScheme = () => window.searchSchemeName?.() ?? (byId("scheme-pick")?.value === followed ? followed : null);

function renderGo() {
  const go = byId("use-first"), rows = data?.rows || [];
  const usable = !running() && Boolean(rows[chosen]);
  const pendingLabel = rows.length ? "選一組備選後繼續" : "沒有可採用的擺位";
  go.textContent = usable ? `用${choiceLabel(chosen)}，下一步` : winnerUnreadable() ? pendingLabel : "用第 1 組，下一步";
  go.setAttribute("aria-disabled", String(!usable));
  const progress = byId("pr-progress");
  progress.hidden = !running();
  byId("budget-box").hidden = running();
  byId("start").hidden = running();
  byId("pr-stop").hidden = !running() || !job.actions?.stop;
  if (running()) {
    // 已算＝算完交回的題（一批派出去還在算的不算）；跑了多久照伺服器的鐘，約剩多久照這一場實際每題平均時間估（search_clock.py）。
    const done = data?.finished ?? 0, budget = data?.budget ?? 0;
    const ran = Number.isFinite(data?.elapsed_s) ? ` · 跑了 ${window.durationWords(data.elapsed_s)}` : "";
    const left = Number.isFinite(data?.remaining_s) && done < budget ? ` · 約剩 ${window.durationWords(data.remaining_s)}` : "";
    progress.style.setProperty("--p", String(budget ? Math.min(1, done / budget) : 0));
    const text = byId("pr-progress-text");
    text.textContent = job.state === "finishing" ? `細算前 ${rows.length || 5} 組中${ran}`
      : job.state === "stopping" ? "停止中" : `搜擺位中 · 已算 ${done}／${budget} 題${ran}${left}`;
    text.title = job.state === "searching"
      ? "約剩多久照這一場每題實際平均花的時間估，是搜到題數上限的時間；分數一直沒進步會提早停，搜完還要細算前幾組" : "";
  }
}

async function use(event) {
  event.preventDefault();
  // 連按兩下：前一次已經在寫回，這一下不收。要在任何 await 之前、同一個同步段裡擋：不擋的話前一次失敗時 finally 把旗子放下，
  // 這一次卻還在寫回，右欄就在寫回中途收改動（Fable 複查第 3 點）。
  if (applying) return;
  const row = data?.rows?.[chosen], name = window.searchSchemeName?.();
  if (!row || !name || byId("use-first").getAttribute("aria-disabled") === "true") return;
  // 頁上換了方案、這一份的搜尋清單還沒回來：畫著的是上一份的結果，不准寫進這一份。
  if (job?.scheme_id !== name) { note("搜尋結果還在換成這一份方案的，等一下再按"); return; }
  note(WRITING);
  // 右欄改的（擺法、天雲、位置）還在排隊存：等它們都存好再讀方案、套這一組，不然晚到的那一筆整份存檔把候選座標蓋回去
  // （主線審查第一步第 10 條）。等的時候又排進來的也等完；沒存成就不套。存好會重讀方案：等完再核還是同一份、同一場。
  const picked = job.job_id;
  for (let saving = window.pendingSaves?.(); saving; saving = window.pendingSaves?.()) {
    // 沒存成的是別份方案排著的那一筆：講明是哪一份（包一複查 L-c）。
    if (!(await saving)) { note(`${window.savesProblem?.() ?? "右欄改的沒存成"}，這一組沒有寫回；請再按一次`); return; }
  }
  if (window.searchSchemeName?.() !== name || job?.job_id !== picked) { note("等存檔的時候換了方案或搜尋結果，這一組沒有寫回；請再按一次"); return; }
  // 等完到寫回之間右欄又排進一筆：它讀的是寫回前的方案，晚一步存回去就把候選座標蓋回舊的（或被寫回蓋掉、默默不見）。
  // 這段時間右欄一律不收、講原因（search_cloud.js 的 refuse 問 searchApplying），不在寫回前再查一次排隊：查完到寫回落地之間
  // 排進來的那一筆照樣會蓋（包一複查 L-b）。跟上面的等待迴圈同一個同步段裡立起來，中間沒有空檔。進 03 之前不放下。
  // 右欄有一筆在存時連按兩下：兩次都在上面等存檔、都過了開頭那一關；先等完的那一次已經立起旗子在寫回，這一次不跟著寫。
  if (applying) return;
  applying = true;
  let leaving = false;
  try {
    // 寫回前再對一次清單：別的分頁剛開了新的一場、或方案封存後建了同名的新方案，頁底這一場就不是這份方案現在的那一場
    // （整頁輪詢最慢 5 秒才看得到；逐塊審主線第一步 #8 複查）。
    const listing = await getJson("/api/search-jobs");
    // 跟頁底同一支判斷（newestOf：正在算的那一場優先）：舊的一場被接續了，不准照已做完的新一場寫回（審查 #1736 第 1 條）。
    const newest = newestOf(listing.jobs, name);
    if (newest?.job_id !== job.job_id) {
      note(newest && newest.created_at < job.created_at ? "這份方案有另一場正在搜擺位（可能是別的分頁接續的），已換過去；看過再按"
        : "這份方案有更新的一場搜擺位（可能是別的分頁開的），已換過去；看過再按");
      follow();
      return;
    }
    const detail = details.get(`${job.job_id}:${row.trial ?? "baseline"}`)
      || await getJson(`/api/search-jobs/${job.job_id}/placements/${row.trial ?? "baseline"}`);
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
    await getJson(`/api/schemes/${encodeURIComponent(name)}`,
      {method: "PUT", headers: {"content-type": "application/json"}, body: JSON.stringify(scheme)});
    leaving = true;
    // 去 03 的導覽可能沒成（載入時按 Esc／停止、回 204）：頁面留在原地，旗子不能只靠快取還回的 pageshow 放下。等
    // window.LEAVE_WAIT_MS（app_shell.js，跟輸入頁「開始挑材料」離頁沒成同一個）還在這一頁就照 settle 收尾；
    // 候選已經存進方案，之後右欄的改動由 current() 重讀伺服器那一份再改，不會蓋回舊座標（Fable 複查第 1 點）。
    // 頁面進了快取，計時器跟著凍住，還回來會接著數：還回那一刻先拿掉，不准它在下一次寫回中途把旗子放下。
    const stuck = setTimeout(settle, window.LEAVE_WAIT_MS);
    window.addEventListener("pageshow", () => clearTimeout(stuck), {once: true});
    location.href = `/?step=03&scheme=${encodeURIComponent(name)}`;
  } catch (error) { note(`寫不回方案（方案沒有改）：${error.message}`); } finally { if (!leaving) applying = false; }
}
// 寫回之後人還在這一頁（去 03 沒成、或從快取還回）：寫回那一段早就結束，放下旗子讓右欄照常收改動；「寫回方案中…」還是那一句
// 才清（別的訊息不動）；畫著的還是寫回前的位置（右欄、「現在」幾格），重讀方案換成寫回之後的（Fable 複查第 1、2 點與補修）。
function settle() {
  applying = false;
  if (byId("pr-note").textContent === WRITING) note("");
  window.reloadSearchScheme?.();
}
window.searchApplying = () => applying;
// 進了 03 又按上一頁、瀏覽器把這一頁從快取原樣還回來：照 settle 收尾，不准一直拒收、不准還掛著「寫回方案中…」。
window.addEventListener("pageshow", (event) => { if (event.persisted) settle(); });

async function stop() {
  if (!job) return;
  // 頁上換了方案、這一份的搜尋清單還沒回來：記著的還是上一份那一場，不准停到它（主線審查第一步第 20 條）。
  // 頁面方案名字暫時是空的時照 pageScheme 的規矩：重讀同一份才退回頁底最後追的那一份（包一審查 M1、包一複查 N1）。
  if (job.scheme_id !== pageScheme()) { note("搜尋結果還在換成這一份方案的，等一下再按"); return; }
  try { await getJson(`/api/search-jobs/${job.job_id}/stop`, {method: "POST", headers: {"content-type": "application/json"}, body: "{}"}); }
  catch (error) { note(error.message); }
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
  // 重讀同一份失敗（名字一直空著）也照頁底追的那一份接著追：停止送出之後底列要換成停下的狀態（包一複查 L-a）。
  const name = pageScheme();
  // 鎖（data-ss-running）只在替讀好的那一份判定之後才放：讀新方案的路上、讀失敗都留著——放早了，天雲那一塊會在讀的路上
  // 解開、改動照舊存回正在搜擺位的那一份（審查 #1736 第二輪 b1）。讀好了 readScheme 會再叫這裡。
  if (!name) return;
  followed = name;
  const turn = ++follows;  // 方案名字空著的那一次不算：不准它把正在路上的那一次作廢（作廢了就沒人接著追）
  try {
    const listing = await getJson("/api/search-jobs");
    const mine = newestOf(listing.jobs, name);
    if (pageScheme() !== name || turn !== follows) return;  // 鎖照上面那條規矩留著，等讀好的那一份來判
    // 最新那一份換了就先丟掉上一份的落點，新那一份的清單讀不到也不准把舊的留著給人套用（Astra 補審第九批 #1137 r2-N1）。
    // 換了就重畫平面圖：不然畫著的還是上一份選的那一組（審查回合）。
    if (mine?.job_id !== job?.job_id) {
      drawnFor = null; chosen = 0; data = null;
      window.drawSearchPlan?.(); window.drawRoom3d?.();
    }
    job = mine;
    const found = job?.search_id ? await getJson(`/api/search-jobs/${job.job_id}/placements`) : null;
    if (turn !== follows) return;  // 讀排名的路上又追了一次：歸後來那一次管
    data = found;
  } catch (error) {
    if (turn !== follows) return;
    note(`搜擺位結果讀不到：${error.message}`);
  }
  const alternatives = data?.alternatives_note || "";
  const errors = data?.read_errors || [];
  const shown = Boolean(job && data && ((data.trials || []).length || (data.rows || []).length || alternatives || errors.length));
  byId("placement-result").hidden = !shown;
  byId("pr-alternatives-note").textContent = alternatives;
  byId("pr-alternatives-note").hidden = !alternatives;
  renderReadErrors(errors);
  if (shown) {
    convergence();
    byId("pr-cols").hidden = !(data.rows || []).length;
    renderList();
  }
  // 每次都重畫下方按鈕：清單讀不到（或還沒有搜尋資料夾）時也要照這一份現在的狀態，不留上一份的「用第 N 組」、
  // 也不在這一份停下之後還顯示搜擺位中與停止鈕（審查回合）。
  renderGo();
  // 這一頁這一份正在搜擺位：右欄鎖住（#1735 第 4 條）；停止或算完就解開。
  if (running() && job.scheme_id === name) document.body.dataset.ssRunning = "1";
  else delete document.body.dataset.ssRunning;
  if (running()) timer = setTimeout(follow, POLL_MS);
}
window.followPlacementSearch = follow;
window.placementJobId = () => job?.job_id ?? null;  // 頁底追的是哪一場：整頁輪詢看到更新的一場就叫它換（逐塊審主線第一步 #8）
window.placementRunning = () => Boolean(job && RUNNING.has(job.state) && job.scheme_id === pageScheme());  // 02 這一頁這一份正在搜擺位（#1735）
// 平面圖畫選中那一組的喇叭與主位（實線；能動的範圍照舊畫框）。
window.searchChosenPlacement = () => {
  const row = data?.rows?.[chosen];
  return row && job ? details.get(`${job.job_id}:${row.trial ?? "baseline"}`)?.placed ?? null : null;
};

window.addEventListener("DOMContentLoaded", () => {
  byId("use-first").addEventListener("click", use);
  byId("pr-stop").addEventListener("click", stop);
});
})();
