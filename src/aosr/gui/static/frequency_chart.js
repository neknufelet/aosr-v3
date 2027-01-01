/* 比較頁與結果頁共用的頻響圖色票、線型與座標軸。 */
const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
const FREQUENCY_COLORS = {left: css("--c1", "#6fa8dc"), right: css("--c2", "#ef8a2e")};
const FREQUENCY_DASH = [8, 5];

function frequencyAxis() {
  const grid = css("--line", "#363b40");
  return {stroke: css("--soft", "#a0a7ad"), grid: {stroke: grid, width: 1}, ticks: {stroke: grid, width: 1}};
}

function frequencyStroke(role) {
  return FREQUENCY_COLORS[role] ?? css("--soft", "#a0a7ad");
}

// 顯示平滑（#2263）：只換圖上畫的線，分數、排名與匯出的數字一律照原始曲線。平滑由伺服器算（跟計分同一支算法）；
// 選「原始」就畫伺服器原本給的那一條，不經過任何計算。每次開頁都從「原始」開始，不記住。
const SMOOTHING_CHOICES = [["", "原始"], ["1/24", "1/24 八度"], ["1/12", "1/12 八度"], ["1/6", "1/6 八度"], ["1/3", "1/3 八度"]];
const smoothing = {width: "", problem: "", missing: new Map(), redraw: [], selects: [], kept: new WeakMap()};  // kept：原始曲線 → 寬度 → 平滑後（還在算是 null）
function smoothedLevels(x, levels) {
  if (!smoothing.width) return levels;
  const found = smoothing.kept.get(levels)?.[smoothing.width];
  if (found) return found;
  if (found === undefined) {  // 沒算過：這一輪畫完一起問，先畫原始的
    if (!smoothing.missing.size) queueMicrotask(askSmoothing);
    if (!smoothing.missing.has(x)) smoothing.missing.set(x, new Set());
    smoothing.missing.get(x).add(levels);
  }
  return levels;
}
// 圖上方那一句：正在算、算不出來、或「現在畫的是平滑過的」；原始曲線不寫。寬度選單上就看得到，這裡不重複；
// 匯出的圖片旁邊沒有選單，寬度照樣寫進去（smoothingExportNote）。
const SMOOTHED = "只改顯示，計分用原始曲線";
function smoothingNote(...curves) {
  if (!smoothing.width) return smoothing.problem;
  if (curves.some((levels) => !smoothing.kept.get(levels)?.[smoothing.width])) return "平滑還在算，先畫原始曲線";
  return SMOOTHED;
}
function smoothingExportNote(...curves) {
  const note = smoothingNote(...curves);
  return note === SMOOTHED ? `${smoothing.width} 八度平滑，${note}` : note;
}
// 一張圖上方只有一句：重畫時換掉舊的那一句；沒有話就不留空行。
function placeSmoothingNote(box, text) {
  const row = box.previousElementSibling?.classList.contains("chart-notes") ? box.previousElementSibling : null;
  (row ?? box.parentElement).querySelector(":scope > .smoothing-note")?.remove();
  if (!text) return;
  const note = Object.assign(document.createElement("p"), {className: "smoothing-note", textContent: text});
  if (row) row.append(note); else box.before(note);
}
async function askSmoothing() {
  const width = smoothing.width, asked = [...smoothing.missing];
  smoothing.missing.clear();
  const keep = (levels, value) => {
    const saved = smoothing.kept.get(levels) ?? {};
    if (value === undefined) delete saved[width]; else saved[width] = value;
    smoothing.kept.set(levels, saved);
  };
  for (const [, curves] of asked) for (const levels of curves) keep(levels, null);
  try {
    await Promise.all(asked.map(async ([x, curves]) => {
      const list = [...curves];
      const reply = await fetch("/api/frequency-smoothing", {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({width, frequencies_hz: x, curves: list})});
      if (!reply.ok) throw new Error(String(reply.status));
      const {curves: smoothed} = await reply.json();
      list.forEach((levels, index) => keep(levels, smoothed[index]));
    }));
  } catch {
    for (const [, curves] of asked) for (const levels of curves) if (!smoothing.kept.get(levels)?.[width]) keep(levels, undefined);
    if (smoothing.width === width) { pickSmoothing("", "平滑算不出來，畫的是原始曲線"); return; }
  }
  if (smoothing.width === width) for (const draw of smoothing.redraw) draw();
}
function pickSmoothing(width, problem = "") {
  smoothing.width = width; smoothing.problem = problem;
  for (const select of smoothing.selects) select.value = width;
  for (const draw of smoothing.redraw) draw();
}
// 一張圖一個選單，同一頁的幾個一起換；redraw 只重畫圖，不重讀結果。
function smoothingControl(redraw) {
  const label = document.createElement("label"), select = document.createElement("select");
  label.className = "smoothing-control";
  select.append(...SMOOTHING_CHOICES.map(([value, textContent]) => Object.assign(document.createElement("option"), {value, textContent})));
  select.autocomplete = "off";  // 按上一頁回來時瀏覽器不要自己填回舊的選擇：圖已經重畫成原始
  select.value = smoothing.width;
  select.onchange = () => pickSmoothing(select.value);
  label.append("平滑", select);
  smoothing.selects.push(select); smoothing.redraw.push(redraw);
  return label;
}
