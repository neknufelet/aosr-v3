/* 結果頁的分區附表（#1092）：逐區表、原牆基準、改善多少。字與數字都由伺服器排好，這裡只照印。
   node／tableElement 借 results.js 的（同一頁的一般腳本共用全域）。
   查附表（GET）不會開算。原牆自動算（KKT 12-01，沒有按鈕）：伺服器說 auto_start（還沒有可比的那一份、沒算成而且還沒
   到自動重開的次數）就由這一頁自己送開算，帶著它看到的那一筆（seen）；同一筆、同一個次數（attempts）只送一次——
   自己開的那一跑沒算成，伺服器數到的次數就變了，還沒到上限時再送一次（次數由伺服器在鎖裡數，頁面不數）。算中只輪詢那一筆計算的狀態（輕），算完才重讀整份附表。
   開不了的原因記在 window.zoneBaselineProblem，第一層原牆那一行照它講（不停在「原牆計算中」）。 */
let zonePollTimer;
const zoneAutoSent = new Set();
// 位置與尺寸、原牆基準與它怎麼來，各併成一格兩行（伺服器的字照原樣接，不另外算）。
// 材料兩格先寫名字，收位後的工程參數收在「參數」裡（#1119）；沒有參數的格（同左、—）不出細節。
function materialDetail(cell, detail) {
  if (!detail) return;
  const box = document.createElement("details"); box.className = "zone-material-detail";
  box.append(node("summary", "參數"), node("div", detail));
  cell.append(box);
}
// 名字旁邊的標語、名字底下的出處（#1082 段 2-9）：標語同材料頁（實測／近似／模擬，滑過去看整句）；
// 出處與網址、實測表自己帶的量測出處與條件緊接在名字下面；實測表逐列數字收在自己那一層、預設收起來。
function materialCell(cell, name, facts, detail, tail) {
  cell.replaceChildren(name);
  for (const tag of facts.tags) {
    const badge = node("span", tag.text); badge.className = `badge basis-${tag.code}`; badge.title = tag.title;
    cell.append(" ", badge);
  }
  if (tail) cell.append(`\n${tail}`);
  if (facts.source) {
    const line = node("p", `出處與條件：${facts.source}`); line.className = "zone-material-source";
    for (const link of facts.links) {
      const anchor = node("a", link); anchor.href = link; anchor.target = "_blank"; anchor.rel = "noopener";
      line.append(" ", anchor);
    }
    cell.append(line);
  }
  if (facts.conditions && facts.conditions !== facts.source) {
    const line = node("p", `量測出處與條件：${facts.conditions}`); line.className = "zone-material-conditions";
    cell.append(line);
  }
  materialDetail(cell, detail);
  if (facts.table_rows.length) {
    const box = document.createElement("details"); box.className = "zone-measured-table";
    const list = document.createElement("ol");
    list.append(...facts.table_rows.map((text) => node("li", text)));
    box.append(node("summary", facts.table), list);
    cell.append(box);
  }
}
function zoneRowsTable(rows) {
  const element = tableElement(["牆", "區", "位置與尺寸（公尺）", "做法", "設計的材料", "原牆基準的材料（怎麼來）"],
    rows.map((row) => [row.wall, row.zone, `${row.place}\n${row.size}，${row.area}`, row.mode, row.design,
      `${row.baseline}\n（${row.baseline_source}）`]));
  rows.forEach((row, index) => {
    const line = element.rows[index + 1];
    line.dataset.changed = String(row.changed);
    // 有白話一句就先寫白話，原本的名字（含原牆）併進「參數」（#1134）。
    materialCell(line.cells[4], row.design_plain || row.design, row.design_facts,
      row.design_plain ? `${row.design}\n${row.design_detail}` : row.design_detail, "");
    materialCell(line.cells[5], row.baseline, row.baseline_facts, row.baseline_detail, `（${row.baseline_source}）`);
  });
  return element;
}
function zoneImprovementTable(improvement) {
  const lines = [...improvement.rows, ...(improvement.total ? [improvement.total] : [])];
  const element = tableElement(["類別", "原牆基準（扣分）", "這一套（扣分）", "差多少（扣分越低越好，綠色＝改善）"],
    lines.map((row) => [row.category, row.baseline, row.design, row.change]));
  lines.forEach((row, index) => { element.rows[index + 1].cells[3].dataset.verdict = row.verdict; });
  if (improvement.total) element.rows[lines.length].classList.add("zone-total");
  // 設計或原牆基準有「鋼板直接貼在棉上」的構造（#1208 第 3 支）：伺服器給的那一格（improvement.reference_only）有才畫——
  // 要標的那幾列類別名後面一個小標籤。字與哪幾列都是伺服器定的，這裡不判斷、不寫字。
  const reference = improvement.reference_only;
  if (reference) {
    lines.forEach((row, index) => {
      if (!reference.rows.includes(row.category)) return;
      const tag = node("span", reference.tag); tag.className = "ref-tag";
      element.rows[index + 1].cells[0].append(" ", tag);
    });
  }
  return element;
}
// 表上方那一塊說明（一句＋點開才有的原因），樣子同「各類結果」那一塊。
function zoneImprovementNote(reference) {
  const note = document.createElement("div");
  note.className = "ref-note"; note.id = "zone-improvement-reference";
  const say = node("span", reference.sentence); say.className = "ref-say";
  note.append(say, folded(reference.why_label, node("p", reference.why)));
  return note;
}
// 「這一間挑材料」只給存著的方案；讀不到清單就不給，不猜（#1134）。連到輸入頁、帶著方案名：
// 那一頁打開這一份再開「這間房貼什麼」（app.js 的 openZonesFromLink，#1198）；第三階段搜尋從那一頁的「開始挑材料」進。
async function showMaterialsLink() {
  try {
    const listing = await (await fetch("/api/schemes")).json();
    if (!listing.schemes.includes(view.scheme_id)) return;
    $("next-materials").href = `/?zones=${encodeURIComponent(view.scheme_id)}`;
    $("next-materials").hidden = false;
  } catch { /* 清單讀不到：不給這個連結 */ }
}
function drawZoneResult(runId, data) {
  $("zone-result").hidden = false;
  window.zoneBaselineProblem = null;  // 讀到新的一份附表：之前讀不到的那一句作廢，照這一份講
  showMaterialsLink();
  $("zone-notes").replaceChildren(...data.notes.map((text) => node("p", text)));
  $("zone-rows").replaceChildren(zoneRowsTable(data.rows));
  $("zone-state").textContent = data.state_text;
  if (data.state === "done") $("zone-start-state").textContent = "";
  $("zone-baseline-link").hidden = !data.baseline_result_url;
  if (data.baseline_result_url) $("zone-baseline-link").querySelector("a").href = data.baseline_result_url;
  const improvement = data.improvement;
  $("zone-improvement").replaceChildren(...(improvement ? [
    ...(improvement.reference_only ? [zoneImprovementNote(improvement.reference_only)] : []), zoneImprovementTable(improvement)] : []));
  $("zone-total-note").textContent = improvement ? improvement.total_note : "";
  $("zone-improvement-note").textContent = improvement ? improvement.note : "";
  clearTimeout(zonePollTimer);
  if (data.running && data.baseline_run_id) zonePollTimer = setTimeout(() => pollZoneBaseline(runId, data.baseline_run_id), 5000);
  window.drawFirstLayerZones?.(data);  // 第一層（result_summary.js）：施工清單、原牆那一框
  const seen = data.baseline_run_id ?? null, mark = `${seen}|${data.attempts}`;
  if (data.auto_start && !zoneAutoSent.has(mark)) { zoneAutoSent.add(mark); startZoneBaseline(runId, seen); }
}
async function loadZoneResult(runId) {
  let response, data;
  try {
    response = await fetch(`/api/results/${runId}/zones`);
    data = await response.json();
  } catch {
    zoneUnread("分區附表沒有讀到：連不上網頁伺服器，重新整理這一頁再試");
    return;
  }
  if (!response.ok) {
    zoneUnread(data.server_notice || data.error || `分區附表沒有讀到（網頁伺服器回應 ${response.status}）`);
    return;
  }
  if (!data.zoned) { $("zone-result").hidden = true; window.drawFirstLayerZones?.(data); return; }
  drawZoneResult(runId, data);
}
async function pollZoneBaseline(runId, baselineRunId) {
  let state;
  try { state = await (await fetch(`/api/runs/${baselineRunId}`)).json(); } catch { state = {status: "running"}; }
  if (state.status === "running") {
    if (state.display_text) $("zone-state").textContent = state.display_text;
    zonePollTimer = setTimeout(() => pollZoneBaseline(runId, baselineRunId), 5000);
    return;
  }
  loadZoneResult(runId);
}
// 自己開原牆：開了、或伺服器說現在不用開（409：別人剛開了、已經在算）都重讀附表，照伺服器的狀態走；
// 伺服器要重開（409 帶 server_notice）與其餘開不了的，把原因寫在原牆那一行（第一層）與這一節。
async function startZoneBaseline(runId, seen) {
  window.zoneBaselineProblem = null;
  let response, data;
  try {
    response = await fetch(`/api/results/${runId}/zones/baseline`, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({seen})});
    data = await response.json();
  } catch {
    zoneStartRefused("原牆沒有開始算：連不上網頁伺服器，確認伺服器開著再重新整理這一頁");
    return;
  }
  if (response.ok || (response.status === 409 && !data.server_notice)) { loadZoneResult(runId); return; }
  zoneStartRefused(data.server_notice || data.error || `原牆沒有開始算（網頁伺服器回應 ${response.status}）`);
}
// 附表讀不到：這一節照講；第一層原牆那一行也講同一句（不停在「原牆計算中」）。
function zoneUnread(text) {
  $("zone-result").hidden = false;
  $("zone-state").textContent = text;
  window.zoneBaselineProblem = text;
  window.drawFirstLayerBaseline?.();
}
function zoneStartRefused(text) {
  window.zoneBaselineProblem = text;
  $("zone-start-state").textContent = text;
  window.drawFirstLayerBaseline?.();
}
