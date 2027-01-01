/* 結果頁只排版伺服器資料；聲學數值、暫定線與文字都由伺服器給。 */
const $ = (id) => document.getElementById(id);
let view;
let detailRoles = new Set();
$("speaker-buttons").after(smoothingControl(() => { if (view) drawChart(); }));
const showDetailChannels = setupResultChannels($("speaker-buttons"), drawDetailedFrequency, "明細頻響聲道");
let selectedPair;
let plot;
const resultId = location.pathname.split("/").pop();
// 結果還在算時多久再讀一次；等超過上限就不再等（計算其實死了、紀錄卻還停在計算中時，不讓頁面永遠說還在算）。
const WAITING_POLL_MS = 3000;
const WAITING_LIMIT_MS = 60 * 60 * 1000;
const waitingSince = Date.now();

function label(code) { return view.labels[code] || "尚無中文標籤"; }
// 喇叭、座位的顯示名由伺服器照顯示名稱表給；表上沒有的伺服器已填原代號。
function speakerName(role) { return view.speaker_names[role] || role; }
function pointName(id) { return view.point_names[id] || id; }
function node(name, value) {
  const element = document.createElement(name);
  element.textContent = value;
  return element;
}
function tableElement(headings, rows) {
  const element = document.createElement("table");
  const head = document.createElement("tr");
  for (const value of headings) head.append(node("th", value));
  element.append(head);
  for (const row of rows) {
    const line = document.createElement("tr");
    for (const value of row) line.append(node("td", value));
    element.append(line);
  }
  return element;
}
function table(target, headings, rows) {
  const element = tableElement(headings, rows);
  target.replaceChildren(element);
  return element;
}
// 摺疊區：預設收起，摘要行由伺服器的一句話說裡面有什麼。
function folded(summary, content) {
  const element = document.createElement("details");
  element.append(node("summary", summary), content);
  return element;
}
function button(target, caption, handler) {
  const element = node("button", caption);
  element.type = "button";
  element.onclick = handler;
  target.append(element);
  return element;
}
const hasDetailedResponse = (item) => item.receiver_role === "primary" || item.receiver_role === "surrounding";
function drawChart() {
  const lines = resultFrequencyCurves(view, (item) => detailRoles.has(item.role) && hasDetailedResponse(item) &&
    (!selectedPair || item.receiver_id === selectedPair.receiver_id || item.receiver_id === selectedPair.reference_id), Infinity, true);
  if (plot) plot.destroy();
  plot = null;
  $("chart").replaceChildren();
  placeSmoothingNote($("chart"), lines.length ? smoothingNote(...lines.map((line) => line.raw)) : "");
  if (!lines.length) return;
  // 每條線要指定顏色：uPlot 的曲線沒給 stroke 就不畫線。x 軸範圍照資料頭尾，不讓對數刻度自動拉到整十倍。
  plot = new uPlot({width: Math.min($("chart").clientWidth || 900, 900), height: 420,
    // 圖例只列每條線的名字與顏色，不跟著游標印數值（uPlot 預設會多一格英文「Value」和一排「--」）。
    legend: {live: false},
    // 同聲道的線同色。指到位置的圖例時，先凸顯該位置的線。
    cursor: {focus: {prox: 0}},
    scales: {x: {time: false, distr: 3, range: (u, min, max) => [min, max]}},
    axes: [{label: view.labels.frequency_axis, ...frequencyAxis()}, {label: view.labels.level_axis, ...frequencyAxis()}],
    series: [{}, ...lines.map(({item}) => ({
      label: `${speakerName(item.role)} → ${pointName(item.receiver_id)}`,
      stroke: frequencyStroke(item.role), width: 1.5}))]},
    resultPlotData(lines), $("chart"));
}
function drawPair() {
  $("pair-detail").replaceChildren();
  if (!selectedPair) return;
  const rows = view.listening_area.pairs.filter((item) => detailRoles.has(item.role) &&
    item.group === selectedPair.group && item.receiver_id === selectedPair.receiver_id &&
    item.reference_id === selectedPair.reference_id).map((item) => [
      resultChannelLetter(item.role), label(item.metric), `${item.value_text} ${item.unit}`,
      `${item.limit_text} ${item.unit}`, item.over_limit ? `${item.excess_text} ${item.unit}` : item.excess_text,
      item.status_text,
    ]);
  const heading = node("h3", selectedPair.text);
  $("pair-detail").append(heading, tableElement(["聲道", "量", "位置差", "暫定線", "超出多少", "狀態"], rows));
}
// 目前選的那一顆按鈕看得出來（aria-pressed）；選的不是周圍點彼此時，下拉選單回到提示那一格。
function markPairs() {
  for (const element of $("pair-buttons").querySelectorAll("button"))
    element.setAttribute("aria-pressed", String(element.choice ? element.choice === selectedPair : !selectedPair));
  const select = $("peer-pairs");
  if (!select) return;
  if (!(selectedPair && selectedPair.group === "surrounding_to_surrounding")) select.value = "";
  // 選單選到一對時，選單本身也亮起來（跟按鈕一樣看得出目前選的是哪一對）。
  select.classList.toggle("chosen", select.value !== "");
}
function choosePair(pair) { selectedPair = pair; markPairs(); drawChart(); drawPair(); }
function drawPairChoices() {
  const holder = $("pair-buttons"); holder.replaceChildren();
  const active = view.listening_area.pair_choices.filter((item) => detailRoles.has(item.role));
  // 同一對座位共用按鈕，量到的差值仍依聲道列出。
  const choices = [...new Map(active.map((item) => [JSON.stringify([item.group, item.receiver_id, item.reference_id]), item])).values()];
  if (!choices.length) return;
  button(holder, "全部位置", () => choosePair(null));
  // 主位對周圍點：前面寫一次組名，按鈕只寫周圍點那一端（伺服器給的 button_text），六顆加選單才排得進一列。
  const primary = choices.filter((item) => item.group === "primary_to_surrounding");
  if (primary.length) {
    const group = node("span", `${label("primary_to_surrounding")}：`);
    group.className = "pair-group";
    holder.append(group);
  }
  for (const choice of primary) {
    const element = button(holder, choice.button_text, () => choosePair(choice));
    element.choice = choice;
  }
  // 周圍點彼此的配對多（六個周圍點就十五對），收進一個下拉選單。
  const peers = choices.filter((item) => item.group === "surrounding_to_surrounding");
  if (peers.length) {
    const select = document.createElement("select");
    select.id = "peer-pairs";
    select.setAttribute("aria-label", label("surrounding_to_surrounding"));
    select.append(new Option(`${label("surrounding_to_surrounding")}：選一對`, ""));
    peers.forEach((choice, index) => select.append(new Option(choice.text, String(index))));
    // 選回提示那一格＝不選任何一對：回到全部曲線（不然圖上還是剛才那一對，按鈕與選單卻看不出來）。
    select.onchange = () => choosePair(select.value === "" ? null : peers[Number(select.value)]);
    holder.append(select);
  }
  markPairs();
}
function drawListening() {
  $("listening-scope").textContent = view.listening_area.scope_note;
  $("listening-status").textContent = view.listening_area.state === "unavailable" ?
    `不可估：${view.listening_area.reason_codes.map(label).join("、")}` : "";
  drawPairChoices();
  const summaries = view.listening_area.summaries.filter((item) => detailRoles.has(item.role));
  const element = table($("summary"), ["喇叭", "量", "組", "重要性加權平均", "最差位置對", "最差差值", "最差差距暫定線", "超出多少"],
    summaries.map((item) => [speakerName(item.role), label(item.metric), label(item.group),
      `${item.weighted_mean_text} ${item.unit}`, item.worst_pair_text,
      `${item.worst_value_text} ${item.unit}`, "",
      item.over_limit ? `超過 ${item.excess_text} ${item.unit}` : item.excess_text]));
  // 「最差差距暫定線」那一格：線與「尚未正式校準」各自不拆開，放不下時在分號後面換行（不會剩一個「準」字在下一行）。
  summaries.forEach((item, index) => {
    const parts = [`${item.limit_text} ${item.unit}`, item.baseline_note].filter(Boolean);
    element.rows[index + 1].cells[6].replaceChildren(
      ...parts.map((part, at) => node("span", at < parts.length - 1 ? `${part}；` : part)));
  });
  drawPair();
}
function drawDetailedFrequency() {
  detailRoles = showDetailChannels(view.frequency_responses.filter(hasDetailedResponse).map((item) => item.role));
  selectedPair = null;
  drawChart();
  drawListening();
}
function drawCategories() {
  $("ranking-state").textContent = view.ranking_text;
  $("ranking-approximation").textContent = view.ranking_approximation_text;
  $("ranking-approximation").hidden = !view.ranking_approximation_text;
  $("ideal-source-note").textContent = view.ideal_source_note;
  $("cost-note").textContent = view.cost_note;
  const categories = table($("categories"), ["類別", "狀態", "代價", "注意事項", "說明"],
    view.categories.map((item) => [label(item.category), item.state_label, item.cost_text,
      item.flags_text, item.note]));
  view.categories.forEach((item, index) => {
    if (item.category !== "low_frequency_response") return;
    const content = document.createElement("div");
    for (const text of item.note.split("\n")) content.append(node("p", text));
    categories.rows[index + 1].cells[4].replaceChildren(folded(`${label(item.category)}詳情`, content));
  });
  // 方案裡有「鋼板直接貼在棉上」的構造（#1208 第 2 支）：伺服器給的那一格（view.reference_only）有才畫——表上方一塊說明
  // （一句＋點開才有的原因），要標的那幾列「注意事項」最前面一個小標籤。字與哪幾列都是伺服器定的，這裡不判斷、不寫字。
  const reference = view.reference_only;
  if (reference) {
    const note = document.createElement("div");
    note.className = "ref-note"; note.id = "categories-reference";
    const say = node("span", reference.sentence); say.className = "ref-say";
    note.append(say, folded(reference.why_label, node("p", reference.why)));
    $("categories").prepend(note);
    view.categories.forEach((item, index) => {
      if (!reference.categories.includes(item.category)) return;
      const tag = node("span", reference.tag); tag.className = "ref-tag";
      categories.rows[index + 1].cells[3].prepend(tag, " ");
    });
  }
  // 評估器版本與原因碼是給查問題用的，收在「技術細節」摺疊區。
  table($("category-technical"), ["類別", "評估器版本", "原因碼"],
    view.categories.map((item) => [label(item.category), item.evaluator_version || "—",
      item.reason_codes.map(label).join("、") || "無"]));
}
function fieldsText(fields) { return fields.map(([name, value]) => `${name}：${value}`).join("；"); }
function drawAlerts() {
  const target = $("alerts"); target.replaceChildren();
  if (view.furniture_flutter_text) target.append(node("p", view.furniture_flutter_text));
  const gap = view.flutter_gap_text || "";  // 顫動有頻帶沒判時不能只說沒有警戒（#1843）
  if (!view.alerts.length && !view.flutter_groups.length) {
    target.append(node("p", gap ? `${gap}，其餘沒有警戒` : "沒有警戒")); return;
  }
  if (gap) target.append(node("p", gap));
  for (const item of view.alerts) {
    const block = document.createElement("article");
    block.append(node("h3", item.heading_text));
    block.append(node("p", [item.place_text, fieldsText(item.fields)].join("；")));
    if (item.excess_text !== null)
      block.append(node("p", `超出多少：${item.excess_text}${item.baseline_note ? `；${item.baseline_note}` : ""}`));
    target.append(block);
  }
  // 牆間顫動：一對牆一筆，逐帶明細收進摺疊區。
  for (const group of view.flutter_groups) {
    const block = document.createElement("article");
    block.className = "flutter";
    block.append(node("h3", group.heading_text), node("p", fieldsText(group.fields)),
      node("p", group.summary_text),
      folded(group.detail_summary_text, tableElement(["名義中心頻率", "中心頻率", "持續度", "本房同帶 T20", "超出多少"],
        group.bands.map((band) => [band.nominal_text, band.center_text, band.duration_text,
          band.room_t20_text, band.excess_text]))));
    target.append(block);
  }
}
function drawReverb() {
  $("reverb-note").textContent = view.reverberation.caption_text;
  $("reverb-compare-note").textContent = view.reverberation.compare_note;
  const element = table($("reverb"), ["頻帶", "T20（秒）", "T30（秒）", "目標下限", "目標上限", "跟目標比", "量得到嗎"],
    view.reverberation.bands.map((item) => [item.center_text, item.t20_text, item.t30_text,
      item.target_low_text || "—", item.target_high_text || "—", item.verdict_text, item.measured_text]));
  // 「跟目標比」照伺服器的判定上色，只是好認；判定本身是伺服器給的。
  view.reverberation.bands.forEach((item, index) => {
    element.rows[index + 1].cells[5].dataset.verdict = item.verdict;
  });
}
const PATH_HEADINGS = ["延遲", "相對直達音量", "水平角", "仰角", "方向", "反射經過的面"];
function pathRows(paths) {
  return paths.map((path) => [path.delay_text, path.level_text, path.azimuth_text,
    path.elevation_text, label(path.zone), path.surface_text || path.wall_sequence.join(" → ")]);
}
function drawReflections() {
  const target = $("reflections"); target.replaceChildren();
  // 一支喇叭一塊（article 有分隔線），兩支的表才不會黏在一起。
  for (const channel of view.reflections) {
    const block = document.createElement("article");
    block.append(node("h3", channel.heading_text));
    // 「路徑數值驗證」只講反射路徑算到的階數在數值驗證範圍內；注意事項是伺服器給的白話句子，自己一行。
    block.append(node("p", `結論：${label(channel.state)}；涵蓋：${channel.coverage_text}；路徑數值驗證：${channel.validation_text}；原因：${channel.reason_codes.map(label).join("、") || "無"}`),
      node("p", `注意事項：${channel.flags_text || "無"}`));
    if (channel.window_text) block.append(node("p", channel.window_text));
    // 時間窗內的直接列；窗外的收進摺疊區，摘要行說有幾條。
    const inside = channel.paths.filter((path) => path.within_window);
    const outside = channel.paths.filter((path) => !path.within_window);
    if (inside.length) block.append(tableElement(PATH_HEADINGS, pathRows(inside)));
    if (outside.length)
      block.append(folded(channel.outside_summary_text, tableElement(PATH_HEADINGS, pathRows(outside))));
    target.append(block);
  }
}
function drawMeasuredWalls() {
  const walls = view.measured_walls || [];
  $("measured-walls").hidden = !walls.length;
  const target = $("measured-wall-details"); target.replaceChildren();
  for (const wall of walls) {
    const block = node("div", ""); block.className = "measured-wall";
    block.append(node("h3", wall.wall_name));
    for (const line of wall.header_lines) block.append(node("p", line));
    block.append(node("h4", wall.seam_heading), node("p", wall.seam_note));
    const wrapper = node("div", ""); wrapper.className = "table-wrap";
    const seams = tableElement(["端點頻率", "量", "實測", "底構造", "差"], wall.rows);
    seams.classList.add("measured-seams"); wrapper.append(seams); block.append(wrapper); target.append(block);
  }
}
function drawConstructionNotes() {
  $("material-research-notice").textContent = view.material_research_notice || "";
  $("material-research-notice").hidden = !view.material_research_notice;
  const lines = view.construction_notes || [];
  $("construction-notes").hidden = !lines.length;
  const target = $("construction-note-lines"); target.replaceChildren();
  for (const text of lines) target.append(node("p", text));
}
function drawFurniture() {
  $("furniture").hidden = !view.furniture_reason;
  if (view.furniture.length) table($("furniture-list"), ["家具", "材質", "未知頻帶"], view.furniture);
  $("furniture-reason").textContent = view.furniture_reason;
  const notes = $("furniture-notes"); notes.replaceChildren();
  for (const text of view.furniture_notes) notes.append(node("p", text));
  $("frequency-furniture-note").hidden = !view.frequency_note;
  $("frequency-furniture-note").querySelector("a").textContent = view.frequency_note;
}
// 重算：按下就停用，開始了就一直停用（再按一次會多起一份好幾分鐘的計算）；沒開始才放回來。
async function rerun(url, stateId, trigger) {
  const target = $(stateId);
  trigger.disabled = true;
  target.textContent = "正在送出…";
  let response;
  try {
    response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
  } catch {
    trigger.disabled = false;
    target.textContent = "計算沒有送出：連不上網頁伺服器；確認伺服器開著再按一次";
    return;
  }
  const data = await response.json().catch(() => ({}));
  if (response.ok) { rerunStarted(target, data); return; }
  trigger.disabled = false;
  target.textContent = data.error || (data.problems ?
    `這份結果的方案過不了現在的檢查；請在方案輸入頁打開這個方案、改好下面幾項，另存新名字再算：\n${
      (data.problems || []).map((item) => item.text).join("\n")}` : `計算沒有開始（網頁伺服器回應 ${response.status}）`);
}
// 開始了：說要等多久（伺服器給的參考秒數）、新結果去哪裡看；計算代號不印。
function rerunStarted(target, data) {
  const wait = Number.isFinite(data.reference_s) ? `，參考時間約 ${Math.round(data.reference_s / 60)} 分鐘` : "";
  const link = node("a", "前往方案輸入頁");
  link.href = "/";
  target.replaceChildren(`已開始計算完整數據${wait}。\n計算進度和算好的新結果都在方案輸入頁看（新結果會列在「結果清單」）；這一頁不會自己換成新結果。`, link);
}
// 「回 01 改方案」按下去先問伺服器：現在存著的同名方案還是不是算這份結果的那一版（另一個分頁可能封存後另建了同名）。
// 不是就先說清楚、留在這一頁，再按一次才去；問不到就照常去（審查 4a 21）。
let backNoted = false;
async function backToInput(event) {
  if (backNoted || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  const target = event.currentTarget.href;
  const data = await fetch(`/api/results/${resultId}/scheme-note`).then((response) => response.json()).catch(() => ({}));
  if (!data.back_note) { location.href = target; return; }
  backNoted = true;
  $("back-note").hidden = false; $("back-note").textContent = data.back_note;
}
function drawResultPlan() {
  if (!view?.plan) return;
  drawPlan(view.plan, {planXY: "result-plan-xy", planXZ: "result-plan-xz",
    detail: $("result-plan-detail"), legend: $("result-plan-legend")});
}
window.addEventListener("DOMContentLoaded", () => {
  $("back-to-input").addEventListener("click", backToInput);
  // 「全部明細」預設收著時畫的平面圖量不到字框；展開時重畫一次讓標籤避讓與字級生效（4a agy 新-01）。
  const more = $("result-more");
  if (more && typeof MutationObserver !== "undefined") {
    new MutationObserver(() => { if (!more.hidden) drawResultPlan(); })
      .observe(more, {attributes: true, attributeFilter: ["hidden"]});
  }
});
function showRejection(response, data) {
  if (data.server_notice) {
    $("server-notice").hidden = false;
    $("server-notice").textContent = data.server_notice;
  }
  // 舊格式：伺服器給種類與一句白話；技術原因收進摺疊區，要查時再點開。
  const oldFormat = !data.server_notice && data.reason_kind === "old_format";
  $("rejection").hidden = false;
  $("rejection-title").textContent = data.server_notice ? "網頁伺服器要重開" : oldFormat ? "舊格式的結果" :
    (response.status === 409 ? "結果被拒收" : "結果讀取失敗");
  $("reject-reason").textContent = data.server_notice ? "" : oldFormat ? data.reason_text :
    (response.status === 409 ? `被拒收：${data.reason}` : `伺服器回應 ${response.status}：${data.error || data.reason}`);
  $("reject-detail").hidden = !oldFormat;
  $("reject-technical").textContent = oldFormat ? data.reason : "";
  $("rerun").hidden = response.status !== 409 || !!data.server_notice || !data.rerun_url;
  if (!$("rerun").hidden) $("rerun").onclick = () => rerun(data.rerun_url, "rerun-state", $("rerun"));
}
// 計算行程已經不在（伺服器判的），或等滿上限還沒等到：不說「讀取失敗」，說這次計算的狀態不明、講原因，
// 給回 01 打開這個方案的連結（那裡看得到還在算的那一筆、停得掉，或再算一次）；方案名從現成的計算紀錄拿，拿不到就只回 01（審查 4a 19）。
// 失敗或被停掉而沒寫出結果（審查 4a 19 補）走同一條路，只換標題；代號與離開碼不上畫面。
async function showUnknown(reason, next, title = "這次計算的狀態不明") {
  $("run-notice").hidden = true;
  $("rejection").hidden = false;
  $("rejection-title").textContent = title;
  $("reject-reason").textContent = reason;
  $("reject-next").hidden = false;
  $("reject-restart").textContent = next;
  const run = await fetch(`/api/runs/${resultId}`).then((response) => response.json()).catch(() => ({}));
  if (typeof run.scheme_id === "string") $("reject-restart").href = `/?scheme=${encodeURIComponent(run.scheme_id)}`;
  if (typeof run.scheme_id === "string") document.body.dataset.scheme = run.scheme_id;  // 頂列 01–04 帶這一份（審查 #1736 第 6 條）
}
// 這一次計算的短備註（#2263）就是這一頁的標題，沒寫就用方案的名字；按「改備註」才變成輸入格。存在伺服器另一個小檔，不動結果與方案。
// 讀不到不等於沒寫：說讀不到、給「重試」，問到了才給改（不然會把看不見的那一句蓋掉）。
let noteAsk = 0;  // 每問一次、每存一次就換一號：回來時已經不是最新那一號，就不准動畫面
async function askNote(options) {
  const ask = ++noteAsk;
  const reply = await fetch(`/api/results/${resultId}/note`, options).catch(() => null);
  const answer = await reply?.json().catch(() => null);
  return {late: ask !== noteAsk, note: reply?.ok && typeof answer?.note === "string" ? answer.note : null, error: answer?.error};
}
async function loadNote() {
  const answer = await askNote();
  if (answer.late) return;
  if (answer.note === null) drawNoteUnread(); else drawNote(answer.note);
}
function drawNoteUnread() {
  const box = $("run-note"), said = Object.assign(document.createElement("span"), {role: "status", textContent: "備註讀不到 "});
  const again = Object.assign(document.createElement("button"), {type: "button", textContent: "重試"});
  again.onclick = async () => {
    again.disabled = true;
    await loadNote();
    box.querySelector("button").focus();
  };
  $("run-title").textContent = $("run-title").title = view.display_name;
  $("run-title").hidden = false;
  box.replaceChildren(said, again);
}
function drawNote(saved) {
  const box = $("run-note"), title = $("run-title");
  title.textContent = saved || view.display_name;
  title.title = view.display_name;
  title.hidden = false;
  const edit = Object.assign(document.createElement("button"), {type: "button", textContent: saved ? "改備註" : "寫備註"});
  edit.onclick = () => editNote(box, saved);
  box.replaceChildren(edit);
}
function editNote(box, saved) {
  const form = document.createElement("form"), said = Object.assign(document.createElement("span"), {role: "status"});
  const field = Object.assign(document.createElement("input"), {type: "text", value: saved, maxLength: 60});
  field.setAttribute("aria-label", "這一次計算的備註");
  const save = Object.assign(document.createElement("button"), {type: "submit", textContent: "存"});
  const cancel = Object.assign(document.createElement("button"), {type: "button", textContent: "取消"});
  let sending = false, unsure = false;  // unsure：送出去了、沒等到回答，不知道有沒有存到
  // 一次只准一筆在路上：等回答的時候字、存、取消、Enter、Escape 全部鎖住，先送的才不會蓋掉後改的。
  const lock = (on) => { sending = on; for (const part of [field, save, cancel]) part.disabled = on; };
  const close = (note) => { drawNote(note); box.querySelector("button").focus(); };
  const leave = async () => {
    if (sending) return;
    if (!unsure) { close(saved); return; }
    lock(true);  // 不知道存到哪一版：照伺服器現在那一句畫，不照自己記得的
    await loadNote();
    box.querySelector("button").focus();
  };
  cancel.onclick = leave;
  field.onkeydown = (event) => { if (event.key === "Escape") leave(); };
  form.onsubmit = async (event) => {
    event.preventDefault();
    if (sending) return;
    lock(true);
    said.textContent = "正在存…";
    const answer = await askNote({method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify({note: field.value})});
    if (answer.late) return;
    if (answer.note !== null) { close(answer.note); return; }
    lock(false);
    unsure ||= !answer.error;
    said.textContent = answer.error ?? "不確定有沒有存到：網頁伺服器沒有回答；請再按一次「存」";
    field.focus();
  };
  form.append(field, save, cancel, said);
  $("run-title").hidden = true;  // 標題就是備註：改的時候只留輸入格
  box.replaceChildren(form);
  field.focus();
}
async function load() {
  let response, data;
  try {
    response = await fetch(`/api/results/${resultId}`).catch((error) => { throw Object.assign(error, {offline: true}); });
    data = await response.json();
  } finally { $("loading").hidden = true; }
  // 一般計算還在跑、結果檔還沒寫出來：只說還在算，隔幾秒再讀，寫出來就照常畫（不是讀取失敗）。
  const waiting = !response.ok && data.waiting_text && Date.now() - waitingSince < WAITING_LIMIT_MS;
  $("run-notice").hidden = !(waiting || data.run_notice);
  $("run-notice").textContent = waiting ? data.waiting_text : (data.run_notice || "");
  if (waiting) { window.setTimeout(pollWhileWaiting, WAITING_POLL_MS); return; }
  if (!response.ok && data.waiting_text) {
    showUnknown("等了超過一小時還沒有結果；伺服器那邊還記著「計算中」", "回 01 看這次計算");
    return;
  }
  if (!response.ok && data.run_unknown) { showUnknown(data.error, "回 01 再算一次"); return; }
  if (!response.ok && data.run_failed) { showUnknown(data.error, "回 01 再算一次", "計算失敗"); return; }
  if (!response.ok && data.run_stopped) { showUnknown(data.error, "回 01 再算一次", "計算被停掉了"); return; }
  if (!response.ok) { showRejection(response, data); return; }
  if (data.scheme_id) $("back-to-input").href = `/?scheme=${encodeURIComponent(data.scheme_id)}`;
  if (data.scheme_id) document.body.dataset.scheme = data.scheme_id;  // 頂列 01–04 帶這一份，不退回上次打開的那一份（審查 #1735 第 7 條）
  view = data; $("content").hidden = false;
  drawResultPlan();
  drawCapabilities(view);
  // 標題直接說是哪一份（#1134）；方案與日期那一行照舊，計算時間收進技術細節。
  $("page-title").textContent = `計算結果：「${view.display_name}」`;
  document.title = `計算結果：${view.display_name}`;
  $("identity").textContent = `方案：${view.display_name}；日期：${view.run_date}`;
  $("room-line").textContent = view.room_line;
  $("speaker-setup").textContent = view.speaker_setup_line;
  $("speaker-setup").hidden = !view.speaker_setup_line;
  $("timings").textContent = `計算時間：求解 ${view.timing_texts.solve_s}；輸出 ${view.timing_texts.output_s}；評估 ${view.timing_texts.evaluate_s}；全程 ${view.timing_texts.total_s}`;
  // 讀回等級與白話由伺服器判；物理改過才給重算網址，版本碼與物理身分收進技術細節。
  $("fingerprint-status").textContent = view.standing_text;
  $("fingerprint-status").classList.toggle("notice", view.standing !== "current");
  $("standing-box").hidden = view.standing === "current";  // 跟現在相同就不佔第一層的位置
  // 技術細節只在讀到結果時才有東西：拒收頁不顯示這個空的摺疊區。
  $("header-technical").textContent = `方案代號：${view.scheme_id}；程式版本碼：${view.engine_commit_text}；物理身分前 12 碼：${view.fingerprint_text}`;
  $("header-details").hidden = false;
  $("fingerprint-rerun").hidden = !view.rerun_url;
  if (view.rerun_url) $("fingerprint-rerun").onclick = () =>
    rerun(view.rerun_url, "fingerprint-rerun-state", $("fingerprint-rerun"));
  drawDetailedFrequency(); drawCategories(); drawAlerts(); drawReverb(); drawReflections(); drawFurniture(); drawConstructionNotes(); drawMeasuredWalls();
  window.drawFirstLayer?.(view);  // 第一層（result_summary.js）
  loadModalDiagnosis(resultId);
  loadZoneResult(resultId);
  $("run-title").textContent = view.display_name;  // 備註另外問，問到再換上
  loadNote();
  if (data.run_status === "running") window.setTimeout(followRun, WAITING_POLL_MS);
}
// 結果檔寫出來了、計算紀錄卻還是「計算中」：畫完之後照樣隔幾秒問一次，不是計算中了就整頁重讀一次、畫最後那一份；
// 一時連不上就下一次再問（審查 4a 20）。不重跑 load()：它會再掛一次模態與分區的輪詢。
async function followRun() {
  const response = await fetch(`/api/results/${resultId}`).catch(() => null);
  const data = response && await response.json().catch(() => null);
  if (!data || (response.ok && data.run_status === "running")) { window.setTimeout(followRun, WAITING_POLL_MS); return; }
  location.reload();
}
function showLoadError(error) {
  $("loading").hidden = true;
  $("run-notice").hidden = true;
  $("rejection").hidden = false; $("reject-reason").textContent = String(error);
}
// 等算完的途中一次讀不到、而且是根本連不上（網路瞬斷、休眠喚醒）：說一句連不上、隔幾秒照樣再讀，不當成讀取失敗
// （另一家審查 新-03）；伺服器有回、但回的讀不懂，照舊算讀取失敗。第一次開頁就連不上也照舊算讀取失敗。
function pollWhileWaiting() {
  load().catch((error) => {
    if (!error.offline) { showLoadError(error); return; }
    // 斷線重試也共用同一個上限：等滿一小時還連不上就說狀態不明、給回 01 的路，不再每三秒重試（審查 4a 19）。
    if (Date.now() - waitingSince >= WAITING_LIMIT_MS) {
      showUnknown("等滿一小時了，這段時間一直連不上網頁伺服器", "回 01 看這次計算");
      return;
    }
    $("run-notice").hidden = false;
    $("run-notice").textContent = "暫時連不上網頁伺服器，過幾秒會再讀";
    window.setTimeout(pollWhileWaiting, WAITING_POLL_MS);
  });
}
window.addEventListener("DOMContentLoaded", () => load().catch(showLoadError));
