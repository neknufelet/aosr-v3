// 04 結果的第一層（#1342 定稿）：一句結論、三個數字對目標、施工清單、小 3D（實心＝要貼的地方）、主位頻響（有原牆就疊虛線）。
// 字與數字都由伺服器給（結果頁的 summary、分區附表的 build）；這裡只排版。第二層（低頻、反射、衰減、聽位能量、不確定）
// 是底下原本那幾節，按鈕打開「明細」並捲到那一節；打開與否記在這台瀏覽器（只是看法的偏好）。
// node／LINE_COLORS／AXIS／speakerName 借 results.js 的；startZoneBaseline 借 zone_result.js 的（同一頁的一般腳本共用全域）。
(() => {
const NS = "http://www.w3.org/2000/svg";
const MORE_KEY = "aosr-result-more";
const first = {view: null, zones: null, baseline: null, baselineFor: null, chart: null};
const room = {yaw: -2.35, pitch: 0.55, drag: null};
const byId = (id) => document.getElementById(id);

function svg(tag, attrs = {}, text) {
  const element = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, String(value));
  if (text !== undefined) element.textContent = text;
  return element;
}
function moreOpen() { try { return localStorage.getItem(MORE_KEY) === "open"; } catch { return false; } }
function rememberMore(open) { try { localStorage.setItem(MORE_KEY, open ? "open" : "closed"); } catch { /* 只是偏好 */ } }
function showMore(open) {
  byId("result-more").hidden = !open;
  rememberMore(open);
}
// 第二層按鈕：打開明細、打開那一節的摺疊、捲過去。
function goMore(target) {
  showMore(true);
  const place = byId(target);
  if (!place) return;
  if (place.tagName === "DETAILS") place.open = true;
  place.scrollIntoView({block: "start"});
}

function figureCard(figure, before) {
  const card = document.createElement("div");
  card.className = "rs-figure"; card.dataset.key = figure.key; card.dataset.verdict = figure.verdict;
  const value = node("p", figure.value_text); value.className = "rs-value";
  const notes = [figure.target_text, figure.detail_text, before ? `原牆 ${before.value_text}` : "原牆 還沒算"].filter(Boolean);
  const note = node("p", notes.join(" · ")); note.className = "rs-note";
  card.append(node("p", figure.label), value, note);
  card.firstChild.className = "rs-label";
  return card;
}
function drawFigures() {
  const summary = first.view.summary, before = first.baseline?.summary;
  byId("result-figures").replaceChildren(...summary.figures.map((figure) =>
    figureCard(figure, before?.figures.find((item) => item.key === figure.key))));
  const lead = first.zones?.build?.lead_text;
  byId("result-headline").textContent = lead ? `${lead}：${summary.issues_text}` : summary.issues_text;
}

function drawBuild() {
  const build = first.zones?.build;
  byId("build-block").hidden = !build;
  byId("export-build").hidden = !build;
  if (!build) { byId("build-list").replaceChildren(); return; }
  byId("build-list").replaceChildren(tableElement(["厚度", "做法", "貼哪裡", "面積"],
    build.rows.map((row) => [row.depth_text, row.method_text, row.where_text, row.area_text])));
}
// 匯出施工清單：一份 CSV（Excel 打得開，前面帶 BOM），欄位同畫面那張表。
function exportBuild() {
  const build = first.zones?.build;
  if (!build) return;
  const cell = (text) => `"${String(text).replaceAll('"', '""')}"`;
  const lines = [["厚度", "做法", "貼哪裡", "面積"], ...build.rows.map((row) =>
    [row.depth_text, row.method_text, row.where_text, row.area_text])].map((row) => row.map(cell).join(","));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(["﻿" + lines.join("\r\n")], {type: "text/csv"}));
  link.download = `施工清單-${first.view.scheme_id}.csv`;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// 小 3D：細線房間，要貼的地方塗實心，喇叭與主位一個點；拖曳轉（同 03 的看法）。
function onFace(wall, size, u, v) {
  return {x0: [0, u, v], xL: [size.Lx, u, v], y0: [u, 0, v], yL: [u, size.Ly, v],
          floor: [u, v, 0], ceiling: [u, v, size.Lz]}[wall];
}
function drawRoom() {
  const picture = byId("result-room"), size = first.view.plan.room;
  const width = 520, height = 300, c = [size.Lx / 2, size.Ly / 2, size.Lz / 2];
  picture.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const turn = ([x, y, z]) => {
    const dx = x - c[0], dy = y - c[1], dz = z - c[2];
    const u = dx * Math.cos(room.yaw) - dy * Math.sin(room.yaw), w = dx * Math.sin(room.yaw) + dy * Math.cos(room.yaw);
    return [u, w * Math.sin(room.pitch) + dz * Math.cos(room.pitch)];
  };
  const corner = (i) => [i & 4 ? size.Lx : 0, i & 2 ? size.Ly : 0, i & 1 ? size.Lz : 0];
  const corners = [...Array(8).keys()].map((i) => turn(corner(i)));
  const us = corners.map((p) => p[0]), vs = corners.map((p) => p[1]);
  const scale = 0.88 * Math.min(width / (Math.max(...us) - Math.min(...us)), height / (Math.max(...vs) - Math.min(...vs)));
  const mu = (Math.max(...us) + Math.min(...us)) / 2, mv = (Math.max(...vs) + Math.min(...vs)) / 2;
  const at = (point) => { const [u, v] = turn(point); return [width / 2 + (u - mu) * scale, height / 2 - (v - mv) * scale]; };
  const parts = [];
  for (const row of first.zones?.build?.rows ?? []) for (const patch of row.patches) {
    const [u0, u1] = patch.u_m, [v0, v1] = patch.v_m;
    const points = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]].map(([u, v]) => at(onFace(patch.wall, size, u, v)).map((n) => n.toFixed(1)).join(","));
    parts.push(svg("polygon", {points: points.join(" "), class: "rs-patch", "data-wall": patch.wall}));
  }
  for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) {
    const [a, b] = [at(corner(i)), at(corner(i | bit))];
    parts.push(svg("line", {x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "rs-edge"}));
  }
  const marks = [...first.view.plan.speakers.map((item) => [item.point, item.role_label]),
    ...first.view.plan.receivers.filter((item) => item.role === "primary").map((item) => [item.point, "主位"])];
  for (const [point, label] of marks) {
    const [x, y] = at([point.x, point.y, point.z]);
    parts.push(svg("circle", {cx: x, cy: y, r: 3.5, class: "rs-mark"}), svg("text", {x: x + 6, y: y - 5, class: "rs-mark-word"}, label));
  }
  picture.replaceChildren(...parts);
}
function dragRoom(picture) {
  picture.addEventListener("pointerdown", (event) => {
    room.drag = {x: event.clientX, y: event.clientY, yaw: room.yaw, pitch: room.pitch};
    picture.setPointerCapture(event.pointerId);
  });
  picture.addEventListener("pointermove", (event) => {
    if (!room.drag) return;
    room.yaw = room.drag.yaw + (event.clientX - room.drag.x) * 0.01;
    room.pitch = Math.max(0.08, Math.min(1.45, room.drag.pitch + (event.clientY - room.drag.y) * 0.01));
    drawRoom();
  });
  const stop = () => { room.drag = null; };
  picture.addEventListener("pointerup", stop);
  picture.addEventListener("pointercancel", stop);
}

// 主位頻響：每支喇叭到主位一條實線；原牆算好了就同色疊一條虛線。
function primaryCurves(view) {
  const out = [];
  for (const role of new Set(view.frequency_responses.map((item) => item.role))) {
    const all = view.frequency_responses.filter((item) => item.role === role);
    const index = all.findIndex((item) => item.receiver_role === "primary");
    if (index >= 0) out.push({role, x: view.frequency_plot_data[role][0], y: view.frequency_plot_data[role][index + 1]});
  }
  return out;
}
function drawChart() {
  const target = byId("summary-chart");
  if (first.chart) first.chart.destroy();
  target.replaceChildren();
  const after = primaryCurves(first.view);
  if (!after.length || typeof uPlot === "undefined") return;
  const before = first.baseline ? primaryCurves(first.baseline) : [];
  const x = after[0].x;
  const series = [{}], data = [x];
  after.forEach((curve, index) => {
    series.push({label: `${speakerName(curve.role)}（改造後）`, stroke: LINE_COLORS[index % LINE_COLORS.length], width: 1.5});
    data.push(curve.y);
  });
  before.forEach((curve, index) => {
    // 原牆那一份的頻率軸要跟這一份一樣才疊；不一樣就不畫，不內插。
    if (curve.x.length !== x.length || curve.x.some((value, at) => value !== x[at])) return;
    series.push({label: `${speakerName(curve.role)}（原牆）`, stroke: LINE_COLORS[index % LINE_COLORS.length], width: 1, dash: [5, 4]});
    data.push(curve.y);
  });
  first.chart = new uPlot({width: Math.min(target.clientWidth || 640, 760), height: 300, legend: {live: false},
    scales: {x: {time: false, distr: 3, range: (u, min, max) => [min, max]}},
    axes: [{...AXIS()}, {label: "dB", ...AXIS()}], series}, data, target);
}

// 原牆那一框：還沒算就說要等多久、給「算原牆」；在算就說在算；算好就把原牆那一份讀來疊。
function drawBaseline() {
  const zones = first.zones, box = byId("baseline-box");
  const show = Boolean(zones?.zoned) && zones.state !== "done" && zones.state !== "same";
  box.hidden = !show;
  if (!show) return;
  byId("baseline-say").textContent = zones.can_start ? `要看改了多少：${zones.state_text}` : zones.state_text;
  byId("baseline-start").hidden = !zones.can_start;
  byId("baseline-start").disabled = false;
}
async function loadBaseline() {
  const id = first.zones?.state === "done" ? first.zones.baseline_run_id : null;
  if (!id || first.baselineFor === id) return;
  first.baselineFor = id;
  try {
    const response = await fetch(`/api/results/${id}`);
    if (!response.ok) return;
    first.baseline = await response.json();
  } catch { return; }
  drawFigures(); drawChart();
}

function drawUnsure() {
  const items = (first.view.caveats || []).filter((item) => item.kind === "uncertainty");
  byId("unsure-button").textContent = `${items.length} 處不確定 ▸`;
  byId("unsure-title").textContent = `${items.length} 處不確定`;
  byId("unsure-list").replaceChildren(...items.map((item) => node("li", item.short)));
}

// results.js 讀到結果時叫（view）；zone_result.js 每次讀到分區附表時叫（zones）。
window.drawFirstLayer = (view) => {
  first.view = view;
  drawFigures(); drawBuild(); drawRoom(); drawChart(); drawUnsure();
};
window.drawFirstLayerZones = (zones) => {
  first.zones = zones;
  if (!first.view) return;
  drawFigures(); drawBuild(); drawRoom(); drawBaseline(); loadBaseline();
};
window.addEventListener("DOMContentLoaded", () => {
  byId("result-more").hidden = !moreOpen();
  for (const item of byId("result-more-bar").querySelectorAll("button[data-more]"))
    item.onclick = () => goMore(item.dataset.more);
  byId("result-more-close").onclick = () => { showMore(false); byId("result-first").scrollIntoView({block: "start"}); };
  byId("export-build").onclick = exportBuild;
  // 開算借分區附表那一支（同一個入口、同一套防連按）；沒開成就把它的那句話搬上來、按鈕放回來。
  byId("baseline-start").onclick = async () => {
    byId("baseline-start").disabled = true;
    await startZoneBaseline(location.pathname.split("/").pop());
    if (!byId("zone-baseline-start").disabled) {
      byId("baseline-say").textContent = byId("zone-start-state").textContent;
      byId("baseline-start").disabled = false;
    }
  };
  dragRoom(byId("result-room"));
});
})();
