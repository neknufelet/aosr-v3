/* 共用方案圖面：文字與點資料都由伺服器提供。 */
(() => {
function svgNode(name, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
// 字壓到別的字或別的點就往下挪一格（step，由呼叫端依畫框換算），最多試 24 次。
function separateLabels(labels, text, circles, ownCircle, step) {
  for (let tries = 0; tries < 24; tries++) {
    const box = text.getBBox();
    const crossesLabel = labels.some((other) => {
      const old = other.getBBox();
      return box.x < old.x + old.width && old.x < box.x + box.width &&
        box.y < old.y + old.height && old.y < box.y + box.height;
    });
    const crossesCircle = circles.some((circle) => {
      if (circle === ownCircle) return false;
      const x = Number(circle.getAttribute("cx"));
      const y = Number(circle.getAttribute("cy"));
      const r = Number(circle.getAttribute("r"));
      return box.x < x + r && x - r < box.x + box.width &&
        box.y < y + r && y - r < box.y + box.height;
    });
    if (!crossesLabel && !crossesCircle) break;
    text.setAttribute("y", Number(text.getAttribute("y")) + step);
  }
  labels.push(text);
}
function drawObjects(svg, plan, vertical, x, y, unit, changedKeys, detailTarget) {
  for (const item of [...(plan.furniture || []), ...(plan.cabinets || [])]) {
    const cabinet = item.kind === "cabinet";
    const cloud = item.kind === "ceiling_cloud";
    const table = ["desk", "coffee_table"].includes(item.kind);
    const changed = !cabinet && changedKeys.has(item.key);
    const group = svgNode("g", {[cabinet ? "data-cabinet" : "data-furniture"]: item.id, tabindex: 0});
    const title = svgNode("title", {}); title.textContent = item.detail_text; group.append(title);
    group.append(svgNode("polygon", {
      points: (vertical ? item.side_polygon : item.polygon).map(([u, v]) => `${x(u)},${y(v)}`).join(" "),
      fill: cloud || table ? "none" : cabinet ? "#db6b3a" : "#697e6a", "fill-opacity": "0.22",
      "pointer-events": "all",
      stroke: item.blocked ? "#c62828" : changed ? "#b01b6a" : cabinet ? "#db6b3a" : "#697e6a",
      "stroke-width": (item.blocked || changed ? 2.5 : 1.5) * unit,
      ...(cloud ? {"stroke-dasharray": `${5 * unit} ${4 * unit}`} : {}),
      class: [changed ? "changed-furniture" : "", item.blocked ? "blocked-furniture" : ""].join(" ")}));
    group.addEventListener("click", () => { detailTarget.textContent = item.detail_text; });
    group.addEventListener("keydown", (event) => {
      if (event.key === "Enter") detailTarget.textContent = item.detail_text;
    });
    svg.append(group);
  }
}
const OPPOSITE_WALL = {x0: "xL", xL: "x0", y0: "yL", yL: "y0"};
const LEFT_WALL = {x0: "y0", xL: "yL", y0: "xL", yL: "x0"};
// 平面圖四面牆名（前牆／後牆／左側牆／右側牆）：優先看方案平面或伺服器判斷，結果頁／比較頁則由喇叭與主位方向推。
function frontWallOf(plan) {
  const fromScheme = typeof scheme === "undefined" ? null : scheme?.scene?.plan?.front_wall;
  if (fromScheme && OPPOSITE_WALL[fromScheme]) return fromScheme;
  const fromFacts = typeof inputPreview === "undefined" ? null : inputPreview?.room_facts?.front_wall;
  if (fromFacts && OPPOSITE_WALL[fromFacts]) return fromFacts;
  if (typeof wallNames !== "undefined" && wallNames) {
    const named = Object.keys(OPPOSITE_WALL).find((wall) => wallNames[wall] === "前牆");
    if (named) return named;
  }
  const primary = (plan.receivers || []).find((item) => item.role === "primary")?.point;
  const speakers = (plan.speakers || []).map((item) => item.point).filter(Boolean);
  if (primary && speakers.length) {
    const mx = speakers.reduce((sum, p) => sum + p.x, 0) / speakers.length;
    const my = speakers.reduce((sum, p) => sum + p.y, 0) / speakers.length;
    const dx = mx - primary.x, dy = my - primary.y;
    if (Math.abs(dx) >= Math.abs(dy) && Math.abs(dx) > 1e-6) return dx < 0 ? "x0" : "xL";
    if (Math.abs(dy) > 1e-6) return dy < 0 ? "y0" : "yL";
  }
  return null;
}
function drawWallLabels(svg, range, x, y, unit, plan) {
  const front = frontWallOf(plan);
  if (!front) return;
  const back = OPPOSITE_WALL[front], left = LEFT_WALL[front], right = OPPOSITE_WALL[left];
  const labels = {[front]: ["前牆", "front"], [back]: ["後牆", "back"],
    [left]: ["左側牆", "left"], [right]: ["右側牆", "right"]};
  const midX = (x(range.u[0]) + x(range.u[1])) / 2;
  const midY = (y(range.v[0]) + y(range.v[1])) / 2;
  const size = 12 * unit, lineGap = 14 * unit;
  const place = {
    x0: {x: x(range.u[0]) - 16 * unit, y: midY, vertical: true},
    xL: {x: x(range.u[1]) + 16 * unit, y: midY, vertical: true},
    y0: {x: midX, y: y(range.v[0]) + 20 * unit, vertical: false},
    yL: {x: midX, y: y(range.v[1]) - 10 * unit, vertical: false},
  };
  for (const [wall, [text, role]] of Object.entries(labels)) {
    const pos = place[wall];
    const node = svgNode("text", {
      x: pos.x, y: pos.y, "text-anchor": "middle", "font-size": size,
      class: "plan-wall-label", "data-wall": wall, "data-wall-role": role, "pointer-events": "none",
    });
    if (pos.vertical) {
      const chars = [...text], top = pos.y - ((chars.length - 1) * lineGap) / 2;
      chars.forEach((ch, idx) => {
        const span = svgNode("tspan", {x: pos.x, y: top + idx * lineGap, "dominant-baseline": "central"});
        span.textContent = ch;
        node.append(span);
      });
    } else {
      node.textContent = text;
    }
    svg.append(node);
  }
}
// 畫框撐到容得下家具、箱體，與跑出房間的點（伺服器列在 outside_keys，#1265）；合法方案沒有那一格，畫框跟以前一樣。
function drawingRange(range, plan, vertical, markers, outside) {
  const points = [...(plan.furniture || []), ...(plan.cabinets || [])]
    .flatMap(item => vertical ? item.side_polygon : item.polygon)
    .concat(markers.filter(item => item.drawn && item.keys.some(key => outside.has(key))).map(item => [item.u, item.v]));
  return {u: [Math.min(range.u[0], ...points.map(p => p[0])), Math.max(range.u[1], ...points.map(p => p[0]))],
    v: [Math.min(range.v[0], ...points.map(p => p[1])), Math.max(range.v[1], ...points.map(p => p[1]))]};
}
function draw(svg, range, markers, zoomRange, zoomed, speakers, vertical, detailTarget, scaleRoom, changedKeys, plan) {
  svg.replaceChildren();
  const outside = new Set(plan.outside_keys || []);
  const frame = zoomed ? range : drawingRange(range, plan, vertical, markers, outside);
  const width = frame.u[1] - frame.u[0];
  const height = frame.v[1] - frame.v[0];
  const frameWidth = scaleRoom ? Math.max(scaleRoom.Lx, width) : width;
  const frameHeight = scaleRoom ? Math.max(scaleRoom[vertical ? "Lz" : "Ly"], height) : height;
  const scale = Math.min(520 / frameWidth, 320 / frameHeight);
  // 畫框裁到要畫的那一塊（整間房、或聆聽區）四周各留 40，房間塞滿格子、不在一邊空一大塊；
  // 比較頁兩邊都用同一間比例房，畫框一樣大。畫框寬至少是高的 1.4 倍（範例房平面圖的比例），
  // 窄長的房間或方形的聆聽區置中，不會把格子撐成又高又窄、跟同一排的圖高低不齊。
  const spanU = frameWidth * scale;
  const spanV = frameHeight * scale;
  const boxHeight = spanV + 80;
  const boxWidth = Math.max(spanU + 80, boxHeight * 1.4);
  svg.setAttribute("viewBox", `0 0 ${boxWidth} ${boxHeight}`);
  // 字、點、外框跟著畫框寬度換算（畫框 600 寬時字 16）：格子一樣寬，每張圖的字與點就一樣大。
  // 圖在畫面上畫得比 600 大時（#1342 01 房間圖佔大半頁）字不跟著放大，照樣 16 像素。
  const box = svg.getBoundingClientRect(), shown = Math.min(box.width / boxWidth, box.height / boxHeight);
  const unit = shown > 0 ? Math.min(boxWidth / 600, 1 / shown) : boxWidth / 600;
  const left = (boxWidth - spanU) / 2;
  const x = (u) => left + (u - frame.u[0]) * scale;
  const y = (v) => boxHeight - 40 - (v - frame.v[0]) * scale;
  // 畫面座標換回公尺要用的：u＝(畫面 x − left)／scale＋u0，v＝(base − 畫面 y)／scale＋v0。
  svg.dataset.map = JSON.stringify({left, scale, u0: frame.u[0], v0: frame.v[0], base: boxHeight - 40});
  // 房型（#1403）：外框只淡淡畫成虛線；俯視圖照輪廓畫牆，側視圖畫輪廓在 x 方向的投影（牆一律直立）；放大圖照舊畫外框。
  const shape = zoomed ? null : plan.outline;
  svg.append(svgNode("rect", {x: x(range.u[0]), y: y(range.v[1]),
    width: (range.u[1] - range.u[0]) * scale, height: (range.v[1] - range.v[0]) * scale,
    fill: "none", stroke: "#334b58", "stroke-width": unit,
    ...(shape ? {class: "plan-box", opacity: 0.35, "stroke-dasharray": `${4 * unit} ${4 * unit}`} : {})}));
  if (shape && !vertical) svg.append(svgNode("polygon", {class: "plan-outline",
    points: shape.map(([u, v]) => `${x(u)},${y(v)}`).join(" "),
    fill: "none", stroke: "#334b58", "stroke-width": 1.5 * unit}));
  if (shape && vertical) {
    const low = Math.min(...shape.map(p => p[0])), high = Math.max(...shape.map(p => p[0]));
    svg.append(svgNode("rect", {class: "plan-outline", x: x(low), y: y(range.v[1]),
      width: (high - low) * scale, height: (range.v[1] - range.v[0]) * scale,
      fill: "none", stroke: "#334b58", "stroke-width": 1.5 * unit}));
  }
  if (!vertical && !zoomed) drawWallLabels(svg, range, x, y, unit, plan);
  // 01 只看房間：喇叭與座位淡淡畫、按不到，不畫聆聽區那一框（老闆 12-01：喇叭、座位在 02 設）。
  // 圖上是搜房型搜出來的那一間（room_search.js）點就照常的亮度：那是搜出來的擺位，淡到看不見等於沒標（老闆 12-05）；
  // 按不到、不畫那一框照舊（Fable 審 #1685 第 4 條）。
  const onlyRoom = Boolean(svg.closest("[data-people=faint]"));
  const faint = onlyRoom && !window.searchShownPlan?.();
  if (!zoomed && !onlyRoom) svg.append(svgNode("rect", {x: x(zoomRange.u[0]), y: y(zoomRange.v[1]),
    width: (zoomRange.u[1] - zoomRange.u[0]) * scale,
    height: (zoomRange.v[1] - zoomRange.v[0]) * scale,
    fill: "none", stroke: "#167997", "stroke-width": unit, "stroke-dasharray": `${5 * unit} ${4 * unit}`}));
  if (!zoomed) drawObjects(svg, plan, vertical, x, y, unit, changedKeys, detailTarget);
  if (!zoomed) for (const speaker of speakers) {
    if (speaker.aim) svg.append(svgNode("line", {
      x1: x(speaker.point.x), y1: y(speaker.point[vertical ? "z" : "y"]),
      x2: x(speaker.aim.x), y2: y(speaker.aim[vertical ? "z" : "y"]),
      stroke: "#db6b3a", "stroke-width": unit}));
  }
  if (!zoomed) for (const path of plan.blocked_paths || []) {
    const axis = vertical ? 2 : 1;
    svg.append(svgNode("path", {
      d: `M ${x(path.start_m[0])} ${y(path.start_m[axis])} L ${x(path.end_m[0])} ${y(path.end_m[axis])}`,
      fill: "none", stroke: "#c62828", "stroke-width": 2.5 * unit,
      class: "blocked-direct", "data-speaker": path.speaker_id, "data-receiver": path.receiver_id}));
  }
  const labels = [];
  const captions = [];
  for (const item of markers) {
    if (zoomed && (item.u < range.u[0] || item.u > range.u[1] ||
                   item.v < range.v[0] || item.v > range.v[1])) continue;
    if (!item.drawn && !item.keys.some((key) => changedKeys.has(key))) continue;
    // 跑出房間的點跟擋路的家具同一種紅（#1265），明細多一行講原因。
    const away = item.keys.some(key => outside.has(key));
    const detail = [...item.detail_lines, ...(away ? ["超出房間"] : [])].join("\n");
    const group = svgNode("g", {"data-keys": item.keys.join(" "), ...(onlyRoom ? {"pointer-events": "none"} : {tabindex: 0}),
      ...(faint ? {opacity: 0.4} : {}),
      ...(away ? {class: "outside-room"} : {})});
    const title = svgNode("title", {}); title.textContent = detail; group.append(title);
    const circle = svgNode("circle", {cx: x(item.u), cy: y(item.v), r: 5 * unit,
      fill: away ? "#c62828" : item.kind === "receiver" ? "#167997" : "#db6b3a"});
    const changed = item.keys.filter((key) => changedKeys.has(key));
    if (changed.length) group.append(svgNode("circle", {cx: x(item.u), cy: y(item.v),
      r: 9 * unit, fill: "none", stroke: "#b01b6a", "stroke-width": 2 * unit,
      class: "changed-ring", "data-keys": changed.join(" ")}));
    group.append(circle);
    if (item.caption) {
      const caption = svgNode("text", {x: x(item.u) + 8 * unit, y: y(item.v) - 8 * unit,
        "font-size": 16 * unit, ...(away ? {fill: "#c62828"} : {})});
      caption.textContent = item.caption;
      group.append(caption);
      captions.push([caption, circle]);
    }
    svg.append(group);
    group.addEventListener("click", () => { detailTarget.textContent = detail; });
    group.addEventListener("keydown", (event) => {
      if (event.key === "Enter") detailTarget.textContent = detail;
    });
  }
  // 躲字只躲實心點；改動外框不算障礙，不然改過的點字會被推到下方，同一張圖標法不一致。
  const circles = [...svg.querySelectorAll("circle:not(.changed-ring)")];
  for (const [caption, circle] of captions) separateLabels(labels, caption, circles, circle, 16 * unit);
  // 畫好了：圖上直接擺家具（furniture_edit.js）補上選取框，3D（room3d.js）跟著換家具。
  svg.dispatchEvent(new CustomEvent("plan-drawn", {bubbles: true, detail: {plan, vertical, zoomed, unit}}));
}
function drawPlan(plan, targets, scaleRoom = plan.room, changedKeys = []) {
  targets.detail.textContent = "";
  const changed = new Set(changedKeys);
  const limits = {plan: {u: [0, plan.room.Lx], v: [0, plan.room.Ly]},
    side: {u: [0, plan.room.Lx], v: [0, plan.room.Lz]}};
  draw(document.getElementById(targets.planXY), limits.plan, plan.views.plan,
    plan.listening_zoom.plan, false, plan.speakers, false, targets.detail, scaleRoom, changed, plan);
  draw(document.getElementById(targets.planXZ), limits.side, plan.views.side,
    plan.listening_zoom.side, false, plan.speakers, true, targets.detail, scaleRoom, changed, plan);
  if (targets.zoomXY) draw(document.getElementById(targets.zoomXY), plan.listening_zoom.plan,
    plan.views.zoom_plan, plan.listening_zoom.plan, true, plan.speakers, false,
    targets.detail, null, changed, plan);
  if (targets.zoomXZ) draw(document.getElementById(targets.zoomXZ), plan.listening_zoom.side,
    plan.views.zoom_side, plan.listening_zoom.side, true, plan.speakers, true,
    targets.detail, null, changed, plan);
  targets.legend.replaceChildren();
  for (const item of [...plan.speakers, ...plan.receivers]) {
    const line = document.createElement("li");
    line.dataset.id = item.key;
    line.textContent = `${item.marker}－${item.detail_text}`;
    targets.legend.append(line);
  }
  for (const item of [...(plan.furniture || []), ...(plan.cabinets || [])]) {
    const line = document.createElement("li");
    line.dataset.id = item.key;
    line.textContent = item.detail_text;
    line.tabIndex = 0;
    line.addEventListener("click", () => { targets.detail.textContent = item.detail_text; });
    line.addEventListener("keydown", (event) => {
      if (event.key === "Enter") targets.detail.textContent = item.detail_text;
    });
    targets.legend.append(line);
  }
  for (const text of plan.drawing_notes || []) {
    const line = document.createElement("li"); line.textContent = text; targets.legend.append(line);
  }
}
window.drawPlan = drawPlan;
})();
