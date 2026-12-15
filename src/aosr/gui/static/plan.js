/* 共用方案圖面：文字與點資料都由伺服器提供。 */
(() => {
function svgNode(name, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
// 同首頁：向右是朝左牆的反向，向下是朝前牆的反向。
const FACING = {x0: [-1, 0], xL: [1, 0], y0: [0, -1], yL: [0, 1]};
const LEFT_OF = {x0: "y0", xL: "yL", y0: "xL", yL: "x0"};
const OPPOSITE = {x0: "xL", xL: "x0", y0: "yL", yL: "y0"};
const dot = ([u, v], [a, b]) => u * a + v * b;
const labelsPad = 64;

// 從房間範圍取出畫面左上角的房間座標，以及畫面兩軸的公尺數。側面沿用橫軸向右、高度向上。
function screenFrame(front, {u, v}) {
  const right = FACING[LEFT_OF[front]].map(value => -value);
  const down = FACING[front].map(value => -value);
  const span = [u[1] - u[0], v[1] - v[0]];
  return {origin: [u[right[0] + down[0] < 0 ? 1 : 0], v[right[1] + down[1] < 0 ? 1 : 0]],
    right, down, width: Math.abs(dot(span, right)), height: Math.abs(dot(span, down))};
}
const readMap = svg => JSON.parse(svg.dataset.map);
function project(map, [u, v]) {
  const delta = [u - map.origin[0], v - map.origin[1]];
  return [map.left + dot(delta, map.right) * map.scale, map.top + dot(delta, map.down) * map.scale];
}
function roomDelta(map, [dx, dy]) {
  return map.right.map((r, axis) => (dx * r + dy * map.down[axis]) / map.scale);
}
function unproject(map, [x, y]) {
  return roomDelta(map, [x - map.left, y - map.top]).map((value, axis) => value + map.origin[axis]);
}
function boxOf(points) {
  const xs = points.map(point => point[0]), ys = points.map(point => point[1]);
  const x = Math.min(...xs), y = Math.min(...ys);
  return {x, y, width: Math.max(...xs) - x, height: Math.max(...ys) - y};
}
// 牆名跟圖上其他字同一個大小（01 俯視圖的字一律等大，#1701 定、home_page_visual 與房型焦點考卷守）。
function wallLabels(svg, front, {x, y, width, height}, unit, names = null, sides = true) {
  const left = LEFT_OF[front], pad = 6 * unit, fill = "#9a9ea6";
  const labels = [
    [front, "前牆", x + width / 2, y - 12 * unit, "middle", "auto"],
    [OPPOSITE[front], "後牆", x + width / 2, y + height + 18 * unit, "middle", "auto"],
    // 窄欄放不下左右兩個橫排牆名（sides = false）時只畫上下兩個。
    ...(sides ? [[left, "左牆", x - pad, y + height / 2, "end", "central"],
      [OPPOSITE[left], "右牆", x + width + pad, y + height / 2, "start", "central"]] : []),
  ];
  for (const [wall, name, labelX, labelY, anchor, baseline] of labels) {
    const label = svgNode("text", {x: labelX, y: labelY, "text-anchor": anchor, "dominant-baseline": baseline, class: "plan-wall-name",
      "data-wall": wall, "pointer-events": "none", fill, style: `fill:${fill}`, "font-size": 16 * unit});
    label.textContent = names?.[wall] ?? name;
    svg.append(label);
  }
}
// 量 SVG 字框：隱藏中的 SVG 在 Chromium 回 0×0、在 Firefox 直接丟錯；量不到時回 null，跳過避讓（4a agy 新-01）。
function textBox(node) {
  try {
    const box = node.getBBox();
    return box.width > 0 || box.height > 0 ? box : null;
  } catch {
    return null;
  }
}
// 字壓到別的字或別的點就往下挪一格（step，由呼叫端依畫框換算），最多試 24 次。
function separateLabels(labels, text, circles, ownCircle, step, walls = []) {
  for (let tries = 0; tries < 24; tries++) {
    const box = textBox(text);
    if (!box) break;
    const crossesLabel = labels.some((other) => {
      const old = textBox(other);
      return old && box.x < old.x + old.width && old.x < box.x + box.width &&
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
    const crossesWall = walls.some((wall) => {
      const old = textBox(wall);
      return old && box.x < old.x + old.width && old.x < box.x + box.width &&
        box.y < old.y + old.height && old.y < box.y + box.height;
    });
    if (!crossesLabel && !crossesCircle && !crossesWall) break;
    text.setAttribute("y", Number(text.getAttribute("y")) + step);
  }
  labels.push(text);
}
function drawObjects(svg, plan, vertical, px, unit, changedKeys, detailTarget) {
  for (const item of [...(plan.furniture || []), ...(plan.cabinets || [])]) {
    const cabinet = item.kind === "cabinet";
    const cloud = item.kind === "ceiling_cloud";
    const table = ["desk", "coffee_table"].includes(item.kind);
    const changed = !cabinet && changedKeys.has(item.key);
    const group = svgNode("g", {[cabinet ? "data-cabinet" : "data-furniture"]: item.id, tabindex: 0});
    const title = svgNode("title", {}); title.textContent = item.detail_text; group.append(title);
    group.append(svgNode("polygon", {
      points: (vertical ? item.side_polygon : item.polygon).map(px).join(" "),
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
// 畫框撐到容得下家具、箱體，與跑出房間的點（伺服器列在 outside_keys，#1265）；合法方案沒有那一格，畫框跟以前一樣。
// reach：01 開了長度範圍時最長那一間的後牆（seat_rear.js），也要畫得下。
function drawingRange(range, plan, vertical, markers, outside, reach) {
  const points = [...(plan.furniture || []), ...(plan.cabinets || [])]
    .flatMap(item => vertical ? item.side_polygon : item.polygon)
    .concat(markers.filter(item => item.drawn && item.keys.some(key => outside.has(key))).map(item => [item.u, item.v]), reach);
  return {u: [Math.min(range.u[0], ...points.map(p => p[0])), Math.max(range.u[1], ...points.map(p => p[0]))],
    v: [Math.min(range.v[0], ...points.map(p => p[1])), Math.max(range.v[1], ...points.map(p => p[1]))]};
}
function draw(svg, range, markers, zoomRange, zoomed, speakers, vertical, detailTarget, scaleRoom, changedKeys, plan) {
  svg.replaceChildren();
  const outside = new Set(plan.outside_keys || []);
  const reach = svg.id === "plan-xy" ? window.planReach?.() ?? [] : [];
  const rangeToFit = zoomed ? range : drawingRange(range, plan, vertical, markers, outside, reach);
  const front = vertical ? "yL" : plan.front_wall ?? "yL";
  const basis = screenFrame(front, rangeToFit);
  const shared = scaleRoom && screenFrame(front, {u: [0, scaleRoom.Lx], v: [0, scaleRoom[vertical ? "Lz" : "Ly"]]});
  const frameWidth = Math.max(basis.width, shared?.width ?? 0);
  const frameHeight = Math.max(basis.height, shared?.height ?? 0);
  const scale = Math.min(520 / frameWidth, 320 / frameHeight);
  // 畫框依畫面兩軸的長度取比例，寬至少是高的 1.4 倍。整間房的俯視圖兩側多留空間放橫排牆名。
  const named = !vertical && !zoomed && plan.wall_names;
  const padX = named ? labelsPad : 40;
  const spanU = frameWidth * scale;
  const spanV = frameHeight * scale;
  const boxHeight = spanV + 80;
  const boxWidth = Math.max(spanU + 2 * padX, boxHeight * 1.4);
  svg.setAttribute("viewBox", `0 0 ${boxWidth} ${boxHeight}`);
  // 字、點、外框跟著畫框寬度換算（畫框 600 寬時字 16）：格子一樣寬，每張圖的字與點就一樣大。
  // 圖在畫面上畫得比 600 大時（#1342 01 房間圖佔大半頁）字不跟著放大，照樣 16 像素。
  const box = svg.getBoundingClientRect(), shown = Math.min(box.width / boxWidth, box.height / boxHeight);
  const unit = shown > 0 ? Math.min(boxWidth / 600, 1 / shown) : boxWidth / 600;
  const map = {...basis, scale, left: (boxWidth - spanU) / 2, top: 40 + (frameHeight - basis.height) * scale};
  svg.dataset.map = JSON.stringify(map);
  const px = point => project(map, point);
  const rect = ({u, v}) => boxOf([px([u[0], v[0]]), px([u[1], v[1]])]);
  // 房型（#1403）：外框只淡淡畫成虛線；俯視圖照輪廓畫牆，側視圖畫輪廓在 x 方向的投影（牆一律直立）；放大圖照舊畫外框。
  const shape = zoomed ? null : plan.outline;
  const roomBox = rect(range);
  svg.append(svgNode("rect", {...roomBox,
    fill: "none", stroke: "#334b58", "stroke-width": unit,
    ...(shape ? {class: "plan-box", opacity: 0.35, "stroke-dasharray": `${4 * unit} ${4 * unit}`} : {})}));
  if (shape && !vertical) svg.append(svgNode("polygon", {class: "plan-outline",
    points: shape.map(px).join(" "),
    fill: "none", stroke: "#334b58", "stroke-width": 1.5 * unit}));
  if (shape && vertical) {
    const low = Math.min(...shape.map(p => p[0])), high = Math.max(...shape.map(p => p[0]));
    svg.append(svgNode("rect", {class: "plan-outline", ...rect({u: [low, high], v: range.v}),
      fill: "none", stroke: "#334b58", "stroke-width": 1.5 * unit}));
  }
  if (named) {
    const bounds = shape ? boxOf(shape.map(px)) : roomBox;
    // 自訂房長超過方案本身時，把後牆名稱留在圖框外。
    if (reach.length) bounds.height = Math.max(bounds.height, px(reach[0])[1] - bounds.y);
    wallLabels(svg, front, bounds, unit, plan.wall_names);
  }
  // 01 只看房間：喇叭與座位淡淡畫、按不到，不畫聆聽區那一框（老闆 12-01：喇叭、座位在 02 設）。
  // 圖上是搜房型搜出來的那一間（room_search.js）點就照常的亮度：那是搜出來的擺位，淡到看不見等於沒標（老闆 12-05）；
  // 按不到、不畫那一框照舊（Fable 審 #1685 第 4 條）。
  const onlyRoom = Boolean(svg.closest("[data-people=faint]"));
  const faint = onlyRoom && !window.searchShownPlan?.();
  if (!zoomed && !onlyRoom) svg.append(svgNode("rect", {...rect(zoomRange),
    fill: "none", stroke: "#167997", "stroke-width": unit, "stroke-dasharray": `${5 * unit} ${4 * unit}`}));
  if (!zoomed) drawObjects(svg, plan, vertical, px, unit, changedKeys, detailTarget);
  const axis = vertical ? "z" : "y";
  if (!zoomed) for (const speaker of speakers) {
    if (!speaker.aim) continue;
    const [x1, y1] = px([speaker.point.x, speaker.point[axis]]);
    const [x2, y2] = px([speaker.aim.x, speaker.aim[axis]]);
    svg.append(svgNode("line", {x1, y1, x2, y2, stroke: "#db6b3a", "stroke-width": unit}));
  }
  if (!zoomed) for (const path of plan.blocked_paths || []) {
    const axis = vertical ? 2 : 1;
    const [start, end] = [path.start_m, path.end_m].map(point => px([point[0], point[axis]]).join(" "));
    svg.append(svgNode("path", {
      d: `M ${start} L ${end}`,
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
    const [cx, cy] = px([item.u, item.v]);
    const circle = svgNode("circle", {cx, cy, r: 5 * unit,
      fill: away ? "#c62828" : item.kind === "receiver" ? "#167997" : "#db6b3a"});
    const changed = item.keys.filter((key) => changedKeys.has(key));
    if (changed.length) group.append(svgNode("circle", {cx, cy,
      r: 9 * unit, fill: "none", stroke: "#b01b6a", "stroke-width": 2 * unit,
      class: "changed-ring", "data-keys": changed.join(" ")}));
    group.append(circle);
    if (item.caption) {
      const caption = svgNode("text", {x: cx + 8 * unit, y: cy - 8 * unit,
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
  // 已經畫上去的牆名也算障礙：點位的字不准蓋到牆名。
  const walls = [...svg.querySelectorAll(".plan-wall-name")];
  for (const [caption, circle] of captions) separateLabels(labels, caption, circles, circle, 16 * unit, walls);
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
window.planMap = {
  frame: screenFrame, wallLabels, labelsPad,
  toScreen: (svg, point) => project(readMap(svg), point),
  toRoom: (svg, point) => unproject(readMap(svg), point),
  screenToRoomDelta: (svg, delta) => roomDelta(readMap(svg), delta),
};
})();
