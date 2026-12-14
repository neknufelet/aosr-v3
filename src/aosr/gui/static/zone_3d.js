// 03 貼什麼的主畫面（#1342 定稿）：可以轉的 3D 房間，每一面照切好的區畫成一塊塊，點一塊＝選它（跟攤平的那張圖同一套選法）。
// 靠近看的人的兩面牆與天花預設不畫（擋住裡面、也點不到）；上面兩顆鈕打開。最佳化材料白、指定材料灰、沒圈的只有框。
// 只畫、不改值：選區、面板、套用都在 zone_overview.js；這裡拿它給的面與區（faces）、選了哪些（selected）、點了怎麼辦（toggle）。
// 座標同方案：x、y 在地上，z 往上；牆面上的區用方案的 u、v（x 牆：u＝y；y 牆：u＝x；地板天花：u＝x、v＝y）。
(() => {
const NS = "http://www.w3.org/2000/svg";
const WIDTH = 898, HEIGHT = 560;
const state = {yaw: -2.35, pitch: 0.55, ceiling: false, near: false, plan: false};
let drag = null, moved = false, lastShown = null;
function roomOutline(room, plan) {
  const shown = typeof shownPlan !== "undefined" ? shownPlan : null;
  if (!plan || !shown?.outline?.length || shown.room?.Lx !== room.Lx || shown.room?.Ly !== room.Ly) return null;
  return shown.outline;
}
function clipAxis(points, axis, bound, keepAbove) {
  const inside = (pt) => keepAbove ? pt[axis] >= bound : pt[axis] <= bound;
  const out = [];
  for (let i = 0; i < points.length; i++) {
    const here = points[i], before = points[(i + points.length - 1) % points.length];
    if (inside(here) !== inside(before)) {
      const t = (bound - before[axis]) / (here[axis] - before[axis]);
      out.push(axis === 0 ? [bound, before[1] + t * (here[1] - before[1])] : [before[0] + t * (here[0] - before[0]), bound]);
    }
    if (inside(here)) out.push(here);
  }
  return out;
}
function dedupe2d(points) {
  const out = [];
  for (const pt of points) {
    const prev = out[out.length - 1];
    if (!prev || pt[0] !== prev[0] || pt[1] !== prev[1]) out.push(pt);
  }
  if (out.length > 1 && out[0][0] === out[out.length - 1][0] && out[0][1] === out[out.length - 1][1]) out.pop();
  return out;
}
function area2d(points) {
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    const [x0, y0] = points[i], [x1, y1] = points[(i + 1) % points.length];
    sum += x0 * y1 - x1 * y0;
  }
  return Math.abs(sum) / 2;
}
// 依 plan 推算各直立牆所在的支撐線（與 geometry/plan_walls.py 同一套座標與 CCW 方向），在 outline 裡找真正對應的那一條邊。
function wallEdge(wall, room, outline, plan) {
  if (!plan?.front_wall || !outline?.length) return null;
  const fw = plan.front_wall, xAxis = fw[0] === "x";
  const d = xAxis ? room.Lx : room.Ly, w = xAxis ? room.Ly : room.Lx;
  const toRoom = ([x, y]) => ({
    x0: [x, y], xL: [room.Lx - x, room.Ly - y], y0: [room.Lx - y, x], yL: [y, room.Ly - x],
  }[fw]);
  const role = {
    [fw]: "front",
    [{x0: "xL", xL: "x0", y0: "yL", yL: "y0"}[fw]]: "back",
    [{x0: "y0", xL: "yL", y0: "xL", yL: "x0"}[fw]]: "left",
    [{x0: "yL", xL: "y0", y0: "x0", yL: "xL"}[fw]]: "right",
  }[wall];
  if (!role) return null;
  const fl = [0, plan.left.front_inset_m], bl = [d, plan.left.back_inset_m];
  const br = [d, w - plan.right.back_inset_m], fr = [0, w - plan.right.front_inset_m];
  const [a, b] = ({left: [fl, bl], back: [bl, br], right: [br, fr], front: [fr, fl]}[role]).map(toRoom);
  const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
  if (len === 0) return null;
  let best = null, bestErr = Infinity;
  for (let i = 0; i < outline.length; i++) {
    const s = outline[i], e = outline[(i + 1) % outline.length];
    if ((e[0] - s[0]) * dx + (e[1] - s[1]) * dy <= 0) continue;
    const err = Math.max(
      Math.abs((s[0] - a[0]) * dy - (s[1] - a[1]) * dx),
      Math.abs((e[0] - a[0]) * dy - (e[1] - a[1]) * dx),
    ) / len;
    if (err < bestErr) { bestErr = err; best = [s, e]; }
  }
  return best;
}
function zonePolygon(wall, room, [u0, u1, v0, v1], outline, plan) {
  const namedEdge = zoneFaces()[wall]?.edge;
  if (zoneCorner(wall)) {
    const [a, b] = namedEdge;
    return [[...a, 0], [...b, 0], [...b, room.Lz], [...a, room.Lz]];
  }
  if (u1 <= u0 || v1 <= v0) return [];
  if (!outline) return [[u0, v0], [u1, v0], [u1, v1], [u0, v1]].map(([u, v]) => onFace(wall, room, u, v));
  if (wall === "floor" || wall === "ceiling") {
    let ring = outline;
    for (const [axis, bound, keep] of [[0, u0, true], [0, u1, false], [1, v0, true], [1, v1, false]]) {
      ring = dedupe2d(clipAxis(ring, axis, bound, keep));
      if (ring.length < 3) return [];
    }
    if (area2d(ring) <= 0) return [];
    const z = wall === "floor" ? 0 : room.Lz;
    return ring.map(([x, y]) => [x, y, z]);
  }
  const edge = namedEdge ?? wallEdge(wall, room, outline, plan);
  if (!edge) return [];
  const [start, end] = edge;
  const axis = wall === "x0" || wall === "xL" ? 1 : 0;
  const span = end[axis] - start[axis];
  if (span === 0) return [];
  const lo = Math.min(start[axis], end[axis]), hi = Math.max(start[axis], end[axis]);
  const a = Math.max(u0, lo), b = Math.min(u1, hi);
  if (b <= a) return [];
  const t0 = (a - start[axis]) / span, t1 = (b - start[axis]) / span;
  const p = [start[0] + t0 * (end[0] - start[0]), start[1] + t0 * (end[1] - start[1])];
  const q = [start[0] + t1 * (end[0] - start[0]), start[1] + t1 * (end[1] - start[1])];
  return [[p[0], p[1], v0], [q[0], q[1], v0], [q[0], q[1], v1], [p[0], p[1], v1]];
}
function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}
function onFace(wall, room, u, v) {
  return {x0: [0, u, v], xL: [room.Lx, u, v], y0: [u, 0, v], yL: [u, room.Ly, v], floor: [u, v, 0], ceiling: [u, v, room.Lz]}[wall];
}
function faceSize(wall, room) {
  return wall[0] === "x" ? [room.Ly, room.Lz] : wall[0] === "y" ? [room.Lx, room.Lz] : [room.Lx, room.Ly];
}
// 轉過之後的畫面座標與遠近（depth 越小越靠近看的人）。
function camera(room, yaw = state.yaw, pitch = state.pitch) {
  const c = [room.Lx / 2, room.Ly / 2, room.Lz / 2];
  const turn = ([x, y, z]) => {
    const dx = x - c[0], dy = y - c[1], dz = z - c[2];
    const u = dx * Math.cos(yaw) - dy * Math.sin(yaw), w = dx * Math.sin(yaw) + dy * Math.cos(yaw);
    return {u, v: w * Math.sin(pitch) + dz * Math.cos(pitch), depth: w * Math.cos(pitch) - dz * Math.sin(pitch)};
  };
  const corners = [];
  for (const x of [0, room.Lx]) for (const y of [0, room.Ly]) for (const z of [0, room.Lz]) corners.push(turn([x, y, z]));
  const us = corners.map(p => p.u), vs = corners.map(p => p.v);
  const scale = 0.9 * Math.min(WIDTH / (Math.max(...us) - Math.min(...us)), HEIGHT / (Math.max(...vs) - Math.min(...vs)));
  const mu = (Math.max(...us) + Math.min(...us)) / 2, mv = (Math.max(...vs) + Math.min(...vs)) / 2;
  const at = point => { const p = turn(point); return [WIDTH / 2 + (p.u - mu) * scale, HEIGHT / 2 - (p.v - mv) * scale]; };
  return {at, depth: point => turn(point).depth};
}
// 靠近看的人的那兩面牆：離視線最近的那個角上的 x 牆與 y 牆。
function nearWalls(room, depth) {
  let best = null;
  for (const x of [0, room.Lx]) for (const y of [0, room.Ly]) {
    const d = depth([x, y, room.Lz / 2]);
    if (!best || d < best.d) best = {d, walls: [x ? "xL" : "x0", y ? "yL" : "y0"]};
  }
  return best.walls;
}
// 一區在那一面上的長方形（u0、u1、v0、v1）；整面一區就是整面。
function zoneBox(item, wall, room) {
  const [w, h] = faceSize(wall, room), zone = item.zone ?? {};
  const u = Array.isArray(zone.u_m) ? zone.u_m : [0, w], v = Array.isArray(zone.v_m) ? zone.v_m : [0, h];
  return [u[0], u[1], v[0], v[1]];
}
function facePoint(wall, room, atHeight = 0.5) {
  const edge = zoneFaces()[wall]?.edge;
  if (edge) return [(edge[0][0] + edge[1][0]) / 2, (edge[0][1] + edge[1][1]) / 2, room.Lz * atHeight];
  const [width, height] = faceSize(wall, room);
  return onFace(wall, room, width / 2, height * atHeight);
}
function button(text, pressed, onclick, id) {
  const item = document.createElement("button");
  item.type = "button"; item.id = id; item.className = "zv-3d-toggle"; item.textContent = text;
  if (pressed !== null) item.setAttribute("aria-pressed", String(pressed));
  item.onclick = onclick;
  return item;
}
function planHeadings(target, at, room) {
  const [cx, cy] = at([room.Lx / 2, room.Ly / 2, 0]);
  for (const [wall, {edge, letter, name}] of Object.entries(zoneFaces())) {
    if (!edge) continue;
    const [[ax, ay], [bx, by]] = edge.map(point => at([...point, 0]));
    const mx = (ax + bx) / 2, my = (ay + by) / 2;
    const length = Math.hypot(mx - cx, my - cy) || 1;
    target.append(svg("line", {x1: ax, y1: ay, x2: bx, y2: by, class: "zv-outline"}));
    const heading = svg("text", {x: mx + 19 * (mx - cx) / length, y: my + 19 * (my - cy) / length,
      class: "zv3-block", "data-face": wall, "text-anchor": "middle", "dominant-baseline": "central"}, letter);
    heading.append(svg("tspan", {dx: 4, "font-size": 10}, name));
    target.append(heading);
  }
}
function draw(target, data) {
  const {faces, room, names, selected, toggle, words, markers} = data;
  const front = zoneFaceKeys()[0];
  const angle = {x0: -Math.PI / 2, xL: Math.PI / 2, y0: Math.PI, yL: 0}[front] ?? 0;
  const {at, depth} = state.plan ? camera(room, angle, Math.PI / 2) : camera(room);
  const hidden = new Set([...(state.ceiling ? [] : ["ceiling"]), ...(state.near ? [] : nearWalls(room, depth))]);
  const defs = svg("defs"), hatch = svg("pattern", {id: "zv3-hatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
  hatch.append(svg("line", {x1: 0, y1: 0, x2: 0, y2: 7, class: "zv3-hatch-line"}));
  defs.append(hatch);
  target.replaceChildren(defs);
  const plan = data.scene?.scene?.plan ?? null;
  const edgeRing = Object.values(zoneFaces()).flatMap(({edge}) => edge ? [edge[1]] : []);
  const outline = plan && edgeRing.length ? edgeRing : roomOutline(room, plan);
  // 房間邊線（淡線）：帶平面輪廓照真的地板與天花輪廓畫，長方形照外框 12 條邊。
  const edges = svg("g", {class: "zv3-edges"});
  if (outline) {
    outline.forEach(([x, y], i) => {
      const [nx, ny] = outline[(i + 1) % outline.length];
      for (const [from, to] of [[[x, y, 0], [nx, ny, 0]], [[x, y, room.Lz], [nx, ny, room.Lz]], [[x, y, 0], [x, y, room.Lz]]]) {
        const [a, b] = [at(from), at(to)];
        edges.append(svg("line", {x1: a[0], y1: a[1], x2: b[0], y2: b[1]}));
      }
    });
  } else {
    const corner = i => [i & 4 ? room.Lx : 0, i & 2 ? room.Ly : 0, i & 1 ? room.Lz : 0];
    for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) {
      const [a, b] = [at(corner(i)), at(corner(i | bit))];
      edges.append(svg("line", {x1: a[0], y1: a[1], x2: b[0], y2: b[1]}));
    }
  }
  if (!state.plan) target.append(edges);
  // 遠的面先畫、近的後畫；地板一定先畫（看的人在上面）。
  const walls = state.plan ? ["floor"] : Object.keys(faces).filter(wall => !hidden.has(wall));
  const centre = wall => depth(facePoint(wall, room));
  walls.sort((a, b) => (a === "floor" ? -1 : b === "floor" ? 1 : centre(b) - centre(a)));
  for (const wall of walls) {
    const face = svg("g", {class: "zv3-face", "data-wall": wall});
    for (const item of faces[wall]) {
      const poly = zonePolygon(wall, room, zoneBox(item, wall, room), outline, plan);
      if (poly.length < 3) continue;
      const projected = poly.map(at), points = projected.map(pt => pt.map(n => n.toFixed(1)).join(","));
      const chosen = selected.includes(item.id);
      const zone = svg("polygon", {points: points.join(" "), class: `zv3-zone ${item.shown}${chosen ? " selected" : ""}`,
        "data-wall": wall, "data-zone": item.key, "data-selected": String(chosen), tabindex: 0, role: "button",
        "aria-label": words(item)});
      zone.append(svg("title", {}, words(item)));
      const pick = () => toggle(item.id, wall);
      zone.addEventListener("click", () => { if (!moved) pick(); });
      zone.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); pick(); } });
      face.append(zone);
      if (item.shown === "opening") face.append(svg("polygon", {points: points.join(" "), class: "zv3-open-inner"}));  // 門窗畫雙線框
      const [x, y] = projected.reduce(([sx, sy], [px, py]) => [sx + px / projected.length, sy + py / projected.length], [0, 0]);
      face.append(svg("text", {x, y, class: "zv3-block", "text-anchor": "middle", "dominant-baseline": "central"}, item.label.name));
    }
    const side = Boolean(zoneFaces()[wall]?.edge);
    const labelPoint = facePoint(wall, room, side ? 1 : wall === "floor" ? 0.12 : 0.88);
    const [x, y] = at(labelPoint);
    const heading = svg("text", {x, y: side ? y - 7 : y, class: "zv3-name", "text-anchor": "middle"}, zoneFaceLetter(wall));
    heading.append(svg("tspan", {dx: 4, "font-size": 10}, zoneFaceNaturalName(wall) || names[wall]));
    face.append(heading);
    target.append(face);
  }
  if (state.plan) {
    planHeadings(target, at, room);
    for (const {point, label} of markers) {
      const [x, y] = at(point);
      target.append(svg("circle", {cx: x, cy: y, r: 4, class: "zv3-mark"}), svg("text", {x: x + 7, y: y - 6, class: "zv3-mark-word"}, label));
    }
    return;
  }
  // 喇叭與主位照 01 的 3D 畫成箱子、腳架與椅子（room3d.js 的 room3dParts）；那一支沒載到就退回點。
  const parts = window.room3dParts, scene = data.scene;
  if (parts && scene) {
    const lines = [];
    const seat = scene.receiver_set?.points?.find(point => point.role === "primary")?.position_m;
    const placed = Object.entries(scene.speakers ?? {}).filter(([, item]) => [item?.x, item?.y, item?.z].every(Number.isFinite));
    for (const [id, item] of placed) {
      const where = [item.x, item.y, item.z];
      lines.push(...parts.speakerLines(where, seat ?? [room.Lx / 2, room.Ly / 2, item.z], scene.speaker_setup));
      const role = scene.channel_group?.channels?.find(channel => channel.speaker_id === id)?.role;
      const [x, y] = at([item.x, item.y, parts.cabinetTop(where, scene.speaker_setup) + 0.3]);
      target.append(svg("text", {x, y, class: "zv3-mark-word", "text-anchor": "middle"}, role === "left" ? "左" : role === "right" ? "右" : id));
    }
    if (seat) {
      const from = placed.length ? [placed.reduce((sum, [, item]) => sum + item.x, 0) / placed.length, placed.reduce((sum, [, item]) => sum + item.y, 0) / placed.length] : [0, room.Ly / 2];
      lines.push(...parts.chairLines(seat, from));
      const head = parts.headParts(seat, from);
      lines.push(...head.shoulders);
      const [x, y] = at(seat), [rx, ry] = at(head.rim), radius = Math.max(4, Math.hypot(rx - x, ry - y));
      target.append(svg("circle", {cx: x, cy: y, r: radius.toFixed(1), class: "zv3-figure-head"}),
        ...head.ears.map(ear => { const [ux, uy] = at(ear); return svg("circle", {cx: ux, cy: uy, r: 2, class: "zv3-figure-ear"}); }),
        svg("text", {x: x + radius + 6, y: y - radius, class: "zv3-mark-word"}, "主位"));
    }
    const figure = svg("path", {class: "zv3-figure", d: lines.map(([a, b]) => { const [x1, y1] = at(a), [x2, y2] = at(b); return `M${x1.toFixed(1)},${y1.toFixed(1)}L${x2.toFixed(1)},${y2.toFixed(1)}`; }).join("")});
    target.insertBefore(figure, target.querySelector(".zv3-mark-word") ?? null);
    return;
  }
  for (const {point, label} of markers) {
    const [x, y] = at(point);
    target.append(svg("circle", {cx: x, cy: y, r: 4, class: "zv3-mark"}), svg("text", {x: x + 7, y: y - 6, class: "zv3-mark-word"}, label));
  }
}
// 整塊（工具列＋圖）：zone_overview.js 每次重畫整頁都叫一次；轉的角度、兩顆鈕的狀態留在這裡，重畫照舊。
function view(data) {
  const box = document.createElement("div");
  box.className = "zv-3d"; box.id = "zone-3d-view";
  const bar = document.createElement("div");
  bar.className = "zv-3d-bar";
  const picture = svg("svg", {id: "zone-3d", class: "zv3", viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: "group",
    "aria-label": state.plan ? "房間平面圖" : "3D 房間：點一塊選它"});
  const redraw = () => draw(picture, data);
  lastShown = {picture, redraw};
  // 兩顆像勾選框（設計稿 IA03）；沒顯示的面點不到、拖曳可以轉，收在滑過去的小字。展開圖在右欄頂上那一排方格。
  bar.append(
    button("3D", !state.plan, () => { state.plan = false; data.rerender(); }, "zone-3d-perspective"),
    button("平面", state.plan, () => { state.plan = true; data.rerender(); }, "zone-3d-plan"),
    button("側面", null, data.side, "zone-3d-side"));
  if (!state.plan) bar.append(button("顯示天花", state.ceiling, () => { state.ceiling = !state.ceiling; data.rerender(); }, "zone-3d-ceiling"),
    button("顯示靠近的兩面牆", state.near, () => { state.near = !state.near; data.rerender(); }, "zone-3d-near"));
  picture.append(svg("title", {}, "拖曳可以轉；沒顯示的面點不到"));
  picture.addEventListener("pointerdown", event => {
    if (event.button !== 0 || state.plan) return;
    drag = {x: event.clientX, y: event.clientY, yaw: state.yaw, pitch: state.pitch, id: event.pointerId}; moved = false;
  });
  picture.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.id) return;
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    if (!moved && Math.hypot(dx, dy) < 4) return;
    if (!moved) { moved = true; picture.setPointerCapture(event.pointerId); }
    state.yaw = drag.yaw + dx * 0.01;
    state.pitch = Math.max(0.08, Math.min(1.45, drag.pitch + dy * 0.01));
    redraw();
  });
  const stop = event => {
    if (!drag || event.pointerId !== drag.id) return;
    drag = null;
    // 拖完放開的那一下不算點：click 在 pointerup 之後才到，等它過去再清掉記號。
    setTimeout(() => { moved = false; });
  };
  picture.addEventListener("pointerup", stop);
  picture.addEventListener("pointercancel", stop);
  redraw();
  box.append(bar, picture);
  return box;
}
// 攤平看或 3D：記在這一台瀏覽器（只是看法的偏好，存不了就每次都是 3D）。
function flatChosen() {
  try { return localStorage.getItem("aosr-zone-view") === "flat"; } catch { return false; }
}
function chooseFlat(flat) {
  try { localStorage.setItem("aosr-zone-view", flat ? "flat" : "3d"); } catch { /* 只是偏好 */ }
}
document.addEventListener("plan-drawn", event => {
  if (event.target?.id === "plan-xy" && lastShown?.picture?.isConnected) lastShown.redraw();
});
window.zone3d = {view, flatChosen, chooseFlat};
})();
