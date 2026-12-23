// 03 貼什麼的主畫面（#1342 定稿）：可以轉的 3D 房間，每一面照切好的區畫成一塊塊，點一塊＝選它（跟攤平的那張圖同一套選法）。
// 靠近看的人的兩面牆與天花預設不畫（擋住裡面、也點不到）；圖例列右邊兩顆鈕打開。每一面一樣亮（#2099 拿掉遠牆調暗），
// 最佳化材料淺灰實心、指定斜線、初始材質細虛線、門窗雙框，跟展開圖同一套。
// 只畫、不改值：選區、面板、套用都在 zone_overview.js；這裡拿它給的面與區（faces）、選了哪些（selected）、點了怎麼辦（toggle）。
// 座標同方案：x、y 在地上，z 往上；牆面上的區用方案的 u、v（x 牆：u＝y；y 牆：u＝x；地板天花：u＝x、v＝y）。
(() => {
const NS = "http://www.w3.org/2000/svg";
let WIDTH = 898, HEIGHT = 560;  // 畫布大小：每次重畫照 zone_overview.js 給的畫布（data.size），這裡是沒給時的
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
    // 斜牆分區（#2026 第三棒）：u 從前後牆那一端（u_ends 第一點）量起，沿斜牆走到側牆那一端。
    const [a, b] = zoneFaces()[wall]?.u_ends ?? namedEdge, length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (!length || u1 <= u0 || v1 <= v0) return [];
    const at = u => [a[0] + (b[0] - a[0]) * u / length, a[1] + (b[1] - a[1]) * u / length];
    const [p, q] = [at(u0), at(u1)];
    return [[...p, v0], [...q, v0], [...q, v1], [...p, v1]];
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
  if (isCornerFace(wall)) return [cornerWidth(wall) ?? 0, room.Lz];  // 斜牆：寬是那一段斜牆的長（#2026 第三棒）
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
// 現在這個角度沒畫出來的面。peek：右欄清單滑過天花時暫時露出來，離開就收（那顆「顯示天花」不跟著動）。
let peek = false;
function hiddenWalls(room, depth) { return new Set([...(state.ceiling || peek ? [] : ["ceiling"]), ...(state.near ? [] : nearWalls(room, depth))]); }
// 右欄清單滑過一列（#2103）：那幾區的面一面都沒畫出來時，轉到看得到最多面的那個角度（四個方向裡轉最少的），離開不轉回去；
// 已經看得到就不動。平面看法、正在拖的時候不轉。walls 是空的＝離開。
function reveal(walls) {
  if (!lastShown?.picture?.isConnected || state.plan || drag) return;
  const {room} = lastShown, {depth} = camera(room), above = walls.length > 0 && walls.every(wall => wall === "ceiling");
  const hidden = hiddenWalls(room, depth), upright = walls.filter(wall => wall !== "ceiling");
  if (upright.length && upright.every(wall => hidden.has(wall))) {
    const turns = [0, 1, 3, 2].map(step => { const yaw = state.yaw + step * Math.PI / 2, near = nearWalls(room, camera(room, yaw).depth);
      return {yaw, seen: upright.filter(wall => !near.includes(wall)).length}; });
    state.yaw = turns.reduce((best, turn) => turn.seen > best.seen ? turn : best).yaw;
  } else if (peek === above) return;
  peek = above;
  lastShown.redraw();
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
// 區名排法（#2010）：選到的區先排、再來選到的區那一面、最後其他面；擠到前面已排好的字就移到那一區的框外（上、下、左、右，再遠一格），
// 拉一條短線連回去；四邊都擠就留在原位。只算位置不畫，考卷直接拿來算（window.zone3d.placeLabels）。
// 每一個 label：{x, y, text, priority, box:[左, 上, 右, 下], extra?}（extra：字右邊還要放的寬，例如鎖頭）；回同一批，各自多一格 at:{x, y, moved}。
const LABEL_HEIGHT = 14;
function labelWidth(text) { return [...text].reduce((sum, char) => sum + (char.charCodeAt(0) > 0x2e7f ? 12 : 7), 0) + 6; }
function placeLabels(labels, bounds = [0, 0, WIDTH, HEIGHT]) {
  const taken = [];
  const hit = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
  for (const label of [...labels].sort((a, b) => a.priority - b.priority)) {
    const w = labelWidth(label.text), h = LABEL_HEIGHT, extra = label.extra ?? 0;
    const rect = (x, y) => [x - w / 2, y - h / 2, x + w / 2 + extra, y + h / 2];
    const free = r => r[0] >= bounds[0] && r[1] >= bounds[1] && r[2] <= bounds[2] && r[3] <= bounds[3] && !taken.some(other => hit(other, r));
    let at = {x: label.x, y: label.y, moved: false};
    if (!free(rect(at.x, at.y))) {
      const [x0, y0, x1, y1] = label.box;
      const tries = [[label.x, y0 - h / 2 - 5], [label.x, y1 + h / 2 + 5], [x0 - w / 2 - 7, label.y], [x1 + w / 2 + 7, label.y],
        [label.x, y0 - h * 1.5 - 9], [label.x, y1 + h * 1.5 + 9]];
      const found = tries.find(([x, y]) => free(rect(x, y)));
      if (found) at = {x: found[0], y: found[1], moved: true};
    }
    taken.push(rect(at.x, at.y));
    label.at = at;
  }
  return labels;
}
// 門窗的內框：每一點往中心縮 inset 像素（太小的區縮一半）。
function insetPoints(points, inset) {
  const cx = points.reduce((sum, [x]) => sum + x, 0) / points.length, cy = points.reduce((sum, [, y]) => sum + y, 0) / points.length;
  return points.map(([x, y]) => {
    const d = Math.hypot(x - cx, y - cy) || 1, k = Math.max(0, 1 - Math.min(inset, d / 2) / d);
    return [cx + (x - cx) * k, cy + (y - cy) * k];
  });
}
// 選到的區：白粗框（這一區的邊）裡面再一圈深線，最左上那個角缺一塊（跟展開圖同一個樣子）。
function chosenMarks(points) {
  const at = points.reduce((best, [x, y], index) => x + y < points[best][0] + points[best][1] ? index : best, 0), corner = points[at];
  const along = other => { const dx = other[0] - corner[0], dy = other[1] - corner[1], k = Math.min(12, Math.hypot(dx, dy) / 2) / (Math.hypot(dx, dy) || 1); return [corner[0] + dx * k, corner[1] + dy * k]; };
  const words = list => list.map(pt => pt.map(n => n.toFixed(1)).join(",")).join(" ");
  return [svg("polygon", {class: "zv3-ring-in", points: words(insetPoints(points, 4))}),
    svg("polygon", {class: "zv3-notch", points: words([corner, along(points[(at + 1) % points.length]), along(points[(at + points.length - 1) % points.length])])})];
}
// 鎖頭（自己畫的向量，不用字型圖示）：深色底，黃色的鎖。
function lockIcon(x, y) {
  const g = svg("g", {class: "zv3-lock", transform: `translate(${(x - 6).toFixed(1)},${(y - 7).toFixed(1)})`});
  g.append(svg("rect", {class: "zv3-lock-back", x: -2, y: -1, width: 16, height: 16, rx: 2}),
    svg("path", {class: "zv3-lock-shackle", d: "M3.5 7V4.5a2.5 2.5 0 0 1 5 0V7"}),
    svg("rect", {class: "zv3-lock-body", x: 2, y: 7, width: 8, height: 6.5, rx: 1}));
  return g;
}
function bbox(points) {
  const xs = points.map(([x]) => x), ys = points.map(([, y]) => y);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}
// 這一點在不在多邊形裡（射線法）。
function inside([x, y], ring) {
  let odd = false;
  ring.forEach(([ax, ay], i) => { const [bx, by] = ring[(i + 1) % ring.length];
    if (ay > y !== by > y && x < (bx - ax) * (y - ay) / (by - ay) + ax) odd = !odd; });
  return odd;
}
function draw(target, data) {
  const {faces, room, selected, toggle, words, markers} = data;
  const front = zoneFaceKeys()[0];
  const angle = {x0: -Math.PI / 2, xL: Math.PI / 2, y0: Math.PI, yL: 0}[front] ?? 0;
  const {at, depth} = state.plan ? camera(room, angle, Math.PI / 2) : camera(room);
  const hidden = hiddenWalls(room, depth);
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
  // 斜牆要有面資料的斜邊才畫得出來（換方案那一下，舊那一份的斜牆名字可能還在 faces 裡、新的面資料已經沒有那一角）。
  const drawable = wall => !isCornerFace(wall) || Boolean(zoneFaces()[wall]?.edge);
  const walls = state.plan ? ["floor"] : Object.keys(faces).filter(wall => !hidden.has(wall) && drawable(wall));
  const centre = wall => depth(facePoint(wall, room));
  walls.sort((a, b) => (a === "floor" ? -1 : b === "floor" ? 1 : centre(b) - centre(a)));
  const chosenWalls = new Set(selected.map(id => id.split("/")[0]));
  // 牆名先佔位，區名讓開它。沒叫出靠近的牆、天花時沒有誰會擋住誰，字一律疊在所有的面上面，不被隔壁那一面的邊切掉一半。
  const light = [], labels = [], names = [], open = !state.near && !state.ceiling;
  for (const wall of walls) {
    const face = svg("g", {class: "zv3-face", "data-wall": wall});
    for (const item of faces[wall]) {
      const poly = zonePolygon(wall, room, zoneBox(item, wall, room), outline, plan);
      if (poly.length < 3) continue;
      const projected = poly.map(at), points = projected.map(pt => pt.map(n => n.toFixed(1)).join(","));
      const chosen = selected.includes(item.id);
      const dimmed = Boolean(data.dim?.(item));
      if (item.shown === "search" && !dimmed) light.push(projected);
      const zone = svg("polygon", {points: points.join(" "), class: `zv3-zone ${item.shown}${chosen ? " selected" : ""}${item.opening ? " zv3-opening" : ""}${dimmed ? " zv3-dim" : ""}`,
        "data-wall": wall, "data-zone": item.key, "data-selected": String(chosen), tabindex: 0, role: "button",
        "aria-label": words(item)});
      zone.append(svg("title", {}, words(item)));
      const pick = () => toggle(item.id, wall);
      // 滑過、鍵盤走到這一區：右欄清單那一列跟著亮（#2103）。
      for (const [type, on] of [["pointerenter", true], ["pointerleave", false], ["focus", true], ["blur", false]]) zone.addEventListener(type, () => data.hover?.(item.id, on));
      zone.addEventListener("click", () => { if (!moved) pick(); });
      zone.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); pick(); } });
      face.append(zone);
      // 門窗雙層框（#2010）：內框鎖著是黃線（加鎖頭），沒鎖是淡線；選到時外框（這一區的邊）變白。兩層各管各的。
      if (item.opening) {
        const inner = insetPoints(projected, 4).map(pt => pt.map(n => n.toFixed(1)).join(",")).join(" ");
        face.append(svg("polygon", {points: inner, class: `zv3-open-inner${item.locked ? " locked" : ""}`, "data-zone": item.key}));
      }
      if (chosen) face.append(...chosenMarks(projected));
      const [x, y] = projected.reduce(([sx, sy], [px, py]) => [sx + px / projected.length, sy + py / projected.length], [0, 0]);
      const locked = Boolean(item.opening && item.locked);
      labels.push({face, x, y, text: item.label.name, key: item.key, wall, locked, shown: item.shown, dimmed, extra: locked ? 18 : 0,
        priority: chosen ? 0 : chosenWalls.has(wall) ? 1 : 2, box: bbox(projected)});
    }
    const side = Boolean(zoneFaces()[wall]?.edge);
    const labelPoint = facePoint(wall, room, side ? 1 : wall === "floor" ? 0.12 : 0.88);
    const [x, y] = at(labelPoint);
    const layer = open ? svg("g", {class: "zv3-words", "data-wall": wall}) : face, top = side ? y - 7 : y;
    names.push({face: layer, x, y: top - 5, text: `${zoneFaceLetter(wall)} ${zoneFaceNaturalName(wall)}`, heading: wall, priority: -1, box: [x - 30, top - 14, x + 30, top + 4]});
    for (const label of labels) if (label.wall === wall) label.face = layer;
    target.append(face);
  }
  target.append(...(open ? names.map(({face}) => face) : []));
  // 喇叭、主位的字整個落在淺色的區上就用深色字，不然白字糊在淺底上。
  const markClass = (left, right, y) => `zv3-mark-word${light.some(ring => inside([left, y], ring) && inside([right, y], ring)) ? " on-fill" : ""}`;
  // marks：喇叭、主位的字（位置照真的，不挪），先佔位讓牆名、區名避開。
  const settle = (marks = []) => {
    for (const label of placeLabels([...marks.map(([x, y, text]) => ({x, y, text, mark: true, priority: -2, box: [x, y, x, y]})), ...names, ...labels])) {
      if (label.mark) continue;
      const {x, y, moved: away} = label.at;
      if (label.heading) {
        const heading = svg("text", {x: x.toFixed(1), y: (y + 5).toFixed(1), class: "zv3-name", "text-anchor": "middle"}, zoneFaceLetter(label.heading));
        heading.append(svg("tspan", {dx: 4, "font-size": 10}, zoneFaceNaturalName(label.heading)));
        // 牆名跨到淺色的區上：先墊一塊底色，小字才不糊。
        const half = (15 + 10 * zoneFaceNaturalName(label.heading).length) / 2 + 3, spots = [-half, -half / 2, 0, half / 2, half].flatMap(dx => [[x + dx, y - 8], [x + dx, y + 8]]);
        if (light.some(ring => spots.some(spot => inside(spot, ring)))) label.face.append(svg("rect", {class: "zv3-plate", x: (x - half).toFixed(1), y: (y - 9).toFixed(1), width: 2 * half, height: 18}));
        label.face.append(heading);
        continue;
      }
      if (away) label.face.append(svg("line", {class: "zv3-leader", x1: label.x.toFixed(1), y1: label.y.toFixed(1), x2: x.toFixed(1), y2: y.toFixed(1)}));
      const text = svg("text", {x: x.toFixed(1), y: y.toFixed(1), class: `zv3-block${label.dimmed ? " zv3-dim" : ""}${label.shown === "search" && !away && label.box[2] - label.box[0] > labelWidth(label.text) ? " on-fill" : ""}`, "text-anchor": "middle",
        "dominant-baseline": "central", "data-zone": label.key, "data-priority": String(label.priority), ...(away ? {"data-moved": "true"} : {})}, label.text);
      label.face.append(text);
      if (label.locked) label.face.append(lockIcon(x + labelWidth(label.text) / 2 + 8, y));
    }
  };
  if (state.plan) {
    settle();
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
    const lines = [], marks = [];
    const seat = scene.receiver_set?.points?.find(point => point.role === "primary")?.position_m;
    const placed = Object.entries(scene.speakers ?? {}).filter(([, item]) => [item?.x, item?.y, item?.z].every(Number.isFinite));
    for (const [id, item] of placed) {
      const where = [item.x, item.y, item.z];
      lines.push(...parts.speakerLines(where, seat ?? [room.Lx / 2, room.Ly / 2, item.z], scene.speaker_setup));
      const role = scene.channel_group?.channels?.find(channel => channel.speaker_id === id)?.role;
      const [x, y] = at([item.x, item.y, parts.cabinetTop(where, scene.speaker_setup) + 0.3]);
      const word = role === "left" ? "左" : role === "right" ? "右" : id;
      marks.push([x, y - 5, word]);
      target.append(svg("text", {x, y, class: markClass(x - 7, x + 7, y - 5), "text-anchor": "middle"}, word));
    }
    if (seat) {
      const from = placed.length ? [placed.reduce((sum, [, item]) => sum + item.x, 0) / placed.length, placed.reduce((sum, [, item]) => sum + item.y, 0) / placed.length] : [0, room.Ly / 2];
      lines.push(...parts.chairLines(seat, from));
      const head = parts.headParts(seat, from);
      lines.push(...head.shoulders);
      const [x, y] = at(seat), [rx, ry] = at(head.rim), radius = Math.max(4, Math.hypot(rx - x, ry - y));
      marks.push([x + radius + 19, y - radius - 5, "主位"]);
      target.append(svg("circle", {cx: x, cy: y, r: radius.toFixed(1), class: "zv3-figure-head"}),
        ...head.ears.map(ear => { const [ux, uy] = at(ear); return svg("circle", {cx: ux, cy: uy, r: 2, class: "zv3-figure-ear"}); }),
        svg("text", {x: x + radius + 6, y: y - radius, class: markClass(x + radius + 6, x + radius + 32, y - radius - 5)}, "主位"));
    }
    settle(marks);
    const figure = svg("path", {class: "zv3-figure", d: lines.map(([a, b]) => { const [x1, y1] = at(a), [x2, y2] = at(b); return `M${x1.toFixed(1)},${y1.toFixed(1)}L${x2.toFixed(1)},${y2.toFixed(1)}`; }).join("")});
    target.insertBefore(figure, target.querySelector(".zv3-words, .zv3-mark-word") ?? null);  // 線條墊在字下面，椅腳不畫過區名
    return;
  }
  settle();
  for (const {point, label} of markers) {
    const [x, y] = at(point);
    target.append(svg("circle", {cx: x, cy: y, r: 4, class: "zv3-mark"}), svg("text", {x: x + 7, y: y - 6, class: "zv3-mark-word"}, label));
  }
}
// 圖例列右邊那幾顆（zone_overview.js 擺）：從上往下看、顯示天花、顯示靠近的牆。
function tools(rerender) {
  const flip = (words, key, id) => button(words, state[key], () => { state[key] = !state[key]; rerender(); document.getElementById(id)?.focus({preventScroll: true}); }, id);
  const near = flip("靠近的牆", "near", "zone-3d-near"); near.title = "顯示靠近的兩面牆";
  return [flip("平面", "plan", "zone-3d-plan"), ...(state.plan ? [] : [flip("顯示天花", "ceiling", "zone-3d-ceiling"), near])];
}
// 那張圖：zone_overview.js 每次重畫整頁都叫一次；轉的角度、那幾顆鈕的狀態留在這裡，重畫照舊。
function view(data) {
  const box = document.createElement("div");
  box.className = "zv-3d"; box.id = "zone-3d-view";
  if (data.size) { WIDTH = data.size.W; HEIGHT = data.size.H; }
  const picture = svg("svg", {id: "zone-3d", class: "zv3", viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: "group",
    "aria-label": state.plan ? "房間平面圖" : "3D 房間：點一塊選它"});
  peek = false;
  const redraw = () => { draw(picture, data); data.redrawn?.(); };
  lastShown = {picture, redraw, room: data.room};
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
  box.append(picture);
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
// 考卷用：轉到指定角度（弧度）再畫一次，量區名與鎖頭的位置（#2010）。
function turn(yaw, pitch) { state.yaw = yaw; state.pitch = pitch; lastShown?.redraw(); }
window.zone3d = {view, tools, flatChosen, chooseFlat, placeLabels, turn, reveal};
})();
