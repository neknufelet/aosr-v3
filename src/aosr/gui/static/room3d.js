// 01 房間的 3D 圖（#1342 定稿）：長方形房間、兩支喇叭照選的樣式畫成細線箱體（書架放腳架／桌面、落地）、主位畫成椅子。
// 按住拖曳轉方位角與仰角；細白線、不填色（設計稿 01 房間）。資料讀表單現在那一份（app.js 的 scheme），每次預覽回來重畫。
// 座標：x 從前牆往後、y 從左往右（站在房裡面向前牆）、z 往上；喇叭朝主位轉。
(() => {
const byId = (id) => document.getElementById(id);
const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
// 沒設喇叭類型時照代表模型畫（representative_speakers.toml 的書架那一筆，聲學中心離箱底 0.205 m）。
const BOOKSHELF = {width_m: 0.21, depth_m: 0.28, height_m: 0.355, acoustic_center_above_bottom_m: 0.205};
const DESK_TOP_M = 0.74;
let yaw = -2.35, pitch = 0.5, drag = null;
let shown = null, pickedFace = null;  // 上一次畫的每一面（畫面上的外框與遠近）、01 點到的那一面

// 點下去那一點落在哪幾面裡：從房間裡面看得到的是遠的那一面（近的那面是透明的、隔著它看）。
function inside(point, outline) {
  let hit = false;
  for (let i = 0, j = outline.length - 1; i < outline.length; j = i++) {
    const [xi, yi] = outline[i], [xj, yj] = outline[j];
    if ((yi > point[1]) !== (yj > point[1]) && point[0] < (xj - xi) * (point[1] - yi) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}
function faceAt(point) {
  const hits = (shown?.faces ?? []).filter(face => inside(point, face.outline));
  return hits.length ? hits.reduce((far, face) => (face.depth > far.depth ? face : far)).wall : null;
}

function rotate([x, y, z]) {
  const x1 = x * Math.cos(yaw) - y * Math.sin(yaw), y1 = x * Math.sin(yaw) + y * Math.cos(yaw);
  return [x1, y1 * Math.sin(pitch) + z * Math.cos(pitch)];
}
// 一支喇叭的箱體：中心在聲學中心正下方、前面板朝主位；回傳 12 條邊與腳架／桌面線。
// 水平方向：from 指向 to；兩點水平重合時退回朝 +x（從前牆 x0 往房間裡），不讓箱體或椅子縮成一條線。
function heading(from, to) {
  const dx = to[0] - from[0], dy = to[1] - from[1], n = Math.hypot(dx, dy);
  return n > 1e-6 ? [dx / n, dy / n] : [1, 0];
}
// 箱底多高：落地喇叭貼地（同側面圖）；其他照聲學中心往下量（沒寫就是箱高一半，同引擎的預設）。
function cabinetBottom(at, setup) {
  const cab = setup?.cabinet || BOOKSHELF;
  return setup?.mount === "floor" ? 0 : at[2] - (cab.acoustic_center_above_bottom_m ?? cab.height_m / 2);
}
function speakerLines(at, toward, setup, onDesk = false) {
  const cab = setup?.cabinet || BOOKSHELF;
  const mount = setup?.mount || "stand";
  const front = heading(at, toward), side = [-front[1], front[0]];
  const bottom = cabinetBottom(at, setup), top = bottom + cab.height_m;
  const p = (f, s, z) => [at[0] + front[0] * f + side[0] * s, at[1] + front[1] * f + side[1] * s, z];
  // 前面板在聲學中心前面「聲學中心離前面板」那麼多。
  const w = cab.width_m / 2, d = cab.depth_m, ahead = cab.acoustic_center_behind_front_m ?? 0;
  const ring = (z) => [p(ahead, -w, z), p(ahead, w, z), p(ahead - d, w, z), p(ahead - d, -w, z)];
  const low = ring(bottom), high = ring(top), lines = [];
  for (let i = 0; i < 4; i++) lines.push([low[i], low[(i + 1) % 4]], [high[i], high[(i + 1) % 4]], [low[i], high[i]]);
  const foot = [at[0] + front[0] * (ahead - d / 2), at[1] + front[1] * (ahead - d / 2)];
  if (mount === "stand" && bottom > 0.02) {
    // 腳架：一根立柱到地、底盤跟著喇叭轉（老闆 11-30：底盤不跟著轉看了痛苦）。
    lines.push([[foot[0], foot[1], bottom], [foot[0], foot[1], 0]]);
    const c = ahead - d / 2, b = 0.14, base = [p(c - b, -b, 0), p(c + b, -b, 0), p(c + b, b, 0), p(c - b, b, 0)];
    for (let i = 0; i < 4; i++) lines.push([base[i], base[(i + 1) % 4]]);
  } else if (mount === "desk" && !onDesk) {
    // 放桌面但房裡沒有書桌在它底下：照舊畫一小塊桌面；有書桌就站在那張書桌上（家具那一段畫）。
    const z = Math.max(bottom, 0), t = [p(ahead + 0.15, -0.35, z), p(ahead + 0.15, 0.35, z), p(ahead - d - 0.2, 0.35, z), p(ahead - d - 0.2, -0.35, z)];
    for (let i = 0; i < 4; i++) lines.push([t[i], t[(i + 1) % 4]], [t[i], [t[i][0], t[i][1], 0]]);
  }
  return lines;
}
// 椅子：座面 0.45 m 高、椅背朝後（離喇叭遠的那一邊），四支腳；耳朵在主位那一點。
function chairLines(at, from) {
  const back = heading(from, at), side = [-back[1], back[0]];
  const p = (b, s, z) => [at[0] + back[0] * b + side[0] * s, at[1] + back[1] * b + side[1] * s, z];
  const s = 0.24, seat = 0.45, top = Math.min(at[2] - 0.05, 1.0), lines = [];
  const ring = [p(-s, -s, seat), p(-s, s, seat), p(s, s, seat), p(s, -s, seat)];
  for (let i = 0; i < 4; i++) lines.push([ring[i], ring[(i + 1) % 4]], [ring[i], [ring[i][0], ring[i][1], 0]]);
  lines.push([p(s, -s, seat), p(s, -s, top)], [p(s, s, seat), p(s, s, top)], [p(s, -s, top), p(s, s, top)]);
  return lines;
}

// 家具（老闆 12-01：3D 要看得到書桌、沙發、茶几）：底面四角、底與頂高照伺服器排好的那一份（平面圖、計算同一份，
// shownPlan 的 furniture），這裡只決定畫成什麼樣子；天雲另外照方案存的位置畫（下面）。
function boxEdges(ring, low, high) {
  const lines = [], a = ring.map(([x, y]) => [x, y, low]), b = ring.map(([x, y]) => [x, y, high]);
  for (let i = 0; i < 4; i++) lines.push([a[i], a[(i + 1) % 4]], [b[i], b[(i + 1) % 4]], [a[i], b[i]]);
  return lines;
}
// 底面框裡切一條：沿 axis（0＝x、1＝y）從 from 到 to（0～1，量的是那一軸的比例）。
function strip(ring, axis, from, to) {
  const lo = Math.min(...ring.map(p => p[axis])), hi = Math.max(...ring.map(p => p[axis]));
  const a = lo + (hi - lo) * from, b = lo + (hi - lo) * to;
  return ring.map(p => axis === 0 ? [Math.min(Math.max(p[0], a), b), p[1]] : [p[0], Math.min(Math.max(p[1], a), b)]);
}
function furnitureLines(item, spec, from) {
  const ring = item.polygon, low = item.bottom_m, high = item.top_m;
  if (item.kind === "desk" || item.kind === "coffee_table") {
    // 桌板加四支腳（腳往內縮 5 公分）。
    const lines = boxEdges(ring, low, high);
    const cx = ring.reduce((s, p) => s + p[0], 0) / 4, cy = ring.reduce((s, p) => s + p[1], 0) / 4;
    for (const [x, y] of ring) {
      const lx = x + Math.sign(cx - x) * 0.05, ly = y + Math.sign(cy - y) * 0.05;
      lines.push([[lx, ly, low], [lx, ly, 0]]);
    }
    return lines;
  }
  if (item.kind === "sofa" || item.kind === "chair") {
    // 座墊到 0.42 m（矮於全高時），椅背在離喇叭遠的那一邊、扶手在兩頭；寬深哪一軸照框的長邊與家具的寬比。
    const spanX = Math.max(...ring.map(p => p[0])) - Math.min(...ring.map(p => p[0]));
    const widthAlongX = spec ? Math.abs(spanX - spec.width_m) <= Math.abs(spanX - spec.depth_m) : true;
    const deep = widthAlongX ? 1 : 0, wide = 1 - deep;
    const middle = ring.reduce((s, p) => s + p[deep], 0) / 4;
    const backFar = middle >= from[deep];
    const seat = Math.min(low + 0.42, low + (high - low) * 0.7), arm = Math.min(seat + 0.15, high);
    const lines = boxEdges(ring, low, seat);
    lines.push(...boxEdges(strip(ring, deep, backFar ? 0.75 : 0, backFar ? 1 : 0.25), seat, high));
    if (item.kind === "sofa") for (const [a, b] of [[0, 0.1], [0.9, 1]])
      lines.push(...boxEdges(strip(ring, wide, a, b), seat, arm));
    return lines;
  }
  return boxEdges(ring, low, high);
}
function covers(ring, [x, y]) {
  const xs = ring.map(p => p[0]), ys = ring.map(p => p[1]);
  return x >= Math.min(...xs) && x <= Math.max(...xs) && y >= Math.min(...ys) && y <= Math.max(...ys);
}
// 最近一次畫好的平面圖那一份（plan.js 畫完 #plan-xy 會發 plan-drawn）；只在畫表單那一份時用（搜房型選的別間不用）。
let planShown = null;

// ---- 房間外框（#2004）：3D 的底、頂、垂直邊與點牆面，跟平面圖用同一份輪廓 ----
const RING = ["y0", "xL", "yL", "x0"];  // 伺服器給的四段直牆照這個順序（逆時針）接成一圈，中間缺的那一段就是切角
const SIDE = {x0: ["y0", "yL"], xL: ["yL", "y0"], y0: ["xL", "x0"], yL: ["x0", "xL"]};  // 平面前牆 → [左側牆, 右側牆]（同 initial_materials.js）
const OPPOSITE = {x0: "xL", xL: "x0", y0: "yL", yL: "y0"};
const same = (a, b) => Math.abs(a[0] - b[0]) < 1e-6 && Math.abs(a[1] - b[1]) < 1e-6;
// 四段直牆（候選那一間的 wall_segments）接成一圈；少一段就不接（照外框畫）。
function segmentsRing(segments) {
  if (!segments || !RING.every(wall => Array.isArray(segments[wall]))) return null;
  const ring = [];
  for (const point of RING.flatMap(wall => segments[wall])) if (!ring.length || !same(ring.at(-1), point)) ring.push(point);
  if (ring.length > 1 && same(ring[0], ring.at(-1))) ring.pop();
  return ring.length >= 3 ? ring : null;
}
// 這一間的地板輪廓：伺服器排好的平面那一圈，或候選那一間的牆段；都沒有才是長方形。
function roomOutline(laid, segments, Lx, Ly) {
  if (Array.isArray(laid?.outline) && laid.outline.length >= 3) return {ring: laid.outline, known: true};
  const ring = segmentsRing(segments);
  if (ring) return {ring, known: true};
  return {ring: [[0, 0], [Lx, 0], [Lx, Ly], [0, Ly]], known: false};
}
// 平面有沒有切角或內縮（有的話長方形就畫錯了）。
function planCut(plan) {
  if (!plan) return false;
  const values = ["front_left", "front_right", "back_left", "back_right"].flatMap(key => [plan[key]?.along_end_m, plan[key]?.along_side_m])
    .concat(["left", "right"].flatMap(key => [plan[key]?.front_inset_m, plan[key]?.back_inset_m]));
  return values.some(value => Number(value) > 1e-9);
}
// 外框一段貼在哪一條外框線上（兩端都在那條線上）；斜牆、內推的側牆不貼任何一條。
function lineOf(a, b, Lx, Ly) {
  const at = {x0: [0, 0], xL: [0, Lx], y0: [1, 0], yL: [1, Ly]};
  return Object.keys(at).find(wall => [a, b].every(point => Math.abs(point[at[wall][0]] - at[wall][1]) < 1e-6)) ?? null;
}
// 外框每一段是哪一面（#2004 審查 r1 第 2 條：不照長短猜，斜牆多長都不佔直牆的名）。
// 房型那一圈（PlanWalls.edges）前牆、後牆一定各一段貼在外框線上，它們把一圈分成左右兩邊，每一邊從前到後是
// ［前切角］側牆［後切角］；側牆可能內推成斜的，所以只有兩段時照伺服器的牆段（wall_segments）或平面記的切角認哪一段是側牆。
// 認不出前後牆（沒記前牆、外框不是房型那一圈）就只叫貼在外框線上的直牆，其他段不叫名字。
function ringWalls(ring, segments, frontWall, plan, Lx, Ly) {
  const n = ring.length, edge = (i) => [ring[i], ring[(i + 1) % n]];
  const names = ring.map((_, i) => {
    const [a, b] = edge(i);
    return RING.find(wall => segments?.[wall] && same(segments[wall][0], a) && same(segments[wall][1], b)) ?? null;
  });
  const lines = ring.map((_, i) => lineOf(...edge(i), Lx, Ly));
  const back = OPPOSITE[frontWall];
  const ends = SIDE[frontWall] ? [frontWall, back].map(wall => lines.filter(line => line === wall).length === 1 ? lines.indexOf(wall) : -1) : [];
  if (ends.length !== 2 || ends.includes(-1)) return names.map((name, i) => name ?? lines[i]);
  names[ends[0]] = frontWall; names[ends[1]] = back;
  const depthAxis = frontWall[0] === "x" ? 0 : 1, across = 1 - depthAxis;
  const [leftWall, rightWall] = SIDE[frontWall];
  const coordinate = (wall) => (wall.endsWith("0") ? 0 : across ? Ly : Lx);
  // 前牆兩端都在前牆線上，靠左牆那條線的那一端是左端；接在左端的那一邊就是左邊（審查 r2：不拿整邊的平均座標比房間中線，
  // 左牆深內推加切角時平均座標會跨過中線，整邊被當成右邊）。
  const [frontStart, frontEnd] = edge(ends[0]);
  const leftEnd = Math.abs(frontStart[across] - coordinate(leftWall)) < Math.abs(frontEnd[across] - coordinate(leftWall)) ? frontStart : frontEnd;
  for (const [from, to] of [ends, [ends[1], ends[0]]]) {
    const run = [];
    for (let i = (from + 1) % n; i !== to; i = (i + 1) % n) run.push(i);
    if (from === ends[1]) run.reverse();  // 從後牆出發的那一邊倒過來：一律從前排到後
    if (!run.length || run.length > 3) { run.forEach(i => { names[i] = null; }); continue; }
    // 伺服器已標了這一邊的側牆名就照它，不改寫成另一邊；沒有才看這一邊接在前牆哪一端。
    const listedSide = run.map(i => names[i]).find(name => name === leftWall || name === rightWall);
    const left = listedSide ? listedSide === leftWall : (from === ends[0] ? frontEnd : frontStart) === leftEnd;
    const sideWall = left ? leftWall : rightWall, word = left ? "left" : "right";
    let at = run.length === 3 ? 1 : 0;
    if (run.length === 2) {
      const listed = run.findIndex(i => names[i] === sideWall);
      const cut = (end) => [plan?.[`${end}_${word}`]?.along_end_m, plan?.[`${end}_${word}`]?.along_side_m].every(value => Number(value) > 1e-9);
      // 都不能判（兩角都記了切或都沒記）：沿前後方向走得多的那一段是側牆。
      const along = (i) => { const [a, b] = edge(i); return Math.abs(b[depthAxis] - a[depthAxis]) / (Math.hypot(b[0] - a[0], b[1] - a[1]) || 1); };
      at = listed >= 0 ? listed : cut("front") !== cut("back") ? (cut("front") ? 1 : 0) : (along(run[1]) > along(run[0]) ? 1 : 0);
    }
    run.forEach((i, k) => { names[i] = k === at ? sideWall : `${k < at ? "front" : "back"}_${word}`; });
  }
  return names;
}

function drawRoom3d() {
  const canvas = byId("room-3d");
  // 01 搜房型結果選了一間（或搜尋中的第一名）就畫那一間（room_search.js），不然照表單。
  const drawn = window.room3dScheme?.() || (typeof scheme === "undefined" ? null : scheme);
  if (!canvas || !drawn?.scene?.room_m) return;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, width, height);
  const {Lx, Ly, Lz} = drawn.scene.room_m;
  if (![Lx, Ly, Lz].every(v => Number.isFinite(v) && v > 0)) return;
  // 房間置中、照轉過之後的外框縮放。
  const corners = [];
  for (const x of [0, Lx]) for (const y of [0, Ly]) for (const z of [0, Lz]) corners.push([x - Lx / 2, y - Ly / 2, z - Lz / 2]);
  const turned = corners.map(rotate);
  const xs = turned.map(q => q[0]), ys = turned.map(q => q[1]);
  const scale = 0.86 * Math.min(width / (Math.max(...xs) - Math.min(...xs)), height / (Math.max(...ys) - Math.min(...ys)));
  const ox = width / 2 - (Math.max(...xs) + Math.min(...xs)) / 2 * scale, oy = height / 2 + (Math.max(...ys) + Math.min(...ys)) / 2 * scale;
  const at = (point) => { const [u, v] = rotate([point[0] - Lx / 2, point[1] - Ly / 2, point[2] - Lz / 2]); return [ox + u * scale, oy - v * scale]; };
  const bright = css("--ink", "#e4e5e7"), soft = css("--soft", "#c4c7cb"), faint = css("--line-strong", "#6b6f76");
  const stroke = (lines, color, widthPx = 1, dash = []) => {
    g.strokeStyle = color; g.lineWidth = widthPx; g.setLineDash(dash);
    g.beginPath();
    for (const [a, b] of lines) { const [x1, y1] = at(a), [x2, y2] = at(b); g.moveTo(x1, y1); g.lineTo(x2, y2); }
    g.stroke();
  };
  // 房間的邊：跟平面圖同一份外框（#2004，切角房上下各六條），底與頂照順序連每一個角、每個角一條垂直邊；
  // 靠近看的人那三條（離視線最近的那個角連出去）畫虛線，其他實線。
  const laid = window.searchChosenPlacement?.()?.plan ?? (window.room3dScheme?.() ? window.searchShownPlan?.() : planShown);
  const segments = window.room3dScheme?.() ? window.searchShownMeta?.()?.wall_segments : null;
  const {ring, known} = roomOutline(laid, segments, Lx, Ly);
  const bottom = ring.map(([x, y]) => [x, y, 0]), top = ring.map(([x, y]) => [x, y, Lz]);
  const box = ring.flatMap((_, i) => { const j = (i + 1) % ring.length; return [[bottom[i], bottom[j]], [top[i], top[j]], [bottom[i], top[i]]]; });
  const depth = (point) => { const [x, y] = [point[0] - Lx / 2, point[1] - Ly / 2];
    return x * Math.sin(yaw) * Math.cos(pitch) + y * Math.cos(yaw) * Math.cos(pitch) - (point[2] - Lz / 2) * Math.sin(pitch); };
  const near = [...bottom, ...top].reduce((best, point) => (depth(point) < depth(best) ? point : best));
  const touches = (edge) => edge.includes(near);
  // 房間的邊用淡灰細線（設計稿 v45），喇叭、椅子用亮線，房間不搶戲。
  stroke(box.filter(edge => !touches(edge)), "#8a8e95");
  stroke(box.filter(touches), faint, 1, [4, 3]);
  // 01 點一面（初始材質那一列跟著框起來）：記下這一次的換算，點到的那一面描亮；每一段牆一面，切角那一段是斜牆。
  const faces = {floor: bottom, ceiling: top};
  ringWalls(ring, segments, drawn.scene.plan?.front_wall, drawn.scene.plan, Lx, Ly).forEach((wall, i) => {
    const j = (i + 1) % ring.length;
    if (wall && !faces[wall]) faces[wall] = [bottom[i], bottom[j], top[j], top[i]];
  });
  shown = {faces: Object.entries(faces).map(([wall, corners]) => ({wall, outline: corners.map(at),
    depth: corners.reduce((sum, corner) => sum + depth(corner), 0) / corners.length}))};
  if (pickedFace && faces[pickedFace]) {
    const ring = faces[pickedFace];
    stroke(ring.map((corner, index) => [corner, ring[(index + 1) % ring.length]]), css("--ink", "#e4e5e7"), 1.5);
  }
  // 牆名寫在每一面的中間，被擋在後面的那兩面才寫（看得到裡面的那幾面）。
  g.font = "12px " + css("--sans", "sans-serif"); g.fillStyle = soft; g.textAlign = "center";
  const label = (text, point) => { const [x, y] = at(point); g.fillText(text, x, y); };
  // 前牆照伺服器排的牆名（app.js 的 wallNames，喇叭靠的那面）；排不出來就不寫。
  const frontWall = typeof wallNames === "undefined" ? null : Object.keys(wallNames).find(key => wallNames[key] === "前牆");
  const wallMiddle = {x0: [0, Ly / 2], xL: [Lx, Ly / 2], y0: [Lx / 2, 0], yL: [Lx / 2, Ly]}[frontWall];
  if (wallMiddle) label("前牆", [...wallMiddle, Lz * 0.85]);
  label("地板", [Lx * 0.9, Ly / 2, 0]);
  // 天雲：照方案存的位置畫成一片薄板（02 開了天雲才有）；寬照轉向，0 度沿 x。
  for (const item of drawn.furniture || []) {
    const bottom = item?.placement?.bottom_center_m;
    if (item?.kind !== "ceiling_cloud" || !Array.isArray(bottom)) continue;
    const turn = (item.placement.yaw_deg || 0) * Math.PI / 180, w = [Math.cos(turn), Math.sin(turn)], d = [-w[1], w[0]];
    const corner = (a, b, z) => [bottom[0] + w[0] * a * item.width_m / 2 + d[0] * b * item.depth_m / 2,
                                 bottom[1] + w[1] * a * item.width_m / 2 + d[1] * b * item.depth_m / 2, z];
    const rings = [bottom[2], bottom[2] + item.height_m].map(z => [corner(-1, -1, z), corner(1, -1, z), corner(1, 1, z), corner(-1, 1, z)]);
    const edges = [];
    for (let i = 0; i < 4; i++) edges.push([rings[0][i], rings[0][(i + 1) % 4]], [rings[1][i], rings[1][(i + 1) % 4]], [rings[0][i], rings[1][i]]);
    stroke(edges, soft, 1);
    label("天雲", [bottom[0], bottom[1], bottom[2] - 0.15]);
  }
  // 01 只看房間：喇叭、椅子、頭照同一套畫法，換成次亮的線、角落寫「示意」（老闆 12-01：喇叭、座位在 02 設；
  // #2004：之前用的淡線比牆線還暗，看不清又像已經定好的擺位）；
  // 畫的是搜房型搜出來的那一間（room3dScheme 有東西）就畫清楚，跟平面圖同一條（老闆 12-05）。
  const sketch = Boolean(canvas.closest("[data-people=faint]")) && !window.room3dScheme?.();
  const ink = sketch ? soft : bright;
  const primary = drawn.receiver_set?.points?.find(point => point.role === "primary");
  const seat = primary ? primary.position_m : [Lx * 0.55, Ly / 2, 1.2];
  const setup = drawn.speaker_setup;
  const placed = Object.entries(drawn.speakers || {}).filter(([, speaker]) =>
    speaker && [speaker.x, speaker.y, speaker.z].every(Number.isFinite));  // 格子空著的那一支先不畫，不當成 0
  const middle = placed.map(([, speaker]) => speaker);
  const from = middle.length ? [middle.reduce((s, p) => s + p.x, 0) / middle.length, middle.reduce((s, p) => s + p.y, 0) / middle.length] : [0, Ly / 2];
  // 其他家具（天雲上面畫過了）：照平面圖排好的那一份（搜出來那一間就是那一間排的，老闆 12-05）；
  // 圖還沒排好（填到一半、那一間的圖還在路上）就先不畫，不自己換算位置。
  const pieces = (laid?.furniture || []).filter(item => item.kind !== "ceiling_cloud");
  for (const item of pieces) {
    const spec = (drawn.furniture || []).find(entry => entry.furniture_id === item.id);
    stroke(furnitureLines(item, spec, from), soft, 1);
  }
  // 喇叭放桌面而且真的站在一張桌（書桌或茶几）的頂面上（平面蓋得到、箱底等於桌頂）：桌子上面畫過了，不另畫小桌面。
  const tables = pieces.filter(item => item.kind === "desk" || item.kind === "coffee_table");
  for (const [id, speaker] of placed) {
    const where = [speaker.x, speaker.y, speaker.z];
    const onDesk = tables.some(item => covers(item.polygon, where) && Math.abs(cabinetBottom(where, setup) - item.top_m) < 0.02);
    stroke(speakerLines(where, seat, setup, onDesk), ink, 1.2);
    const [x, y] = at([speaker.x, speaker.y, cabinetBottom(where, setup) + (setup?.cabinet || BOOKSHELF).height_m + 0.12]);
    const role = drawn.channel_group?.channels?.find(channel => channel.speaker_id === id)?.role;  // 左右照聲道，不照代號
    g.fillStyle = ink; g.fillText(role === "left" ? "左" : role === "right" ? "右" : id, x, y);
  }
  // 主位坐在沙發或座椅上（平面蓋得到主位）就不另畫椅子；沒有（工作姿勢、沙發擺在別處）畫預設那張椅子。
  if (!pieces.some(item => (item.kind === "sofa" || item.kind === "chair") && covers(item.polygon, seat))) stroke(chairLines(seat, from), ink, 1.2);
  // 主位畫成一顆頭：圓、兩邊耳朵、底下一道肩膀（老闆 11-30：不要靶心）。耳朵就是程式量聲音的那一點的高度。
  const head = headParts(seat, from);
  stroke(head.shoulders, ink, 1.2);
  const [ex, ey] = at(seat), [rx, ry] = at(head.rim), radius = Math.max(4, Math.hypot(rx - ex, ry - ey));
  g.beginPath(); g.setLineDash([]); g.strokeStyle = ink; g.lineWidth = 1.2; g.arc(ex, ey, radius, 0, 2 * Math.PI); g.stroke();
  for (const ear of head.ears) { const [x, y] = at(ear); g.beginPath(); g.arc(x, y, 2, 0, 2 * Math.PI); g.fillStyle = ink; g.fill(); }
  g.fillStyle = ink; g.textAlign = "left"; g.fillText("主位", ex + radius + 6, ey - radius);
  // 左下角的說明：喇叭與主位只是示意；平面有切角、外框還沒讀到時照長方形畫，寫明沒畫出切角。
  const notes = [sketch ? "喇叭、主位為示意" : "", !known && planCut(drawn.scene.plan) ? "示意圖未顯示切角" : ""].filter(Boolean);
  g.fillStyle = soft; g.textAlign = "left";
  notes.forEach((text, index) => g.fillText(text, 8, height - 8 - (notes.length - 1 - index) * 16));
}

// 主位的頭：肩膀與脖子兩條線、頭的邊上一點（量半徑用）、兩耳；面向喇叭中點（from → seat）。03、04 的 3D 也用這一個。
function headParts(seat, from) {
  const facing = heading(from, seat), side = [-facing[1], facing[0]];
  const off = (s, dz) => [seat[0] + side[0] * s, seat[1] + side[1] * s, seat[2] + dz];
  return {shoulders: [[off(-0.21, -0.24), off(0.21, -0.24)], [off(0, -0.24), off(0, -0.11)]],
          rim: off(0.09, 0), ears: [off(-0.1, 0), off(0.1, 0)]};
}

window.addEventListener("DOMContentLoaded", () => {
  const canvas = byId("room-3d");
  if (!canvas) return;
  // 只認按下去的那一根手指（第二根碰一下放開不中斷轉動）。
  canvas.addEventListener("pointerdown", event => {
    if (drag) return;
    drag = [event.clientX, event.clientY, yaw, pitch, event.pointerId]; canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag[4]) return;
    yaw = drag[2] + (event.clientX - drag[0]) * 0.01;
    pitch = Math.max(0.05, Math.min(1.45, drag[3] + (event.clientY - drag[1]) * 0.01));
    drawRoom3d();
  });
  const stop = event => { if (drag && event.pointerId === drag[4]) drag = null; };
  // 01 才收點面（喇叭、座位淡淡畫的那一頁）：按下放開沒怎麼動就算點，動了是轉。
  canvas.addEventListener("pointerup", event => {
    if (drag && event.pointerId === drag[4] && Math.hypot(event.clientX - drag[0], event.clientY - drag[1]) < 4
        && canvas.closest("[data-people=faint]")) {
      const box = canvas.getBoundingClientRect();
      pickedFace = faceAt([event.clientX - box.left, event.clientY - box.top]);
      window.dispatchEvent(new CustomEvent("room3d-face", {detail: pickedFace}));
      drawRoom3d();
    }
    stop(event);
  });
  canvas.addEventListener("pointercancel", stop);
  window.addEventListener("resize", drawRoom3d);
  // 開頁時畫布還藏著（量不到寬度就不畫）：等它真的有大小再畫一次（01 開頁先看 3D）。
  new ResizeObserver(() => drawRoom3d()).observe(canvas);
  // 平面圖每畫一次（改了任何一格、自動檢查回來）家具位置可能變了：記下那一份、3D 跟著重畫；圖畫不出來（plan 是 null）就先不畫家具。
  document.addEventListener("plan-drawn", event => {
    if (event.target.id !== "plan-xy") return;
    planShown = event.detail.plan;
    drawRoom3d();
  });
});
window.drawRoom3d = drawRoom3d;
// 03 的 3D（zone_3d.js）借這幾支畫同一個樣子的喇叭與椅子。
window.room3dParts = {speakerLines, chairLines, headParts,
  cabinetTop: (at, setup) => cabinetBottom(at, setup) + (setup?.cabinet || BOOKSHELF).height_m};
})();
