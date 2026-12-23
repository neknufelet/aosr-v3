/* 選面的小俯視圖（#2099）：03 材料右欄最上面那一塊，全站只從這裡換面；最佳化材料那一頁之後也用同一支。
   字母掛在牆外一圈，面多、擠的時候沿著外圈推開，離牆遠的拉一條細線回那面牆；地板、天花排在右邊。
   只吃一份面清單（{key, letter, name, edge}，牆照順時針、前牆第一，地板天花沒有 edge），不自己去問方案，幾面都排得開。
   layout 只算位置（考卷直接拿來核）；build 畫成一塊，字母是真的按鈕，牆的線也點得到。 */
(() => {
const NS = "http://www.w3.org/2000/svg";
const WIDTH = 188, HEIGHT = 154;
const CENTRE = [66, 77], ROOM = [66, 88];     // 平面圖那一格的中心與最大寬高
const OFF = 17;                               // 字母的中心離平面圖外框多遠
const FLAT = {x: 132, y: 35, w: 40, h: 42, step: 56};  // 地板、天花兩格
const RULE = "前牆是 A，順時針往下排；地板、天花排最後。";

function svg(tag, attributes = {}) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, typeof value === "number" ? Number(value.toFixed(1)) : value);
  return node;
}
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
// 牆段的兩個端點誰先誰後，伺服器不保證（產品給的是逆時針）：照整圈的方向量一次，一律排成順時針（右手邊是房間裡面）。
function clockwise(walls) {
  const middle = walls.map(({edge: [a, b]}) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
  const [cx, cy] = [0, 1].map(axis => middle.reduce((sum, point) => sum + point[axis], 0) / middle.length);
  const turn = walls.reduce((sum, {edge: [a, b]}) => sum + (a[0] - cx) * (b[1] - cy) - (b[0] - cx) * (a[1] - cy), 0);
  return turn > 0 ? walls.map(wall => ({...wall, edge: [wall.edge[1], wall.edge[0]]})) : walls;
}
// 方案座標 → 小圖：前牆永遠在上面、站在房間裡看不左右相反（前牆那一段的方向是往右，右手邊是房間裡面）。
function placer(walls, marks) {
  const [[ax, ay], [bx, by]] = walls[0].edge, long = Math.hypot(bx - ax, by - ay) || 1;
  const d = [(bx - ax) / long, (by - ay) / long];
  const turned = ([x, y]) => [(x - ax) * d[0] + (y - ay) * d[1], (x - ax) * d[1] - (y - ay) * d[0]];
  const all = walls.flatMap(wall => wall.edge.map(turned));
  const [x0, x1] = [Math.min(...all.map(p => p[0])), Math.max(...all.map(p => p[0]))];
  const [y0, y1] = [Math.min(...all.map(p => p[1])), Math.max(...all.map(p => p[1]))];
  const scale = Math.min(ROOM[0] / (x1 - x0 || 1), ROOM[1] / (y1 - y0 || 1));
  const box = {w: (x1 - x0) * scale, h: (y1 - y0) * scale};
  const at = point => { const [u, v] = turned(point);
    return [CENTRE[0] - box.w / 2 + (u - x0) * scale, CENTRE[1] - box.h / 2 + (v - y0) * scale]; };
  return {box, at, marks: marks.map(mark => ({...mark, at: at(mark.point)}))};
}
// 面名還沒回來（沒有牆的位置）：照順序排成一個方的，按鈕先不給按。
function squared(walls) {
  const half = [0, 0, 1, 1, 0, 1];
  const corners = [[0, 0], [1, 0], [1, 1], [0, 1]];
  if (walls.length === 4) return walls.map((wall, index) => ({...wall, edge: [corners[index], corners[(index + 1) % 4]].map(([x, y]) => [x, -y])}));
  return walls.map((wall, index) => { const turn = i => { const a = 2 * Math.PI * (i - 0.5) / walls.length - Math.PI / 2; return [half[2] / 2 + Math.cos(a) / 2, -(half[2] / 2 + Math.sin(a) / 2)]; };
    return {...wall, edge: [turn(index), turn(index + 1)]}; });
}
function layout(faces, marks = []) {
  const flat = faces.filter(face => face.key === "floor" || face.key === "ceiling");
  let walls = faces.filter(face => !flat.includes(face));
  if (walls.some(wall => !wall.edge)) walls = squared(walls);
  walls = clockwise(walls);
  const {box, at, marks: placed} = placer(walls, marks);
  const w = box.w + 2 * OFF, h = box.h + 2 * OFF, left = CENTRE[0] - w / 2, top = CENTRE[1] - h / 2, around = 2 * (w + h);
  const wrap = t => (t % around + around) % around;
  const ring = value => { const t = wrap(value);
    return t < w ? [left + t, top] : t < w + h ? [left + w, top + t - w] : t < 2 * w + h ? [left + w - (t - w - h), top + h] : [left, top + h - (t - 2 * w - h)]; };
  // 字母框：外圈排得下就用平常大小，面真的太多才縮。
  const [cw, ch] = walls.length * 25 <= around ? [20, 19] : [16, 15];
  // 從 t 往前走多遠，下一格才不會疊到這一格（轉角附近要走比較遠）。
  const gap = (t, way) => { const [x, y] = ring(t);
    for (let step = 1; step < around / 2; step += 1) { const [p, q] = ring(t + way * step); if (Math.abs(p - x) >= cw + 1 || Math.abs(q - y) >= ch + 1) return step; }
    return around / 2; };
  const items = walls.map(wall => {
    const [a, b] = wall.edge.map(at), mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], long = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    const out = [(b[1] - a[1]) / long, -(b[0] - a[0]) / long];  // 順時針走，左手邊是外面
    let best = 0, score = Infinity;
    for (let t = 0; t < around; t += 1) {
      const [x, y] = ring(t), dx = x - mid[0], dy = y - mid[1], value = Math.hypot(dx, dy) - 1.4 * (dx * out[0] + dy * out[1]);
      if (value < score) { score = value; best = t; }
    }
    return {wall, a, b, mid, t: best};
  });
  // 攤成一條、保持順序，再兩兩推開；最後一輪從最鬆的地方開始順著補，保證都不疊。
  for (let index = 1; index < items.length; index += 1) while (items[index].t < items[index - 1].t) items[index].t += around;
  const next = index => index + 1 < items.length ? items[index + 1].t : items[0].t + around;
  for (let round = 0; round < 600; round += 1) {
    let moved = false;
    items.forEach((item, index) => {
      const need = gap(item.t, 1), short = need - (next(index) - item.t);
      if (short <= 0) return;
      moved = true;
      item.t -= short / 2; items[(index + 1) % items.length].t += short / 2;
    });
    if (!moved) break;
  }
  const slack = items.map((item, index) => next(index) - item.t - gap(item.t, 1));
  const start = (slack.indexOf(Math.max(...slack)) + 1) % items.length;
  for (let index = 0; index < items.length - 1; index += 1) {
    const here = items[(start + index) % items.length], after = items[(start + index + 1) % items.length];
    const ahead = wrap(after.t - here.t), need = gap(here.t, 1);
    if (ahead < need || ahead > around / 2 + need) after.t = here.t + need;
  }
  // 面很多、外圈快塞滿時推不開：改成從某一點起一格接一格排、剩下的空平均分，挑離各自那面牆最近、又真的都不疊的起點。
  const boxOf = t => { const [x, y] = ring(t); return [x - cw / 2, y - ch / 2]; };
  const clear = spots => spots.every((t, i) => { const [x, y] = boxOf(t); return spots.slice(i + 1).every(other => { const [p, q] = boxOf(other); return Math.abs(p - x) >= cw || Math.abs(q - y) >= ch; }); });
  if (!clear(items.map(item => item.t))) {
    const wanted = items.map(item => item.t);
    let best = null;
    for (let from = 0; from < around; from += 2) for (let extra = 0; extra <= 12; extra += 0.5) {
      const spots = [from];
      while (spots.length < items.length) spots.push(spots.at(-1) + gap(spots.at(-1), 1) + extra);
      if (spots.at(-1) - from >= around || !clear(spots)) continue;
      const cost = spots.reduce((sum, t, index) => { const off = wrap(t - wanted[index]); return sum + Math.min(off, around - off) ** 2; }, 0);
      if (!best || cost < best.cost) best = {cost, spots};
    }
    if (best) items.forEach((item, index) => { item.t = best.spots[index]; });
  }
  const cells = new Map(items.map(item => { const [x, y] = ring(item.t); return [item.wall.key, {x: x - cw / 2, y: y - ch / 2, w: cw, h: ch}]; }));
  flat.forEach((face, index) => cells.set(face.key, {x: FLAT.x, y: FLAT.y + index * FLAT.step, w: FLAT.w, h: FLAT.h}));
  const leads = items.map(item => ({from: item.mid, to: ring(item.t)})).filter(({from, to}) => Math.hypot(to[0] - from[0], to[1] - from[1]) > OFF + 3);
  return {cells: faces.map(face => ({key: face.key, ...cells.get(face.key)})), leads, small: cw < 20, marks: placed,
          walls: items.map(({wall, a, b}) => ({key: wall.key, a, b}))};
}
// current：正在看哪一面（沒有是 null，總覽時由 whole 把「全部」點亮）；ready 是假時面名還沒回來，先不給按。
// hover(面, 真假)：滑過、鍵盤走到那一面的字母或牆線，離開再叫一次假的；那一行寫什麼由呼叫的人決定（say）。
function build({faces, current = null, whole = false, ready = true, title, note = "", marks = [], prefix = "zone-tab-", pick, all, hover = () => {}}) {
  const nav = el("div", "zf-nav");
  const {cells, leads, walls, small, marks: placed} = layout(faces, marks);
  const map = el("div", `zf-plan${small ? " small" : ""}`); map.setAttribute("role", "group"); map.setAttribute("aria-label", "選哪一面");
  const picture = svg("svg", {viewBox: `0 0 ${WIDTH} ${HEIGHT}`, width: WIDTH, height: HEIGHT, "aria-hidden": "true"});
  for (const {from, to} of leads) picture.append(svg("line", {class: "zf-lead", x1: from[0], y1: from[1], x2: to[0], y2: to[1]}));
  for (const {at: [x, y], kind} of placed) picture.append(kind === "speaker"
    ? svg("rect", {class: "zf-spot", x: x - 2.5, y: y - 2.5, width: 5, height: 5}) : svg("circle", {class: "zf-spot seat", cx: x, cy: y, r: 3}));
  const lines = new Map();
  for (const {key, a, b} of walls) {
    const ends = {x1: a[0], y1: a[1], x2: b[0], y2: b[1]};
    const line = svg("line", {class: `zf-wall${key === current ? " on" : ""}`, ...ends}), hit = svg("line", {class: "zf-hit", ...ends});
    if (ready) hit.addEventListener("click", event => pick(key, event));
    for (const [type, on] of [["pointerenter", true], ["pointerleave", false]]) hit.addEventListener(type, () => { line.classList.toggle("hot", on); hover(key, on); });
    lines.set(key, line); picture.append(line, hit);
  }
  map.append(picture);
  faces.forEach((face, index) => {
    const cell = cells[index], flat = face.key === "floor" || face.key === "ceiling";
    const item = el("button", `zf-cell${flat ? " flat" : ""}`); item.type = "button"; item.id = `${prefix}${face.key}`; item.dataset.face = face.key;
    item.append(el("b", null, face.letter || face.name.slice(0, 1)), el("span", "zf-sr", face.letter ? ` ${face.name}` : face.name.slice(1)));
    item.title = [face.letter, face.name].filter(Boolean).join(" ");
    item.setAttribute("aria-pressed", String(face.key === current));
    Object.assign(item.style, {left: `${cell.x}px`, top: `${cell.y}px`, width: `${cell.w}px`, height: `${cell.h}px`});
    item.disabled = !ready;
    if (!ready) item.title = "正在讀這間房的面名";
    item.onclick = event => pick(face.key, event);
    const line = lines.get(face.key), hot = on => line?.classList.toggle("hot", on);
    for (const [type, on] of [["pointerenter", true], ["pointerleave", false], ["focus", true], ["blur", false]]) item.addEventListener(type, () => { hot(on); hover(face.key, on); });
    map.append(item);
  });
  const side = el("div", "zf-now"), name = el("b", null, title), some = el("span", null, note);
  name.id = prefix === "zone-tab-" ? "zone-mini-now" : `${prefix}now`; some.id = prefix === "zone-tab-" ? "zone-mini-note" : `${prefix}note`;
  const every = el("button", "zf-all", "全部"); every.type = "button"; every.id = `${prefix}all`; every.onclick = all;
  every.setAttribute("aria-pressed", String(whole));
  side.append(name, some, every, el("span", "zf-rule", RULE));
  nav.append(map, side);
  return nav;
}
window.zoneMiniPlan = {layout, build, RULE};
})();
