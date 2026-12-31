"use strict";
// 01 頁底「確認，開始搜房型」與「搜房型結果」（#1342 設計稿 v50 起）。
// 有一邊是範圍：存好方案、整間房搜（gui/room_search.py 照進階參數清單補設定），最多幾題那一格旁邊寫約多久；
// 搜尋中每算完一批，3D、平面、側面都換成目前第一名那一間（圖上方一行寫明畫的是哪一間、多大）；搜完列細算的前幾間，
// 點一間三張圖與主位頻響、兩支一起的座位範圍一起換；搜的時候房間圖下面也有這兩張，畫目前第一名那一題，第一名換了才重問；頁底一條進度條：已算幾題、跑了多久、約剩多久（照這一場實際的速度估），細算時寫第幾間；
// 「用第 N 間到 02」把那一間的長寬高、喇叭、座位填回表單、存好再去 02。
// 三邊都固定：同一顆鈕換成「計算目前設定」，就是 03 頁底「照現在牆上貼的算一次」那一顆。
// ---- 搜房型結果：三項並排的清單與選中那一間的細節（#1995，樣子照核准的第 3 版預覽）----
// 這一段只畫、不打分：三項、梯隊、真牆對照、附近擺位、早反射全部是伺服器存檔裡的，這裡只把印出來的兩個數字相減寫「變差多少」。
// 舊的單一總分存檔不走這裡（下面那一段照舊列「前幾間 · 主位低頻起伏」）。
window.roomSearchDetail = (() => {
const AXES = [["low", "超低頻", "30–100 Hz"], ["mid", "中低頻", "100–250 Hz"], ["seat", "座位穩定度", "30–250 Hz"]];
const SVG = "http://www.w3.org/2000/svg";
// 站在主位看前牆：前牆是外框哪一面，後、左、右各是哪一面（同 geometry/plan_walls.py 的 PlanFrame）。
const SIDES = {x0: {front: "x0", back: "xL", left: "y0", right: "yL"}, xL: {front: "xL", back: "x0", left: "yL", right: "y0"},
  y0: {front: "y0", back: "yL", left: "xL", right: "x0"}, yL: {front: "yL", back: "y0", left: "x0", right: "xL"}};
const WORDS = {front: "前牆", back: "後牆", left: "左牆", right: "右牆"};
const CORNERS = {front_left: "前左角", front_right: "前右角", back_left: "後左角", back_right: "後右角"};
const TIERS = ["", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"];
const RING = ["y0", "xL", "yL", "x0"];  // 伺服器給的牆段照這個順序接成一圈

const metres = (value) => String(Number(value.toFixed(2)));
const one = (value) => value.toFixed(1);
const signed = (value) => `${value < 0 ? "−" : value > 0 ? "+" : ""}${Math.abs(value).toFixed(1)}`;
const size = (row) => row.room_m.map(metres).join(" × ");
const tier = (row) => (row.pareto ? `第${TIERS[row.pareto.layer] ?? ` ${row.pareto.layer} `}梯隊` : "");
// 原因那一句夾著程式代號（英文加底線、牆面代號…）就不印：看的人用不上，只講沒算成。
const plain = (text) => (text && !/[A-Za-z]{2,}|[xy][0L]\b/.test(text) ? text.replace(/^(真牆重算沒算成|早反射提醒沒算成|早反射提醒讀不回|不可估|算不成)：/, "") : "");

function put(node, kids) {
  for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) node.append(kid);
  return node;
}
function set(node, attrs) {
  for (const [key, value] of Object.entries(attrs || {})) if (value !== null && value !== undefined && value !== false) node.setAttribute(key, value);
  return node;
}
const h = (tag, attrs, ...kids) => put(set(document.createElement(tag), attrs), kids);
const s = (tag, attrs, ...kids) => put(set(document.createElementNS(SVG, tag), attrs), kids);

// 差多少用畫面上印的兩個一位小數相減，看的人自己加減對得起來。
const gap = (now, before) => Math.round(Number(one(now)) * 10 - Number(one(before)) * 10) / 10;
function change(now, before) {
  const value = gap(now, before);
  if (value === 0) return h("span", {class: "soft"}, "沒變");
  return h("span", {class: value > 0 ? "up" : "down"}, `${value > 0 ? "變差" : "變好"} ${one(Math.abs(value))}`);
}

// 一間房換成「左右、離前牆」兩個座標（公尺）：前牆在上，左手邊是 0。
function layout(row, frontWall) {
  const {Lx, Ly} = row.placed.room_m, front = SIDES[row.placed.plan?.front_wall ?? frontWall] ? row.placed.plan?.front_wall ?? frontWall : "x0";
  const at = {x0: ([x, y]) => [y, x], xL: ([x, y]) => [Ly - y, Lx - x], y0: ([x, y]) => [Lx - x, y], yL: ([x, y]) => [x, Ly - y]}[front];
  const box = {y0: [[0, 0], [Lx, 0]], xL: [[Lx, 0], [Lx, Ly]], yL: [[Lx, Ly], [0, Ly]], x0: [[0, Ly], [0, 0]]};
  const ends = Object.fromEntries(RING.map((wall) => [wall, (row.placed.wall_segments?.[wall] ?? box[wall])]));
  const sides = SIDES[front], flat = front === "x0" || front === "xL";
  const [width, depth] = flat ? [Ly, Lx] : [Lx, Ly];
  const speakers = Object.values(row.placed.speakers || {}).map(({x, y}) => at([x, y])).sort((a, b) => a[0] - b[0]);
  const seat = row.placed.primary_m ? at(row.placed.primary_m) : null;
  const word = Object.fromEntries([...Object.entries(sides).map(([side, wall]) => [wall, WORDS[side]]), ["ceiling", "天花"], ["floor", "地板"]]);
  // 角有沒有切看相鄰兩面牆接不接得上：量多少也從那兩個端點量。
  const cuts = {};
  for (const end of ["front", "back"]) for (const side of ["left", "right"]) {
    const pair = [ends[sides[end]], ends[sides[side]]].map((wall) => wall.map(at));
    const near = pair[0].flatMap((a) => pair[1].map((b) => [Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1])]))
      .sort((a, b) => Math.hypot(...a) - Math.hypot(...b))[0];
    if (Math.hypot(...near) > 1e-6) cuts[`${end}_${side}`] = near;
  }
  return {at, ends, sides, flat, width, depth, speakers, seat, word, cuts};
}

function cutWords(cuts, amounts = false) {
  const names = Object.keys(cuts);
  if (!names.length) return "沒有切角";
  const groups = names.length === 4 ? [["四個角", names]]
    : ["front", "back"].flatMap((end) => {
      const mine = names.filter((name) => name.startsWith(end));
      return mine.length === 2 ? [[`${WORDS[end]}兩角`, mine]] : mine.map((name) => [CORNERS[name], [name]]);
    });
  const same = new Set(names.map((name) => cuts[name].map(metres).join("／"))).size === 1;
  const [wide, deep] = cuts[names[0]].map(metres);
  const much = amounts && same ? (wide === deep ? `，各 ${wide} m` : `，左右 ${wide}、前後 ${deep} m`) : "";
  return `${groups.map(([name]) => name).join("、")}切掉${much}`;
}

// 這塊材料是材料庫哪一扇門或窗（同 opening_elevation.js 的認法：內建的看名字，自己做的看分組）；不是就 null。
function openingName(material) {
  if (material?.kind === "mounted_on_wall") return openingName(material.wall);  // 貼了一層東西：看背後那一片
  const full = (item) => (item?.kind === "measured_impedance" ? {...item, points: item.points.map((point) => ({...point, imag_pa_s_m: point.imag_pa_s_m ?? 0}))} : item);
  const entry = [...libraryEntries("fixed"), ...libraryEntries("construction")].find((item) =>
    (zoneBuiltinIds.has(item.id) ? /[門窗]/.test(item.label) : item.placement?.group === "door_window")
    && fixedSurface(item) && sameMaterial(full(fixedSurface(item)), full(material)));
  return entry ? entry.label.replace(/（[^）]*）$/, "") : null;
}
// 門窗：早反射提醒單認過的那幾扇優先；沒有那一份（對照席）就照材料庫認。
function openings(row, where) {
  const zones = row.placed.surface_zones_by_wall || {}, named = (zone) => openingName(zone?.material);
  const listed = row.early_reflections?.openings?.map((item) => ({wall: item.room_wall, id: item.opening_id, u: item.u_m,
    name: named((zones[item.room_wall] || []).find((zone) => zone.id === item.opening_id))}));
  const found = listed?.length ? listed : Object.entries(zones).flatMap(([wall, items]) => items
    .filter((zone) => zone.area === "rectangle" && named(zone)).map((zone) => ({wall, id: zone.id, u: zone.u_m, name: named(zone)})));
  return found.filter((item) => where.word[item.wall]).map((item) => ({...item, name: `${where.word[item.wall]}${item.name ?? "門窗"}`,
    short: /窗/.test(item.name ?? "") ? "窗" : /門/.test(item.name ?? "") ? "門" : "門窗"}));
}

// 搬掉互相壓到的字：前面的先留，後面可以讓的（data-yield）壓到就拿掉；全名留在滑過的小字。量不到大小（藏著）時不動，露出來會重畫。
function declutter(svg) {
  const kept = [];
  for (const text of svg.querySelectorAll("text")) {
    const box = text.getBoundingClientRect();
    if (!box.width) continue;
    const hit = kept.some((other) => box.left < other.right && other.left < box.right && box.top < other.bottom && other.top < box.bottom);
    if (hit && text.dataset.yield !== undefined) text.remove(); else kept.push(box);
  }
}

/* 平面圖：前牆朝上；同一場每一間用同一個比例（clamp 到最大那一間放得下），右邊一欄寫數字。 */
const PLAN = {w: 330, h: 246, mid: 92, top: 18, wide: 138, deep: 188, scale: 27.5};
function plan(row, where, all, paths, frontWall) {
  const sizes = all.filter((item) => item.placed).map((item) => layout(item, frontWall));
  const k = Math.min(PLAN.scale, PLAN.wide / Math.max(...sizes.map((item) => item.width)), PLAN.deep / Math.max(...sizes.map((item) => item.depth)));
  const X = (v) => PLAN.mid + (v - where.width / 2) * k, Y = (v) => PLAN.top + v * k;
  const spot = (point) => { const [u, d] = where.at(point); return [X(u), Y(d)]; };
  const fix = (value) => value.toFixed(1), chain = (points) => points.map(([x, y]) => `${fix(x)},${fix(y)}`).join(" ");
  const line = (a, b, attrs) => s("line", {x1: fix(a[0]), y1: fix(a[1]), x2: fix(b[0]), y2: fix(b[1]), ...attrs});
  const say = (x, y, text, attrs) => s("text", {x: fix(x), y: fix(y), ...attrs}, text);
  const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
  const [l, w, height] = [where.depth, where.width, row.placed.room_m.Lz], [deep, wide] = where.flat ? ["長", "寬"] : ["寬", "長"];
  const svg = s("svg", {class: "plan", viewBox: `0 0 ${PLAN.w} ${PLAN.h}`, width: PLAN.w, height: PLAN.h, role: "img",
    "aria-label": `平面圖：${deep} ${metres(l)}、${wide} ${metres(w)}、高 ${metres(height)} 公尺，${cutWords(where.cuts)}`});
  svg.append(s("polygon", {class: "outline", points: chain(RING.flatMap((wall) => where.ends[wall].map(spot)))}),
    line(...where.ends[where.sides.front].map(spot), {class: "front-wall"}));
  const middle = X(w / 2), foot = Y(l) + 22, far = 182;
  const dim = (a, b) => s("g", {class: "dim"}, line(a, b), a[0] === b[0]
    ? [line([a[0] - 2.5, a[1]], [a[0] + 2.5, a[1]]), line([b[0] - 2.5, b[1]], [b[0] + 2.5, b[1]])]
    : [line([a[0], a[1] - 2.5], [a[0], a[1] + 2.5]), line([b[0], b[1] - 2.5], [b[0], b[1] + 2.5])]);
  svg.append(dim([far, Y(0)], [far, Y(l)]), say(far + 14, Y(l / 2), `${deep} ${metres(l)} m`, {class: "n big", "text-anchor": "middle", transform: `rotate(-90 ${far + 14} ${fix(Y(l / 2))})`}),
    dim([X(0), foot], [X(w), foot]), say(PLAN.mid, foot + 13, `${wide} ${metres(w)} m　高 ${metres(height)} m`, {class: "n big", "text-anchor": "middle"}),
    line([212, 14], [212, 234], {class: "split"}));
  // 門窗：沿自己那一面牆量，牆斜了就跟著斜。
  for (const item of openings(row, where)) {
    const wall = where.ends[item.wall], axis = item.wall === "y0" || item.wall === "yL" ? 0 : 1, long = wall[1][axis] - wall[0][axis];
    if (!long) continue;
    const along = (u) => { const part = Math.min(1, Math.max(0, (u - wall[0][axis]) / long));
      return spot(wall[0].map((value, i) => value + (wall[1][i] - value) * part)); };
    const [a, b] = item.u.map(along), side = item.wall === where.sides.left ? -1 : 1;
    const centre = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], level = item.wall === where.sides.front || item.wall === where.sides.back;
    const [tx, ty] = level ? [centre[0], centre[1] + (item.wall === where.sides.back ? 13 : -6)] : [centre[0] + (side < 0 ? -6 : 14), centre[1]];
    svg.append(s("g", {class: item.short === "窗" ? "window" : "door", "data-opening": item.id}, s("title", {}, item.name),
      line(a, b, {class: "hole"}), line(a, b, {class: "leaf"}),
      say(tx, ty, item.short, {class: "small", "text-anchor": "middle", "data-yield": "", transform: level ? null : `rotate(-90 ${fix(tx)} ${fix(ty)})`})));
  }
  if (!openings(row, where).some((item) => item.wall === where.sides.front)) svg.append(say(middle, PLAN.top - 6, "前牆", {class: "small", "text-anchor": "middle", "data-yield": ""}));
  const {speakers, seat} = where, depth = speakers.length ? mean(speakers.map((point) => point[1])) : null;
  if (depth !== null && seat) {
    const centre = X(mean(speakers.map((point) => point[0])));
    svg.append(dim([centre, Y(0) + 3], [centre, Y(depth)]), dim([X(speakers[0][0]), Y(depth)], [X(speakers.at(-1)[0]), Y(depth)]), dim([X(seat[0]), Y(depth)], [X(seat[0]), Y(seat[1]) - 5]));
  }
  // 要畫的早反射：打到門窗的 1 階（黃）、切角多送回的 1 階（紅虛線）。
  const firsts = (paths || []).filter((path) => path.order === 1), corner = (path) => Object.hasOwn(CORNERS, path.bounces[0].wall);
  const source = (path) => { const point = row.placed.speakers[path.speaker_id]; return point && [point.x, point.y]; };
  for (const path of firsts.filter((item) => source(item) && (item.hits_opening || corner(item)))) {
    const points = [source(path), path.bounces[0].point_m, row.placed.primary_m].map(spot);
    svg.append(s("polyline", {class: corner(path) ? "ray corner" : "ray", points: chain(points)}), s("circle", {class: corner(path) ? "ray-spot corner" : "ray-spot", cx: fix(points[1][0]), cy: fix(points[1][1]), r: 2.8}));
  }
  speakers.forEach((point, index) => {
    const left = speakers.length < 2 || index === 0;
    svg.append(s("rect", {class: "speaker", x: fix(X(point[0]) - 5), y: fix(Y(point[1]) - 4), width: 10, height: 8}),
      say(X(point[0]) + (left ? -8 : 8), Y(point[1]) + 4, left ? "左" : "右", {class: "small", "text-anchor": left ? "end" : "start", "data-yield": ""}));
  });
  if (seat) svg.append(s("circle", {class: "seat", cx: fix(X(seat[0])), cy: fix(Y(seat[1])), r: 5}), say(X(seat[0]), Y(seat[1]) + 17, "主位", {class: "small", "text-anchor": "middle", "data-yield": ""}));
  const notes = places(row, where).slice(1).map(([name, value]) => [`${name.replace("主位離喇叭", "離喇叭").replace("喇叭離前牆", "離前牆").replace("喇叭間距", "間距")} ${value}`, "n callout"]);
  const shown = paths ? [["1 階，打到門窗", "ray", firsts.some((path) => path.hits_opening)], ["切角多送回", "ray corner", firsts.some(corner)]].filter((item) => item[2]) : null;
  notes.forEach(([text, cls], index) => svg.append(say(222, 42 + index * 28, text, {class: cls})));
  const from = 42 + notes.length * 28 + 14;
  if (shown?.length) shown.forEach(([text, cls], index) => svg.append(line([222, from + index * 22 - 4], [234, from + index * 22 - 4], {class: cls}), say(238, from + index * 22, text, {class: "small"})));
  else svg.append(say(222, from, paths ? "沒有要提醒的 1 階" : cutWords(where.cuts), {class: "small"}));
  return svg;
}

// 喇叭與主位三個數字：離前牆、間距、主位離喇叭，全照那一間存檔的座標量。
function places(row, where) {
  const {speakers, seat} = where, depth = speakers.length ? speakers.reduce((sum, point) => sum + point[1], 0) / speakers.length : null;
  const m = (value) => (value === null ? "—" : `${value.toFixed(2)} m`);
  return [["房型長寬高", `${size(row)} m`], ["喇叭離前牆", m(depth)],
    ["喇叭間距", m(speakers.length === 2 ? Math.hypot(speakers[0][0] - speakers[1][0], speakers[0][1] - speakers[1][1]) : null)],
    ["主位離喇叭", m(depth === null || !seat ? null : seat[1] - depth)]];
}

/* 頻響：30–300 Hz 對數軸，每條線都對自己的平均。縱軸至少 −30…+20，線超出就放大到裝得下，不夾掉。 */
const LOW_HZ = 30, HIGH_HZ = 300, SHELL = "shell", REAL = "real";
function level(points) {
  const kept = (points || []).filter(([f, db]) => f >= LOW_HZ && f <= HIGH_HZ && Number.isFinite(db));
  if (kept.length < 2) return null;
  const mean = kept.reduce((sum, point) => sum + point[1], 0) / kept.length;
  return kept.map(([f, db]) => [f, db - mean]);
}
// lines 是空的（讀取中、讀不到）也畫同一個大小的空框，圖例那一行寫 empty：讀回來時下面的卡不跳位（#2004）。
function chart(box, lines, words, empty = "") {
  const w = Math.max(440, Math.floor(box.clientWidth || 640)), hgt = window.innerHeight >= 860 ? 204 : 176;
  box.dataset.drawn = String(w);
  const values = lines.flatMap((item) => item.points.map((point) => point[1]));
  const high = Math.max(20, Math.ceil(Math.max(...values) / 10) * 10), low = Math.min(-30, Math.floor(Math.min(...values) / 10) * 10);
  const left = 40, right = w - 16, top = 22, bottom = hgt - 38, step = high - low > 60 ? 20 : 10;
  const x = (f) => left + Math.log(f / LOW_HZ) / Math.log(HIGH_HZ / LOW_HZ) * (right - left), y = (v) => top + (high - v) / (high - low) * (bottom - top);
  const svg = s("svg", {viewBox: `0 0 ${w} ${hgt}`, width: w, height: hgt, role: "img", "aria-label": words});
  for (const [from, to, name] of [[30, 100, "超低頻"], [100, 250, "中低頻"]])
    svg.append(s("line", {class: "grid strong", x1: x(from) + 2, x2: x(to) - 2, y1: 17, y2: 17}), s("text", {x: (x(from) + x(to)) / 2, y: 12, "text-anchor": "middle"}, name));
  for (const f of [30, 50, 70, 100, 150, 200, 250, 300])
    svg.append(s("line", {class: "grid", x1: x(f), x2: x(f), y1: top, y2: bottom}), s("text", {x: x(f), y: bottom + 14, "text-anchor": "middle"}, f));
  for (let v = Math.ceil(low / step) * step; v <= high; v += step) {
    svg.append(s("line", {class: v ? "grid" : "grid strong", x1: left, x2: right, y1: y(v), y2: y(v)}));
    if (y(v) < bottom - 6) svg.append(s("text", {x: left - 6, y: y(v) + 4, "text-anchor": "end"}, `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v)}`));
  }
  svg.append(s("text", {x: left, y: hgt - 4}, "dB，對自己的平均"), s("text", {x: right, y: hgt - 4, "text-anchor": "end"}, "頻率（Hz）"));
  for (const item of lines) svg.append(s("polyline", {class: `curve ${item.key}`, "data-line": item.key, points: item.points.map(([f, v]) => `${x(f).toFixed(1)},${y(v).toFixed(1)}`).join(" ")}));
  const read = h("p", {class: "read num"});
  const key = lines.length ? lines.map((item) => h("span", {}, s("svg", {width: 28, height: 8, "aria-hidden": "true"}, s("line", {class: `curve ${item.key}`, x1: 0, x2: 28, y1: 4, y2: 4})), item.name))
    : h("span", {class: "soft"}, s("svg", {width: 28, height: 8, "aria-hidden": "true"}), empty);
  box.replaceChildren(svg, h("div", {class: "chart-foot"}, h("p", {class: "curve-key"}, key), read));
  if (!lines.length) return;
  const cursor = s("line", {class: "cursor", y1: top, y2: bottom, visibility: "hidden"});
  svg.append(cursor);
  svg.addEventListener("pointermove", (event) => {
    const edge = svg.getBoundingClientRect(), f = LOW_HZ * (HIGH_HZ / LOW_HZ) ** (((event.clientX - edge.left) / edge.width * w - left) / (right - left));
    const near = (points) => points.reduce((best, point) => (Math.abs(Math.log(point[0] / f)) < Math.abs(Math.log(best[0] / f)) ? point : best));
    const at = near(lines[0].points);
    set(cursor, {x1: x(at[0]), x2: x(at[0]), visibility: "visible"});
    read.textContent = `${Math.round(at[0])} Hz：${lines.map((item) => `${item.short} ${signed(near(item.points)[1])}`).join("、")} dB`;
  });
  svg.addEventListener("pointerleave", () => { cursor.setAttribute("visibility", "hidden"); read.textContent = ""; });
}
// 一張圖實際畫到的頻段（照畫出來的頻點，不照軸）；沒有點就是 null。
function band(points) {
  const hz = points.map(([f]) => f);
  return hz.length ? `${Math.round(Math.min(...hz))}–${Math.round(Math.max(...hz))} Hz` : null;
}

const STATES = {failed: "沒算成", unassessed: "不可估", pending: "還沒算"};
function walls(row) {
  const real = row.real_walls, scored = real?.state === "scored" && real.axes, final = !row.roles;
  const word = scored ? "" : real ? STATES[real.state] ?? "沒算成" : "沒算";
  const reason = !real ? (final ? "這一間沒有換回真實原牆重新算" : "沒進決賽，沒有換回真實原牆重新算")
    : scored ? "" : `換回真實原牆${word}，照樣留在決賽${plain(real.reason) ? `：${plain(real.reason)}` : ""}`;
  return [h("table", {class: "vs"}, h("thead", {}, h("tr", {}, h("th"), ["0.1 空殼", "真實原牆", "差多少"].map((text) => h("th", {class: "n"}, text)))),
    h("tbody", {}, AXES.map(([key, name, range]) => h("tr", {}, h("td", {}, name, " ", h("span", {class: "k"}, range)),
      h("td", {class: "n old"}, row.axes ? one(row.axes[key]) : "—"), h("td", {class: "n"}, scored ? h("b", {}, one(real.axes[key])) : h("span", {class: "soft"}, word)),
      h("td", {class: "n"}, scored && row.axes ? change(real.axes[key], row.axes[key]) : ""))))),
    reason ? h("p", {class: "why"}, reason) : null];
}

function early(row, where) {
  const digest = row.early_reflections;
  if (!digest) return [h("p", {class: "empty"}, "這一場沒有早反射提醒")];
  if (digest.state !== "done") return [h("p", {class: "empty"}, `早反射提醒${digest.state === "pending" ? "還沒算" : "沒算成"}${plain(digest.reason) ? `：${plain(digest.reason)}` : ""}`)];
  const paths = row.reflections, doors = openings(row, where), who = {left: "左", right: "右"};
  const less = (path) => `晚 ${one(path.delay_ms)} ms（低 ${one(Math.abs(path.geometric_level_db))} dB）`;
  const rows = doors.map((door) => {
    if (!paths) return h("div", {class: "hit"}, h("b", {}, door.name), h("div", {}, paths === undefined ? "讀取中" : "逐條反射讀不到"));
    const mine = paths.filter((path) => path.bounces.some((bounce) => bounce.room_wall === door.wall && bounce.opening_id === door.id)).sort((a, b) => a.delay_ms - b.delay_ms);
    const first = mine.filter((path) => path.order === 1), rest = mine.length - first.length;
    const say = first.map((path) => `${who[path.speaker_role]}喇叭${less(path)}`).join("、");
    const more = rest ? `${say ? "；另有 " : ""}2 階 ${rest} 條${say ? "" : `，最早${less(mine[0])}`}` : "";
    return h("div", {class: "hit"}, h("b", {}, door.name), h("div", {class: "num"}, mine.length ? say + more : "沒有打到"));
  });
  const both = digest.ceiling?.both, extra = digest.corners?.extra_first_order ?? [], cut = digest.corners?.cut_walls ?? [];
  const cloud = !digest.ceiling?.spots?.length ? "時間窗內沒有天花的 1 階反射" : !both ? "只有一支喇叭有天花的 1 階反射"
    : `2 × 2 m 一片${both.one_cloud_covers ? "蓋得住" : "蓋不住"}兩支喇叭，要左右 ${metres(both.width_m)} × 前後 ${metres(both.depth_m)} m，中心離前牆 ${metres(where.at(both.center_m)[1])} m${both.fits_ceiling ? "" : "；這麼大的天花放不下"}`;
  const corner = !cut.length ? "這間沒有切角" : extra.length
    ? `${cutWords(where.cuts)}，多送回 ${extra.length} 條：${extra.map((item) => `${CORNERS[item.wall]}→${who[item.speaker_role]}喇叭${less(item)}`).join("、")}` : `${cutWords(where.cuts)}，沒有多送回反射`;
  const unknown = (digest.unrecognized_zones ?? []).map((name) => {
    const at = name.indexOf(":"), wall = name.slice(0, at), zone = (row.placed.surface_zones_by_wall?.[wall] || []).find((item) => item.id === name.slice(at + 1));
    return `${where.word[wall] ?? "牆上"}${zone?.u_m ? `寬 ${metres(zone.u_m[1] - zone.u_m[0])} × 高 ${metres(zone.v_m[1] - zone.v_m[0])} m ` : ""}那一塊`;
  });
  return [h("div", {class: "hits"}, rows.length ? rows : h("p", {class: "empty"}, "這間沒有認得出的門窗")),
    h("dl", {class: "reminders"}, h("dt", {}, "天雲"), h("dd", {}, cloud), h("dt", {}, "切角"), h("dd", {class: extra.length ? "warn" : null}, corner),
      unknown.length ? [h("dt", {}, "認不出"), h("dd", {class: "warn"}, `${unknown.join("、")}看不出是不是門窗，先當一般牆算`)] : null)];
}

const NEARBY = {illegal: "這樣擺放不下，沒算", unassessed: "不可估", failed: "沒算成", pending: "還沒算"};
function nearby(row) {
  const data = row.nearby_placements;
  if (!data) return [h("p", {class: "empty"}, "這一場沒有附近擺位")];
  if (!data.points?.length) return [h("p", {class: "empty"}, `附近擺位${data.state === "pending" ? "還沒算" : "沒算成"}${plain(data.reason) ? `：${plain(data.reason)}` : ""}`)];
  const base = data.baseline, scored = data.points.filter((point) => point.state === "scored"), axis = (point, key) => point[`axis_${key}`];
  const rows = data.points.map((point) => h("tr", {}, h("td", {}, point.label, h("small", {}, `${point.offset_m > 0 ? "+" : "−"}${Math.round(Math.abs(point.offset_m) * 100)} 公分${point.outside_search ? "，超出搜尋範圍" : ""}`)),
    point.state === "scored" ? AXES.map(([key]) => h("td", {class: "n"}, one(axis(point, key)), base ? h("small", {}, change(axis(point, key), base[key])) : null))
      : h("td", {class: "n soft", colspan: 3}, NEARBY[point.state] ?? "沒算成")));
  const worst = ([key]) => { const most = Math.max(...scored.map((point) => gap(axis(point, key), base[key])));
    return h("td", {class: "n"}, most > 0 ? h("span", {class: "up"}, one(most)) : h("span", {class: "soft"}, "沒有變差")); };
  return [h("table", {class: "vs nearby-tbl"}, h("thead", {}, h("tr", {}, h("th", {}, "挪哪裡"), AXES.map(([, name]) => h("th", {class: "n"}, name)))),
    h("tbody", {}, h("tr", {class: "old"}, h("td", {}, "原擺位"), base ? AXES.map(([key]) => h("td", {class: "n"}, one(base[key]))) : h("td", {class: "n soft", colspan: 3}, "真實原牆沒算成，比不出差多少")), rows,
      base && scored.length ? h("tr", {class: "worst"}, h("td", {}, scored.length === data.points.length ? "三組裡最多變差" : `算得出的 ${scored.length} 組裡最多變差`), AXES.map(worst)) : null))];
}

let current = null, rays = false, watcher = null;  // current＝{row, title, all, front, parts}
const card = (id, title, note, side, ...kids) => h("section", {class: "card", id}, h("div", {class: "head"}, h("h2", {}, title), note ? h("small", {}, note) : null, h("span", {class: "sp"}), side), ...kids);
const only = (text) => h("span", {class: "only"}, text);

function drawPlan() {
  const {row, where, all, front, parts} = current;
  if (parts.tick) parts.tick.disabled = !row.reflections;
  const svg = plan(row, where, all, rays && row.reflections ? row.reflections : null, front);
  parts.plan.replaceChildren(svg);
  declutter(svg);
}
const BASIS = "分貝 各線對自己的平均";
function drawChart() {
  const {row, parts} = current;
  // 曲線還在路上：只說讀取中（#2004：之前對照表有真牆數字、角標卻先寫「只畫 0.1 空殼」），框與圖例照畫好的大小先佔著。
  if (!row.curves && !row.unread) {
    parts.chart.setAttribute("aria-busy", "true");
    parts.say.textContent = "讀取曲線中";
    parts.meta.textContent = `主位，兩支一起 · 頻段 讀取中 · 牆況 讀取中 · ${BASIS}`;
    chart(parts.chart, [], "主位低頻頻響：讀取曲線中", "讀取曲線中");
    return;
  }
  parts.chart.removeAttribute("aria-busy");
  const shell = level(row.together?.main), real = level(row.real_together?.main);
  const lines = [shell && {key: SHELL, points: shell, name: "統一 0.1 空殼", short: "空殼"}, real && {key: REAL, points: real, name: "換回真實原牆＋門窗", short: "真牆"}].filter(Boolean);
  // 角標與圖的說明照真的畫得出來的線寫（審查 r1 第 5 條：兩條都沒有時之前照評分狀態寫「只畫 0.1 空殼」）。
  parts.say.textContent = row.unread ? "讀取失敗" : shell && real ? "虛線 0.1 空殼 · 實線真實原牆"
    : shell ? (row.real_walls?.state === "scored" ? "真實原牆那條讀不到，只畫 0.1 空殼" : "只畫 0.1 空殼")
    : real ? "0.1 空殼那條讀不到，只畫真實原牆" : "沒有可畫的曲線";
  const walls = shell && real ? "0.1 空殼＋真實原牆" : shell ? "只有 0.1 空殼" : real ? "只有真實原牆" : "未提供";
  parts.meta.textContent = `主位，兩支一起 · 頻段 ${band(lines.flatMap((item) => item.points)) ?? "未提供"} · 牆況 ${walls} · ${BASIS}`;
  chart(parts.chart, lines, shell && real ? "主位低頻頻響：虛線是 0.1 空殼，實線是真實原牆" : shell ? "主位低頻頻響：只有 0.1 空殼"
    : real ? "主位低頻頻響：只有真實原牆" : "主位低頻頻響：讀不到",
    "這一間的頻響讀不到");
}

// 曲線與逐條反射晚到：只重畫用到它們的三塊，別的不動（勾選、捲動位置都還在）。
function arrived(row) {
  if (current?.row !== row || !current.parts) return;
  drawPlan(); drawChart();
  current.parts.early?.replaceChildren(...early(row, current.where));
}

function render(box, row, {title, all, front}) {
  watcher?.disconnect();
  current = {row, all, front, parts: null};
  box.hidden = false;
  if (!row.placed) { box.replaceChildren(h("div", {class: "head detail-head"}, h("h2", {class: "detail-title"}, title)), h("p", {class: "empty"}, /尚未|還沒/.test(row.problem || "") ? "這一間還在細算" : plain(row.problem) || "這一間讀不回")); return; }
  const where = layout(row, front), final = !row.roles;
  const tick = final ? h("input", {type: "checkbox", id: "room-search-rays"}) : null;
  const parts = {plan: h("div", {id: "room-search-plan"}), chart: h("div", {class: "chart", id: "room-search-chart"}), say: only(""), tick,
    meta: h("p", {class: "chart-meta"}),
    early: final ? h("div", {class: "early"}) : null};
  Object.assign(current, {where, parts});
  if (tick) { tick.checked = rays; tick.addEventListener("change", () => { rays = tick.checked; drawPlan(); }); }
  box.replaceChildren(h("div", {class: "head detail-head"}, h("h2", {class: "detail-title"}, title), h("span", {class: "num"}, `${size(row)} m`), h("small", {}, cutWords(where.cuts, true))),
    h("div", {class: "first"}, h("div", {class: "s1-top"},
      card("room-search-part-plan", "房間形狀與擺位", null, tick ? h("label", {class: "tick"}, tick, "畫早反射") : null, parts.plan),
      card("room-search-part-walls", "換回真實原牆對照", null, only(final ? "只對照，不淘汰" : "沒進決賽"), walls(row),
        h("div", {class: "place-specs num"}, places(row, where).map(([name, value]) => h("div", {}, h("span", {class: "k"}, name), h("b", {}, value)))))),
    card("room-search-part-chart", "空殼和原牆對照", null, parts.say, parts.meta, parts.chart)),
    final ? h("div", {class: "second"}, card("room-search-part-early", "1–2 階早反射", "比直達聲晚 20 ms 以內，只算距離", only("只提醒，不淘汰"), parts.early),
      card("room-search-part-nearby", "附近 3 組擺位", "真實原牆算的", only("只提醒，不淘汰"), nearby(row)))
      : h("p", {class: "empty"}, "附近擺位和早反射提醒，只有決賽那幾間才有"));
  parts.early?.append(...early(row, where));
  drawPlan(); drawChart();
  if (typeof ResizeObserver !== "function") return;
  // 欄寬變了、或藏著的這一塊露出來了：照新的寬重畫（差不到 2 點不動，免得自己撐自己）。
  watcher = new ResizeObserver(() => {
    const now = Math.floor(parts.chart.clientWidth);
    if (now && Math.abs(now - Number(parts.chart.dataset.seen || 0)) >= 2) { parts.chart.dataset.seen = String(now); drawPlan(); drawChart(); }
  });
  watcher.observe(parts.chart);
}
function clear(box) { watcher?.disconnect(); current = null; box.hidden = true; box.replaceChildren(); }

// ---- 左邊清單 ----
let sort = {by: "order", up: true};
function rows(body, finals, others, front, pick) {
  const all = [...finals.map((row, index) => ({row, index, other: false})), ...others.map((row, index) => ({row, index, other: true}))];
  const known = all.filter((item) => item.row.axes), value = (item) => item.row.axes[sort.by];
  const best = Object.fromEntries(AXES.map(([key]) => [key, Math.min(...known.map((item) => item.row.axes[key]))]));
  const top = Object.fromEntries(AXES.map(([key]) => [key, Math.max(...known.map((item) => item.row.axes[key]), 1e-9)]));
  const order = new Map(all.map((item, index) => [item, index]));
  // 印出來跟最低那一格一樣、原始值卻較高（沒標綠）的那幾欄（#2004）：綠線照舊標原始值最低，滑過去與表下面寫明。
  const ties = AXES.filter(([key]) => known.some((item) => item.row.axes[key] !== best[key] && one(item.row.axes[key]) === one(best[key]))).map(([key]) => key);
  // 沒有三項的那幾列不管怎麼排都放最後；同分照決賽順序。
  const listed = sort.by === "order" ? (sort.up ? all : [...all].reverse())
    : [...known.sort((a, b) => (value(a) - value(b)) * (sort.up ? 1 : -1) || order.get(a) - order.get(b)), ...all.filter((item) => !item.row.axes)];
  body.replaceChildren(...listed.map(({row, index, other}) => {
    const cut = row.placed ? cutWords(layout(row, front).cuts) : "";
    const words = [h("span", {class: "pick-top"}, h("span", {class: other ? "tag" : "tag final"}, other ? row.roles[0] ?? "對照" : `決賽 ${index + 1}`), h("span", {class: "num"}, row.room_m ? size(row) : /尚未|還沒/.test(row.problem || "") ? "還沒算好" : "讀不回")),
      h("small", {}, [other ? "沒進決賽" : tier(row), cut === "沒有切角" ? "" : cut].filter(Boolean).join("，"))];
    const attrs = {class: "pick", "data-index": index, "data-other": other ? "" : null, "aria-pressed": "false"};
    // 對照席不能帶到 02，不跟決賽那幾顆按鈕混在一起算；鍵盤一樣按得到。
    const press = other ? h("span", {...attrs, role: "button", tabindex: 0}, words) : h("button", {...attrs, type: "button"}, words);
    const line = h("tr", {"data-trial": row.trial}, h("td", {}, press), AXES.map(([key]) => {
      if (!row.axes) return h("td", {class: "n soft"}, "—");
      const now = row.axes[key];
      const lowest = now === best[key], name = AXES.find((axis) => axis[0] === key)[1];
      return h("td", {class: lowest ? "n num best" : "n num", title: lowest ? (ties.includes(key) ? `${name}：${TIE}` : `${name}：目前清單最低`) : null},
        h("b", {}, one(now)), h("i", {style: `width:${Math.round(now / top[key] * 100)}%`}));
    }));
    line.addEventListener("click", () => pick(index, other));
    if (other) press.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); pick(index, other); } });
    return line;
  }));
  for (const button of body.closest("table").querySelectorAll("[data-sort]")) {
    const on = button.dataset.sort === sort.by, name = AXES.find(([key]) => key === button.dataset.sort);
    button.closest("th").setAttribute("aria-sort", on ? (sort.up ? "ascending" : "descending") : "none");
    if (name) button.replaceChildren(`${name[1]}${on ? (sort.up ? " ▲" : " ▼") : ""}`, h("small", {}, name[2]));
  }
  return ties;
}
const TIE = "依原始數值比較，顯示值相同";
const tieWords = (ties) => (ties.length ? `${ties.map((key) => AXES.find((axis) => axis[0] === key)[1]).join("、")}的綠線${TIE}` : "");
const sortBy = (by) => { sort = {by, up: sort.by === by ? !sort.up : true}; };

return {render, arrived, clear, rows, sortBy, tieWords};
})();

// ---- 開跑、跟著那一場、採用 ----
(() => {
const byId = (id) => document.getElementById(id);
const POLL_MS = 5000;
const IDLE_MS = 30000;  // 沒在搜時隔多久看一次有沒有別處開的新一場（別的分頁、後台）
const RUNNING = new Set(["starting", "searching", "finishing", "stopping"]);
let defaults = null;   // 進階參數清單：題數預設、每題約幾分鐘
let job = null;        // 這一份方案最新的那一場搜房型（伺服器的工作）
let rooms = null;      // /rooms 的回覆
let chosen = 0;        // 選中第幾間（rooms.rooms 的索引；-1＝搜完後自己改了表單，不選任何一間）
let aside = null;      // 看著沒進決賽的哪一間（rooms.others 的索引）；這時 chosen 是 -1，不能帶到 02
let pickedTrial = null;  // 選著的那一間是第幾題：細算中清單會重排，照題號找回同一間
let shown = null;      // 圖上現在畫的那一間（null＝照表單）
let shownLabel = "";   // 那一間叫什麼：「目前第一名」或「第 N 間」
let bestPlan = null;   // 那一間的平面、側面圖（/api/plan 照那一間排的；null＝照表單那一份）
let planFor = null;    // 最近一次問的是哪一間、帶哪一組家具（同一份不重問）
let planRoom = null;   // bestPlan 畫的是哪一間（只換了家具時舊圖先留著）
let planWaiting = false;  // 只換了家具、新圖還在路上：先不重畫（拖過去的那件不彈回舊位置）
let timer = null;
let budgetTyped = false;
let drawnFor = null;   // 清單畫給哪一場、哪一組名次（同一份不重畫，免得點選被洗掉）
let unread = false;    // 剛從列著清單的那一場換到另一場、新的清單還沒讀到：下一步先停用，免得以為還會帶走剛才選的那一間（#1998）

const savedName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");
const fixedRoom = () => !Object.keys(window.roomRanges?.() || {}).length
  && !Object.keys(window.planRanges?.() || {}).length;
const metres = (value) => String(Number(value.toFixed(2)));
const close = (a, b) => Math.abs(Number(a) - Number(b)) < 1e-9;
function samePlan(a, b) {
  if (!a && !b) return true;
  if (!a || !b || a.front_wall !== b.front_wall) return false;
  return ["left", "right"].every((side) => ["front_inset_m", "back_inset_m"].every((key) => close(a[side]?.[key], b[side]?.[key])))
    && ["front_left", "front_right", "back_left", "back_right"].every((corner) =>
      ["along_end_m", "along_side_m"].every((key) => close(a[corner]?.[key], b[corner]?.[key])));
}

async function loadDefaults() {
  if (defaults) return defaults;
  try {
    const reply = await fetch("/api/params", {cache: "no-store"});
    const data = await reply.json();
    defaults = Object.fromEntries((data.params || []).map((param) => [param.key, param.default]));
  } catch { defaults = {}; }
  return defaults;
}

function eta(trials) {
  const per = Number(defaults?.["room_search.minutes_per_trial"]);
  if (!Number.isFinite(per) || per <= 0 || !Number.isFinite(trials) || trials < 1) return "";
  const minutes = per * trials;
  if (minutes < 90) return `約 ${Math.max(5, Math.round(minutes / 5) * 5)} 分鐘`;
  return `約 ${Math.round(minutes / 60)} 小時`;
}

// 三項並排的那一場（#1966 起）才用新清單與細節；舊的單一總分存檔照舊列主位低頻起伏。
const threeAxis = () => Boolean(rooms?.three_axis ?? rooms?.rooms?.some((row) => row.axes));
// 三項並排那一場細算第一間還沒出來：清單先不露，圖照舊跟著目前第一名。
const finals = () => (threeAxis() && running() && !rooms.rooms.some((row) => row.placed) ? [] : rooms?.rooms || []);
const picked = () => (aside === null ? rooms?.rooms?.[chosen] : rooms?.others?.[aside]) ?? null;

function running() {
  return Boolean(job && RUNNING.has(job.state));
}

// 搜尋中頁底那一行與進度條（0～1）：搜的時候是已算幾題、跑了多久、約剩多久；最後細算時是細算到第幾間。
function runningWords() {
  const ran = Number.isFinite(rooms?.elapsed_s) ? ` · 跑了 ${window.durationWords(rooms.elapsed_s)}` : "";
  if (job.state === "stopping") return {text: "停止中", part: null};
  if (job.state === "finishing") {
    const refine = rooms?.refine;
    if (!refine?.total) return {text: `細算前幾間中${ran}`, part: null};
    return {text: `細算 ${refine.done}／${refine.total} 間${ran}`, part: refine.done / refine.total};
  }
  if (!rooms) return {text: "搜房型中", part: null};
  const done = rooms.finished ?? 0, budget = rooms.budget;
  const left = Number.isFinite(rooms.remaining_s) && done < budget ? ` · 約剩 ${window.durationWords(rooms.remaining_s)}` : "";
  return {text: `已算 ${done}／${budget} 題${ran}${left}`, part: budget ? Math.min(1, done / budget) : 0};
}

// 三邊都固定時橘鈕要算的那一間（表單現在的長寬高）：寫在橘鈕旁邊，看得出算的不是清單裡看著的那一間（#2004）。
function formSize() {
  const sides = ["Lx", "Ly", "Lz"].map((key) => Number(byId(`room-${key}`)?.value));
  return sides.every((value) => Number.isFinite(value) && value > 0) ? `要算 ${sides.map(metres).join(" × ")} m` : "";
}

// 頁底那一組：固定房＝「計算目前設定」、旁邊寫要算的尺寸、不寫題數；範圍＝最多幾題、約多久、橘鈕；搜尋中＝進度條與停止。
// 檢視中哪一間跟「用第 N 間到 02」分開寫；看著對照席時只供比較、不能帶到 02（#2004）。
function renderGo() {
  const fixed = fixedRoom(), go = byId("room-search"), budget = byId("room-search-budget");
  if (!go) return;
  if (!budgetTyped && defaults && budget.value === "") budget.value = defaults["room_search.budget"] ?? "";
  byId("room-search-budget-box").hidden = fixed || running();
  byId("room-search-stop").hidden = !running() || !job.actions?.stop;
  go.hidden = running();
  go.textContent = fixed ? "計算目前設定" : "確認，開始搜房型";
  const words = running() ? runningWords() : null, bar = byId("room-search-progress");
  bar.hidden = words?.part === null || words?.part === undefined;
  if (!bar.hidden) bar.style.setProperty("--p", String(words.part));
  const line = byId("room-search-eta");
  line.textContent = words ? words.text : fixed ? formSize() : eta(Number(budget.value));
  line.dataset.kind = !words && fixed ? "size" : "";  // 自訂房沒有橘鈕，要算的尺寸也不寫（app.css）
  line.title = words && job.state === "searching"
    ? "約剩多久照這一場每題實際平均花的時間估，是搜到題數上限的時間；分數一直沒進步會提早停，搜完還要細算前幾間"
    : !words && !fixed && line.textContent ? "依單張顯卡估計，含最後細算；房間越大越久，改用處理器會明顯更慢" : "";
  const link = byId("to-step-02"), row = rooms?.rooms?.[chosen], other = aside === null ? null : rooms?.others?.[aside];
  link.textContent = other ? "只供比較" : row && row.placed ? `用第 ${chosen + 1} 間到 02` : "下一步";
  const viewing = byId("room-search-viewing");
  if (viewing) {
    viewing.textContent = unread || !finals().length ? "" : other ? `檢視中・${other.roles?.[0] ?? "對照"}`
      : row ? `檢視中・${threeAxis() ? "決賽" : ""}第 ${chosen + 1} 間` : "";
    viewing.hidden = !viewing.textContent;
  }
  if (aside !== null || unread) link.setAttribute("aria-disabled", "true"); else link.removeAttribute("aria-disabled");
  byId("room-search-startup").hidden = fixed;
  const startup = defaults?.["room_search.n_startup_trials"];
  if (Number.isInteger(startup)) for (const node of document.querySelectorAll("[data-startup]")) node.textContent = String(startup);
}

// ---- 搜房型結果 ----

const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

// 一張 20–200 Hz 的線圖：lines＝[{points, stroke, dash, width}]；band＝{upper, lower} 畫成一條淡帶（04 低頻那一種座位範圍）。
// legend＝[[名字, 顏色, 虛線?]]，顏色給 null 就是淡帶那一格。
function plot(box, lines, label, legend, band = null) {
  box.replaceChildren();
  const W = 480, H = 190, L = 34, R = 14, T = 10, B = 24;
  const lo = Math.log10(20), hi = Math.log10(200);
  const x = (f) => L + (Math.log10(f) - lo) / (hi - lo) * (W - L - R);
  const kept = lines.map((line) => ({...line, points: line.points.filter(([f, db]) => f >= 20 && f <= 200 && Number.isFinite(db))}));
  const edges = band ? [band.upper, band.lower].map((edge) => edge.filter(([f, db]) => f >= 20 && f <= 200 && Number.isFinite(db))) : [];
  const values = [...kept, ...edges.map((points) => ({points}))].flatMap((line) => line.points.map((p) => p[1]));
  if (!values.length) return;
  const top = Math.ceil(Math.max(...values) / 5) * 5, bottom = Math.floor(Math.min(...values) / 5) * 5;
  const span = Math.max(5, top - bottom);
  const y = (db) => T + (top - db) / span * (H - T - B);
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", label);
  const add = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
  };
  const grid = css("--line", "#4d5056"), faint = css("--faint", "#a3a7ae"), soft = css("--soft", "#c4c7cb");
  for (const f of [20, 50, 100, 200]) {
    add("line", {x1: x(f), x2: x(f), y1: T, y2: H - B, stroke: grid});
    add("text", {x: x(f), y: H - 8, "font-size": 11, fill: faint, "text-anchor": "middle"}, `${f}`);
  }
  for (let db = bottom; db <= top; db += span > 20 ? 10 : 5) {
    add("line", {x1: L, x2: W - R, y1: y(db), y2: y(db), stroke: grid});
    add("text", {x: L - 6, y: y(db) + 4, "font-size": 11, fill: faint, "text-anchor": "end"}, `${db}`);
  }
  if (edges.length === 2 && edges[0].length > 1) {
    // 淡帶：上緣由低到高、下緣倒回來接成一塊；上下緣各一條細淡線（同 04 低頻：rgba(196,199,203,.18) 底、0.6 線）。
    const xy = ([f, db]) => `${x(f).toFixed(1)},${y(db).toFixed(1)}`;
    add("polygon", {points: [...edges[0].map(xy), ...[...edges[1]].reverse().map(xy)].join(" "), fill: BAND_FILL, stroke: "none", class: "band"});
    for (const edge of edges) add("polyline", {points: edge.map(xy).join(" "), fill: "none", stroke: soft, "stroke-width": 0.6});
  }
  for (const line of kept) {
    add("polyline", {points: line.points.map(([f, db]) => `${x(f).toFixed(1)},${y(db).toFixed(1)}`).join(" "), fill: "none",
      stroke: line.stroke, "stroke-width": line.width ?? 1.4, "stroke-dasharray": line.dash ?? "none"});
  }
  const key = document.createElement("p");
  key.className = "chart-legend";
  for (const [name, stroke, dash] of legend) {
    const item = document.createElement("span"), mark = document.createElement("i");
    if (stroke) mark.style.borderTopColor = stroke;
    else mark.className = "band";
    if (dash) mark.style.borderTopStyle = "dashed";
    item.append(mark, name);
    key.append(item);
  }
  box.append(svg, key);
}

// 主位頻響：左聲道白實線、右聲道灰虛線（橘色只給大步驟鈕）。
function mainChart(box, curves) {
  const ink = css("--ink", "#e4e5e7"), faint = css("--faint", "#a3a7ae");
  const lines = (curves || []).map((curve, index) => ({points: curve.points, stroke: index ? faint : ink, dash: index ? "5 4" : "none", width: 1.6}));
  plot(box, lines, "主位頻響 20 到 200 Hz", [["左聲道", ink, false], ["右聲道", faint, true]]);
}

// 兩支一起：主位一條白線，主位與周圍 6 點每個頻點的最高、最低圍成一條淡帶（04 低頻那一種；老闆 12-05：六條全畫沒意思）。
const BAND_FILL = "rgba(196,199,203,.18)";
function spreadChart(box, together) {
  box.replaceChildren();
  if (!together?.main?.length) return;
  const levels = new Map(together.main.map(([f, db]) => [f, [db]]));
  for (const seat of together.seats || []) for (const [f, db] of seat.points) levels.get(f)?.push(db);
  const rows = [...levels].sort((a, b) => a[0] - b[0]);
  const band = {upper: rows.map(([f, all]) => [f, Math.max(...all)]), lower: rows.map(([f, all]) => [f, Math.min(...all)])};
  const ink = css("--ink", "#e4e5e7");
  plot(box, [{points: together.main, stroke: ink, width: 1.6}], "兩支一起：主位與周圍 6 點的範圍，20 到 200 Hz",
    [["主位", ink, false], ["周圍 6 點範圍", null, false]], band);
}

// 搜完選中那一間：只畫兩支一起那一張（主位白線＋周圍 6 點淡帶）；左右聲道那張重複了，拿掉（老闆 12-05）。
// 搜的時候那兩張（room-search-live）照老闆 12-05 02:13 點頭的樣子不動。
function chart(row) {
  byId("room-search-seats").replaceChildren();
  seatsHead(row);
  if (!row.curves) return;
  spreadChart(byId("room-search-seats"), row.together);
}
// 下面那張的圖名（#2004）：跟上面那張不是同一套刻度——頻段照畫出來的頻點寫；三項並排那一場搜的時候六面統一 0.1 空殼，
// 這張畫的就是那一份；舊存檔沒寫牆況就寫未提供。聲級是相對能量換的 dB，回覆裡沒有基準。
function seatsHead(row) {
  const head = byId("room-search-seats-head");
  if (!head) return;
  const hz = (row?.together?.main || []).filter(([f, db]) => f >= 20 && f <= 200 && Number.isFinite(db)).map(([f]) => f);
  const facts = !row?.placed ? [] : !row.curves ? [row.unread ? "讀取失敗" : "讀取曲線中"] : !hz.length ? ["這一間沒有座位範圍的資料"]
    : [`頻段 ${Math.round(Math.min(...hz))}–${Math.round(Math.max(...hz))} Hz`, `牆況 ${threeAxis() ? "0.1 空殼" : "未提供"}`, "分貝 相對聲級，基準未提供"];
  const title = document.createElement("b");
  title.textContent = "主位和周圍座位範圍";
  head.replaceChildren(title, ...["主位一條線、淡帶是周圍 6 點的上下範圍", ...facts].map((text) => {
    const part = document.createElement("span");
    part.textContent = text;
    return part;
  }));
}

let adoptSeq = 0;  // 採用請求的序號：送出後若方案、工作或選中的候選換了，晚到回覆一律丟掉。
let curveSeq = 0;  // 曲線請求的序號（每一次讀都記在那一間 row.curveAsk）：同一間點兩次，晚到的舊回覆不蓋新的（審查 r1 第 3 條）
let curveNote = null;  // 下方提示裡「哪一間的頻響讀不到」那一句：換房、重讀時只收這一句，別處寫的提示不動（審查 r1 第 4 條）
function clearCurveNote() {
  const note = byId("room-search-note");
  if (curveNote !== null && note?.textContent === curveNote) note.textContent = "";
  curveNote = null;
}
function markPicked() {
  for (const button of byId("room-search-list").querySelectorAll("[data-index]")) {
    const on = button.dataset.other === undefined ? aside === null && Number(button.dataset.index) === chosen : Number(button.dataset.index) === aside;
    button.setAttribute("aria-pressed", String(on));
    button.closest("tr")?.setAttribute("aria-selected", String(on));
  }
}
async function choose(index, other = false) {
  if (!(other ? rooms?.others : rooms?.rooms)?.[index]) return;  // 那一場已經換掉了：晚到的一按不算
  adoptSeq += 1;
  chosen = other ? -1 : index;
  aside = other ? index : null;
  byId("room-search-result").hidden = false;
  const row = picked(), three = threeAxis(), called = other ? "沒進決賽的一間" : three ? `決賽第 ${index + 1} 間` : `第 ${index + 1} 間`;
  pickedTrial = row.trial;
  if (!row.curves) row.unread = false;  // 上次讀不到、這次重讀：讀的時候寫讀取中，讀到了不再掛著「讀取失敗」
  clearCurveNote();
  markPicked();
  renderGo();  // 頁底「檢視中…」「用第 N 間到 02」當下就換成這一間，不等曲線回來（審查 r1 第 1 條：按下去送的是新選的）
  const pick = byId("room-search-pick");
  pick.replaceChildren();
  if (three) window.roomSearchDetail.render(byId("room-search-detail"), row, {title: called, front: rooms.front_wall, all: [...rooms.rooms, ...(rooms.others || [])]});
  if (!row.placed) {
    if (!three) pick.textContent = `第 ${index + 1} 間：${row.problem || "讀不回"}`;
    show(null);  // 讀不回的那一間沒有圖可換：回到表單那一間，不留上一間的（審查 #1680）
    byId("room-search-seats").replaceChildren();
    seatsHead(row);
  } else {
    const [l, w, h] = row.room_m;
    const name = document.createElement("b");
    name.textContent = `${other ? called : `第 ${index + 1} 間`} · ${metres(l)} × ${metres(w)} × ${metres(h)} m`;
    const facts = document.createElement("span");
    facts.textContent = `主位離前牆 ${metres(row.seat_from_front_m)} m${three ? "" : `　低頻起伏 ${row.principal_db.toFixed(1)} dB`}`;
    pick.append(name, facts);
    show(row.placed, other ? "搜出來、沒進決賽的一間" : `搜出來的第 ${index + 1} 間`);
    if (!row.curves) chart(row);
    // 回來時還是同一場、同一間才畫或講：只核第幾間的話，前一場同一名次的頻響晚到會蓋掉這一場的（主線審查第一步第 22b 條，同 02 的 22a）。
    const asked = job.job_id;
    const still = () => (other ? aside : chosen) === index && job?.job_id === asked && picked()?.trial === row.trial;
    if (!row.curves) {
      const ask = row.curveAsk = ++curveSeq, latest = () => row.curveAsk === ask;
      try {
        const reply = await fetch(`/api/search-jobs/${job.job_id}/rooms/${row.trial}`, {cache: "no-store"});
        const data = await reply.json();
        if (!latest()) return;  // 這一間後來又讀了一次：這一筆是舊的，什麼都不改
        if (!reply.ok) throw new Error(data.error || `狀態 ${reply.status}`);
        row.curves = data.curves;
        row.together = data.together;
        row.real_together = data.real_together ?? null;
        row.reflections = data.reflections ?? null;
      } catch (error) {
        if (!latest()) return;
        row.unread = true;
        row.reflections ??= null;
        if (still()) byId("room-search-note").textContent = curveNote = `${called}的頻響讀不到：${error.message}`;
      }
    }
    if (still()) { chart(row); window.roomSearchDetail.arrived(row); }
  }
  renderGo();
}

// 右欄「搜房結果」那一格（setup_tabs.js）：有清單才出現；沒有了而正看著它就回「用途」。
// 這台瀏覽器沒看過的一場（剛搜完、別處開的）清單一出來就換到這一格，看過的不搶（重新整理照記著的那一格）。
// 看過哪一場照方案各記一筆：兩份方案換來換去不會每換一次就被搶過去（Fable 審 #1685 第 6 條）。
const SEEN = "aosr-room-search-seen:";
function searchTab(list, failed = false) {
  const tab = byId("setup-tab-search");
  if (!tab || failed) return;  // 一時讀不到清單不算沒有：不收這一格、不換回「用途」（第 5 條）
  tab.hidden = !list.length;
  if (!list.length) {
    if (tab.getAttribute("aria-pressed") === "true") window.showSetupTab?.("mode");
    return;
  }
  let seen = null, last = null;
  try { seen = localStorage.getItem(SEEN + savedName()); last = localStorage.getItem("aosr-setup-tab"); } catch { /* 記不了就每次都換 */ }
  // 重新整理前看的就是這一格：開頁時它還藏著、setup_tabs.js 沒能照記的開，清單到了補開（Fable 複查 #1685 第 1 條）。
  if (seen === job?.job_id && last !== "search") return;
  window.showSetupTab?.("search");
  try { localStorage.setItem(SEEN + savedName(), job?.job_id ?? ""); } catch { /* 同上 */ }
}

// 右欄那一格換成哪一種清單：三項並排是表格（代號 room-search-list 掛在 tbody 上），舊存檔是一條條的清單；同時只有一個掛著代號。
function listBox(three) {
  const table = byId("room-search-axes"), plain = byId("room-search-plain"), body = table.querySelector("tbody"), old = plain.querySelector("ol");
  const [on, off] = three ? [body, old] : [old, body];
  if (off.id) { off.removeAttribute("id"); off.replaceChildren(); }
  on.id = "room-search-list";
  table.hidden = !three;
  plain.hidden = three;
  byId("room-search-single").hidden = rooms?.three_axis !== false;
  return on;
}
function renderRows() {
  if (!rooms || !threeAxis()) return;  // 清單還沒讀到，或這一場是舊存檔：沒有這張表可排可篩
  const others = rooms.others || [], only = byId("room-search-only-final").checked;
  byId("room-search-count").textContent = `顯示 ${rooms.rooms.length + (only ? 0 : others.length)}／共 ${rooms.rooms.length + others.length} 間`;
  byId("room-search-only-final").closest("label").hidden = !others.length;
  const ties = window.roomSearchDetail.rows(byId("room-search-list"), rooms.rooms, only ? [] : others, rooms.front_wall, choose);
  const note = byId("room-search-tie-note");
  note.textContent = window.roomSearchDetail.tieWords(ties);
  note.hidden = !ties.length;
  markPicked();
}

// 換到另一場：上一場的列、細節、曲線與圖當場收掉，不等新清單讀回來（讀不到也不留給人點）；右欄那一格留著，等新的清單。
function dropList() {
  unread = job !== null && (unread || drawnFor !== null);  // 還沒讀到又換了一場，照樣停用
  byId("room-search-list").replaceChildren();
  drawnFor = null;
  for (const id of ["room-search-axes", "room-search-plain"]) byId(id).hidden = true;
  for (const id of ["room-search-pick", "room-search-seats"]) byId(id).replaceChildren();
  byId("room-search-note").textContent = unread ? "換到新的一場搜房型，清單讀取中" : "";
  renderList(true);
  renderLive();
  renderGo();
}

function renderList(failed = false) {
  const section = byId("room-search-result"), detail = byId("room-search-detail");
  const list = finals(), three = threeAxis();
  // 自己改了表單（chosen −1）不選任何一間：圖下面的曲線收掉，圖放回原本大小。
  section.hidden = !list.length || (chosen < 0 && aside === null);
  if (section.hidden || !three) window.roomSearchDetail.clear(detail);
  // 三項並排：清單那一欄放寬、換到左邊，右邊整片給選中那一間（app.css）。
  document.body.toggleAttribute("data-room-finals", three && list.length > 0);
  searchTab(list, failed);
  // 清單沒了（換了方案、那一場沒有房型）：右欄那一格裡上一份的清單也清掉，不留著給人點（第 1 條）。
  if (!list.length && !failed) { byId("room-search-list").replaceChildren(); drawnFor = null; }
  // 三項並排那一場細算中就看得到清單：哪一間算好了也算換過，不然會一直停在「還沒算」那一版。
  const key = job && list.length ? `${job.job_id}:${list.map((row) => row.trial).join(",")}${three ? JSON.stringify([...list, ...(rooms.others || [])]
    .map((row) => [row.trial, Boolean(row.placed), row.real_walls?.state, row.nearby_placements?.state, row.early_reflections?.state])) : ""}` : null;
  if (!list.length || key === drawnFor) return;
  const again = Boolean(drawnFor?.startsWith(`${job.job_id}:`));
  drawnFor = key;
  const box = listBox(three);
  if (three) renderRows();
  else box.replaceChildren(...list.map((row, index) => {
    const item = document.createElement("li"), button = document.createElement("button");
    button.type = "button";
    button.dataset.index = String(index);
    const name = document.createElement("span"), value = document.createElement("span");
    name.textContent = row.room_m ? `第 ${index + 1} 間 · ${row.room_m.map(metres).join(" × ")} m` : `第 ${index + 1} 間`;
    value.className = "num";
    value.textContent = row.principal_db === undefined ? "讀不回" : `${row.principal_db.toFixed(1)} dB`;
    button.append(name, value);
    button.addEventListener("click", () => choose(index));
    item.append(button);
    return item;
  }));
  // 同一場細算中又多好了一間：看著哪一間就還是那一間（自己改了表單、沒選任何一間的也照樣不選）。
  if (three && again) {
    if (chosen < 0 && aside === null) return;
    const kept = list.findIndex((row) => row.trial === pickedTrial), beside = (rooms.others || []).findIndex((row) => row.trial === pickedTrial);
    if (kept >= 0 || beside >= 0) { choose(kept >= 0 ? kept : beside, kept < 0); return; }
  }
  byId("room-search-note").textContent = "";
  // 表單現在就是其中一間（用了第 N 間、存好再回 01）：長寬高與平面一起比對，只搜切角時不跳回第 1 間（審查 #1680、#1701）。
  const current = collect()?.scene, room = current?.room_m, plan = current?.plan ?? null;
  const same = list.findIndex((row) => room && row.placed && ["Lx", "Ly", "Lz"].every((key) =>
    close(row.placed.room_m[key], room[key])) && samePlan(row.placed.plan ?? null, plan));
  choose(Math.max(same, 0));
}

// 搜完之後自己改了房間、喇叭或座位：三張圖與頂列回到表單那一間，清單不再選任何一間（下面的曲線收掉、下一步不再寫
// 「用第 N 間」），不然 01 怎麼改平面、側面都卡在搜出來的那一間，按下一步還會把剛改的蓋回那一間（審查 #1680）。
// 搜的時候照樣跟著目前第一名；「用第 N 間」自己填表單的那一段不算自己改。
let filling = false;
function edited() {
  if (filling || running() || (chosen < 0 && aside === null) || !rooms?.rooms?.length) return;
  adoptSeq += 1;
  chosen = -1;
  aside = null;
  show(null);
  markPicked();
  window.roomSearchDetail.clear(byId("room-search-detail"));
  for (const id of ["room-search-pick", "room-search-seats"]) byId(id).replaceChildren();
  byId("room-search-result").hidden = true;
  window.drawShownPlan?.();
  renderGo();
}

// ---- 搜的時候：目前第一名的兩張曲線（房間圖下面） ----

let live = null;      // {job, trial, data}：畫著的那一題
let liveAsked = null; // 正在問哪一場的哪一題（同一題不重問）

function renderLive() {
  const section = byId("room-search-live");
  if (!section) return;
  // 第一名剛換、新那一題的曲線還在路上：先留著舊那一題（上面一行寫明是第幾題），免得房間圖一縮一放；問不到就收起來。
  const pending = liveAsked === `${job?.job_id}:${rooms?.best_trial}`;
  const on = running() && job?.job_id === live?.job && (rooms?.best_trial === live?.trial || pending);
  section.hidden = !on;
  if (!on) return;
  const data = live.data, head = byId("room-search-live-head");
  const facts = document.createElement("span");
  const number = (value) => (Number.isFinite(value) ? `${value.toFixed(1)} dB` : "—");
  facts.textContent = `第 ${live.trial + 1} 題 · 主位起伏 ${number(data.principal_db)} · 跟周圍差 ${number(data.robustness_db)}`;
  const title = document.createElement("b");
  title.textContent = "目前第一名";
  head.replaceChildren(title, facts);
  if (Number.isFinite(data.gain) && data.gain > 0) {
    const gain = document.createElement("span");
    gain.className = "gain";
    gain.textContent = `比上一個第一名好 ${Math.max(1, Math.round(data.gain * 100))}%`;
    head.append(gain);
  }
  mainChart(byId("room-search-live-chart"), data.curves);
  spreadChart(byId("room-search-live-seats"), data.together);
}

// 第一名換了才問一次；問的時候換了一場或又換了第一名，晚到的那一份不畫（同第 21、23 條）。
async function followBest() {
  const trial = rooms?.best_trial;
  if (!running() || !job || !Number.isInteger(trial)) { renderLive(); return; }
  const key = `${job.job_id}:${trial}`;
  if (live && `${live.job}:${live.trial}` === key) { renderLive(); return; }
  if (liveAsked === key) return;
  liveAsked = key;
  renderLive();
  const asked = job.job_id;
  try {
    const data = await getJson(`/api/search-jobs/${asked}/best/${trial}`);
    if (job?.job_id === asked && rooms?.best_trial === trial) live = {job: asked, trial, data};
  } catch {
    // 讀不到就收起來（房間圖照樣換），舊那一題也不留：不然每一輪重問時舊的又冒出來、房間圖一縮一放。下一輪再問一次。
    if (job?.job_id === asked && rooms?.best_trial === trial) live = null;
  } finally {
    if (liveAsked === key) liveAsked = null;
  }
  renderLive();
}

// ---- 跟著那一場 ----

async function getJson(path) {
  const reply = await fetch(path, {cache: "no-store"});
  const data = await reply.json();
  if (!reply.ok) throw new Error(data.error || `狀態 ${reply.status}`);
  return data;
}

let follows = 0;  // follow() 第幾次：只收最新那一次，舊的那次晚到不准寫進排名（主線審查第一步第 21 條）
async function follow() {
  clearTimeout(timer);
  timer = null;
  const name = savedName();
  if (!name || !byId("room-search")) return;
  const turn = ++follows;
  const wasRunning = running();
  let failed = false;
  try {
    const listing = await getJson("/api/search-jobs");
    const mine = (listing.jobs || []).filter((item) => item.scheme_id === name && item.stage_one)
      .sort((a, b) => b.created_at - a.created_at)[0] || null;
    if (savedName() !== name || turn !== follows) return;
    // 找到的是另一場：先丟掉上一場的房型與選的那一間，新那一場的房型讀不到也不准留著給人採用（主線審查第一步第 23 條，
    // 同 02 的 #1137 r2-N1）。
    if (mine?.job_id !== job?.job_id) {
      adoptSeq += 1;
      job = mine; rooms = null; chosen = 0; aside = null; pickedTrial = null;
      dropList();
      show(null);
    }
    const found = mine?.search_id ? await getJson(`/api/search-jobs/${mine.job_id}/rooms`) : null;
    if (savedName() !== name || turn !== follows) return;  // 等房型清單時換了方案或又追了一次：歸後來那一次管，不畫、不留
    job = mine;
    rooms = found;
    unread = false;
    byId("room-search-note").textContent = "";  // 讀到了：之前那一句「讀不到」不留（Fable 審 #1685 第 3 條）
  } catch (error) {
    if (turn !== follows) return;
    failed = true;
    byId("room-search-note").textContent = `搜房型的進度讀不到：${error.message}`;
  }
  if (running() && rooms?.best && !finals().length) show(rooms.best, "目前第一名");
  if (!rooms?.rooms?.length && !running()) show(null);
  renderList(failed);
  renderGo();
  followBest();
  // 搜完（或又開始搜）：平面、側面與頂列尺寸跟著換回表單那一間（或換成目前第一名），圖上方那一行也改寫。
  if (turn === follows && wasRunning !== running()) { show(shown, shownLabel); window.drawShownPlan?.(); }
  // 讀不到也繼續追（第 23 條）：那一場搜完了也一樣，不然新那一場的房型要等人重新整理才看得到。
  if (running() || failed) timer = setTimeout(follow, POLL_MS);
  else if (turn === follows) timer = setTimeout(peek, IDLE_MS);
}
// 沒在搜時也隔一陣子看一眼（老闆 12-05：後台開的那一場，開著的 01 頁一直沒出現，要重新整理才看得到）：
// 這份方案最新那一場換了（別的分頁、後台開的新一場）或又搜起來了才整個重追，同一場不重畫（不打斷人在點的那一列）。
async function peek() {
  timer = null;
  const name = savedName();
  if (!name || !byId("room-search")) return;
  const turn = follows;
  let latest;
  try {
    const listing = await getJson("/api/search-jobs");
    latest = (listing.jobs || []).filter((item) => item.scheme_id === name && item.stage_one)
      .sort((a, b) => b.created_at - a.created_at)[0] || null;
  } catch { latest = job; }  // 讀不到就下次再看，不清掉畫面上那一場
  if (savedName() !== name || turn !== follows || timer) return;  // 這中間換了方案或又追了一次：歸那一次管
  // 同一場在別處按了「接續」也算換了（工作代號不變、又搜起來了，Fable 審 #1684 第 1 條）。
  if ((latest?.job_id ?? null) !== (job?.job_id ?? null) || RUNNING.has(latest?.state) !== running()) follow();
  else timer = setTimeout(peek, IDLE_MS);
}

// 圖上換成那一間（null＝回到表單那一間）：3D 照 room3dScheme 重畫；平面、側面照那一間向伺服器要一份圖（同一間不重問），
// 要到之前、要不到都先照表單那一份畫（圖上方那一行照樣寫畫的是哪一間）；頂列右邊的尺寸跟著換。
function show(next, label = "") {
  shown = next;
  shownLabel = next ? label : "";
  window.drawRoom3d?.();
  const caption = byId("room-search-shown");
  if (caption) {
    caption.hidden = !shown;
    caption.replaceChildren();
    if (shown) {
      const size = document.createElement("b");
      size.textContent = `${["Lx", "Ly", "Lz"].map((key) => metres(shown.room_m[key])).join(" × ")} m`;
      // 三張圖都換（平面、側面要伺服器排好那一間才換）：搜的時候是目前第一名，搜完是點選的那一間（老闆 12-05：切換前 5 間要看得出差別）。
      const which = bestPlan && planRoom === JSON.stringify(shown) ? "圖上" : "3D 圖";
      caption.append(`${running() ? "搜尋中，" : ""}${which}是${shownLabel}：`, size);
    }
  }
  window.renderTopRoomSize?.();
  followPlan();
}

// 圖上那一間要排的那一份帶表單的家具（老闆 12-05：搜出來那間點「＋ 家具」沒反應，因為家具整個沒帶）：
// 家具照常畫、照常在圖上拖，改了家具就照新的那一組再排一次；「用第 N 間」只填房間與擺位，家具本來就在表單上。
const furnitureNow = () => (typeof scheme === "undefined" ? null : scheme?.furniture ?? null);
const planKey = () => (shown ? JSON.stringify([shown, furnitureNow()]) : null);

async function followPlan() {
  const key = planKey();
  if (key === planFor) return;
  const room = shown ? JSON.stringify(shown) : null;
  // 同一間只換了家具：舊圖留著到新圖排好，不閃回表單那一間。
  const keep = Boolean(room && room === planRoom && bestPlan);
  planFor = key;
  planWaiting = keep;
  if (!keep) { bestPlan = null; planRoom = null; window.drawShownPlan?.(); }
  const drawn = shown ? window.room3dScheme() : null;
  if (!drawn) { planWaiting = false; return; }
  // 牆上分區不帶：分區是照表單那間的牆量的，換了尺寸可能掉到牆外、整張圖要不到。
  // 拿掉分區之後牆要有一個值才驗得過：只為了排圖，圖上不畫牆的材料，這一份也不存、不算（數字是範本牆的阻抗）。
  // 分區那一格整個拿掉，不是設成空值：伺服器看「有沒有這一格」，空值也算給了，跟補上的固定阻抗算兩種寫法都給、退件，
  // 平面就一直停在表單那一間（老闆 12-05「頻率響應有動，但上面圖片就沒動」）。
  const {surface_zones_by_wall: zones, ...rest} = drawn.scene;
  const scene = zones ? {...rest,
    impedance_pa_s_per_m_by_wall: Object.fromEntries(["x0", "xL", "y0", "yL", "floor", "ceiling"].map((wall) => [wall, 1646.4]))}
    : rest;
  const asked = {...drawn, scene};
  let plan = null;
  try {
    const reply = await fetch("/api/plan", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(asked)});
    // 那一間有地方不合（表單上別的點、家具掉到那一間外面…）伺服器回 422，照樣帶排好的圖（超出的標紅）：一樣拿來畫。
    // 之前只收 200，平面就一直停在表單那一間（老闆 12-05「頻率響應有動，但上面圖片就沒動」）。
    if (reply.ok) plan = await reply.json();
    else if (reply.status === 422) plan = (await reply.json()).plan || null;
  } catch { plan = null; }
  if (planFor !== key) return;  // 等的時候又換了一間或又改了家具：歸後來那一次管
  planWaiting = false;
  if (plan) { bestPlan = plan; planRoom = room; }
  else if (!keep) return;
  // 排不到（只換家具那一次）：留著舊那張，重畫一次把拖到一半的那件放回原位。
  window.drawShownPlan?.();
  if (plan) show(shown, shownLabel);  // 圖上方那一行改寫成三張圖都換了
}

// 平面、側面在 01 跟著圖上那一間換（伺服器排好了才給）：搜的時候是目前第一名，搜完是清單點選的那一間（老闆 12-05：
// 切換前 5 間平面、側面不動就看不出差別）。沒有選任何一間（表單那一份）照舊：家具照樣在平面圖上拖、檢查的紅點照樣看得到。
// 03、04 用的是方案自己的房間，不換。
const following = () => Boolean(shown) && document.body.dataset.step === "01";
window.searchShownPlan = () => {
  if (!following()) return null;
  if (planKey() !== planFor) followPlan();  // 表單的家具改了（拖、加、刪、改數字）：照新的那一組再排一次
  return bestPlan;
};
// 圖上那一間的一點換成表單那一間的同一點（furniture_edit.js 寫回拖過的家具用）：照兩份各自的主位與面向，
// 離主位前方、左方一樣遠的那一點。沒有在跟搜出來的那一間、或哪一份定不出面向就是 null（照圖上座標寫）。
// 那一間的圖還沒排好（剛換一間、排不到）時圖上畫的是表單那一份，照圖上座標寫才對，也是 null（Fable 複查第 1 條）。
// 回的那一支帶 .back：表單那一點換回圖上那一間（寫回前捨位之後再查一次有沒有出牆用）。
window.searchToForm = () => {
  const drawn = following() && bestPlan && planRoom === JSON.stringify(shown) ? window.room3dScheme() : null;
  const from = drawn && window.seatFrame?.(drawn), to = drawn && window.seatFrame?.(scheme);
  if (!from || !to) return null;
  const across = (a, b) => ([x, y]) => {
    const away = [x - a.seat[0], y - a.seat[1]];
    const ahead = away[0] * a.forward[0] + away[1] * a.forward[1];
    const aside = away[0] * a.left[0] + away[1] * a.left[1];
    return [0, 1].map((i) => b.seat[i] + ahead * b.forward[i] + aside * b.left[i]);
  };
  return Object.assign(across(from, to), {back: across(to, from)});
};
// 只換了家具、新圖還在路上（app.js 的 drawShownPlan 問這裡）：先不重畫。
window.searchPlanWaiting = () => following() && planWaiting;
// 頂列右邊那一行（room_facts.js 問這裡）：同上，在 01 寫圖上那一間（目前第一名或點選的第 N 間）。
window.roomSearchShown = () => (following() ? {room_m: shown.room_m, label: shownLabel} : null);
// 候選圖現在畫的那一間自己的平面、牆段對應與門窗分區（opening_elevation.js、plan.js 問這裡）。
window.searchShownMeta = () => (following() ? {
  plan: shown.plan ?? null,
  wall_segments: shown.wall_segments ?? null,
  surface_zones_by_wall: shown.surface_zones_by_wall ?? null,
} : null);

// 3D 要畫的那一份（room3d.js 問這裡）：選了一間或搜尋中的第一名就換成那一間，平面與座位點跟著那一間走；不然照表單。
window.room3dScheme = () => {
  if (!shown || typeof scheme === "undefined" || !scheme) return null;
  const points = (scheme.receiver_set?.points || []).map((point) =>
    ({...point, position_m: shown.receivers?.[point.receiver_id] ?? point.position_m}));
  const nextScene = {...scheme.scene, room_m: shown.room_m};
  if (Object.hasOwn(shown, "plan")) {
    if (shown.plan) nextScene.plan = structuredClone(shown.plan);
    else delete nextScene.plan;
  }
  return {...scheme, scene: nextScene, speakers: {...scheme.speakers, ...shown.speakers},
    receiver_set: {...scheme.receiver_set, points}};
};

function roomRangeBody() {
  const range = {...window.roomRanges()};
  const plan = window.planRanges?.() || {};
  if (Object.keys(plan).length) range.plan = plan;
  const area = Number(new URLSearchParams((window.roomRangeQuery?.() || "").replace(/^&/, "")).get("area"));
  if (Number.isFinite(area) && area > 0) range.min_floor_area_m2 = area;
  return range;
}

function showPlanCaps(caps) {
  let box = byId("room-search-plan-caps");
  if (!box) {
    box = document.createElement("div");
    box.id = "room-search-plan-caps";
    box.setAttribute("aria-live", "polite");
    byId("room-search-go").after(box);
  }
  const lines = Object.values(caps || {}).map((value) => {
    const line = document.createElement("p");
    line.textContent = `切角上限縮到 ${metres(Number(value))} 公尺，門才放得下`;
    return line;
  });
  box.replaceChildren(...lines);
  box.hidden = !lines.length;
}

async function start() {
  if (fixedRoom()) {
    // 頁底那顆一般計算鈕算著時只是藏起來：這一份還在算就不再按它，免得同一份再開一筆（第 1 組 2-29）。
    if (typeof formRunning === "function" && formRunning()) {
      say("這一份正在算，這一次沒有再開一筆；等它算完，或先按「停止」", "notice");
      return;
    }
    byId("calculate")?.click();
    return;
  }
  const press = bottomPressed();
  if (inputBusy) { say(`${busyWords}，這一次沒有開始搜房型；等它做完再按一次`, "notice"); return; }
  const budget = Number(byId("room-search-budget").value);
  if (!Number.isInteger(budget) || budget < 1) { say("「最多幾題」要是 1 以上的整數", "notice"); byId("room-search-budget").focus(); return; }
  const range = roomRangeBody();
  const custom = window.customRanges?.();  // 自訂模式（custom_mode.js）開著才有：照自己填的四個範圍搜，不照模式表
  const rear = window.seatRearWanted?.();  // 座位離後牆至少（seat_rear.js）：null＝不限；undefined（清單讀不到）就不送、伺服器照預設
  const started = await storeThen(press, async (stored) => {
    await refreshAfterSave(stored.message);
    return api(`/api/search-jobs/schemes/${encodeURIComponent(stored.id)}/room-search`, "POST",
               {room_range: range, budget, seat_rear_min_m: rear, ...(custom ? {custom_ranges: custom} : {})});
  });
  if (!started) return;
  showPlanCaps(started.plan_caps);
  say(`已開始搜房型（最多 ${budget} 題，${eta(budget)}）`);
  drawnFor = null;
  await follow();
}

async function stop() {
  if (!job) return;
  try { await api(`/api/search-jobs/${job.job_id}/stop`, "POST", {}); } catch (error) { say(errorText(error), "notice"); }
  await follow();
}

// 「用第 N 間到 02」：前端只寫回伺服器算好的那一間（房間、平面、分區／固定阻抗、擺位），不在前端重算；
// 房間定了就不再帶範圍去 02。
function fill(adopted, fallback) {
  // 候選圖顯示中回來的舊表單預覽不能在 show(null) 重畫時蓋回剛採用的斜牆材質，先標成已採用。
  window.planShapeAdopted?.(typeof shownPlan === "undefined" ? null : shownPlan);
  window.fillPlanShape(adopted.plan ?? null);
  if (adopted.surface_zones_by_wall) {
    scheme.scene.surface_zones_by_wall = structuredClone(adopted.surface_zones_by_wall);
    delete scheme.scene.impedance_pa_s_per_m_by_wall;
    if (typeof renderWalls === "function") renderWalls();
  } else if (adopted.impedance_pa_s_per_m_by_wall) {
    scheme.scene.impedance_pa_s_per_m_by_wall = structuredClone(adopted.impedance_pa_s_per_m_by_wall);
    delete scheme.scene.surface_zones_by_wall;
    if (typeof renderWalls === "function") renderWalls();
  }
  const set = (id, value, fireChange = true) => {
    const input = byId(id);
    if (!input || value === undefined) return;
    input.value = String(value);
    input.dispatchEvent(new Event("input", {bubbles: true}));
    if (fireChange) input.dispatchEvent(new Event("change", {bubbles: true}));
  };
  // 三邊先一起寫進格子再發 change：免得只改了 Lx 就觸發 elevation.js 照 (新Lx, 舊Ly, 舊Lz) 重縮分區。
  for (const key of ["Lx", "Ly", "Lz"]) set(`room-${key}`, adopted.room_m[key], false);
  for (const key of ["Lx", "Ly", "Lz"]) byId(`room-${key}`)?.dispatchEvent(new Event("change", {bubbles: true}));
  for (const [id, point] of Object.entries(adopted.speakers || {}))
    for (const axis of ["x", "y", "z"]) set(`speaker-${id}-${axis}`, point[axis]);
  // 主位先填：表單改主位時周圍點跟著平移，周圍點先填會被主位再搬一次（第 1 組 2-06）；主位填好再把每個周圍點填成那一間的。
  const primary = collect().receiver_set?.points?.find((point) => point.role === "primary")?.receiver_id;
  const serverReceivers = adopted.receivers || {};
  const hasMatchingReceiver = Object.keys(serverReceivers).some((id) => byId(`receiver-${id}-x`));
  const sourceReceivers = hasMatchingReceiver || !fallback?.receivers ? serverReceivers : fallback.receivers;
  const receivers = Object.entries(sourceReceivers).sort(([a], [b]) => (b === primary) - (a === primary));
  for (const [id, point] of receivers) ["x", "y", "z"].forEach((axis, i) => set(`receiver-${id}-${axis}`, point[i]));
}

document.addEventListener("click", (event) => {
  const link = event.target.closest?.("#to-step-02");
  const row = rooms?.rooms?.[chosen];
  // 看著的是沒進決賽的那一間：它只供對照，這一按不帶它、也不默默拿別間去 02（#1995）。
  if (link && aside !== null && document.body.dataset.step === "01") {
    event.preventDefault();
    event.stopImmediatePropagation();
    say("這一間沒進決賽，只能看；要帶到 02，先在清單點一間決賽房", "notice");
    return;
  }
  if (link && unread && document.body.dataset.step === "01") {
    event.preventDefault();
    event.stopImmediatePropagation();
    say("換到新的一場搜房型，清單還沒讀到；讀到了再按", "notice");
    return;
  }
  if (!link || !row?.placed || document.body.dataset.step !== "01" || job?.scheme_id !== savedName()) return;
  if (window.planShapeInvalid?.()) { event.preventDefault(); event.stopImmediatePropagation(); return; }
  event.preventDefault();
  event.stopImmediatePropagation();
  // 這幾間是照另一個模式（另一個耳高）搜的：不把那個模式的座位、耳高存回方案（Astra 審 #1557 第 1 條）。
  const primary = collect().receiver_set?.points?.find((point) => point.role === "primary")?.position_m?.[2];
  if (Number.isFinite(rooms.ear_height_m) && !(Math.abs(Number(primary) - rooms.ear_height_m) < 1e-6)) {
    say("這幾間是照另一個模式搜的：換回那個模式再用，或重新搜房型", "notice");
    return;
  }
  const editStamp = () => [
    typeof editRevision === "number" ? editRevision : 0,
    typeof formEditRevision === "number" ? formEditRevision : 0,
    typeof zoneDesignGeneration === "number" ? zoneDesignGeneration : 0,
    window.zoneEditMark?.() ?? 0,
  ].join("|");
  const seq = ++adoptSeq, startedScheme = scheme, startedName = savedName();
  const startedJob = job.job_id, startedTrial = row.trial, startedEdit = editStamp();
  const still = () => seq === adoptSeq && scheme === startedScheme && savedName() === startedName
    && job?.job_id === startedJob && rooms?.rooms?.[chosen]?.trial === startedTrial
    && editStamp() === startedEdit;
  action(async () => {
    // 採用前再對一次清單：頁底那一場做完就不再追，別的分頁開了新的一場、或方案封存後建了同名的新方案，
    // 這一場就不是這份方案現在的那一場（逐塊審主線第一步 #8 複查，01 這一頁）。
    const listing = await getJson("/api/search-jobs");
    if (!still()) return;
    const newest = (listing.jobs || []).filter((item) => item.scheme_id === startedName && item.stage_one)
      .sort((a, b) => b.created_at - a.created_at)[0];
    if (newest?.job_id !== startedJob) {
      byId("room-search-note").textContent = "這份方案有更新的一場搜房型（可能是別的分頁開的），已換過去；看過再按";
      follow();
      return;
    }
    const sentScheme = collect();
    const withDesign = typeof planWithDesign === "function" ? planWithDesign(sentScheme) : sentScheme;
    const adoptBody = {scheme_id: startedName, job_id: startedJob, scheme: sentScheme};
    if (withDesign.zone_design) adoptBody.zone_design = withDesign.zone_design;
    const adopted = await api(`/api/search-jobs/${encodeURIComponent(startedJob)}/rooms/${startedTrial}/adopt`, "POST",
                              adoptBody);
    if (!still()) return;
    const press = bottomPressed();
    filling = true;
    try { fill(adopted, row.placed); } finally { filling = false; }
    show(null);
    const stored = await storeThen(press, async (saved) => saved);
    if (!stored) return;
    const url = new URL(link.href, location.href);
    for (const key of ["Lx", "Ly", "Lz", "Lx_low", "Ly_low", "Lz_low", "area"]) url.searchParams.delete(key);
    window.leavingAsked = true;  // 剛存好才走：app.js 的離頁那一問不跳
    location.href = url.pathname + url.search;
  });
}, true);

window.addEventListener("DOMContentLoaded", async () => {
  if (!byId("room-search")) return;
  byId("room-search").addEventListener("click", () => action(start));
  byId("room-search-stop").addEventListener("click", () => action(stop));
  byId("room-search-budget").addEventListener("input", () => { budgetTyped = true; renderGo(); });
  for (const button of document.querySelectorAll("#room-search-axes [data-sort]"))
    button.addEventListener("click", () => { window.roomSearchDetail.sortBy(button.dataset.sort); renderRows(); });
  byId("room-search-only-final").addEventListener("change", () => { renderRows(); if (aside !== null) choose(0); });
  // 範圍那一排自己的聽者（room_range.js）可能比這裡晚掛：等它記好了再換字。
  for (const id of ["room-fields", "room-range", "plan-shape"]) byId(id)?.addEventListener("input", () => setTimeout(renderGo));
  // 房間那幾格（範圍改定時夾進去的也走這裡）、多角形六格、喇叭與座位座標
  for (const id of ["room-fields", "plan-shape", "speakers", "receivers"]) byId(id)?.addEventListener("input", edited);
  await loadDefaults();
  renderGo();
});
let followedName = null;
// room_facts.js 每重畫一次就叫這裡：換了方案才重新找那一場，其餘只換頁底那幾個字。
window.renderRoomSearch = () => {
  if (savedName() !== followedName) {
    adoptSeq += 1;
    followedName = savedName();
    job = null; rooms = null; aside = null; drawnFor = null; unread = false;
    live = null; liveAsked = null;  // 換了方案：上一份那一場的曲線不留（新方案沒存過名字時 follow 不會再畫）
    show(null);
    renderLive();
    byId("room-search-note").textContent = "";
    renderList();  // 右欄「搜房結果」那一格與圖下面的曲線一起收（新方案沒存過名字時 follow 不會再畫，Fable 審 #1685 第 1 條）
    follow();
  }
  renderGo();
};
})();
