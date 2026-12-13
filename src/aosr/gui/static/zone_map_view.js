/* 挑材料頁的房間圖（老闆 11-29「為什麼不是直接出房間模型點、auto1 auto2 誰知道是哪一面」）：取代代號表。
   排法與號碼跟「這間房貼什麼」同一套：上排前牆、右牆，下排後牆、左牆，地板與天花是從上往下看的小圖；
   號碼與位置名照 zone_names.js 的 nameZones（兩頁同一支，同一份原料就同一個號碼）。原料由伺服器的預覽回話給
   （zone_map.py：房間、牆名、喇叭主位、每一區的框、做法、准用、背後、最深）；這裡只畫，不判限制。
   點一區 → onPick(那一區)；畫面上的字只寫號碼、做法與背後，其餘在右欄那張卡。 */
(() => {
const NS = "http://www.w3.org/2000/svg";
const ROLE_OF = {"前牆": "front", "後牆": "back", "左牆": "side", "右牆": "side"};
const MODE_WORDS = {search: "程式挑", fixed: "指定", keep: "初始材質"};
const GAP = 34, TITLE = 26, UNDER = 22;

function s(tag, attributes = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (value === null || value === undefined) continue;
    node.setAttribute(key, typeof value === "number" ? Number(value.toFixed(1)) : value);
  }
  if (text !== undefined) node.textContent = text;
  return node;
}

// 前後左右是哪一面：照伺服器排的牆名認；定不出來（還是座標名）就照座標順序排。
function roomRoles(names) {
  const find = word => Object.keys(names).find(wall => names[wall] === word);
  const named = {front: find("前牆"), back: find("後牆"), left: find("左牆"), right: find("右牆")};
  return Object.values(named).every(Boolean) ? named : {front: "x0", back: "xL", left: "y0", right: "yL"};
}
function wallSize(room, wall) {
  return {floor: [room.Lx, room.Ly], ceiling: [room.Lx, room.Ly], x0: [room.Ly, room.Lz], xL: [room.Ly, room.Lz],
          y0: [room.Lx, room.Lz], yL: [room.Lx, room.Lz]}[wall];
}
function flip(view, width, height, u, v) { return [view.flipU ? width - u : u, view.flipV ? height - v : v]; }
function screenBox(view, width, height, zone) {
  const [a0, b0] = flip(view, width, height, zone.u_m[0], zone.v_m[0]);
  const [a1, b1] = flip(view, width, height, zone.u_m[1], zone.v_m[1]);
  return [Math.min(a0, a1), Math.max(a0, a1), Math.min(b0, b1), Math.max(b0, b1)];
}
function project(wall, point) {
  return wall[0] === "x" ? [point[1], point[2]] : wall[0] === "y" ? [point[0], point[2]] : [point[0], point[1]];
}

// 一面的每一區：畫面上的框（公尺）、號碼與位置名（同「這間房貼什麼」那一頁的 zoneLabels）。
function faceItems(data, wall) {
  const view = ZONE_VIEWS[wall], [width, height] = wallSize(data.room, wall), names = data.wall_names;
  const surface = wall === "floor" || wall === "ceiling" ? wall : "wall";
  const edges = Object.fromEntries(["left", "right", "top", "bottom"].map(edge => [edge, names[view[edge]]]));
  const edgeOf = word => Object.keys(edges).find(edge => edges[edge] === word) ?? null;
  const marks = data.markers.map(item => ({...item, at: flip(view, width, height, ...project(wall, item.point))}));
  const zones = (data.walls[wall] || []).map(row => row.u_m
    ? {row, key: row.key, drawn: !isFillId(row.key, data.fill_prefix), whole: false, box: screenBox(view, width, height, row), entry: row.entry}
    : {row, key: row.key, drawn: false, whole: true, box: [0, width, 0, height], entry: row.entry});
  const labels = nameZones({
    surface, role: surface === "wall" ? ROLE_OF[names[wall]] ?? null : null, width, height, tolerance: data.tolerance_m,
    edges, front: edgeOf("前牆"), left: edgeOf("左牆"), zones,
    speakers: marks.filter(item => item.kind === "speaker").map(item => ({name: item.name, at: item.at})),
    primary: marks.find(item => item.kind === "seat")?.at ?? null,
  });
  return zones.map(zone => {
    const label = labels.get(zone.key), special = zoneSpecialName(zone.entry);
    const opening = (special === "門" || special === "窗") && zone.row.mode !== "search";
    return {...zone.row, wall, id: `${wall}/${zone.key}`, box: zone.box, label, special, opening};
  }).sort((left, right) => left.label.number - right.label.number);
}

// 字太長就截斷加「…」（中文字寬算 1 個字級，英數 0.58）。
function fit(text, room, size) {
  const width = char => (char.charCodeAt(0) > 0x2e7f ? 1 : 0.58) * size;
  let used = 0, out = "";
  for (const char of text) {
    if (used + width(char) > room) return out.slice(0, -1) + "…";
    used += width(char); out += char;
  }
  return out;
}

function zoneShape(item, rect, selected, onPick) {
  const {x, y, width, height} = rect;
  const shown = item.opening ? "opening" : item.mode;
  const group = s("g", {class: `zm-zone ${shown}${selected ? " selected" : ""}`, "data-zone": item.id, tabindex: 0, role: "button",
    "aria-label": `${item.wallName} ${item.label.numberText} ${item.label.name}，${MODE_WORDS[item.mode]}`});
  group.append(s("rect", {class: "zm-fill", x, y, width, height}));
  if (item.opening) group.append(s("rect", {class: "zm-hatch", x, y, width, height}));
  if (selected) group.append(s("rect", {class: "zm-ring", x: x + 1.5, y: y + 1.5, width: Math.max(width - 3, 0), height: Math.max(height - 3, 0)}));
  const roomy = width >= 64 && height >= 46, small = Math.min(width, height) < 22;
  const sub = item.opening ? item.special : item.mode === "search" ? (item.backing ? `背後 ${item.backing}` : "") :
    item.mode === "fixed" ? item.words || "" : "";
  if (roomy && sub) {
    group.append(s("text", {class: "zm-num", x: x + width / 2, y: y + height / 2 - 2}, item.label.numberText),
      s("text", {class: "zm-sub", x: x + width / 2, y: y + height / 2 + 15}, fit(sub, width - 10, 11.5)));
  } else {
    group.append(s("text", {class: small ? "zm-num small" : "zm-num", x: x + width / 2, y: y + height / 2 + (small ? 4 : 5)}, item.label.numberText));
  }
  const title = s("title", {}, `${item.wallName} ${item.label.numberText} ${item.label.name}`);
  group.prepend(title);
  group.addEventListener("click", () => onPick(item));
  group.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onPick(item); } });
  return group;
}

// 地板、天花小圖：方向同「這間房貼什麼」（上邊前牆、左邊左牆，從上往下看）。
function tilePlan(roles, room, px, py, scale) {
  const depthIsX = roles.front[0] === "x";
  const depth = depthIsX ? room.Lx : room.Ly, across = depthIsX ? room.Ly : room.Lx;
  const frontAtZero = roles.front[1] === "0", leftAtZero = roles.left[1] === "0";
  const point = (x, y) => {
    const along = depthIsX ? x : y, sideways = depthIsX ? y : x;
    return [px + (leftAtZero ? sideways : across - sideways) * scale, py + (frontAtZero ? along : depth - along) * scale];
  };
  return {point, width: across * scale, height: depth * scale};
}
function tileRect(plan, row, room) {
  const [u0, u1] = row.u_m ?? [0, room.Lx], [v0, v1] = row.v_m ?? [0, room.Ly];
  const [xa, ya] = plan.point(u0, v0), [xb, yb] = plan.point(u1, v1);
  return {x: Math.min(xa, xb), y: Math.min(ya, yb), width: Math.abs(xb - xa), height: Math.abs(yb - ya)};
}

// 畫整張圖；width 是容器寬（px）。回 SVG。
function drawZoneMap(data, {width, selected, onPick}) {
  const roles = roomRoles(data.wall_names), room = data.room;
  const front = wallSize(room, roles.front)[0], side = wallSize(room, roles.left)[0];
  const tile = Math.min(110 / Math.max(front, 0.1), 150 / Math.max(side, 0.1));
  const scale = Math.min((width - 2 * GAP - 4) / (front + side), 220 / room.Lz, 90);
  const rowHeight = room.Lz * scale;
  const col1 = 2, col2 = col1 + front * scale + GAP;
  const row1 = TITLE, row2 = row1 + rowHeight + UNDER + TITLE;
  const tileTop = row2 + rowHeight + UNDER + TITLE;
  const tileHeight = side * tile;
  const height = tileTop + tileHeight + 12;
  const svg = s("svg", {class: "zm-map", width: "100%", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "四面牆、地板、天花"});
  const defs = s("defs");
  const pattern = s("pattern", {id: "zm-hatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
  pattern.append(s("line", {class: "zm-hatch-line", x1: 0, y1: 0, x2: 0, y2: 7}));
  defs.append(pattern); svg.append(defs);
  const named = item => ({...item, wallName: data.wall_names[item.wall]});
  for (const [role, ox, oy] of [["front", col1, row1], ["right", col2, row1], ["back", col1, row2], ["left", col2, row2]]) {
    const wall = roles[role], [w, h] = wallSize(room, wall), view = ZONE_VIEWS[wall];
    const face = s("g", {class: "zm-face", "data-face": wall});
    face.append(s("text", {class: "zm-face-name", x: ox, y: oy - 8}, data.wall_names[wall]));
    for (const item of faceItems(data, wall).map(named)) {
      const [a0, a1, b0, b1] = item.box;
      face.append(zoneShape(item, {x: ox + a0 * scale, y: oy + (h - b1) * scale, width: (a1 - a0) * scale, height: (b1 - b0) * scale},
        selected === item.id, onPick));
    }
    face.append(s("rect", {class: "zm-outline", x: ox, y: oy, width: w * scale, height: h * scale}),
      s("text", {class: "zm-edge", x: ox + w * scale, y: oy + h * scale + 15, "text-anchor": "end"}, data.wall_names[view.bottom]));
    svg.append(face);
  }
  let tx = col1;
  for (const wall of ["floor", "ceiling"]) {
    const plan = tilePlan(roles, room, tx, tileTop, tile);
    const face = s("g", {class: "zm-face", "data-face": wall});
    face.append(s("text", {class: "zm-face-name", x: tx, y: tileTop - 8}, data.wall_names[wall]));
    for (const item of faceItems(data, wall).map(named)) {
      face.append(zoneShape(item, tileRect(plan, item, room), selected === item.id, onPick));
    }
    face.append(s("rect", {class: "zm-outline", x: tx, y: tileTop, width: plan.width, height: plan.height}),
      s("text", {class: "zm-edge", x: tx + plan.width / 2, y: tileTop + 11, "text-anchor": "middle"}, data.wall_names[roles.front]));
    svg.append(face);
    tx += plan.width + GAP;
  }
  return svg;
}

// 每一區（給右欄那張卡與摘要用）：照前、右、後、左、地板、天花，每面照號碼。
function zoneMapItems(data) {
  const roles = roomRoles(data.wall_names);
  return [roles.front, roles.right, roles.back, roles.left, "floor", "ceiling"]
    .flatMap(wall => faceItems(data, wall).map(item => ({...item, wallName: data.wall_names[wall]})));
}

// ---- 右欄那張卡的剖面小圖（老闆 11-29「右邊看文字不直覺，有沒有圖形」）----
// 從原牆往房間畫：左邊原牆（斜線、比層高一截，看得出是牆）、中間一層一層照比例、右邊是房間。
// 程式挑的區：背後換上去的那一筆（例如 VPR）灰色、底下括號寫它的名字與厚度；程式能放的那一段橘色、底下寫還剩幾毫米；
// 最深從原牆量（含背後那一筆），上面一條從牆面拉到虛線的尺寸線。指定的區畫貼上去的那幾層。字只留一兩個字與毫米數。
function sectionMillimetres(metres) { return String(Math.round(metres * 1000)); }
function drawZoneSection({layers = [], backing = null, band = null, limit = null}) {
  const W = 300, WALL = 34, TOP = 34, H = 46, RIGHT = 32, UNDER = TOP + H + 14, BRACKET = TOP + H + 22;
  const outward = [...layers].reverse(), back = backing ? [...(backing.layers || [])].reverse() : [];
  const thick = items => items.reduce((sum, layer) => sum + layer.m, 0);
  const backingM = backing ? backing.m : 0;
  const extent = Math.max(thick(outward), backingM + (band ? band.to : 0), limit ?? 0, 0.05) * 1.06;
  const scale = (W - WALL - RIGHT) / extent;
  const svg = s("svg", {class: "zs-map", width: "100%", viewBox: `0 0 ${W} ${BRACKET + 20}`, role: "img", "aria-label": "剖面：原牆往房間"});
  const defs = s("defs"), pattern = s("pattern", {id: "zs-hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
  pattern.append(s("line", {class: "zs-hatch-line", x1: 0, y1: 0, x2: 0, y2: 6}));
  defs.append(pattern); svg.append(defs);
  svg.append(s("rect", {class: "zs-wall", x: 2, y: TOP - 20, width: WALL - 2, height: H + 40}),
    s("text", {class: "zs-wall-word", x: WALL / 2 + 1, y: TOP + H + 34}, "原牆"));
  let x = WALL;
  const lay = (layer, extra) => {
    const width = Math.max(layer.m * scale, layer.kind === "sheet" ? 3 : layer.kind === "facing" ? 4 : 0);
    const group = s("g", {class: `zs-layer ${layer.kind}${extra}`});
    group.append(s("rect", {x, y: TOP, width, height: H}));
    if (width >= 24) group.append(s("text", {class: "zs-word", x: x + width / 2, y: TOP + H / 2 + 4}, fit(layer.word, width - 4, 11)));
    if (!extra && layer.m > 0 && width >= 30) group.append(s("text", {class: "zs-under", x: x + width / 2, y: UNDER}, `${sectionMillimetres(layer.m)} mm`));
    svg.append(group);
    x += width;
  };
  for (const layer of back) lay(layer, " backing");
  if (backing) {
    // 背後那一筆整塊一個括號：名字（VPR）＋總厚；它算在最深裡面，前面那幾層只能用剩下的。
    const x1 = WALL + backingM * scale;
    svg.append(s("path", {class: "zs-bracket", d: `M${WALL + 1} ${BRACKET - 6}V${BRACKET}H${x1 - 1}V${BRACKET - 6}`}),
      s("text", {class: "zs-backing-word", x: (WALL + x1) / 2, y: BRACKET + 13}, `${backing.name} ${sectionMillimetres(backingM)} mm`));
    if (!back.length) x = x1;
  }
  for (const layer of outward) lay(layer, "");
  if (band) {
    const width = band.to * scale;
    svg.append(s("rect", {class: limit === null ? "zs-band open" : "zs-band", x, y: TOP, width, height: H}));
    if (width >= 40) svg.append(s("text", {class: "zs-band-word", x: x + width / 2, y: TOP + H / 2 + 4}, "程式挑"));
    if (limit !== null && width >= 30) svg.append(s("text", {class: "zs-under", x: x + width / 2, y: UNDER}, `剩 ${sectionMillimetres(band.to)} mm`));
    x += width;
  }
  if (limit !== null) {
    // 指定的那幾層比最深還深：虛線與字改成警示色、寫「放不下」（差在浮點尾數以內不算）。
    const over = thick(outward) > limit + 1e-9;
    const lx = WALL + limit * scale, cls = over ? " over" : "";
    svg.append(s("line", {class: `zs-limit${cls}`, x1: lx, y1: TOP - 20, x2: lx, y2: TOP + H + 6}),
      s("path", {class: `zs-dim${cls}`, d: `M${WALL} ${TOP - 12}H${lx}M${WALL + 5} ${TOP - 15}L${WALL} ${TOP - 12}L${WALL + 5} ${TOP - 9}M${lx - 5} ${TOP - 15}L${lx} ${TOP - 12}L${lx - 5} ${TOP - 9}`}),
      s("text", {class: `zs-limit-word${cls}`, x: (WALL + lx) / 2, y: TOP - 17}, `最深 ${sectionMillimetres(limit)} mm${over ? "，放不下" : ""}`));
  } else if (band) {
    svg.append(s("text", {class: "zs-limit-word none", x: W - 4, y: TOP - 17, "text-anchor": "end"}, "最深沒設"));
  }
  svg.append(s("text", {class: "zs-under", x: W - 2, y: TOP + H / 2 + 4, "text-anchor": "end"}, "房間"));
  return svg;
}

window.drawZoneMap = drawZoneMap;
window.drawZoneSection = drawZoneSection;
window.zoneMapItems = zoneMapItems;
})();
