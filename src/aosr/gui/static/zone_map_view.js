/* 最佳化材料頁的房間圖（#2110；老闆 11-29「為什麼不是直接出房間模型點、auto1 auto2 誰知道是哪一面」）：取代代號表。
   排法、樣子跟 03「這間房貼什麼」同一套深灰施工圖（zone_overview.js 的展開圖與單面，樣式借 zone_overview.css 的 zv- 那幾條）：
   牆照字母順序一排一排放、斜牆在自己的位置上，右邊上下兩格是地板與天花；單面是同一種畫法放大。每一區幾號、算哪一類照伺服器那一份
   tally（zone_tally.py，兩頁同一份）；位置名照 zone_names.js 的 nameZones，門窗照 tally 認的開口。原料由伺服器的預覽回話給
   （zone_map.py：房間、牆名、喇叭主位、每一面的字母、每一區的框、做法、准用、背後、最深）；這裡只畫，不判限制、不改值。
   點一區 → onPick(那一區)；其餘的字在右欄那張卡。 */
(() => {
const NS = "http://www.w3.org/2000/svg";
const ROLE_OF = {"前牆": "front", "後牆": "back", "左牆": "side", "右牆": "side"};
const KIND_WORDS = {search: "最佳化材料", fixed: "指定", keep: "初始材質", opening: "門窗", unknown: "待確認"};
// 展開圖排版（同 03 的 zone_overview.js FLAT：兩頁一面一面疊得起來，不會跳）。
const FLAT = {side: 24, gap: 14, title: 28, under: 24, tools: 52, note: 22, apart: 34, wall: 190, corner: 66};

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

const isFlat = wall => wall === "floor" || wall === "ceiling";
function faceOf(data, wall) { return data.faces.find(face => face.wall === wall); }
function isCorner(face) { return face.width_m !== undefined; }
// 一面怎麼看、多寬多高（公尺）、四邊接哪一面。斜牆的左右翻、寬、兩端接哪一面照伺服器給的（同「這間房貼什麼」那一頁）。
function faceView(data, face) {
  if (!isCorner(face)) return {view: ZONE_VIEWS[face.wall], size: wallSize(data.room, face.wall)};
  const [start, end] = face.beside;
  return {view: {flipU: face.flip_u, flipV: false, left: face.flip_u ? end : start, right: face.flip_u ? start : end, top: "ceiling", bottom: "floor"},
          size: [face.width_m, data.room.Lz]};
}

// 一面的每一區：畫面上的框（公尺）、號碼、分類與位置名。
function faceItems(data, wall) {
  const face = faceOf(data, wall), {view, size: [width, height]} = faceView(data, face), names = data.wall_names;
  const surface = isFlat(wall) ? wall : "wall";
  const edges = Object.fromEntries(["left", "right", "top", "bottom"].map(edge => [edge, names[view[edge]]]));
  const edgeOf = word => Object.keys(edges).find(edge => edges[edge] === word) ?? null;
  // 斜牆上不投影喇叭與主位（它們的座標是照六面投的）。
  const marks = (isCorner(face) ? [] : data.markers).map(item => ({...item, at: flip(view, width, height, ...project(wall, item.point))}));
  // 門窗照伺服器認的開口叫（原本的窗換成木門還是窗，門掛了窗簾還是門），不照現在放的材料猜；左右鄰居「窗和門中間」也跟著對。
  const openingOf = key => { const special = data.tally[wall][key].special; return special && special !== "地毯" ? special : null; };
  const entryOf = row => openingOf(row.key) ? {id: row.key, label: openingOf(row.key), placement: {group: "door_window"}} : row.entry;
  const zones = (data.walls[wall] || []).map(row => row.u_m
    ? {row, key: row.key, drawn: !isFillId(row.key, data.fill_prefix), whole: false, box: screenBox(view, width, height, row), entry: entryOf(row)}
    : {row, key: row.key, drawn: false, whole: true, box: [0, width, 0, height], entry: entryOf(row)});
  const labels = nameZones({
    surface, role: surface === "wall" ? ROLE_OF[names[wall]] ?? null : null, width, height, tolerance: data.tolerance_m,
    edges, front: edgeOf("前牆"), left: edgeOf("左牆"), zones,
    speakers: marks.filter(item => item.kind === "speaker").map(item => ({name: item.name, at: item.at})),
    primary: marks.find(item => item.kind === "seat")?.at ?? null,
  });
  return zones.map(zone => {
    const {label: numberText, kind, special = null} = data.tally[wall][zone.key], name = openingOf(zone.key) ?? labels.get(zone.key).name;
    const label = {number: Number(numberText.split("-")[1]), numberText, name: kind === "unknown" ? `待確認：看不出是原本的牆還是選上去的（${name}）` : name};
    return {...zone.row, wall, wallName: face.name, id: `${wall}/${zone.key}`, box: zone.box, label, kind, special, opening: kind === "opening"};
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

// 選到的那一區：白粗框、深色內緣、左上角一個缺角（同 03）。
function selectedRing({x, y, width, height}) {
  const inset = Math.min(2, width / 4, height / 4), inner = Math.min(4.7, width / 4, height / 4), ring = s("g", {class: "zm-ring"});
  ring.append(s("rect", {class: "zv-ring", x: x + inset, y: y + inset, width: width - 2 * inset, height: height - 2 * inset}),
    s("rect", {class: "zv-ring-in", x: x + inner, y: y + inner, width: width - 2 * inner, height: height - 2 * inner}));
  if (width > 24 && height > 24) ring.append(s("path", {class: "zv-notch", d: `M${(x + 3).toFixed(1)} ${(y + 3).toFixed(1)}h11l-11 11Z`}));
  return ring;
}
// 一區：樣子照分類（最佳化材料淺灰實心、指定斜線、初始材質細虛線、門窗雙框、看不出的點線）；號碼在正中間，
// 夠大才在底下多寫一行（指定的材料、門或窗、背後換過的那一筆）。
function zoneShape(item, rect, {selected, only, onPick}) {
  const {x, y, width, height} = rect, chosen = selected === item.id, out = only && only !== item.kind;
  const words = `${item.wallName} ${item.label.numberText} ${item.label.name}`;
  const group = s("g", {class: `zm-zone ${item.kind}${chosen ? " selected" : ""}`, "data-zone": item.id, tabindex: 0, role: "button",
    "aria-label": `${words}，${KIND_WORDS[item.kind]}`, "aria-pressed": String(chosen), opacity: out ? "0.22" : null});
  group.append(s("title", {}, words), s("rect", {class: "zm-fill", x, y, width, height}));
  if (item.opening) {
    const inset = Math.min(4, width / 4, height / 4);
    group.append(s("rect", {class: "zm-inner", x: x + inset, y: y + inset, width: width - 2 * inset, height: height - 2 * inset}));
  }
  if (chosen) group.append(selectedRing(rect));
  const small = Math.min(width, height) < 22, cx = x + width / 2, cy = y + height / 2;
  const sub = item.special || (item.kind === "unknown" ? "待確認" : item.mode === "search" ? (item.backing ? `背後 ${item.backing}` : "") :
    item.mode === "fixed" ? item.words || "" : "");
  if (sub && width >= 44 && height > 36) {
    group.append(s("text", {class: "zm-num", x: cx, y: cy - 2}, item.label.numberText), s("text", {class: "zm-sub", x: cx, y: cy + 14}, fit(sub, width - 10, 12)));
  } else {
    // 窄條放不下「D-11」時號碼轉成直的，不壓到隔壁那一區。
    const wide = item.label.numberText.length * (small ? 6 : 7) + 4;
    group.append(s("text", {class: small ? "zm-num small" : "zm-num", x: cx, y: cy + (small ? 4 : 5),
      transform: wide > width && height > wide + 6 ? `rotate(-90 ${cx.toFixed(1)} ${cy.toFixed(1)})` : null}, item.label.numberText));
  }
  group.addEventListener("click", () => onPick(item));
  group.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onPick(item); } });
  return group;
}
function faceTitle(face, x, y) {
  const title = s("text", {class: "zv-face-name", x, y}, face.letter);
  title.append(s("tspan", {dx: 5, "font-size": 12.5}, face.name));
  return title;
}
function speakerMark(x, y) { return s("rect", {class: "zv-spk", x: x - 6, y, width: 12, height: 9, rx: 1.5}); }
function seatMark(x, y) { return [s("circle", {class: "zv-seat", cx: x, cy: y, r: 5}), s("circle", {class: "zv-seat-dot", cx: x, cy: y, r: 1.6})]; }

// 一面牆（斜牆同一套）：區、外框、地板線；喇叭與主位落在這面牆的哪裡寫在地板線下面（後牆、斜牆不寫）。
function drawWall(svg, data, wall, ox, oy, scale, look) {
  const {view, size: [width, height]} = faceView(data, faceOf(data, wall)), corner = isCorner(faceOf(data, wall));
  const face = s("g", {class: "zm-face zv-face", "data-face": wall}), floorY = oy + height * scale;
  for (const item of faceItems(data, wall)) {
    const [a0, a1, b0, b1] = item.box;
    face.append(zoneShape(item, {x: ox + a0 * scale, y: oy + (height - b1) * scale, width: (a1 - a0) * scale, height: (b1 - b0) * scale}, look));
  }
  face.append(s("rect", {class: "zv-outline", x: ox, y: oy, width: width * scale, height: height * scale}),
    s("line", {class: "zv-floorline", x1: ox - 1, x2: ox + width * scale + 1, y1: floorY + 1.5, y2: floorY + 1.5}), faceTitle(faceOf(data, wall), ox, oy - 8));
  const front = data.wall_names[wall] === "前牆";
  if (!corner) {
    face.append(s("text", {class: "zv-quiet", x: ox + width * scale, y: floorY + 18, "text-anchor": "end"}, data.wall_names[view.bottom]));
    const taken = [[ox + width * scale - 30, Infinity]];  // 右端那一頭寫著「地板」兩個字
    for (const mark of data.wall_names[wall] === "後牆" ? [] : data.markers) {
      if (front && mark.kind === "seat") continue;
      const x = ox + flip(view, width, height, ...project(wall, mark.point))[0] * scale;
      const words = mark.kind === "seat" ? "主位" : front ? mark.name.replace(/聲道|喇叭/g, "").trim() : "喇叭", long = 12 * words.length;
      // 字平常寫在記號右邊，會壓到別的字就改寫左邊；兩邊都壓得到（兩支喇叭疊在一起）就不寫。
      const span = [[x - 7, x + 13 + long], [x - 13 - long, x + 7]].find(([from, to]) => taken.every(([low, high]) => to < low || from > high));
      if (!span) continue;
      taken.push(span);
      const left = span[0] < x - 7;
      face.append(...(mark.kind === "seat" ? seatMark(x, floorY + 10.5) : [speakerMark(x, floorY + 6)]),
        s("text", {class: "zv-mark-label", x: left ? x - 11 : x + 11, y: floorY + 15, "text-anchor": left ? "end" : "start"}, words));
    }
  }
  svg.append(face);
}

// 地板、天花：同一個方向（上邊前牆、左邊左牆，從上往下看）；切了角的照真的輪廓裁、照輪廓描邊。
function tilePlan(roles, room, px, py, scale) {
  const depthIsX = roles.front[0] === "x";
  const depth = depthIsX ? room.Lx : room.Ly, across = depthIsX ? room.Ly : room.Lx;
  const frontAtZero = roles.front[1] === "0", leftAtZero = roles.left[1] === "0";
  const point = (x, y) => {
    const along = depthIsX ? x : y, sideways = depthIsX ? y : x;
    return [px + (leftAtZero ? sideways : across - sideways) * scale, py + (frontAtZero ? along : depth - along) * scale];
  };
  return {point, x: px, y: py, width: across * scale, height: depth * scale};
}
function tileRect(plan, row, room) {
  const [u0, u1] = row.u_m ?? [0, room.Lx], [v0, v1] = row.v_m ?? [0, room.Ly];
  const [xa, ya] = plan.point(u0, v0), [xb, yb] = plan.point(u1, v1);
  return {x: Math.min(xa, xb), y: Math.min(ya, yb), width: Math.abs(xb - xa), height: Math.abs(yb - ya)};
}
function drawTile(svg, data, wall, plan, look) {
  const {room, wall_names: names} = data, roles = roomRoles(names), {x, y, width, height} = plan;
  const face = s("g", {class: "zm-face zv-face", "data-face": wall}), shapes = s("g");
  const ring = Object.values(look.labels ?? {}).flatMap(({edge}) => edge ? [edge[1]] : []);
  const outline = data.faces.some(isCorner) && ring.length > 4 ? ring.map(([a, b]) => plan.point(a, b).map(value => value.toFixed(1)).join(",")).join(" ") : null;
  if (outline) {
    const clip = s("clipPath", {id: `zm-clip-${wall}`}); clip.append(s("polygon", {points: outline}));
    face.append(clip); shapes.setAttribute("clip-path", `url(#zm-clip-${wall})`);
  }
  face.append(shapes);
  const items = faceItems(data, wall);
  for (const item of items) shapes.append(zoneShape(item, tileRect(plan, item, room), look));
  // 四邊的牆名落在淺灰底上時換成深字，不然看不見。
  const pale = items.filter(item => item.kind === "search" && (!look.only || look.only === "search")).map(item => tileRect(plan, item, room));
  const side = (word, tx, ty, anchor) => { const px = anchor === "start" ? tx + 4 : anchor === "end" ? tx - 4 : tx, py = ty - 4;
    return s("text", {class: `zv-edge-name${pale.some(box => px > box.x && px < box.x + box.width && py > box.y && py < box.y + box.height) ? " on-fill" : ""}`,
      x: tx, y: ty, "text-anchor": anchor}, word); };
  face.append(outline ? s("polygon", {class: "zv-outline", points: outline}) : s("rect", {class: "zv-outline", x, y, width, height}),
    side(names[roles.front], x + width / 2, y + 12, "middle"), side(names[roles.back], x + width / 2, y + height - 5, "middle"),
    side(names[roles.left], x + 5, y + height / 2 + 4, "start"), side(names[roles.right], x + width - 5, y + height / 2 + 4, "end"));
  if (wall === "floor") for (const mark of data.markers) {
    const [px, py] = plan.point(mark.point[0], mark.point[1]);
    if (mark.kind === "speaker") face.append(speakerMark(px, py - 4.5));
    else face.append(...seatMark(px, py), s("text", {class: "zv-tiny", x: px, y: py + 17, "text-anchor": "middle"}, "主位"));
  }
  face.append(faceTitle(faceOf(data, wall), x, y - 8));
  svg.append(face);
}

// 展開圖每一面擺哪、多大：排幾排看哪一種畫得最大（同 03 的 flatPlaces）。
function flatPlaces(data, W, H) {
  const {room} = data, roles = roomRoles(data.wall_names), sizeOf = wall => faceView(data, faceOf(data, wall)).size;
  const walls = data.faces.map(face => face.wall).filter(wall => !isFlat(wall)), corner = wall => isCorner(faceOf(data, wall));
  const across = sizeOf(roles.front)[0], deep = sizeOf(roles.left)[0];
  const tileScale = Math.min((H - 2 * (FLAT.title + FLAT.under)) / 2 / deep, 0.24 * W / across);
  const tileWidth = Math.max(across * tileScale, 118), under = walls.some(corner) ? FLAT.tools : FLAT.under;
  const cell = (wall, scale) => Math.max(sizeOf(wall)[0] * scale, corner(wall) ? FLAT.corner : FLAT.wall);
  const wide = (row, scale) => row.reduce((sum, wall) => sum + cell(wall, scale) + FLAT.gap, -FLAT.gap);
  const total = walls.reduce((sum, wall) => sum + sizeOf(wall)[0], 0);
  let best = null;
  for (let count = 1; count <= Math.min(4, walls.length); count++) {
    const rows = [[]];
    let reached = 0;
    for (const wall of walls) {
      const width = sizeOf(wall)[0];
      if (rows.length < count && rows.at(-1).length && reached + width / 2 > total / count * rows.length) rows.push([]);
      rows.at(-1).push(wall); reached += width;
    }
    let scale = Math.max(4, (H - rows.length * (FLAT.title + under)) / rows.length / room.Lz);
    while (scale > 4 && Math.max(...rows.map(row => wide(row, scale))) > W - 2 * FLAT.side - FLAT.apart - tileWidth) scale *= 0.98;
    if (!best || scale > best.scale) best = {scale, rows};
  }
  const {scale, rows} = best, rowHeight = room.Lz * scale + FLAT.title + under;
  const used = Math.max(...rows.map(row => wide(row, scale))), left = Math.max(FLAT.side, (W - used - FLAT.apart - tileWidth) / 2);
  const top = Math.max(0, (H - rows.length * rowHeight) / 2) * 0.6;
  const places = rows.flatMap((row, index) => {
    let x = left;
    return row.map(wall => { const place = {wall, x, y: top + index * rowHeight + FLAT.title, scale}; x += cell(wall, scale) + FLAT.gap; return place; });
  });
  const tileX = left + used + FLAT.apart, tileRow = deep * tileScale + FLAT.title + FLAT.under, tileTop = Math.max(0, Math.min(top, H - 2 * tileRow));
  return {places, tiles: ["floor", "ceiling"].map((wall, index) => ({wall, x: tileX, y: tileTop + index * tileRow + FLAT.title, scale: tileScale}))};
}
function canvas(W, H, className, label) {
  const svg = s("svg", {class: `zm-map zv-map${className}`, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label});
  const defs = s("defs"), pattern = s("pattern", {id: "zm-hatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
  pattern.append(s("rect", {class: "zv-hatch-back", width: 7, height: 7}), s("line", {class: "zv-hatch-line", x1: 0, y1: 0, x2: 0, y2: 7}));
  defs.append(pattern); svg.append(defs);
  return svg;
}

// 畫整張展開圖，填滿給的大小（px）。look：{selected 選到的那一區, only 只看哪一類, labels 每一面在平面上的那一段, onPick}。回 SVG。
function drawZoneMap(data, {W, H, ...look}) {
  const svg = canvas(W, H, "", data.faces.some(isCorner) ? "四面牆、斜牆、地板、天花" : "四面牆、地板、天花"), roles = roomRoles(data.wall_names);
  const {places, tiles} = flatPlaces(data, W, H - FLAT.note);
  for (const {wall, x, y, scale} of places) drawWall(svg, data, wall, x, y, scale, look);
  for (const {wall, x, y, scale} of tiles) drawTile(svg, data, wall, tilePlan(roles, data.room, x, y, scale), look);
  const uncertain = zoneMapItems(data).filter(item => item.kind === "unknown").length;
  if (uncertain) svg.append(s("text", {class: "zv-quiet zm-uncertain", x: FLAT.side, y: H - 8}, `待確認 ${uncertain} 區`));
  return svg;
}
// 單面：同一套畫區放大到填滿畫布，底下寫寬、左邊寫高、兩端寫接哪一面（同 03）。
function zoneFaceSize(data, wall) {
  const roles = roomRoles(data.wall_names);
  return isFlat(wall) ? [wallSize(data.room, roles.front)[0], wallSize(data.room, roles.left)[0]] : faceView(data, faceOf(data, wall)).size;
}
function drawZoneFace(data, wall, {W, H, ...look}) {
  const [width, height] = zoneFaceSize(data, wall), left = 74, right = 50, top = 40, under = 62;
  const scale = Math.min((W - left - right) / width, (H - top - under) / height);
  const ox = left + (W - left - right - width * scale) / 2, oy = top + (H - top - under - height * scale) / 2;
  const face = faceOf(data, wall), svg = canvas(W, H, " zv-face-map", `${face.name}正視`);
  if (isFlat(wall)) drawTile(svg, data, wall, tilePlan(roomRoles(data.wall_names), data.room, ox, oy, scale), look);
  else drawWall(svg, data, wall, ox, oy, scale, look);
  const bottom = oy + height * scale + 26, beside = ox - 18, end = ox + width * scale, foot = oy + height * scale;
  svg.append(s("path", {class: "zv-dim", d: `M${ox} ${bottom}H${end}M${ox} ${bottom - 4}v8M${end} ${bottom - 4}v8M${beside} ${oy}V${foot}M${beside - 4} ${oy}h8M${beside - 4} ${foot}h8`}),
    s("text", {class: "zv-dim-word", x: ox + width * scale / 2, y: bottom + 16, "text-anchor": "middle"}, `${width.toFixed(2)} m`),
    s("text", {class: "zv-dim-word", x: beside - 8, y: oy + height * scale / 2 + 4, "text-anchor": "end"}, height.toFixed(2)));
  if (!isFlat(wall)) {
    const {view} = faceView(data, face), named = key => { const other = faceOf(data, key); return `${other.letter} ${other.name}`; };
    const narrow = width * scale < 300, middle = ox + width * scale / 2;
    svg.append(s("text", {class: "zv-neighbour", x: narrow ? middle - 30 : ox, y: bottom + 16, "text-anchor": narrow ? "end" : "start"}, `◂ ${named(view.left)}`),
      s("text", {class: "zv-neighbour", x: narrow ? middle + 30 : end, y: bottom + 16, "text-anchor": narrow ? "start" : "end"}, `${named(view.right)} ▸`));
  }
  return svg;
}
// 3D 那一支（zone_3d.js，跟 03 同一支）吃的面與區：分類的代號照它的（初始材質叫 still）。
function zoneMapSolid(data) {
  return Object.fromEntries(data.faces.map(({wall}) => [wall, faceItems(data, wall).map(item => ({...item, shown: item.kind === "keep" ? "still" : item.kind,
    zone: {u_m: item.u_m, v_m: item.v_m}, words: `${item.wallName} ${item.label.numberText} ${item.label.name}，${KIND_WORDS[item.kind]}`,
    label: {...item.label, name: item.label.numberText}}))]));
}
// 圖例：樣子、名字、幾區，跟 03 同一份 tally、同一套字。看不出來的那一類有才列。
const LEGEND = [["search", "search", "最佳化材料"], ["fixed", "fixed", "指定"], ["keep", "still", "初始材質"], ["opening", "opening", "門窗"], ["unknown", "unknown", "看不出"]];
function zoneMapLegend(data) {
  const all = zoneMapItems(data);
  return {total: `共 ${all.length} 區`, items: LEGEND.map(([kind, look, word]) => ({kind: look, only: kind, word, zones: all.filter(item => item.kind === kind).map(item => item.id)}))
    .filter(item => item.kind !== "unknown" || item.zones.length).map(item => ({...item, id: `plan-count-${item.kind}`, count: item.zones.length, more: " 區", disabled: !item.zones.length}))};
}

// 每一區（給右欄那張卡與摘要用）：照面字母（從前牆順時針，斜牆在它的位置上，最後地板、天花），每面照號碼。
function zoneMapItems(data) { return data.faces.flatMap(face => faceItems(data, face.wall)); }

// ---- 右欄那張卡的剖面小圖（老闆 11-29「右邊看文字不直覺，有沒有圖形」）----
// 從原牆往房間畫：左邊原牆（斜線、比層高一截，看得出是牆）、中間一層一層照比例、右邊是房間。
// 最佳化材料的區：背後換上去的那一筆（例如 VPR）灰色、底下括號寫它的名字與厚度；程式能放的那一段淺灰、底下寫還剩幾毫米；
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
    if (width >= 62) svg.append(s("text", {class: "zs-band-word", x: x + width / 2, y: TOP + H / 2 + 4}, "最佳化材料"));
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

Object.assign(window, {drawZoneMap, drawZoneFace, zoneFaceSize, drawZoneSection, zoneMapItems, zoneMapSolid, zoneMapLegend});
})();
