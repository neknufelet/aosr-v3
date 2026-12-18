/* 01 門窗在牆面圖上直接擺（老闆 12-01：「門窗是在這裡加，所以這邊會跑出跟第三步驟一樣的立面畫圖嗎？」）：打開「門窗」那一列，
   左邊那一格就地換成一面牆的立面（站在房間裡看那一面，同 03），上面四個牆名換面。點一個門窗就選中，拖它是搬、拖四角是改大小，
   一次 0.1 m、不拖出牆；放開才交給 initial_materials.js 同一條搬門窗的路（切牆、補滿、自動存檔照舊）。右欄只露選中那一個的格子。
   03 切的區只淡淡畫出來，這裡不改（區只在 03 改）。 */
(() => {
const NS = "http://www.w3.org/2000/svg", STEP = 0.1, WIDTH = 600, HEIGHT = 400, PAD = 28;
const CORNERS = {sw: [-1, -1], se: [1, -1], ne: [1, 1], nw: [-1, 1]};
const LINE = "stroke:var(--ink,#e4e5e7)", FILL = "fill:var(--panel,#3a3c41)";
const byId = (id) => document.getElementById(id);
const snap = (value) => Math.round(value / STEP) * STEP;
const round = (value) => Math.round(value * 1e4) / 1e4;
const floor4 = (value) => Math.floor(value * 1e4 + 1e-6) / 1e4;
function node(name, attrs, text) {
  const item = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value);
  if (text !== undefined) item.textContent = text;
  return item;
}
let drag = null, frame = null;  // frame：這一次畫的那一面（牆、寬高、比例）
// 開門方向（#1830）：點一下門輪流切換。鉸鏈的左右是站在房間裡看這面牆的左右（同「離左」的方向）。
const SWING_ORDER = ["in_left", "in_right", "out_right", "out_left"];
// 平面圖上畫好的門窗（拖曳用）：{group, svg, wall, id, place, axis, start, end, span, u0, sign}。
let planRecords = [], planDrag = null, suppressPlanClick = false;
// 沒有存過開門方向時照原本畫法：內開、鉸鏈在沿牆座標小的那一頭（鏡像的那面牆在畫面上就是右邊）。
const defaultSwing = (wall) => (window.elevationGeometry?.views?.[wall]?.flipU ? "in_right" : "in_left");
// 指標在平面圖上的房間座標（公尺）。
function planRoomPoint(svg, event) {
  const matrix = svg.getScreenCTM();
  if (!matrix) return null;
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  return window.planMap.toRoom(svg, [point.x, point.y]);
}
// 拖到這裡時門窗的「離左」（公尺）：沿牆挪、一次 0.1 m、夾在牆內（同牆面圖上整塊搬）。
function planNextLeft(state, point) {
  const {record} = state, size = window.elevationGeometry?.wallSize?.(record.wall);
  const width = size?.[0];
  if (!Number.isFinite(width)) return null;
  const delta = snap(point[record.axis] - state.from[record.axis]);
  return Math.min(Math.max(round(record.place.left + delta * record.sign), 0), Math.max(0, floor4(width - record.place.width)));
}
// 拖的時候整塊跟著走（還沒寫回方案）。
function previewPlan(record, left) {
  const along = (u) => {
    const t = (u - record.start[record.axis]) / record.span;
    return [record.start[0] + t * (record.end[0] - record.start[0]), record.start[1] + t * (record.end[1] - record.start[1])];
  };
  const [x0, y0] = window.planMap.toScreen(record.svg, along(record.u0));
  const [x1, y1] = window.planMap.toScreen(record.svg, along(record.u0 + (left - record.place.left) * record.sign));
  record.group.setAttribute("transform", `translate(${x1 - x0} ${y1 - y0})`);
}

// 畫面座標（離左 a、離地 b，公尺）換成圖上的點。
const at = (a, b) => [frame.left + a * frame.scale, frame.base - b * frame.scale];
function metres(svg, event) {
  const matrix = svg.getScreenCTM();
  if (!matrix || !frame) return null;
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  return [(point.x - frame.left) / frame.scale, (frame.base - point.y) / frame.scale];
}

function drawOpeningWall() {
  const svg = byId("opening-wall"), api = window.initialOpenings, geometry = window.elevationGeometry;
  if (!svg || !api || !geometry || typeof scheme === "undefined" || !scheme?.scene) return;
  const wall = api.wall();
  // 拖到一半不重畫（放開才寫回、再畫）；拖的時候換了一面（別的地方按了牆名）或換了方案（同一面牆、同一個門窗代號也算，
  // g2 A24：修前只比牆，放開就寫進換上來的那一份），這一次拖就作廢。
  if (drag && drag.wall === wall && drag.scheme === scheme) return;
  drag = null;
  const size = geometry.wallSize(wall);
  renderTabs(api, wall);
  svg.replaceChildren();
  if (!size) { frame = null; drawPlanOpenings(); return; }
  const [width, height] = size;
  const scale = Math.min((WIDTH - 2 * PAD) / width, (HEIGHT - 2 * PAD) / height);
  frame = {wall, width, height, scale, left: (WIDTH - width * scale) / 2, base: (HEIGHT + height * scale) / 2};
  const [x0, y1] = at(0, height), [x1, y0] = at(width, 0);
  svg.append(node("rect", {x: x0, y: y1, width: x1 - x0, height: y0 - y1, fill: "none", stroke: "#8a8e95", "stroke-width": 1,
                           "data-wall": wall}));
  geometry.drawWallEnds(svg, wall, x0, x1, y0 + 17);
  // 03 切的區（不是門窗的那幾塊）：淡虛線，點不到。
  const doors = new Set(api.items(wall).map(item => item.id));
  for (const box of window.elevationCut.drawnBoxes(wall).filter(item => !doors.has(item.id))) {
    const [a0, a1, b0, b1] = geometry.screenBox(geometry.views[wall], width, height, box);
    const [p, q] = at(a0, b1), [r, t] = at(a1, b0);
    svg.append(node("rect", {x: p, y: q, width: r - p, height: t - q, fill: "none", stroke: "#6b6f76", "stroke-dasharray": "4 3",
                             "pointer-events": "none"}));
  }
  const picked = api.picked();
  const count = {門: 0, 窗: 0};
  for (const item of api.items(wall)) {
    const word = item.door ? "門" : "窗";
    count[word] += 1;
    const group = node("g", {"data-opening": item.id, style: "cursor:move"});
    const {left, bottom, width: w, height: h} = item.place;
    const [p, q] = at(left, bottom + h), [r, t] = at(left + w, bottom);
    group.append(node("rect", {x: p, y: q, width: r - p, height: t - q, style: `${LINE};${FILL}`, "fill-opacity": 0.6,
                               "stroke-width": picked?.id === item.id ? 2 : 1}));
    group.append(node("text", {x: (p + r) / 2, y: (q + t) / 2 + 5, "text-anchor": "middle", "font-size": 13, style: "fill:var(--ink,#e4e5e7)",
                               "pointer-events": "none"}, `${word} ${count[word]}`));
    group.append(node("title", {}, `${item.name}：離左 ${item.place.left.toFixed(2)}、離地 ${item.place.bottom.toFixed(2)}、寬 ${w.toFixed(2)}、高 ${h.toFixed(2)} 公尺`));
    svg.append(group);
  }
  decorate(svg);
  drawPlanOpenings();
}
// 01 平面圖上也標出門窗（老闆 12-05：點家具、門窗都在平面看，門窗在平面上用門的圖示、窗的雙線標，要調高度再切到牆面）：
// 門＝開口那一段加粗、門扇一條線、開門的四分之一圓；窗＝沿牆兩條線。點一個就選中它、右欄換到「門窗」（圖不換，搬動到牆面圖）。
// 圖上是搜出來的那一間時照那一間的牆長畫（離牆角多遠照表單，超出牆的那一段不畫）。
let planShown = null;  // 最近一次畫好的 01 平面圖：{plan, unit}
const BOX_EDGES = (room) => ({
  x0: [[0, room.Ly], [0, 0]], xL: [[room.Lx, 0], [room.Lx, room.Ly]],
  y0: [[0, 0], [room.Lx, 0]], yL: [[room.Lx, room.Ly], [0, room.Ly]],
});
// 切角或內縮時，依伺服器給的牆段對應（或照 PlanWalls._effective／edges 規則對應輪廓邊）找出直牆段，不用「最靠近外框」猜。
const PLAN_RING = [["front_left", "left"], ["back_left", "back"], ["back_right", "right"], ["front_right", "front"]];
const MIN_WALL_M = 0.5, PLAN_TOL = 1e-9;
function effectiveCut(spec, room, corner) {
  const cut = spec[corner];
  if (!cut || !(cut.along_end_m > PLAN_TOL) || !(cut.along_side_m > PLAN_TOL)) return false;
  const xAxis = spec.front_wall[0] === "x";
  const depth = xAxis ? room.Lx : room.Ly, width = xAxis ? room.Ly : room.Lx;
  const quad = {
    front_left: [0, spec.left.front_inset_m],
    back_left: [depth, spec.left.back_inset_m],
    back_right: [depth, width - spec.right.back_inset_m],
    front_right: [0, width - spec.right.front_inset_m],
  };
  const endNeighbor = {front_left: "front_right", front_right: "front_left", back_left: "back_right", back_right: "back_left"};
  const sideNeighbor = {front_left: "back_left", back_left: "front_left", front_right: "back_right", back_right: "front_right"};
  const here = quad[corner], endTarget = quad[endNeighbor[corner]], sideTarget = quad[sideNeighbor[corner]];
  const endDist = Math.hypot(endTarget[0] - here[0], endTarget[1] - here[1]);
  const sideDist = Math.hypot(sideTarget[0] - here[0], sideTarget[1] - here[1]);
  if (endDist <= PLAN_TOL) return true;
  const toward = (a, b, len, dist) => (len <= PLAN_TOL ? a
    : [a[0] + (b[0] - a[0]) * (dist / len), a[1] + (b[1] - a[1]) * (dist / len)]);
  const onEnd = toward(here, endTarget, endDist, cut.along_end_m);
  const onSide = toward(here, sideTarget, sideDist, cut.along_side_m);
  return Math.hypot(onEnd[0] - onSide[0], onEnd[1] - onSide[1]) >= MIN_WALL_M - PLAN_TOL;
}
function planWallSegment(wall, room, outline, meta) {
  if (meta?.wall_segments?.[wall]) return meta.wall_segments[wall];
  const fallback = BOX_EDGES(room)[wall];
  if (!outline || outline.length < 3) return fallback;
  const spec = meta ? meta.plan : (window.planPreviewSpec?.() ?? (typeof scheme !== "undefined" ? scheme?.scene?.plan : null));
  if (!spec?.front_wall) return fallback;
  const fw = spec.front_wall;
  const back = {x0: "xL", xL: "x0", y0: "yL", yL: "y0"}[fw];
  const left = {x0: "y0", xL: "yL", y0: "xL", yL: "x0"}[fw];
  const right = {x0: "yL", xL: "y0", y0: "x0", yL: "xL"}[fw];
  const roleToBox = {front: fw, back, left, right};
  // 同 geometry/plan_walls.py PlanWalls.edges：只有真的切到（斜牆不短於 0.5 m）才出斜邊，否則當沒切。
  const edgeRoles = [];
  for (const [corner, after] of PLAN_RING) {
    if (effectiveCut(spec, room, corner)) edgeRoles.push(corner);
    edgeRoles.push(after);
  }
  if (edgeRoles.length === outline.length) {
    const index = edgeRoles.findIndex((role) => roleToBox[role] === wall);
    if (index >= 0) return [outline[index], outline[(index + 1) % outline.length]];
  }
  return fallback;
}
function filledMaterial(material) {
  if (material?.kind !== "measured_impedance") return material;
  return {...material, points: material.points.map((point) => ({...point, imag_pa_s_m: point.imag_pa_s_m ?? 0}))};
}
function openingEntryOf(material) {
  if (!material || typeof libraryEntries !== "function"
      || typeof fixedSurface !== "function" || typeof sameMaterial !== "function") return null;
  const isOpeningEntry = (entry) => (typeof zoneBuiltinIds !== "undefined" && zoneBuiltinIds.has(entry.id)
    ? /[門窗]/.test(entry.label) : entry.placement?.group === "door_window");
  const entries = [...libraryEntries("fixed"), ...libraryEntries("construction")];
  for (const entry of entries) {
    if (!isOpeningEntry(entry)) continue;
    if (material.kind === "mounted_on_wall") {
      if (entry.kind === "construction" && entry.backing === "zone_wall" && sameMaterial(entry.layers, material.layers)) return entry;
      const chosen = fixedSurface(entry);
      if (entry.kind === "fixed" && chosen?.kind === "assembly" && sameMaterial(chosen.layers, material.layers)) return entry;
      continue;
    }
    const chosen = fixedSurface(entry);
    if (chosen && (sameMaterial(filledMaterial(chosen), material) || sameMaterial(chosen, material))) return entry;
  }
  return null;
}
// 候選圖只用候選那一間自己的門窗分區，照材料種類（門／窗）認，不用表單的代號對（改名成 opening1 或補滿叫 auto1 也對）。
function candidateOpenings(wall, formItems, meta) {
  if (!meta) return formItems;
  const candZones = meta.surface_zones_by_wall?.[wall];
  if (!Array.isArray(candZones)) return [];
  const matched = [];
  for (const zone of candZones) {
    if (zone.area !== "rectangle") continue;
    const entry = openingEntryOf(zone.material);
    if (!entry) continue;
    matched.push({
      id: zone.id,
      u_m: zone.u_m,
      v_m: zone.v_m,
      door: (window.initialOpenings?.kindOf?.(entry) ?? (entry.label.includes("門") ? "door" : null)) === "door",
      name: entry.label.replace(/（[^）]*）$/, ""),
    });
  }
  return matched;
}
function drawPlanOpenings() {
  const svg = byId("plan-xy"), api = window.initialOpenings;
  svg?.querySelector(".plan-openings")?.remove();
  const map = svg && JSON.parse(svg.dataset.map || "null"), room = planShown?.plan?.room;
  if (!map || !room || !api || !svg.closest("[data-people=faint]")) return;
  const unit = planShown.unit || 1, picked = api.picked(), outline = planShown.plan.outline;
  const meta = window.searchShownPlan?.() ? window.searchShownMeta?.() : null;
  const screen = point => window.planMap.toScreen(svg, point).join(",");
  const layer = node("g", {class: "plan-openings"});
  planRecords = [];
  for (const wall of api.walls()) {
    const axis = wall[0] === "x" ? 1 : 0;
    const [start, end] = planWallSegment(wall, room, outline, meta);
    const span = end[axis] - start[axis], segLen = Math.hypot(end[0] - start[0], end[1] - start[1]);
    if (Math.abs(span) < 1e-6 || segLen < 1e-6) continue;
    const inward = [-(end[1] - start[1]) / segLen, (end[0] - start[0]) / segLen];
    const [low, high] = span > 0 ? [start[axis], end[axis]] : [end[axis], start[axis]];
    const atU = (u) => {
      const t = (u - start[axis]) / span;
      return [start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])];
    };
    for (const item of candidateOpenings(wall, api.items(wall), meta)) {
      const u0 = Math.max(low, Math.min(item.u_m[0], high)), u1 = Math.max(low, Math.min(item.u_m[1], high));
      if (u1 - u0 < 1e-6) continue;
      const p0 = atU(u0), p1 = atU(u1), leaf = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
      if (leaf < 1e-6) continue;
      const along = [(p1[0] - p0[0]) / leaf, (p1[1] - p0[1]) / leaf];
      const point = (s, depth = 0) => [p0[0] + s * along[0] + depth * inward[0], p0[1] + s * along[1] + depth * inward[1]];
      const chosen = picked?.wall === wall && picked.id === item.id;
      const width = (chosen ? 2.5 : 1.5) * unit;
      const group = node("g", {"data-plan-opening": item.id, "data-wall": wall, "data-door": item.door ? "true" : "false",
                               style: "cursor:pointer;stroke:var(--ink,#e4e5e7);fill:none", "stroke-width": width});
      // 拖曳只給方案自己的門窗（圖上是搜出來的那一間時不拖）；鉸鏈左右照牆面圖的方向。
      if (!meta && item.place) planRecords.push({group, svg, wall, id: item.id, place: item.place, axis, start, end, span, u0,
                                                sign: window.elevationGeometry?.views?.[wall]?.flipU ? -1 : 1});
      group.append(node("title", {}, `${item.name}（${wallNames[wall] ?? wall}）：沿牆 ${u0.toFixed(2)}～${u1.toFixed(2)} 公尺；高度在「牆面」圖上調`));
      // 點得到：沿牆一條透明的粗線。
      group.append(node("polyline", {points: [point(0), point(leaf)].map(screen).join(" "), stroke: "transparent",
                                     "stroke-width": 12 * unit, "pointer-events": "stroke"}));
      if (item.door) {
        // 開門方向（#1830）：鉸鏈在畫面左邊或右邊、往房內或房外開；沒有存過時照原本畫法。
        const swing = (meta ? null : api.swing?.(wall, item.id)) ?? defaultSwing(wall);
        const flip = window.elevationGeometry?.views?.[wall]?.flipU ? 1 : 0;
        const hingeAtStart = (swing.endsWith("left") ? 1 : 0) !== flip;  // 畫面左邊：沒鏡像是座標小的那頭，鏡像是大的那頭
        const depth = swing.startsWith("in") ? 1 : -1;
        const hinge = hingeAtStart ? p0 : p1, dir = hingeAtStart ? along : [-along[0], -along[1]];
        const swingPoint = (s, d = 0) => [hinge[0] + s * dir[0] + d * depth * inward[0], hinge[1] + s * dir[1] + d * depth * inward[1]];
        group.setAttribute("data-swing", swing);
        group.append(node("polyline", {points: [point(0), point(leaf)].map(screen).join(" "), "stroke-width": width * 2}));
        group.append(node("polyline", {points: [swingPoint(0), swingPoint(0, leaf)].map(screen).join(" "), "data-part": "leaf"}));
        const arc = Array.from({length: 13}, (_, k) => {
          const angle = (Math.PI / 2) * (k / 12);
          return swingPoint(leaf * Math.cos(angle), leaf * Math.sin(angle));
        });
        group.append(node("polyline", {points: arc.map(screen).join(" "), "stroke-dasharray": `${3 * unit} ${3 * unit}`, "data-part": "arc"}));
      } else {
        const gap = 3 * unit / map.scale;
        for (const depth of [-gap, gap]) group.append(node("polyline", {points: [point(0, depth), point(leaf, depth)].map(screen).join(" ")}));
        for (const s of [0, leaf]) group.append(node("polyline", {points: [point(s, -gap), point(s, gap)].map(screen).join(" ")}));
      }
      layer.append(group);
    }
  }
  // 墊在家具、喇叭與座位底下（Fable 審第 1 條）：貼牆的家具與它的選取框照樣點得到、拖得動，不被門窗那一條搶走。
  svg.insertBefore(layer, svg.querySelector("g[data-furniture], g[data-cabinet], g[data-keys], .furniture-pick"));
}
// 選中那一個畫四角小方塊（拖了改大小）。
function decorate(svg, box) {
  svg.querySelector(".opening-pick")?.remove();
  const api = window.initialOpenings, picked = api.picked();
  const item = picked && picked.wall === frame?.wall && api.items(frame.wall).find(entry => entry.id === picked.id);
  if (!item) return;
  const b = box || item.place, layer = node("g", {class: "opening-pick"});
  for (const [name, [sx, sy]] of Object.entries(CORNERS)) {
    const [x, y] = at(sx < 0 ? b.left : b.left + b.width, sy < 0 ? b.bottom : b.bottom + b.height);
    layer.append(node("rect", {x: x - 4.5, y: y - 4.5, width: 9, height: 9, "data-opening-handle": name, "stroke-width": 1.5,
                               style: `${LINE};${FILL};cursor:${sx * sy > 0 ? "nesw" : "nwse"}-resize`}));
  }
  svg.append(layer);
}
// 牆名四顆：前、後、左、右（伺服器排的牆名），按了換那一面。
function renderTabs(api, wall) {
  const tabs = byId("opening-walls");
  if (!tabs) return;
  tabs.replaceChildren(...api.walls().map(item => {
    const button = document.createElement("button");
    Object.assign(button, {type: "button", textContent: wallNames[item] ?? item, id: `opening-wall-${item}`});
    button.setAttribute("aria-pressed", String(item === wall));
    button.onclick = () => api.setWall(item);
    return button;
  }));
}

// 拖到這裡時的新框（畫面座標，公尺）：搬是整塊平移、夾在牆內；拖角是那一角跟著走、對角不動，最小邊照切框的規矩。
// 門貼著地（Astra 審 #1498 第 5 條）：只左右搬，拉角只改上緣與左右。
function nextPlace(state, point) {
  const b = state.place, {width, height} = frame, smallest = window.initialOpenings.minSide();
  const dx = snap(point[0] - state.from[0]), dy = snap(point[1] - state.from[1]);
  if (state.mode === "move") {
    const left = Math.min(Math.max(b.left + dx, Math.min(0, b.left)), Math.max(width - b.width, b.left));
    const bottom = state.door ? b.bottom : Math.min(Math.max(b.bottom + dy, Math.min(0, b.bottom)), Math.max(height - b.height, b.bottom));
    return {...b, left, bottom};
  }
  const [sx, sy] = CORNERS[state.mode];
  let [a0, a1, b0, b1] = [b.left, b.left + b.width, b.bottom, b.bottom + b.height];
  if (sx < 0) a0 = Math.min(Math.max(a0 + dx, 0), a1 - smallest); else a1 = Math.max(Math.min(a1 + dx, width), a0 + smallest);
  if (sy > 0) b1 = Math.max(Math.min(b1 + dy, height), b0 + smallest);
  else if (!state.door) b0 = Math.min(Math.max(b0 + dy, 0), b1 - smallest);
  return {left: a0, bottom: b0, width: a1 - a0, height: b1 - b0};
}
function preview(svg, state, place) {
  const rect = svg.querySelector(`g[data-opening="${CSS.escape(state.id)}"] rect`);
  const [p, q] = at(place.left, place.bottom + place.height), [r, t] = at(place.left + place.width, place.bottom);
  rect?.setAttribute("x", p); rect?.setAttribute("y", q); rect?.setAttribute("width", r - p); rect?.setAttribute("height", t - q);
  svg.querySelector(`g[data-opening="${CSS.escape(state.id)}"] text`)?.setAttribute("visibility", "hidden");
  decorate(svg, place);
}
// 寫回前捨到小數四位，捨完仍在牆內（Astra 審 #1498 第 6 條：牆寬 6.12346、貼右牆的門捨完會超出牆 0.00004）。
function tidy(place) {
  const width = Math.min(round(place.width), floor4(frame.width)), height = Math.min(round(place.height), floor4(frame.height));
  return {left: Math.max(0, Math.min(round(place.left), floor4(frame.width - width))),
          bottom: Math.max(0, Math.min(round(place.bottom), floor4(frame.height - height))), width, height};
}

window.addEventListener("DOMContentLoaded", () => {
  const svg = byId("opening-wall");
  if (!svg) return;
  const busy = () => inputBusy || document.querySelector("main").inert;
  svg.addEventListener("pointerdown", event => {
    const api = window.initialOpenings;
    if (event.button !== 0 || !frame || !api) return;
    const handle = event.target.closest?.("[data-opening-handle]"), group = event.target.closest?.("g[data-opening]");
    const picked = api.picked();
    let id, mode;
    if (handle && picked) { id = picked.id; mode = handle.dataset.openingHandle; }
    else if (group) {
      id = group.dataset.opening; mode = "move";
      if (picked?.id !== id || picked.wall !== frame.wall) api.select(frame.wall, id);
    } else { if (picked) api.select(frame.wall, null); return; }
    // 點到門窗（已經選著的那一個也算）：右欄換到「門窗」那一頁（右欄在別頁時，選取沒變不會經過 select）。
    window.showSetupTab?.("openings");
    // 選取隨時可以（只換右欄露哪一個）；頁面忙著（存檔、切牆）時不拖。
    const item = api.items(frame.wall).find(entry => entry.id === id), from = metres(svg, event);
    if (!item || !from || busy()) return;
    drag = {id, mode, from, wall: frame.wall, scheme, door: item.door, place: item.place, pointer: event.pointerId,
            pixel: [event.clientX, event.clientY], moved: false};
    event.preventDefault();
  });
  // 移動、放開、取消收在整個視窗：按下後很快甩出圖外（還沒捕捉指標）也收得到放開，不會卡在拖到一半（Astra 審 #1498 第 10 條）。
  window.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    if (event.pointerType === "mouse" && event.buttons === 0) {
      // 放開那一下落在視窗外收不到（按下不到 3 px 就甩出去放開）：滑鼠已經空手，當成手勢取消，不寫回、圖放回原樣
      // （agy 修補 L2，同家具拖曳那一支；修前之後空手移回圖上，門跟著游標跑、下一次放開就寫回去）。
      const done = drag;
      drag = null;
      if (done.moved) drawOpeningWall();
      return;
    }
    if (frame?.wall !== drag.wall) return;
    if (!drag.moved && Math.hypot(event.clientX - drag.pixel[0], event.clientY - drag.pixel[1]) < 3) return;
    const point = metres(svg, event);
    if (!point) return;
    if (!drag.moved) svg.setPointerCapture(event.pointerId);
    drag.moved = true;
    drag.next = nextPlace(drag, point);
    preview(svg, drag, drag.next);
  });
  window.addEventListener("pointerup", event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const done = drag;
    drag = null;
    if (frame?.wall !== done.wall || done.scheme !== scheme) { drawOpeningWall(); return; }  // 拖的時候換了一面或換了方案：不寫回
    const same = done.next && ["left", "bottom", "width", "height"].every(key => Math.abs(done.next[key] - done.place[key]) < 1e-9);
    if (!done.moved || !done.next || same) { drawOpeningWall(); return; }
    window.noteFormEdit?.();
    window.initialOpenings.move(frame.wall, done.id, tidy(done.next), done.mode === "move");
  });
  window.addEventListener("pointercancel", event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    drag = null;
    drawOpeningWall();  // 手勢被取消：不寫回，圖放回原樣
  });
  // 鍵盤：選中後方向鍵一次挪 0.1 m。
  svg.addEventListener("keydown", event => {
    const api = window.initialOpenings, picked = api?.picked();
    const step = {ArrowLeft: [-STEP, 0], ArrowRight: [STEP, 0], ArrowUp: [0, STEP], ArrowDown: [0, -STEP]}[event.key];
    if (!step || !picked || !frame || picked.wall !== frame.wall || busy()) return;
    const item = api.items(frame.wall).find(entry => entry.id === picked.id);
    if (!item) return;
    event.preventDefault();
    const next = nextPlace({place: item.place, from: [0, 0], mode: "move", door: item.door}, step);
    if (next.left !== item.place.left || next.bottom !== item.place.bottom) {
      window.noteFormEdit?.();
      api.move(frame.wall, picked.id, tidy(next), true);
    }
  });
  drawOpeningWall();
  // 平面圖每畫一次（改了任何一格、搜出來那一間換了）門窗跟著重標；點一個就選中它。
  const plan = byId("plan-xy");
  plan?.addEventListener("plan-drawn", event => {
    if (event.target !== plan || event.detail.vertical || event.detail.zoomed) return;
    planShown = event.detail.plan ? {plan: event.detail.plan, unit: event.detail.unit} : null;
    drawPlanOpenings();
  });
  // 平面圖上拖門窗（#1830）：沿所在的牆挪、一次 0.1 m、夾在牆內；放開才交給 initial_materials.js 同一條搬門窗的路
  // （壓到別的門窗、放不下照同一句話擋下）。按下那一下不重畫，點一下（沒拖）才選中、門再輪流換開門方向。
  const freshRecord = (wall, id) => planRecords.find(item => item.wall === wall && item.id === id) ?? null;
  plan?.addEventListener("pointerdown", event => {
    suppressPlanClick = false;  // 上一次拖曳若沒接著 click（放開在視窗外），別吃掉這一次的點擊
    if (event.button !== 0 || busy()) return;
    const group = event.target.closest?.("g[data-plan-opening]");
    const record = group && freshRecord(group.dataset.wall, group.dataset.planOpening);
    const from = record && planRoomPoint(plan, event);
    if (!from) return;
    planDrag = {wall: record.wall, id: record.id, from, pointer: event.pointerId, scheme,
                pixel: [event.clientX, event.clientY], moved: false, next: null};
  });
  window.addEventListener("pointermove", event => {
    if (!planDrag || event.pointerId !== planDrag.pointer) return;
    if (event.pointerType === "mouse" && event.buttons === 0) {  // 放開那一下落在視窗外：當成手勢取消，不寫回
      planDrag = null;
      drawPlanOpenings();
      return;
    }
    if (!planDrag.moved && Math.hypot(event.clientX - planDrag.pixel[0], event.clientY - planDrag.pixel[1]) < 3) return;
    const point = planRoomPoint(plan, event);
    if (!point) return;
    if (!planDrag.moved) {  // 真的開始拖了才選中（選中會重畫，之後的點擊已經不算數）
      planDrag.moved = true;
      window.initialOpenings.select(planDrag.wall, planDrag.id);
      window.showSetupTab?.("openings");
    }
    const record = freshRecord(planDrag.wall, planDrag.id);
    if (!record) { planDrag = null; return; }
    planDrag.next = planNextLeft({...planDrag, record}, point);
    if (planDrag.next !== null) previewPlan(record, planDrag.next);
  });
  window.addEventListener("pointerup", event => {
    if (!planDrag || event.pointerId !== planDrag.pointer) return;
    const done = planDrag;
    planDrag = null;
    if (!done.moved) return;  // 只是點一下（沒拖）：不重畫，圖上的那一個還在，接下來的 click 才點得到它
    const record = freshRecord(done.wall, done.id);
    if (done.scheme !== scheme || !record || done.next === null
        || Math.abs(done.next - record.place.left) < 1e-9) { drawPlanOpenings(); return; }
    suppressPlanClick = true;  // 拖過了：接下來那一個 click 不算點一下
    window.noteFormEdit?.();
    window.initialOpenings.move(done.wall, done.id, {...record.place, left: done.next}, true);
  });
  window.addEventListener("pointercancel", event => {
    if (!planDrag || event.pointerId !== planDrag.pointer) return;
    planDrag = null;
    drawPlanOpenings();  // 手勢被取消：不寫回，圖放回原樣
  });
  plan?.addEventListener("click", event => {
    const group = event.target.closest?.("g[data-plan-opening]");
    if (!group) return;
    if (suppressPlanClick) { suppressPlanClick = false; return; }
    // 圖上是搜出來的那一間（候選）時，點門窗不改任何東西：候選的分區代號不是目前方案的，也不切門向（#1830）。
    if (window.searchShownPlan?.()) return;
    window.initialOpenings?.select(group.dataset.wall, group.dataset.planOpening);
    window.showSetupTab?.("openings");
    // 點一下門：輪流切換開門方向（內開左 → 內開右 → 外開右 → 外開左）；窗沒有這回事。
    if (group.dataset.door === "true") window.initialOpenings?.cycleSwing?.(group.dataset.wall, group.dataset.planOpening);
  });
});
window.drawOpeningWall = drawOpeningWall;
})();
