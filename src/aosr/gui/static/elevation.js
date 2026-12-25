/* 立面圖（#1091）：站在房間裡看那一面，畫框、選框、改尺寸、刪框；每改一次交伺服器補滿其餘（/api/zone-cut）。
   吸附格距、最小邊、自動補滿的代號字首由伺服器給（/api/input-defaults 的 zone_cut），這裡不另寫一份數字。
   只換被切的那一面：方案物件原地換這一面的分區，再跟改房間尺寸一樣重問預覽與圖面——
   別面因為房間改小而對不上時，這一面照樣切得動（整份方案交接會因為別面卡住，哪一面都修不了）。 */
(() => {
let elevationWall = null;
let elevationSelected = null;
let elevationThin = [];
let mirrorWarning = null;
let movingText = "";
let showSelectionBanner = false;
const lastMirror = new WeakMap();  // 草稿失效時，照同一份方案上一次的幾何配對說明單面編輯。
const centredMessage = "已置中。要補上既有的框，請在原牆選取那一塊，按「補畫另一邊」。";
let bannerOwner = null;  // 說明條是哪一份方案上講的；換方案或對稱關掉就清（#1274）
let elevationDrawing = false;  // 正在拖框：限制判決回來先不重畫（#1111），放開滑鼠才畫
// 站在房間裡看那一面的方向住在 zone_names.js（ZONE_VIEWS，最佳化材料頁的房間圖也用同一份）。
const views = ZONE_VIEWS;
const SVG = "http://www.w3.org/2000/svg";
const movePrefix = "搬到：";
const metres = value => Number(value.toFixed(3));
function cutSpec() { return inputDefaults.zone_cut; }
function node(tag, attributes, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}
function drawWallEnds(svg, wall, left, right, y) {
  const view = zoneView(wall);
  if (view?.bottom !== "floor") return;
  const attributes = {y, class: "wall-end", "pointer-events": "none", "font-size": 13,
    fill: "var(--ink,#e4e5e7)", opacity: 0.75};
  svg.append(
    node("text", {...attributes, x: left, "text-anchor": "start", "data-end": "left"}, `← ${zoneFaceNaturalName(view.left)}`),
    node("text", {...attributes, x: right, "text-anchor": "end", "data-end": "right"}, `${zoneFaceNaturalName(view.right)} →`),
  );
}
// 牆面寬高照表單上現在填的房間尺寸（還沒交伺服器也算），讀不出正數就不畫。沒改過的格子用方案原值
// （格子裡顯示的是伺服器排過位數的字，4.41988145469 不等於 4.41988145469311），跟存檔時 collect 讀的同一份。
function roomDimensions() {
  const room = Object.fromEntries(["Lx", "Ly", "Lz"].map(key => [key, $(`room-${key}`) ? numericInput(`room-${key}`) : scheme.scene.room_m[key]]));
  return Object.values(room).every(value => Number.isFinite(value) && value > 0) ? room : null;
}
function wallSize(wall) {
  const room = roomDimensions();
  if (!room) return null;
  // 斜牆（#2026 第三棒）：寬是平面上那一段斜牆的長（伺服器給的面資料），高是房高；面資料還沒回來畫不出。
  if (isCornerFace(wall)) { const width = cornerWidth(wall); return width ? [width, room.Lz] : null; }
  return {floor: [room.Lx, room.Ly], ceiling: [room.Lx, room.Ly], x0: [room.Ly, room.Lz], xL: [room.Ly, room.Lz],
          y0: [room.Lx, room.Lz], yL: [room.Lx, room.Lz]}[wall];
}
// 方案座標（u、v）跟畫面座標（a 從左緣往右、b 從下緣往上，公尺）互換；鏡像兩次就回原值，同一支來回用。
function flip(view, width, height, u, v) {
  return [view.flipU ? width - u : u, view.flipV ? height - v : v];
}
function screenBox(view, width, height, zone) {
  const [a0, b0] = flip(view, width, height, zone.u_m[0], zone.v_m[0]);
  const [a1, b1] = flip(view, width, height, zone.u_m[1], zone.v_m[1]);
  return [Math.min(a0, a1), Math.max(a0, a1), Math.min(b0, b1), Math.max(b0, b1)];
}
function wallBox(view, width, height, a0, a1, b0, b1, id) {
  const [u0, v0] = flip(view, width, height, a0, b0);
  const [u1, v1] = flip(view, width, height, a1, b1);
  return {id, u_m: [Math.min(u0, u1), Math.max(u0, u1)], v_m: [Math.min(v0, v1), Math.max(v0, v1)]};
}
function wallZones(wall) {
  if (isCornerFace(wall)) return cornerZonesOf(wall) ?? [{area: "whole_wall"}];  // 斜牆的分區（zone_corners.js）
  return scheme.scene.surface_zones_by_wall?.[wall] ?? [{area: "whole_wall"}];
}
function drawnBoxes(wall) {
  return wallZones(wall).filter(zone => zone.area === "rectangle" && !isFillId(zone.id, cutSpec().fill_prefix))
    .map(zone => ({id: zone.id, u_m: [...zone.u_m], v_m: [...zone.v_m]}));
}
// 喇叭與座位投影到這一面：x 兩面牆看 (y, z)、y 兩面牆看 (x, z)、地板天花看 (x, y)。
function project(wall, point) {
  return wall[0] === "x" ? [point[1], point[2]] : wall[0] === "y" ? [point[0], point[2]] : [point[0], point[1]];
}
// 拖曳畫的框：先吸到畫面上的格點、夾在牆內；再把離牆邊或別框的邊不到最小邊的邊貼過去（不然補滿會剩一條太窄的縫，
// 牆寬不在格點上時最容易發生）。打數字改的框只做第二步。
function snapEdges(box, others, width, height) {
  // 跟伺服器同一把：差不到「最小邊扣容差」才貼（0.7 − 0.5 在浮點不到 0.2，那是剛好一個最小邊，不貼）。
  const reach = cutSpec().min_side_m - cutSpec().edge_merge_tol_m;
  const snapOne = (value, targets) => {
    let best = value, gap = reach;
    for (const target of targets) {
      const distance = Math.abs(value - target);
      if (distance > 0 && distance < gap) { best = target; gap = distance; }
    }
    return best;
  };
  const uTargets = [0, width, ...others.flatMap(other => other.u_m)];
  const vTargets = [0, height, ...others.flatMap(other => other.v_m)];
  return {id: box.id, u_m: box.u_m.map(value => snapOne(value, uTargets)), v_m: box.v_m.map(value => snapOne(value, vTargets))};
}
function gridSnap(value, limit) {
  const step = cutSpec().snap_m;
  return Math.min(Math.max(Number((Math.round(value / step) * step).toFixed(6)), 0), limit);
}
function boxTooSmall(box) {
  const tolerance = cutSpec().edge_merge_tol_m;
  return Math.min(box.u_m[1] - box.u_m[0], box.v_m[1] - box.v_m[0]) < cutSpec().min_side_m - tolerance;
}
function newBoxId(wall) {
  const used = new Set(wallZones(wall).map(zone => zone.id));
  let n = 1;
  while (used.has(`z${n}`)) n += 1;
  return `z${n}`;
}
function markRepeatedNote() {
  const noteLine = $("elevation-note"), top = $("elevation-banner");
  noteLine.toggleAttribute("data-repeated", !top.hidden && top.textContent === noteLine.textContent);
}
function note(text, kind) {
  const line = $("elevation-note");
  line.textContent = text; line.className = kind;
  markRepeatedNote();
}
function banner(text = "", kind = "", button = null) {
  const line = $("elevation-banner");
  line.textContent = text;
  line.className = kind;
  line.hidden = !text;
  bannerOwner = text ? scheme : null;
  if (button) line.append(button);
  markRepeatedNote();
}
function repairWords(wall, before, repair) {
  const size = wallSize(wall), view = zoneView(wall);
  const [a0, a1, b0, b1] = screenBox(view, ...size, repair);
  const vertical = repair.v_m.some((v, i) => Math.abs(v - before.v_m[i]) > cutSpec().edge_merge_tol_m);
  const fields = vertical ? repairFields("離下緣", "高", b0, b1) : repairFields("離左緣", "寬", a0, a1);
  return `改成：${fields}（${repair.action}）`;
}
// 修法那一句的起點與長度兩格，照抄回選取格要切得出同一塊：每一格至少兩位小數，不夠準就一位一位加，加到跟伺服器給的差在
// 併邊容差（edge merge tolerance，兩條邊算同一條的距離）以內；兩格都照抄時終點是兩格相加，各差一點會疊起來，合起來也要在
// 容差以內，不夠就兩格各再加一位。寫出來是零的不帶負號（-0.00）（#1468 分區線審查 L3）。
function repairFields(startWord, sizeWord, start, end) {
  const tol = cutSpec().edge_merge_tol_m, size = end - start;
  const shown = (value, digits) => Number(value.toFixed(digits));
  const digitsFor = value => {
    let digits = 2;
    while (Math.abs(shown(value, digits) - value) > tol) digits += 1;
    return digits;
  };
  let startDigits = digitsFor(start), sizeDigits = digitsFor(size);
  while (Math.abs(shown(start, startDigits) + shown(size, sizeDigits) - end) > tol) { startDigits += 1; sizeDigits += 1; }
  const text = (value, digits) => {
    const written = value.toFixed(digits);
    return shown(value, digits) === 0 ? written.replace("-", "") : written;
  };
  return `${startWord} ${text(start, startDigits)}、${sizeWord} ${text(size, sizeDigits)}`;
}
function repairButton(wall, before, repair) {
  const button = document.createElement("button");
  button.type = "button"; button.textContent = "照這樣改";
  button.onclick = () => {
    if (!window.zoneSymmetry.isOn()) { banner(); return; }  // 對稱已經關了：照這樣改只會改一邊，不送
    const {id, u_m, v_m} = repair, after = {id, u_m, v_m};
    const boxes = drawnBoxes(wall).map(b => b.id === id ? after : b);
    action(() => cutWall(wall, boxes, () => { elevationSelected = id; }, {before, after}, {repairing: true}));
  };
  return button;
}
function resultBanner(warning) {
  const {wall, before, repair, summary, message, kind} = warning;
  if (warning.singleWall) note("", "");
  banner(summary || message, kind, repair ? repairButton(wall, before, repair) : null);
}
// 尺寸確定時一趟重算六面。回覆只換座標，材料和以區代號記的做法繼續用原件。
const resizeProblems = new Map();
let resizeRequest = null;
let resizePending = null;
// 分區沒跟著房間調成（請求失敗）：房間已是新尺寸、分區還是舊的，同一個尺寸再填一次不算改動（room_range.js 不發 change）。
// 記成狀態、每次畫尺寸那一行都帶「再調一次」，照現在的尺寸重送；換方案或再送一次就清掉（#1268-c）。
let resizeFailed = null;
function resizeRetry() {
  if (!resizeFailed || resizeFailed.live !== scheme) return [];
  const button = document.createElement("button");
  button.type = "button"; button.textContent = "再調一次";
  button.onclick = () => { if (!resizePending) resizeRoom(); };
  return [`。${resizeFailed.words}`, button];
}
// 01 改切角的斜牆分區縮放（zone_corners.js 的 pendingCornerResize）也算在內：換方案、存檔、離開前、圖面檢查、開始最佳化材料都先等它
// 落地（#2063 R2 擋項 A：修前離開前那一次存檔不等，拿新切角配舊分區去存、422 跳「存不進去」）。兩樣都不會失敗。
window.pendingRoomResize = () => {
  const corner = window.pendingCornerResize?.() ?? null;
  return resizePending && corner ? Promise.all([resizePending, corner]) : resizePending ?? corner;
};
// 存好之後把設計設定換成存下去的那一份（zone_modes.js）：只差名字與整理過的寫法，不算下一個改動，「清掉這一面」的復原照留。
window.swapZoneDesignKeepingClearUndo = design => {
  const undoable = clearUndoable();
  zoneDesign = design;
  if (undoable) clearedWall.print = undoPrint();
};

async function applyRoomResize(live, request) {
  const changes = await request;
  if (live !== scheme || request !== resizeRequest) return;
  if (typeof changes.refused === "string") { refuseRoomResize(changes); return; }
  let moved = false;
  for (const [wall, change] of Object.entries(changes)) {
    if (change.scaled) resizeFitted.set(wall, zoneDesignGeneration); else resizeFitted.delete(wall);
    if (change.blocked) {
      resizeProblems.set(wall, {...change, generation: zoneDesignGeneration});
      continue;
    }
    resizeProblems.delete(wall);
    if (!change.zones) continue;
    for (const zone of wallZones(wall)) {
      const next = change.zones[zone.id];
      window.zoneOverviewResized(wall, zone, next);
      Object.assign(zone, next);
    }
    moved = true;
  }
  // 分區座標是程式換的、不發 input：改動號碼在這裡加一（同 app.js 程式挪喇叭座位那兩處），自動存檔才會再存一次。
  // 上一趟調整失敗時新房間配舊分區存不進去、記成「沒存成」；按「再調一次」成功之後號碼沒變，自動存檔一直當成同一份跳過
  // （逐塊審主線第五步 agy 5a N2）。
  if (moved) { ++editRevision; runEdited = true; }
  // 每一區的新座標由下面重畫立面圖時一起寫進第 2 段右欄「每一區的位置與大小」（#1265 單元 3：牆面表單不再列分區的牆）。
  // 先畫後問（同 applyCut）：上一版判決對的是舊尺寸；走到這裡 request 還是最新那一次，resizeRoom 的 finally 一定接著重問
  // （#1265 單元 3 之二收尾追加第 4 條順手查到的）。
  staleZoneLimits();
  renderElevation();
  window.renderZoneOverview();
}
function resizeRoom() {
  resizeRequest = null;
  resizePending = null;
  resizeFailed = null;
  const zones = scheme.scene.surface_zones_by_wall;
  const room = roomDimensions();
  const pending = room && zones && Object.values(zones).some(entries => entries[0].area === "rectangle");
  // 斜牆分區（#2026 第三棒）：房高改了也照比例縮放；沒有直牆分區時也走這一趟。
  const corners = Boolean(room && scheme.scene.plan?.corner_zones);
  // 第 2 段的清掉／復原那一格與右欄清單（「改這一區 ▸」）也一起鎖（#1265 單元 3 審查設計洞 3：同時點會跟調尺寸改同一份分區）。
  // 舊做法表（elevation-zones）拆了（#1265 單元 3 之二第二趟），不在這張單上。
  const editors = ["walls", "elevation", "elevation-selected", "elevation-clear-slot", "elevation-list"].map($);
  // 框的拖曳起點、數字欄與牆面材料要等新座標，房間尺寸格仍可繼續改。
  for (const editor of editors) editor.inert = Boolean(pending || corners);
  if (!pending && !corners) { refreshZoneLimits(); return; }
  const live = scheme, height = corners ? cornerZonesHeight() : null;
  // 斜牆分區縮得過去才縮直牆（#2063 R1 第 7 項）：先問斜牆那一支，被拒就把房高改回分區現在合的那一個、一面都不縮
  // （先縮了直牆再縮回去，比例換算來回不會逐位回到原值）。
  const refusal = corners ? cornerResizeRefusal() : Promise.resolve("");
  const request = refusal.then(refused => refused ? {refused, height}
    : pending ? api("/api/zone-resize", "POST", {scene: {room_m: room, surface_zones_by_wall: zones}}) : {});
  resizeRequest = request;
  const walls = applyRoomResize(live, request);
  resizePending = (corners ? walls.then(() => applyCornerResize(live, request)) : walls).catch(error => {
    if (request !== resizeRequest || live !== scheme) return;
    resizeFailed = {live, words: `分區尺寸沒有調整：${errorText(error)}`};
    note(resizeFailed.words, "notice");
    renderElevation();
  }).finally(() => {
    if (request !== resizeRequest) return;
    resizePending = null;
    for (const editor of editors) editor.inert = false;
    refreshZoneLimits();
    action(updateMultiples);
    action(updateInputPreview);
  });
}

// 房高改了、斜牆分區縮不過去：房高那一格（與範圍）改回分區現在合的那一個，講伺服器那一句（只寫「左前斜牆」這種叫法）。
function refuseRoomResize({refused, height}) {
  if (height !== null) window.restoreRoomSize?.("Lz", height);
  collect();
  say(refused, "notice");
  note(refused, "notice");
  renderElevation();
  window.renderZoneOverview();
}
// 斜牆分區跟著房高縮放（zone_corners.js 的 resizeCornerZones）；跟直牆同一套：只認最新那一次、程式換的座標也算一次改動。
async function applyCornerResize(live, request) {
  if (typeof (await request).refused === "string") return;  // 縮不過去：上面那一支已經改回房高
  const still = () => live === scheme && request === resizeRequest;
  const {moved, message} = await resizeCornerZones(still);
  if (!still()) return;
  if (moved) { ++editRevision; runEdited = true; }
  if (message) note(message, "notice");
  staleZoneLimits();
  renderElevation();
  window.renderZoneOverview();
}
// 房間改小、框放不進去：伺服器整面照比例縮進牆內（KKT 12-01：能自己解就不要叫人一區一區改），那一面的尺寸那一行講一句。
// 跟擋下的那一句一樣只認同一版分區（切過、換過做法就不再講）。
const resizeFitted = new Map();
function resizeFittedWords(wall) {
  return resizeFitted.get(wall) === zoneDesignGeneration ? "分區照比例縮進牆內了" : "";
}
function resizeProblem(wall) {
  const issue = resizeProblems.get(wall);
  if (!issue || issue.generation !== zoneDesignGeneration || !wallZones(wall).some(zone => zone.id === issue.blocked)) return "";
  return `${zoneCalled(wall, issue.blocked)}${issue.reason}，這一面的分區沒有跟著改`;
}
// 交伺服器切這一面；成功才原地換掉這一面的分區。等回覆時整頁鎖住（同交接），免得半路又改了別格被畫面蓋掉。
let pendingMirror = null;
window.pendingMirrorCut = () => pendingMirror;

// cut：真的切了之後、等圖面檢查之前要同步做的事（清掉的復原快照在這裡記：applyCut 結束時頁面已解鎖，等 /api/plan 的空檔
// 人可以改別格，等檢查回來才記就會把改完的樣子當成清掉後那一刻，檢查丟錯則整個沒記到；#1265 單元 3 審查設計洞 1）。
async function cutWall(wall, boxes, done, change, {repairing = false, cut, keepFillIds = false} = {}) {
  if (inputBusy) { note("上一個改動還在處理，請稍等再切", "notice"); return false; }
  const mirror = change && window.zoneSymmetry.isOn() ? change : null;
  const unlock = window.lockZoneCut();
  const applied = applyCut(wall, boxes, done, mirror, repairing, keepFillIds);
  if (mirror && !pendingMirror) pendingMirror = applied;
  let outcome;
  try {
    outcome = await applied;
    if (outcome) cut?.();
  } finally {
    if (pendingMirror === applied) pendingMirror = null;
    unlock(outcome === "ok");
  }
  if (outcome) await refreshPlan();
  return Boolean(outcome);  // 清掉這一面的切法要知道真的切了沒（沒切就不給復原）
}

function cutZoneLabel(surface) {
  const [face, key] = surface.split("@");
  const label = zoneLabels(face).get(key);
  return label.name;
}

// 切牆時一起送每一區記的做法：框外重補時做法不同的兩區不併成一塊（Astra 再審 #1473 r1-2：修前併了，一角的做法跟上限掉了）。
// 只送有記做法的那幾面；一面都沒有就不送，請求跟以前逐位相同。
function cutZoneSettings() {
  const walls = Object.entries(zoneDesign?.zones ?? {}).filter(([, zones]) => zones && Object.keys(zones).length);
  return walls.length ? Object.fromEntries(walls) : null;
}
// 這一面開著還沒套用的實測阻抗草稿就不切：放開時（applyCut）與拖著時的預覽（mirrorPreview）講同一句。
const sourceDraftWords = wall => `${zoneFaceNaturalName(wall)}有還沒套用的實測阻抗草稿：先套用或取消，再切這一面`;
async function applyCut(wall, boxes, done, mirror, repairing, keepFillIds) {
  if (isCornerFace(wall)) return applyCornerCut(wall, boxes, done, window.zoneSymmetry.isOn() && Boolean(mirror));
  if (measuredDrafts[wall]) { note(sourceDraftWords(wall), "notice"); return; }
  const draft = wallDocument();
  showSelectionBanner = false; mirrorWarning = null; banner();
  inputBusy = true;
  document.querySelector("main").inert = true;
  let data, changedWalls, message = "", kind = "ok", fields = "", repairBefore = null;
  const payload = {scheme: draft, wall, boxes};
  if (keepFillIds) payload.keep_fill_ids = true;
  const settings = cutZoneSettings();
  if (settings) payload.zone_settings = settings;
  if (mirror) payload.mirror = {...mirror, protected_walls: Object.keys(measuredDrafts)};
  if (mirror?.before && !mirror.complete) payload.mirror.previous_pair = previousPair(wall, mirror.before.id);
  try {
    let response;
    ({response, data} = await reply(fetch("/api/zone-cut", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)})));
    if (!response.ok) {
      elevationThin = data.thin || [];
      renderElevation();
      const reason = data.display_error || `${data.error || problemLines(data.problems)}${elevationThin.length ? "（紅色虛線是太窄的那幾條）" : ""}`;
      const message = data.opening_near_partition
        ? `門窗太靠近分區邊界：請貼齊邊界，或至少留 ${cutSpec().min_side_m} 公尺。`
        : `沒有切：${reason}`;
      note(message, "notice");
      if (mirror) banner($("elevation-note").textContent, "notice");
      return;
    }
    const changes = mirror ? data.walls : {[wall]: data};
    // 舊分區套回覆後會重編；先用畫面共用的牆名、號碼與位置名解讀伺服器給的舊來源代號。
    const inheritedNotes = [...new Set(Object.entries(changes).flatMap(([face, cut]) =>
      (cut.freed_from ?? []).map(piece => `空出來那一塊接了${zoneCalled(face, piece.source)}的材料`)))].join("；");
    // 底下先改寫分區、renderWalls 先畫、判決後問：上一版判決（配對、上限）對的是切之前，改寫第一格之前就標好（#1265 單元 3 之二
    // 第二趟追加第 1 條；收尾第二趟 D1 從改寫之後挪上來：中間組字那一段萬一丟錯，分區已經換了、判決卻還算新鮮）。
    // 沒切到任何一面（changes 空的）不標：那一路不重問，標了會一直「核對中」。
    if (Object.keys(changes).length) staleZoneLimits();
    if (Object.keys(changes).length && !scheme.scene.surface_zones_by_wall) {
      scheme.scene.surface_zones_by_wall = draft.scene.surface_zones_by_wall;
      delete scheme.scene.impedance_pa_s_per_m_by_wall;
    }
    const named = surface => zoneCalled(...surface.split("@"));
    if (data.deleted_partner) {
      message = `刪掉 ${cutZoneLabel(`${wall}@${mirror.before.id}`)}，${cutZoneLabel(data.deleted_partner)} 因為左右對稱一起刪了`;
    }
    const first = mirror?.before ? zoneCalled(wall, mirror.before.id) : "";
    for (const [face, cut] of Object.entries(changes)) {
      scheme.scene.surface_zones_by_wall[face] = cut.zones;
      remapZoneDesign(face, cut.inherited);
      resizeProblems.delete(face);
    }
    if (Object.keys(changes).length) rememberCutPair(wall, payload.mirror, data);
    // 修法的「改前」要用套用切牆之後牆上的那一塊（新畫的框這時才在清單裡）。
    const repair = mirror ? data.repairs?.[0] : null;
    if (repair) {
      repairBefore = drawnBoxes(wall).find(b => b.id === mirror.after?.id);
      fields = repairWords(wall, repairBefore, repair);
    }
    if (data.invalid_scheme || data.single_wall) {
      kind = data.source_edit ? "ok" : "notice";
      message = data.message;
    } else if (data.message) {
      kind = "notice";
      message = data.message.replaceAll("{first}", mirror.after ? named(data.first) : first);
      if (data.other) {
        const [face, key] = data.other.split("@");
        message = message.replaceAll("{other}", named(data.other))
          .replaceAll("{other_number}", zoneLabels(face).get(key).numberText)
          .replaceAll("{first_number}", zoneLabels(wall).get(mirror.after.id).numberText);
      }
      if (fields) message += `${message.endsWith("。") ? "" : "。"}${fields}。`;
      if (changes[wall]) message += `（${zoneFaceNaturalName(wall)}切成 ${changes[wall].zones.length} 區）`;
    } else if (repairing && (data.centred || data.paired)) {
      const firstLabel = cutZoneLabel(wall + "@" + mirror.after.id);
      message = data.centred ? `改好了：${firstLabel} 自己對稱` : `改好了：兩邊都在，${firstLabel}、${cutZoneLabel(data.paired)}`;
    } else if (data.completed) {
      message = `補好了：${cutZoneLabel(data.completed)}`;
    }
    if (inheritedNotes) message = [message, inheritedNotes].filter(Boolean).join("；");
    if (mirror && message) {
      const summary = fields ? `${data.cause}。${fields}` : data.reason;
      mirrorWarning = {owner: scheme, generation: zoneDesignGeneration, wall, before: repairBefore, repair, summary,
        message, kind, singleWall: data.single_wall, blocked: data.blocked};
    }
    if (!Object.keys(changes).length) { renderElevation(); return; }
    changedWalls = changes;
    data = changes[wall] ?? Object.values(changes)[0];
    elevationThin = [];
  } finally {
    document.querySelector("main").inert = false;
    inputBusy = false;
  }
  if (done) done(data);
  renderWalls();
  if (message) note(message, kind);
  else note(Object.entries(changedWalls).map(([face, cut]) => {
    const filled = cut.filled_ids.length;
    return cut.zones[0].area === "whole_wall" ? `${zoneFaceNaturalName(face)}回到整面一區`
      : `${zoneFaceNaturalName(face)}切成 ${cut.zones.length} 區：畫的 ${cut.zones.length - filled} 區、自動補 ${filled} 區`;
  }).join("；"), "ok");
  if (mirrorWarning) resultBanner(mirrorWarning);
  else if (mirror) banner($("elevation-note").textContent, kind);
  markStale();
  action(updateMultiples);
  action(updateInputPreview);
  return mirrorWarning?.summary ? "notice" : kind;
}
// 切一面斜牆（#2026 第三棒）：交伺服器切（/api/corner-zone-cut），成功才寫回 scene.plan.corner_zones。
// mirror：「兩邊一起畫」開著，對面那一角照第一棒的鏡射座標一起切；兩面寬不一樣伺服器只切這一面、回一句（不露代號）。
async function applyCornerCut(wall, boxes, done, mirror) {
  const draft = wallDocument();
  showSelectionBanner = false; mirrorWarning = null; banner();
  inputBusy = true;
  document.querySelector("main").inert = true;
  let data;
  try {
    data = await requestCornerCut(draft, wall, boxes, mirror);
    if (data.error) {
      elevationThin = data.thin;
      renderElevation();
      note(`沒有切：${data.error}`, "notice");
      if (mirror) banner($("elevation-note").textContent, "notice");
      return;
    }
    staleZoneLimits();  // 先標舊、再改寫（同 applyCut）
    acceptCornerCut(data.walls);
    resizeProblems.delete(wall);
    elevationThin = [];
  } finally {
    document.querySelector("main").inert = false;
    inputBusy = false;
  }
  if (done) done(data.walls[wall]);
  renderWalls();
  const words = Object.entries(data.walls).map(([face, cut]) => cut.zones.length === 1 ? `${zoneFaceNaturalName(face)}回到整面一區`
    : `${zoneFaceNaturalName(face)}切成 ${cut.zones.length} 區`).join("；");
  const kind = data.message ? "notice" : "ok";
  note([words, data.message].filter(Boolean).join("。"), kind);
  if (mirror) banner(data.message ?? "", kind);
  markStale();
  action(updateMultiples);
  action(updateInputPreview);
  return kind;
}
function pointerMetres(svg, event, geometry) {
  const point = svg.createSVGPoint();
  point.x = event.clientX; point.y = event.clientY;
  const local = point.matrixTransform(svg.getScreenCTM().inverse());
  const a = (local.x - geometry.pad) / geometry.scale;
  const b = geometry.height - (local.y - geometry.pad) / geometry.scale;
  return [Math.min(Math.max(a, 0), geometry.width), Math.min(Math.max(b, 0), geometry.height)];
}
// 一次拖曳（畫框、搬框共用）：按下就抓住指標、標「正在拖」，放開才走 complete。瀏覽器沒等放開就收回指標（觸控被取消），
// 或拖到一半立面圖被重畫（焦點留在房間尺寸格時按方向鍵），都拆掉監聽、標回沒在拖、整張重畫（預覽框與拖到半路的框回原位），
// 不留一個等下一次點擊才觸發的收尾（#1168 審查：框卡在半路，之後點一下就被搬走；畫框留著預覽框同樣）。
// 收著的限制判決在拖曳結束（不管走哪條路）之後才畫：收尾要用的這張圖在那之前不能換掉。
let dropDrag = null;
function trackDrag(svg, event, move, complete, cancelled = () => {}) {
  const line = $("elevation-note"), previous = [line.textContent, line.className];
  movingText = ""; showSelectionBanner = false;
  mirrorWarning = null; banner();
  let live = true;
  const stop = () => {
    if (!live) return false;
    live = false; dropDrag = null; movingText = ""; banner();
    if (!line.textContent || line.textContent.startsWith("放開後") || line.textContent.startsWith("鏡像預覽")) note(...previous);
    svg.removeEventListener("pointermove", move);
    svg.removeEventListener("pointerup", finish);
    svg.removeEventListener("lostpointercapture", lost);
    return true;
  };
  const endDrawing = () => { if (!elevationDrawing) return; elevationDrawing = false; zoneLimitsDragEnded(); };
  const finish = ended => {
    if (!stop()) return;
    try { complete(ended); } finally { endDrawing(); }
  };
  const lost = () => { if (stop()) { cancelled(); endDrawing(); renderElevation(); } };
  dropDrag = () => { if (stop()) { cancelled(); endDrawing(); } };  // 重畫的那一支自己會畫
  svg.setPointerCapture(event.pointerId);
  elevationDrawing = true;
  svg.addEventListener("pointermove", move);
  svg.addEventListener("pointerup", finish);
  svg.addEventListener("lostpointercapture", lost);
}
function symmetryResult() {
  // 整間房關著、只有這一次切區要跟（#2165）：配對那一份是關的，鏡子在哪看 cut_mirror。
  return window.zoneSymmetry.isOn() && zoneLimitsFresh() ? zoneLimits.cut_mirror ?? zoneLimits.symmetry : null;
}
// 對稱開著、限制判決還在路上（或標了舊還沒重問）：這時看不出一塊框跟不跟另一邊，搬框與拉把手也先交給預覽記下落點，
// 判決回來再照 followsEdit 決定要不要問（#1468 分區線審查 L1，#1275 第 5 條只修了畫新框）。
function mirrorVerdictPending() { return window.zoneSymmetry.isOn() && !zoneLimitsFresh(); }
function mirrorLayout() {
  return JSON.stringify(Object.keys(views).map(drawnBoxes));
}
function rememberCutPair(wall, change, data) {
  if (!change?.after) return;
  const source = wall + "@" + change.after.id, partner = data.paired || data.completed;
  if (!partner) {
    if (change.previous_pair !== "unpaired") return;
    // 已確認落單的框單面改尺寸後，只有現場確實沒有第二個候選框，才能繼續記它落單。
    // 地板與天花只映回同面，直牆則可能映回同面或同軸的另一面。
    const parallel = Object.keys(views).filter(face => face[0] === wall[0]);
    if (parallel.some(face => drawnBoxes(face).some(box => face !== wall || box.id !== change.after.id))) return;
  }
  const partners = partner ? {[source]: partner, [partner]: source} : {[source]: null};
  lastMirror.set(scheme, {layout: mirrorLayout(), partners, left: data.left_wall, complete: false});
}
function previousPair(wall, id) {
  const last = lastMirror.get(scheme);
  if (!last || last.layout !== mirrorLayout()) return;
  const key = wall + "@" + id, other = last.partners[key]?.split("@")[0];
  if (other === wall) return "same_wall";
  if (other) return wall === last.left ? "left" : "right";
  if (last.complete || Object.hasOwn(last.partners, key)) return "unpaired";
}
function mirrorBox(wall, box) {
  const result = symmetryResult();
  if (!result?.axis) return null;
  const [target, flip] = result.projections[wall];
  if (!flip) return result.axis.centred ? {wall: target, box} : null;
  const edges = flip + "_m", twice = 2 * result.axis.across_m;
  return {wall: target, box: {...box, [edges]: [twice - box[edges][1], twice - box[edges][0]]}};
}
function selfMirrored(wall, box) {
  const mirror = mirrorBox(wall, box);
  return mirror?.wall === wall && ["u_m", "v_m"].every(k => box[k].every((x, i) =>
    Math.abs(x - mirror.box[k][i]) <= symmetryResult().pair_within_m + 1e-9));
}
function followsEdit(wall, id) {
  const result = symmetryResult(), key = `${wall}@${id}`;
  const offsetSide = result?.axis && !result.axis.centred && result.projections[wall][0] !== wall;
  return offsetSide || result?.partners?.[key] || result?.placement_refusals?.[key];
}
function svgBox(view, g, box) {
  const [a0, a1, b0, b1] = screenBox(view, g.width, g.height, box);
  return {x: g.pad + a0 * g.scale, y: g.pad + (g.height - b1) * g.scale, width: (a1 - a0) * g.scale, height: (b1 - b0) * g.scale};
}
// 搬框時提示列已經寫著「搬到：…（放開才切）」：預覽的判決接在後面，不蓋掉它。
function previewNote(text, kind, summary = text) {
  note([movingText, text].filter(Boolean).join("；"), kind);
  banner(summary, kind);
}
function drawMirrorPreview(svg, wall, g, mirror, reason) {
  svg.querySelector(".mirror-preview")?.remove();
  if (!mirror || mirror.wall !== wall) return;
  const bounds = svgBox(zoneView(wall), g, mirror.box);
  const group = node("g", {class: "mirror-preview"});
  group.append(node("rect", bounds));
  svg.append(group);
  if (reason === null) { group.classList.add("pending"); return; }
  if (reason) group.classList.add("refused");
  if (!reason && (bounds.width <= 40 || bounds.height <= 34)) return;
  // 完全超出圖外時，標字仍留在看得到的那一側。
  const x = Math.min(Math.max(bounds.x + bounds.width / 2, 24), svg.viewBox.baseVal.width - 24);
  const y = Math.min(Math.max(reason ? bounds.y + bounds.height - 6 : bounds.y + 18, 16), svg.viewBox.baseVal.height - 5);
  const lines = reason ? ["放不下"] : ["放開後", "這裡跟著出現"];
  lines.forEach((line, i) => group.append(node("text", {x, y: y + i * 15, "text-anchor": "middle"}, line)));
  const axis = svg.querySelector(".mirror-axis text");
  if (reason && axis) {
    const label = group.querySelector("text"), a = axis.getBBox(), b = label.getBBox();
    if (b.x < a.x + a.width && a.x < b.x + b.width && b.y < a.y + a.height && a.y < b.y + b.height) {
      label.setAttribute("y", a.y + a.height + b.height + 2);
    }
  }
}
// 每次拖曳只取一次草稿，一次最多一個請求。等待時的新落點取代舊的；放開、取消或換圖後，舊回覆失效。
function checkPlacement(scheme, wall, boxes, before, after, complete = false) {
  const mirror = {before, after, complete, protected_walls: Object.keys(measuredDrafts)};
  const settings = cutZoneSettings();
  return api("/api/zone-mirror-check", "POST", {scheme, wall, boxes, mirror, ...(settings ? {zone_settings: settings} : {})});
}
// follows：判決回來後這一塊還跟不跟另一邊（畫新框一律跟；搬框、拉把手照 followsEdit）。
function mirrorPreview(svg, wall, g, before = null, follows = () => true) {
  if (isCornerFace(wall)) return () => {};  // 斜牆的鏡射照第一棒的座標整面抄，放開才切，不另做拖曳預覽
  let draft, others, latest, checking = false;
  const live = position => position === latest && dropDrag === position.drag && svg.isConnected;
  async function check() {
    checking = true;
    try {
      while (latest?.ask && live(latest)) {
        const position = latest;
        const {box, mirror} = position;
        try {
          draft ??= wallDocument();
          others ??= drawnBoxes(wall).filter(peer => peer.id !== box.id);
          const data = await checkPlacement(draft, wall, [...others, box], before, box);
          if (!live(position)) continue;
          let reason = data.other && data.reason ? data.reason.replaceAll("{other}", zoneCalled(...data.other.split("@"))) : data.reason;
          // 伺服器有幾句原因是接在「{first}」後面寫的（「的對面還有實測阻抗草稿」）；預覽沒有那一段，補成「這一塊」。
          if (reason?.startsWith("的")) reason = `這一塊${reason}`;
          drawMirrorPreview(svg, wall, g, data.source_refused ? null : mirror, reason ?? "");
          if (data.single_wall) {
            position.note = ["", "notice", `放開後，${reason}`];
          } else if (reason) {
            const repair = data.repairs?.[0];
            const shown = repair ? `${data.cause}。${repairWords(wall, box, repair)}` : reason;
            const full = data.source_refused ? `放開後不會切：${shown}` : mirror ? `放開後另一邊不會跟著畫：${shown}` : `放開後，${shown}`;
            position.note = [full, "notice", repair ? `放開後：${shown}` : (data.cause && !mirror ? data.cause : full)];
          } else if (position.centred) position.note = null;
          else if (mirror && mirror.wall !== wall) position.note = [`放開後，${zoneFaceNaturalName(mirror.wall)}同一個位置跟著出現`, ""];
          else position.note = ["放開後，另一邊跟著出現", ""];
        } catch (error) {
          if (!live(position)) continue;
          drawMirrorPreview(svg, wall, g, mirror, errorText(error));
          position.note = [`鏡像預覽無法確認：${errorText(error)}`, "notice"];
        }
        if (position.note) previewNote(...position.note);
        break;
      }
    } finally { checking = false; }
  }
  // 等到判決新鮮或這個落點作廢：先標「之前的不算」、過一下才重問的空檔裡，手上那一次已經收下（settledZoneLimits 立刻回），
  // 新的一次還沒出去，等下一個畫面再看（#1275-5）。
  async function untilFresh(waiting) {
    while (live(waiting) && !zoneLimitsFresh()) {
      await settledZoneLimits();
      if (!zoneLimitsFresh()) await new Promise(resolve => requestAnimationFrame(resolve));
    }
  }
  const place = box => {
    const axis = symmetryResult()?.axis;
    if (!axis && (!window.zoneSymmetry.isOn() || zoneLimitsFresh())) return;
    const key = JSON.stringify(box);
    if (latest?.key === key) {
      if (latest.note) previewNote(...latest.note);
      return;
    }
    const line = $("elevation-note");
    if (line.textContent.startsWith("放開後") || line.textContent.startsWith("鏡像預覽")) note("", "");
    banner();
    if (measuredDrafts[wall]) {
      // 放開時 applyCut 不切這一面：預覽不問伺服器、不畫鏡像框，直接講同一句（#1275-4）。
      svg.querySelector(".mirror-preview")?.remove();
      latest = {key, box, drag: dropDrag, note: [`放開後不會切：${sourceDraftWords(wall)}`, "notice"]};
      previewNote(...latest.note);
      return;
    }
    if (!axis) {
      // 限制判決還在路上（沒有新鮮的對稱軸）：記下這一個落點（之前落點的回覆就作廢），判決新鮮了還停在這裡就補問一次；
      // 放開、取消或換圖後 live 不成立，不補（#1275-5）。
      svg.querySelector(".mirror-preview")?.remove();
      const waiting = {key, box, drag: dropDrag};
      latest = waiting;
      void untilFresh(waiting).then(() => { if (live(waiting) && symmetryResult()?.axis) { latest = null; if (follows()) place(box); } });
      return;
    }
    // 置中（自己對稱）的框沒有鏡像虛線框要畫，可是這一面照樣試切：疊到別框拖著時就講（#1275-8）。
    const centred = selfMirrored(wall, box), checkBox = !boxTooSmall(box);
    const mirror = checkBox && !centred ? mirrorBox(wall, box) : null;
    drawMirrorPreview(svg, wall, g, mirror, null);
    latest = checkBox ? {key, box, mirror, centred, drag: dropDrag, ask: true} : null;
    if (latest && !checking) void check();
  };
  return place;
}
function showSymmetry(svg, wall, g, layout) {
  const result = symmetryResult();
  if (!result?.axis) return;
  const {width, height, scale, pad} = g;
  const [target, flipAxis] = result.projections[wall];
  if (target !== wall) return;
  const vertical = flipAxis === "u";
  const [a, b] = flip(zoneView(wall), width, height, result.axis.across_m, result.axis.across_m);
  const x = pad + a * scale, y = pad + (height - b) * scale;
  const axis = node("g", {class: "mirror-axis"});
  axis.append(node("line", vertical ? {x1: x, x2: x, y1: pad, y2: pad + height * scale}
    : {x1: pad, x2: pad + width * scale, y1: y, y2: y}),
    node("text", {x: vertical ? x + 5 : pad + 5, y: vertical ? pad + 15 : y - 5}, MIRROR_LINE_WORDS));
  svg.append(axis);
  const drawn = new Map(drawnBoxes(wall).map(box => [wall + "@" + box.id, svgBox(zoneView(wall), g, box)]));
  for (const [key, first] of drawn) {
    const partner = result.partners[key], other = drawn.get(partner);
    if (!other || key >= partner) continue;
    const [lo, hi] = [first, other].sort((l, r) => vertical ? l.x - r.x : l.y - r.y);
    const x1 = vertical ? lo.x + lo.width : lo.x + lo.width / 2, y1 = vertical ? lo.y + lo.height / 3 : lo.y + lo.height;
    const x2 = vertical ? hi.x : hi.x + hi.width / 2, y2 = vertical ? hi.y + hi.height / 3 : hi.y;
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    const labelX = mx + (vertical ? 0 : 9), anchor = vertical ? "middle" : "start";
    const obstacles = layout.flatMap(marker => [marker.mark, marker.label]);
    for (const badge of svg.querySelectorAll(".zone-number ellipse")) {
      const {x, y, width, height} = badge.getBBox();
      obstacles.push({left: x, right: x + width, top: y, bottom: y + height});
    }
    const labelY = [my - 12, my + 24, my - 32, my + 44, my - 52].find(at =>
      at >= pad + LABEL_PX && at <= pad + height * scale &&
      !obstacles.some(obstacle => boxesOverlap(textBox(labelX, at, "左右對稱", anchor), obstacle))) ?? my - 12;
    const bend = vertical ? 2 * (labelY + 6 - my) : 0;
    const group = node("g", {class: "mirror-link"});
    group.append(node("path", {d: `M${x1} ${y1} Q ${mx + (vertical ? 0 : 15)} ${my + bend} ${x2} ${y2}`}),
      node("text", {x: labelX, y: labelY, "text-anchor": anchor}, "左右對稱"));
    svg.append(group);
  }
}
// 拖出來的四條邊（畫面方向，公尺）吸過格點與鄰框之後的那一塊。
function snappedBox(wall, view, {width, height}, others, [a0, a1, b0, b1]) {
  // 格點量的是畫面上離左緣、離下緣的距離（鏡像的牆也一樣），選取後四格數字才是整數格。
  const [g0, g1] = [a0, a1].map(value => gridSnap(value, width));
  const [h0, h1] = [b0, b1].map(value => gridSnap(value, height));
  return snapEdges(wallBox(view, width, height, g0, g1, h0, h1, newBoxId(wall)), others, width, height);
}
const tooSmallWords = () => `框太小：寬與高都要至少 ${cutSpec().min_side_m * 100} 公分`;
/* ───── 03 就地切區的框（#2112，流程在 zone_overview.js、右欄在 zone_cut_flow.js） ─────
   那一頁拖完先不切，框由它收著（cutHost.box()，牆面座標），點了貼什麼才送；立面圖不管重畫幾次都照它畫。
   cutHost：box() 現在那個框、twin() 同一面上另一邊那個、bad() 擋著嗎、busy() 正在送嗎、moving(box 或 null) 拖到哪、drop(box, 為什麼不要) 放開。 */
let cutHost = null;
window.holdElevationBox = host => { cutHost = host; elevationSelected = null; elevationThin = []; };
// 框與框裡那塊小牌（寬 × 高，公尺）；框太小放不下，牌子就放到框的上面（貼著上緣時放下面）。
function drawHeld(svg, wall, g, box, twin, bad) {
  svg.querySelector(".zone-held")?.remove();
  if (!box) { coverWords(svg); return; }
  const view = zoneView(wall), bounds = svgBox(view, g, box), group = node("g", {class: `zone-held${bad ? " bad" : ""}`});
  if (twin) group.append(node("rect", {class: "zone-held-twin", ...svgBox(view, g, twin)}));
  const [a0, a1, b0, b1] = screenBox(view, g.width, g.height, box), words = `${(a1 - a0).toFixed(2)} × ${(b1 - b0).toFixed(2)}`;
  // 尺寸牌在螢幕上一律同一個大小：圖縮放多少，牌子就反過來放多少。
  const unit = 1 / (svg.getScreenCTM()?.a || 1), half = 47 * unit, tall = 12 * unit, limit = svg.viewBox.baseVal.width;
  const inside = bounds.width > 2 * half + 10 * unit && bounds.height > 2 * tall + 10 * unit;
  const x = Math.min(Math.max(bounds.x + bounds.width / 2, half + 2), limit - half - 2);
  // 框裡放不下就放上面、再不行放下面，都在牆面裡；整面高的窄框上下都沒地方，還是放中間。
  const above = bounds.y - g.pad > 30 * unit, below = g.pad + g.height * g.scale - bounds.y - bounds.height > 30 * unit;
  const y = inside || !(above || below) ? bounds.y + bounds.height / 2 : above ? bounds.y - 16 * unit : bounds.y + bounds.height + 16 * unit;
  group.append(node("rect", {class: "zone-held-box", ...bounds}), node("rect", {class: "zone-held-tag", x: x - half, y: y - tall, width: 2 * half, height: 2 * tall}),
    node("text", {class: "zone-held-size", x, y, "font-size": 13 * unit, "text-anchor": "middle", "dominant-baseline": "central"}, words));
  svg.append(group);
  coverWords(svg, {left: x - half, right: x + half, top: y - tall, bottom: y + tall});
}
// 尺寸牌底下壓到的區號、喇叭與主位的字先收起來，不疊字；牌子移開或沒有框就放回來。
function coverWords(svg, tag = null) {
  for (const word of svg.querySelectorAll(".zone-number,.elevation-marker text,.mirror-axis text")) {
    const {x, y, width, height} = word.getBBox();
    word.toggleAttribute("data-covered", Boolean(tag) && boxesOverlap(tag, {left: x, right: x + width, top: y, bottom: y + height}));
  }
}
// 只換框那一層，不重畫整張圖（示範那一下、拖著的時候）。
let heldOn = null;
function drawHeldNow() { if (cutHost) drawHeld(heldOn.svg, heldOn.wall, heldOn.geometry, cutHost.box(), cutHost.twin(), cutHost.bad()); }
function startHolding(svg, event, geometry, view, wall) {
  if (cutHost.busy()) return;
  const start = pointerMetres(svg, event, geometry), others = drawnBoxes(wall);
  const corners = end => [Math.min(start[0], end[0]), Math.max(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[1], end[1])];
  const far = ended => { const [a0, a1, b0, b1] = corners(pointerMetres(svg, ended, geometry)); return Math.max(a1 - a0, b1 - b0) * geometry.scale >= 4; };
  const landing = moved => snappedBox(wall, view, geometry, others, corners(pointerMetres(svg, moved, geometry)));
  trackDrag(svg, event, moved => {
    if (!far(moved)) return;
    cutHost.moving(landing(moved));
    drawHeldNow();
  }, ended => {
    if (!far(ended)) { cutHost.moving(null); renderElevation(); return; }  // 只點一下：原本那個框照舊
    const box = landing(ended);
    if (boxTooSmall(box)) cutHost.drop(null, `${tooSmallWords()}（離牆邊或鄰框不到這麼近會自動貼齊）。`); else cutHost.drop(box);
  }, () => cutHost?.moving(null));
}
// 畫面方向的四條邊 → 牆面座標的框，邊貼近牆邊或鄰框的吸過去（打數字、示範）；太小回 {why}。
function typedBox(wall, edges, moved = [0, 1, 2, 3]) {
  const [width, height] = wallSize(wall), view = zoneView(wall), typed = wallBox(view, width, height, ...edges, newBoxId(wall));
  const near = screenBox(view, width, height, snapEdges(typed, drawnBoxes(wall), width, height));
  // 只吸這一次動到的邊（同 editSelected）：沒動的邊照原值。
  const box = wallBox(view, width, height, ...edges.map((edge, index) => moved.includes(index) ? near[index] : edge), typed.id);
  return boxTooSmall(box) ? {why: `${tooSmallWords()}。`} : {box};
}
// 切之前的樣子（分區、做法），「復原」「全部取消」與存不進去時原樣放回去：不再交伺服器重切（重切會重編代號，貼的材料也回不來）。
function zoneSnapshot() {
  const {scene} = scheme, keep = value => value === undefined ? undefined : structuredClone(value);
  return {zones: keep(scene.surface_zones_by_wall), impedance: keep(scene.impedance_pa_s_per_m_by_wall), corners: keep(scene.plan?.corner_zones),
          cornerMaterials: keep(scene.plan?.corner_materials), design: keep(zoneDesign?.zones)};
}
function redrawAfterZones() {
  resizeProblems.clear(); elevationSelected = null; elevationThin = [];
  renderWalls();
  markStale();
  action(updateMultiples);
  action(updateInputPreview);
}
async function restoreZones(saved) {
  const {scene} = scheme, put = (owner, key, value) => { if (value === undefined) delete owner[key]; else owner[key] = structuredClone(value); };
  staleZoneLimits();  // 同 applyCut：先標舊、再改寫、先畫後問
  put(scene, "surface_zones_by_wall", saved.zones); put(scene, "impedance_pa_s_per_m_by_wall", saved.impedance);
  if (scene.plan) { put(scene.plan, "corner_zones", saved.corners); put(scene.plan, "corner_materials", saved.cornerMaterials); }
  if (zoneDesign) put(zoneDesign, "zones", saved.design ?? {});
  redrawAfterZones();
  await refreshPlan();
}
// 只切一面、不帶鏡像：回這一面切好的那一份（還沒寫進方案）；切不成丟白話原因。settings 是這一面每一區記的做法。
async function postCut(document_, wall, boxes, settings) {
  const corner = isCornerFace(wall), kept = settings && Object.keys(settings).length ? {zone_settings: {[wall]: settings}} : {};
  const {response, data} = await reply(fetch(corner ? "/api/corner-zone-cut" : "/api/zone-cut", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({scheme: document_, ...(corner ? {corner: wall, mirror: false} : {wall}), boxes, ...kept})}));
  if (!response.ok) { elevationThin = data.thin ?? []; throw new Error(data.display_error || data.error || problemLines(data.problems)); }
  return corner ? data.walls[wall] : data;
}
// 幾面一起切（切開既有的區、整面變回一塊）：每一面都切得成才一次寫進方案，有一面不成就一面都不動。
async function cutFaces(walls, cut) {
  if (inputBusy) return {why: "上一個改動還在處理，請稍等再切。"};
  const drafted = walls.find(wall => measuredDrafts[wall]);
  if (drafted) return {why: `沒有切：${sourceDraftWords(drafted)}。`};
  const draft = wallDocument(), changes = {};
  inputBusy = true;
  document.querySelector("main").inert = true;
  try {
    for (const wall of walls) changes[wall] = await cut(draft, wall);
  } catch (error) {
    renderElevation();
    return {why: `沒有切：${errorText(error)}`};
  } finally {
    document.querySelector("main").inert = false;
    inputBusy = false;
  }
  staleZoneLimits();
  if (!scheme.scene.surface_zones_by_wall && walls.some(wall => !isCornerFace(wall))) {
    scheme.scene.surface_zones_by_wall = draft.scene.surface_zones_by_wall;
    delete scheme.scene.impedance_pa_s_per_m_by_wall;
  }
  acceptCornerCut(changes);
  redrawAfterZones();
  return {};
}
const drawnHere = wall => drawnBoxes(wall).map(box => box.id);
// 「兩邊一起畫」那一塊在哪一面、哪裡（牆面座標）；沒開、自己對稱、或這一面沒有另一邊回 null。斜牆照對面那一角同一個座標。
function twinOf(wall, box) {
  if (!window.zoneSymmetry.isOn()) return null;
  if (isCornerFace(wall)) return {wall: CORNER_TWIN[wall], box: {...box}};
  return selfMirrored(wall, box) ? null : mirrorBox(wall, box);
}
// 要自己分面送的那一種：框（或另一邊那一塊）壓到已經畫好的區，得先把那一區換成剩下的幾塊。回 null 就照原本那一條（伺服器一起切兩邊）。
function carved(wall, box, twin) {
  const maker = face => { const used = new Set([...wallZones(face).map(zone => zone.id), box.id]); let n = 1;
    return () => { while (used.has(`z${n}`)) n += 1; used.add(`z${n}`); return `z${n}`; }; };
  const fresh = maker(wall), own = window.zoneCutFlow.carve(drawnBoxes(wall), box, fresh);
  if (!twin) return own.touched.length ? {plans: {[wall]: own.boxes}, twin: null, dropped: ""} : null;
  const partner = {...twin.box, id: twin.wall === wall ? fresh() : newBoxId(twin.wall)}, other = maker(twin.wall);
  const second = window.zoneCutFlow.carve(twin.wall === wall ? own.boxes : drawnBoxes(twin.wall), partner, twin.wall === wall ? fresh : () => { let id = other(); while (id === partner.id) id = other(); return id; });
  const same = second.touched.length === 1 && drawnBoxes(twin.wall).find(zone => zone.id === second.touched[0] && sameBox(zone, partner));
  const onItself = twin.wall === wall && second.touched.includes(box.id), hits = second.touched.filter(id => twin.wall !== wall || id !== box.id);
  if (!own.touched.length && (!hits.length || same)) return null;
  const alone = why => ({plans: {[wall]: own.boxes}, twin: null, dropped: why});
  if (same) return {plans: {[wall]: own.boxes}, twin: {wall: twin.wall, id: same.id}, dropped: ""};
  const dropped = twinRefusal(wall, box, {...twin, box: partner}, onItself);
  if (dropped) return alone(dropped);
  return {plans: twin.wall === wall ? {[wall]: second.boxes} : {[wall]: own.boxes, [twin.wall]: second.boxes}, twin: {wall: twin.wall, id: partner.id}, dropped: ""};
}
function sameBox(first, second) {
  const tolerance = cutSpec().edge_merge_tol_m;
  return ["u_m", "v_m"].every(key => first[key].every((value, index) => Math.abs(value - second[key][index]) <= tolerance));
}
// 自己分面送時另一邊放不放得下（原本那一條由伺服器判）：碰到門窗、超出牆面、跟自己疊到就只切這一邊，照講。
function twinRefusal(wall, box, twin, onItself) {
  const [width, height] = wallSize(twin.wall) ?? [], tolerance = cutSpec().edge_merge_tol_m, {u_m, v_m} = twin.box;
  if (onItself) return "這一塊跨過鏡子，翻過去會跟自己疊到";
  if (!width || Math.min(u_m[0], v_m[0]) < -tolerance || u_m[1] > width + tolerance || v_m[1] > height + tolerance) return `${zoneFaceNaturalName(twin.wall)}那邊放不下這麼大一塊`;
  if (isCornerFace(wall) && Math.abs(width - wallSize(wall)[0]) > tolerance) return "兩邊斜牆寬度不一樣";
  const {doors} = window.zoneCutFlow.touches(window.zoneFaceZones(twin.wall), screenBox(zoneView(twin.wall), width, height, twin.box));
  return doors.length ? `${zoneFaceNaturalName(twin.wall)}那邊碰到${doors.map(item => item.label.name).join("、")}` : "";
}
// 把那個框切下來。回 {why}（沒切成，方案沒動）或 {landed: [{wall, id, partner}], said}（said：切成了、但另一邊沒跟著）。
async function landBox(wall, box) {
  const twin = twinOf(wall, box), plan = carved(wall, box, twin), landed = [{wall, id: box.id, partner: false}];
  if (plan) {
    const result = await cutFaces(Object.keys(plan.plans), (draft, face) => postCut(draft, face, plan.plans[face], zoneDesign?.zones?.[face]));
    if (result.why) return result;
    await refreshPlan().catch(() => {});  // 連不上：圖面沒檢查成的那一句已經記了；切區的人接著就存檔，存不進去會整個放回去
    if (plan.twin) landed.push({...plan.twin, partner: true});
    return {landed, said: plan.dropped ? `只切了這一邊：${plan.dropped}。` : ""};
  }
  const face = twin?.wall, before = new Set(face ? drawnHere(face) : []);
  let done = false;
  try {
    await cutWall(wall, [...drawnBoxes(wall), box], null, {before: null, after: box}, {cut: () => { done = true; }});
  } catch (error) { if (!done) return {why: `沒有切：${errorText(error)}`}; }
  if (!done) return {why: $("elevation-note").textContent || "沒有切成，再按一次。"};
  if (face) {
    const drawn = drawnBoxes(face).filter(zone => face !== wall || zone.id !== box.id);
    const other = drawn.find(zone => !before.has(zone.id)) ?? drawn.find(zone => sameBox(zone, twin.box));
    if (other) landed.push({wall: face, id: other.id, partner: true});
  }
  const kind = $("elevation-note").className;
  return {landed, said: kind === "notice" ? $("elevation-note").textContent : ""};
}
// 「兩邊一起畫」開著時，另一邊切不切得成：先問好寫在勾選底下。回 {why, repair（修好的框）}；切得成 why 是空的。
async function twinCheck(wall, box) {
  const nothing = {why: "", repair: null};
  if (!window.zoneSymmetry.isOn()) return nothing;
  while (!zoneLimitsFresh()) {
    const verdict = await settledZoneLimits();
    if (verdict?.late) return nothing;
    if (!zoneLimitsFresh()) await new Promise(resolve => requestAnimationFrame(resolve));
  }
  const twin = twinOf(wall, box), plan = carved(wall, box, twin);
  if (plan) return {why: plan.dropped ? `另一邊不會跟著切：${plan.dropped}。` : "", repair: null};
  const document_ = wallDocument(), boxes = [...drawnBoxes(wall), box];
  if (isCornerFace(wall)) {
    const data = await requestCornerCut(document_, wall, boxes, true);
    return {why: data.error ? `這樣切不下來：${data.error}` : data.message ?? "", repair: null};
  }
  const data = await checkPlacement(document_, wall, boxes, null, box);
  let reason = data.reason ?? "";
  if (data.other) reason = reason.replaceAll("{other}", zoneCalled(...data.other.split("@")));
  if (reason.startsWith("的")) reason = `這一塊${reason}`;
  if (!reason) return nothing;
  const repair = data.repairs?.[0], shown = repair ? `${data.cause}。${repairWords(wall, box, repair)}` : reason;
  return {why: `${data.source_refused ? "這樣切不下來：" : twin ? "另一邊不會跟著切：" : ""}${shown}`,
          repair: repair ? {id: box.id, u_m: repair.u_m, v_m: repair.v_m} : null};
}
// 整面變回一塊：畫的框全部拿掉。門窗留著（各自的材料、做法、鎖都不動），其餘照伺服器拿掉所有框時挑的那一種。
async function wholeWall(wall, openings) {
  const design = structuredClone(zoneDesign?.zones?.[wall] ?? {}), old = new Map(wallZones(wall).map(zone => [zoneKey(zone), structuredClone(zone)]));
  const result = await cutFaces([wall], async (draft, face) => {
    const whole = await postCut(draft, face, [], design), [[root, source]] = Object.entries(whole.inherited);
    const kept = openings.map(key => old.get(key)).filter(zone => zone?.area === "rectangle");
    if (!kept.length) return whole;
    const bare = structuredClone(draft), taken = new Set(old.keys());
    if (isCornerFace(face)) {
      bare.scene.plan.corner_zones = {...(bare.scene.plan.corner_zones ?? {}), [face]: whole.zones};
      if (bare.scene.plan.corner_materials) delete bare.scene.plan.corner_materials[face];
    } else bare.scene.surface_zones_by_wall[face] = whole.zones;
    let n = 1;
    const named = kept.map(zone => {
      if (!isFillId(zone.id, cutSpec().fill_prefix)) return {id: zone.id, zone};
      while (taken.has(`z${n}`)) n += 1;
      taken.add(`z${n}`);
      return {id: `z${n}`, zone};
    });
    const cut = await postCut(bare, face, named.map(({id, zone}) => ({id, u_m: zone.u_m, v_m: zone.v_m})), design[source] ? {[root]: design[source]} : null);
    const own = new Map(named.map(({id, zone}) => [id, zone]));
    return {...cut, zones: cut.zones.map(zone => own.has(zone.id) ? {...own.get(zone.id), id: zone.id, u_m: zone.u_m, v_m: zone.v_m} : zone),
            inherited: Object.fromEntries(Object.keys(cut.inherited).map(id => [id, own.has(id) ? own.get(id).id : source]))};
  });
  if (!result.why) await refreshPlan().catch(() => {});
  return result;
}
// 伺服器已經切好的幾面（切成左右一樣，#2174）：同一條寫入的路，全成才寫。
async function putCuts(cuts) {
  const result = await cutFaces(Object.keys(cuts), (_, wall) => cuts[wall]);
  if (!result.why) await refreshPlan().catch(() => {});
  return result;
}
window.zoneCutting = {snapshot: zoneSnapshot, restore: restoreZones, land: landBox, twinCheck, twinOf, whole: wholeWall, put: putCuts, typed: typedBox, draw: drawHeldNow, clearThin: () => { elevationThin = []; }};
function startDrawing(svg, event, geometry, view, wall) {
  const start = pointerMetres(svg, event, geometry);
  const preview = node("rect", {class: "zone-preview", x: 0, y: 0, width: 0, height: 0});
  // 拖的時候框旁的小字（#1265 單元 3）：吸附幾公分格、最小邊多少，跟著框的左上角走。
  const hint = node("text", {class: "zone-preview-hint", x: 0, y: 0},
    `框邊吸附 ${cutSpec().snap_m * 100} 公分格，最小邊 ${cutSpec().min_side_m * 100} 公分`);
  svg.append(preview, hint);
  const corners = end => [Math.min(start[0], end[0]), Math.max(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[1], end[1])];
  const others = drawnBoxes(wall);
  const previewMirror = mirrorPreview(svg, wall, geometry);
  const snapped = (...edges) => snappedBox(wall, view, geometry, others, edges);
  const move = moved => {
    // 畫的就是吸過格點與邊、放開後要交出去的那一塊（#1274：不然鏡像預覽照吸過的框算，跟眼睛看到的對不上）。
    const box = snapped(...corners(pointerMetres(svg, moved, geometry)));
    const bounds = svgBox(view, geometry, box);
    for (const [key, value] of Object.entries(bounds)) preview.setAttribute(key, value);
    hint.setAttribute("x", String(bounds.x));
    hint.setAttribute("y", String(Math.max(bounds.y - 6, 14)));
    previewMirror(box);
  };
  const complete = ended => {
    preview.remove(); hint.remove();
    svg.querySelector(".mirror-preview")?.remove();
    const [a0, a1, b0, b1] = corners(pointerMetres(svg, ended, geometry));
    // 幾乎沒拖：當作點在空白處，取消選取。
    if (Math.max(a1 - a0, b1 - b0) * geometry.scale < 4) { elevationSelected = null; renderElevation(); return; }
    const box = snapped(a0, a1, b0, b1);
    if (boxTooSmall(box)) {
      note(`框太小：寬與高都要至少 ${cutSpec().min_side_m * 100} 公分（離牆邊或鄰框不到這麼近會自動貼齊）`, "notice");
      return;
    }
    action(() => cutWall(wall, [...others, box], () => { elevationSelected = box.id; }, {before: null, after: box}));
  };
  trackDrag(svg, event, move, complete);
}
// 整塊平移要挪多少才貼齊（#1168）：有一邊已經貼著牆邊或別框的邊就不挪；不然挑離最近的那一對，
// 差不到「最小邊扣容差」才貼（同 snapEdges 那一把）。只平移、不改寬高。
function moveShift(edges, targets) {
  const tolerance = cutSpec().edge_merge_tol_m;
  if (edges.some(edge => targets.some(target => Math.abs(edge - target) <= tolerance))) return 0;
  let best = 0, gap = cutSpec().min_side_m - tolerance;
  for (const edge of edges) for (const target of targets) {
    if (Math.abs(target - edge) < gap) { best = target - edge; gap = Math.abs(target - edge); }
  }
  return best;
}
// 按下到放開，指標移動夠遠才算拖（搬框、拉縮放把手共用）；不然算點一下。
function pointerDragged(pressed, released) {
  return Math.hypot(released.clientX - pressed.clientX, released.clientY - pressed.clientY) >= 4;
}
// 按住畫好的框拖著搬（#1168）：寬高不變；左下角吸到畫面格點、夾在牆內，再整塊貼齊最近的牆邊或鄰框。
// 拖的時候框跟著滑鼠走（看到的就是放開後要交出去的位置），放開才交伺服器切；幾乎沒拖就當點選。
// 疊到別框、留下窄條照樣交伺服器判，不切就畫回原位。代號不變，材料與做法照代號沿用。
function startMoving(svg, event, geometry, view, wall, group) {
  const id = group.dataset.zoneId;
  const current = drawnBoxes(wall).find(box => box.id === id);
  const others = drawnBoxes(wall).filter(box => box.id !== id);
  if (!current) return;
  const previewMirror = mirrorPreview(svg, wall, geometry, current, () => followsEdit(wall, id));
  const {width, height, scale} = geometry;
  const [a0, a1, b0, b1] = screenBox(view, width, height, current);
  const start = pointerMetres(svg, event, geometry);
  group.classList.add("moving");
  // 提到其餘分區上面（不然拖過去被後畫的「自動」格蓋住，只看得到原位的空洞），喇叭與座位記號照舊在最上層。
  svg.insertBefore(group, svg.querySelector(".elevation-marker"));
  const line = $("elevation-note"), before = [line.textContent, line.className];  // 只是點選時放回原本的提示
  const landing = point => {
    const left = Math.min(gridSnap(a0 + point[0] - start[0], width), width - (a1 - a0));
    const bottom = Math.min(gridSnap(b0 + point[1] - start[1], height), height - (b1 - b0));
    const box = wallBox(view, width, height, left, left + (a1 - a0), bottom, bottom + (b1 - b0), id);
    const clamp = (shift, pair, limit) => Math.min(Math.max(shift, -pair[0]), limit - pair[1]);
    const du = clamp(moveShift(box.u_m, [0, width, ...others.flatMap(other => other.u_m)]), box.u_m, width);
    const dv = clamp(moveShift(box.v_m, [0, height, ...others.flatMap(other => other.v_m)]), box.v_m, height);
    return {id, u_m: box.u_m.map(value => value + du), v_m: box.v_m.map(value => value + dv)};
  };
  const move = moved => {
    const box = landing(pointerMetres(svg, moved, geometry));
    const [c0, , d0] = screenBox(view, width, height, box);
    group.setAttribute("transform", `translate(${(c0 - a0) * scale} ${(b0 - d0) * scale})`);
    movingText = `${movePrefix}離左緣 ${metres(c0)}、離下緣 ${metres(d0)} 公尺（放開才切）`;
    note(movingText, "");
    if (followsEdit(wall, id) || mirrorVerdictPending()) previewMirror(box);
  };
  const complete = ended => {
    elevationSelected = id;
    const box = landing(pointerMetres(svg, ended, geometry));
    const same = [...box.u_m, ...box.v_m].every((value, index) => Math.abs(value - [...current.u_m, ...current.v_m][index]) < 1e-9);
    const dragged = pointerDragged(event, ended);
    if (!dragged || same) {
      showSelectionBanner = !dragged;
      if (dragged) note("框沒有搬動（放開的位置吸回原處）", "notice"); else note(...before);
      renderElevation(); return;
    }
    // 切成功或被拒都會整張重畫；沒送出（上一個改動還在處理）或連線失敗時，這裡把拖走的框畫回原位，
    // 提示列還停在「放開才切」的話改說沒有切（沒送出那兩種 cutWall 自己寫了原因，不蓋掉）。
    action(async () => {
      try { await cutWall(wall, [...others, box], null, {before: current, after: box}); } finally {
        if (group.isConnected) {
          if ($("elevation-note").textContent.startsWith(movePrefix)) note("沒有切：框放回原位（連線失敗）", "notice");
          renderElevation();
        }
      }
    });
  };
  trackDrag(svg, event, move, complete, () => note(...before));
}
// 選中後拉右上角；與打數字共用吸邊，放開前只換虛線預覽。
function resizeHandle(svg, wall, box, g) {
  const view = zoneView(wall), bounds = svgBox(view, g, box);
  const handle = node("rect", {class: "mirror-resize", x: bounds.x + bounds.width - 5, y: bounds.y - 5, width: 10, height: 10});
  handle.append(node("title", {}, "拖曳改框的大小"));
  handle.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    event.preventDefault(); event.stopPropagation();
    const [left, right, bottom, top] = screenBox(view, g.width, g.height, box);
    const others = drawnBoxes(wall).filter(other => other.id !== box.id);
    const previewMirror = mirrorPreview(svg, wall, g, box, () => followsEdit(wall, box.id));
    const start = pointerMetres(svg, event, g);  // 按下那一刻的指標公尺座標：這次拖曳動了哪個方向跟它比
    // 只吸這一次拉動的邊，沒動的邊照原值（同 editSelected；逐塊審主線第五步 Astra 5a M10：修前四邊都吸，只往下拉，
    // 左右兩邊也被吸到旁邊那一框的邊上、整框橫移）。動哪個方向看指標有沒有跨到另一格：框邊本來就不在格線上時
    // （先用數字把右緣改成 1.37），只往下拉，水平座標被吸成 1.35、跟原值差 2 公分，拿吸過的值去比會被當成右緣也動了
    // （唯讀審查：M10 沒修完整）。真人用滑鼠往下拉，水平一定會飄一兩個像素，所以比的是吸格後的值：還在同一格裡飄不算
    // 使用者要改那條邊，跨到另一格才算；沒動的方向用原框的邊，不吸格、不吸鄰框。
    const landing = e => {
      const [a, b] = pointerMetres(svg, e, g);
      const movedU = gridSnap(a, g.width) !== gridSnap(start[0], g.width);
      const movedV = gridSnap(b, g.height) !== gridSnap(start[1], g.height);
      const typed = wallBox(view, g.width, g.height, left, Math.max(left, gridSnap(a, g.width)), bottom,
        Math.max(bottom, gridSnap(b, g.height)), box.id);
      const snapped = snapEdges(typed, others, g.width, g.height);
      const [, snappedRight, , snappedTop] = screenBox(view, g.width, g.height, snapped);
      return wallBox(view, g.width, g.height, left, movedU ? snappedRight : right, bottom, movedV ? snappedTop : top, box.id);
    };
    const preview = node("rect", {class: "zone-preview", ...bounds});
    svg.append(preview);
    trackDrag(svg, event, moved => {
      const next = landing(moved);
      for (const [key, value] of Object.entries(svgBox(view, g, next))) preview.setAttribute(key, value);
      if (followsEdit(wall, box.id) || mirrorVerdictPending()) previewMirror(next);
    }, ended => {
      preview.remove(); svg.querySelector(".mirror-preview")?.remove();
      if (!pointerDragged(event, ended)) return;  // 只按一下（手抖幾像素也算）放開不吸格、不切，同搬框（#1272-b）
      const next = landing(ended);
      if (boxTooSmall(next)) { note(`寬與高都要至少 ${cutSpec().min_side_m * 100} 公分`, "notice"); return; }
      action(() => cutWall(wall, [...others, next], null, {before: box, after: next}));
    });
  });
  svg.append(handle);
}
// 選取的框用畫面方向的四個數字改：只改動到的那一格，另外三格沿用原值（顯示只到公釐，不拿顯示的數字回填）。
function editSelected(wall, view, width, height, field, input) {
  const value = input.valueAsNumber;
  const others = drawnBoxes(wall).filter(box => box.id !== elevationSelected);
  const current = drawnBoxes(wall).find(box => box.id === elevationSelected);
  if (!current) return;
  if (!Number.isFinite(value) || value < 0 || (["width", "height"].includes(field) && value <= 0)) {
    input.setAttribute("aria-invalid", "true");
    note("請填 0 以上的數字（公尺）；寬與高要大於 0", "notice"); return;
  }
  let [a0, a1, b0, b1] = screenBox(view, width, height, current);
  if (field === "left") [a0, a1] = [value, value + (a1 - a0)];
  if (field === "bottom") [b0, b1] = [value, value + (b1 - b0)];
  if (field === "width") a1 = a0 + value;
  if (field === "height") b1 = b0 + value;
  // 只吸這一次改到的邊：沒改的邊照原值（修前四邊都重吸，只改高，左右兩邊也被吸到旁邊別框的邊上，寬 1 變 0.875；#1104 r1-2）。
  const typed = wallBox(view, width, height, a0, a1, b0, b1, current.id);
  const snapped = snapEdges(typed, others, width, height), tolerance = cutSpec().edge_merge_tol_m;
  const edge = (axis, i) => Math.abs(typed[axis][i] - current[axis][i]) <= tolerance ? current[axis][i] : snapped[axis][i];
  const box = {id: current.id, u_m: [edge("u_m", 0), edge("u_m", 1)], v_m: [edge("v_m", 0), edge("v_m", 1)]};
  if (boxTooSmall(box)) { note(`框太小：寬與高都要至少 ${cutSpec().min_side_m * 100} 公分`, "notice"); return; }
  action(() => cutWall(wall, [...others, box], null, {before: current, after: box}));
}
function distanceFromLeft(axis) {
  const width = wallSize(axis.front)?.[0];
  if (!width) return null;
  const distance = axis.left.endsWith("0") ? axis.across_m : width - axis.across_m;
  return distance.toFixed(2);
}
// 這一區跟哪一區左右對稱（畫框時的幾何鏡像，限制判決順便回的 partners）：選取框底下那一句；沒有回空字串。第 2 段右欄
// 清單講「跟誰一對」改用「03 材料」那一頁同一份配對（wall_section.js，#1265 單元 3 審查真錯 5）。
function pairWords(wall, key) {
  const partner = symmetryResult()?.partners?.[`${wall}@${key}`]?.split("@");
  return partner ? `位置和${zoneCalled(...partner)}左右對稱` : "";
}
// 開關底下那一句與立面圖上那條線的字（#1265 單元 3 之二第 A 條，示意圖 input-page-v3 第 2 段）：講成鏡子；
// 在不在房間正中照伺服器的判斷（axis.centred），不另算。尺寸表和切區共用同一組開關。
// 輸入頁上自己寫的幾句（還在等、選取框裡那兩句）也一起叫鏡子（第二趟決定第 6 條）；伺服器回來的原因字（跨在對稱軸上…、
// 定不出對稱軸…）照原樣接上，不在這裡改字（下面 startsWith 那一行比的就是伺服器的字）。
const MIRROR_LINE_WORDS = "鏡子：兩支喇叭的中線";
function inputAxisWords(result) {
  // 沒有判決可看（symmetryResult 只給新鮮的）：最新那一次判決回來了、可是沒做成（連不上、房間尺寸讀不出來），沒有鏡子可講，
  // 照實講沒確認成，不寫成還在等（#1265 單元 3 之二收尾追加設計洞）；判決在路上才是「正在確認」。
  if (!result) return zoneLimitsFresh() && zoneLimits.status !== "checked" ? `鏡子在哪沒確認成：${zoneLimits.message}` : "正在確認鏡子在哪…";
  const axis = result.axis;
  if (!axis) return result.reason || result.message || "正在確認鏡子在哪…";
  // 鏡子在哪已經知道，可是房間尺寸格現在讀不出來（例如高度清空、還沒離開那一格）：算不出離左牆多遠。這時沒有在問，
  // 不寫「正在確認」，講尺寸沒填好（#1265 單元 3 之二收尾第二趟 B4 之二；用語同上面那一行「先把房間的長、寬、高都填好正數」）。
  const distance = distanceFromLeft(axis);
  if (!distance) return "先把房間的長、寬、高都填好正數，才算得出鏡子在哪";
  return `鏡子：喇叭中線，離左牆 ${distance} 公尺` + (axis.centred ? "" : "；不在正中");
}
// 開關底下那一句（renderElevation 畫；限制檢查失敗之後又問一次時 zone_limits.js 只重寫這一句，見 window.refreshAxisWords）。
function refreshAxisControl() {
  const on = window.zoneSymmetry.isOn(), result = symmetryResult();
  if (result?.axis && lastMirror.get(scheme)?.partners !== result.partners) {
    lastMirror.set(scheme, {layout: mirrorLayout(), partners: result.partners, left: result.axis.left, complete: true});
  }
  const sideOnly = elevationWall && result?.axis && !result.axis.centred && result.projections[elevationWall]?.[0] && result.projections[elevationWall][0] !== elevationWall;
  const title = "兩邊一起畫";
  $("elevation-symmetry-title").textContent = sideOnly ? `${title}（只切${zoneFaceNaturalName(elevationWall)}）` : title;
  $("elevation-axis-words").textContent = on ? inputAxisWords(result) : "";
  $("elevation-centre-axis").hidden = !sideOnly;
}
function selectedEditor(wall, view, width, height) {
  const area = $("elevation-selected"); area.replaceChildren();
  const current = drawnBoxes(wall).find(box => box.id === elevationSelected);
  if (!current) {
    elevationSelected = null;  // 沒選框時不擺編輯格；第 2 段標題旁只寫「在牆上拖框切一區」（#1265 說明字瘦身）
    return;
  }
  const [a0, a1, b0, b1] = screenBox(view, width, height, current);
  const heading = document.createElement("p"); heading.id = "elevation-selected-name";
  const label = zoneLabels(wall).get(current.id);
  heading.textContent = `選取：${label.name}（照畫面方向，公尺）`; area.append(heading);
  const partner = symmetryResult()?.partners?.[`${wall}@${current.id}`]?.split("@");
  const fields = document.createElement("div"); fields.className = "fields";
  for (const [field, label, value] of [["left", "離左緣", a0], ["bottom", "離下緣", b0], ["width", "寬", a1 - a0], ["height", "高", b1 - b0]]) {
    const wrap = document.createElement("label"); wrap.textContent = label;
    const input = document.createElement("input"); input.type = "number"; input.step = "0.1"; input.id = `elevation-${field}`;  // 公尺：上下鍵 0.1 m，打兩位小數照收
    input.defaultValue = metres(value);  // 畫出來的值：跟它不同才算正在打字（限制判決先不重畫，#1111）
    input.addEventListener("input", () => input.removeAttribute("aria-invalid"));
    input.addEventListener("change", () => editSelected(wall, view, width, height, field, input));
    wrap.append(input); fields.append(wrap);
  }
  const remove = document.createElement("button"); remove.id = "elevation-delete"; remove.textContent = "刪掉這個框";
  remove.onclick = () => action(() => cutWall(wall, drawnBoxes(wall).filter(box => box.id !== current.id), () => { elevationSelected = null; }, {before: current, after: null}));
  fields.append(remove); area.append(fields);
  if (window.zoneSymmetry.isOn()) {
    const result = symmetryResult();
    if (!partner && result?.axis && !result.axis.centred && result.projections[wall][0] !== wall) return;
    const status = document.createElement("div"); status.className = "elevation-pair-status";
    area.append(status);
    if (partner) status.textContent = pairWords(wall, current.id);
    if (!result || partner) return;
    if (selfMirrored(wall, current)) { status.textContent = "這一塊跨在鏡子正中，自己對稱"; return; }
    if (!result.available) {
      status.textContent = result.message;
    } else if (!result.axis) {
      status.textContent = `${inputAxisWords(result)}。請先檢查方案，讓主位對齊兩支喇叭的中點。`;
    } else if (result.placement_refusals?.[`${wall}@${current.id}`]) {
      const reason = result.placement_refusals[`${wall}@${current.id}`];
      const prefix = reason.startsWith("跨在對稱軸") ? "這一塊沒有另一邊：" : "這一塊翻過去放不下：";
      status.textContent = prefix + reason;
      showSelectedRepair(status, wall, current, prefix);
    } else {
      const complete = document.createElement("button");
      complete.id = "elevation-complete"; complete.textContent = "補畫另一邊";
      complete.onclick = () => action(() => cutWall(wall, drawnBoxes(wall), null, {before: current, after: current, complete: true}));
      status.append("這一塊沒有另一邊", complete);
    }
  }
}
async function showSelectedRepair(status, wall, current, prefix) {
  try {
    const data = await checkPlacement(wallDocument(), wall, drawnBoxes(wall), current, current, true);
    if (!status.isConnected) return;
    const repair = data.repairs?.[0];
    const fields = repair && repairWords(wall, current, repair);
    status.textContent = prefix + (repair ? data.cause : data.reason);
    if (repair) status.append("。" + fields, repairButton(wall, current, repair));
    if (showSelectionBanner && !mirrorWarning && !elevationDrawing) {
      const summary = fields ? `${data.cause}。${fields}` : data.reason;
      banner(summary, "notice", repair ? repairButton(wall, current, repair) : null);
      note(prefix + (fields ? `${data.cause}。${fields}` : data.reason), "notice");
    }
  } catch (error) {
    if (status.isConnected) status.append(`。修法無法確認：${errorText(error)}`);
  }
}
// 喇叭與主位的座標照表單上現在填的（還沒交伺服器也算，同房間尺寸）；沒改過的格子取方案原值，填不出數字就不畫那一點。
function fieldPoint(prefix, id, fallback) {
  return ["x", "y", "z"].map((axis, index) => $(`${prefix}-${id}-${axis}`) ? numericInput(`${prefix}-${id}-${axis}`) : fallback[index]);
}
// 喇叭與主位（照表單上現在填的；填不出數字的那一點不算）：立面圖畫記號、區名（zone_names.js）判蓋住誰，都用這一份。
function markerItems() {
  return [...Object.entries(scheme.speakers).map(([id, point]) => ({key: `speaker-${id}`, name: speakerName(id), point: fieldPoint("speaker", id, [point.x, point.y, point.z]), kind: "speaker"})),
    ...scheme.receiver_set.points.filter(point => point.role === "primary").map(point => ({key: `receiver-${point.receiver_id}`, name: pointName(point.receiver_id), point: fieldPoint("receiver", point.receiver_id, point.position_m), kind: "seat"}))]
    .filter(item => item.point.every(value => typeof value === "number" && Number.isFinite(value)));
}
// 牆名定得出前後左右時（#1134）牆的角色；地板天花沒有。只認伺服器排出來的這四個字，座標名一律回 null（不猜）。
const WALL_ROLES = {"前牆": "front", "後牆": "back", "左牆": "side", "右牆": "side"};
// 03 的立面圖、尺寸表、材料面板與限制訊息照同一份號碼。同一份草稿的判決帶著伺服器排好的號碼就照它（跟最佳化材料頁同一份，#2088 R1）；
// 還沒回來、沒做成、或這一面有一區對不上，整面照這裡自己排，不混用。尺寸還沒填好時先照列表順序。
function zoneLabels(wall) {
  const zones = wallZones(wall), size = wallSize(wall);
  const rows = zones.map(zone => {
    const key = zoneKey(zone), rectangle = zone.area === "rectangle";
    return {key, drawn: rectangle && !isFillId(key, cutSpec().fill_prefix),
      box: size && rectangle ? screenBox(zoneView(wall), ...size, zone) : [0, 0, 0, 0],
      entry: zoneLibraryMatch(zone.material ?? (isCornerFace(wall) ? cornerWholeMaterial(wall) : wallMaterial(wall)), wall, key)};
  });
  const told = zoneLimitsFresh() ? zoneLimits.zone_tally?.[wall] ?? {} : {};
  if (Object.keys(told).length === rows.length && rows.every(({key}) => Object.hasOwn(told, key))) {
    return new Map(rows.map(({key}) => [key, {...told[key], number: Number(told[key].label.split("-")[1])}])
      .sort(([, left], [, right]) => left.number - right.number)
      .map(([key, {number, label, special}]) => [key, {number, numberText: label, name: special ? `${label}（${special}）` : label}]));
  }
  const ordered = size ? orderedZones(rows, cutSpec().edge_merge_tol_m) : rows;
  return new Map(ordered.map(({key, entry}, index) => [key, zoneBlockLabel(wall, index + 1, entry, key)]));
}
window.zoneLabels = zoneLabels;
// 喇叭與主位先排好位置再畫（#1119）：字的外框用估的寬（14px 字，一字約一個字高），一律留在牆框裡——
// 點右邊放不下就放到點的左邊，免得壓到牆邊直排的牆名；兩個點投影到同一處（y 兩面牆上的兩支喇叭）字往下一行一行排。
// 區名（renderElevation）再避開這些點與字。
const LABEL_PX = 14;
function textBox(x, y, text, anchor) {
  const width = LABEL_PX * text.length;
  const left = anchor === "end" ? x - width : anchor === "middle" ? x - width / 2 : x;
  return {left, right: left + width, top: y - LABEL_PX, bottom: y + 4};
}
function boxesOverlap(a, b) {
  return a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
}
function markerLayout(wall, view, geometry) {
  if (isCornerFace(wall)) return [];  // 斜牆不投喇叭與主位（站在房間裡看斜牆，投影沒有意義）
  const items = markerItems();
  const frameLeft = geometry.pad, frameRight = geometry.pad + geometry.width * geometry.scale;
  // 先放好所有記號，字再避開全部記號與先排好的字（後畫的記號不會蓋到先排的字）。
  const points = items.map(item => {
    const [u, v] = project(wall, item.point);
    const [a, b] = flip(view, geometry.width, geometry.height, u, v);
    const x = geometry.pad + a * geometry.scale, y = geometry.pad + (geometry.height - b) * geometry.scale;
    return {item, x, y, mark: {left: x - 8, right: x + 8, top: y - 8, bottom: y + 8}};
  });
  const placed = [];
  for (const {item, x, y, mark} of points) {
    const width = LABEL_PX * item.name.length;
    const toLeft = x + 9 + width > frameRight && x - 9 - width >= frameLeft;
    const anchor = toLeft ? "end" : "start", labelX = toLeft ? x - 9 : x + 9;
    const blocked = labelY => {
      const box = textBox(labelX, labelY, item.name, anchor);
      return points.some(other => boxesOverlap(box, other.mark)) || placed.some(other => boxesOverlap(box, other.label));
    };
    let labelY = y - 8;
    for (let tries = 0; tries < 12 && blocked(labelY); tries += 1) labelY += 18;
    placed.push({item, x, y, labelX, labelY, anchor, mark, label: textBox(labelX, labelY, item.name, anchor)});
  }
  return placed;
}
function drawMarkers(svg, layout) {
  for (const {item, x, y, labelX, labelY, anchor} of layout) {
    const group = node("g", {id: `elevation-${item.key}`, class: `elevation-marker ${item.kind}`});
    group.append(item.kind === "speaker" ? node("rect", {x: x - 6, y: y - 6, width: 12, height: 12})
      : node("circle", {cx: x, cy: y, r: 7}), node("text", {x: labelX, y: labelY, "text-anchor": anchor}, item.name));
    svg.append(group);
  }
}
// 區號碼的底寬隨字數調整，高度固定。
const BADGE_PX = 11;
// 區號碼的高度：先試正中，跟點或點的字疊到就往上下各挪一行試，一律留在這一區框內；都不行就回 null 不畫
// （同「窄條放不下就不寫」，滑過去看 title 照樣有）。
function zoneLabelY(centerX, centerY, top, bottom, layout, radiusX) {
  const obstacles = layout.flatMap(placed => [placed.mark, placed.label]);
  for (let step = 0; step <= 8; step += 1) {
    const offset = Math.ceil(step / 2) * 18 * (step % 2 ? -1 : 1);
    const y = centerY + offset;
    const box = {left: centerX - radiusX, right: centerX + radiusX, top: y - BADGE_PX, bottom: y + BADGE_PX};
    if (box.top < top || box.bottom > bottom) continue;
    if (!obstacles.some(other => boxesOverlap(box, other))) return y;
  }
  return null;
}
// 框太窄放不下字就留在滑鼠提示與尺寸表。
function zoneBadge(key, label, box, geometry, layout) {
  const {pad, scale, height} = geometry;
  const [a0, a1, b0, b1] = box;
  const available = (a1 - a0) * scale;
  if (available < 2 * BADGE_PX + 2 || (b1 - b0) * scale < 2 * BADGE_PX + 2) return null;
  const naturalWidth = [...label.name].reduce((width, char) => width + (char.charCodeAt(0) > 127 ? 12 : 7.2), 0);
  const words = available >= naturalWidth + 10 ? label.name : label.numberText;
  const preferred = words === label.name ? naturalWidth : words.length * 7.2;
  const radiusX = Math.max(BADGE_PX, Math.min((available - 2) / 2, 4 + preferred / 2));
  const centerX = pad + (a0 + a1) / 2 * scale, centerY = pad + (height - (b0 + b1) / 2) * scale;
  const y = zoneLabelY(centerX, centerY, pad + (height - b1) * scale, pad + (height - b0) * scale, layout, radiusX);
  if (y === null) return null;
  const badge = node("g", {class: "zone-number", "data-zone-key": key, "data-number": label.number});
  const fit = preferred > 2 * radiusX - 6 ? {textLength: 2 * radiusX - 6, lengthAdjust: "spacingAndGlyphs"} : {};
  badge.append(node("ellipse", {cx: centerX, cy: y, rx: radiusX, ry: BADGE_PX}),
    node("text", {x: centerX, y, "text-anchor": "middle", "dominant-baseline": "central", ...fit}, words));
  return badge;
}
// 滑過去看到的那一句：號碼、位置名、做法、超過的限制。
function zoneHoverText(label, mode, limits) {
  return `${label.name}：${ZONE_MODE_WORDS[mode]}${limits}`;
}
// 牆名鈕上的小字（#1265 單元 3）：這一面現在幾區；只有一區寫「整面」；門、窗、地毯這種整塊就是材料庫那一筆的區
// 照區名那一支（zone_names.js 的 zoneSpecialName）點名、其餘寫幾區（「門、窗＋4 區」）。
function tabWords(wall) {
  const zones = zoneList(wall);
  if (zones.length <= 1) return "整面";
  const special = zones.map(zone => zoneSpecialName(zoneLibraryMatch(zone.material, wall, zoneKey(zone))));
  const named = [...new Set(special.filter(Boolean))], rest = special.filter(name => !name).length;
  if (!named.length) return `${zones.length} 區`;
  return rest ? `${named.join("、")}＋${rest} 區` : named.join("、");
}
/* 「清掉這一面的切法」與復原（#1265 單元 3）：只回一步、只在這一頁、做下一個改動之前有效。
   清掉前記下那一面的切法與設計設定裡那一面每一區的設定（深拷貝）；復原就原樣放回去，不再交伺服器重切
   （重切會重新補滿、重編代號，貼的材料也回不來）。還算「下一個改動之前」：方案與做法那一份沒換過（開檔、範本）、
   改動序號沒動（markStale），而且切法與做法跟清掉後那一刻一字不差（左右對稱開關、「03 材料」那一頁改做法不走 markStale）。 */
let clearedWall = null;
// 兩個呼叫的人都在有方案時才叫（clearUndoable 先比 owner === scheme、清掉鈕只畫在有方案時），不另判沒方案。
function undoPrint() { return JSON.stringify([scheme.scene.surface_zones_by_wall, scheme.scene.plan?.corner_zones ?? null, zoneDesign]); }
function clearUndoable() {
  const saved = clearedWall;
  return Boolean(saved) && saved.owner === scheme && saved.generation === zoneDesignGeneration && saved.revision === editRevision
    && saved.print === undoPrint();
}
// 做了下一個改動：復原那一句收掉（改動從哪裡來都會走到這裡：markStale、renderZoneTable 重畫）。
function refreshClearUndo() {
  if (!clearedWall || clearUndoable()) return;
  clearedWall = null;
  if ($("elevation-cleared")) renderClearSlot(elevationWall);
}
window.refreshClearUndo = refreshClearUndo;
// 存檔、另存新名字（app.js）：方案物件沒換、改動序號也沒動，比對認不出來，由存檔那一路直接收掉（#1265 單元 3 審查真錯 3）。
// 不另判那一格寫著什麼（#1265 單元 3 之二收尾 B 改判，回到第一趟的寫法）：第二趟加的那一道兩家實測都走不到，拿掉。
// 還能復原（clearedWall 在）時一定選過牆：elevationWall 只在 showElevationWall 換成牆名，不會回到沒選。
window.forgetClearUndo = () => {
  if (!clearedWall) return;
  clearedWall = null;
  renderClearSlot(elevationWall);
};
function renderClearSlot(wall) {
  // 叫到這裡時一定選了一面、畫得出這一面：立面圖重畫時沒選牆、尺寸不齊就先清空這一格回去了（renderElevation）；
  // 清掉鈕那一路在切完那一刻同步畫（cut，那時剛畫好這一面）；改動那一路（refreshClearUndo）只在「已清掉…｜復原」那一句還在時才叫，
  // 存檔那一路（forgetClearUndo）只在還能復原時叫。房間高度清空那一刻先重畫立面圖（markStale 先叫 renderInputBars），那一句已經不在。
  // 以前清掉鈕在等圖面檢查回來之後才畫，空檔裡清空高度會被塞回去（#1265 單元 3 之二第二趟追加第 2 條），所以改到 cut 裡。
  const slot = $("elevation-clear-slot"); slot.replaceChildren();
  // 斜牆切成一區蓋滿整面也算整面（拍板 B 換成的那一區）：只有兩區以上才清得掉。
  const count = isCornerFace(wall) ? (cornerLooksWhole(wall) ? 0 : wallZones(wall).length)
    : wallZones(wall).filter(zone => zone.area === "rectangle").length;
  if (clearedWall?.wall === wall && clearUndoable()) {
    const said = document.createElement("span"); said.id = "elevation-cleared"; said.setAttribute("role", "status");
    said.textContent = `已清掉${zoneFaceNaturalName(wall)} ${clearedWall.count} 區｜`;
    const undo = document.createElement("button"); undo.type = "button"; undo.id = "elevation-undo-clear"; undo.className = "lnk";
    undo.textContent = "復原";
    undo.onclick = () => action(undoClear);
    said.append(undo); slot.append(said);
    return;
  }
  const clear = document.createElement("button"); clear.type = "button"; clear.id = "elevation-clear"; clear.className = "danger";
  clear.textContent = "清掉這一面的切法";
  clear.disabled = !count;
  clear.onclick = () => action(async () => {
    const zones = structuredClone(wallZones(wall)), design = structuredClone(zoneDesign?.zones?.[wall] ?? null);
    // 記快照與畫「已清掉…｜復原」都在 cut 裡同步做（切完、等圖面檢查之前；#1265 單元 3 之二第二趟追加第 2 條與審查設計洞 1）：
    // 等 /api/plan 的空檔頁面已經解鎖，人可能換一面、把房間高度清空（立面圖畫不出來，那一格先被清空），檢查回來不能再畫回去；
    // 檢查丟錯也照樣看得到復原。cut 緊接在 applyCut 解鎖之後同一串跑（中間沒有輪到人按東西的空檔），切的時候 main 整塊鎖著、
    // 換牆的鈕與導覽列都在 main 裡面（「03 材料」那一頁也只能從 main 裡打開），看著的一定還是這一面，不另判。
    const cut = () => {
      clearedWall = {wall, count: zones.length, zones, design, owner: scheme, generation: zoneDesignGeneration,
                     revision: editRevision, print: undoPrint()};
      renderClearSlot(wall);
    };
    await cutWall(wall, [], () => { elevationSelected = null; }, undefined, {cut});
  });
  slot.append(clear);
}
// 復原鈕只在還能復原時畫（renderClearSlot），之後任何改動都先走 refreshClearUndo 把它收掉；忙的時候整頁鎖著按不到；
// 按下去同一步就重畫（renderWalls → renderElevation），按不到第二下。清掉前那一面沒有做法時，清掉也不會長出來
// （remapZoneDesign 沒有舊的就不寫），不用另外刪。
async function undoClear() {
  const saved = clearedWall;
  clearedWall = null;
  setFaceZones(saved.wall, structuredClone(saved.zones));
  if (saved.design) designForEdit().zones[saved.wall] = structuredClone(saved.design);
  resizeProblems.delete(saved.wall);
  elevationSelected = null; elevationThin = [];
  staleZoneLimits();  // 同 applyCut：先畫後問
  renderWalls();
  note(`復原了：${zoneFaceNaturalName(saved.wall)}回到清掉前的 ${saved.count} 區`, "ok");
  markStale();
  action(updateMultiples);
  action(updateInputPreview);
  await refreshPlan();
}
// 打開哪一面的立面圖（牆名那一排鈕、分區頁每一面的「切區 ▸」都走這裡，#1262）。
// 換到別一面：上一面選的框、太窄的縫、訊息（立面圖底下那一行、回話那一行）一起清掉，不留到別面。
function showElevationWall(name) {
  if (elevationWall !== name) { showSelectionBanner = false; mirrorWarning = null; banner(); elevationWall = name; elevationSelected = null; elevationThin = []; note("", ""); zoneNote("", ""); }
  renderElevation();
}
window.showElevationWall = showElevationWall;
// 打開一份方案時第 2 段先看前牆（#1265 單元 5c）：牆名照伺服器依喇叭與座位排的那一套（WALL_ROLES 認的「前牆」）。
// 分不出前後（牆名是座標名）就不換：開頁那一份沒選任何一面，換方案時留著上一份選的那一面。只在打開那一下叫，
// 之後搬喇叭、牆名換了都不搶使用者選的那一面。回選了哪一面，沒換回 null。
window.showFrontWall = () => {
  const front = zoneFaceKeys().find(wall => WALL_ROLES[zoneFaceNaturalName(wall)] === "front") ?? null;
  if (front) showElevationWall(front);
  return front;
};

function faceHeading(wall, x, y) {
  const heading = node("text", {x, y, class: "zone-face-heading"}, zoneFaceLetter(wall));
  heading.append(node("tspan", {dx: 5, "font-size": 11}, zoneFaceNaturalName(wall)));
  return heading;
}

function renderElevation() {
  if (dropDrag) dropDrag();  // 拖到一半被重畫：那一張圖要換掉了，這次拖曳作廢（見 trackDrag）
  const area = $("elevation");
  if (!area || !scheme || !inputDefaults) return;
  $("wall-step-title").querySelector(".say").hidden = false;
  const on = window.zoneSymmetry.isOn();
  for (const state of [true, false]) {
    const button = $(state ? "elevation-symmetry-on" : "elevation-symmetry-off");
    button.setAttribute("aria-pressed", String(on === state));
    button.onclick = () => {
      if (state !== on) { mirrorWarning = null; banner(); note("", ""); }
      window.zoneSymmetry.set(state);
    };
  }
  refreshAxisControl();
  if (mirrorWarning && (mirrorWarning.owner !== scheme || mirrorWarning.generation !== zoneDesignGeneration || !on)) {
    mirrorWarning = null; banner();
    note("", "");
  }
  if (!on) showSelectionBanner = false;
  if (bannerOwner && (!on || bannerOwner !== scheme)) banner();
  if (mirrorWarning) { note(mirrorWarning.message, mirrorWarning.kind); resultBanner(mirrorWarning); }
  window.renderDimensionTabs?.();
  const buttons = $("elevation-walls"); buttons.replaceChildren();
  for (const name of zoneFaceKeys()) {
    const button = document.createElement("button"); button.id = `elevation-wall-${name}`; button.type = "button"; button.className = "wall";
    const words = document.createElement("span"); words.className = "wall-name"; words.textContent = zoneFaceLetter(name);
    const natural = document.createElement("small"); natural.textContent = zoneFaceNaturalName(name);
    words.append(" ", natural);
    const count = document.createElement("small"); count.id = `elevation-wall-count-${name}`; count.textContent = tabWords(name);
    button.append(words, count);
    button.setAttribute("aria-pressed", String(name === elevationWall));
    button.onclick = () => showElevationWall(name);
    buttons.append(button);
  }
  // 牆面表單（「換原本的牆」打開的那一塊）只露選中那一面；六面的格子都留在頁面上（存檔照樣逐面讀）。
  for (const row of $("walls").children) row.hidden = row.id !== `wall-editor-${elevationWall}`;
  area.replaceChildren($("elevation-banner"));
  $("elevation-selected").replaceChildren();
  $("elevation-clear-slot").replaceChildren();
  if (!elevationWall) { $("elevation-size").textContent = "選一面牆打開立面圖。"; renderZoneTable(null); return; }
  const problems = resizeProblem(elevationWall);
  const wall = elevationWall, view = zoneView(wall), size = wallSize(wall);
  if (!size) { $("elevation-size").textContent = "先把房間的長、寬、高都填好正數，才畫得出這一面。"; renderZoneTable(wall); return; }
  const [width, height] = size;
  const [maxWidth, maxHeight] = area.closest("#zone-page") ? [840, 600] : [560, 320];
  const scale = Math.min(maxWidth / width, maxHeight / height), pad = 48;
  const geometry = {width, height, scale, pad};
  // 照算好的大小畫（一個 viewBox 單位一像素，字固定 14 像素；home.css 只在卡片比圖窄時縮）。
  const svg = node("svg", {id: "elevation-svg", viewBox: `0 0 ${width * scale + 2 * pad} ${height * scale + 2 * pad}`,
                           width: width * scale + 2 * pad, height: height * scale + 2 * pad,
                           "data-wall": wall, role: "img", "aria-label": `${zoneFaceNaturalName(wall)}立面圖（站在房間裡看）`});
  svg.append(node("rect", {id: "elevation-frame", x: pad, y: pad, width: width * scale, height: height * scale}));
  const zones = wallZones(wall);
  // 整面一區的牆：牆框本身照那一區的做法上色。
  if (!zones.some(zone => zone.area === "rectangle"))
    svg.lastChild.setAttribute("class", `zone-mode-${zoneSetting(wall, "whole_wall").mode}${zoneIsRed(wall, "whole_wall") ? " zone-red" : ""}`);
  if (wallIsRed(wall)) svg.lastChild.classList.add("wall-red");
  const layout = markerLayout(wall, view, geometry);
  const outside = zones.some(zone => zone.area === "rectangle" && (zone.u_m[1] > width + cutSpec().edge_merge_tol_m || zone.v_m[1] > height + cutSpec().edge_merge_tol_m));
  // 每一區畫號碼（#1176，跟下面表的「區」那一欄同一個號碼；不再畫「z1」「自動」），滑過去看號碼與位置名。
  const labels = zoneLabels(wall);
  const limitsOf = key => zoneLimitLines(wall, key).map(line => `\n${line.text}`).join("");
  if (!zones.some(zone => zone.area === "rectangle")) {
    const mode = zoneSetting(wall, "whole_wall").mode;
    svg.lastChild.append(node("title", {}, zoneHoverText(labels.get("whole_wall"), mode, limitsOf("whole_wall"))));
    const badge = zoneBadge("whole_wall", labels.get("whole_wall"), [0, width, 0, height], geometry, layout);
    if (badge && zoneIsRed(wall, "whole_wall")) badge.classList.add("zone-red");
    if (badge) svg.append(badge);
  }
  for (const zone of zones.filter(zone => zone.area === "rectangle")) {
    const auto = isFillId(zone.id, cutSpec().fill_prefix);
    const box = screenBox(view, width, height, zone), [a0, a1, b0, b1] = box;
    const mode = zoneSetting(wall, zone.id).mode;
    const red = zoneIsRed(wall, zone.id);
    const group = node("g", {class: `zone ${auto ? "zone-auto" : "zone-drawn"} zone-mode-${mode}${red ? " zone-red" : ""}${zone.id === elevationSelected ? " selected" : ""}`, "data-zone-id": zone.id});
    group.append(node("rect", {x: pad + a0 * scale, y: pad + (height - b1) * scale, width: (a1 - a0) * scale, height: (b1 - b0) * scale}),
      node("title", {}, zoneHoverText(labels.get(zone.id), mode, limitsOf(zone.id))));
    const badge = zoneBadge(zone.id, labels.get(zone.id), box, geometry, layout);
    if (badge) group.append(badge);
    svg.append(group);
  }
  for (const strip of elevationThin) {
    const [a0, a1, b0, b1] = screenBox(view, width, height, strip);
    svg.append(node("rect", {class: "zone-thin", x: pad + a0 * scale, y: pad + (height - b1) * scale, width: (a1 - a0) * scale, height: (b1 - b0) * scale}));
  }
  if (mirrorWarning?.blocked?.wall === wall) {
    svg.append(node("rect", {class: "mirror-blocked", ...svgBox(view, geometry, mirrorWarning.blocked)}));
  }
  showSymmetry(svg, wall, geometry, layout);
  drawMarkers(svg, layout);
  const selected = drawnBoxes(wall).find(box => box.id === elevationSelected);
  if (on && selected) resizeHandle(svg, wall, selected, geometry);
  const mid = [pad + width * scale / 2, pad + height * scale / 2];
  for (const [edge, x, y, rotate] of [["left", pad - 14, mid[1], -90], ["right", pad + width * scale + 14, mid[1], 90],
                                       ["top", mid[0], pad - 16, 0], ["bottom", mid[0], pad + height * scale + 26, 0]]) {
    svg.append(node("text", {id: `elevation-edge-${edge}`, class: "elevation-edge", x, y, "text-anchor": "middle",
                             transform: `rotate(${rotate} ${x} ${y})`}, zoneFaceNaturalName(view[edge])));
  }
  drawWallEnds(svg, wall, pad, pad + width * scale, pad + height * scale + 42);
  svg.append(faceHeading(wall, pad, 18));
  heldOn = {svg, wall, geometry};
  svg.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    event.preventDefault();
    if (cutHost) { startHolding(svg, event, geometry, view, wall); return; }  // 03 切區：哪裡按下都是拖新的一框
    const zone = event.target.closest?.("[data-zone-id]");
    // 畫好的框：按住拖＝整塊搬，按一下沒拖＝選取（#1168）；空白處與「自動」格：拖曳畫新框。
    if (zone && zone.classList.contains("zone-drawn")) { startMoving(svg, event, geometry, view, wall, zone); return; }
    startDrawing(svg, event, geometry, view, wall);
  });
  area.append(svg);
  drawHeldNow();  // 接上頁面之後才量得到字
  // 選中那一面的一行（#1265 單元 3）：牆名、寬高；幾區寫在上面那一排牆名鈕上。
  const name = document.createElement("b"); name.textContent = zoneFaceNaturalName(wall);
  $("elevation-size").replaceChildren(name, ` 寬 ${metres(width)} × 高 ${metres(height)} 公尺` +
    (problems ? "。" + problems : outside ? "。有分區超出牆面" : resizeFittedWords(wall) ? "。" + resizeFittedWords(wall) : ""),
    ...resizeRetry());
  selectedEditor(wall, view, width, height);
  renderClearSlot(wall);
  renderZoneTable(wall);
}
window.renderElevation = renderElevation;
// 六面一起看的那一頁（zone_overview.js）畫圖用同一份幾何：哪一軸往右、鏡不鏡像、牆面寬高、喇叭與主位。
window.elevationGeometry = {views, wallSize, screenBox, flip, project, markerItems, drawWallEnds};
// 01 門窗就地改（initial_materials.js，12-01）：切框走這裡同一條路（同一把鎖、同一個補滿與材料沿用）。
window.elevationCut = {cutWall, drawnBoxes, wallBox, boxTooSmall, cutSpec, snapEdges, repairWords};
window.elevationDrawing = () => elevationDrawing;  // 限制判決（zone_limits.js）要知道是不是正在拖框
// 只重畫第 2 段牆那一行與右欄（wall_section.js），不動立面圖、不動牆面表單的格子（#1265 單元 3 之二收尾第二趟 B2：
// 「換原本的牆」改構造某一層時，原本那一面跟著變；app.js 那一格的 input 叫這一支，打字的那一格不重建）。
window.refreshWallSection = () => renderWallSection(elevationWall);
// 只重寫鏡子那一句（#1265 單元 3 之二收尾第二趟 B4 之一）：失敗之後重試、請求還在路上，那一句要回到「正在確認」。
// 不重畫整個立面圖：正在打字的格子、拖到一半的框不能換掉（zone_limits.js 判決回來時為這兩件事才延後重畫）。
window.refreshAxisWords = refreshAxisControl;
window.addEventListener("DOMContentLoaded", () => {
  $("elevation-centre-axis").onclick = () => {
    if (inputBusy || !symmetryResult()?.axis) return;
    action(() => holdInput(async () => {
      if (!await editInput("centre_axis", true, null, true)) {
        banner($("messages").textContent, "notice");
        return;
      }
      banner(centredMessage, "ok");
      zoneNote(centredMessage, "ok");
    }));
  };
  for (const id of ["room-fields", "speakers", "receivers"]) $(id).addEventListener("input", () => {
    showSelectionBanner = false;
    if (zoneNoteText === centredMessage) zoneNote("", "");
    if (mirrorWarning || !$("elevation-banner").hidden) { mirrorWarning = null; banner(); note("", ""); }
    renderElevation();
  });
  // 房間尺寸改定（離開格子）後調分區，再用調好的草稿重判限制。
  $("room-fields").addEventListener("change", resizeRoom);
  for (const id of ["speakers", "receivers"]) $(id).addEventListener("change", () => {
    if (window.zoneSymmetry.isOn()) refreshZoneLimits();
  });
});
})();
