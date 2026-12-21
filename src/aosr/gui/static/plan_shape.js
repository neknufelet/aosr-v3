/* 01「多角形」的六個切角格：左右對稱；兩格一樣是固定值，不同就是搜房型的範圍。
   方案只收目前的固定值；範圍照 room_range.js 記在這個分頁的 sessionStorage，由 window.planRanges() 另外交出。 */
(() => {
const byId = (id) => document.getElementById(id);
// 前面三列一組、後面三列一組（老闆 12-06：白話名字、分組加縮圖例）。
const ROWS = [
  ["side_front", "側牆前端往內移"],
  ["front_end", "斜牆佔前牆多長"],
  ["front_side", "斜牆佔側牆多長"],
  ["side_back", "側牆後端往內移"],
  ["back_end", "斜牆佔後牆多長"],
  ["back_side", "斜牆佔側牆多長"],
];
const GROUPS = [
  {title: "前面兩個角", note: "左右一起改", rows: ROWS.slice(0, 3), start: 1},
  {title: "後面兩個角", note: "", rows: ROWS.slice(3, 6), start: 4},
];
const CORNER_PAIRS = [["front_end", "front_side"], ["back_end", "back_side"]];
const CORNERS = ["front_left", "front_right", "back_left", "back_right"];
const CORNER_NEIGHBORS = {
  front_left: ["front_right", "back_left"],
  front_right: ["front_left", "back_right"],
  back_left: ["back_right", "front_left"],
  back_right: ["back_left", "front_right"],
};
const MIN_WALL_M = 0.5, PLAN_TOL = 1e-9;
const ENGINE = {side_front: "side_front_inset_m", side_back: "side_back_inset_m", front_end: "front_corner_end_m",
  front_side: "front_corner_side_m", back_end: "back_corner_end_m", back_side: "back_corner_side_m"};
const memory = new Map(), shapeMemory = new Map();
const fixedRow = Object.fromEntries(ROWS.map(([key]) => [key, true]));
let shownFor = null, selected = false, bad = null, base = null, rectangleRefused = false;
let previewTimer = null, previewTicket = 0, previewActive = false, previewSpec = null, fallbackSeq = 0;
let focusedKey = null, focusedEnd = null, lastUnit = 1, justSynced = null;
const endOf = (el) => (el?.id?.endsWith("-min") ? "min" : el?.id?.endsWith("-max") ? "max" : null);
const nextSeq = () => (typeof planSeq !== "undefined" ? ++planSeq : ++fallbackSeq);
const currentSeq = () => (typeof planSeq !== "undefined" ? planSeq : fallbackSeq);
const clearPreviewTimer = () => { if (previewTimer !== null) { clearTimeout(previewTimer); previewTimer = null; } };
function cancelPreview(restore = false) {
  // 只遞增暫時預覽自己的編號，絕不動共用 planSeq，免得把較新的正式預覽也一併作廢、讓頂條卡在檢查中。
  previewTicket += 1;
  clearPreviewTimer();
  if (restore && previewActive) {
    previewActive = false;
    previewSpec = null;
    window.drawShownPlan?.();
  }
  // 先前若有正式預覽因暫時預覽搶走共用序號而作廢，離開編輯區且未改定方案時補查一次，不讓頂條卡在檢查中。
  if (restore && typeof planVerdict !== "undefined" && planVerdict?.state === "pending" && typeof refreshPlan === "function") {
    action(() => refreshPlan(undefined, true));
  }
}
const schemeName = () => (typeof scheme === "undefined" ? "" : scheme?.scheme_id ?? "");
const asymmetric = (plan = scheme?.scene?.plan) => Boolean(plan) && (
  ["front_inset_m", "back_inset_m"].some(key => plan.left[key] !== plan.right[key])
  || ["front", "back"].some(end => ["along_end_m", "along_side_m"].some(key =>
    plan[`${end}_left`][key] !== plan[`${end}_right`][key])));
const allZero = (plan) => ["left", "right"].every(side =>
  plan[side].front_inset_m === 0 && plan[side].back_inset_m === 0)
  && CORNERS.every(corner => plan[corner].along_end_m === 0 && plan[corner].along_side_m === 0);
const hasCornerMaterials = (plan) => Boolean(plan?.corner_materials && Object.keys(plan.corner_materials).length);

function emptyPlan(frontWall) {
  return {
    front_wall: frontWall,
    left: {front_inset_m: 0, back_inset_m: 0},
    right: {front_inset_m: 0, back_inset_m: 0},
    ...Object.fromEntries(CORNERS.map(name => [name, {along_end_m: 0, along_side_m: 0}])),
  };
}
function input(key, end) { return byId(`plan-${key.replaceAll("_", "-")}-${end}`); }
function put(plan, key, value) {
  if (key === "side_front" || key === "side_back") {
    const field = key === "side_front" ? "front_inset_m" : "back_inset_m";
    plan.left[field] = plan.right[field] = value;
    return;
  }
  const [end, axis] = key.split("_");
  for (const name of CORNERS.filter(name => name.startsWith(end)))
    plan[name][axis === "end" ? "along_end_m" : "along_side_m"] = value;
}
function get(plan, key) {
  if (key === "side_front") return plan.left.front_inset_m;
  if (key === "side_back") return plan.left.back_inset_m;
  const [end, axis] = key.split("_");
  return plan[`${end}_left`][axis === "end" ? "along_end_m" : "along_side_m"];
}
const current = (key) => scheme?.scene?.plan ? get(scheme.scene.plan, key) : 0;
function read(name = schemeName()) {
  if (memory.has(name)) return {...memory.get(name)};
  try { return JSON.parse(sessionStorage.getItem(`plan-range:${name}`) || "{}"); } catch { return {}; }
}
function write(value, name = schemeName()) {
  memory.set(name, value);
  try {
    if (Object.keys(value).length) sessionStorage.setItem(`plan-range:${name}`, JSON.stringify(value));
    else sessionStorage.removeItem(`plan-range:${name}`);
  } catch { /* 存不了就只記在這一頁 */ }
}
function readShape(name = schemeName()) {
  if (shapeMemory.has(name)) return shapeMemory.get(name);
  try {
    const saved = sessionStorage.getItem(`plan-selected:${name}`);
    return saved === null ? null : saved === "1";
  } catch { return null; }
}
function writeShape(on, name = schemeName()) {
  shapeMemory.set(name, on);
  try { sessionStorage.setItem(`plan-selected:${name}`, on ? "1" : "0"); } catch { /* 同上 */ }
}
const number = (box) => {
  const value = Number(box?.value);
  return box && box.value !== "" && !box.validity?.badInput && Number.isFinite(value) && value >= 0 ? value : null;
};
function typed(key, activeKey = null, activeEnd = null, preferredBad = null) {
  const min = input(key, "min"), max = input(key, "max"), low = number(min), high = number(max);
  // 固定列打字途中還沒離開格子（同步在 change 才做）：照離格後會同步成的值解讀，不先閃紅字也不誤改另一框。
  if (key === activeKey && activeEnd && fixedRow[key]) {
    if (activeEnd === "min") {
      return low !== null ? {low, high: low} : {bad: min.id};
    }
    if (high === null) return {bad: max.id};
    if (low === null) return {bad: min.id};
    return high <= low ? {low: high, high} : {low, high};
  }
  if (low !== null && high !== null && high >= low) return {low, high};
  const target = preferredBad || document.activeElement?.id;
  return {bad: low === null ? min.id : high === null ? max.id : [min.id, max.id].includes(target) ? target : max.id};
}
function spanOf(saved, key) {
  const span = saved[key];
  return Number.isFinite(span?.low) && Number.isFinite(span?.high) && span.low >= 0 && span.high >= span.low
    ? {low: span.low, high: span.high} : null;
}
function ranges() {
  if (asymmetric()) return {};
  const saved = read(), out = {};
  for (const [key] of ROWS) {
    const span = spanOf(saved, key);
    if (span && span.high > span.low) out[ENGINE[key]] = span;
  }
  return out;
}
function showState(activeKey = focusedKey, activeEnd = focusedEnd) {
  for (const [key] of ROWS) for (const end of ["min", "max"])
    input(key, end).toggleAttribute("aria-invalid", bad === input(key, end).id);
  const state = byId("plan-range-state"), locked = asymmetric();
  state.textContent = locked ? (rectangleRefused
    ? "這個房間的平面左右不對稱，要改成長方形請先把兩邊改成一樣"
    : "這個房間的平面左右不對稱，在這裡改不了")
    : bad ? "兩格都要填 0 以上的數字，右邊不比左邊小（一樣就是固定）" : "";
  state.classList.toggle("notice", locked || Boolean(bad));
  const box = byId("plan-shape");
  for (const [a, b] of CORNER_PAIRS) {
    const sa = locked ? null : typed(a, activeKey, activeEnd), sb = locked ? null : typed(b, activeKey, activeEnd);
    const ok = Boolean(sa && sb && !sa.bad && !sb.bad);
    const noteA = box?.querySelector(`.plan-leg-note[data-for="${a}"]`);
    const noteB = box?.querySelector(`.plan-leg-note[data-for="${b}"]`);
    if (noteA) noteA.hidden = !(ok && sa.high > 0 && sb.high === 0);
    if (noteB) noteB.hidden = !(ok && sb.high > 0 && sa.high === 0);
  }
}
function showPlan() {
  const saved = read(), locked = asymmetric();
  for (const [key] of ROWS) {
    const span = spanOf(saved, key), value = current(key);
    fixedRow[key] = !span || span.low === span.high;
    for (const end of ["min", "max"]) {
      const box = input(key, end);
      box.disabled = locked;
      if (document.activeElement === box || bad === box.id) continue;
      box.value = String(span && !locked ? span[end === "min" ? "low" : "high"] : value);
    }
  }
  showState();
}
function redraw(revert = null) {
  markStale();
  if (!scheme?.scene?.plan?.corner_zones) { action(() => refreshPlan()); return; }  // 沒有斜牆分區：照舊
  action(async () => {
    // 斜牆分區（#2026 第三棒）：切角改了先照比例縮放，再送平面圖檢查（分區要正好蓋滿新的斜牆寬，不然整份方案驗不過）；
    // 不再切出斜牆的那一角分區與做法拿掉，講一句。四角都不切、也沒有斜牆材質了，平面拿掉（同 applyKey）。
    // 縮完有一區窄到造殼會併掉（#2063 R1 第 7 項）：伺服器一區都沒改，zone_corners.js 照 undo 把這一串改的切角都改回
    // 這一串第一格改之前的值（R2 擋項 C），這裡講那一句（只寫「左前斜牆」這種叫法）。
    const undo = revert && (() => { revert(); showPlan(); });
    let result;
    try {
      result = await (window.resizeCornerZones?.(undefined, undo)
        ?? {moved: false, dropped: [], message: "", refused: "", stale: false});
    } catch (error) {
      // 最後那一趟伺服器出錯或斷線（R2 擋項 C）：切角一樣整串改回去了（分區本來就沒動），改回去那一份照常送圖面檢查，請他再改一次。
      await refreshPlan();
      say(`斜牆分區沒跟著縮放（${errorText(error) || "伺服器出錯"}），切角改回原本的了；請再改一次`, "notice");
      return;
    }
    const {dropped, message, refused, stale} = result;
    // 晚到的那一趟（換了方案、或後面又改了一格）：一個字都不寫，也不拿舊的那一份送圖面檢查（#2063 R2 擋項 A）。
    if (stale) return;
    if (refused) {
      await refreshPlan();
      say(refused, "notice");
      return;
    }
    const plan = scheme.scene.plan;
    if (dropped.length && plan && !plan.corner_zones && allZero(plan) && !hasCornerMaterials(plan)) delete scheme.scene.plan;
    await refreshPlan();
    if (message) say(message, "notice");
  });
}
function ensurePlan() {
  if (scheme.scene.plan) return scheme.scene.plan;
  const frontWall = inputPreview?.room_facts?.front_wall;
  if (!frontWall) return null;
  scheme.scene.plan = emptyPlan(frontWall);
  return scheme.scene.plan;
}
function applyKey(key, spansBefore = null) {
  if (document.body.hasAttribute("data-custom-room") || asymmetric()) return;
  const span = typed(key);
  if (span.bad) { bad ??= span.bad; showState(); return; }
  const from = base?.[key] ?? current(key);
  const value = Math.min(span.high, Math.max(span.low, from));
  let moved = false, plan = scheme?.scene?.plan;
  const was = current(key), owner = plan;
  // 斜牆分區縮不過去被拒時（redraw）：方案那一格、範圍紀錄改回按之前的樣子。
  const revert = () => {
    if (owner && scheme?.scene?.plan === owner) put(owner, key, was);
    if (spansBefore) write(spansBefore);
    if (base) base[key] = was;  // 兩格由 showPlan 照方案寫回；游標還停在的那一格等離開時照寫（同 showPlan 的規矩，不搶正在打的字）
  };
  if (value !== current(key)) {
    plan = value !== 0 ? ensurePlan() : plan;
    if (plan) { put(plan, key, value); moved = true; }
  }
  // 有斜牆分區的先留著平面：redraw 先問伺服器哪幾角不再切出斜牆、拿掉分區，再看要不要拿掉平面。
  if (plan && allZero(plan) && !hasCornerMaterials(plan) && !plan.corner_zones) { delete scheme.scene.plan; moved = true; }
  if (moved) {
    previewActive = false;
    previewSpec = null;
    redraw(revert);
  } else {
    if (previewActive) { previewActive = false; previewSpec = null; window.drawShownPlan?.(); }
    drawFocus();
  }
}
// 打字停半秒的暫時預覽：直接複製 scheme 再組暫時副本（不呼叫會就地改 scheme 的 collect()），
// 與正式預覽共用 planSeq，不改 scheme、不標待存、不覆寫 shownPlan 與斜牆材質。
function previewDraft(editedKey, editedEnd) {
  if (typeof scheme === "undefined" || !scheme || document.body.hasAttribute("data-custom-room") || asymmetric()) return null;
  const span = typed(editedKey, editedKey, editedEnd);
  if (span.bad) return null;
  const from = base?.[editedKey] ?? current(editedKey);
  const value = Math.min(span.high, Math.max(span.low, from));
  const doc = structuredClone(scheme);
  // 暫時預覽只畫外框：斜牆分區還沒照新的切角縮放（正式那一趟才縮），留著會讓整份方案驗不過、畫不出來。
  if (doc.scene.plan) delete doc.scene.plan.corner_zones;
  let plan = doc.scene.plan ?? null;
  if (value !== (plan ? get(plan, editedKey) : 0)) {
    if (!plan && value !== 0) {
      const fw = inputPreview?.room_facts?.front_wall;
      if (!fw) return null;
      plan = emptyPlan(fw);
      doc.scene.plan = plan;
    }
    if (plan) put(plan, editedKey, value);
  }
  if (plan && allZero(plan) && !hasCornerMaterials(plan)) { delete doc.scene.plan; plan = null; }
  return {doc, planSpec: plan ? structuredClone(plan) : null};
}
async function sendPreview(seq, ticket, doc, planSpec) {
  const askedScheme = scheme;
  let plan = null;
  try {
    const reply = await fetch("/api/plan", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(doc),
    });
    if (reply.ok) plan = await reply.json();
    else if (reply.status === 422) plan = (await reply.json()).plan || null;
  } catch { return; }
  // 與正式預覽共用 planSeq，並帶暫時預覽獨立編號 ticket：取消／重打／清成非法／正式預覽後發／換房或換候選，一律丟掉。
  if (ticket !== previewTicket || seq !== currentSeq() || askedScheme !== scheme || !selected
      || document.body.hasAttribute("data-custom-room") || window.searchShownPlan?.()) return;
  if (!plan || typeof drawPlan !== "function") return;
  previewActive = true;
  previewSpec = planSpec;
  drawPlan(plan, {
    planXY: "plan-xy", planXZ: "plan-xz", zoomXY: "zoom-xy", zoomXZ: "zoom-xz",
    detail: byId("plan-detail"), legend: byId("plan-legend"),
  });
}
function changed(event) {
  if (document.body.hasAttribute("data-custom-room") || asymmetric()) return;
  const target = event?.target;
  const editedKey = target?.closest?.("[data-key]")?.dataset.key ?? null;
  const end = endOf(target);
  bad = null;
  const saved = read();
  for (const [key] of ROWS) {
    const span = typed(key, editedKey, end);
    if (span.bad) { bad ??= span.bad; continue; }
    if (span.high > span.low) saved[key] = {low: span.low, high: span.high}; else delete saved[key];
  }
  write(saved);
  showState(editedKey, end);
  drawFocus();
  cancelPreview(false);
  if (editedKey && !typed(editedKey, editedKey, end).bad) {
    const ticket = previewTicket;
    previewTimer = setTimeout(() => {
      previewTimer = null;
      if (ticket !== previewTicket) return;
      const draft = previewDraft(editedKey, end);
      if (draft) sendPreview(nextSeq(), ticket, draft.doc, draft.planSpec);
    }, 450);
  }
}
// 離開那一格（change）：固定值兩格同步在這裡才判斷，不在每打一個字；再把目前值夾進範圍並寫進方案。
function committed(event) {
  if (document.body.hasAttribute("data-custom-room") || asymmetric()) return;
  const target = event.target;
  const key = target.closest?.("[data-key]")?.dataset.key;
  if (!key) return;
  cancelPreview(false);
  const end = endOf(target);
  if (end && fixedRow[key]) {
    const val = number(target);
    if (val !== null) {
      const other = input(key, end === "min" ? "max" : "min");
      const otherVal = number(other);
      if (end === "min" || otherVal === null || val <= otherVal) {
        other.value = target.value;
        justSynced = other;
      }
    }
  }
  bad = null;
  const saved = read(), before = read();
  for (const [rowKey] of ROWS) {
    const span = typed(rowKey, null, null, rowKey === key ? target.id : null);
    if (span.bad) { bad ??= span.bad; continue; }
    fixedRow[rowKey] = span.low === span.high;
    if (span.high > span.low) saved[rowKey] = {low: span.low, high: span.high}; else delete saved[rowKey];
  }
  write(saved);
  showState(null, null);
  applyKey(key, before);
}
const distance = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
function toward(a, b, dist, clamp = true) {
  const len = distance(a, b);
  if (len <= PLAN_TOL || dist <= 0) return a;
  const t = clamp ? Math.min(1, dist / len) : dist / len;
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}
function planFrame(room, fw) {
  const [lengthKey, widthKey] = window.roomPlanDimensionKeys(fw);
  const depth = room[lengthKey], width = room[widthKey];
  const toRoom = ([px, py]) => ({x0: [px, py], xL: [room.Lx - px, room.Ly - py],
    y0: [room.Lx - py, px], yL: [py, room.Ly - px]}[fw]);
  const quad = (sf, sb) => ({
    front_left: [0, sf],
    front_right: [0, width - sf],
    back_left: [depth, sb],
    back_right: [depth, width - sb],
  });
  return {depth, width, toRoom, quad};
}
function cornerCutSegment(quad, corner, cut) {
  const {along_end_m: end, along_side_m: side} = cut;
  if (end <= PLAN_TOL || side <= PLAN_TOL) return null;
  const [endName, sideName] = CORNER_NEIGHBORS[corner];
  const here = quad[corner];
  const onEnd = toward(here, quad[endName], end, false);
  const onSide = toward(here, quad[sideName], side, false);
  return distance(onEnd, onSide) < MIN_WALL_M - PLAN_TOL ? null : [onEnd, onSide];
}
function planCuts(frame, plan) {
  const quad = frame.quad(get(plan, "side_front"), get(plan, "side_back"));
  const {front_left: fl, front_right: fr, back_left: bl, back_right: br} = quad;
  // 照 PlanWalls：先用原腿長量出有效斜邊，再用兩端有效的切角扣掉直牆長。
  const segments = Object.fromEntries(CORNERS.map(corner => [corner, cornerCutSegment(quad, corner, plan[corner])]));
  const used = (corner, leg) => segments[corner] ? plan[corner][leg] : 0;
  const end = (corner) => used(corner, "along_end_m"), side = (corner) => used(corner, "along_side_m");
  const remaining = [
    fr[1] - fl[1] - end("front_right") - end("front_left"),
    br[1] - bl[1] - end("back_left") - end("back_right"),
    distance(fl, bl) - side("front_left") - side("back_left"),
    distance(fr, br) - side("back_right") - side("front_right"),
  ];
  return remaining.some(len => len < MIN_WALL_M - PLAN_TOL) ? null : {quad, segments};
}
function planCutSegments(frame, plan) {
  const cuts = plan && planCuts(frame, plan);
  if (!cuts) return {};
  const {segments} = cuts;
  return Object.fromEntries(CORNERS.map(corner => [corner, segments[corner]?.map(frame.toRoom)]));
}
function planOutline(cuts) {
  if (!cuts) return [];
  const {quad, segments} = cuts;
  // 沿房間走一圈，後左、前右兩角先接側牆，再接端牆。
  return [
    ...(segments.front_left ?? [quad.front_left]),
    ...(segments.back_left?.toReversed() ?? [quad.back_left]),
    ...(segments.back_right ?? [quad.back_right]),
    ...(segments.front_right?.toReversed() ?? [quad.front_right]),
  ];
}
const samePoint = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-6;
const sameSegment = (a, b) => Boolean(a && b) && (
  (samePoint(a[0], b[0]) && samePoint(a[1], b[1])) ||
  (samePoint(a[0], b[1]) && samePoint(a[1], b[0]))
);
function cornerRangePreview(room, fw, drawnPlan) {
  if (asymmetric()) return null;
  const lowPlan = emptyPlan(fw), highPlan = emptyPlan(fw);
  let hasRange = false;
  for (const [key] of ROWS) {
    const span = typed(key, focusedKey, focusedEnd);
    if (span.bad) return null;
    // 固定列先等離格確定，再把打字中的值當成搜尋範圍。
    const low = fixedRow[key] ? current(key) : span.low;
    const high = fixedRow[key] ? low : span.high;
    put(lowPlan, key, low);
    put(highPlan, key, high);
    hasRange ||= high > low;
  }
  if (!hasRange) return null;
  const frame = planFrame(room, fw);
  const solid = planCuts(frame, drawnPlan ?? emptyPlan(fw));
  const max = planCuts(frame, highPlan), min = planCutSegments(frame, lowPlan);
  const maxOutline = planOutline(max), solidOutline = planOutline(solid);
  const overlaps = maxOutline.length === solidOutline.length
    && maxOutline.every((point, i) => samePoint(point, solidOutline[i]));
  const minimum = [];
  for (const corner of CORNERS) {
    const minSeg = min[corner];
    if (minSeg && !sameSegment(minSeg, max?.segments[corner]?.map(frame.toRoom))
        && !sameSegment(minSeg, solid?.segments[corner]?.map(frame.toRoom))) {
      minimum.push({corner, seg: minSeg});
    }
  }
  return {outline: overlaps ? [] : maxOutline.map(frame.toRoom), minimum};
}
// 游標進到某一格時，在平面圖用強調色標出它控制的左右對稱兩段（固定列一條、範圍列淡色必切段＋橘色範圍段＋兩端數字）。
function focusSegments(key, end, room, fw) {
  const {depth, width, toRoom, quad} = planFrame(room, fw);
  const drawnPlan = previewActive ? previewSpec : scheme?.scene?.plan;
  const sf = drawnPlan ? get(drawnPlan, "side_front") : 0;
  const sb = drawnPlan ? get(drawnPlan, "side_back") : 0;
  const {front_left: fl, front_right: fr, back_left: bl, back_right: br} = quad(sf, sb);
  const frontSpan = Math.max(0.2, (fr[1] - fl[1]) * 0.35), backSpan = Math.max(0.2, (br[1] - bl[1]) * 0.35);
  const leftSpan = Math.max(0.2, Math.hypot(bl[0] - fl[0], bl[1] - fl[1]) * 0.25);
  const rightSpan = Math.max(0.2, Math.hypot(br[0] - fr[0], br[1] - fr[1]) * 0.25);
  const rays = {
    side_front: [[[0, 0], [0, width], width * 0.35], [[0, width], [0, 0], width * 0.35]],
    side_back: [[[depth, 0], [depth, width], width * 0.35], [[depth, width], [depth, 0], width * 0.35]],
    front_end: [[fl, fr, frontSpan], [fr, fl, frontSpan]],
    front_side: [[fl, bl, leftSpan], [fr, br, rightSpan]],
    back_end: [[bl, br, backSpan], [br, bl, backSpan]],
    back_side: [[bl, fl, leftSpan], [br, fr, rightSpan]],
  }[key];
  const minBox = input(key, "min"), maxBox = input(key, "max");
  const low = number(minBox), high = number(maxBox);
  const center = toRoom([depth / 2, width / 2]);
  // 固定／範圍照預覽同一套判定（typed：固定列打字途中照離格後的值），不另看兩格數字大小（sol 複查）。
  const span = typed(key, key, end);
  if (!span.bad && span.low < span.high && low !== null && high !== null) {
    const labels = [minBox.value.trim(), maxBox.value.trim()];
    const items = rays.map(([origin, target]) => {
      const pLow = toward(origin, target, low);
      const pHigh = toward(origin, target, high);
      return {
        faint: low > 0 ? [toRoom(origin), toRoom(pLow)] : null,
        accent: [toRoom(pLow), toRoom(pHigh)],
        origin: toRoom(origin),
        target: toRoom(target),
        labels,
      };
    });
    return {range: true, items, center};
  }
  const activeVal = end === "min" ? low : end === "max" ? high : null;
  const otherVal = end === "min" ? high : end === "max" ? low : (low ?? high);
  const val = activeVal ?? otherVal ?? current(key);
  const demo = Math.max(0.35, Math.min(0.8, Math.min(depth, width) * 0.16));
  const segments = rays.map(([origin, target, limit]) => [
    toRoom(origin),
    toRoom(toward(origin, target, val > 0 ? val : Math.min(demo, limit))),
  ]);
  return {range: false, segments, demoOnly: val === 0, center};
}
function placeFocusLabels(svg, pairs, unit) {
  const vb = (svg.getAttribute("viewBox") || "").split(/\s+/).map(Number);
  const gap = 3 * unit;
  for (const {nodes, dir} of pairs) {
    try {
      const [b1, b2] = nodes.map((n) => n.getBBox());
      if (b1.width <= 0 || b1.height <= 0 || b2.width <= 0 || b2.height <= 0) continue;
      const overlapX = b1.x < b2.x + b2.width + gap && b2.x < b1.x + b1.width + gap;
      const overlapY = b1.y < b2.y + b2.height + gap && b2.y < b1.y + b1.height + gap;
      if (!overlapX || !overlapY) continue;
      if (Math.abs(dir[0]) >= Math.abs(dir[1])) {
        const push = ((b1.width + b2.width) / 2 + gap - Math.abs((b1.x + b1.width / 2) - (b2.x + b2.width / 2))) / 2;
        const sign = dir[0] >= 0 ? 1 : -1;
        nodes[0].setAttribute("x", String(Number(nodes[0].getAttribute("x")) - sign * push));
        nodes[1].setAttribute("x", String(Number(nodes[1].getAttribute("x")) + sign * push));
      } else {
        const push = ((b1.height + b2.height) / 2 + gap - Math.abs((b1.y + b1.height / 2) - (b2.y + b2.height / 2))) / 2;
        const sign = dir[1] >= 0 ? 1 : -1;
        nodes[0].setAttribute("y", String(Number(nodes[0].getAttribute("y")) - sign * push));
        nodes[1].setAttribute("y", String(Number(nodes[1].getAttribute("y")) + sign * push));
      }
    } catch { /* SVG 尚未排版時略過 */ }
  }
  if (vb.length !== 4 || vb.some((v) => !Number.isFinite(v))) return;
  const [vx, vy, vw, vh] = vb, pad = 2 * unit;
  for (const {nodes} of pairs) {
    for (const node of nodes) {
      try {
        const box = node.getBBox();
        if (box.width <= 0 || box.height <= 0) continue;
        let dx = 0, dy = 0;
        if (box.x < vx + pad) dx = vx + pad - box.x;
        else if (box.x + box.width > vx + vw - pad) dx = vx + vw - pad - (box.x + box.width);
        if (box.y < vy + pad) dy = vy + pad - box.y;
        else if (box.y + box.height > vy + vh - pad) dy = vy + vh - pad - (box.y + box.height);
        if (dx) node.setAttribute("x", String(Number(node.getAttribute("x")) + dx));
        if (dy) node.setAttribute("y", String(Number(node.getAttribute("y")) + dy));
      } catch { /* 同上 */ }
    }
  }
}
function syncLegendFocus() {
  const active = selected && !document.body.hasAttribute("data-custom-room") ? focusedKey : null;
  const box = byId("plan-shape");
  if (!box) return;
  for (const seg of box.querySelectorAll(".plan-legend-seg[data-key]")) {
    seg.classList.toggle("is-active", seg.dataset.key === active);
  }
  for (const row of box.querySelectorAll(".plan-shape-row[data-key]")) {
    row.classList.toggle("is-active", row.dataset.key === active);
  }
}
function drawFocus() {
  const scene = selected ? scheme?.scene : null;
  const room = scene?.room_m;
  const fw = window.inputRoomFrontWall();
  drawLegendFromInputs(fw);
  syncLegendFocus();
  const svg = byId("plan-xy");
  svg?.querySelector(".plan-shape-focus")?.remove();
  svg?.querySelector(".plan-shape-range")?.remove();
  if (!svg || !selected || document.body.hasAttribute("data-custom-room") || window.searchShownPlan?.()) return;
  const map = JSON.parse(svg.dataset.map || "null");
  if (!map || !room || !fw) return;
  const ns = "http://www.w3.org/2000/svg", unit = lastUnit || 1;
  // 房間座標換成畫面座標走平面圖共用的那一套（#1699 前牆朝上：x、y 兩軸會互換，不能各算各的）。
  const scr = (point) => window.planMap.toScreen(svg, point);
  const drawnPlan = previewActive ? previewSpec : scheme?.scene?.plan;
  const range = cornerRangePreview(room, fw, drawnPlan);
  if (range && (range.outline.length || range.minimum.length)) {
    const rangeGroup = document.createElementNS(ns, "g");
    rangeGroup.setAttribute("class", "plan-shape-range");
    rangeGroup.setAttribute("pointer-events", "none");
    if (range.outline.length) {
      const outline = document.createElementNS(ns, "polygon");
      outline.setAttribute("class", "range-max");
      outline.setAttribute("fill", "none");
      outline.setAttribute("points", range.outline.map(point => scr(point).join(",")).join(" "));
      outline.setAttribute("stroke-width", String(1.5 * unit));
      rangeGroup.append(outline);
    }
    for (const {corner, seg} of range.minimum) {
      const line = document.createElementNS(ns, "line");
      const [p1, p2] = [scr(seg[0]), scr(seg[1])];
      line.setAttribute("x1", p1[0]); line.setAttribute("y1", p1[1]);
      line.setAttribute("x2", p2[0]); line.setAttribute("y2", p2[1]);
      line.setAttribute("stroke-width", String(1.5 * unit));
      line.setAttribute("class", "range-min");
      line.dataset.corner = corner;
      line.dataset.bound = "min";
      rangeGroup.append(line);
    }
    svg.append(rangeGroup);
  }
  if (!focusedKey) return;
  const spec = focusSegments(focusedKey, focusedEnd, room, fw);
  const group = document.createElementNS(ns, "g");
  group.setAttribute("class", "plan-shape-focus");
  group.setAttribute("data-key", focusedKey);
  if (focusedEnd) group.setAttribute("data-end", focusedEnd);
  group.setAttribute("pointer-events", "none");
  const addLine = (a, b, width, cls = null, dashed = false) => {
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", scr(a)[0]); line.setAttribute("y1", scr(a)[1]);
    line.setAttribute("x2", scr(b)[0]); line.setAttribute("y2", scr(b)[1]);
    line.setAttribute("stroke-width", String(width));
    if (cls) line.setAttribute("class", cls);
    if (dashed) line.setAttribute("stroke-dasharray", `${5 * unit} ${3 * unit}`);
    group.append(line);
  };
  const addDot = (pt) => {
    const dot = document.createElementNS(ns, "circle");
    dot.setAttribute("cx", scr(pt)[0]); dot.setAttribute("cy", scr(pt)[1]);
    dot.setAttribute("r", String(3 * unit));
    group.append(dot);
  };
  const labelPairs = [];
  if (spec.range) {
    const cx = scr(spec.center)[0], cy = scr(spec.center)[1];
    const fontSize = String(16 * unit);
    for (const item of spec.items) {
      if (item.faint) addLine(item.faint[0], item.faint[1], 2 * unit, "faint");
      addLine(item.accent[0], item.accent[1], 3.5 * unit);
      for (const pt of item.accent) addDot(pt);
      const dx = scr(item.target)[0] - scr(item.origin)[0], dy = scr(item.target)[1] - scr(item.origin)[1];
      const len = Math.hypot(dx, dy);
      const dir = len > 1e-9 ? [dx / len, dy / len] : [1, 0];
      const midX = (scr(item.accent[0])[0] + scr(item.accent[1])[0]) / 2;
      const midY = (scr(item.accent[0])[1] + scr(item.accent[1])[1]) / 2;
      let nx = -dir[1], ny = dir[0];
      if (nx * (cx - midX) + ny * (cy - midY) < 0) { nx = -nx; ny = -ny; }
      const verticalSeg = Math.abs(nx) >= Math.abs(ny);
      const offset = (verticalSeg ? 8 : 14) * unit;
      const anchor = verticalSeg ? (nx >= 0 ? "start" : "end") : "middle";
      const nodes = item.accent.map((pt, idx) => {
        const text = document.createElementNS(ns, "text");
        text.setAttribute("x", String(scr(pt)[0] + nx * offset));
        text.setAttribute("y", String(scr(pt)[1] + ny * offset));
        text.setAttribute("font-size", fontSize);
        text.setAttribute("text-anchor", anchor);
        text.setAttribute("dominant-baseline", "central");
        text.textContent = item.labels[idx];
        group.append(text);
        return text;
      });
      labelPairs.push({nodes, dir});
    }
  } else {
    for (const [a, b] of spec.segments) {
      addLine(a, b, 3.5 * unit, null, spec.demoOnly);
      addDot(a);
      addDot(b);
    }
  }
  svg.append(group);
  if (labelPairs.length) placeFocusLabels(svg, labelPairs, unit);
}
function legendElement(tag, attrs = {}, text = null) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, String(value));
  if (text !== null) node.textContent = text;
  return node;
}
function buildLegend() {
  const svg = legendElement("svg", {
    class: "plan-shape-legend", width: 270, height: 380, viewBox: "0 0 270 380", "aria-hidden": "true",
  });
  const defs = legendElement("defs");
  const marker = legendElement("marker", {
    id: "plan-shape-arrow", viewBox: "0 0 6 6", refX: 3, refY: 3,
    markerWidth: 7, markerHeight: 7, markerUnits: "userSpaceOnUse", orient: "auto-start-reverse",
  });
  marker.append(legendElement("path", {d: "M0,0 L6,3 L0,6 z", fill: "context-stroke"}));
  defs.append(marker);
  svg.append(defs, legendElement("g", {class: "plan-legend-drawing"}));
  return svg;
}
function legendLine(cls, [x1, y1], [x2, y2], attrs = {}) {
  return legendElement("line", {class: cls, x1, y1, x2, y2, ...attrs});
}
function legendDimension(key, num, from, to, rail, labelOffset, {vertical = false, labelY = null} = {}) {
  const axis = vertical ? 1 : 0;
  const project = (point) => vertical ? [rail, point[axis]] : [point[axis], rail];
  const first = project(from), last = project(to);
  const middle = (from[axis] + to[axis]) / 2;
  const [cx, cy] = vertical ? [rail + labelOffset, labelY ?? middle] : [middle, rail + labelOffset];
  // 零長度仍標出欄位的位置，短箭頭只作定位用。
  const zero = samePoint(from, to);
  const start = zero ? project(vertical ? [0, middle - 5] : [middle - 5, 0]) : first;
  const end = zero ? project(vertical ? [0, middle + 5] : [middle + 5, 0]) : last;
  const group = legendElement("g", {class: "plan-legend-seg", "data-key": key});
  const guides = [legendLine("plan-legend-tick", from, first)];
  if (!zero) guides.push(legendLine("plan-legend-tick", to, last));
  group.append(
    legendLine("plan-legend-dim", start, end, {
      "marker-start": "url(#plan-shape-arrow)", "marker-end": "url(#plan-shape-arrow)",
    }),
    legendElement("circle", {class: "plan-legend-dot", cx, cy, r: 8}),
    legendElement("text", {class: "plan-legend-num", x: cx, y: cy + 4, "font-size": 11, "text-anchor": "middle"}, String(num)),
  );
  return {guides, group};
}
function legendMaximum(frame, fw) {
  const plan = emptyPlan(fw);
  for (const [key] of ROWS) {
    if (typed(key, focusedKey, focusedEnd).bad) return null;
    const value = number(input(key, "max"));
    if (value === null) return null;
    put(plan, key, value);
  }
  return planCuts(frame, plan);
}
function roomMaximum(key) {
  const low = number(byId(`room-min-${key}`)), high = number(byId(`room-max-${key}`));
  return low > 0 && high >= low ? high : null;
}
function drawLegendFromInputs(fw) {
  if (!selected || !fw || document.body.hasAttribute("data-custom-room")) return;
  const Lx = roomMaximum("Lx"), Ly = roomMaximum("Ly");
  // 長寬任一邊還沒輸入完，先保留上一次完整的示意圖。
  if (Lx === null || Ly === null) return;
  drawLegend(planFrame({Lx, Ly}, fw), fw);
}
function roomDimensionsChanged(event) {
  if (!/^room-(min|max)-L[xy]$/.test(event.target?.id ?? "")) return;
  drawLegendFromInputs(window.inputRoomFrontWall());
  syncLegendFocus();
}
function drawLegend(frame, fw) {
  const drawing = byId("plan-shape")?.querySelector(".plan-legend-drawing");
  if (!drawing || frame.width <= 0 || frame.depth <= 0) return;
  const scale = Math.min(190 / frame.width, 250 / frame.depth);
  if (!Number.isFinite(scale)) return;
  const width = frame.width * scale, height = frame.depth * scale;
  const center = 190, left = 135 - width / 2, top = center - height / 2, bottom = top + height;
  const toSvg = ([depth, width]) => [left + width * scale, top + depth * scale];
  const valid = asymmetric() ? null : legendMaximum(frame, fw);
  const rectangle = frame.quad(0, 0);
  const quad = valid?.quad ?? rectangle;
  const cornerPoint = (corner) => toSvg(quad[corner]);
  const cut = (corner) => valid?.segments[corner]?.map(toSvg);
  const label = (text, x, y, attrs = {}) => legendElement("text", {
    class: "plan-legend-label", x, y, "font-size": 14, "text-anchor": "middle", ...attrs,
  }, text);
  const wallLabelX = Math.max(160, left + width - 14);
  drawing.replaceChildren(
    legendElement("rect", {class: "plan-legend-box", x: left, y: top, width, height, fill: "none"}),
    label("前牆", wallLabelX, top - 10), label("後牆", wallLabelX, bottom + 19),
    label("側牆", 255, center, {transform: `rotate(-90 255 ${center})`}),
  );
  for (const side of ["left", "right"]) {
    const front = `front_${side}`, back = `back_${side}`;
    if (!samePoint(quad[front], rectangle[front]) || !samePoint(quad[back], rectangle[back])) {
      drawing.append(legendLine("plan-legend-range", cut(front)?.[1] ?? cornerPoint(front), cut(back)?.[1] ?? cornerPoint(back)));
    }
  }
  for (const corner of CORNERS) {
    const segment = cut(corner);
    if (segment) drawing.append(legendLine("plan-legend-range", ...segment, {"data-corner": corner}));
  }
  const dimensions = [];
  for (const [end, index, direction] of [["front", 1, -1], ["back", 4, 1]]) {
    const corner = `${end}_left`, start = toSvg(rectangle[corner]), joint = cornerPoint(corner);
    const segment = cut(corner);
    const [onEnd, onSide] = segment ?? [joint, joint];
    const y = start[1];
    // 橫長房的前後箭頭可以很近，標號分放在中心上下，箭頭仍對準實際端點。
    const separate = (labelY) => direction < 0 ? Math.min(labelY, center - 12) : Math.max(labelY, center + 12);
    if (segment) {
      drawing.append(label("斜牆", (onEnd[0] + onSide[0]) / 2 + 20, separate((onEnd[1] + onSide[1]) / 2 + 4),
        {class: "plan-legend-slanted"}));
    }
    dimensions.push(
      legendDimension(`side_${end}`, index, start, joint, y + direction * 14, direction * 11),
      legendDimension(`${end}_end`, index + 1, joint, onEnd, y + direction * 34, direction * 11),
      legendDimension(`${end}_side`, index + 2, joint, onSide, Math.min(joint[0], onSide[0]) - 14, -11,
        {vertical: true, labelY: separate((joint[1] + onSide[1]) / 2)}),
    );
  }
  drawing.append(...dimensions.flatMap(dim => dim.guides), ...dimensions.map(dim => dim.group));
}
function build() {
  const box = document.createElement("div");
  box.id = "plan-shape";
  box.hidden = true;
  box.setAttribute("role", "group");
  box.setAttribute("aria-label", "多角形切角（左右對稱）");
  box.append(buildLegend());
  const fields = document.createElement("div");
  fields.className = "plan-shape-fields";
  const head = document.createElement("div");
  head.className = "plan-shape-head";
  const fixedNote = document.createElement("span");
  fixedNote.className = "plan-shape-fixed";
  fixedNote.textContent = "兩格一樣＝固定";
  const colMin = document.createElement("span");
  colMin.className = "plan-shape-col-min";
  colMin.textContent = "最少";
  const colMax = document.createElement("span");
  colMax.className = "plan-shape-col-max";
  colMax.textContent = "最多";
  head.append(fixedNote, colMin, colMax);
  fields.append(head);
  for (let gi = 0; gi < GROUPS.length; gi++) {
    const group = GROUPS[gi];
    const heading = document.createElement("h4");
    heading.className = gi > 0 ? "plan-shape-group plan-shape-group-sep" : "plan-shape-group";
    heading.textContent = group.title;
    if (group.note) {
      const small = document.createElement("small");
      small.textContent = group.note;
      heading.append(small);
    }
    fields.append(heading);
    for (let ri = 0; ri < group.rows.length; ri++) {
      const [key, label] = group.rows[ri];
      const row = document.createElement("div");
      row.className = "plan-shape-row";
      row.dataset.key = key;
      const badge = document.createElement("span");
      badge.className = "plan-shape-num";
      badge.setAttribute("aria-hidden", "true");
      badge.textContent = String(group.start + ri);
      const title = document.createElement("span");
      title.className = "k";
      title.textContent = label;
      row.append(badge, title);
      for (const end of ["min", "max"]) {
        if (end === "max") {
          const tilde = document.createElement("span");
          tilde.className = "plan-shape-to";
          tilde.textContent = "～";
          row.append(tilde);
        }
        const cell = document.createElement("span");
        cell.className = `room-${end}`;
        cell.dataset.key = key;
        const field = document.createElement("input");
        field.id = `plan-${key.replaceAll("_", "-")}-${end}`;
        field.type = "number";
        field.min = "0";
        field.step = "0.1";
        field.setAttribute("aria-label", `${label}${end === "min" ? "最少" : "最多"}（公尺；兩格一樣＝固定）`);
        cell.append(field);
        row.append(cell);
      }
      const unit = document.createElement("span");
      unit.className = "plan-shape-unit";
      unit.textContent = "m";
      row.append(unit);
      fields.append(row);
      if (CORNER_PAIRS.some((pair) => pair.includes(key))) {
        const note = document.createElement("p");
        note.className = "plan-leg-note";
        note.dataset.for = key;
        note.hidden = true;
        note.textContent = "另一條也要填才會切";
        fields.append(note);
      }
    }
  }
  const state = document.createElement("p");
  state.id = "plan-range-state";
  state.className = "room-range-state";
  state.setAttribute("aria-live", "polite");
  fields.append(state);
  box.append(fields);
  box.addEventListener("input", changed);
  box.addEventListener("change", committed);
  box.addEventListener("focusin", (event) => {
    if (event.target === justSynced) {
      justSynced = null;
      event.target.select();
    } else {
      justSynced = null;
    }
    if (!document.body.hasAttribute("data-custom-room")) {
      base ??= Object.fromEntries(ROWS.map(([key]) => [key, current(key)]));
      focusedKey = event.target?.closest?.("[data-key]")?.dataset.key ?? null;
      focusedEnd = endOf(event.target);
      drawFocus();
    }
  });
  box.addEventListener("focusout", (event) => {
    const leftKey = event.target?.closest?.("[data-key]")?.dataset.key ?? null;
    if (!box.contains(event.relatedTarget)) {
      justSynced = null;
      base = null;
      focusedKey = null;
      focusedEnd = null;
      cancelPreview(true);
      drawFocus();
      showPlan();
    } else {
      const nextKey = event.relatedTarget?.closest?.("[data-key]")?.dataset.key ?? null;
      if (leftKey && leftKey !== nextKey && base) base[leftKey] = current(leftKey);
      focusedKey = nextKey;
      focusedEnd = endOf(event.relatedTarget);
      drawFocus();
    }
  });
  byId("fact-room").after(box);
}
function ensurePickedCorners(priorCorners) {
  if (typeof designForEdit !== "function" || (typeof zoneDesignBroken !== "undefined" && zoneDesignBroken)) return;
  const design = designForEdit();
  if (!Array.isArray(design.picked_corners)) design.picked_corners = priorCorners;
}
function setPlanShape(on, preview = true, priorCorners = null) {
  cancelPreview(false);
  previewActive = false;
  previewSpec = null;
  selected = on;
  byId("plan-shape").hidden = !on;
  if (!on) { focusedKey = null; focusedEnd = null; drawFocus(); }
  if (typeof scheme === "undefined" || !scheme) return;
  const legacyCorners = Array.isArray(priorCorners)
    ? priorCorners
    : Object.keys(scheme.scene.plan?.corner_materials ?? {});
  const refused = !on && asymmetric();
  rectangleRefused = refused;
  if (refused) on = true;  // 不對稱平面不能由這裡刪；保留房型、方案與六格，只講怎麼改。
  selected = on;
  byId("plan-shape").hidden = !on;
  writeShape(on);
  shownFor = schemeName();
  bad = null;
  base = null;
  byId("room-box").setAttribute("aria-pressed", String(!selected));
  byId("room-plan").setAttribute("aria-pressed", String(selected));
  if (refused) { showPlan(); return; }  // 不標改動、不預覽，也不觸發存檔。
  let changedShape = false;
  if (!on && scheme.scene.plan) {
    // 斜牆分區跟著平面一起拿掉：那幾角在 03 設的做法也拿掉（#2026 第三棒），不留沒有對應區的設定。
    const zones = typeof zoneDesign !== "undefined" ? zoneDesign?.zones : null;
    for (const corner of Object.keys(scheme.scene.plan.corner_zones ?? {})) if (zones) delete zones[corner];
    delete scheme.scene.plan; changedShape = true;
  }
  if (on) {
    ensurePickedCorners(legacyCorners);
  } else if (typeof zoneDesign !== "undefined" && zoneDesign && "picked_corners" in zoneDesign) {
    if (!Array.isArray(zoneDesign.picked_corners) || zoneDesign.picked_corners.length) changedShape = true;
    zoneDesign.picked_corners = [];
  }
  if (on) showPlan(); else showState();
  if (on) drawFocus();
  window.renderInitialMaterials?.();
  if (!preview) return;
  if (changedShape) redraw();
  else if (on) action(() => refreshPlan());  // 全零不改方案，但平面仍換成多角形這一種外框畫法
}
// 採用搜出來的那一間：房型固定下來，清掉搜尋範圍；同一份方案物件就地換平面也要明確回填六格。
// 呼叫者接著馬上走存檔檢查，這裡不先發中途預覽，免得新平面配舊尺寸／舊門窗先撞一次 422。
function fill(plan) {
  cancelPreview(false);
  previewActive = false;
  previewSpec = null;
  write({});
  const priorCorners = Object.keys(scheme?.scene?.plan?.corner_materials ?? {});
  if (plan) scheme.scene.plan = structuredClone(plan);
  else delete scheme.scene.plan;
  setPlanShape(Boolean(plan), false, priorCorners);
  showPlan();
}
// 全零不送 plan 時伺服器只畫長方形底框；畫面上仍是一般房間外框，但不為了這個顯示把空 plan 寫進方案。
function zeroOutline() {
  const svg = byId("plan-xy");
  if (!selected || scheme.scene.plan || svg.querySelector("polygon.plan-outline")) return;
  const rect = svg.querySelector(":scope > rect:not(.plan-box)");
  if (!rect) return;
  const x = Number(rect.getAttribute("x")), y = Number(rect.getAttribute("y"));
  const width = Number(rect.getAttribute("width")), height = Number(rect.getAttribute("height"));
  const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
  polygon.setAttribute("class", "plan-outline");
  polygon.setAttribute("points", `${x},${y + height} ${x},${y} ${x + width},${y} ${x + width},${y + height}`);
  polygon.setAttribute("fill", "none");
  polygon.setAttribute("stroke", rect.getAttribute("stroke") ?? "#334b58");
  polygon.setAttribute("stroke-width", rect.getAttribute("stroke-width") ?? "1");
  rect.after(polygon);
}
// 同一份方案換物件（例如換初始材質）不洗掉範圍；開另一份才照它有沒有 plan 選房型。
let adoptedPlan = null;  // 已經把斜牆材質寫回表單的那一份預覽（同一份重畫不再寫）
function sync(event) {
  if (typeof scheme === "undefined" || !scheme || document.body.hasAttribute("data-custom-room")) return;
  const plan = scheme.scene.plan;
  const switched = shownFor !== schemeName();
  if (switched) {
    cancelPreview(false);
    previewActive = false;
    previewSpec = null;
    shownFor = schemeName();
    selected = plan ? true : readShape() ?? false;  // 檔裡有平面就以檔為準；sessionStorage 只補沒有平面的選擇。
    rectangleRefused = false;
    bad = null;
    base = null;
    focusedKey = null;
    focusedEnd = null;
    if (selected) ensurePickedCorners(Object.keys(plan?.corner_materials ?? {}));
  }
  if (event?.target?.id === "plan-xy" && event.detail?.unit) lastUnit = event.detail.unit;
  // /api/plan 已照真實牆段補好或清掉斜牆材質；寫回同一份方案，表單、預覽與之後存檔才一致。
  const drawn = event?.target?.id === "plan-xy" ? event.detail?.plan : null;
  // 只採用表單這一份方案剛回來的預覽：搜房型候選圖（room_search.js 畫的別間房）、打字暫時預覽、同一份舊圖重畫都不回寫，
  // 否則使用者剛換的斜牆材質會被舊圖或暫時預覽蓋回去（sol 審 H6a 第三輪、#1701 第 2 條）。
  const fresh = drawn && typeof shownPlan !== "undefined" && drawn === shownPlan && drawn !== adoptedPlan;
  if (fresh) {
    adoptedPlan = drawn;
    previewActive = false;
    previewSpec = null;
  }
  if (plan && fresh && Object.hasOwn(drawn, "corner_materials")) {
    ensurePickedCorners(Object.keys(plan.corner_materials ?? {}));
    if (drawn.corner_materials && Object.keys(drawn.corner_materials).length)
      plan.corner_materials = structuredClone(drawn.corner_materials);
    else delete plan.corner_materials;
  }
  byId("room-box").setAttribute("aria-pressed", String(!selected));
  byId("room-plan").setAttribute("aria-pressed", String(selected));
  byId("room-upload").setAttribute("aria-pressed", "false");
  byId("plan-shape").hidden = !selected;
  if (base) showState(); else showPlan();
  zeroOutline();
  drawFocus();
  if (switched || fresh) window.renderInitialMaterials?.();
}
function renamed(from, to) {
  if (from === to) return;
  write(read(from), to);
  writeShape(readShape(from) ?? selected, to);
  if (schemeName() === to) { shownFor = null; sync(); }
}
// 錯值不默默當成固定：同 room_range.js，下一步與搜房型先擋下、指回那一格。
function invalid() {
  if (!bad) return false;
  window.showSetupTab?.("room");
  byId(bad)?.focus();
  return true;
}
document.addEventListener("click", (event) => {
  if (!event.target.closest?.("#to-step-02, #room-search") || !invalid()) return;
  event.preventDefault();
  event.stopImmediatePropagation();
}, true);
build();
byId("room-range")?.addEventListener("input", roomDimensionsChanged);
byId("room-range")?.addEventListener("change", roomDimensionsChanged);
document.addEventListener("plan-drawn", sync);
window.setPlanShape = setPlanShape;
window.fillPlanShape = fill;
window.planShapeSelected = () => (shownFor === schemeName() ? selected : Boolean(scheme?.scene?.plan || readShape()));
// 採用候選房那一刻的表單預覽已算舊資料；標成已採用，之後同一物件重畫不再寫回斜牆材質。
window.planShapeAdopted = (plan = typeof shownPlan === "undefined" ? null : shownPlan) => { adoptedPlan = plan; };
window.planPreviewSpec = () => (previewActive ? previewSpec : null);
window.planRanges = ranges;
window.planRangeRenamed = renamed;
window.planShapeInvalid = invalid;
const roomRangeRenamed = window.roomRangeRenamed;
window.roomRangeRenamed = (from, to) => { roomRangeRenamed?.(from, to); renamed(from, to); };
})();
