/* 03 頁的斜牆分區（#2026 第三棒）。
   斜牆的分區住在 scene.plan.corner_zones（u 沿斜牆寬、從前牆或後牆那一端量起，v 是房高），六面牆的照舊住在
   scene.surface_zones_by_wall；讀寫一律走這裡的 faceZoneList／setFaceZones，不在別處各自判。
   畫面方向照伺服器給的面資料（zone_block_names.face_labels 的 flip_u：畫面左右翻不翻；beside：前後牆、側牆是哪一面）。
   沒切過的斜牆是整面一區（材料照 01 的初始材質，沒給就跟著側牆）；第一次在 03 貼處理材或交給最佳化時，伺服器把它換成
   一區蓋滿整面的矩形（老闆 12 月拍板 B，corner_materials 只留給 01 的初始原牆）；只是點一下、選整面不改方案。 */
const ZONE_CORNER_NAMES = ["front_left", "front_right", "back_left", "back_right"];
function isCornerFace(wall) { return ZONE_CORNER_NAMES.includes(wall); }
// 材料放不放得上去照一般直牆看（同伺服器 zone_targets.wrong_face）。
function placementFace(wall) { return isCornerFace(wall) ? "x0" : wall; }
function cornerZonesOf(wall) { return scheme?.scene?.plan?.corner_zones?.[wall] ?? null; }
// 這一面現在存的分區（六面照 surface_zones_by_wall；斜牆沒切過回 null）。
function storedFaceZones(wall) {
  return isCornerFace(wall) ? cornerZonesOf(wall) : scheme.scene.surface_zones_by_wall?.[wall] ?? null;
}
// 換掉一面的分區：斜牆寫進 corner_zones，那一角整面一種材質的紀錄拿掉（兩格不並存，方案驗證也這樣擋）。
function setFaceZones(wall, zones) {
  if (!isCornerFace(wall)) { scheme.scene.surface_zones_by_wall[wall] = zones; return; }
  const plan = scheme.scene.plan;
  plan.corner_zones = {...(plan.corner_zones ?? {}), [wall]: zones};
  if (plan.corner_materials && wall in plan.corner_materials) {
    delete plan.corner_materials[wall];
    if (!Object.keys(plan.corner_materials).length) delete plan.corner_materials;
  }
}
function cornerSideWall(wall) { return zoneFaces()[wall]?.beside?.[1] ?? null; }
// 沒切過的斜牆整面那一塊：01 給的初始材質，沒給就是側牆那一面的材料。
function cornerWholeMaterial(wall) {
  const own = scheme.scene.plan?.corner_materials?.[wall]?.material;
  if (own) return own;
  const side = cornerSideWall(wall);
  return side ? wallMaterial(side) : null;
}
// 斜牆站在房間裡看的方向（同 ZONE_VIEWS 的寫法）：沒翻時畫面左邊是前後牆那一端（u=0）。
function cornerView(wall) {
  const face = zoneFaces()[wall];
  if (!face?.beside) return null;
  const [end, side] = face.beside;
  return {flipU: Boolean(face.flip_u), flipV: false, left: face.flip_u ? side : end, right: face.flip_u ? end : side,
          top: "ceiling", bottom: "floor"};
}
function zoneView(wall) { return ZONE_VIEWS[wall] ?? cornerView(wall); }
function cornerWidth(wall) {
  const edge = zoneFaces()[wall]?.edge;
  return edge ? Math.hypot(edge[1][0] - edge[0][0], edge[1][1] - edge[0][1]) : null;
}
// 斜牆分區沒自帶散射時照側牆（伺服器 corner_zone_scattering 排好的一句）；判決還沒回來是空字串。
function cornerScatteringWords(wall, key) {
  return zoneLimitsFresh() ? zoneLimits.corner_scattering?.[wall]?.[key] ?? "" : "";
}
// 這一面斜牆看起來是不是整面一區（沒切過，或切成一區蓋滿整面）。
function cornerLooksWhole(wall) {
  const zones = cornerZonesOf(wall);
  return !zones || zones.length === 1;
}
// 對面那一角（「兩邊一起畫」抄過去的那一面；同伺服器 stage_three_plan.MIRROR_CORNER）。
const CORNER_TWIN = {front_left: "front_right", front_right: "front_left", back_left: "back_right", back_right: "back_left"};
// 交伺服器切一面斜牆（mirror：兩邊一起畫）。成功回 {walls, message}；切不成回 {error, thin}。
// 兩邊一起畫時對面那一角記的做法也帶去：伺服器要看抄過去會不會改掉對面框外原本的做法（#2063 R1 第 4 項）。
async function requestCornerCut(document_, wall, boxes, mirror) {
  const faces = mirror ? [wall, CORNER_TWIN[wall]] : [wall];
  const settings = Object.entries(zoneDesign?.zones ?? {}).filter(([face, zones]) => faces.includes(face) && zones && Object.keys(zones).length);
  const {response, data} = await reply(fetch("/api/corner-zone-cut", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({scheme: document_, corner: wall, boxes, mirror, ...(settings.length ? {zone_settings: Object.fromEntries(settings)} : {})})}));
  return response.ok ? data : {error: data.display_error || data.error, thin: data.thin ?? []};
}
// 切好的那幾面寫回方案，做法照 inherited 跟著走（同六面牆的 applyCut）。
function acceptCornerCut(walls) {
  for (const [face, cut] of Object.entries(walls)) {
    setFaceZones(face, cut.zones);
    remapZoneDesign(face, cut.inherited);
  }
}
// 沒切過的斜牆第一次在 03 改做法：先交伺服器換成一區蓋滿整面的矩形（拍板 B），回這一面切好的那一份（還沒寫進方案）。
// 換好的先只疊在送伺服器的那一份上（draftWallDocument），套用成功才寫進方案（commitCornerCuts）；套用沒成，方案、做法、
// 磁碟都跟按之前一樣（#2063 R1 第 5 項：修前先寫進方案，批次 409 退回、畫面說一區都沒改，自動存檔照樣把換過的方案存走）。
let pendingCornerCuts = null;
async function wholeCornerCut(wall) {
  const data = await requestCornerCut(wallDocument(), wall, [], false);
  if (data.error) throw new Error(data.error);
  return data.walls[wall];
}
// 送伺服器的那一份：表單現在的樣子，加上這一趟還沒寫進方案的斜牆換法。
function draftWallDocument() {
  const document_ = wallDocument();
  for (const [wall, cut] of Object.entries(pendingCornerCuts ?? {})) {
    const plan = document_.scene.plan;
    plan.corner_zones = {...(plan.corner_zones ?? {}), [wall]: structuredClone(cut.zones)};
    if (plan.corner_materials && wall in plan.corner_materials) {
      delete plan.corner_materials[wall];
      if (!Object.keys(plan.corner_materials).length) delete plan.corner_materials;
    }
  }
  return document_;
}
// 套用成功：這一趟換好的斜牆寫進方案、做法照 inherited 跟著走（只寫一次）。
function commitCornerCuts() {
  const cuts = pendingCornerCuts;
  pendingCornerCuts = null;
  if (cuts) acceptCornerCut(cuts);
}
// 01 改了切角或房高：斜牆分區照比例縮放；那一角不再切出斜牆的，分區與做法一起拿掉。回 {moved, dropped, message, refused, stale}
// （message 是那一句，沒有是空字串）。still：等回覆的時候又改了一次房高就回 false，這一趟不寫。
// 連打兩次只認最後一次送出去的（晚到的舊回覆不蓋掉新的）。縮完有一區窄到造殼會併掉，伺服器整次不改、回 refused 一句白話
// （#2063 R1 第 7 項）：這裡一區都不寫，把切角改回去（見下一段）。
// 一連串改動（上一趟還沒回來又改了一格）的分區只有最後那一趟縮好才動，所以每一趟送出時記的 undo（改切角那一支給的：把那一格
// 改回送出前的值）倒著做完，就回到這一串第一格改之前、跟現在的分區對得上的那一份。最後那一趟被拒、伺服器出錯或斷線就整串
// 倒回去（出錯照樣丟給呼叫的人講），縮好了這一串就清掉（#2063 R2 擋項 C：修前被拒只改回最後那一格、出錯一格都不改回，
// 新切角配舊分區，之後連改喇叭每一次存檔都 422、永遠存不進去）。
// 送出時那一份方案、平面已經不是現在這一份（換了方案、重讀、採用搜出來的房型）或後面又送了一趟：晚到的回覆回 stale，
// 分區、做法、表單一個字都不寫，呼叫的人也不再拿它送圖面檢查（#2063 R2 擋項 A：修前寫進新開的那一份、沒標改動，
// 之後改喇叭就把上一份的切線存進這一份）。分區座標、改回去的切角都是程式換的、不發 input：改動號碼在這裡加一，自動存檔才會再存。
// 還在路上的那幾趟（縮放、被拒改回）落地之前 pendingCornerResize 回一個不會失敗的等待：elevation.js 把它併進
// pendingRoomResize，換方案、存檔、離開前、圖面檢查都先等它（修前離開前那一次存檔不等，拿新切角配舊分區去存、422 跳「存不進去」）。
let cornerResizeTicket = 0, cornerResizesOut = 0, cornerSettling = null, cornerUndo = [], cornerUndoFor = null;
window.cornerResizeInFlight = () => cornerResizesOut > 0;
async function cornerResizeSettled() { while (cornerSettling) await cornerSettling; }
window.pendingCornerResize = () => (cornerSettling ? cornerResizeSettled() : null);
function resizeCornerZones(still = () => true, undo = null) {
  const none = {moved: false, dropped: [], message: "", refused: "", stale: false};
  const live = scheme, plan = live?.scene?.plan;
  if (!plan?.corner_zones) return Promise.resolve(none);
  if (cornerUndoFor !== plan) { cornerUndo = []; cornerUndoFor = plan; }  // 換了一份平面：從頭記
  if (undo) cornerUndo.push(undo);
  const ticket = ++cornerResizeTicket;
  const current = () => ticket === cornerResizeTicket && live === scheme && scheme.scene.plan === plan && Boolean(plan.corner_zones)
    && still();
  cornerResizesOut += 1;
  const work = (async () => {
    let data, failure = null;
    try { data = await api("/api/corner-zone-resize", "POST", collect()); } catch (error) { failure = error; } finally {
      cornerResizesOut -= 1;
    }
    if (!current()) return {...none, stale: true};
    if (failure || data.refused) {
      const steps = cornerUndo.splice(0).reverse();
      for (const step of steps) step();
      if (steps.length) { ++editRevision; runEdited = true; }
      if (failure) throw failure;
      return {...none, refused: data.refused};
    }
    cornerUndo = [];
    const dropped = data.dropped ?? [];
    let moved = dropped.length > 0;
    for (const [corner, cells] of Object.entries(data.zones ?? {})) {
      for (const zone of plan.corner_zones[corner] ?? []) {
        if (cells[zone.id]) { Object.assign(zone, cells[zone.id]); moved = true; }
      }
    }
    for (const corner of dropped) {
      delete plan.corner_zones[corner];
      if (zoneDesign?.zones) delete zoneDesign.zones[corner];
    }
    if (!Object.keys(plan.corner_zones).length) delete plan.corner_zones;
    if (moved) { ++editRevision; runEdited = true; }
    return {moved, dropped, message: data.message ?? "", refused: "", stale: false};
  })();
  const settled = work.then(() => {}, () => {});
  cornerSettling = settled;
  settled.then(() => { if (cornerSettling === settled) cornerSettling = null; });
  return work;
}
window.resizeCornerZones = resizeCornerZones;
// 01 改房高：先問斜牆分區縮不縮得過去（不寫方案），被拒回那一句白話、縮得過去回空字串；直牆等這一句才縮（elevation.js）。
async function cornerResizeRefusal() {
  const data = await api("/api/corner-zone-resize", "POST", collect());
  return data.refused ?? "";
}
// 斜牆分區現在合的房高（每一角最上面那一條邊；01 改房高被拒時改回這一個）。
function cornerZonesHeight() {
  const cells = Object.values(scheme?.scene?.plan?.corner_zones ?? {}).flat();
  return cells.length ? Math.max(...cells.map(zone => zone.v_m[1])) : null;
}
