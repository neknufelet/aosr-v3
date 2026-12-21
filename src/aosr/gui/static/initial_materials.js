/* 01「初始材質」（#1342 設計稿 IA01）：前、後、左、右牆、地板、天花（與切了角的斜牆）一面一列，各寫現在是材料庫哪一筆，▸ 打開換一筆（切了區的面，沒圈的那幾區與貼上去那幾層背後的牆一起換）；
   門窗在右欄自己一頁（#initial-openings-box，老闆 12-05 右欄改分頁；12-01：按門窗不帶去 03）：每一個門窗換種類、改大小位置、刪掉，或在哪面牆加一個；牆上切框走 elevation.js 同一條路。材料照方案那一面整面一區的材料讀，換的時候整份方案照 walls.js 同一條路送。 */
(() => {
const byId = (id) => document.getElementById(id);
// 設計設定只寫了 picked_corners 時也要算有內容，存檔與 /api/plan 才會一起帶（zone_modes.js 還沒列這一格）。
const baseDesignHasContent = typeof designHasContent === "function" ? designHasContent : null;
if (baseDesignHasContent) {
  window.designHasContent = (design) => baseDesignHasContent(design) || Array.isArray(design?.picked_corners);
}
// 一面一列（老闆 12-01：不要「牆 4 面」）：前、後、左、右照伺服器排的牆名（app.js 的 wallNames），再來地板、天花、多角形的四面斜牆。
const FACE_ORDER = ["前牆", "後牆", "左牆", "右牆"];
const CORNERS = {front_left: "前左斜牆", front_right: "前右斜牆", back_left: "後左斜牆", back_right: "後右斜牆"};
// 平面前牆 → [左側牆, 右側牆]（geometry/plan_walls.py PlanFrame.box_wall；考卷逐格對引擎那一張）。
const CORNER_SIDE = {x0: ["y0", "yL"], xL: ["yL", "y0"], y0: ["xL", "x0"], yL: ["x0", "xL"]};
function wallOrder() {
  const sides = ["x0", "xL", "y0", "yL"];
  const named = FACE_ORDER.map(name => sides.find(wall => wallNames[wall] === name));
  return named.every(Boolean) ? named : sides;
}
function cornerSide(corner, plan, order = wallOrder()) {
  const fw = plan?.front_wall ?? (typeof inputPreview === "undefined" ? null : inputPreview?.room_facts?.front_wall);
  return CORNER_SIDE[fw]?.[corner.endsWith("left") ? 0 : 1] ?? order[corner.endsWith("left") ? 2 : 3];
}
function polygonSelected() {
  return typeof window.planShapeSelected === "function" ? window.planShapeSelected() : Boolean(scheme?.scene?.plan);
}
function groups() {
  const order = wallOrder();
  const faces = [...order, "floor", "ceiling"].map(wall => ({key: wall, name: wallNames[wall], walls: [wall]}));
  const plan = scheme.scene.plan;
  // 斜牆跟哪一面外框側牆走，照平面自己的前牆（引擎 PlanFrame.box_wall 同一張表），不照聆聽者的左右手：兩者可以不同
  // （Astra 補審 #1135 r2-N2：前牆 y0、喇叭朝 x0，前左斜牆引擎跟 xL 走，這裡曾取 y0）。
  const side = (corner) => cornerSide(corner, plan, order);
  const corners = polygonSelected() ? Object.keys(CORNERS) : [];
  return [...faces, ...corners.map(corner => ({key: corner, name: CORNERS[corner], walls: [side(corner)], corner}))];
}
const CONSTANT = "constant";
let opened = null;
let picked = null;  // 3D 圖上點到的那一面

// 材料庫那一筆的名字不帶括號裡的補充（滑過去看全名）。
function shortName(label) { return label.replace(/（[^）]*）$/, ""); }
// 門窗：內建那幾筆照名字認（Astra 審 #1498 第 4 條：自己做的「窗下磚牆」不是窗）；自己做的照明示的用途認——標成門窗組的才算
// （逐塊審主線第二步「材料庫與設計器」高 6：修前 03 套上的自製窗在 01 不算開口，同位置加門把它整區裁掉）。
function isOpening(entry) {
  return zoneBuiltinIds.has(entry.id) ? /[門窗]/.test(entry.label) : entry.placement?.group === "door_window";
}
// 能當初始材質的：材料庫裡本身就是一整面的那幾筆（不是貼上去的、不是門窗），加上自己做的整片天花（天花才有，老闆 12-04：
// 自己做的「天花 矽酸鈣板」要在天花選得到；內建那一筆穿孔石膏板天花是吸音處理，不當原本的天花），而且這一組每一面都能放
// （哪一面放什麼由伺服器分好：牆不列吊頂、天花不列磚牆）。只收固定材料：設計器存的構造當原牆時伺服器的判決認不出是哪一筆
// （Fable 審 #1631 中），03 會寫成「看不出」。
function baseEntries() {
  return libraryEntries("fixed").filter(entry => !isOpening(entry) && (entry.placement?.group === "surface_itself"
    || (entry.placement?.group === "ceiling_build" && !zoneBuiltinIds.has(entry.id))));
}
function choices(walls) {
  return baseEntries().filter(entry => walls.every(wall => usableHere(entry, wall)));
}
// 一面現在的材料是材料庫哪一筆：先找這一面能當初始材質的那幾筆（自己做的固定阻抗也在裡面，老闆 12-04：選了「木地板 貼混凝土」
// 卻寫成「固定阻抗 61,740」），再找其他固定材料；固定阻抗只認這一面選得到的（Fable 審 #1631 低：牆的阻抗剛好等於自己做的
// 地板那一筆，不寫成地板的名字）。
function knownEntry(material, walls, corner = false) {
  // 舊方案已存的斜牆處理材仍要認得名字；新選單只用 choices 的空房面材。
  const entries = corner ? assignableEntries().filter(entry => !isOpening(entry)
    && walls.every(wall => usableHere(entry, wall))) : choices(walls);
  const here = entries.find(item => sameAsEntry(item, material));
  if (here || material.kind === "constant_impedance") return here ?? null;
  return libraryEntries("fixed").find(item => sameAsEntry(item, material)) ?? null;
}
// 實測表空白的虛部補成 0（進物理時本來就這樣補；方案檔不收空白）。
function filled(material) {
  if (material?.kind !== "measured_impedance") return material;
  return {...material, points: material.points.map(point => ({...point, imag_pa_s_m: point.imag_pa_s_m ?? 0}))};
}
function sameAsEntry(entry, material) {
  if (entry.kind === "construction" && entry.backing === "zone_wall") {
    return material?.kind === "mounted_on_wall" && sameMaterial(entry.layers, material.layers);
  }
  const chosen = fixedSurface(entry);
  return sameMaterial(filled(chosen), material) || sameMaterial(chosen, material);
}
// 一面的初始材質（沒圈的地方是什麼）：與伺服器 plan_corners／room_search 共用同一套三層優先序：
// 1) keep_original／search（未單獨取代），2) 一般底材優先 autoN，3) 回退拆層（backing_wall／mounted_on_wall）優先 autoN。
function rawSetting(wall, key) { return zoneDesign?.zones?.[wall]?.[key] ?? null; }
function zoneOpening(wall, zone, setting) {
  if (isOpening(entryAt(wall, zone) ?? {label: ""})) return true;
  const picked = setting?.picked_entry ? libraryEntry(setting.picked_entry) : null;
  return Boolean(picked && isOpening(picked));
}
function isWallBaseZone(wall, zone, setting) {
  if (zoneOpening(wall, zone, setting) || zone.material?.kind === "mounted_on_wall") return false;
  if (setting && (setting.mode === "fixed" || setting.backing_entry || setting.replaced_entry
      || setting.mounted_wall_scattering || setting.kept_wall)) return false;
  const picked = setting?.picked_entry ? libraryEntry(setting.picked_entry) : null;
  return [entryAt(wall, zone), picked].every(entry => !entry || entry.placement?.group === "surface_itself");
}
function fallbackWallBase(wall, zone, setting) {
  let material, scattering;
  if (setting?.backing_entry && setting?.backing_wall) {
    material = setting.backing_wall; scattering = setting.backing_scattering ?? null;
  } else if (zone.material?.kind === "mounted_on_wall") {
    material = zone.material.wall; scattering = setting?.mounted_wall_scattering ?? null;
  } else {
    return null;
  }
  const entry = assignableEntries().find(item => fixedSurface(item) && sameAsEntry(item, material)) ?? null;
  if (entry && (isOpening(entry) || entry.placement?.group !== "surface_itself"
      || (SIDE_WALLS.includes(wall) && !usableHere(entry, wall)))) return null;
  return {material, scattering};
}
function underZone(wall, zone) {
  const setting = zoneSetting(wall, zoneKey(zone));
  const material = setting.backing_entry && setting.backing_wall ? setting.backing_wall : zone.material;
  return material.kind === "mounted_on_wall" ? material.wall : material;
}
function wallBaseInfo(wall) {
  const all = zoneList(wall);
  if (all.length === 1 && all[0].area !== "rectangle") {
    return {material: underZone(wall, all[0]), scattering: null, conflict: false};
  }
  const nonOpenings = all.filter(zone => !zoneOpening(wall, zone, rawSetting(wall, zoneKey(zone))));
  const eligible = nonOpenings.filter(zone => {
    const setting = rawSetting(wall, zoneKey(zone));
    return !(setting?.replaced_entry && !(setting.backing_entry && setting.backing_wall));
  });
  const fillPrefix = cuts()?.cutSpec?.()?.fill_prefix ?? "auto";
  const isFill = (zone) => zone.area === "rectangle" && isFillId(zoneKey(zone), fillPrefix);
  const consistent = (items) => {
    if (!items.length) return null;
    const [first, ...rest] = items;
    const conflict = rest.some(item => !sameMaterial(item.material, first.material)
      || !sameMaterial(item.scattering ?? null, first.scattering ?? null));
    return {material: first.material, scattering: first.scattering ?? null, conflict};
  };
  const tier1 = eligible.flatMap(zone => {
    const setting = rawSetting(wall, zoneKey(zone));
    if (!setting || !["keep_original", "search"].includes(setting.mode) || setting.replaced_entry) return [];
    if (isWallBaseZone(wall, zone, setting)) return [{material: zone.material, scattering: zone.scattering ?? null}];
    const unwrapped = fallbackWallBase(wall, zone, setting);
    return unwrapped ? [unwrapped] : [];
  });
  if (tier1.length) return consistent(tier1);
  const tier2 = eligible.filter(zone => isWallBaseZone(wall, zone, rawSetting(wall, zoneKey(zone))));
  if (tier2.length) {
    const fills = tier2.filter(isFill);
    return consistent((fills.length ? fills : tier2).map(zone => ({material: zone.material, scattering: zone.scattering ?? null})));
  }
  const tier3 = eligible.flatMap(zone => {
    const unwrapped = fallbackWallBase(wall, zone, rawSetting(wall, zoneKey(zone)));
    return unwrapped ? [{zone, ...unwrapped}] : [];
  });
  if (tier3.length) {
    const fills = tier3.filter(item => isFill(item.zone));
    return consistent(fills.length ? fills : tier3);
  }
  const fallback = nonOpenings[0] ?? all[0];
  return fallback ? {material: underZone(wall, fallback), scattering: null, conflict: true} : null;
}
function wallBase(wall) { return wallBaseInfo(wall)?.material ?? null; }
// 一面現在的初始材質：{id, text, title}；材料庫認得的寫它的全名（老闆 12-04：切掉括號的「木地板」看不出是哪一種），
// 認不得的固定阻抗寫數字，其他寫「自訂」。
function materialNow(material, walls, corner = false) {
  const entry = knownEntry(material, walls, corner);
  if (entry) return {id: entry.id, text: entry.label, title: entry.label};
  if (material.kind === "constant_impedance")
    return {id: CONSTANT, text: `固定阻抗 ${shownNumber(material.impedance_pa_s_m)}`, title: "帕·秒／公尺"};
  return {id: null, text: "自訂", title: wallText(material)};
}
function wallNow(wall) {
  const base = wallBase(wall);
  return base ? materialNow(base, [wall]) : {id: null, text: "自訂", title: ""};
}
// 斜牆有沒有被使用者挑過：設計設定有 picked_corners 時以清單為準；舊資料沒這一格時，方案已有該角材料就當挑過。
function cornerPicked(corner) {
  const own = scheme.scene.plan?.corner_materials?.[corner]?.material;
  if (!own) return false;
  const list = zoneDesign?.picked_corners;
  return Array.isArray(list) ? list.includes(corner) : true;
}
// 斜牆的初始材質：挑過就照挑的；沒挑且側牆底材一致就顯示側牆底材並標「同側牆」，衝突時紅字「請選一個」。
function cornerNow(group) {
  // 03 切過的斜牆（#2026 第三棒）：corner_materials 那一格已經拿掉，原牆照那一角自己的分區算（同分區過的直牆）。
  if (cornerZonesOf(group.corner)) {
    const base = wallBase(group.corner);
    return base ? materialNow(base, group.walls, true) : {id: null, text: "自訂", title: ""};
  }
  if (cornerPicked(group.corner)) return materialNow(scheme.scene.plan.corner_materials[group.corner].material, group.walls, true);
  const info = wallBaseInfo(group.walls[0]);
  if (info?.conflict) return {id: null, text: "請選一個", title: "側牆底材互相衝突，請先替這面斜牆選一個材質", needPick: true};
  return {...wallNow(group.walls[0]), note: "同側牆"};
}
function groupNow(group) {
  if (group.corner) return cornerNow(group);
  const each = group.walls.map(wallNow);
  return each.every(item => item.id === each[0].id && item.text === each[0].text) ? each[0] : {id: null, text: "各面不同", title: ""};
}
// 門窗：四面牆上切出來、材料是材料庫的門或窗的那幾區。
const SIDE_WALLS = ["x0", "xL", "y0", "yL"];
// 切框與牆面方向住在 elevation.js（同一把鎖、同一個補滿）；它比這一支晚載，用的時候才拿。
const cuts = () => window.elevationCut, geometry = () => window.elevationGeometry;
function openings() {
  const found = [];
  for (const wall of SIDE_WALLS) {
    for (const zone of scheme.scene.surface_zones_by_wall?.[wall] ?? []) {
      if (zone.area !== "rectangle") continue;
      const entry = entryAt(wall, zone);
      if (entry && isOpening(entry)) found.push({wall, zone, entry});
    }
  }
  return found;
}
// 01 新增門窗能選的那幾筆、每一筆是門還是窗（#1985）：伺服器 /api/input-defaults 的 new_openings（內建與自己做的門窗，
// 設計器存的構造也列；厚窗簾、收起來的不列）。沒拿到（舊伺服器）才退回照材料庫自己認。
const CURTAIN_ID = "curtain_heavy_cotton_draped";
function newOpeningRows() { return Array.isArray(inputDefaults?.new_openings) ? inputDefaults.new_openings : null; }
// 是門還是窗：清單寫的照寫；不在清單裡的照伺服器同一條（名字有門、窗，再看代號）。厚窗簾、看不出來的是 null，不猜。
function openingKind(entry) {
  if (!entry || entry.id === CURTAIN_ID) return null;
  const row = newOpeningRows()?.find(item => item.id === entry.id);
  if (row) return row.kind ?? null;
  if (entry.label.includes("門")) return "door";
  if (entry.label.includes("窗")) return "window";
  return /door/.test(entry.id) ? "door" : /window/.test(entry.id) ? "window" : null;
}
// 一區放的門窗是門還是窗：03 掛了窗簾、貼了板之後材料認不出，照門窗紀錄記的、再來限制判決認到的（zone_openings.js）；都沒有才看那一塊。
function placedOpeningKind(wall, zone, entry) {
  const key = zoneKey(zone);
  return zoneOpeningRecord(wall, key)?.kind ?? zoneOpeningMark(wall, key)?.kind ?? openingKind(entry);
}
const OPENING_WORDS = {door: "門", window: "窗"};
function openingsText() {
  const count = {門: 0, 窗: 0, 門窗: 0};
  for (const {wall, zone, entry} of openings()) count[OPENING_WORDS[placedOpeningKind(wall, zone, entry)] ?? "門窗"] += 1;
  const parts = Object.entries(count).filter(([, n]) => n).map(([word, n]) => `${word} ${n}`);
  return parts.length ? parts.join(" · ") : "沒有";
}
// 門窗的種類：材料庫裡的固定門窗，內建的與自己做的都列（老闆 12-04：自己做的「玻璃窗 10 mm」在這裡選不到，只剩 3 mm 玻璃）。
// 設計器存的構造門窗也列（#2010）：放上去時同一步把選了哪一筆（picked_entry）記進設計設定，伺服器才認得它是門窗，
// 之後再切這面牆不會把它裁成「看不出」（#1631 那一條坑；見 cutOpening、setZoneMaterial）。
// 3 mm 單層玻璃不再給新加的選（老闆 12-04「現在沒有用 3 mm 玻璃了，起碼 8 mm」）；已經放了的那一扇，自己那一格照樣列它。
const RETIRED_OPENINGS = new Set(["glass_single_3mm"]);
function openingChoices(wall, keep = null) {
  const rows = newOpeningRows();
  // 清單是開頁時讀的：之後才在材料庫存的門窗（自己做的、門窗組、整片放得上去）照伺服器同一條規則補在後面。
  const later = rows ? (zoneLibrary || []).filter(entry => !zoneBuiltinIds.has(entry.id) && !rows.some(row => row.id === entry.id)
    && entry.placement?.group === "door_window" && entry.id !== CURTAIN_ID && fixedSurface(entry)) : [];
  const listed = rows ? [...rows.map(row => libraryEntry(row.id)).filter(Boolean), ...later]
    : libraryEntries("fixed").filter(entry => isOpening(entry) && entry.id !== CURTAIN_ID);
  const kept = keep && !listed.some(entry => entry.id === keep) ? [libraryEntry(keep)].filter(Boolean) : [];
  return [...listed, ...kept].filter(entry => (usableHere(entry, wall) || entry.id === keep)
    && (!RETIRED_OPENINGS.has(entry.id) || entry.id === keep));
}
// 放上去的是設計器存的構造：設計設定那一區記著選了哪一筆（同 03 指定材料回的 picked_entry）；別種就不記、舊的拿掉。
function rememberOpeningEntry(wall, key, entry) {
  if (entry?.kind === "construction") setZoneSetting(wall, key, {mode: "fixed", picked_entry: entry.id});
}
// 一區換成那一筆門窗：整份方案照 walls.js 同一條路送。方案在 changeInputScheme 等完自動存檔之後才拿（Astra 審 12-01 第 2 條：
// 先拿的話，算過的房間正自動另存成新名字時，送去換的是舊名字那一份，表單被切回舊名、之後存檔被拒）。
async function setZoneMaterial(wall, id, entry) {
  if (!await idle()) return false;
  if (!await changeInputScheme(async () => {
    const document = wallDocument();
    const zone = document.scene.surface_zones_by_wall[wall]?.find(item => item.id === id);
    if (!zone) throw new Error("這一個門窗已經不在這面牆上了");
    zone.material = structuredClone(filled(fixedSurface(entry)));
    if (entry.scattering) zone.scattering = structuredClone(entry.scattering); else delete zone.scattering;
    return document;
  })) return false;
  // 換掉的那一塊若是 03 選上去的自製門窗，講它的紀錄一起拿掉（Fable 審 M1：同 B04，修前伺服器拿新門窗去比舊那一筆）。
  forgetReplacedEntry(wall, id);
  rememberOpeningEntry(wall, id, entry);  // 換成設計器存的門窗：記著是哪一筆（#1631）
  markStale(); await refreshPlan();
  return true;
}
// 門窗拿掉、搬走後空出來的地方換回的東西：這一面不是門窗的那幾區裡照 wallBase 的挑法（沒有別區才退回整面的初始材質），
// 連同那一區的散射係數。
// 01 認一區放的是材料庫哪一筆：03 選上去的整塊構造（自製門窗）要靠判決（picked_constructions）才認得，切牆之後判決還在路上
// 的那一下照設計設定記的那一筆、材料一樣才算（Fable 審第二批 H1：修前這一下自製窗不算開口，連按兩下搬門就壓到它、把它裁掉）。
function entryAt(wall, zone) {
  const key = zoneKey(zone);
  const found = zoneLibraryMatch(zone.material, wall, key);
  if (found || zoneLimitsFresh()) return found;
  const picked = libraryEntry(zoneSetting(wall, key).picked_entry ?? "");
  const surface = picked ? fixedSurface(picked) : null;
  return surface && (sameMaterial(surface, zone.material) || sameMaterial(filled(surface), zone.material)) ? picked : null;
}
function plainSurface(wall) {
  const zones = zoneList(wall).filter(zone => !isOpening(entryAt(wall, zone) ?? {label: ""}));
  const plain = zones.find(zone => ["keep_original", "search"].includes(zoneSetting(wall, zoneKey(zone)).mode)) ?? zones[0];
  if (!plain) return {material: {kind: "constant_impedance", impedance_pa_s_m: fixedWallDefaults[wall]}};
  const setting = zoneSetting(wall, zoneKey(plain));
  if (setting.backing_entry && setting.backing_wall) return {material: setting.backing_wall};  // 背後換過的區：原牆在設計設定（同 wallBase）
  if (plain.material.kind === "mounted_on_wall") return {material: plain.material.wall};
  return {material: plain.material, scattering: plain.scattering};
}
// 照畫面方向（站在房間裡看那面牆）的離左、離地、寬、高（公尺）。
function openingPlace(wall, zone) {
  const [width, height] = geometry().wallSize(wall);
  const [a0, a1, b0, b1] = geometry().screenBox(geometry().views[wall], width, height, zone);
  return {left: a0, bottom: b0, width: a1 - a0, height: b1 - b0};
}
function placedBox(wall, id, place, keepSize = false) {
  const [width, height] = geometry().wallSize(wall);
  const drawn = cuts().wallBox(geometry().views[wall], width, height, place.left, place.left + place.width, place.bottom, place.bottom + place.height, id);
  // 邊離牆邊或別的框不到最小邊就貼過去（同 03 畫框），挖洞時才不會留一條太窄的縫。
  let box = cuts().snapEdges(drawn, cuts().drawnBoxes(wall).filter(item => item.id !== id), width, height);
  // 整塊搬（牆面圖上拖、方向鍵）不改大小（Astra 審 #1498 第 2 條：寬 0.9 的門搬到離左 0.1，左邊貼到牆邊、寬變 1.0）：
  // 貼過去的那一邊帶著整塊一起挪（兩邊都貼就挪少的那一邊）。
  if (keepSize) box = {...box, ...Object.fromEntries(["u_m", "v_m"].map(axis => {
    const shifts = [0, 1].map(end => box[axis][end] - drawn[axis][end]).filter(shift => Math.abs(shift) > 1e-12);
    const shift = shifts.sort((a, b) => Math.abs(a) - Math.abs(b))[0] ?? 0;
    return [axis, drawn[axis].map(value => value + shift)];
  }))};
  const inside = [place.left, place.bottom, place.width, place.height].every(Number.isFinite)
    && place.left >= 0 && place.bottom >= 0 && place.left + place.width <= width + 1e-9 && place.bottom + place.height <= height + 1e-9;
  if (!inside) return {problem: `要在牆內：這面牆寬 ${shownNumber(width)}、高 ${shownNumber(height)} 公尺`};
  if (cuts().boxTooSmall(box)) return {problem: `寬和高都要至少 ${cuts().cutSpec().min_side_m * 100} 公分`};
  // 壓到同一面另一個門窗就不切（Astra 審 12-01 第 4 條：挖洞會把蓋到的門窗整塊裁掉，原來那一扇就不見了）。
  const hit = openings().find(item => item.wall === wall && item.zone.id !== id && overlaps(box, item.zone));
  if (hit) return {problem: `會壓到${wallNames[wall]}的「${shortName(hit.entry.label)}」：先搬開或刪掉那一個`};
  return {box};
}
function overlaps(a, b) {
  return a.u_m[0] < b.u_m[1] - 1e-9 && a.u_m[1] > b.u_m[0] + 1e-9 && a.v_m[0] < b.v_m[1] - 1e-9 && a.v_m[1] > b.v_m[0] + 1e-9;
}
let openingNote = "";
// 牆面圖（opening_elevation.js）現在看哪一面、選中哪一個門窗（{wall, id}）；右欄只露選中那一個的格子。
// 兩個都記是哪一份方案的（openedId）：換了方案就放掉，不會選到另一份同代號的那一個（Astra 審 #1498 第 8 條）。
let openingWall = null, openingPicked = null;
const frontWall = () => SIDE_WALLS.find(item => wallNames[item] === "前牆") ?? SIDE_WALLS[0];
function forgetOtherScheme() {
  if (openingPicked && openingPicked.owner !== openedId) openingPicked = null;
  if (openingWall && openingWall.owner !== openedId) openingWall = null;
}
const shownWall = () => { forgetOtherScheme(); return SIDE_WALLS.includes(openingWall?.wall) ? openingWall.wall : frontWall(); };
// 換看哪一面：選的那一個不在這一面就放掉（Astra 審 #1498 第 1 條：換了面還留著前牆那一個，按刪掉會刪錯）。
function showWall(wall) {
  openingWall = {wall, owner: openedId};
  if (openingPicked?.wall !== wall) openingPicked = null;
}
function openingSaid(text) {
  openingNote = text;
  const line = byId("initial-openings-note");
  if (line) { line.textContent = text; line.className = text ? "notice" : ""; }
}
// 門窗挖進這面牆已經切好的區：蓋到的區拆成門窗左右上下剩下的幾塊，第一塊留原代號，其他給新代號
// （elevation.js 切牆時新代號照中心沿用原區的材料與做法），門窗本身那一塊放最後。
function carved(wall, opening) {
  const used = new Set([...(scheme.scene.surface_zones_by_wall?.[wall] ?? []).map(zone => zone.id), opening.id]);
  const fresh = () => { let n = 1; while (used.has(`z${n}`)) n += 1; used.add(`z${n}`); return `z${n}`; };
  const [du0, du1] = opening.u_m, [dv0, dv1] = opening.v_m;
  const pieces = [];
  for (const box of cuts().drawnBoxes(wall).filter(item => item.id !== opening.id)) {
    const [u0, u1] = box.u_m, [v0, v1] = box.v_m;
    if (du0 >= u1 || du1 <= u0 || dv0 >= v1 || dv1 <= v0) { pieces.push(box); continue; }
    const [cu0, cu1] = [Math.max(u0, du0), Math.min(u1, du1)];
    [[u0, du0, v0, v1], [du1, u1, v0, v1], [cu0, cu1, v0, dv0], [cu0, cu1, dv1, v1]]
      .filter(([a0, a1, b0, b1]) => a1 - a0 > 1e-9 && b1 - b0 > 1e-9)
      .forEach(([a0, a1, b0, b1], index) => pieces.push({id: index ? fresh() : box.id, u_m: [a0, a1], v_m: [b0, b1]}));
  }
  return [...pieces, opening];
}
// 門窗的加、搬、刪都只切一次牆（Astra 審 12-01 第 1、3、5 條）：切牆的回覆一寫進方案（還在同一段、沒有等待點）就照
// 「每一塊沿用誰」改材料，不再先切再換、或先換再切兩趟送——兩趟之間鎖會放開，人換了房間第二趟就改到別間，失敗還留半成品。
// 伺服器補滿的格子照中心沿用舊區：中心落在舊門窗那一塊（搬走、刪掉）的換回這一面的初始材質，不然多一塊從地到頂的門；
// 新加的那一區換成門窗；其他區照沿用的那一塊放回散射係數（切牆的回覆只帶材料）。
async function cutOpening(wall, boxes, {added, keepFillIds = false} = {}) {
  const before = new Map(zoneList(wall).map(zone => [zoneKey(zone), zone]));
  const doors = new Set(openings().filter(item => item.wall === wall).map(item => item.zone.id));
  // 門窗以外的那幾區（切之前）：材料、散射、做法全都一樣，挪走（刪掉、移開）門窗空出來的那一塊就接著用它們那一份
  // （逐塊審主線第二步「材料庫與設計器」高 1：修前一律換成裸牆，刪掉最後一扇窗時伺服器把整面合回一區、照窗那一塊繼承，
  // 整面貼好的構造與散射全不見）；不一樣才退回裸牆（plainSurface）。
  const designBefore = structuredClone(zoneDesign?.zones?.[wall] ?? {});
  const rest = [...before].filter(([key]) => !doors.has(key));
  const same = rest.length > 0 && rest.every(([key, zone]) => sameMaterial(zone.material, rest[0][1].material)
    && sameMaterial(zone.scattering ?? null, rest[0][1].scattering ?? null) && sameMaterial(designBefore[key] ?? null, designBefore[rest[0][0]] ?? null));
  const freed = same ? {material: rest[0][1].material, scattering: rest[0][1].scattering, design: designBefore[rest[0][0]]} : plainSurface(wall);
  // 那一區的做法（03 交給搜尋、指定材料）跟著材料走：新加的門窗不接牆的做法（同一組高 4：修前切牆照位置把整面的搜尋清單
  // 抄給新門，門成了可換棉的搜尋區），空出來的那一塊接周圍的（裸牆沒有做法）。
  const setDesign = (key, setting) => {
    const zones = zoneDesign?.zones;
    if (!zones) return;
    if (setting) (zones[wall] ??= {})[key] = structuredClone(setting);
    else if (zones[wall]) { delete zones[wall][key]; if (!Object.keys(zones[wall]).length) delete zones[wall]; }
  };
  const settle = (data) => {
    for (const zone of data.zones) {
      const key = zoneKey(zone), source = data.inherited?.[key];
      let surface = {material: zone.material, scattering: before.get(source)?.scattering};
      if (added && key === added.id) {
        surface = {material: filled(fixedSurface(added.entry)), scattering: added.entry.scattering};
        setDesign(key, null);
        rememberOpeningEntry(wall, key, added.entry);  // 設計器存的門窗：同一步記著是哪一筆，不等下一次（#1631）
      } else if (doors.has(source) && source !== key) {
        surface = freed;
        setDesign(key, freed.design);
      }
      zone.material = structuredClone(surface.material);
      if (surface.scattering) zone.scattering = structuredClone(surface.scattering); else delete zone.scattering;
    }
  };
  if (await cuts().cutWall(wall, boxes, settle, undefined, {keepFillIds})) return true;
  // 切不成（例如挖完剩一條太窄）：照 03 寫在立面圖旁邊那一句講。
  window.showSetupTab?.("openings");  // 右欄在別頁時（牆面圖上用方向鍵搬）那一句也要看得到
  openingSaid(byId("elevation-note")?.textContent.replace(/^沒有切：/u, "放不下：") || "放不下");
  return false;
}
async function moveOpening(wall, id, place, keepSize = false) {
  if (!await idle()) return false;
  const {box, problem} = placedBox(wall, id, place, keepSize);
  // 放不下：那一句原地寫、四格當場改回原來的數字，不重畫這一塊。change 在離開格子的途中觸發，這時重畫會把 Tab 要去的那一格
  // 換掉（焦點落空），或把滑鼠正按著的「刪掉」換掉（那一下點擊被吃掉，審 #1496 第二輪第 2 條）。牆面圖上拖過去的那一塊畫回原位。
  if (problem) { window.showSetupTab?.("openings"); openingSaid(problem); putBack(wall, id); window.drawOpeningWall?.(); return; }
  openingSaid("");
  await cutOpening(wall, carved(wall, box), {keepFillIds: keepSize});
  renderInitialMaterials();
  // 切牆鎖頁（main.inert）時瀏覽器會把焦點從鎖住的格子拿掉，鎖期間這一塊又被換新，app.js 的鎖放不回去；切完焦點還在頁面
  // 本身，就放回 Tab 到的那一格。鎖著的期間人點不到別處，所以這時落在頁面本身的焦點一定是被鎖弄掉的。
  if (document.activeElement === document.body) focusKey(lastSizeFocus);
}
function putBack(wall, id) {
  const now = openings().find(item => item.wall === wall && item.zone.id === id);
  if (!now) return;
  const place = openingPlace(wall, now.zone);
  for (const input of document.querySelectorAll("#initial-openings-box input[data-key]")) {
    const [w, z, key] = input.dataset.key.split(":");
    if (w === wall && z === id) input.value = input.dataset.shown = String(Number(place[key].toFixed(3)));
  }
}
async function removeOpening(wall, id) {
  if (!await idle()) return false;
  openingSaid("");
  if (doorSwings[`${wall}:${id}`]) { doorSwings = {...doorSwings}; delete doorSwings[`${wall}:${id}`]; }  // 門刪了，開門方向那筆也拿掉（#1830）
  if (openingPicked?.wall === wall && openingPicked.id === id) openingPicked = null;
  await cutOpening(wall, cuts().drawnBoxes(wall).filter(item => item.id !== id));
  renderInitialMaterials();
  syncDoorSwings(openedId);  // 只寫側檔（#1830）
}
// 加一個：門靠左邊、貼地；窗置中、離地 0.9 公尺。放不下就照牆的大小縮。那裡已經有門窗就往右挪到它右邊 30 公分試，都放不下才講。
async function addOpening(wall, entry) {
  if (!await idle()) return false;
  const [width, height] = geometry().wallSize(wall);
  const door = openingKind(entry) === "door";
  const size = [Math.min(door ? 0.9 : 1.2, width), Math.min(door ? 2.1 : 1.2, height)];
  const place = {left: door ? Math.min(0.3, width - size[0]) : (width - size[0]) / 2, bottom: door ? 0 : Math.min(0.9, height - size[1]),
                 width: size[0], height: size[1]};
  const used = new Set((scheme.scene.surface_zones_by_wall?.[wall] ?? []).map(zone => zone.id));
  let n = 1;
  while (used.has(`z${n}`)) n += 1;
  const id = `z${n}`;
  const lefts = [place.left, ...openings().filter(item => item.wall === wall)
    .map(item => openingPlace(wall, item.zone)).map(spot => spot.left + spot.width + 0.3).sort((a, b) => a - b)];
  const tries = lefts.map(left => placedBox(wall, id, {...place, left}));
  const {box, problem} = tries.find(item => item.box) ?? tries[0];
  if (problem) { openingSaid(problem); return; }
  openingSaid("");
  // 加好就在牆面圖上選中它，接著直接拖。
  if (await cutOpening(wall, carved(wall, box), {added: {id, entry}})) { showWall(wall); openingPicked = {wall, id, owner: openedId}; }
  renderInitialMaterials();
}
// 送出一格時另外三格照方案現在那一份重算，不用畫這一塊那時候的快照：打字中這一塊延後重畫，那段時間門可能在別處被改過
// （立面圖縮放、改房高），用快照會把另外三格的舊數字一起寫回去（審 #1496 第 1 條）。門已經不在了就不送。
function moveSize(wall, id, key, value) {
  const now = openings().find(item => item.wall === wall && item.zone.id === id);
  if (!now) return undefined;
  // 離左、離地是搬：整塊挪、不改大小（同牆面圖上拖）；寬、高才改大小（逐塊審主線第二步「材料庫與設計器」高 5，Astra）。
  return moveOpening(wall, id, {...openingPlace(wall, now.zone), [key]: value}, key === "left" || key === "bottom");
}
function field(text, value, onchange, key) {
  const label = document.createElement("label");
  const input = document.createElement("input");
  input.type = "number"; input.step = "0.05"; input.min = "0"; input.value = String(Number(value.toFixed(3)));
  input.dataset.shown = input.value; input.dataset.key = key;
  // 送出等這一下 Tab 的焦點先落定：change 在離開格子的途中觸發，同一輪就送的話，切牆鎖頁（main.inert）會比焦點先到，
  // Tab 要去的那一格鎖著進不去，焦點掉回頁面本身（審 #1496 第二輪第 1 條）。
  input.onchange = () => { input.dataset.shown = input.value; const value = Number(input.value); setTimeout(() => onchange(value)); };
  label.append(text, input);
  return label;
}
function select(options, chosen, onchange, name, key = name) {
  const pick = document.createElement("select");
  pick.setAttribute("aria-label", name); pick.dataset.key = key;
  for (const [value, text] of options) pick.append(new Option(text, value, false, value === chosen));
  pick.onchange = () => onchange(pick.value);
  return pick;
}
const addChoice = {kind: null};
function openingsEditor() {
  const box = document.createElement("div");
  box.className = "initial-pick initial-openings"; box.setAttribute("role", "group"); box.setAttribute("aria-label", "門窗");
  const all = openings();
  forgetOtherScheme();
  if (openingPicked && !all.some(item => item.wall === openingPicked.wall && item.zone.id === openingPicked.id)) openingPicked = null;
  for (const {wall, zone, entry} of all) {
    if (openingPicked?.wall !== wall || openingPicked.id !== zone.id) continue;
    const line = document.createElement("div");
    line.className = "initial-opening"; line.dataset.wall = wall; line.dataset.zone = zone.id;
    const place = openingPlace(wall, zone);
    const kinds = openingChoices(wall, entry.id);
    const kind = select(kinds.map(item => [item.id, shortName(item.label)]), entry.id,
                        value => action(async () => { await setZoneMaterial(wall, zone.id, libraryEntry(value)); renderInitialMaterials(); }), "種類",
                        `${wall}:${zone.id}:kind`);
    const sizes = document.createElement("div");
    sizes.className = "initial-opening-size";
    for (const [key, text] of [["width", "寬"], ["height", "高"], ["left", "離左"], ["bottom", "離地"]]) {
      sizes.append(field(text, place[key], value => action(() => moveSize(wall, zone.id, key, value)), `${wall}:${zone.id}:${key}`));
    }
    const remove = document.createElement("button");
    remove.type = "button"; remove.textContent = "刪掉";
    remove.onclick = () => { window.noteFormEdit?.(); action(() => removeOpening(wall, zone.id)); };
    const where = document.createElement("span");
    where.textContent = wallNames[wall];
    line.append(where, kind, remove, sizes);
    box.append(line);
  }
  const add = document.createElement("div");
  add.className = "initial-opening-add";
  // 加在哪面牆跟著牆面圖看的那一面（換了這裡，牆面圖也換過去）；種類記在這一塊外面，背景重畫不把它打回第一種。
  const wall = shownWall();
  const kinds = () => openingChoices(wall);
  const kindNow = kinds().some(item => item.id === addChoice.kind) ? addChoice.kind : kinds()[0]?.id;
  const kindPick = select(kinds().map(item => [item.id, shortName(item.label)]), kindNow, value => { addChoice.kind = value; }, "加哪一種");
  const wallPick = select(SIDE_WALLS.map(item => [item, wallNames[item]]), wall, value => { showWall(value); renderInitialMaterials(); }, "加在哪面牆");
  const go = document.createElement("button");
  go.type = "button"; go.textContent = "加一個"; go.id = "initial-opening-add";
  go.onclick = () => { window.noteFormEdit?.(); action(() => addOpening(wall, libraryEntry(kindPick.value))); };
  add.append(wallPick, kindPick, go);
  if (!openingPicked && all.length) {
    const hint = document.createElement("p");
    hint.className = "note"; hint.id = "initial-openings-hint"; hint.textContent = "在牆面圖上點一個門窗就能拖、拉角改大小";
    box.append(hint);
  }
  const note = document.createElement("p");
  note.id = "initial-openings-note"; note.setAttribute("aria-live", "polite");
  note.textContent = openingNote; note.className = openingNote ? "notice" : "";
  box.append(add, note);
  return box;
}

function row(name, now) {
  const button = document.createElement("button");
  button.type = "button"; button.className = "initial-row";
  const left = document.createElement("span"); left.textContent = `${name} ▸`;
  const right = document.createElement("span");
  right.className = now.needPick ? "initial-now initial-need-pick" : "initial-now";
  right.textContent = now.text;
  if (now.title) right.title = now.title;
  if (now.note) {
    const wrap = document.createElement("span"); wrap.className = "initial-right";
    const note = document.createElement("span"); note.className = "initial-same"; note.textContent = now.note;
    wrap.append(right, note);
    button.append(left, wrap);
  } else {
    button.append(left, right);
  }
  return button;
}
function picker(group, now) {
  const list = document.createElement("div");
  list.className = "initial-pick"; list.setAttribute("role", "group"); list.setAttribute("aria-label", `${group.name}換成`);
  const entries = choices(group.walls);
  // 寫全名（老闆 12-04：「木地板」跟「木地板 16 mm＋40 mm 龍骨」看不出差在哪；全名寫了墊木條鋪在混凝土上）。
  const options = [...entries.map(entry => ({id: entry.id, text: entry.label, title: entry.label, entry})),
                   {id: CONSTANT, text: "固定阻抗", title: "帕·秒／公尺", entry: null}];
  for (const option of options) {
    const button = document.createElement("button");
    button.type = "button"; button.textContent = option.text; button.title = option.title;
    button.setAttribute("aria-pressed", String(option.id === now.id));
    button.onclick = () => action(() => change(group, option.entry));
    list.append(button);
  }
  return list;
}
// 換初始材質：那一面原本是初始材質的每一區都換（沒圈的、交給搜尋的、貼上去那幾層背後的牆）；門窗與指定直接取代的區不動。
// 自動存檔那一下拿著鎖：等它放開再做，不默默吞掉這一下（老闆 12-01：換了牆再換天花，天花沒變）。
// 回 false＝等的期間打開了別份方案（開檔才會讓 zoneDesignGeneration 加一，一般編輯與自動另存不會）：這一下是按給上一份的，不套到新的那份
// （Astra 審介面包二第 2 條）。
async function idle() {
  const generation = zoneDesignGeneration;
  while (inputBusy) await new Promise(resolve => setTimeout(resolve, 50));
  return generation === zoneDesignGeneration;
}
async function change(group, entry) {
  if (!await idle()) return false;
  opened = null;
  // 方案在 changeInputScheme 等完自動存檔之後才抄（同門窗那一條；Astra 審 01 只放空間第 3 條：先抄的話，算過的房間正自動另存成
  // 新名字時，送去換的是舊名字那一份，表單被切回舊名、之後存檔被拒）。
  let swapped = [], backed = [], pickedBefore = [];
  if (await changeInputScheme(async () => changed(wallDocument(), group, entry, swapped = [], backed = [], pickedBefore = []))) {
    if (group.corner) {
      const design = designForEdit();
      const base = Array.isArray(design.picked_corners) ? design.picked_corners : pickedBefore;
      design.picked_corners = [...new Set([...base, group.corner])];
    }
    for (const [wall, key, wallNow, scattering] of backed) {
      const setting = {...zoneSetting(wall, key), backing_wall: structuredClone(wallNow)};
      delete setting.replaced_entry;  // 原牆換了：「之前選上去取代牆面的那一筆」講的是舊那一塊（同 forgetReplacedEntry；Fable 審 M1）
      if (scattering) setting.backing_scattering = structuredClone(scattering); else delete setting.backing_scattering;
      setZoneSetting(wall, key, setting);
    }
    for (const [wall, key, under] of swapped) {
      forgetReplacedEntry(wall, key);
      // 貼層背後換成新的那一筆：原牆自己的散射紀錄跟著換成它的（沒帶就不記），拆掉貼層、原牆基準才照新牆（#1109 r2-N2 複審）。
      if (under) setZoneSetting(wall, key, {...zoneSetting(wall, key), mounted_wall_scattering: structuredClone(under)});
    }
    markStale(); await refreshPlan();
  }
  renderInitialMaterials();
  return true;
}
function emptyPlan(fw) {
  return {
    front_wall: fw,
    left: {front_inset_m: 0, back_inset_m: 0},
    right: {front_inset_m: 0, back_inset_m: 0},
    ...Object.fromEntries(Object.keys(CORNERS).map(name => [name, {along_end_m: 0, along_side_m: 0}])),
  };
}
// swapped：換掉了哪幾區那一塊（[面, 區]；貼層背後換掉的多帶新那一筆的散射，沒帶是 null），換成功之後拿掉它們「選上去取代
// 牆面的那一筆」紀錄，貼層背後的散射紀錄換成新那一筆的。
function changed(document, group, entry, swapped = [], backed = [], pickedBefore = []) {
  const replacement = wall => entry ? filled(fixedSurface(entry)) : {kind: "constant_impedance", impedance_pa_s_m: fixedWallDefaults[wall]};
  if (group.corner) {
    pickedBefore.push(...Object.keys(document.scene.plan?.corner_materials ?? {}).filter(key => key in CORNERS));
    const cells = document.scene.plan?.corner_zones?.[group.corner];
    if (cells) {
      // 03 切過的斜牆（#2026 第三棒）：同分區過的直牆，逐區換原牆；不寫 corner_materials（跟分區不並存）。只剩一區的當整面。
      swapBase(group.corner, cells, wallBase(group.corner), replacement(group.walls[0]), entry, () => cells.length === 1, swapped, backed);
      return document;
    }
    if (!document.scene.plan) {
      const fw = (typeof inputPreview !== "undefined" ? inputPreview?.room_facts?.front_wall : null) ?? frontWall();
      document.scene.plan = emptyPlan(fw);
    }
    const own = {material: replacement(group.walls[0])};
    if (entry?.scattering) own.scattering = structuredClone(entry.scattering);
    document.scene.plan.corner_materials = {...(document.scene.plan.corner_materials ?? {}), [group.corner]: own};
    return document;
  }
  for (const wall of group.walls) {
    swapBase(wall, document.scene.surface_zones_by_wall[wall], wallBase(wall), replacement(wall), entry,
      zone => zone.area !== "rectangle" && group.walls.length === 1, swapped, backed);
  }
  return document;
}
// 一面的各區換原牆（六面與 03 切過的斜牆共用）：before 是現在的原牆、after 是換上去的；whole(zone)：這一區算不算整面。
function swapBase(wall, zones, before, after, entry, whole, swapped, backed) {
  for (const zone of zones) {
    // 指定材料的區（門、窗或自己選的那一筆）就算剛好跟初始材質一樣也不動；換掉的區散射照新材料（沒帶就拿掉舊的）。
    // 明寫指定的才算（沒設過的照舊換）。一列只管一面：按下去就是要換那一面，整面一區一定換（老闆 12-01：天花整面寫著指定，換不動）。
    const setting = zoneDesign?.zones?.[wall]?.[zoneKey(zone)];
    const assigned = !whole(zone) && setting?.mode === "fixed";
    if (setting?.backing_entry && setting.backing_wall) {
      // 背後換成材料庫一筆的區：那一筆留著照樣生效，換的是設計設定記的原牆與它的散射（逐塊審主線第二步「材料庫與設計器」
      // 高 2：修前把那一筆當原牆換掉，設計設定還記著舊原牆，03 顯示、實算、放回原牆三份不一樣）。
      if (whole(zone) || sameMaterial(setting.backing_wall, before)) backed.push([wall, zoneKey(zone), after, entry?.scattering ?? null]);
    } else if (!assigned && sameMaterial(zone.material, before)) {
      zone.material = structuredClone(after); swapped.push([wall, zoneKey(zone)]);
      if (entry?.scattering) zone.scattering = structuredClone(entry.scattering); else delete zone.scattering;
    } else if (zone.material.kind === "mounted_on_wall" && sameMaterial(zone.material.wall, before)) {
      zone.material.wall = structuredClone(after); swapped.push([wall, zoneKey(zone), entry?.scattering ?? null]);
    }
  }
}

// 門窗尺寸格打到一半（焦點在格子裡、數字跟畫上去時不同）先不重畫：每次預覽回來、加門窗收尾都會叫這裡，重畫會把打的數字
// 換回舊的，按 Tab 就什麼都沒發生（雲端擠時加完門打的 9 被換回 2.1）。離開這一塊、焦點落定後補畫。
// 還沒打字只是停在格子裡的照樣重畫，畫完焦點放回同一格、整格選起來（不然焦點掉回頁面本身，接著打的字不見）。
let redrawLater = false;
function typingSize(box) {
  const input = document.activeElement;
  return input instanceof HTMLInputElement && box.contains(input) && input.dataset.shown !== undefined && input.value !== input.dataset.shown;
}
// 右欄分頁（setup_tabs.js，老闆 12-05）：「材質」那一頁是六面的初始材質，「門窗」自己一頁、打開就是門窗那一塊（不再是材質清單
// 最後一列點了才往下拉開）。兩塊都在這裡畫：換材質、加門窗都會改到同一份方案。
const boxes = () => [byId("initial-materials"), byId("initial-openings-box")].filter(Boolean);
function renderInitialMaterials() {
  const box = byId("initial-materials");
  if (!box) return;
  const typing = boxes().find(typingSize);
  if (typing) {
    if (!redrawLater) typing.addEventListener("focusout", () => setTimeout(() => { redrawLater = false; renderInitialMaterials(); }), {once: true});
    redrawLater = true;
    return;
  }
  const staying = boxes().some(item => item.contains(document.activeElement)) ? document.activeElement.dataset?.key : undefined;
  for (const item of boxes()) item.replaceChildren();
  if (typeof scheme === "undefined" || !scheme?.scene) return;
  for (const group of groups()) {
    const now = groupNow(group);
    const button = row(group.name, now);
    button.dataset.group = group.key;
    if (picked === group.key) button.dataset.picked = "true";
    button.setAttribute("aria-expanded", String(opened === group.key));
    button.onclick = () => { opened = opened === group.key ? null : group.key; renderInitialMaterials(); };
    box.append(button);
    if (opened === group.key) box.append(picker(group, now));
  }
  const count = document.createElement("p");
  count.id = "initial-openings-count"; count.className = "initial-openings-count";
  const now = openingsText();
  count.textContent = now === "沒有" ? "這間還沒有門窗" : `這間有 ${now}`;
  byId("initial-openings-box")?.append(count, openingsEditor());
  window.drawOpeningWall?.();
  focusKey(staying);
}
function focusKey(key) {
  const again = key && boxes().flatMap(item => [...item.querySelectorAll("[data-key]")]).find(node => node.dataset.key === key);
  if (again) { again.focus({preventScroll: true}); if (again instanceof HTMLInputElement) again.select(); }
}
window.renderInitialMaterials = renderInitialMaterials;
// 這一塊裡最後拿到焦點的那一格（門窗尺寸送出、切完牆後放回焦點用）。
let lastSizeFocus;
document.addEventListener("focusin", event => {
  if (boxes().some(item => item.contains(event.target))) lastSizeFocus = event.target.dataset?.key;
});
// 牆面圖（opening_elevation.js）用的門窗：畫面座標（離左、離地、寬、高，公尺）、選取與搬動都走這裡同一條路。
// 開門方向（#1830）：只給平面圖畫門弧用。存方案旁邊的側檔（/api/schemes/<名字>/view），不進方案本身，
// 所以不算表單改動：不標過期、不另存新方案，也不影響任何計算。沒有存過時照原本畫法：
// 內開、鉸鏈在沿牆座標小的那一頭（鏡像的那面牆在畫面上是右邊）。
const SWING_ORDER = ["in_left", "in_right", "out_right", "out_left"];
let doorSwings = {};        // 這一頁現在這一份的門向（畫面用，鍵是「牆名:分區代號」）
const swingsSynced = new Map();   // 各方案側檔最後同步的那一組門向（JSON 字串）
const swingsSaving = new Map();   // 各方案待寫入的最後一筆（含前面排隊的工作）
let doorSwingsLoadSeq = 0;        // 切換方案時序號遞增，晚回來的舊讀取不再蓋掉畫面
function swingOf(wall, id) {
  return doorSwings[`${wall}:${id}`] ?? (geometry()?.views?.[wall]?.flipU ? "in_right" : "in_left");
}
// 開一份方案時讀它的側檔；讀不到只講一句，不擋開方案。
async function loadDoorSwings(name) {
  const seq = ++doorSwingsLoadSeq;
  doorSwings = {};
  try {
    // 重開同一份時，先讓上一筆寫完，免得讀回舊的門向。
    await swingsSaving.get(name);
    if (seq !== doorSwingsLoadSeq) return;
    const data = await api(`/api/schemes/${encodeURIComponent(name)}/view`);
    if (seq !== doorSwingsLoadSeq) return;
    doorSwings = data.door_swings ?? {};
    swingsSynced.set(name, JSON.stringify(doorSwings));
  } catch (error) {
    if (seq === doorSwingsLoadSeq) {
      swingsSynced.delete(name);
      say(`開門方向讀不到：${errorText(error)}`, "notice");
    }
  }
}
// 把現在的門向寫進這一份的側檔；沒改過、名字沒換就不寫。寫不成只講一句，不擋存方案。
// 連點幾下時一次只送一個：先送的那一筆晚到，會把後來的方向蓋回去（考卷抓過）。
function syncDoorSwings(name) {
  if (!name) return Promise.resolve();
  const pending = swingsSaving.get(name);
  const snapshot = {...doorSwings};
  const json = JSON.stringify(snapshot);
  const run = (pending ?? Promise.resolve()).then(async () => {
    const synced = swingsSynced.get(name);
    if (synced === json || (synced === undefined && json === "{}")) return;
    try {
      await api(`/api/schemes/${encodeURIComponent(name)}/view`, "PUT", {door_swings: snapshot});
      swingsSynced.set(name, json);
    } catch (error) { say(`開門方向沒存成：${errorText(error)}`, "notice"); }
  });
  swingsSaving.set(name, run);
  run.finally(() => { if (swingsSaving.get(name) === run) swingsSaving.delete(name); });
  return run;
}
window.doorSwings = {load: loadDoorSwings, sync: syncDoorSwings, busy: () => swingsSaving.size > 0, of: () => ({...doorSwings})};
window.initialOpenings = {
  wall: shownWall,
  walls: () => [...SIDE_WALLS].sort((a, b) => FACE_ORDER.indexOf(wallNames[a]) - FACE_ORDER.indexOf(wallNames[b])),
  items: (wall) => openings().filter(item => item.wall === wall)
    .map(({zone, entry}) => ({id: zone.id, place: openingPlace(wall, zone), door: placedOpeningKind(wall, zone, entry) === "door", name: shortName(entry.label),
                              u_m: zone.u_m})),  // 沿牆那一軸的方案座標（平面圖畫門窗用，opening_elevation.js）
  picked: () => { forgetOtherScheme(); return openingPicked; },
  kindOf: entry => openingKind(entry),  // 是門還是窗（opening_elevation.js 畫搜出來那一間的門窗用）
  minSide: () => cuts().cutSpec().min_side_m,
  setWall(wall) { showWall(wall); renderInitialMaterials(); },
  // 在牆面圖上點了一個：右欄換到「門窗」那一頁（Astra 審 #1498 第 9 條：從「牆面」直接進來時右欄要跟著到門窗）。
  select(wall, id) {
    showWall(wall); openingPicked = id ? {wall, id, owner: openedId} : null;
    if (id) window.showSetupTab?.("openings");
    renderInitialMaterials();
  },
  move: (wall, id, place, keepSize = false) => action(() => moveOpening(wall, id, place, keepSize)),
  swing: (wall, id) => swingOf(wall, id),
  // 平面圖上點一下門：輪流切換四種開門方向，只寫側檔（不算表單改動、不標過期）。窗不換。
  cycleSwing(wall, id) {
    const item = openings().find(entry => entry.wall === wall && entry.zone.id === id);
    if (!item || placedOpeningKind(wall, item.zone, item.entry) !== "door") return;
    const next = SWING_ORDER[(SWING_ORDER.indexOf(swingOf(wall, id)) + 1) % SWING_ORDER.length];
    doorSwings = {...doorSwings, [`${wall}:${id}`]: next};
    renderInitialMaterials();
    syncDoorSwings(openedId);  // 還沒存成方案（openedId 是 null）就先留著，存好那一次再寫進側檔
  },
};
// 3D 圖上點一面（room3d.js 送來）：右欄換到「材質」那一頁、那一面的那一列框起來；點空白就放掉。
window.addEventListener("room3d-face", (event) => {
  picked = event.detail;
  if (picked) window.showSetupTab?.("materials");
  renderInitialMaterials();
  if (picked) document.querySelector(`#initial-materials .initial-row[data-group="${picked}"]`)?.scrollIntoView({block: "nearest"});
});
})();
