/* 六面分區圖與共用編輯框。選區、材料與範圍先存在草稿；按套用才成批改方案。
   限制判決與材料曲線可能晚到。重畫只讀資料，保留正在輸入的值、捲動位置與選區。 */
(() => {
const SVG_NS = "http://www.w3.org/2000/svg";
const WALL_ORDER = ["front", "back", "left", "right"];
const VPR_WORDS = "鋼板共振吸音";
const SYMMETRY_TITLE = "左右對稱";
let overviewOpen = false;
let only = null;                // 圖例點了哪一類就只看那一類（#2099）：search／fixed／still／opening／unknown，其他區調暗；null＝全部
let faceOpen = null;            // 03「點了一面之後」（設計稿 IA03b）：正在看哪一面的正視圖；null＝3D 或展開圖
let lastFace = null;            // 上次看的是哪一面：按「單面」回到那一面
let returning = null;           // 從最佳化材料頁回來、等著打開的那一面（#2116）：斜牆的面名跟著限制判決才回來，先拿著等
let cutting = null;
let cutGeneration = 0;
let overviewReturnY = 0;        // 打開這一頁之前輸入頁捲到哪裡（回來時捲回去）
let followed = [];              // 由左右對稱代選的區
let selected = [];              // 選了哪幾區（「牆/區代號」，照點的先後）
let draft = null;               // 面板上現在點的：{mode, materialId, ticks, depthText, depthBad}；還沒點是 null（後三格見 untouched）
let previousZone = null;
let listByWall = false;         // 「現在貼的」排法：false 照貼法、true 照牆面
let holding = false;            // 還有沒套用的改動時去點了別區：小框上寫「先按套用或取消」（#2103）
let linked = null;              // 右欄清單正滑過哪幾區（區代號）；圖上這幾區照常、其他變淡
let draftTouched = false;       // 面板上的選項是使用者自己點的（再加選別區時不重算）
let keptRule = null;            // 這次打開方案後定下來的「其他牆面」做法鍵（第一次推出來的，或使用者最後在下拉設的）；換方案才重推
let keptRuleZone = null;        // 剛照規則寫過的一區：下次重畫時規則就是它現在的做法（改規則、改清單之後做法鍵會換）
let seenGeneration = -1;        // 上次畫的時候是第幾份做法（換方案就把選取清掉）
let changing = 0;               // 做法寫完、平面圖檢查還沒回來的改動有幾個（寫在 #zone-page 的 data-changing，考卷等畫面穩用）
let unsaved = false;            // 這一頁改過、還沒存進檔案（自動存檔沒存成時標題列那一句；存好了由 zone_modes.js 叫 window.zonePageSaved 拿掉）
// 每改一下加一（markUnsaved）：自動存檔不鎖頁，存的路上又改了，那一次存好時不能把「還沒存」拿掉（zonePageSaved 比這個號碼）。
let unsavedMark = 0;
function markUnsaved() { unsaved = true; unsavedMark += 1; }
// 門窗那一區的面板（#2010，zone_opening_panel.js）：這一頁的畫面工具與草稿交給它。
const openingPanel = zoneOpeningPanel({
  el: (...args) => el(...args), button: (...args) => button(...args), svg: (...args) => svg(...args), vprWords: text => vprWords(text),
  select: (...args) => select(...args), markDraftEdited: () => markDraftEdited(), draft: () => draft,
  dropDraft: () => { draft = null; draftTouched = false; },
  written: async (text, kind = "ok") => {
    zoneNote(text, kind); markUnsaved();
    changing += 1; showChanging();
    try { await afterZoneChange(); } finally { changing -= 1; showChanging(); }
  },
});
let pageSaid = "";              // 輸入頁訊息列最近一句警示（這一頁開著時照抄一份，見 window.zonePageSay）
let keptSaid = "";              // 「最佳化材料 ›」被還在路上的改動擋下的那一句：留到使用者下一次按東西為止（見 window.zonePageKeep）
let view = null;                // 最近一次算出來的：{roles, room, faces, byId, inferred, list}
let pairing = null;             // 最近一次整理好的左右對稱配對（readPairing）
let symmetryDetail = false;     // 「配對細節」開著（重畫後照樣開著）
const openDetails = new Set();  // 哪幾個摺疊開著（重畫後照樣開著）
const curves = new Map();       // 材料代號 → 吸音曲線的回覆（還在算是 "loading"）
// 材料代號 → 快取裡那一份曲線是照哪一份材料內容算的（curveContent）：同一個代號在材料頁改了構造、背後，重讀材料庫之後
// 內容不同，快取裡那一份就不算數、重算（#1468 分區 P3 #1247-a、#1216-d：修前只認代號，一直畫舊曲線、舊警示）。
const curveVersions = new Map();
// 一筆材料送去畫曲線的那一份內容寫成字串：代號一樣、內容不一樣，字串就不一樣。
function curveContent(entry) { return JSON.stringify(entry.curve_entry ?? entry); }
// 快取裡這一筆的曲線：照現在這一份內容算的才回，沒算過或內容換過回 undefined（呼叫的人當沒算過）。
function cachedCurve(entry) { return curveVersions.get(entry.id) === curveContent(entry) ? curves.get(entry.id) : undefined; }
// 開始算一筆：先記下照哪一份內容算，回覆回來時比（loadCurve），等的時候內容換過、新的一次已經出去的舊回覆不寫進快取。
function startCurve(entry) { curveVersions.set(entry.id, curveContent(entry)); return loadCurve(entry); }

function svg(tag, attributes = {}, text) {
  const element = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, typeof value === "number" ? Number(value.toFixed(1)) : value);
  if (text !== undefined) element.textContent = text;
  return element;
}
function el(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}
function button(className, text, id, onclick) {
  const item = el("button", className, text); item.type = "button"; item.id = id; item.onclick = onclick;
  return item;
}
// 摺疊：開著的記在這個檔裡，重畫後照樣開著。
function fold(id, summary) {
  const details = el("details"); details.id = id; details.open = openDetails.has(id);
  details.append(el("summary", null, summary));
  details.firstElementChild.addEventListener("click", event => {
    if (event.defaultPrevented) return;
    if (details.open) openDetails.delete(id); else openDetails.add(id);
  });
  details.ontoggle = () => { if (!details.isConnected) return; if (details.open) openDetails.add(id); else openDetails.delete(id); };
  return details;
}
function shownMetres(value, digits) { return Number(value.toFixed(digits)); }
// 一句話裡第一次出現 VPR 時後面接中文（「VPR（鋼板共振吸音）」）；那個 VPR 後面本來就接著括號說明就不重複。
function vprWords(text) {
  const at = text.indexOf("VPR");
  if (at < 0 || text[at + 3] === "（") return text;
  return `${text.slice(0, at + 3)}（${VPR_WORDS}）${text.slice(at + 3)}`;
}
window.zoneVprWords = vprWords;

// 哪一面是前、後、左、右牆：照伺服器排的牆名認；定不出來（還是座標名）就照座標順序排，圖上照樣寫座標名。
function overviewRoles() {
  const find = word => zoneFaceKeys().find(wall => zoneFaceNaturalName(wall) === word);
  const named = {front: find("前牆"), back: find("後牆"), left: find("左牆"), right: find("右牆")};
  return Object.values(named).every(Boolean) ? named : {front: "x0", back: "xL", left: "y0", right: "yL"};
}
// 一面的每一區（照號碼排）：做法、材料、號碼與名字、畫面上的框（公尺，a 往右、b 往上）、面積、做法鍵（zone_rules.js）、
// 圖上畫哪一種顏色。mode／allowed／fixed 三格是交給推法用的：沒寫清單的最佳化材料應照這一面濾過的可調材料＋不貼比（5-06 改的契約）；
// 指定材料的是哪一種只看貼上去的（沒貼東西的一律算原牆原樣，跟「不貼」同一個做法）。
// shown：search 最佳化材料、fixed 指定材料（真的有貼東西）、still 初始材質（不貼，或指定材料但其實沒貼；地毯也算）、
// opening 門窗（沒被改成別的做法時畫斜線）、unknown 裸構造與原牆的關係看不出來。
// 一區真的在房間殼上的面積（伺服器照推牆、切角裁過）；判決還沒回來或不是這一份草稿的，回 undefined 照框算（第五步 H3）。
function shellArea(wall, key) {
  const value = zoneLimitsFresh() ? zoneLimits.areas?.[wall]?.[key] : undefined;
  if (value === null) return NaN; // 殼算不出來：保留未知，不能退回框面積。
  return typeof value === "number" ? value : undefined;
}
function faceZones(wall) {
  const {views, wallSize, screenBox} = window.elevationGeometry;
  const size = wallSize(wall), labels = zoneLabels(wall);
  return zoneList(wall).map(zone => {
    const key = zoneKey(zone), setting = zoneSetting(wall, key), label = labels.get(key);
    const entry = zoneLibraryMatch(zone.material, wall, key), special = zoneSpecialName(entry);
    const box = !size ? null : zone.area === "rectangle" ? screenBox(zoneView(wall), size[0], size[1], zone) : [0, size[0], 0, size[1]];
    const pasted = zone.material.kind === "mounted_on_wall";
    // 門窗（#2010）：材料看得出、設計設定有門窗紀錄、或限制判決認到（掛了窗簾、活動板、解鎖後封了窗也還是門窗）。
    const opening = zoneIsOpening(wall, key, entry);
    const construction = constructionAt(wall, key);
    // 材料庫一筆直接取代牆面（固定阻抗、實測表）：設計設定記著選的是哪一筆，就是指定材料，不是初始材質
    // （Astra 補審第十一批 #1109 r2-N4：修前只看材料，整塊阻抗一律推成「保留原牆」）。
    const replaced = !pasted && zone.material.kind !== "assembly" ? setting.replaced_entry ?? null : null;
    // 判決說「換過」、代號留空：取代牆面的那一筆記著代號就用它，不然照材料內容認成指定材料（Astra M4）。
    const picked = construction?.state === "picked";
    const fixedId = picked ? construction.id ?? replaced : pasted ? entry?.id : replaced;
    const item = {construction, id: `${wall}/${key}`, wall, key, zone, setting, label, entry, special, opening, box, pasted,
                  area: shellArea(wall, key) ?? (box ? (box[1] - box[0]) * (box[3] - box[2]) : 0), mode: setting.mode,
                  allowed: setting.allowed ?? serverDefaultAllowed()?.filter(id => fitsHere(id, wall)) ?? null, ranges: setting.mode === "search" ? setting.ranges ?? null : null,
                  fixed: zoneFixedIdentity(zone.material, fixedId, picked)};
    item.effectiveAllowed = (zoneLimitsFresh() && zoneLimits.candidates?.[wall]?.[key]?.allowed) || item.allowed;
    item.method = zoneMethodKey(item);
    const mode = zoneMethodMode(item.method);
    // 指定材料的那一筆本身是門窗組的（例如自編的「新隔音門」）：使用者在這一頁選上去的（設計設定記著選料代號）照實際做法算指定材料，
    // 不算成初始材質的門窗（#1468 分區 P3 #1247-e）；門窗身分（opening：選整面、配對、規則都扣掉它）不變。
    // 直接取代牆面的那一種（內建實心木門）處理器記的是 replaced_entry、不是 picked_entry，一樣是選上去的（Astra M4）。
    const assigned = mode === "fixed" && (!special || (opening && Boolean(setting.picked_entry || setting.replaced_entry)));
    const own = mode === "unknown" || mode === "search" ? mode : assigned ? "fixed" : opening ? "opening" : "still";
    // 每一區算哪一類，跟最佳化材料頁同一份（zone_tally.py，#2088）。判決還在路上或查失敗時，圖照上面這一頁自己的規則先畫著；
    // 那不是答案（原牆要判決才認得出來），報區數與分類的地方另看 tallyMissing。
    const tally = zoneLimitsFresh() ? zoneLimits.zone_tally?.[wall]?.[key]?.kind : null;
    item.shown = !tally ? own : tally === "keep" ? "still" : tally;
    item.locked = opening && zoneOpeningLocked(wall, key);  // 門窗鎖著（#2010）：3D 內框黃線加鎖頭、清單與面板寫「已鎖」
    return item;
  }).sort((left, right) => left.label.number - right.label.number);
}
// 全房幾區、各算哪一類還報不報得出來（#2088 R1）：同一份草稿的判決回來、而且帶著伺服器那一份分類才報得出（回 null）。
// 沒有的時候斜牆可能列不全、裸構造也沒跟原牆比過，不拿手上這幾面的數字當全房的：回還在路上或沒做成的那個詞與原因。
// 改一格之後重問的那一下也一樣（#2088 R2）：手上照這一頁自己的規則重算的那一份，會把看不出原牆的區算成初始材質。
function tallyMissing() {
  if (!zoneLimitsFresh()) return {word: "檢查中", why: ""};
  return zoneLimits.zone_tally ? null : {word: "無法確認", why: zoneLimits.zone_tally_problem ?? zoneLimits.message ?? ""};
}
// 第 2 段右欄唯讀清單（wall_section.js，#1265 單元 3）照同一份分組：沒貼東西的「指定材料」算初始材質、門窗另認。
window.zoneFaceZones = faceZones;
// 第 2 段右欄每一區那一句「跟誰一對」（wall_section.js，#1265 單元 3 審查真錯 5）：用這一頁同一份配對（readPairing，伺服器的 pairs），
// 不另讀幾何鏡像（partners 只配畫的框、不管做法）。回區代號（牆/區）→ {partner: 那一區} 或 {missed: true}；沒算出配對是空的。
window.zonePairMarks = () => {
  const found = readPairing(new Map(overviewFaceKeys().flatMap(face => faceZones(face)).map(item => [item.id, item])));
  return found.state === "paired" ? found.marks : new Map();
};
window.zonePartnerWords = item => partnerWords(item);
// 寫材料名那一格（考卷直接畫一次，確認拿得到名字、不丟錯；#1468 分區線審查 L2 之二）。
window.zoneFixedLabel = (item, x, y, width, height) => fixedLabel(item, x, y, width, height);
// 考卷用：照指定大小與配對記號（"pair" 成對、"missed" 沒配成、null 沒有）畫一區，量字與記號排得開不開（#1338）。不改現在的配對。
window.zoneShapeFor = (item, width, height, mark) => {
  const saved = pairing;
  const partner = {...item, wall: item.wall === "y0" ? "yL" : "y0", id: `mirror/${item.id}`};
  pairing = mark ? {marks: new Map([[item.id, mark === "missed" ? {missed: true} : {partner, shape: "hexagon"}]])} : null;
  try { return zoneShape(item, 0, 0, width, height); } finally { pairing = saved; }
};
// 交給推法的那幾區：四面牆照前、後、左、右，每面照號碼，扣掉門窗。
function ruleZones(faces, roles) { return WALL_ORDER.flatMap(role => faces[roles[role]].filter(item => !item.opening)); }
// 六面全部最佳化材料的區（清單卡管的）：四面牆照前後左右，再來天花、地板。
function searchZones(faces, roles) {
  return [...WALL_ORDER.map(role => roles[role]), "ceiling", "floor", ...Object.keys(faces).filter(isCornerFace)]
    .flatMap(wall => faces[wall]).filter(item => item.mode === "search");
}
// 這一頁畫的每一面：六面加上切出來的斜牆（#2026 第三棒：斜牆分區照六面一樣選、一樣改做法）。
function overviewFaceKeys() { return [...Object.keys(wallNames), ...zoneFaceKeys().filter(zoneCorner)]; }
function numberBadge(label) { return el("span", "zv-num", label.name); }
function zoneWhere(item) {
  const line = el("div", "zv-where-line");
  line.append(numberBadge(item.label));
  return line;
}
function zoneWhereText(item) { return item.label.name; }
// 一串［區名, 說明］照說明合併：同一句的好幾區寫成一行「F-1、B-1：…」，照第一次出現的先後（#2025 第 4 項）。
function mergedZoneLines(pairs) {
  const byText = new Map();
  for (const [where, text] of pairs) byText.set(text, [...(byText.get(text) ?? []), where]);
  return [...byText].map(([text, wheres]) => `${wheres.join("、")}：${text}`);
}
// 好幾區寫成一行，正在改的分塊塗黑。
// marked：正在改的那幾區（區的 id）——它們的號碼圈塗黑，讀的人不必猜是哪一個。
function zonesBrief(items, marked = new Set()) {
  const line = el("span");
  items.forEach((item, index) => {
    if (index) line.append("、");
    const badge = numberBadge(item.label);
    if (marked.has(item.id)) { badge.classList.add("zv-now"); badge.dataset.zone = item.id; }
    line.append(badge);
  });
  return line;
}
// 貼上去的那一種怎麼叫：材料庫認得寫它的名字，認不到寫那幾層。
// 直接取代牆面的那一筆後來在材料庫刪了或改了（#1109 r1-1）：認不到名字，寫那一塊本身（整塊阻抗沒有層）。
function pastedWords(item) {
  const material = item.zone.material;
  return item.construction?.label ?? item.entry?.label ?? (material.layers ? layersText(material) : wallText(material));
}
function methodWords(group) {
  if (group.mode === "unknown") return uncertainWords(group.zones[0].construction);
  return group.mode === "fixed" ? vprWords(`${ZONE_MODE_WORDS.fixed}：${pastedWords(group.zones[0])}`) : ZONE_MODE_WORDS[group.mode];
}
function shownOf(mode) { return {search: "search", fixed: "fixed", keep_original: "still", unknown: "unknown"}[mode]; }
function hoverWords(item) {
  const mode = zoneMethodMode(item.method), unknown = item.shown === "search" ? null : tallyMissing();
  // 這一區的材料是「鋼板直接貼在棉上」的構造（#1208）：滑過去的說明接那一句（圖上寫不下字的區也看得到）。
  // 看不出是哪一筆的區也接（#1247-f：沒動的原牆就是自己那一筆構造，修前這一支先回、那一句漏掉）。
  // 判決還沒回來、沒做成時也接（#2088 R2）：認得出這一種靠材料庫，不靠這一區算哪一類。
  const reference = zoneReferenceOnly(item.zone.material, item.wall, item.key) ? `；${zoneReference.sentence}` : "";
  if (unknown) return `${zoneWhereText(item)}：${unknown.word}${reference}`;
  if (mode === "unknown") return `${zoneWhereText(item)}：${uncertainWords(item.construction)}${reference}`;
  const behind = mode === "search" && mapBacking(item) ? `，${mapBacking(item)}` : "";
  return `${zoneWhereText(item)}：${mode === "fixed" ? `${ZONE_MODE_WORDS.fixed}：${pastedWords(item)}` : ZONE_MODE_WORDS[mode]}${behind}${reference}`;
}
// 最佳化材料而背後換成材料庫一筆的區（#1330）：圖上寫「背後 ○○」（短名，同右欄那一格）；沒換背後回 ""。
// 那一筆從材料庫刪掉了就寫代號，不寫成原牆。
function mapBacking(item) {
  const id = zoneSetting(item.wall, item.key).backing_entry;
  if (!id) return "";
  const entry = libraryEntry(id);
  return `背後 ${entry ? backingName(entry) : id}`;
}

/* ───── 左右對稱：伺服器算好的配對整理成畫面要的樣子（不在這裡算誰跟誰一對） ───── */
const PAIR_SHAPES = ["hexagon", "diamond", "triangle", "square", "pentagon", "octagon"];
function symmetryIsOn() { return zoneDesign?.left_right_symmetry !== "off"; }
// state：off 關著、pending 還在等伺服器、unavailable 算不了、no-axis 定不出對稱軸、none 沒有最佳化材料的區、paired 配對算出來了。
// marks：區的 id → {partner, shape}（成對）或 {missed: true}（沒配成）。回覆只收最新那一次問的（跟現在的切法、做法同一份；
// 還在路上就先寫計算中，不拿上一次的來畫），所以伺服器回的片代號（牆@區）一定對得到現在的區。幾對、幾區各自調都用伺服器回的數。
function readPairing(byId) {
  const on = symmetryIsOn(), found = zoneLimits?.symmetry;
  const base = {on, state: "pending", message: "", marks: new Map(), pairs: [], missed: [], axis: null, alone: 0, searched: 0};
  if (!on) return {...base, state: "off"};
  if (!zoneLimitsFresh()) return base;
  if (!found) return {...base, state: "unavailable", message: `配對沒算成：${zoneLimits.message ?? "限制檢查沒有做成"}`};
  if (!found.available) return {...base, state: "unavailable", message: found.message};
  if (found.reason) return {...base, state: "no-axis", message: found.reason};
  // 判決點名的區一定在現在的切法裡：換區代號的每一條路（切牆、清掉再復原、改房間尺寸、換方案）重畫之前都先標判決在路上
  // （staleZoneLimits），上面 zoneLimitsFresh 就擋掉了。以前這裡另有一道「點名的區找不到就當還在等」（第二趟追加第 1 條），
  // 換方案那一條也標了之後走不到，拿掉（#1265 單元 3 之二收尾）。
  const at = surface => { if (!surface) return null; const [wall, key] = surface.split("@"); return byId.get(`${wall}/${key ?? "whole_wall"}`) ?? null; };
  const pairs = found.pairs.map((pair, index) => ({first: at(pair.first), second: at(pair.second), shape: PAIR_SHAPES[index % PAIR_SHAPES.length]}));
  const missed = found.missed.map(entry => ({...entry, firstItem: at(entry.first), secondItem: at(entry.second), otherItem: at(entry.other)}));
  const marks = new Map();
  for (const pair of pairs) { marks.set(pair.first.id, {partner: pair.second, shape: pair.shape}); marks.set(pair.second.id, {partner: pair.first, shape: pair.shape}); }
  for (const entry of missed) for (const item of [entry.firstItem, entry.secondItem]) if (item) marks.set(item.id, {missed: true});
  return {...base, state: found.searched.length ? "paired" : "none", marks, pairs, missed, axis: found.axis, alone: found.alone, searched: found.searched.length};
}
// 成對的記號：幾種不帶順序的圖形（沒有 1、2 或 A、B），同一對兩區畫同一個。
function pairGlyph(shape, cx, cy, r) {
  const [sides, turn, squeeze] = {hexagon: [6, 0, 1], diamond: [4, 0, 0.78], triangle: [3, 0, 1], square: [4, 45, 1], pentagon: [5, 0, 1], octagon: [8, 22.5, 1]}[shape];
  const points = Array.from({length: sides}, (_, index) => {
    const angle = (turn - 90 + index * 360 / sides) * Math.PI / 180;
    return `${(cx + r * squeeze * Math.cos(angle)).toFixed(1)},${(cy + r * Math.sin(angle)).toFixed(1)}`;
  });
  return svg("polygon", {class: "zv-pair-mark", "data-shape": shape, points: points.join(" ")});
}
function partnerWords(item) { return `和 ${item.label.name} 一對`; }
// 夠大的區：號碼挪到左上角、中間放記號與一句話；小的區只在號碼旁放記號（那一句照樣在，只是不顯示）。
function roomyZone(width, height) { return width >= 76 && height >= 96; }
// 配對記號的中心（drawWall 同面一對拉線用；每次重畫重記）。
const glyphAt = new Map();
// 夠大的最佳化材料區上面幾行字怎麼排：「最佳化材料」平常在中間偏上；區窄（左上角號碼圈會壓到整句）就挪到號碼圈底下；
// 背後換過再多一行。記號與那一句跟著往下挪（shift）；放不下背後那一行就不寫（滑過去的說明照樣有）。
function searchLayout(item, x, y, width, height) {
  const cy = y + height / 2, mark = pairing?.marks.get(item.id);
  const fits = (top, extra) => {
    const shift = top - (cy - 22) + extra, bottom = !mark ? top + extra + 4 : mark.missed ? cy + 26 + shift : cy + 40 + shift;
    return bottom <= y + height - 2 ? {top, shift} : null;
  };
  const wide = measuredWidth(ZONE_MODE_WORDS.search, 13) / 2 <= width / 2 - 30;
  const top = wide ? cy - 22 : Math.max(cy - 22, y + 44);
  const behind = item.shown === "search" ? mapBacking(item) : "";
  if (behind) { const laid = fits(top, 16); if (laid) return {...laid, behind}; }
  // 連「最佳化材料」都排不開：寬的照原位；窄的不寫那一句（底色已經看得出，滑過去的說明照樣有），免得壓到號碼圈。
  return {...(fits(top, 0) ?? {top: wide ? cy - 22 : null, shift: 0}), behind: ""};
}
// 一區的配對記號掛到圖上那一區：成對的掛圖形與「和○牆○一對」，沒配成的掛「沒配成一對」。回這一區有沒有掛。
// shift：夠大的區上面多寫了幾行（見 searchLayout），記號與那一句整組往下挪這麼多。
function pairDecor(item, group, x, y, width, height, shift = 0) {
  const mark = pairing?.marks.get(item.id);
  if (!mark) return false;
  const roomy = roomyZone(width, height), cx = x + width / 2, cy = y + height / 2 + (roomy ? shift : 0);
  if (mark.missed) {
    group.setAttribute("data-missed", "true");
    // 放得下一條字的區（夠大的在中間偏下、窄的在號碼底下）掛整條「沒配成一對」；再小的只掛一個小記號。
    const band = roomy || (width >= 60 && height >= 52), top = roomy ? cy + 4 : cy + 14;
    if (band) group.append(svg("rect", {class: "zv-missed-bg", x: x + 1.5, y: top, width: width - 3, height: 22}));
    group.append(svg("text", {class: `zv-pair-words zv-missed-words${band ? "" : " zv-hide"}`, x: cx, y: top + 16}, "沒配成一對"));
    if (!band) group.append(svg("rect", {class: "zv-missed-dot", x: cx - 5, y: Math.min(cy + 13, y + height - 9), width: 10, height: 5}));
    return true;
  }
  group.setAttribute("data-pair", mark.partner.id);
  group.setAttribute("data-shape", mark.shape);
  glyphAt.set(item.id, cy + 6);
  if (roomy) group.append(pairGlyph(mark.shape, cx, cy + 6, 11), svg("text", {class: "zv-pair-words", x: cx, y: cy + 36}, partnerWords(mark.partner)));
  else group.append(pairGlyph(mark.shape, cx, Math.min(cy + 19, y + height - 7), 6), svg("text", {class: "zv-pair-words zv-hide", x: cx, y: cy}, partnerWords(mark.partner)));
  return true;
}

/* ───── 左邊：圖 ───── */
// 字大約多寬（px）：全形一個字高、半形半個多一點；只拿來決定圖上的字放不放得下。
function textWidth(text, size) { return [...text].reduce((sum, char) => sum + (char.charCodeAt(0) > 0x2e7f ? 1 : 0.58), 0) * size; }
// 放不下就從尾巴砍、補「…」（滑過去的說明照樣有整句）。
// 量字用頁面實際的字型（畫布 measureText）；量不到才用 textWidth 估。
let wordRuler = null;
function measuredWidth(text, size) {
  try {
    wordRuler ??= document.createElement("canvas").getContext("2d");
    wordRuler.font = `${size}px ${getComputedStyle(document.getElementById("zone-page") ?? document.body).fontFamily}`;
    return wordRuler.measureText(text).width;
  } catch { return textWidth(text, size); }
}
function fitWords(text, room, size) {
  if (measuredWidth(text, size) <= room) return text;
  const chars = [...text];
  while (chars.length > 1 && measuredWidth(chars.join("") + "…", size) > room) chars.pop();
  return chars.join("") + "…";
}
// 指定材料的那一塊上面寫材料名：照括號與「＋」斷成幾行，第一行大字（放不下就小一號），後面幾行從頭照順序放到放不下為止；
// 第一行都放不下就不寫（滑過去的說明照樣有整個名字）。只寫在另外指定的區上：跟著規則的那一大片不重複寫同一個名字。
function fixedLabel(item, x, y, width, height) {
  const entry = item.construction ?? item.entry;
  const group = svg("g", {class: "zv-fixed-words"});
  if (!entry || !item.named) return group;
  const named = entry.label.split(/[（）]|(?=＋)/).map(part => part.trim()).filter(Boolean);
  // 名字只有括號（例如「（）」，材料庫收這種名字）：斷完一行都不剩，照整個名字寫；整個名字也是空白就不寫（#1468 分區 P3 #1247-d：
  // 修前拿空的第一行量字，整張圖畫不出來）。
  if (!named.length) { if (!entry.label.trim()) return group; named.push(entry.label.trim()); }
  // 第一行就是「VPR」而名字自己沒接著說明：底下加一行小字說它是什麼（同右欄的「VPR（鋼板共振吸音）」）。
  if (named[0] === "VPR" && vprWords(entry.label) !== entry.label) named.splice(1, 0, VPR_WORDS);
  const room = Math.max(0, Math.floor((height - 28) / 16));
  // 名字最多用 nameRoom 行：第一行大字（放不下就小一號、再不行照空白折），後面幾行從頭照順序放到放不下為止。
  const laid = nameRoom => {
    const lines = [...named];
    let big = [20, 15, 13].find(size => textWidth(lines[0], size) <= width - 4);
    if (!big) {
      // 第一行整句放不下：照空白折成幾行。
      const wrapped = [];
      for (const word of lines[0].split(" ")) {
        const joined = wrapped.length ? `${wrapped.at(-1)} ${word}` : word;
        if (wrapped.length && textWidth(joined, 15) <= width - 10) wrapped[wrapped.length - 1] = joined; else wrapped.push(word);
      }
      // 折完要整句都寫得下（每一行夠寬、行數夠高）才寫：寫一半的名字比不寫更容易看錯。
      if (wrapped.length > 1 && wrapped.length <= nameRoom && wrapped.every((line, index) => textWidth(line, index ? 13 : 15) <= width - 10)) { lines.splice(0, 1, ...wrapped); big = 15; }
    }
    if (!big || nameRoom < 1) return null;
    const fits = [lines[0]];
    for (const line of lines.slice(1)) { if (fits.length >= nameRoom || textWidth(line, 13) > width - 10) break; fits.push(line); }
    return {big, fits};
  };
  // 這一區貼的是「鋼板直接貼在棉上」的構造（#1208）：材料字下面多兩行（伺服器給的字），面板關著也看得到。
  // 這兩行用 12 px（這一頁最小的字級；1.1 公尺寬的一塊板寫得下）。行數不夠時這兩行先留、名字後面的幾行讓出來；連名字第一行都擠不下就不留這兩行（滑過去的說明照樣有那一句）。
  const marks = zoneReferenceOnly(item.zone.material, item.wall, item.key) ? zoneReference.map_words : [];
  const marked = marks.length && marks.every(line => textWidth(line, 12) <= width - 4) ? laid(room - marks.length) : null;
  const found = marked ?? laid(room);
  if (!found) return group;
  const {big, fits} = found, noted = marked ? marks : [];
  const top = y + height / 2 - (fits.length + noted.length - 1) * 9;
  fits.forEach((line, index) => group.append(svg("text", {class: index ? "zv-fixed-sub" : "zv-fixed-label", "font-size": index ? 13 : big,
    x: x + width / 2, y: top + (index ? 2 + index * 19 : 0)}, line)));
  noted.forEach((line, index) => group.append(svg("text", {class: "zv-fixed-sub zv-ref-map", "font-size": 12,
    x: x + width / 2, y: top + 6 + (fits.length + index) * 19 - (index ? 2 : 0)}, line)));
  return group;
}
function badge(cx, cy, label, small) {
  const group = svg("g", {class: `zv-badge${small ? " small" : ""}`});
  const height = small ? 15 : 20, width = Math.max(height, label.length * (small ? 6 : 7) + 6);
  group.append(svg("ellipse", {cx, cy, rx: width / 2, ry: height / 2}), svg("text", {x: cx, y: cy + 4}, label));
  return group;
}
// 區名寫在區的正中間；窄長的一條寫不下就轉直，正好被喇叭箱子蓋到就往上（上面不夠就往下）讓開。
let speakerBoxes = [];
function middleBadge(cx, cy, label, small, {y, width, height}) {
  const wide = label.length * (small ? 6 : 7) + 4;
  const hit = speakerBoxes.find(box => box.left < cx + wide / 2 + 2 && box.right > cx - wide / 2 - 2 && box.top < cy + 10 && box.bottom > cy - 10);
  if (hit) cy = hit.top - 12 > y + 10 ? hit.top - 12 : Math.min(hit.bottom + 12, y + height - 10);
  const group = badge(cx, cy, label, small);
  if (wide > width && height > wide + 6) group.setAttribute("transform", `rotate(-90 ${cx.toFixed(1)} ${cy.toFixed(1)})`);
  return group;
}
// 圖上一區的外殼：點一下選、再點一下取消；選到的加一圈白框。
function zoneGroup(item, extra, rect) {
  const chosen = selected.includes(item.id);
  const look = item.shown === "still" && tallyMissing() ? "unknown" : item.shown;  // 原牆還沒判過，不畫成初始材質（#2088 R1）
  const group = svg("g", {class: `zv-zone ${extra}${look}${chosen ? " selected" : ""}${filteredOut(item) ? " zv-dim-out" : ""}`, "data-wall": item.wall, "data-zone": item.key,
                          "data-shown": look, "data-selected": String(chosen)});
  group.setAttribute("data-apart", String(!!item.apart));
  group.append(svg("rect", {class: "zv-fill", ...rect}), svg("title", {}, hoverWords(item)));
  group.addEventListener("click", () => toggleSelected(item.id));
  for (const [type, on] of [["pointerenter", true], ["pointerleave", false], ["focus", true], ["blur", false]]) group.addEventListener(type, () => lightRow(item.id, on));
  // 鍵盤也能一區一區點選（Tab 走到那一區，Enter 或空白鍵＝點一下）。
  Object.entries({tabindex: "0", role: "button", "aria-pressed": String(chosen), "aria-label": hoverWords(item)})
    .forEach(([key, value]) => group.setAttribute(key, value));
  group.addEventListener("keydown", event => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    toggleSelected(item.id);
  });
  return group;
}
// 另外指定的區（做法跟「其他牆面」不同）：一圈虛線內框。顏色一樣、名字寫不下的也看得出來；圖例有講。
function apartFrame(rect) {
  const inset = Math.min(4, rect.width / 4, rect.height / 4);
  return svg("rect", {class: "zv-apart", x: rect.x + inset, y: rect.y + inset, width: rect.width - 2 * inset, height: rect.height - 2 * inset});
}
// 選到的那一區：白粗框、深色內緣、左上角一個缺角（#2099；三種看法同一個樣子）。
function selectedRing(rect) {
  const {x, y, width, height} = rect, inset = Math.min(2, width / 4, height / 4), inner = Math.min(4.7, width / 4, height / 4);
  const ring = svg("g", {class: "zv-ring-box"});
  ring.append(svg("rect", {class: "zv-ring", x: x + inset, y: y + inset, width: width - 2 * inset, height: height - 2 * inset}),
    svg("rect", {class: "zv-ring-in", x: x + inner, y: y + inner, width: width - 2 * inner, height: height - 2 * inner}));
  if (width > 24 && height > 24) ring.append(svg("path", {class: "zv-notch", d: `M${(x + 3).toFixed(1)} ${(y + 3).toFixed(1)}h11l-11 11Z`}));
  return ring;
}
// 一區：底色照狀態；門窗加斜線與名字；指定材料的寫材料名、號碼放左上角；其餘號碼放正中間。
function zoneShape(item, x, y, width, height) {
  const group = zoneGroup(item, "", {x, y, width, height});
  const cx = x + width / 2, cy = y + height / 2, small = Math.min(width, height) < 22;
  // 選到的那一圈白框先畫、號碼與字後畫（#1199）：窄條區的號碼圈比區還寬，白框後畫會把號碼蓋掉。
  const ring = selected.includes(item.id) ? [selectedRing({x, y, width, height})] : [];
  let shift = 0;
  if (item.shown === "opening") {
    // 雙框：裡面再縮一圈。區名在上、門或窗在下；太矮就只寫區名（滑過去的說明有整句）。
    const inset = Math.min(4, width / 4, height / 4), two = height > 36;
    group.append(svg("rect", {class: "zv-open-in", x: x + inset, y: y + inset, width: width - 2 * inset, height: height - 2 * inset}), ...ring,
      badge(cx, two ? cy - 7 : cy, item.label.numberText, small), ...(two ? [svg("text", {class: "zv-open-label", x: cx, y: cy + 14}, item.special)] : []));
  } else if (item.shown === "fixed" && width >= 44 && height >= 44) {
    group.append(...ring, badge(x + 21, y + 16, item.label.numberText, false), fixedLabel(item, x, y, width, height));
  } else if (roomyZone(width, height) && (pairing?.marks.has(item.id) || (item.shown === "search" && mapBacking(item)))) {
    // 夠大的最佳化材料區有配對記號或換過背後：號碼挪左上角、中間寫「最佳化材料」，背後換過的底下再寫「背後 ○○」。
    const lay = searchLayout(item, x, y, width, height);
    group.append(...ring, badge(x + 21, y + 16, item.label.numberText, false));
    if (lay.top !== null) group.append(svg("text", {class: "zv-search-label", x: cx, y: lay.top}, ZONE_MODE_WORDS.search));
    if (lay.behind) group.append(svg("text", {class: "zv-backing-label", x: cx, y: lay.top + 16}, fitWords(lay.behind, width - 8, 12)));
    shift = lay.shift;
  } else group.append(...ring, middleBadge(cx, cy, item.label.numberText, small, {y, width, height}));
  pairDecor(item, group, x, y, width, height, shift);
  if (item.apart) group.append(apartFrame({x, y, width, height}));
  return group;
}
// 地板線下面的小記號：喇叭、主位落在這面牆的哪裡（前牆寫哪一支喇叭；兩側牆寫喇叭與主位；後牆不寫）。
function wallMarks(role, wall, ox, floorY, scale) {
  const {views, wallSize, flip, project, markerItems} = window.elevationGeometry;
  if (role === "back") return [];
  const [width, height] = wallSize(wall);
  const placed = [];
  for (const item of markerItems()) {
    if (role === "front") continue;
    const [a] = flip(views[wall], width, height, ...project(wall, item.point));
    const x = ox + a * scale;
    const words = item.kind === "seat" ? "主位" : role === "front" ? item.name.replace("聲道", "") : "喇叭";
    if (placed.some(other => other.words === words && Math.abs(other.x - x) < 2)) continue;
    placed.push({x, words, kind: item.kind});
  }
  // 字平常寫在記號右邊；太靠右緣會壓到那一頭的「地板」兩個字，就改寫在左邊。
  // 每個記號寫它自己的字（Astra L3：修前照座標回找第一筆，喇叭與主位投影在同一個橫座標時兩個都寫「喇叭」）。
  // 兩個記號投影到同一個位置（或靠太近）時兩個字不准疊在一起（審查 L3 補：修前兩個字印在同一個位置，字對了卻看不出哪個是哪個）：
  // 先試記號右邊、左邊，被別的字擋住就接在那一個字的後面／前面，全部都寫在同一行（不放第二行，放大那張正視圖地板線下面就是尺寸線）。
  const rightEdge = ox + width * scale - 34;  // 那一頭的「地板」兩個字
  const taken = [];
  const spot = (x, words) => {
    const wide = measuredWidth(words, 11.5), gap = 4;
    const clear = left => left >= ox && left + wide <= rightEdge && !taken.some(box => left < box.edge + gap && box.left < left + wide + gap);
    const right = [x + 11, ...taken.filter(box => box.left > x).map(box => box.edge + gap).sort((a, b) => a - b)].map(left => ({x: left, left, anchor: "start"}));
    const left = [x - 11, ...taken.filter(box => box.edge < x).map(box => box.left - gap).sort((a, b) => b - a)].map(edge => ({x: edge, left: edge - wide, anchor: "end"}));
    const found = [...right, ...left].find(place => clear(place.left)) ?? {x: x + 11, left: x + 11, anchor: "start"};  // 放不下（這面牆太窄）：照舊寫右邊
    taken.push({left: found.left, edge: found.left + wide});
    return found;
  };
  return placed.flatMap(({x, words, kind}) => {
    const at = spot(x, words);
    return [
      ...(kind === "speaker" ? [svg("rect", {class: "zv-spk", x: x - 6, y: floorY + 6, width: 12, height: 9, rx: 1.5})]
        : [svg("circle", {class: "zv-seat", cx: x, cy: floorY + 10.5, r: 5}), svg("circle", {class: "zv-seat-dot", cx: x, cy: floorY + 10.5, r: 1.6})]),
      svg("text", {class: "zv-mark-label", x: at.x, y: floorY + 15, "text-anchor": at.anchor}, words)];
  });
}
// 前牆立面上的喇叭畫多大（#2025 第 1 項）：方案設了喇叭就照它的箱體與擺法；沒設照代表書架（/api/input-defaults，
// 同 01 的 3D 與搜尋開跑用的那一筆）放腳架，畫成虛線（sketch）表示只是示意。代表值還沒讀到就只點聲學中心。
function speakerCabinet() {
  const setup = scheme.speaker_setup;
  if (setup?.cabinet) return {cabinet: setup.cabinet, mount: setup.mount, sketch: false};
  const cabinet = inputDefaults?.representative_speakers?.bookshelf?.cabinet;
  return cabinet ? {cabinet, mount: "stand", sketch: true} : null;
}
// 箱子照真實比例（箱寬、箱高同這一面的比例尺），左右以聲學中心為中；箱底落地喇叭貼地、其他從聲學中心往下量
// （同 room3d.js 的 cabinetBottom），放腳架的畫一條腳架到地板；聲學中心一個小實心點。名字寫在地板線下面、對著喇叭
// （同其他牆面的喇叭記號，wallMarks），不壓在牆上的區名上。
function frontSpeakers(wall, ox, oy, width, height, scale) {
  const {views, flip, project, markerItems} = window.elevationGeometry;
  const kit = speakerCabinet();
  const floor = oy + height * scale;
  const drawn = markerItems().filter(item => item.kind === "speaker").map(item => {
    const [a, b] = flip(views[wall], width, height, ...project(wall, item.point));
    const x = ox + a * scale, centre = floor - b * scale;
    const name = item.name.replace(/聲道|喇叭/g, "").trim();
    const group = svg("g", {class: `mp-speaker${kit?.sketch ? " sketch" : ""}`, "data-speaker": item.key, "pointer-events": "none", "aria-hidden": "true"});
    if (kit) {
      const {cabinet, mount} = kit;
      const bottom = mount === "floor" ? 0 : b - (cabinet.acoustic_center_above_bottom_m ?? cabinet.height_m / 2);
      const boxWidth = cabinet.width_m * scale, boxHeight = cabinet.height_m * scale, top = floor - (bottom + cabinet.height_m) * scale;
      group.append(svg("rect", {class: "zv-spk-box", x: (x - boxWidth / 2).toFixed(2), y: top, width: boxWidth.toFixed(2), height: boxHeight}));
      if (mount === "stand" && bottom > 0) group.append(svg("line", {class: "zv-spk-stand", x1: x, x2: x, y1: top + boxHeight, y2: floor}));
    }
    group.append(svg("circle", {class: "zv-spk-centre", cx: x.toFixed(2), cy: centre, r: 2.2}));
    return {group, x, name};
  });
  // 名字寫在地板線下面、平常對著喇叭置中；只挪字（箱子與聲學中心照真實位置）：右端那一頭寫著「地板」兩個字（drawWall），
  // 名字不准壓到它，兩支喇叭的名字也不准互壓；靠左也不出牆框左緣（PR #2029 第一輪審查擋項 2：修前固定置中，
  // 4 m 前牆喇叭擺在 3.65 m 時「右」壓到「地板」）。字寬照實量（名字 13、地板 12.5，同 CSS），描邊每邊多 1.5。
  const gap = 4, halo = 1.5;
  const stop = ox + width * scale - measuredWidth(zoneFaceNaturalName(views[wall].bottom), 12.5) - gap;
  const labels = drawn.map(item => ({...item, wide: measuredWidth(item.name, 13) + 2 * halo})).sort((first, second) => first.x - second.x);
  let edge = -Infinity;
  for (const label of labels) {  // 由左往右：置中，不出左緣、不壓前一個名字
    label.left = Math.max(label.x - label.wide / 2, ox, edge + gap);
    edge = label.left + label.wide;
  }
  let limit = stop;
  for (const label of [...labels].reverse()) {  // 由右往左：不壓「地板」、不壓後一個名字（牆太窄放不下時照這一輪的位置）
    label.left = Math.min(label.left, limit - label.wide);
    limit = label.left - gap;
  }
  for (const label of labels) label.group.append(svg("text", {x: label.left + label.wide / 2, y: floor + 15, "text-anchor": "middle"}, label.name));
  return drawn.map(item => item.group);
}
function drawWall(map, role, wall, items, ox, oy, scale) {
  const {views, wallSize} = window.elevationGeometry;
  const [width, height] = wallSize(wall);
  const face = svg("g", {class: "zv-face", "data-face": wall});
  const speakers = role === "front" ? frontSpeakers(wall, ox, oy, width, height, scale) : [];
  speakerBoxes = speakers.flatMap(group => [...group.querySelectorAll(".zv-spk-box")]).map(box => { const [left, top, wide, high] = ["x", "y", "width", "height"].map(name => Number(box.getAttribute(name)));
    return {left, top, right: left + wide, bottom: top + high}; });
  for (const item of items) {
    const [a0, a1, b0, b1] = item.box;
    face.append(zoneShape(item, ox + a0 * scale, oy + (height - b1) * scale, (a1 - a0) * scale, (b1 - b0) * scale));
  }
  speakerBoxes = [];
  const floorY = oy + height * scale;
  // 同一面裡成對的兩區（夠大、有地方放記號的）中間拉一條線。
  for (const pair of pairing?.pairs ?? []) {
    if (pair.first.wall !== wall || pair.second.wall !== wall) continue;
    const spots = [pair.first, pair.second].map(item => { const [a0, a1, b0, b1] = item.box;
      return {x: ox + (a0 + a1) / 2 * scale, y: glyphAt.get(item.id) ?? oy + (height - (b0 + b1) / 2) * scale + 6, roomy: roomyZone((a1 - a0) * scale, (b1 - b0) * scale)}; })
      .sort((left, right) => left.x - right.x);
    if (spots.every(spot => spot.roomy)) face.append(svg("line", {class: "zv-pair-link", x1: spots[0].x + 14, y1: spots[0].y, x2: spots[1].x - 14, y2: spots[1].y}));
  }
  // 對稱軸在前後牆上是一條直線（伺服器給橫向落在幾公尺）。
  if (pairing?.axis?.end_walls.includes(wall)) {
    const [a] = window.elevationGeometry.flip(views[wall], width, height, pairing.axis.across_m, 0);
    const axis = svg("g", {class: "zv-sym-axis"});  // 線與字包成一組（一條直線自己沒有寬度）
    axis.append(svg("line", {x1: ox + a * scale, x2: ox + a * scale, y1: oy - 5, y2: floorY + 8}),
      svg("text", {class: "zv-sym-axis-label", x: ox + a * scale + 6, y: oy + 15}, "對稱軸"));  // 字放牆內上緣（下緣外是喇叭、主位的字）
    face.append(axis);
  }
  face.append(svg("rect", {class: "zv-outline", x: ox, y: oy, width: width * scale, height: height * scale}),
    svg("line", {class: "zv-floorline", x1: ox - 1, x2: ox + width * scale + 1, y1: floorY + 1.5, y2: floorY + 1.5}),
    svg("text", {class: "zv-quiet", x: ox + width * scale, y: floorY + 18, "text-anchor": "end"}, zoneFaceNaturalName(views[wall].bottom)),
    ...(role === "front" ? speakers : wallMarks(role, wall, ox, floorY, scale)));
  face.append(faceTitle(wall, ox, oy - 8));
  map.append(face);
}
// 一面的名字：字母大一點、後面接牆名（三張圖同一種寫法）。
function faceTitle(wall, x, y, heading = "") {
  const title = svg("text", {class: "zv-face-name", id: `zone-face-title-${wall}`, x, y}, zoneFaceLetter(wall));
  title.append(svg("tspan", {dx: 5, "font-size": 12.5}, zoneFaceNaturalName(wall)));
  if (heading) title.append(svg("tspan", {class: "zv-quiet", dx: 10}, heading));
  return title;
}
// 斜牆（#2026 第三棒）：同一套畫區（zoneShape：做法上色、號碼、選取框、配對記號），左右照站在房間裡面向這一面看（zoneView）；
// 斜牆上沒有喇叭記號、對稱軸。
function drawCorner(map, wall, items, ox, oy, scale) {
  const [width, height] = window.elevationGeometry.wallSize(wall);
  const face = svg("g", {class: "zv-face", "data-face": wall});
  for (const item of items) {
    const [a0, a1, b0, b1] = item.box;
    face.append(zoneShape(item, ox + a0 * scale, oy + (height - b1) * scale, (a1 - a0) * scale, (b1 - b0) * scale));
  }
  const floorY = oy + height * scale;
  face.append(svg("rect", {class: "zv-outline", x: ox, y: oy, width: width * scale, height: height * scale}),
    svg("line", {class: "zv-floorline", x1: ox - 1, x2: ox + width * scale + 1, y1: floorY + 1.5, y2: floorY + 1.5}));
  face.append(faceTitle(wall, ox, oy - 8));
  map.append(face);
}
// 地板圖與天花圖（同一個方向：上邊前牆、左邊左牆，從上往下看）。point(x, y)：房間座標 → 小圖上的 px。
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
function tileRect(plan, zone, room) {
  const [u0, u1] = zone.area === "rectangle" ? zone.u_m : [0, room.Lx], [v0, v1] = zone.area === "rectangle" ? zone.v_m : [0, room.Ly];
  const [xa, ya] = plan.point(u0, v0), [xb, yb] = plan.point(u1, v1);
  return {x: Math.min(xa, xb), y: Math.min(ya, yb), width: Math.abs(xb - xa), height: Math.abs(yb - ya)};
}
function drawTile(map, wall, items, plan, roles, room, faces, heading, note) {
  const {markerItems} = window.elevationGeometry;
  const face = svg("g", {class: "zv-face", "data-face": wall});
  const px = plan.x, py = plan.y;
  // 切了角的房間照真的輪廓裁、照輪廓描邊；四四方方的照長方形。
  const ring = Object.values(zoneFaces()).flatMap(({edge}) => edge ? [edge[1]] : []);
  const outline = zoneFaceKeys().some(zoneCorner) && ring.length > 4 ? ring.map(([x, y]) => plan.point(x, y).map(value => value.toFixed(1)).join(",")).join(" ") : null;
  const shapes = svg("g");
  if (outline) {
    const clip = svg("clipPath", {id: `zv-clip-${wall}`}); clip.append(svg("polygon", {points: outline}));
    face.append(clip); shapes.setAttribute("clip-path", `url(#zv-clip-${wall})`);
  }
  face.append(shapes);
  for (const item of items) {
    const rect = tileRect(plan, item.zone, room);
    const group = zoneGroup(item, "tile ", rect);
    if (item.special === "地毯") {
      group.append(svg("rect", {class: "zv-rug", ...rect}),
        svg("text", {class: "zv-tiny", x: rect.x + rect.width / 2, y: rect.y + rect.height - 6, "text-anchor": "middle"}, "地毯"));
    }
    if (selected.includes(item.id)) group.append(selectedRing(rect));
    group.append(badge(rect.x + rect.width / 2, rect.y + rect.height / 2, item.label.numberText, true));
    // 背後換過的在上緣寫「背後 ○○」（放得下才寫）。
    const behind = item.shown === "search" ? mapBacking(item) : "";
    if (behind && rect.width >= 60 && rect.height >= 40) {
      group.append(svg("text", {class: "zv-backing-label", x: rect.x + rect.width / 2, y: rect.y + 18}, fitWords(behind, rect.width - 8, 12)));
    }
    pairDecor(item, group, rect.x, rect.y, rect.width, rect.height);
    shapes.append(group);
  }
  if (pairing?.axis) {
    const [[x1, y1], [x2, y2]] = pairing.axis.line_m.map(([x, y]) => plan.point(x, y));
    face.append(svg("line", {class: "zv-sym-axis", x1, y1, x2, y2}));
  }
  if (wall === "floor") {
    for (const item of markerItems()) {
      const [x, y] = plan.point(item.point[0], item.point[1]);
      if (item.kind === "speaker") face.append(svg("rect", {class: "zv-spk", x: x - 6, y: y - 4.5, width: 12, height: 9, rx: 1.5}));
      else face.append(svg("circle", {class: "zv-seat", cx: x, cy: y, r: 5.5}), svg("circle", {class: "zv-seat-dot", cx: x, cy: y, r: 1.8}),
        svg("text", {class: "zv-tiny", x, y: y + 17, "text-anchor": "middle"}, "主位"));
    }
    // 門、窗在邊上的位置（對照用）：牆上那一區的橫向範圍投到地板圖的那一邊。
    for (const role of WALL_ORDER) {
      const side = roles[role];
      for (const item of faces[side].filter(zone => zone.opening && zone.zone.area === "rectangle")) {
        const [u0, u1] = item.zone.u_m, fixedAt = side[1] === "0" ? 0 : side[0] === "x" ? room.Lx : room.Ly;
        const [x1, y1] = side[0] === "x" ? plan.point(fixedAt, u0) : plan.point(u0, fixedAt);
        const [x2, y2] = side[0] === "x" ? plan.point(fixedAt, u1) : plan.point(u1, fixedAt);
        face.append(svg("line", {class: "zv-edge-open", x1, y1, x2, y2}));
        const outside = {front: [0, -5, "middle"], back: [0, 14, "middle"], left: [-6, 4, "end"], right: [6, 4, "start"]}[role];
        face.append(svg("text", {class: "zv-tiny", x: (x1 + x2) / 2 + outside[0], y: (role === "left" || role === "right" ? Math.min(y1, y2) + 10 : (y1 + y2) / 2 + outside[1]),
          "text-anchor": outside[2]}, item.special));
      }
    }
  }
  if (note) {
    face.append(svg("text", {class: "zv-still-word", x: px + plan.width / 2, y: py + plan.height * 0.3, "text-anchor": "middle"}, note[0]),
      svg("text", {class: "zv-tiny", x: px + plan.width / 2, y: py + plan.height * 0.3 + 18, "text-anchor": "middle"}, note[1]));
  }
  // 四邊的牆名寫在最佳化材料的淺灰底上時換成深字，不然看不見。
  const pale = items.filter(item => item.shown === "search" && !filteredOut(item)).map(item => tileRect(plan, item.zone, room));
  const edgeName = (x, y) => pale.some(box => x > box.x && x < box.x + box.width && y > box.y && y < box.y + box.height) ? "zv-edge-name on-fill" : "zv-edge-name";
  face.append(outline ? svg("polygon", {class: "zv-outline", points: outline}) : svg("rect", {class: "zv-outline", x: px, y: py, width: plan.width, height: plan.height}),
    svg("text", {class: edgeName(px + plan.width / 2, py + 8), x: px + plan.width / 2, y: py + 12, "text-anchor": "middle"}, zoneFaceNaturalName(roles.front)),
    svg("text", {class: edgeName(px + plan.width / 2, py + plan.height - 8), x: px + plan.width / 2, y: py + plan.height - 5, "text-anchor": "middle"}, zoneFaceNaturalName(roles.back)),
    svg("text", {class: edgeName(px + 8, py + plan.height / 2), x: px + 5, y: py + plan.height / 2 + 4}, zoneFaceNaturalName(roles.left)),
    svg("text", {class: edgeName(px + plan.width - 8, py + plan.height / 2), x: px + plan.width - 5, y: py + plan.height / 2 + 4, "text-anchor": "end"}, zoneFaceNaturalName(roles.right)));
  face.append(faceTitle(wall, px, py - 8, plan.width >= 210 ? heading : ""));
  map.append(face);
}
// 畫布多大（px）：已經在畫面上就量那一格，還沒打開時照固定骨架的高寬算。圖照這個大小畫，換看法、換視窗都剛好填滿、不出捲軸。
function canvasSize() {
  const box = document.querySelector("#zone-page .zf-canvas")?.getBoundingClientRect();
  if (box?.width && box.height) return {W: Math.floor(box.width), H: Math.floor(box.height)};
  const top = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--top")) || 0;
  return {W: Math.max(500, window.innerWidth - 380), H: Math.max(300, window.innerHeight - top - 56 - 36 - 76)};
}
function hatchDefs() {
  const defs = svg("defs"), pattern = svg("pattern", {id: "zv-hatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
  pattern.append(svg("rect", {class: "zv-hatch-back", width: 7, height: 7}), svg("line", {x1: 0, y1: 0, x2: 0, y2: 7, class: "zv-hatch-line"}));
  defs.append(pattern);
  return defs;
}
// 展開圖（#2099，照示意稿）：牆照字母順序一排一排放，右邊上下兩格是地板、天花；排幾排看哪一種畫得最大。
// 每一面名字那一行右邊放「切區 ▸」「選整面」，所以一格最少留得下名字加兩顆鈕；斜牆窄，兩顆疊在牆的下面。
const FLAT = {side: 24, gap: 14, title: 28, under: 24, tools: 52, note: 22, apart: 34, wall: 190, corner: 66};
function flatPlaces(walls, roles, room, W, H) {
  const {wallSize} = window.elevationGeometry;
  const across = wallSize(roles.front)[0], deep = wallSize(roles.left)[0], corner = walls.some(zoneCorner);
  const tileScale = Math.min((H - 2 * (FLAT.title + FLAT.under)) / 2 / deep, 0.24 * W / across);
  const tileWidth = Math.max(across * tileScale, 118), under = corner ? FLAT.tools : FLAT.under;
  const cell = (wall, scale) => Math.max(wallSize(wall)[0] * scale, zoneCorner(wall) ? FLAT.corner : FLAT.wall);
  const wide = (row, scale) => row.reduce((sum, wall) => sum + cell(wall, scale) + FLAT.gap, -FLAT.gap);
  const total = walls.reduce((sum, wall) => sum + wallSize(wall)[0], 0);
  let best = null;
  for (let count = 1; count <= Math.min(4, walls.length); count++) {
    const rows = [[]];
    let reached = 0;
    for (const wall of walls) {
      const width = wallSize(wall)[0];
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
    return row.map(wall => { const place = {wall, x, y: top + index * rowHeight + FLAT.title, scale, cell: cell(wall, scale)}; x += place.cell + FLAT.gap; return place; });
  });
  const tileHeight = deep * tileScale, tileX = left + used + FLAT.apart, tileRow = tileHeight + FLAT.title + FLAT.under;
  const tileTop = Math.max(0, Math.min(top, H - 2 * tileRow));
  return {places, tiles: ["floor", "ceiling"].map((wall, index) => ({wall, x: tileX, y: tileTop + index * tileRow + FLAT.title, scale: tileScale, cell: tileWidth}))};
}
function drawMap(faces, roles, room) {
  const {W, H} = canvasSize(), {wallSize} = window.elevationGeometry;
  const map = svg("svg", {id: "zone-map", class: "zv-map", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "每一面牆、地板、天花攤開"});
  map.append(hatchDefs());
  const walls = zoneFaceKeys().filter(wall => faces[wall] && wall !== "floor" && wall !== "ceiling");
  const {places, tiles} = flatPlaces(walls, roles, room, W, H - FLAT.note);
  const tools = [];
  for (const {wall, x, y, scale, cell} of places) {
    const role = WALL_ORDER.find(name => roles[name] === wall);
    if (role) drawWall(map, role, wall, faces[wall], x, y, scale); else drawCorner(map, wall, faces[wall], x, y, scale);
    tools.push(role ? {wall, right: x + cell, top: y - 26, titleRow: true} : {wall, right: x, top: y + wallSize(wall)[1] * scale + 6, titleRow: true, after: true});
  }
  // 天花整面沒圈才在小圖上寫「初始材質」；沒有答案時還不知道是不是，不寫（#2088 R2）。
  const allStill = !tallyMissing() && faces.ceiling.every(item => item.shown === "still");
  for (const {wall, x, y, scale, cell} of tiles) {
    drawTile(map, wall, faces[wall], tilePlan(roles, room, x, y, scale), roles, room, faces, wall === "floor" ? "從上往下看" : "方向同地板圖",
      wall === "ceiling" && allStill && faces.ceiling.length === 1 ? ["初始材質", originalFace("ceiling")] : null);
    tools.push({wall, right: x + cell, top: y - 26, titleRow: false});
  }
  return {map, tools, W, H};
}
// 展開圖最底下一行：另外指定的虛線框、喇叭記號（3D 不畫這兩樣，圖例也只在這裡講）。
function flatNotes() {
  const line = el("div", "zv-flat-notes"), apart = el("span", null, "虛線框：另外指定（跟其他牆面不同）"); apart.id = "zone-legend-apart";
  line.append(apart, el("span", null, "喇叭位置只是參考，點不到"));
  return line;
}

/* ───── 選取與改動 ───── */
function chosenItems() { return selected.map(id => view.byId.get(id)).filter(Boolean); }
// 小框裡最佳化材料那一塊的草稿（#1199），套用才寫進設計檔，取消就丟：
// ticks：使用者在小框裡動過的勾（材料代號 → add 只補、only 只留可貼的區、remove 拿掉）；沒動過的代號不在裡面，套用時那一種各區照目前的；
// depthText：「最深」那一格打的字（毫米；沒動過是 null）；
// ranges：範圍格子打的字（材料代號 → {porous: [從, 到], cavity: [從, 到]}，棉厚是下拉的值、空腔是毫米，沒動過的那一格是 null）；
// rangeRefused：套用前伺服器判範圍紅的那幾句（改了任何一格就清掉）。
function untouched() { return {modeChanged: false, materialChanged: false, ticks: {}, history: [], expanded: [], query: null, notice: "", order: null, depthText: null, ranges: {}, rangeRefused: ""}; }
// 面板一打開先點在哪一項：選到的區是同一種做法就點那一項（指定材料的：貼的都是同一筆才帶出那一筆），不一樣就都不點。
function startingDraft() {
  const items = chosenItems();
  const modes = new Set(items.map(item => zoneMethodMode(item.method)));
  if (!items.length || modes.size !== 1) return null;
  const [item] = items;
  const saved = zoneDesign?.zones?.[item.wall]?.[item.key];
  const inherit = items.length === 1 && modes.has("keep_original") && !item.opening && !saved && previousList(item);
  const mode = inherit ? "search" : [...modes][0];
  const sameMethod = new Set(items.map(item => item.method)).size === 1;
  if (mode === "unknown") return null;
  return {...untouched(), mode, materialId: mode === "fixed" && sameMethod ? libraryLabel(items[0].zone.material, items[0].wall, items[0].key)?.id ?? "" : ""};
}
let draftRevision = 0;
let libraryRead = 0;
function markDraftEdited() {
  draftRevision++;
  if (draft.libraryRetry) {
    delete draft.libraryRetry;  // 那一句收在動作列上面的狀態列，接著的 sync 或重畫會換掉
  }
  draftTouched = true;
}
// 使用者自己清掉或換掉選取（「不選」「取消」、套用完、換一面看）就加一：等限制檢查回來的那一下點區（pick）回來時看到它變了，
// 就不再選（#1468 分區 P3 #1272-c：修前按了取消，晚到的那一下又把剛才點的區選回來）。pick 自己換選取走 chooseZones、不加，
// 先後點兩區時前一下回來不會把後一下作廢。
let selectionCleared = 0;
function select(ids, partners = []) {
  selectionCleared++;
  chooseZones(ids, partners);
}
function chooseZones(ids, partners) {
  draftRevision++;
  followed = partners;
  selected = ids; draftTouched = false; holding = false;
  openDetails.delete("zone-panel-zones"); openDetails.delete("zone-panel-ref-why");
  draft = startingDraft();
  renderZoneOverview();
}
// 小框有沒套用的改動時點別區、別組、別面：不換選區、不動草稿，只在小框上講一句（#2103）。
function holdDraft() {
  if (!hasPendingDraft()) return false;
  holding = true;
  renderZoneOverview();
  return true;
}
// 換成選這幾區，面板照新選的那幾區重新起頭。
async function pick(next, toggled = null) {
  returning = null;
  if (holdDraft()) return;
  if (symmetryIsOn() && !zoneLimitsFresh()) {  // 標了舊的、新的還沒送出去也等（agy N6）
    const generation = zoneDesignGeneration, beforeCut = cutGeneration, cleared = selectionCleared;
    const verdict = await settledZoneLimits();
    if (!overviewOpen || zoneDesignGeneration !== generation || cutGeneration !== beforeCut || selectionCleared !== cleared) return;
    // 等到頂還沒收下最新的判決（Astra M9）：不拿舊的配對選，照講。
    if (verdict?.late) { zoneNote("左右對稱的配對還沒確認好，這次沒有選；等一下再點一次", "notice"); return; }
    if (holdDraft()) return;  // 等的那一下又改了小框
  }
  const partners = symmetryIsOn() ? zoneLimits?.symmetry?.partners : null;
  const partner = id => partners?.[id.replace("/", "@")]?.replace("@", "/");
  if (toggled) {
    if (!view.byId.has(toggled)) return;
    next = selected.includes(toggled) ? selected.filter(id => id !== toggled && id !== partner(toggled)) : [...selected, toggled];
  }
  const added = [];
  for (const id of next) {
    const other = partner(id);
    // 鏡像對面是門窗、這一區不是（Astra 補審 #1272-2）：不當夥伴加進來，不然「選整面」扣掉的門又被加回、套用時改掉門。
    if (other && view.byId.has(other) && Boolean(view.byId.get(other).opening) !== Boolean(view.byId.get(id)?.opening)) continue;
    if (other && view.byId.has(other) && !next.includes(other) && !added.includes(other)) added.push(other);
  }
  next = [...next, ...added];
  const followers = toggled ? followed.filter(id => next.includes(id)).concat(added) : added;
  if (next.length === selected.length && next.every(id => selected.includes(id)) && sameList(followed, followers)) return;
  chooseZones(next, followers);
}
function toggleSelected(id) { pick([], id); }
// 一面牆的「整面」（#1199）：那一面全部的區扣掉門、窗（跟推「其他牆面」時扣的一樣），照號碼排。
function wholeFace(wall) { return view.faces[wall].filter(item => !item.opening).map(item => item.id); }
// 按「選整面」（Astra 補審 #1473 r1-4）：設計器做的窗要等限制檢查回來、認出「選上去的就是這一筆」才知道它是窗；
// 判決還在路上就先等它回來、照新畫好的那一份算整面。等的時候頁面換了（關掉、重切、改了做法）就不選。
// 「標了舊的不算、新的還沒送出去」（staleZoneLimits 之後、refreshZoneLimits 之前）那一下 settledZoneLimits 會馬上回來：
// 回來還不是最新就讓出事件迴圈再看（Fable 審 #1468 包 5–7 第 3 條），等不到（約 10 秒）就不選，不拿舊的算。
const WHOLE_FACE_WAIT_ROUNDS = 200;
async function pickWholeFace(wall) {
  if (holdDraft()) return;
  const generation = zoneDesignGeneration, beforeCut = cutGeneration, cleared = selectionCleared;
  const moved = () => !overviewOpen || zoneDesignGeneration !== generation || cutGeneration !== beforeCut || selectionCleared !== cleared;
  for (let round = 0; !zoneLimitsFresh(); round++) {
    if (round >= WHOLE_FACE_WAIT_ROUNDS) return;
    const verdict = await settledZoneLimits();
    if (moved() || !view?.faces?.[wall]) return;
    // 等到頂還沒收下最新的判決（Astra M9）：一次就停，不再一輪一輪等下去；照講哪一步沒做完。
    if (verdict?.late) { zoneNote("限制檢查還沒回來，這次沒有選整面；等一下再按一次", "notice"); return; }
    if (!zoneLimitsFresh()) await new Promise(resolve => setTimeout(resolve, 50));
  }
  // 等過了就再核一次：等的那一下頁面關了、又切了一刀、按了取消，就不選。
  if (moved() || !view?.faces?.[wall]) return;
  pick(wholeFace(wall));
}
// 每一面一組鈕（疊在圖上，靠右對齊 place.right）：「切區 ▸」在本頁立面圖畫框；
// 四面牆再加「選整面」（#1199），一次選那一面全部的區。
// 整面都是門窗的牆沒有「選整面」，「切區 ▸」照樣有（門窗也要能重切）。
function byFace(zones) {
  return [...new Set(zones.map(item => item.wall))].map(wall => {
    const here = zones.filter(item => item.wall === wall).sort((left, right) => left.label.number - right.label.number);
    const face = WALL_ORDER.some(role => view.roles[role] === wall) || zoneCorner(wall) ? wholeFace(wall) : [];
    return {wall, zones: here, whole: face.length > 1 && face.length === here.length && here.every(item => face.includes(item.id))};
  });
}
// 位置照圖的座標換成百分比：圖跟著視窗縮放時鈕跟著走。
function faceTools(places, W, H) {
  return places.map(place => {
    const tools = el("div", "zv-face-tools"); tools.id = `zone-tools-${place.wall}`; tools.dataset.wall = place.wall;
    if (place.titleRow) tools.dataset.titleRow = "true";
    if (place.after) tools.classList.add("zv-after");  // 斜牆：兩顆疊在牆的下面
    const cut = button("zv-whole", "切區 ▸", `zone-cut-${place.wall}`, () => cutFace(place.wall));
    cut.setAttribute("aria-label", `${zoneFaceNaturalName(place.wall)}切區：在這一頁的立面圖畫框`);
    tools.append(cut);
    if (place.titleRow && wholeFace(place.wall).length) {
      const whole = button("zv-whole", "選整面", `zone-whole-${place.wall}`, () => pickWholeFace(place.wall));
      whole.setAttribute("aria-label", `${zoneFaceNaturalName(place.wall)}選整面`);
      tools.append(whole);
    }
    tools.style.left = `${(place.right / W * 100).toFixed(4)}%`;
    tools.style.top = `${(place.top / H * 100).toFixed(4)}%`;
    return tools;
  });
}
/* ───── 原地切區（#2112） ─────
   立面圖（elevation.js）整塊搬進畫布，右欄換成 zone_cut_flow.js 那一塊。拖完先不切：框收在 cutting.box，點了貼什麼、「先切下來」或
   「切好了」才送伺服器；送出、存檔有一步沒成就放回原樣、框還在、原因寫在右欄同一處。框還沒落定時換看法、換面、頂列都不動。
   cutting：wall 正在切哪一面、box 收著的框（牆面座標）、ghost 拖到一半或示範的那一個、landed 這次切好的（{wall, id, partner}）、
   history 每切一次之前的樣子（復原、全部取消用）、busy 正在送、why 擋下的原因、said 切成了但有話要講、twin 另一邊切不切得成。
   mirror 這一次切區另一邊跟不跟：進來時照整間房的左右對稱，勾或取消都只管這一次，不動整間房的開關（#2165）。 */
const CUT_HOLD = "先選這一塊的材料，或清掉框。";
let cutNumbersOpen = true;
const cutEdges = (box, wall = cutting.wall) => window.elevationGeometry.screenBox(zoneView(wall), ...window.elevationGeometry.wallSize(wall), box);
function cutFace(wall, returnId = `zone-cut-${wall}`) {
  if (cutting || holdDraft()) return;  // 小框有沒套用的改動：先講一句，不切（切完選取會換掉，那一份就不見了）
  const page = $("zone-page"), map = page.querySelector(".zv-mapwrap");
  const elevation = $("elevation-panel"), home = document.createComment("立面圖原位");
  const done = $("zone-tab-cut"), bar = page.querySelector(".zv-facebar"), title = el("strong", null, ""); title.id = "zone-head-title";
  const panel = window.zoneCutFlow.panel({as: kind => action(() => cutAs(kind)), land: () => action(landCut), clear: () => setCutBox(null), demo: demoCut,
    quit: () => action(finishCut), finish: () => action(finishCut), "undo-all": () => action(() => undoCut(true)), number: cutNumber,
    mirror: on => { cutting.mirror = on; renderElevation(); askCutTwin(); }, repair: () => { if (cutting.twin.repair) setCutBox(cutting.twin.repair); },
    fold: open => { cutNumbersOpen = open; updateCutPanel(); }}, $("elevation-symmetry"));
  cutGeneration++;
  cutting = {returnId, map, home, done, title, panel, wall, mirror: symmetryIsOn(), revision: editRevision, box: null, ghost: null, landed: [], history: [], busy: false,
             why: "", said: "", twin: {why: "", repair: null}, asked: 0, demo: 0};
  elevation.before(home);
  map.replaceWith(elevation);
  elevation.classList.add("zf-canvas");
  bar.replaceChildren(title, $("elevation-size"));
  page.querySelector(".zv-side").replaceChildren(panel.node);
  page.querySelector(".zv-side").classList.add("zc-side");
  for (const item of page.querySelectorAll("#zone-head .zf-seg button")) item.setAttribute("aria-pressed", String(item.id === "zone-view-face"));
  done.setAttribute("aria-pressed", "true");
  window.holdElevationBox({box: () => cutting?.ghost ?? cutting?.box ?? null, bad: () => cutHits().doors.length > 0, busy: () => Boolean(cutting?.busy),
    twin: () => { const box = cutting?.ghost ?? cutting?.box, twin = box && window.zoneCutting.twinOf(cutting.wall, box); return twin?.wall === cutting?.wall ? twin.box : null; },
    moving: box => { cutting.demo++; cutting.ghost = box; updateCutPanel(); }, drop: (box, why = "") => { cutting.ghost = null; if (box) setCutBox(box); else sayCut(why, true); }});
  switchCutWall(wall);
  done.focus({preventScroll: true});
}
// 切區中按標頭、圖例列、小俯視圖：不搶數字格的焦點，按的那一顆自己先收數字（搶走焦點會先重畫，點擊就落空）。
function holdCutPress(event) {
  if (cutting) cutting.pressBusy = cutting.busy;  // 送出中就按住的那一下，回覆到了才放開也不算
  if (cutting?.panel.node.contains(document.activeElement)) event.preventDefault();
}
// 換看法、換面、去尺寸表：切區中框還沒落定就停下來講；沒有框就照走（nextWall 有給就留在切區、換切那一面）。
function steer(navigate, nextWall = null) {
  return event => {
    if (!cutting) return navigate();
    if (cutHeld()) return;
    if (nextWall) switchCutWall(nextWall); else endCut({navigate, focus: event?.currentTarget?.id});
  };
}
// 頂列（換步驟、開房間、材料庫）：框還沒落定就停在這裡。頂列自己的接手在 document 的 capture，這裡掛在更外面一層才先接到。
window.addEventListener("click", event => {
  if (sidesCut?.busy && event.target.closest?.(".app-top")) { event.preventDefault(); event.stopImmediatePropagation(); return; }  // 切成左右一樣正在寫
  if (!cutting || !overviewOpen || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  if (!event.target.closest?.(".app-top") || !cutHeld()) return;
  event.preventDefault(); event.stopImmediatePropagation();
}, true);
function cutHeld() {
  if (cutting.busy) return true;
  if (!flushCutNumber()) return true;
  if (!cutting.box) return false;
  sayCut(CUT_HOLD);
  return true;
}
function sayCut(why, redraw = false) {
  cutting.why = why; cutting.said = "";
  if (redraw) renderElevation(); else { updateCutPanel(); refreshCutFoot(); }
}
// 框碰到哪幾區（門窗、會被切開的、整塊蓋掉的），帶右欄要寫的名字。
function cutHits() {
  const box = cutting?.ghost ?? cutting?.box;
  if (!box) return {doors: [], split: [], gone: []};
  const {touches} = window.zoneCutFlow, hits = touches(view.faces[cutting.wall], cutEdges(box)), twin = cutting.twin.why ? null : window.zoneCutting.twinOf(cutting.wall, box);
  // 另一邊跟著切的也講；那一邊碰到門窗就不會切，不算（原因寫在勾選底下）。
  const others = twin ? touches(view.faces[twin.wall], cutEdges(twin.box, twin.wall)) : null, also = key => others && !others.doors.length ? others[key] : [];
  const named = list => [...new Map(list.map(item => [item.id, {...item, name: item.opening ? item.label.name : item.label.numberText}])).values()];
  return {doors: named(hits.doors), split: named([...hits.split, ...also("split")]), gone: named([...hits.gone, ...also("gone")])};
}
function setCutBox(box) {
  Object.assign(cutting, {box, ghost: null, why: "", said: "", twin: {why: "", repair: null}});
  cutting.demo++;
  window.zoneCutting.clearThin();
  renderElevation();
  askCutTwin();
}
// 「另一邊也照樣切」切不切得成，先問好寫在勾選底下；框又動了、換了面，晚到的那一句就不算。
async function askCutTwin() {
  const editor = cutting, asked = ++editor.asked;
  editor.twin = {why: "", repair: null};
  if (editor.box && editor.mirror && !cutHits().doors.length) {  // 這一邊就擋下了，不必問另一邊
    let twin;
    try { twin = await window.zoneCutting.twinCheck(editor.wall, editor.box); } catch (error) { twin = {why: `另一邊切不切得成沒問到：${errorText(error)}`, repair: null}; }
    if (cutting !== editor || asked !== editor.asked) return;
    editor.twin = twin;
  }
  updateCutPanel();
}
// 四格數字改了一格：還沒有框就從示範那一塊起頭，其餘三格跟著填好。
function cutNumber(field, input) {
  if (input.value === "" && !input.validity.badInput) { input.value = input.defaultValue; return; }
  const size = window.elevationGeometry.wallSize(cutting.wall), start = cutting.box ? {box: cutting.box} : cutSample();
  const next = start.box ? window.zoneCutFlow.withNumber(cutEdges(start.box), field, input.valueAsNumber, size) : start;
  const typed = next.why ? next : window.zoneCutting.typed(cutting.wall, next.box, {left: [0, 1], width: [1], floor: [2, 3], height: [3]}[field]);
  if (typed.why) { input.setAttribute("aria-invalid", "true"); sayCut(typed.why); return; }
  input.defaultValue = input.value;
  setCutBox(typed.box);
}
// 正在打的那一格先收下來；收不下（不成數字、超出牆面）回 false，原因已經寫了。
function flushCutNumber() {
  const [field, input] = Object.entries(cutting.panel.inputs).find(([, node]) => node === document.activeElement) ?? [];
  if (input && (input.value !== input.defaultValue || input.validity.badInput)) cutNumber(field, input);
  return !input?.matches('[aria-invalid="true"]');
}
function cutSample() {
  const edges = window.zoneCutFlow.sample(view.faces[cutting.wall], inputDefaults.zone_cut.min_side_m);
  if (!edges) return {why: "這一面都是門窗，沒有地方可以切。"};
  const step = inputDefaults.zone_cut.snap_m;
  return window.zoneCutting.typed(cutting.wall, edges.map(value => Math.round(value / step) * step));
}
// 示範：框從左上角長到定位，長好就是一個真的框（還沒切），接著點貼什麼就行。
function demoCut() {
  if (cutHeld()) return;
  const {box, why} = cutSample();
  if (why) { sayCut(why); return; }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { setCutBox(box); return; }
  const editor = cutting, turn = ++editor.demo, began = performance.now(), [a0, a1, b0, b1] = cutEdges(box);
  const frame = now => {
    if (cutting !== editor || editor.demo !== turn) return;
    const part = Math.min(1, Math.max(.06, (now - began) / 420));
    if (part === 1) { setCutBox(box); return; }
    const size = window.elevationGeometry.wallSize(editor.wall);
    editor.ghost = window.elevationCut.wallBox(zoneView(editor.wall), ...size, a0, a0 + (a1 - a0) * part, b1 - (b1 - b0) * part, b1, box.id);
    updateCutPanel(); window.zoneCutting.draw();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
function switchCutWall(wall) {
  Object.assign(cutting, {wall, box: null, ghost: null, why: "", said: "", twin: {why: "", repair: null}});
  cutting.demo++; cutting.asked++;
  window.showElevationWall(wall);
}
// 正在送：右欄、工具列、圖都不收別的；做完（成不成）放開。
async function cutStep(run) {
  const editor = cutting;
  editor.busy = true; editor.why = ""; editor.said = "";
  renderElevation();
  try { return await run(editor); } finally {
    editor.busy = false;
    if (cutting === editor) renderElevation();
  }
}
// 這一次切的、還在牆上的那幾塊；號碼每切一次就重排，用的時候才查。
function cutLanded() {
  return cutting.landed.filter(({wall, id}) => view.byId.has(`${wall}/${id}`)).map(piece => ({...piece, key: `${piece.wall}/${piece.id}`, name: view.byId.get(`${piece.wall}/${piece.id}`).label.numberText}))
    .sort((left, right) => left.name.localeCompare(right.name, "en", {numeric: true}));
}
// 把收著的框切下來、存進檔案。成了回 true；沒成方案原樣、框還在、原因寫在右欄。
async function landCut() {
  if (cutting.busy || !flushCutNumber() || !cutting.box) return false;
  if (cutHits().doors.length) return false;
  return cutStep(async editor => {
    const before = {snapshot: window.zoneCutting.snapshot(), landed: [...editor.landed]};
    if (editor.mirror && !zoneLimitsFresh()) {  // 另一邊在哪照最新的判決
      const verdict = await settledZoneLimits();
      if (cutting !== editor) return false;
      if (verdict?.late) { editor.why = "左右對稱還沒確認好，這次沒有切；等一下再按一次。"; return false; }
    }
    const broken = planVerdict.state === "problem";  // 切之前平面圖就有別的問題、本來就存不進去：不算這一刀的錯
    const {why, landed, said} = await window.zoneCutting.land(editor.wall, editor.box);
    if (cutting !== editor) return false;
    if (why) { editor.why = why; return false; }
    await window.flushAutosave();
    if (cutting !== editor) return false;
    const stuck = broken ? "" : window.autosaveStuck();
    if (stuck) {
      editor.why = `沒有切成，存不進去：${stuck}`;  // 先寫原因再放回去：放回去之後還要等圖面重查一次
      try { await window.zoneCutting.restore(before.snapshot); } catch { /* 圖面檢查連不上：分區已經放回去了 */ }
      return false;
    }
    editor.history.push(before);
    selected = []; draft = null; draftTouched = false; followed = [];  // 之前選的區可能重編了；離開時改選新切的
    editor.box = null; editor.said = said;
    editor.landed = [...before.landed, ...landed].filter(({wall, id}) => zoneList(wall).some(zone => zoneKey(zone) === id));
    return true;
  });
}
async function cutAs(kind) { if (await landCut()) endCut({kind}); }
async function undoCut(all) {
  if (cutHeld() || !cutting.history.length) return;
  await cutStep(async editor => {
    const at = all ? 0 : editor.history.length - 1, {snapshot, landed} = editor.history[at];
    editor.history.length = at; editor.landed = landed;
    await window.zoneCutting.restore(snapshot);
  });
}
// 整面變回一塊：門窗留著，其餘畫的框都拿掉。
async function wholeCut() {
  if (cutHeld()) return;
  await cutStep(async editor => {
    const {wall} = editor, before = {snapshot: window.zoneCutting.snapshot(), landed: [...editor.landed]}, doors = view.faces[wall].filter(item => item.opening);
    const {why} = await window.zoneCutting.whole(wall, doors.map(item => item.key));
    if (cutting !== editor) return;
    if (why) { editor.why = why; return; }
    editor.history.push(before);
    selected = []; draft = null; draftTouched = false; followed = [];
    editor.landed = editor.landed.filter(piece => piece.wall !== wall);
    if (doors.length) editor.said = `${zoneFaceName(wall)}畫的框都拿掉了，${doors.map(item => openingWord(zoneOpeningKind(wall, item.key, item.entry))).join("、")}留著。`;
  });
}
// 切區中的重畫：標題、圖例數字、小俯視圖、右欄、頁底照現在的分區換；立面圖由 elevation.js 自己畫（畫完會叫到這裡）。
function refreshCut() {
  const roles = overviewRoles(), faces = Object.fromEntries(overviewFaceKeys().map(wall => [wall, faceZones(wall)]));
  const byId = new Map(Object.values(faces).flat().map(item => [item.id, item]));
  view = {...view, roles, faces, byId}; pairing = readPairing(byId);
  const {title, done, wall, box, history, busy} = cutting, held = Boolean(box) || busy, focused = document.activeElement?.id;
  title.textContent = `正在切 ${zoneFaceName(wall)}`;
  done.textContent = box || history.length ? "切好了" : "取消切區"; done.setAttribute("aria-disabled", String(busy));
  done.title = box || history.length ? "切好的留著，接著選材料" : `收起切區，回到${zoneFaceName(wall)}`;
  const undo = button("zf-tool", "復原", "cut-undo", () => action(() => undoCut(false))), whole = button("zf-tool", "整面變回一塊", "cut-whole", () => action(wholeCut));
  undo.disabled = held || !history.length; whole.disabled = held || faces[wall].filter(item => !item.opening).length < 2; whole.title = "畫的框都拿掉，門窗留著";
  const {back} = pageHead(); back.classList.add("zf-tool-link");
  const keys = legendRow(faces, roles, [undo, whole, back]); keys.classList.add("zf-keys");
  for (const key of keys.querySelectorAll(".zf-key")) { key.inert = true; key.setAttribute("aria-disabled", "true"); }  // 篩選等切完再用
  const nav = miniPlanNav(wall); nav.classList.add("zf-nav");
  $("zone-keys").replaceWith(keys); $("zone-mini-plan").replaceWith(nav);
  paintCutZones();
  updateCutPanel(true); refreshCutFoot();
  if (focused && !document.activeElement?.id) $(focused)?.focus({preventScroll: true});
}
// 立面圖每一區照 03 其他圖的四種樣子上色（同一份分類）：指定斜線、門窗雙框、最佳化材料淺灰、其餘細虛線。
function paintCutZones() {
  const picture = $("elevation-svg");
  if (!picture) return;
  picture.prepend(hatchDefs());
  for (const item of view.faces[cutting.wall]) {
    const zone = [...picture.querySelectorAll("[data-zone-id]")].find(node => node.dataset.zoneId === item.key), box = zone?.querySelector("rect");
    (zone ?? $("elevation-frame")).dataset.shown = item.shown;
    if (!box || !item.opening) continue;
    const at = name => Number(box.getAttribute(name));
    if (at("width") > 14 && at("height") > 14) box.after(svg("rect", {class: "zc-open-in", x: at("x") + 5, y: at("y") + 5, width: at("width") - 10, height: at("height") - 10}));
  }
}
function refreshCutFoot() {
  const bar = resultBar(false);
  bar.inert = true; bar.setAttribute("aria-disabled", "true");
  $("zone-result").replaceWith(bar);
}
function updateCutPanel(full = false) {
  const {wall, box, ghost, busy, why, said, twin, history} = cutting, shown = ghost ?? box, corner = isCornerFace(wall), {left, right} = view.roles;
  const pair = corner ? CORNER_TWIN[wall] : wall === left ? right : wall === right ? left : null;
  cutting.panel.update({box: Boolean(box), hits: cutHits(), landed: cutLanded(), changed: history.length > 0, busy, why, said,
    four: shown ? window.zoneCutFlow.numbers(cutEdges(shown)) : null, flat: ["floor", "ceiling"].includes(wall), open: cutNumbersOpen,
    mirror: {words: `${pair ? zoneFaceName(pair) : "另一邊"}也照樣切`, on: cutting.mirror, why: twin.why, repair: Boolean(twin.repair)}, rows: full ? cutRows(wall) : null});
}
// 右欄底下：這一面現在每一區貼什麼、多大。
function cutRows(wall) {
  const missing = tallyMissing(), fresh = new Set(cutting.landed.map(piece => `${piece.wall}/${piece.id}`));
  return view.faces[wall].map(item => {
    const row = el("div", "zc-item"), unknown = missing && item.shown !== "search"; row.dataset.zones = item.id;
    if (fresh.has(item.id)) row.dataset.fresh = "";
    row.append(window.zoneFrame.swatch(unknown ? "unknown" : item.shown), el("b", null, item.label.numberText),
      el("span", null, unknown ? missing.word : item.shown === "opening" ? item.special : item.shown === "fixed" ? `指定：${vprWords(pastedWords(item))}` : KIND_WORDS[item.shown]),
      el("span", "zv-size", item.box ? `${(item.box[1] - item.box[0]).toFixed(2)} × ${(item.box[3] - item.box[2]).toFixed(2)}` : ""));
    return row;
  });
}
// switched：切區中換了方案才收（renderZoneOverview）：那一刀是上一份的，不把新開的這一份標成沒存（agy N3）。
// 收的途中重畫立面圖會繞回 renderZoneOverview：先記「正在收」，那一次照舊不重畫，收完才照新的這一份畫。
function restoreElevation(switched = false) {
  const {map, home, revision} = cutting;
  cutting.closing = true;
  if (window.elevationDrawing()) renderElevation();  // 中途離開：撤掉指標監聽，放開不會留下框
  window.holdElevationBox(null);
  const panel = $("elevation-panel");
  panel.classList.remove("zf-canvas");
  panel.replaceWith(map);
  home.replaceWith(panel);
  $("dimension-controls").prepend($("elevation-symmetry"));
  $("elevation-wall-line").prepend($("elevation-size"));
  if (!switched && revision !== editRevision) markUnsaved();
  renderElevation();
  cutting = null;
}
// 右上角那一顆：還有框就先切下來（切不成就留在這裡），再離開。
async function finishCut() {
  if (cutting.busy) return;
  if (cutting.box || cutting.history.length) {  // 一塊都還沒切、也沒有框：這一顆是「取消切區」，打到一半的數字也不要了
    if (!flushCutNumber() || (cutting.box && !await landCut())) return;
  }
  endCut();
}
// 離開切區。切過就選中新切的那幾塊（連另一邊），kind 有給就點上那一種貼法、接著選材料；navigate 是要換去的看法。
// back（Esc）：一塊都沒切就回到進切區之前的看法與按的那一顆。
function endCut({navigate = null, kind = null, focus = "zone-tab-cut", back = false} = {}) {
  if (cutting.busy) return;
  const {wall, said, returnId} = cutting, landed = cutLanded(), stay = back && !landed.length;
  restoreElevation();
  if (navigate) navigate(); else if (stay) renderZoneOverview(); else openFace(wall);
  if (!overviewOpen) return;
  if (said) zoneNote(said, "notice");
  if (!landed.length) { $(stay ? returnId : focus)?.focus({preventScroll: true}); return; }
  chooseZones(landed.map(piece => piece.key), landed.filter(piece => piece.partner).map(piece => piece.key));
  const radio = kind && $(`zone-panel-mode-${kind}`);
  if (radio && !radio.checked) radio.click();
  ($(`zone-panel-mode-${kind}`) ?? $("zone-panel"))?.focus({preventScroll: true});
}
// 立面圖送出一刀時叫（elevation.js 的 cutWall）：切區中由 cutStep 自己鎖；尺寸表那一頁沒有切區，照舊鎖這一頁。
window.lockZoneCut = () => {
  if (cutting) return () => {};
  const page = $("zone-page");
  page.inert = true;
  return () => { page.inert = false; };
};
document.addEventListener("keydown", event => {
  if (!cutting || event.key !== "Escape") return;
  event.preventDefault();
  if (event.repeat || cutting.busy) return;
  if (!cutting.box && !cutting.ghost && !window.elevationDrawing()) { endCut({back: true}); return; }
  for (const input of Object.values(cutting.panel.inputs)) input.value = input.defaultValue;
  setCutBox(null);
});
// 牆名那一行讓出右邊那組鈕（#1262）：「面向它站…」壓到鈕就換短句，還壓到就不寫。量畫出來的字（字型各台不同，估的不準）。
// 這一面最佳化材料時寫哪一份清單：照畫面上那一份，這一面貼不了的拿掉（材料庫找不到的代號原樣留著）；一種都不剩就只放不貼。
// 「鋼板直接貼在棉上」的構造不跟著帶（#1208，carriedList）：拿掉它之後只剩不貼或空了，改用預設的三種玻璃棉＋不貼。
function previousList(item) {
  if (!serverDefaultAllowed()) return null;  // 材料庫沒讀全：認不出哪一筆能貼，帶過來只會剩「不貼」（同 listForWall）
  if (!previousZone || previousZone.id === item.id || item.mode === "search") return null;
  const allowed = carriedList(previousZone.allowed, id => fitsHere(id, item.wall));
  return allowed?.length && !allowedProblem(allowed) ? allowed : null;
}
function listForWall(wall, list) {
  if (!serverDefaultAllowed()) return null;
  if (!list) return startingAllowed(wall);
  const fit = carriedList(list, id => fitsHere(id, wall) || (id !== ZONE_NONE && !libraryEntry(id)));
  if (!fit) return defaultAllowed(wall);
  return fit.length ? fit : [ZONE_NONE];
}
// 最多區用的那一份清單（照拆範圍之前的整組區數比，zone_rules.js 的 listed）；現在沒有哪一區最佳化材料就是 null（新的區照「三種玻璃棉＋不貼」起）。
function shownList() { return view.list.listed; }
// 一區自己的清單（小框的勾從這裡開始）：已經最佳化材料的就是它存的那一份，原樣、不照這一面濾；
// 還不是的，是改成最佳化材料時會放的那一份（最多區用的那一份照這一面能貼的濾過）。材料庫沒讀全、列不出來時回 null。
function ownList(item) { return item.mode === "search" ? item.allowed : previousList(item) ?? listForWall(item.wall, shownList()); }
// 一區照小框動過的勾加減之後的清單：拿掉的從它自己的清單拿掉；勾上的，它還沒有、這一面又貼得了才加在最後面。
// 沒動過的代號原封不動（這一面貼不了的、材料庫找不到的照樣留著），順序也不動。
function tickedList(item, ticks) {
  const own = ownList(item);
  if (!own) return null;
  const actionFor = id => ticks[id]?.[item.id];
  const next = own.filter(id => actionFor(id) !== "remove" && (actionFor(id) !== "only" || fitsHere(id, item.wall)));
  for (const id of Object.keys(ticks)) {
    const action = actionFor(id);
    if (action && action !== "remove" && !next.includes(id) && fitsHere(id, item.wall)) next.push(id);
  }
  return next;
}
// 把好幾區一次改成同一個做法。method：{mode, materialId（指定材料哪一筆；空的＝照現在貼的不換）, allowed（最佳化材料的清單：
// 規則那條路用，照每一面能貼的濾過再寫）, lists（小框那條路用：區 → 那一區要寫的清單；undefined＝那一區的清單不碰）,
// depth（最深：undefined 不碰、null 拿掉、數字寫公尺）, ranges（小框那條路用，#1199：區 → 那一區的可調範圍；null 拿掉、
// 沒給或 undefined 不碰）}。
// 方案那幾區的材料先交伺服器一批換（指定材料：貼上那一筆；其餘兩種：放回原樣），全部成了才改做法；不成就一區都不動、照講。
// 等伺服器回那一批的時候整頁鎖住（inert：點圖、按套用都沒作用），所以同時只會有一批在路上。
// written：做法寫完之後、第一次重畫之前要同步做的事（這一頁自己的變數在這裡改；平面圖檢查回來之後不准再寫）。
// 看不出原牆、那一塊又是之前選上去的裸構造（伺服器回了選料代號）：交給搜尋會把它當成牆，這一區不改。
function pickedStays(method, change) { return method.mode === "search" && change?.origin === "unknown" && Boolean(change?.picked_entry); }
// 伺服器回了、這一區卻留著不改：改回原牆看不出原牆，或上面那一種。材料、散射、設計設定都不寫。
function stays(method, change) { return (method.mode === "keep_original" && change?.origin === "unknown") || pickedStays(method, change); }
// 送伺服器換材料時，那一區存著的紀錄要一起送的幾格：背後換過之前的原牆與散射（backed），之前選上去的那幾筆、門窗紀錄（recorded）。
const backed = setting => ({...(setting.backing_wall ? {backing_wall: setting.backing_wall} : {}),
  ...(setting.backing_scattering ? {backing_scattering: setting.backing_scattering} : {})});
const recorded = setting => ({picked_entry: setting.picked_entry ?? null,
  ...(setting.replaced_entry ? {replaced_entry: setting.replaced_entry} : {}),
  ...(setting.mounted_wall_scattering ? {mounted_wall_scattering: setting.mounted_wall_scattering} : {}),
  ...(setting.kept_wall ? {kept_wall: true} : {}),
  // 門窗紀錄（#2010）照存的送：解鎖封窗、說好的活動板，伺服器看這一份放行。
  ...(setting.opening ? {opening: setting.opening} : {})});
const postBatch = (document_, changes) => reply(fetch("/api/zone-material/batch", {method: "POST", headers: {"Content-Type": "application/json"},
  body: JSON.stringify({scheme: document_, original_scheme_id: zoneDesign?.original_scheme_id ?? null, changes})}));
async function applyMethod(items, method, written = () => {}) {
  const generation = zoneDesignGeneration;
  const drafted = items.find(item => measuredDrafts[item.wall]);
  if (drafted) { zoneNote(`${zoneFaceNaturalName(drafted.wall)}有還沒套用的實測阻抗草稿：先套用或取消`, "notice"); return false; }
  const preserve = method.mode === null;
  // 背後（#1330）：最佳化材料的區背後要換成材料庫一筆就送 backing（method.backing 沒給＝各區照存的）；背後換過的區不管改成什麼，
  // 原牆都照設計設定記的那一份找（backing_wall）。
  const behind = item => method.mode === "search" ? (method.backing !== undefined ? method.backing : zoneSetting(item.wall, item.key).backing_entry ?? "") : "";
  const changes = items.filter(() => !preserve && (method.mode !== "fixed" || method.materialId)).map(item => ({...(method.mode === "fixed"
    ? {wall: item.wall, zone: item.key, choice: "fixed", material_id: method.materialId}
    : behind(item) ? {wall: item.wall, zone: item.key, choice: "backing", material_id: behind(item),
      ...(behind(item) === zoneSetting(item.wall, item.key).backing_entry ? {keep_backing: true} : {})} : {wall: item.wall, zone: item.key, choice: "original"}),
  ...backed(zoneSetting(item.wall, item.key))}));
  for (const change of changes) {
    const version = zoneLibraryVersions.get(change.material_id);
    if (!change.keep_backing && version != null) change.material_version = version;
  }
  let results = [];
  if (changes.length) {
    const document_ = draftWallDocument();  // 這一趟換好、還沒寫進方案的斜牆也算進去（#2063 R1 第 5 項）
    if (inputBusy) return false;  // 別的動作拿著鎖（例如前往最佳化材料正在存）：不搶，也不在做完時把別人的鎖放掉
    inputBusy = true;
    document.querySelector("main").inert = true; $("zone-page").inert = true;
    try {
      const {response, data} = await postBatch(document_, changes.map(change => ({...change, ...recorded(zoneSetting(change.wall, change.zone))})));
      if (generation !== zoneDesignGeneration) return false;
      if (!response.ok) {
        const where = data.wall && data.zone && view.byId.get(`${data.wall}/${data.zone}`);
        if (response.status === 409) {
          const read = ++libraryRead, fresh = await fetchZoneLibrary();
          if (generation !== zoneDesignGeneration || read !== libraryRead) return false;
          // 重讀不成就留著原預覽與版號，別讓下一次套用退回「沒送版號」；失敗原因照樣顯示。
          if (fresh.problem) zoneLibraryProblem = fresh.problem; else applyZoneLibrary(fresh);
          renderZoneOverview();
        }
        zoneNote(where && data.reason ? `沒有改：${zoneWhereText(where)}：${data.reason}；一區都沒改` : `沒有改：${data.error}`, "notice");
        return false;
      }
      commitCornerCuts();  // 伺服器收了才把換好的斜牆寫進方案
      if (!scheme.scene.surface_zones_by_wall) {
        scheme.scene.surface_zones_by_wall = document_.scene.surface_zones_by_wall;
        delete scheme.scene.impedance_pa_s_per_m_by_wall;
      }
      results = data.changes;
      // 散射係數（#1400）：回覆帶 scattering 就寫進那一區，沒帶就是這一區不帶散射，拿掉原本那一格；
      // 背後沒重選（keep_backing，只改候選清單）材料原樣留著，散射也照留。
      changes.forEach((change, index) => {
        // 這一區留著不改的（stays：改回原牆卻看不出原牆、或之前選上去的裸構造不准交給搜尋）：材料與散射都不寫，
        // 跟下面不動的設計設定對得上（逐塊審主線第五步 agy 5B-01、Astra 5-01：修前材料先寫進去，貼層或背後就不見了）。
        if (stays(method, results[index])) return;
        const zone = storedFaceZones(change.wall).find(entry => zoneKey(entry) === change.zone);  // 斜牆照 corner_zones
        zone.material = results[index].material;
        if (results[index].scattering) zone.scattering = results[index].scattering;
        else if (!change.keep_backing) delete zone.scattering;
      });
    } catch (error) {
      if (generation === zoneDesignGeneration) zoneNote(`沒有改：${errorText(error)}`, "notice");
      return false;
    } finally {
      document.querySelector("main").inert = false; $("zone-page").inert = false;
      inputBusy = false;
    }
  }
  commitCornerCuts();  // 沒有要送伺服器的（只改最深）也照寫換好的斜牆
  // 選的跟那一區原牆一模一樣（伺服器回 same_as_original，做法變成不貼）：回話照舊做法表當年那一句（sameAsOriginalWords）講，不說成改成指定材料
  // （#1265 單元 3 之二第 E 條：回話跟存下來的要對得上）。
  const same = items.filter((item, index) => method.mode === "fixed" && results[index]?.same_as_original);
  // 看不出原牆、那一塊又是之前選上去的裸構造（伺服器回了選料代號）：交給搜尋會把它當成牆、在前面再加層，深度上限量不到它，
  // 這一區不改（做法與紀錄留著），上面那句點名（第 4 包複審 H2）。門那種直接取代牆面的沒有紀錄，照舊當背後的牆。
  const pickedBlock = index => pickedStays(method, results[index]);
  // 「選的跟原本一樣」那一區自己寫為什麼（第 2 段右欄那一區底下，#1265 單元 3 之二第二趟）：這一次選到一樣的記下選的那一筆，
  // 其餘這一次改到的區拿掉（再改做法、選別的就不寫）。
  items.forEach((item, index) => {
    if (preserve) {
      if (zoneMethodMode(item.method) !== "keep_original" && method.depth !== undefined) {
        const next = {...item.setting};
        if (method.depth === null) delete next.max_depth_m; else next.max_depth_m = method.depth;
        setZoneSetting(item.wall, item.key, next);
      }
      return;
    }
    if (stays(method, results[index])) return;
    setZoneSetting(item.wall, item.key, settingAfter(item, method, results[index]));
    if (same.includes(item)) rememberSameAsOriginal(item.wall, item.key, libraryEntry(method.materialId).label);
    else zoneSameAsOriginal.delete(item.id);
  });
  const what = method.mode === "fixed" && method.materialId ? vprWords(`${ZONE_MODE_WORDS.fixed}：${libraryEntry(method.materialId).label}`) : ZONE_MODE_WORDS[method.mode];
  // 伺服器說這一區的選料紀錄對不上現在的材料（picked_mismatch，那一句接在它的說明後面）：那一句不吞（#1468 分區 P3 #1252-b），
  // 選的跟原本一樣也照講。只看這一格（#1468 分區 P3 L1：修前認「記著代號、回覆沒帶」，正常改成最佳化材料、貼棉也多一句沒標區名的說明，
  // 跟原本一樣的又被吞）。交給最佳化看不出原牆的（下面 unrestored 那一句已經照寫）不重複。
  const dropped = (change, index) => Boolean(change.picked_mismatch) && !(changes[index].choice === "original" && change.origin === "unknown");
  const pickedNotes = new Set(results.filter((change, index) => !pickedBlock(index) && (change.picked_entry || change.backing_entry ||
    (method.mode === "keep_original" && change.origin === "original_scheme") || dropped(change, index))).map(change => change.note));
  // 每一區一對［區名, 說明］；同一句說明的好幾區下面合成一行（#2025 第 4 項）。說明開頭的「這一區」拿掉，接在區名後面照樣讀得通。
  const unrestored = results.flatMap((change, index) => {
    // 換背後那一步也一樣（第五步複審 H1：之前選上去的裸構造換到背後，伺服器回了紀錄，這一區不動、照樣說一句）。
    if ((changes[index].choice !== "original" && !pickedBlock(index)) || change.origin !== "unknown") return [];
    const item = items[index];
    const material = item.entry ? `「${item.entry.label}」` : "目前材料";
    if (pickedBlock(index)) {
      return [[zoneWhereText(item), `${material}是之前選上去的，看不出${faceWord(item.wall)}；交給最佳化會把它當成${faceWord(item.wall)}、` +
        `深度上限量不到它，這一區沒改。要交給最佳化，請在上面「原方案」選切之前那一份方案`]];
    }
    if (method.mode === "keep_original" && zoneSetting(item.wall, item.key).backing_entry) {
      const face = faceWord(item.wall);
      return [[zoneWhereText(item), `背後換之前那一塊是之前從材料庫選上去的，不是${face}；看不出${face}，這一區沒改。` +
        `要換回${face}，請在上面「原方案」選切之前那一份方案`]];
    }
    const backing = method.mode === "search" ? `。把${material}當作最佳化時背後的${faceWord(item.wall)}` : "";
    return [[zoneWhereText(item), `${change.note.replace(/^這一區/, "")}${backing}`]];
  });
  const changed = items.length - same.length - (method.mode === "keep_original" ? unrestored.length : 0) -
    items.filter((item, index) => pickedBlock(index)).length;
  // 套用成功、只是有幾區照現在的材料留著：那一句是參考說明（note，中性色），不是擋住開跑的紅字（#2025 第 4 項）。
  zoneNote([...(preserve ? ["已套用最深設定，各區保留目前的做法"] : changed ? [`${changed} 區改成「${what}」`] : []), ...same.map(item => sameAsOriginalWords(item.wall, item.key)), ...pickedNotes, ...mergedZoneLines(unrestored)].join(" "), unrestored.length ? "note" : "ok");
  markUnsaved();
  written();
  changing += 1; showChanging();
  try { await afterZoneChange(); } finally { changing -= 1; showChanging(); }
  // 原牆不明是正常狀態（沒選原方案就會有）：照現在材料不動、上面那句點名，照樣算套用成功，「套用並最佳化材料 ›」一次就送（#1334）。
  return true;
}
// 一區照 method 改過之後的那一份（寫進去之前還要過 setZoneSetting 的收法）；套用與套用前的範圍檢查都用這一支。
// change.same_as_original：指定材料的那一筆跟這一區原本的面一模一樣（伺服器放回原樣），做法跟著記成不貼。
function settingAfter(item, method, change) {
  const kept = zoneSetting(item.wall, item.key).allowed;
  const next = {...zoneSetting(item.wall, item.key), mode: method.mode};
  delete next.allowed;
  if (change) {
    if (change.picked_entry) next.picked_entry = change.picked_entry; else delete next.picked_entry;
    // 直接取代牆面的那一筆（#1109）：伺服器回了就記著（這一塊或貼層背後那一塊是選上去的，不是原牆），沒回就拿掉。
    if (change.replaced_entry) next.replaced_entry = change.replaced_entry; else delete next.replaced_entry;
    // 貼上去之前原牆自己帶的散射（Astra 補審 #1109 r2-N2）：伺服器回了就記著，拆掉貼層時送回去放回；沒回（沒貼、原牆沒帶）就拿掉。
    if (change.mounted_wall_scattering) next.mounted_wall_scattering = change.mounted_wall_scattering; else delete next.mounted_wall_scattering;
    // 層就是原牆、只換了散射（第五步複審 H2）：伺服器回了就記著，原牆自己的散射照上一格（沒有就是原牆沒帶）。
    if (change.kept_wall) next.kept_wall = true; else delete next.kept_wall;
    // 背後（#1330）：伺服器回了就照記（哪一筆、換之前的原牆與散射），沒回就是背後放原牆了，幾格一起拿掉。
    if (change.backing_entry) {
      next.backing_entry = change.backing_entry; next.backing_wall = change.backing_wall;
      if (change.backing_scattering) next.backing_scattering = change.backing_scattering; else delete next.backing_scattering;
    } else { delete next.backing_entry; delete next.backing_wall; delete next.backing_scattering; }
  }
  if (method.mode === "fixed" && change?.same_as_original) next.mode = "keep_original";
  if (next.mode !== "search") { delete next.backing_entry; delete next.backing_wall; delete next.backing_scattering; }  // 背後只給最佳化材料的區
  if (method.mode === "search" && !method.lists) next.allowed = listForWall(item.wall, method.allowed);
  if (method.mode === "search" && method.lists) {
    const list = method.lists.get(item.id);
    if (list) next.allowed = list; else if (list === undefined && item.mode === "search" && kept) next.allowed = kept;
  }
  // 「最深」（小框那一格）：有改才寫——清空就拿掉那一格，填了就寫公尺；沒改的各區照目前的。
  // 指定材料的那一筆跟原本一樣、做法變成不貼時不寫（不貼不加層：舊表那一格寫「不加層」、小框也不畫，寫進去就看不到也清不掉）。
  if (next.mode !== "keep_original") {
    if (method.depth === null) delete next.max_depth_m; else if (method.depth !== undefined) next.max_depth_m = method.depth;
  }
  // 可調範圍（#1199）：小框改了範圍才有這一格；清單換掉、做法換掉時多出來的那幾種由 setZoneSetting 拿掉。
  const ranges = method.ranges?.get(item.id);
  if (ranges === null) delete next.ranges; else if (ranges !== undefined) next.ranges = ranges;
  return next;
}
function showChanging() { $("zone-page").dataset.changing = String(changing); }
// 「其他牆面」現在的做法（面板上「＝其他牆面」那一項用）；規則貼的不是材料庫裡的一筆就回 null（沒有代號可以照貼）。
function ruleMethod() {
  const rule = view.inferred.rule;
  if (!rule || rule.mode === "unknown") return null;
  if (rule.mode !== "fixed") return {mode: rule.mode, allowed: rule.mode === "search" ? rule.zones[0].allowed : null};
  const entry = libraryLabel(rule.zones[0].zone.material, rule.zones[0].wall, rule.zones[0].key);
  return entry ? {mode: "fixed", materialId: entry.id} : null;
}
// 小框裡每一種材料現在的樣子：選中的每一區照草稿加減之後的清單（lists），加上每一種「選中的區裡幾區有」（count）。
// ids：出現在任何一區清單裡的代號，照最先出現的順序。材料庫沒讀全、有一區列不出來時回 null。
function panelTicks(items) {
  const lists = items.map(item => tickedList(item, draft.ticks));
  if (lists.some(list => !list)) return null;
  return ticksForLists(items, lists);
}
function ticksForLists(items, lists, coveredByZone = []) {
  const ids = [...new Set(lists.flat())];
  const count = id => lists.filter(list => list.includes(id)).length;
  // 「幾區有」只算貼得了這一種的區（清單裡本來就有的也算）：那一面貼不了的區不算進分母，不然永遠湊不滿。
  const able = id => items.filter((item, index) => lists[index].includes(id) || (fitsHere(id, item.wall) && !ownKey(coveredByZone[index], id))).length;
  const state = id => !count(id) ? "none" : count(id) === able(id) ? "all" : "some";
  return {lists, ids, count, able, state, coveredByZone};
}
// 「最深」那一格打開時顯示什麼（毫米）：選到的區都一樣就帶出來，不一樣、或都沒有，就是空的。
function shownDepth(items) {
  const depths = items.map(item => zoneSetting(item.wall, item.key).max_depth_m ?? null);
  return depths.every(depth => depth === depths[0]) && depths[0] !== null ? String(Math.round(depths[0] * 1000)) : "";  // 數字格：不帶逗號
}
// 「最深」那一格空白是什麼意思（底下那一行與不收時那一句都用它）：選到的區目前都一樣，清空就是不限；各區不同，空白就是沒改。
function blankDepthWords(items) {
  const depths = items.map(item => zoneSetting(item.wall, item.key).max_depth_m ?? null);
  return depths.every(depth => depth === depths[0]) ? "不限" : "各區照目前的";
}
// 「最深」那一格要寫什麼：格子的值跟打開時顯示的一樣（沒動過、或打了又改回去）undefined（不寫，各區照目前的）、
// 清空 null（拿掉）、正數回公尺（記到公釐；不到 1 公釐會變成 0，存檔時伺服器不收，這裡就擋）、其餘 NaN（不收）。
function draftDepth(items) {
  if (draft.depthText === null) return undefined;
  const text = draft.depthText.trim();
  if (text === shownDepth(items)) return undefined;
  if (!text) return null;
  const mm = /^\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$/.test(text) ? Number(text) : NaN;
  return mm >= 1 && Number.isFinite(mm) ? Math.round(mm) / 1000 : NaN;
}
/* ───── 這一區自己的可調範圍（#1199 範圍第 2 支） ───── */
const RANGE_WORDS = {porous: "棉厚", cavity: "空腔"};
// 一種可調材料在小框裡有哪幾格：棉厚（產品厚度不只一個才有，兩個下拉列的就是那幾個）、空腔（有空腔而且真的能調才有；
// 有沒有空腔同 adjustWords 的判法：空腔起點沒有＝沒有空腔這一格）。
function rangeParts(entry) {
  const thick = entry.porous_thickness, cavity = entry.cavity;
  return {porous: thick.adjustable && (thick.choices_m?.length ?? 0) > 1 ? thick.choices_m : null,
          cavity: Boolean(cavity?.initial_m) && cavity.adjustable && cavity.range_m[1] > cavity.range_m[0]};
}
// 材料頁那一份（公尺）：棉厚最薄到最厚、空腔下上（沒有空腔是 null）。
function pageRange(entry) { return {porous: entry.porous_thickness.range_m, cavity: entry.cavity?.initial_m ? entry.cavity.range_m : null}; }
// 一區那一種現在實際用的範圍：寫了就是它（沒寫空腔照材料頁），沒寫就是材料頁那一份。
function ownRange(item, entry, ranges = item.ranges) {
  const page = pageRange(entry), own = ownKey(ranges, entry.id);
  return {porous: own?.porous_m ?? page.porous, cavity: own?.cavity_m ?? page.cavity};
}
function editingRange(item, entry) { return ownRange(item, entry, draft.groupRanges ?? item.ranges); }
// 格子裡的字：棉厚是下拉的值（產品厚度的原數，公尺，存檔逐位照它），空腔寫毫米。
function rangeText(part, metres) { return part === "porous" ? String(metres) : String(Math.round(metres * 1000)); }  // 空腔是數字格：不帶逗號
// 小框打開時每一對格子帶出什麼：會拿到這一種的區（套用後清單裡有它的）現在用的都一樣，就是那一對（values 是原數、texts 是格子裡的字）；
// 不一樣是 null（兩格空著）。
function shownRange(items, lists, entry) {
  const having = items.filter((item, index) => lists[index].includes(entry.id)).map(item => editingRange(item, entry));
  const pair = part => {
    const same = having.length && having.every(range => JSON.stringify(range[part]) === JSON.stringify(having[0][part]));
    return same && having[0][part] ? {values: having[0][part], texts: having[0][part].map(metres => rangeText(part, metres))} : null;
  };
  return {porous: pair("porous"), cavity: pair("cavity")};
}
// 材料代號當鍵查一般物件：只認它自己的那一格（代號可以叫 constructor、toString，一般查法會拿到物件內建的東西，
// #1468 分區 P3 #1225-c：修前代號 constructor 拿到建構函式，畫範圍那一列丟錯）。
function ownKey(object, key) { return object && Object.hasOwn(object, key) ? object[key] : undefined; }
function rangeDraft(id) { return ownKey(draft.ranges, id) ?? {porous: [null, null], cavity: [null, null]}; }
function readEnd(part, text) {
  if (part === "porous") return Number(text);
  const trimmed = text.trim();
  return trimmed === "" ? NaN : Math.round(Number(trimmed)) / 1000;
}
// 格子裡打的數字原樣換成公尺（空腔是毫米、不捨入）：只拿來判正負與先後。
function typedMetres(part, text) {
  if (part === "porous") return Number(text);
  const trimmed = text.trim();
  return trimmed === "" ? NaN : Number(trimmed) / 1000;
}
// 一對格子套用後的值（公尺）：兩格都跟打開時一樣＝沒改（回 {}）；改了的那一格換成打的、沒改的那一格留原本的原數（不經毫米來回）。
// 各區不同時兩格都要填。這裡只看格子本身的形狀（不成數字、負的、從大於到），回 {problem}；超出材料頁、收窄後放不下交伺服器判。
function draftPair(entry, part, shown) {
  const typed = rangeDraft(entry.id)[part], texts = shown?.texts ?? ["", ""];
  const moved = typed.map((text, end) => text !== null && text.trim() !== texts[end]);
  if (!moved.some(Boolean)) return {};
  const name = `${shortLabel(entry)}的${RANGE_WORDS[part]}`;
  if (!shown && !moved.every(Boolean)) return {problem: `${name}：各區不同，要改就「從」「到」兩格都填`};
  // 正負與先後照打的原數判（毫米直接換公尺、不捨入），判過才捨到公釐（#1468 分區 P3 #1225-b：修前先捨入，-0.4 捨成 -0、
  // 100.4～100.1 捨成一樣，都放行）。沒動的那一格照格子裡的字換（跟打的那一格同一種換法），不拿存的原數比
  // （#1468 分區 P3 M1：修前存 0～22 mm 時，換算必須與存檔的 0.022 m 對得上）。
  const raw = typed.map((text, end) => typedMetres(part, moved[end] ? text : texts[end]));
  if (raw.some(value => !Number.isFinite(value) || value < 0)) return {problem: `${name}要填 0 以上的數字（毫米）`};
  if (raw[0] > raw[1]) return {problem: `${name}：「從」要不大於「到」`};
  const pair = typed.map((text, end) => moved[end] ? readEnd(part, text) : shown.values[end]);
  return {pair};
}
// 小框裡改了範圍的那幾種（只看勾著的可調材料）：{edits: Map 代號 → {entry, porous?, cavity?}}，或第一個形狀不對的 {problem}。
function rangeEdits(items, ticks) {
  const edits = new Map();
  for (const id of Object.keys(draft.ranges)) {
    const entry = libraryEntry(id);
    if (entry?.kind !== "optimizable" || ticks.state(id) === "none") continue;
    const shown = shownRange(items, ticks.lists, entry), parts = rangeParts(entry), found = {};
    for (const part of ["porous", "cavity"].filter(name => parts[name])) {
      const result = draftPair(entry, part, shown[part]);
      if (result.problem) return {problem: result.problem};
      if (result.pair) found[part] = result.pair;
    }
    if (found.porous || found.cavity) edits.set(id, {entry, ...found});
  }
  return {edits};
}
function samePair(left, right) { return Boolean(left) && Boolean(right) && left[0] === right[0] && left[1] === right[1]; }
// 每一區套用後的範圍：只寫套用後清單裡有那一種的區；一種都不剩是 null（整格拿掉）。
// 小框裡親手改過的那一格就記下來，跟材料頁一樣也記（老闆 12-02 選「記住我填的數字」，Astra 再審 #1473 r1-6：修前跟材料頁
// 一樣就不寫，之後材料頁從 250 mm 放寬到 300 mm，這一區跟著變 300 mm）。沒改過、也沒記過的照舊跟材料頁走。
// 回 Map（區 → 那一份或 null）；一格都沒改回 undefined（各區的範圍一個字都不碰）。
function plannedRanges(items, lists, edits) {
  if (!edits.size && !draft.groupRanges) return undefined;
  return new Map(items.map((item, index) => {
    const next = draft.groupRanges
      ? structuredClone(Object.fromEntries(Object.entries(draft.groupRanges).filter(([id]) => lists[index].includes(id))))
      : {...(item.ranges ?? {})};
    for (const [id, edit] of edits) {
      if (!lists[index].includes(id)) continue;
      const own = editingRange(item, edit.entry), stored = ownKey(draft.groupRanges ?? item.ranges, id);
      const porous = edit.porous ?? own.porous, cavity = edit.cavity ?? own.cavity;
      // 棉厚是必填的那一格：只改空腔也要連棉厚一起寫（寫的是這一區現在用的那一份）。
      const keepCavity = Boolean(cavity) && (Boolean(edit.cavity) || Boolean(stored?.cavity_m));
      next[id] = {porous_m: [...porous], ...(keepCavity ? {cavity_m: [...cavity]} : {})};
    }
    return [item.id, Object.keys(next).length ? next : null];
  }));
}
// 左右對稱開著：成對兩區的可調範圍要一模一樣才綁得起來（ties.py 比的是存下來的原文）。點一區只連帶選畫的框的對面（pick），
// 自動補的區、整面牆只選到一邊；那一邊改了範圍，對面那一區整份照寫這一邊套用後的範圍（對面清單裡有的那幾種），不然兩邊看起來
// 一樣、那一對卻因為「兩區可調的範圍不一樣」拆開各自調（Astra 再審 #1473 r1-6 修補的副作用）。對面是位置對上的那一區：
// 配成的一對，或只差在可調範圍沒配成的——伺服器那一句 ranges_differ，而且兩區的清單、最深都一樣（θ 上下界不同也是那一句，
// 它只保證起點材料一樣，Fable 複審第 1 條）；別的設定不同、開跑前檢查沒過的不碰，那是人自己設的。
// 門窗不當對面（同 pick，Astra 補審 #1272-2）。回 Map（對面那一區 → {item, ranges}）；寫不出一種、或本來就一樣的不收。
function mirroredRanges(items, ranges) {
  const out = new Map();
  if (!ranges || !symmetryIsOn()) return out;
  const found = readPairing(view.byId), partners = new Map(), differ = zoneLimits?.symmetry?.ranges_differ;
  const alike = (first, second) => {
    const left = zoneSetting(first.wall, first.key), right = zoneSetting(second.wall, second.key);
    return JSON.stringify([left.allowed ?? null, left.max_depth_m ?? null]) === JSON.stringify([right.allowed ?? null, right.max_depth_m ?? null]);
  };
  const matched = [...found.pairs, ...found.missed.filter(entry => entry.kind === "settings" && differ && entry.reason === differ &&
    entry.firstItem && entry.secondItem && alike(entry.firstItem, entry.secondItem))
    .map(entry => ({first: entry.firstItem, second: entry.secondItem}))];
  for (const {first, second} of matched) {
    if (first && second) { partners.set(first.id, second); partners.set(second.id, first); }
  }
  const chosen = new Set(items.map(item => item.id));
  for (const item of items) {
    const other = partners.get(item.id), mine = ranges.get(item.id);
    if (!other || chosen.has(other.id) || other.mode !== "search" || !mine || Boolean(other.opening) !== Boolean(item.opening)) continue;
    const {allowed, ranges: stored} = zoneSetting(other.wall, other.key);
    // 整份照寫（不只這一次改的那幾種）：只差在範圍而沒配成的一對，另外幾種不同也要一起對齊才配得回去（Fable 複審第 2 條）。
    const next = Object.fromEntries(Object.entries(mine).filter(([id]) => !allowed || allowed.includes(id)).map(([id, range]) => [id, structuredClone(range)]));
    if (!Object.keys(next).length || JSON.stringify(next) === JSON.stringify(stored ?? {})) continue;
    out.set(other.id, {item: other, ranges: next});
  }
  return out;
}
const PAIRING_WAIT_ROUNDS = 200;  // 套用前等配對判決：每一輪最多再等 50 毫秒，約 10 秒等不到就不套用
function mirroredSetting(other, ranges) { return settledSetting({...zoneSetting(other.wall, other.key), ranges}, zoneSetting(other.wall, other.key).allowed); }
// 改了範圍才走這一步：把套用後的那一份（清單、最深、範圍都照小框，只動選中的區）交伺服器的限制檢查判一次；選中的區有範圍的紅
// （超出材料頁、收窄後放不下）就不套用，照伺服器的原句寫在小框、套用鈕停用（改了任何一格才再試）。判法只在伺服器一份。
// 等回覆時整頁鎖住（同 applyMethod 換材料那一步）。回 true＝可以套用。
// 套用前範圍檢查要的方案與設計設定照草稿的背後（#1330 審查第 7 條）：換回原牆的那幾區放回記的原牆、拿掉兩格；
// 換成別一筆的放那一筆（原牆照記的，沒記過就是現在的材料）。沒動背後的不碰。
function plannedBacking(items, method, design) {
  const document_ = draftWallDocument();
  if (method.mode !== "search" || method.backing === undefined) return document_;
  for (const item of items) {
    const saved = zoneSetting(item.wall, item.key), setting = design.zones[item.wall][item.key];
    if (method.backing === (saved.backing_entry ?? "")) continue;
    const zones = isCornerFace(item.wall) ? document_.scene.plan?.corner_zones?.[item.wall] : document_.scene.surface_zones_by_wall?.[item.wall];
    const zone = zones?.find(part => zoneKey(part) === item.key);
    if (!zone) continue;
    if (!method.backing) {
      if (saved.backing_wall) zone.material = saved.backing_wall;
      delete setting.backing_entry; delete setting.backing_wall; delete setting.backing_scattering;
    } else {
      // 貼在原牆上的區：背後記的是貼之前那一面原牆與它自己的散射（同伺服器換背後那一步；逐塊審主線第五步 agy N1：
      // 修前把整個貼層構造記成原牆，伺服器回格式不對、這一區永遠套用不了）。貼層整塊換掉，貼之前的散射紀錄跟著拿掉。
      const mounted = zone.material?.kind === "mounted_on_wall";
      setting.backing_entry = method.backing; setting.backing_wall = saved.backing_wall ?? (mounted ? zone.material.wall : zone.material);
      // 層就是原牆、只換了散射的區（kept_wall）：原牆自己的散射是記的那一份，不是這一區現在帶的（第五步複審第二輪 L3）。
      const before = mounted || saved.kept_wall ? saved.mounted_wall_scattering : zone.scattering;
      if (!saved.backing_wall && before) setting.backing_scattering = before;
      delete setting.mounted_wall_scattering; delete setting.kept_wall;
      zone.material = fixedSurface(libraryEntry(method.backing) ?? {}) ?? zone.material;
    }
  }
  return document_;
}
// 套用前先重讀材料庫（Astra 補審 #1225-1）：別的分頁剛改了材料頁，小框裡帶出來、沒改的那一格是打開時的舊範圍，照寫就把
// 舊的材料頁範圍記成這一區的。改了範圍的那幾種材料頁變了：換上新的、這一次不套用，回那一句。
function movedPages(edits, library) {
  return [...edits.values()].filter(({entry}) => {
    const now = library.find(row => row.id === entry.id);
    return !now || JSON.stringify(pageRange(now)) !== JSON.stringify(pageRange(entry));
  }).map(({entry}) => `「${shortLabel(entry)}」`);
}
async function rangesPass(items, method, edits) {
  const generation = zoneDesignGeneration;
  const design = structuredClone(zoneDesign ?? freshZoneDesign());
  design.zones ??= {};
  for (const item of items) {
    design.zones[item.wall] ??= {};
    design.zones[item.wall][item.key] = settledSetting(settingAfter(item, method), zoneSetting(item.wall, item.key).allowed);
  }
  for (const {item, ranges} of method.mirrored?.values() ?? []) {
    design.zones[item.wall] ??= {};
    design.zones[item.wall][item.key] = mirroredSetting(item, ranges);
  }
  const scheme_ = plannedBacking(items, method, design);
  if (inputBusy) return false;  // 同上（applyMethod）：別人拿著鎖就不搶
  inputBusy = true;
  document.querySelector("main").inert = true; $("zone-page").inert = true;
  let data, moved = [];
  try {
    const read = ++libraryRead, fresh = await fetchZoneLibrary();
    if (generation !== zoneDesignGeneration || read !== libraryRead) return false;
    if (fresh.problem) throw new Error(fresh.problem);
    moved = movedPages(edits, fresh.library);
    if (moved.length) applyZoneLibrary(fresh);
    else ({data} = await reply(fetch("/api/zone-limits", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({scheme: scheme_, design})})));
  } catch (error) {
    if (generation === zoneDesignGeneration) zoneNote(`範圍沒檢查成，這次沒有套用：${errorText(error)}`, "notice");
    return false;
  } finally {
    document.querySelector("main").inert = false; $("zone-page").inert = false;
    inputBusy = false;
  }
  if (generation !== zoneDesignGeneration) return false;
  if (moved.length) {
    renderZoneOverview();
    zoneNote(`材料頁剛改過${moved.join("")}的範圍，這次沒有套用；格子照現在的重帶了，看過再按一次`, "notice");
    return false;
  }
  if (data.status !== "checked") { zoneNote(`範圍沒檢查成，這次沒有套用：${data.message ?? data.error ?? "限制檢查失敗"}`, "notice"); return false; }
  const mirrors = [...method.mirrored?.values() ?? []].map(entry => entry.item), checked = [...items, ...mirrors];
  const who = item => mirrors.includes(item) ? `${zoneWhereText(item)}（左右對稱的另一半，跟著寫同一份範圍）：` : `${zoneWhereText(item)}：`;
  const red = [...(data.design ?? []).filter(line => line.level === "red").map(line => line.text),
    ...checked.flatMap(item => (data.zones?.[item.wall]?.[item.key] ?? [])
      .filter(line => line.level === "red" && line.code.startsWith("range_")).map(line => `${who(item)}${line.text}`))];
  if (!red.length) return true;
  draft.rangeRefused = red.join("；");
  renderZoneOverview();
  return false;
}
// 小框現在能不能套用：指定材料與最佳化材料都檢查最深；最佳化材料另看每個選中區套用後的清單。
function draftProblem(items) {
  if (!draft || draft.mode === "keep_original" || openingLockedSingle(items)) return "";
  // 選了一筆材料之後又加選別的面：每一面都要用得上那一筆才准套用（逐塊審主線第五步 H2：修前先選牆用的棉、再加選地板，
  // 套用時地板也貼上棉；伺服器對內建材料的位置只當清單用、不擋）。背後那一筆同理（H5）。
  const offFace = id => {
    const entry = id ? libraryEntry(id) : null, off = entry ? items.find(item => !usableHere(entry, item.wall)) : null;
    return off ? `「${entry.label}」不能用在 ${zoneWhereText(off)}；換一筆選中的每一面都能用的，或把那一區從選區拿掉` : "";
  };
  if (draft.mode === "fixed" && draft.materialChanged && offFace(draft.materialId)) return offFace(draft.materialId);
  if (draft.mode === "search" && draft.backing && offFace(draft.backing)) return `背後${offFace(draft.backing)}`;
  const ticks = draft.mode === "search" && panelTicks(items);
  if (ticks) {
    const who = index => items.length > 1 ? `${zoneWhereText(items[index])}：` : "";
    const empty = ticks.lists.findIndex(list => !list.length);
    if (empty >= 0) return `${who(empty)}至少勾一種材料，或勾「也可以不貼」；不想讓程式選，就改選上面的「指定」或「初始材質」`;
    const stuck = ticks.lists.findIndex(list => allowedProblem(list));
    if (stuck >= 0) return `${who(stuck)}${allowedProblem(ticks.lists[stuck])}程式要從一個能調的東西開始：勾一種可調的材料，或勾「也可以不貼」`;
    const ranged = rangeEdits(items, ticks);
    if (ranged.problem) return ranged.problem;
  }
  if (Number.isNaN(draftDepth(items))) return `「最深」要填大於 0 的數字（毫米，最少 1）；空白＝${blankDepthWords(items)}`;
  if (draft.mode === "search") {
    const shallow = items.find(item => backingDepth(item) > 0 && Math.round((totalDepth(item, draftDepth(items)) - backingDepth(item)) * 1e9) <= 0);
    if (shallow) return `${items.length > 1 ? zoneWhereText(shallow) + "：" : ""}最深沒有比背後的${backingName(libraryEntry(zoneBacking(shallow)) ?? {label: "那一筆"})}深，前面放不了東西；把最深加大，或背後換回${originalFace(shallow.wall)}`;
    const fixed = items.find((item, index) => zoneBacking(item) && fixedInFront(items, index).length);
    if (fixed) return `${items.length > 1 ? zoneWhereText(fixed) + "：" : ""}背後換過的區只能讓程式調可調材料或不貼；固定成品會整塊換掉背後那一筆，先取消勾選`;
  }
  return draft.mode === "search" ? draft.rangeRefused : "";
}
// 沒切過的斜牆第一次在這一頁改做法（#2026 第三棒，拍板 B）：先交伺服器換成一區蓋滿整面的矩形（材料照舊），選著的那幾區
// 改用換好之後的代號，草稿裡記的範圍跟著換名。只是點一下、選整面不走這裡（方案逐位不動）。換不成回 null、照講一句。
// 換好的那一份等套用成功才寫進方案（zone_corners.js 的 pendingCornerCuts）；回 {items, undo}，套用沒成就叫 undo，
// 選取、草稿換的名與這一趟的換法都退回按之前的樣子（#2063 R1 第 5 項）。
async function cornerItemsReady(items, mode) {
  const untouched = item => isCornerFace(item.wall) && !cornerZonesOf(item.wall);
  const nothing = () => {};
  // 拍板 B：只有指定材料、交給最佳化才把沒切過的斜牆換成一區蓋滿整面；「不貼」、只改最深那一面本來就是原牆，不換也不寫設定
  // （寫了也對不上方案：沒切過的斜牆不在設計設定的區清單裡），01 換側牆時照樣跟著走。
  if (mode !== "search" && mode !== "fixed") return {items: items.filter(item => !untouched(item)), undo: nothing};
  const walls = [...new Set(items.filter(untouched).map(item => item.wall))];
  if (!walls.length) return {items, undo: nothing};
  if (inputBusy) return null;  // 別的動作拿著鎖：不搶
  inputBusy = true;
  document.querySelector("main").inert = true; $("zone-page").inert = true;
  const cuts = {};
  try {
    for (const wall of walls) cuts[wall] = await wholeCornerCut(wall);
  } catch (error) {
    zoneNote(`沒有改：${errorText(error)}`, "notice");
    return null;
  } finally {
    document.querySelector("main").inert = false; $("zone-page").inert = false;
    inputBusy = false;
  }
  const before = {selected, followed, draft, ranges: draft?.ranges}, added = [];
  const renamed = new Map();
  const next = items.map(item => {
    if (!walls.includes(item.wall)) return item;
    const zone = cuts[item.wall].zones[0], id = `${item.wall}/${zone.id}`;
    const moved = {...item, key: zone.id, id, zone, setting: zoneSetting(item.wall, zone.id)};
    renamed.set(item.id, id); view.byId.set(id, moved); added.push(id);
    return moved;
  });
  const rename = id => renamed.get(id) ?? id;
  selected = selected.map(rename); followed = followed.map(rename);
  if (draft?.ranges) draft.ranges = Object.fromEntries(Object.entries(draft.ranges).map(([id, value]) => [rename(id), value]));
  pendingCornerCuts = cuts;
  const undo = () => {
    if (pendingCornerCuts !== cuts) return;  // 已經寫進方案（套用成功）或換了別的一趟：不動
    pendingCornerCuts = null;
    selected = before.selected; followed = before.followed;
    if (draft && draft === before.draft) draft.ranges = before.ranges;
    for (const id of added) view?.byId.delete(id);
    if (overviewOpen) renderZoneOverview();
  };
  return {items: next, undo};
}
async function applyDraft() {
  const items = chosenItems();
  const opening = openingRoute(items, draft);  // 鎖著的門窗、或解鎖後放回原樣：走可拆做法那一條（zone_opening_panel.js）
  if (opening) return openingPanel.applyDraft(opening);
  const ready = await cornerItemsReady(items, draft.mode);
  if (!ready) return false;
  let done = false;
  try {
    done = await applyReadyDraft(ready.items);
  } finally {
    if (!done) ready.undo();
  }
  return done;
}
async function applyReadyDraft(items) {
  if (!items.length) { select([]); return true; }  // 選的都是沒切過的斜牆、做法是原牆：不用改
  if (draft.mode !== "search") {
    const method = {mode: draft.mode, materialId: draft.materialChanged ? draft.materialId : ""};
    if (method.mode === "fixed" || method.mode === null) method.depth = draftDepth(items);
    return applyMethod(items, method, () => {
      if (method.materialId && items.some(item => zoneSetting(item.wall, item.key).mode === "fixed")) rememberMaterials([method.materialId]);
      select([]);
    });
  }
  // 最佳化材料：只寫選中的區。每一區寫它自己的清單照動過的勾加減之後的那一份；勾都沒動、那一區本來就是最佳化材料，
  // 清單就不碰（只改最深時清單一個字都不動）。沒選中的區一律不寫。
  const ticks = draft.ticks, moved = Object.keys(ticks).length > 0;
  const lists = new Map(items.map(item => [item.id, moved || item.mode !== "search" ? tickedList(item, ticks) : undefined]));
  // 規則本身是最佳化材料、跟著規則的區全都選中了：清單換了做法鍵跟著換，規則還是那幾區。
  const rule = view.inferred.rule;
  const ruled = moved && rule?.mode === "search" && rule.zones.every(item => selected.includes(item.id)) ? rule.zones[0].id : null;
  // 可調範圍（#1199）：改了才寫、只寫選中的區；先交伺服器判一次，紅就不套用（rangesPass）。
  const ticked = panelTicks(items);
  const edits = ticked ? rangeEdits(items, ticked).edits ?? new Map() : new Map();
  const ranges = ticked ? plannedRanges(items, ticked.lists, edits) : undefined;
  if (ranges && symmetryIsOn() && !zoneLimitsFresh()) {
    // 對面是哪一區照最新的配對認：判決還在路上就先等它回來（同 pickWholeFace：標了舊的、新的還沒送出去那一下也再等）。
    // 等的時候換了方案、切了牆、換了選區或又改了小框就不套用（拿舊的草稿套到舊的選區）；等不到就不套用、照講，不只寫一邊。
    const generation = zoneDesignGeneration, beforeCut = cutGeneration;
    const shape = () => draft ? JSON.stringify([draftRevision, selected, draft.ranges, draft.ticks, draft.depthText, draft.backing ?? null]) : "";
    const before = shape();
    const changed = () => !overviewOpen || zoneDesignGeneration !== generation || cutGeneration !== beforeCut || shape() !== before;
    for (let round = 0; !zoneLimitsFresh(); round++) {
      if (round >= PAIRING_WAIT_ROUNDS) { zoneNote("左右對稱的配對還沒確認好，這次沒有套用；等一下再按一次", "notice"); return false; }
      const verdict = await settledZoneLimits();
      if (changed()) return false;
      if (verdict?.late) { zoneNote("左右對稱的配對還沒確認好，這次沒有套用；等一下再按一次", "notice"); return false; }  // Astra M9
      if (!zoneLimitsFresh()) await new Promise(resolve => setTimeout(resolve, 50));
    }
    if (changed()) return false;
  }
  const mirrored = mirroredRanges(items, ranges);
  const method = {mode: "search", lists, depth: draftDepth(items), ranges, backing: draft.backing, mirrored};
  if (ranges && !await rangesPass(items, method, edits)) return false;
  return applyMethod(items, method, () => {
    for (const {item, ranges: mirror} of mirrored.values()) setZoneSetting(item.wall, item.key, mirroredSetting(item, mirror));
    // 沒選的那一區也改了：回話點名（不然只看到「N 區改成…」，不知道對面也動了）。
    if (mirrored.size) zoneNote(`${zoneNoteText} ${[...mirrored.values()].map(({item}) => zoneWhereText(item)).join("、")}是左右對稱的另一半，範圍跟著寫成同一份`.trim(), zoneNoteKind);
    if (ruled) keptRuleZone = ruled;
    const used = items.filter(item => zoneSetting(item.wall, item.key).mode === "search");
    if (used.length) {
      const item = used.at(-1);
      const allowed = zoneSetting(item.wall, item.key).allowed ?? ticked?.lists[items.indexOf(item)];
      if (allowed) {
        previousZone = {id: item.id, name: zoneWhereText(item), allowed: [...allowed]};
        zoneLastAllowed = [...allowed];
      }
      rememberMaterials(used.flatMap(item => zoneSetting(item.wall, item.key).allowed ?? []));
    }
    select([]);
  });
}
/* ───── 右邊：面板 ───── */
// 選的那一筆的構造：房間這側 → 每一層 → 原本的面。薄的（薄板、開孔板、布）畫成一條線，下面一句說是什麼。
function structureStrip(entry, backingText) {
  const spec = inputDefaults.material_form;
  const strip = el("div", "zv-layers");
  strip.append(el("div", "zv-l-room", "房間這側"));
  const thin = [];
  const layers = entry.kind === "optimizable"
    ? [...(entry.front ?? []), entry.porous, ...(entry.cavity?.initial_m ? [{kind: "air", thickness_m: entry.cavity.initial_m}] : [])]
    : fixedLayers(entry);
  for (const layer of layers) {
    const name = spec[layer.kind]?.label ?? layer.kind;
    const thick = typeof layer.thickness_m === "number" ? ` ${shownNumber(layer.thickness_m * 1000)} mm` : "";
    if (layer.kind === "porous" || layer.kind === "air") {
      const box = el("div", layer.kind === "air" ? "zv-l-air" : "zv-l-foam"); box.append(el("span", null, `${name}${thick}`)); strip.append(box);
    } else { strip.append(el("div", "zv-l-thin")); thin.push(`${name}${thick}`); }
  }
  const back = el("div", "zv-l-wall"); back.append(el("span", null, backingText)); strip.append(back);
  return [strip, ...(thin.length ? [el("div", "zv-cap", `黑線：${thin.join("、")}`)] : [])];
}
async function loadCurve(entry) {
  curves.set(entry.id, "loading");
  const {basis: _basis, placement: _placement, ...document_} = entry.curve_entry ?? entry;  // 送回材料庫原本那一筆（#1564 第 4 支）
  if (entry.kind === "construction") document_.placement = entry.placement.group;
  let result;
  try {
    const {response, data} = await reply(fetch("/api/material-curve", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(document_)}));
    result = response.ok ? data : {status: "failed", message: `畫不出曲線：${data.error ?? response.status}`};
  } catch (error) { result = {status: "failed", message: `畫不出曲線：${errorText(error)}`}; }
  if (curveVersions.get(entry.id) !== curveContent(entry)) return;  // 晚到的舊回覆：這一筆已經照新內容重算，不蓋掉
  curves.set(entry.id, result);
  if (overviewOpen && draft?.mode === "fixed" && draft.materialId === entry.id) renderZoneOverview();
  else if (overviewOpen && draft?.mode === "search" && $("zone-panel-show")?.dataset.entry === entry.id) $("zone-panel-show").replaceWith(materialShow(entry, chosenItems()));
  for (const plot of document.querySelectorAll("[data-detail-curve]")) {
    if (plot.dataset.detailCurve === entry.id) plot.replaceChildren(...curveBlock(entry, `zone-panel-curve-${entry.id}`, true));
  }
  for (const chart of document.querySelectorAll(".zv-spark[data-curve]")) {
    if (chart.dataset.curve === entry.id) renderSpark(chart, result);
  }
}
function curveBlock(entry, scope = "zone-panel", compact = false) {
  const state = cachedCurve(entry);
  if (!state) { startCurve(entry); return [el("div", "zv-cap", "計算吸音曲線中…")]; }
  if (state === "loading") return [el("div", "zv-cap", "計算吸音曲線中…")];
  if (state.status !== "drawn") return [el("div", "zv-cap", state.message ?? "這一筆畫不出吸音曲線")];
  // 大圖的寬由右欄決定（CSS 拉滿、照 viewBox 縮）：座標照右欄最窄那時候算，字就不會縮到看不清楚，也不會超出去（#2296）。
  const width = compact ? 172 : 296, height = compact ? 90 : 96;
  const left = compact ? 24 : 30, bottom = 20, top = 6, low = 20, high = 8000;
  const x = hz => left + (Math.log10(hz) - Math.log10(low)) / (Math.log10(high) - Math.log10(low)) * (width - left - 8);
  const y = value => top + (1 - value) * (height - top - bottom);
  const chart = svg("svg", {class: "zv-curve-chart", width, height, viewBox: `0 0 ${width} ${height}`});
  // 「鋼板直接貼在棉上」的構造（#1208，伺服器在曲線回覆裡給界線與字）：界線以下淡藍底，圖下面一行圖例與「為什麼」。
  const reference = state.reference_only ?? null;
  if (reference && reference.band_hz > low) {
    const band = svg("rect", {class: "zv-ref-band", x: left, y: top, width: x(Math.min(reference.band_hz, high)) - left, height: height - top - bottom});
    band.dataset.hz = String(reference.band_hz); chart.append(band);
  }
  for (const value of [0, 0.5, 1]) {
    chart.append(svg("line", {class: "zv-grid", x1: left, x2: width - 8, y1: y(value), y2: y(value)}),
      svg("text", {class: "zv-tick", x: left - 5, y: y(value) + 3.5, "text-anchor": "end"}, String(value)));
  }
  for (const hz of (compact ? [50, 250, 1000, 5000] : [50, 100, 200, 500, 1000, 2000, 5000])) {
    chart.append(svg("line", {class: "zv-grid", x1: x(hz), x2: x(hz), y1: top, y2: height - bottom}),
      svg("text", {class: "zv-tick", x: x(hz), y: height - 8, "text-anchor": "middle"}, compact || hz < 1000 ? String(hz) : `${hz / 1000}k`));
  }
  const points = state.frequencies_hz.map((hz, index) => [hz, state.absorption[index]]).filter(([hz]) => hz >= low && hz <= high);
  chart.append(svg("polyline", {class: "zv-curve", points: points.map(([hz, value]) => `${x(hz).toFixed(1)},${y(Math.min(Math.max(value, 0), 1)).toFixed(1)}`).join(" ")}));
  const preview = entry.backing === "zone_wall" && state.arrangement ? [el("div", "zv-cap", state.arrangement)] : [];
  if (!reference) return [chart, el("div", "zv-axis", "頻率（赫茲）"), ...preview];
  const note = el("div", "ref-note"); note.id = scope + "-ref-note";
  const more = fold(scope + "-ref-why", "為什麼"); more.append(el("p", null, reference.why));
  note.append(el("span", "ref-sw"), "藍底：", el("span", "ref-say", reference.sentence), more);
  return [chart, el("div", "zv-axis", "頻率（赫茲）"), ...preview, note];
}
// 材料詳情（#2296）：「指定」看選著的那一筆，「最佳化材料」看按了「詳情」的那一筆，同一種排法。
function materialShow(entry, items) {
  const walls = [...new Set(items.map(item => item.wall))], search = draft?.mode === "search";
  const show = el("div", "zv-show"); show.id = "zone-panel-show"; show.dataset.entry = entry.id;
  // 整個名字寫一次（會折行）：下拉收起來的那一格只有一行，名字長的會被截掉。
  const name = el("div", "zv-fullname", vprWords(entry.label)); name.id = "zone-panel-name"; show.append(name);
  if (candidateLayers(entry).length) {
    const behind = search ? panelBacking(items) : "", under = behind ? libraryEntry(behind) : null;
    const face = under ? backingName(under) : walls.length === 1 ? originalFace(walls[0]) : "原本的面";
    const backing = replacesZone(entry) ? (fixedSurface(entry).backing === "air" ? "空氣" : "硬牆") : null;
    const depth = entry.kind === "optimizable" ? adjustableDescription(entry, pageRange(entry)) : fixedThickness(entry);
    const head = el("h4", null, "構造 "); head.append(el("span", null, [depth, backing ? `背後是${backing}` : `貼在${face}上`].filter(Boolean).join("，")));
    show.append(head, ...structureStrip(entry, backing ?? face));
  }
  const head = el("h4", null, "吸音率 "); head.append(el("span", null, "各方向來的平均；模型算的"));
  show.append(head, ...curveBlock(entry));
  return show;
}
function shownDetail(items) {
  if (draft.mode === "fixed") return libraryEntry(draft.materialId);
  const ids = candidateIds(panelTicks(items) ?? {ids: [], count: () => 0});
  return libraryEntry(draft.detailId) ?? ids.map(libraryEntry).find(Boolean) ?? null;
}
function detailFold(items) {
  const entry = shownDetail(items);
  if (!entry) return [];
  const details = fold("zone-panel-preview", "材料詳情");
  if (draft.mode === "search") details.firstElementChild.append(el("small", null, vprWords(shortLabel(entry))));
  // 收著時不取曲線，展開才算（「指定」只有選著的那一筆，照舊先備好）。
  const fill = () => { if (!details.querySelector("#zone-panel-show")) details.append(materialShow(entry, items)); };
  if (draft.mode === "fixed" || details.open) fill();
  else details.addEventListener("toggle", () => { if (details.open) fill(); });
  return [details];
}
// 清單某一列的「詳情」：下面那一塊換成這一筆並捲到看得見；同一筆再按一次就收起來。
function toggleDetail(items, id) {
  const open = openDetails.has("zone-panel-preview") && shownDetail(items)?.id === id;
  draft.detailId = id;
  if (open) openDetails.delete("zone-panel-preview"); else openDetails.add("zone-panel-preview");
  renderZoneOverview();
  if (!open) $("zone-panel-preview")?.scrollIntoView({block: "nearest"});
  $(`zone-panel-detail-${id}`)?.focus({preventScroll: true});
}
function caseDepth(item, edited) {
  const total = totalDepth(item, edited);
  if (backingDepthUnknown(item)) return Infinity;  // 背後看不出多厚：同伺服器 front_cap 回 None，前面不給上限（由紅字擋開跑）
  return Number.isFinite(total) ? Math.max(Math.round((total - backingDepth(item)) * 1e9) / 1e9, 0) : total;  // 十進位相減，同伺服器 minus_backing
}
// 「最深」三層取最小（從原牆往房間量，含背後換上去的那一筆）；caseDepth 是扣掉背後之後前面能用的。
function totalDepth(item, edited) {
  const local = edited === undefined ? item.setting.max_depth_m : edited;
  return Math.min(local ?? Infinity, zoneDesign?.room_max_depth_m ?? Infinity, zoneDesign?.wall_max_depth_m?.[item.wall] ?? Infinity);
}
/* ───── 背後換成材料庫一筆（#1330：例如 VPR 固定當背牆，程式只調前面的層） ───── */
// 背後下拉列哪幾筆：能整塊當牆的固定材料、選中的每一面都用得到；多孔吸音不列（前面的棉本來就由程式調），
// 看不出施工多厚的也不列（backingThicknessUnknown）。
function backingEntries(walls) {
  return assignableEntries().filter(entry => fixedSurface(entry) && entry.placement.family !== "porous" && !backingThicknessUnknown(fixedSurface(entry))
    && walls.every(wall => usableHere(entry, wall)));
}
// 看不出施工多厚、當背後設了最深就算不出前面還放得下多少的那兩種（#2025 第 6 項；伺服器 zone_limits.backing_depth_unknown
// 的前兩條）：型錄表面（實測表的底構造只是補值用的 1 mm 空氣層加剛背，同 materials.library.catalog_stand_in），
// 固定阻抗（只有阻抗、沒有厚度）。薄板沒填板厚的照列：構造在，只差一格板厚，到材料設計補得回來。
const CATALOG_BASE_AIR_M = 0.001;
function backingThicknessUnknown(material) {
  if (material?.kind === "constant_impedance") return true;
  const base = material?.kind === "measured_impedance" ? material.base_assembly : null, layers = base?.layers ?? [];
  return base?.backing === "rigid" && layers.length === 1 && layers[0].kind === "air" && layers[0].thickness_m === CATALOG_BASE_AIR_M;
}
// 一區背後是哪一筆（"" 是原牆）：小框動過照小框，沒動照存的。
function zoneBacking(item) { return draft?.mode === "search" && draft.backing !== undefined ? draft.backing : zoneSetting(item.wall, item.key).backing_entry ?? ""; }
// 選中的幾區背後都一樣就回那一筆（"" 是原牆），不一樣回 undefined。
function panelBacking(items) {
  const ids = new Set(items.map(zoneBacking));
  return ids.size === 1 ? [...ids][0] : undefined;
}
// 背後換過的區程式實際會挑的固定成品（同伺服器 fixed_in_front）：畫好的候選列是伺服器判過的實際候選就照它；
// 還沒畫好照勾的清單，拿掉被同一份清單裡勾的可調材料包含的那幾款。
function fixedInFront(items, index) {
  const painted = $("zone-panel-form")?.dataset.candidates === "checked" ? $("zone-panel-form").candidateRows?.[index]?.allowed : null;
  const list = painted ?? panelTicks(items)?.lists?.[index] ?? [];
  const covered = new Set(list.flatMap(id => libraryEntry(id)?.kind === "optimizable" ? libraryEntry(id).preset_members ?? [] : []));
  return list.filter(id => id !== ZONE_NONE && libraryEntry(id)?.kind !== "optimizable" && !covered.has(id));
}
// 背後那一筆的總深（同伺服器 fixed_material_depth_m）：沒重選照方案那一區現在的材料量（材料庫那一筆存檔後改過也照存的），
// 重選了照材料庫那一筆；實測表照它的底構造量。
function backingDepth(item) {
  const layers = backingLayers(backingMaterial(item));
  return layers.reduce((sum, layer) => sum + (typeof layer.thickness_m === "number" ? layer.thickness_m : 0), 0);
}
// 背後那一筆是哪一個材料（沒換背後回 null）：沒重選照方案那一區現在的材料，重選了照材料庫那一筆。
function backingMaterial(item) {
  const id = zoneBacking(item);
  if (!id) return null;
  return id === zoneSetting(item.wall, item.key).backing_entry ? item.zone.material : fixedSurface(libraryEntry(id) ?? {});
}
// 量深度用的那幾層（同伺服器 depth_assembly）：多層構造照它的層，實測表照底構造；貼層（mounted_on_wall）量不出，不算。
function backingLayers(material) {
  return material?.kind === "assembly" ? material.layers : material?.base_assembly?.layers ?? [];
}
// 背後那一筆看不出多厚（同伺服器 zone_limits.backing_depth_unknown）：型錄表面、固定阻抗、薄板沒填板厚。這幾種前面還剩多深
// 算不出來（伺服器 front_cap 不給前面上限、由紅字擋開跑），畫面不寫「前面最多 N mm」（PR #2029 第一輪審查擋項 4：修前型錄表面
// 照 1 mm 補值層扣、固定阻抗照 0 扣，寫出「前面最多 149 mm」「前面最多 150 mm」，跟同一頁的紅字對不上）。
function backingDepthUnknown(item) {
  const material = backingMaterial(item);
  if (!material) return false;
  return backingThicknessUnknown(material) || backingLayers(material).some(layer => layer.kind === "board" && layer.thickness_m == null);
}
// 背後那一筆在標籤、剖面條裡的短名：名字第一段（「VPR 鋼板 1 mm＋…」叫 VPR）；完整名字在下拉裡。
// 背後那一筆的短名：名字的第一個詞（例如「VPR」）；第一個詞只是數字（「0.8 mm 圓孔面板」）就取到「＋」或「（」之前。
function backingName(entry) {
  const word = entry.label.split(/[ ＋（]/)[0];
  return (word && !/^[\d.]+$/.test(word) ? word : entry.label.split(/[＋（]/)[0].trim()) || entry.label;
}
function backingRow(items, walls) {
  const box = el("div", "zv-backing"); box.id = "zone-panel-backing";
  const chosen = panelBacking(items), entry = chosen ? libraryEntry(chosen) : null;
  // 這一格講白話（#2025 第 6 項）：最佳化材料前面那幾層底下要不要先墊一層固定不調的底層；不墊就直接貼原牆（原本的地板、天花）。
  const label = el("label", "zv-extra-name", "先墊固定底層（選填）"); label.htmlFor = "zone-panel-backing-pick";
  const pick = el("select", "zv-backing-pick"); pick.id = "zone-panel-backing-pick";
  if (chosen === undefined) { const mixed = el("option", null, "各區不同（不改）"); mixed.value = "*"; pick.append(mixed); }
  const faces = new Set(walls.map(originalFace));
  const own = el("option", null, `不墊，直接貼${faces.size === 1 ? [...faces][0] : "原本的面"}`); own.value = ""; pick.append(own);
  const listed = backingEntries(walls);
  if (entry && !listed.includes(entry)) listed.push(entry);
  const labels = {resonant: "共振吸音", custom: "我組的", surface: "門窗與牆面"};
  for (const family of ["custom", "resonant", "surface"]) {
    const members = listed.filter(item => (labels[item.placement.family] ? item.placement.family : "surface") === family);
    if (!members.length) continue;
    const group = el("optgroup"); group.label = labels[family];
    for (const item of members) { const option = el("option", null, vprWords(item.label)); option.value = item.id; group.append(option); }
    pick.append(group);
  }
  pick.value = chosen === undefined ? "*" : chosen;
  pick.onchange = () => {
    keepStep("backing", ["backing"]);
    draft.backing = pick.value === "*" ? undefined : pick.value; draft.notice = ""; markDraftEdited(); renderZoneOverview();
  };
  box.append(label, pick);
  if (entry) {
    const strip = el("div", "zv-layers zv-backing-strip"); strip.id = "zone-panel-backing-strip";
    const tuned = el("div", "zv-l-air"); tuned.append(el("span", null, "程式調"));
    const depth = fixedThickness(entry).replace("總厚 ", "").replace("（不含薄板）", "");
    const fixed = el("div", "zv-l-foam"); fixed.append(el("span", null, `${backingName(entry)}${depth ? " " + depth : ""}`));
    const wall = el("div", "zv-l-wall"); wall.append(el("span", null, "牆"));
    strip.append(tuned, fixed, wall);
    box.append(strip);
  }
  return box;
}
// 逐區原勾選留在設計檔。顯示與開跑取同一支伺服器判斷；晚到的回覆不能蓋過新草稿。
let candidatePreview = null;
function previewCandidates(items, raw) {
  const edited = draftDepth(items);
  if (!raw.ids.some(id => libraryEntry(id)?.preset_members?.length) && items.every(item => !Number.isFinite(caseDepth(item, edited)))) {
    candidatePreview = null;
    return {rows: raw.lists.map(allowed => ({allowed, covered: {}}))};
  }
  const ranges = plannedRanges(items, raw.lists, rangeEdits(items, raw).edits ?? new Map());
  const selections = items.map((item, index) => ({
    allowed: raw.lists[index], ranges: ranges ? ranges.get(item.id) : item.ranges,
    cap: caseDepth(item, edited)
  }));
  // 已存的清單與範圍沒有動，直接讀這一版分區檢查已經算好的覆蓋結果。
  if (zoneLimitsFresh() && zoneLimits.status === "checked" && edited === undefined && draft.backing === undefined &&
      !Object.keys(draft.ranges).length && !Object.keys(draft.ticks).length &&
      items.every((item, i) => zoneLimits.candidates?.[item.wall]?.[item.key] &&
        item.mode === "search" && item.allowed && sameList(item.allowed, raw.lists[i]))) {
    candidatePreview = null;
    return {rows: items.map(item => zoneLimits.candidates[item.wall][item.key])};
  }
  const key = JSON.stringify(selections);
  if (candidatePreview?.key !== key || candidatePreview.library !== zoneLibrary) {
    const preview = {key, library: zoneLibrary};
    candidatePreview = preview;
    api("/api/zone-candidates", "POST", selections).then(rows => { preview.rows = rows; })
      .catch(error => { preview.problem = errorText(error); })
      .finally(() => {
        if (candidatePreview !== preview || !overviewOpen || draft?.mode !== "search") return;
        const painted = $("zone-panel-form")?.candidateRows;
        // 畫著的表單還標 pending（暫定列畫出來之後又改了「最深」，換成這一次判決，displayedPending 沒跟過來）：照樣重畫，標記才換成 checked。
        const stale = $("zone-panel-form")?.dataset.candidates === "pending";
        if (preview.problem || preview.displayedPending || stale || !painted || $("zone-panel-form")?.candidateKey !== key || JSON.stringify(painted) !== JSON.stringify(preview.rows)) renderZoneOverview();
      });
  }
  return candidatePreview;
}
function coveredWhy(family) { return `上面可調的 ${shortLabel(family)} 已經包含它；只想用成品，先取消上面的 ${shortLabel(family)}`; }
// 勾旁邊那一句：第三種狀態寫貼得了的區裡幾區有；勾著、但選中的區裡有那一面貼不了的（tickedList 不會加），照實講有幾區不會加。
function someWords(id, ticks, items) {
  const all = items.length, fitting = items.filter(item => fitsHere(id, item.wall)).length;
  const unable = all - fitting;
  if (ticks.state(id) === "some") {
    const group = unable && fitting === ticks.able(id) ? `貼得了這一種的 ${fitting} 區` : `選中的 ${all} 區`;
    return [el("small", "zv-some", `${group}裡 ${ticks.count(id)} 區有；不動它，各區照目前的${unable ? `；${unable} 區那一面貼不了這一種，不會加` : ""}`)];
  }
  return ticks.state(id) === "all" && unable ? [el("small", "zv-some", `選中的 ${all} 區裡 ${unable} 區那一面貼不了這一種，不會加`)] : [];
}
// 勾著的一種可調材料底下那一列（#1199）：棉厚兩個下拉（那份材料的產品厚度）、空腔兩格（毫米；材料沒有空腔就沒有）。
// 帶出會拿到這一種的區現在用的（都一樣才帶，各區不同就空著、旁邊寫一句）。選、打字只記草稿、就地更新套用鈕（sync），不重畫。
function rangeRow(entry, items, ticks, sync) {
  const parts = rangeParts(entry);
  if (!parts.porous && !parts.cavity) return [];
  const shown = shownRange(items, ticks.lists, entry), typed = rangeDraft(entry.id), name = shortLabel(entry);
  const row = el("div", "zv-mrange"); row.id = `zone-panel-range-${entry.id}`; row.dataset.choice = entry.id;
  const edit = (part, end, text) => {
    const next = structuredClone(rangeDraft(entry.id)); next[part][end] = text;
    draft.ranges = {...draft.ranges, [entry.id]: next}; draft.rangeRefused = ""; markDraftEdited(); sync();
  };
  const cell = (part, end) => {
    const id = `zone-panel-range-${entry.id}-${part}-${end ? "high" : "low"}`, value = typed[part][end] ?? shown[part]?.texts[end] ?? "";
    const words = `${name}${RANGE_WORDS[part]}${end ? "到" : "從"}（毫米）`;
    if (part === "porous") {
      const pick = el("select", "zv-rpick"); pick.id = id; pick.setAttribute("aria-label", words);
      if (!shown.porous) { const blank = el("option", null, ""); blank.value = ""; pick.append(blank); }
      for (const metres of parts.porous) { const option = el("option", null, millimetres(metres)); option.value = String(metres); pick.append(option); }
      pick.value = value;
      pick.onchange = () => edit(part, end, pick.value);
      return pick;
    }
    const input = el("input", "zv-rbox"); input.type = "number"; input.min = "0"; input.step = "any"; input.id = id; input.setAttribute("aria-label", words);
    input.value = value;
    if (typed[part][end] != null) input.dataset.typed = "1";  // 畫的是打到一半的字：重畫後放回焦點時不整格反白（renderZoneOverview）
    input.oninput = () => edit(part, end, input.validity.badInput ? "?" : input.value);
    return input;
  };
  for (const part of ["porous", "cavity"].filter(key => parts[key])) {
    const group = el("span", "zv-rpart"); group.id = `zone-panel-range-${entry.id}-${part}`;
    group.append(el("span", "zv-rname", RANGE_WORDS[part]), "從", cell(part, 0), "到", cell(part, 1), el("span", "zv-unit", "mm"));
    if (!shown[part]) { const mixed = el("small", "zv-mixed", "各區不同；不動它，各區照目前的"); mixed.id = `${group.id}-mixed`; group.append(mixed); }
    if (!shown[part]) {
      const values = items.flatMap((item, index) => ticks.lists[index].includes(entry.id)
        ? [`${item.label.name} ${mmPair(editingRange(item, entry)[part])}`] : []);
      group.append(el("small", "zv-current-ranges", values.join("、") + " mm"));
    }
    row.append(group);
  }
  return [row];
}
// 「這一區最深」（設計檔每一區的深度上限，公尺；這裡填毫米）：選到的區目前都一樣就帶出來，不一樣就空著。
// 打字只記進草稿、就地更新套用鈕（sync），不重畫。空格子裡不放提示字（瀏覽器畫提示字的灰量不到對比），空白是什麼意思寫在底下那一行：
// 格子的值跟打開時一樣就是沒改（draftDepth），所以各區不同時空白＝各區照目前的。
// 選中的區現在貼的是「不是這一面用的」那一筆（「顯示全部材料」選的，例如前牆貼門）：照 awayWords 那一句寫出來；
// 直接取代整面的（地板本身就是木地板那一筆）是那一面本身，不寫。
function awayLines(items) {
  return items.flatMap(item => {
    const current = libraryLabel(item.zone.material, item.wall, item.key);
    if (item.zone.material.kind !== "mounted_on_wall" || !current || usableHere(current, item.wall)) return [];
    const line = el("p", "zv-away", awayWords(current, item.wall)); line.id = `zone-panel-away-${item.wall}-${item.key}`;
    return [line];
  });
}
function deepestRow(items, walls, sync) {
  const row = el("div", "zv-extra zv-deepest"); row.id = "zone-panel-deepest";
  const behind = draft.mode === "search" ? panelBacking(items) : "";
  const backing = behind ? libraryEntry(behind) : null;
  const name = el("label", "zv-extra-name", backing ? `這一區最深（含 ${backingName(backing)}）` : "這一區最深"); name.htmlFor = "zone-panel-depth";
  const input = el("input", "zv-depth"); input.type = "text"; input.inputMode = "decimal"; input.id = "zone-panel-depth";
  input.value = draft.depthText ?? shownDepth(items);
  if (draft.depthText !== null) input.dataset.typed = "1";
  if (Number.isNaN(draftDepth(items))) input.setAttribute("aria-invalid", "true");
  input.oninput = () => {
    if (draft.history.at(-1)?.kind !== "depth") keepStep("depth", ["depthText"]);  // 連著打的幾個字算一步
    draft.notice = "";
    draft.depthText = input.value;
    if (Number.isNaN(draftDepth(items))) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");
    draft.rangeRefused = "";
    markDraftEdited();
    sync();
  };
  const from = walls.length === 1 ? originalFace(walls[0]) : "原本的面";
  input.title = `從${from}往房間算，空白＝${blankDepthWords(items)}`;
  row.append(name, input, el("span", "zv-unit", "mm"));
  row.append(el("small", "mp-depth-hint", `空白＝${blankDepthWords(items)}`));  // 單位寫在格子旁邊，例子不再另寫一行（#2025）
  // 背後換過：旁邊一小字講前面那幾層最多能用多深（最深扣掉背後那一筆），打字時跟著改；最深不限就不寫。
  if (backing) {
    const room = el("span", "zv-front-room"); room.id = "zone-panel-front-room";
    const front = () => {
      // 設了最深、背後又看不出多厚：講算不出來，不寫數字（backingDepthUnknown）；最深不限照舊不寫。
      if (items.some(item => backingDepthUnknown(item) && Number.isFinite(totalDepth(item, draftDepth(items))))) {
        room.textContent = "背後厚度不明，算不出前面能放多深";
        return;
      }
      const value = Math.min(...items.map(item => caseDepth(item, draftDepth(items))));
      room.textContent = Number.isFinite(value) ? `前面最多 ${millimetres(value)} mm` : "";
    };
    front(); row.append(room);
    input.addEventListener("input", front);
  }
  input.placeholder = blankDepthWords(items);
  input.style.width = `${input.placeholder.length + 2.5}em`;
  return row;
}
// 草稿的順序獨立於各區存檔順序：跨區第一次出現的先列，剛加入的接在後面。
function candidateIds(ticks) {
  const order = new Set([...(draft.order ?? []), ...ticks.ids]);
  return [...order].filter(id => id !== ZONE_NONE && ticks.count(id));
}
function candidateName(id) {
  if (id !== ZONE_NONE) return vprWords(choiceName(id));
  const behind = draft?.mode === "search" ? panelBacking(chosenItems()) : "";
  return behind && libraryEntry(behind) ? `也可以不貼（只有 ${backingName(libraryEntry(behind))}）` : "也可以不貼";
}
function zoneNumbers(items) {
  return items.map(zoneWhereText).join("、");
}
function candidateAction(items, shown, id, operation) {
  const ticks = panelTicks(items);
  if (operation !== "remove" && referenceOnly(id)) return;
  const before = {ticks: {...draft.ticks}, removedRanges: {}, order: candidateIds(ticks),
                  expanded: draft.expanded, notice: draft.notice};
  const name = candidateName(id), only = operation === "only", add = operation !== "remove";
  // 「加到」保留草稿裡已有的；先前已拿掉的不能從存檔復活，只在可貼的區補回。
  const actions = {...draft.ticks[id]};
  items.forEach((item, index) => {
    if (!only && ownKey(shown.coveredByZone[index], id)) return;
    const previouslyCleared = ["remove", "only"].includes(actions[item.id]);
    actions[item.id] = operation === "add" && previouslyCleared ? "only" : operation;
  });
  draft.ticks = {...draft.ticks, [id]: actions};
  const cleared = only ? before.order.filter(other => other !== id) : [];
  for (const other of cleared) draft.ticks[other] = Object.fromEntries(items.map(item => [item.id, "remove"]));
  const after = panelTicks(items);
  for (const other of before.order) {
    if (!after.count(other) && Object.hasOwn(draft.ranges, other)) {
      before.removedRanges[other] = draft.ranges[other];
      delete draft.ranges[other];
    }
  }
  draft.expanded = draft.expanded.filter(other => after.count(other));
  const changed = items.filter((item, i) => !sameList(after.lists[i], ticks.lists[i]));
  const words = [];
  if (only) {
    words.push(`已只留 ${name}（${zoneNumbers(items)}）`);
    if (cleared.length) words.push("清掉 " + cleared.map(other => `${candidateName(other)}（${ticks.count(other)} 區有）`).join("、"));
    if (changed.length) words.push(`改了 ${zoneNumbers(changed)}`);
    items.forEach((item, index) => {
      if (!after.lists[index].includes(id)) {
        const who = zoneWhereText(item);
        words.push(`${who} 貼不了 ${name}，${who} ${after.lists[index].length ? "只剩「也可以不貼」" : "清單空了"}`);
      }
    });
  } else {
    words.push(`${zoneNumbers(changed)} ${add ? "加上" : "拿掉"} ${name}${add ? "" : `（${ticks.count(id)} 區有）`}`);
  }
  if (id !== ZONE_NONE) words.push("「也可以不貼」沒動");
  draft.materialFresh = add ? {id, at: performance.now()} : null;
  draft.history.push(before);
  draft.order = [...before.order.filter(other => after.count(other)), ...after.ids.filter(other => !before.order.includes(other))];
  draft.notice = words.join("；");
  draft.rangeRefused = "";
  markDraftEdited();
  renderZoneOverview();
}
// 復原的一步：清單以外的改動（最深、底層、做法、整組材料）先記下那幾格原本的值。範圍那幾格打的字不算一步，復原別的不會動到它。
function keepStep(kind, keys) {
  const fields = Object.fromEntries([...keys, "notice"].map(key => [key, structuredClone(draft[key])]));
  draft.history.push({kind, fields});
}
// 一次退一步；沒有步可退、但還有沒套用的（只改了範圍那幾格），就整份回到還沒改之前。
function undoDraft() {
  const step = draft.history.pop();
  if (!step) {
    const {query, favorites, recent, candidatesOnly, materialFilters, materialMore, detailId, expanded} = draft, start = startingDraft();
    draftRevision++; draftTouched = false;
    draft = start && {...start, query, favorites, recent, candidatesOnly, materialFilters, materialMore, detailId, expanded};
  } else {
    markDraftEdited();
    if (step.fields) Object.assign(draft, step.fields);
    else {
      const {removedRanges, ...before} = step;
      for (const id of Object.keys(draft.ranges)) if (!before.order.includes(id)) delete draft.ranges[id];
      Object.assign(draft.ranges, removedRanges);
      Object.assign(draft, before);
    }
    draft.rangeRefused = "";
    draft.materialFresh = null;
  }
  renderZoneOverview();
  ($("zone-panel-undo") ?? $("zone-panel"))?.focus({preventScroll: true});
}
// 動作列上面那一行講改了什麼（勾材料那幾種有自己更細的一句 draft.notice，其他照實際差別寫）。
function pendingWords(items) {
  const words = [], labels = {search: ZONE_MODE_WORDS.search, fixed: "指定", keep_original: "初始材質"};
  const sameMode = items.every(item => zoneMethodMode(item.method) === draft.mode);
  if (!sameMode) words.push(`做法改成${labels[draft.mode]}`);
  if (draft.mode === "fixed" && draft.materialId) words.push(`材料選 ${vprWords(libraryEntry(draft.materialId)?.label ?? draft.materialId)}`);
  if (draft.mode === "search") {
    if (draft.backing !== undefined && items.some(item => (zoneSetting(item.wall, item.key).backing_entry ?? "") !== draft.backing)) {
      const entry = libraryEntry(draft.backing); words.push(entry ? `先墊 ${backingName(entry)}` : "不墊底層");
    }
    const ticks = panelTicks(items);
    if (ticks && sameMode && items.some((item, index) => !sameList(ownList(item), ticks.lists[index]))) words.push("清單改了");
    if (ticks && !openingLockedSingle(items)) { const edits = rangeEdits(items, ticks); if (edits.problem || edits.edits?.size) words.push("可調範圍改了"); }
  }
  const depth = draft.mode === "keep_original" ? undefined : draftDepth(items);
  if (depth !== undefined) words.push(Number.isNaN(depth) ? "最深還沒填對" : depth === null ? "最深改成不限" : `最深改成 ${millimetres(depth)} mm`);
  return words.join("、") || "右欄有改動";
}
function replacesZone(entry) {
  return entry.kind === "construction" ? entry.backing !== "zone_wall" :
    ["surface_itself", "door_window", "ceiling_build"].includes(entry.placement.group);
}
function fixedDescription(entry) {
  if (replacesZone(entry)) return "整塊換掉這一區";
  return `照產品原樣，${fixedThickness(entry)}`;
}
function mmPair(pair) { return pair.map(millimetres).join("–"); }
function parameterRows(entry, pairs) {
  const parts = rangeParts(entry);
  // 棉前面給程式調的每一格一行（#1564 第 4 支）：分區頁不收窄它們，照材料庫的範圍寫。
  const front = (entry.front_tuned ?? []).map(item => {
    const row = el("div", "zv-parameter");
    row.append(el("span", null, item.label), " ", el("span", null, `${item.range_m.map(millimetres).join("–")} mm`));
    return row;
  });
  return [...front, ...["porous", "cavity"].map(part => {
    const name = part === "porous" ? (entry.source_kind === "tunable_layers" ? "背襯厚" : "棉厚") : "背後空腔";
    const metres = part === "porous" ? entry.porous.thickness_m : entry.cavity?.initial_m;
    const value = parts[part] ? (pairs[part] ? mmPair(pairs[part]) + " mm" : "各區不同")
      : metres ? millimetres(metres) + " mm 不調" : "沒有（直接貼牆）";
    const row = el("div", "zv-parameter");
    row.append(el("span", null, name), " ", el("span", null, value));
    return row;
  })];
}
function thicknessBounds(entry, pairs) {
  const parts = rangeParts(entry);
  const porous = parts.porous ? pairs.porous : [entry.porous.thickness_m, entry.porous.thickness_m];
  const cavity = parts.cavity ? pairs.cavity : [entry.cavity?.initial_m ?? 0, entry.cavity?.initial_m ?? 0];
  if (!porous || !cavity) return null;
  return porous.map((value, index) => value + cavity[index] + (entry.front_depth_m?.[index] ?? 0));  // 棉前面的層也算（#1564）
}
function adjustableDescription(entry, pairs, zoneLimit = Infinity) {
  const adjustable = rangeParts(entry), parts = [];
  const bounds = thicknessBounds(entry, pairs);
  const limited = bounds && zoneLimit >= bounds[0] - 1e-9 && zoneLimit < bounds[1] - 1e-9;
  const room = limited ? Math.max(0, zoneLimit - bounds[0]) : Infinity;
  if (adjustable.porous && pairs.porous) {
    const [low, high] = pairs.porous;
    const choices = adjustable.porous.filter(value => low <= value && value <= high && value - low <= room + 1e-9);
    const name = entry.source_kind === "tunable_layers" ? "背襯厚" : "棉厚";
    if (choices.length) parts.push(`${name} ${choices.map(millimetres).join("／")} mm`);
  }
  if (adjustable.cavity && pairs.cavity) {
    const [low, high] = pairs.cavity;
    parts.push(`空腔 ${mmPair([low, Math.min(high, low + room)])} mm`);
  }
  if (entry.front_tuned?.length) parts.push(...entry.front_tuned.map(part => `${part.label} ${mmPair(part.range_m)} mm`));
  if (parts.length) return `${limited ? `可以在這一區的 ${millimetres(zoneLimit)} mm 內調：` : ""}${parts.join("、")}`;
  return Object.values(adjustable).some(Boolean) ? "可調範圍各區不同" : "厚度與空腔照材料設定";
}
function describeRange(line, items, ticks, entry) {
  const shown = shownRange(items, ticks.lists, entry), page = pageRange(entry), parts = rangeParts(entry);
  let narrowed = false;
  const pairs = {};
  for (const part of ["porous", "cavity"].filter(key => parts[key])) {
    const pair = draftPair(entry, part, shown[part]).pair ?? shown[part]?.values;
    pairs[part] = pair;
    narrowed ||= pair ? !samePair(pair, page[part]) : items.some((item, i) => ticks.lists[i].includes(entry.id) && !samePair(editingRange(item, entry)[part], page[part]));
  }
  const edited = draftDepth(items);
  const selecting = items.filter((item, i) => ticks.lists[i].includes(entry.id));
  const applicable = selecting.length ? selecting : items.filter(item => fitsHere(entry.id, item.wall));
  const zoneCaps = applicable.map(item => caseDepth(item, edited));
  const mixed = new Set(zoneCaps).size > 1;
  const zoneLimit = Math.min(...zoneCaps);
  if (!selecting.length) Object.assign(pairs, page);
  const limit = Math.min(zoneLimit, entry.max_total_depth_m ?? Infinity);
  let cap = "";
  if (!mixed && applicable.length && applicable.every(item => {
    const own = editingRange(item, entry);
    const thick = parts.porous ? (pairs.porous ?? own.porous)[1] : entry.porous.thickness_m;
    const cavity = parts.cavity ? (pairs.cavity ?? own.cavity)[1] : (entry.cavity?.initial_m ?? 0);
    return limit < thick + cavity + (entry.front_depth_m?.[1] ?? 0) - 1e-9;
  })) {
    const source = limit === zoneLimit ? (items.length === 1 ? "這一區最深" : "這幾區最深") : "材料本身";
    cap = `${entry.cavity?.initial_m ? "兩個加起來" : "總厚"}最多 ${millimetres(limit)} mm（${source}）`;
  }
  const summary = line.closest(".zv-candidate,.zv-available")?.querySelector(".zv-material > .zv-description");
  if (summary) summary.firstChild.textContent = adjustableDescription(entry, pairs,
    items.length === 1 && limit === zoneLimit ? zoneLimit : Infinity);
  line.replaceChildren(...parameterRows(entry, pairs));
  if (cap) line.append(el("div", null, cap));
  if (narrowed) line.append(el("strong", "zv-narrow", "改窄了"));
  const axis = mixed ? el("div", "zv-depth-axis", "最深各區不同") : depthAxis(thicknessBounds(entry, pairs), limit);
  if (mixed) axis.classList.add("zv-zone-caps");
  if (mixed) applicable.forEach((item, i) => {
    axis.append(el("span", null, `${zoneWhereText(item)}：${Number.isFinite(zoneCaps[i]) ? millimetres(zoneCaps[i]) + " mm" : "不限"}`));
  });
  if (line.nextElementSibling?.matches(".zv-depth-axis")) line.nextElementSibling.remove();
  if (axis) line.after(axis);
}
function depthAxis(bounds, limit = Infinity) {
  if (!bounds) return null;
  const low = bounds[0] * 1000, high = Math.min(bounds[1], limit) * 1000;
  if (!(high >= low)) return null;
  const end = Math.max(500, Math.ceil(bounds[1] * 10) * 100);
  const axis = el("div", "zv-depth-axis");
  const rail = el("span", "zv-depth-track"), band = el("i");
  band.style.left = (100 * low / end) + "%";
  band.style.width = (100 * (high - low) / end) + "%";
  rail.append(band);
  const rowDepth = mmPair([bounds[0], high / 1000]);
  axis.append("0", rail, end + " mm", el("span", null, "總厚 " + rowDepth + " mm"));
  axis.setAttribute("aria-label", "總厚 " + rowDepth + " mm");
  return axis;
}
function fixedThickness(entry) {
  const layers = fixedLayers(entry);
  const depth = layers.reduce((sum, layer) => sum + (layer.thickness_m ?? 0), 0);
  if (!depth) return "厚度未提供";
  const unknown = layers.some(layer => layer.kind === "board" && layer.thickness_m == null);
  return `總厚 ${millimetres(depth)} mm${unknown ? "（不含薄板）" : ""}`;
}
// 一筆材料自己的層序。沒有分層資料就留空，不能從材料名稱猜厚度。
function candidateLayers(entry) {
  return entry.kind === "optimizable"
    ? [...(entry.front ?? []), entry.porous, ...(entry.cavity?.initial_m ? [{kind: "air", thickness_m: entry.cavity.initial_m}] : [])]
    : fixedLayers(entry);
}
function candidateCutaway(entry) {
  const strip = el("span", "zv-cutaway");
  strip.setAttribute("aria-hidden", "true");
  for (const layer of candidateLayers(entry)) strip.append(el("i", `zv-slab ${layer.kind}`));
  return strip;
}
function pickerSection(entry) {
  const figure = el("figure", "mp-section");
  const layers = candidateLayers(entry);
  if (layers.length) figure.append(candidateCutaway(entry));
  const names = layers.map(layer => {
    const label = inputDefaults.material_form[layer.kind]?.label ?? layer.kind;
    return layer.thickness_m == null ? label : `${label} ${millimetres(layer.thickness_m)} mm`;
  });
  figure.append(el("figcaption", null, names.length ? `剖面（房間側往牆）：${names.join("＋")}` : "未提供剖面資料"));
  return figure;
}
function candidateRestriction(entry, covered, listed) {
  if (!entry) return "材料庫找不到這一筆";
  if (entry.backing === "zone_wall") return "背後要接這一區的原牆，不能整塊當候選";
  if (referenceOnly(entry.id)) return listed ? zoneReference.listed_why : zoneReference.search_why;
  return covered ? coveredWhy(covered) : "";
}
function restrictedReason(node, entry, listed) {
  const reason = candidateRestriction(entry, null, listed);
  if (!reason) return false;
  if (referenceOnly(entry.id)) node.dataset.reference = listed ? "listed" : "off";
  node.append(el("small", "zv-covered-why", reason));
  return true;
}
function materialRow({entry, name, description, role, state, id, activate}) {
  const row = button("zv-material", "", id, activate);
  row.value = entry?.id ?? "";
  row.dataset.materialName = name;
  if (entry) row.dataset.entryKind = entry.kind;
  row.setAttribute("role", role);
  row.setAttribute("aria-checked", state);
  const mark = el("span", "zv-mark");
  mark.setAttribute("aria-hidden", "true");
  const text = el("span", "zv-material-text");
  text.append(el("strong", null, name));
  // 可調的與固定成品排在同一份清單（#2296）：每一列自己寫是哪一種。「指定」那一頁全是固定成品，不寫。
  if (entry && role === "checkbox") {
    const tuned = entry.kind === "optimizable" && (Object.values(rangeParts(entry)).some(Boolean) || entry.front_tuned?.length);
    text.append(" ", el("span", tuned ? "zv-kind" : "zv-kind fixed", tuned ? "調厚度" : "固定規格"));
  }
  row.append(mark);
  if (entry) row.append(candidateCutaway(entry));
  row.append(text);
  if (description) row.append(el("small", "zv-description", description));
  if (entry) {
    const chart = svg("svg", {class: "zv-spark", viewBox: "0 0 72 26", "aria-hidden": true});
    chart.dataset.curve = entry.id;
    renderSpark(chart, cachedCurve(entry));
    row.append(chart);
  }
  return row;
}

function renderSpark(chart, state) {
  if (state?.status !== "drawn") return;
  const points = state.frequencies_hz.flatMap((hz, i) => hz < 20 || hz > 8000 ? [] :
    [`${1 + 70 * Math.log(hz / 20) / Math.log(400)},${25 - 24 * Math.min(1, Math.max(0, state.absorption[i]))}`]);
  chart.replaceChildren(svg("polyline", {points: points.join(" "), fill: "none", stroke: "currentColor", "stroke-width": 1.6}));
}
// 縮圖依序取，讓套用與存檔有連線可用。
const pendingSparks = new Set();
let drawingSpark = false;
async function drawPendingSparks() {
  if (drawingSpark) return;
  drawingSpark = true;
  try {
    for (const chart of pendingSparks) {
      pendingSparks.delete(chart);
      if (!chart.isConnected) continue;
      visibleCurves.unobserve(chart);
      const entry = libraryEntry(chart.dataset.curve);
      if (!entry) continue;
      if (cachedCurve(entry) !== undefined) renderSpark(chart, cachedCurve(entry));
      else await startCurve(entry);
    }
  } finally { drawingSpark = false; }
}
const visibleCurves = new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) {
    if (isIntersecting && target.isConnected) pendingSparks.add(target);
    else pendingSparks.delete(target);
  }
  void drawPendingSparks();
});

// 搜尋、構造與快捷篩選只重畫清單，整個右欄留在原位。
function watchPickerSparks(container) {
  for (const chart of container.querySelectorAll(".zv-spark[data-curve]:not(:has(polyline))")) {
    if (chart.closest("[data-picker-first-batch]")) {
      // 先補齊預設列出的第一批；「再顯示」的額外列仍在捲到時才取。
      pendingSparks.add(chart);
    } else visibleCurves.observe(chart);
  }
  void drawPendingSparks();
}
function unwatchPickerSparks(container) {
  for (const chart of container.querySelectorAll(".zv-spark[data-curve]")) {
    pendingSparks.delete(chart);
    visibleCurves.unobserve(chart);
  }
}

function pickerOptions(row, optionId, entry) {
  const options = fold(optionId, entry ? "›" : "選項");
  if (entry) options.firstElementChild.setAttribute("aria-label", "展開細節");
  options.classList.add("zv-row-options");
  // 滑到「選項」可直接選動作；點一下固定展開，觸控和鍵盤仍可直接開關。
  const toggle = options.firstElementChild;
  // 只把使用者點開的明細帶過重畫。滑入的暫時預覽不能變成「本來已開」，
  // 否則候選回覆剛好重畫後，第一下點擊反而會把明細收掉。
  options.ontoggle = null;
  toggle.onpointerenter = event => {
    if (event.pointerType === "mouse") options.open = true;
  };
  options.addEventListener("click", event => {
    if (toggle.contains(event.target)) {
      if (!event.detail || !options.open || openDetails.has(options.id)) return;
      event.preventDefault();  // 固定滑入的預覽，保留展開。
    }
    openDetails.add(options.id);
  }, true);
  row.onpointerleave = () => {
    if (!openDetails.has(options.id) && !options.contains(document.activeElement)) options.open = false;
  };
  row.append(options);
  return options;
}
function pickerDetails(options, entry) {
  const id = entry.id, toggle = options.firstElementChild;
  const plot = el("div", "zv-detail-curve");
  const figs = el("div", "mp-figures");
  figs.append(pickerSection(entry), plot);
  toggle.after(figs);
  const link = el("a", "zv-link", "看完整資料");
  link.href = "/materials?show=" + encodeURIComponent(id); link.target = "_blank"; link.rel = "noopener";
  options.append(link);
  // 大曲線只在展開時取；縮圖與明細共用同一份吸音資料。
  const showCurve = () => {
    if (plot.dataset.detailCurve) return;
    plot.dataset.detailCurve = entry.id;
    plot.replaceChildren(...curveBlock(entry, `zone-panel-curve-${id}`, true));
  };
  toggle.addEventListener("click", () => { if (!options.open) showCurve(); });
  options.addEventListener("toggle", () => { if (options.open) showCurve(); });
  if (options.open) showCurve();
}

// 選了好幾區時，哪幾區有這一筆（實心）、哪幾區沒有（虛線）。
function zoneDots(id, items, ticks) {
  const dots = el("div", "zv-dots");
  items.forEach((item, index) => {
    if (!fitsHere(id, item.wall)) return;
    const has = ticks.lists[index].includes(id), dot = numberBadge(item.label);
    dot.classList.add(has ? "has" : "absent");
    dot.title = `${zoneWhereText(item)}：${has ? "有" : "沒有"}`;
    dot.setAttribute("aria-label", dot.title); dots.append(dot);
  });
  dots.append(...someWords(id, ticks, items));
  return dots;
}
// 「也可以不貼」只有一格勾選，不放「×」也不放選單（#2296）；選中的區有的允許、有的不允許時，底下平放哪幾區有，跟兩顆一次改齊的鈕。
function noneZones(items, ticks) {
  const count = ticks.count(ZONE_NONE);
  if (ticks.state(ZONE_NONE) !== "some") return [];
  const box = el("div", "zv-none-zones"), actions = el("div", "zv-candidate-actions"); box.id = `zone-panel-options-${ZONE_NONE}`;
  actions.append(button("zv-mini", `加到 ${ticks.able(ZONE_NONE) - count} 區`, `zone-panel-addto-${ZONE_NONE}`, () => candidateAction(items, ticks, ZONE_NONE, "add")),
    button("zv-mini", `從 ${count} 區拿掉`, `zone-panel-remove-${ZONE_NONE}`, () => candidateAction(items, ticks, ZONE_NONE, "remove")));
  box.append(zoneDots(ZONE_NONE, items, ticks), actions);
  return [box];
}

function candidateRow(id, items, ticks, members, sync, tooDeep, covering, pendingMembers) {
  const entry = libraryEntry(id), none = id === ZONE_NONE, name = candidateName(id);
  const count = ticks.count(id), state = ticks.state(id);
  const listed = count || none;
  const row = el("div", listed ? "zv-candidate" : "zv-available");
  if (listed) row.id = none ? "zone-panel-none-row" : `zone-panel-row-${id}`;
  if (count) row.dataset.choice = id;
  if (listed) row.dataset.kind = entry?.kind ?? (none ? "none" : "missing");
  row.dataset.state = state;
  const check = materialRow({entry, name, role: "checkbox", state: state === "some" ? "mixed" : String(!!count),
    id: `zone-panel-pick-${id}`, activate: null,
    description: entry?.kind === "optimizable" ? adjustableDescription(entry, pageRange(entry)) :
      entry ? fixedDescription(entry) : none ? "" : "材料庫找不到，照原樣留著，開跑時伺服器會點名"});
  if (state === "some") check.querySelector(".zv-material-text").append(el("span", "zv-owned", `${count} 區已有`));
  const removeOnly = count && !none && candidateRestriction(entry, covering, true);
  if (removeOnly) check.dataset.removeOnly = "";
  check.onclick = () => {
    candidateAction(items, ticks, id, state === "all" || removeOnly ? "remove" : "add");
    $(check.id)?.focus({preventScroll: true});
  };
  row.append(check);
  if (none) {
    row.append(...noneZones(items, ticks));
    return row;
  }
  if (entry) {
    const detail = button("zv-link zv-detail", "詳情", `zone-panel-detail-${id}`, () => toggleDetail(items, id));
    detail.setAttribute("aria-label", `詳情：${name}`);
    detail.setAttribute("aria-controls", "zone-panel-preview");
    detail.setAttribute("aria-expanded", String(openDetails.has("zone-panel-preview") && shownDetail(items)?.id === id));
    row.append(window.materialPreferences.star(entry), detail);
  }
  if (tooDeep?.length) {
    row.classList.add("mp-too-deep");
    for (const {item, cap, needed} of tooDeep) {
      const who = items.length > 1 ? zoneWhereText(item) + "：" : "";
      const total = entry.kind === "optimizable" ? "最淺排法" : "總厚";
      const inheritedCap = Math.min(zoneDesign?.room_max_depth_m ?? Infinity, zoneDesign?.wall_max_depth_m?.[item.wall] ?? Infinity);
      const depth = Math.ceil(Math.round(needed * 1e9) / 1e6);
      const recovery = inheritedCap < needed ? "牆面或全室的最深也要一起調整。" : "";
      row.append(el("small", "mp-warning", `${who}${total} ${millimetres(needed)} mm，比最深 ${millimetres(cap)} mm 多 ${millimetres(needed - cap)} mm，這次不參與。勾選留著；最深改到 ${depth} mm 以上就會回來。${recovery}`));
    }
  }
  const options = pickerOptions(row, `zone-panel-options-${id}`, entry);
  // 現成尺寸收在「›」裡（#2296）：每一列少一行，一打開看得到更多筆。
  if (members.length) {
    const details = fold(`zone-panel-members-${id}`, `查看 ${members.length} 種現成尺寸`);
    details.className = "zv-members";
    const included = members.filter(member => ticks.coveredByZone.some(perZone => perZone[member.id] === id)).length;
    if (included) details.append(el("small", "zv-member-depth", `目前範圍含 ${included} 款`));
    for (const member of members) {
      const item = el("div", "zv-member"); item.dataset.member = member.id;
      const active = panelTicks(items).count(member.id);
      const covered = ticks.coveredByZone.some(perZone => perZone[member.id] === id);
      const pick = button("zv-link", active ? "✓" : "＋", `zone-member-pick-${member.id}`,
        () => candidateAction(items, ticks, member.id, active ? "remove" : "add"));
      pick.setAttribute("aria-label", `${active ? "拿掉" : "加入"} ${member.label}`);
      pick.disabled = pendingMembers?.has(member.id) || covered || !pickerFits(member, [...new Set(items.map(item => item.wall))], ticks);
      item.append(pick, el("span", null, vprWords(member.label)), el("span", "zv-member-depth", fixedThickness(member)));
      if (covered) item.append(el("small", null, "已包含在可調材料"));
      details.append(item);
    }
    options.append(details);
  }
  if (count) {
    const remove = button("zv-remove", "×", `zone-panel-remove-${id}`, () => candidateAction(items, ticks, id, "remove"));
    remove.setAttribute("aria-label", `拿掉 ${name}`); options.append(remove);
  }
  const restricted = entry && restrictedReason(count ? row : check, entry, Boolean(count));
  if (covering) {
    row.append(el("small", "zv-covered-why", coveredWhy(covering)));
    if (!count) check.disabled = true;
  }
  if (!count && restricted) check.disabled = true;
  if (entry?.kind === "optimizable") {
    const line = el("div", "zv-description zv-range");
    options.append(line);
    line.dataset.rangeEntry = entry.id;
    describeRange(line, items, ticks, entry);
  } else if (entry) {
    const thickness = fixedLayers(entry).reduce((sum, layer) => sum + (layer.thickness_m ?? 0), 0);
    if (thickness) options.append(depthAxis([thickness, thickness]));
    options.append(el("div", "zv-cap", fixedDescription(entry)));
  }
  if (entry) pickerDetails(options, entry);
  if (!listed) return row;
  if (items.length > 1) options.append(zoneDots(id, items, ticks));
  const actions = el("div", "zv-candidate-actions");
  const missing = ticks.able(id) - ticks.count(id);
  if (missing && !restricted) actions.append(button("zv-mini", `加到 ${missing} 區`,
    `zone-panel-addto-${id}`, () => candidateAction(items, ticks, id, "add")));
  if (entry?.kind === "optimizable" && Object.values(rangeParts(entry)).some(Boolean)) {
    const open = draft.expanded.includes(id);
    const toggle = button("zv-link", "調整這一區的範圍", `zone-panel-range-toggle-${id}`, () => {
      draft.expanded = open ? draft.expanded.filter(other => other !== id) : [...draft.expanded, id];
      renderZoneOverview();
    });
    toggle.setAttribute("aria-expanded", String(open)); actions.append(toggle);
  }
  if (entry && !restricted && items.some(item => fitsHere(id, item.wall))) actions.append(button("zv-mini", "清掉其他候選", `zone-panel-only-${id}`,
    () => candidateAction(items, ticks, id, "only")));
  options.append(actions);
  if (entry?.kind === "optimizable" && draft.expanded.includes(id)) {
    const fields = rangeRow(entry, items, ticks, sync);
    if (items.length > 1) row.append(el("small", null, `填了，${ticks.count(id)} 區都改成這個`));
    options.append(...fields);
  }
  if (entry?.kind === "construction" && !restricted && catalogKind(entry) !== "fixed") {
    const layers = fold(`zone-panel-layers-${id}`, "看每一層");
    layers.append(el("p", null, "每一層現在還不能調，之後的版本會開"));
    for (const layer of fixedLayers(entry)) {
      const depth = layer.thickness_m == null ? "厚度未提供" : `${millimetres(layer.thickness_m)} mm`;
      layers.append(el("div", null, `${inputDefaults.material_form[layer.kind]?.label ?? layer.kind} · ${depth}`));
    }
    options.append(layers);
  }
  return row;
}
function pickerFits(entry, walls, ticks) {
  return walls.every(wall => usableHere(entry, wall)) ||
    ((ticks.count(entry.id) || Object.hasOwn(draft.ticks, entry.id)) && walls.some(wall => usableHere(entry, wall)));
}
function startingListNotes(items, walls, ticks, covered) {
  const groups = new Map();
  for (const [index, item] of items.entries()) {
    const id = item.construction?.id ?? item.entry?.id;
    if (item.mode === "search" || zoneMethodMode(item.method) !== "fixed" || ticks.lists[index].includes(id)) continue;
    const entry = libraryEntry(id);
    let why = candidateRestriction(entry, covered.get(id), false);
    if (!why && !usableHere(entry, item.wall)) {
      why = `${zoneFaceNaturalName(item.wall)}那一面貼不了這一筆`;
    } else if (!why && !pickerFits(entry, walls, ticks)) {
      const names = walls.filter(wall => !usableHere(entry, wall)).map(zoneFaceNaturalName);
      why = `選中的另一面（${names.join("、")}）貼不了這一筆`;
    }
    const message = `原本指定材料的 ${vprWords(pastedWords(item))} 沒放進清單，${why || "要用可勾選這筆材料"}`;
    if (!groups.has(message)) groups.set(message, []);
    groups.get(message).push(item);
  }
  return [...groups].map(([message, zones]) => el("p", "zv-start-note", `${zoneNumbers(zones)} ${message}`));
}
function rememberMaterials(ids) {
  const real = [...new Set(ids.filter(id => id !== ZONE_NONE && libraryEntry(id)))];
  if (real.length) window.materialPreferences.request({action: "recent", ids: real})
    .catch(error => zoneNote(error.message, "notice"));
}

function groupSnapshot(items, raw) {
  if (!raw?.lists[0]?.length) return {problem: "先勾選要存的材料"};
  const result = rangeEdits(items, raw);
  if (result.problem) return result;
  const planned = plannedRanges(items, raw.lists, result.edits);
  const groups = items.map((item, index) => {
    const allowed = raw.lists[index], ranges = {};
    for (const id of allowed) {
      const entry = libraryEntry(id);
      if (entry?.kind !== "optimizable") continue;
      const base = pageRange(entry);
      const stored = ownKey(planned ? planned.get(item.id) : (draft.groupRanges ?? item.ranges), id);
      const cavity = stored?.cavity_m ?? base.cavity;
      Object.defineProperty(ranges, id, {value: {porous_m: stored?.porous_m ?? base.porous,
        ...(cavity ? {cavity_m: cavity} : {})}, enumerable: true});
    }
    return {allowed, ranges};
  });
  const group = groups[0];
  if (groups.some(other => !sameList(other.allowed, group.allowed) ||
      Object.keys(group.ranges).some(id => JSON.stringify(group.ranges[id]) !== JSON.stringify(other.ranges[id])))) {
    return {problem: "選中的區材料或範圍不同，請選一區再存成材料組"};
  }
  return {group};
}

function saveMaterialGroup(items, raw) {
  const {group, problem} = groupSnapshot(items, raw);
  if (problem) { zoneNote(problem, "notice"); return; }
  const dialog = el("dialog", "mp-save-dialog");
  dialog.setAttribute("aria-label", "存成我的材料組");
  const form = el("form");
  const input = el("input");
  input.id = "material-group-name"; input.required = true; input.maxLength = 80;
  input.value = draft.groupName ?? "";
  const label = el("label", null, "材料組名稱"); label.htmlFor = input.id;
  const note = el("p"); note.setAttribute("role", "status");
  const save = button("zv-btn", "儲存材料組", "material-group-save", null); save.type = "submit";
  const update = () => {
    note.textContent = Object.hasOwn(window.materialPreferences.current().groups, input.value.trim())
      ? "會更新同名材料組，已套用的區保持各自的設定。" : "";
  };
  input.oninput = update; update();
  form.append(label, input, note, save, button("zv-btn", "取消", "material-group-cancel", () => dialog.close()));
  form.onsubmit = async event => {
    event.preventDefault();
    const name = input.value.trim();
    if (!name) { note.textContent = "請輸入材料組名稱"; return; }
    save.disabled = true;
    try {
      await window.materialPreferences.request({action: "group", name, group});
      dialog.close();
    } catch (error) {
      note.textContent = error.message;
      save.disabled = false;
    }
  };
  dialog.onclose = () => dialog.remove();
  dialog.append(form); document.body.append(dialog); dialog.showModal(); input.focus();
}

function useMaterialGroup(items, raw, name, group) {
  // 勾選會從各區原來的清單重算，換組時仍要處理前一組已經拿掉的代號。
  const ids = [...new Set([...raw.ids, ...items.flatMap(ownList), ...group.allowed])];
  const unavailable = new Set();
  const before = candidateIds(raw);
  keepStep("group", ["ticks", "groupName", "groupRanges", "order", "ranges", "expanded"]);
  draft.history.at(-1).order = before;
  draft.ticks = Object.fromEntries(ids.map(id => [id, Object.fromEntries(items.map(item => {
    const wanted = group.allowed.includes(id);
    const available = fitsHere(id, item.wall) && !referenceOnly(id);
    if (wanted && !available) unavailable.add(id);
    return [item.id, wanted && available ? "only" : "remove"];
  }))]));
  draft.groupName = name;
  draft.groupRanges = structuredClone(group.ranges);
  draft.order = [...group.allowed];
  draft.ranges = {}; draft.expanded = []; draft.rangeRefused = ""; draft.materialFresh = null;
  draft.materialFilters = {}; draft.materialMore = {};
  draft.query = ""; draft.favorites = draft.recent = draft.candidatesOnly = false;
  draft.notice = `已帶入「${name}」` + (unavailable.size ? `；這裡用不到：${[...unavailable].map(candidateName).join("、")}` : "");
  draft.tellAnyway = unavailable.size ? draft.notice : "";  // 有用不到的：就算清單剛好沒變，也照樣講
  markDraftEdited(); renderZoneOverview();
}

function fixedOnlyActions(items, ticks, chooseFixed) {
  const box = el("div", "mp-fixed-only");
  box.append(el("strong", null, "只選固定成品，程式無法開始最佳化"),
    el("p", null, "程式要從可以調整的材料或不貼開始。"));
  box.append(button("zv-btn", "加入可以調整的材料", "zone-panel-add-adjustable", () => {
    draft.query = ""; draft.favorites = draft.recent = draft.candidatesOnly = false;
    draft.materialFilters = {}; draft.materialMore = {list: true};
    renderZoneOverview();
    const row = $("zone-material-list")?.querySelector(".zv-material[data-entry-kind=optimizable]:enabled");
    row?.scrollIntoView({block: "center"}); row?.focus({preventScroll: true});
  }), button("zv-btn", "也允許不貼", "zone-panel-allow-empty", () => candidateAction(items, ticks, ZONE_NONE, "add")),
  button("zv-btn", "改成指定材料", "zone-panel-change-fixed", () => chooseFixed(candidateIds(ticks).length === 1 ? candidateIds(ticks)[0] : "")));
  return box;
}

// 清單底下那一格折疊（#2296）：不常動的都收在這裡。已經墊了底層就寫在折疊的標題上，收著也看得到。
function moreSettings(items, parts) {
  const behind = draft.mode === "search" ? panelBacking(items) : "", entry = behind ? libraryEntry(behind) : null;
  const more = fold("zone-panel-more", "更多設定");
  const names = draft.mode === "search" ? [entry ? `已墊 ${backingName(entry)}` : behind === undefined ? "各區底層不同" : "先墊固定底層", "我的材料組", "組一個新的"] : ["組一個新的"];
  more.firstElementChild.append(el("small", null, `（${names.join("・")}）`));
  more.append(...parts, button("zv-build", "＋ 組一個新的", "zone-panel-build", openMaterialBuilder));
  return more;
}
function materialGroupRow(items, raw) {
  const row = el("div", "zv-group-row"), {groups} = window.materialPreferences.current();
  const pick = el("select"); pick.id = "zone-panel-group"; pick.setAttribute("aria-label", "我的材料組");
  pick.append(new Option("我的材料組：選一組套用", ""), ...Object.keys(groups).map(name => new Option(name, name)));
  pick.onchange = () => { const name = pick.value; if (name) useMaterialGroup(items, raw, name, groups[name]); };
  const save = button("zv-btn zv-save-group", "存成我的材料組", "zone-panel-save-group", () => saveMaterialGroup(items, raw));
  save.disabled = raw.lists.every(list => !list.length);
  row.append(pick, save);
  return row;
}

function searchForm(items, walls, sync, chooseFixed) {
  const raw = panelTicks(items);
  if (!raw) {
    const unknown = el("p", "zv-list-hint", "程式從全部可調材料與「不貼」裡選（材料庫沒讀全，列不出是哪幾種）");
    unknown.id = "zone-panel-search-from";
    return [depthBlock(deepestRow(items, walls, sync), depthRuler(items)), unknown, moreSettings(items, [backingRow(items, walls)])];
  }
  const form = el("section", "zv-form");
  const preview = previewCandidates(items, raw);
  // 已勾選的全都不可能是家族成員時，候選數和清單已經確定。可先操作這些列，
  // 其餘可能被家族涵蓋的款式等逐區判決回來再列，避免讀取舊方案時短暫顯示成空清單。
  const pendingMembers = new Set(preview.rows ? [] : raw.ids.flatMap(id => libraryEntry(id)?.preset_members ?? []));

  form.id = "zone-panel-form";
  if (!preview.rows) preview.displayedPending = true;
  // 先照勾選畫暫定列讓人可以先操作，伺服器逐區判決回來會再畫一次；這個標記講現在畫的是哪一版（考卷讀列之前等它變 checked）。
  form.dataset.candidates = preview.rows ? "checked" : "pending";
  const selections = preview.rows ?? raw.lists.map(allowed => ({allowed, covered: {}}));
  form.candidateRows = selections; form.candidateKey = preview.key;
  const perZone = selections.map(row => row.covered);
  const ticks = ticksForLists(items, selections.map(row => row.allowed), perZone);
  // 完整材料表仍可編輯原勾選（包括超深項的範圍），只看候選才照可搜尋的清單列。
  const editable = ticksForLists(items, raw.lists.map((list, i) => list.filter(id => !ownKey(perZone[i], id))), perZone);
  const covered = new Map();
  for (const row of selections) for (const [id, family] of Object.entries(row.covered)) {
    if (items.every((item, i) => (!fitsHere(id, item.wall) && !raw.lists[i].includes(id)) || perZone[i][id]))
      covered.set(id, libraryEntry(family));
  }
  const list = el("div"); list.id = "zone-panel-list";
  const ids = candidateIds(ticks);
  const count = ids.length + Number(Boolean(ticks.count(ZONE_NONE)));
  const tooDeep = new Map();
  items.forEach((item, index) => {
    const cap = totalDepth(item, draftDepth(items));
    const back = backingDepth(item);
    for (const [id, required] of Object.entries(selections[index].too_deep ?? {})) {
      if (!tooDeep.has(id)) tooDeep.set(id, []);
      tooDeep.get(id).push({item, cap, needed: required + back});
    }
  });
  const notes = [];
  if (preview.problem) {
    notes.push(el("p", "zv-list-hint", preview.problem),
      button("zv-link", "重試", "zone-candidates-retry", () => { candidatePreview = null; renderZoneOverview(); }));
  }
  const unavailable = ids.filter(id => !libraryEntry(id)).map(id => candidateRow(id, items, ticks, [], sync));
  if (!libraryEntries("optimizable").some(entry => pickerFits(entry, walls, ticks))) {
    form.append(el("p", "zv-form-note", "這裡沒有可調的材料：程式只能從「不貼」開始，可以再勾固定成品讓它比"));
  }
  const catalog = zoneLibrary ?? [];
  const nested = new Set(catalog.flatMap(entry =>
    entry.kind === "optimizable" && !draft.candidatesOnly && pickerFits(entry, walls, editable) ? entry.preset_members ?? [] : []));
  const browse = entry => !pendingMembers.has(entry.id) && !covered.has(entry.id) &&
    (editable.count(entry.id) || (pickerFits(entry, walls, editable) && (entry.kind === "optimizable" || fixedCandidate(entry))));
  const makeRow = entry => {
    const members = (entry.preset_members ?? []).map(libraryEntry).filter(Boolean);
    const shown = covered.has(entry.id) && raw.count(entry.id) ? raw : editable;
    const row = candidateRow(entry.id, items, shown, members, sync, tooDeep.get(entry.id), covered.get(entry.id), pendingMembers);
    if (pendingMembers.has(entry.id)) {
      row.querySelector(".zv-material").disabled = true;
      row.append(el("small", "zv-covered-why", "正在核對可調材料包含哪些尺寸"));
    }
    if (!editable.count(entry.id) && !pickerFits(entry, walls, editable)) {
      row.querySelector(".zv-material").disabled = true;
      row.append(el("small", "mp-warning", "選中的面有一面貼不了這一筆"));
    }
    return row;
  };
  const previous = items.length === 1 && previousList(items[0]) && !draft.groupRanges ? previousZone.name : "";
  if (raw.lists.some(allowedProblem)) notes.push(fixedOnlyActions(items, editable, chooseFixed));
  notes.push(...startingListNotes(items, walls, ticks, covered));
  const onlyCandidates = button("", `只看候選 ${count}`, "zone-panel-candidates-only", () => {
    draft.candidatesOnly = !draft.candidatesOnly;
    renderZoneOverview();
    $("zone-panel-candidates-only")?.focus({preventScroll: true});
  });
  onlyCandidates.setAttribute("aria-pressed", String(Boolean(draft.candidatesOnly)));
  const picker = window.zoneMaterialPicker.build({
    catalog, ids: candidateIds(raw), wall: walls.length === 1 ? walls[0] : null, notes,
    firstRow: !draft.candidatesOnly || ticks.count(ZONE_NONE) ? candidateRow(ZONE_NONE, items, editable, [], sync) : null,
    usable: preview.rows ? candidateIds(ticks).length : null, tooDeep, state: draft,
    callbacks: {
      previous, browse, nested, watch: watchPickerSparks, unwatch: unwatchPickerSparks, usable: id => ticks.count(id),
      selectable: entry => !pendingMembers.has(entry.id) && pickerFits(entry, walls, editable) &&
        !candidateRestriction(entry, covered.get(entry.id), false),
      row: makeRow, name: candidateName, remove: id => candidateAction(items, raw, id, "remove"),
      onlyCandidates,
    },
  });
  list.append(picker);
  list.append(...unavailable);
  const counts = el("small", null, ticks.ids.some(id => ticks.state(id) === "some")
    ? `選中的 ${items.length} 區清單不一樣：沒動的勾，各區照目前的。每一區各自最佳化。`
    : `程式從下面勾的 ${pickableChoices(ticks.ids).length} 種裡選，每一區各自最佳化。`);
  counts.id = "zone-panel-search-from";
  const info = fold("zone-panel-candidate-info", "候選明細");
  const scope = el("span", null, items.length > 1 ? "範圍只改這幾區，不改材料頁" : "範圍只改這一區，不改材料頁");
  scope.id = "zone-panel-range-note";
  const link = el("a", "zv-link", "材料頁 ▸");
  link.id = "zone-panel-materials"; link.href = "/materials"; link.target = "_blank"; link.rel = "noopener";
  scope.append(link);
  const omitted = catalog.filter(entry => !ticks.count(entry.id) && !pickerFits(entry, walls, ticks)).length;
  info.append(counts, scope, el("small", "zv-picker-foot", `${walls.length === 1 ? "只能貼在別面的" : "選中的面有一面貼不了的"} ${omitted} 筆不列`));
  // 由上而下（#2296）：這一塊能做多厚、挑材料（找、篩、已選、清單）、不常動的折疊、材料詳情。
  form.append(depthBlock(deepestRow(items, walls, sync), depthRuler(items)), list);
  appendFixedCandidateNote(form, info, ticks.ids);
  form.append(moreSettings(items, [backingRow(items, walls), materialGroupRow(items, raw), info]), ...detailFold(items));
  return [form];
}
function depthBlock(...parts) {
  const box = el("section", "zv-depth-block"); box.setAttribute("aria-label", "深度設定"); box.append(...parts);
  return box;
}
// 抽屜放在分區頁外，限制與曲線重畫時保留設計器正在編輯的草稿。
function openMaterialBuilder() {
  if ($("zone-builder")) return;
  const items = chosenItems(), mode = draft.mode, generation = zoneDesignGeneration;
  const revision = draftRevision;
  const ids = selected.join(",");
  const label = zoneNumbers(items);
  const query = new URLSearchParams({embed: "zones", zones: ids, depth: $("zone-panel-depth")?.value ?? "",
    mode, label, placement: items.every(item => item.wall === "floor") ? "floor" : items.every(item => item.wall === "ceiling") ? "ceiling_build" : "wall"});
  const dialog = el("dialog"); dialog.id = "zone-builder"; dialog.setAttribute("aria-label", "組一個新的材料");
  const bar = el("div", "zv-drawer-head");
  const status = el("span", null, label); status.setAttribute("role", "status");
  const frame = el("iframe"); frame.title = "材料設計器"; frame.src = "/materials/designer?" + query;
  // refused：這一筆加不進來是材料本身的關係（種類、能貼哪一面），再讀一次材料庫也一樣；關抽屜時不再重讀、不掛「重試」（agy N5）。
  let savedId = null, loading = false, refused = false;
  const stillHere = () => revision === draftRevision && generation === zoneDesignGeneration && selected.join(",") === ids && draft?.mode === mode;
  const refresh = async () => {
    if (loading || !stillHere()) return;
    loading = true;
    const read = ++libraryRead;
    try {
      const state = await fetchZoneLibrary();
      if (generation !== zoneDesignGeneration || read !== libraryRead) { if (dialog.open) dialog.close(); return; }
      if (state.problem) throw new Error(state.problem);
      applyZoneLibrary(state);
      renderZoneOverview();  // 材料庫補齊後，重新算目前各區的預設候選。
      if (!stillHere()) { if (dialog.open) dialog.close(); return; }
      const currentItems = chosenItems();
      const entry = libraryEntry(savedId);
      if (!entry) throw new Error("材料庫沒有這一筆");
      if (mode === "search") {
        if (!currentItems.every(item => fitsHere(savedId, item.wall)) || referenceOnly(savedId)) { refused = true; throw new Error("這筆材料不能加入所選區的候選"); }
        draft.query = "";
        candidateAction(currentItems, panelTicks(currentItems), savedId, "add");
      } else {
        if (!assignableEntries().includes(entry)) { refused = true; throw new Error("這筆材料只能最佳化材料"); }
        keepStep("material", ["mode", "materialId", "modeChanged", "materialChanged"]);
        draft.modeChanged = true; draft.materialChanged = true; draft.materialId = savedId; if (draft.fixedPicker) draft.fixedPicker.query = ""; markDraftEdited();
        renderZoneOverview();
      }
      if (dialog.open) dialog.close();
    } catch (error) {
      const message = `已存入材料庫，尚未加入：${errorText(error)}`;
      if (dialog.open) status.textContent = message;
      else if (stillHere()) { draft.libraryRetry = {message, refresh}; renderZoneOverview(); }
    } finally { loading = false; }
  };
  const closeDrawer = () => {
    if (loading || frame.contentWindow?.designerSaving?.()) return;
    if (savedId) { dialog.close(); if (!refused) void refresh(); return; }
    if (!frame.contentWindow?.hasUnsavedDraft?.()) { dialog.close(); return; }
    bar.hidden = true; confirm.hidden = false; frame.inert = true; resume.focus();
  };
  frame.addEventListener("load", () => {
    frame.contentDocument?.addEventListener("keydown", event => {
      if (event.key === "Escape") { event.preventDefault(); if (!event.isComposing) closeDrawer(); }
    });
  });
  const close = button("zv-btn", "關閉", "zone-builder-close", closeDrawer);
  const confirm = el("div", "zv-drawer-head"); confirm.hidden = true;
  const resume = button("zv-btn", "繼續組", "zone-builder-resume", () => {
    confirm.hidden = true; bar.hidden = false; frame.inert = false; close.focus();
  });
  confirm.append(el("strong", null, "放棄這個新構造？"), resume,
    button("zv-btn", "放棄", "zone-builder-discard", () => dialog.close()));
  bar.append(status, close);
  dialog.append(bar, confirm, frame);
  document.body.append(dialog);
  dialog.addEventListener("cancel", event => {
    event.preventDefault();
    if (!confirm.hidden) resume.click(); else closeDrawer();
  });
  const receive = event => {
    if (event.origin !== location.origin || event.source !== frame.contentWindow ||
        event.data?.type !== "aosr-material-saved" || typeof event.data.id !== "string" || savedId) return;
    savedId = event.data.id;
    frame.inert = true;
    void refresh();
  };
  window.addEventListener("message", receive);
  dialog.addEventListener("close", () => {
    window.removeEventListener("message", receive);
    dialog.remove();
    $("zone-panel-build")?.focus({preventScroll: true});
  }, {once: true});
  dialog.showModal();
}

function nowMark(items, mode) {
  const here = items.filter(item => zoneMethodMode(item.method) === mode);
  if (!here.length) return [];
  const tag = el("span", "zv-now-tag", "目前"); tag.id = `zone-panel-now-${mode}`; tag.textContent = "目前" + ZONE_MODE_WORDS[mode]; tag.dataset.zones = here.map(item => item.id).join(" ");
  const what = el("span", "zv-now-what");
  if (here.length < items.length) what.append(zonesBrief(here));
  else if (mode === "fixed") what.append(new Set(here.map(item => item.method)).size === 1 ? vprWords(pastedWords(here[0])) : "各區貼的不一樣");
  const line = el("div", "zv-now"); line.append(tag, what);
  return [line];
}
function fixedForm(items, walls, canKeepMaterial, ruleMaterial, sameHere, sync, choose) {
  const state = draft.fixedPicker ??= {};
  // 鎖著的門窗（#2010）：只列可拆的做法（厚窗簾／厚門簾、活動板／門面貼板），名字照做法叫。
  const locked = openingLockedSingle(items);
  const catalog = locked ? openingFixedCatalog(locked)
    : assignableEntries().filter(entry => walls.every(wall => usableHere(entry, wall)) || entry.id === draft.materialId);
  const option = entry => materialRow({
    entry,
    name: entry ? (locked ? openingChoiceName(locked, entry, vprWords) : vprWords(entry.label) + (entry.id === ruleMaterial && !sameHere ? "（＝其他牆面）" : "")) : "照現在貼的，不換",
    description: entry && fixedDescription(entry),
    role: "radio", state: String(draft.materialId === (entry?.id ?? "")),
    id: `zone-panel-material-${entry?.id ?? ""}`, activate: () => choose("fixed", entry?.id ?? ""),
  });
  const picker = window.zoneMaterialPicker.build({
    catalog, ids: draft.materialId ? [draft.materialId] : [], single: true, state, wall: walls.length === 1 ? walls[0] : null,
    savedFixedId: startingDraft()?.materialId,
    firstRow: canKeepMaterial ? option(null) : null,
    callbacks: {
      name: candidateName, remove: () => choose("fixed"), watch: watchPickerSparks, unwatch: unwatchPickerSparks,
      row: entry => {
        const row = el("div", "mp-fixed-row");
        row.append(option(entry), window.materialPreferences.star(entry));
        pickerDetails(pickerOptions(row, `zone-panel-fixed-options-${entry.id}`, entry), entry);
        return row;
      },
    },
  });
  const form = el("section", "zv-form");
  form.append(depthBlock(deepestRow(items, walls, sync)), ...awayLines(items), picker, ...(locked ? [] : [moreSettings(items, [])]), ...detailFold(items));
  return form;
}
// 「照現況算一次」會拿這一區的什麼去算：讀方案裡這一區真的材料（送出去的就是它），不看做法。
function materialNow(item) {
  const behind = zoneSetting(item.wall, item.key).backing_entry, back = behind ? `，背後 ${vprWords(libraryEntry(behind)?.label ?? behind)}` : "";
  if (item.pasted || (!behind && (["picked", "unknown"].includes(item.construction?.state) || item.setting.replaced_entry))) return vprWords(pastedWords(item)) + (item.pasted ? back : "");
  return item.special ? vprWords(item.entry?.label ?? item.special) : back ? `背後 ${vprWords(libraryEntry(behind)?.label ?? behind)}，前面未貼` : `${originalFace(item.wall)}，未貼`;
}
// 照小框現在點的套用之後會用什麼；材料不會變（指定材料還沒選哪一種）回 null。交給最佳化的區套用時會先把貼上去的拆掉
// （引擎開跑不收「牆上已經貼了一層」的搜尋區），所以從指定改回最佳化材料照寫套用後是原牆，不說成不變。
function materialAfter(item) {
  if (draft?.mode === "fixed") return draft.materialId ? vprWords(libraryEntry(draft.materialId)?.label ?? draft.materialId) : null;
  if (draft?.mode !== "search" && draft?.mode !== "keep_original") return null;
  const behind = draft.mode === "search" ? draft.backing ?? zoneSetting(item.wall, item.key).backing_entry : "";
  if (behind) return `背後 ${vprWords(libraryEntry(behind)?.label ?? behind)}，前面未貼`;
  if (item.opening) return `原本的${item.special ?? "門窗"}`;
  // 貼上去的拆掉就是背後那一面；整塊換掉過、看不出原牆的，要套用時伺服器才查得出來，不先講。
  return item.pasted || !(["picked", "unknown"].includes(item.construction?.state) || item.setting.replaced_entry) ? `${originalFace(item.wall)}，未貼` : `${originalFace(item.wall)}（套用時才查得到）`;
}
function materialLine(items) {
  const after = hasPendingDraft() ? items.map(materialAfter) : [], changes = after.length && after.every(Boolean);
  const words = [...new Set(changes ? after : items.map(materialNow))];
  if (words.length > 1) return changes ? "套用後直接算一次，會用每一區套用後的材料" : "直接算一次，會用每一區目前的材料";
  return `${changes ? "套用後直接算一次會用" : "直接算一次會用目前材料"}：${words[0]}`;
}
// 厚度尺（zone_depth_ruler.js）：上限與每一種材料能到多厚只讀判決那一份；小框改過還沒套用就不拿舊的數字畫。
function depthRuler(items) {
  const edited = hasPendingDraft();
  return window.zoneDepthRuler.draw(items.map(({wall, key, setting}) => window.zoneDepthRuler.read({verdict: zoneLimits, fresh: zoneLimitsFresh(), wall, zone: key, edited,
    asked: [setting.max_depth_m, zoneDesign?.wall_max_depth_m?.[wall], zoneDesign?.room_max_depth_m].some(Number.isFinite)})), fitWords);
}
function panelCard() {
  const items = chosenItems(), rule = view.inferred.rule;
  const card = el("div", "zv-edit"); card.id = "zone-panel";
  card.dataset.zones = selected.join(" "); card.tabIndex = -1;
  const walls = [...new Set(items.map(item => item.wall))];
  // 選到的都在同一面牆：剛好是那一面整面（兩區以上）就只寫一行，一區一行的收在摺疊裡；不是整面就給一條「改選整面」。
  const face = walls.length === 1 && view.roles && WALL_ORDER.some(role => view.roles[role] === walls[0]) ? wholeFace(walls[0]) : [];
  const isWhole = face.length > 1 && face.length === items.length && face.every(id => selected.includes(id));
  card.dataset.mode = draft?.mode ?? "";
  const header = el("div", "zv-panel-head");
  const top = el("div", "zv-ehead"), title = el("h2");
  const automatic = items.filter(item => followed.includes(item.id));
  title.append(zonesBrief(items.filter(item => !followed.includes(item.id))));
  if (isWhole) title.append(" 整面");
  if (automatic.length) {
    const partners = el("small");
    partners.append("＋", zonesBrief(automatic), " 跟著選");
    title.append(partners);
  }
  if (items.length === 1 && items[0].box) {
    const [a0, a1, b0, b1] = items[0].box;
    const dims = el("small", "mp-zone-size", `寬 ${shownMetres(a1 - a0, 2)} × ${items[0].wall === "floor" || items[0].wall === "ceiling" ? "深" : "高"} ${shownMetres(b1 - b0, 2)} m`);
    dims.setAttribute("aria-hidden", "true"); title.append(dims);
  }
  top.append(button("zv-link", "不選", "zone-panel-clear", () => select([])), title);
  const modesBar = el("div", "zv-modes");
  // 門窗那一區（#2010）：標題底下一條鎖的狀態與解鎖／重新鎖回；鎖著時下面只列可拆的做法（zone_opening_panel.js）。
  const openingOne = openingSingle(items), lockedOne = openingLockedSingle(items);
  // 標題底下一列（#2296）：改選整面、選區明細（逐一不選）、「目前…」狀態字；底下不再放第二份選區明細。
  const status = el("div", "zv-now-row");
  // 按下去跟牆圖上的「選整面」同一條路（Astra M6）：等限制檢查回來、認出設計器做的窗之後才算整面，不拿畫右欄那一刻的清單。
  if (face.length > 1 && !isWhole) status.append(button("zv-link", `改選整面（${face.length} 區）`, "zone-panel-whole", () => pickWholeFace(walls[0])));
  if (items.length > 1) {
    const each = fold("zone-panel-zones", isWhole ? "整面選區" : "選區明細"), chips = el("div", "zv-chips");
    for (const item of items) {
      const chip = el("div", "zv-chip"), drop = button("zv-link zv-x", "✕", `zone-panel-drop-${item.wall}-${item.key}`, () => toggleSelected(item.id));
      chip.dataset.zone = item.id; drop.setAttribute("aria-label", `不選 ${zoneWhereText(item)}`); drop.title = "不選這區";
      chip.append(zoneWhere(item), drop);
      chips.append(chip);
    }
    each.append(chips);
    status.append(each);
  }
  const nowLine = el("p", "zv-panel-now", materialLine(items)); nowLine.id = "zone-panel-uses";
  top.append(status);
  header.append(top, nowLine, ...(openingOne ? [openingPanel.lockBar(openingOne)] : []), modesBar);
  const content = el("div", "zv-panel-body");
  // 斜牆分區的散射（#2026 第三棒）：沒自帶就照那一側側牆（伺服器排好的一句，不顯示產品預設冒充）。同一句的幾區併一行。
  const scattering = mergedZoneLines(items.filter(item => isCornerFace(item.wall))
    .map(item => [zoneWhereText(item), cornerScatteringWords(item.wall, item.key)]).filter(([, words]) => words));
  if (scattering.length) {
    const line = el("p", "zv-corner-scattering", scattering.length === 1 && items.length === 1 ? cornerScatteringWords(items[0].wall, items[0].key) : scattering.join("；"));
    line.id = "zone-panel-scattering";
    status.append(line);
  }
  const modes = ["fixed", "keep_original", "search"];
  const counts = modes.map(mode => items.filter(item => zoneMethodMode(item.method) === mode).length);
  if (counts.filter(Boolean).length > 1) {
    const labels = ["指定材料", KEEP_WORDS, ZONE_MODE_WORDS.search];
    status.append(el("p", "zv-method-counts", "現在：" + counts.flatMap((count, index) => count ? [`${count} 區${labels[index]}`] : []).join("、")));
  }
  card.append(header, content);
  const ruled = new Set(ruleZones(view.faces, view.roles).map(item => item.id));
  const sameAs = rule && items.every(item => ruled.has(item.id)) ? rule.mode : null;
  const canKeepMaterial = !lockedOne && items.every(item => item.pasted || zoneMethodMode(item.method) === "fixed");
  const choose = (mode, materialId = "") => {
    if (draft?.fixedPicker && draft.mode !== mode) draft.fixedPicker.query = "";
    if (draft) keepStep("mode", ["mode", "materialId", "modeChanged", "materialChanged"]);
    draft = {...untouched(), ...draft, notice: "", query: draft?.mode === mode ? draft.query : "", mode, materialId, modeChanged: true, materialChanged: Boolean(materialId), rangeRefused: ""};
    markDraftEdited();
    renderZoneOverview();
  };
  // 套用鈕與它上面那一句「為什麼不能套用」：在小框裡打字（最深那一格）時就地更新這兩樣，不重畫整頁（重畫會換掉正在打的那一格）。
  const applyWords = items.length === 1 ? `套用到 ${items[0].label.name}` : `套用到 ${items.length} 區`;
  const apply = button("zv-btn zv-main-btn", applyWords, "zone-panel-apply", () => action(applyDraft));
  const problem = el("p", "zv-problem zv-panel-problem"); problem.id = "zone-panel-problem"; problem.setAttribute("role", "alert");
  // 指定材料還沒點一筆：套用按不下去，旁邊中性的一句（不是紅字，也不是綠色的完成）。
  const pickFirst = el("span", "zv-apply-why", "請先選一種材料"); pickFirst.id = "zone-panel-apply-why";
  // 還沒套用只講這一行（#2296）：改了什麼、一顆「復原」；沒有改動就收起來。按住不讓換區的那一句也講在同一行。
  const unapplied = el("div", "zv-unapplied"); unapplied.id = "zone-panel-status";
  const said = el("span", "zv-unapplied-words"); said.setAttribute("role", "status");
  const hold = el("p", "zv-hold", "這裡改的還沒套用，先按套用或取消，再選別區。"); hold.id = "zone-panel-hold"; hold.setAttribute("role", "alert");
  const sync = () => {
    const why = draftProblem(items);
    const ticks = draft?.mode === "search" && !lockedOne && panelTicks(items);
    if (ticks && content.isConnected && !why) {
      const preview = previewCandidates(items, ticks);
      if (preview.rows && JSON.stringify(preview.rows) !== JSON.stringify(content.querySelector("#zone-panel-form")?.candidateRows)) {
        renderZoneOverview(); return;
      }
    }
    if (ticks) for (const line of content.querySelectorAll("[data-range-entry]")) {
      describeRange(line, items, ticks, libraryEntry(line.dataset.rangeEntry));
    }
    problem.textContent = why; problem.hidden = !why;
    apply.disabled = !draft || (draft.mode === "fixed" && !draft.materialId && !canKeepMaterial) || Boolean(why);
    pickFirst.hidden = !(draft?.mode === "fixed" && !draft.materialId && !canKeepMaterial);
    nowLine.textContent = materialLine(items);
    const pending = hasPendingDraft(), retry = draft?.libraryRetry, notice = draftTouched && draft?.notice ? draft.notice : "";
    hold.hidden = !(holding && pending);
    const words = !hold.hidden ? "" : retry ? retry.message : notice || (pending ? pendingWords(items) : "");
    said.id = !retry && notice ? "zone-panel-notice" : "zone-panel-pending";
    if (said.textContent !== words) said.textContent = words;
    unapplied.replaceChildren(...(words ? [...(pending && !retry ? [el("strong", null, "還沒套用")] : []), said] : []), hold,
      ...(retry ? [button("zv-link", "重試", "zone-library-retry", retry.refresh)] : []),
      ...(pending ? [button("zv-link", "復原", "zone-panel-undo", undoDraft)] : []));
    unapplied.hidden = !pending && !retry && !(notice && draft.tellAnyway === notice);
    content.querySelector(".zr")?.replaceWith(depthRuler(items));
    if (content.isConnected) $("zone-result")?.replaceWith(resultBar(apply.disabled));
  };
  // 三種做法依右欄顯示順序排列。
  const optionRows = {};
  let fixedPane;
  for (const [mode, label] of [["keep_original", "初始材質"], ["fixed", "指定"], ["search", ZONE_MODE_WORDS.search]]) {
    const row = el("label", mode === "keep_original" ? "zv-segment zv-keep" : "zv-segment"); row.id = `zone-panel-option-${mode}`;
    const radio = el("input"); radio.type = "radio"; radio.name = "zone-panel-mode"; radio.id = `zone-panel-mode-${mode}`; radio.checked = draft?.mode === mode;
    // 點「指定材料」而規則本身就是指定材料：先放規則那一筆（選它＝跟其他牆面一樣），要別的再換。
    radio.onchange = () => choose(mode, mode === "fixed" ? (draft?.mode === "fixed" ? draft.materialId : (sameAs === "fixed" ? ruleMethod()?.materialId ?? "" : "")) : "");
    const words = el("span", "zv-opt-words", label);
    const ruleMaterial = sameAs === "fixed" ? ruleMethod()?.materialId ?? null : null;
    // 下拉停在「照現在貼的，不換」而選到的本來就都跟著規則，也算同一筆（規則貼的不是材料庫裡的成品時只有這條路）。
    const keepsRule = Boolean(rule) && draft?.materialId === "" && items.every(item => item.method === rule.key);
    // 最佳化材料也要連清單都跟規則同一份才算：選中的區套用後的清單（照自己的清單加減）有一區跟規則的不一樣就不標。
    const ruleList = sameAs === "search" ? rule.zones[0].allowed : null;
    // 還沒點任何一項（混選時 draft 是 null）也照「現在按最佳化材料、清單不動」逐區試算，不直接當一樣（#1468 分區 P3 #1203-a）。
    const tried = ruleList ? items.map(item => tickedList(item, draft?.ticks ?? {})) : [];
    const listsAsRule = !ruleList || tried.some(list => !list) || tried.every(list => sameList(list, ruleList));
    const sameHere = sameAs === mode && listsAsRule && (mode !== "fixed" || draft?.mode !== "fixed" || (ruleMaterial !== null && draft.materialId === ruleMaterial) || keepsRule);
    if (sameHere && mode !== "keep_original") { const same = el("span", "zv-same", "＝其他牆面"); same.id = "zone-panel-same"; same.dataset.mode = mode; status.append(same); }
    row.append(radio, words);
    optionRows[mode] = row;
    // 幾種做法混在一起時上面已經有一句「現在：…」，哪幾區是哪一種收在選區明細裡，頂部不重複佔好幾行。
    for (const mark of nowMark(items, mode)) (counts.filter(Boolean).length > 1 ? status.querySelector("#zone-panel-zones") : status).append(mark);
    if (draft?.mode !== mode) continue;
    if (mode === "fixed") fixedPane = fixedForm(items, walls, canKeepMaterial, ruleMaterial, sameHere, sync, choose);
    if (mode === "search" && draft?.mode === "search") {
      content.append(...(lockedOne ? [openingPanel.searchForm(lockedOne, sync)] : searchForm(items, walls, sync, id => choose("fixed", id))));
    }
  }
  // 已套用的做法放在指定材料的草稿前，切換做法後仍看得到目前設定。
  if (fixedPane) content.append(fixedPane);
  modesBar.append(optionRows.search, optionRows.fixed, optionRows.keep_original);
  if (draft?.mode === "keep_original") content.append(el("p", "zv-form-note", "維持原本的面，不另外貼材料。"));
  if (draft && draft.mode === null) content.append(depthBlock(deepestRow(items, walls, sync)));
  status.hidden = !status.childElementCount;
  const foot = el("div", "zv-editfoot");
  sync();
  foot.append(problem, unapplied, apply, button("zv-btn", "取消", "zone-panel-cancel", () => select([])), pickFirst);
  card.append(foot);
  return card;
}

function listName(id) { return id === ZONE_NONE ? "也可以不貼（初始材質）" : vprWords(choiceName(id)); }
// 一段範圍寫成毫米：兩端一樣寫一個數。
function spanWords(pair) { return pair[0] === pair[1] ? millimetres(pair[0]) : `${millimetres(pair[0])}～${millimetres(pair[1])}`; }
// 「棉 50～100 mm、空腔 0～150 mm」：材料沒有空腔就只寫棉。
function rangeWords(range) { return [`棉 ${spanWords(range.porous)} mm`, ...(range.cavity ? [`空腔 ${spanWords(range.cavity)} mm`] : [])].join("、"); }
function zoneRangeDescription(setting, entry, who = "這一區") {
  return `${who}自己的範圍：${rangeWords(ownRange(setting, entry))}（材料頁是${rangeWords(pageRange(entry))}）`;
}
window.zoneRangeDescription = zoneRangeDescription;
/* ───── 右欄「現在貼的」（#2103）：照貼法、照牆面兩種排法，跟圖互相點亮 ───── */
const KIND_WORDS = {search: "最佳化材料", fixed: "指定", still: "初始材質", opening: "門窗", unknown: "待確認"};
const PICTURES = ["zone-map", "zone-face-map", "zone-3d"];
// 圖上照 linked 點亮：那幾區照常、其他變淡；沒有就全部放開。3D 自己轉過、重畫過也叫這一支。
function lightZones() {
  for (const picture of PICTURES.map($).filter(Boolean)) {
    picture.classList.toggle("zv-linking", Boolean(linked));
    for (const part of picture.querySelectorAll("[data-zone]")) {
      const wall = part.closest("[data-wall]")?.dataset.wall;
      part.classList.toggle("zv-lit", Boolean(linked?.includes(`${wall}/${part.dataset.zone}`)));
    }
  }
}
function linkZones(ids) {
  linked = ids;
  if ($("zone-3d")) window.zone3d.reveal([...new Set((ids ?? []).map(id => id.split("/")[0]))]);
  lightZones();
}
// 清單一列：滑過、鍵盤走到就點亮它那幾區；wall 有給（面名那一列）時小俯視圖那一行也換成那一面的數字。
function linkRow(row, ids, wall = null) {
  for (const [type, on] of [["pointerenter", true], ["pointerleave", false], ["focus", true], ["blur", false]]) {
    row.addEventListener(type, () => { linkZones(on ? ids : null); if (wall) hoverFace(wall, on); });
  }
}
// 圖上滑過一區：清單那一列亮，看不到就只捲清單自己。
function lightRow(id, on) {
  const slot = $("zone-slot");
  if (!slot) return;
  for (const row of slot.querySelectorAll(":is(.zv-method-row,.zv-zone-row,.zv-opening-row)")) {
    const mine = on && row.dataset.zones.split(" ").includes(id);
    row.classList.toggle("zv-hot", mine);
    if (!mine) continue;
    const box = row.getBoundingClientRect(), frame = slot.getBoundingClientRect();
    if (box.top < frame.top) slot.scrollTop -= frame.top - box.top; else if (box.bottom > frame.bottom) slot.scrollTop += box.bottom - frame.bottom;
  }
}
// 哪幾區寫成一行：整面都在裡面就寫那一面。
function whereWords(zones) {
  const line = el("b", "zv-where");
  byFace(zones).forEach((part, index) => {
    if (index) line.append("、");
    if (part.whole && part.zones.length > 2) line.append(`${zoneFaceName(part.wall)}整面`);
    else line.append(...part.zones.flatMap((item, at) => [...(at ? ["、"] : []), numberBadge(item.label)]));
  });
  line.title = zoneNumbers(zones);
  return line;
}
// 照貼法的一列：樣子、哪幾區、幾區、一句說明；點了整組選起來。
function methodRow({kind, zones, note, id}) {
  const ids = zones.map(item => item.id), row = button("zv-method-row", "", id, async () => { await pick(ids); $("zone-panel")?.focus({preventScroll: true}); });
  row.dataset.zones = ids.join(" "); row.dataset.kind = kind;
  const small = el("small", "zv-group-choices"); small.id = `${id}-note`; small.append(...note);
  row.append(window.zoneFrame.swatch(kind), whereWords(zones), el("span", "zv-row-count", `${ids.length} 區`), small);
  linkRow(row, ids);
  return row;
}
// 一組最佳化材料：候選哪幾種、最深多少；清單有問題、用不了的構造寫在底下紅字。
function searchGroupRow({group, index, zones}) {
  const prefix = index ? `zone-group-${index + 1}` : "zone-group", first = group.zones[0], ids = zones.map(item => item.id);
  const box = el("div", "zv-search-group"); box.id = prefix; box.dataset.zones = ids.join(" "); box.dataset.count = String(ids.length);
  const allowed = (first.allowed ?? []).filter(id => group.zones.some(zone => zone.effectiveAllowed?.includes(id)));
  const choices = [...allowed.filter(id => id !== ZONE_NONE), ...allowed.filter(id => id === ZONE_NONE)].map(id => {
    const entry = libraryEntry(id), choice = el("span", null, id === ZONE_NONE ? "可不貼" : entry ? vprWords(shortLabel(entry)) : id);
    choice.dataset.choice = id; choice.title = listName(id);
    if (ownKey(first.ranges, id) && entry?.kind === "optimizable") { choice.dataset.ranged = "true"; choice.title += `：${zoneRangeDescription(first, entry, ids.length > 1 ? "這幾區" : "這一區")}`; }
    // 清單裡本來有、程式不會挑的那一種（#1208）：名字後面接為什麼，另起一行，不混在會挑的那幾種裡。
    if (referenceOnly(id)) { choice.append("："); restrictedReason(choice, entry, true); }
    return choice;
  });
  const listed = choices.filter(choice => choice.dataset.reference);
  const note = choices.filter(choice => !choice.dataset.reference).flatMap((choice, at) => at ? ["、", choice] : [choice]);
  if (!first.allowed?.length) note.push("程式從全部可調材料與「不貼」裡選（材料庫沒讀全，列不出是哪幾種）");
  const depth = shownDepth(zones), narrowed = Object.keys(first.ranges ?? {}).filter(id => {
    const entry = libraryEntry(id);
    return entry?.kind === "optimizable" && Object.keys(rangeParts(entry)).some(part =>
      rangeParts(entry)[part] && !samePair(ownRange(first, entry)[part], pageRange(entry)[part]));
  });
  note.push(`${note.length ? " · " : ""}${depth ? `最深 ${depth} mm` : blankDepthWords(zones) === "不限" ? "最深不限" : "最深各區不同"}`, ...(narrowed.length ? [` · ${narrowed.length} 筆範圍改窄了`] : []), ...listed);
  const row = methodRow({kind: "search", zones, note, id: `${prefix}-select`});
  row.querySelector("b").id = `${prefix}-who`; row.querySelector("small").id = `${prefix}-choices`;
  box.append(row);
  const refused = referenceRefusals().filter(line => ids.includes(`${line.zones[0].wall}/${line.zones[0].zone}`));
  const problem = first.allowed && allowedProblem(first.allowed);
  for (const [suffix, words] of [["reference", refused.map(line => line.text).join("；")], ["problem", problem && `${problem}加可調材料或「也可以不貼」，或選這幾區改成「指定」。`]]) {
    if (!words) continue;
    const line = el("p", "zv-problem", words); line.id = `${prefix}-${suffix}`; line.setAttribute("role", "alert"); box.append(line);
  }
  return box;
}
// 這幾區裡有「鋼板直接貼在棉上」的構造（#1208，貼上去的或原牆本身）：那一列底下接伺服器給的那一行提醒，等判決、沒檢查成也照寫。
function referenceMark(zones, first) {
  if (!zones.some(item => zoneReferenceOnly(item.zone.material, item.wall, item.key))) return [];
  const mark = el("p", "zv-rule-ref", zoneReference.map_line); if (first) mark.id = "zone-rule-reference";
  return [mark];
}
function byMethodRows(zones) {
  const missing = tallyMissing(), inside = new Set(zones.map(item => item.id)), rows = [];
  view.list.groups.forEach((group, index) => {
    const here = group.zones.filter(item => inside.has(item.id) && item.shown === "search");
    if (here.length) rows.push(searchGroupRow({group, index, zones: here}));
  });
  const listed = new Set(rows.flatMap(row => row.dataset.zones.split(" "))), rest = zones.filter(item => !listed.has(item.id));
  const parts = [];
  const add = (kind, items, note) => { if (items.length) parts.push({kind, zones: items, note: [note]}); };
  if (missing) add("unknown", rest, missing.word);
  else {
    const fixed = new Map();
    for (const item of rest.filter(zone => zone.shown === "fixed")) fixed.set(item.method, [...(fixed.get(item.method) ?? []), item]);
    for (const items of fixed.values()) add("fixed", items, `指定：${vprWords(pastedWords(items[0]))}`);
    add("search", rest.filter(item => item.shown === "search"), KIND_WORDS.search);
    add("still", rest.filter(item => item.shown === "still"), "初始材質，沒另外貼");
    const doors = rest.filter(item => item.shown === "opening"), locked = doors.filter(item => item.locked).length;
    add("opening", doors, `門窗${locked ? `，${locked} 區已鎖，${OPENING_LOCKED_WORDS.split("，").at(-1)}` : ""}`);
    const unknown = rest.filter(item => item.shown === "unknown");
    add("unknown", unknown, `待確認：${[...new Set(unknown.map(item => uncertainWords(item.construction)))].join("；")}`);
  }
  let marked = false;
  parts.forEach((part, index) => {
    const mark = referenceMark(part.zones, !marked); marked ||= mark.length > 0;
    const row = methodRow({...part, id: `zone-method-${index}`});
    // 還分不出哪幾區是哪一種：這一列不給整組選，不然一下選到全房再改就寫到別區；圖上與「照牆面」照樣一區一區選。
    if (missing) { row.disabled = true; row.title = missing.word; }
    rows.push(row, ...mark);
  });
  return rows;
}
// 照牆面：一面一條標題（面名、幾區最佳化、整面多大，點了看那一面），底下一區一列。
function byWallRows(walls, zones) {
  const missing = tallyMissing(), {wallSize} = window.elevationGeometry, rows = [];
  let marked = false;
  for (const wall of walls) {
    const here = zones.filter(item => item.wall === wall);
    if (!here.length) continue;
    const head = button("zv-face-row", "", `zone-face-row-${wall}`, () => openFace(wall)), [width, height] = wallSize(wall) ?? [];
    head.append(el("b", "zv-face-name", zoneFaceName(wall)),
      el("small", "zv-face-count", missing ? missing.word : `${view.faces[wall].filter(item => item.shown === "search").length} / ${view.faces[wall].length} 區`),
      el("small", "zv-size", width ? `${width.toFixed(2)} × ${height.toFixed(2)}` : ""));
    // 面名還沒回來（#1999）：先不給點，回來重畫時順序可能還會換，點到的不一定是看到的那一面。
    if (!zoneFacesReady()) { head.disabled = true; head.title = "正在讀這間房的面名"; }
    linkRow(head, here.map(item => item.id), wall);
    rows.push(head);
    for (const item of here) {
      const unknown = missing && item.shown !== "search", row = button("zv-zone-row", "", `zone-list-row-${wall}-${item.key}`, async () => { await pick([item.id]); $("zone-panel")?.focus({preventScroll: true}); });
      const how = el("span", "zv-how", unknown ? missing.word : item.shown === "opening" ? item.special : item.shown === "fixed" ? `指定：${vprWords(pastedWords(item))}` : KIND_WORDS[item.shown]);
      if (!unknown && item.locked) { how.prepend(openingPanel.lockIcon()); how.title = openingStatus(item).text; }
      if (!unknown && item.shown === "unknown") how.title = uncertainWords(item.construction);
      if (!unknown && item.shown === "fixed") how.title = how.textContent;
      row.dataset.zones = item.id;
      row.append(window.zoneFrame.swatch(unknown ? "unknown" : item.shown), el("b", null, item.label.numberText), how,
        el("span", "zv-size", item.box ? `${(item.box[1] - item.box[0]).toFixed(2)} × ${(item.box[3] - item.box[2]).toFixed(2)}` : ""));
      linkRow(row, [item.id]);
      const mark = referenceMark([item], !marked); marked ||= mark.length > 0;
      rows.push(row, ...mark);
    }
  }
  return rows;
}
function listCard(now) {
  const {faces} = view, missing = tallyMissing(), kind = onlyKind();
  // 牆的順序照伺服器給的面名；面名還沒回來、或有哪一面沒在裡面，接在後面。
  const walls = now === "face" ? [faceOpen] : [...new Set([...zoneFaceKeys(), ...Object.keys(faces)])].filter(wall => faces[wall]);
  const zones = walls.flatMap(wall => faces[wall]).filter(item => !filteredOut(item)), count = missing ? "" : ` ${zones.length} 區`;
  const card = el("section", "zv-current"); card.id = "zone-list";
  const head = el("div", "zv-list-head"), title = el("h2", null, `${now === "face" ? "這一面" : kind ? "" : "現在貼的"}${kind ? `只看${KIND_WORDS[kind]}` : ""}${now === "face" || kind ? count : ""}`);
  title.id = "zone-list-title"; head.append(title);
  if (kind) head.append(button("zv-link", "看全部", "zone-list-all", () => { only = null; renderZoneOverview(); }));
  else if (now === "face" && wholeFace(faceOpen).length) head.append(button("zv-link", "選整面", `zone-whole-${faceOpen}`, () => pickWholeFace(faceOpen)));
  const orders = el("div", "zf-seg"); orders.setAttribute("role", "group"); orders.setAttribute("aria-label", "清單怎麼排");
  for (const [wallOrder, words, id] of [[false, "照貼法", "zone-list-by-method"], [true, "照牆面", "zone-list-by-wall"]]) {
    const item = button("", words, id, () => { listByWall = wallOrder; renderZoneOverview(); });
    item.setAttribute("aria-pressed", String(listByWall === wallOrder)); orders.append(item);
  }
  head.append(orders);
  const slot = el("div", "zv-list-body"); slot.id = "zone-slot";
  slot.dataset.view = [listByWall, kind, now === "face" && faceOpen].join("|");
  if (!zones.length) slot.append(el("p", "zv-list-hint", "這一面沒有這一類。"));
  else if (listByWall) slot.append(...byWallRows(walls, zones));
  else if (kind === "opening") slot.append(openingList(Object.fromEntries(walls.map(wall => [wall, faces[wall]]))));  // 只看門窗：一扇一列，寫鎖的狀態
  else slot.append(...byMethodRows(zones));
  card.append(head, slot);
  return card;
}

/* ───── 最底下：結果列 ───── */
/* ───── 左右對稱那一塊（圖例底下）與配對細節 ───── */
let symmetryEditGeneration = null;
function setSymmetry(on) {
  if (on === symmetryIsOn()) return;
  followed = [];
  const design = designForEdit();
  if (on) delete design.left_right_symmetry; else design.left_right_symmetry = "off";
  markUnsaved(); symmetryEditGeneration = zoneDesignGeneration; symmetryDetail = false;
  // 先畫後問（同 afterZoneChange）：上一版判決是另一個開關問的，鏡子、配對都對不上（#1265 單元 3 之二收尾追加第 4 條）。
  staleZoneLimits();
  renderInputBars();
  renderElevation();
  refreshZoneLimits();
  renderZoneOverview();
}
// 立面圖問的是「現在這一刀另一邊跟不跟」：切區中照這一次的勾選，其餘時候照整間房的開關。
window.zoneSymmetry = {isOn: () => cutting && !cutting.closing ? cutting.mirror : symmetryIsOn(), set: setSymmetry};
/* ───── 切成左右一樣（#2174） ─────
   伺服器照真的牆算好切法（/api/zone-symmetric-cut），這裡只畫給人看、按「確定」才寫。sidesCut：mark 問的那一刻（之後改過就不算數）、
   reply 伺服器回的切法（還沒回來是 null）、busy 正在寫、why 寫不成的原因；sidesSaid 是切不了的那一句，也只認那一刻。 */
let sidesCut = null, sidesSaid = null;
const sidesMark = () => [editRevision, zoneDesignGeneration, unsavedMark].join();
async function previewSides() {
  if (cutting || sidesCut || inputBusy || holdDraft()) return;
  const asked = sidesCut = {mark: sidesMark(), reply: null, busy: false, why: ""};
  sidesSaid = null;
  renderZoneOverview();
  let why = "";
  const drafted = [view.roles.left, view.roles.right].find(wall => measuredDrafts[wall]);
  if (drafted) why = `${zoneFaceNaturalName(drafted)}有還沒套用的實測阻抗草稿：先套用或取消。`;
  else try {
    const {response, data} = await reply(fetch("/api/zone-symmetric-cut", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({scheme: draftWallDocument(), design: zoneDesign})}));
    why = response.ok ? data.reason : data.error;
    asked.reply = why ? null : data;
  } catch (error) { why = `沒有算成：${errorText(error)}`; }
  if (sidesCut !== asked) return;
  if (cutting || !overviewOpen || hasPendingDraft()) { sidesCut = null; renderZoneOverview(); return; }  // 等的時候已經去做別的：這張圖不出來
  if (asked.mark !== sidesMark()) why = "算的時候又改過，再按一次。";
  if (why) { sidesCut = null; sidesSaid = {mark: sidesMark(), why}; }
  else if (selected.length) { selected = []; followed = []; draft = null; draftTouched = false; }
  renderZoneOverview();
  $(why ? "zone-symmetry-cut" : "zone-mirror-apply")?.focus({preventScroll: true});
}
function leaveSides() {
  if (!sidesCut || sidesCut.busy) return;
  sidesCut = null;
  renderZoneOverview();
  $("zone-symmetry-cut")?.focus({preventScroll: true});
}
const sidesWords = ({pairs, rest}) => { const left = Object.values(rest).reduce((sum, count) => sum + count, 0); return `切成 ${pairs} 對${left ? `，剩餘 ${left} 塊` : ""}`; };
// 切法與剩餘不貼，先全部在草稿上做好：方案一格都還沒動。回 {why}，或 {draft, cuts（每一面切好的分區，剩餘的材料已經放回原樣）,
// settle（寫進方案那一刻，把剩餘的做法改成不貼）}。
async function draftSides({walls, faces}) {
  const draft = draftWallDocument(), cuts = structuredClone(walls), method = {mode: "keep_original"};
  const bare = Object.entries(cuts).flatMap(([wall, cut]) => faces[wall].zones.filter(zone => ["rest", "outside"].includes(zone.role)).map(({id}) =>
    ({wall, key: id, id: `${wall}/${id}`, zone: cut.zones.find(zone => zoneKey(zone) === id), setting: zoneSetting(wall, cut.inherited[id])})));
  if (!bare.length) return {draft, cuts, settle: () => {}};
  for (const [wall, cut] of Object.entries(cuts)) draft.scene.surface_zones_by_wall[wall] = cut.zones;
  const {response, data} = await postBatch(draft, bare.map(({wall, key, setting}) => ({wall, zone: key, choice: "original", ...backed(setting), ...recorded(setting)})));
  if (!response.ok) return {why: `沒有改：${data.error}`};
  const changed = bare.map((item, index) => ({item, change: data.changes[index]})).filter(({change}) => !stays(method, change));
  if (bare.some(item => item.setting.mode === "search" && !changed.some(entry => entry.item === item)))
    return {why: "剩餘那幾塊看不出原本的牆，沒辦法改成不貼，所以沒有切。請先在上面「原方案」選切之前那一份。"};
  for (const {item: {zone}, change} of changed) {
    zone.material = change.material;
    if (change.scattering) zone.scattering = change.scattering; else delete zone.scattering;
  }
  return {draft, cuts, settle: () => { for (const {item, change} of changed) setZoneSetting(item.wall, item.key, settingAfter(item, method, change)); }};
}
// 寫進方案：整份做好才一次寫、再存檔。做的時候整頁鎖住（holdInput），自動存檔也停著；寫進去之後它存到的一定是整份。
// 存不進去就放回按之前的樣子，圖還在、原因寫在右欄；放回去的也存不進去，上面那一列寫「改的還沒存進檔案」。
async function applySides() {
  const plan = sidesCut;
  if (!plan?.reply || plan.busy || inputBusy) return;
  const broken = planVerdict.state === "problem";
  const generation = zoneDesignGeneration, gone = () => sidesCut !== plan || generation !== zoneDesignGeneration;  // 換了方案：這一次不算數，也不准放回去
  Object.assign(plan, {busy: true, why: ""});
  renderZoneOverview();
  let before = null;
  let why = await holdInput(async () => {
    try {
      const ready = await draftSides(plan.reply);
      if (ready.why || gone()) return ready.why ?? "";
      before = window.zoneCutting.snapshot();
      window.zoneCutting.put(ready.draft, ready.cuts, ready.settle);
      markUnsaved();
      return "";
    } catch (error) { return `沒有切成：${errorText(error)}`; }
  }) ?? "沒有切成，再按一次。";
  if (gone()) return;
  if (before && !why) {
    await refreshPlan().catch(() => {});
    await window.flushAutosave();
    // 整份已經存進去過（unsaved 收掉了）就是切成了，之後再存不成也不放回去：不然畫面跟檔案就不是同一份。
    const stuck = broken || !unsaved ? "" : window.autosaveStuck();
    if (stuck) why = `沒有切成，存不進去：${stuck}`;
    if (gone()) return;
  }
  if (why) {
    if (before) {
      const restoring = window.zoneCutting.restore(before);
      markUnsaved();
      try { await restoring; } catch { /* 圖面檢查連不上：分區已經放回去了 */ }
      if (gone()) return;
      await window.flushAutosave();  // 回覆丟了、檔案其實寫了的那一種：檔案也馬上放回去
      if (gone()) return;
    }
    Object.assign(plan, {busy: false, why, mark: sidesMark()});
    zoneNote("", "");
    renderZoneOverview();
    $("zone-mirror-apply")?.focus({preventScroll: true});
    return;
  }
  sidesCut = null;
  zoneNote(`${sidesWords(plan.reply)}${sidesWords(plan.reply).includes("剩餘") ? "先不貼，要貼就點那一塊改" : ""}。`, "ok");
  renderZoneOverview();
  $("zone-symmetry-cut")?.focus({preventScroll: true});
}
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || !sidesCut?.reply || !overviewOpen) return;
  event.preventDefault();
  if (!event.repeat) leaveSides();
});
// 兩面牆上下排（各照站在房間裡面向那一面看，所以左右相反）：同一對同一個號碼、同一種灰；剩餘畫斜線；門窗雙框、指定只有外框。
function sidesDrawing({faces}) {
  const {wallSize, screenBox} = window.elevationGeometry, {W, H} = canvasSize(), walls = Object.keys(faces);
  const map = svg("svg", {id: "zone-mirror-map", class: "zv-map", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "切完之後的左右兩面牆"});
  map.append(hatchDefs());
  const [width, height] = wallSize(walls[0]), top = 34, under = 30, scale = Math.min((W - 80) / width, H / 2 / height - (top + under) / height);
  walls.forEach((wall, row) => {
    const ox = (W - width * scale) / 2, oy = row * H / 2 + top, group = svg("g", {"data-face": wall}), ends = zoneView(wall), floor = oy + height * scale;
    for (const zone of faces[wall].zones) {
      const [a0, a1, b0, b1] = screenBox(ends, width, height, zone), rect = {x: ox + a0 * scale, y: oy + (height - b1) * scale, width: (a1 - a0) * scale, height: (b1 - b0) * scale};
      const words = {pair: String(zone.pair), rest: "不貼", outside: "切角"}[zone.role] ?? zone.words, door = zone.role === "held" && !["指定", "待確認"].includes(zone.words);
      const piece = svg("g", {class: "zv-side-piece", "data-role": zone.role, ...(zone.pair ? {"data-pair": zone.pair} : {})});
      piece.append(svg("rect", rect));
      if (door && rect.width > 14 && rect.height > 14) piece.append(svg("rect", {class: "zv-open-in", x: rect.x + 4, y: rect.y + 4, width: rect.width - 8, height: rect.height - 8}));
      piece.append(svg("text", {x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 + 5, "text-anchor": "middle"}, words));
      group.append(piece);
    }
    group.append(svg("rect", {class: "zv-outline", x: ox, y: oy, width: width * scale, height: height * scale}), faceTitle(wall, ox, oy - 9),
      svg("text", {class: "zv-quiet", x: ox, y: floor + 18}, `◂ ${zoneFaceNaturalName(ends.left)}`),
      svg("text", {class: "zv-quiet", x: ox + width * scale, y: floor + 18, "text-anchor": "end"}, `${zoneFaceNaturalName(ends.right)} ▸`));
    map.append(group);
  });
  return map;
}
// 看圖的時候右欄只問這一件事：切成幾對、剩幾塊，確定或取消；底下一塊一列。
function sidesPanel({reply: found, busy, why}) {
  const side = el("div", "zv-side zc-side"), guide = el("div", "zc-guide"), title = el("h2", null, sidesWords(found)), row = el("div", "zc-row");
  title.id = "zone-mirror-title"; title.setAttribute("aria-live", "polite");
  const zones = Object.entries(found.faces).flatMap(([wall, face]) => face.zones.map(zone => ({...zone, wall})));
  const notes = [zones.some(zone => zone.role === "rest") ? "斜線是剩餘：只有一邊能貼，先不貼，之後可以一塊一塊改。" : "", zones.some(zone => zone.role === "held") ? "門窗和指定材料不動。" : "",
    found.differ ? `有 ${found.differ} 對兩邊現在貼的不一樣，切完照舊。` : ""];
  if (why) { const line = el("p", "zc-why", why); line.id = "zone-mirror-why"; line.setAttribute("role", "alert"); guide.append(line); }
  const apply = button("zc-solid", busy ? "正在切…" : "確定", "zone-mirror-apply", () => action(applySides)), cancel = button("zc-quiet", "取消", "zone-mirror-cancel", leaveSides);
  apply.disabled = cancel.disabled = busy;
  row.append(apply, cancel);
  guide.append(title, ...notes.filter(Boolean).map(text => el("p", "zc-note", text)), row);
  const first = Object.keys(found.faces)[0], list = el("div", "zc-list"); list.id = "zone-mirror-list";
  const line = (zone, name, words) => { const item = el("div", "zc-item");
    item.append(window.zoneFrame.swatch(zone.role === "pair" ? "search" : "fixed"), el("b", null, name), el("span", null, words),
      el("span", "zv-size", `${(zone.u_m[1] - zone.u_m[0]).toFixed(2)} × ${(zone.v_m[1] - zone.v_m[0]).toFixed(2)}`)); return item; };
  list.append(...zones.filter(zone => zone.role === "pair" && zone.wall === first).map(zone => line(zone, String(zone.pair), "左右各一塊")),
    ...zones.filter(zone => zone.role === "rest").map(zone => line(zone, "剩餘", `${zoneFaceName(zone.wall)}，不貼`)));
  side.append(guide, list);
  return side;
}
function sidesParts(head) {
  const bar = el("div", "zv-facebar"), name = el("strong", null, "切成左右一樣"), top = el("div"), keys = el("div"), canvas = el("div", "zv-mapwrap"); name.id = "zone-head-title";
  bar.append(name, el("span", "zf-sub", "還沒切，按「確定」才會改。"), ...(!sidesCut.busy && unsaved && window.autosaveStuck?.() ? [unsavedLine()] : [])); top.append(bar);
  for (const [kind, word] of [["search", "成對（同號一對）"], ["fixed", "剩餘，不貼"], ["opening", "門窗"]]) {
    const key = el("span", "zf-key"); key.append(window.zoneFrame.swatch(kind), el("span", "zf-word", word)); keys.append(key);
  }
  canvas.append(sidesDrawing(sidesCut.reply));
  const nav = miniPlanNav(null), {main, side} = window.zoneFrame.shell({head: top, keys, canvas, nav, body: sidesPanel(sidesCut)}), foot = resultBar(false);
  top.id = "zone-head"; keys.id = "zone-keys"; keys.classList.add("zv-legend"); side.id = "zone-side"; nav.inert = true;
  foot.inert = true; foot.setAttribute("aria-disabled", "true");
  return [head, main, foot];
}
// 句子裡的 {first}／{second}／{other} 換成那一區的牆名與號碼。
function withZones(text, entry) {
  const line = el("span");
  const items = {"{first}": entry.firstItem, "{second}": entry.secondItem, "{other}": entry.otherItem};
  for (const piece of text.split(/(\{first\}|\{second\}|\{other\})/)) {
    if (items[piece]) line.append(zonesBrief([items[piece]])); else if (piece) line.append(piece);
  }
  return line;
}
function symmetryBox() {
  const box = el("div", "zv-sym"); box.id = "zone-symmetry"; box.dataset.state = pairing.state;
  const head = el("div", "zv-sym-head");
  const title = el("span", "zv-sym-title", SYMMETRY_TITLE); title.id = "zone-symmetry-title";
  const toggle = el("span", "zv-seg"); toggle.setAttribute("role", "group"); toggle.setAttribute("aria-labelledby", "zone-symmetry-title");
  for (const [on, words, id] of [[true, "開", "zone-symmetry-on"], [false, "關", "zone-symmetry-off"]]) {
    const item = button("zv-seg-item", words, id, () => setSymmetry(on));
    item.setAttribute("aria-pressed", String(pairing.on === on));
    toggle.append(item);
  }
  const same = button("zf-tool", sidesCut ? "正在算…" : "切成左右一樣", "zone-symmetry-cut", () => action(previewSides)); same.disabled = Boolean(sidesCut);
  same.title = "左右兩面牆切成同位置的一對一對，先看圖再決定";
  head.append(title, same, toggle);
  const body = el("div", "zv-sym-body");
  if (pairing.state === "pending") body.append(el("div", "zv-sym-quiet", "配對計算中…"));
  else if (pairing.state === "unavailable") body.append(el("div", null, pairing.message));
  else if (pairing.state === "none") body.append(el("small", null, "沒有最佳化材料的區可配對"));
  else if (pairing.state === "off") body.append(el("small", null, "每一區各自調"));
  else if (pairing.state === "no-axis") body.append(el("div", null, `${pairing.message}，所以現在每一區各自調。`));
  else if (pairing.state === "paired") {
    const pairs = el("div", "zv-sym-row"); pairs.id = "zone-symmetry-pairs";
    // 每一對只畫在立面與 3D 上（老闆 12-01），右欄只寫幾對。
    pairs.append(el("span", "zv-sym-count", pairing.pairs.length ? `配成 ${pairing.pairs.length} 對` : "沒有配成的對"));

    // 「配對細節」放在第一列右邊：沒配成的列再多，它也不會被擠到底下那一條後面（1440×900 不捲動就點得到）。
    if (pairing.missed.length) {
      const more = button("zv-link", symmetryDetail ? "配對細節 ▾" : "配對細節 ▸", "zone-symmetry-details", () => { symmetryDetail = !symmetryDetail; renderZoneOverview(); });
      more.setAttribute("aria-expanded", String(symmetryDetail));
      pairs.append(more);
    }
    body.append(pairs);
    if (pairing.missed.length) {
      const missed = el("div", "zv-sym-row"); missed.id = "zone-symmetry-missed";
      for (const entry of pairing.missed) {
        const item = el("span", "zv-sym-missed"); item.dataset.zones = [entry.firstItem, entry.secondItem].filter(Boolean).map(zone => zone.id).join(" ");
        // 為什麼沒配成、要怎麼辦，直接寫在這一列（伺服器給的那一句）；差幾公分與切法在配對細節。
        item.append(el("span", "zv-sym-tag", "沒配成一對"), zonesBrief([entry.firstItem, entry.secondItem].filter(Boolean)), el("span", "zv-sym-sum", entry.summary.replace("回「房間方案輸入」", "按那一面的「切區」，")));
        missed.append(item);
      }
      // 右欄窄：沒配成的每一條收在第二層（點開才看），第一層只寫幾處。
      const more = fold("zone-symmetry-missed-fold", `${pairing.missed.length} 處沒配成一對`);
      more.classList.add("zv-sym-fold");
      more.append(missed);
      body.append(more);
    }

  }
  if (pairing.axis && !pairing.axis.centred) {
    const left = pairing.axis.left, right = zoneLimits.symmetry.projections[left][0];
    body.prepend(el("div", null, `鏡子不在正中，左牆 ${zoneList(left).length} 區、右牆 ${zoneList(right).length} 區，各自切區。`));
  }
  if (sidesSaid?.mark === sidesMark()) { const why = el("div", "zv-sym-why-cut", sidesSaid.why); why.id = "zone-symmetry-cut-why"; why.setAttribute("role", "status"); body.append(why); }
  box.append(head, body);
  return box;
}
// 配對細節的小圖：那一面牆、第二區現在的框（橘）、第一區對過來的框（斜線），對稱軸在這一面上就畫出來。
function missFigure(entry) {
  const {views, wallSize, screenBox, flip} = window.elevationGeometry;
  const {wall} = entry.figure, [width, height] = wallSize(wall);
  const scale = Math.min(300 / width, 150 / height), left = 6, top = 20;
  const figure = svg("svg", {class: "zv-sym-figure", width: width * scale + 12, height: height * scale + 28,
                             viewBox: `0 0 ${width * scale + 12} ${height * scale + 28}`, role: "img", "aria-label": `${zoneFaceNaturalName(wall)}上這兩區的位置`});
  const rectOf = (u_m, v_m) => { const [a0, a1, b0, b1] = screenBox(views[wall], width, height, {u_m, v_m});
    return {x: left + a0 * scale, y: top + (height - b1) * scale, width: (a1 - a0) * scale, height: (b1 - b0) * scale}; };
  figure.append(svg("rect", {class: "zv-fig-wall", x: left, y: top, width: width * scale, height: height * scale}),
    svg("rect", {class: "zv-fig-now", ...rectOf(entry.figure.second_u_m, entry.figure.second_v_m)}),
    svg("rect", {class: "zv-fig-hatch", ...rectOf(entry.figure.mirrored_u_m, entry.figure.mirrored_v_m)}),
    svg("rect", {class: "zv-fig-over", ...rectOf(entry.figure.mirrored_u_m, entry.figure.mirrored_v_m)}));
  if (entry.firstItem.wall === wall) figure.append(svg("rect", {class: "zv-fig-now", ...rectOf(entry.firstItem.zone.u_m ?? [0, width], entry.firstItem.zone.v_m ?? [0, height])}));
  if (pairing.axis?.end_walls.includes(wall)) {
    const [a] = flip(views[wall], width, height, pairing.axis.across_m, 0);
    const axis = svg("g", {class: "zv-sym-axis"});
    axis.append(svg("line", {x1: left + a * scale, x2: left + a * scale, y1: top - 4, y2: top + height * scale + 4}),
      svg("text", {class: "zv-sym-axis-label", x: left + a * scale, y: 13, "text-anchor": "middle"}, "對稱軸"));
    figure.append(axis);
  }
  return figure;
}
function symmetryDetailCard() {
  const card = el("div", "zv-card zv-sym-detail"); card.id = "zone-symmetry-detail";
  const head = el("div", "zv-sym-detail-head");
  head.append(el("h2", null, "配對細節：為什麼沒配成一對"), button("zv-link", "✕ 關閉", "zone-symmetry-detail-close", () => { symmetryDetail = false; renderZoneOverview(); }));
  card.append(head);
  for (const entry of pairing.missed) {
    const part = el("div", "zv-sym-why"); part.dataset.kind = entry.kind;
    const name = el("div", "zv-sym-why-name"); name.append(zonesBrief([entry.firstItem, entry.secondItem].filter(Boolean)), `：${entry.reason}`);
    part.append(name);
    if (entry.figure) {
      const key = el("div", "zv-sym-quiet");
      key.append("橘色：", zonesBrief([entry.firstItem, entry.secondItem]), " 現在的位置；斜線：", zonesBrief([entry.firstItem]), " 對過來的位置");
      part.append(missFigure(entry), key);
    }
    part.append(el("p", null).appendChild(withZones(entry.detail, entry)).parentElement);
    if (entry.cuts.length) {
      part.append(el("div", "zv-sym-how", "怎麼改就配得上（兩種挑一種，按那一面的「切區」）："));
      const list = el("ul");
      for (const cut of entry.cuts) { const row = el("li"); row.append(withZones(cut, entry)); list.append(row); }
      part.append(list);
    }
    card.append(part);
  }
  const foot = el("div", "zv-sym-quiet", `程式不會自己改你切的分區，也不會自己改每一區的做法。${pairing.axis?.words ?? ""}`); foot.id = "zone-symmetry-axis-words";
  card.append(foot);
  return card;
}

function hasPendingDraft() {
  if (!draftTouched || !draft || !selected.length) return false;
  const items = chosenItems();
  if (items.some(item => zoneMethodMode(item.method) !== draft.mode)) return true;
  if (draft.mode === "keep_original") return false;
  // 背後（#1330）跟存的不一樣才算沒套用：改成 VPR 又改回原牆＝沒改（#1340 審查）。
  if (draft.mode === "search" && draft.backing !== undefined && items.some(item => (zoneSetting(item.wall, item.key).backing_entry ?? "") !== draft.backing)) return true;
  if (draftDepth(items) !== undefined) return true;
  if (draft.mode === "fixed") return Boolean(draft.materialId && items.some(item =>
    libraryLabel(item.zone.material, item.wall, item.key)?.id !== draft.materialId));
  const ticks = panelTicks(items);
  if (!ticks) return false;
  const ranges = rangeEdits(items, ticks);
  return Boolean(ranges.problem || ranges.edits?.size || items.some((item, index) => !sameList(ownList(item), ticks.lists[index])));
}
/* ───── 圖例列（同時是數字與篩選）與頁底（#2099，骨架在 zone_frame.js） ───── */
// 圖例點了一類時只看哪一類：數字、圖上調暗哪幾區、右欄清單都照同一份分類（shown，伺服器算的）。貼了別的材料、算進「指定」的門窗
// 就不在「門窗」裡；它是不是門窗（opening：鎖、配對、切區）不受影響。分類還沒有答案時先不篩，點過的那一類記著、答案回來再接著篩。
function onlyKind() { return tallyMissing() ? null : only; }
function filteredOut(item) { const kind = onlyKind(); return kind !== null && item.shown !== kind; }
// 左右對稱開著、真的配成對：幾對一起調、幾區各自調（圖例的說明與頁底小字同一句）。
function pairWords() {
  return pairing?.state === "paired" && pairing.pairs.length
    ? [`${pairing.pairs.length} 對一起調`, ...(pairing.alone ? [`${pairing.alone} 區各自調`] : [])].join("、") : "";
}
// 頁底那一句同一件事講牆名：「左右牆一起調，前後牆各自調」。有同一面牆裡成對、或散在太多面時，照對數講。
function pairWalls() {
  const counted = pairWords();
  if (!counted) return "";
  const named = walls => {
    const names = [...new Set(walls.map(zoneFaceNaturalName))];
    for (const [one, other, both] of [["左牆", "右牆", "左右牆"], ["前牆", "後牆", "前後牆"]]) {
      if (names.includes(one) && names.includes(other)) names.splice(0, names.length, ...names.filter(name => ![one, other].includes(name)), both);
    }
    return names;
  };
  if (pairing.pairs.some(pair => pair.first.wall === pair.second.wall)) return counted;
  const alone = [...view.byId.values()].filter(item => item.shown === "search" && !pairing.marks.get(item.id)?.partner);
  const together = named(pairing.pairs.flatMap(pair => [pair.first.wall, pair.second.wall])), apart = named(alone.map(item => item.wall));
  if (together.length + apart.length > 3 || together.some(name => apart.includes(name))) return counted;
  return [`${together.join("、")}一起調`, apart.length ? `${apart.join("、")}各自調` : ""].filter(Boolean).join("，");
}
function legendRow(faces, roles, tools) {
  const all = Object.values(faces).flat(), missing = tallyMissing();
  const of = kind => all.filter(item => item.shown === kind);
  const area = items => items.some(item => !Number.isFinite(item.area)) ? "面積算不出來" : `約 ${items.reduce((sum, item) => sum + item.area, 0).toFixed(1)} 平方公尺`;
  // 最佳化材料那一項照單位數寫（#1206）：成對的兩區算一個單位。數字是伺服器回的。
  const units = pairWords() && `：${pairWords()}`;
  // 初始材質在哪幾面：牆面、斜牆（#2026 第三棒，沒有斜牆就不出現）、地板、天花。
  const still = [];
  const stillIn = (walls, words) => { const count = walls.flatMap(wall => faces[wall] ?? []).filter(item => item.shown === "still").length; if (count) still.push(`${words} ${count} 區`); };
  stillIn(WALL_ORDER.map(role => roles[role]), "牆面"); stillIn(zoneFaceKeys().filter(zoneCorner), "斜牆");
  for (const wall of ["ceiling", "floor"]) {
    const count = faces[wall].filter(item => item.shown === "still").length;
    if (count) still.push(count === faces[wall].length ? zoneFaceNaturalName(wall) : `${zoneFaceNaturalName(wall)} ${count} 區`);
  }
  const doors = [["門", "扇"], ["窗", "扇"]].map(([word, unit]) => [word, of("opening").filter(item => item.special === word).length, unit]).filter(([, count]) => count);
  const more = {search: items => ` 區${units}（${area(items)}）`, fixed: items => ` 區（${area(items)}）`, still: () => ` 區：${still.join("、") || "沒有"}`,
    opening: () => ` 區${doors.length ? `：${doors.map(([word, count, unit]) => `${word} ${count} ${unit}`).join("、")}` : ""}`, unknown: items => ` 區（${area(items)}）`};
  const kinds = [["search", ZONE_MODE_WORDS.search], ["fixed", "指定"], ["still", "初始材質"], ["opening", "門窗"], ...(of("unknown").length && !missing ? [["unknown", "看不出"]] : [])];
  // 沒有答案時各類都不報幾區（切角斜牆可能列不全），也不拿還沒判過的分類篩（#2088 R2）。
  const row = window.zoneFrame.keyRow({only: onlyKind(), tools, totalId: "zone-keys-total", total: missing ? `區數${missing.word}` : `共 ${all.length} 區`,
    pick: kind => { only = kind; renderZoneOverview(); },
    items: kinds.map(([kind, word]) => { const items = of(kind);
      return {kind, id: `zone-result-${kind}`, word, count: missing ? null : items.length, zones: items.map(item => item.id),
        more: missing ? `：${missing.word}${missing.why ? `（${missing.why}）` : ""}` : more[kind](items),
        disabled: Boolean(missing) || !items.length}; })});
  row.id = "zone-keys"; row.classList.add("zv-legend"); row.onmousedown = holdCutPress;
  return row;
}
// 這一間最近一次最佳化材料走到哪：照 finish_steps.js 的判定，跟右上角房間選單、04 頁底是同一份（清單外框每 5 秒問一次，重算好的那一跑
// 另讀細節才知道放進 04 了沒；晚回來的、別間的都記在那一跑自己的代號底下）。這裡只換成頁底那張表的代號（zone_frame.js 的 job）。
// 這一次打開之後改過（markUnsaved 加過一）就不講：那一次照的是改之前的。
const optimising = {owner: null, mark: 0, said: ""};
function optimisingState() {
  const owner = scheme?.scheme_id;
  if (!owner) return "";
  if (optimising.owner !== owner) Object.assign(optimising, {owner, mark: unsavedMark});
  if (unsaved || optimising.mark !== unsavedMark) return "";
  const seen = window.finishSteps.view(owner);
  if (seen.kind === "running") return seen.run ? "tidy" : "running";
  if (seen.kind === "wait") return seen.button.act === "adopt" ? "last" : "wait";
  if (seen.kind === "bad" && seen.run) return "untidy";
  // 有這一跑、卻讀不到它做到哪：照講讀不到，不當成還沒放進 04。連有沒有這一跑都不知道就不講，不影響這一頁。
  if (seen.kind === "unread" && seen.job) return "unread";
  return seen.kind === "done" ? "done" : "";
}
window.finishSteps.onChange(() => { if (overviewOpen && optimisingState() !== optimising.said) refreshFoot(); });
// 放不下任何一種材料的區（伺服器那一條的代號，不比對字）。
function zonesThatFitNothing() {
  return Object.entries(zoneLimits?.zones ?? {}).flatMap(([wall, zones]) => Object.entries(zones)
    .filter(([, lines]) => lines.some(line => line.level === "red" && line.code === "depth_no_group")).map(([key]) => view.byId.get(`${wall}/${key}`)?.label.name ?? "一區"));
}
// 頁底那張表要的事實。擋著不准去的條件照輸入頁頁底那一顆（zone_modes.js 的 renderSearchAction）：有紅框（清單只放了固定成品）、
// 鋼板直接貼在棉上、有超過限制的區；右欄有還沒套用的改動時照舊先不擋（套用完、存檔前再核一次）。
function footFacts(cannotApply) {
  const pending = hasPendingDraft(), missing = tallyMissing(), calc = $("input-footer").dataset.state;
  const count = [...view.byId.values()].filter(item => pending && draft.mode !== null && selected.includes(item.id) ? draft.mode === "search" : item.shown === "search").length;
  let block = null;
  if (stuckZoneNames().length || referenceRefusals().length) block = {head: "清單有紅框要先處理", bad: false};
  else if (limitsRedCount() > 0) {
    const names = zonesThatFitNothing();
    block = names.length ? {head: `${names.length > 3 ? `${names[0]} 等 ${names.length} 區` : names.join("、")} 放不下任何一種材料`, bad: true, why: limitsRedWhy()}
      : {head: limitsRedWhy(), bad: false, red: true};
  }
  return {calc: calcSending > 0 ? "sending" : ["running", "done", "failed"].includes(calc) ? calc : "idle", calcOff: $("calculate").disabled, count, pairs: pairWalls(), block, pending, cannotApply: Boolean(cannotApply),
          cutting: !cutting ? Boolean(sidesCut?.reply) : cutting.box ? "box" : cutting.history.length ? "cut" : true, missing: missing?.word ?? "", why: missing?.why ?? "", job: optimising.said = optimisingState()};
}
function resultBar(cannotApply) {
  const facts = footFacts(cannotApply), state = window.zoneFrame.footState(facts), {pending} = facts;
  const notes = cutting?.why ? el("div", "zv-notes") : noteLines(), lines = [];  // 切區擋下的原因只寫在右欄那一處
  // 小字：為什麼按不下去；沒有就寫這個狀況的一句說明（下面那幾行已經有話要講時讓給它們）。
  const why = !pending && !facts.cutting ? facts.block?.why ?? (state.head.includes("檢查") || state.head.includes("確認") ? facts.why : "") : "";
  const said = [...notes.children].some(node => node.textContent.trim());
  if (why) { const line = el("p", null, why); if (facts.block?.why) line.id = "zone-page-search-why"; lines.push(line); }
  else if (state.note && !said) lines.push(el("p", null, state.note));
  if (facts.calcOff && !pending && !facts.cutting) lines.push(el("p", null, "改的正在存成新的一份，存好就能算。"));
  lines.push(notes);
  if (!why && said && facts.pairs && state.note.startsWith(facts.pairs)) lines.push(el("p", null, facts.pairs));  // 有別句話時，幾對一起調照樣寫
  const beside = el("span", "zv-gobox");
  if (state.to04) {
    const link = el("a", "zv-link", facts.job === "done" ? "看上次最佳化的結果" : "去看"); link.href = "/?step=04"; beside.append(link);
    link.onclick = event => {  // 直接按：跟頂列那一格一樣在這一頁換過去，留在這一間；開新分頁照瀏覽器的
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault(); window.finishSteps.goStep("04", scheme.scheme_id);
    };
  }
  const bar = window.zoneFrame.foot({state, beside, lines, ids: {head: "zone-foot-head", left: "zone-page-calc", right: "zone-page-search"},
    whyId: state.why && !why ? "zone-page-search-why" : "", onLeft: act => action(() => footCalculate(act, pending)),
    onRight: () => action(async () => {
      if (document.body.inert) return;
      const generation = zoneDesignGeneration;
      // 有沒有草稿都先鎖住總覽操作，涵蓋檢查、存檔與跳頁。套用及存檔仍自行管理內層的輸入鎖。
      document.body.inert = true;
      try {
        if (!pending) { await sendToSearch(); return; }
        if (!await applyDraft()) return;
        if (generation !== zoneDesignGeneration || !overviewOpen) {
          searchNote("頁面已切換，這次沒有前往最佳化材料", "notice"); return;
        }
        await sendToSearch();
      } finally { document.body.inert = false; }
    })});
  bar.classList.add("zv-foot"); bar.id = "zone-result";
  bar.dataset.key = footKey(state, facts, notes);
  queueMicrotask(() => window.zoneFrame.fitSay(bar));
  return bar;
}
function footKey(state, facts, notes) { return JSON.stringify([state, facts.why, facts.calcOff, notes.textContent]); }
// 左邊那一顆：按的就是輸入頁頁底原本那幾顆（同一套存檔、開算、去看結果；停止在頂列），這裡只先把沒套用的套上去。
async function footCalculate(act, pending) {
  if (document.body.inert) return;
  if (act === "sending") return;
  if (act === "result") { $("result-link").click(); return; }
  const generation = zoneDesignGeneration, sent = calcIsSending();  // 按下去那一刻就寫「送出中」（#2262），套用與等存檔也算在裡面
  try {
    if (pending) {
      document.body.inert = true;
      try { if (!await applyDraft()) return; } finally { document.body.inert = false; }
      if (generation !== zoneDesignGeneration || !overviewOpen) { zoneNote("頁面已切換，這次沒有開算", "notice"); return; }
    }
    // 算過的那一份改了會先存成新的一份，存好那一顆才給按：等它，等不到照講。
    for (let round = 0; $("calculate").disabled && round < 100; round++) await new Promise(resolve => setTimeout(resolve, 100));
    if ($("calculate").disabled) { zoneNote("改的還在存成新的一份，這次沒有開算；等一下再按一次", "notice"); return; }
    $("calculate").click();  // 接下來由那一顆自己記「送出中」（app.js），到伺服器開算或沒送成為止
  } finally { sent(); }
}
// 計算狀態、判決、最佳化工作變了：只換頁底，不重畫整頁；內容沒變就不換（使用者可能正按著那一顆）。
function refreshFoot() {
  const bar = $("zone-result");
  if (!overviewOpen || cutting || !view || !bar?.dataset.key) return;
  const next = resultBar($("zone-panel-apply")?.disabled);
  if (next.dataset.key === bar.dataset.key) return;
  const focused = bar.contains(document.activeElement) ? document.activeElement.id : "";
  bar.replaceWith(next);
  if (focused) $(focused)?.focus({preventScroll: true});
}
window.refreshZoneFoot = refreshFoot;
// 頁底現況那句底下：剛才那一步的結果（zone_modes.js 的 zoneNote），以及「最佳化材料」為什麼按不下去。
function noteLines() {
  const wrap = el("div", "zv-notes");
  const red = limitsRedCount(), stuck = stuckZoneNames();
  // 清單裡有「鋼板直接貼在棉上」的構造（#1208）：開跑會拒收的那一句（伺服器給的）也寫在這一行。
  const blocked = [...(stuck.length ? [stuckWords(stuck)] : []), ...referenceRefusals().map(line => line.text),
    ...(red ? [limitsRedWords()] : [])];
  if (blocked.length) {
    const line = el("div", "limit-red"); line.id = "zone-page-blocked";
    line.append(el("p", null, blocked.join("；")), ...[red ? limitsDetails(limitGroups()) : null].filter(Boolean));
    wrap.append(line);
  }
  for (const text of [zoneDesignNote, zoneLibraryProblem].filter(Boolean)) wrap.append(el("p", "notice", text));
  const saidText = saidWords();
  if (saidText) { const said = el("p", "notice", saidText); said.id = "zone-page-said"; said.setAttribute("role", "alert"); wrap.append(said); }
  const note = el("p", zoneNoteKind, zoneNoteText); note.id = "zone-page-note"; note.setAttribute("aria-live", "polite");
  wrap.append(note);
  return wrap;
}

// 那一行寫什麼：留著的那一句在前，訊息列後來換的警示（跟它不同句才寫）接在後面。
function saidWords() { return [keptSaid, pageSaid === keptSaid ? "" : pageSaid].filter(Boolean).join("；"); }

// 右欄的草稿離開這一頁照樣留著（回來接著改），但沒套用就不進存檔（#1340：選了背後沒按套用就回輸入頁、按儲存，存檔裡什麼都沒有）：
// 回輸入頁時在「設定每一區貼什麼」旁邊講一句；再打開這一頁就收掉。
function pendingNote(show) {
  let note = $("zone-pending-note");
  if (!note && show) {
    note = el("small", "notice", "分區頁右欄還有沒套用的改動，儲存不會帶上：回去按「套用到」");
    note.id = "zone-pending-note"; note.setAttribute("role", "status");
    $("zone-methods-row").after(note);
  }
  if (note) note.hidden = !show;
}
function closeOverview() {
  pendingNote(hasPendingDraft());
  faceOpen = returning = null;
  if (cutting) restoreElevation();
  overviewOpen = false;
  renderZoneOverview();
  // 這一頁開著時輸入頁是藏起來的：那時重畫的平面圖，字量不到寬度、避不開彼此。回來看得到了，照同一份再畫一次。
  drawShownPlan();
  // 捲回打開這一頁之前的地方（從舊表某一列按「改這一區 ▸」進來的，改完回到那一列）。
  window.scrollTo(0, overviewReturnY);
}
// 改動當場套到畫面，自動存檔（app.js 的 runAutosave）每秒存一次：只有存不進去（01 的圖面檢查沒過、伺服器不收）才講一句。
function unsavedLine() {
  const line = el("span", "zv-unsaved", "改的還沒存進檔案");
  line.id = "zone-page-unsaved"; line.setAttribute("role", "status");
  return line;
}
function openDimensions(wall) {
  closeOverview();
  if (wall) window.showElevationWall(wall);
}

function pageHead() {
  const head = el("div", "zv-head");
  head.append(el("h1", null, "材料"));
  // 尺寸表留在詳細頁；切區一律在 03 就地打開立面圖。
  const back = button("zv-link zv-deeper", "尺寸表", "zone-page-close", steer(() => openDimensions(cutting?.wall ?? faceOpen)));
  back.title = "每一區的位置與尺寸";
  return {head, back};
}
// 整頁先在旁邊組好，組得出來才一次換上去：組到一半丟例外（程式的錯）時畫面留在上一次的樣子、最上面加一句，
// 沒有上一次的樣子就只放標題與「回房間方案輸入」。例外照樣丟給瀏覽器的錯誤紀錄（不吞掉）。
function renderZoneOverview() {
  glyphAt.clear();
  const page = $("zone-page");
  if (!page) return;
  page.hidden = !overviewOpen;
  document.querySelector("main").hidden = overviewOpen;
  document.body.classList.toggle("zone-page-open", overviewOpen);
  // 整份文件也掛一個記號：底列黏在視窗下緣，瀏覽器自己把東西捲進畫面時要讓出底列那一段（zone_overview.css）。
  document.documentElement.classList.toggle("zone-page-open", overviewOpen);
  // 切區中從頂列換了方案（打開別間、開新房間）：切區收掉，照新的這一份畫（agy N3：修前一直跳過重畫，外框、右欄、底列都留著上一份）。
  if (overviewOpen && cutting && !cutting.closing && seenGeneration !== zoneDesignGeneration) restoreElevation(true);
  if (overviewOpen && cutting && !cutting.closing) refreshCut();
  if (!overviewOpen || cutting) return;  // 切完才換掉選取快照與右欄草稿
  const scrolled = window.scrollY;
  const mapScroll = page.querySelector(".zv-mapwrap")?.scrollTop ?? 0;
  let parts;
  try { parts = overviewParts(); } catch (error) {
    if (!page.querySelector("#zone-page-close")) { const {head, back} = pageHead(); head.append(back); page.replaceChildren(head); }
    if (!page.querySelector("#zone-page-broken")) {
      const line = el("p", "notice", "這一頁畫不出來（程式出錯）：畫面停在上一次的樣子，剛才那一步可能沒顯示出來。先按「尺寸表」，重新整理網頁再試。");
      line.id = "zone-page-broken"; line.setAttribute("role", "alert");
      page.firstElementChild.after(line);
    }
    setTimeout(() => { throw error; });
    return;
  }
  // 正在「最深」或範圍那幾格打字時別的事觸發重畫（晚到的限制檢查）：字記在草稿裡不會掉，焦點放回那一格。
  const active = document.activeElement;
  const focused = active?.id ?? "";
  const typing = focused === "zone-panel-depth" || focused === "zone-panel-picker-search" || focused.startsWith("zone-panel-range-") ? focused : null;
  const optionsId = active?.matches(".zv-row-options > summary") ? active.parentElement.id : null;
  const prior = page.querySelector("#zone-panel");
  const slot = page.querySelector("#zone-slot"), slotScroll = slot?.scrollTop ?? 0, slotView = slot?.dataset.view;
  linked = null;
  const scrollZone = prior?.dataset.zones, scrollMode = prior?.dataset.mode;
  const panelScroll = prior?.querySelector(".zv-panel-body")?.scrollTop ?? 0;
  const priorSide = prior?.closest(".zv-side");
  const sideScroll = priorSide?.scrollTop ?? 0;
  // 點摘要跳到材料後，晚回的候選判決可能增減上方的列或提示。記住這列在右欄的位置。
  // 材料面板中段自己捲（#2010）：照捲的那一格量（中段捲不動時才是右欄）。
  const priorScroller = [prior?.querySelector(".zv-panel-body"), priorSide].find(node => node && node.scrollHeight > node.clientHeight) ?? priorSide;
  const rowOffset = active?.classList.contains("zv-material") && prior?.contains(active) && priorScroller
    ? active.getBoundingClientRect().top - priorScroller.getBoundingClientRect().top : null;
  visibleCurves.disconnect(); pendingSparks.clear();
  // 背景檢查回來時仍是同一組區，保留正在操作的面板或清單卡，只換這次算出的內容。
  const cards = page.querySelectorAll("#zone-panel, .zv-search-group");
  page.replaceChildren(...parts);
  for (const card of cards) {
    const next = $(card.id);
    if (!next || card.dataset.zones !== next.dataset.zones || card.dataset.mode !== next.dataset.mode) continue;
    card.replaceChildren(...next.childNodes);
    next.replaceWith(card);
  }
  if (slotView && $("zone-slot")?.dataset.view === slotView) $("zone-slot").scrollTop = slotScroll;
  watchPickerSparks(page);
  const mapPane = page.querySelector(".zv-mapwrap");
  if (mapPane) mapPane.scrollTop = mapScroll;
  const scrollBody = page.querySelector(".zv-panel-body");
  const samePanel = scrollBody && scrollZone === selected.join(" ") && scrollMode === draft?.mode;
  const focusedRow = samePanel && rowOffset !== null ? $(focused) : null;
  if (samePanel) {
    scrollBody.scrollTop = panelScroll;
    const side = scrollBody.closest(".zv-side");
    if (side) side.scrollTop = sideScroll;
    const scroller = [scrollBody, side].find(node => node && node.scrollHeight > node.clientHeight);
    if (scroller && focusedRow?.getClientRects().length) {
      scroller.scrollTop += focusedRow.getBoundingClientRect().top - scroller.getBoundingClientRect().top - rowOffset;
    }
  }
  // 剛選了另一組區（面板是新的）：面板標題那一段在右欄看得到的範圍下面（視窗矮、頁底兩列時）就把右欄捲到剛好看得到它；
  // 同一組區的重畫照上面還原，不動（#2010）。
  if (scrollBody && !samePanel && scrollZone !== selected.join(" ")) {
    const side = scrollBody.closest(".zv-side"), head = page.querySelector("#zone-panel .zv-panel-head");
    const over = side && head ? head.getBoundingClientRect().bottom - side.getBoundingClientRect().bottom : 0;
    if (over > 0) side.scrollTop += over + 8;
  }
  // 材料偏好或判決晚到時，鍵盤仍能在同一區的材料列打開選項。
  const focusedOptions = samePanel && optionsId ? $(optionsId)?.firstElementChild : null;
  const again = focusedRow ?? focusedOptions ?? (typing || ["zone-cut-", "zone-panel-mode-", "zone-panel-material-", "zone-tab-", "zone-list-"].some(prefix => focused.startsWith(prefix)) ? $(focused) : null);
  again?.focus({preventScroll: true});
  // 放回去的是新畫的一格，原本的反白帶不過來（數字格讀不到選取範圍）。那一格畫的是原值（草稿裡沒有它的字，沒有 typed 記號）
  // ＝使用者進了格子還沒打字：整格反白，跟 Tab 進去時一樣，接著打的字換掉舊值——不然黏在舊值後面，12.5 打 20 變成 12.520（#1231）。
  // 畫的是打到一半的字就不動：游標在字尾，接著打的字接在後面。
  if (again instanceof HTMLInputElement && (again.type === "number" || focused === "zone-panel-depth") && !again.dataset.typed) again.select();
  if (again instanceof HTMLInputElement && active instanceof HTMLInputElement &&
      (focused === "zone-panel-picker-search" || (focused === "zone-panel-depth" && again.dataset.typed))) {
    again.setSelectionRange(active.selectionStart, active.selectionEnd, active.selectionDirection);
  }
  window.scrollTo(0, scrolled);
}
// 房間還畫不出來（尺寸沒填好）：骨架照樣在，畫布寫要先填什麼，兩顆都按不下去。
function needParts(head, back) {
  head.append(back);
  const need = el("p", "zv-need", "先把房間的長、寬、高都填好正數，才畫得出這間房。");
  const canvas = el("div", "zv-mapwrap"); canvas.append(need);
  const keys = window.zoneFrame.keyRow({items: [], total: "還沒有房間", tools: [back]}); keys.id = "zone-keys";
  const {main} = window.zoneFrame.shell({head: el("div"), keys, canvas, nav: el("div", "zf-nav"), body: el("div", "zv-side")});
  const {WORDS} = window.zoneFrame, off = {text: WORDS.calc, disabled: true, act: "calc"};
  const bar = window.zoneFrame.foot({state: {head: "先把房間尺寸填好", left: off, right: {text: WORDS.go, disabled: true}}, beside: el("span"), lines: [],
    ids: {head: "zone-foot-head", left: "zone-page-calc", right: "zone-page-search"}});
  bar.id = "zone-result";
  return [head, main, bar];
}
function overviewParts() {
  const {head, back} = pageHead();
  const {wallSize} = window.elevationGeometry;
  if (!scheme || !inputDefaults || Object.keys(wallNames).some(wall => !wallSize(wall))) return needParts(head, back);
  // 換了方案（打開別份、從範本開新的）：上一份選的區、面板上點的都不算數。
  if (seenGeneration !== zoneDesignGeneration) { seenGeneration = zoneDesignGeneration; sidesCut = null; previousZone = null; selected = []; draft = null; draftTouched = false; holding = false; keptRule = null; keptRuleZone = null; unsaved = symmetryEditGeneration === zoneDesignGeneration; keptSaid = ""; faceOpen = null; lastFace = null; only = null; returning = takeLeftFace(); }
  const roles = overviewRoles();
  const room = {Lx: wallSize("floor")[0], Ly: wallSize("floor")[1], Lz: wallSize("x0")[1]};
  const depth = roles.front[0] === "x" ? room.Lx : room.Ly, across = roles.front[0] === "x" ? room.Ly : room.Lx;
  head.append(el("p", null, `你的聆聽室，深 ${shownMetres(depth, 2)} × 寬 ${shownMetres(across, 2)} × 高 ${shownMetres(room.Lz, 2)} 公尺`));
  const faces = Object.fromEntries(overviewFaceKeys().map(wall => [wall, faceZones(wall)]));
  const byId = new Map(Object.values(faces).flat().map(item => [item.id, item]));
  // 「其他牆面」不自己翻：定下來的那一種還有區照著，就一直是它（見 inferOtherWalls）。
  const ruled = ruleZones(faces, roles);
  if (keptRuleZone) { keptRule = ruled.find(item => item.id === keptRuleZone)?.method ?? keptRule; keptRuleZone = null; }
  const inferred = inferOtherWalls(ruled, keptRule);
  keptRule = inferred.rule?.key ?? null;
  const earlier = view?.byId;
  view = {roles, room, faces, byId, inferred, list: zoneSearchList(searchZones(faces, roles), inferred.rule?.key)};
  // 選的區那一面重切過（#1262）：代號不在了，或同一個代號換成另一塊長方形（自動補滿的區重新編號），就不再算選著、講一句——
  // 不然小框還沒套用的改動會套到另一塊上。同一份方案裡代號只會因為切面而消失（換方案上面那一行已先清掉選取）。
  // 比方案裡的座標（不比畫面座標：只改房間尺寸時整面一區、鏡像面的畫面座標會跟著變）。一區都不剩，面板與草稿也收起來。
  const shape = item => JSON.stringify([item.zone.area, item.zone.u_m ?? null, item.zone.v_m ?? null]);
  const moved = selected.filter(id => !byId.has(id) || (earlier?.has(id) && shape(earlier.get(id)) !== shape(byId.get(id))));
  selected = selected.filter(id => !moved.includes(id));
  if (moved.length) {
    const lost = !selected.length && draftTouched;  // 草稿只在一區都不剩時才丟
    keptSaid = `剛才選的區有 ${moved.length} 區那一面重切過，已經不是原來那一塊，不再算選著${lost ? "；小框還沒套用的改動放掉了" : ""}，要的話重新選`;
  }
  if (!selected.length) { draft = null; draftTouched = false; }
  // 圖上只在另外指定的區（與天花、地板）寫材料名。
  const apart = new Set(inferred.special.flatMap(group => group.zones.map(item => item.id)));
  for (const item of byId.values()) { item.apart = apart.has(item.id); item.named = item.wall === "floor" || item.wall === "ceiling" || item.apart; }
  pairing = readPairing(byId);
  if (!pairing.missed.length) symmetryDetail = false;
  // 三種看法（#2099）：可以轉的 3D 房間（#1342 定稿，zone_3d.js）、展開圖、單面。前兩種選哪一種記在這台瀏覽器。
  if (faceOpen && !faces[faceOpen]) faceOpen = null;
  if (returning && Object.hasOwn(faces, returning)) { lastFace = faceOpen = returning; returning = null; }
  else if (zoneFacesReady()) returning = null;  // 面名都回來了還是沒有那一面：照預設的看法
  if (!tallyMissing() && ![...byId.values()].some(item => item.shown === only)) only = null;  // 那一類一區都不剩：回到全部
  if (sidesCut && !sidesCut.busy && sidesCut.mark !== sidesMark()) sidesCut = null;  // 看圖的時候方案換過：這張圖不算數
  if (sidesCut?.reply) return sidesParts(head);
  const now = faceOpen ? "face" : window.zone3d && !window.zone3d.flatChosen() ? "3d" : "flat";
  const canvas = el("div", "zv-mapwrap");
  let title = "全部", sub = "點一區就能改，點字母看那一面。", tools = [];
  if (now === "face") {
    const drawing = faceDrawing(faceOpen, faces, roles, room);
    title = zoneFaceName(faceOpen); sub = `${shownMetres(drawing.width, 2)} × ${shownMetres(drawing.height, 2)} m`;
    canvas.append(drawing.map, ...lockedLine(faces[faceOpen] ?? []));
    tools = stepTools();
  } else if (now === "flat") {
    const {map, tools: places, W, H} = drawMap(faces, roles, room), box = el("div", "zv-map-box");
    box.append(map, ...faceTools(places, W, H));
    canvas.append(box, flatNotes());
  } else {
    const seat = scheme.receiver_set?.points?.find(point => point.role === "primary")?.position_m;
    const markers = [...Object.values(scheme.speakers ?? {}).filter(item => [item?.x, item?.y, item?.z].every(Number.isFinite))
      .map(item => ({point: [item.x, item.y, item.z], label: "喇叭"})), ...(seat ? [{point: seat, label: "主位"}] : [])];
    const picture = window.zone3d.view({faces, room, selected, size: canvasSize(),
      toggle: (id, wall) => openFace(wall, id), words: item => hoverWords(item), markers, scene: scheme, dim: filteredOut, hover: lightRow, redrawn: lightZones});
    canvas.append(picture);
    tools = window.zone3d.tools(renderZoneOverview);
  }
  const bar = el("div", "zv-facebar"), name = el("strong", null, title); name.id = "zone-head-title";
  bar.append(name, el("span", "zf-sub", sub), ...placementTag(), ...(unsaved && window.autosaveStuck?.() ? [unsavedLine()] : []));
  const top = el("div"); top.id = "zone-head"; top.onmousedown = holdCutPress;
  top.append(bar, viewSwitch(now, roles), cutButton(roles));
  // 右欄下半：左右對稱在最上面；沒選區時是「現在貼的」清單，選了就換成那幾區的「改一區」面板，一次只有一件事。
  const side = el("div", "zv-side");
  side.append(symmetryBox());
  if (symmetryDetail) side.append(symmetryDetailCard());
  if (selected.length) side.append(panelCard());
  else side.append(listCard(now));
  for (const tool of tools) tool.classList.add("zf-tool");
  back.classList.add("zf-tool-link");
  const {main, side: column} = window.zoneFrame.shell({head: top, keys: legendRow(faces, roles, [...tools, back]), canvas, nav: miniPlanNav(faceOpen), body: side});
  column.id = "zone-side";
  return [head, main, resultBar(side.querySelector("#zone-panel-apply")?.disabled)];
}
// 標頭右邊三種看法。3D、展開圖是整間房，單面是上次看的那一面（還沒看過就從前牆開始）。
function viewSwitch(now, roles) {
  const row = el("div", "zf-seg"); row.setAttribute("role", "group"); row.setAttribute("aria-label", "怎麼看");
  const views = [...(window.zone3d ? [["3d", "3D", "zone-3d-perspective", () => showWhole(false)]] : []), ["flat", "展開圖", "zone-tab-flat", () => showWhole(true)],
    ["face", "單面", "zone-view-face", () => openFace(faceOpen ?? (view.faces[lastFace] ? lastFace : roles.front))]];
  for (const [key, words, id, run] of views) {
    const item = button("", words, id, steer(run));
    item.setAttribute("aria-pressed", String(now === key));
    row.append(item);
  }
  return row;
}
// 標頭最右邊那一顆：在正在看的那一面（整間房時從前牆開始）就地打開立面圖畫框；切區中再按一次收起來、停在那一面。
function cutButton(roles) {
  const wall = faceOpen ?? roles.front;
  const cut = button("zf-cut", "切區", "zone-tab-cut", event => {
    if (!cutting) cutFace(wall, "zone-tab-cut");
    else if (!(event.detail && cutting.pressBusy)) action(finishCut);
  });
  cut.setAttribute("aria-pressed", "false");
  cut.title = `在${zoneFaceName(wall)}畫框切區`;
  return cut;
}
// 小俯視圖右邊那一行：這一面（沒有是全房）幾區最佳化材料；沒有答案時寫檢查中、無法確認，不報數字。
function faceCount(wall) {
  const missing = tallyMissing(), items = wall ? view.faces[wall] ?? [] : [...view.byId.values()];
  return {title: wall ? zoneFaceName(wall) : "選一面", note: missing ? missing.word
    : `${wall ? "" : `${zoneFaceKeys().length} 面，`}${items.filter(item => item.shown === "search").length} / ${items.length} 區最佳化材料`};
}
// 滑過字母、清單上的面名：只換那一行字，離開回到正在看的那一面（沒有是全房）。
function hoverFace(wall, on) {
  const {title, note} = faceCount(on ? wall : cutting?.wall ?? faceOpen);
  if ($("zone-mini-now")) { $("zone-mini-now").textContent = title; }
  if ($("zone-mini-note")) $("zone-mini-note").textContent = note;
}
// 右欄上半：全頁只從這裡換面（zone_mini_plan.js）。切區中按別面就換切那一面。
function miniPlanNav(wall) {
  const known = zoneFaces(), keys = zoneFaceKeys(), {title, note} = faceCount(wall);
  const faces = keys.map(key => ({key, letter: zoneFaceLetter(key), name: zoneFaceNaturalName(key), edge: known[key]?.edge ?? null}));
  const seat = scheme.receiver_set?.points?.find(point => point.role === "primary")?.position_m;
  const marks = Object.keys(known).length ? [...Object.values(scheme.speakers ?? {}).filter(item => [item?.x, item?.y].every(Number.isFinite)).map(item => ({kind: "speaker", point: [item.x, item.y]})),
    ...(seat ? [{kind: "seat", point: seat}] : [])] : [];
  const nav = window.zoneMiniPlan.build({faces, marks, current: wall, whole: !wall && !cutting, ready: zoneFacesReady(), title, note, hover: hoverFace,
    pick: key => steer(() => openFace(key), key)(), all: steer(() => showWhole(false))});
  nav.id = "zone-mini-plan"; nav.onmousedown = holdCutPress;
  return nav;
}
// 單面時圖例列右邊：順著字母看上一面、下一面。
function stepTools() {
  const keys = zoneFaceKeys(), at = keys.indexOf(faceOpen);
  return [["zone-face-prev", "‹ 上一面", -1], ["zone-face-next", "下一面 ›", 1]].map(([id, words, step]) => {
    const wall = keys[(at + step + keys.length) % keys.length], item = button("", words, id, () => { openFace(wall); $(id)?.focus({preventScroll: true}); });
    item.title = zoneFaceName(wall);
    return item;
  });
}
// 這一面鎖著的門窗（#2010）：圖上寫一句「已鎖，限可拆做法」，點名哪幾區。疊在圖上，不佔高度。
function lockedLine(items) {
  const locked = items.filter(item => item.locked);
  if (!locked.length) return [];
  const line = el("p", "zv-face-lock"); line.id = "zone-face-lock";
  line.append(openingPanel.lockIcon(), `${locked.map(item => item.label.name).join("、")} ${OPENING_LOCKED_WORDS}`);
  return [line];
}
// 只看門窗時右欄的清單：圖例「門窗」那幾區，每一扇一列（哪一面、區名、門或窗、鎖的狀態），點一列打開那一面並選它。
function openingList(faces) {
  const list = el("div", "zv-faces zv-opening-list"); list.id = "zone-opening-list";
  for (const wall of zoneFaceKeys()) for (const item of (faces[wall] ?? []).filter(zone => zone.shown === "opening")) {
    const row = button("zv-face-row zv-opening-row", "", `zone-opening-row-${item.wall}-${item.key}`, () => openFace(item.wall, item.id));
    const status = openingStatus(item);
    row.dataset.state = status.state; row.dataset.zones = item.id;
    const words = el("span", "zv-face-count", status.text);
    row.append(el("span", "zv-face-name", `${zoneFaceName(item.wall)} ${item.label.name}`), words);
    if (status.state === "locked") words.prepend(openingPanel.lockIcon());
    linkRow(row, [item.id]);
    list.append(row);
  }
  return list;
}
// 從 02 採用某一組擺位進來（URL ?step=03&scheme=…&placement=N，也同步寫 sessionStorage 的 aosr.placementPick）：
// 方案代號跟現在打開的這一份對得上、N 是 1 起算的正整數才寫「第 N 組擺位」；沒有、對不上、不是正整數都不寫，不猜（#2010）。
function placementTag() {
  const current = scheme?.scheme_id ?? $("save-id")?.value ?? "";
  const valid = (id, value) => id && id === current && /^[1-9][0-9]*$/.test(String(value ?? "")) ? Number(value) : null;
  const params = new URLSearchParams(window.location.search);
  let number = params.get("step") === "03" ? valid(params.get("scheme"), params.get("placement")) : null;
  if (number === null) {
    try {
      const stored = JSON.parse(sessionStorage.getItem("aosr.placementPick") ?? "null");
      number = stored && typeof stored === "object" ? valid(stored.scheme ?? stored.scheme_id, stored.placement) : null;
    } catch { number = null; }
  }
  if (number === null) return [];
  const tag = el("span", "zv-placement", `第 ${number} 組擺位`); tag.id = "zone-placement-pick";
  return [tag];
}
// 尺寸表那一頁右欄頂上的一排方格：看哪一面、回展開圖、切區（第 7 棒收掉尺寸表時一起拿掉）。這一頁自己換面只從小俯視圖。
function tabRow(roles, back) {
  const row = el("div", "zv-tabs seg"); row.setAttribute("role", "group"); row.setAttribute("aria-label", "右欄看哪一面");
  const tab = (label, id, onclick) => {
    const item = button("zv-tab", label, id, () => { window.openZoneOverview(); onclick(); });
    item.setAttribute("aria-pressed", "false");
    return item;
  };
  row.append(tab("全部", "dimension-zone-tab-all", () => showWhole(false)));
  for (const wall of zoneFaceKeys()) {
    const face = tab(zoneFaceName(wall), `dimension-zone-tab-${wall}`, () => openFace(wall));
    if (!zoneFacesReady()) face.disabled = true;  // 同右欄每一面那幾列（#1999）
    row.append(face);
  }
  const flat = tab("展開圖", "zone-page-open", () => showWhole(true));
  const cut = tab("切區", "dimension-zone-tab-cut", () => { openFace(roles.front); cutFace(roles.front, "zone-tab-cut"); });
  cut.title = `在${zoneFaceName(roles.front)}畫框切區`;
  // 工具三格（展開圖、切區、尺寸表）標 zv-tool：另起一層排在看哪一面那幾格下面（#2025 第 2 項，zone_overview.css）。
  for (const tool of [flat, cut]) tool.classList.add("zv-tool");
  back.className = "zv-tab zv-tool";
  back.setAttribute("aria-pressed", "true");
  if (window.zone3d) row.append(flat);
  row.append(cut, back);
  return row;
}
// 「全部」「展開圖」：關掉正視（選的那幾區放掉，同原本「← 回 3D」），換 3D 或攤平那一張。
function showWhole(flat) {
  returning = null;
  window.zone3d?.chooseFlat(flat);
  if (faceOpen) closeFace(); else renderZoneOverview();
}
// 打開一面的正視圖（設計稿 IA03b）：從每一面那一列進來不選區；從 3D 點一塊進來就選那一塊。
// 換面、關面一律讓還在等配對的那一下點區作廢：沒選區時也加一（#1468 分區 P3 L2：修前選取本來就空著就不加，
// 晚到的那一下在已經關掉的面選上那一區、打開面板）。
// 小框有沒套用的改動時（#2103）：去選著的那幾區自己那一面、回整間房只換看法，草稿留著；去別面、點別區就停下來講一句。
function openFace(wall, id = null) {
  if (!wall) return;
  returning = null;
  if (hasPendingDraft()) {
    const same = id ? selected.includes(id) : faceOpen === wall || selected.some(zone => zone.startsWith(`${wall}/`));
    if (!same) { holdDraft(); return; }
    lastFace = faceOpen = wall; selectionCleared++; renderZoneOverview();
    return;
  }
  lastFace = wall;
  if (faceOpen !== wall) { faceOpen = wall; if (selected.length) select([]); else selectionCleared++; }
  if (id) toggleSelected(id); else renderZoneOverview();
}
function closeFace() { faceOpen = null; if (selected.length && !hasPendingDraft()) select([]); else { selectionCleared++; renderZoneOverview(); } }
// 「最佳化材料 ›」跳走那一刻（zone_modes.js 的 leaveForSearch）記下單面正在看哪一面，回到同一間的 03 打開它，用過就丟（#2116）。
// 只在這個分頁、只記這一趟（沒開單面、或 name 是 null 就清掉）；3D 還是展開圖另外記在這台瀏覽器（zone_3d.js）。
const LEFT_FACE = "aosr.zoneLeftFace";
window.zoneLeaveFace = name => {
  try {
    if (name && overviewOpen && faceOpen) sessionStorage.setItem(LEFT_FACE, JSON.stringify({scheme: name, wall: faceOpen}));
    else sessionStorage.removeItem(LEFT_FACE);
  } catch { /* 記不了就回預設的看法 */ }
};
function takeLeftFace() {
  try {
    const left = JSON.parse(sessionStorage.getItem(LEFT_FACE) ?? "null");
    return left?.scheme === scheme.scheme_id ? left.wall ?? null : null;
  } catch { return null; } finally { window.zoneLeaveFace(null); }
}
// 單面選了一區：底下那一條線標離左、寬，左邊那一條標離地、高（離左、離地是 0 就不寫）。段落太短放不下字時往外寫，不互相壓。
function zoneDims(item, {ox, oy, scale, height, bottom, beside}) {
  const [a0, a1, b0, b1] = item.box, floor = oy + height * scale, x = value => ox + value * scale, y = value => floor - value * scale;
  const word = (id, text, attributes) => svg("text", {class: "zv-dim-word", id: `zone-dim-${id}`, ...attributes}, text);
  const wide = (a1 - a0) * scale, off = a0 * scale, high = (y(b0) + y(b1)) / 2 + 4;
  const marks = [svg("path", {class: "zv-dim", d: `M${ox} ${bottom}H${x(a1)}M${ox} ${bottom - 4}v8M${x(a0)} ${bottom - 4}v8M${x(a1)} ${bottom - 4}v8M${beside} ${floor}V${y(b1)}M${beside - 4} ${floor}h8M${beside - 4} ${y(b0)}h8M${beside - 4} ${y(b1)}h8`}),
    word("width", `寬 ${(a1 - a0).toFixed(2)}`, wide > 54 ? {x: x((a0 + a1) / 2), y: bottom + 16, "text-anchor": "middle"} : {x: x(a0), y: bottom + 16}),
    word("height", `高 ${(b1 - b0).toFixed(2)}`, {x: beside - 8, y: high, "text-anchor": "end"})];
  if (a0 > 0.005) marks.push(word("left", `離左 ${a0.toFixed(2)}`, off > 64 ? {x: x(a0 / 2), y: bottom + 16, "text-anchor": "middle"} : {x: x(a0) - 6, y: bottom + 16, "text-anchor": "end"}));
  if (b0 > 0.005) marks.push(word("floor", `離地 ${b0.toFixed(2)}`, {x: beside - 8, y: Math.max((y(b0) + floor) / 2 + 4, high + 16), "text-anchor": "end"}));
  return marks;
}
// 一面的正視圖：同一套畫區的方法（攤平那張的 drawWall／drawTile），放大到填滿畫布；底下寫寬度、左邊寫高度。
function faceDrawing(wall, faces, roles, room) {
  const {wallSize} = window.elevationGeometry, {W, H} = canvasSize();
  const role = WALL_ORDER.find(name => roles[name] === wall), corner = zoneCorner(wall);
  // 地板、天花照小圖的方向（上邊前牆）：寬＝前牆寬、高＝側牆長。斜牆跟牆一樣：寬＝斜牆寬、高＝房高。
  const [width, height] = role || corner ? wallSize(wall) : [wallSize(roles.front)[0], wallSize(roles.left)[0]];
  const left = 84, right = 50, top = 40, under = 78;
  const scale = Math.min((W - left - right) / width, (H - top - under) / height);
  const ox = left + (W - left - right - width * scale) / 2, oy = top + (H - top - under - height * scale) / 2;
  const map = svg("svg", {id: "zone-face-map", class: "zv-map zv-face-map", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${zoneFaceNaturalName(wall)}正視`});
  map.append(hatchDefs());
  if (role) drawWall(map, role, wall, faces[wall], ox, oy, scale);
  else if (corner) drawCorner(map, wall, faces[wall], ox, oy, scale);
  else drawTile(map, wall, faces[wall], tilePlan(roles, room, ox, oy, scale), roles, room, faces, wall === "floor" ? "從上往下看" : "方向同地板圖", null);
  const bottom = oy + height * scale + 26, beside = ox - 18;
  // 牆上只選了一區（左右對稱代選的不算）：那兩條尺寸線改標這一區離左、寬、離地、高；整面多大標頭那一行就有。
  const mine = selected.filter(id => !followed.includes(id)), one = (role || corner) && mine.length === 1 ? faces[wall].find(item => item.id === mine[0] && item.box) : null;
  if (one) map.append(...zoneDims(one, {ox, oy, scale, height, bottom, beside}));
  else map.append(svg("path", {class: "zv-dim", d: `M${ox} ${bottom}H${ox + width * scale}M${ox} ${bottom - 4}v8M${ox + width * scale} ${bottom - 4}v8M${beside} ${oy}V${oy + height * scale}M${beside - 4} ${oy}h8M${beside - 4} ${oy + height * scale}h8`}),
    svg("text", {class: "zv-dim-word", x: ox + width * scale / 2, y: bottom + 16, "text-anchor": "middle"}, `${shownMetres(width, 2)} m`),
    svg("text", {class: "zv-dim-word", x: beside - 8, y: oy + height * scale / 2 + 4, "text-anchor": "end"}, `${shownMetres(height, 2)}`));
  // 兩端接哪一面（#2010）：照立面圖真的方向（ZONE_VIEWS 的左右；斜牆照 zoneView），站在房間裡面向這一面看。
  const ends = role || corner ? zoneView(wall) : null;
  if (ends) {
    // 自己一行，不跟上面的尺寸疊；斜牆窄（切 0.3 公尺只剩四十多 px 寬）時兩端名字往外挪。點得到，鍵盤 Enter 也行。
    const middle = ox + width * scale / 2, spread = Math.max(width * scale / 2, 100);
    for (const [end, x, anchor, words] of [["left", middle - spread, "start", `◂ ${zoneFaceName(ends.left)}`], ["right", middle + spread, "end", `${zoneFaceName(ends.right)} ▸`]]) {
      const go = svg("text", {class: "zv-neighbour", id: `zone-face-${end}-end`, "data-wall": ends[end], x, y: bottom + 36, "text-anchor": anchor, tabindex: "0", role: "button", "aria-label": `看${zoneFaceName(ends[end])}`}, words);
      go.addEventListener("click", () => openFace(ends[end]));
      go.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); openFace(ends[end]); } });
      map.append(go);
    }
  }
  return {map, width, height};
}
// 視窗大小變了：圖照新的畫布重畫（切區中借來的立面圖自己會縮，不動）。
let drawnSize = "";
window.addEventListener("resize", () => requestAnimationFrame(() => {
  const {W, H} = canvasSize(), size = `${W}x${H}`;
  if (!overviewOpen || cutting || size === drawnSize) return;
  drawnSize = size;
  renderZoneOverview();
}));
// 同一區隨尺寸移動，讓上次選取的幾何跟上。若先前已經真的重切，保留原快照交 #1262 判斷。
window.zoneOverviewResized = (wall, zone, next) => {
  const prior = view?.byId.get(`${wall}/${zone.id}`);
  if (prior && prior.zone.area === zone.area && sameList(prior.zone.u_m, zone.u_m) && sameList(prior.zone.v_m, zone.v_m))
    prior.zone = {...zone, ...next};
};
window.renderZoneOverview = renderZoneOverview;
document.addEventListener("material-preferences", () => {
  if (overviewOpen && ["search", "fixed"].includes(draft?.mode)) renderZoneOverview();
});
document.addEventListener("material-preferences-error", event => {
  if (overviewOpen) zoneNote(event.detail, "notice");
});
// 候選清單那一次判決（candidatePreview）回來了沒：沒在問、回來了、或問壞了都算。這支程式包在函式裡，外面讀不到那個變數；
// 考卷點列上的東西、量尺寸之前靠這一支等重畫做完（#1436：讀不到時「等判決」永遠當成已經回來）。
window.zoneCandidatesSettled = () => candidatePreview === null || candidatePreview.rows !== undefined || candidatePreview.problem !== undefined;
window.openZoneOverview = id => {
  // 還沒開任何方案（空畫面）：沒有房間可以貼，頂列點 03 也停在「從一份範本開始」，不露開機範本的房間。
  if (document.body.dataset.inputStart === "empty") return;
  window.showInputStep?.("03");  // 這一頁屬於 03 材料：關掉回來停在 03
  if (!overviewOpen) {
    overviewReturnY = window.scrollY;
    if (!sidesCut?.busy) sidesCut = null;
    window.materialPreferences.load();
  }
  overviewOpen = true; pageSaid = ""; pendingNote(false);
  renderZoneOverview();
  if (id && view?.byId.has(id)) pick([id]);
  window.scrollTo(0, 0);
};
// 輸入頁訊息列每寫一句（app.js 的 say）就叫一次：警示照抄到這一頁，換成成功的一句就拿掉。
// 這一頁打開時從空的開始（上面那一行）：打開之前輸入頁講過的話不帶進來。
// 方案與每一區的做法都存進檔案了（自動存檔，或「最佳化材料 ›」先存的那一步）：那一句拿掉。mark 是存的那一刻的改動號碼，
// 存的路上又改過就照留「還沒存」，下一次自動存檔再存。
// 右欄有沒套用的改動（換方案、離頁前要問；逐塊審主線第五步 H4）。
window.zoneDraftPending = () => hasPendingDraft() || Boolean(cutting?.box);  // 切區收著、還沒切下來的框也算
window.zonePageHasEdits = () => unsaved && (seenGeneration === zoneDesignGeneration || symmetryEditGeneration === zoneDesignGeneration);
window.zonePageSaved = (mark) => {
  if (mark !== undefined && mark !== unsavedMark) return;
  // 只有「改的還沒存進檔案」那一句掛著才重畫：自動存檔每存一次就重畫，會換掉使用者正在點的區、正在打的格子。
  const shown = unsaved && Boolean(window.autosaveStuck?.());
  symmetryEditGeneration = null; unsaved = false;
  if (shown && overviewOpen) renderZoneOverview();
};
window.zoneEditMark = () => unsavedMark;
window.zoneUnsavedLineChanged = () => { if (overviewOpen) renderZoneOverview(); };
// 刪掉開著的那一份（app.js 的 openAfterDelete）：這一頁畫的是刪掉的那一份，先關掉回輸入頁。
window.closeZoneOverview = () => { if (overviewOpen) closeOverview(); };
window.zonePageSay = (text, kind) => {
  const next = kind === "notice" ? text : "";
  if (next === pageSaid) return;
  pageSaid = next;
  if (cutting) refreshCutFoot(); else renderZoneOverview();
};
// 「最佳化材料 ›」被還在路上的一批改動擋下（zone_modes.js 的 sendToSearch，#1188 第 6 條）：那一批落地後平面圖檢查通過，
// 訊息列換成成功的一句、上面那一支會把警示拿掉——被擋的那一次什麼都沒存、沒跳頁，那一句不能跟著不見。
// 留到使用者下一次真的按到東西（滑鼠或鍵盤按出來的 click，落在控制項上；頁面程式自己發的不算）為止。整頁還鎖著的時候按的不算：
// 那一下什麼都按不到（點擊落在頁面底層），那一批也還在路上，這時清掉、落地後就看不到了。換方案也清（重畫時看做法換過幾次）；
// 打開這一頁不必另外清：用按鈕打開（立面圖那一顆、方案那一節那一顆）時那一下 click 已經先清過；
// 帶著方案名的連結進來（app.js 的 openZonesFromLink，#1198）是整頁重新載入，本來就是空的。
// 按下去那一刻只就地改那一行、不重畫整頁：重畫會把正在被按的那一顆換掉。
// 按到的要是真的控制項（按鈕、連結、格子、下拉、摺疊、圖上的區）：點說明文字、空白處不算（#1468 分區 P3 #1196-b）。
const KEPT_CONTROLS = "button, a[href], input, select, textarea, summary, label, [role=button], [role=radio], [role=checkbox], [role=option]";
function forgetKept(event) {
  if (!event.isTrusted || !keptSaid || inputBusy) return;
  if (!(event.target instanceof Element) || !event.target.closest(KEPT_CONTROLS)) return;
  // 輸入頁訊息列照抄過來的那一份是同一句：一起拿掉，不然拿掉留著的那一句之後又照抄那一份露出來；不同句的新警示照留。
  if (pageSaid === keptSaid) pageSaid = "";
  keptSaid = "";
  const line = $("zone-page-said");
  if (line && saidWords()) line.textContent = saidWords(); else line?.remove();
}
window.zonePageKeep = text => { keptSaid = text; renderZoneOverview(); };
document.addEventListener("click", forgetKept, true);
// 尺寸表共用主頁的工具列。立面重畫時同步牆名，按切區一律從前牆開始。
window.renderDimensionTabs = () => {
  const here = button("zv-tab", "尺寸表", "dimension-current", () => {});
  $("zone-methods-row").replaceChildren(tabRow(overviewRoles(), here));
};
})();
