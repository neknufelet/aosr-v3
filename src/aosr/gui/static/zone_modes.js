/* 每一區的做法（#1105，#1082 第 1-3 段）：每一區（畫的、自動補的、整面一區）是「指定材料」「沒圈，用初始材質」「最佳化材料」
   （設計檔裡叫 fixed／keep_original／search）；最佳化材料的區一律存一份明確清單（allowed）。
   #1265 單元 3 之二第二趟起輸入頁那張舊做法表拆了：做法、材料、候選、最深都在「這間房貼什麼」那一頁的小框改（zone_overview.js，
   換材料走 /api/zone-material/batch），輸入頁第 2 段右欄只列出來看（wall_section.js）；這一支留著做法的狀態、材料庫、共用的字與「開始挑材料」。
   做法存在設計設定（/api/designs，跟方案同名、跟著方案存）。材料選單讀材料庫（/api/materials），不另做一份。
   設計設定整份原樣帶著走（原方案、之後的段加的欄位都不丟），只改做法管的那幾格。 */
let zoneDesign = null;
let zoneDesignStored = false;
let zoneDesignNote = "";
// 伺服器上那一份設計設定讀不到（壞檔或連不上）：這一頁不准存回去，免得一份空的蓋掉原本每一區的做法。
let zoneDesignBroken = false;
// 伺服器說分區位置檔壞了、存一次就會重建（讀做法那一下回的那一句 notice）：做法內容為空、也從來沒存過時，這一頁照樣要把做法本文
// 送出去，不然位置檔永遠不會重建（審查 #1468 第 4 條：修前空做法省略本文，壞檔一直留著）。存好之後伺服器重建了就清掉。
let zonePlacesBroken = false;
// 最近一次存方案時每一區的做法有沒有存成（沒設過、不必寫也算存成）；「開始挑材料」靠它決定跳不跳。
let zoneDesignSaved = false;
// 頁面上那一份做法換過幾次（每打開一份方案算一次）：存檔途中使用者換了方案，晚到的回覆不准把舊做法寫回來。
let zoneDesignGeneration = 0;
// 伺服器上那一份設計設定是哪一份方案的哪一版（打開、存好時伺服器回的）：存回同一份時帶回去，別的分頁先存過就被擋（#1109 r1-3）。
let zoneDesignVersion = {name: null, version: null};
// 打開（或存好）時手上那一份做法長什麼樣：算過的那一份沒改過就不送（prepareZoneDesignSave）。
let zoneDesignOpened = null;
let zoneLibrary = null;
let zoneLibraryProblem = "";
// 預覽那一份材料的版號另記；材料內容會送去畫曲線，不能多帶版號欄位。
let zoneLibraryVersions = new Map();
// 內建材料的代號（材料庫那一頁標 builtin 的那幾筆）：另外記一份，不塞進材料本身（材料會原樣送回伺服器驗）。
let zoneBuiltinIds = new Set();
// 每一組材料的標題（伺服器 material_surfaces.GROUP_WORDS）；小框「顯示全部材料」打開才列不是這一面用的那幾組。

let zoneNoteText = "";
let zoneNoteKind = "";
// 「開始挑材料」（sendToSearch）沒送出去的那一句：{text, kind, generation}。輸入頁寫在頁底那顆鈕底下（zone-to-search-note，
// renderSearchAction），「這間房貼什麼」那一頁照舊寫在 zone-page-note（同一句，zoneNote 寫的）；下一次有別的回話（zoneNote）、
// 換牆、換方案就拿掉。兩種句子收的時機不同（#1265 單元 3 之二收尾第二趟 B1）：
// - 看著限制判決寫的（沒檢查成、超過限制、只放了固定成品、鋼板貼棉）：寫的時候記下那時問到第幾次限制判決（generation），
//   之後又問了一次、新的那一份畫上去了，那一句講的是舊的樣子，收掉（收尾追加第 2 條）。按下去那一次存檔自己問的那一份不算之後。
// - 講存檔結果的（做法沒存成、存檔途中換了方案、搜尋頁沒打開）：generation 是 null，判決再來幾份都不收——解鎖後自動補問的預覽
//   換了牆名、重問限制，那一份跟存檔沒有關係；做法下一次存成了才收（prepareZoneDesignSave）。
// 收的時候那一頁的回話一起收（dropSearchSaid，第二趟 D2）：zoneSearchSaid 在，zone-page-note 寫的就是它（別的回話會先把它清掉）。
let zoneSearchSaid = null;
// 同一份方案上次套用的候選清單，給新開的區當起點。
let zoneLastAllowed = null;
// 選的跟原牆一模一樣、做法自己跳成「沒圈，用初始材質」的區（#1175／#1176）：那一區自己寫為什麼（八區的牆上，回話那一行常在畫面外）。
// #1265 單元 3 之二第二趟起寫在第 2 段右欄那一區底下（wall_section.js），由「這間房貼什麼」小框套用時記（zone_overview.js 的 applyMethod）。
// 「牆/區」→ {label：選的那一筆的名字, material：記下時那一區原本那一面的材料}。畫的時候只認 sameAsOriginalLabel：那一區原本那一面
// 跟記下時一樣才寫（#1265 單元 3 之二收尾追加第 5 條：之後「換原本的牆」、換構造預設、套實測阻抗改了原本那一面，
// 那一句講的就不是現在的樣子；從源頭比，不逐條路去清）。做法不另比（收尾植錯判走不到、拿掉）：改得到一區做法的只有 applyMethod
// （小框套用、改規則、改回跟其他牆面一樣三個入口 → setZoneSetting），它每套用一次照新的結果重記或拿掉；清掉再復原、重切（自動補的代號重編）、換方案（含從範本開新的）都整面清掉。
const zoneSameAsOriginal = new Map();
function rememberSameAsOriginal(wall, key, label) {
  const zone = zoneList(wall).find(item => zoneKey(item) === key);
  zoneSameAsOriginal.set(`${wall}/${key}`, {label, material: structuredClone(zone.material)});
}
function sameAsOriginalLabel(wall, key) {
  const said = zoneSameAsOriginal.get(`${wall}/${key}`);
  const zone = said ? zoneList(wall).find(item => zoneKey(item) === key) : null;
  return zone && sameMaterial(zone.material, said.material) ? said.label : null;
}
const ZONE_NONE = "none";
const WOOL_48K = "glass_wool_48k";
// 改成最佳化材料時一開始放的就是這三種內建玻璃棉＋不貼（#1176，跟老闆講好的起點，不隨材料庫多了幾筆而變）。
const THREE_WOOLS = [WOOL_48K, "glass_wool_24k", "glass_wool_96k"];
// 做法名稱六面同一句（#1176 用語表）：天花、地板沒有「原牆」，「不貼」那一種叫「初始材質」。
const ZONE_MODE_WORDS = {fixed: "指定材料", keep_original: "沒圈，用初始材質", search: "最佳化材料"};
const KEEP_WORDS = ZONE_MODE_WORDS.keep_original;
// 這一區原本的面怎麼叫（#1176 用語表）：牆面「原牆」、地板「原本的地板」、天花「原本的天花」；這一面本身叫牆面／地板／天花。
function originalFace(wall) { return {floor: "原本的地板", ceiling: "原本的天花"}[wall] ?? "原牆"; }
function faceWord(wall) { return {floor: "地板", ceiling: "天花"}[wall] ?? "牆面"; }

// 設計設定裡有沒有東西：每一區的做法、原方案、深度上限（房間預設與每面牆，#1111）任一樣有寫就算。
function designHasContent(design) {
  return Object.keys(design.zones || {}).length > 0 || design.original_scheme_id != null
    || design.room_max_depth_m != null || Object.keys(design.wall_max_depth_m || {}).length > 0
    || design.left_right_symmetry != null;  // 左右對稱關著（#1206；開著不寫這一格）
}
function freshZoneDesign() {
  return {schema_version: "aosr.zone_design.v1", scheme_id: scheme.scheme_id, zones: {}};
}
function designForEdit() {
  if (!zoneDesign) zoneDesign = freshZoneDesign();
  zoneDesign.zones ??= {};
  return zoneDesign;
}
// 區代號：矩形用自己的代號、整面一區用保留字（同伺服器 zone_design.zone_keys）。
function zoneKey(zone) { return zone.area === "rectangle" ? zone.id : "whole_wall"; }
function zoneList(wall) {
  return scheme.scene.surface_zones_by_wall?.[wall] ?? [{area: "whole_wall", material: wallMaterial(wall)}];
}
function zoneSetting(wall, key) { return zoneDesign?.zones?.[wall]?.[key] ?? {mode: "fixed"}; }
// 這一區（或貼層背後）那一塊被別的路換掉了（01 的初始材質、牆的種類、實測表）：「之前從材料庫選上去取代牆面的是哪一筆」
// 那一格不再講這一塊，拿掉（#1109 r1-1 審查：留著的話伺服器把換上的原牆也當成看不出原牆，分區頁也標成那一筆）。
// 貼層背後原牆的散射紀錄（#1109 r2-N2）講的也是換掉之前那一面，一起拿掉，不把舊牆的散射放到新換上的牆。
// 03「指定材料」選的那一筆（picked_entry）記的是這一區那一塊裸構造（貼了層的就是貼層背後那一塊，伺服器拿它比 material.wall），
// 那一塊換掉了也一起拿掉（逐塊審主線第二步 agy 第二輪 B04／N-01，Fable 審 H1：修前留著，伺服器拿新原牆去比舊那一筆，
// 說對不上、有深度上限的還把新原牆當選上去的那一塊算進總深，標紅擋開跑）。
function forgetReplacedEntry(wall, key) {
  const setting = zoneDesign?.zones?.[wall]?.[key];
  delete setting?.replaced_entry; delete setting?.mounted_wall_scattering; delete setting?.picked_entry; delete setting?.kept_wall;
}
// 「鋼板直接貼在棉上」的構造（#1208）：哪幾筆是、畫面上那幾句字，都是伺服器給的（/api/materials 的 reference_only：
// {ids, sentence, why, search_why, listed_why, map_words, band_hz…}；材料庫裡一筆都沒有就沒有這一格，這裡是 null）。
// 這一類不進程式最佳化：一區的清單不准「新加」這種代號，本來就存著的照樣留著、可以拿掉（伺服器開跑時會點名拒收）。
let zoneReference = null;
function referenceOnly(id) { return Boolean(zoneReference?.ids.includes(id)) && libraryEntry(id)?.kind !== "construction"; }
// 最佳化材料的清單裡程式真的會挑的那幾種（#1208：「鋼板直接貼在棉上」那一類不算）；「這間房貼什麼」小框「從 N 種裡選」
// 與第 2 段右欄「從 N 種裡挑」同一支（#1265 單元 3 審查設計洞 2）。
function pickableChoices(list) { return list.filter(id => !referenceOnly(id)); }
// 一份新清單裡這一類的代號，只留那一區本來就存著的（kept）。每一條會寫清單的路都過這一支。
function keepReferenceOut(next, kept) { return next.filter(id => !referenceOnly(id) || (kept ?? []).includes(id)); }
// 一區現在的材料是不是這一類：限制檢查的判決做成了就照伺服器依方案裡那一區實際構造判的（reference_zones，貼上去的與原牆
// 一起看；材料庫那一筆刪了也照樣認得，#1216 第 1 條）。判決在路上、或限制檢查本身沒做成（伺服器錯誤或斷線，那一份沒有
// reference_zones）時照材料庫認：貼上去的那一筆，或原本的面本身。原本的面本身是材料庫一筆多層構造（kind construction，
// 不是固定材料；zoneLibraryMatch 的後備只找固定材料）也照內容認（Astra 補審 #1247 第 6 條：沒動的原牆就是自己的鋼板黏泡棉）。
function zoneReferenceOnly(material, wall, key) {
  if (zoneLimitsFresh() && zoneLimits.status === "checked") return Boolean(zoneReference) && Boolean(zoneLimits.reference_zones?.[wall]?.includes(key));
  const own = originalMaterial(material);
  if ([libraryLabel(material, wall, key), zoneLibraryMatch(own, wall, key)].some(entry => entry && zoneReference?.ids.includes(entry.id))) return true;
  return own?.kind === "assembly" && (zoneReference?.ids ?? []).some(id => {
    const entry = libraryEntry(id);
    return entry?.kind === "construction" && sameMaterial(fixedSurface(entry), own);
  });
}
// 伺服器說開跑會拒收的那幾句（限制檢查順便回的 reference_only：一組一句 {id, zones: [{wall, zone}…], text}，字與順序都是
// 伺服器排的，這裡不接字）。一句是不是還「活著」只有這一支判斷（清單卡、頁底、兩顆「開始挑材料」都只吃這裡回的）：
// 它點名的區，恰好等於現在最佳化材料、清單去重排序後是同一份的所有區（方案裡有的），而且那份清單還有那一筆。
// （不是最佳化材料的區沒有清單，自己一堆、對不上任何一句。）
// 剛改過清單（取消那一筆、拆開、併進來）、新的檢查結果還沒回來時對不上，整句先不顯示，等新的結果回來再畫。
function referenceRefusals() {
  const groups = new Map();
  for (const [wall, zones] of Object.entries(zoneDesign?.zones || {})) {
    const keys = new Set(zoneList(wall).map(zoneKey));
    for (const [key, setting] of Object.entries(zones)) {
      if (!keys.has(key)) continue;
      const list = [...new Set(setting.allowed)].sort().join("\n");
      groups.set(list, [...(groups.get(list) ?? []), `${wall}/${key}`]);
    }
  }
  const alive = new Set([...groups].flatMap(([list, names]) => list.split("\n").map(id => `${id}\n${names.sort().join("\n")}`)));
  return (zoneLimits?.reference_only ?? []).filter(line => alive.has(`${line.id}\n${line.zones.map(({wall, zone}) => `${wall}/${zone}`).sort().join("\n")}`));
}
// 一區要寫進去的那一份，照存檔規矩收好（每一條寫做法的路都過這一支；kept 是這一區原本的清單）：
// - 最後一道（#1208）：新清單不准多出本來沒有的「鋼板直接貼在棉上」的構造；拿掉之後空了就只放不貼。
// - 這一區自己的可調範圍（#1199，ranges：材料代號 → {porous_m, cavity_m}）只給最佳化材料的區、只給清單裡有的那幾種：
//   做法換掉、清單拿掉那一種，那一份跟著拿掉；一種都不剩就整格不寫（伺服器不收空的，存檔也回到沒寫範圍的樣子）。
function settledSetting(setting, kept) {
  if (setting.mode !== "fixed" && "picked_entry" in setting) {
    setting = {...setting};
    delete setting.picked_entry;
  }
  if (setting.mode !== "search" && ("backing_entry" in setting || "backing_wall" in setting || "backing_scattering" in setting)) {  // 背後只給最佳化材料的區（#1330）
    setting = {...setting};
    delete setting.backing_entry; delete setting.backing_wall; delete setting.backing_scattering;
  }
  if (setting.allowed) {
    const allowed = keepReferenceOut(setting.allowed, kept);
    if (allowed.length !== setting.allowed.length) setting = {...setting, allowed: allowed.length ? allowed : [ZONE_NONE]};
  }
  if (setting.ranges) {
    const ranges = Object.entries(setting.ranges).filter(([id]) => setting.mode === "search" && (!setting.allowed || setting.allowed.includes(id)));
    if (ranges.length !== Object.keys(setting.ranges).length) {
      setting = {...setting};
      if (ranges.length) setting.ranges = Object.fromEntries(ranges); else delete setting.ranges;
    }
  }
  return setting;
}
function setZoneSetting(wall, key, setting) {
  const design = designForEdit();
  design.zones[wall] ??= {};
  design.zones[wall][key] = settledSetting(setting, design.zones[wall][key]?.allowed);
}
function zoneNote(text, kind) {
  zoneNoteText = text; zoneNoteKind = kind; zoneSearchSaid = null;
  // 六面一起看那一頁（zone_overview.js）結果列上面那一行。輸入頁舊做法表底下那一行跟著表拆了（#1265 單元 3 之二第二趟）：
  // 那幾個動作只有舊表按得到；輸入頁還按得到、會回話的是頁底「交給程式最佳化 ▸」，回話走 searchNote。
  const line = $("zone-page-note");
  if (line) { line.textContent = text; line.className = kind; }
}
// 「開始挑材料」的回話：那一頁照舊（zoneNote），輸入頁寫在頁底那顆鈕底下（renderSearchAction 讀 zoneSearchSaid）。
// byVerdict：這一句是看著限制判決寫的（講存檔結果的傳 false，見 zoneSearchSaid 上面）。
function searchNote(text, kind, byVerdict = true) {
  zoneNote(text, kind);
  zoneSearchSaid = {text, kind, generation: byVerdict ? zoneLimitsGeneration : null};
  renderSearchAction();
}
function dropSearchSaid() {
  zoneNote("", "");  // zoneNote 第一行就把 zoneSearchSaid 清掉
}

// 開舊方案：讀它的設計設定（沒有就是全部固定）；讀不到照講、不當成沒有。
// 先讀、後套：讀的時候不碰頁面狀態，打開方案時跟方案一起在鎖頁期間讀完，成功才一口氣套上（中間沒有等待點）。
async function fetchZoneDesign(name) {
  try {
    const data = await api(`/api/designs/${encodeURIComponent(name)}`);
    const stored = designHasContent(data.design);
    // notice：伺服器另外講的一句（分區位置檔壞了、存一次就會重建），跟對不上那一句寫在同一處。
    const note = [data.problems.length ? `設計設定有幾條跟方案對不上（下次儲存時拿掉）：${data.problems.join("；")}` : "",
      data.notice ?? ""].filter(Boolean).join("；");
    // schemeVersion：讀這一份做法時伺服器上的方案是哪一版（打開方案時拿來跟先讀到的方案比，app.js 的 openScheme）。
    return {design: data.design, stored, broken: false, placesBroken: Boolean(data.notice), note,
            version: {name, version: data.version ?? null}, schemeVersion: data.scheme_version ?? null};
  } catch (error) {
    return {design: null, stored: false, broken: true, version: {name: null, version: null},
            note: `每一區的做法讀不到（${errorText(error)}）：這一頁改的做法不會存回去，免得蓋掉原本存的；先處理好再重新打開方案`};
  }
}
function applyZoneDesign(state) {
  zoneDesignGeneration += 1;
  zoneDesign = state.design; zoneDesignStored = state.stored; zoneDesignBroken = state.broken;
  zonePlacesBroken = state.placesBroken ?? false;  // 沒帶這一格（舊呼叫端）：照舊當作不需要重建
  zoneDesignVersion = state.version ?? {name: null, version: null};  // 沒帶版本（舊呼叫端）：存回去不核
  // H7：方案有平面、設計設定還沒有「挑了哪幾面斜牆」這一格（舊資料）：打開那一刻照方案現有的斜牆材料記成挑的，
  // 之後伺服器自動補的斜牆不會被當成挑的而凍住；長方形方案不設這一格（存檔不多寫）。
  if (!state.broken && typeof scheme !== "undefined" && scheme?.scene?.plan) {
    if (!zoneDesign) zoneDesign = freshZoneDesign();
    if (!Array.isArray(zoneDesign.picked_corners))
      zoneDesign.picked_corners = Object.keys(scheme.scene.plan.corner_materials ?? {});
  }
  zoneDesignOpened = JSON.stringify(zoneDesign);
  zoneDesignNote = state.note; zoneNote("", ""); zoneLimits = null; renderCheckState(); zoneSameAsOriginal.clear();
  zoneLastAllowed = null;  // 「上一次的組合」不跨方案（審查 11-15）
}
// 做法這一次算存好了（寫了檔，或沒內容也沒存過、不用寫）：每一條這樣的路都只叫這一支（#1265 單元 3 之二收尾第三趟 E1）。
function zoneDesignWritten(mark) {
  zoneDesignSaved = true;
  window.zonePageSaved?.(mark);  // 「這間房貼什麼」那一頁的「改的還沒存進檔案」那一句（zone_overview.js）
  if (zoneSearchSaid?.generation === null) dropSearchSaid();  // 講存檔結果的那一句（做法沒存成…）：這一次存成了
  window.dropDesignUnsaved?.();  // 訊息列與「打開」旁邊講「每一區的做法沒存成」的那兩處（app.js）：自動存檔在背景補存好了也要拿掉
}
// 設計設定跟著方案一起存（整份換上，#1468 A-4：一次請求、伺服器同一把鎖裡兩份一起寫）；對不上方案的區先拿掉（伺服器會整份拒收），
// 原方案指到自己就清掉。從來沒設過任何一區、伺服器上也沒有這一份，就不寫（舊方案存檔不多出一個檔）。
// 分兩段（#1187）：按下儲存那一刻先把要送的那一份做好（這裡，沒有等待點）；回傳的 payload() 在送出那一刻才叫（只補上手上是哪一版），
// 拿到的是 null 就只送方案；finish(saved) 在伺服器回好之後叫，換上版本、清標記。中間隔著好幾個等待點，送出去的仍是按下那一刻的做法。
// 讀不到的那一份：只送方案，finish 丟錯（方案存好、做法沒存，呼叫的人照講「每一區的做法沒存成」）。
function prepareZoneDesignSave(name) {
  zoneDesignSaved = false;
  const mark = window.zoneEditMark?.();
  const nothing = {payload: () => null, finish: () => { zoneDesignWritten(mark); }};
  if (zoneDesignBroken) {
    return {payload: () => null, finish: () => { throw new Error("原本的設計設定讀不到，這次沒存每一區的做法（免得蓋掉原本存的）"); }};
  }
  // 算過（或正在算）的那一份、打開之後做法沒改過：不送。伺服器凍結了那一份的做法，送回去的又是網頁整理過的寫法
  // （補上准用清單、拿掉空的面與對不上的區），跟檔裡逐字不同就被當成改了而擋下，沒改也存不成、跳不了搜尋頁（審查 #1443 複查）。
  if (finishedNames.has(name) && zoneDesignStored && JSON.stringify(zoneDesign) === zoneDesignOpened) return nothing;
  const touched = zoneDesign && designHasContent(zoneDesign);
  // 沒內容、也沒存過：不寫檔。那一頁要是標過「改的還沒存」（例如左右對稱關了又開回來，#1206），這裡一樣要清掉那一句。
  // 伺服器說位置檔壞了、要存一次才會重建：空做法也要送（審查 #1468 第 4 條）。
  if (!touched && !zoneDesignStored && !zonePlacesBroken) return nothing;
  const design = structuredClone(designForEdit());
  // 送出那一刻的設計設定長什麼樣：存好回來時畫面上的已經又改過（自動存檔不鎖頁），就不拿送出的那一份蓋回去（審查 #1443 第 2 條）。
  const sent = JSON.stringify(zoneDesign);
  design.scheme_id = name;
  for (const wall of Object.keys(design.zones)) {
    const keys = new Set(zoneList(wall).map(zoneKey));
    for (const key of Object.keys(design.zones[wall])) if (!keys.has(key)) delete design.zones[wall][key];
    if (!Object.keys(design.zones[wall]).length) delete design.zones[wall];
  }
  if (design.original_scheme_id === name) design.original_scheme_id = null;
  if (design.wall_max_depth_m && !Object.keys(design.wall_max_depth_m).length) delete design.wall_max_depth_m;
  // 最佳化材料的區一律寫明確清單（#1176）：舊的沒寫清單（null）照這一面濾過的可調材料＋不貼寫回（5-06 改的契約）；材料庫沒讀全就照舊不寫。
  const everything = serverDefaultAllowed();
  for (const [wall, zones] of Object.entries(design.zones)) {
    for (const [key, setting] of Object.entries(zones)) {
      if (setting.mode === "search" && !setting.allowed && everything) zones[key] = {...setting, allowed: everything.filter(id => fitsHere(id, wall))};
    }
  }
  const generation = zoneDesignGeneration;
  return {
    // 送出那一刻才看手上是哪一版：前一次存檔回來換過的版本也算進去（等於以前做法那一支的 If-Match；null 不核）。
    payload: () => ({settings: design,
                     version: zoneDesignVersion.name === name && zoneDesignVersion.version ? zoneDesignVersion.version : null}),
    finish: saved => {
      // 先比方案換了沒，才記「存好了」：換開了別份，晚到的回覆不准把那一份記成存好（agy 工作筆記第 1 條）。
      if (generation !== zoneDesignGeneration) return;
      zoneDesignWritten(mark);
      if (JSON.stringify(zoneDesign) === sent) {
        // 存好換上的這一份只差名字（自動存成新的一份）與整理過的寫法，不算「下一個改動」：「清掉這一面」的復原照留（審查 #1443 復原那一條）。
        window.swapZoneDesignKeepingClearUndo(design);
        // 「沒改過」的比對基準只記送出去、伺服器收了的那一份：送的路上又改過，那一筆還沒進檔，不准被當成沒改而略過不送（審查 #1443 複查）。
        zoneDesignOpened = JSON.stringify(zoneDesign);
      } else {
        zoneDesignOpened = sent;  // 送的路上又改了：伺服器收的是送出那一刻的這一份（改回打開時的樣子也照樣要再送）
      }
      zoneDesignStored = true; zoneDesignNote = ""; zoneDesignVersion = {name, version: saved.zone_design?.version ?? null};
      zonePlacesBroken = false;  // 這一次存檔伺服器已經把位置檔重建了
    },
  };
}
// 各面交給搜尋的區有幾塊（只算現在切法裡還在的區）。
function searchZoneCount() {
  let count = 0;
  for (const [wall, zones] of Object.entries(zoneDesign?.zones || {})) {
    const keys = new Set(zoneList(wall).map(zoneKey));
    for (const [key, setting] of Object.entries(zones)) if (keys.has(key) && setting.mode === "search") count += 1;
  }
  return count;
}
function effectiveAllowedFor(wall, key, allowed) {
  return (zoneLimitsFresh() && zoneLimits.candidates?.[wall]?.[key]?.allowed) || allowed;
}
// 最佳化材料、扣掉限制檢查標成放不下的之後清單只放了固定成品的區（表上紅框那幾區，只算現在切法裡還在的）：
// 名字與原因列出來，處理好之前不准開始挑材料（#1176、#1178）。
function stuckZones() {
  const items = [];
  for (const [wall, zones] of Object.entries(zoneDesign?.zones || {})) {
    const keys = new Set(zoneList(wall).map(zoneKey));
    for (const [key, setting] of Object.entries(zones)) {
      if (!keys.has(key) || setting.mode !== "search") continue;
      const allowed = setting.allowed ?? serverDefaultAllowed();
      const problem = allowedProblem(allowed, effectiveAllowedFor(wall, key, allowed));
      if (problem) items.push({name: zoneCalled(wall, key), problem});
    }
  }
  return items;
}
function stuckZoneNames() { return stuckZones().map(item => item.name); }
function stuckWords(stuck) {
  if (!stuck.length) return "";
  if (typeof stuck[0] === "string") return `先處理${stuck.join("、")}的紅框（只放了固定成品，程式沒得選），處理好才能開始挑材料`;
  const names = stuck.map(item => item.name).join("、");
  const reasons = [...new Set(stuck.map(item => item.problem.replace(/。$/, "")))].join("；");
  return `先處理${names}的紅框（${reasons}），處理好才能開始挑材料`;
}
// 「開始挑材料」：搜尋頁讀的是存好的方案與做法，先照畫面存一份；兩樣都存成才跳過去，沒存成留在這頁照講。
// 鎖（app.js 的 holdInput）從存檔一路拿到離開這一頁（#1188 第 5 條，同「計算」把重讀清單包在鎖裡）：存好之後還要重讀清單、
// 搜尋頁也要一點時間才回來，那一段要是點得到、改得動，改的東西沒存就被帶去搜尋頁，搜尋頁讀到的比畫面上少。
async function sendToSearch() {
  const press = bottomPressed();
  // 按下那一刻開著的是哪一份：底下等縮放、等判決的時候人可能換開了別份，換了就不存不跳
  // （Astra 補審 #1268 第 4 條：在 A 按、等的時候開好 B，修前存 B、跳 B 的搜尋頁）。
  const pressedGeneration = zoneDesignGeneration;
  const switched = () => {
    if (zoneDesignGeneration === pressedGeneration) return false;
    searchNote("等檢查的時候換了方案，這一次沒有開始挑材料；要挑就在這一份再按一次", "notice", false);
    return true;
  };
  const cut = window.pendingMirrorCut?.();
  if (cut) await cut;
  const stuck = stuckZones();
  if (stuck.length) { searchNote(stuckWords(stuck), "notice"); return; }
  // 房間尺寸調整還在路上（#1266）：先等它落地，底下等到的限制判決才是照新尺寸重問的那一次。
  const resize = window.pendingRoomResize?.();
  if (resize) await resize;
  // 按下那一刻延後的那一次自動檢查（bottomPressed）先做完：它重問過限制，底下等到的才不是按下之前就收下的判決。
  await press.flushed;
  const limits = await settledZoneLimits();
  if (switched()) return;
  // 限制檢查沒過（沒檢查成、有超過的）：不存不跳，頁底照講，並停在問題上（check_state.js：捲到第一個標紅的區、焦點在頂條那一句）。
  if (limits?.status !== "checked") {
    searchNote(`限制沒檢查成（${limits?.message ?? "還沒檢查"}），先處理好再開始挑材料`, "notice"); await stopAtCheck("limits", press.pressed); return;
  }
  if (limitsRedCount()) {
    searchNote(limitsRedWords(), "notice"); await stopAtCheck("limits", press.pressed); return;
  }
  const stuckAfter = stuckZones();
  if (stuckAfter.length) { searchNote(stuckWords(stuckAfter), "notice"); return; }
  // 清單裡有「鋼板直接貼在棉上」的構造（#1208）：開跑一定被拒收，不存不跳，照伺服器那一句講。
  const refused = referenceRefusals();
  if (refused.length) { searchNote(refused.map(line => line.text).join("；"), "notice"); return; }
  if (inputBusy) {
    // 等限制檢查的時候又送了一批改動、還在路上：這一次不存不跳。那一批落地後平面圖檢查會換掉訊息列，
    // 「這間房貼什麼」那一頁另外留著這一句（zone_overview.js 的 zonePageKeep，#1188 第 6 條）。
    const refused = `${busyWords}，這一次沒有儲存；等它做完再按一次`;
    say(refused, "notice");
    window.zonePageKeep?.(refused);
    return;
  }
  // 存之前那一次平面圖檢查沒過（含連不上）：沒存、不跳，storeThen（app.js）在鎖放開之後停在問題上。
  await storeThen(press, async (stored, {generation, name}) => {
    const late = {passed: false};  // 等到上限了沒（refreshedOrLate 寫、refreshAfterSave 讀）
    await refreshedOrLate(refreshAfterSave(stored.message, late), late);
    // 鎖著的時候換不了方案；這一條是鎖漏掉時的第二道（同 pressedCopy 的 samePage）。
    if (generation !== zoneDesignGeneration) { searchNote(`存檔途中換了方案：「${name}」照樣存好，這次不跳搜尋頁`, "notice", false); return; }
    if (!zoneDesignSaved) { searchNote("每一區的做法沒存成，搜尋頁會讀到舊的做法：先處理好訊息列寫的問題再按一次", "notice", false); return; }
    await leaveForSearch(`/gradient?scheme=${encodeURIComponent(scheme.scheme_id)}`, scheme.scheme_id);
  }, () => ({generation: pressedGeneration, name: $("save-id").value}));
}
// 存好之後重讀清單（呼叫的人拿著鎖）：最多等跟搜尋頁一樣久（LEAVE_WAIT_MS）。方案與做法已經存好，清單一直不回也照樣往下走，
// 不把整頁鎖死（Astra 補審 #1196 第 3 條）。先回來的失敗照舊丟出去（holdInput 寫進訊息列、不跳頁）；等太久之後才失敗的不管，
// 那時已經往下走了，先接住免得變成沒人接的錯。等到上限那一刻記在 late.passed：之後才失敗的那一句不寫訊息列，不蓋掉往下走之後
// 寫的那一句（例如「搜尋頁還沒打開」；審查 L5）。
async function refreshedOrLate(pending, late) {
  pending.catch(() => {});
  let timer;
  try { await Promise.race([pending, new Promise(done => { timer = setTimeout(() => { late.passed = true; done(); }, LEAVE_WAIT_MS); })]); }
  finally { clearTimeout(timer); }
}
// 送出跳頁、等到離開這一頁（呼叫的人拿著鎖）：搜尋頁回來之前舊的這一頁還在畫面上。離開了這個等待就不會回來，鎖跟著頁面一起消失；
// 兩種情況會回來、把鎖放開：按「上一頁」時瀏覽器把這一頁原樣搬回來（pageshow），或等了一陣子還在這一頁（搜尋頁沒打開成；
// 伺服器關著時瀏覽器會換成錯誤頁、走不到這裡）。等多久是 window.LEAVE_WAIT_MS（app_shell.js，跟 02 寫回之後去 03 共用）。
async function leaveForSearch(url, name) {
  const generation = zoneDesignGeneration;
  const stayed = await new Promise(resolve => {
    // 回來了就把計時拿掉：不拿的話搬回來的這一頁照樣數完那十秒、叫 window.stop()，把回來之後的存檔、重讀攔掉（審查 #1443 複查）。
    let timer = null;
    window.addEventListener("pageshow", () => { clearTimeout(timer); resolve(false); }, {once: true});
    // 等太久：先把還在路上的跳頁取消，才放開鎖讓人接著改；不取消的話慢到的搜尋頁仍會把頁面帶走，
    // 搜尋讀到的是先前存的那一份（Astra 補審 #1196-2）。
    timer = setTimeout(() => { window.stop(); window.leavingAsked = false; resolve(true); }, window.LEAVE_WAIT_MS);
    window.leavingAsked = true;  // 存好了才走：app.js 的離頁那一問不跳（搬回來時 pageshow 放掉）
    window.location.href = url;
  });
  if (stayed) { searchNote("方案與每一區的做法都存好了，但等了一陣子搜尋頁還沒打開：再按一次「開始挑材料」", "notice", false); return; }
  // 從搜尋頁按「上一頁」回來：那邊可能改過每一區的做法（「原本的房間」那一格直接寫檔），手上這一份和它的版本都舊了，
  // 下一次存會被當成蓋掉別人改的、一直存不進去（審查 #1443 複查）。走之前剛存好、等的時候鎖著沒得改，重讀一次換上。
  // 讀不到（伺服器一時連不上）就留著手上這一份，不換成「讀不到、全部固定」：走之前剛存好的就是它，只是版本可能舊了。
  // 換上之後限制要重問一次（applyZoneDesign 把判決清掉了）：不問的話回來直接再按「開始挑材料」會說限制還沒檢查。
  const fresh = await fetchZoneDesign(name);
  if (generation !== zoneDesignGeneration || openedId !== name || fresh.broken) return;
  applyZoneDesign(fresh);
  renderWalls();
  refreshZoneLimits();
}
function renderSearchAction() {
  const count = searchZoneCount(), button = $("zone-to-search"), note = $("zone-to-search-note");
  const red = limitsRedCount(), stuck = stuckZones(), refused = referenceRefusals().map(line => line.text);
  const lockedEdit = finishedNames.has(openedId) && formHasEdits();
  button.disabled = !count || !!formRunning() || lockedEdit || red > 0 || stuck.length > 0 || refused.length > 0;
  const blocked = [...(stuck.length ? [stuckWords(stuck)] : []), ...refused, ...(red ? [limitsRedWords()] : [])];
  // 按了沒送出去的那一句（zoneSearchSaid）排在擋住的理由後面：擋住時那一句就是其中一條，照擋住的寫；沒擋才寫它，不被下一次重畫換掉。
  if (zoneSearchSaid?.generation != null && zoneLimitsShown > zoneSearchSaid.generation) dropSearchSaid();
  // 沒有要交的區（!count）鈕停用了：「…再按一次」那類話不寫在灰掉的鈕底下（審查設計洞 1）。
  const said = !count || formRunning() || lockedEdit || blocked.length ? null : zoneSearchSaid;
  note.className = blocked.length ? "limit-red" : said ? said.kind : "note";
  note.textContent = formRunning() ? "等這一次算完" : lockedEdit ? "改的正在存成新的一份" : blocked.length ? blocked.join("；") : said ? said.text :
    count ? `交出 ${count} 區最佳化材料；下一頁按「開始挑材料」才開始算` : "先到「這間房貼什麼」選區";

}
// 切完一面：自動補的代號每次重編，做法跟著 /api/zone-cut 回的 inherited（每一塊沿用了切之前哪一區的材料）走。
function remapZoneDesign(wall, inherited) {
  // 自動補的代號重編了：「改之前指定材料的那一筆」記的是舊代號，這一面的全部丟掉（不然會掛到別一塊上）。
  for (const name of [...zoneSameAsOriginal.keys()]) if (name.startsWith(`${wall}/`)) zoneSameAsOriginal.delete(name);
  const old = zoneDesign?.zones?.[wall];
  if (!old) return;
  const next = {};
  for (const [key, source] of Object.entries(inherited)) if (old[source]) next[key] = structuredClone(old[source]);
  if (Object.keys(next).length) zoneDesign.zones[wall] = next; else delete zoneDesign.zones[wall];
}

// 分區頁用的一筆（#1564 第 4 支）：伺服器替棉前面疊了板的可最佳化材料、可調 VPR 多給一份「交給搜尋」的樣子（row.search：
// 棉、棉厚、空腔、前面的層與它們佔的深度），這一頁照可最佳化材料排進勾選表與深度條；畫曲線送回材料庫原本那一筆（curve_entry）。
function zoneEntry(row) {
  const base = {...row.entry, basis: row.basis, placement: row.placement};
  if (!row.search) return base;
  return {...base, ...row.search, kind: "optimizable", source_kind: row.entry.kind, curve_entry: row.entry};
}
async function fetchZoneLibrary() {
  try {
    const data = await api("/api/materials");
    return {library: data.materials.map(zoneEntry),
            versions: data.materials.map(row => [row.entry.id, row.version ?? null]),
            builtin: data.materials.filter(row => row.builtin).map(row => row.entry.id),
            reference: data.reference_only ?? null,
            problem: data.user_file_problem ? `使用者材料庫讀不進來，選單只列內建材料：${data.user_file_problem}` : ""};
  } catch (error) {
    return {library: [], reference: null, problem: `材料庫讀不到：${errorText(error)}`};
  }
}
function applyZoneLibrary(state) {
  zoneLibrary = state.library; zoneLibraryProblem = state.problem;
  zoneLibraryVersions = new Map(state.versions ?? []);
  zoneBuiltinIds = new Set(state.builtin ?? []);
  zoneReference = state.reference ?? null;
}
async function loadZoneLibrary() { applyZoneLibrary(await fetchZoneLibrary()); }
function libraryEntries(kind) { return (zoneLibrary || []).filter(entry => entry.kind === kind); }
function assignableEntries() { return (zoneLibrary || []).filter(entry => entry.kind === "fixed" || entry.kind === "construction"); }
function fixedCandidate(entry) { return entry?.kind === "fixed" || (entry?.kind === "construction" && entry.backing !== "zone_wall"); }
function appendFixedCandidateNote(container, details, allowed) {
  if (!allowed.some(id => fixedCandidate(libraryEntry(id)))) return;
  const note = document.createElement("p");
  note.className = "zone-candidate-cost";
  note.textContent = "清單裡有整塊貼上去的材料。建替身時，每筆都要放進訓練，再多核對一次。"
    + "之後只要清單、深度上限、裝法或方案有改，就要重建替身。"
    + "存檔後，開跑前到第三階段搜尋頁按「預覽轉好的參數」，就能看到是否需要重建及原因。";
  const summary = document.createElement("p");
  summary.textContent = "固定款會多花訓練時間";
  container.append(summary);
  details.append(note);
}
function fixedSurface(entry) {
  if (entry.kind === "construction") {
    return entry.backing === "zone_wall" ? null : {kind: "assembly", layers: entry.layers, backing: entry.backing};
  }
  return entry.kind === "fixed" ? entry.material : null;
}
function fixedLayers(entry) { return entry.kind === "construction" ? entry.layers : fixedSurface(entry)?.layers ?? []; }
function libraryEntry(id) { return (zoneLibrary || []).find(entry => entry.id === id) ?? null; }
// 這一筆列不列在這一面（伺服器每一筆都帶分組，跟網頁一起出貨）。
function usableHere(entry, wall) { return entry.placement.surfaces.includes(wall); }

// 可調材料的顯示名拿掉尾巴的「（可調厚度與空腔）」：能調什麼另外照條目寫（24K、96K 空腔其實不調）。
function shortLabel(entry) { return entry.kind === "optimizable" ? entry.label.replace(/（可調[^）]*）$/, "") : entry.label; }
function centimetres(metres) { return shownNumber(Math.round(metres * 1000) / 10); }
// 可調的到底調什麼（#1176）：照條目的多孔層厚度與空腔寫；空腔起點沒有（null 或 0）搜尋就沒有空腔這一格，寫「空腔：沒有（直接貼牆）」（#1199 用語表：「空腔不調」被讀成棉厚也不調）。
// 材料自己的總深上限只在真的會擋時寫：比厚度上限加空腔上限（或固定空腔）還淺才寫「加起來最深」（審查 11-15：24K 空腔不調、
// 最深就是 20 cm，寫 30 cm 是錯的）。
function adjustWords(entry) {
  const thick = entry.porous_thickness, cavity = entry.cavity;
  const thickTuned = thick.adjustable && thick.range_m[1] > thick.range_m[0];
  const thickText = thickTuned
    ? `厚 ${centimetres(thick.range_m[0])}～${centimetres(thick.range_m[1])} cm` : `厚度不調（${centimetres(entry.porous.thickness_m)} cm）`;
  const noCavity = !cavity || !cavity.initial_m;
  const cavityTuned = !noCavity && cavity.adjustable && cavity.range_m[1] > cavity.range_m[0];
  const cavityText = noCavity ? "空腔：沒有（直接貼牆）"
    : cavityTuned ? `空腔 ${centimetres(cavity.range_m[0])}～${centimetres(cavity.range_m[1])} cm` : `空腔不調（${centimetres(cavity.initial_m)} cm）`;
  const deepest = (thickTuned ? thick.range_m[1] : entry.porous.thickness_m) + (noCavity ? 0 : cavityTuned ? cavity.range_m[1] : cavity.initial_m)
    + (entry.front_depth_m?.[1] ?? 0);
  const cap = entry.max_total_depth_m;
  const depth = cap && cap < deepest - 1e-9 ? `，加起來最深 ${centimetres(cap)} cm` : "";
  return `可調：${[thickText, cavityText, ...frontWords(entry)].join("、")}${depth}`;
}
function millimetres(metres) { return shownNumber(Math.round(metres * 1e5) / 100); }
// 棉前面給程式調的每一格（#1564 第 4 支，伺服器排好的名字與範圍）：「鋼板板厚 1～3 mm」。
function frontWords(entry) {
  return (entry.front_tuned ?? []).map(item => `${item.label} ${millimetres(item.range_m[0])}～${millimetres(item.range_m[1])} mm`);
}
// 這一區現在的材料是材料庫哪一筆：多層構造比貼上去的那幾層，固定阻抗與實測表比整份。
// 裸構造只讀這一面、這一區的伺服器判決。上一份草稿的判決不能套到新位置；判決在路上（剛改做法、剛切牆，zoneLimitsFresh）
// 也不讀上一版的（#1265 單元 3 之二收尾追加第 3 條：改回最佳化材料、材料放回原樣之後，上一版還認得是那一筆構造）。
// 判決是「換過、代號留空」（材料庫那一筆刪了，或固定阻抗、實測表正常選本來就不記代號）時，名字照這一區存著的材料補上：
// 拿判決寫材料名的地方（分區圖的 fixedLabel、pastedWords）要一個名字，修前拿到 label: null，圖上寫材料名那一格會丟錯
// （#1468 分區線審查 L2）。材料庫還認得那一份材料（不是組合件、逐數字比）用那一筆的名字，不然寫存著的構造。
function constructionAt(wall, key) {
  const verdict = zoneLimitsFresh() ? zoneLimits.picked_constructions?.[wall]?.[key] : null;
  if (verdict?.state !== "picked" || verdict.id !== null) return verdict;
  const material = zoneList(wall).find(zone => zoneKey(zone) === key)?.material;
  if (!material) return null;
  const known = material.kind === "assembly" ? null : assignableEntries().find(entry => sameEntryMaterial(entry, material));
  return {...verdict, label: known?.label ?? (material.kind === "assembly" ? layersText(material) : wallText(material))};
}
function uncertainWords(verdict) { return `看不出：跟材料庫「${verdict.label}」一樣`; }
function libraryLabel(material, wall, key) {
  const verdict = constructionAt(wall, key);
  if (material.kind === "assembly") return verdict?.state === "picked" ? libraryEntry(verdict.id) : null;
  const found = assignableEntries().filter(entry => sameEntryMaterial(entry, material));
  if (found.length < 2) return found[0] ?? null;
  // 層一樣、只有散射不同的好幾筆：照這一區現在帶的散射認。修前認第一筆，選了第二筆，畫面與再套用都當成第一筆，
  // 散射被換成第一筆的（0.73 變 0.12；Astra 補審第十一批 #1109 r1-2）。散射也一樣就照舊認第一筆。
  // 只比數字不比出處文字（同伺服器 zone_modes._same_scattering）；問的不是這一區現在的材料（例如原牆）就不拿這一區的散射比。
  const zone = zoneList(wall).find(item => zoneKey(item) === key);
  if (!zone || !sameMaterial(zone.material, material)) return found[0];
  const numbers = scattering => scattering ? {value: scattering.value ?? null, bands: scattering.bands ?? null} : null;
  return found.find(entry => sameMaterial(numbers(entry.scattering), numbers(zone.scattering))) ?? found[0];
}
function sameEntryMaterial(entry, material) {
  const chosen = fixedSurface(entry);
  if (material.kind === "mounted_on_wall") {
    return (entry.kind === "fixed" || entry.backing === "zone_wall") && sameMaterial(fixedLayers(entry), material.layers);
  }
  if (chosen?.kind === "measured_impedance" && material.kind === "measured_impedance") {
    // 實測表進物理時，原本空白的虛部補成 0。
    const points = chosen.points.map(point => ({...point, imag_pa_s_m: point.imag_pa_s_m ?? 0}));
    return sameMaterial({...chosen, points}, material);
  }
  return entry.kind === "fixed" && chosen?.kind !== "assembly" && sameMaterial(chosen, material);
}
function materialWords(material, wall, key) {
  const entry = libraryLabel(material, wall, key);
  if (entry) return `${entry.label}（${material.kind === "mounted_on_wall" ? `貼在${originalFace(wall)}上` : `直接取代${faceWord(wall)}`}）`;
  return material.kind === "mounted_on_wall" ? `${wallText(material)}（${originalFace(wall)}：${wallText(material.wall)}）` : wallText(material);
}
// 搜尋存成的方案裡那幾層（#1128）：每層「種類 厚度」，多孔層加流阻（兩種棉才分得出來）；名字來自伺服器的模型描述。
function layersText(material) {
  const spec = inputDefaults.material_form;
  return material.layers.map(layer => {
    const kind = spec[layer.kind]?.label ?? layer.kind;
    const thick = typeof layer.thickness_m === "number" ? ` ${shownNumber(layer.thickness_m * 1000)} mm` : "";
    const flow = typeof layer.flow_resistivity_pa_s_m2 === "number" ? `（流阻 ${shownNumber(layer.flow_resistivity_pa_s_m2)} Pa·s/m²）` : "";
    return `${kind}${thick}${flow}`;
  }).join("＋");
}
function nowWords(material, wall, key) {
  if (material.kind !== "mounted_on_wall" || libraryLabel(material, wall, key)) return materialWords(material, wall, key);
  return `${layersText(material)}，貼在${originalFace(wall)}上`;
}
function originalMaterial(material) { return material.kind === "mounted_on_wall" ? material.wall : material; }
// 這一區現在的材料對到材料庫哪一筆：貼上去的（libraryLabel），或這一區本身就是材料庫某一筆多層構造（例如天花那一套吊頂、
// 門、窗這種整塊就是那一筆、不是貼上去的）。區名認門窗地毯（zone_names.js）與原牆的名字都用它。
// 「指定材料」選單上這一區選的那一筆照舊只認 libraryLabel（整塊就是門的那一區沒貼東西，選單寫「現在：沒貼東西」）。
function zoneLibraryMatch(material, wall, key) {
  if (!material) return null;
  if (constructionAt(wall, key)?.state === "unknown") return null;
  return libraryLabel(material, wall, key) ?? libraryEntries("fixed").find(item => material.kind === "assembly" && sameMaterial(fixedSurface(item), material)) ?? null;
}
// 白話（#1176）：原牆不寫阻抗數字（數字收在點開的「數字」細節）；材料庫認得的寫它的名字。
function originalWords(material, wall, key) {
  const verdict = constructionAt(wall, key);
  if (verdict?.state === "unknown") return zoneSetting(wall, key).mode === "keep_original" ? KEEP_WORDS : uncertainWords(verdict);
  const label = zoneLibraryMatch(material, wall, key)?.label ?? (verdict?.state === "original" ? verdict.label : null);
  return label ? `${originalFace(wall)}「${label}」原樣` : `${originalFace(wall)}原樣`;
}
// 伺服器確認換過、材料庫卻認不出是哪一筆（那一筆刪了，判決的代號是 null）：照存著的構造講，不說沒貼東西（#1285 第 4 條）。
function changedWords(material, wall) {
  return `換過：${material.kind === "assembly" ? layersText(material) : wallText(material)}（直接取代${faceWord(wall)}）`;
}
function plainNow(material, wall, key) {
  const verdict = constructionAt(wall, key);
  if (verdict?.state === "unknown") return zoneSetting(wall, key).mode === "keep_original" ? KEEP_WORDS : uncertainWords(verdict);
  if (verdict?.state === "picked" && verdict.id === null) return changedWords(material, wall);
  if (verdict?.state === "picked") return materialWords(material, wall, key);
  return material.kind === "mounted_on_wall" ? `已貼 ${nowWords(material, wall, key)}` : `沒貼東西（${originalWords(material, wall, key)}）`;
}
// 固定成品的總厚（每層有厚度的加起來，所以寫「約」）：薄板填了板厚就算進去，有沒填板厚的薄板才註明不含（不然跟顯示名裡
// 「總厚約 14 cm」這種把鋼板算進去的數字打架）；不是多層構造的（固定阻抗、實測表）沒有厚度可寫，回空字串。
function fixedDepthWords(entry) {
  const layers = fixedLayers(entry);
  const depth = layers.reduce((sum, layer) => sum + (typeof layer.thickness_m === "number" ? layer.thickness_m : 0), 0);
  if (!(depth > 0)) return "";
  return `總厚約 ${centimetres(depth)} cm${layers.some(layer => layer.kind === "board" && typeof layer.thickness_m !== "number") ? "（不含薄板）" : ""}`;
}

async function afterZoneChange() {
  staleZoneLimits();  // 先畫後問：上一版判決對的是改之前的做法（#1265 單元 3 之二第二趟追加第 1、3、4 條）
  renderWalls();
  markStale();
  action(updateMultiples);
  action(updateInputPreview);
  await refreshPlan();
}
// 訊息與選單旁白裡叫一區（#1176）：牆名、號碼、位置名，例如「前牆 ④「左聲道喇叭後面那塊」」（跟立面圖與表上同一個號碼）。
function zoneCalled(wall, key) {
  if (key === "whole_wall") return `${wallNames[wall]}「整面」`;  // 一面只有一區，不必號碼
  const label = zoneLabels(wall).get(key);
  return `${wallNames[wall]} ${label.numberText}「${label.name}」`;
}

// 選的跟這一區原牆一模一樣（#1175）那一句：「這間房貼什麼」小框套用的回話（#1265 單元 3 之二第 E 條）。
function sameAsOriginalWords(wall, key) { return `${zoneCalled(wall, key)}：選的跟原本一樣，當成不貼（做法改成「${KEEP_WORDS}」）`; }
// 沒寫清單（null）＝照這一面濾過的可調材料＋不貼（5-06 改的契約）；這裡先列全部候選，呼叫端照面別濾。材料庫沒讀全（讀不到或使用者檔壞了）就回 null，不替伺服器縮小範圍。
function serverDefaultAllowed() {
  if (!zoneLibrary?.length || zoneLibraryProblem) return null;
  return [...libraryEntries("optimizable").map(entry => entry.id), ZONE_NONE];
}
function fitsHere(id, wall) {
  const entry = libraryEntry(id);
  return id === ZONE_NONE || (entry !== null && entry.backing !== "zone_wall" && usableHere(entry, wall));
}
// 改成最佳化材料時一開始放的清單：這一頁上一次改過的組合優先（這一面用不了的拿掉；拿完沒有起點就不用它），
// 不然一律是三種內建玻璃棉＋不貼（材料庫沒有的、不是這一面用的拿掉，地板只剩不貼）；使用者自己加的可調材料要用就在分區頁小框加。
// 材料庫沒讀全就回 null（照舊不寫清單、照講；使用者材料庫壞了的時候伺服器本來就不准換做法，輪不到這裡）。
function startingAllowed(wall) {
  if (!serverDefaultAllowed()) return null;
  const last = carriedList(zoneLastAllowed ?? [], id => fitsHere(id, wall));
  if (last?.length && !allowedProblem(last)) return last;
  return defaultAllowed(wall);
}
function defaultAllowed(wall) { return [...THREE_WOOLS.filter(id => fitsHere(id, wall)), ZONE_NONE]; }
// 別區的一份清單帶到新的一區（#1208）：「鋼板直接貼在棉上」的構造不帶（別區本來就存著的那一筆，不准跟著帶進新的一區）。
// 拿掉它之後只剩「不貼」或什麼都不剩，回 null（呼叫的人改用預設的三種玻璃棉＋不貼）：那一份清單本來是「它或不貼」，
// 帶過來變成「只有不貼」等於程式什麼都不做，不是使用者選的。來源本來就沒有它的照舊（本來就只有「不貼」的也照舊）。
function carriedList(list, keeps) {
  const kept = list.filter(id => !referenceOnly(id) && keeps(id));
  return list.some(referenceOnly) && !kept.some(id => id !== ZONE_NONE) ? null : kept;
}
function choiceName(id) {
  const entry = libraryEntry(id);
  return id === ZONE_NONE ? "不貼" : entry ? shortLabel(entry) : `${id}（材料庫找不到）`;
}
// 扣掉限制檢查標成放不下的之後，清單裡每一種都是材料庫認得的固定成品（沒有可調材料、沒有不貼）：程式沒得選（伺服器開跑時 gradient_plan 再擋一次）。
// 材料庫找不到的代號不算固定成品（材料庫沒讀全時可能是可調材料；那一種照「材料庫找不到」那一行講，開跑時伺服器點名）。
// 全都被深度上限擋光（effective 空了）回空字串，交給 depth_no_group 紅字處理。
function allowedProblem(allowed, effective = allowed) {
  if (!allowed?.length || !effective?.length) return "";
  if (!effective.every(id => fixedCandidate(libraryEntry(id)))) return "";
  const dropped = allowed.filter(id => libraryEntry(id)?.kind === "optimizable" && !effective.includes(id));
  if (!dropped.length) return "只放了固定成品，程式沒得選。";
  const names = dropped.map(id => window.zoneVprWords?.(choiceName(id)) ?? choiceName(id)).join("、");
  return `${names}放不進深度上限，只剩固定成品，程式沒得選。`;
}

// 「顯示全部材料」那幾組的組標題、開關的字、「不是這一面用的」那一句：「這間房貼什麼」小框（#1265）用。
function awayWords(entry, wall) { return `「${entry.label}」不是${wallNames[wall]}用的：${entry.placement.reason}`; }
function sameList(left, right) { return left.length === right.length && left.every(id => right.includes(id)); }
function originalSchemeRow() {
  const row = document.createElement("div"); row.className = "fields";
  const wrap = document.createElement("label"); wrap.textContent = "改造前用哪一份方案（算「改善多少」時每一區原本的樣子；也給拆不出原樣的區用）";
  const select = document.createElement("select"); select.id = "original-scheme";
  const none = document.createElement("option"); none.value = ""; none.textContent = "沒指定：每一面都只有原本的牆（拆掉貼上去的層）"; select.append(none);
  const self = $("save-id").value;
  for (const name of schemeNames) {
    if (name === self) continue;
    const item = document.createElement("option"); item.value = name; item.textContent = name; select.append(item);
  }
  const chosen = zoneDesign?.original_scheme_id ?? "";
  if (chosen && ![...select.options].some(option => option.value === chosen)) {
    const missing = document.createElement("option"); missing.value = chosen; missing.textContent = `${chosen}（不在清單裡）`; select.append(missing);
  }
  select.value = chosen;
  select.onchange = () => { designForEdit().original_scheme_id = select.value || null; markStale(); refreshZoneLimits(); };
  wrap.append(select); row.append(wrap);
  return row;
}
// 「改這一區 ▸」（#1258 2b）：回「這間房貼什麼」打開那一區的小框。#1265 單元 3 起住在第 2 段右欄唯讀清單
// （wall_section.js）；一區一顆、整頁只有一處。
function zoneGotoButton(wall, key) {
  const go = document.createElement("button"); go.type = "button"; go.id = `zone-goto-${wall}-${key}`; go.className = "lnk";
  go.textContent = "改這一區 ▸"; go.setAttribute("aria-label", `到「這間房貼什麼」改${zoneCalled(wall, key)}`);
  go.onclick = () => window.openZoneOverview(`${wall}/${key}`);
  return go;
}
// 初始材質的區寫什麼（第 2 段右欄清單那一句）：原本的面叫什麼、不貼東西。
function keepWords(zone, wall, key) {
  const words = originalWords(originalMaterial(zone.material), wall, key);
  return words === KEEP_WORDS ? words : `${words}，不貼東西`;
}
// 設計設定讀不到、材料庫有問題那兩句：第 2 段右欄清單上方（wall_section.js，#1265 單元 3 之二第 D 條）。
function zoneProblemLines() {
  return [zoneDesignNote, zoneLibraryProblem].filter(Boolean).map(text => {
    const line = document.createElement("p"); line.className = "notice"; line.textContent = text;
    return line;
  });
}
// 輸入頁跟方案一起重畫的那一條路（名字是舊做法表留下的；#1265 單元 3 之二第二趟起舊做法表拆了，表上每一樣都有新家）：
// 開檔、切牆、換材料、改做法都會走到這裡。
function renderZoneTable(wall) {
  // 六面一起看的那一頁（zone_overview.js）跟著重畫。
  window.renderZoneOverview?.();
  // 原方案那一格在第 1 段右卡（#1265）；深度上限只在每一區設（老闆 11-29），房間與每面牆不另設。
  renderRoomEditors();
  // 第 2 段牆那一行、右欄唯讀清單（上方是限制總結、整面判決、兩句錯誤提示）、「每一區的位置與大小」（#1265 單元 3）。
  renderWallSection(wall);
  refreshClearUndo();
  // 頁底「交給程式最佳化 ▸」講的是整份方案，跟右欄上方的限制總結一起重畫：選不選牆都畫（#1265 單元 3 之二收尾追加第 1 條；
  // 以前排在下面「沒選牆就走」之後，開檔沒點牆時鈕跟總結對不上）。
  renderSearchAction();
}
window.renderZoneTable = renderZoneTable;
