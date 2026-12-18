/* 03 貼什麼的門窗鎖（後端 #1979、#1985；畫面 #2010，Florian 2026-12-16、12-17 拍板）：門窗那一區預設鎖住，只准可拆的做法
   （玻璃窗：原樣、厚窗簾、軌道活動板；木門：原樣、厚門簾、門面貼板）；要封窗封門先在站內確認解鎖，解鎖後才准固定構造。
   鎖記在每一區做法的門窗紀錄（opening.unlocked），跟著方案一起存；判准不准的是伺服器（限制檢查、換材料都看同一份紀錄）。
   這一支只管：認門窗、門還是窗、鎖沒鎖、解鎖與鎖回改紀錄、那幾句白話。畫在哪裡由 zone_overview.js、zone_3d.js 決定。 */
const ZONE_CURTAIN_ID = "curtain_heavy_cotton_draped";
const OPENING_KIND_WORDS = {door: "門", window: "窗"};

// 這一區的門窗紀錄（設計設定那一格）；沒有是 null。
function zoneOpeningRecord(wall, key) { return zoneDesign?.zones?.[wall]?.[key]?.opening ?? null; }
// 最近一次限制判決認到的門窗（{kind, unlocked}）：舊的判決也用（切牆、改做法之後判決在路上那一下，鎖頭不閃掉）。
function zoneOpeningMark(wall, key) { return zoneLimits?.openings?.[wall]?.[key] ?? null; }
// 照材料認的門、窗（zoneSpecialName）；厚窗簾看不出後面是門是窗，不算。
function materialOpeningKind(entry) {
  if (!entry || entry.id === ZONE_CURTAIN_ID) return null;
  const special = zoneSpecialName(entry);
  return special === "門" ? "door" : special === "窗" ? "window" : null;
}
// 這一區是不是門窗：有紀錄、判決認到、或材料本身就是門窗（含掛著厚窗簾）。
function zoneIsOpening(wall, key, entry) {
  return Boolean(zoneOpeningRecord(wall, key)) || Boolean(zoneOpeningMark(wall, key)) || Boolean(zoneSpecialName(entry) === "門" || zoneSpecialName(entry) === "窗");
}
// 門還是窗：紀錄寫的優先，再來判決、材料；都看不出是 null。
function zoneOpeningKind(wall, key, entry) {
  return zoneOpeningRecord(wall, key)?.kind ?? zoneOpeningMark(wall, key)?.kind ?? materialOpeningKind(entry);
}
// 分塊名稱括號裡那一個字（zone_block_names.js）：門窗照門還是窗叫，只看得到窗簾的叫「門窗」；別的照材料。
function zoneOpeningSpecial(wall, key, entry) {
  const special = zoneSpecialName(entry);
  const opening = zoneOpeningRecord(wall, key) || zoneOpeningMark(wall, key) || special === "門" || special === "窗";
  if (!opening) return special;
  const kind = zoneOpeningKind(wall, key, entry);
  return kind ? OPENING_KIND_WORDS[kind] : "門窗";
}
// 鎖著嗎：紀錄沒寫解鎖就是鎖著（後端預設）。
function zoneOpeningLocked(wall, key) { return !zoneOpeningRecord(wall, key)?.unlocked; }
function openingWord(kind) { return OPENING_KIND_WORDS[kind] ?? "門窗"; }
