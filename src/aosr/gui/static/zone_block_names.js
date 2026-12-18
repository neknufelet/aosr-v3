/* 03：伺服器依房間輪廓給面字母與牆段。分塊沿用立面圖的次序，切完可立刻重畫。 */
let blockNameFaces = {};
let blockNameOwner = null;
// 這一份方案的限制判決回來過了沒（有沒有帶面名都算）：還沒回來時右欄每一面那幾列先不給點（#1999：開頁那一下地板排第一，
// 手快點到的是地板，等 40 毫秒面名回來又重排成前牆第一）。
let blockNameSettled = null;

function acceptZoneFaces(owner, faces) {
  if (owner !== scheme) return;
  blockNameSettled = owner;
  if (!faces) return;
  blockNameOwner = owner;
  blockNameFaces = faces;
}
function zoneFacesReady() { return blockNameSettled === scheme; }

function zoneFaces() { return blockNameOwner === scheme ? blockNameFaces : {}; }
function zoneFaceLetter(wall) { return zoneFaces()[wall]?.letter ?? ""; }
function zoneFaceNaturalName(wall) { return zoneFaces()[wall]?.name ?? wallNames[wall] ?? ""; }
function zoneFaceName(wall) { return [zoneFaceLetter(wall), zoneFaceNaturalName(wall)].filter(Boolean).join(" "); }
// 面名還沒回來時的順序跟伺服器排的一樣：四面牆照前、右、後、左（還叫不出前後就照座標），再來地板、天花（#1999）。
const FALLBACK_WALL_ORDER = ["前牆", "右牆", "後牆", "左牆"];
function fallbackFaceKeys() {
  const walls = Object.keys(wallNames).filter(wall => wall !== "floor" && wall !== "ceiling");
  const rank = wall => { const at = FALLBACK_WALL_ORDER.indexOf(wallNames[wall]); return at < 0 ? FALLBACK_WALL_ORDER.length : at; };
  return [...walls.sort((a, b) => rank(a) - rank(b)), ...["floor", "ceiling"].filter(wall => wall in wallNames)];
}
function zoneFaceKeys() { return Object.keys(zoneFaces()).length ? Object.keys(zoneFaces()) : fallbackFaceKeys(); }
function zoneCorner(wall) { return Boolean(zoneFaces()[wall]?.edge) && !Object.hasOwn(ZONE_VIEWS, wall); }

function zoneCornerSize(wall) {
  const [[x0, y0], [x1, y1]] = zoneFaces()[wall].edge;
  return [Math.hypot(x1 - x0, y1 - y0), window.elevationGeometry.wallSize("x0")[1]];
}

// key（有給的話）：掛了窗簾、貼了板的門窗照門窗紀錄或限制判決叫「門」「窗」（#1985），只看得到窗簾、又沒有紀錄的叫「門窗」，不猜。
function zoneBlockLabel(wall, number, material, key = null) {
  const letter = zoneFaceLetter(wall);
  const numberText = letter ? `${letter}-${number}` : String(number);
  const special = key !== null && typeof zoneOpeningSpecial === "function" ? zoneOpeningSpecial(wall, key, material) : zoneSpecialName(material);
  return {number, numberText, name: special ? `${numberText}（${special}）` : numberText};
}
