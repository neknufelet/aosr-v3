/* 03：伺服器依房間輪廓給面字母與牆段。分塊沿用立面圖的次序，切完可立刻重畫。 */
let blockNameFaces = {};
let blockNameOwner = null;

function acceptZoneFaces(owner, faces) {
  if (owner !== scheme || !faces) return;
  blockNameOwner = owner;
  blockNameFaces = faces;
}

function zoneFaces() { return blockNameOwner === scheme ? blockNameFaces : {}; }
function zoneFaceLetter(wall) { return zoneFaces()[wall]?.letter ?? ""; }
function zoneFaceNaturalName(wall) { return zoneFaces()[wall]?.name ?? wallNames[wall] ?? ""; }
function zoneFaceName(wall) { return [zoneFaceLetter(wall), zoneFaceNaturalName(wall)].filter(Boolean).join(" "); }
function zoneFaceKeys() { return Object.keys(zoneFaces()).length ? Object.keys(zoneFaces()) : Object.keys(wallNames); }
function zoneCorner(wall) { return Boolean(zoneFaces()[wall]?.edge) && !Object.hasOwn(ZONE_VIEWS, wall); }

function zoneCornerSize(wall) {
  const [[x0, y0], [x1, y1]] = zoneFaces()[wall].edge;
  return [Math.hypot(x1 - x0, y1 - y0), window.elevationGeometry.wallSize("x0")[1]];
}

function zoneBlockLabel(wall, number, material) {
  const letter = zoneFaceLetter(wall);
  const numberText = letter ? `${letter}-${number}` : String(number);
  const special = zoneSpecialName(material);
  return {number, numberText, name: special ? `${numberText}（${special}）` : numberText};
}
