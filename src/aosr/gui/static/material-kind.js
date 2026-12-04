"use strict";

// 材料庫兩頁（#1342 設計稿 IAM1／IAM1b）：「指定材料」＝整面換掉的表面（牆面、地面本身、門窗）與地板用的；
// 其他（棉、布、開孔板、薄板…貼上去的處理）都在「最佳化材料」頁。頁裡再按種類分組。
// 跟 03 的兩種做法同名：指定材料那一區放的是指定的一種，最佳化材料那一區交給程式挑與調。
const SPECIFIED_GROUPS = new Set(["surface_itself", "floor", "door_window"]);
function placementOf(entry) {
  return (typeof listing !== "undefined" && listing?.materials?.find(row => row.entry.id === entry.id)?.placement) || null;
}
function catalogKind(entry, placement = placementOf(entry)) {
  // 設計器做的構造：勾了「買來的或照抄的，不拆」就是指定材料，沒勾就交給程式調（最佳化材料）。
  if (entry.kind === "construction") return entry.product ? "fixed" : "optimizable";
  // 交給程式調的（可調的棉、可調多層構造）一定是最佳化材料，不看代號猜出來的貼法（例如 floor_wool 會被猜成地板類）。
  if (entry.kind === "optimizable" || entry.kind === "tunable_layers") return "optimizable";
  if (placement) return SPECIFIED_GROUPS.has(placement.group) ? "fixed" : "optimizable";
  return entry.kind === "fixed" && entry.material?.kind !== "assembly" ? "fixed" : "optimizable";
}
// 頁裡的分組：指定材料照它是哪一種面（窗、門、牆、地板、天花）；最佳化材料照吸音的道理（多孔、共振、薄板）。
function catalogGroup(entry, placement = placementOf(entry)) {
  const label = entry.label || "";
  if (catalogKind(entry, placement) === "fixed") {
    if (label.includes("窗")) return "窗";
    if (label.includes("門")) return "門";
    const surfaces = placement?.surfaces ?? [];
    if (surfaces.length && surfaces.every(face => face === "floor")) return "地板";
    // 只准用在天花的（g2 A36：修前名字沒寫「天花」就歸「牆」）。
    if (/吊頂|天花/.test(label) || (surfaces.length && surfaces.every(face => face === "ceiling"))) return "天花";
    return "牆";
  }
  const layers = entry.material?.layers ?? entry.layers ?? [];
  if (entry.structure === "vpr" || layers.some(layer => layer.kind === "board")) return "薄板（低頻）";
  // 照層種類分（g2 A36：修前自己做的構造一律歸「共振」，單層棉也是）：有開孔、開縫板才是共振，只有棉、布（加空氣）是多孔。
  if (layers.some(layer => RESONANT_LAYERS.has(layer.kind))) return "共振（開孔板、開縫板）";
  if (placement?.family === "porous" || entry.kind === "optimizable" || layers.some(layer => POROUS_LAYERS.has(layer.kind))) return "多孔（棉、布）";
  return "共振（開孔板、開縫板）";
}
const RESONANT_LAYERS = new Set(["perforated", "micro_perforated", "slotted"]);
const POROUS_LAYERS = new Set(["porous", "fabric"]);
const CATALOG_GROUPS = {fixed: ["窗", "門", "牆", "地板", "天花"], optimizable: ["多孔（棉、布）", "共振（開孔板、開縫板）", "薄板（低頻）"]};
