/* 01「初始材質」（#1342 設計稿 IA01）：牆 4 面／地板／天花三列各寫現在是材料庫哪一筆，▸ 打開換一筆（切了區的面，沒圈的那幾區與貼上去那幾層背後的牆一起換）；
   門窗那一列只數 03 畫了幾個門、幾個窗，點下去到 03。材料照方案那一面整面一區的材料讀，換的時候整份方案照 walls.js 同一條路送。 */
(() => {
const byId = (id) => document.getElementById(id);
const GROUPS = [{key: "walls", name: "牆 4 面", walls: ["x0", "xL", "y0", "yL"]},
                {key: "floor", name: "地板", walls: ["floor"]}, {key: "ceiling", name: "天花", walls: ["ceiling"]}];
const CONSTANT = "constant";
let opened = null;

// 材料庫那一筆的名字不帶括號裡的補充（滑過去看全名）。
function shortName(label) { return label.replace(/（[^）]*）$/, ""); }
function isOpening(entry) { return /[門窗]/.test(entry.label); }
// 能當初始材質的：材料庫裡本身就是一整面的那幾筆（不是貼上去的、不是門窗），而且這一組每一面都能放。
function choices(walls) {
  return libraryEntries("fixed").filter(entry => entry.placement?.group === "surface_itself" && !isOpening(entry)
    && walls.every(wall => usableHere(entry, wall)));
}
// 實測表空白的虛部補成 0（進物理時本來就這樣補；方案檔不收空白）。
function filled(material) {
  if (material?.kind !== "measured_impedance") return material;
  return {...material, points: material.points.map(point => ({...point, imag_pa_s_m: point.imag_pa_s_m ?? 0}))};
}
function sameAsEntry(entry, material) {
  const chosen = fixedSurface(entry);
  return sameMaterial(filled(chosen), material) || sameMaterial(chosen, material);
}
// 一面的初始材質（沒圈的地方是什麼）：整面一區就是那一區；切了區的面取沒圈、交給搜尋的那一區，再來是貼上去那幾層背後的牆。
function wallBase(wall) {
  const zones = zoneList(wall);
  const under = (material) => material.kind === "mounted_on_wall" ? material.wall : material;
  if (zones.length === 1) return under(zones[0].material);
  const plain = zones.find(zone => ["keep_original", "search"].includes(zoneSetting(wall, zoneKey(zone)).mode));
  const mounted = zones.find(zone => zone.material.kind === "mounted_on_wall");
  return under((plain ?? mounted ?? zones[0]).material);
}
// 一面現在的初始材質：{id, text, title}；固定阻抗寫數字，材料庫認不得寫「自訂」。
function wallNow(wall) {
  const material = wallBase(wall);
  if (material.kind === "constant_impedance")
    return {id: CONSTANT, text: `固定阻抗 ${shownNumber(material.impedance_pa_s_m)}`, title: "帕·秒／公尺"};
  const entry = libraryEntries("fixed").find(item => sameAsEntry(item, material));
  return entry ? {id: entry.id, text: shortName(entry.label), title: entry.label} : {id: null, text: "自訂", title: wallText(material)};
}
function groupNow(group) {
  const each = group.walls.map(wallNow);
  return each.every(item => item.id === each[0].id && item.text === each[0].text) ? each[0] : {id: null, text: "各面不同", title: ""};
}
// 門窗：03 畫的每一區對到材料庫的門或窗就數一個。
function openingsText() {
  const count = {門: 0, 窗: 0};
  for (const wall of Object.keys(wallNames)) {
    for (const zone of scheme.scene.surface_zones_by_wall?.[wall] ?? []) {
      if (zone.area !== "rectangle") continue;
      const label = zoneLibraryMatch(zone.material, wall, zoneKey(zone))?.label ?? "";
      if (label.includes("門")) count.門 += 1; else if (label.includes("窗")) count.窗 += 1;
    }
  }
  const parts = Object.entries(count).filter(([, n]) => n).map(([word, n]) => `${word} ${n}`);
  return parts.length ? parts.join(" · ") : "沒有";
}

function row(name, value, title) {
  const button = document.createElement("button");
  button.type = "button"; button.className = "initial-row";
  const left = document.createElement("span"); left.textContent = `${name} ▸`;
  const right = document.createElement("span"); right.className = "initial-now"; right.textContent = value;
  if (title) right.title = title;
  button.append(left, right);
  return button;
}
function picker(group, now) {
  const list = document.createElement("div");
  list.className = "initial-pick"; list.setAttribute("role", "group"); list.setAttribute("aria-label", `${group.name}換成`);
  const entries = choices(group.walls);
  const text = (entry) => entries.filter(item => shortName(item.label) === shortName(entry.label)).length > 1 ? entry.label : shortName(entry.label);
  const options = [...entries.map(entry => ({id: entry.id, text: text(entry), title: entry.label, entry})),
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
async function change(group, entry) {
  if (inputBusy) return;
  const document = wallDocument();
  for (const wall of group.walls) {
    const before = wallBase(wall);
    const after = entry ? filled(fixedSurface(entry)) : {kind: "constant_impedance", impedance_pa_s_m: fixedWallDefaults[wall]};
    for (const zone of document.scene.surface_zones_by_wall[wall]) {
      // 指定材料的區（門、窗或自己選的那一筆）就算剛好跟初始材質一樣也不動；換掉的區散射照新材料（沒帶就拿掉舊的）。
      const assigned = zoneDesign?.zones?.[wall]?.[zoneKey(zone)]?.mode === "fixed";  // 明寫指定的才算（沒設過的照舊換）
      if (!assigned && sameMaterial(zone.material, before)) {
        zone.material = structuredClone(after);
        if (entry?.scattering) zone.scattering = structuredClone(entry.scattering); else delete zone.scattering;
      } else if (zone.material.kind === "mounted_on_wall" && sameMaterial(zone.material.wall, before)) zone.material.wall = structuredClone(after);
    }
  }
  opened = null;
  if (await changeInputScheme(async () => document)) { markStale(); await refreshPlan(); }
  renderInitialMaterials();
}

function renderInitialMaterials() {
  const box = byId("initial-materials");
  if (!box) return;
  box.replaceChildren();
  if (typeof scheme === "undefined" || !scheme?.scene) return;
  for (const group of GROUPS) {
    const now = groupNow(group);
    const button = row(group.name, now.text, now.title);
    button.dataset.group = group.key;
    button.setAttribute("aria-expanded", String(opened === group.key));
    button.onclick = () => { opened = opened === group.key ? null : group.key; renderInitialMaterials(); };
    box.append(button);
    if (opened === group.key) box.append(picker(group, now));
  }
  const doors = row("門窗", openingsText(), "門窗在 03 畫");
  doors.dataset.group = "openings";
  doors.onclick = () => window.showInputStep?.("03", {push: true});
  box.append(doors);
}
window.renderInitialMaterials = renderInitialMaterials;
})();
