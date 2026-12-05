/* 01 右欄分頁（老闆 12-05）：右欄一條窄欄，頂上一排方格（用途、房間、材質、門窗、家具），樣子跟左邊 3D／平面那一排同一套
   （.seg，老闆：「不要用另外一套」）；點哪一格，下面只出現那一項，其他藏起來，右欄不再一路長到看不到底。
   點圖上的東西換到它那一頁：3D 點一面 → 材質（initial_materials.js）、牆面圖點門窗 → 門窗、平面圖點家具 → 家具（furniture_edit.js）。
   上次看哪一頁記在這台瀏覽器；按「門窗」「家具」左邊換成平面、按「材質」換成 3D（老闆 12-05）。 */
(() => {
const KEY = "aosr-setup-tab";
const tabs = () => [...document.querySelectorAll("#setup-tabs [data-setup-tab]")];
function remembered() {
  try {
    const name = localStorage.getItem(KEY);
    // 藏著的那一格（「搜房結果」沒有清單時）不照記的開：不然開頁就是一頁空的、上面沒有一格亮著（Fable 審 #1685 第 1 條）。
    return tabs().some(tab => tab.dataset.setupTab === name && !tab.hidden) ? name : null;
  } catch { return null; }
}
function showSetupTab(name) {
  if (!tabs().some(tab => tab.dataset.setupTab === name)) return;
  for (const tab of tabs()) tab.setAttribute("aria-pressed", String(tab.dataset.setupTab === name));
  for (const panel of document.querySelectorAll("#input-setup [data-setup-panel]")) panel.hidden = panel.dataset.setupPanel !== name;
  try { localStorage.setItem(KEY, name); } catch { /* 記不了就只在這一頁 */ }
}
window.showSetupTab = showSetupTab;
window.addEventListener("DOMContentLoaded", () => {
  const row = document.getElementById("setup-tabs");
  if (!row) return;
  row.addEventListener("click", event => {
    const tab = event.target.closest("[data-setup-tab]");
    if (!tab) return;
    showSetupTab(tab.dataset.setupTab);
    // 左邊換成看那一項最直觀的那張圖（老闆 12-05）：門窗、家具看平面（門窗的高度再切「牆面」），材質看 3D；其他幾格不換。
    const view = {openings: "plan-xy", furniture: "plan-xy", materials: "room-3d"}[tab.dataset.setupTab];
    if (view) document.getElementById(`view-${view}`)?.click();
  });
  const name = remembered();
  if (name) showSetupTab(name);
});
})();
