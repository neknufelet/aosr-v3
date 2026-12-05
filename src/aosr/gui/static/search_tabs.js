/* 02 右欄分頁（老闆 12-05：01–04 同一套版面）：右欄頂上一排方格（擺位、天雲、家具、進階），樣子跟左邊平面／3D 那一排同一套（.seg）；
   點哪一格下面只出現那一項（search_start.css 照右欄的 data-tab 藏其他項）。「進階」就是原本那個 details#more：進階這一格亮著＝它打開，
   別處打開它（欄位填錯、要改進階的格子）也換到這一格；它被收起來就回擺位。
   點圖上的東西換到它那一格：喇叭、主位與範圍的方塊 → 擺位；禁區、＋ 禁區 → 進階；天雲 → 天雲。 */
(() => {
const byId = (id) => document.getElementById(id);
const aside = () => document.querySelector(".ss-panel");
function showSearchTab(name) {
  const box = aside();
  if (!box || !byId(`ss-tab-${name}`)) return;
  box.dataset.tab = name;
  for (const tab of document.querySelectorAll("#ss-tabs [data-ss-tab]")) tab.setAttribute("aria-pressed", String(tab.dataset.ssTab === name));
  const more = byId("more");
  if (more && more.open !== (name === "more")) more.open = name === "more";
}
window.showSearchTab = showSearchTab;
const PLACE = new Set(["front-low", "front-high", "spacing-low", "spacing-high", "listen-low", "listen-high", "now-speaker", "now-seat"]);
window.addEventListener("DOMContentLoaded", () => {
  byId("ss-tabs")?.addEventListener("click", (event) => {
    const tab = event.target.closest?.("[data-ss-tab]");
    if (tab) showSearchTab(tab.dataset.ssTab);
  });
  byId("more")?.addEventListener("toggle", () => {
    if (byId("more").open) showSearchTab("more");
    else if (aside()?.dataset.tab === "more") showSearchTab("place");
  });
  byId("ss-plan")?.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    const kind = event.target.closest?.("[data-drag]")?.dataset.drag;
    if (kind && PLACE.has(kind)) showSearchTab("place");
    else if (kind && (kind.startsWith("keep-out") || kind === "remove")) showSearchTab("more");
    else if (event.target.closest?.(".cloud")) showSearchTab("cloud");
  }, true);
  byId("add-keep-out")?.addEventListener("click", () => showSearchTab("more"));
  // 沒亮的那一格裡有紅框的格子或紅字（例如範圍超出房間、橘鈕因此不能按）：那一格標一個紅點，人才知道去哪一格看
  // （Fable 審 #1683 第 3 條：原本擺位那幾格一直看得到，分頁之後不標就看不到為什麼不能開跑）。
  const column = aside();
  if (column) {
    new MutationObserver(markTabs).observe(column, {subtree: true, childList: true, characterData: true,
      attributes: true, attributeFilter: ["aria-invalid", "hidden"]});
    markTabs();
  }
});
function markTabs() {
  for (const tab of document.querySelectorAll("#ss-tabs [data-ss-tab]")) {
    const panels = [...document.querySelectorAll(`[data-ss-panel="${tab.dataset.ssTab}"]`)];
    const bad = panels.some((panel) => panel.querySelector("[aria-invalid=true]")
      || [...panel.querySelectorAll(".notice")].some((note) => !note.hidden && note.textContent.trim() !== ""));
    if (tab.hasAttribute("data-bad") !== bad) tab.toggleAttribute("data-bad", bad);
  }
}
})();
