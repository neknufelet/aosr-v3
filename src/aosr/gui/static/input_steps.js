// 方案輸入頁分三步（#1342 定稿）：01 房間（房間、喇叭、座位）、03 貼什麼（第一層「這間房貼什麼」，第三層牆上切區、算一次）
// 與 04 結果（算過的結果與比較，#1264 IA01c 第三刀從 01 的抽屜搬來）。
// 同一頁只露現在那一步；網址記 ?step=03／04（01 不寫），重新整理或從別頁點頂列回來還在那一步。
// 頂列 01／03／04 在這一頁按下去不重新載入（沒存的改動不會丟），只換露出的那一段。
(() => {
const STEPS = ["01", "03", "04"];
function stepFromUrl() {
  // ?zones= 直接打開「這間房貼什麼」時由 zone_overview.js 打開那一頁的時候換到 03；那一份沒打開就留在 01。
  const step = new URLSearchParams(location.search).get("step");
  return STEPS.includes(step) ? step : "01";
}
function markTop(step) {
  window.renderTopRoomSize?.();  // 圖下那一行尺寸：只有 01 搜房型中才寫目前第一名（room_facts.js），換步驟跟著重寫
  for (const link of document.querySelectorAll(".app-steps a")) {
    const url = new URL(link.href, location.href);
    if (url.pathname !== "/") continue;
    const mine = (url.searchParams.get("step") || "01") === step;
    if (mine) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
}
// 存檔那一排（狀態、算過的結果、另存、儲存）住在現在這一步的底列：01 在「確認，下一步」左邊，03 在頁底那一列。
function placeDocBar(step) {
  const bar = document.getElementById("doc-bar");
  const home = step === "01" ? document.getElementById("step-next") : document.querySelector("#input-footer .bar-row");
  if (bar && home && bar.parentElement !== home) home.prepend(bar);
}
// 換到那一步：網址照著改（01 不寫 step）；01 藏著的時候畫的平面圖量不到寬度，回到 01 照同一份再畫一次（app.js 的 drawShownPlan）。
// 換到 03 以外那一步就拿掉 ?zones=（不然重新整理又打開「這間房貼什麼」），它指的那一份改記成 ?scheme=，重新整理還是那一份
// （逐塊審主線第五步 Astra 5a L1：修前只有換回 01 才拿掉，到 04 再重新整理又回 03）。
function showInputStep(step, {push = false} = {}) {
  if (!STEPS.includes(step)) return;
  document.body.dataset.step = step;
  placeDocBar(step);
  const url = new URL(location.href);
  const zones = url.searchParams.get("zones");
  if (step !== "03" && zones !== null) {
    if (!url.searchParams.has("scheme")) url.searchParams.set("scheme", zones);
    url.searchParams.delete("zones");
  }
  if (step === "01") url.searchParams.delete("step"); else url.searchParams.set("step", step);
  if (url.href !== location.href) history[push ? "pushState" : "replaceState"](push ? null : history.state, "", url);
  markTop(step);
  window.renderCheckState?.();  // 限制只在 03 講（check_state.js）
  showResults(step);
  if (step === "01") { window.drawShownPlan?.(); window.drawRoom3d?.(); }
}
// 04 結果：換到那一步就打開「算過的結果與比較」（重讀現在那一份的列），換走就收起來（home.js）。
function showResults(step) {
  // 「這間房貼什麼」那一頁開著時整個 main 藏著，結果清單也住在 main 裡：到 04 先關那一頁（上一頁／下一頁、選單「救回刪掉的」，Fable 審查第 2 條）。
  if (step === "04" && document.body.classList.contains("zone-page-open")) document.getElementById("zone-page-close")?.click();
  const open = !document.getElementById("results-drawer")?.hidden;
  if (step === "04" && !open) window.openResults?.();
  else if (step !== "04" && open) window.closeResults?.();
}
window.showInputStep = showInputStep;
window.addEventListener("DOMContentLoaded", () => {
  document.body.dataset.step = stepFromUrl();
  placeDocBar(document.body.dataset.step);
  showResults(document.body.dataset.step);
  // 頂列在 app_shell.js 的 DOMContentLoaded 裡長出來（它先載）；標記等它長好。
  setTimeout(() => markTop(document.body.dataset.step));
  // 先接住（capture）：頁內換步驟不算離開這一頁，不問「要不要先存」。
  document.addEventListener("click", event => {
    const link = event.target.closest?.(".app-steps a");
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const url = new URL(link.href, location.href);
    if (url.pathname !== "/") return;
    event.preventDefault();
    event.stopPropagation();
    // 「這間房貼什麼」那一頁開著時整個輸入頁藏著：照它自己的「回房間方案輸入」關掉再換。
    if (document.body.classList.contains("zone-page-open")) document.getElementById("zone-page-close")?.click();
    const step = url.searchParams.get("step") || "01";
    showInputStep(step, {push: true});
    // 03 的第一層是「這間房貼什麼」（#1342）；切區與尺寸是第三層，從那一頁進去。
    // 還沒判定有沒有方案（讀取中）、或一份都沒有：不開；讀好以後 app.js 照網址的 step=03 自己開。
    if (step === "03" && !document.body.dataset.inputStart) window.openZoneOverview?.();
    window.scrollTo({top: 0});
  }, true);
  // 視窗改大小：平面圖的字照新寬度再畫一次（字量的是畫面上的寬，plan.js）。
  let resized = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resized);
    resized = setTimeout(() => { if (document.body.dataset.step === "01") window.drawShownPlan?.(); }, 150);
  });
  // 瀏覽器上一頁／下一頁：畫面跟著網址那一步。
  window.addEventListener("popstate", () => {
    const step = stepFromUrl();
    if (step === document.body.dataset.step) return;
    if (step === "01" && document.body.classList.contains("zone-page-open")) document.getElementById("zone-page-close")?.click();
    document.body.dataset.step = step;
    placeDocBar(step);
    markTop(step);
    window.renderCheckState?.();  // 跟 showInputStep 一樣：限制只在 03 講（審查 #1459 第 1 條）
    showResults(step);
    if (step === "01") { window.drawShownPlan?.(); window.drawRoom3d?.(); }
    else if (step === "03") window.openZoneOverview?.();
  });
});
})();
