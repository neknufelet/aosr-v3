// 方案輸入頁分兩步（#1342 定稿）：01 房間（房間、喇叭、座位）與 03 貼什麼（牆上切區、每一區貼什麼、算一次）。
// 同一頁、同一份方案，只露現在那一步；網址記 ?step=03（01 不寫），重新整理或從別頁點「03 貼什麼」回來還在那一步。
// 頂列 01／03 兩格在這一頁按下去不重新載入（沒存的改動不會丟），只換露出的那一段。
(() => {
const STEPS = ["01", "03"];
function stepFromUrl() {
  // ?zones= 直接打開「這間房貼什麼」時由 zone_overview.js 打開那一頁的時候換到 03；那一份沒打開就留在 01。
  const step = new URLSearchParams(location.search).get("step");
  return STEPS.includes(step) ? step : "01";
}
function markTop(step) {
  for (const link of document.querySelectorAll(".app-steps a")) {
    const url = new URL(link.href, location.href);
    if (url.pathname !== "/") continue;
    const mine = (url.searchParams.get("step") || "01") === step;
    if (mine) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
}
function showInputStep(step) {
  if (!STEPS.includes(step)) return;
  document.body.dataset.step = step;
  const url = new URL(location.href);
  if (step === "01") url.searchParams.delete("step"); else url.searchParams.set("step", step);
  history.replaceState(history.state, "", url);
  markTop(step);
  if (step === "01") window.drawRoom3d?.();
}
window.showInputStep = showInputStep;
window.addEventListener("DOMContentLoaded", () => {
  document.body.dataset.step = stepFromUrl();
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
    showInputStep(url.searchParams.get("step") || "01");
    window.scrollTo({top: 0});
  }, true);
});
})();
