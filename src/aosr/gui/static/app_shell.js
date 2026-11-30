// 全站外框（#1342，深灰施工圖）：在 body.app 的頁面上產生頂列，每頁同一份清單，目前這一頁標出來。
// 左邊 01–04 是做一間房的順序；右邊是不在順序裡的頁。只列伺服器真的有的頁。
// 結果頁、比較頁從搜尋紀錄進去，所以算在「04 結果」那一格。
(() => {
  const STEPS = [
    ["/", "房間", "01"],
    ["/search-start", "喇叭和座位", "02"],
    ["/?step=03", "貼什麼", "03"],
    ["/searches", "結果", "04"],
  ];
  // 自訂房間從 01 的「自訂（上傳）」進去，頂列只留材料庫（設計稿 v45）。
  const MORE = [
    ["/materials", "材料庫", "+"],
  ];
  const ALSO = {"/searches": ["/results/", "/compare/"], "/?step=03": ["/gradient"]};
  function current(path) {
    // 方案輸入頁分 01、03 兩步（input_steps.js），網址記 ?step=03。
    if (path === "/" && new URLSearchParams(location.search).get("step") === "03") return "/?step=03";
    if (path === "/room-model" || path.startsWith("/room-model/")) return "/";  // 自訂房間是 01 房間的一種
    for (const [href] of [...STEPS, ...MORE]) {
      if (href === "/" ? path === "/" : path === href || path.startsWith(href + "/")) return href;
      if ((ALSO[href] || []).some((prefix) => path.startsWith(prefix))) return href;
    }
    return null;
  }
  function links(className, label, list, here, numbered) {
    const nav = document.createElement("nav");
    nav.className = className;
    nav.setAttribute("aria-label", label);
    for (const [href, text, mark] of list) {
      const a = Object.assign(document.createElement("a"), {href});
      if (href === here) a.setAttribute("aria-current", "page");
      if (numbered) a.append(Object.assign(document.createElement("b"), {textContent: mark}));
      a.append(text);
      nav.append(a);
    }
    return nav;
  }
  function build() {
    const body = document.body;
    if (!body.classList.contains("app") || document.querySelector(".app-top")) return;
    const here = current(location.pathname);
    const top = document.createElement("header");
    top.className = "app-top";
    const brand = Object.assign(document.createElement("a"), {className: "brand", href: "/", textContent: "AOSR"});
    const title = Object.assign(document.createElement("span"), {className: here ? "title" : "title shown", textContent: document.title});
    const slot = Object.assign(document.createElement("div"), {className: "sp"});
    const more = links("app-more", "其他頁", MORE, here, false);
    top.append(brand, links("app-steps", "做一間房的步驟", STEPS, here, true), title, slot, more);
    body.prepend(top);
    // 頁面自己的頂列小工具（輸入頁：方案名字、尺寸、換一個方案）排在材料庫左邊。
    const tools = document.querySelector("[data-top-tools]");
    if (tools) top.insertBefore(tools, more);
  }
  // 01、02、03 是同一份方案的三步：按下去的那一刻帶上現在這一份（網址的 ?scheme=，輸入頁上是開著的那一份），
  // 不然另一頁會開最近存的別份。先接住（capture），比各頁自己的處理先改好網址。
  function withScheme(event) {
    const link = event.target.closest?.(".app-steps a");
    if (!link) return;
    const url = new URL(link.href, location.href);
    if (url.pathname !== "/" && url.pathname !== "/search-start") return;
    if (url.pathname === "/" && location.pathname === "/") return;  // 輸入頁上換 01／03 不換頁（input_steps.js）
    const opened = typeof scheme !== "undefined" ? scheme?.scheme_id : null;
    const name = opened || new URLSearchParams(location.search).get("scheme");
    if (!name) return;
    url.searchParams.set("scheme", name);
    link.href = url.pathname + url.search;
  }
  document.addEventListener("click", withScheme, true);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
