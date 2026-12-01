// 全站外框（#1342，深灰施工圖）：在 body.app 的頁面上產生頂列，每頁同一份清單，目前這一頁標出來。
// 左邊 01–04 是做一間房的順序；右邊是不在順序裡的頁。只列伺服器真的有的頁。
// 04 結果是方案輸入頁的第三步（算過的結果與比較，?step=04）；結果頁、比較頁、搜尋紀錄都從那裡進去，所以也算在這一格。
(() => {
  const STEPS = [
    ["/", "房間", "01"],
    ["/search-start", "喇叭和座位", "02"],
    ["/?step=03", "貼什麼", "03"],
    ["/?step=04", "結果", "04"],
  ];
  // 自訂房間從 01 的「自訂（上傳）」進去，頂列只留材料庫（設計稿 v45）。
  const MORE = [
    ["/materials", "材料庫", "+"],
  ];
  // 也算在那一格的頁（網址開頭）：空白分開寫，不寫成三格的陣列（考卷照「[網址, 名字, 編號]」的樣子讀頂列清單）。
  const ALSO = {"/?step=04": "/results/ /compare/ /searches".split(" "), "/?step=03": ["/gradient"]};
  function current(path) {
    // 方案輸入頁分 01、03 兩步（input_steps.js），網址記 ?step=03。
    const step = new URLSearchParams(location.search).get("step");
    if (path === "/" && ["03", "04"].includes(step)) return `/?step=${step}`;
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
    // 頁面自己的頂列小工具（輸入頁：房間名字那顆選單、尺寸）排在材料庫左邊。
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
    if (url.pathname === "/" && location.pathname === "/") return;  // 輸入頁上換 01／03／04 不換頁（input_steps.js）
    const opened = typeof scheme !== "undefined" ? scheme?.scheme_id : null;
    const name = opened || new URLSearchParams(location.search).get("scheme");
    if (!name) return;
    url.searchParams.set("scheme", name);
    link.href = url.pathname + url.search;
  }
  document.addEventListener("click", withScheme, true);
  // 公尺的格子（step="0.1"）按上下鍵、點小箭頭，一律從「現在的值」精確加減 0.1（KKT 12-01）：瀏覽器自己的步進會先對齊
  // 0.1 的格點（6.65 按上變 6.7、按下變 6.6），兩格範圍一樣時最大會掉到最小底下。打兩位小數照收，只有步進這一下改。
  const STEP = 0.1, METRE = 'input[type=number][step="0.1"]';
  const shown = (value) => String(Number(value.toFixed(6)));
  let last = null, lastValue = "", pressed = null;
  function remember(event) {
    if (event.target.matches?.(METRE)) { last = event.target; lastValue = last.value; }
  }
  document.addEventListener("focusin", remember, true);
  document.addEventListener("pointerdown", (event) => { remember(event); pressed = event.target.matches?.(METRE) ? event.target : null; }, true);
  document.addEventListener("pointerup", () => { pressed = null; }, true);
  document.addEventListener("keydown", (event) => {
    const input = event.target;
    if (!input.matches?.(METRE) || !["ArrowUp", "ArrowDown"].includes(event.key) || event.altKey || event.ctrlKey || event.metaKey
        || input.disabled || input.readOnly || input.value === "" || !Number.isFinite(Number(input.value))) return;
    event.preventDefault();
    input.value = shown(Number(input.value) + (event.key === "ArrowUp" ? STEP : -STEP));
    last = input; lastValue = input.value;
    input.dispatchEvent(new Event("input", {bubbles: true}));
    input.dispatchEvent(new Event("change", {bubbles: true}));
  }, true);
  // 小箭頭：瀏覽器已經走了一步（對齊過格點），在別人聽到之前照方向改回「上一個值 ± 0.1」；打字的 input 帶 inputType，不碰。
  document.addEventListener("input", (event) => {
    const input = event.target;
    if (!input.matches?.(METRE)) return;
    if (input === pressed && !event.inputType && input === last && lastValue !== "" && input.value !== "") {
      const before = Number(lastValue), now = Number(input.value);
      if (Number.isFinite(before) && Number.isFinite(now) && now !== before) input.value = shown(before + Math.sign(now - before) * STEP);
    }
    last = input; lastValue = input.value;
  }, true);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
