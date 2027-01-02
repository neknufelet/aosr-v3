// 全站外框（#1342，深灰施工圖）：在 body.app 的頁面上產生頂列，每頁同一份清單，目前這一頁標出來。
// 左邊 01–04 是做一間房的順序；右邊是不在順序裡的頁。只列伺服器真的有的頁。
// 04 結果是方案輸入頁的第三步（算過的結果與比較，?step=04）；結果頁、比較頁、搜尋紀錄都從那裡進去，所以也算在這一格。
// 送出跳頁之後等多久還在這一頁，就算下一頁沒打開成、把鎖放開：輸入頁「開始最佳化材料」（zone_modes.js）與 02「用第 N 組，下一步」
// （search_results.js）共用。兩頁都先載入這一支，所以住這裡。等多久是隨手定的，沒有量測依據：本機下一頁一般幾十毫秒就回來。
window.LEAVE_WAIT_MS = 10000;
// 秒數寫成白話的「跑了多久／約剩多久」（01 搜房型、02 搜擺位頁底與第三階段頁共用）：不到一分鐘、幾分、幾小時幾分。
window.durationWords = (seconds) => {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  if (seconds < 60) return "不到 1 分";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} 分`;
  const hours = Math.floor(minutes / 60), rest = minutes % 60;
  return rest ? `${hours} 小時 ${rest} 分` : `${hours} 小時`;
};
(() => {
  const STEPS = [
    ["/", "房間", "01"],
    ["/search-start", "喇叭和座位", "02"],
    ["/?step=03", "材料", "03"],
    ["/?step=04", "結果", "04"],
  ];
  // 自訂房間從 01 的「自訂（上傳）」進去，頂列只留材料庫（設計稿 v45）。
  const MORE = [
    ["/materials", "材料庫", "+"],
  ];
  // 也算在那一格的頁（網址開頭）：空白分開寫，不寫成三格的陣列（考卷照「[網址, 名字, 編號]」的樣子讀頂列清單）。
  const ALSO = {"/?step=04": "/results/ /compare/".split(" ")};
  // 步驟底下的子頁：那一格寫成「‹ 03 材料｜最佳化材料」「‹ 04 結果｜兩份方案比較」，左半按了回那一步，右半是現在這一頁。
  // 回上一步只在這裡一處，頁面裡不再各放一顆。結果頁的右半先寫「結果」，讀到是哪一份才換成階段名（drawUnder）。
  const UNDER = Object.entries({"/gradient": ["03", "最佳化材料"], "/results/": ["04", "結果明細"], "/compare/": ["04", "兩份方案比較"]})
    .map(([path, words]) => [path, ...words]);
  // 方案代號給人看的名字：規則照 run_names.py 的 display_name（代號本身、網址、比對都不動，只決定印成什麼）。
  const SAVED_NAME = /^(.+)-(search|recalc|orig)-[0-9a-f]{8}(?:-([2-9]|[1-9][0-9]+))?$/;
  const REFINED_NAME = /^[0-9a-f]{32}-(?:baseline|trial-([0-9]+))-verification$/;
  function splitName(name) {
    const found = SAVED_NAME.exec(name);
    if (!found) return [name, ""];
    const [root, before] = splitName(found[1]), copy = found[3] ? `第 ${found[3]} 版` : "";
    if (found[2] === "orig") {
      if (copy) return [root, `從原牆改的${copy}`];
      const version = /第 [0-9]+ 版/.exec(before);
      return [root, version ? `原牆（對照${version[0]}）` : "原牆"];
    }
    const stage = found[2] === "recalc" ? "最佳化後（重新計算）" : before.includes("最佳化後") ? "再最佳化後" : "最佳化後";
    return [root, copy ? `${stage}・${copy}` : stage];
  }
  window.aosrNameParts = (name) => {
    const refined = REFINED_NAME.exec(name || "");
    if (refined) return ["擺位搜尋", refined[1] === undefined ? "原本擺法" : `第 ${Number(refined[1])} 號候選`];
    return splitName(name || "");
  };
  window.aosrName = name => window.aosrNameParts(name).filter(Boolean).join("｜");
  let why = null;  // 頂列那一句「為什麼沒走」（「開新房間」右邊）；輸入頁自己有開新房間那一塊，沒有這一句
  // 「上次打開的方案」記在瀏覽器裡（localStorage，#1735 第 2 條）：頂列 01–04 點下去時頁面跟網址都不知道方案就退回這一份。
  const LAST_SCHEME = "aosr.lastScheme";
  function rememberScheme(name) {
    if (!name) return;
    try { localStorage.setItem(LAST_SCHEME, name); } catch { /* 不能用就照現在的行為 */ }
  }
  function lastScheme() {
    try { return localStorage.getItem(LAST_SCHEME) || null; } catch { return null; }
  }
  window.rememberLastScheme = rememberScheme;
  window.lastSchemeName = lastScheme;
  rememberScheme(new URLSearchParams(location.search).get("scheme"));  // 網址帶 ?scheme= 開頁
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
    const steps = links("app-steps", "做一間房的步驟", STEPS, here, true);
    const under = UNDER.find(([path]) => path.endsWith("/") ? location.pathname.startsWith(path) : location.pathname === path);
    if (under) {
      const back = [...steps.children].find(link => link.querySelector("b").textContent === under[1]);
      back.removeAttribute("aria-current");
      back.classList.add("app-back");
      back.title = under[1] === "04" ? "回結果清單，勾選與篩選都還在" : "回 03 改材料";
      const arrow = Object.assign(document.createElement("i"), {textContent: "‹"});
      arrow.setAttribute("aria-hidden", "true");
      back.prepend(arrow, " ");
      back.querySelector("b").after(" ");
      if (under[1] === "04") back.dataset.roomStep = "04";  // 網址帶上那一間與 A、B（pointToRoom）
      const now = Object.assign(document.createElement("span"), {className: "app-under", textContent: under[2]});
      now.setAttribute("aria-current", "page");
      back.after(now);
    }
    const title = Object.assign(document.createElement("span"), {className: here || under ? "title" : "title shown", textContent: document.title});
    const slot = Object.assign(document.createElement("div"), {className: "sp"});
    const more = links("app-more", "其他頁", MORE, here, false);
    top.append(brand, steps, title, slot, more);
    body.prepend(top);
    // 頁面自己的頂列小工具（輸入頁：房間名字那顆選單、尺寸）排在材料庫左邊。
    const tools = document.querySelector("[data-top-tools]");
    if (tools) top.insertBefore(tools, more);
    buildRoomMenu(top, more);
    // 「開新房間」每一頁都在頂列（老闆 12-01 找不到）：輸入頁自己有那一顆（打開範本那一塊），別頁是一顆白框連結，
    // 回輸入頁、開頁就打開那一塊（app.js 看網址的 ?new）。
    if (!document.getElementById("choose-template")) {
      const fresh = Object.assign(document.createElement("a"), {className: "top-new", href: "/?new=1", textContent: "開新房間"});
      // 存不成留下來時講一句為什麼沒走（包一審查 L1）：紅字跟各頁訊息列同一個樣子，排在「開新房間」右邊。
      why = Object.assign(document.createElement("span"), {className: "notice", hidden: true});
      why.setAttribute("role", "status");
      why.style.cssText = "align-self:center;margin-left:8px;font-size:13px";
      // 這一頁還有排隊沒存完的改動（02 的天雲，search_cloud.js 的 pendingSaves）：先等存好再走，存不成就留下。
      // 只接一般的左鍵；新分頁開、按著鍵點照瀏覽器自己的。
      fresh.addEventListener("click", async (event) => {
        const waiting = window.pendingSaves?.();
        if (!waiting || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        why.hidden = true;
        fresh.setAttribute("aria-busy", "true");
        const saved = await waiting;
        fresh.removeAttribute("aria-busy");
        if (saved) { location.assign(fresh.href); return; }
        why.textContent = "右欄有改動沒存成，先處理再開新房間";
        why.hidden = false;
      });
      const room = document.getElementById("room-menu-anchor");  // 頂列右端固定：開新房間｜房間名 ▾｜材料庫（#2089）
      top.insertBefore(fresh, room || more);
      top.insertBefore(why, room || more);
    }
    watchGpu(top, more);
    followResultRoom();
  }
  // ---- 房間選單（#2089）：右上角房間名那一顆，每一頁都有。輸入頁的選單寫在網頁裡、由 home.js 管（複製、刪掉就地做）；
  // 別頁這裡長一顆一樣的：第一層是這一間到哪、一顆直達；「切換別間」按了才攤開；複製、刪掉、救回帶回輸入頁做（app.js 看網址的 ?room=）。 ----
  const MENU_CSS = `
.app-top .room-anchor{position:relative;display:flex;align-items:center;margin:0 0 0 12px}
.app-top #room-menu-button{display:flex;align-items:center;max-width:18rem;margin:0;padding:3px 12px;white-space:nowrap}
.app-top #room-menu-button .room-name{overflow:hidden;margin-right:7px;text-overflow:ellipsis}
.app-top .app-more{border-left:0}
.app-top .room-menu{position:absolute;z-index:30;top:100%;right:0;width:420px;max-width:92vw;max-height:80vh;overflow-y:auto;background:var(--panel);border:1px solid var(--ctl-line)}
.app-top .room-menu .room-part{margin:0;padding:12px 16px;border-top:1px solid var(--line)}
.app-top .room-menu .room-now{border-top:0;background:var(--bg)}
.app-top .room-menu .room-fold{padding:4px 0}
.app-top .room-menu #room-list{padding:0 16px}
.app-top .room-menu .room-open{display:flex;align-items:center;justify-content:space-between;width:100%;margin:0;padding:9px 16px;border:0;background:none;font-size:13.5px}
.app-top .room-menu .room-open:hover:not(:disabled){box-shadow:none;text-decoration:underline}
.app-top .room-menu .room-open small{color:var(--soft);font-size:12.5px}
.app-top .room-menu .room-other{display:flex;justify-content:space-between;gap:12px;padding:7px 0 7px 22px;border-top:1px solid var(--line);font-size:13.5px;text-decoration:none}
.app-top .room-menu .room-other:hover{background:var(--ctl)}
.app-top .room-menu .room-other b{overflow:hidden;text-overflow:ellipsis;font-weight:500}
.app-top .room-menu .room-said{flex:none;color:var(--soft);font-size:12.5px}
.app-top .room-menu .room-manage{display:flex;gap:20px;font-size:13px}
.app-top #ss-scheme-name{display:none}`;   // 02 頂列自己那個房間名：同一個字不寫兩次（元素留著，那一頁的腳本還在寫它）
  function roomName() {
    const opened = typeof scheme !== "undefined" ? scheme?.scheme_id : null;
    return opened || new URLSearchParams(location.search).get("scheme") || resultRoom("01") || document.body?.dataset.scheme || lastScheme();
  }
  const el = (tag, className = "", textContent = "") => Object.assign(document.createElement(tag), {className, textContent});
  let roomRows = null;  // 別間清單：打開選單才問
  function buildRoomMenu(top, more) {
    if (document.getElementById("scheme-menu-button")) return;
    if (!window.finishSteps) document.head.append(Object.assign(document.createElement("script"), {src: "/static/finish_steps.js", onload: followRoom}));
    document.head.append(Object.assign(document.createElement("style"), {textContent: MENU_CSS}));
    const anchor = Object.assign(el("div", "room-anchor"), {id: "room-menu-anchor", hidden: true});
    const open = Object.assign(el("button"), {id: "room-menu-button", type: "button"});
    open.setAttribute("aria-haspopup", "menu"); open.setAttribute("aria-expanded", "false"); open.setAttribute("aria-controls", "room-menu");
    open.append(el("span", "room-name"), " ▾");
    const menu = Object.assign(el("div", "room-menu"), {id: "room-menu", hidden: true});
    menu.setAttribute("role", "menu"); menu.setAttribute("aria-label", "房間");
    const now = el("section", "room-part room-now"), fold = el("section", "room-part room-fold"), manage = el("section", "room-part room-manage");
    const others = Object.assign(el("button", "room-open", "切換別間 ▸"), {id: "room-others", type: "button"}), list = Object.assign(el("div"), {id: "room-list", hidden: true});
    others.setAttribute("role", "menuitem"); others.setAttribute("aria-expanded", "false"); others.setAttribute("aria-controls", "room-list");
    others.append(el("small"));
    const foldOthers = (shown) => {
      list.hidden = !shown; others.setAttribute("aria-expanded", String(shown));
      others.firstChild.textContent = shown ? "切換別間 ▾" : "切換別間 ▸";
      if (shown) drawRoom();
    };
    fold.append(others, list);
    for (const [act, words] of [["copy", "複製一份"], ["delete", "刪掉"], ["archived", "救回刪掉的"]]) {
      const link = Object.assign(el("a", "", words), {href: "/"});
      link.dataset.room = act; link.setAttribute("role", "menuitem");
      manage.append(link);
    }
    menu.append(now, fold, manage);
    anchor.append(open, menu);
    top.insertBefore(anchor, more);
    const show = shown => {
      menu.hidden = !shown; open.setAttribute("aria-expanded", String(shown));
      if (!shown) return;
      foldOthers(false);
      drawRoom(); askRooms();
      menu.querySelector("[role=menuitem]")?.focus();
    };
    open.onclick = () => show(menu.hidden);
    others.onclick = () => foldOthers(list.hidden);
    document.addEventListener("pointerdown", event => { if (!event.target.closest?.("#room-menu-anchor")) show(false); });
    menu.addEventListener("keydown", event => {
      const items = [...menu.querySelectorAll("[role=menuitem]")].filter(node => node.offsetHeight), at = items.indexOf(document.activeElement);
      const next = {ArrowDown: (at + 1) % items.length, ArrowUp: (at + items.length - 1) % items.length, Home: 0, End: items.length - 1}[event.key];
      if (next !== undefined) { event.preventDefault(); items[next].focus(); }
      if (event.key === "Escape") { show(false); open.focus(); }
    });
    // 02 換讀別份方案不換頁：那一頁把名字寫進 #ss-scheme-name 的那一刻跟著換。
    const named = document.getElementById("ss-scheme-name");
    if (named) new MutationObserver(drawRoom).observe(named, {childList: true, characterData: true, subtree: true});
    // 結果頁讀完才知道是哪一份（results.js 寫在 body 的 data-scheme）：寫上去的那一刻跟著換，不停在上次打開的那一間等下一次輪詢（#2237）。
    new MutationObserver(drawRoom).observe(document.body, {attributes: true, attributeFilter: ["data-scheme", "data-room"]});
    // 頁內換房只改網址、不換頁（最佳化材料頁自己的下拉）：網址一改，頂列的房名與小方點跟著換，不等下一次輪詢或開選單。
    for (const act of ["pushState", "replaceState"]) {
      const change = history[act];
      history[act] = function (...values) { change.apply(this, values); drawRoom(); };
    }
    window.addEventListener("popstate", drawRoom);
    drawRoom();
  }
  // 換到別間：02、最佳化材料那兩頁留在那一頁換方案，其餘的頁講的是某一筆結果，換間就回輸入頁。
  function roomHref(name) {
    const path = ["/search-start", "/gradient"].includes(location.pathname) ? location.pathname : "/";
    return `${path}?scheme=${encodeURIComponent(name)}`;
  }
  // 每問一次加一：只收最新那一次的，晚到的舊回覆不蓋掉新的（同 home.js 的 fetchHome）。
  let roomAsked = 0;
  async function askRooms() {
    const mine = ++roomAsked;
    const [data, results, runs] = await Promise.all([ask("/api/home"), ask("/api/results"), ask("/api/runs")]);
    if (mine !== roomAsked) return;
    const names = rows => new Set((rows || []).map(row => row.scheme_id));
    // 有結果檔就寫「算過」，還在算的先判（finish_steps.js 的 brief）；結果或正在算的清單沒讀到是 null，不是沒算過。
    const done = names(results?.results), going = names(runs?.running);
    const none = results?.results && runs?.running ? false : null;
    if (data?.schemes) roomRows = data.schemes.map(({name}) => ({name, running: going.has(name), finished: done.has(name) || none}));
    drawRoom();
  }
  let followed = false;
  function followRoom() {
    if (followed || !window.finishSteps) return;
    followed = true;
    window.finishSteps.onChange(drawRoom);
    drawRoom();
  }
  function drawRoom() {
    const anchor = document.getElementById("room-menu-anchor");
    if (!anchor) return;
    followRoom();
    const name = roomName(), steps = window.finishSteps, menu = anchor.querySelector(".room-menu");
    anchor.hidden = !name;
    if (!name) return;
    const label = anchor.querySelector(".room-name");
    const shown = window.aosrName(name);
    if (label.textContent !== shown) { label.textContent = shown; label.title = shown; }
    const mine = roomRows?.find(row => row.name === name), others = (roomRows || []).filter(row => row.name !== name);
    if (steps) {
      const seen = steps.view(name, {schemes: roomRows && roomRows.map(row => row.name)});
      roomDot(anchor.querySelector("#room-menu-button"), steps.needsYou(seen));
      if (!menu.hidden) steps.renderCard(menu.querySelector(".room-now"), seen, {name, hasResult: Boolean(mine?.done), close: () => { menu.hidden = true; }});
    }
    if (menu.hidden) return;
    menu.querySelector(".room-open small").textContent = roomRows ? `${others.length} 間` : "";
    const list = menu.querySelector("#room-list"), mark = JSON.stringify([name, others.map(row => row.name), Boolean(roomRows)]);
    if (list.dataset.mark !== mark) {
      list.dataset.mark = mark;
      list.replaceChildren(...others.map(row => {
        const link = Object.assign(el("a", "room-other"), {href: roomHref(row.name)});
        link.setAttribute("role", "menuitem"); link.dataset.keepScheme = "1";
        link.append(el("b", "", window.aosrName(row.name)), el("span", "room-said"));
        return link;
      }));
      if (!others.length) list.append(el("p", "room-none", roomRows ? "沒有其他房間" : "還沒讀到其他房間"));
    }
    // 每一間到哪會變（算完、沒算成、清單晚一步才讀到）：只換那一句，不重畫連結，游標留在原處。
    if (steps) {
      const schemes = roomRows && roomRows.map(row => row.name);
      list.querySelectorAll(".room-said").forEach((said, index) =>
        steps.sayBrief(said, steps.brief(others[index].name, {...others[index], schemes})));
      if (!list.hidden) steps.lookInto(others.map(row => row.name));
    }
    for (const link of menu.querySelectorAll("[data-room]")) link.href = `/?scheme=${encodeURIComponent(name)}&room=${link.dataset.room}`;
  }
  // 房間名旁的橘色小方點：有一步等你按、或正在跑。
  function roomDot(button, shown) {
    const old = button.querySelector(".room-dot");
    if (Boolean(old) === shown) return;
    if (old) { old.remove(); return; }
    const dot = el("i", "room-dot");
    dot.setAttribute("role", "img"); dot.setAttribute("aria-label", "最佳化材料還沒收尾");
    window.finishSteps?.style();
    button.prepend(dot);
  }
  window.aosrRoomDot = roomDot;
  // 顯卡沒接上就在頂列掛一句提醒（#1591，老闆 12-03：沒用顯卡要提醒）。網頁開機時在背景查，查完之前每幾秒再問一次；
  // 句子由伺服器給，頁面不自己判斷。一直問不到（舊服務沒有這一條）就不寫字。
  const GPU_POLL_MS = 3000, GPU_POLL_LIMIT = 60;
  async function watchGpu(top, more, tries = 0) {
    let status = null;
    try {
      const reply = await fetch("/api/gpu-status", {cache: "no-store"});
      if (reply.ok) status = await reply.json();
    } catch { status = null; }
    // 還在查、或這一次沒問到（網路斷一下、伺服器忙）都再問，總次數有上限。
    if ((status === null || status.state === "checking") && tries < GPU_POLL_LIMIT) {
      setTimeout(() => watchGpu(top, more, tries + 1), GPU_POLL_MS);
      return;
    }
    if (!status?.warning || top.querySelector(".gpu-warn")) return;
    const warn = Object.assign(document.createElement("span"),
      {className: "gpu-warn", textContent: status.warning, title: status.warning});
    warn.setAttribute("role", "alert");
    top.insertBefore(warn, more);
  }
  // 頂列步驟連結（01、02、03、04）離開這一頁之前，也等這一頁排隊沒存完的改動（02 的天雲，search_cloud.js 的 pendingSaves；
  // 逐塊審主線第五步 5a M8：修前只有「開新房間」會等，按步驟連結直接離頁，排著的那一筆沒送出去）。等的時候又排進來的一起等完
  // （同 search_start.js 開跑前那一段），全部存好才走；有一筆沒存成就留下，頂列講一句。只接一般的左鍵；比 withScheme 先接住，
  // 網址照它改好的走。
  async function leaveAfterSaves(event) {
    // 頂列「材料庫」與左上 AOSR 也會離開這一頁（第五步 5a M8 另一半，協調方 12-04），跟 01～04 同一條。
    const link = event.target.closest?.(".app-steps a, .app-more a, .app-top a.brand, .room-menu a[href]");
    let waiting = link ? window.pendingSaves?.() : null;
    if (!waiting || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (why) why.hidden = true;
    link.setAttribute("aria-busy", "true");
    let saved = true;
    for (; waiting; waiting = window.pendingSaves?.()) saved = await waiting && saved;
    link.removeAttribute("aria-busy");
    if (saved) { location.assign(link.href); return; }
    if (!why) return;
    why.textContent = "右欄有改動沒存成，先處理再換頁";
    why.hidden = false;
  }
  document.addEventListener("click", leaveAfterSaves, true);
  // 01、02、03 是同一份方案的三步：按下去的那一刻帶上現在這一份（網址的 ?scheme=，輸入頁上是開著的那一份），
  // 不然另一頁會開最近存的別份。先接住（capture），比各頁自己的處理先改好網址。
  // 01 的「自訂」12-05 起留在 01（room_shape.js），不再換頁；直接開 /room-model 那一頁照舊帶網址的 ?scheme=。
  function withScheme(event) {
    const link = event.target.closest?.(".app-steps a");
    if (!link || link.dataset.keepScheme) return;  // 最佳化材料頁的「‹ 03 材料」自己指名哪一間（gradient.js 的 linkToInput）
    const url = new URL(link.href, location.href);
    if (url.pathname !== "/" && url.pathname !== "/search-start" && url.pathname !== "/room-model") return;
    if (url.pathname === "/" && location.pathname === "/") return;  // 輸入頁上換 01／03／04 不換頁（input_steps.js）
    // 輸入頁看開著的那一份（openedId）：刪光方案進空畫面時它是 null，表單那一份（scheme）卻還記著刪掉那一份的代號；
    // 是 null 也不准退回網址或上次打開的那一份（退回 localStorage 可能又帶著剛刪掉那一份）。
    // 別頁看頁面自己讀到的方案（scheme?.scheme_id、網址 ?scheme=、結果頁讀完結果寫在 body 的 data-scheme），
    // 先於上次打開的那一份（審查 #1735 第 7 條）；頁面跟網址都不知道方案時，別頁才退回上次打開的那一份。
    // 取不到名字也要把上一次按下時改寫進連結的那一格拿掉（第五步 5a agy N7：修前帶著已刪的那一份走）。
    const onInput = typeof openedId !== "undefined";
    const opened = !onInput && typeof scheme !== "undefined" ? scheme?.scheme_id : null;
    const named = onInput
      ? (openedId || null)
      : (opened || new URLSearchParams(location.search).get("scheme") || resultRoom(link.querySelector("b")?.textContent)
        || document.body?.dataset.scheme || null);
    const name = named || (onInput ? null : lastScheme());
    if (named) rememberScheme(named);
    if (name) url.searchParams.set("scheme", name);
    else url.searchParams.delete("scheme");
    link.href = url.pathname + url.search;
  }
  document.addEventListener("click", withScheme, true);
  // ---- 正在算的那一跑（#1735 第 1 條）：每一頁頂列一顆「正在算 …　回去看 ▸」；別的腳本共用 window.aosrRunning() ----
  const RUNNING_SEARCH = new Set(["starting", "searching", "finishing", "stopping"]);
  const RUNNING_GRADIENT = new Set(["checking", "searching", "stopping", "endpoint_running", "endpoint_stopping"]);
  const RUNNING_BUILD = new Set(["preparing", "building", "fixed_checking", "validating", "checking", "installing", "stopping"]);
  const RUNNING_POLL_MS = 5000, RUNNING_ASK_MS = 4000;
  async function ask(path) {
    try {  // 問太久就當問不到：等它的頁（02 讀方案、下拉加字）不准被它卡住（審查 #1735 第 8 條）
      const reply = await fetch(path, {cache: "no-store", signal: AbortSignal.timeout(RUNNING_ASK_MS)});
      return reply.ok ? await reply.json() : null;
    } catch { return null; }  // 問不到就不畫、不報錯
  }
  let asking = null, runningNow = [];  // runningNow：最近一次問到、正在算的全部，新的在前
  function newest() {
    if (asking) return asking;
    const number = window.finishSteps?.ticket() ?? 0;  // 問之前拿號：收尾那邊送出過動作之後，更早問的這一份就不算數（#2089）
    const pending = (async () => {
      const [search, gradient, runs] = await Promise.all([ask("/api/search-jobs"), ask("/api/gradient/jobs"),
        onInputPage() ? null : ask("/api/runs")]);  // 輸入頁自己在問、而且問得更勤（app.js 的 poll），不重複問
      // 這一次沒問到（逾時、斷線、回錯）不等於沒在算：留著上一次問到的，不拆掉停止鈕、不丟掉鍵盤焦點，下一輪再問（#2284）。
      if (runs) calcSeen = {runs: runs.running || [], at: Date.now()};
      if (search?.jobs) window.aosrSearchJobs = search.jobs;  // 04「這一間」認得出這一間搜擺位的細算結果（app.js）
      window.aosrGradientListing = [gradient, number];
      window.finishSteps?.listed(gradient, number);
      const found = [];
      for (const job of search?.jobs || []) {
        if (!RUNNING_SEARCH.has(job.state)) continue;
        const name = encodeURIComponent(job.scheme_id), id = encodeURIComponent(job.job_id);
        found.push(job.stage_one
          ? {scheme: job.scheme_id, stage: "01", doing: "搜房型", label: "搜房型中", href: `/?scheme=${name}`, job: job.job_id,
             state_text: job.state_text, created_at: job.created_at}
          : {scheme: job.scheme_id, stage: "02", doing: "搜擺位", label: "搜擺位中", href: `/search-start?scheme=${name}&job=${id}`,
             job: job.job_id, state_text: job.state_text, created_at: job.created_at});
      }
      for (const job of gradient?.jobs || []) {
        if (!RUNNING_GRADIENT.has(job.state)) continue;
        found.push({scheme: job.scheme_id, stage: "03", doing: "最佳化材料", label: "最佳化材料中",
          href: `/gradient?scheme=${encodeURIComponent(job.scheme_id)}&job=${encodeURIComponent(job.job_id)}`,
          job: job.job_id, state_text: job.state_text, created_at: job.created_at});
      }
      const prep = gradient?.prepare;
      if (prep && prep.state === "preparing") {
        found.push({scheme: prep.scheme_id, stage: "03", doing: "最佳化材料", label: "最佳化材料中（先準備）",
          href: `/gradient?scheme=${encodeURIComponent(prep.scheme_id)}`,
          job: prep.build_id, state_text: prep.progress_text || "先準備中", created_at: prep.created_at});
      }
      for (const build of gradient?.running_builds || []) {
        if (!RUNNING_BUILD.has(build.state)) continue;
        if (found.some((item) => item.job === build.build_id)) continue;
        found.push({scheme: build.scheme_id, stage: "03", doing: "最佳化材料", label: "最佳化材料中（先準備）",
          href: `/gradient?scheme=${encodeURIComponent(build.scheme_id)}`,
          job: build.build_id, state_text: build.state_text || "先準備中", created_at: build.created_at});
      }
      found.sort((a, b) => (b.created_at || 0) - (a.created_at || 0));  // 有好幾個就取最新的
      runningNow = found;
      return found[0] || null;
    })();
    asking = pending;
    const done = () => { if (asking === pending) asking = null; };
    pending.then(done, done);
    return pending;
  }
  window.aosrRunning = newest;
  // 馬上再問一次：正在路上的那一次是之前問的，等它回來再另外問。
  window.aosrRefreshRunning = async () => { await asking; await watchRunning(); };
  // 跳去正在算的那一跑之前先等這一頁排隊的存檔（02 的天雲，search_cloud.js 的 pendingSaves）做完；存不成回假、留在這一頁
  // （審查 #1735 第 3 條，跟頂列「開新房間」同一條路）。
  // 等的時候又排進來的也等完（跟 search_results.js 寫回前那一段同一個迴圈）；已經在等著走的再按一次不另開一條，回 null（審查 #1736 第 3 條）。
  let going = false;
  window.aosrGo = async (href) => {
    if (going) return null;
    going = true;
    try {
      for (let waiting = window.pendingSaves?.(); waiting; waiting = window.pendingSaves?.()) {
        if (!await waiting) return false;
      }
      location.assign(href);
      return true;
    } finally {
      going = false;
    }
  };
  function goLink(href, text) {
    const link = Object.assign(document.createElement("a"), {href, textContent: text});
    // 指名哪一份方案的連結：01 離頁那一問不准把網址的方案換成現在開著的那一份（home.js，審查 #1735 第 1 條）。
    link.dataset.keepScheme = "1";
    link.addEventListener("click", async (event) => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !window.pendingSaves?.()) return;
      event.preventDefault();
      if (await window.aosrGo(link.href) !== false) return;
      // 存不成留在這一頁：連結旁邊講一句為什麼沒走（審查 #1736 第 3 條），紅字跟頂列「開新房間」那一句同一個樣子。
      let why = link.nextElementSibling?.classList.contains("go-why") ? link.nextElementSibling : null;
      if (!why) {
        why = Object.assign(document.createElement("span"), {className: "notice go-why"});
        why.setAttribute("role", "status");
        why.style.cssText = "align-self:center;margin-left:8px;font-size:13px";
        link.after(why);
      }
      why.textContent = "右欄有改動沒存成，先處理再走";
    });
    return link;
  }
  window.aosrGoLink = goLink;
  function pageScheme() {
    const opened = typeof scheme !== "undefined" ? scheme?.scheme_id : null;
    return opened || new URLSearchParams(location.search).get("scheme") || null;
  }
  window.aosrRedrawRunning = () => { drawRunning(); drawCalc(); };  // 輸入頁換了一間：照剛問到的那一份馬上重判，不等下一次輪詢
  function drawRunning() {
    // 正在最佳化材料（03）的不在頂列另寫一句、也不在 03 那格加橘點：這一間的看房間名旁的小方點與選單第一層，別間的看「切換別間」
    // 那一列（#2089 定稿第二、六節：橘色只給頁底那一顆與房間名旁的小方點）。01、02 正在算的照舊。
    const info = runningNow.find(item => item.stage !== "03") || null;
    const top = document.querySelector(".app-top");
    if (top) {
      const text = info ? `正在算 ${window.aosrName(info.scheme)} · ${info.label}　回去看 ▸` : "";
      const old = top.querySelector("#top-running");
      // 同一跑還在算：只換滑過的字，不重建連結（重建會讓用鍵盤停在上面的人失去焦點，審查 #1735 第 9 條）。
      if (old && info && old.textContent === text && old.getAttribute("href") === info.href) {
        old.title = info.state_text || "";
      } else {
      for (const why of top.querySelectorAll(".go-why")) why.remove();  // 那一句跟著那一顆：換了或沒了就收掉（審查 #1736 第二輪 b2）
      old?.remove();
      for (const dot of top.querySelectorAll(".top-running-dot")) dot.remove();
      if (info) {
        const steps = top.querySelector(".app-steps");
        const link = Object.assign(goLink(info.href, text), {id: "top-running", className: "top-running"});
        if (info.state_text) link.title = info.state_text;
        steps.after(link);
        const cell = [...steps.querySelectorAll("a")].find((node) => node.querySelector("b")?.textContent === info.stage);
        if (cell) {
          const dot = Object.assign(document.createElement("span"), {className: "top-running-dot"});
          dot.setAttribute("role", "img");
          dot.setAttribute("aria-label", "正在算");
          cell.append(dot);
        }
      }
      }
    }
    const box = document.getElementById("results-running");  // 04 結果：這一份方案還在算（#1735 第 6 條）
    if (box) {
      const here = pageScheme();
      const mine = Boolean(info && here && info.scheme === here);
      box.hidden = !mine;
      const words = mine ? `這份方案還在算：${info.doing}中，算完才有結果列在這裡　` : "";
      const same = mine && box.firstChild?.textContent === words && box.querySelector("a")?.getAttribute("href") === info.href;
      if (mine && !same) box.replaceChildren(words, goLink(info.href, "回去看 ▸"));
    }
  }
  // ---- 單次計算（一般計算，#2262）：頂列另一格，寫已跑多久、上次約多久，停得掉、按了回那一間的 03；計時與停止全站只有這一處。
  // 算的不是眼前這一間時才補房名。
  // 只列使用者自己按的那種：原牆基準（zone_baseline_for）與「放進 04」後的整理（adopted_from_gradient_job）是程式接著算的，不列。
  let calcSeen = {runs: [], at: 0};  // 輸入頁以外：這一頁自己問到的，與問到的時刻
  const onInputPage = () => location.pathname === "/";
  function calcNow() {
    if (!onInputPage() || typeof calcSending === "undefined") return [calcSeen.runs, (Date.now() - calcSeen.at) / 1000];
    if (calcSending > 0) return [[{sending: true, scheme_id: openedId}], 0];
    return [followedState ? [followedState, ...activeRuns.filter(run => run.run_id !== followedState.run_id)] : activeRuns, 0];
  }
  // [「N 秒」, 「上次約 M 秒」]。沒有這一份或同一間量過的紀錄，寫的是後端給的參考時間，照實叫「參考」。
  const clock = seconds => seconds < 100 ? `${seconds} 秒` : `${Math.floor(seconds / 60)} 分${seconds % 60 ? ` ${seconds % 60} 秒` : ""}`;
  function runTime(run, since) {
    if (!Number.isFinite(run.elapsed_s)) return ["", ""];
    const ran = clock(Math.floor(run.elapsed_s + since));
    if (!Number.isFinite(run.reference_s)) return [ran, ""];
    return [ran, `${(run.reference_label || "").includes("上一次") ? "上次" : "參考"}約 ${clock(Math.round(run.reference_s))}`];
  }
  async function stopCalc(event, run) {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      const reply = await fetch(`/api/runs/${run.run_id}/stop`, {method: "POST", headers: {"Content-Type": "application/json"}});
      if (!reply.ok) throw new Error();
      if (onInputPage() && runId === run.run_id) await poll();
      else await window.aosrRefreshRunning();
    } catch { button.textContent = "沒停成，再按一次"; }
    button.disabled = false;
  }
  function drawCalc() {
    const top = document.querySelector(".app-top");
    if (!top) return;
    const [runs, since] = calcNow(), run = runs.find(item => item.sending || (item.status === "running" && !item.zone_baseline_for && !item.adopted_from_gradient_job));
    let box = top.querySelector("#top-calc");
    if (!run) { box?.remove(); return; }
    const key = JSON.stringify([run.run_id || "sending", run.scheme_id]);
    if (box?.dataset.key !== key) {  // 同一筆只換秒數，不重建：正按著停止、鍵盤停在上面的人不受影響
      box?.remove();
      box = Object.assign(el("span", "top-calc"), {id: "top-calc"}); box.dataset.key = key;
      const link = goLink(`/?scheme=${encodeURIComponent(run.scheme_id)}&step=03`, "");
      link.append(el("span", "top-calc-lead", "單次計算中"), el("span", "top-calc-room"), el("b", "top-calc-time"), el("small", "top-calc-usual"));
      link.addEventListener("click", event => {  // 就在輸入頁、開著的就是這一間：換到 03，不重新載入
        if (!onInputPage() || openedId !== run.scheme_id || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault(); window.finishSteps.goStep("03", run.scheme_id);
      });
      box.append(link);
      if (!run.sending) {
        const stop = Object.assign(el("button", "", "停止"), {type: "button"});
        stop.setAttribute("aria-label", `停止計算 ${window.aosrName(run.scheme_id)}`);
        stop.onclick = event => stopCalc(event, run);
        box.append(stop);
      }
      (top.querySelector("#top-running") || top.querySelector(".app-steps")).after(box);
    }
    const [ran, usual] = run.sending ? ["送出中…", ""] : runTime(run, since);
    const here = [roomName(), resultRoom("03")].includes(run.scheme_id), name = window.aosrName(run.scheme_id);
    for (const [part, words] of [["lead", run.sending ? "單次計算" : "單次計算中"], ["room", here ? "" : name], ["time", ran], ["usual", usual]]) {
      const node = box.querySelector(`.top-calc-${part}`);
      if (node.textContent !== words) node.textContent = words;
      node.hidden = !words;
    }
    box.firstChild.title = `正在算 ${name}，按了回 03 看`;
  }
  setInterval(drawCalc, 1000);
  // ---- 結果頁、比較頁屬於哪一間（#2262）：回 03 要回到算出它的那一間，不是「放進 04」時另存的那一份，也不是存都沒存的原牆基準。
  // 原牆基準照結果清單的 baseline_for 找到設計那一跑；放進 04 的照工作清單認（同 app.js 的 roomRowCheck）。認不出來就是它自己。 ----
  const BASELINE_NAME = /-orig-[0-9a-f]{8}$/;
  window.aosrRoomOf = async (name, run = null) => {
    const [listing, results] = await Promise.all([ask("/api/schemes"), BASELINE_NAME.test(name) ? ask("/api/results") : null, newest()]);
    const names = listing?.schemes, saved = !names || names.includes(name), rows = results?.results || [];
    if (!names) return {room: name, saved};
    let own = name;
    if (!saved && BASELINE_NAME.test(name)) {
      const mine = rows.find(row => row.run_id === run) || rows.find(row => row.scheme_id === name && row.baseline_for);
      own = rows.find(row => mine && row.run_id === mine.baseline_for)?.scheme_id || name.replace(BASELINE_NAME, "");
    }
    const job = (window.aosrGradientListing?.[0]?.jobs || []).find(item => own === `${item.scheme_id.slice(0, 180)}-search-${item.job_id.slice(0, 8)}`)
      || (window.aosrSearchJobs || []).find(item => item.search_id && own.startsWith(`${item.search_id}-`));
    const room = [job?.scheme_id, own].find(one => names.includes(one));
    return {room: room || name, saved};
  };
  // 頂列點 step 那一格時，結果頁要帶哪一間：03、04 帶算出它的那一間；這一份根本沒存（原牆基準）時每一格都帶那一間。
  function resultRoom(step) {
    const {room, roomFor} = document.body?.dataset || {};
    return room && (roomFor === "all" || ["03", "04"].includes(step)) ? room : null;
  }
  // 比較勾的 A、B 每一間各記一份（sessionStorage，只在這個分頁）；04 清單（app.js）與比較頁共用。
  const PICKS = "aosr.compare";
  const allPicks = () => { try { return JSON.parse(sessionStorage.getItem(PICKS)) || {}; } catch { return {}; } };
  window.aosrPicks = {
    get: room => allPicks()[room] || null,
    keep: (room, a, b) => {
      const all = allPicks();
      if (a) all[room] = {a, b: b || null}; else delete all[room];
      try { sessionStorage.setItem(PICKS, JSON.stringify(all)); } catch { /* 不能用就只靠網址 */ }
    },
  };
  // 頁上帶 data-room-step 的連結（結果頁、比較頁的「回 04」「回 03 改材料」）指到那一間那一步；比較頁的「回 04」帶著 A、B。
  function pointToRoom(room, picks) {
    for (const link of document.querySelectorAll("a[data-room-step]")) {
      const query = new URLSearchParams({scheme: room, step: link.dataset.roomStep});
      if (picks && link.dataset.roomStep === "04") { query.set("a", picks[0]); query.set("b", picks[1]); }
      link.href = `/?${query}`;
    }
  }
  // 結果頁頂列「‹ 04 結果｜…」右半：這一份是哪一個階段（最佳化後・第 3 版、原牆…）；使用者自己取名的那一份就是單次計算。
  function drawUnder(name) {
    const now = document.querySelector(".app-steps .app-under");
    if (now) now.textContent = window.aosrNameParts(name)[1] || "單次計算";
  }
  async function followResultRoom() {
    const [, page, ...ids] = location.pathname.split("/");
    if (page === "results") {
      let told = "";
      const follow = async () => {
        const own = document.body.dataset.scheme;
        if (!own || own === told) return;
        told = own; drawUnder(own); pointToRoom(own);  // 先指自己那一份（沒存的那種，輸入頁開頁時會自己找到母方案），認出來再換
        const {room, saved} = await window.aosrRoomOf(own, ids[0]);
        if (told !== own) return;
        document.body.dataset.roomFor = saved ? "materials" : "all";
        document.body.dataset.room = room;
        pointToRoom(room);
      };
      new MutationObserver(follow).observe(document.body, {attributes: true, attributeFilter: ["data-scheme"]});
      follow();
    } else if (page === "compare" && ids.length === 2) {
      let room = new URLSearchParams(location.search).get("scheme");
      if (!room) {  // 舊書籤、別處來的連結沒帶房間：看 A 是哪一間算的
        const first = (await ask("/api/results"))?.results.find(row => row.run_id === ids[0]);
        if (!first) return;
        ({room} = await window.aosrRoomOf(first.scheme_id, ids[0]));
        document.body.dataset.scheme = room;
      }
      pointToRoom(room, ids);
      window.aosrPicks.keep(room, ...ids);
    }
  }
  async function watchRunning() {
    if (document.getElementById("room-list")?.hidden === false && !document.getElementById("room-menu").hidden) askRooms();  // 別間攤開著：正在算的那幾間跟著換
    await newest(); drawRunning(); drawCalc();
  }
  watchRunning();
  setInterval(watchRunning, RUNNING_POLL_MS);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
