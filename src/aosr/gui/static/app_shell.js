// 全站外框（#1342，深灰施工圖）：在 body.app 的頁面上產生頂列，每頁同一份清單，目前這一頁標出來。
// 左邊 01–04 是做一間房的順序；右邊是不在順序裡的頁。只列伺服器真的有的頁。
// 04 結果是方案輸入頁的第三步（算過的結果與比較，?step=04）；結果頁、比較頁、搜尋紀錄都從那裡進去，所以也算在這一格。
// 送出跳頁之後等多久還在這一頁，就算下一頁沒打開成、把鎖放開：輸入頁「開始挑材料」（zone_modes.js）與 02「用第 N 組，下一步」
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
    ["/?step=03", "貼什麼", "03"],
    ["/?step=04", "結果", "04"],
  ];
  // 自訂房間從 01 的「自訂（上傳）」進去，頂列只留材料庫（設計稿 v45）。
  const MORE = [
    ["/materials", "材料庫", "+"],
  ];
  // 也算在那一格的頁（網址開頭）：空白分開寫，不寫成三格的陣列（考卷照「[網址, 名字, 編號]」的樣子讀頂列清單）。
  const ALSO = {"/?step=04": "/results/ /compare/".split(" "), "/?step=03": ["/gradient"]};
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
    const title = Object.assign(document.createElement("span"), {className: here ? "title" : "title shown", textContent: document.title});
    const slot = Object.assign(document.createElement("div"), {className: "sp"});
    const more = links("app-more", "其他頁", MORE, here, false);
    top.append(brand, links("app-steps", "做一間房的步驟", STEPS, here, true), title, slot, more);
    body.prepend(top);
    // 頁面自己的頂列小工具（輸入頁：房間名字那顆選單、尺寸）排在材料庫左邊。
    const tools = document.querySelector("[data-top-tools]");
    if (tools) top.insertBefore(tools, more);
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
      top.insertBefore(fresh, more);
      top.insertBefore(why, more);
    }
    watchGpu(top, more);
  }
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
    const link = event.target.closest?.(".app-steps a, .app-more a, .app-top a.brand");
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
    if (!link) return;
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
      : (opened || new URLSearchParams(location.search).get("scheme") || document.body?.dataset.scheme || null);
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
  let asking = null;
  function newest() {
    if (asking) return asking;
    const pending = (async () => {
      const [search, gradient] = await Promise.all([ask("/api/search-jobs"), ask("/api/gradient/jobs")]);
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
        found.push({scheme: job.scheme_id, stage: "03", doing: "挑材料", label: "挑材料中",
          href: `/gradient?scheme=${encodeURIComponent(job.scheme_id)}&job=${encodeURIComponent(job.job_id)}`,
          job: job.job_id, state_text: job.state_text, created_at: job.created_at});
      }
      const prep = gradient?.prepare;
      if (prep && prep.state === "preparing") {
        found.push({scheme: prep.scheme_id, stage: "03", doing: "挑材料", label: "挑材料中（先準備）",
          href: `/gradient?scheme=${encodeURIComponent(prep.scheme_id)}`,
          job: prep.build_id, state_text: prep.progress_text || "先準備中", created_at: prep.created_at});
      }
      for (const build of gradient?.running_builds || []) {
        if (!RUNNING_BUILD.has(build.state)) continue;
        if (found.some((item) => item.job === build.build_id)) continue;
        found.push({scheme: build.scheme_id, stage: "03", doing: "挑材料", label: "挑材料中（先準備）",
          href: `/gradient?scheme=${encodeURIComponent(build.scheme_id)}`,
          job: build.build_id, state_text: build.state_text || "先準備中", created_at: build.created_at});
      }
      found.sort((a, b) => (b.created_at || 0) - (a.created_at || 0));  // 有好幾個就取最新的
      return found[0] || null;
    })();
    asking = pending;
    const done = () => { if (asking === pending) asking = null; };
    pending.then(done, done);
    return pending;
  }
  window.aosrRunning = newest;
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
  function drawRunning(info) {
    const top = document.querySelector(".app-top");
    if (top) {
      const text = info ? `正在算 ${info.scheme} · ${info.label}　回去看 ▸` : "";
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
  async function watchRunning() { drawRunning(await newest()); }
  watchRunning();
  setInterval(watchRunning, RUNNING_POLL_MS);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
