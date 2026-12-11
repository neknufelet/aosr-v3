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
    const controls = document.createElement("div");
    controls.className = "app-top-controls";
    if (STEPS.some(([href]) => href === here)) controls.classList.add("step-controls");
    top.insertBefore(controls, more);
    top.insertBefore(buildHistory(), controls);
    // 頁面自己的頂列小工具（輸入頁：房間名字那顆選單、尺寸）排在材料庫左邊。
    const tools = document.querySelector("[data-top-tools]");
    if (tools) controls.append(tools);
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
      controls.append(fresh, why);
    }
    watchGpu(top, slot);
  }
  // 顯卡沒接上就在頂列掛一句提醒（#1591，老闆 12-03：沒用顯卡要提醒）。網頁開機時在背景查，查完之前每幾秒再問一次；
  // 句子由伺服器給，頁面不自己判斷。一直問不到（舊服務沒有這一條）就不寫字。
  const GPU_POLL_MS = 3000, GPU_POLL_LIMIT = 60;
  async function watchGpu(top, before, tries = 0) {
    let status = null;
    try {
      const reply = await fetch("/api/gpu-status", {cache: "no-store"});
      if (reply.ok) status = await reply.json();
    } catch { status = null; }
    // 還在查、或這一次沒問到（網路斷一下、伺服器忙）都再問，總次數有上限。
    if ((status === null || status.state === "checking") && tries < GPU_POLL_LIMIT) {
      setTimeout(() => watchGpu(top, before, tries + 1), GPU_POLL_MS);
      return;
    }
    if (!status?.warning || top.querySelector(".gpu-warn")) return;
    const warn = Object.assign(document.createElement("span"),
      {className: "gpu-warn", textContent: status.warning, title: status.warning});
    warn.setAttribute("role", "alert");
    top.insertBefore(warn, before);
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
  // 頂列共用搜尋清單。各頁原有的跳頁與鎖定判斷仍從 window.aosrRunning() 取最新在算的一筆。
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
  function searches() {
    if (asking) return asking;
    const pending = (async () => {
      const [search, gradient] = await Promise.all([ask("/api/search-jobs"), ask("/api/gradient/jobs")]);
      const rows = (search?.jobs || []).map(searchRow);
      for (const job of gradient?.jobs || []) {
        if (!RUNNING_GRADIENT.has(job.state)) continue;
        rows.push({scheme: job.scheme_id, stage: "03", doing: "挑材料", label: "挑材料中",
          href: `/gradient?scheme=${encodeURIComponent(job.scheme_id)}&job=${encodeURIComponent(job.job_id)}`,
          job: job.job_id, state_text: job.state_text, created_at: job.created_at, status: "live",
          sentence: "正在試不同的材料搭配。",
          stop: job.actions?.stop ? `/api/gradient/jobs/${encodeURIComponent(job.job_id)}/stop` : null});
      }
      const prep = gradient?.prepare;
      if (prep?.state === "preparing") rows.push(preparationRow(prep, true));
      for (const build of gradient?.running_builds || []) {
        if (!RUNNING_BUILD.has(build.state) || rows.some((row) => row.job === build.build_id)) continue;
        rows.push(preparationRow(build, false));
      }
      rows.sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
      return {rows, available: search !== null, running: rows.filter((row) => row.status === "live")};
    })();
    asking = pending;
    const done = () => { if (asking === pending) asking = null; };
    pending.then(done, done);
    return pending;
  }
  window.aosrRunning = async () => (await searches()).running[0] || null;

  const JOB_PRESENTATION = {
    starting: ["live", "正在準備搜尋。"],
    searching: ["live", "正在試不同的選擇。"],
    finishing: ["live", "正在仔細比較表現最好的幾組。"],
    stopping: ["live", "已收到停止要求，正在停下來。"],
    done: ["done", "已經比完，這次搜尋做完了。"],
    stopped: ["paused", "這次搜尋已經停下來了。"],
    interrupted: ["paused", "這次搜尋中途被中斷。"],
    paused_time_limit: ["paused", "有一題算得太久，這次搜尋暫停了。"],
    concluded: ["paused", "已經收尾，這次搜尋沒有做完。"],
    failed: ["failed", "算的時候出錯了，詳細紀錄裡有原始訊息。"],
  };
  const STATUS_LABEL = {live: "還在跑", done: "跑完了", paused: "跑到一半停了", failed: "失敗了"};
  const RESUME_PROBLEM = {
    old: "這筆是舊版程式存的，現在的版本接不下去。",
    unreadable: "讀不到這次搜尋先前的資料，現在接不下去。",
  };
  function searchRow(job) {
    const [status, sentence] = Object.hasOwn(JOB_PRESENTATION, job.state)
      ? JOB_PRESENTATION[job.state] : ["failed", "讀不到這次搜尋的情況。"];
    const name = encodeURIComponent(job.scheme_id), id = encodeURIComponent(job.job_id);
    const api = `/api/search-jobs/${id}`;
    const doing = job.stage_one ? "搜房型" : "搜擺位";
    return {scheme: job.scheme_id, stage: job.stage_one ? "01" : "02", doing, label: doing + "中",
      href: job.stage_one ? `/?scheme=${name}` : `/search-start?scheme=${name}&job=${id}`,
      job: job.job_id, state_text: job.state_text, created_at: job.created_at, status, progress: job.search_url,
      sentence: RESUME_PROBLEM[job.resume_snapshot_problem] || sentence,
      stop: status === "live" && job.actions?.stop ? api + "/stop" : null,
      resume: job.actions?.resume && !job.resume_snapshot_problem ? api + "/resume" : null,
      result: status === "done" && job.refine_best != null && job.search_url ? job.search_url : null};
  }

  function preparationRow(job, preparing) {
    const id = encodeURIComponent(job.build_id);
    const stop = preparing ? (job.can_stop ? "/api/gradient/prepare/stop" : null)
      : (job.state === "stopping" ? null : `/api/gradient/surrogates/${id}/stop`);
    return {scheme: job.scheme_id, stage: "03", doing: "挑材料", label: "挑材料中（先準備）",
      href: `/gradient?scheme=${encodeURIComponent(job.scheme_id)}`,
      job: job.build_id, state_text: job.state_text || job.progress_text || "先準備中",
      created_at: job.created_at, status: "live", sentence: "正在準備挑材料需要的資料。", stop,
      stopBody: preparing ? {build_id: job.build_id} : {}};
  }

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
  function buildHistory() {
    const anchor = Object.assign(document.createElement("div"), {className: "search-history"});
    const toggle = Object.assign(document.createElement("button"), {type: "button", textContent: "搜過的搜尋"});
    const count = Object.assign(document.createElement("span"), {className: "history-live-count"});
    toggle.append(count, " ▾");
    toggle.setAttribute("aria-controls", "search-history-panel");
    const panel = Object.assign(document.createElement("section"), {id: "search-history-panel", hidden: true});
    panel.setAttribute("aria-label", "搜過的搜尋");
    const message = Object.assign(document.createElement("p"), {className: "notice", hidden: true});
    message.setAttribute("role", "status");
    const list = document.createElement("div");
    panel.append(message, list);
    anchor.append(toggle, panel);
    function show(open) {
      panel.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
    }
    show(false);
    toggle.addEventListener("click", () => {
      show(panel.hidden);
      if (!panel.hidden) void watchRunning();
    });
    document.addEventListener("click", (event) => {
      if (!anchor.contains(event.target)) show(false);
    });
    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape" || panel.hidden) return;
      show(false);
      toggle.focus();
    });
    list.textContent = "正在讀取搜尋紀錄…";
    historyView = {count, message, list, toggle, rendered: null, requesting: new Set()};
    return anchor;
  }

  let historyView = null;
  const RECENT_SEARCHES = 3;
  const beganAt = new Intl.DateTimeFormat("zh-TW", {month: "long", day: "numeric", hour: "2-digit", minute: "2-digit"});

  function actionButton(text, path, body) {
    const button = Object.assign(document.createElement("button"), {type: "button", textContent: text});
    button.disabled = historyView.requesting.has(path);
    button.addEventListener("click", async () => {
      const {message, requesting} = historyView;
      if (requesting.has(path)) return;
      requesting.add(path);
      button.disabled = true;
      message.hidden = true;
      try {
        const reply = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify(body)});
        message.textContent = reply.ok ? (text === "停止" ? "已送出停止要求。" : "已送出接續要求。")
          : "這次操作沒有送成，請確認搜尋目前的情況。";
      } catch {
        message.textContent = "連不上伺服器，請稍後再確認搜尋的情況。";
      } finally {
        message.hidden = false;
        requesting.delete(path);
        button.disabled = false;
        await watchRunning();
      }
    });
    return button;
  }

  function drawHistoryRow(item) {
    const row = Object.assign(document.createElement("div"), {className: "history-row"});
    row.dataset.job = item.job;
    const name = Object.assign(document.createElement("strong"), {className: "history-name", textContent: item.scheme});
    const time = item.created_at ? `${beganAt.format(item.created_at * 1000)} 開始 · ` : "";
    const meta = Object.assign(document.createElement("span"), {className: "history-meta", textContent: time + item.doing});
    const who = document.createElement("div");
    who.append(name, meta);
    const tag = Object.assign(document.createElement("span"),
      {className: `history-status ${item.status}`, textContent: STATUS_LABEL[item.status]});
    const description = document.createElement("div");
    description.append(tag, item.sentence);
    const actions = Object.assign(document.createElement("div"), {className: "history-actions"});
    if (item.status === "live") actions.append(goLink(item.progress || item.href, "看進度"));
    if (item.stop) actions.append(actionButton("停止", item.stop, item.stopBody || {}));
    if (item.result) actions.append(goLink(item.result, "看結果"));
    if (item.resume) actions.append(actionButton("接著跑", item.resume, {}));
    row.append(who, description, actions);
    return row;
  }

  function drawHistory({rows, running, available}) {
    if (!historyView) return;
    const {count, list, toggle, requesting} = historyView;
    const words = running.length ? `・${running.length} 筆在跑` : "";
    if (count.textContent !== words) count.textContent = words;
    // 輪詢只在畫面內容變動時重畫。站在某筆動作上的焦點，更新後回到同一筆同一個動作。
    const rendered = JSON.stringify([available, rows.map(({state_text, ...row}) => row), [...requesting]]);
    if (rendered === historyView.rendered) return;
    historyView.rendered = rendered;
    const olderWasOpen = list.querySelector("details")?.open;
    const focused = document.activeElement;
    const focusedRow = focused?.closest(".history-row");
    const hadFocus = list.contains(focused);
    const empty = available ? "還沒有搜過。" : "暫時讀不到搜尋紀錄。";
    list.replaceChildren();
    if (!rows.length) list.append(empty);
    const nodes = rows.map(drawHistoryRow);
    list.append(...nodes.slice(0, RECENT_SEARCHES));
    if (nodes.length > RECENT_SEARCHES) {
      const more = Object.assign(document.createElement("details"), {open: Boolean(olderWasOpen)});
      const summary = Object.assign(document.createElement("summary"), {textContent: `更早的 ${nodes.length - RECENT_SEARCHES} 筆`});
      more.append(summary, ...nodes.slice(RECENT_SEARCHES));
      list.append(more);
    }
    if (hadFocus) {
      const row = nodes.find((node) => node.dataset.job === focusedRow?.dataset.job);
      const action = [...(row?.querySelectorAll("a, button:enabled") || [])]
        .find((node) => node.textContent === focused.textContent && node.getClientRects().length);
      (action || (focused.matches("summary") && list.querySelector("summary")) || toggle).focus();
    }
  }

  function drawRunning(info) {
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
  async function watchRunning() {
    const history = await searches();
    drawHistory(history);
    drawRunning(history.running[0]);
  }
  watchRunning();
  setInterval(watchRunning, RUNNING_POLL_MS);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
