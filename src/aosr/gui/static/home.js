/* 頂條房間名字那顆選單（「打開別間 ▸」）每份方案底下那一句白話（#1134 起由伺服器排好，/api/home 的 schemes）。#1265 單元 5c 拿掉 #home
   兩張大卡後，這一支只剩填那一句：名字照舊叫 refreshHome（存檔、另存、從範本開新的之後都叫它）。 */
function homeElement(tag, text = "", className = "") {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}
// 每讀一次加一：晚到的舊回覆不蓋掉新的（開頁時這一支與結果清單各叫一次）。讀不到只是選單少那一句白話，
// 方案名字、存的時間、算過沒照樣列，不另外講。
let homeSeq = 0;
async function refreshHome() {
  const mine = ++homeSeq;
  let data;
  try {
    const reply = await fetch("/api/home", {cache: "no-store"});
    if (!reply.ok) return;
    data = await reply.json();
  } catch { return; }
  if (mine !== homeSeq) return;
  schemeSummaries = new Map(data.schemes.map(item => [item.name, item.text]));
  if ($("scheme-menu").hidden) drawSchemeMenu();
}
window.addEventListener("DOMContentLoaded", refreshHome);

// 輸入頁兩條操作列。存檔與計算仍走 app.js 共用的鎖；狀態用同一份表單的改動記號。
let schemeNames = [], savedTimes = {}, schemeSummaries = new Map(), finishedNames = new Set();
let activeRuns = [], followedState = null, dirtyField = "", allSchemes = false;

function menuItems() {
  return [...$("scheme-menu").querySelectorAll('[role="menuitem"]')].filter(node => node.offsetHeight);
}
function closeBarBoxes() {
  for (const id of ["scheme-menu", "template-box"]) $(id).hidden = true;
  $("scheme-menu-button").setAttribute("aria-expanded", "false");
}
// 「打開別間 ▸」：選單打開時收著，按了才列出方案（新到舊）與「救回刪掉的」。
function showOtherSchemes(shown) {
  $("other-schemes").hidden = !shown;
  $("open-other").setAttribute("aria-expanded", String(shown));
}
// 頂條那顆按鈕就是房間名字（#1264 IA01c 第二刀）：開一間新的、複製這一間、打開別間、刪掉這一間都在它底下。
function renderSchemeName() {
  $("scheme-name").textContent = $("save-id").value;
  for (const id of ["copy-scheme", "delete-scheme"]) $(id).hidden = !openedId;
}
function toggleMenu() {
  const open = $("scheme-menu").hidden;
  closeBarBoxes();
  if (!open) return;
  allSchemes = false;
  showOtherSchemes(false);
  renderSchemeName();
  drawSchemeMenu();
  $("scheme-menu").hidden = false;
  $("scheme-menu-button").setAttribute("aria-expanded", "true");
  menuItems()[0]?.focus();
}
// 存著的方案新到舊（照存檔時間）：選單「最近的方案」那幾列、開頁先開哪一份（app.js 的 openStartScheme）都用這一份排序。
function schemesNewestFirst() {
  return [...schemeNames].sort((a, b) => (savedTimes[b] || 0) - (savedTimes[a] || 0));
}
function drawSchemeMenu() {
  const rows = $("home-schemes");
  const names = schemesNewestFirst();
  rows.replaceChildren(...names.map((name, index) => {
    const row = document.createElement("div");
    row.dataset.scheme = name;
    row.hidden = !allSchemes && index >= 5;
    const open = homeElement("button");
    open.setAttribute("role", "menuitem");
    open.className = "home-open"; open.tabIndex = -1;
    const saved = savedTimes[name];
    const when = saved ? new Date(saved * 1000).toLocaleString("zh-TW", {hour12: false}) + " 存的，" : "";
    const status = runningFor(name) ? "正在算" : finishedNames.has(name) ? "算過" : "還沒算過";
    open.append(homeElement("b", name), homeElement("small", (name === openedId ? "現在開著；" : "") + when + status));
    if (schemeSummaries.get(name)) open.append(homeElement("small", schemeSummaries.get(name)));
    open.setAttribute("aria-label", name);
    open.setAttribute("aria-current", String(name === openedId));
    open.onclick = () => action(async () => {
      closeBarBoxes();
      $("scheme-menu-button").focus();
      if (!await canLeaveForm()) return;
      if (!inputBusy) $("scheme-section").scrollIntoView();
      await openScheme(name);
    });
    row.append(open);
    return row;
  }));
  $("all-schemes").hidden = allSchemes || names.length <= 5;
  $("all-schemes").textContent = `看全部方案（${names.length} 份）`;
}
function formHasEdits() { return runEdited || window.zonePageHasEdits(); }
// 換方案、離開這一頁之前先把還沒存的自動存一次（app.js 的 flushAutosave）。存不進去（圖面檢查沒過、伺服器不收）才問：
// 取消（留下來改好）或不存走。回 false 時 leaveProblem 是空字串（使用者按了取消）。
let leaveProblem = "";
async function canLeaveForm() {
  leaveProblem = "";
  // 鎖頁中的程式點擊照走 openScheme 自己的拒收提示。
  if (inputBusy) return true;
  await window.flushAutosave();
  // 等存檔的時候別的動作拿了鎖：照鎖頁那條路走（呼叫的人看 inputBusy 講被擋那一句），不問。
  if (!formHasEdits() || inputBusy) return true;
  const dialog = $("leave-edits");
  $("leave-note").textContent = window.autosaveStuck() || "改的還沒存好";
  dialog.returnValue = "cancel";
  dialog.showModal();
  await new Promise(resolve => dialog.addEventListener("close", resolve, {once: true}));
  return dialog.returnValue === "discard";
}
function bindBars() {
  const guardLeave = event => {
    const link = event.target.closest("a");
    if (!link || link.hash || !formHasEdits() || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    // 別的動作拿著鎖（存檔、開算）就不走：canLeaveForm 在鎖著時回真是給「打開」那條路自己講被擋的，連結沒有那一段（審查 #1443 第 5 條）。
    const busy = () => { if (inputBusy) say(`${busyWords}，等它做完再按一次`, "notice"); return inputBusy; };
    action(async () => {
      if (busy() || !await canLeaveForm() || busy()) return;
      // 離開前那一次自動存檔可能把算過的那一份存成新的名字：帶著方案名字的連結換成現在開著的這一份（審查 #1443 第 6 條）。
      const target = new URL(link.href, location.href);
      if (target.searchParams.has("scheme") && openedId) target.searchParams.set("scheme", openedId);
      location.assign(target.href);
    });
  };
  // 外框的頂列與左功能列（app_shell.js 先載、先長出來）跟頁內那一排一樣：有沒存的改動先問；右卡「看結果」也一樣。
  for (const nav of document.querySelectorAll(".app-top, #to-step-02, #room-upload, #room-result-link")) nav.addEventListener("click", guardLeave);
  $("scheme-menu-button").onclick = toggleMenu;
  $("scheme-menu-button").disabled = false;
  $("scheme-menu-button").onkeydown = event => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault(); toggleMenu();
    if (event.key === "ArrowUp") menuItems().at(-1)?.focus();
  };
  $("scheme-menu").onkeydown = event => {
    const items = menuItems(), index = items.indexOf(document.activeElement);
    const next = {ArrowDown: (index + 1) % items.length, ArrowUp: (index + items.length - 1) % items.length,
                  Home: 0, End: items.length - 1}[event.key];
    if (next !== undefined) { event.preventDefault(); items[next].focus(); }
    if (event.key === "Tab") { closeBarBoxes(); $("scheme-menu-button").focus(); }
  };
  $("show-results").onclick = () => openResults();
  $("all-schemes").onclick = () => { allSchemes = true; drawSchemeMenu(); $("home-schemes").querySelector(".home-open")?.focus(); };
  $("open-other").onclick = () => {
    const shown = $("other-schemes").hidden;
    showOtherSchemes(shown);
    (shown ? $("home-schemes").querySelector(".home-open:not([aria-current=true])") || $("show-archived") : $("open-other")).focus();
  };
  $("copy-scheme").onclick = () => action(copyScheme);
  $("delete-scheme").onclick = () => action(async () => {
    closeBarBoxes(); $("scheme-menu-button").focus(); await archiveScheme(openedId);
  });
  // 「從範本開一份新的…」：打開那一塊（範本、新方案的名字、開一份新的；app.js 的 newFromTemplate），游標到選中的範本。
  // 每次打開那一塊提示欄都是空的（第三趟不變式四）；「開一份新的」還沒做完時只把那一塊叫回來，不清它要寫的原因。
  $("choose-template").onclick = () => {
    closeBarBoxes(); $("template-box").hidden = false;
    if (!newSchemePending) sayBeside("new-scheme-note", "", "");
    document.querySelector('input[name="new-template"]:checked').focus();
  };
  $("show-archived").onclick = showArchived;
  $("empty-archived").onclick = showArchived;
  $("empty-results").onclick = () => openResults();
  bindResultsDrawer();
  // 「開一份新的」按下去到打開好之前（app.js 的 newSchemePending）：#leave-edits 的點擊、鎖頁中的 Esc 都不關那一塊，
  // 沒開成的原因寫在那一塊裡、要看得到（審查第 1 條）。
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape" || newSchemePending) return;
    if (["scheme-menu", "template-box"].every(id => $(id).hidden)) return;
    closeBarBoxes(); $("scheme-menu-button").focus();
  });
  document.addEventListener("pointerdown", event => {
    if (!event.target.closest?.(".bar-anchor") && !newSchemePending) closeBarBoxes();
  });
  $("zone-to-search").onclick = () => action(sendToSearch);
}
// 頂條選單「看已封存的」與空畫面「看已封存的方案（N 份）」：有封存就展開那一塊、游標到它的標題；沒有封存（第二趟 F5）
// 照樣打開抽屜，那一塊只寫一句「還沒有封存的結果」，不展開空表。
function showArchived() {
  closeBarBoxes(); openResults();
  archiveAsked = true;
  if ($("archived").hidden) {
    $("archive-none").hidden = false; $("archive-none").focus({preventScroll: true});
    return;
  }
  $("archived").open = true;
  $("archived").scrollIntoView({block: "nearest"}); $("archived").querySelector("summary").focus({preventScroll: true});
}
// 結果抽屜（#1265 單元 4）：頂條「算過的結果與比較 ▸」打開；關閉鈕、Esc、點遮罩關，關了游標回那顆鈕。
// 開著時 Tab 只在抽屜裡轉。抽屜住在 main 裡：存檔、計算、開檔、切牆等把 main 鎖住（inert）的時候，
// 抽屜裡的封存、搬回、刪除也一起按不了（這道鎖不另外接）。
let archiveAsked = false, drawerOpener = null;
function openResults() {
  drawerOpener = document.activeElement;
  closeBarBoxes();
  $("results-note").textContent = ""; $("results-note").className = "";
  archiveAsked = false; $("archive-none").hidden = true;
  drawerFocus = null;
  $("results-drawer").hidden = false;
  document.documentElement.classList.add("drawer-open");
  drawResultRows();
  $("results-close").focus();
}
function closeResults() {
  if ($("results-drawer").hidden) return;
  $("results-drawer").hidden = true;
  document.documentElement.classList.remove("drawer-open");
  // 空畫面沒有「算過的結果與比較」那顆鈕：游標回卡片上打開抽屜的那一句（#1265 單元 5b；5c 加「看算過的結果」那一句，
  // 從哪一句打開就回哪一句，那一句藏起來了換另一句）；兩句都藏起來（封存刪光、結果都封存了），就落在卡片裡選中的那個範本
  // （第二趟，審查第 3 條），不掉到頁面底層。
  if (document.body.dataset.inputStart !== "empty") { $("show-results").focus(); return; }
  const back = [drawerOpener, $("empty-results"), $("empty-archived")].find(node => node?.id?.startsWith("empty-") && !node.hidden);
  if (back) back.focus();
  else document.querySelector('input[name="new-template"]:checked').focus();
}
// 抽屜開著時清單重畫（重讀、封存、搬回、刪除、換方案）或鎖頁解開（第二趟 F1、F3）：節點被換掉、或 main 被鎖住
// 那一下，游標會無聲掉回 body，不會有 focusin。所以游標進抽屜時先記住它在哪（哪張表、哪一筆、哪一種按鈕，
// 照按鈕種類認：勾選格、看、封存、搬回、永久刪除），重畫完與解鎖後放回同一筆的同一顆；那一筆不在了，
// 放到「原本在它下面、現在還在的第一筆」的同一顆（記的是下面那幾筆的代號、照順序，不記數字位置：同一份方案
// 好幾筆一起封存、上面插進新的一筆都不會落錯，第三趟 G2），都不在了就放到「關閉 ✕」。
// main 鎖著時 .focus() 沒作用，留到解鎖再放。
const drawerLists = {"results-list": "runId", "archived-packages-list": "packageId", "archived-list": "runId"};
let drawerFocus = null;
const drawerKind = node => `${node.tagName}:${node.textContent}`;
function rowStops(row) {
  return [...row.querySelectorAll("input, a[href], button")];
}
function noteDrawerFocus(node = document.activeElement) {
  if (!(node instanceof HTMLElement) || !$("results-panel").contains(node) || !node.getClientRects().length) return;
  const row = node.closest("tr"), body = row?.parentElement;
  if (!body || !(body.id in drawerLists)) { drawerFocus = {node}; return; }
  const key = drawerLists[body.id], rows = [...body.children];
  drawerFocus = {list: body.id, id: row.dataset[key], kind: drawerKind(node),
    below: rows.slice(rows.indexOf(row) + 1).map(item => item.dataset[key])};
}
function keepDrawerFocus() {
  const active = document.activeElement;
  if ($("results-drawer").hidden || $("leave-edits").open || document.querySelector("main").inert) return;
  if ($("results-panel").contains(active) && active.getClientRects().length) return;
  const key = drawerFocus;
  let target = key?.node?.isConnected ? key.node : null;
  if (key?.list) {
    const rows = [...$(key.list).children];
    const byId = id => rows.find(item => item.dataset[drawerLists[key.list]] === id);
    const row = byId(key.id) || key.below.map(byId).find(Boolean);
    target = row && rowStops(row).find(node => drawerKind(node) === key.kind);
  }
  if (!target || target.disabled || !target.getClientRects().length) target = $("results-close");
  target.focus({preventScroll: true});
  noteDrawerFocus(target);
}
function drawerStops() {
  return [...$("results-panel").querySelectorAll("button, a[href], input, summary")]
    .filter(node => !node.disabled && node.getClientRects().length);
}
function bindResultsDrawer() {
  $("results-close").onclick = closeResults;
  $("results-mask").onclick = closeResults;
  document.addEventListener("keydown", event => {
    if ($("results-drawer").hidden || $("leave-edits").open) return;
    // 整頁鎖著（存檔、計算、換方案…，main.inert）：Esc 不關、Tab 不動，解鎖後游標還在抽屜裡（第二趟 F2）。
    if (document.querySelector("main").inert) {
      if (["Escape", "Tab"].includes(event.key)) event.preventDefault();
      return;
    }
    if (event.key === "Escape") { event.preventDefault(); closeResults(); return; }
    if (event.key !== "Tab") return;
    const stops = drawerStops(), index = stops.indexOf(document.activeElement);
    if (!stops.length) return;
    if (event.shiftKey && index <= 0) { event.preventDefault(); stops.at(-1).focus(); }
    else if (!event.shiftKey && (index === -1 || index === stops.length - 1)) { event.preventDefault(); stops[0].focus(); }
  });
  // 游標被別處搶走（鎖頁解開後放回、點到遮罩外）時拉回抽屜。
  document.addEventListener("focusin", event => {
    if (!$("results-drawer").hidden && !$("results-drawer").contains(event.target) &&
        !$("leave-edits").open) $("results-close").focus();
    else noteDrawerFocus(event.target);
  });
  // 鎖頁解開（main 拿掉 inert）：游標若在鎖住那一下掉回 body，放回記住的那一顆。
  new MutationObserver(keepDrawerFocus).observe(document.querySelector("main"), {attributes: true, attributeFilter: ["inert"]});
}
function runningFor(name) {
  if (!name) return null;
  if (followedState?.status === "running" && followedState.scheme_id === name) return followedState;
  return activeRuns.find(item => item.scheme_id === name);
}
function formRunning() { return runningFor(openedId); }
function renderInputBars() {
  renderSchemeName();
  // 01 房間頁底「確認，下一步」：到 02 喇叭和座位，帶著這一份。
  // 01 填了房型範圍（room_range.js）：連結一直帶著「最多」，存了再走、右鍵複製都帶得到。
  $("to-step-02").href = openedId ? `/search-start?scheme=${encodeURIComponent(openedId)}${window.roomRangeQuery?.() ?? ""}` : "/search-start";
  const running = formRunning(), locked = running || finishedNames.has(openedId);
  const job = followedState, failed = job && job.scheme_id === openedId && ["failed", "stopped"].includes(job.status);
  const dirty = formHasEdits(), state = $("save-state"), stuck = dirty && window.autosaveStuck();
  // 自動存檔（app.js 的 runAutosave）：頁底只講存好了沒有。算過、正在算的那一份改了會存成新的一份，不叫人另存。
  state.dataset.kind = stuck ? "stuck" : dirty ? "dirty" : locked ? "locked" : openedId ? "saved" : "template";
  const at = autosavedAt && autosavedAt.toLocaleTimeString("zh-TW", {hour: "2-digit", minute: "2-digit", hour12: false});
  state.textContent = stuck ? "還沒存：上面那一條改好就自動存" : dirty ? "存檔中…" :
    running ? "正在算，改了會存成新的一份" : locked ? "算過了，改了會存成新的一份" :
    openedId ? (at ? `已自動存好 ${at}` : "都存好了") : "範本還沒存";
  // 自動存檔把改動存進同一份之後 dirty 就假了：開算後改過（result-stale 那一句掛著）也不算「算好了」，照樣給「算一次」。
  const done = !$("result-link").hidden && $("result-stale").hidden && !dirty;
  $("calculate-action").hidden = Boolean(running || done);
  $("calculate").disabled = Boolean(locked && dirty);
  $("calculate").textContent = failed ? "再算一次" : "照現在牆上貼的算一次";
  const other = job && job.scheme_id !== openedId;
  const stopHome = $(other ? "followed-stop" : "current-stop");
  if ($("stop").parentNode !== stopHome) stopHome.append($("stop"));
  $("stop").hidden = job?.status !== "running";
  $("run-log").hidden = !job || (other && openedId !== null) || (!failed && !job.stderr_tail?.length);
  $("run-state").hidden = Boolean(other && openedId && job.status !== "running");
  $("search-action").hidden = Boolean(failed);
  const reason = runFailureReason(job);
  $("next-title").textContent = running ? `正在算這一份：已跑 ${running.elapsed_s} 秒` :
    failed ? "沒算完：" + reason :
    done ? "算好了" : locked ? "這一份已經算過了" : "改好了就選一個往下走";
  $("input-footer").dataset.state = running ? "running" : failed ? "failed" : done ? "done" : locked ? "locked" : "idle";
  $("next-note").textContent = running ? "算的是按下那一刻存好的版本。可以離開這頁，回來再看。" :
    failed ? "方案已經存好。先看出錯紀錄，再決定要不要再算。" :
    done ? "這一份留著比較；改了會自動存成新的一份。" : locked ? "沒改過可以直接再算；改了會自動存成新的一份。" : "";
  if (scheme) renderSearchAction();
  // 第 1 段右卡（room_facts.js）：結果那一行跟這一條同一份狀態與原因（有沒有改過也是頂條那一份 dirty）；
  // 總厚度上限、改造前跟著設計設定換字。
  renderRoomResult(running, failed, reason, dirty);
  renderRoomEditors();
}
// 沒算完的原因：計算程式自己寫的那一句，沒有就拿出錯紀錄最後一行（英文的加一句是誰說的），都沒有照狀態講。
function runFailureReason(job) {
  const lastLine = job?.stderr_tail?.filter(line => line.trim()).at(-1);
  return job?.process_note || (lastLine && (/[\u3400-\u9fff]/u.test(lastLine) ? lastLine : "計算程式回報：" + lastLine)) ||
    (job?.status === "stopped" ? "已停止" : "原因不明，看出錯紀錄");
}
