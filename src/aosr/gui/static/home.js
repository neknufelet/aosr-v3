/* 頂條房間名字那顆選單（「切換別間 ▸」）每份方案底下那一句白話（#1134 起由伺服器排好，/api/home 的 schemes）。#1265 單元 5c 拿掉 #home
   兩張大卡後，這一支只剩填那一句：名字照舊叫 refreshHome（存檔、另存、從範本開新的之後都叫它）。 */
function homeElement(tag, text = "", className = "") {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}
// 每讀一次加一：晚到的舊回覆不蓋掉新的。讀不到只是選單少那一句白話，方案名字、存的時間、算過沒照樣列，不另外講。
// 那一句只在選單裡看得到，所以只有開頁讀一次、之後只在選單打開時讀（老闆 12-04「網頁鈍鈍的」：修前每次自動存檔
// 讀兩次 /api/home，一次要半秒）：存檔、算完只把它記成舊的（homeStale），打開選單時再讀、讀到就地補上那一句。
let homeSeq = 0, homeStale = true;
async function fetchHome() {
  const mine = ++homeSeq;
  let data;
  try {
    const reply = await fetch("/api/home", {cache: "no-store"});
    if (!reply.ok) return;
    data = await reply.json();
  } catch { return; }
  if (mine !== homeSeq) return;
  homeStale = false;
  schemeSummaries = new Map(data.schemes.map(item => [item.name, item.text]));
  if ($("scheme-menu").hidden) drawSchemeMenu(); else fillSchemeSummaries();
}
// 存檔、另存、從範本開新的、算完之後叫：選單開著就馬上讀，收著就等下次打開。
function refreshHome() {
  homeStale = true;
  homeSeq += 1;  // 還在路上的那一次是存檔前的，回來不准把「舊了」記號清掉（Fable 審 #1631 低）
  if (!$("scheme-menu").hidden) return fetchHome();
}
window.addEventListener("DOMContentLoaded", fetchHome);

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
// 「切換別間 ▸」：選單打開時收著，按了才列出別間（新到舊）。
function showOtherSchemes(shown) {
  $("other-schemes").hidden = !shown;
  $("open-other").setAttribute("aria-expanded", String(shown));
  $("open-other").firstChild.textContent = shown ? "切換別間 ▾" : "切換別間 ▸";
  if (shown) fillSchemeStatus();
}
// 頂條那顆按鈕就是房間名字（#1264 IA01c 第二刀）；「開新房間」是旁邊自己一顆（12-01）。選單第一層只有這一間：到哪了、三步、
// 一顆直達（#2089，finish_steps.js 的 renderCard，每一頁同一份）；別間收在分隔線下，最底是複製一份、刪掉、救回刪掉的。
function renderSchemeName() {
  // 給人看的名字（app_shell.js 的 aosrName，跟 04、別頁同一個）；存檔時的原名停在上面看得到。
  $("scheme-name").textContent = window.aosrName($("save-id").value);
  $("scheme-name").title = $("save-id").value;
  for (const id of ["copy-scheme", "delete-scheme"]) $(id).hidden = !openedId;
  if ($("home-schemes").dataset.opened !== (openedId ?? "")) drawSchemeMenu();  // 換了一間：剛離開的那一間要進清單、開著的要出清單
  renderRoomNow();
}
// 這一間收尾到哪（04 頁底、選單第一層、小方點同一份）。照叫的那一刻開著哪一份算：換了間之後才回來的，畫不到這一間上。
function roomFinish() {
  return window.finishSteps.view(openedId, {schemes: schemeNames.length ? schemeNames : null});
}
function renderRoomNow() {
  const seen = roomFinish();
  window.aosrRoomDot($("scheme-menu-button"), window.finishSteps.needsYou(seen));
  if ($("scheme-menu").hidden) return;
  window.finishSteps.renderCard($("room-now"), seen, {name: openedId || $("save-id").value, close: closeBarBoxes,
    hasResult: resultRows.some(row => row.scheme_id === openedId)});
}
function toggleMenu() {
  const open = $("scheme-menu").hidden;
  closeBarBoxes();
  if (!open) return;
  allSchemes = false;
  showOtherSchemes(false);
  drawSchemeMenu();
  $("scheme-menu").hidden = false;
  renderSchemeName();
  $("scheme-menu-button").setAttribute("aria-expanded", "true");
  menuItems()[0]?.focus();
  if (homeStale) fetchHome();
}
// 存著的方案新到舊（照存檔時間）：選單「最近的方案」那幾列、開頁先開哪一份（app.js 的 openStartScheme）都用這一份排序。
function schemesNewestFirst() {
  return [...schemeNames].sort((a, b) => (savedTimes[b] || 0) - (savedTimes[a] || 0));
}
// 選單開著時讀到那一句：只換每一列底下那一行字，不重畫（重畫會把焦點從正在選的那一列拿走）。
function fillSchemeSummaries() {
  for (const row of $("home-schemes").querySelectorAll("[data-scheme]")) {
    const line = row.querySelector(".home-summary");
    if (line) line.textContent = schemeSummaries.get(row.dataset.scheme) ?? "";
  }
}
// 別間到哪（算完、沒算成、進度晚一步才讀到）：同樣只換那一行字。
function fillSchemeStatus() {
  const rows = [...$("home-schemes").querySelectorAll("[data-scheme]")];
  for (const row of rows) {
    const name = row.dataset.scheme, saved = savedTimes[name];
    const when = saved ? new Date(saved * 1000).toLocaleString("zh-TW", {hour12: false}) + " 存的，" : "";
    window.finishSteps.sayBrief(row.querySelector(".home-status"), window.finishSteps.brief(name, {
      schemes: schemeNames, running: Boolean(runningFor(name)), finished: resultsListed ? finishedNames.has(name) : null}), when);
  }
  // 看得到的那幾列才補問細節（選單收著、或沒攤開「切換別間」就不問）。
  if (!$("scheme-menu").hidden && !$("other-schemes").hidden) window.finishSteps.lookInto(rows.filter(row => !row.hidden).map(row => row.dataset.scheme));
}
// 從清單打開別間：先照離頁那一套存好、問過，再打開。
async function openFromMenu(name) {
  closeBarBoxes();
  $("scheme-menu-button").focus();
  if (!await canLeaveForm()) return;
  if (!inputBusy) $("scheme-section").scrollIntoView();
  await openScheme(name);
}
// 只列別間：開著的這一間在第一層，不重列（老闆 12-22 預覽後）；旁邊的「N 間」就是列出來的筆數。
// 清單讀不到（連開著的這一份都不在裡面）跟「沒有其他房間」分開寫。
function drawSchemeMenu() {
  const rows = $("home-schemes"), names = schemesNewestFirst().filter(name => name !== openedId), read = schemeNames.length > 0;
  rows.dataset.opened = openedId ?? "";
  $("other-count").textContent = read ? `${names.length} 間` : "";
  rows.replaceChildren(...names.map((name, index) => {
    const row = document.createElement("div");
    row.dataset.scheme = name;
    row.hidden = !allSchemes && index >= 5;
    const open = homeElement("button");
    open.setAttribute("role", "menuitem");
    open.className = "home-open"; open.tabIndex = -1;
    open.append(homeElement("b", window.aosrName(name)), homeElement("small", "", "home-status"));
    open.append(homeElement("small", schemeSummaries.get(name) ?? "", "home-summary"));
    open.setAttribute("aria-label", window.aosrName(name)); open.title = name;
    open.onclick = () => action(() => openFromMenu(name));
    row.append(open);
    return row;
  }));
  if (!names.length) rows.append(homeElement("p", read ? "沒有其他房間" : "還沒讀到其他房間", "room-none"));
  fillSchemeStatus();
  $("all-schemes").hidden = allSchemes || names.length <= 5;
  $("all-schemes").textContent = `看全部方案（${names.length} 份）`;
}
function formHasEdits() { return runEdited || window.zonePageHasEdits(); }
// 實測阻抗表草稿（measured.js）：還沒按套用、不在方案裡，自動存檔存不到；有貼表或填了量測條件就算沒存的改動，離開前要問
// （逐塊審主線第二步「構造與實測輸入」高 2-07：修前打開別份方案不問，開好就把每一面的草稿清掉）。
// 只改了底構造（選了一筆、改層、改厚度）也算（逐塊審主線第五步 H6）；打開沒動的草稿不算。
function measuredDraftsPending() {
  return Object.values(measuredDrafts).some(draft => draft.paste.trim() || draft.source_and_conditions.trim()
    || (draft.started !== undefined && JSON.stringify(draft.base_assembly) !== draft.started));
}
// 03 右欄還沒按「套用」的改動（zone_overview.js 的 hasPendingDraft）：不在方案裡、自動存檔存不到，換方案或離頁就不見
// （逐塊審主線第五步 H4）。跟實測草稿同一條擋法。
function draftsPending() { return measuredDraftsPending() || Boolean(window.zoneDraftPending?.()); }
function draftWords() {
  return measuredDraftsPending() ? "實測阻抗表草稿還沒按「套用」，離開就不見了" : "「03 材料」右欄的改動還沒按「套用」，離開就不見了";
}
// 換方案、離開這一頁之前先把還沒存的自動存一次（app.js 的 flushAutosave）。存不進去（圖面檢查沒過、伺服器不收）才問：
// 取消（留下來改好）或不存走。回 false 時 leaveProblem 是空字串（使用者按了取消）。
let leaveProblem = "";
async function canLeaveForm() {
  leaveProblem = "";
  // 鎖頁中的程式點擊照走 openScheme 自己的拒收提示。
  if (inputBusy) return true;
  await window.flushAutosave();
  // 等存檔的時候別的動作拿了鎖：照鎖頁那條路走（呼叫的人看 inputBusy 講被擋那一句），不問。
  if ((!formHasEdits() && !draftsPending()) || inputBusy) return true;
  const dialog = $("leave-edits");
  $("leave-note").textContent = (formHasEdits() && window.autosaveStuck()) || (formHasEdits() ? "改的還沒存好" : draftWords());
  dialog.returnValue = "cancel";
  dialog.showModal();
  await new Promise(resolve => dialog.addEventListener("close", resolve, {once: true}));
  return dialog.returnValue === "discard";
}
function bindBars() {
  const guardLeave = event => {
    const link = event.target.closest?.("a[href]");
    if (!link || event.defaultPrevented || link.hash || link.target === "_blank" || link.hasAttribute("download") || !(formHasEdits() || draftsPending())
        || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    // 別的動作拿著鎖（存檔、開算）就不走：canLeaveForm 在鎖著時回真是給「打開」那條路自己講被擋的，連結沒有那一段（審查 #1443 第 5 條）。
    const busy = () => { if (inputBusy) say(`${busyWords}，等它做完再按一次`, "notice"); return inputBusy; };
    action(async () => {
      if (busy() || !await canLeaveForm() || busy()) return;
      // 離開前那一次自動存檔可能把算過的那一份存成新的名字：帶著方案名字的連結換成現在開著的這一份（審查 #1443 第 6 條）。
      const target = new URL(link.href, location.href);
      // 指名別份方案的連結（頂列「正在算 … 回去看」、04「這份方案還在算」，帶 data-keep-scheme）不換：換了會帶著別份的 job 開這一份（審查 #1735 第 1 條）。
      if (target.searchParams.has("scheme") && openedId && !link.dataset.keepScheme) target.searchParams.set("scheme", openedId);
      window.leavingAsked = true;  // 問過了：app.js 的離頁那一問不再跳
      location.assign(target.href);
    });
  };
  // 同一個分頁離開這一頁的每一個連結（外框頂列、左功能列、右卡「看結果」、04 的「以前找擺位的紀錄」、結果抽屜每一列的「看」…）
  // 都先問：掛在整頁上，後來才長出來的連結也攔得到——以前一個一個掛，抽屜的「看」漏了，沒存的改動直接丟掉（Astra 補審 #1443 第 3 條）。
  // 頁內自己處理的連結（先 preventDefault 的）、開新分頁、下載不管。
  document.addEventListener("click", guardLeave);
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
  $("all-schemes").onclick = () => { allSchemes = true; drawSchemeMenu(); $("home-schemes").querySelector(".home-open")?.focus(); };
  $("open-other").onclick = () => {
    const shown = $("other-schemes").hidden;
    showOtherSchemes(shown);
    (shown && $("home-schemes").querySelector("[data-scheme]:not([hidden]) .home-open") || $("open-other")).focus();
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
  $("results-archived").onclick = showArchived;
  for (const [id, scope] of [["scope-room", "room"], ["scope-all", "all"]]) $(id).onclick = () => { resultScope = scope; keepScope(); drawResultsPage(); };
  window.finishSteps.onChange(() => { renderRoomNow(); fillSchemeStatus(); window.drawResultsPage?.(); });
  $("empty-archived").onclick = showArchived;
  $("empty-results").onclick = () => window.showInputStep("04", {push: true});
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
// 頂條選單「救回刪掉的」與空畫面「救回刪掉的方案（N 份）」：換到 04 結果，有刪掉的就展開那一塊、游標到它的標題；
// 沒有（第二趟 F5）只寫一句「還沒有刪掉的結果」，不展開空表。
function showArchived() {
  closeBarBoxes(); window.showInputStep("04", {push: true});
  archiveAsked = true; $("results-past").open = true;
  if ($("archived").hidden) {
    $("archive-none").hidden = false; $("archive-none").focus({preventScroll: true});
    return;
  }
  $("archived").open = true;
  $("archived").scrollIntoView({block: "nearest"}); $("archived").querySelector("summary").focus({preventScroll: true});
}
// 算過的結果與比較（#1265 單元 4 的抽屜；#1264 IA01c 第三刀起是 04 結果那一步，input_steps.js 換到 04 時打開、換走時收起）。
// 住在 main 裡：存檔、計算、開檔、切牆等把 main 鎖住（inert）的時候，裡面的刪掉、救回、永久刪除也一起按不了（這道鎖不另外接）。
let archiveAsked = false;
function openResults() {
  closeBarBoxes();
  $("results-note").textContent = ""; $("results-note").className = "";
  archiveAsked = false; $("archive-none").hidden = true;
  drawerFocus = null;
  $("results-drawer").hidden = false;
  drawResultRows();
  // 先畫記著的那一份，再向伺服器重讀一次：別的分頁算好的新結果，換到 04 就看得到（第 1 組合併表第 34 列）。
  // 開頁那一次還沒讀完（resultsListed 還是假）就不另讀，等它回來。
  if (resultsListed) loadResultList().catch((error) => say(errorText(error), "notice"));
  $("results-panel").focus({preventScroll: true});
}
function closeResults() {
  $("results-drawer").hidden = true;
}
// 抽屜開著時清單重畫（重讀、封存、搬回、刪除、換方案）或鎖頁解開（第二趟 F1、F3）：節點被換掉、或 main 被鎖住
// 那一下，游標會無聲掉回 body，不會有 focusin。所以游標進抽屜時先記住它在哪（哪張表、哪一筆、哪一種按鈕，
// 照按鈕種類認：勾選格、看、封存、搬回、永久刪除），重畫完與解鎖後放回同一筆的同一顆；那一筆不在了，
// 放到「原本在它下面、現在還在的第一筆」的同一顆（記的是下面那幾筆的代號、照順序，不記數字位置：同一份方案
// 好幾筆一起刪掉、上面插進新的一筆都不會落錯，第三趟 G2），都不在了就放到整塊上。
// main 鎖著時 .focus() 沒作用，留到解鎖再放。
const drawerLists = {"results-list": "runId", "archived-packages-list": "packageId", "archived-list": "runId"};
let drawerFocus = null;
// 備註那一格每一列的字不同（沒寫的是「—」），只認它是「看結果」那一格；操作選單開著時記的是打開它的「···」。
const drawerKind = node => node.classList.contains("res-open") ? "open" : node.closest(".res-menu") ? "BUTTON:···" : `${node.tagName}:${node.textContent}`;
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
  if (active && active !== document.body) return;  // 游標在別處（頂列、房間名字那顆選單）：不搶，只接掉回 body 的那一下
  const key = drawerFocus;
  let target = key?.node?.isConnected ? key.node : null;
  if (key?.list) {
    const rows = [...$(key.list).children];
    const byId = id => rows.find(item => item.dataset[drawerLists[key.list]] === id);
    const row = byId(key.id) || key.below.map(byId).find(Boolean);
    target = row && rowStops(row).find(node => drawerKind(node) === key.kind);
  }
  if (!target || target.disabled || !target.getClientRects().length) target = $("results-panel");
  target.focus({preventScroll: true});
  noteDrawerFocus(target);
}
function bindResultsDrawer() {
  document.addEventListener("focusin", event => noteDrawerFocus(event.target));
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
  window.aosrRedrawRunning?.();
  window.drawResultsPage?.();
  // 01 房間頁底「確認，下一步」：到 02 喇叭和座位，帶著這一份。
  // 01 填了房型範圍（room_range.js）：連結一直帶著「最多」，存了再走、右鍵複製都帶得到。
  $("to-step-02").href = openedId ? `/search-start?scheme=${encodeURIComponent(openedId)}${window.roomRangeQuery?.() ?? ""}` : "/search-start";
  const running = formRunning(), locked = running || finishedNames.has(openedId);
  const job = followedState, failed = job && job.scheme_id === openedId && ["failed", "stopped"].includes(job.status);
  const dirty = formHasEdits(), state = $("save-state"), stuck = dirty && window.autosaveStuck();
  // 自動存檔（app.js 的 runAutosave）：頁底只講存好了沒有。算過、正在算的那一份改了會存成新的一份，不叫人另存。
  state.dataset.kind = stuck ? "stuck" : dirty ? "dirty" : locked ? "locked" : openedId ? "saved" : "template";
  const at = autosavedAt && autosavedAt.toLocaleTimeString("zh-TW", {hour: "2-digit", minute: "2-digit", hour12: false});
  state.textContent = stuck ? "還沒存，問題改好就自動存" : dirty ? "存檔中…" :
    running ? "正在算，改了會存成新的一份" : locked ? "算過了，改了會存成新的一份" :
    openedId ? (at ? `已自動存好 ${at}` : "都存好了") : "範本還沒存";
  // 自動存檔把改動存進同一份之後 dirty 就假了：開算後改過（result-stale 那一句掛著）也不算「算好了」，照樣給「算一次」。
  const done = !$("result-link").hidden && $("result-stale").hidden && !dirty;
  $("calculate-action").hidden = Boolean(running || done);
  $("calculate").disabled = Boolean(locked && dirty);
  $("calculate").textContent = failed ? "再算一次" : window.zoneFrame.WORDS.calc;
  const other = job && job.scheme_id !== openedId;
  const stopHome = $(other ? "followed-stop" : "current-stop");
  if ($("stop").parentNode !== stopHome) stopHome.append($("stop"));
  // 單次計算的計時與停止只在頂列那一格（app_shell.js 的 drawCalc）；頂列不列的（原牆基準、放進 04 後的整理）那一行與停止仍留在這裡。
  const runs = job?.status === "running", onTop = runs && !job.zone_baseline_for && !job.adopted_from_gradient_job;
  $("stop").hidden = !runs || onTop;
  $("run-log").hidden = !job || (other && openedId !== null) || (!failed && !job.stderr_tail?.length);
  $("run-state").hidden = onTop || Boolean(other && openedId && !runs);
  $("search-action").hidden = Boolean(failed);
  const reason = runFailureReason(job);
  $("next-title").textContent = running ? "正在算這一份" :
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
