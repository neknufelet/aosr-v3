/* 底列存檔狀態旁那一行問題（#1265 單元 6；#1264 IA01c 第三刀改成只在擋路時出現）：平面圖檢查（app.js 的 refreshPlan）與
   限制檢查（zone_limits.js 的 checkZoneLimits）。檢查中、沒問題都不寫字（data-kind 照記 pending／ok）；有問題寫一行，每種一顆
   可按的字，按了捲到問題那裡（平面圖問題 → 01 平面圖；超過限制 → 03 第一個標紅的區、選那一面牆）。限制是 03 貼的東西：
   只在 03 講，01 不提。
   頁底兩顆（「照現在牆上貼的算一次」、「交給程式最佳化 ▸」）被檢查擋下時也走這裡：捲過去、焦點放在那一顆字上（stopAtCheck）。
   判法不在這裡：平面圖照伺服器 /api/plan 的回覆，限制照 /api/zone-limits 的判決，這裡只記狀態、只畫。 */
// 平面圖那一半：pending 在路上、ok 通過、problem 有幾條問題（count）、error 沒檢查成；words 是原因原文（念給讀螢幕的人聽）；
// problems 是伺服器回的問題清單原樣（每條有 fields 欄名、message 白話，短句用它，見 planShortWords）。
let planVerdict = {state: "pending", count: 0, words: "", problems: []};
function planChecking() {
  planVerdict = {state: "pending", count: 0, words: "", problems: []};
  renderCheckState();
}
function planChecked(state, count = 0, words = "", problems = []) {
  planVerdict = {state, count, words, problems};
  renderCheckState();
}
// 訊息列這一句是不是底列平面圖那一行講的同幾條問題（app.js 的 say、checkPlan 用；審查 #1459 第 2 條）：平面圖檢查把每條原因
// 用換行接起來，預覽擋下時伺服器用「；」接，兩種都算同一句。是的話訊息列藏起來，不顯示第二次（home.css 的 data-echo）。
function samePlanProblems(text) {
  if (planVerdict.state !== "problem" || !text) return false;
  return text === planVerdict.words || text === planVerdict.words.split("\n").join("；");
}
// 限制那一半照 zone_limits.js 的訊號：最新那次判決還沒回來（或剛標過「之前收的不算數」）就是在路上。
function limitsVerdict() {
  if (!zoneLimitsFresh()) return {state: "pending", count: 0, words: ""};
  if (zoneLimits.status !== "checked") return {state: "error", count: 1, words: zoneLimits.message};
  const red = limitsRedCount();
  return red ? {state: "problem", count: red, words: zoneLimits.refusals.join("；")} : {state: "ok", count: 0, words: ""};
}
// 平面圖問題直接寫第一條原因（伺服器寫好的白話）：分號前那一截、拿掉句尾的括號說明（例如「左聲道喇叭：座標超出房間」），
// 不只寫條數；整句在滑鼠說明與讀屏的名字裡。限制寫條數（原因在 03 圖上標紅的區）。
const shortWords = line => line.split("；")[0].replace(/（[^（）]*）$/u, "");
// 伺服器把欄名（fields）與白話（message）分開給：分開縮短，不拿整行在第一個「；」切（審查 #1459 第 5 條）——家具代號可以有分號或
// 右括號（「第 1 件家具（書桌，桌；左）」），整行切會切成「第 1 件家具（書桌，桌」。欄名裡「；」後面是填法說明（「量測頻率，Hz；
// 有限正數…」）：照舊切在那裡、後面的欄名與白話不寫；只看那一個欄名第一個括號之前的「；」，括號裡是代號，不切。
// 欄名之間、欄名接白話的寫法跟伺服器那一行一樣（「、」「：」）。沒有分開給（連不上那類）才照整行切。
function planShortWords(verdict) {
  const first = verdict.problems?.[0];
  if (typeof first?.message !== "string") return shortWords(verdict.words.split("\n")[0]);
  const names = [];
  for (const field of Array.isArray(first.fields) ? first.fields : []) {
    const hint = field.split("（")[0].indexOf("；");
    if (hint >= 0) return [...names, field.slice(0, hint)].join("、").replace(/（[^（）]*）$/u, "");
    names.push(field);
  }
  return (names.length ? `${names.join("、")}：` : "") + shortWords(first.message);
}
const CHECK_PARTS = {
  plan: {problem: verdict => planShortWords(verdict) + (verdict.count > 1 ? `（共 ${verdict.count} 條）` : ""),
         error: "平面圖沒檢查成", where: "01 平面圖"},
  limits: {problem: verdict => `${verdict.count} 條超過限制`, error: "限制沒檢查成", where: "03 標紅的區"},
};
function checkPartWords(name, verdict) {
  const part = CHECK_PARTS[name];
  return verdict.state === "problem" ? part.problem(verdict) : part.error;
}
let checkFocusLost = "";  // 重查收起按鈕時，焦點原在平面圖或限制按鈕。
document.addEventListener("focusin", () => { checkFocusLost = ""; });  // 焦點進了別處就取消恢復，即使後來又落回頁面本身。
function renderCheckState() {
  const box = document.getElementById("check-state");
  if (!box) return;
  const verdicts = document.body.dataset.step === "03" ? {plan: planVerdict, limits: limitsVerdict()} : {plan: planVerdict};
  // 已經知道的問題先寫（另一半還在路上也寫，不然訊息列藏起來、這裡又空著，原因哪裡都看不到，審查 #1459 第 3 條）；
  // 沒有已知的問題、還有一半在路上才算檢查中。
  const bad = Object.entries(verdicts).filter(([, verdict]) => !["ok", "pending"].includes(verdict.state));
  const show = (kind, parts, sig) => {
    box.dataset.kind = kind;
    const lostVerdict = verdicts[checkFocusLost];
    if (!lostVerdict || lostVerdict.state === "ok") checkFocusLost = "";
    if (box.dataset.sig === sig) return;  // 字一樣不重建：焦點停在那一顆上的人按 Enter 還按得到（審查 #1459 第 5 條）
    const active = document.activeElement;
    const focused = box.contains(active) ? active.id : "";
    const part = focused.slice("check-".length);
    const restore = checkFocusLost && (active === document.body || !active) ? `check-${checkFocusLost}` : "";
    // 每顆鈕各自等自己的判決：只要它還在重查，另一半換字也繼續等。
    if (verdicts[part]?.state === "pending") checkFocusLost = part;
    else if (lostVerdict?.state !== "pending") checkFocusLost = "";
    box.dataset.sig = sig;
    box.replaceChildren(...parts);
    const want = focused || restore;
    if (want) document.getElementById(want)?.focus({preventScroll: true});
  };
  if (!bad.length) {
    show(Object.values(verdicts).some(verdict => verdict.state === "pending") ? "pending" : "ok", [], "");
    return;
  }
  const parts = [], sig = [];
  bad.forEach(([name, verdict], index) => {
    const go = document.createElement("button");
    go.type = "button"; go.id = `check-${name}`; go.className = "check-go";
    go.textContent = `${checkPartWords(name, verdict)} ▸`;
    go.title = verdict.words;
    go.setAttribute("aria-label", `${checkPartWords(name, verdict)}：${verdict.words}；按了捲到${CHECK_PARTS[name].where}`);
    go.onclick = () => goToCheck(name);
    if (index) parts.push("；");
    parts.push(go);
    sig.push(go.getAttribute("aria-label"));
  });
  show("problem", parts, sig.join("\n"));
}
// 限制判決裡第一個標紅的地方：照牆的順序（wallNames）找第一面有紅區的牆、那一面第一個紅區；沒有紅區、只有整面紅的，回那一面；
// 整份方案層級的（設計設定那幾條）沒有牆可指，回 null（捲到第 2 段開頭）。
function firstRedSpot() {
  for (const wall of Object.keys(wallNames)) {
    const key = Object.keys(zoneLimits?.zones?.[wall] ?? {}).find(name => zoneIsRed(wall, name));
    if (key !== undefined) return {wall, key};
  }
  const wall = Object.keys(wallNames).find(name => wallIsRed(name));
  return wall ? {wall, key: null} : null;
}
// 捲到 node：只算頂列底下、頁底那條上面看得到的那一段（兩條都黏在視窗上，頁底那條多一行訊息就變高，固定的捲動邊距會被蓋住）。
// 頁底那條：01 是「確認，下一步」那一列，03 是算一次那一列（#1342 照稿，存檔與訊息都住在那一列）。
// start：node 頂端貼在頂條下面一點；center：放在那一段正中，放不下就跟 start 一樣頂端對齊。
function scrollBelowBars(node, block) {
  const top = Math.max(0, document.querySelector(".app-top")?.getBoundingClientRect().bottom ?? 0);
  const footer = document.getElementById(document.body.dataset.step === "01" ? "step-next" : "input-footer");
  const said = document.getElementById("messages");  // 底列正上方那一條字（有字時疊在內容上）
  const edges = [window.innerHeight, ...[footer, said].filter(node => node?.getClientRects().length).map(node => node.getBoundingClientRect().top)];
  const bottom = Math.min(...edges);
  const box = node.getBoundingClientRect(), gap = 12, room = bottom - top - 2 * gap;
  const lead = block === "center" && box.height < room ? (room - box.height) / 2 : 0;
  window.scrollBy({top: box.top - top - gap - lead, behavior: "instant"});
}
// 按了頂條那一顆字：平面圖問題捲到第 1 段；限制問題先選那一面牆（重畫立面圖）、再捲到那一區（重畫完才找得到新畫的那一塊）。
// 平面圖住在 01 房間、牆與分區住在 03 貼什麼（#1342 同一頁分兩步，input_steps.js）：先換到那一步再捲。
function goToCheck(name) {
  window.showInputStep?.(name === "plan" ? "01" : "03");
  if (name === "plan") {
    // 選著 3D 的時候看不到問題標在平面圖上：換回平面圖。
    if (document.getElementById("plan-frame")?.dataset.view === "room-3d") document.getElementById("view-plan-xy")?.click();
    scrollBelowBars(document.getElementById("scheme-section"), "start");
    return;
  }
  const spot = limitsVerdict().state === "problem" ? firstRedSpot() : null;
  if (!spot) { scrollBelowBars(document.getElementById("wall-section"), "start"); return; }
  window.showElevationWall(spot.wall);
  const svg = document.getElementById("elevation-svg");
  const zone = spot.key === null ? null : svg?.querySelector(`[data-zone-id="${CSS.escape(spot.key)}"]`);
  scrollBelowBars(zone ?? svg ?? document.getElementById("wall-section"), "center");
}
// 頁底兩顆被檢查擋下（app.js 的「照現在牆上貼的算一次」、zone_modes.js 的 sendToSearch）：不送，捲到問題那裡，焦點放在頂條那一顆字
// （它的名字念得出原因）。另一半檢查還在路上時頂條寫「檢查中…」、還沒有那一顆字：等限制判決回來再畫一次；還是沒有就放在整句上。
// 等限制判決的時候頁面已經解鎖（第二趟發現 5）：回來時重看一次，三件都成立才捲、才搶焦點，否則什麼都不做——
// 還在輸入頁（「這間房貼什麼」那一頁開著時輸入頁藏著，那一頁自己有那一句，zone_overview.js）、那個問題還在（那一半不是「檢查通過」；
// 還在路上的不知道好了沒，照樣停）、按下之後使用者沒有自己把焦點移走（焦點還在按的那一顆、或落在頁面本身）。
function stillStopping(name, pressed) {
  if (document.body.classList.contains("zone-page-open")) return false;
  const verdict = name === "plan" ? planVerdict : limitsVerdict();
  if (verdict.state === "ok") return false;
  return document.activeElement === pressed || document.activeElement === document.body || document.activeElement === null;
}
// pressed 是按下那一刻（任何 await 之前，app.js 的 bottomPressed）記下的那一顆：等平面圖或存檔時焦點早就可能換了地方。
async function stopAtCheck(name, pressed) {
  if (!stillStopping(name, pressed)) return;
  await settledZoneLimits();
  if (!stillStopping(name, pressed)) return;
  renderCheckState();
  goToCheck(name);
  const go = document.getElementById(`check-${name}`) ?? document.getElementById("check-state");
  go.focus({preventScroll: true});
}
window.renderCheckState = renderCheckState;
