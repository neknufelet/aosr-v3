// 02 右欄「天雲」「家具」兩格（#1342 設計稿 IA02）：天雲開關、長 × 寬（公尺）、厚與下緣離天花（公分）；改了就存回方案。
// 天雲的尺寸在這裡定死，03 只指定材料；水平中心不填：搜尋時每一組照自己的喇叭與主位重算（老闆 10-26），
// 開關打開那一刻照方案現在的位置算一次（跟 01 同一條路：/api/input-edit）。沙發、茶几收在第二層，回 01 改。
// 喇叭類型（落地／書架，書架再分腳架／桌面）也在這裡改、存回方案（老闆 12-01：喇叭和座位整組搬到 02）；跟天雲排同一條隊。
(() => {
const byId = (id) => document.getElementById(id);
let documentNow = null;   // 這份方案整份（存回去用）
let documentName = null;  // documentNow 是哪一份方案（load 讀進來時記下）
let documentSymmetry = null;
let saved = 0;            // 存過幾次：讀檔讀到一半又存了，讀回來的那份就舊了、不用
let queue = Promise.resolve();  // 改動排隊一件一件存，存到一半再改不會被吃掉

const cloudOf = (doc) => (doc?.furniture || []).find((item) => item.kind === "ceiling_cloud") || null;
const number = (value) => String(Number(Number(value).toFixed(3)));

async function call(path, method, body) {
  const reply = await fetch(path, {method, cache: "no-store",
    headers: body === undefined ? {} : {"content-type": "application/json"}, body: body === undefined ? undefined : JSON.stringify(body)});
  let data = {};
  try { data = await reply.json(); } catch { data = {error: `伺服器出錯（狀態 ${reply.status}）`}; }
  if (!reply.ok) {
    const problems = Array.isArray(data.problems) ? data.problems.map((item) => item.text || item).join("；") : "";
    throw new Error(data.error || problems || `狀態 ${reply.status}`);
  }
  return data;
}

let sayAt = "cloud-message";  // 這一件改動的話講在哪一行：天雲那一塊或喇叭類型底下
const WAIT_LOAD = "右欄還沒換成這一份方案，等一下再改";
const transientLoadMessages = new Map();  // 訊息格 id -> 讀取失敗／等待期間寫入的原文（#2050 B3）
function say(text, bad = false, where = sayAt) {
  transientLoadMessages.delete(where);
  const line = byId(where);
  line.textContent = text;
  line.classList.toggle("notice", bad);
}
function sayTransientLoad(text, where) {
  say(text, true, where);
  transientLoadMessages.set(where, text);
}
function clearTransientLoadMessages() {
  for (const [where, text] of transientLoadMessages) {
    const line = byId(where);
    if (line && line.textContent === text) {
      line.textContent = "";
      line.classList.remove("notice");
    }
  }
  transientLoadMessages.clear();
}

// 頁面已換到別份、右欄還沒讀到那一份（讀的路上或讀失敗）：右欄畫的還是上一份，控制收起來、不收新改動（主線審查第一步第 24 條）。
// 頁面方案暫時是 null（存好之後重讀那一段）不算：那時改的格子仍是畫面上這一份的。
const stale = () => Boolean(window.searchSchemeName()) && window.searchSchemeName() !== documentName;

async function symmetryOn(name) {
  const {design} = await call(`/api/designs/${encodeURIComponent(name)}`, "GET");
  return design.left_right_symmetry !== "off";
}

function drawSymmetry() {
  const line = byId("seat-symmetry");
  line.hidden = !documentNow || stale() || documentSymmetry === null;
  if (!line.hidden) line.textContent = documentSymmetry
    ? "左右對稱已開。調整擺位時，主位會跟著喇叭中線。"
    : "左右對稱已關。";
}

function render() {
  drawSpeakerKind();
  drawModes();
  drawSymmetry();
  const box = byId("cloud-block");
  if (!box) return;
  box.hidden = !documentNow || stale();
  const furniture = byId("furniture-block");
  if (furniture) furniture.hidden = box.hidden;  // 家具那一格跟天雲同一份方案：讀到才出現
  if (box.hidden) return;
  const cloud = cloudOf(documentNow), room = documentNow.scene.room_m;
  byId("cloud-on").setAttribute("aria-pressed", String(Boolean(cloud)));
  byId("cloud-off").setAttribute("aria-pressed", String(!cloud));
  byId("cloud-fields").hidden = !cloud;
  drawAngle(cloud);
  if (cloud) {  // 正在打字的那一格不蓋掉
    const fill = (id, value) => { if (document.activeElement !== byId(id)) byId(id).value = number(value); };
    fill("cloud-width", cloud.width_m);
    fill("cloud-depth", cloud.depth_m);
    fill("cloud-thick", cloud.height_m * 100);
    fill("cloud-gap", (room.Lz - cloud.placement.bottom_center_m[2]) * 100);
  }
  window.drawSearchPlan?.();
  window.drawRoom3d?.();
  const others = (documentNow.furniture || []).filter((item) => item.kind !== "ceiling_cloud");
  const names = {sofa: "沙發", coffee_table: "茶几", desk: "書桌"};
  byId("furniture-list").textContent = others.length
    ? others.map((item) => `${names[item.kind] || item.kind} ${number(item.width_m)} × ${number(item.depth_m)} m`).join("、")
    : "沒有";
  byId("furniture-back").href = `/?scheme=${encodeURIComponent(window.searchSchemeName() ?? documentName ?? "")}`;
}

let loads = 0;  // 右欄讀方案第幾次：只收最新那一次（同一份兩次讀倒序回來，舊的不准畫回去，第 24 條）
let settledLoad = 0;  // 已落定的最新一次右欄讀方案序號（settledLoad !== loads 代表最新 GET 還在路上，#2050 B2）
let readProblem = null;  // 最新那一次右欄讀方案讀不到的原因（還在讀或讀到了是 null）：擋改動時照這個講（包一審查 L2）
async function load() {
  const facts = window.searchFacts?.(), since = saved, name = window.searchSchemeName(), mine = ++loads;
  readProblem = null;
  if (name !== documentName) documentSymmetry = null;
  if (!facts) { documentNow = null; documentName = null; settledLoad = mine; render(); return; }
  drawModes();
  drawSpeakerKind();
  const symmetry = symmetryOn(name).catch(() => null);
  try {
    const fresh = (await call(`/api/schemes/${encodeURIComponent(name)}`, "GET")).scheme;
    if (mine !== loads) return;  // 讀的路上又讀了一次：歸後來那一次管
    // 讀的路上頁面又換了方案：歸後來那一次管。讀的路上又存好了一次：同一份才算這一份讀舊了；
    // 存的是別份（換讀的路上改了舊方案），這一份照收，不然畫面停在舊方案（12-02 Fable 審查第 2 條）。
    if (name === window.searchSchemeName()) {
      if (since === saved || name !== documentName) { documentNow = fresh; documentName = name; }
      clearTransientLoadMessages();
    }
  } catch (error) {
    if (mine !== loads) return;
    readProblem = error.message;
    // 讀的路上又存好了一次：這一份讀失敗已經不要緊，不准蓋掉後來那一句「已存」。
    // 換讀別份讀不到：天雲那一塊收起來，這一句講在喇叭那一塊底下（收起來的那一行看不到）。
    if (since === saved) sayTransientLoad(`方案讀不到：${error.message}`, stale() ? "speaker-kind-message" : sayAt);
  }
  settledLoad = mine;
  render();
  const enabled = await symmetry;
  if (mine === loads && name === documentName && name === window.searchSchemeName()) {
    documentSymmetry = enabled;
    drawSymmetry();
  }
}
window.loadSearchCloud = load;
window.searchSaveCount = () => saved;  // 讀方案的路上存好過一次，讀回來的那份就舊了（search_start.js 重讀）
window.searchCloud = () => cloudOf(documentNow);
window.searchSchemeDocument = () => documentNow;

// 存回方案，再讓頁面重讀這一份（表單照填的留著）；存不了照伺服器講的（算過的方案要回 01 另存新名字），
// 「現在」那幾格照存著的填回去。存的是排進來那一刻的方案（owner）；等的時候頁面換了別份，照樣存回原來那份，
// 但不碰這一頁的畫面（Astra 審包三第 1 條：排著的第二筆等到輪到才查方案名字，改到換過去的那一份）。
let lastFailed = false;
let owner = null;  // 正在做的這一件是排進來那一刻的哪一份方案
const here = () => owner === window.searchSchemeName();
let failures = [];  // 這一批沒存成的那幾件：哪一份方案（給人看的名字）、為什麼
// 記下這一件沒存成。頁面已不在排進來的那一份：照樣講出來、講明是哪一份（天雲那一塊收著就講在喇叭那一塊底下），
// 不准默默吞掉、讓別份的開跑或使用只說「右欄改的沒存成」（包一複查 L-c）。
function failed(error) {
  lastFailed = true;
  failures.push({name: owner, text: error.message});
  if (here()) return;
  say(`「${owner}」那一筆沒存成：${error.message}`, true, sayAt === "cloud-message" && byId("cloud-block")?.hidden ? "speaker-kind-message" : sayAt);
}
// 這一批沒存成的全是別份方案的（頁面這一份自己的都存成了）：開跑、使用要講明是哪一份那一筆；有這一份自己的就回 null，照原來那一句講。
window.savesProblem = () => {
  const mine = window.searchSchemeName(), last = failures.at(-1);
  if (!last || failures.some((item) => item.name === mine)) return null;
  return `「${last.name}」那一筆沒存成：${last.text}`;
};
// 回 true＝存進去了（模式鈕照這個才換範圍；這一頁是不是還在這一份、正在讀，由 search_start.js 等讀檔落定再看）。
async function save(next) {
  if (here()) say("存檔中…");
  try {
    await call(`/api/schemes/${encodeURIComponent(owner)}`, "PUT", next);
    saved += 1;  // 存成不清失敗記號：同一批前面那一件失敗了，後面這件存成也不算整批存成（主線審查第一步第 27 條）
    if (!here()) return true;
    documentNow = next;
    // 後面還有排著的改動（waiting 含這一件）就照寫「存檔中…」，全部存完才寫「已存」：人看到「已存」就關頁、重新整理，
    // 排著的那一筆就沒存到（12-02 雲端考卷：改厚度、接著改下緣，第一筆存好就寫了「已存」）。
    say(waiting > 1 ? "存檔中…" : sayAt === "cloud-message" ? "已存" : "");
    await window.reloadSearchScheme?.();
  } catch (error) {
    failed(error);
    if (!here()) return false;
    say(error.message, true);
    await window.reloadSearchScheme?.();
    window.searchRefillNow?.();
    render();
    return false;
  }
  render();
  return true;
}

let waiting = 0;  // 排著還沒做完的改動件數
// 右欄畫的還是上一份（換方案、新的那一份還沒讀到或讀不到）：這一下不收，不准拿上一份的畫面改到頁面這一份（第 24 條）；
// 格子照頁面這一份填回，不留沒存進去的字。讀不到就講讀不到、請人再按「讀這份」，還在讀才叫人等（包一審查 L2）。
// 頁底正在把選的那一組寫回方案（search_results.js 的 use）：這一下也不收，格子照存著的填回（包一複查 L-b）。
const APPLYING = "正在把選的那一組寫回方案，這一下沒收";
function refuse(where) {
  if (stale()) {
    if (readProblem) sayTransientLoad(`方案讀不到：${readProblem}；請再按「讀這份」`, where);
    else sayTransientLoad(WAIT_LOAD, where);
  }
  else if (window.searchApplying?.()) { say(APPLYING, true, where); render(); }
  else return false;
  window.searchRefillNow?.();
  return true;
}

// 存好之後頁面重讀方案的那段時間 searchSchemeName() 暫時是 null；這時改的格子仍是畫面上那一份的（documentName），
// 照它排，不准記成「沒有方案」被默默跳過（12-02：改完厚度接著改下緣，下緣沒存到）。
// 排進來的那一件輪到時只看排進來那一份（owner，由 current() 讀），不看畫面上現在那一份（documentNow）：
// 等的時候換到沒有天雲或還沒讀到的別份，不准因此默默跳過還算存成；那一份自己沒有天雲了才算失敗（主線審查第一步第 26 條）。
const later = (task, where = "cloud-message") => {
  // 右欄畫的還是上一份：這一下不收（refuse）；已經排進去的照排進來那一刻的方案存完。
  if (refuse(where)) return;
  const name = window.searchSchemeName() ?? documentName;
  // 只看這一批（從隊伍空著時排進第一件起、到全部做完）有沒有每一件都存成：隊伍空著才是新的一批、才清掉上一批的失敗，
  // 排著的時候再排進來的算同一批，前面一件失敗、後面一件存成，整批仍算沒存成（主線審查第一步第 27 條）。
  if (!waiting) { lastFailed = false; failures = []; }
  waiting += 1;
  drawModes();
  queue = queue.then(() => { if (!name) return undefined; owner = name; sayAt = where; return task(); })
    .catch((error) => {
      failed(error);
      if (here()) { say(error.message, true); window.searchRefillNow?.(); }
    }).finally(() => { waiting -= 1; drawModes(); });
};
// 頂列「開新房間」離頁前、橘鈕開跑前先等排隊的存檔做完（Astra 審 12-01 第 6 條：改了天雲按 Tab、重讀還沒回來就按，離頁後排著的那次存檔
// 沒送出去，改的尺寸不見）。沒有排著的回 null（照常走）；有的話等完回 false＝這一次沒存成，留在這一頁讓人看那一句。
window.pendingSaves = () => waiting ? queue.then(() => !lastFailed) : null;

// ---- 喇叭與主位現在在哪 ----
// 只動人改過的那幾格（changes：front／spacing／listen／ear），從伺服器現在那一份量起（search_start.js 的 measureLayout，
// 跟「現在」那幾格同一條式子、同一面前牆）：離前牆改了兩支一起沿面向軸平移、主位跟著（離喇叭不變）；間距改了兩支沿前牆
// 對稱拉開或收攏；離喇叭、耳高改了只搬主位。左右對稱開著時，主位沿牆的位置跟著兩支喇叭的中點。
// 主位搬了，跟著平移的只有周圍那幾點；別的座位不動（同 01，Astra 審包三第 5 條）。
const WALL = {x0: [0, 1], xL: [0, -1], y0: [1, 1], yL: [1, -1]};  // 垂直哪一軸、往房內是正還是負
const LEFT = {x0: -1, xL: 1, y0: 1, yL: -1};  // 面向前牆時左手往沿牆那一軸的哪一邊（同 search_plan.js）
const XY = ["x", "y"];
const tidy = (value) => Number(value.toFixed(6));  // 公尺取到微米：不讓 1.2000000000000002 這種尾巴進方案
const mainAndSurrounding = (points) => points.filter((point) => point.role === "primary" || point.role === "surrounding");

async function followClouds(before, next) {
  const clouds = (next.furniture || []).filter((item) => item.kind === "ceiling_cloud");
  if (!clouds.length) return;
  // 保留手放天雲到規則中心的偏移與高度，照喇叭與主位移動前後的差平移。
  const centers = await call("/api/cloud-centers", "POST", {before, after: next});
  for (const cloud of clouds) {
    const bottom = cloud.placement.bottom_center_m;
    for (const i of [0, 1]) if (centers.after[i] !== centers.before[i]) bottom[i] = tidy(bottom[i] + centers.after[i] - centers.before[i]);
  }
}

// keepSeat：這一次只存人改的那幾格、不照前牆對齊主位（只有 moveLayout 只改耳高、又量不出現在位置時用）。
async function alignPlacement(next, name, wall, before = null, keepSeat = false) {
  const [left, right] = Object.values(next.speakers);
  const lateral = 1 - WALL[wall][0];
  const key = XY[lateral], points = next.receiver_set.points;
  const primary = points.find((point) => point.role === "primary");
  const middle = (left[key] + right[key]) / 2, shift = middle - primary.position_m[lateral];
  // 要寫回時重讀設定，照這一份方案現在的對稱開關；切換或排隊時不沿用另一份的開關。
  const align = shift !== 0 && !keepSeat && await symmetryOn(name);
  const from = before ?? (align && cloudOf(next) ? structuredClone(next) : null);
  if (align) {
    for (const point of mainAndSurrounding(points)) {
      point.position_m = point.position_m.map((value, index) => index === lateral ? value + shift : value);
    }
    primary.position_m[lateral] = middle;
  }
  if (from) await followClouds(from, next);
}
window.alignSearchPlacement = alignPlacement;

async function savePlacement(next, wall, before = null, keepSeat = false) {
  await alignPlacement(next, owner, wall, before, keepSeat);
  return save(next);
}

function moveLayout({wall, changes}) {
  later(async () => {
    const before = await current(), next = structuredClone(before);
    const [axis, inward] = WALL[wall], across = 1 - axis;
    const roles = Object.fromEntries(next.channel_group.channels.map((channel) => [channel.role, channel.speaker_id]));
    const left = next.speakers[roles.left], right = next.speakers[roles.right];
    const points = next.receiver_set.points, primary = points.find((point) => point.role === "primary");
    const xyz = (speaker) => [speaker.x, speaker.y, speaker.z];
    const now = window.measureLayout(next.scene.room_m, xyz(left), xyz(right), primary.position_m, wall);
    const front = "front" in changes ? changes.front - now.front_distance_m : 0;
    if (front) for (const speaker of [left, right]) speaker[XY[axis]] = tidy(speaker[XY[axis]] + inward * front);
    if ("spacing" in changes) {
      const half = (changes.spacing - now.spacing_m) / 2, side = Math.sign(left[XY[across]] - right[XY[across]]) || LEFT[wall];
      left[XY[across]] = tidy(left[XY[across]] + side * half);
      right[XY[across]] = tidy(right[XY[across]] - side * half);
    }
    const shift = [0, 0, 0];
    shift[axis] = inward * (front + ("listen" in changes ? changes.listen - now.listening_distance_m : 0));
    if ("ear" in changes) shift[2] = changes.ear - primary.position_m[2];
    if (shift.some((value) => value)) {
      for (const point of mainAndSurrounding(points)) {
        point.position_m = point.position_m.map((value, index) => (shift[index] ? tidy(value + shift[index]) : value));
      }
    }
    // 只改耳高、而且照選的前牆量不出現在位置（喇叭靠的是另一面、或座位在喇叭跟這面牆之間；判準同 search_start.js 停用
    // 「現在」三格那一條）：存檔只存耳高，不照這面牆的左右把主位拉過去（#2001：前牆選 y0、只改耳高，主位被拉到喇叭連線上、
    // 疊在喇叭中點，開跑檢查每跑都 400「定不出前牆」；12-14 fb2ff1a0d 之前這裡不傳前牆，那一支拿掉時留下的）。
    // 只看耳高：平面上沒東西動，移動前量的 now 就是存檔那一份。改了離前牆、間距或離喇叭的照 #1863 對齊——頁面看的是舊位置、
    // 伺服器那一份可能已被另一分頁搬過，搬完前量不出位置也不准略過（#2007 第 1 輪審查 F1：主位留在 y 2.0、偏喇叭中線 30 公分）。
    const keys = Object.keys(changes), earOnly = keys.length > 0 && keys.every((key) => key === "ear");
    await savePlacement(next, wall, before, earOnly && window.searchLayoutAway(now));
  }, "now-message");
}
window.moveSearchLayout = moveLayout;

// ---- 工作／聆聽模式（老闆 12-01：怎麼坐跟著座位在 02；也換搜尋範圍）：工作＝耳高 1.2＋書桌，聆聽＝耳高 1.05＋沙發與茶几，照 01 同一條 /api/input-edit ----
// 已經是這個姿勢就不動：快捷會把桌子、沙發換回預設，按亮著的那一顆會蓋掉自己改過的家具（Astra 審包三＋四第 3 條）。
// 換完喇叭高度跟擺法走（放桌面時桌子換了、喇叭要跟著到新桌面，不然整份存不進去，第 2 條）。
// 一次只收一下：按了之後到存好、重讀回來之前，模式鈕灰掉（右欄其他改動還在存的時候也一樣）。
// 範圍只在這一下存成時換：search_start.js 等最新那一次讀檔落定，頁面還是這一份、認出是這個模式才整組換；
// 存不成、或落定時已經換到別份，什麼都不換，也不留任何「按過」的記號（Astra 審 #1485 五審：記號每補一次就多一種先後順序出錯）。
function pickPosture(name) {
  if (window.searchStarting?.() || waiting) return;
  if (window.searchFacts?.()?.posture === name) {  // 亮著的：範圍放回模式預設，不動方案
    window.searchCustomOff?.();
    window.searchRangesFollowMode?.();
    return;
  }
  if (refuse("now-message")) return;  // 這一下不收就不先作廢檢查過的設定（包一審查 L3）
  if (settledLoad !== loads) { sayTransientLoad(WAIT_LOAD, "now-message"); return; }
  if (!documentNow) return;
  const scheme = window.searchSchemeName() ?? documentName;
  const wall = window.searchFrontWall();  // 前牆跟方案名稱一起在這次操作時取定。
  window.searchChanged?.();  // 檢查過的設定是舊模式的：作廢
  later(async () => {
    const base = await current();
    const edited = await call("/api/input-edit", "POST", {scheme: base, action: "shortcut", value: name});
    const stored = await savePlacement(await followHeight(edited.scheme), wall);
    if (stored) await window.searchModeSaved?.(scheme, name);
  }, "now-message");
}
// 模式鈕灰不灰：開跑那一段或右欄有改動還在存時三顆都灰；
// 方案文件還沒載完、最新一次讀取尚未落定或正在切換另一份（非讀取失敗）時，會寫方案的工作／聆聽鈕先灰掉，
// 讀取失敗（readProblem）時維持可按，讓 pickPosture() 走 refuse() 顯示讀不到而不先作廢預覽（#2050、包一審查 L2／L3）。
// 自訂鈕（custom）不改方案、不依賴 documentNow，只在忙碌時停用。
function drawModes() {
  const busy = Boolean(window.searchStarting?.()) || waiting > 0;
  const loading = (settledLoad !== loads || !documentNow || stale()) && !readProblem;
  for (const button of document.querySelectorAll("#posture button")) {
    button.disabled = busy || (button.dataset.posture !== "custom" && loading);
  }
}
window.drawSearchModes = drawModes;

// 周圍點離主位多遠：每一點照原來的方向拉到同一個距離（老闆 12-01，02 一格）。
function moveAround(distance) {
  later(async () => {
    const next = structuredClone(await current());
    const primary = next.receiver_set.points.find((point) => point.role === "primary").position_m;
    for (const point of next.receiver_set.points) {
      if (point.role !== "surrounding") continue;
      const offset = point.position_m.map((value, index) => value - primary[index]), length = Math.hypot(...offset);
      if (length > 0) point.position_m = offset.map((value, index) => Number((primary[index] + value * distance / length).toFixed(6)));
    }
    await save(next);
  }, "now-message");
}
window.moveSearchAround = moveAround;
// 周圍點整組搬回主位旁邊（search_start.js 的 aroundShift 判、算平移；彼此間距不變，只動周圍點）：照剛讀回的那一份算，不照畫面上的事實。
function moveAroundBack() {
  later(async () => {
    const next = structuredClone(await current());
    const points = next.receiver_set.points, primary = points.find((point) => point.role === "primary").position_m;
    const around = points.filter((point) => point.role === "surrounding");
    const shift = window.searchAroundShift(around.map((point) => point.position_m.map((value, index) => value - primary[index])));
    // 讀回來已經圍著主位（連按兩下的第二下、或別的分頁剛搬好）：不存，把「存檔中…」收掉、重讀，提醒跟著收（Fable 審第 1 條）。
    if (!shift) { if (here()) say(""); await window.reloadSearchScheme?.(); return; }
    const moved = around.map((point) => point.position_m.map((value, index) => Number((value + shift[index]).toFixed(6))));
    // 搬過去會出房間（主位貼著牆、這組不對稱）：先講，不送去給伺服器擋（同「周圍點離主位」那一格，Fable 審第 4 條）。
    const room = [next.scene.room_m.Lx, next.scene.room_m.Ly, next.scene.room_m.Lz];
    if (moved.some((position) => position.some((value, axis) => value < 0 || value > room[axis]))) {
      if (here()) say("搬回主位旁邊會超出房間：先把主位挪離牆一點", true);
      return;
    }
    around.forEach((point, index) => { point.position_m = moved[index]; });
    await save(next);
  }, "now-message");
}
window.moveSearchAroundBack = moveAroundBack;

// ---- 喇叭類型 ----
// 方案沒設喇叭類型：搜尋照書架、腳架的代表箱體（search_start.js 填進進階那幾格），兩排按鈕就亮在書架、腳架，不用人填（老闆 12-01）。
const SHOWN = {kind: "bookshelf", mount: "stand"};
const NAMES = {bookshelf: "書架喇叭", floorstanding: "落地喇叭", stand: "放腳架", desk: "放桌面", floor: ""};
// 方案沒設喇叭類型：搜尋照進階那幾格的喇叭高與箱體（search_start.js 的 readForm），右欄的摘要與箱體圖也照那幾格畫，
// 不照方案原高與代表箱體（主線審查第一步第 48 條）。空白或不合理的格子退回方案原高／代表箱體，不畫出壞圖。
const CABINET_FIELDS = {"cabinet-width": "width_m", "cabinet-depth": "depth_m", "cabinet-height": "height_m"};
function typedNumber(id) {
  const text = byId(id)?.value.trim() ?? "", value = Number(text);
  return text !== "" && Number.isFinite(value) ? value : null;
}
function typedSpeaker(schemeZ) {
  const fallback = window.searchDefaultCabinet?.() ?? null, cabinet = {}, height = typedNumber("speaker-height");
  for (const [id, key] of Object.entries(CABINET_FIELDS)) cabinet[key] = typedNumber(id) > 0 ? typedNumber(id) : fallback?.[key];
  const z = height > 0 ? height : schemeZ;
  if (!Object.values(cabinet).every((value) => value > 0)) return {z, cabinet: null, typed: false};
  const behind = typedNumber("cabinet-behind"), above = typedNumber("cabinet-above");
  cabinet.acoustic_center_behind_front_m = behind ?? 0;  // 空白＝貼前面板（同 readForm）
  cabinet.acoustic_center_above_bottom_m = above !== null && above >= 0 ? above : cabinet.height_m / 2;  // 空白＝箱高一半
  // 代表箱體沒載入卻湊得出一整組：每一格都是人填的，不准標成代表箱體（包一審查 L4）。
  return {z, cabinet, typed: !fallback || Object.keys(cabinet).some((key) => cabinet[key] !== fallback[key])};
}
function drawSpeakerKind() {
  const setup = documentNow?.speaker_setup ?? null, shown = setup ?? SHOWN;
  for (const button of document.querySelectorAll("#speaker-kind button")) {
    button.setAttribute("aria-pressed", String(shown.kind === button.dataset.kind));
    button.disabled = !documentNow || stale();
  }
  const mounts = byId("speaker-mount");
  if (!mounts) return;
  mounts.hidden = shown.kind !== "bookshelf";
  for (const button of mounts.querySelectorAll("button")) button.setAttribute("aria-pressed", String(shown.mount === button.dataset.mount));
  // 一行摘要（類型・擺法　聲學中心離地多高），點開才看箱體側視圖。
  const z = Number(documentNow?.speakers?.[Object.keys(documentNow?.speakers ?? {})[0]]?.z);
  // 產品預設指向的喇叭搜尋時每一組都朝主位重新對準（老闆 12-01：預設就朝聽的人），摘要照講；全向聲源沒有朝向。
  const aimed = documentNow?.source_model === "product_default" ? "朝向主位" : "";
  const words = [NAMES[shown.kind], NAMES[shown.mount], aimed].filter(Boolean).join("・");
  const own = setup ? null : typedSpeaker(z), centre = own ? own.z : z;
  const note = setup ? "" : own.typed ? "（照進階填的箱體）" : "（代表箱體）";
  byId("speaker-summary").textContent = documentNow ? `${words}　聲學中心 ${Number.isFinite(centre) ? centre.toFixed(2) : "—"} m${note}` : "";
  const sketch = byId("speaker-sketch-02");
  sketch.replaceChildren();
  const cabinet = setup ? setup.cabinet : own.cabinet, where = setup ? documentNow : {speakers: {left: {z: centre}}};
  if (documentNow && cabinet && window.speakerSketchSvg) sketch.append(window.speakerSketchSvg({...shown, cabinet}, where));
}
window.drawSearchSpeakerKind = drawSpeakerKind;
// 沒設喇叭類型時，進階那幾格一改就重畫摘要與箱體圖（第 48 條；聽者另外掛在這裡，不動檔尾那一段）。
window.addEventListener("DOMContentLoaded", () => {
  for (const id of ["speaker-height", ...Object.keys(CABINET_FIELDS), "cabinet-behind", "cabinet-above"]) byId(id)?.addEventListener("input", drawSpeakerKind);
});

// 落地、放桌面的高度由擺法決定：兩支喇叭跟著搬到那個高度（02 沒有座標格可以手改）。
async function followHeight(next) {
  return (await call("/api/input-edit", "POST", {scheme: next, action: "follow_mount_height", value: true})).scheme;
}

// 從落地或桌面換回腳架：高度原本是擺法推出來的（落地約 0.8 m），腳架高度又是人定、02 沒有高度格可改，留著就卡在
// 落地那個值。換回來時兩支的聲學中心放到主位耳高（逐塊審主線 02 A6）。01 有座標格，換類型照留原高度，不走這一條。
function standAtEar(before, next) {
  if (!before || before === "stand" || next.speaker_setup?.mount !== "stand") return next;
  const ear = next.receiver_set.points.find((point) => point.role === "primary")?.position_m?.[2];
  if (Number.isFinite(ear)) for (const point of Object.values(next.speakers)) point.z = ear;
  return next;
}

// 照 01 同一條路改（/api/input-edit）：沒設過喇叭先設一組代表箱體，再換類型；書架預設腳架，桌面要先有書桌（伺服器講）。
function pickKind(kind) {
  const wall = window.searchFrontWall();
  later(async () => {
    let next = await current();
    if (next.speaker_setup?.kind === kind) return;
    const before = next.speaker_setup?.mount;
    if (!next.speaker_setup) next = (await call("/api/input-edit", "POST", {scheme: next, action: "setup", value: true})).scheme;
    next = (await call("/api/input-edit", "POST", {scheme: next, action: "speaker_kind", value: kind})).scheme;
    await savePlacement(standAtEar(before, await followHeight(next)), wall);
  }, "speaker-kind-message");
}
function pickMount(mount) {
  const wall = window.searchFrontWall();
  later(async () => {
    let next = await current();
    if (next.speaker_setup?.mount === mount) return;
    if ((next.speaker_setup ?? SHOWN).mount === mount) return;  // 沒設過喇叭時亮著的是腳架：按它不動，不補代表箱體、不收進階（包一審查 M2，同 01）
    const before = next.speaker_setup?.mount;
    // 沒設過喇叭：跟換類型同一條，先設一組代表箱體（書架、腳架）再換擺法，不准按了沒反應（主線審查第一步第 43 條）。
    if (!next.speaker_setup) next = (await call("/api/input-edit", "POST", {scheme: next, action: "setup", value: true})).scheme;
    if (next.speaker_setup.mount !== mount) next = (await call("/api/input-edit", "POST", {scheme: next, action: "mount", value: mount})).scheme;
    // 從落地或桌面換回腳架：兩支放到主位耳高（主線 standAtEar，逐塊審主線 02 A6）；沒設過喇叭的照擺法給的高度。
    await savePlacement(standAtEar(before, await followHeight(next)), wall);
  }, "speaker-kind-message");
}

// 每一件改動都從伺服器現在那一份改起（開頁時讀的那份可能已被別的分頁或 01 改過，拿舊的整份存回去會蓋掉）。
async function current() {
  const fresh = (await call(`/api/schemes/${encodeURIComponent(owner)}`, "GET")).scheme;
  if (here()) documentNow = fresh;
  return fresh;
}

// 天雲有沒有（老闆 12-01：「有／沒有」一排，按已經是的那一顆不動）。
function setCloud(wanted) {
  later(async () => {
    const base = await current(), cloud = cloudOf(base);
    if (Boolean(cloud) === wanted) { render(); return; }
    if (cloud && cloud.furniture_id !== "cloud") {
      // 不是這一頁開的那片（代號不是 cloud，例如手寫的 cloud_a）：伺服器的關閉只認 cloud，這裡直接從清單拿掉。
      const next = structuredClone(base);
      next.furniture = next.furniture.filter((item) => item.furniture_id !== cloud.furniture_id);
      if (!next.furniture.length) next.furniture = null;
      await save(next);
      return;
    }
    const edited = await call("/api/input-edit", "POST",
      {scheme: base, action: cloud ? "remove_furniture" : "furniture", value: cloud ? "cloud" : "ceiling_cloud"});
    const stored = await save(edited.scheme);
    // 新加的天雲照預設範圍搜角度：只對存成、頁面還在發出這一下的那一份；等存檔時換到別份，不准把別份改成程式搜（主線審查第一步第 25 條）。
    if (stored && here() && !cloud && cloudOf(documentNow)) setTiltMode(true);
  });
}

// 有天雲時第二排：角度固定（一格，存進方案的天雲傾角）或程式搜（02 搜尋範圍兩格，預設 ±15°，老闆 11-30）。
// 兩格空白＝不搜、照方案的角度；所以「固定」就是把兩格清空。
function searching() {
  return byId("cloud-tilt-low").value.trim() !== "" || byId("cloud-tilt-high").value.trim() !== "";
}
function drawAngle(cloud) {
  byId("cloud-angle-row").hidden = !cloud;
  const search = Boolean(cloud) && searching();
  byId("tilt-fixed").setAttribute("aria-pressed", String(Boolean(cloud) && !search));
  byId("tilt-search").setAttribute("aria-pressed", String(search));
  byId("cloud-angle-fields").hidden = !cloud || search;
  byId("cloud-tilt-fields").hidden = !search;
  // 顯示照搜尋那一格的講法（伺服器換算好的 cloud_tilt_deg），不是方案裡天雲本地的裸轉角。
  if (cloud && document.activeElement !== byId("cloud-angle")) byId("cloud-angle").value = number(window.searchFacts?.()?.cloud_tilt_deg ?? 0);
}
function setTiltMode(search) {
  const low = byId("cloud-tilt-low"), high = byId("cloud-tilt-high"), preset = window.searchFacts?.()?.cloud_tilt_default;
  if (search && !searching() && preset) { low.value = String(preset.low); high.value = String(preset.high); }
  if (!search) { low.value = ""; high.value = ""; }
  low.dispatchEvent(new Event("change"));
  render();
}
// 排著的天雲改動輪到時，排進來那一份已經沒有天雲（別的分頁拿掉了）：改不到，照失敗算、講出來（第 26 條）。
const CLOUD_GONE = "這份方案已經沒有天雲，這一下沒改到";
function editAngle() {
  const text = byId("cloud-angle").value.trim(), angle = Number(text);
  if (text === "") { render(); return; }  // 清空不是 0 度：照方案現在的角度填回
  if (!Number.isFinite(angle) || Math.abs(angle) >= 90) { say("傾角要在 −90° 到 90° 之間", true); return; }
  // 跟搜尋同一條換算（伺服器 cloud_tilt：正負照天雲朝向與聆聽方向、最高點留在原高），不直接寫裸值（Astra 審包三＋四第 5 條）。
  later(async () => {
    const base = await current();
    if (!cloudOf(base)) { render(); throw new Error(CLOUD_GONE); }
    await save((await call("/api/input-edit", "POST", {scheme: base, action: "cloud_tilt", value: String(angle)})).scheme);
  });
}

// 改的那一格照按下那一刻讀（排隊時前一次存完會把格子照存好的那份重填）；只寫這一格，其餘三格照伺服器現在那一份，
// 不拿畫面上可能是舊的值蓋回別的分頁剛存的（逐塊審主線第一步 #3：只改厚度，另一分頁剛存的寬度被蓋回舊值）。
const CLOUD_GAP = "下緣離天花要比厚度大（天雲上面不能穿過天花）";
function edit(event) {
  const id = event.target.id, value = Number(byId(id).value);
  const values = ["cloud-width", "cloud-depth", "cloud-thick", "cloud-gap"].map((field) => Number(byId(field).value));
  if (values.some((item) => !Number.isFinite(item) || item <= 0)) { say("天雲的四格都要填大於 0 的數字", true); return; }
  if (values[2] >= values[3]) { say(CLOUD_GAP, true); return; }
  later(async () => {
    const next = structuredClone(await current()), cloud = cloudOf(next), room = next.scene.room_m;
    if (!cloud) { render(); throw new Error(CLOUD_GONE); }
    const bottom = cloud.placement.bottom_center_m;
    const thick = id === "cloud-thick" ? value : cloud.height_m * 100;
    const gap = id === "cloud-gap" ? value : (room.Lz - bottom[2]) * 100;
    if (thick >= gap) { render(); throw new Error(CLOUD_GAP); }  // 照伺服器那一份另一格再核一次：別的分頁可能改過
    if (id === "cloud-width") cloud.width_m = value;
    if (id === "cloud-depth") cloud.depth_m = value;
    if (id === "cloud-thick") cloud.height_m = value / 100;
    if (id === "cloud-gap") bottom[2] = Number((room.Lz - value / 100).toFixed(4));
    await save(next);
  });
}

window.drawSearchCloud = render;  // 02 換了表單（帶入前一場、清空）時重畫天雲角度那兩排
window.addEventListener("DOMContentLoaded", () => {
  byId("cloud-on")?.addEventListener("click", () => setCloud(true));
  byId("cloud-off")?.addEventListener("click", () => setCloud(false));
  byId("tilt-fixed")?.addEventListener("click", () => setTiltMode(false));
  byId("tilt-search")?.addEventListener("click", () => setTiltMode(true));
  byId("cloud-angle")?.addEventListener("change", editAngle);
  for (const id of ["cloud-tilt-low", "cloud-tilt-high"]) byId(id)?.addEventListener("change", () => drawAngle(cloudOf(documentNow)));
  for (const button of document.querySelectorAll("#speaker-kind button")) button.addEventListener("click", () => pickKind(button.dataset.kind));
  for (const button of document.querySelectorAll("#speaker-mount button")) button.addEventListener("click", () => pickMount(button.dataset.mount));
  // 自訂模式那一顆不改方案，只換範圍（search_start.js 的 pickCustom）。
  for (const button of document.querySelectorAll("#posture button:not([data-posture=custom])")) button.addEventListener("click", () => pickPosture(button.dataset.posture));
  drawModes();
  for (const id of ["cloud-width", "cloud-depth", "cloud-thick", "cloud-gap"]) byId(id)?.addEventListener("change", edit);
});
})();
