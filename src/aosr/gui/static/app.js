/* 只收表單並畫伺服器給的座標；圖形運算只做 SVG 縮放。 */
let scheme;
let openedId = null;
// 開著那一份在伺服器上是哪一版（打開、存好時伺服器回的）：存回同一份時帶回去，別的分頁先存過就被擋（#1109 r1-3），不整份蓋掉。
let openedVersion = null;
let runId;
let timer;
let otherTimer;
let otherAsking = false;
// 上一次列在「另一筆」的計算代號：有一筆不在了（算完、停掉、失敗）就重讀結果清單（showOtherRuns）。
let otherSeen = new Set();
// 每次換主畫面跟的那筆（接回、改看、開算）就加一；等完回覆時號碼已經不是最新的，那一次就不排計時器（#796 審查）。
let followSeq = 0;
// 這一次開算之後表單有沒有被改過；改過的話算完不把連結掛在表單旁邊。
let runEdited = false;
let editRevision = 0, formEditRevision = 0;
window.noteFormEdit = () => { ++formEditRevision; };
// 最近一次圖面檢查沒過時伺服器寫的問題（已照印在訊息列）；自動存檔沒存成時頁底照講同一段。
let planProblems = "";
const compareChoice = {a: null, b: null};
// 「直接算一次」按下去、伺服器還沒開算的那一段（#2262）：幾處在送就是幾；頁底與頂列照它寫「送出中…」。
// 叫一次就算開始，回的那一支叫了就算結束（叫幾次都只算一次）。
let calcSending = 0;
function calcIsSending() {
  let open = true;
  ++calcSending;
  renderInputBars();
  return () => { if (open) { open = false; --calcSending; renderInputBars(); } };
}
// 顯示名稱表（伺服器 /api/labels 給）：喇叭用聲道代號查、座位用座位代號查；查不到就顯示代號本身。
let labels = {speakers: {}, listening_points: {}, speaker_setup: {}};
const $ = (id) => document.getElementById(id);
// 六面牆的名字：先用座標名，伺服器依喇叭與主位排出前後左右後換掉（#1134，useWallNames）；鍵與順序不變。
const wallNames = {floor: "地板", ceiling: "天花", x0: "x 起點牆", xL: "x 終點牆", y0: "y 起點牆", yL: "y 終點牆"};
// 不靠前牆的中性牆名：牆名預覽沒拿到時退回這一份（Astra 補審第九批 #1135 r1-1）。
const NEUTRAL_WALL_NAMES = Object.freeze({...wallNames});
const coordNames = {x: "x", y: "y", z: "z"};
// 新名字要是伺服器收得下的方案代號（跟伺服器同一個規則）：第一個字是英文字母或數字，後面英文字母、數字、_ 或 -。
// 伺服器仍會再檢查一次；這裡先擋，是為了用「新名字」這一列自己的字眼講，不讓中文名換到一句講「方案代號」的話。
const newNameShape = /^[A-Za-z0-9][A-Za-z0-9_-]*$/;
const newNameHint = "「新名字」只收英文字母、數字、底線（_）與連字號（-），第一個字要是英文字母或數字；中文、空格和其他符號都不收";
// 阻抗倍數每打一個字就問一次伺服器；回來的順序可能亂，只認最後問的那一次。
let multiplesAsked = 0;
let inputDefaults;
let inputValues = {};
let inputPreview = {furniture_items: [], furniture_controls: {}, mounts: []};
let inputPreviewScheme = null;
let formScheme = null;
let inputBusy = false;
let previewAsked = 0;
// 結果清單最近一次讀到的那幾列（新到舊）：第 1 段右卡結果那一行拿這一份找「這一份」最新算好的那一列（room_facts.js）。
let resultRows = [];
let resultsListed = false;  // 結果清單讀到過一次：之前 04 不寫「還沒有算過」（網址直接開 ?step=04 那一下清單還在路上）
// 開頁範本六面的固定阻抗：打開一份方案時，不是整面固定阻抗的那幾面改回固定阻抗就填這個（openScheme）。
let startupWallDefaults = {};

// 瀏覽器自己的錯是英文（連不上時「Failed to fetch」、回的不是 JSON 時「Unexpected token …」）：
// 換成白話，原文放在 cause，只進技術細節。伺服器自己寫的中文訊息照原樣往上交。
async function reply(pending) {
  let response;
  try { response = await pending; } catch (error) {
    throw new Error("連不上本機的網頁伺服器，請確認它還開著", {cause: error});
  }
  try { return {response, data: await response.json()}; } catch (error) {
    throw new Error(`伺服器的回覆讀不懂（狀態碼 ${response.status}）`, {cause: error});
  }
}
async function api(path, method = "GET", body, headers = {}) {
  const {response, data} = await reply(fetch(path, {method, headers: {"Content-Type": "application/json", ...headers},
    body: body === undefined ? undefined : JSON.stringify(body)}));
  if (!response.ok) throw new Error(data.error || problemLines(data.problems));
  return data;
}
function errorText(error) {
  return error instanceof Error ? error.message : String(error);
}
// 問題訊息由伺服器寫好：每條開頭是中文欄名、接白話；直達被擋每對一行，其餘同一句合併欄名；
// 這裡只照印，不自己對欄位路徑（原本的英文路徑在 paths，技術細節才用得到）。
function problemLines(problems) {
  return (problems || []).map((problem) => problem.text).join("\n");
}
// 公尺的格子按上下鍵一次走 0.1 m（KKT 12-01），直接打兩位小數照收；其他單位（阻抗、散射、層厚、實測表）照舊 any。
const METRE_FIELD = /^(room-L[xyz]|(speaker|receiver)-.+-[xyz]|cabinet-.+|furniture-.+_m|furniture-cloud-[xyz])$/s;  // s：代號裡有分行字也比得到
function numberField(id, label, value) {
  const wrap = document.createElement("label");
  wrap.textContent = label;
  const input = document.createElement("input");
  input.id = id; input.type = "number"; input.step = METRE_FIELD.test(id) ? "0.1" : "any";
  const shown = inputValues[id];
  input.value = shown?.value === value ? shown.text : value;
  input.dataset.originalValue = JSON.stringify(value);
  input.addEventListener("input", () => { delete input.dataset.originalValue; });
  wrap.append(input);
  return wrap;
}
function lookUp(table, key, fallback) {
  return key !== undefined && Object.hasOwn(table, key) ? table[key] : fallback;
}
function speakerName(speakerId) {
  const channel = scheme.channel_group.channels.find((item) => item.speaker_id === speakerId);
  return lookUp(labels.speakers, channel?.role, speakerId);
}
function pointName(receiverId) {
  return lookUp(labels.listening_points, receiverId, receiverId);
}
// 每列開頭：中文名，代號用小字放括號（座標格的編號仍用代號）；沒有中文名就只寫代號。
function rowTitle(name, shown) {
  const title = document.createElement("strong");
  title.textContent = shown;
  if (shown !== name) {
    const code = document.createElement("small");
    code.textContent = `（${name}）`;
    title.append(code);
  }
  return title;
}
function rows(target, entries, prefix, naming) {
  $(target).replaceChildren();
  for (const [name, point] of entries) {
    const row = document.createElement("div"); row.className = "row";
    row.append(rowTitle(name, naming(name)));
    for (const axis of Object.keys(coordNames)) {
      const primary = scheme.receiver_set.points.find((item) => item.role === "primary");
      const label = prefix === "receiver" && name === primary.receiver_id && axis === "z" ? "主位 z 座標（公尺）" : coordNames[axis];
      row.append(numberField(`${prefix}-${name}-${axis}`, label, point[axis]));
    }
    if (prefix === "speaker") {
      const note = document.createElement("span"); note.id = `height-${name}`;
      note.className = "height-problem notice"; note.setAttribute("aria-live", "polite");
      row.append(note);
    }
    $(target).append(row);
  }
}
function renderForm() {
  requireInputMatch();
  // 這一頁改不了的原件（座椅、轉了角度的桌子…）唯讀列在下面，存檔原樣保留；能改的在平面圖上點了就改，不另寫說明。
  const fixedCount = (scheme.furniture || []).filter(item => !inputPreview.furniture_items
    .find(entry => entry.furniture_id === item.furniture_id)?.editable).length;
  $("furniture-notice").hidden = fixedCount === 0;
  $("furniture-notice").textContent = fixedCount ? `${fixedCount} 件這裡改不了，照原樣留著` : "";
  renderSpeakerSetupNotice();
  $("save-id").value = scheme.scheme_id;
  $("source-model").value = scheme.source_model;
  $("room-fields").replaceChildren();
  for (const [key, label] of [["Lx", "長 Lx（公尺）"], ["Ly", "寬 Ly（公尺）"], ["Lz", "高 Lz（公尺）"]])
    $("room-fields").append(numberField(`room-${key}`, label, scheme.scene.room_m[key]));
  renderWalls();
  $("scattering").replaceChildren();
  for (const name of Object.keys(wallNames))
    $("scattering").append(numberField(`scatter-${name}`, `${wallNames[name]}散射`, scheme.scene.scattering_by_wall?.[name] ?? ""));
  $("use-scattering").checked = scheme.scene.scattering_by_wall !== null && scheme.scene.scattering_by_wall !== undefined;
  rows("speakers", Object.entries(scheme.speakers), "speaker", speakerName);
  rows("receivers", scheme.receiver_set.points.map((point) => [point.receiver_id,
       {x: point.position_m[0], y: point.position_m[1], z: point.position_m[2]}]), "receiver", pointName);
  renderInputSetup();
  roomFollowed = {...scheme.scene.room_m};
  seatFollowed = followedSeats(scheme, seatFollowed);
  formScheme = scheme;
  renderInputPreview();
  action(updateMultiples);
}
// 喇叭類型、擺法、代表模型與否的中文名（名稱表那一份）；表上缺任何一個就回 null，由呼叫的人整句換備用句。
// 「改喇叭與擺法」裡那句長提示與右卡喇叭那一行的短句（room_facts.js）共用這一份，不各查各的。
function speakerSetupNames(setup) {
  const names = labels.speaker_setup ?? {};
  const keys = [setup.kind, setup.mount, setup.representative ? "representative_model" : "actual_model"];
  return keys.every((key) => Object.hasOwn(names, key)) ? keys.map((key) => names[key]) : null;
}
function renderSpeakerSetupNotice() {
  const setup = scheme.speaker_setup;
  const notice = $("speaker-setup-notice");
  notice.hidden = !setup;
  notice.textContent = "";
  if (!setup) return;
  const names = speakerSetupNames(setup);
  if (!names) {
    // 名稱表沒載到：整句換備用句，不把英文代號逐格代進句型。
    notice.textContent = "這份方案設了喇叭類型與擺法（中文名沒載到）；按「改喇叭與擺法」修改，平面圖與側面圖照方案檔畫箱體。";
    return;
  }
  notice.textContent = `這份方案設了喇叭：${names[0]}、放${names[1]}（${names[2]}）；按「改喇叭與擺法」修改，平面圖與側面圖照方案檔畫箱體。`;
}
// 伺服器回的牆名跟現在不同才換（喇叭搬到靠另一面牆、開了別份方案）；回傳有沒有換，換了由呼叫的人重畫。
function useWallNames(names) {
  if (!names || Object.keys(wallNames).every((wall) => wallNames[wall] === names[wall])) return false;
  for (const wall of Object.keys(wallNames)) wallNames[wall] = names[wall] ?? wallNames[wall];
  return true;
}
// 牆面表單與立面圖重畫時每一格都換成新的。換名的回覆是晚到的（每打一個字問一次）：那時游標若在這兩區的某一格
// （剛點進去、正在打、在區內換格），換掉它，下一個按鍵就落到頁面本身、沒進任何一格（#1145：清空地板阻抗沒清到、
// 填回去沒填進去）。滑鼠按著的時候也一樣：在按下與放開之間重畫，按到的東西被換掉或挪了位置，那一下就沒按到
// （點標籤字焦點落空、窄視窗的按鈕往下移）。所以游標在區內、或滑鼠按著，就先記著不換；離開這兩區、放開滑鼠才換。
const wallAreas = "#walls, #elevation-panel";
let relabelLater = false;
let pressing = false;
function inWallAreas(node) {
  // 焦點離開到不能聚焦的地方（標籤字、空白處）時 relatedTarget 是 null。
  return node instanceof Element && node.closest(wallAreas) !== null;
}
function relabelWallsOnLeave(event) {
  // 在區內換格（Tab、滑鼠點另一格）不算離開：瀏覽器自己換焦點時，這裡跑的當下新的那一格還沒拿到焦點。
  if (relabelLater && !inWallAreas(event.relatedTarget)) relabelWalls();
}
// 改定一格自動檢查（#1265 單元 6）：滑鼠按著時（點別的鈕讓那一格失焦）先不發，放開、那一下點完才發——回來會清掉或重畫
// 平面圖、訊息列冒一行，版面在按下與放開之間跳了，那一下就沒按到。按的那一下自己問過平面圖（儲存、算），這一次就不必再問。
// 按的那一顆問過沒有，比同一把序號 planSeq（refreshPlan 開頭取號）。按的那一顆先鎖頁、等分區縮放才問的時候（設計洞 3），
// 延後的這一次照樣發，但它也先等同一次分區縮放，醒來時已經不是最新那一次（按的那一顆取了更新的號），不送就退出（refreshPlan）。
let autoCheckLater = false, autoCheckAsked = 0;
function autoCheck() {
  if (pressing) { if (!autoCheckLater) autoCheckAsked = planSeq; autoCheckLater = true; return; }
  const asked = autoCheckLater && autoCheckAsked !== planSeq;
  autoCheckLater = false;
  if (!asked) action(() => refreshPlan(undefined, true));
}
// 頁底兩顆（「照現況算一次」、zone_modes.js 的 sendToSearch）按下那一刻、任何 await 之前呼叫（第三趟複查發現 1、2）：
// 記下按的是哪一顆（stopAtCheck 回來時拿它比，使用者等待中把焦點移到別處就不捲、不搶焦點）；按下那一刻那一格失焦、延到放開的
// 那一次自動檢查（含重問限制）當場做掉，不等放開後那個 setTimeout——兩顆之後等到的判決才是按下那一刻的表單問的。
// flushed 是那一次檢查（沒有延後的就是已經好了的空等待）。
function bottomPressed() {
  const pressed = document.activeElement;
  let flushed = Promise.resolve();
  if (autoCheckLater) {
    autoCheckLater = false;
    flushed = action(() => refreshPlan(undefined, true));
  }
  return {pressed, flushed};
}
function relabelWallsAfterPress() {
  pressing = false;
  // 放開之後瀏覽器才發 click（點標籤字這時才把焦點交給那一格）：排到這一下點完，再看游標在不在區內。
  if (relabelLater) setTimeout(() => { if (relabelLater) relabelWalls(); }, 0);
  if (autoCheckLater) setTimeout(() => { if (autoCheckLater) autoCheck(); }, 0);
}
// 帶牆名的幾塊照新名字重畫：牆面表單（連立面圖）重畫自方案，散射那排只換欄名、不動已填的值。
// 重畫會清掉「約 ρc 的幾倍」那幾格、超限總述也是舊名字寫的：兩樣都重問一次（各自有序號丟掉晚到的舊回覆）。
function relabelWalls() {
  if (pressing || inWallAreas(document.activeElement)) { relabelLater = true; return; }
  relabelLater = false;
  renderWalls();
  for (const wall of Object.keys(wallNames)) {
    const input = $(`scatter-${wall}`);
    if (input) input.parentElement.firstChild.textContent = `${wallNames[wall]}散射`;
  }
  refreshZoneLimits();
  action(updateMultiples);
}
function useInputPreview(data) {
  inputPreview = data;
  inputValues = data.field_values;
  inputPreviewScheme = scheme;
  return useWallNames(data.wall_names);
}
function requireInputMatch(withForm = false) {
  if (inputPreviewScheme !== scheme || (withForm && formScheme !== scheme))
    throw new Error("方案與預覽尚未對齊，請稍後再試");
}
function furnitureByRole(role) {
  const entry = inputPreview.furniture_items.find((item) => item.editable && item.role === role);
  return entry ? (scheme.furniture || []).find((item) => item.furniture_id === entry.furniture_id) : undefined;
}
function chooseOptions(select, choices, names, current) {
  select.replaceChildren();
  for (const key of choices) {
    const option = document.createElement("option"); option.value = key;
    option.textContent = lookUp(names, key, "中文名沒載到"); select.append(option);
  }
  // 舊檔可能是放在本頁不能編輯的桌子上；顯示原擺法、不能新選，讀回不偷偷改原設定。
  if (current && !choices.includes(current)) {
    const option = document.createElement("option"); option.value = current; option.disabled = true;
    option.textContent = `${lookUp(names, current, "原擺法")}（原方案）`; select.append(option);
  }
  select.value = current;
}
// 每一件的數字格都畫著（收表單、圖上拖完寫回都靠它們），右欄只露圖上選中的那一件（furniture_edit.js 加 picked）。
function renderFurnitureFields(role, item) {
  const area = $(`furniture-${role}-fields`); area.hidden = !item; area.replaceChildren();
  if (!item) return;
  const fields = document.createElement("div"); fields.className = "fields"; area.append(fields);
  // 名字只留一兩個字（寬、深、前方…）：這一組全是公尺，單位不每格重寫。
  const short = (title) => title.replace("（公尺）", "");
  for (const key of ["width_m", "depth_m", "height_m"]) {
    let title = short(lookUp(labels.furniture_fields || {}, key, "尺寸"));
    if (key === "height_m" && role !== "sofa") title = "板厚";
    fields.append(numberField(`furniture-${role}-${key}`, title, item[key]));
  }
  const material = document.createElement("label"); material.textContent = "材質";
  const select = document.createElement("select"); select.id = `furniture-${role}-material`;
  chooseOptions(select, inputDefaults.materials[item.kind], labels.furniture_materials || {}, item.material);
  material.append(select); fields.append(material);
  const positions = document.createElement("div"); positions.className = "fields"; area.append(positions);
  if (role === "cloud") {
    for (const [index, axis] of Object.keys(coordNames).entries())
      positions.append(numberField(`furniture-${role}-${axis}`, axis === "z" ? "底面高" : axis, item.placement.bottom_center_m[index]));
    // 天雲的房間角度只收直角（圖上那顆小圓點一次轉 90 度，這一格是備用）。
    const turn = document.createElement("label"); turn.textContent = "角度";
    const angle = document.createElement("select"); angle.id = `furniture-${role}-yaw_deg`;
    for (const degrees of [0, 90, 180, 270]) {
      const option = document.createElement("option"); option.value = String(degrees); option.textContent = `${degrees}°`;
      angle.append(option);
    }
    angle.value = String(item.placement.yaw_deg); turn.append(angle); positions.append(turn);
  } else {
    // 跟著主位的家具也只寫房間座標（老闆 12-02：全站都用絕對座標）：存檔時照主位與面向換回前方、左方（collectInputSetup），
    // 所以 02 移主位時它照樣跟著人走。
    const at = inputPreview.coordinates?.[item.furniture_id];
    for (const [index, axis] of ["x", "y"].entries()) {
      const field = numberField(`furniture-${role}-${axis}`, axis, at ? roomText(at[index]) : "");
      const input = field.querySelector("input");
      input.step = "0.1"; input.dataset.shown = input.value;  // 跟其他公尺格一樣，方向鍵一次 0.1
      positions.append(field);
    }
    positions.append(numberField(`furniture-${role}-bottom_height_m`, "底面高", item.placement.bottom_height_m));
  }
}
// 房間座標的 x、y 格：dataset.shown 是最後一次「收下」的字（預覽寫上去的、或存檔時換算過的）；格子裡的字跟它不同，
// 就是人打了還沒收下的新位置（Astra 審 #1501：只靠游標在不在格子裡判斷，會把收下過的值再換一次、或把改回原值當成沒改）。
const roomText = (value) => String(Math.round(value * 1e4) / 1e4);
// 預覽回來：跟著主位那幾件的 x、y 照伺服器換算的那一份重寫（主位換了也對得上）；打了還沒收下的那一格不動。
// 定不出位置（例如面向定不出來）就清空，不留舊的數字假裝算好了。
function showFurnitureCoordinates(data) {
  for (const entry of data.furniture_items || []) {
    if (!entry.editable || entry.role === "cloud") continue;
    const at = data.coordinates?.[entry.furniture_id];
    for (const [index, axis] of ["x", "y"].entries()) {
      const input = $(`furniture-${entry.role}-${axis}`);
      if (!input || input.value !== input.dataset.shown) continue;
      const next = at ? roomText(at[index]) : "";
      // 正在打的那一格、或數目一樣只是寫法不同（打到「2.」「2.0」時伺服器換算回 2）：不改寫，改寫會吃掉小數點，
      // 再打一個 5 就成了 25 公尺（逐塊審主線第二步「網頁骨架與存檔」高 2，agy A1）。
      if (document.activeElement === input || (next !== "" && input.value !== "" && Number(input.value) === Number(next))) continue;
      input.value = input.dataset.shown = next;
    }
  }
}
// 主位與面向：面向＝兩喇叭中點相對主位、絕對值大的那一軸（同 reporting/scheme.py 的 project_facing），左方＝面向逆時針轉 90 度。
// 預設照表單這一份；01 搜出來那一間（room_search.js）拿它那一份來問，圖上拖的家具才換得回表單的座標。
function seatFrame(doc = scheme) {
  const ids = Object.fromEntries(doc.channel_group.channels.map(channel => [channel.role, channel.speaker_id]));
  const left = doc.speakers[ids.left], right = doc.speakers[ids.right];
  const seat = doc.receiver_set.points.find(point => point.role === "primary")?.position_m;
  if (!left || !right || !seat) return null;
  const dx = (left.x + right.x) / 2 - seat[0], dy = (left.y + right.y) / 2 - seat[1];
  if (![dx, dy, seat[0], seat[1]].every(Number.isFinite) || Math.abs(dx) === Math.abs(dy)) return null;
  const forward = Math.abs(dx) > Math.abs(dy) ? [Math.sign(dx), 0] : [0, Math.sign(dy)];
  return {seat, forward, left: [-forward[1], forward[0]]};
}
// 打過的房間座標換回跟著主位的前方、左方。只換打過的那一軸：另一軸照存的前方、左方在現在的主位算（主位剛挪、
// 預覽還沒回來時，格子裡另一軸還是舊位置）。沒打過、空著或定不出面向就不動原本的前方、左方。
// 清空過一軸、改定了（離開那一格）：前方、左方記成缺值，圖面檢查與存檔照「沒填」擋下，不准留著舊位置、畫面上另一軸卻是
// 新數字（逐塊審主線第二步「網頁骨架與存檔」高 2，Astra 2-07）。缺值前那一份記在 lastPlaced：填回來時沒打的那一軸照它算
// （預覽在缺值時給不出座標，會把沒打的那一格也清空）。還在那一格裡清空、重打（Ctrl+A 再打字）不算，照舊位置等打完。
const lastPlaced = new WeakMap();
function placeFromRoom(item, role) {
  const inputs = ["x", "y"].map(axis => $(`furniture-${role}-${axis}`)), placement = item.placement;
  const missing = !Number.isFinite(placement.forward_m) || !Number.isFinite(placement.left_m);
  const base = missing ? lastPlaced.get(item) : placement;
  const typed = inputs.map(input => input.value !== input.dataset.shown);
  if (!typed.some(Boolean) && !missing) return;
  const frame = seatFrame();
  if (!frame || !base) return;
  const {seat, forward, left} = frame;
  const target = [0, 1].map(i => typed[i] ? numericInput(inputs[i].id)
    : seat[i] + base.forward_m * forward[i] + base.left_m * left[i]);
  const blank = [0, 1].filter(i => typed[i] && !Number.isFinite(target[i]));
  if (blank.length) {
    if (blank.some(i => document.activeElement !== inputs[i])) {
      if (!missing) lastPlaced.set(item, {forward_m: placement.forward_m, left_m: placement.left_m});
      placement.forward_m = placement.left_m = null;
    }
    return;
  }
  if (!target.every(Number.isFinite)) return;
  const away = [target[0] - seat[0], target[1] - seat[1]];
  placement.forward_m = Math.round((away[0] * forward[0] + away[1] * forward[1]) * 1e9) / 1e9 + 0;
  placement.left_m = Math.round((away[0] * left[0] + away[1] * left[1]) * 1e9) / 1e9 + 0;
  for (const [i, input] of inputs.entries()) if (typed[i]) input.dataset.shown = input.value;  // 收下了
}
function renderInputSetup() {
  if (!inputDefaults) return;
  requireInputMatch();
  // 「＋ 家具」選單：每種一件，已經有了（或同代號是改不了的原件）就灰掉；要換茶几成書桌，先移除再放。
  const menu = $("add-furniture-menu"); menu.replaceChildren();
  for (const [role, kinds] of Object.entries(inputDefaults.roles)) {
    const item = furnitureByRole(role);
    for (const kind of kinds) {
      const button = document.createElement("button");
      button.type = "button"; button.setAttribute("role", "menuitem"); button.dataset.kind = kind;
      button.textContent = lookUp(labels.furniture_kinds || {}, kind, kind);
      button.disabled = Boolean(item) || !inputPreview.furniture_controls[role];
      menu.append(button);
    }
    renderFurnitureFields(role, item);
  }
  window.showFurniturePicked?.();
  const setup = scheme.speaker_setup;
  $("use-speaker-setup").checked = Boolean(setup);
  $("speaker-setup-fields").hidden = !setup;
  $("cabinet-fields").replaceChildren();
  if (!setup) return;
  chooseOptions($("speaker-kind"), Object.keys(inputDefaults.representative_speakers), labels.speaker_setup || {}, setup.kind);
  chooseOptions($("speaker-mount"), inputPreview.mounts, labels.speaker_setup || {}, setup.mount);
  $("representative").checked = setup.representative;
  $("representative-state").textContent = lookUp(labels.speaker_setup || {}, setup.representative ? "representative_model" : "actual_model", "中文名沒載到");
  for (const [key, value] of Object.entries(setup.cabinet)) {
    const field = numberField(`cabinet-${key}`, `${lookUp(labels.speaker_setup || {}, key, "箱體尺寸")}（公尺）`, value);
    field.querySelector("input").disabled = setup.representative;
    $("cabinet-fields").append(field);
  }
}
function numericInput(id) {
  const input = $(id);
  if (input.value !== "" && input.dataset.originalValue !== undefined)
    return JSON.parse(input.dataset.originalValue);
  return input.value.trim() === "" ? null : Number(input.value);
}
function collectInputSetup() {
  if (!inputDefaults) return;
  requireInputMatch(true);
  for (const entry of inputPreview.furniture_items) {
    if (!entry.editable) continue; // 沒有格子的原件照原樣帶，不能換成只剩表單三件。
    const role = entry.role;
    const item = (scheme.furniture || []).find((item) => item.furniture_id === entry.furniture_id);
    if (!item) continue;
    for (const key of ["width_m", "depth_m", "height_m"]) item[key] = numericInput(`furniture-${role}-${key}`);
    item.material = $(`furniture-${role}-material`).value;
    if (role === "cloud") {
      item.placement.bottom_center_m = Object.keys(coordNames).map((axis) => numericInput(`furniture-${role}-${axis}`));
      item.placement.yaw_deg = Number($(`furniture-${role}-yaw_deg`).value);
    } else {
      item.placement.bottom_height_m = numericInput(`furniture-${role}-bottom_height_m`);
      placeFromRoom(item, role);
    }
  }
  if (scheme.speaker_setup) for (const key of Object.keys(scheme.speaker_setup.cabinet))
    scheme.speaker_setup.cabinet[key] = numericInput(`cabinet-${key}`);
}
async function updateInputPreview() {
  if (inputBusy) return;
  await afterRoomResize();
  if (inputBusy) return;
  requireInputMatch(true);
  const asked = ++previewAsked;
  const sentScheme = scheme;
  const stale = () => asked !== previewAsked || sentScheme !== scheme || inputBusy;
  let data;
  try {
    data = await api("/api/input-preview", "POST", collect());
  } catch (error) {
    // 過期那一次的失敗不報：已經有更新的交接或預覽，舊錯誤蓋掉新訊息只會誤導（複查三）。
    if (stale()) return;
    document.querySelectorAll("[data-open-area]").forEach(node => { node.textContent = ""; });
    // 前牆是照這一次的喇叭位置現算的：沒拿到就不知道哪一面是前牆，欄位不准還掛著舊的「前牆」（換了位置可能已經是後牆，
    // 照字填的值會落到另一面）。退回中性牆名，下一次預覽成功再換回來（Astra 補審第九批 #1135 r1-1）。
    if (useWallNames(NEUTRAL_WALL_NAMES)) relabelWalls();
    throw error;
  }
  if (stale()) return;
  if (useInputPreview(data)) relabelWalls();
  renderInputPreview();
}
function renderInputPreview() {
  requireInputMatch();
  const data = inputPreview;
  document.querySelectorAll("[data-open-area]").forEach(node => { node.textContent = data.open_area_texts?.[node.id] || ""; });
  if (scheme.speaker_setup)
    chooseOptions($("speaker-mount"), data.mounts, labels.speaker_setup || {}, scheme.speaker_setup.mount);
  showFurnitureCoordinates(data);
  const list = $("readonly-furniture"); list.replaceChildren(); list.hidden = !data.readonly.length;
  for (const item of data.readonly) {
    const row = document.createElement("li"); row.textContent = item.text; list.append(row);
  }
  for (const name of Object.keys(scheme.speakers)) $( `height-${name}`).textContent = data.height_problems[name] || "";
  // 喇叭高度跟擺法推出值不同的提醒寫在「座標輸入」摺疊裡那一支的 z 旁邊（#1265）：擺法是在「改喇叭與擺法」改的，
  // 摺疊收著就看不到；有提醒就自己打開，不讓它藏著。
  if (Object.keys(scheme.speakers).some(name => data.height_problems[name])) $("coordinates-fold").open = true;
  $("stand-height-hint").textContent = data.stand_hint;
  // #753：建搜尋才查的三條擺放問題先在這裡提醒，不擋存檔；字由伺服器寫。
  const warnings = $("placement-warnings"); warnings.replaceChildren(); warnings.hidden = !data.placement_warnings.length;
  for (const text of data.placement_warnings) {
    const item = document.createElement("li"); item.textContent = text; warnings.append(item);
  }
  renderRoomFacts();
}
// held：呼叫的人已經用 holdInput 鎖著整頁（從範本開新的：存檔、重讀清單、打開一路鎖，審查第 4 條）；這裡不再上鎖、
// 也不在做完時解鎖，解鎖與解鎖後補問預覽交給那一道鎖。
async function changeInputScheme(load, held = false) {
  if (!held && inputBusy) return false;
  inputBusy = true;
  let failed = false;
  $("input-setup").setAttribute("aria-busy", "true");
  ++previewAsked;
  ++multiplesAsked;
  // 開檔、家具、快捷、喇叭設定與開機共用交接；等待時三樣都留在原版本。
  if (!held) document.querySelector("main").inert = true;
  try {
    // 自動存檔在路上（可能正把算過的那一份存成新名字）：等它做完再收表單，名字才不會一邊新一邊舊（審查 #1443 第 4 條）。
    while (autosaving) await autosaving;
    const resize = window.pendingRoomResize();
    if (resize) await resize;
    const loading = load();
    // 先收完現有格子，再把勾選與選單畫回原版本；候選值已在請求裡，成功才顯示。
    if (scheme) { renderInputSetup(); renderWalls(); }
    const nextScheme = await loading;
    const nextPreview = await api("/api/input-preview", "POST", nextScheme);
    // 這一段沒有等待點：方案、預覽與格子一起換，舊回覆已由序號作廢。
    // 上一份的限制判決對的是上一份方案：先標判決在路上再畫（#1265 單元 3 之二收尾追加設計洞；打開、換牆面材料、
    // 改構造預設、套實測阻抗這幾個呼叫的人換成功之後都接著 refreshPlan，一定會重問；打開時接回計算進度失敗也照問，第二趟 B3）。
    staleZoneLimits();
    planChecking();  // 平面圖判決也是上一份的：新的這份檢查回來之前不拿舊的指控它（審查 #1459 第 2 條）
    ++planSeq;  // 上一份還在路上的那一次作廢：它晚到（含斷線失敗）不准寫到這一份的頂條與訊息列（審查 #1459 第 1 條）
    scheme = nextScheme;
    useInputPreview(nextPreview);
    renderForm();
    return true;
  } catch (error) {
    if (scheme && formScheme === scheme) {
      renderInputSetup();
      renderWalls();
      renderInputPreview();
    }
    // 開頁那道門還關著（開頁途中、空畫面）：表單上那份是沒露出來的開機範本，不算「原方案」，不講「保留原方案」（#1265 單元 5c 第二趟）。
    const kept = !scheme ? "，請重新載入頁面" : "inputStart" in document.body.dataset ? "" : "，保留原方案";
    say(`方案與預覽換不過去${kept}：${errorText(error)}`, "notice");
    failed = true;
    return false;
  } finally {
    $("input-setup").removeAttribute("aria-busy");
    if (!held) {
      document.querySelector("main").inert = false;
      inputBusy = false;
      // 失敗時原方案的格子已收進去、等在路上的那次預覽也被作廢：解鎖後替目前這份補問一次，換算座標才不停在舊值。
      // 補問又失敗只換訊息列：「打開」「開一份新的」旁邊接著寫的「沒有打開…」「沒有開新的…」照留（#1188 第 8 條）。
      if (failed && scheme && formScheme === scheme) previewAfterUnlock();
    }
  }
}
// 「儲存」「另存新名字」「計算這個方案」跟換表單（打開、從範本開新的、編輯、切牆、換材料）共用同一道鎖（#1187）：
// 存到伺服器回覆之前整頁鎖住、換不了表單，換表單的時候也存不了。呼叫的人先看 inputBusy、自己講被擋的那一句。
// 「儲存」「另存新名字」的鎖只包到伺服器收下方案與做法為止；之後重讀幾份清單不鎖：訊息列已經寫「存好了」，下一下要按得到。
// 「計算」把重讀清單與開算也包在鎖裡；「開始最佳化材料」（zone_modes.js 的 sendToSearch）一路包到離開這一頁（#1188 第 5 條）。
// 鎖頁會讓游標離開原本那一格：解鎖後放回去（那一格還在、游標也沒被放到別處才放）。
// 鎖著的時候晚到的預覽一律作廢（updateInputPreview 的 stale）：解鎖後替目前這份補問一次。
const busyWords = "上一個動作還沒做完";
let refusedBeside = null;
async function holdInput(work) {
  inputBusy = true;
  refusedBeside = null;
  // 「03 材料」那一頁（#zone-page，zone_overview.js）不在 main 裡：一起鎖，存檔途中那一頁也點不了、套用不了。
  // 先鎖再等自動存檔：等的那一段畫面要是還點得到，那一頁的套用會自己拿旗子、做完又把它放掉（審查 #1443 第 1 條）。
  const main = document.querySelector("main"), page = $("zone-page"), focused = document.activeElement;
  main.inert = true; page.inert = true;
  // 做的事自己失敗（伺服器不收這一次存檔）：原因在這裡寫進訊息列——同一句，原本是丟出去給 action 寫，
  // 那會排在下面寫回被擋那一句之後、又把它清掉（#1188 第 7 條）。回 undefined：呼叫的人都當「沒做成」。
  try {
    // 自動存檔不拿這道鎖（存的時候照樣能打字）：拿鎖的動作先等它存完，兩邊不會同時寫同一份。
    while (autosaving) await autosaving;
    const resize = window.pendingRoomResize();
    if (resize) await resize;
    return await work();
  } catch (error) { say(errorText(error), "notice"); } finally {
    main.inert = false; page.inert = false;
    inputBusy = false;
    if (focused instanceof HTMLElement && focused.isConnected && document.activeElement === document.body)
      focused.focus({preventScroll: true});
    // 存檔途中被擋下的「打開」「開一份新的」：存檔自己的訊息會清掉旁邊的字，做完再寫回去，不讓那一下看起來像沒按到。
    if (refusedBeside) sayBeside(refusedBeside.note, refusedBeside.text, "notice");
    refusedBeside = null;
    if (scheme && formScheme === scheme) previewAfterUnlock();
  }
}
// 解鎖後補問的那一次預覽不是使用者按出來的：它失敗（表單有一格收不下）只換訊息列那一句，
// 按鈕旁邊剛寫的結果（沒有另存的原因、被擋下的那一句）照留（#1193）。旁邊的字在 say() 前一刻才抄：
// 等回覆的時候使用者自己清掉的就不寫回去。
async function previewAfterUnlock() {
  try { await updateInputPreview(); } catch (error) {
    const beside = ["open-note", "new-scheme-note"].map(note => [note, $(note).textContent, $(note).className]);
    say(errorText(error), "notice");
    for (const [note, text, kind] of beside) sayBeside(note, text, kind);
  }
}
function refuseWhileBusy(note, text) {
  refusedBeside = {note, text};
  sayBeside(note, text, "notice");
}
// 按下那一刻的方案與每一區做法各抄一份（這裡沒有等待點）；後面每個等待點都用這一份，不再讀畫面。
// samePage：回覆回來時畫面還是不是按下時那一份（鎖著的時候一定是；它是鎖漏掉時的第二道，不是則不動畫面上的名字）。
function pressedCopy(designName) {
  const live = scheme, generation = zoneDesignGeneration;
  const revision = editRevision;
  const taken = structuredClone(collect());
  return {document: taken, design: prepareZoneDesignSave(designName ?? taken.scheme_id),
          sameEdits: () => revision === editRevision,
          samePage: () => scheme === live && generation === zoneDesignGeneration};
}
async function editInput(actionName, value, wall, held = false) {
  if (!await changeInputScheme(async () => {
    const data = await api("/api/input-edit", "POST", {scheme: wall ? wallDocument() : collect(), action: actionName, value, ...(wall ? {wall} : {})});
    return data.scheme;
  }, held)) return false;
  markStale();
  await refreshPlan();
  return true;
}
// 房間尺寸改定時（room_range.js 的 committed）先發 input（這兩支聽它）、緊接著發 change（elevation.js 的 resizeRoom 才開始縮分區）：
// 先讓那一下發完，分區還在縮就等縮完再問。拿新房間配舊分區去問，回來一句過時的「座標超出牆面範圍」寫進訊息列，縮完那一次
// 問好了也不會把它擦掉（KKT 12-01 截圖頁底那一行）。
async function afterRoomResize() {
  await null;
  const resize = window.pendingRoomResize?.();
  if (resize) { try { await resize; } catch { /* 縮放自己講失敗 */ } }
}
async function updateMultiples() {
  const asked = ++multiplesAsked;
  await afterRoomResize();
  if (asked !== multiplesAsked) return;
  const walls = formWalls().filter(name => wallMaterial(name).kind === "constant_impedance" && !measuredDrafts[name]);
  const sent = Object.fromEntries(walls.map((name) => [name, $(`wall-${name}`).value]));
  const checked = await api("/api/validate", "POST", collect());
  if (asked !== multiplesAsked) return;
  // 表單有格子空著或填錯時伺服器一格倍數都不給：數字沒改過的牆留著上一次的倍數（仍是那個數字的倍數），
  // 改過或清空的那一格把旁邊的字清掉，不留舊的「約 ρc 的幾倍」配一格空的或新的數字。
  for (const name of walls) {
    const shown = $(`multiple-${name}`);
    const label = checked.impedance_labels[name];
    if (label !== undefined) { shown.textContent = label; shown.dataset.value = sent[name]; }
    else if (shown.dataset.value !== sent[name]) shown.textContent = "";
  }
}
// 訊息列：成功（存好了、檢查通過、算完了）用 .ok，警示與錯誤用 .notice；兩種都是內文字級。
// 訊息列換了新的一句，「打開」「開一份新的」與「另存新名字」旁邊上一次的結果就過時了，一起清掉。
// 改了就自動檢查那一次（refreshPlan 的 auto，#1265 單元 6）寫訊息列時 besides 是 false：那是離開一格順手做的，不是按了哪一顆，
// 按鈕旁邊那幾句（沒打開的原因、沒另存、沒開新的）與存檔那一句照留，要等下一次按鈕自己的回話才換。
// 訊息列寫過幾次（平面圖檢查要知道自己出發之後有沒有別的回話寫進來：自動那一次整句不寫，其餘不寫「檢查通過」）。
let saidCount = 0;
function say(text, kind, besides = true) {
  saidCount += 1;
  // 同一句已經寫在底列那一行（平面圖檢查先回、預覽晚回同一條原因）：照舊藏著，不顯示第二次（審查 #1459 第 4 條）。
  if ($("messages").textContent !== text || $("messages").dataset.echo !== "check") delete $("messages").dataset.echo;
  // 底列那一行已經寫著同幾條平面圖問題（預覽晚回、串法不同也算）：一樣藏著（審查 #1459 第 2 條）。
  if (samePlanProblems(text)) $("messages").dataset.echo = "check";
  $("messages").textContent = text;
  $("messages").className = kind;
  // 「03 材料」那一頁開著時這一列是藏起來的：警示照抄一份到那一頁（zone_overview.js）。
  window.zonePageSay?.(text, kind);
  // 結果抽屜開著時訊息列被遮住：封存、搬回、刪除的回話照抄一份到抽屜上方（#1265 單元 4）。
  // 「檢查通過」是 01、03 的事，不抄（#2089：04 只講結果，也不拿它蓋掉剛才那一句回話）。
  if (!$("results-drawer").hidden && text !== "檢查通過") { $("results-note").textContent = text; $("results-note").className = kind; }
  if (besides) for (const note of ["open-note", "new-scheme-note"]) sayBeside(note, "", "");
}
// 「打開」與「另存新名字」在頁面最上面，底下的訊息列從那裡看不到：它們的結果（沒打開的原因、空名字、
// 檢查沒過、撞名、存好了）寫在按鈕旁邊，用那一列自己的字眼。
function sayBeside(note, text, kind) {
  const node = $(note);
  if (!node) return;
  node.textContent = text;
  node.className = kind;
}
// 每一區的做法存好了（zone_modes.js 的 zoneDesignWritten 叫）：複製這一間、存檔時做法沒存成，之後自動存檔在背景補存好了，訊息列與
// 「打開」旁邊那一行還寫著「每一區的做法沒存成」就拿掉，不讓存好之後還說沒存成（審查 #1456 第 3 條複查）；已經換成別句的不動。
const DESIGN_UNSAVED = "每一區的做法沒存成";
function dropDesignUnsaved() {
  if ($("open-note")?.textContent.includes(DESIGN_UNSAVED)) sayBeside("open-note", "", "");
  if ($("messages").textContent.includes(DESIGN_UNSAVED)) say("", "", false);
}
// 改房間尺寸，喇叭與聆聽點跟著走（老闆 11-26「一看房間就跑出去」）：長、寬照比例移（原本在房間裡的改完還在裡面、
// 相對位置不變；原本就在房外的不動）；高度不跟著比例（耳朵、喇叭高度跟天花板無關），只有新高度放不下時才照比例降。
// 主位周圍那幾個點是量主位附近的，間距不縮：跟著主位平移。比的是上一次收下的尺寸（roomFollowed），空白或打錯不算，改對時從上一次的算。
let roomFollowed = null;
function followRoomResize(event) {
  const key = event.target?.id?.match(/^room-(L[xyz])$/)?.[1];
  if (!key || !roomFollowed) return;
  const before = roomFollowed[key], after = numericInput(event.target.id);
  if (!(Number.isFinite(after) && after > 0) || !(before > 0) || after === before) return;
  roomFollowed[key] = after;
  const axis = {Lx: "x", Ly: "y", Lz: "z"}[key];
  // 格子顯示到公釐，存的是沒四捨五入的值（同伺服器排過位數的格子：dataset.originalValue），縮了再放回去不會一路差下去。
  const exact = value => Math.round(value * 1e9) / 1e9;
  // 原本就在舊房間外面的點不動：常見的是先把喇叭搬到外面、再把房間放大到裝得下它。
  const moved = value => value < 0 || value > before ? value : axis !== "z" || value > after ? exact(value * after / before) : value;
  const set = (id, value) => {
    const input = $(id);
    input.value = String(Math.round(value * 1000) / 1000);
    input.dataset.originalValue = JSON.stringify(value);
  };
  for (const name of Object.keys(scheme.speakers)) {
    const id = `speaker-${name}-${axis}`, value = numericInput(id);
    if (Number.isFinite(value)) set(id, moved(value));
  }
  const points = scheme.receiver_set.points;
  const primary = points.find(point => point.role === "primary");
  const primaryId = primary ? `receiver-${primary.receiver_id}-${axis}` : null;
  const primaryBefore = primaryId ? numericInput(primaryId) : null;
  const shift = Number.isFinite(primaryBefore) ? moved(primaryBefore) - primaryBefore : 0;
  for (const point of points) {
    const id = `receiver-${point.receiver_id}-${axis}`, value = numericInput(id);
    if (!Number.isFinite(value)) continue;
    // 周圍點平移後跑出新房間（例：主位放得下不動、上方那一點高過新天花板）就收到牆面上：01 看不到座位格子（老闆 12-01：座位在 02 設），
    // 留在外面存檔會被擋、也沒地方改（Astra 審 01 只放空間第 2 條）。原本就在舊房間外面的照樣不動。
    const kept = (next) => value < 0 || value > before ? next : Math.min(Math.max(next, 0), after);
    set(id, point.role === "surrounding" ? kept(exact(value + shift)) : moved(value));
  }
  if (seatFollowed) seatFollowed = followedSeats(fieldSeats(), seatFollowed);
  // 程式自己挪的格子不發 input：改動號碼在這裡加一，自動存檔才會把挪過的喇叭與座位一起存（審查 #1443 第 3 條）。
  ++editRevision; ++formEditRevision; runEdited = true;
}
// 改主位，周圍那幾個點跟著主位平移（審查 66a84c20：主位單獨改過 x，六點留在舊位置、離主位 1.6 公尺，聆聽區量的是茶几旁邊）。
// 周圍點是量「主位附近」的，間距不變；其他座位不動。記的是上一次收下的主位與每個周圍點對主位的位移（seatFollowed）：
// 主位改定時周圍點＝新主位＋位移（不一路加減，打錯一個極大值再改回來，位移照舊）；單獨改一個周圍點只改那一點、更新它的位移；
// 空白或打錯不算，重畫表單時那一格照上一次收下的（審查 #1391 第 1、3、4 條）。
let seatFollowed = null;
function fieldSeats() {
  return {receiver_set: {points: scheme.receiver_set.points.map(point => ({...point, position_m: Object.keys(coordNames)
    .map(axis => numericInput(`receiver-${point.receiver_id}-${axis}`))}))}};
}
function followedSeats(source, previous) {
  const primary = source.receiver_set.points.find(point => point.role === "primary");
  if (!primary) return null;
  const known = (value, old) => Number.isFinite(value) ? value : old ?? null;
  const axes = Object.keys(coordNames);
  const main = Object.fromEntries(axes.map((axis, index) => [axis, known(primary.position_m[index], previous?.primary[axis])]));
  const offsets = {};
  for (const point of source.receiver_set.points) {
    if (point.role !== "surrounding") continue;
    const old = previous?.offsets[point.receiver_id];
    offsets[point.receiver_id] = Object.fromEntries(axes.map((axis, index) => [axis,
      Number.isFinite(point.position_m[index]) && Number.isFinite(main[axis]) ? point.position_m[index] - main[axis] : old?.[axis] ?? null]));
  }
  return {primary: main, offsets};
}
function followPrimaryMove(event) {
  if (!seatFollowed) return;
  const id = event.target?.id ?? "";
  const point = scheme.receiver_set.points.find(item => id.startsWith(`receiver-${item.receiver_id}-`)
    && Object.hasOwn(coordNames, id.slice(`receiver-${item.receiver_id}-`.length)));
  if (!point) return;
  const axis = id.slice(`receiver-${point.receiver_id}-`.length), value = numericInput(id);
  if (!Number.isFinite(value)) return;
  if (point.role === "surrounding") {
    const main = seatFollowed.primary[axis], offsets = seatFollowed.offsets[point.receiver_id];
    if (offsets && Number.isFinite(main)) offsets[axis] = value - main;
    return;
  }
  if (point.role !== "primary" || value === seatFollowed.primary[axis]) return;
  seatFollowed.primary[axis] = value;
  for (const [name, offsets] of Object.entries(seatFollowed.offsets)) {
    if (!Number.isFinite(offsets[axis])) continue;
    const moved = value + offsets[axis], input = $(`receiver-${name}-${axis}`);
    input.value = String(Math.round(moved * 1000) / 1000);
    input.dataset.originalValue = JSON.stringify(moved);
  }
  ++editRevision; ++formEditRevision; runEdited = true;  // 同 followRoomResize：周圍點是程式挪的，自動存檔要再存一次
  // 主位那一格的 input 已先問過右欄摘要，問的是周圍點還在舊位置的那一份：挪好之後再問一次（審查 #1391 第 2 條）。
  action(updateInputPreview);
}
function collect() {
  requireInputMatch(true);
  scheme.scheme_id = $("save-id").value;
  scheme.source_model = $("source-model").value;
  const numeric = numericInput;
  for (const key of Object.keys(scheme.scene.room_m)) scheme.scene.room_m[key] = numeric(`room-${key}`);
  collectWallMaterials();
  scheme.scene.scattering_by_wall = $("use-scattering").checked ? Object.fromEntries(
    Object.keys(wallNames).map((name) => [name, numeric(`scatter-${name}`)])) : null;
  for (const [name, point] of Object.entries(scheme.speakers))
    for (const axis of Object.keys(coordNames)) point[axis] = numeric(`speaker-${name}-${axis}`);
  for (const receiver of scheme.receiver_set.points)
    receiver.position_m = Object.keys(coordNames).map((axis) => numeric(`receiver-${receiver.receiver_id}-${axis}`));
  collectInputSetup();
  return scheme;
}
// 自動存檔（老闆 11-30 點頭的「存檔與方案 · 簡化」）：頁面上沒有「儲存」「另存新名字」，改了就自己存。
// 每 AUTOSAVE_MS 看一次：已經開好一份方案、有改動、沒有別的動作拿著鎖，就存。存之前一樣先過平面圖檢查，沒過不存，
// 頁底寫「改好就自動存」，下一次再試。算過或正在算的那一份留著比較：改動存成下一個沒用過的名字（study → study-2）。
// 不鎖頁：存的時候照樣能打字、能點；拿鎖的動作（holdInput）先等這一次存完。間隔是隨手定的，沒有量測依據。
const AUTOSAVE_MS = 1000;
let autosaving = null, autosavedAt = null, autosaveStuck = "", stuckAt = null;
// 伺服器說「這一頁的是舊版、沒存」那一句的開頭（file_version.py 的 STALE_WORDS），改字要兩邊一起改。
const STALE_MARK = "在別的分頁（或別的動作）改過並存檔了";
// 沒存成之後不每一秒重試（訊息列、頂條會一直閃）：等表單、分區、鎖住與否有一樣換了才再試。
function autosaveMark() {
  return [editRevision, zoneDesignGeneration, window.zoneEditMark?.() ?? 0, openedId,
          finishedNames.has(openedId), Boolean(formRunning())].join("|");
}
function autosaveTarget() {
  return formRunning() || finishedNames.has(openedId) ? nextFreeName(openedId) : null;
}
// study → study-2 → study-3：清單上有的、算過的都跳過。撞到封存區留著的名字（伺服器回 409）由 runAutosave 換下一個再試。
// 名字最長 200 字（伺服器的上限）：加了尾碼超過就把前面截短；尾碼大到加一不會變（超過安全整數）就從 2 重數。
// 往下找的路上走到安全整數的盡頭也一樣從 2 重數：不然加一停在同一個數，一直查同一個名字、整頁卡死（審查 #1443 第 8 條、#1456 第 7 條）。
function nextFreeName(name, skip = new Set()) {
  const [, base, number] = name.match(/^(.*?)(?:-(\d+))?$/);
  const start = Number(number ?? 1) + 1;
  for (let n = Number.isSafeInteger(start) ? start : 2; ; n = Number.isSafeInteger(n + 1) ? n + 1 : 2) {
    const tail = `-${n}`, next = base.slice(0, 200 - tail.length) + tail;
    if (!schemeNames.includes(next) && !finishedNames.has(next) && !skip.has(next)) return next;
  }
}
// leaving：換方案、開新的之前那一次（flushAutosave）。「開一份新的」做到一半（newSchemePending）時只有它存得了。
// 正在打的那一格還沒改定（沒離開、沒按 Enter）就先不存：房間尺寸打到一半，分區、喇叭還沒跟著改，存了圖面檢查必定不過、
// 訊息列閃一句「外框必須正好蓋滿整面」。改定之後（change）下一秒再存；改尺寸的分區縮放還在路上也等它。離開前那一次照存。
// 房間本身那三格（#room-fields）藏著、沒人打字：它的 input 是範圍那兩格（room_range.js）替它發的，打字的還是範圍那一格。
let typingIn = null;
document.addEventListener("input", event => {
  if (event.target.closest?.("#room-fields")) return;
  if (event.target.matches?.("input[type=number], input[type=text], input:not([type]), textarea")) typingIn = event.target;
}, true);
for (const name of ["change", "focusout"]) document.addEventListener(name, event => { if (event.target === typingIn) typingIn = null; }, true);
function stillTyping() { return Boolean(typingIn && typingIn.isConnected && document.activeElement === typingIn); }
// deleting：按了刪掉開著的那一份、確認還沒答完（archiveScheme）。這段不存：存了會用原名或新名字把要刪的改動又存一份（審查 #1456 第 1 條）。
// 記的是按下那一次自己的記號、由那一次自己放（審查 #1456 第 5 條）：同時只准一個，第二下照忙碌擋下，不碰第一下的停存。
let deleting = null;
// 重新整理、關分頁、網址列換頁走不到頁內連結那一問（home.js 的 guardLeave）：還有沒存好的（游標還停在改好的那一格、
// 每秒那一次照上面先不存；剛改定還沒輪到存；存不進去；正在存），瀏覽器先問一句；問的同時開離開前那一次存檔，
// 按「留下」時已經在存（逐塊審主線第二步「網頁骨架與存檔」高 1，Astra 2-01）。
// 離開沒成、或按「上一頁」把這一頁原樣搬回來：照常再問。
window.addEventListener("pageshow", () => { window.leavingAsked = false; });
// 頁內連結那一問已經答過（存好了、或選了「不存走」）：home.js 設 leavingAsked，這裡不再問第二次。
window.addEventListener("beforeunload", event => {
  if (window.leavingAsked || (!autosaving && !autosaveWanted(true) && !draftsPending())) return;
  if (!autosaving && autosaveWanted(true)) runAutosave(true);
  event.preventDefault();
  event.returnValue = true;
});
function autosaveWanted(leaving) {
  return Boolean(scheme && openedId !== null && !inputBusy && !deleting && (leaving || !newSchemePending) && formHasEdits()
    && (leaving || (!stillTyping() && !window.pendingRoomResize?.() && !window.cornerResizeInFlight?.())));
}
async function runAutosave(leaving = false) {
  if (autosaving) return autosaving;
  if (!autosaveWanted(leaving) || (autosaveStuck && stuckAt === autosaveMark())) return null;
  autosaving = (async () => {
    const stuckBefore = autosaveStuck, mark = autosaveMark();
    try {
      const resize = window.pendingRoomResize?.();
      if (resize) await resize;
      const cut = window.pendingMirrorCut();
      if (cut) await cut;
      const from = openedId, skip = new Set();
      let target = autosaveTarget(), stored;
      for (let tries = 0; ; tries += 1) {
        try {
          stored = target ? await storeSchemeAs(target, true) : await storeScheme(true);
          break;
        } catch (error) {
          if (!target || tries >= 20 || !/已經有叫/.test(errorText(error))) throw error;
          skip.add(target); target = nextFreeName(from, skip);
        }
      }
      // 沒過的是抄下來那一份；那之後表單又改過（autosavePlanCheck 沒再問，planProblems 可能是更早那一次的原因）：
      // 不記「沒存成」、不寫舊原因，下一秒照現在這一份再試（審查 #1495 第 1 條）。
      if (!stored && autosaveMark() !== mark) return;
      if (!stored) { autosaveStuck = planProblems || "圖面檢查沒過"; stuckAt = mark; return; }
      // 方案存好、每一區的做法沒存成（storeScheme 已經在訊息列講了原因）：照「沒存成」算，不每秒重送。
      autosaveStuck = zoneDesignSaved ? "" : $("messages").textContent || "每一區的做法沒存成";
      if (autosaveStuck) {
        stuckAt = mark;
        // 做法被擋常常是別的分頁剛開算、這一份凍結了：重讀結果清單與正在算的那幾筆，下一秒就換新名字存
        // （算完的看結果清單、還在算的看 activeRuns，兩樣都進 autosaveMark；審查 #1443 複查）。
        try { await loadResultList(); } catch { /* 讀不到就等下一個改動再試 */ }
        try { activeRuns = (await api("/api/runs")).running; } catch { /* 同上 */ }
        return;
      }
      autosavedAt = new Date();
      if (target) say(`「${from}」算過了，留著比較；改的存成新的一份「${target}」`, "ok");
      // 存好之後重讀清單：讀不到只是選單晚一點更新，方案已經存好，不能說成「沒自動存成」（審查 #1443）。
      try { await loadSchemeList(); refreshHome(); } catch { /* 下一次存檔或換頁再讀 */ }
      try { await loadResultList(); } catch { /* 清單讀不到只是選單少一句，方案已經存好 */ }
    } catch (error) {
      autosaveStuck = errorText(error); stuckAt = mark;
      say(`沒自動存成：${autosaveStuck}`, "notice");
      // 被拒常常是剛算完、名字鎖住了：重讀結果清單，鎖住那一格換了就會換新名字再試一次。
      // 做法跟方案一起送之後（#1468 A-4），別的分頁剛開算、做法凍結也走這裡：正在算的那幾筆一起重讀（以前做法那一支被擋時才讀）。
      try { await loadResultList(); } catch { /* 讀不到就等下一個改動再試 */ }
      try { activeRuns = (await api("/api/runs")).running; } catch { /* 同上 */ }
    } finally {
      autosaving = null;
      renderInputBars();
      // zone_overview.js 包在自己的函式裡，這裡讀不到它的變數：由它自己看那一頁開著才重畫（審查 #1443）。
      if (stuckBefore !== autosaveStuck) window.zoneUnsavedLineChanged?.();
    }
  })();
  return autosaving;
}
// 離開這一頁、換方案之前（home.js 的 canLeaveForm），還有沒存的就先存一次；正在存的那一次也等它做完。
// 存的路上又打了字（快照已經拍了）：再存一輪，最多三輪；存不進去（同一份沒再改）就停，交給離開前那一問（審查 #1443）。
// 明確要離開：之前沒存成、之後沒再改的那一份，第一輪照樣再試一次（伺服器可能已經恢復；審查 #1443 第 6 條）。
// 只破例這一次：再試還是沒存成就照停，背景那一秒照舊不重送同一份。
async function flushAutosave() {
  for (let round = 0; round < 3; round += 1) {
    while (autosaving) await autosaving;
    const stuck = autosaveStuck && stuckAt === autosaveMark();
    if (!autosaveWanted(true) || (stuck && round > 0)) return;
    if (stuck) stuckAt = null;
    await runAutosave(true);
  }
}
window.flushAutosave = flushAutosave;
window.autosaveStuck = () => autosaveStuck;
// 存好之後開著的換成另一個名字（自動存檔把算過的那一份存成下一個名字）：網址的 ?scheme=／?zones= 還指著原本那一份，
// 重新整理就開回它、剛改的那一份像不見了（逐塊審主線第五步 5a M3 另一半）。改成這一份，不多一筆瀏覽紀錄；網址沒帶名字的不加。
function linkFollowsOpened(name) {
  const link = new URL(location.href);
  if (![link.searchParams.get("scheme"), link.searchParams.get("zones")].some(asked => asked && asked !== name)) return;
  link.searchParams.delete("zones");
  link.searchParams.set("scheme", name);
  history.replaceState(history.state, "", link);
}
// 存方案與每一區做法（呼叫的人已經拿著鎖）；存成回方案代號與伺服器那一句，圖面檢查沒過回 null。
// quiet 是自動存檔那一次：平面圖檢查照自動檢查的規矩寫訊息列，存好了不另外講（頁底那一格寫時間）。
function usableVersion(version) {
  return typeof version === "string" && version.trim() !== "" ? version.trim() : null;
}
async function storeScheme(quiet = false) {
  const taken = pressedCopy();
  const document = taken.document;
  const headers = openedId === null || openedId !== document.scheme_id ? {"If-None-Match": "*"} : openedVersion ? {"If-Match": openedVersion} : {};
  // 圖面檢查連不上也算沒過（#1265 單元 6 第二趟發現 4）：原因寫進訊息列，一樣回 null。
  let passed;
  try { passed = quiet ? await autosavePlanCheck(taken) : await refreshPlan(document, false, taken.design.payload()); } catch (error) { say(errorText(error), "notice"); return null; }
  if (!passed) return null;
  // 每一區的做法跟著方案一起送（#1468 A-4）：伺服器同一把鎖裡兩份都核過才一起寫，一邊被拒兩邊都不寫（丟錯，跟方案被拒一樣）；
  // 中間被別頁刪掉不會留下新方案配舊做法，方案被刪就照「這一頁的是舊版」那條路走（複製這一間）。
  const zone = taken.design.payload();
  const saved = await api(`/api/schemes/${encodeURIComponent(document.scheme_id)}`, "PUT",
    zone ? {...document, zone_design: zone} : document, headers);
  const version = usableVersion(saved.version);
  if (taken.samePage()) {
    // 存檔回覆沒帶可用版號時不准把頁面版號清成 null（否則原頁再按一次計算會省略 If-Match 蓋掉別頁存檔）；
    // 同名原本有版號就保留原值，新建原本沒版號就記成一定對不上的 "unknown"，下一次仍帶 If-Match 被 409 擋下。
    const sameOpened = openedId === document.scheme_id;
    openedId = document.scheme_id;
    openedVersion = version ?? (sameOpened && openedVersion ? openedVersion : "unknown");
    linkFollowsOpened(openedId);
    // 按下去的存檔（計算、開始最佳化材料）存好了：「清掉這一面的切法」的復原只到下一個改動之前（#1265 單元 3 審查真錯 3）。
    // 自動存檔不收：清掉之後一秒內就存了，復原那一句要留到下一個改動（復原了再自動存一次就好）。
    if (!quiet) window.forgetClearUndo();
  }
  await window.doorSwings?.sync(document.scheme_id);  // 開門方向（#1830）跟著這一份的名字寫進側檔；沒改過就不寫
  if (!quiet) say(saved.message, "ok");
  // 每一區的做法跟著方案存（#1105）：換上版本、清標記。只有做法讀不到、這次沒送的那一種會丟錯：方案已經存好，照講、不算存檔失敗。
  try {
    taken.design.finish(saved);
    if (taken.samePage() && taken.sameEdits()) { runEdited = false; dirtyField = ""; }
  } catch (error) {
    say(`${saved.message}；每一區的做法沒存成：${errorText(error)}`, "notice");
  }
  renderInputBars();
  return {id: document.scheme_id, message: saved.message, version};
}
// 頁底兩顆（「照現況算一次」、zone_modes.js 的「最佳化材料 ›」）共用（第二趟發現 4）：鎖著存檔，存成了做
// after(stored, before 拿到的東西)；存之前平面圖沒過（含連不上：storeScheme 回 null）就在鎖放開之後停在平面圖問題上
// （check_state.js 的 stopAtCheck）。兩顆不各自判；別的失敗（存檔被拒、做的事丟錯）holdInput 已經寫進訊息列，回 undefined。
const PLAN_STOPPED = Symbol("平面圖擋下");
async function storeThen(press, after, before = () => null) {
  const out = await holdInput(async () => {
    const context = before();
    const stored = await storeScheme();
    return stored === null ? PLAN_STOPPED : after(stored, context);
  });
  if (out !== PLAN_STOPPED) return out;
  await stopAtCheck("plan", press.pressed);
  return undefined;
}
// 存好之後重讀方案清單與結果清單（不鎖頁）。late：呼叫的人只等到上限就往下走（zone_modes.js 的 refreshedOrLate）；
// late.passed 之後才失敗的不寫訊息列，那時畫面上已經是往下走之後的那一句（審查 L5）。
async function refreshAfterSave(message, late = null) {
  await loadSchemeList();
  // #755：同名方案改過，清單與封存區那幾筆要馬上標「改之前的方案算的」，不等重新整理。
  // 清單讀不到不算存檔失敗：方案已經存好，後面的「計算」照樣要開。
  try { await loadResultList(); } catch (error) {
    if (!late?.passed) say(`${message}；結果清單更新不了：${errorText(error)}`, "notice");
  }
}
async function loadSchemeList() {
  const data = await api("/api/schemes");
  schemeNames = data.schemes;
  savedTimes = data.saved_at || {};
  // 使用者正要點選單時，晚到的清單不能把焦點所在的按鈕換掉；下次展開就畫新清單。
  if ($("scheme-menu").hidden || !$("home-schemes").querySelector("[data-scheme]")) drawSchemeMenu();
  // 右卡「改造前」那一格的選單列的是方案清單：清單晚到也要換上。
  renderRoomEditors();
}
// 回有沒有真的打開，讓帶名字的連結知道是否繼續進入分區頁。held 見 changeInputScheme：拿著鎖的呼叫的人（從範本開新的、
// 空畫面搬回）不會走被鎖擋下那一支，沒打開時原因就是 changeInputScheme 剛寫進訊息列的那一句，回來之前沒有等待點。
// quiet：沒打開時不寫「打開」旁邊（開頁那一串 openStartScheme：門還關著，原因收起來、開好一份之後一次寫，5c 第二趟審查第 1 條）。
async function openScheme(name, held = false, quiet = false) {
  if (!name) return false;
  if (!held && inputBusy) {
    refuseWhileBusy("open-note", `${busyWords}，沒有打開「${name}」；等它做完再按一次「打開」`);
    return false;
  }
  // 每一區的做法跟著方案讀（#1105）；材料庫可能在別的分頁改過，一起重讀。三樣都在鎖頁期間讀完，
  // 成功才同步套上：不准在表單已換、做法還沒換的空檔放使用者按「儲存」。
  let zoneState, version = null;
  if (!await changeInputScheme(async () => {
    // 方案讀得到才讀做法：做法那一頁要拿方案比對分區，方案壞了它也只會回錯，不多打一個注定失敗的請求。
    // 方案與做法分兩次讀，中間別的分頁存了這一份就拼成舊方案配新做法（第五步 5b 5-11）：做法那一頁回它讀的時候方案是哪一版，
    // 跟先讀到的不同就整組再讀一次；再讀還對不上（那邊一直在存）就不打開、講原因，不拼。讀不到做法時沒有那一格，照舊。
    for (let again = false; ; again = true) {
      const opened = await api(`/api/schemes/${encodeURIComponent(name)}`);
      const [design, library] = await Promise.all([fetchZoneDesign(name), fetchZoneLibrary()]);
      const mixed = design.schemeVersion != null && opened.version != null && design.schemeVersion !== opened.version;
      if (mixed && again) throw new Error(`「${name}」正在別的分頁存檔，方案與每一區的做法讀到不同版；等一下再打開一次`);
      if (mixed) continue;
      zoneState = {design, library}; version = opened.version ?? null;
      return opened.scheme;
    }
  }, held)) {
    // 存著的那一份現在檢查不過（或讀不出）：表單維持原樣，原因寫在訊息列（changeInputScheme 剛寫的），也寫在「打開」旁邊。
    if (!quiet) sayBeside("open-note", `沒有打開「${name}」：${$("messages").textContent}`, "notice");
    return false;
  }
  for (const wall of Object.keys(measuredDrafts)) delete measuredDrafts[wall];
  applyZoneDesign(zoneState.design);
  applyZoneLibrary(zoneState.library);
  // 牆改回「固定阻抗」時填的預設值跟著打開的這一份（#1265 單元 5b）：整面固定阻抗的那幾面記它自己的值
  // （從第一階段範本開的新方案就是那份範本的 30ρc），別種材料或切了區的面用開頁範本的值（不看上一份開過什麼）。
  fixedWallDefaults = structuredClone(startupWallDefaults);
  for (const wall of formWalls()) {
    const material = wallMaterial(wall);
    if (material.kind === "constant_impedance") fixedWallDefaults[wall] = material.impedance_pa_s_m;
  }
  renderWalls();
  // 第 2 段先看前牆（#1265 單元 5c，elevation.js 的 showFrontWall；分不出前後就照舊）。
  window.showFrontWall();
  openedId = name; openedVersion = version;
  // 開好頁之後從選單打開別份：網址的 ?scheme=／?zones= 還指著上一份，重新整理（或換到 03 再重新整理）又開回它（第五步 5a M3）。
  // 改成這一份，不多一筆瀏覽紀錄。開頁那一串（還沒就緒）不動網址：網址帶的那一份沒打開時，「打開」旁邊講的就是網址那一份。
  const link = new URL(location.href);
  // 02 帶來的 placement（第幾組擺位）是上一份的，一起拿掉（#2010 第 1 輪 F1）：留著，03 標頭與重新整理後就冒用成這一份的。
  if (document.body.dataset.inputReady === "true" &&
      [link.searchParams.get("scheme"), link.searchParams.get("zones")].some(asked => asked && asked !== name)) {
    link.searchParams.delete("zones");
    link.searchParams.set("scheme", name);
    link.searchParams.delete("placement");
    history.replaceState(history.state, "", link);
  }
  runEdited = false; dirtyField = "";
  autosavedAt = null; autosaveStuck = ""; stuckAt = null;  // 頁底「已自動存好 HH:MM」講的是這一份，不沿用上一份的時間
  $("result-link").hidden = true;
  $("result-stale").hidden = true;
  renderInputBars();
  // 換好方案和清掉上一份的改動之間不能等待，否則自動存檔會把剛打開的方案當成改過。
  await window.doorSwings?.load(name);
  const running = formRunning();
  // 接回計算進度失敗也照樣檢查（#1265 單元 3 之二收尾第二趟 B3）：上一份的判決在 changeInputScheme 已作廢、要靠這一次 refreshPlan
  // 重問限制。兩邊的錯各自接住、最後一起寫（第三趟 E2）：圖面檢查丟錯不吞掉進度那一句，圖面檢查寫好的那一句也不被進度那一句蓋掉。
  let followFailed = null;
  if (running && running.run_id !== runId) {
    try { await follow(running.run_id); } catch (error) { followFailed = errorText(error); }
  }
  let planned;
  try { planned = await refreshPlan(); } catch (error) {
    throw followFailed === null ? error : new Error(`${followFailed}；${errorText(error)}`);
  }
  // 只有進度讀不到：方案已經打開好了，照樣回 true（?zones= 連結照樣進「03 材料」，審查設計洞 2），原因寫在訊息列。
  if (followFailed !== null) say(planned ? followFailed : `${followFailed}；${planProblems}`, "notice");
  return true;
}
// 「從範本開一份新的」（#1265 單元 5b，取代「載入範本」）：頂條選單打開的那一塊與完全沒有方案時的空畫面共用這一份表單、
// 這一支。先取名、先存（名字只收英文字母、數字、_ 與 -；存檔帶 If-None-Match: *，撞名伺服器也擋），存成了才用「打開」
// 那條路打開它：畫面上從頭到尾不會有一份沒名字、沒存的範本。擋下來的原因寫在這一塊最底下，表單不動。
// 一次只准一個（第三趟不變式一）：從按下到結束（開好、沒開成、詢問裡按取消）newSchemePending 一直是真、那一塊 inert，
// 只在最外層的 finally 收；這段時間再按（真按點不到，頁面程式按）照鎖頁那句擋下，「取消」、Esc（home.js）也不關那一塊。
// 中間離開前那一次自動存檔（canLeaveForm）不拿鎖，所以光看 inputBusy 擋不住，要看這個旗子。
const refusedNew = `${busyWords}，沒有開新的；等它做完再按一次「開一份新的」`;
let newSchemePending = false;
async function newFromTemplate() {
  const note = "new-scheme-note", name = $("new-scheme-id").value.trim();
  const picked = document.querySelector('input[name="new-template"]:checked');
  const label = picked.closest("label").querySelector("b").textContent;
  if (inputBusy || newSchemePending) { refuseWhileBusy(note, refusedNew); return; }
  const refused = !name ? "「新方案的名字」這一格還空著：先填名字，再按「開一份新的」" :
    !newNameShape.test(name) ? newNameHint.replace("「新名字」", "「新方案的名字」") :
    schemeNames.includes(name) ? `已經有叫「${name}」的方案；換一個名字（要改那一份，按頂條房間名字、從「打開別間」打開它）` : "";
  if (refused) {
    sayBeside(note, `沒有開新的：${refused}`, "notice");
    $("new-scheme-id").focus();
    return;
  }
  newSchemePending = true;
  $("new-scheme").inert = true;
  // 每一步回的結果（見 newSchemeSteps）；丟錯也是一條沒開成的出口。
  let outcome;
  try { outcome = await newSchemeSteps(name, picked.value, label); }
  catch (error) { outcome = {text: `沒有開新的：${errorText(error)}`}; }
  finally { newSchemePending = false; $("new-scheme").inert = false; }
  if (!outcome) return;
  // 每一條沒開成的出口都在那一塊裡講（不變式三）：等的時候那一塊被別的按鈕（頂條房間名字的選單…）收起來，
  // 也打開回來，原因不寫在看不見的地方。
  if (document.body.dataset.inputStart !== "empty") { closeBarBoxes(); $("template-box").hidden = false; }
  // 詢問裡按了取消：什麼都沒做，游標回「開一份新的」（關詢問的時候那一塊還 inert，瀏覽器放不回去）。
  if (outcome.cancelled) { $("new-scheme-go").focus(); return; }
  // 被別的動作的鎖擋下：照 refuseWhileBusy 記下來，那一道鎖收尾時再寫回一次（它自己的訊息會清掉旁邊的字）。
  if (outcome.busy) refuseWhileBusy(note, outcome.text);
  else sayBeside(note, outcome.text, "notice");
  $("new-scheme-id").focus();
}
// newFromTemplate 的每一步（呼叫的人拿著 newSchemePending）：開好了回 undefined；詢問裡按了取消回 {cancelled}；
// 沒開成回 {text}（寫在那一塊的那一句），被別的動作的鎖擋下另帶 busy。
async function newSchemeSteps(name, template, label) {
  const note = "new-scheme-note";
  sayBeside(note, "", "");
  // 開著的那一份有改動沒存：跟「打開別間」同一道詢問；問在存新檔之前，按「取消」就什麼都沒有存。
  const left = await canLeaveForm();
  // 等詢問的時候（離開前那一次自動存檔沒鎖）別的動作拿了鎖：照鎖頁那句擋下，不疊鎖（不變式二）。
  // 使用者按了取消就不講話；存檔沒成跟取消分開講（不變式三，leaveProblem 見 home.js 的 canLeaveForm）。
  if (!left && !leaveProblem) return {cancelled: true};
  if (inputBusy) return {text: refusedNew, busy: true};
  if (!left) return {text: `沒有開新的：開著的這一份沒有存成（${leaveProblem}）；改好再按一次「開一份新的」，或在詢問裡選「不存走」`};
  let problem = "", stored = false;
  // 要範本、存檔、重讀清單、打開一路鎖著（審查第 4 條）：中間不留空窗給第二下「開一份新的」「打開」「儲存」「另存」「計算」。
  const opened = await holdInput(async () => {
    try {
      const example = await api(`/api/example?template=${encodeURIComponent(template)}${template === "reference" ? "&new=1" : ""}`);
      await api(`/api/schemes/${encodeURIComponent(name)}`, "PUT", {...example.scheme, scheme_id: name}, {"If-None-Match": "*"});
    } catch (error) { problem = errorText(error); return false; }
    stored = true;
    // 清單讀不到不算失敗：新的那一份已經存好，照樣打開。
    try { await loadSchemeList(); } catch { /* 下一次讀清單再補 */ }
    try {
      if (await openScheme(name, true)) return true;
      // 沒打開的原因是 changeInputScheme 剛寫進訊息列的那一句（held 不走被鎖擋下那一支，中間也沒有等待點）。
      problem = $("messages").textContent;
      return false;
    } catch (error) {
      // 已經換成新的那一份、只是之後接進度或圖面檢查丟錯：算打開了，原因留在訊息列。
      if (openedId === name) { say(errorText(error), "notice"); return true; }
      problem = errorText(error);
      return false;
    }
  });
  if (!opened) return {text: stored ? `「${name}」已經存好，但沒有打開：${problem}` : `沒有開新的：${problem || $("messages").textContent}`};
  // 開好了：holdInput 的 finally 剛把鎖著時被擋下的那一句寫回這一塊，那一句已經過時，清掉（不變式四）。
  sayBeside(note, "", "");
  $("new-scheme-id").value = "";
  closeBarBoxes();
  leaveEmptyStart();
  sayBeside("open-note", `已從範本「${label}」開一份新的「${name}」，存好了`, "ok");
  refreshHome();
}
// 空畫面（#1265 單元 5b）：開頁時已存的方案一份都沒有（或清單讀不到）。表單搬進那張卡，頂條與兩段由 CSS 照
// body 的 data-input-start 藏起來（main 不藏：結果抽屜住在裡面，卡片底下「看已封存的方案」要打得開它）。
// 這時還沒開任何方案，inputReady 不設；開了一份（從範本開新的、從封存區搬回）才收掉空畫面、設 inputReady。
// unopened（#1265 單元 5c）：清單裡有方案、但每一份都打不開時，每一份沒打開的原因；寫在卡片上，不當成沒有方案。
// missing：網址帶的名字不在清單裡那一句（不算進份數）。
function enterEmptyStart(listProblem, unopened = [], missing = []) {
  document.body.dataset.inputStart = "empty";
  $("empty-slot").append($("new-scheme"));
  $("empty-start").hidden = false;
  $("empty-list-note").hidden = listProblem === null && !unopened.length && !missing.length;
  $("empty-list-note").textContent = listProblem !== null ?
    `方案清單讀不到（${listProblem}），不知道有沒有存過的方案：先確認本機的網頁伺服器開著，再重新整理這一頁。` +
    "也可以直接從範本開一份新的；名字跟已存的撞到時，伺服器會擋下來、不蓋掉。" :
    missing.map(line => line + "。").join("") + (unopened.length ? `存著的 ${unopened.length} 份方案都打不開：${unopened.join("；")}。` +
    "可以先從範本開一份新的（名字不能跟打不開的那幾份一樣），或修好那幾份的檔案再重新整理這一頁。" : "");
  // 結果抽屜的那一句（drawResultRows）照空畫面的說法寫。
  drawResultRows();
}
function leaveEmptyStart() {
  if (document.body.dataset.inputStart !== "empty") return;
  $("template-box").append($("new-scheme"));
  $("empty-start").hidden = true;
  showInputPage();
}
// 開頁的那道門（#1265 單元 5b 第二趟，審查第 5 條；單元 5c 用同一道）：body 的 data-input-start 開頁就是 "loading"
// （index.html 寫好的），判定完才換——"empty" 是空畫面，拿掉是照常的輸入頁。藏哪些東西只看這一格（home.css 一條規則：
// 第 1、2 段、頁底、頂條按鈕、「03 材料」），還沒判定時只有「讀取中…」那一行。
// 拿掉的那一刻第 1 段剛看得到：藏著時畫的平面圖量不到字框（字疊在收音點上），照同一份重畫一次（審查第 2 條）。
function showInputPage() {
  delete document.body.dataset.inputStart;
  drawShownPlan();
  drawResultsPage();  // 04 開頁時先不列（還不知道是哪一間）：現在知道了，馬上列
  markInputReady();
}
function markInputReady() {
  document.body.dataset.inputReady = "true";
  document.dispatchEvent(new Event("input-ready"));
}
// 存成新名字（自動存檔那一次，算過、正在算的那一份留著比較）：圖面檢查沒過回 null，存檔被拒丟錯（runAutosave 看撞名換下一個）。
async function storeSchemeAs(name, quiet = false) {
  // 先抄、後等：存成新名字的是那一刻表單上那一份（#1187）。
  const taken = pressedCopy(name);
  if (!await (quiet ? autosavePlanCheck(taken) : refreshPlan(taken.document, false, taken.design.payload()))) return null;
  // 方案代號欄只顯示現在開著哪一份：伺服器存好了才換成新名字，存失敗就維持原樣。
  const zone = taken.design.payload();  // 做法跟著一起送（同 storeScheme）
  const saved = await api(`/api/schemes/${encodeURIComponent(name)}`, "PUT",
    {...taken.document, scheme_id: name, ...(zone ? {zone_design: zone} : {})}, {"If-None-Match": "*"});
  if (taken.samePage()) {
    const from = scheme.scheme_id;
    scheme.scheme_id = name; $("save-id").value = name; openedId = name; openedVersion = saved.version ?? null;
    linkFollowsOpened(name);
    window.roomRangeRenamed?.(from, name);  // 01 的房型範圍跟著新名字走
    window.customModeRenamed?.(from, name);  // 01 自訂模式的範圍也跟著走
    window.seatRear?.renamed(from, name);  // 座位離後牆至少也跟著走
    // 拿鎖存成新名字：舊方案清掉前的區不准復原進新方案（#1265 單元 3 審查真錯 3）。自動存檔存成新的一份（算過的留著比較）
    // 是同一份表單換名字，清掉前的區就是這一份的，復原照留。
    if (!quiet) window.forgetClearUndo();
    $("result-link").hidden = true; $("result-stale").hidden = true;
  }
  await window.doorSwings?.sync(name);  // 開門方向（#1830）跟著新名字寫進側檔；沒改過就不寫
  if (!quiet) say(saved.message, "ok");
  try {
    taken.design.finish(saved);
    if (taken.samePage() && taken.sameEdits()) { runEdited = false; dirtyField = ""; }
  } catch (error) {
    say(`${saved.message}；每一區的做法沒存成：${errorText(error)}`, "notice");
  }
  renderInputBars();
  return {id: name, message: saved.message, version: saved.version ?? null};
}
function markStale(event) {
  ++editRevision;
  ++formEditRevision;
  runEdited = true;
  const field = event?.target;
  dirtyField = ({"room-Lx": "房間長度", "room-Ly": "房間寬度", "room-Lz": "房間高度"})[field?.id] ||
    field?.labels?.[0]?.firstChild?.textContent?.trim() || "";
  if (!$("result-link").hidden) $("result-stale").hidden = false;
  renderInputBars();
  refreshClearUndo();  // 第 2 段「清掉這一面的切法」的復原只到下一個改動之前（elevation.js）
}
// 結果抽屜的比較（#1265 單元 4）：兩格 A、B，勾一筆填進空的那一格（A 先），取消勾選就空出那一格（A 空出來時 B 遞補成 A）；
// 兩格都有了，其餘的勾選格停用（第三筆擋下、不偷換）：要換一筆，先取消勾選其中一筆。比較網址照舊 A 在前。
function chooseCompare(item) {
  // 兩格都滿、其中有這一頁看不到的（在「全部房間」勾的別間）：看不到的先放掉，換成現在勾的。
  if (compareChoice.a && compareChoice.b) dropCompare(picked => !compareShown.has(picked.run_id));
  compareChoice[compareChoice.a ? "b" : "a"] = item;
  keepPicks();
  drawResultsPage();
}
// 勾的 A、B 每一間各記一份（#2262，app_shell.js 的 aosrPicks），停在 04 時也寫進網址：切到 01、去比較頁再回來、重新整理都還在。
// 換了一間就換成那一間自己記的，不把這一間的帶過去。picksOf 是現在這兩格屬於哪一間；網址帶來的只認開頁那一次、那一間的。
let picksOf = null;
const linkPicks = (query => ({room: query.get("scheme"), a: query.get("a"), b: query.get("b")}))(new URLSearchParams(location.search));
function keepPicks() {
  if (picksOf === null || picksOf !== openedId) return;
  window.aosrPicks.keep(openedId, compareChoice.a?.run_id, compareChoice.b?.run_id);
  picksToUrl();
}
function picksToUrl() {
  if (picksOf === null) return;  // 還沒認出這一間記了什麼：網址上的先不動
  const url = new URL(location.href), here = document.body.dataset.step === "04" && picksOf === openedId;
  for (const side of ["a", "b"]) {
    if (here && compareChoice[side]) url.searchParams.set(side, compareChoice[side].run_id); else url.searchParams.delete(side);
  }
  if (url.href !== location.href) history.replaceState(history.state, "", url);
}
// 「這一間／全部房間」也每一間各記一份（只在這個分頁）：去看結果、去比較、切到 01 再回來，篩選都跟離開時一樣。
const SCOPES = "aosr.resultScope";
const allScopes = () => { try { return JSON.parse(sessionStorage.getItem(SCOPES)) || {}; } catch { return {}; } };
function keepScope() {
  if (!openedId) return;
  try { sessionStorage.setItem(SCOPES, JSON.stringify({...allScopes(), [openedId]: resultScope})); } catch { /* 不能用就回到「這一間」 */ }
}
function recallPicks() {
  if (!openedId || !resultsListed || picksOf === openedId) return;
  picksOf = openedId;
  resultScope = allScopes()[openedId] === "all" ? "all" : "room";
  const linked = linkPicks.a && (!linkPicks.room || linkPicks.room === openedId) ? {...linkPicks} : null;
  linkPicks.a = null;
  const kept = linked || window.aosrPicks.get(openedId) || {}, row = id => resultRows.find(item => item.run_id === id) || null;
  // 同一份寫在兩格（手改的網址、舊書籤）只算勾了一筆；下面 keepPicks 會把網址與記著的一起改回來。
  [compareChoice.a, compareChoice.b] = [...new Set([kept.a, kept.b])].map(row).filter(Boolean).concat(null, null);
  keepPicks();
}
// 放掉比較裡的筆（取消勾選、封存、重讀清單時不在了，三條路都走這裡；第三趟 G1）：只改狀態、不畫。
// 先把符合的每一格一次清完，再做唯一一處遞補——A 空了、B 還在，B 補成 A（「先勾的是 A」照字面成立，第二趟 F4）。
// 畫面由呼叫端畫一次（drawResultsPage 只畫、不改狀態），不會清到一半就被搬動、漏清另一格。
function dropCompare(gone) {
  for (const side of ["a", "b"]) if (compareChoice[side] && gone(compareChoice[side])) compareChoice[side] = null;
  if (!compareChoice.a && compareChoice.b) [compareChoice.a, compareChoice.b] = [compareChoice.b, null];
  keepPicks();  // 放掉也要記（#2262）：不然重新整理又回來
}
// 現在看得到的那幾列裡勾了哪幾筆。只有它們管這一頁的勾選鎖、提示、評分警告與頁底那一顆；在「全部房間」勾的別間記著，
// 回到「全部房間」才又算數（#2089：修前縮回一間、換到空房，頁底還在比看不見的那兩份）。
let compareShown = new Set();
function visiblePicks() {
  const [a = null, b = null] = [compareChoice.a, compareChoice.b].filter(picked => picked && compareShown.has(picked.run_id));
  return {a, b};
}
// 比較頁的網址帶著現在這一間（#2262）：那一頁的「回 04」「回 03」與頂列才知道回哪一間。
function comparePage(a, b) {
  return `/compare/${a.run_id}/${b.run_id}${openedId ? `?scheme=${encodeURIComponent(openedId)}` : ""}`;
}
function drawCompareChoice() {
  const picks = visiblePicks(), {a, b} = picks, both = Boolean(a && b);
  const differs = both && a.registry_text !== b.registry_text;
  for (const row of $("results-list").querySelectorAll("tr")) {
    const side = ["a", "b"].find(key => picks[key]?.run_id === row.dataset.runId);
    const box = row.querySelector("input[type=checkbox]");
    box.checked = Boolean(side);
    box.disabled = both && !side;
    row.querySelector(".compare-mark").textContent = side ? side.toUpperCase() : "";
    row.classList.toggle("registry-differs", Boolean(differs && side));
  }
  const link = $("compare-go");
  link.title = both ? "" : a ? "再勾一筆就能比較" : "先勾兩筆";
  if (both) link.href = comparePage(a, b); else link.removeAttribute("href");
  link.setAttribute("aria-disabled", String(!both));
  $("compare-warning").hidden = !differs;
  $("compare-hint").textContent = both ? "已勾兩筆（A 是先勾的）；要換一筆，先取消勾選其中一筆" :
    a ? `已勾 A：${a.display_name || a.scheme_id}（${a.finished_text}）` +
    (runFinished(a) ? "" : `・${a.status_text}`) + "；再勾一筆就能比較" : "勾兩筆就能比較";
}
function finishedCell(cell, text) {
  if (!/^(?:\d{4}-)?\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?$/.test(text)) return;
  cell.replaceChildren();
  for (const [index, part] of text.split(" ").entries()) {
    if (index) cell.append(document.createTextNode(" "));
    const span = document.createElement("span");
    span.className = index ? "finished-time" : "finished-date";
    span.textContent = part; cell.append(span);
  }
}
// 結果清單那一列算好了沒（done：算完；none：沒有計算紀錄，結果檔本身就是算好的那一份）：整個網頁只在這裡寫一次，
// 結果表、A／B 那一格、頁底條鎖不鎖、第 1 段右卡結果那一行都叫這一支（#1265 單元 2 審查設計洞 1）。
function runFinished(row) {
  return ["done", "none"].includes(row.run_status);
}
function resultRow(item, archived = false) {
  if (!archived) return drawerRow(item);
  const row = document.createElement("tr");
  row.dataset.runId = item.run_id;
  const finished = runFinished(item);
  row.classList.toggle("not-finished", !finished || item.restore_available === false);
  // 「物理」格只寫白話；計算指紋與程式提交代號是技術細節，滑鼠停在那一格才出現。
  // 說明跟著欄位走、不按字比：壞檔那一列四格都寫「讀不出」，按字比會把說明掛到每一格。
  const values = [[item.scheme_id], [item.finished_text], [item.calculation_text, item.calculation_detail]];
  for (const [index, [value, detail]] of values.entries()) {
    const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
    if (index === 1) finishedCell(cell, value);
    if (detail) cell.title = detail;
  }
  // 沒有正常完成的那一筆（失敗、已停止、計算中）：方案代號底下多一行狀態，正常完成的不加字。
  // 不另開一欄：多一欄表格就凸出卡片（實量：表寬 1158、卡片 1100）。
  // 封存動作另有按鈕欄；方案代號保持完整，日期與時刻各自不折、只在兩段之間換行，留出新欄的位置。
  runNotes(row.firstElementChild, item, !finished || item.restore_available === false);
  return row;
}
// 沒有正常完成的那一筆（失敗、已停止、計算中）多一行狀態；#755 同名方案在這筆算完之後改過，再多一行（伺服器給的字）。
function runNotes(cell, item, statusLine) {
  if (statusLine) {
    const status = document.createElement("span");
    status.className = "run-status"; status.textContent = item.status_text;
    cell.append(status);
  }
  if (item.scheme_text) {
    const changed = document.createElement("span");
    changed.className = "run-status scheme-changed"; changed.textContent = item.scheme_text;
    cell.append(changed);
  }
}
// 清單上「計算方式」那一格的短字；完整那一句滑過看得到。
const HOW = {"照牆上貼的算一次": "單次", "最佳化材料後計算": "最佳化後計算", "原牆計算": "原牆"};
// 一筆一行：比較｜房間｜備註｜計算方式｜計算時間｜···。點這一列就看這次計算；備註那一格是連結，鍵盤也到得了。
// 沒算完、方案後來改過這種要講的事，才在房間名底下多一行小字。
function drawerRow(item) {
  const row = document.createElement("tr");
  row.dataset.runId = item.run_id;
  const finished = runFinished(item), shownName = item.display_name || item.scheme_id;
  row.classList.toggle("not-finished", !finished);
  const cell = (className, ...inside) => {
    const made = Object.assign(document.createElement("td"), {className}); made.append(...inside); row.append(made); return made;
  };
  const part = (className, text) => Object.assign(document.createElement("span"), {className, textContent: text});
  const box = Object.assign(document.createElement("input"), {type: "checkbox"});
  box.setAttribute("aria-label", `勾來比較：${shownName}（${item.finished_text}）`);
  box.onchange = () => {
    const {a, b} = visiblePicks();
    if (![a, b].some(picked => picked?.run_id === item.run_id) && !(a && b)) { chooseCompare(item); return; }
    dropCompare(picked => picked.run_id === item.run_id);
    drawResultsPage();
  };
  const tick = document.createElement("label"); tick.append(box, part("compare-mark", ""));
  cell("res-pick", tick);
  // 「房名｜哪一個階段」：窄畫面房名自己一行（太長收成省略號），階段整個留在下一行。
  const at = shownName.indexOf("｜"), called = part("res-room", at < 0 ? shownName : shownName.slice(0, at));
  if (at >= 0) called.append(part("res-stage", shownName.slice(at)));
  const room = cell("res-main", called); room.title = shownName;
  if (item.scheme_id === openedId) { row.classList.add("own-room"); room.append(part("opened-mark", "目前開啟")); }
  if (item.selected_label && item.selected_label !== "—") room.append(part("res-selected", item.selected_label));
  runNotes(room, item, !finished);
  const link = Object.assign(document.createElement("a"), {className: "res-open", href: item.result_url, textContent: item.note || "—", title: item.note || ""});
  link.setAttribute("aria-label", `看結果：${item.note || shownName}（${item.finished_text}）`);
  cell("res-note", link);
  const how = item.calculation_label || "計算結果";
  cell("res-kind", HOW[how] || how).title = how;
  const when = cell("res-finished", item.finished_text); when.title = item.finished_text;
  finishedCell(when, item.finished_text.replace(`${new Date().getFullYear()}-`, ""));
  cell("res-acts", rowMenu(item, shownName));
  row.addEventListener("click", (event) => {
    if (event.target.closest("a, button, input, .res-pick, .res-acts") ||
        event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    link.click();
  });
  return row;
}
// 一列最右邊的「···」：看結果、刪掉。同時只開一個，按別處或 Esc 收起。
function closeRowMenus(except = null) {
  for (const open of document.querySelectorAll("#results-list .res-more[aria-expanded=true]")) {
    if (open !== except) { open.setAttribute("aria-expanded", "false"); open.nextElementSibling.hidden = true; }
  }
}
function rowMenu(item, shownName) {
  const box = Object.assign(document.createElement("div"), {className: "res-more-box"});
  const open = Object.assign(document.createElement("button"), {type: "button", className: "res-more", textContent: "···"});
  const menu = Object.assign(document.createElement("div"), {className: "res-menu", hidden: true});
  open.setAttribute("aria-haspopup", "menu"); open.setAttribute("aria-expanded", "false");
  open.setAttribute("aria-label", `其他操作：${shownName}（${item.finished_text}）`);
  menu.setAttribute("role", "menu");
  const look = Object.assign(document.createElement("a"), {href: item.result_url, textContent: "看結果"});
  const gone = Object.assign(document.createElement("button"), {type: "button", className: "res-archive", textContent: "刪掉"});
  gone.setAttribute("aria-label", `刪掉 ${shownName}（${item.finished_text}）`);
  for (const choice of [look, gone]) choice.setAttribute("role", "menuitem");
  gone.onclick = () => { closeRowMenus(); open.focus({preventScroll: true}); action(() => moveResult(item)); };
  menu.append(look, gone);
  open.onclick = () => {
    const shown = menu.hidden;
    closeRowMenus(open);
    menu.hidden = !shown; open.setAttribute("aria-expanded", String(shown));
    if (shown) look.focus({preventScroll: true});
  };
  box.addEventListener("keydown", event => {
    const items = [look, gone], at = items.indexOf(document.activeElement);
    if (event.key === "Escape" && !menu.hidden) { event.stopPropagation(); closeRowMenus(); open.focus({preventScroll: true}); }
    if (at >= 0 && ["ArrowDown", "ArrowUp"].includes(event.key)) { event.preventDefault(); items[1 - at].focus(); }
  });
  box.append(open, menu);
  return box;
}
document.addEventListener("pointerdown", event => { if (!event.target.closest?.(".res-more-box")) closeRowMenus(); });

function rowButton(row, text, work, danger = false) {
  const cell = document.createElement("td"), button = document.createElement("button");
  button.type = "button"; button.textContent = text;
  if (danger) button.className = "archive-danger";
  button.onclick = () => action(work);
  cell.append(button); row.append(cell);
}
async function moveResult(item, restore = false) {
  if (!restore) return archiveScheme(item.scheme_id, true);
  const data = await api(`/api/archive/${item.run_id}/restore`, "POST", {});
  await refreshMovedLists(data.message);
}
// 回清單重讀成不成：成了回 null，沒成回原因（5c 第三趟，複查第 3 條：空畫面搬回要把原因寫在看得到的卡片上）。
async function refreshMovedLists(message, tone = "ok") {
  say(message, tone);
  try { await loadSchemeList(); await loadResultList(); } catch (error) {
    say(`${message}；清單更新不了，請重新整理：${errorText(error)}`, "notice");
    return errorText(error);
  }
  return null;
}
// 刪掉一份（頂條「刪掉這一間」、結果抽屜那一列的封存）：設定檔與它的結果整包收進封存區，救得回來（#1264 IA01c 第二刀）。
// 刪的是開著的那一份：按下去那一刻起停掉自動存檔（deleting），先等在路上的那一次存完；同一道鎖裡改開剩下最近存的那一份
// （openAfterDelete），表單不再留著一份已經刪掉的方案。
// fromDrawer：結果抽屜那一列按的，刪的就是那一列的方案；頂條「刪掉這一間」刪的是現在開著的那一份。
async function archiveScheme(name, fromDrawer = false) {
  if (!name) return;
  let current = openedId === name;
  if (current && deleting) { say(`${busyWords}，沒有刪掉「${name}」；等它做完再按一次`, "notice"); return; }
  const mine = current ? {} : null;
  if (mine) deleting = mine;
  const release = () => { if (mine && deleting === mine) deleting = null; };
  try {
    // 剛打完一格就按：離開那一格順手做的事（改尺寸的分區縮放之類）還拿著鎖。等它做完再刪，不擋下——擋下那一句
    // 會被它接著寫的「檢查通過」蓋掉，看起來像沒按到。等了還是忙（真的在做大事）才照講。
    for (let waited = 0; inputBusy && waited < 3000; waited += 50) await new Promise(done => setTimeout(done, 50));
    if (inputBusy) { say(`${busyWords}，沒有刪掉「${name}」；等它做完再按一次`, "notice"); return; }
    while (autosaving) await autosaving;
    // 在路上的那一次把算過的這一份存成了新的一份（study → study-2）：頂條要刪的是現在開著的這一份。
    // 抽屜那一列不跟著換名字：刪的照樣是那一列的方案，開著的已經是新的那一份，不清表單（審查 #1456 第 2 條）。
    if (fromDrawer) current = current && openedId === name;
    else if (current && openedId !== name) name = openedId;
    const preview = await api(`/api/schemes/${encodeURIComponent(name)}/archive-preview`);
    const results = preview.result_count ? `和它的 ${preview.result_count} 筆結果` : "";
    if (!window.confirm(`刪掉「${name}」${results}？之後可以從房間選單的「救回刪掉的」拿回來。`)) return;
    if (inputBusy) { say(`${busyWords}，沒有刪掉「${name}」；等它做完再按一次`, "notice"); return; }
    await deleteHeld(name, current, release);
  } finally { release(); }
}
// release：刪掉、換好表單（鎖放開）那一刻就放開停存，不等後面重讀清單：那時開著的已經是下一份，它的改動要存得進去（審查 #1456 第 4 條）。
async function deleteHeld(name, current, release) {
  // 拿鎖刪：刪的途中不再起一次自動存檔，不然晚到的那一次會用原名把剛刪掉的方案又建回來（審查 #1443 第 8 條）。
  let listProblem = null;
  const data = await holdInput(async () => {
    const reply = await api(`/api/schemes/${encodeURIComponent(name)}/archive`, "POST", {});
    // 清單先在本機拿掉這一份：等一下重讀失敗，也不會照舊清單去開剛刪掉的那一份（審查 #1456 第 6 條）。
    schemeNames = schemeNames.filter(item => item !== name);
    if (current) {
      // 刪掉的那一份沒存的改動跟著丟：「03 材料」那一頁的「還沒存」也一起拿掉（zone_overview.js 的 zonePageSaved 不帶號碼＝整個清掉）。
      // 不清的話一份都打不開、回到空畫面時世代號沒變，那一頁照舊說有改動，從空畫面開範本又被「改的還沒存好」攔住（審查 #1456 第 8 條）。
      openedId = null; openedVersion = null; runEdited = false; dirtyField = "";
      window.zonePageSaved?.();
      try { await loadSchemeList(); } catch (error) { listProblem = errorText(error); }
      await openAfterDelete(listProblem);
    }
    return reply;
  });
  release();
  if (!data) return;
  dropCompare(picked => picked.scheme_id === name || data.result_ids.includes(picked.run_id));
  drawResultsPage();
  if (data.result_ids.some((id) => $("result-link").getAttribute("href") === `/results/${id}`)) {
    $("result-link").hidden = true;
    $("result-stale").hidden = true;
  }
  // 從頂條刪的不另外講（清單少了那一間、頂條換了名字就是回報）；從結果抽屜刪的，抽屜上方照講伺服器那一句。
  if (!$("results-drawer").hidden) { await refreshMovedLists(data.message); refreshHome(); return; }
  const problems = listProblem === null ? [] : [listProblem];
  for (const load of [loadSchemeList, loadResultList]) {
    try { await load(); } catch (error) { problems.push(errorText(error)); }
  }
  refreshHome();
  if (!problems.length) return;
  // 回到空畫面時訊息列藏在門後：原因寫在卡片上（審查 #1456 第 6 條）。
  const text = `「${name}」已經刪掉，但清單更新不了，請重新整理這一頁：${[...new Set(problems)].join("；")}`;
  if (document.body.dataset.inputStart === "empty") { $("empty-list-note").textContent = text; $("empty-list-note").hidden = false; }
  else say(text, "notice");
}
// 刪掉開著的那一份之後（呼叫的人拿著鎖）：先關掉「03 材料」（它畫的是刪掉的那一份，審查 #1456 第 2 條），
// 照開頁同一個排序（最近存的先）打開剩下的一份；一份都打不開就回空畫面，卡片上寫每一份為什麼沒打開。
async function openAfterDelete(listProblem) {
  window.closeZoneOverview?.();
  const unopened = [];
  for (const name of schemesNewestFirst()) {
    let opened = false;
    try { opened = await openScheme(name, true, true); } catch (error) {
      opened = openedId === name;
      if (opened) say(errorText(error), "notice");
      else { $("messages").textContent = errorText(error); delete $("messages").dataset.echo; }
    }
    if (opened) return;
    unopened.push(`沒有打開「${name}」：${$("messages").textContent.replace(/^方案與預覽換不過去：/u, "")}`);
  }
  enterEmptyStart(listProblem, unopened);
}
// 「複製一份」：表單上這一份存成下一個沒用過的名字（study → study-2）並開著它；原來那一份先照自動存檔存好、留著不動。
async function copyScheme() {
  closeBarBoxes(); $("scheme-menu-button").focus();
  if (!openedId) return;
  const refused = `${busyWords}，沒有複製；等它做完再按一次「複製一份」`;
  if (inputBusy) { refuseWhileBusy("open-note", refused); return; }
  // 原來那一份在別的分頁改過、這一頁的存不回去（伺服器那一句以 STALE_MARK 開頭）：複製就是留住這一頁改動的那條路，
  // 不問「不存走」——問了只能選它，選了好像要丟掉改的（審查 #1443 複查）。複製存的是表單上這一份，改的都帶過去。
  await flushAutosave();
  if (!autosaveStuck.includes(STALE_MARK) && !await canLeaveForm()) return;
  if (inputBusy) { refuseWhileBusy("open-note", refused); return; }
  const from = openedId, skip = new Set();
  const stored = await holdInput(async () => {
    for (let tries = 0; ; tries += 1) {
      const target = nextFreeName(from, skip);
      try { return await storeSchemeAs(target, true); } catch (error) {
        // 撞到封存區留著的名字（伺服器回 409）：換下一個再試，跟自動存檔同一個判法。
        if (tries >= 20 || !/已經有叫/.test(errorText(error))) throw error;
        skip.add(target);
      }
    }
  });
  if (stored === undefined) return;  // 存檔被拒：holdInput 已經寫進訊息列
  // 複製成了：開著的是新的那一間，原來那一份「存不回去」那一句不跟過來（下一次複製照常先問）。
  if (stored) { autosaveStuck = ""; stuckAt = null; }
  if (stored === null) { sayBeside("open-note", `沒有複製：${planProblems || "圖面檢查沒過"}`, "notice"); return; }
  // 存新名字那一支照自動存檔的規矩留著「清掉這一面的切法」的復原；複製是另開一份，原來那一份清掉前的區不准復原進副本
  // （審查 #1456 第 6 條）。鎖剛放開、中間沒有等待點，開著的就是副本。
  if (openedId === stored.id) window.forgetClearUndo();
  // 先講、後重讀清單：重讀慢到時使用者可能已經換去別間，晚到的那一句不能蓋在別間上（審查 #1456 第 5 條）。
  // 方案存好、每一區的做法沒存成（storeSchemeAs 已經在訊息列講了原因）：照講，不說成複製好了（審查 #1456 第 3 條）。
  if (zoneDesignSaved) sayBeside("open-note", `已複製成「${stored.id}」，現在開著它`, "ok");
  else {
    sayBeside("open-note", `已複製成「${stored.id}」，但每一區的做法沒存成：${$("messages").textContent}`, "notice");
    // 副本缺做法：標成還沒存，自動存檔照樣補存、換房之前照樣先存或問（審查 #1456 第 3 條；之前當成都存好了，換房直接放行）。
    if (openedId === stored.id) { runEdited = true; renderInputBars(); }
  }
  try { await loadSchemeList(); refreshHome(); } catch { /* 清單晚一點更新，複製的那一份已經存好 */ }
}
async function movePackage(item) {
  // 空畫面（還沒開任何方案）搬回一份：直接打開搬回的那一份（#1265 單元 5b）；表單上藏著的開機範本不算開著。
  // 搬回、重讀清單、打開一路鎖著（第二趟追加，跟 newFromTemplate 同一套 held）：中間不留空窗給「開一份新的」，
  // 沒打開時寫 changeInputScheme 剛寫進訊息列的那一句（見 openScheme 上面）。
  if (document.body.dataset.inputStart === "empty") {
    if (inputBusy) { say(`${busyWords}，沒有救回「${item.scheme_id}」；等它做完再按一次「救回」`, "notice"); return; }
    let restored = false, problem = "", results = 0, withScheme = true, listProblem = null;
    const opened = await holdInput(async () => {
      const data = await api(`/api/archive/packages/${item.package_id}/restore`, "POST", {});
      restored = true;
      // 包裡有沒有方案檔看搬回的回覆（封存清單的成員路徑），不看重讀後的清單：清單讀不到時 refreshMovedLists 不丟錯。
      // 沒有方案檔（只封存了結果）就不去打開它：打開只會撞上「找不到檔案」（5c 第二趟，審查第 4 條）。
      // 回覆缺 paths 當成包裡有方案檔（照 5c 以前去打開）、缺 result_ids 算 0 筆（5c 第三趟，複查第 2 條）。
      results = data.result_ids?.length ?? 0;
      withScheme = !Array.isArray(data.paths) ||
        data.paths.some(path => path.replaceAll("\\", "/") === `schemes/${item.scheme_id}.json`);
      listProblem = await refreshMovedLists(data.message);
      if (!withScheme) return false;
      try {
        if (await openScheme(item.scheme_id, true)) return true;
        problem = $("messages").textContent;
        return false;
      } catch (error) {
        if (openedId === item.scheme_id) { say(errorText(error), "notice"); return true; }
        problem = errorText(error);
        return false;
      }
    });
    // 搬回本身沒成：holdInput 已把原因寫進訊息列，抽屜開著時照抄在抽屜上方，抽屜不關。
    if (!restored) return;
    window.showInputStep("01", {push: true});  // 救回了：回 01 看打開的那一份（或空畫面卡片上那一句），結果頁跟著收起
    // 開好了：鎖著時被擋下的「開一份新的」那一句（holdInput 的 finally 剛寫回去）已經過時，清掉（不變式四）。
    // 清單重讀失敗（5c 第三趟，複查第 3 條）：訊息列在空畫面被門藏著，原因寫在看得到的地方——開好了寫訊息列（門已開），
    // 沒開好寫卡片；只有結果的包不再指去「看算過的結果」（那顆照舊清單畫，可能藏著）。
    const reread = listProblem === null ? "" : `已經救回，但清單更新不了，請重新整理這一頁：${listProblem}`;
    if (opened) {
      sayBeside("new-scheme-note", "", ""); leaveEmptyStart();
      if (reread) say(`「${item.scheme_id}」${reread}`, "notice");
    } else if (!withScheme) sayBeside("new-scheme-note", reread ? `「${item.scheme_id}」的 ${results} 筆結果${reread}` :
      `「${item.scheme_id}」的 ${results} 筆結果已經救回；這一包裡沒有方案檔，沒有打開方案。結果在「04 結果」裡`,
      reread ? "notice" : "ok");
    else if (reread) sayBeside("new-scheme-note", `「${item.scheme_id}」${reread}${problem ? `；沒有打開：${problem}` : ""}`, "notice");
    else sayBeside("new-scheme-note", `「${item.scheme_id}」已經救回，但沒有打開：${problem}`, "notice");
    return;
  }
  const data = await api(`/api/archive/packages/${item.package_id}/restore`, "POST", {});
  await refreshMovedLists(data.message);
}
async function deleteArchive(item, isPackage = true) {
  const label = isPackage
    ? `刪掉的「${item.scheme_id}」（${item.archived_text} 刪掉、${item.result_count} 筆結果、${item.size_text}）`
    : `舊的單筆「${item.scheme_id}」（${item.finished_text} 算完、${item.size_text}）`;
  if (!window.confirm(`會永久刪除${label}。這個資料夾沒有備份，刪了救不回來。確定刪除嗎？`)) return;
  const path = isPackage ? `packages/${item.package_id}` : item.run_id;
  try {
    const data = await api(`/api/archive/${path}/delete`, "POST", {});
    await refreshMovedLists(data.message);
  } catch (error) {
    await refreshMovedLists(errorText(error), "notice");
  }
}
async function clearArchive(preview) {
  let message = `會永久刪除刪掉的 ${preview.package_count} 份方案（共 ${preview.result_count} 筆結果）和 ${preview.legacy_count} 筆舊的單筆，${preview.size_text}。清單上現在的方案和結果不受影響。這個資料夾沒有備份，刪了救不回來。確定全部刪除嗎？`;
  if (preview.skipped.length) message += `\n另有 ${preview.skipped.length} 份刪到一半或清單讀不出，不會刪，請助理檢查。`;
  if (!window.confirm(message)) return;
  const data = await api("/api/archive/clear", "POST", {
    package_ids: preview.package_ids, run_ids: preview.run_ids});
  // 確認框已說不刪的包仍在；伺服器只處理這次送去的代號。
  const skipped = preview.skipped.length;
  const note = skipped ? `\n另有 ${skipped} 份已跳過，請助理檢查。` : "";
  await refreshMovedLists(data.message + note, skipped || data.skipped.length || data.failed.length ? "notice" : "ok");
}
// 結果清單、封存清單的讀取照發出的順序認（#1949）：回來時畫面上已經是更晚發出的那一次，這一次就作廢，不畫；自己讀不到也不丟錯
// （畫面上的比它新）。比的是「已經畫上去的那一次」，不是「最新發出的那一次」：最新那一次讀不到時，早發、讀到了的照畫——
// 丟掉它，畫面與「算過沒」會停在更舊的一份，自動存檔也等不到鎖住那一格換。刪掉的列不會因此回來：列要等刪後那一次讀到了才拿掉。
const resultReads = {sent: 0, drawn: 0}, archiveReads = {sent: 0, drawn: 0};
async function readInOrder(reads, path, draw) {
  const mine = ++reads.sent;
  let data;
  try { data = await api(path); } catch (error) {
    if (mine < reads.drawn) return;
    throw error;
  }
  if (mine < reads.drawn) return;
  reads.drawn = mine;
  draw(data);
}
async function loadArchiveList() {
  await readInOrder(archiveReads, "/api/archive", drawArchiveList);
}
function drawArchiveList(data) {
  const archive = $("archived");
  const packages = data.packages || [];
  const preview = data.clear_preview;
  $("clear-archive").hidden = !preview || (!preview.package_ids.length && !preview.run_ids.length);
  $("clear-archive").onclick = () => action(() => clearArchive(preview));
  archive.hidden = !packages.length && !data.results.length;
  if (archive.hidden) archive.open = false;  // 清空就收合，之後再封存一筆時它是收著出現的（第三趟，審查建議 1）
  archive.querySelector("summary").textContent = `救回刪掉的（${packages.length} 份方案、${data.results.length} 筆舊的單筆）`;
  // 頂條「看已封存的」問過、而且真的一包也沒有：寫一句（home.js）；滑動提示只在真有表格時出現（第二趟 F5）。
  $("archive-none").hidden = !(archiveAsked && archive.hidden);
  archive.querySelector(".archive-scroll-note").hidden = archive.hidden;
  noteDrawerFocus();
  $("archived-packages").hidden = !packages.length;
  // 空畫面卡片那一句（5c 第二趟，設計洞 3）：只有舊的單筆封存結果（archive/results/）也要打得開抽屜。
  const legacy = data.results.length;
  $("empty-archived").hidden = !packages.length && !legacy;
  $("empty-archived").textContent = !legacy ? `救回刪掉的方案（${packages.length} 份）` :
    !packages.length ? `救回刪掉的結果（${legacy} 筆）` : `救回刪掉的方案（${packages.length} 份）與結果（${legacy} 筆）`;
  $("legacy-archive").hidden = !data.results.length;
  // 兩張表只照伺服器回的這兩份畫：跟上一次畫的一樣就不重畫（換到 04 那一下重讀，第 34 列）。重畫會把正在看、正在量的
  // 那幾列整個換掉（#1653 雲端量日期量到已拿掉的那一格）；內容變了才換。
  const drawn = JSON.stringify([packages, data.results]);
  if (drawn !== archiveDrawn) {
    drawArchiveRows(packages, data.results);
    archiveDrawn = drawn;
  }
  keepDrawerFocus();
}
let archiveDrawn = null;  // 封存區兩張表上一次照哪一份畫的（伺服器回覆的 JSON）
function drawArchiveRows(packages, results) {
  const packageList = $("archived-packages-list"), list = $("archived-list");
  packageList.replaceChildren();
  for (const item of packages) {
    const row = document.createElement("tr"); row.dataset.packageId = item.package_id;
    row.dataset.schemeId = item.scheme_id;
    for (const value of [item.scheme_id, item.archived_text,
      item.result_count === null ? "讀不出" : `${item.result_count} 筆`]) {
      const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
    }
    finishedCell(row.children[1], item.archived_text);
    if (item.status_text) {
      const note = document.createElement("span"); note.className = "run-status";
      note.textContent = item.status_text; row.children[0].append(note);
      row.classList.add("not-finished");
    }
    if (item.restore_available) rowButton(row, "救回", () => movePackage(item));
    else row.append(document.createElement("td"));
    if (item.delete_available) rowButton(row, "永久刪除", () => deleteArchive(item), true);
    else row.append(document.createElement("td"));
    packageList.append(row);
  }
  list.replaceChildren();
  for (const item of results) {
    const row = resultRow(item, true);
    if (item.restore_available) rowButton(row, "救回", () => moveResult(item, true));
    else row.append(document.createElement("td"));
    rowButton(row, "永久刪除", () => deleteArchive(item, false), true);
    list.append(row);
  }
}
// 回的是畫面上現在那一份：這一次作廢時，畫面上的比它自己讀到的新，呼叫的人照新的判（poll 找算完那一列）。
// 作廢了也照樣往下讀封存清單：那是現在才發出的新讀取；蓋過這一次的那一方，它的封存清單不一定讀得到。
async function loadResultList() {
  // 選單每份方案底下那一句白話跟著重讀（算完之後「電腦挑過材料」之類會變）；它讀不到只少那一句，不擋清單。
  if (typeof refreshHome === "function") refreshHome();
  try { await readInOrder(resultReads, "/api/results", drawResultList); } catch (error) {
    resultsFailed = true; drawResultsPage();  // 讀不到就寫讀不到，不准看起來像「還沒有結果」（#2089）
    throw error;
  }
  await loadArchiveList();
  return resultRows;
}
function drawResultList(data) {
  $("server-notice").hidden = !data.server_notice;
  $("server-notice").textContent = data.server_notice || "";
  finishedNames = new Set(data.results.filter(runFinished).map(row => row.scheme_id));
  resultRows = data.results; resultsListed = true; resultsFailed = false;
  renderInputBars();
  drawResultRows();
}
// 抽屜裡的結果列：每次重讀清單、打開抽屜（「現在開著」跟著換）都重畫；勾選跟著計算代號留住（清單裡沒有了就放掉），
// 游標放回同一列的同一顆（那一列不在了放原本在它下面、還在的第一列，home.js 的 keepDrawerFocus）。
let resultRowsDrawn = null, resultRowsFor = null;  // 結果清單上一次照哪一份畫的（清單與開著的方案代號的 JSON）
function drawResultRows() {
  const fresh = picked => resultRows.find(row => row.run_id === picked.run_id);
  dropCompare(picked => !fresh(picked));
  for (const side of ["a", "b"]) if (compareChoice[side]) compareChoice[side] = fresh(compareChoice[side]);
  noteDrawerFocus();
  // 列只照清單與現在開著哪一份（「現在開著」那一註）畫：跟上一次畫的一樣就不換列（換到 04 那一下重讀，第 34 列；
  // #1653 同一個洞），勾選與 A／B 由下面 drawResultsPage 照記的那兩筆就地改。內容變了照舊整張換。
  const ordered = [...resultRows.filter(row => !isBaseline(row)), ...resultRows.filter(isBaseline)];
  const drawn = JSON.stringify([ordered, openedId]);
  if (drawn !== resultRowsDrawn) {
    $("results-list").replaceChildren(...ordered.map(item => resultRow(item)));
    resultRowsDrawn = drawn;
    resultRowsFor = openedId;
  }
  $("empty-results").hidden = !resultRows.length;
  $("empty-results").textContent = `看算過的結果（${resultRows.length} 筆）`;
  drawResultsPage();
  keepDrawerFocus();
}
// ---- 04 結果這一頁（#2089）：只列這一間（一鍵看全部房間）、最新的在最上面；頁底一次只有一顆橘色（finish_steps.js 的 resultFoot） ----
let scopeForPicks = true;  // 這一次進 04 還沒看過記著的那一對要不要列全部房間
let resultsFailed = false, resultScope = "room", resultsBehind = "";  // resultsBehind：放進來了、清單還沒重讀到的那一筆
const finishSeen = new Map();  // 哪一跑 → 上次看到放進 04 了沒、那一筆算到哪
// 自動另算的原牆基準：跟著設計那一筆一起開的，排在後面，也不當「最新一份」。
// 照伺服器給的來歷認（result_list.py 的 _run_label：那一跑的紀錄寫了替哪一筆算原牆），不看名字：合法的房名也可以剛好長那樣。
const isBaseline = row => row.calculation_label === "原牆計算";
// 哪些結果算這一間的：這一間自己、最佳化材料放進 04 的那幾份（名字是伺服器照那一跑的代號取的，gradient_follow.py 的 adopted_name）、
// 這一間搜擺位的細算、以及它們的原牆基準。照工作清單認，不只看名字長得像；工作清單跟收尾進度用同一份。
function roomRowCheck() {
  const jobs = window.finishSteps.jobs().filter(job => job.scheme_id === openedId);
  const names = new Set([openedId, ...jobs.map(job => `${openedId.slice(0, 180)}-search-${job.job_id.slice(0, 8)}`)]);
  const searches = (window.aosrSearchJobs || []).filter(job => job.scheme_id === openedId && job.search_id).map(job => `${job.search_id}-`);
  const direct = row => !isBaseline(row) && (names.has(row.scheme_id) || searches.some(start => row.scheme_id.startsWith(start)));
  const listed = new Set(resultRows.map(row => row.run_id)), own = new Set(resultRows.filter(direct).map(row => row.run_id));
  return row => {
    if (!isBaseline(row)) return direct(row);
    // 原牆基準跟著它替哪一跑設計算的走。那一跑不在清單上（刪掉了、舊紀錄沒寫）才看名字，而且要整個房名一樣：
    // 基準的名字只帶母房名前 180 字（zone_result.py 的 _baseline_scheme），拿截短的比會掛到別間。
    return listed.has(row.baseline_for) ? own.has(row.baseline_for) : names.has(row.scheme_id.replace(/-orig-[0-9a-f]{8}$/, ""));
  };
}
function drawResultsPage() {
  const seen = roomFinish();
  // 放進 04、或那一筆一般計算有了結果：清單與方案名字各重讀一次（別的分頁放的也一樣）。
  if (seen.job && !["unread", "reading"].includes(seen.kind)) {
    const now = seen.run ? `${seen.run} ${seen.kind}` : "", before = finishSeen.get(seen.job);
    finishSeen.set(seen.job, now);
    if (before !== undefined && now !== before) {
      // 重讀完之前清單上還沒有剛放進來的那一份：頁底先指那一份，不把舊的當「最新」。
      resultsBehind = seen.run;
      action(async () => {
        try { await loadSchemeList(); await loadResultList(); } finally { resultsBehind = ""; drawResultsPage(); }
      });
    }
  }
  recallPicks();
  if ($("results-drawer").hidden) return;
  // 清單先讀到、方案後開好（或改開了別間）：列上「這一間」的記號照現在開著的重畫一次；重畫完會再回到這裡。
  if (resultRowsDrawn && resultRowsFor !== openedId) { drawResultRows(); return; }
  // 剛開頁、還不知道開的是哪一間：先不列。不然會閃過全部房間，頁底那一顆還指到別間的結果。
  const starting = document.body.dataset.inputStart === "loading" && !$("boot-note").classList.contains("notice");
  const opened = Boolean(openedId), all = !opened || resultScope === "all", mine = opened ? roomRowCheck() : () => true;
  const own = resultRows.filter(mine);
  // 剛回到 04，記著的那一對有別間的（在「全部房間」勾的）：直接列全部房間，不然那一對看起來像掉了。
  if (scopeForPicks && !starting && picksOf === openedId && !["unread", "reading"].includes(seen.kind)) {
    scopeForPicks = false;
    if (compareChoice.b && !all && [compareChoice.a, compareChoice.b].some(picked => !mine(picked))) { resultScope = "all"; drawResultsPage(); return; }
  }
  const shown = starting ? [] : all ? resultRows : own;
  const ids = new Set(shown.map(row => row.run_id));
  for (const row of $("results-list").children) row.hidden = !ids.has(row.dataset.runId);
  $("results-room").textContent = openedId ? window.aosrName(openedId) : "";
  $("results-scope").hidden = starting || !opened || !resultRows.length;
  $("scope-room").textContent = `這一間 ${own.length}`; $("scope-all").textContent = `全部房間 ${resultRows.length}`;
  $("scope-room").setAttribute("aria-pressed", String(!all)); $("scope-all").setAttribute("aria-pressed", String(all));
  $("results-panel").dataset.scope = all ? "all" : "room";
  drawPending(seen);
  const none = !shown.length;
  $("results-table").hidden = none; $("compare-go").hidden = none;
  // 「還沒有結果」只在真的讀到清單、裡面也沒有這一間的、又沒有待收尾時才寫。
  $("results-empty").hidden = !none || starting || !resultsListed || resultsFailed || seen.pending;
  $("results-empty-title").textContent = opened ? "這一間還沒有結果" : "還沒有結果";
  $("results-empty-note").textContent = opened && resultRows.length ? `別間有 ${resultRows.length} 份，按上面「全部房間」看。` : "";
  compareShown = ids;
  drawCompareChoice();
  const {a, b} = visiblePicks();
  const foot = window.finishSteps.resultFoot({finish: seen, results: resultsFailed ? "failed" : resultsListed && !starting ? "ok" : "wait", opened,
    behind: Boolean(seen.run) && resultsBehind === seen.run,
    latest: !none, picks: Boolean(a && b)});
  // 整頁一顆橘色：頁底沒有待收尾的那一顆時，才給標頭的「比較 A、B」。
  $("compare-go").classList.toggle("primary", Boolean(a && b) && !foot.compareAside);
  $("results-foot").hidden = Boolean(foot.hidden);
  window.finishSteps.renderFoot($("results-foot"), foot, {
    "reread-results": () => action(loadResultList), "new-room": () => window.showInputStep("01", {push: true})});
}
// 待收尾：清單最上面一條虛線框，講停在哪、什麼時候開始的；按了去看那一次。
function drawPending(seen) {
  const box = $("results-pending"), words = {running: ["run", "正在做"], wait: ["wait", "等你收尾"], stop: ["stop", "停在半路"], bad: ["bad", "沒算成"]}[seen.kind];
  box.hidden = !words;
  if (!words) return;
  const at = seen.created ? new Date(seen.created * 1000).toLocaleString("zh-TW", {month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false}) : "";
  const mark = JSON.stringify([words, at, seen.of, seen.job]);
  if (box.dataset.mark === mark) return;
  box.dataset.mark = mark;
  const link = document.createElement("a"), text = (tag, content) => Object.assign(document.createElement(tag), {textContent: content});
  link.href = window.finishSteps.gradientPage(seen); link.dataset.keepScheme = "1"; link.dataset.kind = seen.kind;
  link.append(window.finishSteps.icon(words[0]), text("b", `最佳化材料，${words[1]}`), text("span", at), text("span", "去看"));
  box.replaceChildren(link);
}
window.drawResultsPage = drawResultsPage;
async function resumeRuns() {
  // 只接回還在算的；已結束的那一筆不貼：開頁先開的那一份（openStartScheme）不一定是算的那一份，貼上去會讓人以為是這份的結果。
  // 同時在算好幾筆時主畫面跟最新開的那一筆（清單照開始時間新到舊），其餘的列在底下（#796）。
  // 接回跟「改看這一筆」走同一條路：同一套號碼，開頁時還在等回覆的開算也不會多排一條計時器。
  activeRuns = (await api("/api/runs")).running;
  const state = activeRuns[0];
  if (!state) return;
  await follow(state.run_id);
}
async function showOtherRuns() {
  // 主畫面只跟一筆；其餘還在算的每筆一行，按「改看這一筆」就換過去，停止鈕也跟著換（#796）。
  // 一次只讓一個請求在路上：上一個還沒回來就不再問，回來時照當下跟的那筆過濾，重問也只由它排，只留一條。
  if (otherAsking) return;
  otherAsking = true;
  let others;
  try {
    activeRuns = (await api("/api/runs")).running;
    others = activeRuns.filter((item) => item.run_id !== runId);
    renderInputBars();
  } finally {
    otherAsking = false;
  }
  const list = $("other-runs");
  list.replaceChildren(...others.map((item) => {
    const row = document.createElement("li");
    // 伺服器給的那句已經帶方案名與計時，前面只標「另一筆」。
    row.textContent = `另一筆：${item.display_text}`;
    const button = document.createElement("button");
    button.textContent = "改看這一筆";
    button.onclick = () => action(() => follow(item.run_id));
    row.append(button);
    return row;
  }));
  list.hidden = !others.length;
  // 背景那一筆算完了：重讀結果清單，那一份才會標成「算過了」——不讀的話底列照舊說還沒算過，04 結果也看不到它，
  // 一改就照原名存、被伺服器擋下（逐塊審主線第二步「網頁骨架與存檔」高 3，agy A2）。
  // 讀不到就留著那幾個代號，下一次問的時候再讀。
  const ended = [...otherSeen].some(id => !activeRuns.some(item => item.run_id === id));
  let read = !ended;
  if (ended) try { await loadResultList(); read = true; } catch { /* 下一次再讀 */ }
  if (read) otherSeen = new Set(others.map(item => item.run_id));
  // 列著別筆時每兩秒重問一次，算完的那筆就從這裡拿掉，不留過期的「計算中」。
  clearTimeout(otherTimer);
  if (others.length || !read) otherTimer = setTimeout(() => action(showOtherRuns), 2000);
}
async function follow(id) {
  runId = id; $("stop").disabled = false;
  const mine = ++followSeq;
  clearInterval(timer);
  await poll();
  // 等回覆時又換過（連按改看，同一列按兩次也算）：計時器只歸最後那一次排，比號碼不比代號（#796 審查）。
  if (mine !== followSeq) return;
  if (!$("stop").disabled) timer = setInterval(() => action(poll), 1000);
  await showOtherRuns();
}
// sent：存檔時檢查的是按下那一刻抄下來的那一份（#1187）；其餘照表單現況。
// 一把序號 planSeq（單元 6 第二趟，審查發現 2）：每一次在 refreshPlan 開頭取號，頂條、畫圖、丟掉舊回覆都比這一把。
// 不帶 sent 的：等分區縮放（房間尺寸改了，#1266）醒來時已經不是最新那一次，就不送平面圖檢查，直接退出（最新那一次自己會問、會記）；
// 回來時已經不是最新、或表單已換成別份方案（例如開頁途中開機範本那一次晚到），整筆丟掉——不畫、不寫訊息列、不清任何提示。
// 帶 sent 的（存檔、另存、從範本開新的）一律不丟（5c 第三趟，複查第 1 條）：呼叫的人要拿 planProblems 與訊息列講沒存成的原因，
// 照 #1265 單元 5c 以前的做法畫圖、寫訊息列、更新 planProblems，再回伺服器收不收（只有「檢查通過」那一句，出發之後別的回話先寫了就不寫）。
// 不變式：所有請求都結束之後，頂條那一句是最新那一次的結果（最新那一次一定走到 settle），不會停在「檢查中…」。
// 丟錯（連不上、表單收不起來）也記成「沒檢查成」。
// auto：改定一格自動發的那一次（#1265 單元 6，bootInputPage 的 AUTO_CHECK_AREAS）。限制照樣每一次都重問（第二趟發現 1：
// 牆面表單改厚度、流阻也動到限制判決，不另列哪一格要問）。它寫訊息列不清按鈕旁邊那幾句（say 的 besides）；
// 離開一格常常就是去按一顆鈕（儲存、另存、開新的、算）：那顆鈕的回話已經寫進訊息列，之後才回來的這一次只畫圖、記頂條，不寫訊息列。
let planSeq = 0;
// 自動存檔存之前的那一次平面圖檢查：只問伺服器收不收，不動畫面（不換頂條判決的序號、不重問限制、不重畫平面圖、不寫訊息列）。
// 畫面上的判決由改定那一下的自動檢查（refreshPlan）負責；自動存檔要是也走那一條，會把使用者那一次檢查作廢、
// 重畫正在打字的那一格（雲端 verify 三跑看到的）。沒過才照一般那一條畫出來講原因（同一份沒再改就不再問，見 runAutosave；
// 頂條已經寫著同一次改動的「沒過」也不再問，見下面）。
// 照一般那一條＝問表單現況、晚到就丟（不帶 sent）。抄下來之後表單又改過、或換了方案（taken 是 pressedCopy 那一份）：這一份的
// 「沒過」已經不是畫面上那一份的事，改定那一下自己檢查、自己寫頂條，這裡不再問——照抄的那一份再問一次會搶走最新那一把
// 序號，改好之後頂條又換回舊的紅字（#1472、#1473 雲端紅：喇叭 x 從 20 改回 1.2，頂條留著「座標超出房間」）。
// 01 送 /api/plan 預覽時一併帶跟存檔（PUT）同一份 zone_design（只讀不改狀態），伺服器補斜牆材質才跟存檔一致。
function planWithDesign(document, designPayload = null) {
  if (designPayload) return {...document, zone_design: designPayload};
  if (typeof zoneDesign === "undefined" || zoneDesignBroken || !zoneDesign || !designHasContent(zoneDesign)) return document;
  const design = structuredClone(zoneDesign);
  design.scheme_id = document.scheme_id || design.scheme_id || "preview";
  for (const wall of Object.keys(design.zones || {})) {
    const wallZones = document.scene?.surface_zones_by_wall?.[wall];
    const zoneIds = new Set(wallZones ? wallZones.map(zoneKey) : ["whole_wall"]);
    for (const zoneId of Object.keys(design.zones[wall])) if (!zoneIds.has(zoneId)) delete design.zones[wall][zoneId];
    if (!Object.keys(design.zones[wall]).length) delete design.zones[wall];
  }
  if (design.original_scheme_id === design.scheme_id) design.original_scheme_id = null;
  if (design.wall_max_depth_m && !Object.keys(design.wall_max_depth_m).length) delete design.wall_max_depth_m;
  return {...document, zone_design: {settings: design, version: null}};
}
async function autosavePlanCheck(taken) {
  const {response} = await reply(fetch("/api/plan", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(planWithDesign(taken.document, taken.design.payload()))}));
  if (response.ok) return true;
  // 頂條已經寫著這一份、這一次改動的「沒過」（改定那一下的自動檢查畫的）：原因都畫好了，不再問一次——再問會把頂條閃回
  // 「檢查中」（灰）、重問限制再寫回同一句紅字（12-02 #1513 那支合併請求的雲端那一跑，首頁考卷在閃的那一下讀到灰色）。
  const shown = planVerdict.state === "problem" && planShownFor.scheme === scheme && planShownFor.revision === editRevision;
  if (taken.sameEdits() && taken.samePage() && !shown) await refreshPlan(undefined, true);
  return false;
}
let planShownFor = {scheme: null, revision: -1};  // 頂條平面圖那一半是哪一份方案、第幾次改動時問的
async function refreshPlan(sent, auto = false, designPayload = null) {
  const turn = ++planSeq, saidAt = saidCount, asked = {scheme, revision: editRevision};
  const latest = () => turn === planSeq;
  // 只記問表單現況的那幾次（不帶 sent）：帶 sent 的是按下那一刻抄的那一份，晚到時會改寫 planProblems，不算頂條畫的這一份。
  const settle = (state, count, words, problems) => { if (latest()) { if (!sent) planShownFor = asked; planChecked(state, count, words, problems); } };
  // said：這一次出發之後訊息列有沒有別的回話寫進來。quiet：自動那一次只要有就整句不寫（錯誤、問題、通過都一樣）。
  const said = () => saidCount !== saidAt;
  const quiet = () => auto && said();
  planChecking();
  try { return await checkPlan(sent, latest, settle, auto, quiet, said, designPayload); } catch (error) {
    settle("error", 1, errorText(error));
    // 已經不是最新那一次（後面又問過、或換了方案）：跟回覆成功那一條一樣整筆丟掉，訊息列也不寫（審查 #1459 第 1 條）。
    if (!sent && !latest()) return false;
    if (!auto) throw error;
    // 自動那一次連不上、表單收不起來：頂條已經記了；訊息列照上面同一條規矩寫（不清按鈕旁邊那幾句、別的回話先到就不寫）。
    if (!quiet()) say(errorText(error), "notice", false);
    return false;
  }
}
async function checkPlan(sent, latest, settle, auto, quiet, said, designPayload = null) {
  const resize = window.pendingRoomResize();
  if (resize && !sent) {
    await resize;
    if (!latest()) return true;
  }
  // 每次確定的改動都走到這裡：順手重判超過限制的區（#1111；不等它、不鎖頁，晚到的回覆自己丟掉）。
  refreshZoneLimits();
  const asked = scheme;
  const {response, data: plan} = await reply(fetch("/api/plan", {method: "POST",
    headers: {"Content-Type": "application/json"}, body: JSON.stringify(planWithDesign(sent ?? collect(), designPayload))}));
  if (!sent && (!latest() || asked !== scheme)) return response.ok;
  if (!response.ok) {
    shownPlan = plan.plan ?? null;
    if (shownPlan) drawShownPlan();
    else {
      for (const name of ["plan-xy", "plan-xz", "zoom-xy", "zoom-xz", "plan-legend", "plan-detail"])
        $(name).replaceChildren();
      // 圖清掉了：3D 與圖上擺家具那一層照樣聽 plan-drawn（plan 是 null），不留舊的家具。
      $("plan-xy").dispatchEvent(new CustomEvent("plan-drawn", {bubbles: true, detail: {plan: null}}));
    }
    planProblems = plan.problems ? problemLines(plan.problems) : (plan.error || "圖面檢查失敗");
    if (!quiet()) {
      say(planProblems, "notice", !auto);
      // 同一句底列已經寫成可按的那一行（check_state.js，#1264 IA01c 第三刀）：訊息列照寫（存檔、新頁照抄它），不再顯示第二次。
      if (plan.problems?.length) $("messages").dataset.echo = "check";
    }
    settle(plan.problems?.length ? "problem" : "error", plan.problems?.length || 1, planProblems, plan.problems ?? []);
    // 預覽先回、訊息列已經寫了同幾條原因（這一次 quiet、沒有自己寫）：底列這下也寫了，訊息列藏起來（審查 #1459 第 2 條）。
    if (latest() && samePlanProblems($("messages").textContent)) $("messages").dataset.echo = "check";
    return false;
  }
  shownPlan = plan;
  drawShownPlan();
  // 「檢查通過」晚回來時不蓋掉它出發之後才寫的那一句（按鈕的回話、警告），按了才問的那一次也一樣：
  // 換模式那一下問的檢查伺服器慢，回來前已經按了「用第 1 間，下一步」寫了警告，舊的通過不能把它蓋掉。頂條照樣記。
  if (!said()) {
    say(plan.message, "ok", !auto);
    // 「檢查通過」頂條狀態旁那一句已經寫了（check_state.js）：訊息列這一句照寫（存檔、另存照抄它），但不再顯示第二次（home.css）。
    $("messages").dataset.echo = "check";
  }
  settle("ok");
  return true;
}
// 輸入頁上那幾張平面圖現在畫的是哪一份（沒畫是 null）。圖上的字靠量寬度避開彼此，輸入頁藏著的時候量不到：
// 「03 材料」那一頁關掉、輸入頁重新看得到時照同一份再畫一次（zone_overview.js），不必再問伺服器。
let shownPlan = null;
function drawShownPlan() {
  // 01 搜房型時圖上換成搜出來的那一間（room_search.js 排好那一間的圖才給），不然照表單這一份。
  const searched = window.searchShownPlan?.();
  if (window.searchPlanWaiting?.()) return;  // 搜出來那間換了家具、新圖還在路上：等它到了 room_search.js 再畫
  const plan = searched || shownPlan;
  if (plan) drawPlan(plan, {planXY: "plan-xy", planXZ: "plan-xz", zoomXY: "zoom-xy",
    zoomXZ: "zoom-xz", detail: $("plan-detail"), legend: $("plan-legend")});
}
async function poll() {
  // 這一次問的是哪一筆：等回覆的時候可能已經開了另一筆計算（全域 runId 換了），只認問的那一筆。
  const polled = runId;
  const state = await api(`/api/runs/${polled}`);
  if (polled !== runId) return;
  // 主畫面只寫白話的進度；計算程式自己印的英文輸出收進可展開的技術細節，出錯時照樣找得到原文。
  followedState = state;
  activeRuns = activeRuns.filter(item => item.run_id !== polled);
  $("run-state").textContent = state.display_text;

  $("run-log-text").textContent = state.stderr_tail.join("\n") || "沒有留下出錯紀錄";
  renderInputBars();
  if (state.status !== "running") {
    clearInterval(timer);
    if (state.status !== "done") { $("stop").disabled = true; return; }
    // #755：名字放開後，算的可能是改之前的方案（重算舊結果）；先看清單上這一筆的那一列再決定掛不掛。
    let row;
    try {
      row = (await loadResultList()).find((item) => item.run_id === polled);
    } catch (error) {
      if (polled !== runId) return;
      $("stop").disabled = true;
      say(`「${window.aosrName(state.scheme_id)}」算完了，但結果清單讀不到：${errorText(error)}；重新整理頁面後到 04 看`, "notice");
      return;
    }
    if (polled !== runId) return;
    // 訊息寫好才把停止鈕灰掉：停止鈕灰了，畫面上就已經是算完的那一句。
    $("stop").disabled = true;
    // 表單還是算的那一份、開算後也沒改過、清單上那一列在而且沒標「改之前的方案算的」，連結才掛在表單旁邊；
    // 找不到那一列（例如另一個分頁已經封存）也不掛，不能說它跟表單是同一份。
    if (state.scheme_id === openedId && !runEdited && row !== undefined && !row.scheme_text) {
      // 講白話就好：結果檔路徑與 32 位計算代號不印，看結果交給頁底的「算好了 ▸ 看結果」連結。
      say(`「${window.aosrName(state.scheme_id)}」算完了，按頁底的「看結果」`, "ok");
      $("result-link").href = state.result_url;
      $("result-link").hidden = false;
      $("result-stale").hidden = true;
    } else {
      say(`「${window.aosrName(state.scheme_id)}」算完了；表單上現在不是算的那一份（開算後改過、換了方案，或算的是改之前的方案），結果在 04`, "notice");
    }
    renderInputBars();
  }
}
async function action(work) {
  // 只印伺服器給的中文訊息，不帶 JS 的英文字首「Error: 」。
  try { await work(); } catch (error) { say(errorText(error), "notice"); }
}
const AUTO_CHECK_AREAS = ["room-fields", "speakers", "receivers", "scattering", "use-scattering", "source-model",
  "furniture-sofa-fields", "furniture-table-fields", "furniture-cloud-fields", "cabinet-fields", "walls"];
async function bootInputPage() {
  const linked = linkToSavedRoom().catch(() => false);  // 認不出來就照舊從範本起頭，不准拖垮開頁
  const example = await api("/api/example");
  inputDefaults = await api("/api/input-defaults");
  await loadZoneLibrary();
  fixedWallDefaults = structuredClone(example.scheme.scene.impedance_pa_s_per_m_by_wall);
  startupWallDefaults = structuredClone(fixedWallDefaults);
  // 名稱表載不到也照樣畫表單（列名退回代號）；說明寫在第 1 段右卡自己的一行（座標輸入摺疊的上面），
  // 不寫訊息列（訊息列等一下就被「檢查通過」蓋掉，畫面上只剩代號配綠字）。
  // 那一行只講白話；為什麼載不到（伺服器的話、瀏覽器的英文原文）收在底下摺起來的技術細節。
  try { labels = await api("/api/labels"); } catch (error) {
    const cause = error instanceof Error && error.cause !== undefined ? `；瀏覽器原文：${errorText(error.cause)}` : "";
    $("labels-technical").textContent = `原因：${errorText(error)}${cause}`;
    $("labels-notice").hidden = false;
  }
  $("feature-note").textContent = example.feature_match_note;
  $("rho-c").textContent = example.rho_c_label;
  // 網址指名要開哪一份、那一份也真的在（#2262）：直接開它，不先拿開機範本畫一遍、檢查一遍。其餘照舊從範本起頭：
  // 沒指名、指名的不在、清單讀不到，後面都可能要拿範本墊著（空畫面、往下試別份）。
  startupTemplate = example.scheme;
  const direct = await linked;
  if (!direct && !await loadStartupTemplate()) return;
  // 按鈕先綁：下面任一份清單載入失敗，也不能讓整頁按鈕都沒反應。
  // 表單任一格改了都重問阻抗倍數：別格空著時倍數會清掉，那一格補好就要回來。
  for (const id of ["room-fields", "walls", "scattering", "speakers", "receivers", "source-model", "use-scattering",
                    "furniture-sofa-fields", "furniture-table-fields", "furniture-cloud-fields", "cabinet-fields"]) {
    $(id).addEventListener("input", markStale);
    $(id).addEventListener("input", () => action(updateMultiples));
    $(id).addEventListener("input", () => action(updateInputPreview));
  }
  // 任何表單編輯（含範圍／切角／門窗格輸入）都加編輯版次，等採用回覆期間使用者手動改的贏。
  for (const kind of ["input", "change"]) {
    $("input-setup")?.addEventListener(kind, event => {
      if (!event.target?.closest?.("#room-search-go")) ++formEditRevision;
    }, true);
  }
  // 改了就自動檢查（#1265 單元 6）：這幾格改定（離開那一格、按 Enter，瀏覽器發 change）就重問平面圖與限制，不用再按「檢查」。
  // 規則只有一條：改到方案的才發（第二趟發現 3）。自己有交接的那幾格（onchange：換種類、套預設、家具勾選）交接完自己問，
  // 這裡不再多問一次；還沒套用的實測草稿不改方案，它的 change 在草稿那一塊就攔下（measured.js），走不到這裡。
  // 尺寸那一格改定時先把喇叭與聆聽點挪好（捕獲階段：排在自動檢查與分區縮放前面，兩邊問的都是挪好的座標）。
  $("room-fields").addEventListener("change", followRoomResize, true);
  $("receivers").addEventListener("change", followPrimaryMove, true);
  for (const id of AUTO_CHECK_AREAS) $(id).addEventListener("change", event => {
    if (event.target instanceof HTMLElement && event.target.onchange) return;
    autoCheck();
  });
  $("walls").addEventListener("input", event => {
    if (!event.target.matches("[data-layer-field]")) return;
    collectWallMaterials();
    for (const name of formWalls()) if (["assembly", "measured_impedance"].includes(wallMaterial(name).kind) && !measuredDrafts[name]) showPresetState(name);
    // 原本那一面變了：右欄「選的跟原本一樣」那一句、牆那一行「原本的牆：…」照現在的寫（#1265 單元 3 之二收尾第二趟 B2）。
    window.refreshWallSection();
  });
  for (const id of ["walls", "elevation-panel"]) $(id).addEventListener("focusout", relabelWallsOnLeave);
  document.addEventListener("pointerdown", () => { pressing = true; }, true);
  for (const kind of ["pointerup", "pointercancel"]) document.addEventListener(kind, relabelWallsAfterPress, true);
  $("use-speaker-setup").onchange = () => action(() => editInput("setup", $("use-speaker-setup").checked));
  $("speaker-kind").onchange = () => action(() => editInput("speaker_kind", $("speaker-kind").value));
  $("speaker-mount").onchange = () => action(() => editInput("mount", $("speaker-mount").value));
  $("representative").onchange = () => action(() => editInput("representative", $("representative").checked));
  for (const name of Object.keys(inputDefaults.shortcuts)) {
    $(`shortcut-${name}`).textContent = `${inputDefaults.shortcuts[name].label}模式`;
    // 已經亮著就不動：再按一次快捷會把自己改過的書桌、沙發換回預設（02 同一條，Astra 審 #1557 第 2 條）。
    $(`shortcut-${name}`).onclick = () => action(() => (inputPreview?.room_facts?.posture === name ? null : editInput("shortcut", name)));
  }
  setInterval(() => runAutosave(), AUTOSAVE_MS);
  // 離開 04 的那一刻：網址拿掉 A、B，下一次進來再看一次要不要列全部房間（drawResultsPage）。
  new MutationObserver(() => { if ($("results-drawer").hidden) { scopeForPicks = true; picksToUrl(); } })
    .observe($("results-drawer"), {attributes: true, attributeFilter: ["hidden"]});
  bindBars();
  $("new-scheme").onsubmit = event => { event.preventDefault(); action(newFromTemplate); };
  // 「開一份新的」還沒做完（newSchemePending）：那一塊 inert，頁面程式按「取消」也不關（不變式一）。
  $("new-scheme-cancel").onclick = () => {
    if (newSchemePending) return;
    closeBarBoxes(); $("scheme-menu-button").focus();
  };
  // 新名字一邊打一邊看：打了收不下的字（中文、空格、/ 之類）就先在旁邊說，不用等按下去才知道。
  for (const [field, note, hint] of [["new-scheme-id", "new-scheme-note", newNameHint.replace("「新名字」", "「新方案的名字」")]])
    $(field).addEventListener("input", () => {
      // 「開一份新的」還沒做完：那一塊 inert，程式寫進名字格也不換提示欄（它等一下要寫結果，不變式一）。
      if (field === "new-scheme-id" && newSchemePending) return;
      const typed = $(field).value.trim();
      const refused = typed !== "" && !newNameShape.test(typed);
      sayBeside(note, refused ? hint : "", refused ? "notice" : "");
    });
  $("calculate").onclick = () => action(async () => {
    const press = bottomPressed();
    if (inputBusy) { say(`${busyWords}，這一次沒有開算；等它做完再按一次`, "notice"); return; }
    const sent = calcIsSending();
    try {
    // 鎖涵蓋「存＋開算」整段：開算的是存下去的那一份（按下那一刻表單上那一份），不是那時畫面上的。
    // 中間重讀清單也在鎖裡（跟改動前同一個順序：存、重讀清單、開算、馬上問第一次進度）。
    // 存之前那一次平面圖檢查沒過（含連不上）：沒存、沒送，storeThen 停在問題上。限制只擋搜尋，這裡不看。
    const state = await storeThen(press, async stored => {
      await refreshAfterSave(stored.message);
      const version = usableVersion(stored.version);
      if (!version) throw new Error(
        `方案「${stored.id}」在存好之後又被改過（可能是別的分頁存的），這一次沒有開算；請重新打開或重新整理這一頁重看過再算`);
      return api("/api/runs", "POST", {scheme_id: stored.id}, {"If-Match": version});
    });
    if (!state) return;
    followedState = state;
    $("run-log").open = false;
    $("result-link").hidden = true;
    $("result-stale").hidden = true;
    sent();  // 開算了：同一次重畫就從「送出中」換成「已跑 N 秒」
    await follow(state.run_id);
    } finally { sent(); }  // 沒存成、檢查擋下、伺服器不收：放掉，頁底回到原本那兩顆
  });
  $("stop").onclick = () => action(async () => { await api(`/api/runs/${runId}/stop`, "POST"); await poll(); });
  if (!direct) await refreshPlan();
  // 方案清單讀不到要記下來：不准跟「真的一份都沒有」混成同一個空清單（#1265 單元 5b）。
  let listProblem = null;
  try { await loadSchemeList(); } catch (error) { listProblem = errorText(error); }
  for (const load of [loadResultList, resumeRuns]) await action(load);
  // 已存的方案一份都沒有（網址帶的那一份當然也不在）或清單讀不到：整頁換成空畫面，不把藏著的開機範本攤出來。
  // 網址帶了名字（?scheme=、?zones=）而一份方案都沒有：那一句寫在空畫面卡片上，不寫頂條「打開」旁邊——房間名字那顆
  // 在空畫面看不到（5c 第二趟，設計洞 5）。清單讀不到時不知道有沒有那一份，不講。
  if (listProblem !== null || !schemeNames.length) {
    if (!await loadStartupTemplate()) return;
    enterEmptyStart(listProblem, [], listProblem === null ? missingFromLink() : []);
    return;
  }
  await openStartScheme();
}
// 開機範本：表單上還沒有任何一份時才換上（網址指名的那一份直接開，用不到它）。
let startupTemplate = null;
async function loadStartupTemplate() {
  return Boolean(scheme) || changeInputScheme(async () => startupTemplate);
}
// 網址帶的那一份（?scheme=、?zones=；?zones= 開好之後再進「03 材料」）。
function linkedScheme() {
  const params = new URLSearchParams(location.search);
  const zones = params.get("zones");
  return {zones, asked: zones || params.get("scheme")};
}
// 開頁先認網址指名的那一份在不在，回在不在。沒有存成方案的名字（原牆基準）：網址換成算出它的那一間（app_shell.js 的 aosrRoomOf），
// 不去開最近存的別份。清單讀不到就當不知道，照舊走。
async function linkToSavedRoom() {
  const {zones, asked} = linkedScheme();
  if (!asked) return false;
  const names = await api("/api/schemes").then(data => data.schemes, () => []);
  if (names.includes(asked)) return true;
  const {room} = names.length ? await window.aosrRoomOf(asked) : {};
  if (!names.includes(room)) return false;
  const url = new URL(location.href);
  url.searchParams.set(zones ? "zones" : "scheme", room);
  history.replaceState(history.state, "", url);
  window.rememberLastScheme(room);
  return true;
}
// 網址帶的名字不在清單裡那一句（沒帶、或在清單裡就沒有）。
function missingFromLink() {
  const {asked} = linkedScheme();
  return asked && !schemeNames.includes(asked) ? [`沒有打開「${asked}」：已存的方案裡沒有這一份（可能刪掉了或改了名字）`] : [];
}
// 有存過的方案時開頁先開哪一份（#1265 單元 5c）：網址帶的那一份（?scheme=、?zones=）在清單裡就先開它；沒帶、帶了不在、
// 或它打不開，照選單「最近的方案」同一個排序（home.js 的 schemesNewestFirst）從最近存的那一份往下試，開好一份為止。
// 門（body 的 data-input-start）一直關著、inputReady 不設，表單上那份開機範本一刻都不露出來；開好了才開門。
// 一份都打不開：進空畫面，卡片上寫每一份為什麼沒打開。沒打開的原因（網址那一份不在、哪一份打不開）等開好那一份之後
// 一次寫在「打開」旁邊：打開途中的圖面檢查會清掉旁邊的字（say）。
async function openStartScheme() {
  const {zones, asked} = linkedScheme();
  // missing：網址帶的名字不在清單裡；unopened：試過、打不開的那幾份（全都打不開時卡片上的份數只算這些）。
  const missing = missingFromLink();
  const unopened = [];
  const order = schemesNewestFirst();
  const tries = asked && schemeNames.includes(asked) ? [asked, ...order.filter(name => name !== asked)] : order;
  for (const name of tries) {
    // 開頁途中頁面程式動了表單、那一筆還在路上（使用者按不到：門關著）：等它做完再開，不把「上一個動作還沒做完」
    // 當成這一份打不開、也不往下一份跳。
    while (inputBusy) await new Promise(resolve => setTimeout(resolve, 50));
    let opened = false;
    try { opened = await openScheme(name, false, true); } catch (error) {
      // 已經換成這一份、只是之後接進度或圖面檢查丟錯：算打開了，原因留在訊息列（同 newSchemeSteps 的判法）。
      opened = openedId === name;
      if (opened) say(errorText(error), "notice");
      else { $("messages").textContent = errorText(error); delete $("messages").dataset.echo; }
    }
    // 原因是 changeInputScheme 寫進訊息列的那一句（門關著時不帶「保留原方案」），只留原因本身。
    if (!opened) {
      unopened.push(`沒有打開「${name}」：${$("messages").textContent.replace(/^方案與預覽換不過去(，請重新載入頁面)?：/u, "")}`);
      if (!await loadStartupTemplate()) return;  // 指名的那一份打不開：往下試別份之前先有一份墊著
      continue;
    }
    // openScheme 回來時這一份的平面圖已經回來（晚到的舊平面圖由 refreshPlan 的序號丟掉）。下面這一串中間沒有等待點：
    // 先寫「打開」旁邊那一句、開該開的那一頁，最後才開門、設 inputReady——inputReady 是「全部就緒」（5c 第二趟，設計洞 4）。
    const said = [...missing, ...unopened];
    if (said.length) sayBeside("open-note", `${said.join("；")}。先開了「${name}」；要別份按頂條房間名字另選`, "notice");
    // 網址停在 03（重新整理、從別頁點「03 材料」）也進「03 材料」：那是 03 的第一層（#1342）。
    // 開的不是指定的那一份時停在輸入頁：「打開」旁邊那一句寫著換了哪一份，總覽會把它整個蓋住。
    const toZones = !said.length && ((name === asked && zones) || document.body.dataset.step === "03");
    if (toZones) window.openZoneOverview();
    showInputPage();
    // 捲動要在開門之後：門關著時第 1 段藏著，捲不過去。
    if (asked && !toZones) $("scheme-section").scrollIntoView();
    return;
  }
  // 一份都沒打開：每一份的原因都寫在卡片上（quiet：「打開」旁邊本來就沒寫）。
  enterEmptyStart(null, unopened, missing);
}
// 別頁頂列的「開新房間」帶 ?new 過來：開好最近那一份之後直接打開範本那一塊（空畫面卡片上本來就是那一塊），網址不留 ?new。
function openNewRoomFromLink() {
  const url = new URL(location.href);
  if (!url.searchParams.has("new")) return;
  url.searchParams.delete("new");
  history.replaceState(history.state, "", url);
  if (!document.body.dataset.inputStart) $("choose-template").click();
}
// 別頁房間選單的「複製一份」「刪掉」「救回刪掉的」（app_shell.js）帶 ?room= 過來：開好指名的那一間才做；沒開成那一間就不做
// （原因已經寫在「打開」旁邊），不會動到別間。網址不留 ?room，重新整理不會再做一次。
function roomActionFromLink() {
  const url = new URL(location.href), act = url.searchParams.get("room"), asked = url.searchParams.get("scheme");
  if (!act) return null;
  url.searchParams.delete("room");
  history.replaceState(history.state, "", url);
  if (act === "archived") return showArchived();
  if (document.body.dataset.inputStart || !asked || openedId !== asked) return null;
  if (act === "copy") return copyScheme();
  if (act === "delete") return archiveScheme(asked);
  return null;
}
window.addEventListener("DOMContentLoaded", () => action(async () => {
  try { await bootInputPage(); } catch (error) { say(errorText(error), "notice"); }
  openNewRoomFromLink();
  await roomActionFromLink();
  // 開頁沒走到判定（範例、預設值讀不到，或表單換不上去）：門不開，訊息列藏在門後，原因改寫在「讀取中…」那一行。
  if (document.body.dataset.inputStart !== "loading") return;
  $("boot-note").textContent = `這一頁沒有讀完：${$("messages").textContent}；先確認本機的網頁伺服器開著，再重新整理這一頁。`;
  $("boot-note").className = "notice";
  drawResultsPage();  // 房間開不成，算過的結果照樣看得到
}));
