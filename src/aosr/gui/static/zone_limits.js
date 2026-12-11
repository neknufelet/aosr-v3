/* 超過限制的區塊標紅（#1111，#1082 第 1-4 段）：每次確定的改動之後（切完一面、換了做法或材料、改了深度上限、
   改了房間尺寸、打開方案、改了第 1 段任一格，#1265 單元 6 起不再有「檢查」鈕）把表單現在的樣子與設計設定交伺服器判（/api/zone-limits），回來的每一條照原文
   寫在那一區旁邊；紅的擋「開始挑材料」（開跑那邊伺服器也照同一把再擋一次）。判法只在伺服器一份，這裡只畫。
   不從每個輸入事件發（房間、喇叭、座位每打一個字都會觸發），不鎖頁；晚到的回覆照世代號丟掉。
   回覆到的時候使用者正在立面圖那一區的某一格打字、或正在拖框：先不重畫（重畫會換掉那一格或那張圖，打到一半的字、
   拖到一半的框就沒了），離開那一格、放開滑鼠再畫。 */
let zoneLimits = null;
let zoneLimitsGeneration = 0;
let zoneLimitsReceived = 0;  // 收下的是第幾次的判決（最新那次回來才收）
let zoneLimitsShown = 0;     // 畫面上畫的是第幾次的判決；等於 zoneLimitsGeneration 表示最新的一次已經畫上去
let zoneLimitsRequest = Promise.resolve();
let zoneLimitsAfterDrag = 0; // 拖框中收下、放開滑鼠才畫的那一次
let zoneLimitsAfterTyping = 0; // 游標在立面圖輸入格中收下、離開才畫的那一次
let limitPointerDown = false;
// 判決在路上（#1265 單元 3 之二第二趟追加第 1 條）：切牆、清掉、復原、改做法這幾條路先重畫、後重問（refreshPlan 才叫
// refreshZoneLimits），中間那一下收著的判決對的是舊切法、舊做法。重畫之前先 staleZoneLimits() 標好：這之前收的判決不算數，
// 要等之後新問的那一次回來。配對（zone_overview.js 的 readPairing）、立面圖的鏡像（elevation.js 的 symmetryResult）、
// 右欄那一區的上限（wall_section.js 的 capWords／noCapWords）、逐組上限（depthTargetLines）都看 zoneLimitsFresh() 這一個訊號。
let zoneLimitsFloor = 0;
const DEPTH_LEVEL_WORDS = {zone: "這一塊", wall: "這面牆", room: "房間預設"};

// 這一區的格子判決回來會重畫：立面圖那一區（第 2 段整段，#1265）。房間與每面牆的總厚度上限兩格拿掉了（老闆 11-29：
// 深度只在每一區設）。
const LIMIT_TYPING_AREAS = "#elevation-panel";
// 牆面表單（第 2 段「換原本的牆」打開的那一塊，#1265 搬進立面圖那一區）不在內：判決重畫不換它的格子，
// 以前它在立面圖那一區外面，打字不延後判決、也不被放回焦點反白。
function inLimitArea(node) { return Boolean(node?.closest?.(LIMIT_TYPING_AREAS)) && !node.closest("#walls"); }
// 游標在立面圖那一區的輸入格裡（不論值改過沒有，照 #1145 不變式）：先不重畫，離開這些格子才補畫；
// 格間移動（Tab、點另一格標籤）仍在輸入格裡，也不換掉那一格，原本的反白與游標位置都保住。
function limitTypingBox(node) {
  return (node instanceof HTMLInputElement && node.type !== "checkbox"
    || node instanceof HTMLTextAreaElement || node instanceof HTMLSelectElement) && inLimitArea(node);
}
function typingInElevation() {
  const active = document.activeElement;
  return limitTypingBox(active) ? active : null;
}
function showZoneLimits(generation, nextFocus = null) {
  if (generation !== zoneLimitsGeneration) return;
  zoneLimitsShown = generation;
  const active = nextFocus instanceof Element ? nextFocus : document.activeElement;
  const focused = active?.id && inLimitArea(active) ? active.id : null;
  if (typeof renderElevation === "function") renderElevation();
  // 01 門窗那一列認自製門窗要看 03 選料的判決（picked_constructions）：判決到了也重畫，不然開頁那一下判決還沒到、
  // 自製窗一直不算開口（逐塊審主線第二步「材料庫與設計器」高 6）。正在打門窗尺寸時它自己延後。
  window.renderInitialMaterials?.();
  if (!focused) return;
  const again = document.getElementById(focused);
  again?.focus();
}
function flushDeferredZoneLimits(target = document.activeElement) {
  const generation = zoneLimitsAfterTyping;
  if (!generation || limitPointerDown || limitTypingBox(target)) return;
  zoneLimitsAfterTyping = 0;
  if (window.elevationDrawing?.()) { zoneLimitsAfterDrag = generation; return; }
  showZoneLimits(generation, target);
}

// 頂條那一句（check_state.js）跟著這三個點換：標「之前收的不算數」、送出新的一次、收下最新那一次。
function staleZoneLimits() { zoneLimitsFloor = zoneLimitsGeneration + 1; renderCheckState(); }
function zoneLimitsFresh() { return Boolean(zoneLimits) && zoneLimitsReceived === zoneLimitsGeneration && zoneLimitsReceived >= zoneLimitsFloor; }
function refreshZoneLimits() {
  zoneLimitsRequest = checkZoneLimits();
  // 畫著的是一份沒做成的判決（鏡子那一句寫「沒確認成」）：新的一次已經出去了，那一句先改回「正在確認」（#1265 單元 3 之二收尾
  // 第二趟 B4 之一）。只重寫那一句、不整頁重畫；做成的判決照舊等新的回來才換（每次重問都閃一下更糟）。
  if (zoneLimits?.status !== "checked") window.refreshAxisWords();
  return zoneLimitsRequest;
}
// 「開始挑材料」要的是最新那次的判決：還在路上就等它回來（不會丟錯：檢查失敗也是一份判決）。
// 不 await 手上那一個請求（逐塊審主線第五步 Astra M9：那一個一直不回、較新的一次卻已經收下時會死等；它早就回來了的話再 await
// 只讓出微任務、不讓出事件迴圈，整頁卡死，雲端考卷關分頁時卡住 30 分鐘），也不定時回頭看：等的人掛進 zoneLimitsWaiters，
// 判決收下的那一刻（checkZoneLimits）叫醒，醒了照 zoneLimitsFresh 判是不是要的那一份。
// 標了「之前收的不算」、新的一次還沒送出去（staleZoneLimits 之後、refreshZoneLimits 之前）也照樣等（agy N6：修前那一下立刻回舊判決，
// 「開始挑材料」與選區照舊判決放行）：等的是 zoneLimitsFresh 那一個訊號，跟配對、鏡子、右欄上限看的同一個。
// 整段最多等跟搜尋頁一樣久（app_shell.js 的 LEAVE_WAIT_MS）：等到了還沒收下最新那一次，回一份「沒檢查成」的判決
// （late，不寫進 zoneLimits），呼叫的人照「沒檢查成」講、放開鎖，不讓整頁一直鎖著。
function lateZoneLimits() {
  return {status: "error", message: "限制檢查等了一陣子還沒回來", late: true, red: 0, zones: {}, walls: {}, caps: {}, refusals: []};
}
const zoneLimitsWaiters = new Set();
function wakeZoneLimitsWaiters() { for (const wake of [...zoneLimitsWaiters]) wake(); }
function settledZoneLimits() {
  if (zoneLimitsFresh()) return Promise.resolve(zoneLimits);
  return new Promise(resolve => {
    const done = verdict => { clearTimeout(timer); zoneLimitsWaiters.delete(wake); resolve(verdict); };
    const wake = () => { if (zoneLimitsFresh()) done(zoneLimits); };
    const timer = setTimeout(() => done(lateZoneLimits()), window.LEAVE_WAIT_MS);
    zoneLimitsWaiters.add(wake);
  });
}
function zoneLimitsDragEnded() {
  const generation = zoneLimitsAfterDrag;
  zoneLimitsAfterDrag = 0;
  if (!generation) return;
  if (typingInElevation()) { zoneLimitsAfterTyping = generation; return; }
  showZoneLimits(generation);
}
async function checkZoneLimits() {
  zoneLimitsGeneration += 1;
  const generation = zoneLimitsGeneration;
  renderCheckState();
  let result;
  try {
    const document = wallDocument();
    const {response, data} = await reply(fetch("/api/zone-limits", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({scheme: document, design: zoneDesign, include_candidate_rows: true})}));
    result = response.ok ? data : {status: "error", message: data.error || "限制檢查失敗", red: 0, zones: {}, walls: {}, caps: {}, refusals: []};
  } catch (error) {
    result = {status: "error", message: `限制檢查沒有做成：${errorText(error)}`, red: 0, zones: {}, walls: {}, caps: {}, refusals: []};
  }
  if (generation !== zoneLimitsGeneration) return;
  zoneLimits = result;
  zoneLimitsReceived = generation;
  wakeZoneLimitsWaiters();  // 等判決的（settledZoneLimits）照這一份判要不要醒
  renderCheckState();
  if (typingInElevation()) { zoneLimitsAfterTyping = generation; return; }
  if (window.elevationDrawing?.()) { zoneLimitsAfterDrag = generation; return; }
  showZoneLimits(generation);
}
function zoneLimitLines(wall, key) { return zoneLimits?.zones?.[wall]?.[key] ?? []; }
function wallLimitLines(wall) { return zoneLimits?.walls?.[wall] ?? []; }
function zoneIsRed(wall, key) { return zoneLimitLines(wall, key).some(line => line.level === "red"); }
function wallIsRed(wall) { return wallLimitLines(wall).some(line => line.level === "red"); }
function zoneCap(wall, key) { return zoneLimits?.caps?.[wall]?.[key] ?? null; }
function limitsRedCount() { return zoneLimits?.red ?? 0; }

// 「每一組都放不下」那一句（depth_no_group）後面逐組列為什麼，一長串（KKT 12-01：先講結果）：結論那一句照寫，
// 逐組的收進「看每一種為什麼」。伺服器那一句不改（開跑擋的也是它）。
function limitParts(line) {
  const at = line.code === "depth_no_group" ? line.text.indexOf("：") : -1;
  return at < 0 ? {head: line.text, rest: []} : {head: line.text.slice(0, at), rest: line.text.slice(at + 1).split("；")};
}
function limitLine(line, id) {
  const {head, rest} = limitParts(line);
  const item = document.createElement(rest.length ? "div" : "p");
  item.className = `limit-${line.level}`;
  if (id) item.id = id;
  if (!rest.length) { item.textContent = head; return item; }
  const words = document.createElement("p"); words.textContent = head;
  item.append(words, limitsDetails(rest, "看每一種為什麼"));
  return item;
}
function limitLinesBlock(lines, idPrefix) {
  const block = document.createElement("div"); block.className = "limit-lines";
  lines.forEach((line, index) => block.append(limitLine(line, `${idPrefix}-${index}`)));
  return block;
}

// 填公分的深度格共用的換算（#1265：輸入頁兩格與「這間房貼什麼」那一頁的「最深」同一支）：先驗原數，再記到公釐，
// 回公尺；不收（不是數字、不到 0.1 公分、0 或負的）回 NaN。空白怎麼算由各格自己定，這裡不收空白。
function depthFromCentimetres(text) {
  const centimetres = Number(text);
  if (!(centimetres >= 0.1)) return NaN;
  const millimetres = Math.round(centimetres * 10);
  return Number.isFinite(millimetres) ? millimetres / 1000 : NaN;
}
// 數字格裡的公分（#1265 單元 3 審查真錯 1）：數字格收不下千分位逗號（「1,000」會變空白、又被當成正在打字），
// 格子的值一律用這一支；給人看的字照用 centimetres（帶千分位）。
function centimetresBox(metres) { return String(Math.round(metres * 1000) / 10); }
// 公分深度格填的是什麼（「這間房貼什麼」小框的「最深」用這一支判法，#1265 單元 3 審查真錯 2）：
// 瀏覽器讀不出來（unreadable＝validity.badInput，例如打了 --1，這時 value 是空字串）NaN，不當成空白；
// 空白 null；其餘照 depthFromCentimetres（不收回 NaN）。
function depthBoxValue(text, unreadable) {
  if (unreadable) return NaN;
  const trimmed = text.trim();
  return trimmed === "" ? null : depthFromCentimetres(trimmed);
}
// 不收時那一句（同一支寫）：subject 是哪一格，blank 是那一格空白的意思（各格自己的）。
function depthRefusedWords(subject, blank) { return `${subject}要填大於 0 的數字（公分，最少 0.1）；空白${blank}`; }
// 交給搜尋的區（#1082 段 2-4）：「個案上限…每一組跟自己的上限取較嚴」那半句，接准用的每一組各自的生效上限、哪一條擋住；
// 放不下的那一組標出來（橘字，搜尋不換過去）。伺服器逐組寫好一句（zoneLimits.caps[牆][區].targets）。
// #1265 單元 3 之二第 C 條起畫在第 2 段右欄那一區底下（wall_section.js）；整頁一份、id 照舊。
// 沒有逐組的（固定的區、沒給上限的）回空的：那一區的上限照右欄那一句（capWords、noCapWords）寫。
// 判決在路上就不畫上一版的（做法剛改、最深剛改、切法剛換，那幾行對的是舊的）。不另判做法（#1265 單元 3 之二收尾）：
// 伺服器只替最佳化材料的區寫 targets（zone_limits.py 的 zone_limits，mode == "search" 那一段），判決新鮮時它看的就是
// 現在這一份做法——改做法的每一條路（小框套用、切牆、清掉再復原）重畫之前都先 staleZoneLimits()，換方案把判決清成 null。
// 一組都放不下、整區紅的時候（那一區有 depth_no_group 那一條紅）不畫（#1265 單元 3 之二收尾第二趟 A）：那一條紅字就是伺服器把
// 每一組這一句接起來（zone_limits.py 的 no_group_words），已經寫在這一區底下（limit-<牆>-<區>-<i>），再列一次是同一件事寫兩遍。
// 留紅字那一份：它是擋住的原因（開跑那邊擋的也是這一句），而且開頭那半句「這一區什麼都貼不上」只有它講；上限從哪裡來，
// 每一組那一句裡有（「（房間預設的上限）」），右欄那一區那一句也寫（capWords）。認法照那一條的代號，不比對字。
// 不紅、只有幾組放不下的區照畫：那幾行告訴人搜尋會跳過哪幾組。
const NO_GROUP_FITS = "depth_no_group";
function depthTargetLines(wall, key) {
  if (!zoneLimitsFresh()) return [];
  if (zoneLimitLines(wall, key).some(line => line.code === NO_GROUP_FITS)) return [];
  const cap = zoneCap(wall, key), targets = cap?.targets ?? [];
  if (!targets.length) return [];
  const now = document.createElement("p"); now.className = "note"; now.id = `depth-cap-${wall}-${key}`;
  now.textContent = `個案上限 ${shownNumber(cap.value_m)} 公尺（${DEPTH_LEVEL_WORDS[cap.level]}）；每一組跟自己的上限取較嚴：`;
  return [now, ...targets.map((target, index) => {
    const line = document.createElement("p");
    line.className = target.usable ? "note" : "limit-warn";
    line.id = `depth-target-${wall}-${key}-${index}`;
    line.textContent = target.text;
    return line;
  })];
}
// 擋下的每一條（zoneLimits.refusals）屬於誰：照伺服器排的順序從回覆本身認（zone_limits.py 的 zone_limits 最後那幾行：最上層
// ＝design 每一條、整面紅的＝walls 逐面、各區紅的＝zones 逐面逐區），不比對字串（#1265 單元 3 之二收尾第二趟 A；伺服器考卷
// test_gui_zone_limits.py 的 test_refusals_come_in_the_order_the_reply_itself_lays_out 釘住這個排法）。回每一面整面那一段、
// 那一面各區那一段各是 refusals 的第幾條到第幾條（[起, 迄)）。面的代號不是數字，物件照回覆的順序走；同一面裡區的先後不用（區代號
// 可以是純數字，瀏覽器會把它排到前面），只算那一面各區一共幾條。
function refusalSpans() {
  const reds = lines => lines.filter(line => line.level === "red").length;
  const spans = {walls: {}, zones: {}};
  let at = zoneLimits.design.length;
  for (const [wall, lines] of Object.entries(zoneLimits.walls)) spans.walls[wall] = [at, at += reds(lines)];
  for (const [wall, items] of Object.entries(zoneLimits.zones)) {
    spans.zones[wall] = [at, at += Object.values(items).reduce((sum, lines) => sum + reds(lines), 0)];
  }
  return spans;
}
// 超過限制只講一次（KKT 12-01：同一件事左欄、主區、上下各講一遍，還夾著內部代號）：一行結論；哪幾處收在點開之後，
// 同一面同一句的區併成一句、照畫面上的號碼與名字叫（不露 z2、auto1 這種代號）。那一面已經寫在各區底下的不再列。
const LIMITS_RED_WORDS = "標紅的區超過限制，改好才能開始挑材料";
// 標紅的不一定是超過限制（雲端新增 C-3）：准用清單裡材料庫找不到的代號（伺服器那一條的代號 allowed_unknown）也標紅、也擋開跑，
// 但那是材料不在了，照實講；兩種都有就兩件事都講。認法照伺服器那一條的代號，不比對字。
const MISSING_RED_CODE = "allowed_unknown";
const MISSING_RED_WORDS = "准用清單有材料庫找不到的材料（可能刪了），拿掉或換一筆才能開始挑材料";
const BOTH_RED_WORDS = "標紅的區超過限制，准用清單也有材料庫找不到的材料，改好才能開始挑材料";
function redLineCodes() {
  const lines = [...(zoneLimits?.design ?? []), ...Object.values(zoneLimits?.walls ?? {}).flat(),
    ...Object.values(zoneLimits?.zones ?? {}).flatMap(items => Object.values(items).flat())];
  return lines.filter(line => line.level === "red").map(line => line.code);
}
function limitsRedWords() {
  const codes = redLineCodes(), missing = codes.filter(code => code === MISSING_RED_CODE).length;
  return !missing ? LIMITS_RED_WORDS : missing === codes.length ? MISSING_RED_WORDS : BOTH_RED_WORDS;
}
// 頂條那一顆字（check_state.js）同一種分法：條數照伺服器數的（count），其中幾條是材料庫找不到照代號數。
function limitsRedHead(count) {
  const missing = redLineCodes().filter(code => code === MISSING_RED_CODE).length, over = count - missing;
  if (!missing || missing > count) return `${count} 條超過限制`;
  return over > 0 ? `${over} 條超過限制、${missing} 條材料庫找不到` : `${missing} 條材料庫找不到`;
}
// 「這間房貼什麼」那一頁「開始挑材料」底下那一小句（zone_overview.js）同一種分法。
function limitsRedWhy() {
  const codes = redLineCodes(), missing = codes.filter(code => code === MISSING_RED_CODE).length;
  return !missing ? "有超過限制的區要先改" : missing === codes.length ? "准用清單有找不到的材料要先處理" : "有超過限制或找不到材料的區要先改";
}
function limitGroups(skip = () => false) {
  const groups = new Map();
  const add = (wall, text, name) => {
    const at = `${wall}\u0000${text}`;
    if (!groups.has(at)) groups.set(at, {wall, text, names: []});
    if (name) groups.get(at).names.push(name);
  };
  for (const line of zoneLimits?.design ?? []) if (line.level === "red") add("", line.text, "");
  for (const [wall, lines] of Object.entries(zoneLimits?.walls ?? {})) {
    if (skip(wall, null)) continue;
    for (const line of lines) if (line.level === "red") add(wall, limitParts(line).head, "");
  }
  for (const [wall, items] of Object.entries(zoneLimits?.zones ?? {})) {
    const number = key => zoneLabels(wall).get(key)?.number ?? 0;
    for (const [key, lines] of Object.entries(items).sort(([a], [b]) => number(a) - number(b))) {
      if (skip(wall, key)) continue;
      const label = key === "whole_wall" ? null : zoneLabels(wall).get(key);
      const name = key === "whole_wall" ? "整面" : label ? `${label.numberText}「${label.name}」` : "一區";
      for (const line of lines) if (line.level === "red") add(wall, limitParts(line).head, name);
    }
  }
  return [...groups.values()].map(({wall, text, names}) =>
    wall ? `${wallNames[wall]}${names.length ? " " + names.join("、") : ""}：${text}` : text);
}
function limitsDetails(lines, title = `看是哪幾處（${lines.length}）`) {
  if (!lines.length) return null;
  const details = document.createElement("details"); details.className = "limit-details";
  const summary = document.createElement("summary"); summary.textContent = title;
  const list = document.createElement("ul");
  for (const text of lines) { const item = document.createElement("li"); item.textContent = text; list.append(item); }
  details.append(summary, list);
  return details;
}
// 右欄上方那一行：wall 是第 2 段右欄現在列的那一面（沒列是 null），keys 是那一面右欄列出來的區；那幾區的判決寫在各區底下
// （wall_section.js），點開的清單就不再列它們。
function limitsSummary(wall, keys) {
  const line = document.createElement("div"); line.id = "zone-limits-summary";
  if (!zoneLimits) { line.className = "note"; line.textContent = "還沒檢查限制"; return line; }
  if (zoneLimits.status !== "checked") { line.className = "notice"; line.textContent = `限制沒檢查成：${zoneLimits.message}`; return line; }
  // 都沒超過：右欄不寫（#1265 單元 6）。「檢查通過」只寫在頂條狀態旁（check_state.js），回 null 由呼叫的人略過。
  if (!limitsRedCount()) return null;
  line.className = "limit-red";
  const words = document.createElement("p"); words.textContent = limitsRedWords();
  const shown = (at, key) => at === wall && (key === null || keys.includes(key));
  line.append(words, ...[limitsDetails(limitGroups(shown))].filter(Boolean));
  return line;
}
window.refreshZoneLimits = refreshZoneLimits;
window.addEventListener("DOMContentLoaded", () => {
  const panel = document.getElementById("elevation-panel");
  if (!panel) return;
  panel.addEventListener("focusout", event => {
    if (!zoneLimitsAfterTyping || limitPointerDown || limitTypingBox(event.relatedTarget)) return;
    // 仍在立面圖那一區裡換到鈕或摺疊列時，等焦點真的落定再重畫並放回那一顆的焦點。
    if (inLimitArea(event.relatedTarget)) { setTimeout(() => flushDeferredZoneLimits(), 0); return; }
    flushDeferredZoneLimits(event.relatedTarget);
  });
  document.addEventListener("pointerdown", () => { limitPointerDown = true; }, true);
  for (const kind of ["pointerup", "pointercancel"]) {
    document.addEventListener(kind, () => {
      limitPointerDown = false;
      if (zoneLimitsAfterTyping) setTimeout(() => flushDeferredZoneLimits(), 0);
    }, true);
  }
});
