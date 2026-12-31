/* 固定骨架（#2099）：標頭 56、圖例列 36、右欄 380（上半小俯視圖 172）、頁底 76，右下角兩顆位置固定。
   03 材料的三種看法都裝進同一個骨架，最佳化材料那一頁之後也用同一支。這一支不知道房間長什麼樣，只管兩件事：
   - shell／keyRow／foot：把呼叫的人給的東西擺到固定的格子裡；會變高的內容都關在畫布、右欄下半或頁底左邊，不推動別人；
   - footState：頁底狀態表（哪一種狀況寫哪一句、兩顆各寫什麼、橘色給哪一顆），純函式，考卷整張表逐列比。
   橘色整頁只給頁底那一顆，一種狀態最多一顆；按不下去的那一顆不給橘色。 */
(() => {
const NS = "http://www.w3.org/2000/svg";
// 頁底兩顆的字只寫在這裡（#2262）：第一行是按了會怎樣，第二行小字講差在哪。03 頁底、「尺寸表」那一層（home.js）與擋下時的提示都拿這一份。
const WORDS = {calc: "不換材料，直接算", calcNote: "照牆上現在貼的", calcPending: "套用，不換材料直接算",
  go: "讓程式最佳化材料 ›", goNote: "試不同材料，找更好的", goPending: "套用，讓程式最佳化材料 ›", sending: "送出中…"};
// 四類的樣子：最佳化材料＝淺灰實心、指定＝斜線、初始材質＝細虛線不填、門窗＝雙框；看不出來的只有外框加問號。
const SWATCH = {
  search: [["rect", {class: "zf-fill", x: .5, y: .5, width: 25, height: 13}]],
  fixed: [["rect", {x: .5, y: .5, width: 25, height: 13}], ["path", {d: "M3 13L15 1M9 13L21 1M15 13L25 3"}]],
  still: [["rect", {class: "zf-dash", x: .5, y: .5, width: 25, height: 13}]],
  opening: [["rect", {x: .8, y: .8, width: 24.4, height: 12.4}], ["rect", {x: 4, y: 4, width: 18, height: 6}]],
  unknown: [["rect", {x: .5, y: .5, width: 25, height: 13}], ["path", {d: "M10.500 5a2.500 2.300 0 1 1 3.400 2.200L13 8.200M13 10v1.200"}]],
};
function svg(tag, attributes) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function swatch(kind) {
  const picture = svg("svg", {class: "zf-sw", viewBox: "0 0 26 14", width: 26, height: 14, "aria-hidden": "true"});
  for (const [tag, attributes] of SWATCH[kind]) picture.append(svg(tag, attributes));
  return picture;
}
// 骨架：五格各裝一個節點。畫布那一格由呼叫的人給（切區時會整塊換成立面圖），右欄下半自己捲。
function shell({head, keys, canvas, nav, body}) {
  const main = el("div", "zf-main"), side = el("div", "zf-side");
  head.classList.add("zf-head"); keys.classList.add("zf-keys"); canvas.classList.add("zf-canvas"); body.classList.add("zf-body");
  side.append(nav, body);
  main.append(head, keys, canvas, side);
  return {main, side};
}
// 圖例＝數字＝篩選。items：{kind, id, word, count（不知道是 null）, zones, more（給滑過去與讀螢幕的話）}；only 是現在只看哪一類。
function keyRow({items, only = null, pick, total, totalId, tools = []}) {
  const row = el("div");
  for (const item of items) {
    const key = el("button", "zf-key"); key.type = "button"; key.id = item.id; key.dataset.kind = item.kind;
    const word = el("span", "zf-word", item.word);
    if (item.count !== null) {
      key.dataset.count = String(item.count); key.dataset.zones = item.zones.join(" ");
      word.append(" ", el("b", null, String(item.count)));
    }
    key.append(swatch(item.kind), word, el("span", "zf-sr", item.more));
    key.setAttribute("aria-pressed", String(only === item.kind));
    key.title = `${item.word}${item.more}`;
    key.disabled = Boolean(item.disabled);
    key.onclick = () => pick(only === item.kind ? null : item.kind);
    row.append(key);
  }
  const sum = el("span", "zf-sum", total); if (totalId) sum.id = totalId;
  const box = el("div", "zf-tools"); box.append(...tools);
  row.append(sum, box);
  return row;
}
/* 頁底狀態表。facts：
   - cutting 切區中（true 剛進來、box 有一個框還沒切、cut 切過了）；calc 直接算一次到哪（idle／sending 按了還沒開始／running／done／failed）；
     calcOff 那一顆現在按不下去；
   - pairs 左右成對的幾對（一句話，沒有就空的）；
   - pending 右欄改過還沒套用、cannotApply 那一份還套用不了；count 有幾區要最佳化；
   - block 擋著不准去最佳化的那一件 {head, bad（紅字，放不下）}；有還沒套用的改動時照舊不擋（套用完、存檔前會再核一次）；
   - missing 每一區算哪一類還沒有答案（檢查中／無法確認）；job 這一間最近一次最佳化材料：running 正在做、wait 還差 2 步、
     last 還差放進 04、tidy 放進去了正在整理、untidy 整理那一步沒算成、done 在 04 了、unread 讀不到做到哪。
   回的 to04：那一句右邊要接「去看 04」。 */
function footState({calc = "idle", calcOff = false, count = 0, pairs = "", block = null, pending = false, cannotApply = false, cutting = false, missing = "", job = ""}) {
  const halt = pending ? null : block, stuck = pending && cannotApply;
  const start = {act: "calc", text: pending ? WORDS.calcPending : WORDS.calc, note: WORDS.calcNote, disabled: calcOff || stuck};
  const result = {act: "result", text: "看結果"}, again = {act: "calc", text: "再算一次", note: WORDS.calcNote, disabled: calcOff};
  const go = {text: pending ? WORDS.goPending : WORDS.go, note: WORDS.goNote, disabled: Boolean(halt) || stuck || !count};
  const say = (head, orange, {left = start, note = "", bad = false, off = false, why = false} = {}) => {
    const one = {disabled: false, ...left, ...(off ? {disabled: true} : {})}, two = {...go, ...(off ? {disabled: true} : {})};
    one.go = orange === "left" && !one.disabled; two.go = orange === "right" && !two.disabled;
    return {head, note, bad, why, left: one, right: two};
  };
  const either = count ? "right" : "left";  // 沒有要最佳化的，下一步就是直接算一次
  if (cutting) return say("切完或取消後即可繼續", "", {off: true, note: {box: "還有一個框沒切下來。", cut: "切好的都留著，按「切好了」。"}[cutting] ?? ""});
  if (calc === "sending") return say("正在送出這一次計算", "", {left: {act: "sending", text: WORDS.sending}, off: true});
  if (calc === "running") return say("正在照牆上貼的算", "", {left: {act: "stop", text: "停止"}, note: "關掉網頁也會繼續。"});
  if (stuck) return say("先完成這幾區的設定", "", {why: true});
  if (pending) return say("改過，還沒套用", either, {note: "按任一顆都會先套用。"});
  if (halt) return {...say(halt.head, "", {off: halt.bad, why: true}), bad: Boolean(halt.bad || halt.red)};
  if (calc === "done") return say("算好了", "left", {left: result, note: "改了貼法就再算一次。"});
  if (calc === "failed") return say("沒算完，可以再算一次", either, {left: again, bad: true});
  if (!count) return say("沒有要最佳化材料的地方", "left", {note: "照牆上貼的算就好。", why: true});
  if (missing) return say(missing === "檢查中" ? "還在檢查每一區" : `${missing}每一區`, "right");
  if (job === "running") return say("正在最佳化材料", "", {note: "關掉網頁也會繼續。"});
  if (job === "wait") return say("最佳化好了，還差 2 步", "right", {note: "過去就能接著做。"});
  if (job === "last") return say("完整數據算好了，還差 1 步", "right", {note: "過去就能接著做。"});
  if (job === "tidy") return say("正在整理結果", "", {note: "快好了，好了就在 04 結果。"});
  if (job === "untidy") return {...say("最佳化好了，整理結果沒算成", "right", {bad: true, note: "原因在 04 結果。"}), to04: true};
  if (job === "unread") return say("還沒取得最佳化材料的進度", "", {note: "這一刻讀不到，不代表沒有做完。"});
  if (job === "done") return {...say("最佳化完了，在 04 結果", ""), to04: true};
  return say(`${count} 區要最佳化材料`, "right", {note: pairs && `${pairs}。`});
}
// 頁底：左邊第一行是現況句（右邊可以接 beside），底下兩行小字；小字放不下就露出「看全部」，往上展開、不把頁底撐高。
// 右邊兩顆固定位置。whyId 有給時現況句本身就是「為什麼按不下去」，那一句掛上那個代號。
function foot({state, beside, lines, ids, whyId = "", onLeft, onRight}) {
  const bar = el("div", "zf-foot"), say = el("div", "zf-say"), top = el("div", "zf-say-top"), small = el("div", "zf-lines"), slots = el("div", "zf-slots");
  const head = el("b", state.bad ? "bad" : ""); head.id = ids.head; head.setAttribute("aria-live", "polite");
  const words = el("span", null, state.head); if (whyId) words.id = whyId;
  if (state.bad) {
    const cross = svg("svg", {class: "zf-cross", viewBox: "0 0 14 14", width: 14, height: 14, "aria-hidden": "true"});
    cross.append(svg("path", {d: "M3 3L11 11M11 3L3 11"})); head.append(cross);
  }
  head.append(words);
  const more = el("button", "zf-more", "看全部"); more.type = "button"; more.hidden = true; more.setAttribute("aria-expanded", "false");
  const open = on => { say.classList.toggle("open", on); more.hidden = false; more.textContent = on ? "收起" : "看全部"; more.setAttribute("aria-expanded", String(on)); };
  more.onclick = () => open(!say.classList.contains("open"));
  small.append(...lines);
  // 裡面的摺疊（看是哪幾處）點開就整塊展開，不然內容關在兩行高的格子裡。
  small.addEventListener("toggle", event => { if (event.target.open) open(true); }, true);
  top.append(head, beside, more); say.append(top, small);
  const act = (one, id, run, className = "") => {
    const item = el("button", `zf-act${className}${one.go ? " go" : ""}`); item.type = "button"; item.id = id;
    item.append(el("span", "zf-act-word", one.text));
    if (one.note) item.append(el("small", null, one.note));
    item.disabled = one.disabled; item.onclick = run;
    return item;
  };
  slots.append(act(state.left, ids.left, () => onLeft(state.left.act)), act(state.right, ids.right, onRight, " zv-go"));
  bar.append(say, slots);
  return bar;
}
// 接上頁面之後才量得到：小字超過兩行就露出「看全部」。
function fitSay(bar) {
  const small = bar.querySelector(".zf-lines"), more = bar.querySelector(".zf-more");
  if (!bar.querySelector(".zf-say.open")) more.hidden = small.scrollHeight <= small.clientHeight + 1;
}
window.zoneFrame = {WORDS, swatch, shell, keyRow, footState, foot, fitSay};
})();
