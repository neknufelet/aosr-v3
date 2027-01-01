/* 03 材料那一頁「原地切區」的邏輯與右欄（#2112）。這一支不碰方案、不發請求，只管三件事：
   - 框的算術：四格數字跟框互換、框碰到哪幾區、切開既有的區之後剩下哪幾塊、示範框放哪裡（座標都是公尺，畫面方向：離左、離下）；
   - 右欄那幾句：剛進來、拖好框、切好幾塊各寫什麼、哪幾顆按得下去（guide，純函式，考卷直接比）；
   - 右欄的節點：一次建好、之後只改字，打到一半的數字格、正要按的那一顆不會被換掉。
   切下去、存檔、離開這幾步在 zone_overview.js，圖上畫框、送伺服器在 elevation.js。 */
(() => {
const NEAR = 1e-6;
const metres = value => Number(value.toFixed(3));
// 格子裡至少寫兩位小數（1.70），量不準到公分的多寫一位。
const shownNumber = value => { const text = value.toFixed(3); return text.endsWith("0") ? text.slice(0, -1) : text; };
// ───── 框的算術 ─────
function overlap([a0, a1, b0, b1], [c0, c1, d0, d1]) {
  return Math.min(a1, c1) - Math.max(a0, c0) > NEAR && Math.min(b1, d1) - Math.max(b0, d0) > NEAR;
}
function covers([a0, a1, b0, b1], [c0, c1, d0, d1]) {
  return a0 <= c0 + NEAR && a1 >= c1 - NEAR && b0 <= d0 + NEAR && b1 >= d1 - NEAR;
}
// 框碰到哪幾區：門窗（擋下）、會被切開的、整塊被蓋住的（後兩種只算最佳化材料、指定、看不出來的；初始材質不必提）。
function touches(items, box) {
  const hit = items.filter(item => item.box && overlap(item.box, box)), pasted = hit.filter(item => !item.opening && item.shown !== "still");
  return {doors: hit.filter(item => item.opening), split: pasted.filter(item => !covers(box, item.box)), gone: pasted.filter(item => covers(box, item.box))};
}
// 一塊長方形挖掉一個框之後剩下的長方形：左右整條、上下夾中間，或上下整條、左右夾中間，留下最大一塊比較大的那一種。
function leftover(whole, cut) {
  const [u0, u1] = whole.u_m, [v0, v1] = whole.v_m;
  const a0 = Math.max(u0, cut.u_m[0]), a1 = Math.min(u1, cut.u_m[1]), b0 = Math.max(v0, cut.v_m[0]), b1 = Math.min(v1, cut.v_m[1]);
  const size = piece => (piece.u_m[1] - piece.u_m[0]) * (piece.v_m[1] - piece.v_m[0]);
  const real = list => list.map(([p0, p1, q0, q1]) => ({u_m: [p0, p1], v_m: [q0, q1]}))
    .filter(piece => piece.u_m[1] - piece.u_m[0] > NEAR && piece.v_m[1] - piece.v_m[0] > NEAR).sort((left, right) => size(right) - size(left));
  const tall = real([[u0, a0, v0, v1], [a1, u1, v0, v1], [a0, a1, v0, b0], [a0, a1, b1, v1]]);
  const wide = real([[u0, u1, v0, b0], [u0, u1, b1, v1], [u0, a0, b0, b1], [a1, u1, b0, b1]]);
  return tall.length && size(tall[0]) >= size(wide[0]) ? tall : wide;
}
// 這一面畫好的框（{id, u_m, v_m}）上再切一個：碰到的那幾塊換成剩下的長方形，最大那一塊留原本的代號，其餘用 fresh() 給的新代號。
// 每一塊沿用誰的材料由伺服器照位置認（zone-cut 回的 inherited）。回 {boxes（連新框）, touched（碰到的代號）}。
function carve(drawn, cut, fresh) {
  const area = box => [...box.u_m, ...box.v_m], boxes = [], touched = [];
  for (const box of drawn) {
    if (!overlap(area(box), area(cut))) { boxes.push(box); continue; }
    touched.push(box.id);
    leftover(box, cut).forEach((piece, index) => boxes.push({id: index ? fresh() : box.id, ...piece}));
  }
  return {boxes: [...boxes, cut], touched};
}
// 四格數字（離左、離地、寬、高）改一格：離左、離地動的時候寬高照舊，放不下就縮到牆邊；寬、高超出牆面照講，不偷改。
function withNumber([a0, a1, b0, b1], field, value, [width, height]) {
  if (!Number.isFinite(value) || value < 0 || (["width", "height"].includes(field) && value <= 0)) return {why: "請填 0 以上的數字（公尺）；寬與高要大於 0。"};
  if (field === "left") return value < width ? {box: [value, Math.min(value + a1 - a0, width), b0, b1]} : {why: `離左要小於牆寬 ${metres(width)} 公尺。`};
  if (field === "floor") return value < height ? {box: [a0, a1, value, Math.min(value + b1 - b0, height)]} : {why: `這一格要小於 ${metres(height)} 公尺。`};
  const [start, limit, name] = field === "width" ? [a0, width, "寬"] : [b0, height, "高"];
  if (start + value > limit + .0005) return {why: `${name}最多 ${metres(limit - start)} 公尺，再大就超出這一面。`};
  const end = Math.min(start + value, limit);
  return {box: field === "width" ? [a0, end, b0, b1] : [a0, a1, b0, end]};
}
function numbers([a0, a1, b0, b1]) { return {left: a0, floor: b0, width: a1 - a0, height: b1 - b0}; }
// 示範、只打數字時的起頭：最大的一塊初始區中間（沒有初始區就最大的一塊，不挑門窗）；那一塊太小就整塊。
function sample(items, least) {
  const area = ({box}) => (box[1] - box[0]) * (box[3] - box[2]), free = items.filter(item => item.box && !item.opening);
  const still = free.filter(item => item.shown === "still"), [item] = (still.length ? still : free).sort((left, right) => area(right) - area(left));
  if (!item) return null;
  const [a0, a1, b0, b1] = item.box, w = a1 - a0, h = b1 - b0;
  return Math.min(w * .6, h * .55) < least + .1 ? [...item.box] : [a0 + w * .2, a0 + w * .8, b0 + h * .2, b0 + h * .75];
}
// ───── 右欄那幾句 ─────
const KINDS = [["search", "最佳化材料"], ["fixed", "指定"], ["keep_original", "初始材質"]];
const names = list => `${list.slice(0, 4).map(item => item.name).join("、")}${list.length > 4 ? ` 等 ${list.length} 區` : ""}`;
/* facts：box 有沒有框、hits（touches 回的，每一區帶 name）、landed 切好的那幾塊（{name}）、changed 切過或整面變回一塊過、busy 正在送。
   回 {title, note, bad, kinds（三選一露不露出來）, off（按不按得下去）, buttons：[代號, 字, 樣子]}。 */
function guide({box = false, hits = null, landed = [], changed = false, busy = false}) {
  if (box) {
    const doors = hits?.doors ?? [], split = hits?.split ?? [], gone = hits?.gone ?? [];
    const cuts = [split.length ? `把 ${names(split)} 切開` : "", gone.length ? `整塊換掉 ${names(gone)}` : ""].filter(Boolean).join("、");
    const note = busy ? "正在切…" : doors.length ? `碰到 ${names(doors)}，挪開一點才切得下來。` : cuts ? `會${cuts}。` : "點一種就切下來，接著選材料。";
    return {title: "這一塊用哪種材料？", note, bad: !busy && doors.length > 0, kinds: true, off: busy || doors.length > 0,
            buttons: [["land", "先切下來，再切一塊", "quiet"], ["clear", "清掉框", "link"]]};
  }
  if (landed.length) return {title: `切好 ${landed.length} 塊：${names(landed)}`, note: "可以再拖一個框，或接著選材料。", bad: false, kinds: false, off: busy,
                             buttons: [["finish", "切好了，選材料", "solid"], ["undo-all", "全部取消", "link"]]};
  if (changed) return {title: "這一面改過了", note: "可以再拖一個框，或按「切好了」離開。", bad: false, kinds: false, off: busy,
                       buttons: [["demo", "示範切一塊", "quiet"], ["undo-all", "全部取消", "link"]]};
  return {title: "在虛線初始區上拖出一個框，放開後就能直接選材料", note: "", bad: false, kinds: false, off: busy,
          buttons: [["demo", "示範切一塊", "quiet"], ["quit", "取消切區", "link"]]};
}
// ───── 右欄的節點 ─────
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function press(id, className, text, run) {
  const node = el("button", className, text); node.type = "button"; node.id = id; node.onclick = run;
  return node;
}
const FIELDS = [["left", "離左"], ["width", "寬"], ["floor", "離地"], ["height", "高"]];
/* act：as(kind)、land、clear、demo、quit、finish、undo-all、number(field, 值)、mirror(on)、repair、fold(open)。
   回 {node, update(facts)}：facts 是 guide 要的那幾樣，加上 why（擋下的原因）、said（切成了、但有話要講）、four（四格數字或 null）、
   flat（地板天花：四格寫離下、深）、open（四格收合）、mirror {words, on, why, repair}、rows（這一面逐區的列；null 就不換）、extra（鏡子那一塊）。 */
function panel(act, extra) {
  const node = el("div", "zc-panel"), top = el("div", "zc-guide"); node.id = "cut-panel";
  // 按鈕搶走焦點會先讓打到一半的數字格送出、右欄跟著變：按下去不換焦點，數字由那一顆自己先收。
  node.addEventListener("mousedown", event => { if (event.target.closest("button,.zc-both label")) event.preventDefault(); });
  const why = el("p", "zc-why"), title = el("h2"), note = el("p", "zc-note"), row = el("div", "zc-row");
  why.id = "cut-why"; why.setAttribute("role", "alert"); title.id = "cut-title"; title.setAttribute("aria-live", "polite"); note.id = "cut-note";
  const kinds = el("div", "zf-seg zc-kinds"); kinds.setAttribute("role", "group"); kinds.setAttribute("aria-label", "切下來用哪種材料");
  kinds.append(...KINDS.map(([kind, word]) => press(`cut-as-${kind}`, "", word, () => act.as(kind))));
  const CLASS = {quiet: "zc-quiet", solid: "zc-solid", link: "zv-link"}, buttons = {};
  for (const [id, , look] of [["land", "", "quiet"], ["clear", "", "link"], ["finish", "", "solid"], ["demo", "", "quiet"], ["undo-all", "", "link"], ["quit", "", "link"]])
    buttons[id] = press(`cut-${id}`, CLASS[look], "", () => act[id]());
  row.append(...Object.values(buttons));
  top.append(why, title, note, kinds, row);
  const fold = press("cut-numbers", "zc-fold", "直接打數字", () => act.fold(fold.getAttribute("aria-expanded") !== "true"));
  const hint = el("small", null, ""), four = el("div", "zc-four"), inputs = {}; fold.append(hint);
  for (const [field] of FIELDS) {
    const label = el("label"), input = el("input"); input.type = "number"; input.step = "0.05"; input.min = "0"; input.id = `cut-${field}`;
    input.onchange = () => act.number(field, input);
    input.oninput = () => input.removeAttribute("aria-invalid");
    label.append(el("span"), input, "m"); four.append(label); inputs[field] = input;
  }
  const both = el("div", "zc-both"), tick = el("label"), check = el("input"), words = el("span"), other = el("p", "zc-other"), fix = press("cut-repair", "zv-link", "照這樣改", () => act.repair());
  check.type = "checkbox"; check.id = "cut-mirror"; check.onchange = () => act.mirror(check.checked); other.id = "cut-mirror-why"; other.setAttribute("aria-live", "polite");
  tick.append(check, words); both.append(tick, other, fix, extra);
  const list = el("div", "zc-list"); list.id = "cut-list";
  node.append(top, fold, four, both, list);
  let lost = false;
  function update(facts) {
    const said = guide(facts), held = node.contains(document.activeElement) ? document.activeElement : null;
    why.textContent = facts.why || facts.said || ""; why.hidden = !why.textContent; why.dataset.kind = facts.why ? "why" : "said";
    title.textContent = said.title; note.textContent = said.note; note.hidden = !said.note; note.classList.toggle("bad", said.bad);
    kinds.hidden = !said.kinds;
    for (const button of kinds.children) button.disabled = said.off;
    for (const button of Object.values(buttons)) button.hidden = true;
    for (const [id, text] of said.buttons) { buttons[id].hidden = false; buttons[id].textContent = text; buttons[id].disabled = id === "clear" ? facts.busy : said.off; }
    fold.setAttribute("aria-expanded", String(facts.open)); four.hidden = !facts.open;
    const flat = facts.flat ? {floor: "離下", height: "深"} : {};
    hint.textContent = `離左／${flat.floor ?? "離地"}／寬／${flat.height ?? "高"}`;
    for (const [field, word] of FIELDS) {
      const input = inputs[field], shown = facts.four ? shownNumber(facts.four[field]) : "";
      input.previousElementSibling.textContent = flat[field] ?? word; input.disabled = Boolean(facts.busy);
      if (input === document.activeElement && input.value !== input.defaultValue) continue;  // 正在打的那一格不蓋掉
      input.defaultValue = shown; input.value = shown; input.removeAttribute("aria-invalid");
    }
    words.textContent = facts.mirror.words; check.checked = facts.mirror.on; check.disabled = Boolean(facts.busy);
    other.textContent = facts.mirror.why; other.hidden = !facts.mirror.why; fix.hidden = !facts.mirror.repair; fix.disabled = Boolean(facts.busy);
    if (facts.rows) list.replaceChildren(...facts.rows);
    if (held && (held.hidden || held.disabled || held.closest("[hidden]"))) lost = true;  // 按過的那一顆收起來了：能按的時候焦點放到同一處的第一顆
    if (lost && !facts.busy) { lost = false; if (!held || held.hidden || held.closest("[hidden]")) node.querySelector(".zc-guide button:not([hidden],[hidden] *,:disabled)")?.focus({preventScroll: true}); }
  }
  return {node, update, inputs};
}
window.zoneCutFlow = {overlap, touches, leftover, carve, withNumber, numbers, sample, guide, panel};
})();
