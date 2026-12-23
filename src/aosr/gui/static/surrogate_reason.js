/* 開始鍵左邊那一行與「看原因」那張卡（#2010，接 #1628 的重建原因；Florian 2026-12-16 定白話、12-18 定位置）：
   03 材料頁底與最佳化材料頁共用。字全是伺服器 /api/gradient/surrogate-reason 給的白話原句（已知原因、還不確定的、開始後會做什麼），
   這裡只排版、不拆句、不露內部代號；可以沿用時只寫一句短的，不給「看原因」。
   卡往上展開（開始鍵在頁底），開著的那一張重畫後照樣開著。 */
(() => {
const opened = new Set();  // 哪幾張卡開著（照卡的代號記）
function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function section(title, lines, id) {
  const box = make("section", "sr-part"); box.dataset.part = id;
  box.append(make("h3", null, title));
  if (lines.length === 1) box.append(make("p", null, lines[0]));
  else { const list = make("ul"); for (const text of lines) list.append(make("li", null, text)); box.append(list); }
  return box;
}
// 一行加一張卡。card 是伺服器那一份（{state, line, known, unsure, next}）；id 是這一行的代號（卡是 id-card、按鈕是 id-why）。
// withText：最佳化材料頁那一行已經有自己的字（「替身要重建…」那一句），只要按鈕與卡。
function line(card, id, {withText = true} = {}) {
  const row = make("div", "sr-line"); row.id = id; row.dataset.state = card.state;
  const text = make("span", "sr-text", card.line); text.id = `${id}-text`;
  if (withText) row.append(text);
  if (card.state === "reuse") return row;
  const why = make("button", "sr-why", "看原因"); why.type = "button"; why.id = `${id}-why`;
  const box = make("div", "sr-card"); box.id = `${id}-card`;
  box.setAttribute("role", "region"); box.setAttribute("aria-label", "開始前要做什麼、為什麼");
  if (card.known?.length) box.append(section("已知原因", card.known, "known"));
  if (card.unsure?.length) box.append(section("還不確定", card.unsure, "unsure"));
  box.append(section("開始後會做什麼", [card.next], "next"));
  const show = open => {
    box.hidden = !open; why.setAttribute("aria-expanded", String(open)); why.textContent = open ? "收起原因" : "看原因";
    if (open) opened.add(id); else opened.delete(id);
  };
  why.setAttribute("aria-controls", box.id);
  why.onclick = () => show(box.hidden);
  box.addEventListener("keydown", event => { if (event.key === "Escape") { show(false); why.focus(); } });
  row.addEventListener("keydown", event => { if (event.key === "Escape" && !box.hidden) { show(false); why.focus(); } });
  show(opened.has(id));
  row.append(why, box);
  return row;
}
// 問伺服器（body：{scheme_id} 或 {scheme}）；方案驗不過、連不上都回 null（那一行就不寫，不猜）。
async function ask(body) {
  try {
    const response = await fetch("/api/gradient/surrogate-reason", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)});
    if (!response.ok) return null;
    const card = await response.json();
    return typeof card?.state === "string" && typeof card.line === "string" ? card : null;
  } catch { return null; }
}
window.surrogateReason = {line, ask};
})();
