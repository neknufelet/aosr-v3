/* 01 喇叭（#1342 設計稿 IA01）：類型、擺法兩排一按就換（照「改喇叭與擺法」裡那兩個選單同一條路送），底下畫箱子的正面與側面：
   寬、深、高照方案的箱體（公分），白點是聲學中心（發聲點），底下一句箱底離地多高。量的都是方案自己的數字，圖只是比例示意。 */
(() => {
const byId = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const WORDS = {bookshelf: "書架", floorstanding: "落地", stand: "腳架", desk: "桌面", floor: "地面"};
const MOUNTS = {bookshelf: ["stand", "desk"], floorstanding: ["floor"]};
const INK = "#e4e5e7", DIM = "#8a8e95", SOFT = "#b0b3b8";

function cm(metres) { return String(Math.round(metres * 1000) / 10); }
function node(name, attrs, text) {
  const item = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, String(value));
  if (text !== undefined) item.textContent = text;
  return item;
}
// 一排按鈕：選中那一顆 aria-pressed；按下去把對應的選單換值、照選單自己的 onchange 送。
function seg(label, values, chosen, select) {
  const box = document.createElement("span");
  box.className = "seg"; box.setAttribute("role", "group"); box.setAttribute("aria-label", label);
  const allowed = new Set([...select.options].map(option => option.value));
  for (const value of values) {
    const button = document.createElement("button");
    button.type = "button"; button.dataset.value = value; button.textContent = WORDS[value] ?? value;
    button.setAttribute("aria-pressed", String(value === chosen));
    if (!allowed.has(value)) { button.disabled = true; if (value === "desk") button.title = "先在家具選前方桌面"; }
    button.onclick = () => {
      if (value === chosen || inputBusy) return;
      select.value = value; select.dispatchEvent(new Event("change"));
    };
    box.append(button);
  }
  return box;
}
// 箱底離地：落地是 0；其他照左喇叭的高度減聲學中心離箱底。
function bottomHeight(setup, z) {
  if (setup.mount === "floor") return 0;
  return Number.isFinite(z) ? z - setup.cabinet.acoustic_center_above_bottom_m : null;
}
function speakerZ(doc) {
  return Number(doc?.speakers?.left?.z ?? doc?.speakers?.[Object.keys(doc?.speakers ?? {})[0]]?.z);
}
function drawing(setup, z) {
  const {width_m: w, depth_m: d, height_m: h, acoustic_center_above_bottom_m: up, acoustic_center_behind_front_m: back} = setup.cabinet;
  const scale = Math.min(110 / h, 70 / w, 90 / d);
  const top = 44, front = {x: 20, w: w * scale}, high = h * scale, side = {x: 20 + w * scale + 40, w: d * scale};
  const floorY = top + high, centreY = floorY - up * scale, centreX = front.x + front.w / 2;
  const svg = node("svg", {viewBox: `0 0 ${side.x + side.w + 54} ${floorY + 56}`, role: "img",
                           "aria-label": `喇叭箱寬 ${cm(w)}、深 ${cm(d)}、高 ${cm(h)} 公分`});
  const line = (x1, y1, x2, y2, extra = {}) => svg.append(node("line", {x1, y1, x2, y2, stroke: INK, "stroke-width": 1, ...extra}));
  const text = (x, y, words, extra = {}) => svg.append(node("text", {x, y, "font-size": 10.5, fill: DIM, ...extra}, words));
  text(centreX, 13, "正面", {"text-anchor": "middle", "font-size": 11});
  text(side.x + side.w / 2, 13, "側面", {"text-anchor": "middle", "font-size": 11});
  for (const box of [front, side]) svg.append(node("rect", {x: box.x, y: top, width: box.w, height: high, fill: "none", stroke: INK}));
  // 正面兩個單體只是示意（低音在下、高音在上），發聲點畫在方案記的高度。
  const woofer = Math.min(front.w * 0.31, high * 0.2);
  svg.append(node("circle", {cx: centreX, cy: top + high * 0.65, r: woofer, fill: "none", stroke: INK}));
  svg.append(node("circle", {cx: centreX, cy: top + high * 0.25, r: Math.max(3, woofer * 0.25), fill: "none", stroke: INK}));
  svg.append(node("circle", {cx: centreX, cy: centreY, r: 2.4, fill: INK, "data-part": "centre"}));
  line(front.x - 6, centreY, side.x + side.w, centreY, {"stroke-dasharray": "3 2"});
  svg.append(node("circle", {cx: side.x + back * scale, cy: centreY, r: 2.4, fill: INK}));
  text((front.x + front.w + side.x) / 2, centreY - 5, "發聲點", {"text-anchor": "middle", fill: SOFT});
  // 尺寸：寬、深在上面，高在側面右邊。
  line(front.x, top - 6, front.x + front.w, top - 6, {stroke: DIM});
  text(centreX, top - 10, cm(w), {"text-anchor": "middle", "data-dim": "width"});
  line(side.x, top - 6, side.x + side.w, top - 6, {stroke: DIM});
  text(side.x + side.w / 2, top - 10, cm(d), {"text-anchor": "middle", "data-dim": "depth"});
  line(side.x + side.w + 8, top, side.x + side.w + 8, floorY, {stroke: DIM});
  text(side.x + side.w + 12, top + high / 2 + 4, cm(h), {"data-dim": "height"});
  // 底下：腳架畫一根柱子加斷線（不照比例），桌面、落地畫一條面。
  const bottom = bottomHeight(setup, z);
  if (setup.mount === "stand") {
    line(centreX, floorY, centreX, floorY + 30);
    line(centreX - 6, floorY + 26, centreX + 6, floorY + 32); line(centreX - 6, floorY + 22, centreX + 6, floorY + 28);
  } else line(front.x - 8, floorY, front.x + front.w + 8, floorY, {stroke: DIM});
  const where = setup.mount === "floor" ? "落地" : `${WORDS[setup.mount]}，箱底離地 ${bottom === null ? "—" : cm(bottom)} cm`;
  text(2, floorY + 50, where, {fill: SOFT, "font-size": 11, "data-part": "bottom"});
  text(side.x + side.w + 50, floorY + 50, "cm", {"text-anchor": "end"});
  return svg;
}

function renderSpeakerSketch() {
  const box = byId("speaker-sketch");
  if (!box) return;
  box.replaceChildren();
  const setup = typeof scheme === "undefined" ? null : scheme?.speaker_setup;
  box.hidden = !setup;
  if (!setup) return;
  const segs = document.createElement("div"); segs.className = "speaker-segs";
  segs.append(seg("喇叭類型", Object.keys(MOUNTS), setup.kind, byId("speaker-kind")));
  if (MOUNTS[setup.kind].length > 1) segs.append(seg("喇叭擺法", MOUNTS[setup.kind], setup.mount, byId("speaker-mount")));
  box.append(segs, drawing(setup, speakerZ(scheme)));
}
window.renderSpeakerSketch = renderSpeakerSketch;
// 02 喇叭那一塊收起來的箱體側視圖也畫這一張（老闆 12-01：一行摘要，點開才看數字與圖）。
window.speakerSketchSvg = (setup, doc) => drawing(setup, speakerZ(doc));
})();
