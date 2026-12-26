/* 03「改一區」的厚度尺（#2103）：一條白線「最深 120」切過每一種材料，實心是這一塊做得出來多深，虛線畫到材料自己做得到多深。
   數字一律取自 /api/zone-limits 回的那一份判決（zoneLimits.caps[牆][區]），這裡只換成毫米、不加減也不比出新的上限。
   三個數不要混：上限是 value_m；照現成厚度組得出來的最深總深（棉＋空腔＋板）是 reach_m，材料自己的是 own_reach_m；
   棉本身最厚的規格是 thickest_m，尺上不畫（有空腔或板的材料會被畫矮）。判決沒有 reach_m 時照生效上限 effective_m，
   材料自己的上限與固定成品的總深伺服器只寫在同一條判決的那一句（text）裡，照那一句讀。
   沒設上限（none）跟不知道上限（waiting 還在檢查、failed 沒檢查成、unsure 設了卻算不出來、edited 改過沒套用）分開講。
   read、words 是純函式，考卷用 node 直接叫；只有 draw 碰畫面。 */
(() => {
const NS = "http://www.w3.org/2000/svg";
const WIDTH = 308, NAME = 98, WALL = 8, ROW = 22, TOP = 20, BAR = 16, SHOWN = 4;
const millimetres = metres => Math.round(metres * 10000) / 10;
const OWN_CAP = /材料組自己 ([\d.]+(?:e-?\d+)?) 公尺/, WHOLE_DEPTH = /總深 ([\d.]+(?:e-?\d+)?) 公尺/;
function saidDepth(text, pattern) { const found = pattern.exec(text ?? ""); return found ? millimetres(Number(found[1])) : null; }
// 一種材料一列：effective 在這一塊能做到多厚（放不下是 null）、own 材料自己可到多厚（看不出是 null）。
function readRow({target, label, usable, effective_m: effective, reach_m: reach, own_reach_m: ownReach, blocker, text}) {
  const row = {target: target.replace(/^fixed:/, ""), name: label.split("（")[0], label};
  if (!usable) return {...row, effective: null, own: saidDepth(text, WHOLE_DEPTH), text};
  if (target.startsWith("fixed:")) { const depth = saidDepth(text, WHOLE_DEPTH); return {...row, effective: depth, own: depth, text}; }
  if (reach !== undefined) return {...row, effective: millimetres(reach), own: millimetres(ownReach), text};
  const most = millimetres(effective);
  return {...row, effective: most, own: (blocker === "case" ? saidDepth(text, OWN_CAP) : null) ?? most, text};
}
// verdict 是收著的判決、fresh 是不是最新那一次；asked：設計設定裡這一區有沒有設最深；edited：小框改了還沒套用（判決對的是套用前的）。
function read({verdict, fresh, wall, zone, asked = false, edited = false}) {
  if (!verdict || !fresh) return {state: "waiting", rows: []};
  if (verdict.status !== "checked") return {state: "failed", rows: []};
  if (edited) return {state: "edited", rows: []};
  const cap = verdict.caps?.[wall]?.[zone];
  if (!cap) return {state: asked ? "unsure" : "none", rows: []};
  return {state: "cap", cap: millimetres(cap.value_m), behind: cap.backing_m ? millimetres(cap.backing_m) : 0, rows: (cap.targets ?? []).map(readRow)};
}
const list = values => [...new Set(values)].join("、");
const PLAIN = {waiting: "還在檢查，不知道這一塊最深能到多少。", failed: "這次沒檢查成，不知道這一塊最深能到多少。", unsure: "算不出這一塊最深能到多少，先看紅字。",
  none: "這一塊沒設最深，每一種照材料自己的上限。", edited: "改過還沒套用；套用後照新的重畫。", mixed: "這幾區的最深或材料不一樣，選一區看。"};
function words({state, cap, rows}) {
  if (state !== "cap") return PLAIN[state];
  if (!rows.length) return "沒有勾材料，這一塊只有不貼。";
  const usable = rows.filter(row => row.effective !== null), over = usable.filter(row => row.own > row.effective), under = usable.filter(row => row.effective < cap);
  const misfits = rows.length - usable.length;
  if (!usable.length) return `只留 ${cap}，勾的材料都放不下。`;
  // 用不到上限的分兩種講：材料自己就這麼多；或是材料還能更厚、但現成的厚度在這個上限下只排得出這麼多。
  const kinds = [["自己最多", under.filter(row => !(row.own > row.effective))], ["照現成厚度最多", under.filter(row => row.own > row.effective)]].filter(([, found]) => found.length);
  const named = () => kinds.flatMap(([most, found]) => [...new Set(found.map(row => row.effective))].map(value => `${list(found.filter(row => row.effective === value).map(row => row.name))}${most} ${value}`)).join("、");
  let say;
  if (under.length === usable.length && kinds.length === 1) say = `${kinds[0][0] === "自己最多" ? "材料" : ""}${kinds[0][0]} ${list(under.map(row => row.effective))}，用不到 ${cap}。`;
  else if (under.length) say = `${named()}，${under.length === usable.length ? "用不到" : "其他用到"} ${cap}。`;
  else if (over.length) say = `材料自己可到 ${list(over.map(row => row.own))}，這一塊只留 ${cap}。`;
  else say = `材料自己剛好到 ${cap}。`;
  return say + (misfits ? `有 ${misfits} 種放不下。` : "");
}
function svg(tag, attrs, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}
// 一把尺。所有列共用同一個比例與同一條白線；fit 把太長的名字砍短（zone_overview.js 量字的那一支）。
function chart(state, rows, most, fit) {
  const {cap} = state, height = TOP + rows.length * ROW + 4, start = NAME + WALL, scale = (WIDTH - start - 4) / most, at = value => start + value * scale;
  const picture = svg("svg", {class: "zr-chart", viewBox: `0 0 ${WIDTH} ${height}`, role: "img", "aria-label": words(state)});
  const wall = svg("g", {class: "zr-wall"});
  wall.append(svg("rect", {x: NAME, y: TOP - 4, width: WALL, height: height - TOP + 4}));
  for (let y = TOP + 2; y < height; y += 6) wall.append(svg("path", {d: `M${NAME} ${y}L${NAME + WALL} ${y - 6}`}));
  picture.append(wall, svg("text", {class: "zr-wall-word", x: NAME + WALL, y: 13, "text-anchor": "end"}, state.behind ? "底層" : "牆"));
  rows.forEach((row, index) => {
    const y = TOP + index * ROW, group = svg("g", {class: `zr-row${row.effective === null ? " zr-out" : ""}`, "data-target": row.target});
    group.append(svg("title", {}, row.text), svg("rect", {class: "zr-back", x: 0, y: y - 2, width: WIDTH, height: ROW - 1}), svg("text", {class: "zr-name", x: 0, y: y + 13}, fit(row.name, NAME - 8, 13)));
    const solid = row.effective ?? 0;
    if (solid) {
      const inside = solid * scale > 30;
      group.append(svg("rect", {class: "zr-solid", x: start, y, width: solid * scale, height: BAR}));
      if (inside || row.own === solid) group.append(svg("text", {class: `zr-num${inside ? " zr-num-in" : ""}`, x: at(solid) + (inside ? -5 : 5), y: y + 13, "text-anchor": inside ? "end" : "start"}, solid));
    }
    if (row.own !== null && row.own > solid) {
      group.append(svg("rect", {class: "zr-own", x: at(solid), y, width: (row.own - solid) * scale, height: BAR}));
      if ((row.own - Math.max(solid, row.effective === null ? cap : 0)) * scale > 26) group.append(svg("text", {class: "zr-num zr-num-own", x: at(row.own) - 5, y: y + 13, "text-anchor": "end"}, row.own));
    }
    if (row.effective === null) group.append(svg("text", {class: "zr-misfit", x: start + 5, y: y + 13}, row.own === null ? "看不出多深" : "放不下"));
    picture.append(group);
  });
  const word = `${state.behind ? "前面" : ""}最深 ${cap}`, half = word.length * 4.4;
  picture.append(svg("path", {class: "zr-cap", d: `M${at(cap)} ${TOP - 5}V${height}`}),
    svg("text", {class: "zr-cap-word", x: Math.min(Math.max(at(cap), start + half), WIDTH - half), y: 13, "text-anchor": "middle"}, word));
  return picture;
}
// 尺與底下那一句。states 是選中每一區各自讀的：全部一樣才畫一把，不一樣不拿其中一區冒充。
function draw(states, fit = text => text) {
  const same = states.every(state => JSON.stringify(state) === JSON.stringify(states[0])), state = same ? states[0] : {state: "mixed", rows: []};
  const box = document.createElement("div"), say = document.createElement("p");
  box.className = "zr"; box.dataset.state = state.state;
  say.id = "zone-depth-words"; say.className = "zr-words"; say.textContent = words(state);
  if (state.state === "cap" && state.rows.length) {
    const ruler = document.createElement("div"), most = Math.max(state.cap, 60, ...state.rows.map(row => row.own ?? 0));
    ruler.id = "zone-depth-ruler"; ruler.dataset.cap = String(state.cap);
    ruler.append(chart(state, state.rows.slice(0, SHOWN), most, fit));
    box.append(ruler);
    if (state.rows.length > SHOWN) {
      const more = document.createElement("details"), head = document.createElement("summary");
      more.className = "zr-more"; head.textContent = `還有 ${state.rows.length - SHOWN} 種`;
      more.append(head, chart(state, state.rows.slice(SHOWN), most, fit));
      box.append(more);
    }
  }
  box.append(say);
  return box;
}
window.zoneDepthRuler = {read, words, draw};
})();
