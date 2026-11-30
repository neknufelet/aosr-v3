"use strict";

// 房間側在左，牆側在右。以毫米排寬度，薄板與布至少留一條看得到的邊。
function materialSvg(tag, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
}

function materialTexture(kind, materialClass) {
  if (kind === "porous") return materialClass === "foam" ? "foam" : "wool";
  return {micro_perforated: "mpp", perforated: "perf", slotted: "slot"}[kind] || kind;
}

function materialCutaway(layers, backing, description, selection = null) {
  const svg = materialSvg("svg", {class: "cutaway", role: "img", "aria-label": "剖面：" + description});
  const title = materialSvg("title", {});
  title.textContent = description;
  svg.append(title);
  const scale = Math.min(1, 150 / (layers.reduce((sum, layer) => sum + Math.max(0, layer.mm), 0) || 1));
  const slabs = layers.map(layer => ({...layer, width: selection ? Math.max(5, layer.mm * scale) : Math.max(3, (4 + 3 * Math.pow(layer.mm, .8)) * .33)}));
  if (backing === "rigid" || (selection && backing === "zone_wall")) slabs.push({texture: "wall", width: 8});
  if (!slabs.length) {
    svg.setAttribute("viewBox", "0 0 96 68");
    svg.setAttribute("width", 96);
    svg.append(materialSvg("path", {d: "M5 8 L40 8 L52 15 V42 H17 L5 35 Z M5 8 L17 15 H52 M17 15 V42",
      style: "fill:var(--sunk);stroke:var(--faint)", "stroke-dasharray": "3 2"}));
    const unknown = materialSvg("text", {x: 31, y: 35, style: "fill:var(--soft)", "font-size": 17});
    unknown.textContent = "?";
    svg.append(unknown);
    const label = materialSvg("text", {x: 4, y: 62, style: "fill:var(--soft)", "font-size": 13});
    label.textContent = "無分層資料";
    svg.append(label);
    return svg;
  }
  const bottom = 50 + slabs.length * 6;
  let right = 30;
  for (const slab of slabs) {
    slab.x = right;
    right += slab.width;
  }
  svg.setAttribute("viewBox", `0 0 ${right + 4} ${bottom + 3}`);
  svg.setAttribute("width", right + 4);
  for (let i = slabs.length - 1; i >= 0; i--) {
    const {x, width, texture, adjustable} = slabs[i];
    const top = bottom - 34 - i * 6;
    // 邊線與空氣層的顏色走色票（#1351）：可調的層橘框＝程式會調，其他層細灰邊。
    const group = materialSvg("g", {style: `stroke:var(${adjustable ? "--mat-adjustable" : "--mat-edge"})` +
      (texture === "air" ? ";fill:var(--mat-air)" : ""),
      "stroke-width": adjustable ? 1.8 : .9, "stroke-linejoin": "round",
      fill: texture === "air" ? "none" : `url(#mat-${texture})`});
    group.append(materialSvg("polygon", {points: `${x},${bottom} ${x},${top} ${x-26},${top-13} ${x-26},${bottom-13}`}),
      materialSvg("polygon", {points: `${x},${top} ${x+width},${top} ${x+width-26},${top-13} ${x-26},${top-13}`}),
      materialSvg("rect", {x, y: top, width, height: bottom-top}));
    if (texture === "air") group.setAttribute("fill-opacity", ".7");
    if (texture === "wall" && backing === "zone_wall") group.setAttribute("opacity", ".42");
    if (selection && i < layers.length) {
      group.dataset.layer = String(i);
      group.setAttribute("class", i === selection.index ? "picked" : "");
      const label = materialSvg("title", {});
      label.textContent = layers[i].name;
      group.append(label);
      group.addEventListener("click", () => selection.pick(i));
    }
    svg.append(group);
  }
  return svg;
}

// 共用剖面使用的材質花紋，整頁只需一份。顏色是各材質的示意色，住在 materials.css 的 --mat-* （深底一組、嵌進分區頁的淺底一組）。
document.body.insertAdjacentHTML("afterbegin", `<svg aria-hidden="true" style="position:absolute;width:0;height:0;border:0"><defs>
<pattern id="mat-wool" width="16" height="8" patternUnits="userSpaceOnUse"><rect width="16" height="8" style="fill:var(--mat-wool)"/><path d="M0 4 q4 -5 8 0 t8 0" fill="none" style="stroke:var(--mat-wool-line)" stroke-width="1.1"/></pattern>
<pattern id="mat-foam" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="8" height="8" style="fill:var(--mat-foam)"/><circle cx="2" cy="2" r="1.1" style="fill:var(--mat-foam-dot)"/><circle cx="6" cy="6" r="1.1" style="fill:var(--mat-foam-dot)"/></pattern>
<pattern id="mat-board" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="8" height="8" style="fill:var(--mat-board)"/></pattern>
<pattern id="mat-steel" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="8" height="8" style="fill:var(--mat-steel)"/></pattern>
<pattern id="mat-fabric" width="5" height="5" patternUnits="userSpaceOnUse"><rect width="5" height="5" style="fill:var(--mat-fabric)"/><path d="M0 0 L5 5 M5 0 L0 5" style="stroke:var(--mat-fabric-line)" stroke-width=".6"/></pattern>
<pattern id="mat-mpp" width="5" height="5" patternUnits="userSpaceOnUse"><rect width="5" height="5" style="fill:var(--mat-board)"/><circle cx="2.5" cy="2.5" r=".75" style="fill:var(--mat-hole)"/></pattern>
<pattern id="mat-perf" width="13" height="13" patternUnits="userSpaceOnUse"><rect width="13" height="13" style="fill:var(--mat-board)"/><circle cx="6.5" cy="6.5" r="2.7" style="fill:var(--mat-hole)"/></pattern>
<pattern id="mat-slot" width="14" height="46" patternUnits="userSpaceOnUse"><rect width="14" height="46" style="fill:var(--mat-board)"/><rect x="5.5" y="4" width="3" height="38" rx="1.5" style="fill:var(--mat-hole)"/></pattern>
<pattern id="mat-wall" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="8" height="8" style="fill:var(--mat-wall)"/><path d="M-2 2 L2 -2 M0 8 L8 0 M6 10 L10 6" style="stroke:var(--mat-wall-line)" stroke-width="1.2"/></pattern>
</defs></svg>`);

// 清單上的小剖面（#1342 設計稿 IAM1b）：平的、只用線，牆在左、房間在右；一層一個 <g>（牆也一個）。
// 寬度照厚度分（薄板、布至少看得到一條）；可調的層線粗一點。沒有分層的表面（門窗、牆面本身）照它是什麼畫一個紋理。
function sectionIcon(layers, backing, description, entry) {
  const W = 120, H = 48, svg = materialSvg("svg", {class: "cutaway section-icon", viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": "剖面：" + description});
  const title = materialSvg("title", {});
  title.textContent = description;
  svg.append(title);
  const box = (x, w, extra = {}) => materialSvg("rect", {x, y: 1, width: w, height: H - 2, fill: "none", ...extra});
  if (!layers.length) {
    const g = materialSvg("g", {class: "texture"});
    g.append(box(1, W - 2));
    g.append(...surfaceTexture(entry?.label || "", W, H));
    svg.append(g);
    return svg;
  }
  const slabs = [...layers].reverse();  // 資料是房間側在前；畫的時候牆在左
  const wall = backing === "rigid" ? 8 : 0;  // 原本的牆不是這筆材料的一部分：小圖不畫
  const total = slabs.reduce((sum, layer) => sum + Math.max(0, layer.mm), 0) || 1;
  const room = W - 2 - wall;
  const widths = slabs.map(layer => Math.max(layer.texture === "air" ? 6 : 3, room * Math.max(0, layer.mm) / total));
  const scale = room / widths.reduce((a, b) => a + b, 0);
  let x = 1;
  if (wall) {
    const g = materialSvg("g", {class: "wall"});
    g.append(box(x, wall), ...[0, 1, 2, 3, 4, 5].map(i => materialSvg("line", {x1: x, y1: 8 + i * 8, x2: x + wall, y2: i * 8})));
    svg.append(g);
    x += wall;
  }
  for (const [index, layer] of slabs.entries()) {
    const w = widths[index] * scale, g = materialSvg("g", {class: "layer " + layer.texture + (layer.adjustable ? " adjustable" : "")});
    g.append(...slabShapes(layer.texture, x, w, 1, H - 2));
    svg.append(g);
    x += w;
  }
  return svg;
}

// 一層的線稿（清單小圖與設計器大剖面共用）：棉＝波浪線、空氣＝空框、孔板＝實心條加孔、縫板＝實心條加缺口、其他板＝實心條。
function slabShapes(texture, x, w, top, h) {
  const box = (bx, bw, extra = {}) => materialSvg("rect", {x: bx, y: top, width: bw, height: h, fill: "none", ...extra});
  const out = [];
  if (texture === "wool" || texture === "foam") {
    out.push(box(x, w));
    const wave = Math.max(4, h / 6), step = Math.max(4, h / 12);
    for (let at = x + step * .75; at < x + w - 1; at += step) {
      let d = `M${at.toFixed(1)} ${top + 1}`;
      for (let y = top + 1; y < top + h - 1; y += wave) d += ` q${(step * .65).toFixed(1)} ${(wave / 2).toFixed(1)} 0 ${Math.min(wave, top + h - 1 - y).toFixed(1)}`;
      out.push(materialSvg("path", {d, fill: "none"}));
    }
  } else if (texture === "air") out.push(box(x, w));
  else if (texture === "perf" || texture === "mpp") {
    out.push(box(x, Math.max(w, 3), {class: "solid"}));
    const gap = (texture === "mpp" ? 6 : 9) * Math.max(1, h / 46);
    for (let y = top + 5; y < top + h - 4; y += gap) out.push(materialSvg("rect", {x, y, width: Math.max(w, 3), height: 2.5, class: "hole"}));
  } else if (texture === "slot") {
    const bw = Math.max(w, 5);
    out.push(box(x, bw, {class: "solid"}));
    const gap = 12 * Math.max(1, h / 46);
    for (let y = top + 6; y < top + h - 6; y += gap) out.push(materialSvg("rect", {x: x + bw - 4, y, width: 4, height: 5, class: "hole"}));
  } else out.push(box(x, Math.max(w, 3), {class: "solid"}));
  return out;
}

// 設計器的大剖面（#1342 設計稿 IAM2／IAM3）：平的線稿，牆在左、房間在右；層名寫在上面、厚度（mm）寫在下面的尺寸線上；
// 可調的層線粗一點。點一層＝選那一層（每層一個 g[data-layer]）。原本的牆畫淡一點。
function flatSection(layers, backing, description, selection) {
  const W = 680, H = 230, top = 34, h = 120, left = 46, room = 520;
  const svg = materialSvg("svg", {class: "cutaway flat-section", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "剖面：" + description});
  const title = materialSvg("title", {});
  title.textContent = description;
  svg.append(title);
  const text = (x, y, words, extra = {}) => {
    const node = materialSvg("text", {x, y, "text-anchor": "middle", class: "label", ...extra});
    node.textContent = words;
    return node;
  };
  const wall = backing === "rigid" || backing === "zone_wall";
  if (wall) {
    const g = materialSvg("g", {class: "wall", fill: "url(#mat-wall)"});
    g.append(materialSvg("rect", {x: left - 16, y: top, width: 16, height: h}));
    if (backing === "zone_wall") g.setAttribute("opacity", ".42");
    svg.append(g);
  }
  svg.append(text(left - 8, top + h + 50, backing === "air" ? "空氣" : "牆"));
  const slabs = [...layers.entries()].reverse();  // 資料是房間側在前；畫的時候牆在左
  const total = slabs.reduce((sum, [, layer]) => sum + Math.max(0, layer.mm), 0) || 1;
  const widths = slabs.map(([, layer]) => Math.max(layer.texture === "air" ? 18 : 8, room * Math.max(0, layer.mm) / total));
  const scale = room / widths.reduce((a, b) => a + b, 0);
  let x = left;
  const dims = materialSvg("g", {class: "dims"});
  dims.append(materialSvg("line", {x1: left, x2: left + room, y1: top + h + 10, y2: top + h + 10, class: "dim-bar"}),
    materialSvg("line", {x1: left, x2: left, y1: top + h + 16, y2: top + h + 22}));
  for (const [order, [index, layer]] of slabs.entries()) {
    const w = widths[order] * scale;
    const g = materialSvg("g", {class: "layer " + layer.texture + (layer.adjustable ? " adjustable" : "") +
      (selection && index === selection.index ? " picked" : ""), "data-layer": String(index)});
    g.append(...slabShapes(layer.texture, x, w, top, h));
    const name = materialSvg("title", {});
    name.textContent = layer.name;
    g.append(name);
    if (selection) g.addEventListener("click", () => selection.pick(index));
    svg.append(g);
    svg.append(text(x + w / 2, top - 10, layer.short ?? layer.name));
    dims.append(materialSvg("line", {x1: x + w, x2: x + w, y1: top + h + 16, y2: top + h + 22}),
      text(x + w / 2, top + h + 36, layer.hasThickness === false ? "?" : String(Number(layer.mm.toFixed(1)))));
    x += w;
  }
  svg.append(dims, text(left + room, top + h + 50, "mm", {"text-anchor": "end"}),
    text(left + room + 40, top + h / 2 + 4, "房間 →", {"text-anchor": "start"}));
  return svg;
}

// 沒分層的面：窗＝斜線＋窗框、門與木地板＝木紋、磚＝磚縫、混凝土與硬牆＝點、石膏板＝格線、地毯＝鋸齒。
function surfaceTexture(label, W, H) {
  const line = (x1, y1, x2, y2, extra = {}) => materialSvg("line", {x1, y1, x2, y2, ...extra});
  const path = d => materialSvg("path", {d, fill: "none"});
  if (label.includes("窗")) {
    const frames = label.includes("雙層") ? [44, 52] : [50];
    return [line(14, 34, 22, 18), line(20, 34, 28, 18), ...frames.map(x => line(x, 1, x, H - 1))];
  }
  if (/門|木/.test(label)) return [8, 18, 28, 38].map(y => path(`M1 ${y} q15 -4 30 0 t30 0 t30 0 t30 0`));
  if (label.includes("磚")) {
    const out = [8, 16, 24, 32, 40].map(y => line(1, y, W - 1, y));
    for (let row = 0; row < 6; row++) for (let x = (row % 2 ? 10 : 20); x < W; x += 20) out.push(line(x, 1 + row * 8, x, 8 + row * 8));
    return out;
  }
  if (label.includes("地毯")) return [path(Array.from({length: 24}, (_, i) => `${i ? "L" : "M"}${3 + i * 5} ${i % 2 ? 6 : 42}`).join(" "))];
  if (label.includes("石膏")) return [line(1, 24, W - 1, 24), line(1, 26, W - 1, 26), ...[40, 80].map(x => line(x, 1, x, H - 1, {"stroke-dasharray": "3 3"}))];
  // 混凝土與一般硬牆面：散點（固定的位置，每次畫都一樣）
  const dots = [[10, 12], [22, 30], [31, 9], [44, 22], [52, 38], [63, 14], [71, 30], [83, 10], [92, 26], [101, 38], [108, 16], [16, 40], [38, 34], [78, 40]];
  return dots.map(([cx, cy]) => materialSvg("circle", {cx, cy, r: 1.3, class: "dot"}));
}
