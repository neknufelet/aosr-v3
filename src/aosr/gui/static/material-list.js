"use strict";

const entryKinds = ["fixed", "optimizable"];
const catalogKinds = [...entryKinds, "elements"];
const PREVIEW_TIMEOUT_MS = 60_000;
const previewCache = new Map();
let pendingPreviews = [];
let drawingPreview = false;

function sectionLayers(entry) {
  let layers, backing = "rigid";
  if (entry.kind === "fixed") {
    if (entry.material.kind !== "assembly") return {layers: [], backing: null};
    ({layers, backing} = entry.material);
  } else if (entry.kind === "optimizable") {
    layers = [...(entry.front ?? []), entry.porous];
    if (entry.cavity?.initial_m) layers.push({kind: "air", thickness_m: entry.cavity.initial_m});
  } else {
    if (entry.kind === "construction") backing = entry.backing;
    layers = entry.layers;
  }
  return {backing, layers: layers.map((layer, index) => {
    const plate = entry.structure === "vpr" && index === layers.length - 2;
    const thickness = plate ? layer.surface_mass_kg_m2 / entry.plate_density_kg_m3 : layer.thickness_m;
    const adjustable = entry.kind === "optimizable" ? optimizableTuned(entry, index) :
      entry.variables?.some(variable => variable.layer === index);
    return {texture: plate ? "steel" : materialTexture(layer.kind, layer.material_class), name: form()[layer.kind].label,
      mm: (thickness ?? 0) * 1000, adjustable, hasThickness: thickness != null};
  })};
}

// 可最佳化材料第 index 層（從房間側 0 起：前面疊的層、棉、空腔）有沒有給程式調（#1564 第 4 支：前層照 front_variables）。
function optimizableTuned(entry, index) {
  const front = entry.front?.length ?? 0;
  if (index < front) return Boolean(entry.front_variables?.some(variable => variable.layer === index));
  return Boolean((index === front ? entry.porous_thickness : entry.cavity)?.adjustable);
}

function sourceBadge(key, labels = listing.provenance_labels) {
  return el("span", {class: "source-badge " + key}, el("i", {"aria-hidden": "true"}), labels[key]);
}

function needsPreviewBadge(result) {
  return result.spans.some(overlapsSmallCurve) || result.warnings.some(line => line.level !== "note") || Boolean(result.reference_only);
}

// 125 Hz 那一格（設計稿 IAM1）：清單上的曲線在對數頻率上內插，不另外算。
function absorptionAt(result, hz) {
  const f = result.frequencies_hz, a = result.absorption;
  const i = f.findIndex(value => value >= hz);
  if (i < 0) return a.at(-1);
  if (i === 0 || f[i] === hz) return a[i];
  const t = Math.log(hz / f[i - 1]) / Math.log(f[i] / f[i - 1]);
  return a[i - 1] + t * (a[i] - a[i - 1]);
}

function showPreview(box, {svg, warnings, showBadge, a125, arrangement}) {
  const curve = svg.cloneNode(true);
  curve.setAttribute("preserveAspectRatio", "none");  // 清單的小曲線拉滿那一格（線寬由 CSS 固定不變形）
  box.replaceChildren(curve);
  if (arrangement) box.append(el("small", {class: "preview-note", text: arrangement}));
  const row = box.closest("article");
  const cell = row.querySelector(".a125");
  if (cell && a125 != null) cell.textContent = a125.toFixed(2);
  if (showBadge) {
    box.append(el("span", {class: "preview-warning", text: "⚠ 有提醒", title: warnings.join("\n")}));
  }
  if (!warnings.length) return;
  const details = row.querySelector("dl");
  details.append(el("dt", {text: "曲線提醒"}), el("dd", {}, el("ul", {}, ...warnings.map(text => el("li", {text})))));
}

async function drawPreviews() {
  if (drawingPreview) return;
  drawingPreview = true;
  try {
    while (pendingPreviews.length) {
      const {entry, box} = pendingPreviews.shift();
      if (box.childElementCount || !box.isConnected || box.closest("[hidden],details:not([open])")) continue;
      const body = JSON.stringify(entry);
      const cached = previewCache.get(entry.id);
      if (cached?.body === body) {
        showPreview(box, cached);
        continue;
      }
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), PREVIEW_TIMEOUT_MS);
      try {
        // ?preview 只標示清單請求，讓瀏覽器考卷可單獨攔截編輯器的 /api/material-curve；伺服器的算法相同。
        const reply = await api("/api/material-curve?preview", {method: "POST", headers: {"Content-Type": "application/json"},
          body, signal: controller.signal});
        if (!reply.ok || reply.body.status !== "drawn") throw new Error(reply.body.message || reply.body.error || reply.status);
        const warnings = reply.body.warnings.map(line => line.text);
        const reference = reply.body.reference_only;
        if (reference) warnings.push(reference.sentence, reference.why_only);
        // 背後接原牆的構造，預覽是當硬牆算的：伺服器回的那一句計算條件（arrangement）一起存進快取、寫在小曲線底下，
        // 跟分區頁同一個條件、同一句（#1247-g：修前快取沒存這一句，清單只看得到「背後接原牆」）。
        const preview = {body, svg: smallCurve(entry, reply.body), warnings, showBadge: needsPreviewBadge(reply.body),
          a125: absorptionAt(reply.body, 125), arrangement: entry.backing === "zone_wall" ? reply.body.arrangement : null};
        previewCache.set(entry.id, preview);
        showPreview(box, preview);
      } catch (error) {
        const timedOut = controller.signal.aborted;
        const reason = timedOut ? `曲線計算逾時：已等候 ${PREVIEW_TIMEOUT_MS / 1000} 秒。` : error.message;
        box.replaceChildren(el("span", {text: timedOut ? "曲線沒算完（等太久）" : "曲線無法顯示", title: reason}));
        const cell = box.closest("article").querySelector(".a125");
        if (cell) cell.textContent = "—";
        box.closest("article").querySelector("dl").append(el("dt", {text: "曲線"}), el("dd", {text: reason}));
      } finally {
        clearTimeout(timer);
      }
    }
  } finally {
    drawingPreview = false;
  }
}

// 可調範圍那一格（設計稿 IAM1b）：棉的厚度選項、空腔範圍、合計最深，都是 mm；沒登記上下限的寫「上下限未定」。
// mm 留到小數兩位（g2 A29：修前四捨五入到整數，12.5 與 13 mm 都寫成 13）。
function rangeText(entry) {
  if (entry.kind !== "optimizable" && entry.kind !== "tunable_layers") return "上下限未定";
  const mm = value => Number((value * 1000).toFixed(2));
  const parts = [];
  const wool = entry.porous_thickness;
  if (wool?.adjustable) parts.push("棉 " + (wool.choices_m?.length ? wool.choices_m.map(mm).join("／") : wool.range_m.map(mm).join("–")));
  const gap = entry.cavity;
  // 空腔初值空白或 0：樣板沒有空氣層，搜尋不調它（search_library.cavity_notes 同一條規則），不列成可調範圍
  // （逐塊審主線第二步「材料庫與設計器」高 7：修前內建 24K、96K 寫「空腔 0–250」，搜尋實際不調）。
  if (gap?.adjustable && !gap.initial_m) parts.push("直接貼牆，這一場不調空腔");
  else if (gap?.adjustable) parts.push("空腔 " + (gap.choices_m?.length ? gap.choices_m.map(mm).join("／") : gap.range_m.map(mm).join("–")));
  // 前面疊的層給程式調的格子（#1564 第 4 支）：「圓孔板孔徑 6–10」，有規格寫規格。
  for (const item of entry.front_variables ?? []) {
    const layer = entry.front[item.layer], spec = form()[layer.kind];
    const what = item.field === "thickness_m" ? "板厚" : spec.fields[item.field].label;
    const fine = value => Number((value * 1000).toFixed(2));  // 板厚、孔徑是零點幾 mm 的量，不四捨五入到整數
    parts.push(spec.label + what + " " + (item.choices?.length ? item.choices.map(fine).join("／") : item.range.map(fine).join("–")));
  }
  // 可調多層構造（可調 VPR）照它登記的每一格變數寫（g2 A29：修前一律「上下限未定」）；不是長度的（板的面密度）照原單位寫，不換成 mm。
  // 可調 VPR 用跟分區頁、搜尋同一套字：鋼板的「板重」、「背襯厚」（Fable 審 L9：修前寫層種類通用名「薄板層面密度」「多孔層厚」）。
  const vpr = entry.structure === "vpr", vprLayer = {board: "鋼板", porous: "背襯"}, vprField = {surface_mass_kg_m2: "板重"};
  for (const item of entry.kind === "tunable_layers" ? entry.variables : []) {
    const kind = entry.layers[item.layer].kind, spec = form()[kind], field = spec.fields[item.field];
    const metres = item.field.endsWith("_m"), show = value => metres ? mm(value) : value;
    const what = (vpr && vprField[item.field]) || (item.field === "thickness_m" ? "厚" : field.label);
    parts.push(((vpr && vprLayer[kind]) || spec.label) + what + " " + (item.choices?.length ? item.choices.map(show).join("／") : item.range.map(show).join("–")) +
      (metres ? "" : " " + field.unit));
  }
  if (entry.max_total_depth_m) parts.push("合計 ≤ " + mm(entry.max_total_depth_m));
  return parts.join(" · ") || "上下限未定";
}

function rowActions(row) {
  const {entry, builtin} = row;
  const actions = el("div", {class: "catalog-actions"}, window.materialPreferences.star(entry));
  const locked = !!listing.user_file_problem;
  if (tunableLayers(entry)) actions.append(el("small", {text: "這一頁還不能看內容與編輯"}));
  else if (entry.kind === "construction" || entry.kind === "optimizable") {
    actions.append(el("button", {type: "button", class: "copy quiet", text: "複製去改", disabled: locked,
      on: {click: () => leavePage(designerUrl(entry.id, true))}}));
  } else actions.append(el("button", {type: "button", class: "copy quiet", text: "複製", disabled: locked, on: {click: () => copyFromList(entry)}}));
  if (!builtin) actions.append(el("button", {type: "button", class: "delete danger", text: "刪除", on: {click: () => deleteEntry(entry, row.version)}}));
  return actions;
}

// 一列（設計稿 IAM1／IAM1b）：剖面小圖、名稱（點了打開）、吸音小曲線、125 Hz、（最佳化材料）可調範圍。
// 擴散係數（#1401）：沒帶就是產品預設值；帶了寫數字（或逐頻帶）與出處。
function scatteringText(scattering) {
  if (!scattering) return "沒填，用預設值";
  const value = scattering.bands ? scattering.bands.map(band => `${band.frequency_hz} Hz ${band.value}`).join("、") : String(scattering.value);
  return `${value}（${scattering.source}）`;
}

// 種類、算法、出處、能貼在哪收在第三層「細節」，平常不佔版面。
function catalogRow(row, previews) {
  const {entry, builtin, placement, basis} = row;
  const {layers, backing} = sectionLayers(entry);
  const stack = layers.map(layer => layer.name).join("、") || "無分層資料";
  const section = entry.kind === "construction" ? stack + "，" + backingWords(backing) : stack;
  const box = el("div", {class: "preview", text: "計算中…"});
  previews.push({entry, box});
  const inDesigner = entry.kind === "construction" || entry.kind === "optimizable";
  const open = tunableLayers(entry) ? el("span", {class: "open-name", text: entry.label}) :
    inDesigner ? el("a", {class: "open", href: designerUrl(entry.id), text: entry.label, on: {click: event => {
      // 用新分頁開（Ctrl／Shift／中鍵）這一頁留著，不用問；這一頁換過去才照編輯器的草稿問一次。
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button) return;
      event.preventDefault();
      leavePage(designerUrl(entry.id));
    }}}) :
      el("button", {type: "button", class: "open", text: entry.label, on: {click: () => { if (draftMayGo()) openEntry(row, false); }}});
  // 有一層沒有厚度資料（例如沒填板厚的薄板）：加總只算得到有厚度的層，照設計器那樣標明（g2 A28：修前照寫「50 mm」）。
  const total = layers.some(l => l.hasThickness) ? Number(layers.reduce((sum, layer) => sum + layer.mm, 0).toFixed(2)) + " mm" +
    (layers.every(l => l.hasThickness) ? "" : "（未計無厚度資料的層）") : "未知";
  const details = el("dl");
  for (const [name, value] of [["代號", entry.id], ["種類", kindText(entry)], ["總厚", total], ["阻抗怎麼得到", basis],
    ["吸音曲線算法", layers.length ? "各層以傳遞矩陣法疊合，再算無規入射吸音率" :
      entry.material.kind === "measured_impedance" ? "按實測表面阻抗算無規入射吸音率，表外用底構造補值" :
        "按固定表面阻抗算無規入射吸音率"], ["房間側 → 牆側", section], ["出處與條件", entry.source], ["能貼在哪", placement.reason]]) {
    details.append(el("dt", {text: name}), el("dd", {text: value}));
  }
  details.append(el("dt", {text: "數據來源"}), el("dd", {}, sourceBadge(entry.provenance)));
  details.append(el("dt", {text: "擴散係數"}), el("dd", {text: scatteringText(entry.scattering)}));
  const kind = catalogKind(entry, placement);
  return el("article", {class: "material-item", "data-id": entry.id},
    el("div", {class: "catalog-grid " + kind},
      sectionIcon(layers, backing, section, entry),
      el("div", {class: "material-name"}, open, builtin ? null : el("small", {text: "我的"}),
        entry.kind === "construction" && backing !== "rigid" ? el("small", {text: backingWords(backing)}) : null),
      box, el("div", {class: "a125", text: ""}),
      kind === "optimizable" ? el("div", {class: "range", text: rangeText(entry)}) : null,
      rowActions(row)),
    el("details", {class: "material-details"}, el("summary", {text: "細節"}), details));
}

// 現成尺寸（玻璃棉 50 mm 貼牆那幾筆）是可調玻璃棉的幾個點：收進一格，不另外佔列（設計稿 IAM1b 只列 12 筆）。
function presetIds(rows) {
  return new Set(rows.flatMap(row => row.entry.preset_members ?? []));
}

function catalogPanel(kind, rows) {
  const panel = byId("panel-" + kind);
  const list = panel.querySelector(".catalog-list");
  const headings = kind === "fixed" ? ["圖示", "名稱", "吸音 · 20 Hz–5 kHz", "125 Hz"] :
    ["剖面", "名稱", "吸音 · 20 Hz–5 kHz", "125 Hz", "可調範圍 · mm"];
  const head = el("div", {class: "catalog-grid columns " + kind}, ...headings.map(text => el("div", {text})));
  const openGroups = new Set([...list.querySelectorAll(".catalog-group[open]")].map(group => group.dataset.name));
  list.replaceChildren(head);
  const presets = presetIds(rows);
  const folds = new Map([["現成尺寸", []], ["示範房", []], ["草稿", []]]);
  const groups = new Map(CATALOG_GROUPS[kind].map(name => [name, []]));
  for (const row of rows) {
    const fold = presets.has(row.entry.id) ? "現成尺寸" : row.placement.group === "demo109" ? "示範房" :
      row.entry.label.includes("草稿") ? "草稿" : null;
    if (fold) folds.get(fold).push(row);
    else groups.get(catalogGroup(row.entry, row.placement)).push(row);
  }
  const shown = [...groups.values()].reduce((sum, members) => sum + members.length, 0);
  byId("tab-" + kind).querySelector("small").textContent = String(shown);
  const previews = [];
  for (const [name, members] of groups) {
    if (!members.length) continue;
    list.append(el("h3", {class: "catalog-heading"}, name, el("small", {text: String(members.length)})));
    for (const row of members) list.append(catalogRow(row, previews));
  }
  for (const [name, members] of folds) {
    if (!members.length) continue;
    const parent = el("details", {class: "catalog-group", open: openGroups.has(name), "data-name": name},
      el("summary", {}, name, el("small", {text: String(members.length)})));
    parent.addEventListener("toggle", () => { if (parent.open) queuePreviews(); });
    list.append(parent);
    for (const row of members) parent.append(catalogRow(row, previews));
  }
  if (!rows.length) list.append(el("p", {text: "目前沒有材料"}));
  filterCatalog();
  return previews;
}

// 搜尋名稱：只藏不符的列，分組標題跟著藏（整組都不符時）。
function filterCatalog() {
  const words = (byId("catalog-search")?.value ?? "").trim().toLowerCase();
  for (const item of document.querySelectorAll(".catalog-list .material-item")) {
    item.hidden = Boolean(words) && !item.querySelector(".open,.open-name").textContent.toLowerCase().includes(words);
  }
  for (const heading of document.querySelectorAll(".catalog-heading")) {
    let next = heading.nextElementSibling, any = false;
    while (next?.classList.contains("material-item")) { any ||= !next.hidden; next = next.nextElementSibling; }
    heading.hidden = !any;
  }
  for (const group of document.querySelectorAll(".catalog-list .catalog-group")) {
    group.hidden = !group.querySelector(".material-item:not([hidden])");
  }
}

let catalogPreviews = [];
function queuePreviews() {
  pendingPreviews = catalogPreviews.filter(({box}) => !box.querySelector("svg,span") &&
    !box.closest("[hidden],details:not([open])"));
  void drawPreviews();
}

function renderCatalog(rows) {
  // 自己的材料排前面，接著列出唯讀的內建預設。
  const ordered = [...rows.filter(row => !row.builtin), ...rows.filter(row => row.builtin)];
  catalogPreviews = entryKinds.flatMap(kind => catalogPanel(kind, ordered.filter(row =>
    catalogKind(row.entry, row.placement) === kind)));
  queuePreviews();
}

function selectCatalog(kind) {
  const workspace = byId("entry-workspace");
  const wasHidden = workspace.hidden;
  workspace.hidden = kind === "elements";
  for (const item of catalogKinds) {
    const active = kind === item, tab = byId("tab-" + item);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    byId("panel-" + item).hidden = !active;
  }
  if (wasHidden && !workspace.hidden) resizeEditorPlot();
  queuePreviews();
}

function revealSavedEntry(entry) {
  const kind = catalogKind(entry);
  byId("catalog-search").value = "";
  filterCatalog();
  const row = byId("panel-" + kind).querySelector(`[data-id="${CSS.escape(entry.id)}"]`);
  const group = row.closest(".catalog-group");
  if (group) group.open = true;
  selectCatalog(kind);
  const tab = kind === "fixed" ? "指定材料" : "最佳化材料";
  return `在「${tab}」頁「${group?.dataset.name ?? catalogGroup(entry)}」`;
}

function initCatalog() {
  byId("catalog-search").addEventListener("input", () => { filterCatalog(); queuePreviews(); });
  for (const [i, kind] of catalogKinds.entries()) {
    const tab = byId("tab-" + kind);
    tab.addEventListener("click", () => selectCatalog(kind));
    tab.addEventListener("keydown", event => {
      const count = catalogKinds.length;
      const keys = {ArrowLeft: (i + count - 1) % count, ArrowRight: (i + 1) % count, Home: 0, End: count - 1};
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      const next = catalogKinds[keys[event.key]];
      selectCatalog(next);
      byId("tab-" + next).focus();
    });
  }
}
