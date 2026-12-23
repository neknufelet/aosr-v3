"use strict";

const backingLabels = {rigid: "硬牆", air: "空氣", zone_wall: "這一區原本的牆"};
// 剖面上、加一層按鈕上用的短名（設計稿 IAM3）。
const shortKind = {porous: "棉", air: "空氣", board: "薄板", fabric: "布", micro_perforated: "微孔板", perforated: "圓孔板", slotted: "長縫板"};
let elements, dimensionFields, draft;
let savedSnapshot;
let uncertainCreate;
// 送出 uncertainCreate 那一刻的草稿快照（#1257-c）：回覆遺失、之後找回那一筆時拿它當比對基準。
let uncertainSnapshot;
// 送出 uncertainCreate 那一次有沒有收到伺服器的回覆（5xx 之類的錯誤）：沒收到是斷線。找不回那一筆時照實講是哪一種（g2 B02 訊息）。
let uncertainAnswered = false;
// 打開的那一筆在材料庫檔裡的版本（清單每一筆帶 version）：改回同一筆時帶著（If-Match），別的分頁先改過就被擋，
// 不拿這一頁的舊草稿蓋過去（Astra 補審 #1286 第 1 條）。新的一筆、複製出來的沒有版本。
let openedVersion = null;
// 改回已存那一筆、回覆沒收到（斷線或 5xx）的那幾份，照送出先後排：下一次被擋在「別的分頁改過」時，檔裡那一筆是其中一份，
// 表示那一次其實存進去了。一份一份都留著（g2 B01 補完：修前只記最後一份，第二次又斷線就把第一次那一份忘了）。
let unsureUpdates = [];
let copiedOptimizable;
let selected = -1;
let readOnly = false;
let isNew = true;
let curveGeneration = 0;
let curveTimer;
const collidingIds = new Set();
const inactiveFields = new WeakMap();
const clothFields = ["backing_fabric_surface_mass_kg_m2", "backing_fabric_flow_resistance_pa_s_m"];

function button(text, action, attributes = {}) {
  return el("button", {type: "button", text, ...attributes, on: {click: action}});
}

function textureChip(layer) {
  const texture = materialTexture(layer.kind, layer.material_class);
  const svg = materialSvg("svg", {class: "chip", viewBox: "0 0 24 24", "aria-hidden": "true"});
  svg.append(materialSvg("rect", {width: 24, height: 24, ...(texture === "air" ? {style: "fill:var(--mat-air)"} : {fill: `url(#mat-${texture})`})}));
  return svg;
}

function kindName(kind) {
  return listing.material_form[kind].label;
}

function elementName(layer) {
  const fields = listing.material_form[layer.kind].fields;
  const keys = Object.keys(fields).filter(key => key !== "flow_resistivity_source" && !dimensionFields[layer.kind].includes(key));
  const hasCloth = Object.hasOwn(layer, clothFields[0]);
  const row = elements.find(row => row.kind === layer.kind && row.first_layer &&
    Object.hasOwn(row.first_layer, clothFields[0]) === hasCloth &&
    keys.every(key => (layer[key] ?? fields[key].default) === (row.first_layer[key] ?? fields[key].default)));
  if (row) return row.name;
  return kindName(layer.kind) + (hasCloth ? "（背面貼布）" : "");
}

function displayNumber(number) {
  return Number(number.toPrecision(15));
}

function thicknessText(layer) {
  if (adjustableAir(layer) && !layer.thickness_m) return "初值無空腔";
  return layer.thickness_m == null ? "" : displayNumber(layer.thickness_m * 1000) + " mm";
}

function selectLayer(index) {
  selected = index;
  renderStack();
  renderFigure();
}

// 疊法一時接不起來（例如新加的板先落在最靠牆、還沒往房間側移）時開關只是暫時關著、不清掉：
// 移回接得起來的疊法，原本開著的照舊開著（審查中 2：修前加一片板就把每一層的開關都清掉，存成構造）。
function stackChanged(advancedOpen = false) {
  renderTuningOptions();
  renderStack(advancedOpen);
  renderFigure();
  requestCurve();
}

function moveLayer(index, offset) {
  const layers = draft.layers;
  const [layer] = layers.splice(index, 1);
  selected = index + offset;
  layers.splice(selected, 0, layer);
  stackChanged(byId("stack").querySelector(".advanced")?.open);
}

function removeLayer(index) {
  draft.layers.splice(index, 1);
  selected = -1;
  stackChanged();
}

function updateLayer(layer, refreshFields = false) {
  if (refreshFields) {
    renderStack(byId("stack").querySelector(".advanced")?.open);
  } else {
    const head = byId("stack").querySelector(".selected .layer-select");
    head.querySelector(".element-name").textContent = elementName(layer);
    head.querySelector(".size").textContent = thicknessText(layer);
  }
  renderFigure();
  requestCurve();
}

// 隱藏的值只留在這一層的畫面記憶中。草稿、曲線和存檔共用啟用中的欄位。
function setFieldActive(layer, key, active, initial = null) {
  if (!inactiveFields.has(layer)) inactiveFields.set(layer, {});
  const hidden = inactiveFields.get(layer);
  if (active && !Object.hasOwn(layer, key)) {
    layer[key] = hidden[key] ?? initial;
    delete hidden[key];
  } else if (!active && Object.hasOwn(layer, key)) {
    hidden[key] = layer[key];
    delete layer[key];
  }
}

function porousModelFields(layer) {
  const model = layer.model ?? listing.material_form.porous.fields.model.default;
  return model === "wilson_2015" ? ["porosity", "tortuosity"] : model === "mechel_1976" ? ["porosity"] : [];
}

function parameterField(layer, key, required = listing.required_fields[layer.kind].includes(key)) {
  const spec = listing.material_form[layer.kind].fields[key];
  const length = spec.unit === "m";
  const scale = length ? 1000 : key === "open_area" ? 100 : 1;
  const unit = length ? "mm" : key === "open_area" ? "%" : spec.unit;
  const value = layer[key] ?? spec.default;
  const options = Object.entries(spec.options);
  let input;
  if (options.length) {
    input = el("select", {name: key, disabled: readOnly});
    if (!required || value == null) input.append(el("option", {value: "", text: required ? "請選擇" : "（不填）"}));
    for (const [code, text] of options) input.append(el("option", {value: code, text}));
    input.value = value ?? "";
  } else {
    input = el("input", {type: "number", name: key, step: "any", disabled: readOnly,
      value: value == null ? "" : displayNumber(value * scale)});
  }
  input.addEventListener("input", () => {
    // 數字打到一半（例如 1e）瀏覽器給空字串、badInput 為真：不當成清空或沒填，草稿照舊；曲線與存檔由 unfinishedNumber 擋下
    // （g2 A19：修前選填的板厚被當成沒填、拿掉存進去）。
    if (input.validity?.badInput) {
      requestCurve();
      return;
    }
    // 還原原本省略的選項（例如流阻來源「未註明」），保留開檔時的欄位。
    const original = layer.kind === "porous" && (copiedOptimizable ?? openedEntry)?.porous;
    const restoreOmitted = original && !Object.hasOwn(original, key) && input.value === spec.default;
    if ((!input.value && !required) || restoreOmitted) delete layer[key];
    else if (!input.value) layer[key] = null;
    else if (options.length) layer[key] = input.value;
    else layer[key] = scale === 1 ? Number(input.value) : displayNumber(Number(input.value) / scale);
    if (key === "model") {
      const active = porousModelFields(layer);
      for (const key of ["porosity", "tortuosity"]) setFieldActive(layer, key, active.includes(key));
    }
    if (key === "hole_pattern") setFieldActive(layer, "hole_spacing_2_m", layer.hole_pattern === "rectangular");
    const refresh = key === "model" || key === "hole_pattern";
    updateLayer(layer, refresh);
    if (refresh) byId("stack").querySelector(`[name="${key}"]`).focus();
  });
  return el("label", {}, spec.label + (unit ? `（${unit}）` : "") + (required ? "＊" : ""), input);
}

function fieldGrid(layer, keys, required) {
  return el("div", {class: "params"}, ...keys.map(key => parameterField(layer, key, required)));
}

function porousOptions(layer) {
  return [fieldGrid(layer, ["flow_resistivity_source", "model"]), fieldGrid(layer, porousModelFields(layer), true),
    el("p", {class: "hint", text: "骨架壓縮模數與骨架損耗因數要一起填。填了，這一層就成了黏在薄板後面的背襯。"}),
    fieldGrid(layer, ["frame_compression_modulus_pa", "frame_loss_factor"])];
}

function plateGeometry(layer) {
  const pitch = layer.kind === "slotted" ? "slot_spacing_m" : "hole_spacing_m";
  if (!Object.hasOwn(layer, pitch)) return ["open_area"];
  if (layer.kind === "slotted") return [pitch];
  return layer.hole_pattern === "rectangular" ? [pitch, "hole_pattern", "hole_spacing_2_m"] : [pitch, "hole_pattern"];
}

function plateOptions(layer) {
  const slotted = layer.kind === "slotted";
  const spacingKey = slotted ? "slot_spacing_m" : "hole_spacing_m";
  const useSpacing = Object.hasOwn(layer, spacingKey);
  const choices = el("fieldset", {class: "geometry"}, el("legend", {text: "開孔資料"}));
  for (const [spacing, label] of [[false, "用開孔率"], [true, slotted ? "用縫距" : "用孔距＋排法"]]) {
    const radio = el("input", {type: "radio", name: "geometry", checked: spacing === useSpacing, disabled: readOnly});
    radio.addEventListener("change", () => {
      setFieldActive(layer, "open_area", !spacing);
      setFieldActive(layer, spacingKey, spacing);
      if (!slotted) {
        setFieldActive(layer, "hole_pattern", spacing, "square");
        setFieldActive(layer, "hole_spacing_2_m", spacing && layer.hole_pattern === "rectangular");
      }
      updateLayer(layer, true);
      byId("stack").querySelector('[name="geometry"]:checked').focus();
    });
    choices.append(el("label", {}, radio, label));
  }
  choices.append(fieldGrid(layer, plateGeometry(layer), true));
  const parts = [choices];
  if (layer.kind !== "micro_perforated") {
    const enabled = Object.hasOwn(layer, clothFields[0]);
    const check = el("input", {type: "checkbox", checked: enabled, disabled: readOnly});
    check.addEventListener("change", () => {
      for (const key of clothFields) setFieldActive(layer, key, check.checked);
      updateLayer(layer, true);
      byId("stack").querySelector('input[type=checkbox]').focus();
    });
    parts.push(el("label", {}, check, "背面貼布"));
    if (enabled) parts.push(fieldGrid(layer, clothFields, true));
  }
  return parts;
}

function layerBody(layer, index, advancedOpen) {
  const keys = listing.required_fields[layer.kind].filter(key => key !== "kind");
  const params = el("div", {class: "params"}, ...keys.map(key => parameterField(layer, key,
    !(key === "thickness_m" && adjustableAir(layer)))));
  // 薄板的板厚選填：聲學不用，只算進總深（Astra #1174 r1-1：鋼板 3 mm 不算進去，63 mm 的 VPR 會讀成 60 mm）。
  if (layer.kind === "board") params.append(parameterField(layer, "thickness_m", false));
  const fields = listing.material_form[layer.kind].fields;
  const options = layer.kind === "porous" ? porousOptions(layer) : fields.open_area ? [fieldGrid(layer, ["surface_mass_kg_m2"])] : [];
  const advanced = options.length ? el("details", {class: "advanced", open: advancedOpen}, el("summary", {text: "進階，一般不用填"}), ...options) : null;
  const tools = el("div", {class: "layer-tools"},
    button("往房間側移", () => moveLayer(index, -1), {class: "quiet", disabled: index === 0}),
    button("往牆側移", () => moveLayer(index, 1), {class: "quiet", disabled: index === draft.layers.length - 1}),
    button("拿掉", () => removeLayer(index), {class: "danger"}));
  return el("div", {class: "layer-body"}, params, tuningFields(layer), ...(fields.open_area ? plateOptions(layer) : []), advanced, readOnly ? null : tools);
}

function renderStack(advancedOpen = false) {
  const rows = draft.layers.map((layer, i) => {
    const open = i === selected;
    const head = button("", () => selectLayer(open ? -1 : i), {class: "layer-select", "aria-expanded": String(open)});
    head.append(String(i + 1), textureChip(layer), el("span", {class: "element-name", text: elementName(layer)}), el("span", {class: "size", text: thicknessText(layer)}));
    return el("article", {class: open ? "selected" : "", "data-kind": layer.kind},
      el("div", {class: "layer-head"}, head, tuningControl(layer, i)),
      open ? layerBody(layer, i, advancedOpen) : null);
  });
  byId("stack").replaceChildren(...rows);
}

function renderFigure() {
  const backing = tuningActive() ? "rigid" : draft.backing;
  const layers = draft.layers.map(layer => ({name: elementName(layer), short: shortKind[layer.kind] ?? kindName(layer.kind),
    texture: materialTexture(layer.kind, layer.material_class), mm: Math.max(0, (layer.thickness_m ?? 0) * 1000),
    hasThickness: layer.thickness_m != null || adjustableAir(layer), adjustable: tuningActive() && layerTuned(layer)}));
  byId("figure").replaceChildren(draft.layers.length ? flatSection(layers, backing, layers.map(l => l.name).join("、"),
    {index: selected, pick: selectLayer}) : el("p", {class: "hint", text: "加一層後即可查看剖面"}));
  byId("figure-key").replaceChildren(...layers.map((layer, i) => button(`${i+1}　${layer.name} ${thicknessText(draft.layers[i])}`,
    () => selectLayer(i), {"aria-pressed": String(i === selected)})));
  byId("figure-key").append(el("small", {class: "back-key", text: "背後：" + backingLabels[backing]}));
  const known = draft.layers.filter(layer => layer.thickness_m != null || (layer.kind === "air" && tuningActive()));
  const total = known.reduce((sum, layer) => sum + (layer.thickness_m ?? 0) * 1000, 0);
  byId("total").textContent = !known.length ? "—" : `${displayNumber(total)} mm` +
    (known.length === layers.length ? "" : "（未計無厚度資料的層）");
}

function renderCurve(reply) {
  byId("curve-state").textContent = reply.status === "drawn" ? "" : reply.message || reply.error;
  if (reply.status !== "drawn") return;
  byId("curve-basis").textContent = reply.basis || "";
  showPlotKey(reply);
  drawPlot(reply, zoneEmbed ? 155 : 320);
  const warnings = reply.warnings.map(note => note.text);
  byId("curve-notes").querySelector("ul").replaceChildren(...warnings.map(text => el("li", {text})));
  byId("curve-notes").hidden = !warnings.length;
}

function missingLayerField() {
  for (const [i, layer] of draft.layers.entries()) {
    const fields = listing.material_form[layer.kind].fields;
    const required = [...listing.required_fields[layer.kind]];
    if (fields.open_area) required.push(...plateGeometry(layer));
    if (Object.hasOwn(layer, clothFields[0])) required.push(...clothFields);
    if (layer.kind === "porous") {
      required.push(...porousModelFields(layer));
      const frame = ["frame_compression_modulus_pa", "frame_loss_factor"];
      if (frame.some(key => layer[key] != null)) required.push(...frame);
    }
    const missing = required.find(key => layer[key] == null && fields[key].default == null &&
      !(key === "thickness_m" && adjustableAir(layer)));
    if (layer.kind === "air" && missing === "thickness_m") return `第 ${i + 1} 層 空氣層的厚度還沒填`;
    if (missing) return `第 ${i + 1} 層的${fields[missing].label}還沒填`;
    if (layer.kind === "air" && tuningActive() && !adjustableAir(layer) && layer.thickness_m <= 0) {
      return `第 ${i + 1} 層 空氣層的厚度要大於 0；不要空氣就拿掉這一層`;
    }
  }
  return "";
}

// 畫面上打到一半的數字格（g2 A19）：疊層的參數格、給程式調的範圍格（沒有 name，A19 同類）與合計那兩格。
// 只看露在畫面上的格子；收起來、重畫過的格子已經換回草稿的值。範圍格的標籤只寫「下限」「上限」，名字取它自己的 aria-label。
function unfinishedNumber() {
  const rows = [...byId("stack").children];
  for (const input of document.querySelectorAll('#stack input[type="number"], #depth-limits input')) {
    if (!input.validity.badInput || input.closest("[hidden]")) continue;
    const name = (input.getAttribute("aria-label") ?? input.closest("label").firstChild.textContent).replace(/＊$/, "");
    const row = input.closest("#stack article");
    return (row ? `第 ${rows.indexOf(row) + 1} 層的` : "") + `「${name}」數字還沒打完，打完或清空再存`;
  }
  return "";
}

function requestCurve() {
  const ticket = ++curveGeneration;
  clearTimeout(curveTimer);
  const backing = tuningActive() ? "rigid" : draft.backing;
  renderProvenance();
  byId("condition").textContent = (tuningActive() ? "初值排法・" : "") + "無規入射・背後：" + backingLabels[backing] +
    (backing === "zone_wall" ? "（先當硬牆算）" : "");
  byId("save-message").textContent = "";
  byId("curve-state").textContent = plot ? "改過了，停手後重新算" : "計算中…";
  // 預覽只取疊層和背後，讓尚未填完的出處、名稱不影響物理曲線。散射係數也不帶（吸音曲線用不到）：修前數字填了、出處還沒填，
  // 改厚度時預覽被它擋下，補完出處又不重算，舊曲線與錯誤一直留著（g2 A31）；散射的檢查留給存檔（scatteringProblem）。
  const unchanged = unchangedOptimizable();
  const entry = unchanged ? openedEntry : draftDocument();
  const origin = unchangedPorousSource();
  const body = JSON.stringify(readOnly || unchanged ? entry : {...entry, label: "構造預覽", scattering: undefined,
    provenance: origin?.provenance ?? "model", source: origin?.source ?? "依各層物性推算", notes: [], links: origin?.links ?? []});
  curveTimer = setTimeout(async () => {
    const missing = unfinishedNumber() || (!unchanged && (missingLayerField() || tuningProblem(entry)));
    if (missing) {
      renderCurve({status: "incomplete", message: missing});
      return;
    }
    try {
      const reply = await api("/api/material-curve", {method: "POST", headers: {"Content-Type": "application/json"}, body});
      if (ticket === curveGeneration) renderCurve(reply.body);
    } catch (error) {
      if (ticket === curveGeneration) renderCurve({status: "error", message: error.message});
    }
  }, 500);
}

function renderPalette() {
  const kinds = new Map();
  for (const row of elements) if (!kinds.has(row.kind)) kinds.set(row.kind, row);
  byId("palette").replaceChildren(...Array.from(kinds.values(), row => {
    const add = button("", () => {
      const layer = structuredClone(row.first_layer ?? {kind: row.kind});
      draft.layers.push(layer);
      selected = row.first_layer ? -1 : draft.layers.length - 1;
      stackChanged();
    }, {"data-kind": row.kind, title: row.kind === "porous" ? "棉／泡棉（多孔）" : kindName(row.kind)});
    add.append("＋" + (shortKind[row.kind] ?? kindName(row.kind)));
    return add;
  }));
}

function newConstructionId() {
  return "construction_" + crypto.getRandomValues(new Uint32Array(2)).join("_");
}

const zoneParams = new URLSearchParams(location.search);
const zoneEmbed = zoneParams.get("embed") === "zones" && window.parent !== window;
const forCandidates = zoneEmbed && zoneParams.get("mode") === "search";
if (zoneEmbed) {
  document.body.classList.add("embedded-zones");
  // 嵌在分區頁的抽屜裡不要全站頂列與功能列（#1351）：外框是 app_shell.js 先產生的，這裡拿掉。
  for (const node of document.querySelectorAll(".app-top")) node.remove();
  if (forCandidates) {
    const label = document.querySelector('.backs input[value="zone_wall"]').closest("label");
    label.classList.add("unavailable");
    label.querySelector("small").textContent = label.title = "最佳化材料還不收";
  }
  byId("save").textContent = forCandidates ? "存入材料庫並加入候選" : "存入材料庫並選它";
  const curveConditions = el("details", {class: "curve-conditions"}, el("summary", {text: "曲線條件"}));
  byId("curve-notes").after(curveConditions);
  for (const id of ["curve-key", "curve-basis", "condition", "curve-notes"]) curveConditions.append(byId(id));
  const depth = Number(zoneParams.get("depth"));
  if (Number.isFinite(depth) && depth > 0) byId("zone-depth").textContent = `貼在 ${zoneParams.get("label")} 只用到 ${depth} mm 以內`;
}

function freshConstruction() {
  return {id: newConstructionId(), label: freeLabel("未命名構造"), kind: "construction",
    layers: [], backing: "rigid", placement: "wall", product: false, provenance: "model", source: "材料設計器依各層物性推算", links: [], notes: []};
}

function unchangedOptimizable() {
  return openedEntry?.kind === "optimizable" && snapshot() === savedSnapshot;
}

function unchangedPorousSource() {
  const original = copiedOptimizable ?? openedEntry;
  if (original?.kind !== "optimizable" || !tuningActive()) return null;
  const wool = woolIndex();
  const porous = draft.layers[wool];
  const sameLayer = (now, before, skipped) => {
    const fields = listing.material_form[now.kind].fields;
    return now.kind === before.kind && Object.keys({...before, ...now}).every(key =>
      skipped.includes(key) || (now[key] ?? fields[key]?.default) === (before[key] ?? fields[key]?.default));
  };
  // 前層（#1564 第 4 支）也要跟原本那一筆一樣：給程式調的那幾格的值不算（那是起點），沒調的格子改了就不是原本的出處。
  const front = draft.layers.slice(0, wool), originalFront = original.front ?? [];
  const same = sameLayer(porous, original.porous, ["thickness_m"]) && front.length === originalFront.length &&
    front.every((layer, i) => sameLayer(layer, originalFront[i], frontTuned(layer)));
  return same ? original : null;
}

function renderProvenance() {
  const provenance = listing.provenance_labels[readOnly ? draft.provenance : unchangedPorousSource()?.provenance ?? "model"];
  byId("source").textContent = provenance;
  byId("citation-provenance").textContent = provenance;
}

// 擴散係數（#1399、#1401）：一個數加出處；空白＝沒帶，用產品預設值。逐頻帶的照檔顯示、這裡不改。
function renderScattering() {
  const scattering = draft.scattering, bands = Boolean(scattering?.bands);
  const value = byId("scatter-value"), source = byId("scatter-source");
  value.hidden = bands;
  byId("scatter-bands").hidden = !bands;
  byId("scatter-bands").textContent = bands ? scattering.bands.map(band => `${displayNumber(band.frequency_hz)} Hz ${band.value}`).join("、") : "";
  if (document.activeElement !== value) value.value = scattering?.value ?? "";
  if (document.activeElement !== source) source.value = scattering?.source ?? "";
  source.hidden = byId("scatter-source-label").hidden = !scattering;
  value.disabled = source.disabled = readOnly || bands;
}

function scatteringProblem(entry) {
  const scattering = entry.scattering;
  if (!scattering || scattering.bands) return "";
  if (!Number.isFinite(scattering.value) || scattering.value < 0 || scattering.value > 1) return "擴散係數要填 0 到 1 的數字";
  return scattering.source.trim() ? "" : "擴散係數要寫出處";
}

function renderDesigner() {
  byId("name").value = draft.label;
  byId("name").disabled = readOnly;
  for (const input of document.querySelectorAll(".backs input, .where input")) {
    input.checked = input.value === draft[input.name];
    input.disabled = readOnly || (forCandidates && input.name === "backing" && input.value === "zone_wall");
  }
  byId("product").checked = draft.product;
  byId("product").disabled = readOnly;
  showKind();
  renderProvenance();
  for (const key of ["source", "links", "notes"]) {
    const input = byId("citation-" + key);
    input.value = key === "source" ? draft.source : (draft[key] ?? []).join("\n");
    input.disabled = readOnly;
  }
  byId("source").title = draft.source;
  renderScattering();
  byId("workspace").hidden = false;
  if (zoneEmbed) byId("entry-status").hidden = true;
  byId("entry-status").textContent = isNew ? "從房間側往牆側疊層，儲存後可在分區頁指定。" :
    (readOnly ? (draft.product ? "指定材料唯讀，可複製去改" : "內建材料唯讀，可複製去改") : "改這一筆，已經貼在分區上的不會跟著變");
  byId("palette").closest(".add").hidden = readOnly;
  byId("save").hidden = readOnly;
  byId("copy-designer").hidden = isNew;
  byId("copy-designer").disabled = Boolean(listing.user_file_problem);
  byId("copy-designer").textContent = readOnly ? "複製去改" : "複製一份";
  renderTuningOptions();
  renderStack(byId("stack").querySelector(".advanced")?.open);
  renderFigure();
}

function modelNotes(original, notes = []) {
  if (original.provenance === "model") return notes;
  const citation = `原來源：${listing.provenance_labels[original.provenance]}，出處：${original.source}，網址：${(original.links ?? []).join("、") || "無"}`;
  const line = citation.replace(/[\r\n]+/g, " ");
  // 按整行去重（#1286-2）：一條註記裡可以有好幾行，原來源那一行跟別的字寫在同一條時也要認得；只留第一次出現的那一行，
  // 其餘註記與同一條裡的分組原樣不動。已經有那一行就不再往前加。
  let seen = false;
  const kept = notes.flatMap(note => {
    const lines = note.split(/\r\n|\r|\n/);
    const unique = lines.filter(text => {
      if (text !== line) return true;
      if (seen) return false;
      seen = true;
      return true;
    });
    return unique.length === lines.length ? [note] : unique.length ? [unique.join("\n")] : [];
  });
  return seen ? kept : [line, ...kept];
}

function copyIdentity(original, recovered) {
  return {id: recovered?.id ?? freeId(original.id + "_copy", collidingIds), label: freeLabel(original.label + "（複本）", recovered?.id)};
}

function modelCopyCitation(original, notes, label = original.label) {
  return {provenance: "model", source: `照「${label}」改的`, links: [], notes: modelNotes(original, notes)};
}

function makeCopy(original) {
  copiedOptimizable = openedEntry?.kind === "optimizable" ? openedEntry : null;
  const citation = copiedOptimizable ? {} : modelCopyCitation(openedEntry ?? original, original.notes, original.label);
  draft = {...draft, ...copyIdentity(original), ...citation, product: false};
  openedEntry = null;
  openedVersion = null;
  uncertainCreate = null;
  isNew = true;
  readOnly = false;
  savedSnapshot = null;
}

// 材料頁表單按「複製去改」時暫存的那一份（#1253-a；鍵同 materials.js 的 DESIGNER_COPY_KEY）：代號對得上、而且是固定多層構造才用，
// 沒有或對不上就照檔裡那一份。設計器每次開頁一開始就拿出來並清掉（takeFormCopy），不管這一次開不開得成、走不走得到用它那一步：
// 修前只在用它時才清，開頁失敗或從別的路進來就留著，之後重新整理或上一頁／下一頁默默套上舊暫存（#1468 材料線審查 L2）。
function takeFormCopy() {
  let text = null;
  try {
    text = sessionStorage.getItem("aosr-designer-copy");
    sessionStorage.removeItem("aosr-designer-copy");
  } catch { return null; }
  try { return JSON.parse(text ?? "null"); } catch { return null; }
}

function formCopy(entry, id, stored) {
  return entry?.id === id && entry.kind === "fixed" && entry.material?.kind === "assembly" ? entry : stored;
}

async function initDesigner() {
  const carried = takeFormCopy();
  const [materials, parts] = await Promise.all([api("/api/materials"), api("/api/material-elements")]);
  if (!materials.ok || !parts.ok) throw new Error(materials.body.error || parts.body.error || "讀不到材料資料");
  listing = materials.body;

  elements = parts.body.elements;
  dimensionFields = parts.body.dimension_fields;
  const query = new URLSearchParams(location.search);
  const copying = query.has("copy");
  const id = query.get(copying ? "copy" : "id");
  if (listing.user_file_problem && (id === null || copying)) throw new Error(listing.user_file_problem);
  if (id === null) {
    draft = freshConstruction();
    if (zoneEmbed) {
      draft.backing = forCandidates ? "rigid" : "zone_wall";
      draft.placement = ["floor", "ceiling_build"].includes(zoneParams.get("placement")) ? zoneParams.get("placement") : "wall";
    }
  } else {
    const row = listing.materials.find(item => item.entry.id === id);
    if (!row) throw new Error(listing.user_file_problem || "材料庫找不到這一筆材料");
    const entry = copying && row.entry.kind === "fixed" ? formCopy(carried, id, row.entry) : row.entry;
    openedEntry = entry;
    openedVersion = row.version ?? null;
    if (entry.kind === "optimizable") {
      draft = optimizableDraft(entry);
    } else if (entry.kind === "construction") {
      draft = structuredClone(entry);
    } else if (copying && entry.kind === "fixed" && entry.material.kind === "assembly") {
      const {id, label, provenance, source, links, notes} = entry;
      const {layers, backing} = entry.material;
      const group = row.placement.group;
      draft = {id, label, provenance, source, links, notes, kind: "construction", layers, backing, product: false,
        placement: ["floor", "ceiling_build", "door_window"].includes(group) ? group : "wall"};
      // 散射係數整個帶過來（含出處、逐頻帶）：修前只抄上面幾格，複製出來的那一份散射不見、改照產品預設值算（g2 A13）。
      if (entry.scattering) draft.scattering = structuredClone(entry.scattering);
    } else {
      throw new Error("這種材料無法在設計器開啟");
    }
    if (copying) {
      makeCopy(entry);
    } else {
      isNew = false;
      readOnly = Boolean(entry.product || row.builtin);
      // 可以改的構造存檔時一律存成「模型」並補原來源那一行（saveConstruction 的 modelNotes）；打開時就先放進註記，
      // 畫面上看到的就是會寫進去的（#1286-3：修前要按過一次儲存才看得到）。
      if (!readOnly && entry.kind === "construction") draft.notes = modelNotes(entry, draft.notes);
    }
  }
  savedSnapshot = copying ? null : snapshot();
  renderPalette();
  renderDesigner();
  requestCurve();
}

async function putConstruction(document, create, version = null) {
  // 斷線時只記這一頁剛送出的那份；收到明確拒收就不是遺失回覆。
  const earlier = unsureUpdates;
  if (create) {
    uncertainCreate = structuredClone(document);
    // 送出那一刻的草稿快照：回覆遺失、之後找回這一筆時，比對基準就是它（#1257-c）。
    uncertainSnapshot = snapshot();
    uncertainAnswered = false;
  } else unsureUpdates = [...earlier, structuredClone(document)];
  const guard = create ? {"If-None-Match": "*"} : version ? {"If-Match": version} : {};
  const reply = await api("/api/materials/" + encodeURIComponent(document.id), {method: "PUT",
    headers: {"Content-Type": "application/json", ...guard}, body: JSON.stringify(document)});
  if (create) uncertainAnswered = true;
  if (reply.ok && !reply.body.material_id) throw new Error(reply.body.error || "沒有收到存檔回覆");
  if (reply.ok || (create && reply.status < 500)) uncertainCreate = null;
  // 被擋在「別的分頁改過」：這一次送的沒寫進去，拿掉；先前沒收到回覆的那幾份還沒核對過，留著等 changedElsewhere 核對。
  // 斷線（上面 api 丟例外）或 5xx：這一份跟先前的都留著，不知道哪一份寫進去了。
  // （g2 B01：修前這一下就忘掉，核對那一次清單又斷線的話，之後每次存檔都當成別的分頁改過）。
  if (reply.ok || (reply.status && reply.status < 500)) unsureUpdates = reply.body?.conflict === "changed" ? earlier : [];
  return reply;
}

function comparableEntry(entry) {
  // 清單會展開預設值，並修掉字串兩端空白；只在核對失去回覆的新筆時這樣比較。
  return JSON.stringify(entry, (_, value) => {
    if (typeof value === "string") return value.trim();
    if (!value || typeof value !== "object" || Array.isArray(value)) return value;
    const fields = {...value};
    if (fields.kind === "porous") {
      fields.model ??= listing.material_form.porous.fields.model.default;
      if (fields.flow_resistivity_source === "unspecified") delete fields.flow_resistivity_source;
    }
    return Object.fromEntries(Object.keys(fields).sort()
      .filter(key => fields[key] != null && !(Array.isArray(fields[key]) && !fields[key].length))
      .map(key => [key, fields[key]]));
  });
}

// 改回同一筆被擋在「別的分頁改過」：先核對檔裡那一筆。是這一頁送過、回覆沒收到的其中一份（earlier 逐一比；那一次其實存進去了），
// 跟這次要存的一樣就算存好，不一樣就照檔裡現在的版本再送這一份；都不是就照講，草稿留著不蓋
// （Astra 補審 #1286 第 1 條：回覆遺失先核對）。
async function changedElsewhere(document, refused, earlier) {
  const reply = await api("/api/materials");
  const row = reply.ok ? reply.body.materials?.find(item => item.entry.id === document.id && !item.builtin) : null;
  const stored = row && comparableEntry(row.entry);
  if (!row || ![document, ...earlier].some(sent => sent?.id === document.id && comparableEntry(sent) === stored)) return refused;
  // 核對到了：檔裡那一筆就是這一頁送過的，當下記住它的版本、不再當成沒收到回覆（g2 B01：修前要等重送成功才記，
  // 重送被別的原因擋下（例如名稱撞名）時版本停在舊的，之後每次存檔都被當成別的分頁改過）。
  if (document.id === openedEntry?.id) openedVersion = row.version ?? null;
  unsureUpdates = unsureUpdates.filter(sent => sent.id !== document.id);
  if (stored === comparableEntry(document)) return {ok: true, status: 200, body: {material_id: document.id, version: row.version}};
  return putConstruction(document, false, row.version);
}

// 上一次新增沒收到回覆、核對時檔裡也還沒有的那一份（#1257-b）：人再按儲存時照新增送，撞到同一個代號時拿它核對，
// 落地的正是這一份（只是晚到）就改那一筆，不另取代號再建一筆。
let lateCreate = null;

async function recoverCreate() {
  if (!uncertainCreate) return;
  const reply = await api("/api/materials");
  if (!reply.ok || reply.body.user_file_problem || !reply.body.materials) {
    throw new Error(reply.body.user_file_problem || reply.body.error || "無法核對上次存檔");
  }
  listing = reply.body;
  const found = listing.materials.find(row => row.entry.id === uncertainCreate.id);
  if (found && !found.builtin && comparableEntry(found.entry) === comparableEntry(uncertainCreate)) {
    if (!isNew) return found;  // 換種類另存的複本已在檔內，畫面仍編輯原草稿；帶著它的版本改回去。
    openedEntry = found.entry;
    // 找回的那一筆的版本也要記：改名重送照它核對（Astra 審第三批第 1 條：修前沒記，重送不帶版本，
    // 另一分頁剛存的被蓋回去、剛刪的被建回來）。
    openedVersion = found.version ?? null;
    // 比對基準換成送出那一份時的草稿（#1257-c：修前留著開頁時的空白快照，拿掉所有層後被判成「沒改」，首筆原樣再送一次還顯示存好）。
    savedSnapshot = uncertainSnapshot;
    isNew = false;
  }
  // 換種類另存的複本（isNew 是 false）一樣要擋（g2 B02：修前只看全新的一筆，複本被別的分頁刪掉照樣建回來；
  // 晚到落地的那一份也沒記著，撞號另取代號、多建一份）。
  const missing = !found;
  // 找到的那一筆正是先前記著的晚到那一份（第二次新增又掉線、第一次那一份這時才落地）：記著的留著，撞號時拿它核對、改這一筆；
  // 修前清掉，撞號另取代號再建一筆、留兩筆（#1468 材料線審查 L1）。
  const lateLanded = found && !found.builtin && lateCreate && comparableEntry(found.entry) === comparableEntry(lateCreate);
  lateCreate = missing ? uncertainCreate : lateLanded ? lateCreate : null;
  uncertainCreate = null;
  // 上一次新增沒收到回覆、檔裡又找不到那一筆：可能根本沒寫進去，也可能寫進去了、別的分頁接著刪掉。分不出來就不默默再建一次
  // （Astra 補審 #1472 r1-5：修前照新增送出，把別分頁剛刪的建回來）；照講，人再按一次儲存才建。
  // 換種類另存的（isNew 是 false）找不到的是複本、打開的那一筆還在；收到錯誤就講伺服器回了錯誤，不講沒收到回覆（g2 B02 訊息）。
  if (missing) {
    const lead = uncertainAnswered ? "上一次儲存時伺服器回了錯誤" : "上一次儲存沒收到回覆";
    throw new Error(lead + (isNew ? "，材料庫裡也沒有這一筆（可能沒存進去，也可能別的分頁刪掉了）；要建成一筆新的就再按一次儲存。"
      : "，另存的複本不在材料庫裡（可能沒存進去，也可能別的分頁刪掉了）；原本那一筆沒動，要再另存一份就再按一次儲存。"));
  }
}

async function saveConstruction() {
  if (readOnly || byId("save").disabled) return;
  const message = byId("save-message");
  byId("save").disabled = true;
  byId("workspace").inert = true;
  // 頂列（複製去改、指定／最佳化、回材料庫）不在 workspace 裡：存檔中一起鎖，免得存到一半換成複本、存完寫回原件。
  document.querySelector(".designer-head").inert = true;
  byId("name").disabled = true;
  try {
    // 打到一半的數字格：沒改過的可調棉也擋，不拿草稿裡的舊值默默存（g2 A19）。
    const typing = unfinishedNumber();
    if (typing) throw new Error(typing);
    const recovered = await recoverCreate();
    const unchanged = unchangedOptimizable();
    // 沒改動原樣送與改過組草稿兩條路都過 withoutPresetLinks：只有帶構造預設對應的舊筆會變（#1468 N-03）。
    const document = withoutPresetLinks(unchanged ? structuredClone(openedEntry) : draftDocument());
    if (!unchanged) {
      const problem = (draft.layers.length ? "" : "至少要加一層材料") || missingLayerField() || tuningProblem(document) ||
        scatteringProblem(document);
      if (problem) throw new Error(problem);
    }
    if (forCandidates && document.backing === "zone_wall") throw new Error("最佳化材料整塊構造時，背後須選硬牆或空氣");
    if (zoneEmbed && !forCandidates && document.kind === "optimizable") throw new Error("指定材料須固定厚度，請關閉「給程式調」");
    const switching = !isNew && document.kind !== openedEntry.kind;
    let copy;
    if (switching) {
      const names = listing.entry_kind_labels;
      if (!window.confirm(`這一筆已經存成${names[openedEntry.kind]}，改成${names[document.kind]}只能另存一份新的；原本那筆不動。`)) return;
      copy = {...copyIdentity(draft, recovered?.entry.kind === document.kind ? recovered.entry : null),
        ...modelCopyCitation(openedEntry, draft.notes, openedEntry.kind === "optimizable" ? openedEntry.label : draft.label)};
    } else if (copiedOptimizable && document.kind === "construction") {
      copy = modelCopyCitation(copiedOptimizable, draft.notes);
    }
    if (copy) {
      // 出處、網址是畫面上看得到、改得到的兩格：使用者自己填過（跟原本那一筆不同）就照填的存，不換成「照…改的」
      // （逐塊審主線第二步「材料庫與設計器」高 8，Astra：可調棉關掉給程式調、填好自己的測試報告，存檔被改寫）。
      const before = copiedOptimizable ?? openedEntry;
      const typedSource = document.source && document.source !== before.source;
      if (typedSource) delete copy.source;
      // 出處自己打了、網址那一格沒動：網址也照畫面上那一格存（#1468 第一包 L5：修前照樣清成空，存完畫面也跟著清掉）。
      if (typedSource || ((document.links ?? []).length && JSON.stringify(document.links) !== JSON.stringify(before.links ?? []))) delete copy.links;
      Object.assign(document, copy);
    } else if (!unchanged && !unchangedPorousSource()) {
      const original = copiedOptimizable ?? openedEntry ?? draft;
      document.provenance = "model";
      if (document.notes || original.provenance !== "model") document.notes = modelNotes(original, draft.notes);
    }
    const create = isNew || (switching && recovered?.entry.kind !== document.kind);
    const version = document.id === openedEntry?.id ? openedVersion : recovered?.entry.id === document.id ? recovered.version : null;
    const earlier = unsureUpdates;
    let reply = await putConstruction(document, create, version);
    if (create && reply.status === 409 && reply.body.conflict === "id" && lateCreate?.id === document.id) {
      reply = await changedElsewhere(document, reply, [lateCreate]);
    }
    if (create && reply.status === 409 && reply.body.conflict === "id") {
      collidingIds.add(document.id);
      document.id = newConstructionId();
      if (isNew) draft.id = document.id;
      reply = await putConstruction(document, true);
      if (reply.status === 409 && reply.body.conflict === "id") {
        collidingIds.add(document.id);
        if (isNew) draft.id = newConstructionId();
        throw new Error("自動編號又重複了，請再按一次儲存。");
      }
    }
    if (reply.status === 409 && reply.body.conflict === "changed") reply = await changedElsewhere(document, reply, earlier);
    if (!reply.ok) throw new Error(reply.body.error || String(reply.status));
    lateCreate = null;
    openedVersion = reply.body.version ?? null;
    if (copy) Object.assign(draft, copy);
    draft.id = document.id;
    draft.provenance = document.provenance;
    draft.notes = document.notes;
    openedEntry = structuredClone(document);
    copiedOptimizable = null;
    const row = listing.materials.find(item => item.entry.id === draft.id);
    if (row) Object.assign(row, {entry: openedEntry, version: openedVersion});
    else listing.materials.push({entry: openedEntry, builtin: false, version: openedVersion});
    isNew = false;
    savedSnapshot = snapshot();
    readOnly = draft.product;
    if (!zoneEmbed) history.replaceState(null, "", designerUrl(draft.id));
    renderDesigner();
    if (zoneEmbed) parent.postMessage({type: "aosr-material-saved", id: draft.id}, location.origin);
    message.className = "ok";
    message.textContent = `已存到「${draft.product ? "指定材料" : "最佳化材料"}」頁。`;
  } catch (error) {
    message.className = "notice";
    message.textContent = error.message;
  } finally {
    byId("workspace").inert = false;
    document.querySelector(".designer-head").inert = false;
    byId("name").disabled = readOnly;
    byId("save").disabled = false;
  }
}

function snapshot() {
  // 相同欄位刪掉再填回來，鍵的排列順序不算修改。
  return JSON.stringify(draftDocument(), (_, value) => value && typeof value === "object" && !Array.isArray(value)
    ? Object.fromEntries(Object.keys(value).sort().map(key => [key, value[key]])) : value);
}

function hasUnsavedDraft() { return Boolean(draft && !readOnly && snapshot() !== savedSnapshot); }
function designerSaving() { return byId("workspace").inert; }

window.addEventListener("beforeunload", event => {
  if (hasUnsavedDraft()) {
    event.preventDefault();
    event.returnValue = true;
  }
});

window.addEventListener("resize", () => {
  if (plot) plot.setSize({width: chartWidth(), height: zoneEmbed ? 155 : 320});
});

for (const key of ["source", "links", "notes"]) {
  byId("citation-" + key).addEventListener("input", event => {
    const text = event.target.value;
    draft[key] = key === "source" ? text : text.split("\n").map(line => line.trim()).filter(Boolean);
    byId("source").title = draft.source;
    renderProvenance();
    byId("save-message").textContent = "";
  });
}

let keptScatterSource = "";  // 數字清掉時記住打過的出處，再填數字時接回來
byId("scatter-value").addEventListener("input", event => {
  const text = event.target.value.trim();
  if (draft.scattering) keptScatterSource = draft.scattering.source;
  // 打到一半的數字（例如 1e）瀏覽器給空字串、badInput 為真：不當清空，記成擋存檔的壞數字。
  if (event.target.validity.badInput) draft.scattering = {value: NaN, source: keptScatterSource};
  else if (text === "") delete draft.scattering;
  else draft.scattering = {value: Number(text), source: keptScatterSource};
  renderScattering();
  byId("save-message").textContent = "";
});
byId("scatter-source").addEventListener("input", event => {
  keptScatterSource = event.target.value;
  if (draft.scattering) draft.scattering = {...draft.scattering, source: event.target.value};
  byId("save-message").textContent = "";
});

byId("save").addEventListener("click", saveConstruction);
byId("copy-designer").addEventListener("click", () => {
  const url = designerUrl(draft.id, true);
  makeCopy(draft);
  history.replaceState(null, "", url);
  renderDesigner();
  requestCurve();
  byId("save-message").textContent = "這是複本，儲存後會新增一筆參數構造。";
});
byId("name").addEventListener("input", event => {
  draft.label = event.target.value;
  renderProvenance();
  byId("save-message").textContent = "";
});
for (const input of document.querySelectorAll(".backs input, .where input")) {
  input.addEventListener("change", () => {
    draft[input.name] = input.value;
    byId("save-message").textContent = "";
    if (input.name === "backing") {
      renderFigure();
      requestCurve();
    }
  });
}
// 頂上兩格（設計稿 IAM3）：指定材料＝買來的或照抄的、不拆（product）；最佳化材料＝程式可以調。勾選框留著給鍵盤與讀屏。
function showKind() {
  const product = byId("product");
  for (const choice of document.querySelectorAll(".kind-seg button")) {
    choice.setAttribute("aria-pressed", String(String(product.checked) === choice.dataset.product));
    choice.disabled = product.disabled;
  }
  // 回材料庫時帶這一筆的代號（#1257-f）：材料庫頁照它打開所在的分頁與收著它的那一組；還沒存過的新草稿不帶。
  const shown = draft && !isNew ? "?" + new URLSearchParams({show: draft.id}) : "";
  byId("back").href = "/materials" + shown + (product.checked ? "" : "#param");
}
for (const choice of document.querySelectorAll(".kind-seg button")) {
  choice.addEventListener("click", () => {
    if (String(byId("product").checked) !== choice.dataset.product) byId("product").click();
  });
}
byId("product").addEventListener("change", showKind);
byId("product").addEventListener("change", event => {
  const wasTuning = tuningActive();
  draft.product = event.target.checked;
  // 開關在成品開著時只是暫時關著（#1564 第 4 支起不清掉）：關回成品後又在調，背後、合計最深、曲線也要跟著切回來（複審中 1）。
  if (wasTuning || tuningActive()) stackChanged();
  else {
    renderStack(byId("stack").querySelector(".advanced")?.open);
    byId("save-message").textContent = "";
  }
});
initDesigner().catch(error => { byId("entry-status").textContent = error.message; });
