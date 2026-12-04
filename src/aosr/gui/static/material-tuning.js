"use strict";

// 開關和範圍跟著各層移動，不把設計器的狀態混進物理層的欄位。
const thicknessSpecs = new WeakMap();
// 棉前面那幾層（#1564 第 4 支）：一層可以有好幾格給程式調（板厚、縫寬、縫距、孔徑、孔距），一格一組範圍；
// {adjustable, fields: {欄位: {range_m: [下限, 上限], choices_m, choicesText}}}。上下限空著的那一格不調。
const frontSpecs = new WeakMap();
const FRONT_KINDS = ["fabric", "board", "slotted", "perforated", "micro_perforated"];
const FRONT_FIELDS = ["thickness_m", "slot_width_m", "slot_spacing_m", "hole_diameter_m", "hole_spacing_m"];
let depthLimits = {};
let openedEntry = null;

function optimizableDraft(entry) {
  const {porous, porous_thickness, cavity, max_total_depth_m, suggested_total_depth_m,
    preset_members, template_preset, front = [], front_variables = [], ...common} = structuredClone(entry);
  for (const item of front_variables) {
    const spec = frontSpec(front[item.layer]);
    spec.adjustable = true;
    spec.fields[item.field] = {range_m: [...item.range], choices_m: item.choices ? [...item.choices] : null};
  }
  const layers = [...front, porous];
  thicknessSpecs.set(porous, porous_thickness);
  if (cavity) {
    const air = {kind: "air", thickness_m: cavity.initial_m};
    layers.push(air);
    thicknessSpecs.set(air, cavity);
  }
  depthLimits = {max_total_depth_m, suggested_total_depth_m};
  return {...common, kind: "construction", layers, backing: "rigid", placement: "wall", product: false};
}

function frontSpec(layer) {
  if (!frontSpecs.has(layer)) frontSpecs.set(layer, {adjustable: false, fields: {}});
  return frontSpecs.get(layer);
}

// 調厚度的那一層棉：最後一層多孔層（同搜尋的 wool_layer）；它前面的是前層，後面最多一層空氣（空腔）。
function woolIndex() {
  return draft.layers.findLastIndex(layer => layer.kind === "porous");
}

function isFront(layer) {
  return draft.layers.indexOf(layer) < woolIndex();
}

function tuningUnavailable() {
  if (draft.product) return "成品不拆，不給程式調";
  const layers = draft.layers, wool = woolIndex();
  const behind = layers.slice(wool + 1);
  if (wool >= 0 && layers.slice(0, wool).every(layer => FRONT_KINDS.includes(layer.kind)) &&
    (behind.length === 0 || (behind.length === 1 && behind[0].kind === "air"))) return "";
  return "依序疊板或布、一層棉、一層空氣才能給程式調";
}

// 這一層畫面上列得出的可調格：那種層有這一格，而且現在用著（縫距、孔距只在「用縫距／孔距」時才有）。
function frontFields(layer) {
  const fields = listing.material_form[layer.kind].fields;
  return FRONT_FIELDS.filter(key => fields[key] && (key === "thickness_m" ||
    listing.required_fields[layer.kind].includes(key) || Object.hasOwn(layer, key)));
}

function frontFieldLabel(layer, key) {
  return key === "thickness_m" ? "板厚" : listing.material_form[layer.kind].fields[key].label;
}

// 前層給程式調、有填東西的那幾格（上下限、買得到的值都空著＝不調；只填了一部分也列進去，讓存檔前的檢查擋下來，不默默當成不調）。
function frontTuned(layer) {
  const spec = frontSpecs.get(layer);
  if (!spec?.adjustable) return [];
  return frontFields(layer).filter(key => spec.fields[key]?.range_m.some(value => value != null) || spec.fields[key]?.choices_m?.length);
}

function layerTuned(layer) {
  return isFront(layer) ? Boolean(frontSpecs.get(layer)?.adjustable) : Boolean(thicknessSpecs.get(layer)?.adjustable);
}

function tuningActive() {
  return !tuningUnavailable() && draft.layers.some(layerTuned);
}

function adjustableAir(layer) {
  return layer.kind === "air" && !tuningUnavailable() && thicknessSpecs.get(layer)?.adjustable;
}

function tuningControl(layer, index) {
  const front = !tuningUnavailable() && isFront(layer);
  const reason = tuningUnavailable() || (front && !frontFields(layer).length ? "這一層沒有能調的格子" : "");
  const spec = thicknessSpecs.get(layer);
  const checked = !reason && layerTuned(layer);
  const toggle = button("", () => {
    if (front) {
      frontSpec(layer).adjustable = !checked;
    } else {
      const depth = layer.thickness_m ?? 0;
      if (!spec) thicknessSpecs.set(layer, {range_m: [layer.kind === "air" ? 0 : depth, depth], choices_m: null});
      thicknessSpecs.get(layer).adjustable = !checked;
    }
    const advancedOpen = selected === index && byId("stack").querySelector(".advanced")?.open;
    selected = index;
    stackChanged(advancedOpen);
    byId("stack").querySelectorAll('[role="switch"]')[index].focus();
  }, {role: "switch", "aria-label": `第 ${index + 1} 層給程式調`, "aria-checked": String(checked), disabled: readOnly || Boolean(reason)});
  return el("div", {class: "tune"}, el("span", {}, "給程式調 ", toggle), reason ? el("span", {text: reason}) : null);
}

function meters(value) {
  return value === "" ? null : displayNumber(Number(value) / 1000);
}

function millimeters(value) {
  return value == null ? "" : displayNumber(value * 1000);
}

function choicesInput(spec, label) {
  const input = el("input", {type: "text", disabled: readOnly, value: spec.choicesText ?? (spec.choices_m ?? []).map(millimeters).join(", "),
    placeholder: "多個厚度用逗號或空白分隔", "aria-label": label});
  input.addEventListener("input", () => {
    spec.choicesText = input.value;
    spec.choices_m = input.value.trim().split(/[\s,，]+/).filter(Boolean).map(meters);
    requestCurve();
  });
  return input;
}

// 前層一格一列：下限、上限（mm），板厚多一格買得到的板厚（可空＝連續）。上下限空著＝這一格不調。
function frontTuningFields(layer) {
  const spec = frontSpecs.get(layer);
  const rows = frontFields(layer).map(key => {
    const name = frontFieldLabel(layer, key);
    const item = spec.fields[key] ??= {range_m: [null, null], choices_m: null};
    const inputs = ["下限", "上限"].map((label, index) => {
      const input = el("input", {type: "number", step: "any", min: 0, disabled: readOnly, value: millimeters(item.range_m[index]),
        "aria-label": `${name}${label}（mm）`});
      // 打到一半（例如 1e）瀏覽器給空字串、badInput 為真：不當成清空，範圍照舊；曲線與存檔由設計器的 unfinishedNumber 擋下
      // （g2 A19 同類：修前兩格都當成清空，這一格變成不調，同層別格有調就默默存成少了這一格變數）。
      input.addEventListener("input", () => { if (!input.validity.badInput) item.range_m[index] = meters(input.value); requestCurve(); });
      return el("label", {}, label, input);
    });
    // 每一格都可以填買得到的值（可空＝連續）：材料庫收任何一格的規格，畫面看不到就改不了（審查中 4）。
    inputs.push(el("label", {}, "買得到的" + name, choicesInput(item, `${name}買得到的值（mm）`)));
    return el("div", {class: "params", "data-field": key}, el("span", {text: name}), ...inputs);
  });
  return el("fieldset", {class: "geometry"}, el("legend", {text: "範圍（mm，空著的那一格不調）"}), ...rows);
}

function tuningFields(layer) {
  if (!tuningActive() || !layerTuned(layer)) return null;
  if (isFront(layer)) return frontTuningFields(layer);
  const spec = thicknessSpecs.get(layer);
  const fields = ["下限", "上限"].map((label, index) => {
    const input = el("input", {type: "number", step: "any", min: 0, disabled: readOnly, value: millimeters(spec.range_m[index]),
      "aria-label": `範圍${label}（mm）`});
    // 打到一半同前層那幾格（g2 A19 同類）：範圍照舊，由 unfinishedNumber 講哪一格還沒打完，不講成沒填。
    input.addEventListener("input", () => { if (!input.validity.badInput) spec.range_m[index] = meters(input.value); requestCurve(); });
    return el("label", {}, label, input);
  });
  if (layer.kind === "porous") fields.push(el("label", {}, "買得到的厚度（mm）", choicesInput(spec)));
  return el("fieldset", {class: "geometry"}, el("legend", {text: "範圍（mm）"}), el("div", {class: "params"}, ...fields));
}

function renderTuningOptions() {
  const active = tuningActive();
  document.querySelector(".backs").hidden = active;
  document.querySelector(".where").parentElement.hidden = active;
  byId("tuned-backing").hidden = byId("depth-limits").hidden = !active;
  for (const input of byId("depth-limits").querySelectorAll("input")) {
    input.value = millimeters(depthLimits[input.name]);
    input.disabled = readOnly;
  }
  renderLimits(active);
}

// 上下限表（設計稿 IAM2）：程式會調的每一層一列（層、調什麼、範圍 mm），最後一列合計最深。只看不改的時候取代上面的輸入格。
function renderLimits(active) {
  const box = byId("limits");
  box.hidden = !(active && readOnly);
  if (box.hidden) return;
  byId("depth-limits").hidden = true;
  const range = spec => {
    const [low, high] = spec.range_m.map(millimeters);
    const choices = (spec.choices_m ?? []).map(millimeters);
    return `${low}–${high}` + (choices.length ? `（取 ${choices.join("／")}）` : "");
  };
  const rows = draft.layers.flatMap(layer => {
    const name = elementName(layer).split(/\s{2,}|　/)[0];
    if (isFront(layer)) return frontTuned(layer).map(key => [name, frontFieldLabel(layer, key), range(frontSpecs.get(layer).fields[key])]);
    const spec = thicknessSpecs.get(layer);
    if (layer.kind === "air" && spec?.adjustable && !spec.initial_m) return [["空腔", "深度", "直接貼牆，這一場不調"]];  // 同清單（高 7）
    return spec?.adjustable ? [[layer.kind === "air" ? "空腔" : name, layer.kind === "air" ? "深度" : "厚度", range(spec)]] : [];
  });
  if (depthLimits.max_total_depth_m) rows.push(["合計", "最深", String(millimeters(depthLimits.max_total_depth_m))]);
  box.replaceChildren(el("h6", {text: "上下限"}), el("table", {class: "limits"},
    el("thead", {}, el("tr", {}, ...["層", "可調項目", "範圍 · mm"].map(text => el("th", {text})))),
    el("tbody", {}, ...rows.map(cells => el("tr", {}, ...cells.map(text => el("td", {text})))))));
}

function thicknessDocument(layer) {
  const spec = thicknessSpecs.get(layer);
  const initial = layer.thickness_m ?? null;
  if (!spec?.adjustable) {
    const fixed = initial ?? 0;
    const result = {adjustable: false, range_m: [fixed, fixed], initial_m: initial};
    if (spec && Object.hasOwn(spec, "choices_m")) {
      result.choices_m = layer.kind === "porous" && spec.choices_m?.length ? [fixed] : null;
    }
    return result;
  }
  const {choicesText, ...active} = spec;
  return {...active, initial_m: initial};
}

function frontVariables(front) {
  return front.flatMap((layer, index) => frontTuned(layer).map(key => {
    const {range_m, choices_m} = frontSpecs.get(layer).fields[key];
    return {layer: index, field: key, range: [...range_m], choices: choices_m?.length ? [...choices_m] : null, initial: layer[key] ?? null};
  }));
}

function draftDocument() {
  if (!tuningActive()) return {...draft};
  const {layers, backing, placement, product, ...common} = draft;
  const wool = woolIndex();
  const front = layers.slice(0, wool), porous = layers[wool], air = layers[wool + 1];
  const original = openedEntry?.kind === "optimizable" ? openedEntry : {};
  const entry = {...original, ...common, kind: "optimizable", porous, porous_thickness: thicknessDocument(porous)};
  const variables = frontVariables(front);
  // 前層與它的可調格：有才寫，原本那一筆有、現在拿光了寫空的蓋掉。
  if (front.length || Object.hasOwn(original, "front")) entry.front = front;
  if (variables.length || Object.hasOwn(original, "front_variables")) entry.front_variables = variables;
  if (!common.scattering) delete entry.scattering;  // 擴散係數清空了：不從原本那一筆帶回來
  if (air || Object.hasOwn(original, "cavity")) entry.cavity = air ? thicknessDocument(air) : null;
  for (const [key, value] of Object.entries(depthLimits)) {
    if (value != null || Object.hasOwn(original, key)) entry[key] = value ?? null;
  }
  return entry;
}

// 使用者可最佳化材料帶著內建才有的構造預設對應（#1468 N-03：修前存得進去的舊筆，伺服器現在拒收、開跑整份擋）：存回前丟掉
// 這兩格，存好這一筆就修好了，不用手動改檔。只咬這種筆：兩格空的（[]、null）或沒寫、別的種類原樣送，逐位元組不變；
// 內建與成品唯讀，走不到存檔。
function withoutPresetLinks(document) {
  const linked = document.kind === "optimizable" && (document.preset_members?.length > 0 || document.template_preset != null);
  if (!linked) return document;
  const {preset_members, template_preset, ...kept} = document;
  return kept;
}

// 總深超過合計最深：照後端 aosr.config.material_gradient.exceeds_depth_cap 同一條比法（#1257-d／#1202-1）——
// 各層照寫下來相加，剛好等於上限時可能多一格浮點尾數（0.05＋0.0015 得 0.051500000000000004），只放過上限往上的下一個浮點數，不另加容差。
// 呼叫前已確認 cap 不是負數：0 與正數的位元加一就是往上的下一個浮點數（後端的 nextafter）。
function exceedsDepthCap(depth, cap) {
  const bits = new BigInt64Array(new Float64Array([cap]).buffer);
  bits[0] += 1n;
  return depth > new Float64Array(bits.buffer)[0];
}

// 前層的問題（#1564 第 4 支）：開了給程式調的層至少填一格、每格 0 < 下限 < 上限（不准到零）、初值在範圍內、規格合法。
// 範圍角上做不做得出來（縫寬小於縫距…）由伺服器照材料庫的規則判。
function frontProblem(entry) {
  for (const [index, layer] of (entry.front ?? []).entries()) {
    const name = `第 ${index + 1} 層`;
    if (layer.kind === "board" && layer.thickness_m == null) return name + "薄板要填板厚：總深度要算它";
    if (frontSpecs.get(layer)?.adjustable && !(entry.front_variables ?? []).some(item => item.layer === index)) {
      return name + "開了給程式調：至少要填一格的上下限";
    }
  }
  for (const item of entry.front_variables ?? []) {
    const layer = entry.front[item.layer], words = `第 ${item.layer + 1} 層${frontFieldLabel(layer, item.field)}`;
    const [low, high] = item.range;
    if (low == null || high == null) return words + "上下限要一起填（上下限、買得到的值都空著就是不調）";
    if (!(low > 0) || !(high > low)) return words + "範圍要 0 < 下限 < 上限（不准到零）";
    if (item.initial == null) return words + "還沒填，沒有起點可調";
    if (item.initial < low || item.initial > high) return words + "現在填的值要落在範圍內";
    const choices = item.choices;
    if (choices) {
      if (choices.some((v, i) => !Number.isFinite(v) || v <= 0 || (i && v <= choices[i - 1]))) return words + "買得到的值請從小到大填不重複的正數";
      if (choices[0] !== low || choices.at(-1) !== high) return words + "範圍要等於買得到的最小與最大";
      if (!choices.includes(item.initial)) return words + "現在填的值必須是買得到的之一";
    }
  }
  return "";
}

// 一種排法的總深（公尺），跟伺服器同一個加法順序（stack_total）：棉＋空腔先加，再依序加給程式調的板厚，最後加不調的層
// （不調的層自己從 0 依序加）。浮點數加法順序不同，剛好塞滿上限時兩邊會判得不一樣（審查低 5）。
// end：0 取範圍下限、1 取上限、null 取現在填的值。
function stackDepth(entry, end) {
  const pick = spec => end == null ? spec?.initial_m ?? 0 : spec?.range_m[end] ?? 0;
  const wool = end == null ? entry.porous.thickness_m : entry.porous_thickness.range_m[end];
  const plates = (entry.front_variables ?? []).filter(item => item.field === "thickness_m");
  const tuned = new Set(plates.map(item => item.layer));
  let total = wool + pick(entry.cavity);
  for (const item of plates) total = total + (end == null ? item.initial : item.range[end]);
  const fixed = (entry.front ?? []).reduce((sum, layer, index) => tuned.has(index) ? sum : sum + (layer.thickness_m ?? 0), 0);
  return fixed ? total + fixed : total;
}

function tuningProblem(entry) {
  if (entry.kind !== "optimizable") return "";
  if (entry.porous.frame_compression_modulus_pa != null) return "多孔層填了骨架兩格就不能給程式調";
  const front = frontProblem(entry);
  if (front) return front;
  for (const [name, spec] of [["棉厚", entry.porous_thickness], ["空氣深度", entry.cavity]]) {
    if (!spec) continue;
    const [low, high] = spec.range_m;
    if (low == null || low < 0) return name + "範圍下限要填非負數";
    if (high == null || high < low) return name + "範圍上限要填數字，且不能小於下限";
    const initial = spec.initial_m ?? 0;
    if (initial < low || initial > high) return name + "初值要落在範圍內";
    if (spec === entry.porous_thickness && spec.adjustable) {
      const choices = spec.choices_m;
      if (!choices?.length || choices.some((v, i) => !Number.isFinite(v) || v <= 0 || (i && v <= choices[i - 1]))) {
        return "買得到的厚度必填，請從薄到厚填寫不重複的正數";
      }
      if (choices[0] !== low || choices.at(-1) !== high) return "棉厚範圍要等於買得到的厚度的最薄與最厚";
      if (!choices.includes(initial)) return "棉厚初值必須是買得到的厚度之一";
    }
  }
  const cap = entry.max_total_depth_m, suggested = entry.suggested_total_depth_m;
  const low = stackDepth(entry, 0), high = stackDepth(entry, 1);
  if (cap != null && cap <= 0) return "合計最深要大於 0";
  if (cap != null && (exceedsDepthCap(low, cap) || exceedsDepthCap(stackDepth(entry, null), cap))) {
    return "合計最深要容得下最薄排法與初值總深";
  }
  // 建議總深兩端照後端同一條（材料庫 OptimizableEntry._depths）：最淺只比建議多一格尾數算排得出，建議只比最深（或合計最深）多一格也收。
  const top = cap == null ? high : Math.min(high, cap);
  if (suggested != null && (suggested <= 0 || exceedsDepthCap(low, suggested) || exceedsDepthCap(suggested, top))) {
    return "建議總深排不出來，請核對各層範圍與合計最深";
  }
  return "";
}

for (const input of byId("depth-limits").querySelectorAll("input")) {
  input.addEventListener("input", () => {
    // 打到一半（例如 1e）瀏覽器給空字串、badInput 為真：不當成清空上限，草稿照舊；曲線與存檔由設計器的 unfinishedNumber 擋下
    // （g2 A19：修前當成取消合計最深，上限默默拿掉存進去）。
    if (!input.validity.badInput) depthLimits[input.name] = meters(input.value);
    requestCurve();
  });
}
