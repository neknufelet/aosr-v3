/* 牆面表單只搬完整參數；欄名與單位由伺服器的模型描述提供，不寫聲學公式。 */
let fixedWallDefaults = {};
function wallMaterial(name) {
  return scheme.scene.surface_zones_by_wall?.[name][0].material ?? {
    kind: "constant_impedance", impedance_pa_s_m: scheme.scene.impedance_pa_s_per_m_by_wall[name]};
}
// 原本的牆：貼了構造的那一面（mounted_on_wall）是貼層背後那一塊，其餘就是整面材料。
function originalWall(name) {
  const material = wallMaterial(name);
  return material.kind === "mounted_on_wall" ? material.wall : material;
}
// 逐塊審主線第二步「構造與實測輸入」高 2-01、2-03（Astra）：在 01 換「原本的牆」——貼了構造的那一面只換貼層背後的牆，
// 貼層與它的散射照留（修前整筆取代，貼層一起不見）；整面換掉的才連上一種材料帶來的散射一起拿掉，回到這面牆的一般值
// （修前留著，計算照舊用上一種材料的散射）。
function putOriginalWall(zone, next) {
  if (zone.material.kind === "mounted_on_wall") zone.material.wall = next;
  else { zone.material = next; delete zone.scattering; }
}
// 原本的牆換好之後拿掉設計設定裡講舊牆的紀錄（三條路共用：換種類、換構造預設、套用實測表）；整面換掉（不是貼層背後）的連
// 03 選的那一筆一起拿（見 forgetReplacedEntry）。換的時候貼層照留，所以換完看這一面還是不是貼層就知道換的是哪一塊。
function forgetOriginalWall(name) {
  const zone = scheme.scene.surface_zones_by_wall?.[name]?.[0] ?? {area: "whole_wall"};
  forgetReplacedEntry(name, zoneKey(zone), wallMaterial(name).kind !== "mounted_on_wall");
}
// 分區的牆（#1083）：這張表單只會改整面一區，分區的牆只列出每一區、不收值，免得只改到第一區。
function zonedWall(name) {
  return (scheme.scene.surface_zones_by_wall?.[name] ?? []).some(zone => zone.area === "rectangle");
}
// 03 把整面一區的背後換成材料庫一筆（#1330，最佳化材料的區）：方案那一區放的是那一筆，原本的牆記在設計設定（backing_wall）。
// 這張表單改的是方案那一區，不是原牆；改下去會把背後那一筆當原牆換掉，設計設定還記著舊的原牆（逐塊審主線第二步
// 「構造與實測輸入」高 2-02）。這種牆只寫原本的牆是什麼、怎麼改，不收值。
function backingSetting(name) {
  const zones = scheme.scene.surface_zones_by_wall?.[name];
  if (zones?.length !== 1) return null;
  const setting = zoneDesign?.zones?.[name]?.[zoneKey(zones[0])];
  return setting?.backing_entry && setting.backing_wall ? setting : null;
}
function formWalls() {
  return Object.keys(wallNames).filter(name => !zonedWall(name) && !backingSetting(name));
}
function sameMaterial(a, b) {
  if (a === b) return true;
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false;
  const keys = Object.keys(a).filter(key => a[key] !== null);
  return keys.length === Object.keys(b).filter(key => b[key] !== null).length && keys.every(key => Object.hasOwn(b, key) && sameMaterial(a[key], b[key]));
}
function matchingPreset(material) {
  return inputDefaults.construction_presets.find(preset => sameMaterial(preset.material, material));
}
function wallSelect(id, label, choices, value) {
  const wrap = document.createElement("label"); wrap.textContent = label;
  const select = document.createElement("select"); select.id = id;
  select.setAttribute("aria-label", label);
  chooseOptions(select, Object.keys(choices), choices, value);
  wrap.append(select); return wrap;
}
function assemblyMaterial(material) {
  return material.kind === "measured_impedance" ? material.base_assembly : material;
}
function showPresetState(name, material = assemblyMaterial(wallMaterial(name))) {
  const preset = matchingPreset(material);
  $(`preset-state-${name}`).textContent = preset ? `使用預設：${preset.label}` : "自訂構造（參數與預設不完全相同）";
  const warning = preset && inputDefaults.preset_reference_words[preset.id];
  if (warning) $(`preset-state-${name}`).append(`（${warning}）`);
  $(`preset-${name}`).value = preset?.id ?? "";
  $(`preset-notes-${name}`).textContent = preset ? preset.notes.join("；") : "預設出處只適用於與清單逐值相同的材料；目前以展開的參數計算。";
  const source = $(`preset-source-${name}`); source.replaceChildren();
  if (preset) {
    const text = document.createElement("p"); text.textContent = preset.source; source.append(text);
    for (const link of preset.links) {
      const anchor = document.createElement("a"); anchor.href = link; anchor.textContent = "查看文獻出處";
      source.append(anchor, document.createTextNode("　"));
    }
  }
}
// 只給人看：六位有效數字、千分位（0.04999999999999999 → 0.05、123479.99999999999 → 123,480），同結果頁
// problem_text.rounded_number；存檔與送伺服器的值照原值，不經過這裡。
function shownNumber(value) {
  // 格子清空時表單回 null：照舊原樣印，不丟錯（丟錯會讓整段畫面畫不出來）。
  if (typeof value !== "number" || !Number.isFinite(value)) return String(value);
  return Number(value.toPrecision(6)).toLocaleString("en-US", {maximumFractionDigits: 20});
}
function wallText(material) {
  // 貼在原牆上的構造（#990）唯讀的一行原牆摘要；欄名與種類中文都來自伺服器的模型描述。
  const spec = inputDefaults.material_form;
  return material.kind === "constant_impedance"
    ? `${spec.constant_impedance.label} ${shownNumber(material.impedance_pa_s_m)} ${spec.constant_impedance.fields.impedance_pa_s_m.unit}`
    : spec[material.kind].label;
}
function renderAssembly(name, material, row, onPreset = null) {
  const mounted = material.kind === "mounted_on_wall";
  if (!mounted) renderPresetChoice(name, material, row, onPreset);
  renderLayers(name, material, row);
  if (mounted) return;
  const notes = document.createElement("p"); notes.id = `preset-notes-${name}`; notes.className = "note"; row.append(notes);
  const source = document.createElement("details"); const heading = document.createElement("summary"); heading.textContent = "預設數字的出處";
  const body = document.createElement("div"); body.id = `preset-source-${name}`; source.append(heading, body); row.append(source);
  showPresetState(name, material);
}
function renderPresetChoice(name, material, row, onPreset) {
  const matched = matchingPreset(material);
  const choices = {"": "自訂構造", ...Object.fromEntries(inputDefaults.construction_presets.map(p => [p.id, p.label]))};
  const selector = wallSelect(`preset-${name}`, `${wallNames[name]}構造預設`, choices, matched?.id ?? "");
  selector.querySelector("option").disabled = true;
  selector.querySelector("select").onchange = event => action(() => onPreset
    ? onPreset(inputDefaults.construction_presets.find(p => p.id === event.target.value))
    : changeWallPreset(name, event.target.value));
  row.append(selector);
  const state = document.createElement("p"); state.id = `preset-state-${name}`; row.append(state);
}
function renderLayers(name, material, row) {
  const details = document.createElement("details"); details.id = `construction-${name}`; details.open = true;
  const summary = document.createElement("summary"); summary.textContent = "展開構造參數（從房間側排到牆體側）"; details.append(summary);
  const spec = inputDefaults.material_form;
  material.layers.forEach((layer, index) => {
    const entry = document.createElement("div"); entry.className = "construction-layer";
    const title = document.createElement("h4"); title.textContent = `第 ${index + 1} 層：${spec[layer.kind].label}`; entry.append(title);
    const fields = document.createElement("div"); fields.className = "fields";
    const definitions = Object.entries(spec[layer.kind].fields).sort(([a], [b]) =>
      Number(a.startsWith("backing_fabric_")) - Number(b.startsWith("backing_fabric_")));
    for (const [key, field] of definitions) {
      if (key === "kind" || (!Object.hasOwn(layer, key) && field.required === undefined && key !== "flow_resistivity_source")) continue;
      const value = layer[key] ?? field.default ?? null;
      const label = field.label + (field.unit ? `（${field.unit}）` : "")
        + (field.required === undefined ? "" : field.required ? "（必填）" : "（選填）");
      if (["hole_pattern", "flow_resistivity_source"].includes(key)) {
        const options = value === null || key === "hole_pattern" ? {"": "未填", ...field.options} : field.options;
        const control = wallSelect(`layer-${name}-${index}-${key}`, label, options, value ?? "");
        control.querySelector("select").dataset.layerField = key; fields.append(control);
      } else if (Object.keys(field.options).length) {
        const text = document.createElement("span"); text.textContent = `${label}：${field.options[value]}`; fields.append(text);
      } else {
        const input = numberField(`layer-${name}-${index}-${key}`, label, value);
        input.querySelector("input").dataset.layerField = key; fields.append(input);
      }
    }
    if (["micro_perforated", "perforated", "slotted"].includes(layer.kind)) {
      const opening = document.createElement("p"); opening.id = `open-area-${name}-${index}`;
      opening.textContent = !measuredDrafts[name] && inputPreviewScheme === scheme ? inputPreview?.open_area_texts?.[opening.id] || "" : "";
      opening.dataset.openArea = ""; opening.setAttribute("aria-live", "polite"); entry.append(opening);
    }
    entry.append(fields); details.append(entry);
  });
  const backing = document.createElement("p");
  backing.textContent = material.kind === "mounted_on_wall"
    ? `${spec.mounted_on_wall.fields.wall.label}：${wallText(material.wall)}`
    : `${spec.assembly.fields.backing.label}：${spec.assembly.fields.backing.options[material.backing]}`;
  details.append(backing); row.append(details);
}
function renderWalls() {
  $("walls").replaceChildren();
  const spec = inputDefaults.material_form;
  for (const name of Object.keys(wallNames)) {
    const row = document.createElement("div"); row.className = "wall-editor row"; row.id = `wall-editor-${name}`;
    // 分區的牆：這張表單不改它（只改得到整面一區）；每一區的位置、大小與材料列在第 2 段右欄「每一區的位置與大小」（#1265 單元 3）。
    if (zonedWall(name)) { $("walls").append(row); continue; }
    const backed = backingSetting(name);
    if (backed) {
      const label = libraryEntry(backed.backing_entry)?.label ?? backed.backing_entry;
      const said = document.createElement("p"); said.id = `backed-wall-${name}`; said.className = "note";
      said.textContent = `${wallNames[name]}原本的牆：${wallText(backed.backing_wall)}。這一面在「貼什麼」把背後換成「${label}」；`
        + "要換原本的牆，先在那裡把背後換回原牆。";
      row.append(said); $("walls").append(row); continue;
    }
    const material = wallMaterial(name);
    // 貼在原牆上的構造網頁上不能新選，只在方案已經是這一種時列出來顯示。
    const kinds = ["constant_impedance", "assembly", "measured_impedance", ...(material.kind === "mounted_on_wall" ? ["mounted_on_wall"] : [])];
    const choice = wallSelect(`material-kind-${name}`, `${wallNames[name]}材料`,
      Object.fromEntries(kinds.map(kind => [kind, spec[kind].label])), material.kind);
    choice.querySelector("select").onchange = event => action(() => changeWallKind(name, event.target.value));
    row.append(choice); $("walls").append(row);
    if (measuredDrafts[name]) {
      choice.querySelector("select").value = "measured_impedance";
      renderMeasuredDraft(name, row);
    } else if (material.kind === "constant_impedance") {
      row.append(numberField(`wall-${name}`, `${wallNames[name]}阻抗（帕·秒／公尺）`, material.impedance_pa_s_m));
      const multiple = document.createElement("span"); multiple.id = `multiple-${name}`; row.append(multiple);
    } else if (["assembly", "mounted_on_wall"].includes(material.kind)) renderAssembly(name, material, row);
    else if (material.kind === "measured_impedance") renderMeasured(name, material, row);
  }
  // 立面圖跟著牆面表單一起重畫：開檔、換範本、切完一面都會走到這裡。
  renderElevation();
  window.renderInitialMaterials?.();
}
function collectWallMaterials() {
  for (const name of formWalls()) {
    const material = wallMaterial(name);
    if (measuredDrafts[name]) continue;
    if (material.kind === "constant_impedance") {
      if (scheme.scene.surface_zones_by_wall) material.impedance_pa_s_m = numericInput(`wall-${name}`);
      else scheme.scene.impedance_pa_s_per_m_by_wall[name] = numericInput(`wall-${name}`);
    } else if (["assembly", "mounted_on_wall"].includes(material.kind)) {
      collectAssembly(name, material);
    } else if (material.kind === "measured_impedance") collectMeasured(name, material);
  }
}
function wallDocument() {
  const document = structuredClone(collect());
  if (!document.scene.surface_zones_by_wall) {
    document.scene.surface_zones_by_wall = Object.fromEntries(Object.keys(wallNames).map(name =>
      [name, [{area: "whole_wall", material: structuredClone(wallMaterial(name))}]]));
    delete document.scene.impedance_pa_s_per_m_by_wall;
  }
  return document;
}
// 換構造預設也是換原本的牆：跟換種類同一套，換好就拿掉講舊牆的紀錄（逐塊審主線第二步 agy 第二輪 N-01：修前這條路一筆都沒拿）。
// 換好就拿、等平面圖檢查之前（同換種類：拿晚了，那一下自動存檔已經把方案存走）。
async function changeWallPreset(name, preset) {
  if (await changeInputScheme(async () => (await api("/api/input-edit", "POST",
    {scheme: wallDocument(), action: "wall_preset", value: preset, wall: name})).scheme)) {
    forgetOriginalWall(name);
    markStale(); await refreshPlan();
  }
}
async function changeWallKind(name, kind) {
  if (kind === "measured_impedance") return startMeasuredDraft(name);
  if (measuredDrafts[name]) {
    delete measuredDrafts[name]; renderWalls();
    if (wallMaterial(name).kind === kind) return;
  }
  const original = originalWall(name);
  if (original.kind === kind) { renderWalls(); return; }  // 貼了構造的那一面：原牆已經是這一種，不動
  if (kind === "assembly" && original.kind !== "measured_impedance") {
    // 原牆換了：貼層背後那一塊的散射紀錄、「選上去取代牆面的那一筆」講的是舊牆，跟另外兩條路一樣拿掉（Fable 審 M2）。
    // 換好就拿（同另外兩條路，等平面圖檢查之前）：拿晚了，那一下自動存檔已經把方案存走，設計設定的這一改沒人存。
    const preset = inputDefaults.construction_presets[0].id;
    if (await changeInputScheme(async () => (await api("/api/input-edit", "POST",
      {scheme: wallDocument(), action: "wall_preset", value: preset, wall: name})).scheme)) {
      forgetOriginalWall(name);
      markStale(); await refreshPlan();
    }
    return;
  }
  const document = wallDocument();
  putOriginalWall(document.scene.surface_zones_by_wall[name][0], kind === "assembly" ? structuredClone(original.base_assembly) : {
    kind: "constant_impedance", impedance_pa_s_m: fixedWallDefaults[name]});
  if (await changeInputScheme(async () => document)) {
    forgetOriginalWall(name);
    markStale(); await refreshPlan();
  }
}

function collectAssembly(name, material) {
  if (!material) return;
  material.layers.forEach((layer, index) => {
    for (const input of document.querySelectorAll(`#wall-editor-${name} [data-layer-field]`)) {
      if (input.id !== `layer-${name}-${index}-${input.dataset.layerField}`) continue;
      const key = input.dataset.layerField;
      if (input.tagName === "SELECT") {
        const value = input.value || null;
        if (Object.hasOwn(layer, key) || value !== inputDefaults.material_form[layer.kind].fields[key].default)
          layer[key] = value;
      } else layer[key] = numericInput(input.id);
    }
  });
}
