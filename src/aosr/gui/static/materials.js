"use strict";
// 材料編輯頁（#1082 段 2-2a）：清單與表單。檢查全交給伺服器（材料庫那一套）；這裡只把表單排成材料文件、把回話照實印出來。
// 長度一律公尺，不在畫面換成公厘再換回來（來回換算會讓存回去的數字跟原本差末位）。

const LAYER_SKIP = new Set(["kind"]);
let current = null; // {entry, builtin, isNew, version}
// 有一個存檔還在路上：這段時間打開別筆也不點亮「儲存」，一次只有一個存檔在路上。
let saving = false;
// 編輯器裡改過幾次（打字、換選項、按加層刪層）：打開一筆時記在 current.revision、按儲存時記一份，回覆回來比對就知道
// 那之後有沒有人在改（Astra 補審 #1472 r1-6、#1473 r1-5）。
let editRevision = 0;
// 存成功了、卻不知道檔裡現在是哪個版本（回覆內文斷掉、清單也沒讀到）：記這個一定對不上的版本，下一次存就被伺服器擋、
// 叫人重開，不准不帶版本整筆蓋過去（Astra 補審 #1472 r2-N1、#1473 r2-N2：修前記成 null，下一次不帶 If-Match）。
const UNKNOWN_VERSION = "unknown";

const form = () => listing.material_form;
const clone = (value) => JSON.parse(JSON.stringify(value));
const shown = (value) => (value === null || value === undefined ? "" : String(value));

// 可調多層構造（現在只有可調 VPR，#1200 第 1 支）：清單列得出來、可以刪；這一頁還不能看內容與編輯。
function tunableLayers(entry) { return entry.kind === "tunable_layers"; }

function backingWords(backing) {
  return {rigid: "背後是硬牆", air: "背後是空氣", zone_wall: "背後接原牆"}[backing];
}

function kindText(entry) {
  if (entry.kind === "construction") return listing.entry_kind_labels.construction + "：" + backingWords(entry.backing);
  if (tunableLayers(entry)) return `${listing.entry_kind_labels.tunable_layers}：${entry.structure === "vpr" ? "可調 VPR（鋼板＋黏住的背襯）" : entry.structure}`;
  if (entry.kind === "optimizable") return listing.entry_kind_labels.optimizable + (entry.front?.length ? "：前面疊板＋多孔層＋空腔" : "：多孔層＋空腔");
  return `${listing.entry_kind_labels.fixed}：${form()[entry.material.kind].label}`;
}

async function loadListing() {
  let reply;
  // 斷線時 fetch 直接拋例外：照「讀不到」講、回 false，不讓存檔那一頭卡在「儲存中…」（#1197-e）。
  try { reply = await api("/api/materials"); } catch { reply = {ok: false, body: {error: "連線中斷"}}; }
  // 回 200 但內文斷掉或缺清單（g2 A22）：也算讀不到，不拿它換掉手上的清單（修前換掉之後畫清單丟例外，畫面卡在「儲存中…」）。
  const broken = reply.ok && !Array.isArray(reply.body?.materials);
  if (!reply.ok || broken) {
    // 錯誤回覆的內文是 null（JSON 的空值）也照講讀不到，不讀 null 的 error 丟例外（Fable 審 L7）。
    byId("list-state").textContent = `讀不到材料庫：${reply.body?.error || (broken ? "清單內容不完整" : reply.status)}`;
    byId("list-state").className = "notice";
    return false;
  }
  listing = reply.body;
  const rows = listing.materials;
  renderCatalog(rows);
  const problem = listing.user_file_problem;
  byId("file-problem").hidden = !problem;
  byId("file-problem").textContent = problem ? `${problem}（修好之前不能存、不能刪）` : "";
  for (const id of ["new-optimizable", "new-fixed", "new-construction"]) byId(id).disabled = Boolean(problem);
  const mine = rows.filter((row) => !row.builtin).length;
  byId("list-state").textContent = `內建 ${rows.length - mine} 筆、我的材料 ${mine} 筆`;
  byId("list-state").className = "";
  return true;
}

function defaultsFor(kind) {
  const layer = {kind};
  for (const [name, spec] of Object.entries(form()[kind].fields)) {
    if (!LAYER_SKIP.has(name) && spec.default !== null && spec.default !== undefined) layer[name] = spec.default;
  }
  return layer;
}

function newEntry(kind) {
  const common = {id: freeId("new_material"), label: freeLabel("新材料"), provenance: null, source: "", links: [], notes: []};
  if (kind === "optimizable") {
    return {...common, kind, porous: {...defaultsFor("porous"), material_class: "fibrous", thickness_m: 0.05},
            porous_thickness: {adjustable: true, range_m: [0.05, 0.1], choices_m: [0.05, 0.1], initial_m: 0.05},
            cavity: {adjustable: true, range_m: [0, 0.2], choices_m: null, initial_m: null},
            max_total_depth_m: null, suggested_total_depth_m: null};
  }
  // 「填一張實測表」開的就是實測阻抗表（g2 A35：修前開成多層構造）；換成多層構造時第一層照舊是纖維類的多孔層（fixedBlock）。
  return {...common, kind, material: {kind: "measured_impedance", points: [], source_and_conditions: "",
                                      base_assembly: {kind: "assembly", layers: [{kind: "air", thickness_m: 0.1}], backing: "rigid"}}};
}

// 清單上按「複製」或編輯器的「複製」：要複製的正是編輯器開著、改到一半的那一筆自己的材料時，從草稿複製（不然複本換掉編輯器，
// 剛改的全不見，Astra 補審 #1090，第十二批第 14 條）；草稿有一格填不對就講出來、不複製，草稿原樣留著。
// 編輯器開著一筆改到一半還沒存的（新的、或自己的）：換成別筆（打開、複製別筆、新增、去設計器）之前先問，
// 不默默丟掉（逐塊審主線第二步「材料庫與設計器」高 10，Astra）。
let savingDraft = null;  // 正在存的那一份：{opened, pressed}（save 的按下那一刻），存的途中沒再改就不算丟
function draftPending() {
  if (!current || current.builtin || editRevision === current.revision) return false;
  return !(savingDraft && current === savingDraft.opened && editRevision === savingDraft.pressed);
}
function draftMayGo() {
  return !draftPending() || window.confirm(`「${current.entry.label}」改到一半還沒存，換成別筆會丟掉剛改的。要丟掉嗎？`);
}
// 離開這一頁（去設計器、重新整理、關分頁）也一樣：頁內的路先問過一次就不再讓瀏覽器問第二次（Fable 審第一包 M3）。
let leavingAsked = false;
function leavePage(url) {
  if (!draftMayGo()) return;
  leavingAsked = true;
  location.assign(url);
}
window.addEventListener("pageshow", () => { leavingAsked = false; });
window.addEventListener("beforeunload", event => {
  if (leavingAsked || !draftPending()) return;
  event.preventDefault();
  event.returnValue = true;
});
function copyFromList(entry) {
  if (!current || current.builtin || current.isNew || current.entry.id !== entry.id) { if (draftMayGo()) copyEntry(entry); return; }
  let draft;
  try { draft = collect(); } catch (error) { say(`沒有複製：${error.message}`, "notice"); return; }
  const carried = editRevision !== current.revision;
  copyEntry({...draft, id: current.entry.id});
  // 複本帶著剛改、還沒存的內容：它只活在這一份複本裡，換成別筆前也要問（Fable 審第一包 M4）。
  if (carried) current.revision = -1;
}

function copyEntry(entry) {
  const copy = clone(entry);
  copy.id = freeId(`${entry.id}_copy`);
  copy.label = freeLabel(`${entry.label}（複本）`);
  // 複本是新材料：舊家族對應（構造預設代號、換樣板構造）只屬於內建那一筆，不帶過去。
  delete copy.preset_members;
  delete copy.template_preset;
  openEntry({entry: copy, builtin: false}, true);
  say("這是複本，還沒存；改好按「儲存」才會存進我的材料。", "");
}

// 帶清單上那一列的版本（If-Match）：別的分頁刪了又用同一個代號建了另一筆，這裡按刪除不准刪到那一筆（Astra 補審 #1472 r1-4）。
async function deleteEntry(entry, version = null) {
  if (!window.confirm(`確定刪除「${entry.label}」？刪了就不見了。`)) return;
  const headers = {"Content-Type": "application/json", ...(version ? {"If-Match": version} : {})};
  let reply;
  try {
    reply = await api(`/api/materials/${encodeURIComponent(entry.id)}/delete`, {method: "POST", headers, body: "{}"});
    reply.body ??= {};  // 內文是 JSON 的 null：當成沒有字句，照狀態碼講，不讀 null 的 error／conflict 丟例外（L7 同類）
  } catch {
    // 斷線（g2 A33）：伺服器可能已經刪了、只是回覆沒回來；重讀清單照實講它還在不在（修前沒包，頁面什麼都不講、清單留著舊列）。
    const listed = await loadListing();
    const still = listed && listing.materials.some((row) => !row.builtin && row.entry.id === entry.id);
    // 確定已經不在了：編輯器開的正是那一筆（已存的那一筆，不是代號剛好一樣的新草稿）就跟刪除成功一樣關掉（Fable 審 L6）。
    if (listed && !still && current && !current.isNew && current.entry.id === entry.id) closeEditor();
    byId("list-state").textContent += !listed ? `；刪「${entry.label}」時連線中斷，還不能確認有沒有刪掉`
      : still ? `；刪「${entry.label}」時連線中斷，重讀清單後它還在，沒有刪掉` : `；刪「${entry.label}」時連線中斷，重讀清單後它已經不在了`;
    byId("list-state").className = "notice";
    return;
  }
  if (!reply.ok) {
    window.alert(reply.body.error || `刪不掉（狀態 ${reply.status}）`);
    // 404＝已經不在（別的分頁刪了、或上一次斷線其實刪了）：一樣重讀清單，不留著那一列（g2 A33）。
    if (reply.body.conflict === "changed" || reply.status === 404) await loadListing();
    // 已經不在：開著的正是已存的那一筆就一樣關掉；代號剛好一樣的新草稿不是那一筆，留著（Fable 審 L6）。
    if (reply.status === 404 && current && !current.isNew && current.entry.id === entry.id) closeEditor();
    return;
  }
  if (current && current.entry.id === entry.id) closeEditor();
  await loadListing();
  byId("list-state").textContent += `；已刪除「${entry.label}」`;
}

function say(text, kind) {
  const node = byId("editor-message");
  node.textContent = text;
  node.className = kind;
}

// ---- 欄位 ----

function fieldLabel(spec, required) {
  return spec.label + (spec.unit ? `（${spec.unit}）` : "") + (required ? "＊" : "");
}

function inputFor(name, spec, value, required, readonly) {
  const options = menuOptions(spec, value);
  if (options.length) {
    const select = el("select", {name, disabled: readonly});
    if (!required) select.append(el("option", {value: "", text: "（不填）"}));
    for (const [code, text] of options) select.append(el("option", {value: code, text}));
    select.value = shown(value ?? spec.default);
    // 換成別的之後，不列的那一項（舊材料原本存的）跟著拿掉。
    select.addEventListener("change", () => {
      for (const option of [...select.options]) if (spec.unlisted?.includes(option.value) && !option.selected) option.remove();
    });
    return select;
  }
  return el("input", {name, type: "number", step: "any", value: shown(value ?? spec.default), disabled: readonly});
}

function layerFields(kind, values, readonly, skip = new Set()) {
  const box = el("div", {class: "fields"});
  const required = new Set(listing.required_fields[kind] || []);
  for (const [name, spec] of Object.entries(form()[kind].fields)) {
    if (LAYER_SKIP.has(name) || skip.has(name)) continue;
    box.append(el("label", {}, fieldLabel(spec, required.has(name)), inputFor(name, spec, values[name], required.has(name), readonly)));
  }
  return box;
}

// 數字打到一半（例如只打了「.」）瀏覽器給空字串、badInput 為真：不當成沒填，擋下這次存檔（Astra 補審 #1090，第十二批第 11 條；
// 修前硬深度上限因此被拿掉）。
function unfinished(input) {
  if (!input.validity || !input.validity.badInput) return;
  const name = input.closest("label")?.firstChild?.textContent?.trim() || "有一格";
  throw new Error(`${name}的數字還沒打完；打完再存`);
}

function readFields(box, strict = true) {
  const values = {};
  for (const input of box.querySelectorAll("input[name], select[name]")) {
    if (strict) unfinished(input);
    else if (input.validity?.badInput) continue;  // 換層種類時沿用同名格子：打到一半的那一格不帶過去，不擋換種類
    if (input.value === "") continue;
    values[input.name] = input.type === "number" ? Number(input.value) : input.value;
  }
  return values;
}

function numberInput(id, value, readonly) {
  return el("input", {id, type: "number", step: "any", value: shown(value), disabled: readonly});
}

function labelled(text, input, hint = null) {
  return el("label", {}, text, input, hint ? el("span", {class: "hint", text: hint}) : null);
}

function readNumber(id) {
  unfinished(byId(id));
  const text = byId(id).value;
  return text === "" ? null : Number(text);
}

function lines(id) {
  return byId(id).value.split("\n").map((line) => line.trim()).filter(Boolean);
}

function keptLines(id, original) {
  // 沒動過那一格就原樣存回：一條註記裡本來就有換行時，不拆成好幾條。
  const before = original || [];
  return byId(id).value === before.join("\n") ? before : lines(id);
}

function numberList(text, what) {
  const parts = text.split(/[\s,，、]+/).filter(Boolean);
  const numbers = parts.map(Number);
  if (numbers.some((value) => !Number.isFinite(value))) throw new Error(`${what}只能填數字，用逗號或空白分開`);
  return numbers;
}

// ---- 多層構造：加層、刪層、換層、調順序（#850 那四件） ----

function layerEditor(id, layers, readonly) {
  const list = el("ol", {class: "layers", id});
  const kinds = listing.layer_kinds;
  const renumber = () => list.querySelectorAll(":scope > li").forEach((item, index) => {
    item.querySelector("strong").textContent = `第 ${index + 1} 層`;
  });
  const addLayer = (layer, after = null) => {
    const kindSelect = el("select", {name: "layer-kind", "aria-label": "這一層的種類", disabled: readonly});
    for (const kind of kinds) kindSelect.append(el("option", {value: kind, text: form()[kind].label}));
    kindSelect.value = layer.kind;
    let fields = layerFields(layer.kind, layer, readonly);
    const item = el("li", {class: "layer"});
    kindSelect.addEventListener("change", () => {
      // 換種類：同名的格子（例如厚度）留著，其餘換成新種類的預設。
      const kept = readFields(fields, false);
      const next = layerFields(kindSelect.value, {...defaultsFor(kindSelect.value), ...kept}, readonly);
      fields.replaceWith(next);
      fields = next;
    });
    const head = el("div", {class: "layer-head"}, el("strong"), kindSelect);
    if (!readonly) {
      head.append(
        el("button", {type: "button", class: "quiet up", text: "上移", on: {click: () => {
          if (item.previousElementSibling) item.previousElementSibling.before(item); renumber(); }}}),
        el("button", {type: "button", class: "quiet down", text: "下移", on: {click: () => {
          if (item.nextElementSibling) item.nextElementSibling.after(item); renumber(); }}}),
        el("button", {type: "button", class: "quiet insert", text: "下面加一層", on: {click: () => addLayer({kind: "air", thickness_m: null}, item)}}),
        el("button", {type: "button", class: "danger remove", text: "刪這層", on: {click: () => { item.remove(); renumber(); }}}));
    }
    item.append(head, fields);
    item.readLayer = () => ({kind: kindSelect.value, ...readFields(fields)});
    if (after) after.after(item); else list.append(item);
    renumber();
  };
  for (const layer of layers) addLayer(layer);
  const box = el("div", {}, el("p", {class: "hint", text: "由房間側往牆體側排；第一層是面向房間的那一層。"}), list);
  if (!readonly) box.append(el("button", {type: "button", class: "quiet add-layer", text: "最後加一層",
    on: {click: () => addLayer(defaultsFor("porous"))}}));
  box.readLayers = () => [...list.querySelectorAll(":scope > li")].map((item) => item.readLayer());
  return box;
}

function backingSelect(id, value, readonly) {
  const spec = form().assembly.fields.backing;
  const select = el("select", {id, disabled: readonly});
  for (const [code, text] of Object.entries(spec.options)) select.append(el("option", {value: code, text}));
  select.value = value || "rigid";
  return select;
}

// ---- 表單 ----

function commonBlock(entry, readonly, isNew) {
  const provenance = el("select", {id: "provenance", disabled: readonly}, el("option", {value: "", text: "（請選）"}));
  for (const [code, text] of Object.entries(listing.provenance_labels)) provenance.append(el("option", {value: code, text}));
  provenance.value = entry.provenance || "";
  return el("div", {class: "block"},
    el("div", {class: "fields"},
      labelled("顯示名＊", el("input", {id: "material-label", value: entry.label, disabled: readonly})),
      labelled("代號＊", el("input", {id: "material-id", value: entry.id, disabled: readonly || !isNew}),
               isNew ? "小寫英文字母開頭，只能用小寫英數與底線；存了就不能改" : "代號存了就不能改"),
      labelled("數字從哪來＊", provenance)),
    labelled("出處與條件＊", el("textarea", {id: "source", disabled: readonly}, entry.source || "")),
    labelled("出處網址（一行一個，https:// 開頭；選填）", el("textarea", {id: "links", disabled: readonly}, (entry.links || []).join("\n"))),
    labelled("註記（一行一條；選填）", el("textarea", {id: "notes", disabled: readonly}, (entry.notes || []).join("\n"))));
}

function toggle(id, checked, text, readonly, onChange) {
  const box = el("input", {id, type: "checkbox", disabled: readonly});
  box.checked = checked;
  box.addEventListener("change", onChange);
  return el("label", {class: "toggle"}, box, text);
}

function optimizableBlock(entry, readonly) {
  const porous = entry.porous_thickness;
  const cavity = entry.cavity;
  const porousBox = layerFields("porous", entry.porous, readonly, new Set(["thickness_m"]));
  porousBox.id = "porous-fields";
  const porousAdjustable = el("div", {id: "porous-adjustable-fields", class: "fields"},
    labelled("產品厚度（m，由薄到厚，逗號或空白分開）", el("input", {id: "porous-choices", value: (porous.choices_m || []).join(", "), disabled: readonly}),
             "搜尋最後取這幾個規格之一"),
    labelled("初值（m，要是產品厚度之一）", numberInput("porous-initial", porous.initial_m, readonly)));
  const porousFixed = el("div", {id: "porous-fixed-fields", class: "fields"},
    labelled("厚度（m）", numberInput("porous-thickness", porous.initial_m, readonly)));
  const showPorous = () => {
    const adjustable = byId("porous-adjustable").checked;
    porousAdjustable.hidden = !adjustable;
    porousFixed.hidden = adjustable;
  };
  const cavityFields = el("div", {id: "cavity-fields"},
    toggle("cavity-adjustable", cavity ? cavity.adjustable : true, "搜尋可以調空腔深度", readonly, () => showCavity()),
    el("div", {id: "cavity-range-fields", class: "fields"},
      labelled("下限（m）", numberInput("cavity-low", cavity ? cavity.range_m[0] : 0, readonly)),
      labelled("上限（m）", numberInput("cavity-high", cavity ? cavity.range_m[1] : 0.2, readonly)),
      labelled("初值（m）", numberInput("cavity-initial", cavity ? cavity.initial_m : null, readonly), "空白＝一開始沒有空氣層（下限要是 0）")),
    el("div", {id: "cavity-fixed-fields", class: "fields"},
      labelled("深度（m）", numberInput("cavity-depth", cavity ? cavity.range_m[0] : 0.1, readonly))));
  const showCavity = () => {
    const present = byId("cavity-present").checked;
    const adjustable = byId("cavity-adjustable").checked;
    cavityFields.hidden = !present;
    byId("cavity-range-fields").hidden = !adjustable;
    byId("cavity-fixed-fields").hidden = adjustable;
  };
  const block = el("div", {},
    el("div", {class: "block"}, el("h3", {text: "多孔層"}),
      el("p", {class: "hint", text: "流阻是產品本身的數字，搜尋不調；搜尋只調厚度與空腔。"}), porousBox),
    el("div", {class: "block"}, el("h3", {text: "多孔層厚度"}),
      toggle("porous-adjustable", porous.adjustable, "搜尋可以調厚度（取產品厚度）", readonly, showPorous), porousAdjustable, porousFixed),
    el("div", {class: "block"}, el("h3", {text: "空腔（多孔層後面、靠牆那一側的空氣層）"}),
      toggle("cavity-present", Boolean(cavity), "有空腔這一格", readonly, () => showCavity()), cavityFields),
    el("div", {class: "block"}, el("h3", {text: "總深度"}),
      el("div", {class: "fields"},
        labelled("材料自己的總深度上限（m，選填）", numberInput("max-total-depth", entry.max_total_depth_m, readonly), "硬上限：多孔層加空腔不准超過"),
        labelled("建議總深（m，選填）", numberInput("suggested-total-depth", entry.suggested_total_depth_m, readonly), "只當預設值"))));
  return {block, after: () => { showPorous(); showCavity(); }};
}

function pointsText(points) {
  return (points || []).map((row) => [row.frequency_hz, row.real_pa_s_m, row.imag_pa_s_m].filter((value) => value !== null && value !== undefined).join(" ")).join("\n");
}

function fixedBlock(entry, readonly) {
  const material = entry.material;
  const kindSelect = el("select", {id: "fixed-kind", disabled: readonly});
  for (const kind of listing.fixed_kinds) kindSelect.append(el("option", {value: kind, text: form()[kind].label}));
  kindSelect.value = material.kind;
  const assembly = material.kind === "assembly" ? material : {layers: [{...defaultsFor("porous"), material_class: "fibrous"}], backing: "rigid"};
  const measured = material.kind === "measured_impedance" ? material : {points: [], base_assembly: {layers: [{kind: "air", thickness_m: 0.1}], backing: "rigid"}, source_and_conditions: ""};
  const assemblyLayers = layerEditor("assembly-layers", assembly.layers, readonly);
  const baseLayers = layerEditor("base-layers", measured.base_assembly.layers, readonly);
  const pointSpec = form().measured_impedance.point_fields;
  const panels = {
    assembly: el("div", {id: "panel-assembly", class: "block"}, el("h3", {text: "多層構造"}), assemblyLayers,
      el("div", {class: "fields"}, labelled("背後負載", backingSelect("assembly-backing", assembly.backing, readonly)))),
    constant_impedance: el("div", {id: "panel-constant_impedance", class: "block"}, el("h3", {text: "固定阻抗"}),
      el("div", {class: "fields"}, labelled("阻抗（Pa·s/m）", numberInput("impedance", material.kind === "constant_impedance" ? material.impedance_pa_s_m : null, readonly))),
      el("p", {class: "hint", text: "每個頻率都同一個實數阻抗；畫面標「近似」。"})),
    measured_impedance: el("div", {id: "panel-measured_impedance", class: "block"}, el("h3", {text: "實測阻抗表"}),
      labelled(`一列一個頻率：${pointSpec.frequency_hz.label}（Hz） ${pointSpec.real_pa_s_m.label}（Pa·s/m） [${pointSpec.imag_pa_s_m.label}（Pa·s/m）]`,
        el("textarea", {id: "points", disabled: readonly, placeholder: "100 950 -320\n200 820 -210"}, pointsText(measured.points)),
        "沒有虛部就每列只寫兩個數（整張都不寫，存了標「近似」）；只缺幾列的表不收。頻率由低到高。"),
      labelled(fieldLabel(form().measured_impedance.fields.source_and_conditions, true),
        el("textarea", {id: "measured-source", disabled: readonly}, measured.source_and_conditions || "")),
      el("h3", {text: "底構造（表外的頻率用它補值）"}), baseLayers,
      el("div", {class: "fields"}, labelled("背後負載", backingSelect("base-backing", measured.base_assembly.backing, readonly)))),
  };
  const show = () => { for (const [kind, panel] of Object.entries(panels)) panel.hidden = kind !== kindSelect.value; };
  kindSelect.addEventListener("change", show);
  const block = el("div", {}, el("div", {class: "block"}, el("div", {class: "fields"}, labelled("固定材料的種類", kindSelect)),
    el("p", {class: "hint", text: "固定材料搜尋只能整塊選或不選，不會微調。換種類時另外兩種填的內容先留著，存的是現在選的這一種。"})),
    ...Object.values(panels));
  return {block, after: show, assemblyLayers, baseLayers};
}

// ---- 吸音曲線、數字來源、可信範圍提醒（段 2-2b） ----
// 曲線與提醒全由伺服器現算（同一套物理）；這裡只畫圖、照實印。標語也由伺服器從送去的內文判，不在這裡自己猜。

let curveTicket = 0;
let curveReply = null; // 畫面上正在顯示的那一份回應（畫好的、或講為什麼沒畫的）
let curveDirty = false; // 送出那一份之後表單又改過：晚到的回應不准把「表單改過」的提示清掉
const STALE = "表單改過，曲線還是上次畫的；按「用表單現在的值重畫曲線」更新。";

function curveState(text, kind) {
  byId("curve-state").textContent = text;
  byId("curve-state").className = kind;
}

function showLabels(reply) {
  const known = Boolean(reply.basis);
  byId("curve-labels").hidden = !known;
  byId("curve-basis").textContent = known ? `阻抗怎麼得到：${reply.basis}` : "";
  byId("curve-basis").className = known ? `badge basis-${reply.basis_code}` : "badge";
  byId("curve-provenance").textContent = known ? `數字從哪來：${reply.provenance}` : "";
  byId("curve-basis-detail").textContent = reply.basis_detail || "";
  const source = byId("curve-source");
  source.replaceChildren();
  if (known) {
    source.append(`出處：${reply.source}`);
    for (const link of reply.links) source.append("　", el("a", {href: link, target: "_blank", rel: "noopener", text: link}));
  }
  byId("curve-arrangement").textContent = reply.arrangement || "";
  byId("curve-arrangement").hidden = !reply.arrangement;
}

function stateText() {
  if (!curveReply) return;
  const reason = curveReply.status === "drawn" ? "" : curveReply.message;
  const text = [reason, curveDirty ? STALE : ""].filter(Boolean).join("\n");
  curveState(text, text ? "notice" : "");
}

function clearCurve() {
  // 換開另一筆或關掉表單：上一筆的圖、標語、提醒先拿掉，不跟新那一筆混在一起。
  curveDirty = false;
  showCurve({status: "cleared", message: ""});
  curveReply = null;
}

function showCurve(reply) {
  showLabels(reply);
  const drawn = reply.status === "drawn";
  // 「鋼板直接貼在棉上」的構造：圖例多一行（有圖才有藍底可講），「種類」那一行後面接一句（沒有圖也接）。換一筆、重畫都重放。
  const reference = reply.reference_only || null;
  showPlotKey(reply);
  byId("editor-kind-ref")?.remove();
  if (reference && byId("editor-kind")) byId("editor-kind").append(el("span", {class: "ref-kind", id: "editor-kind-ref", text: reference.kind_words}));
  byId("curve-warnings").replaceChildren(...(drawn ? reply.warnings : []).map((line) =>
    el("li", {class: line.level, "data-code": line.code, text: line.text})));
  byId("curve-axis").textContent = drawn ? reply.axis_text : "";
  byId("curve-scope").textContent = reply.range_scope || "";
  if (drawn) drawPlot(reply); else destroyPlot();
  curveReply = reply;
  stateText();
}

async function drawCurve(document) {
  const ticket = ++curveTicket;
  curveDirty = false; // 送出的是表單此刻的值；之後再改才算過期
  byId("curve-redraw").disabled = true;
  curveState("計算吸音曲線中…（第一次算一種新構造要等一兩秒）", "");
  try {
    let reply;
    try {
      reply = await api("/api/material-curve", {method: "POST", headers: {"Content-Type": "application/json"},
                                                body: JSON.stringify(document)});
    } catch (error) {
      reply = {ok: false, body: {error: `連不到網頁伺服器（${error.message}）`}};
    }
    if (ticket !== curveTicket) return; // 已經換開別筆，或又按了重畫：這一份過期，不蓋掉新的
    showCurve(reply.ok ? reply.body : {status: "failed", message: `畫不出曲線：${reply.body.error || reply.status}`});
  } finally {
    if (ticket === curveTicket) byId("curve-redraw").disabled = false;
  }
}

function redrawCurve() {
  let document;
  try { document = collect(); } catch (error) {
    curveTicket += 1; // 還在算的那一份也作廢：畫面講的是表單現在填錯的地方
    curveDirty = false;
    showCurve({status: "failed", message: `畫不出曲線：${error.message}`});
    byId("curve-redraw").disabled = false;
    return;
  }
  drawCurve(document);
}

function markCurveStale() {
  curveDirty = true;
  stateText();
}

let parts = null;

function openEntry(row, isNew, scroll = true) {
  const entry = row.entry;
  const assembly = entry.kind === "fixed" && entry.material.kind === "assembly";
  const readonly = row.builtin;
  current = {entry, builtin: row.builtin, isNew, version: row.version ?? null, revision: editRevision};
  byId("editor-title").textContent = isNew ? `新材料：${entry.label}` : `${row.builtin ? "內建材料" : "我的材料"}：${entry.label}`;
  byId("editor-readonly").hidden = !row.builtin;
  const kindBlock = entry.kind === "optimizable" ? optimizableBlock(entry, readonly) : fixedBlock(entry, readonly);
  const kind = entry.kind === "optimizable" ? listing.entry_kind_labels.optimizable + "（搜尋可以調厚度與空腔）"
    : listing.entry_kind_labels.fixed + "（整塊選或不選）";
  parts = kindBlock;
  byId("editor-body").replaceChildren(
    el("p", {class: "hint", id: "editor-kind", text: `種類：${kind}`}),
    commonBlock(entry, readonly, isNew), kindBlock.block);
  kindBlock.after();
  byId("save").hidden = readonly;
  byId("save").disabled = saving || Boolean(listing.user_file_problem);
  byId("copy-to-designer").hidden = isNew || !assembly;
  byId("copy-to-designer").disabled = Boolean(listing.user_file_problem);
  byId("copy").hidden = isNew;
  byId("copy").disabled = Boolean(listing.user_file_problem);
  byId("editor").hidden = false;
  say("", "");
  if (scroll) byId("editor").scrollIntoView({block: "start"});
  // 表單先顯示再畫：藏著的時候圖的寬度量出來是 0。
  clearCurve();
  drawCurve(entry);
}

function closeEditor() {
  current = null;
  parts = null;
  curveTicket += 1;
  clearCurve();
  byId("editor").hidden = true;
  byId("editor-body").replaceChildren();
}

function collect() {
  const base = clone(current.entry);
  const document = {...base, id: byId("material-id").value.trim(), label: byId("material-label").value.trim(),
                    provenance: byId("provenance").value || null, source: byId("source").value.trim(),
                    links: keptLines("links", base.links), notes: keptLines("notes", base.notes)};
  if (document.kind === "optimizable") {
    const adjustable = byId("porous-adjustable").checked;
    const thickness = adjustable ? readNumber("porous-initial") : readNumber("porous-thickness");
    // 不能調的厚度可以帶一個產品規格（就是那個厚度）；原本有、厚度也沒改就留著，不悄悄刪掉。
    const kept = base.porous_thickness && base.porous_thickness.choices_m;
    const choices = adjustable ? numberList(byId("porous-choices").value, "產品厚度")
      : (kept && kept.length === 1 && kept[0] === thickness ? kept : null);
    if (adjustable && !choices.length) throw new Error("搜尋可以調厚度時，產品厚度至少要填一個");
    document.porous = {...readFields(byId("porous-fields")), kind: "porous", thickness_m: thickness};
    document.porous_thickness = {adjustable, choices_m: choices, initial_m: thickness,
      // 範圍取最薄到最厚；順序填錯時讓伺服器講「由薄到厚」那一條，不講畫面上沒有的「範圍」格。
      range_m: adjustable ? [Math.min(...choices), Math.max(...choices)] : [thickness, thickness]};
    if (!byId("cavity-present").checked) document.cavity = null;
    else if (byId("cavity-adjustable").checked) {
      document.cavity = {adjustable: true, choices_m: null, range_m: [readNumber("cavity-low"), readNumber("cavity-high")], initial_m: readNumber("cavity-initial")};
    } else {
      const depth = readNumber("cavity-depth");
      document.cavity = {adjustable: false, choices_m: null, range_m: [depth, depth], initial_m: depth};
    }
    document.max_total_depth_m = readNumber("max-total-depth");
    document.suggested_total_depth_m = readNumber("suggested-total-depth");
    return document;
  }
  const kind = byId("fixed-kind").value;
  const before = base.material.kind === kind ? base.material : {};
  if (kind === "assembly") {
    document.material = {kind, layers: parts.assemblyLayers.readLayers(), backing: byId("assembly-backing").value};
  } else if (kind === "constant_impedance") {
    document.material = {kind, impedance_pa_s_m: readNumber("impedance")};
  } else {
    const points = byId("points").value.split("\n").filter((line) => line.trim()).map((raw, index) => {
      // 兩個分隔號中間空著（「100,,300」）是漏了一格，不吞掉：修前虛部被當成實部存進去（Astra 補審 #1090，第十二批第 10 條）。
      // 從試算表貼來的列以 Tab 分格：每一個 Tab 都是一格的邊界，連著兩個 Tab 就是中間那一格空著；開頭的 Tab 是頻率那一格空著，
      // 所以開頭只削掉 Tab 以外的空白。不換行空白等也算空白（不只半形與全形空格）。
      const line = raw.replace(/^[^\S\t]+/, "").trimEnd();
      if (line.split(/[^\S\t]*[,，、\t][^\S\t]*|[^\S\t]+/).some((cell) => cell === "")) {
        throw new Error(`實測表第 ${index + 1} 列有一格空著：照「頻率 實部 [虛部]」的順序填，每一格都要有數字`);
      }
      const numbers = numberList(line, `實測表第 ${index + 1} 列`);
      if (numbers.length < 2 || numbers.length > 3) throw new Error(`實測表第 ${index + 1} 列要寫兩或三個數字：頻率 實部 [虛部]`);
      const row = {frequency_hz: numbers[0], real_pa_s_m: numbers[1]};
      if (numbers.length === 3) row.imag_pa_s_m = numbers[2];
      return row;
    });
    // 補值規則版本只有一種，原本有就原樣留著（之後物理換預設時，舊表不會被悄悄改讀）。
    document.material = {...(before.fill_rule ? {fill_rule: before.fill_rule} : {}), kind, points,
      base_assembly: {kind: "assembly", layers: parts.baseLayers.readLayers(), backing: byId("base-backing").value},
      source_and_conditions: byId("measured-source").value.trim()};
  }
  return document;
}

// 新材料存好了：代號定了（之後存的網址照它），代號格關掉；標題照「我的材料」。不重畫，剛打的字留著。
// 「複製」與「複製去改」照 openEntry 打開一筆存好的材料那樣顯示出來（#1468 材料線審查 L3）。
function savedNewEntry(document) {
  byId("material-id").value = document.id; byId("material-id").disabled = true;
  byId("editor-title").textContent = `我的材料：${document.label}`;
  byId("copy").hidden = false;
  byId("copy-to-designer").hidden = !(document.kind === "fixed" && document.material.kind === "assembly");
}

// 清單上的那一筆是不是剛送出的那一份（g2 A11）：送出的每一格都要跟清單那一筆一樣；清單多出來的格子（伺服器補的預設）不算。
// 兩邊先照存檔的樣子整理（Fable 審 M1：表單對每一層多孔層都送「流阻從哪裡來：未註明」，伺服器存檔不留這一格，修前帶多孔層的
// 永遠對不上）：照設計器 comparableEntry 那一套，「未註明」拿掉、沒填的多孔模型補預設、字串去頭尾空白、空陣列跟沒有一樣。
function storedShape(entry) {
  return JSON.parse(JSON.stringify(entry, (_, value) => {
    if (typeof value === "string") return value.trim();
    if (Array.isArray(value)) return value.length ? value : null;
    if (!value || typeof value !== "object" || value.kind !== "porous") return value;
    const fields = {...value, model: value.model ?? form().porous.fields.model.default};
    if (fields.flow_resistivity_source === "unspecified") delete fields.flow_resistivity_source;
    return fields;
  }));
}
function sentMatches(sent, listed) {
  return covers(storedShape(sent), storedShape(listed));
}
function covers(sent, listed) {
  if (Array.isArray(sent)) return Array.isArray(listed) && listed.length === sent.length && sent.every((item, i) => covers(item, listed[i]));
  if (sent && typeof sent === "object") {
    return Boolean(listed) && typeof listed === "object" && Object.entries(sent).every(([key, value]) => covers(value, listed[key] ?? null));
  }
  return sent === listed;
}

// 上一次新增沒收到回覆（g2 A14）：伺服器可能已經寫進去了。再按儲存時先重讀清單核對，不直接再送「只准新增」——那一筆在別的分頁
// 被刪掉時，修前會把它建回來。落地的正是送出的那一份就改成「改這一筆」；查無就講清楚、這一次不送，人再按一次儲存才建。
// 用到 sentMatches（g2 A11 那一顆加的）。
async function settleUnsureCreate(opened) {
  const sent = opened.unsureCreate;
  // 核對這段時間草稿還沒送出：照樣算改到一半還沒存，開別筆、關掉、離開都先問（Fable 審 L3：修前不問就換掉，回來也不送）。
  const sending = savingDraft;
  savingDraft = null;
  const listed = await loadListing();
  savingDraft = sending;
  if (current !== opened) return false;
  if (!listed) {
    say("上一次儲存沒收到回覆，現在又讀不到材料庫，還不能核對；稍後再按一次儲存。", "notice");
    return false;
  }
  opened.unsureCreate = null;
  const row = listing.materials.find((item) => !item.builtin && item.entry.id === sent.id);
  if (!row) {
    say("上一次儲存沒收到回覆，材料庫裡也沒有這一筆（可能沒存進去，也可能別的分頁刪掉了）；要建成一筆新的就再按一次儲存。", "notice");
    return false;
  }
  if (sentMatches(sent, row.entry)) {
    // 斷線之後代號格打開過、人改了代號：這次還是存到已經存成的那一筆，存好時講明白（Fable 審 L5：修前默默改回舊代號，只說已儲存）。
    if (byId("material-id").value.trim() !== sent.id) opened.landedAs = sent.id;
    savedNewEntry(sent);
    Object.assign(opened, {entry: row.entry, isNew: false, version: row.version});
  }
  return true;
}

// 存檔沒成、編輯器已經換成別筆或關了（Fable 審第一包 M2）：剛改的只活在這次送出的內容裡。問一句要不要放回編輯器；
// 按取消照舊（清單那一行講沒存），按確定放回來、接回送出那一份的狀態（版本、是不是新的），算改過還沒存。
function offerDraftBack(opened, document, what) {
  const losing = draftPending() ? `現在開著的「${current.entry.label}」改到一半的會丟掉。` : "";
  if (!window.confirm(`「${document.label}」${what}。要把那次送出的內容放回編輯器嗎？${losing}`)) return false;
  openEntry({entry: document, builtin: false, version: opened.version}, opened.isNew);
  current = Object.assign(opened, {revision: -1});
  return true;
}

// 清單現在停在哪一頁、搜尋什麼字（g2 A34）。
function catalogView() {
  const tab = catalogKinds.find((kind) => byId("tab-" + kind).getAttribute("aria-selected") === "true");
  return `${tab}\n${byId("catalog-search").value}`;
}

async function save() {
  if (saving) return;
  let document;
  try { document = collect(); } catch (error) { say(error.message, "notice"); return; }
  // 回覆回來時編輯器還開著按下那一刻的這一筆，才把結果寫回編輯器；中途打開了別筆（或關掉了）就只更新清單，
  // 那一句寫在清單那一行並講是哪一筆——不換掉、也不講在人正在改的另一筆草稿上（#1188 第 2 條）。
  const opened = current, pressed = editRevision;
  saving = true; savingDraft = {opened, pressed};
  byId("save").disabled = true;
  // 新材料送出後代號就定了：存檔途中不准改（g2 A32：修前回覆一到，把途中新打的代號改回送出的那一個並鎖住）；沒存成再打開。
  if (opened.isNew) byId("material-id").disabled = true;
  // 按下那一刻清單停在哪（g2 A34）：回覆回來時人已經換了頁籤或搜尋字，就不把人拉回去。
  const view = catalogView();
  say("儲存中…", "");
  try {
    if (opened.unsureCreate) {
      if (!(await settleUnsureCreate(opened))) return;
      // 核對那段時間又打了字：照第一次收表單那樣，打到一半的數字講出來、這次不送（Fable 審 L4：修前丟例外，卡在「儲存中…」）。
      try { document = collect(); } catch (error) { say(error.message, "notice"); return; }
    }
    const headers = {"Content-Type": "application/json"};
    if (current.isNew) headers["If-None-Match"] = "*";
    // 打開時的版本帶回去：別的分頁先改過或刪掉了就被擋，不拿這裡的舊內容蓋回去、也不建回來（Astra 補審 #1257-5）。
    else if (current.version) headers["If-Match"] = current.version;
    const target = current.isNew ? document.id : current.entry.id;
    let reply;
    try {
      reply = await api(`/api/materials/${encodeURIComponent(target)}`, {method: "PUT", headers, body: JSON.stringify(document)});
      // 內文是 JSON 的 null：當成沒有字句與版本，擋下照狀態碼講、存好照「版本不知道」處理，不讀 null 的 conflict／error／version
      // 丟例外卡在「儲存中…」（L7 同類）。
      reply.body ??= {};
    } catch {
      // 斷線（#1197-e）：請求可能沒送到，也可能寫進去了只是回覆沒回來；照講還不能確認，草稿原樣留著。
      // 新材料記下這一份，下一次存先核對（g2 A14）。
      if (opened.isNew) opened.unsureCreate = document;
      if (current === opened) say("連線中斷，還不能確認有沒有存好。", "notice");
      else {
        byId("list-state").textContent += `；「${document.label}」連線中斷，還不能確認有沒有存好`;
        byId("list-state").className = "notice";
        if (offerDraftBack(opened, document, "存檔時連線中斷，還不能確認有沒有存好")) say("連線中斷，還不能確認有沒有存好。", "notice");
      }
      return;
    }
    if (!reply.ok) {
      // 新增收到 5xx：伺服器可能已經寫進去了，跟斷線一樣記下這一份，下一次存先核對（Fable 審 L1，照設計器 putConstruction）。
      if (opened.isNew && reply.status >= 500) opened.unsureCreate = document;
      // 被擋是因為別的分頁改過（g2 A23）：重讀清單，清單上「打開」拿到的才是現在的內容與版本；草稿留著。
      if (reply.body.conflict === "changed") await loadListing();
      const why = String(reply.body.error || reply.status);
      if (current === opened) say(`沒有存：\n${why.split("；").join("\n")}`, "notice");
      else {
        byId("list-state").textContent += `；沒有存「${document.label}」：${why}`;
        byId("list-state").className = "notice";
        if (offerDraftBack(opened, document, `沒有存：${why}`)) say(`沒有存：\n${why.split("；").join("\n")}`, "notice");
      }
      return;
    }
    // 清單重讀失敗時 listing 還是存檔前那一份：不准拿它那一列重開（編輯器會變回舊內容，再存就把舊的寫回去）。
    const listed = await loadListing();
    // 存的是哪一筆照按下去那一刻的代號認，不讀回覆內文：回覆 200 但內文斷掉時讀不到代號（Astra 補審 #1472 r2-N1）。
    const savedVersion = reply.body.version ?? null;
    // 中途重開的是剛存的這一筆（清單上按它的「打開」）也算同一筆：編輯器裡是存檔前的舊內容，留著再存會把舊的寫回去。
    const sameEntry = current === opened || (current && !current.isNew && !current.builtin && current.entry.id === target);
    // 回覆回來前又有人在編輯器裡改：按下去之後改的（沒重開），或重開之後改的。那是人正在打的草稿，不准拿存好的那一份蓋掉
    // （Astra 補審 #1472 r1-6、#1473 r1-5）。
    const typedSince = current === opened ? editRevision !== pressed : Boolean(current) && editRevision !== current.revision;
    if (sameEntry && typedSince) {
      if (current === opened) {
        // 草稿就是剛存的那一份再往下改：照剛存的版本核下一次；版本不知道就記一定對不上的那個。
        if (current.isNew) savedNewEntry(document);
        current.entry = document; current.isNew = false; current.revision = pressed;
        // 回覆沒帶版本時才看清單；清單那一筆要正是剛送出的那一份才認它的版本（g2 A11：修前照撿，撿到的可能是別的分頁
        // 接著存的新版本，下一次存就合法蓋掉它）。
        const listedRow = listed ? listing.materials.find((item) => item.entry.id === target) : null;
        current.version = savedVersion ?? (listedRow && sentMatches(document, listedRow.entry) ? listedRow.version : null) ?? UNKNOWN_VERSION;
        say(`已儲存「${document.label}」；儲存途中改的還沒存，要留就再按一次儲存。`, "ok");
      } else {
        // 重開的是存檔前的舊內容再改：版本留舊的，下一次存會被擋，不拿舊內容蓋掉剛存的。
        say(`已儲存「${document.label}」；這一頁是儲存前重開的舊內容，剛改的沒有存。要改請重新打開這一筆。`, "notice");
      }
      byId("editor-message").scrollIntoView({block: "nearest"});
    } else if (sameEntry) {
      const row = listed ? listing.materials.find((item) => item.entry.id === target) : null;
      const location = row && catalogView() === view ? "：" + revealSavedEntry(row.entry) : "";
      if (row) openEntry(row, false, false);
      // 清單沒讀到：等回覆時從清單重開的是存檔前的舊內容，換成確定寫進去的這一份（Astra 補審 #1197-1：修前留著舊名字、
      // 再按儲存把舊名字寫回去）；一路沒換過的編輯器本來就是這一份，只換版本。下一次存照剛存的版本核對。
      else if (current !== opened) openEntry({entry: document, builtin: false, version: savedVersion ?? UNKNOWN_VERSION}, false, false);
      // 一路沒換過的新材料也要切成「改這一筆」（#1197-c：修前只有存檔途中又打字那一支會切，這一支 isNew 留著，
      // 下一次照送「只准新增」被擋 409）。
      else if (current) {
        if (current.isNew) { savedNewEntry(document); current.entry = document; current.isNew = false; }
        current.version = savedVersion ?? UNKNOWN_VERSION; current.revision = pressed;
      }
      say(`已儲存「${document.label}」${location}`, "ok");
      byId("editor-message").scrollIntoView({block: "nearest"});
    } else {
      byId("list-state").textContent += `；已儲存「${document.label}」${current ? "（編輯器現在開著的是另一筆，沒有動它）" : ""}`;
    }
    // 這次存進的是斷線那次已經存成的代號、不是人後來改的那一個（Fable 審 L5）：接在「已儲存」後面講明白。
    if (opened.landedAs) byId(sameEntry ? "editor-message" : "list-state").textContent += `；剛才那筆其實已經存成「${opened.landedAs}」，這次存到那一筆`;
  } finally {
    saving = false; savingDraft = null; opened.landedAs = null;
    if (current === opened && current.isNew) byId("material-id").disabled = false;
    byId("save").disabled = Boolean(listing.user_file_problem);
  }
}

// 「複製去改」帶畫面上正在改、還沒存的這一份去設計器（#1253-a：修前只帶代號，設計器重讀檔裡那一份，剛改的全不見）：
// 先收表單（有一格填不對就講出來、不離開），放進這個分頁的暫存（設計器那邊用同一個鍵 DESIGNER_COPY_KEY 拿一次就清掉）。
// 內建唯讀，畫面上那一份就是打開時那一份。
const DESIGNER_COPY_KEY = "aosr-designer-copy";
function copyToDesigner() {
  let entry = current.entry;
  if (!current.builtin) {
    try { entry = {...collect(), id: current.entry.id}; } catch (error) { say(`沒有複製：${error.message}`, "notice"); return; }
    // 設計器只開得了多層構造：改成固定阻抗、實測表之後它會默默打開存檔裡的舊那一份，剛改的全不見（同一組高 9）。
    if (entry.kind !== "fixed" || entry.material?.kind !== "assembly") {
      say("沒有複製：設計器只能開多層構造；這一筆已經改成別的種類，改回多層構造再複製去改。", "notice");
      return;
    }
  }
  try { sessionStorage.setItem(DESIGNER_COPY_KEY, JSON.stringify(entry)); } catch {
    say("沒有複製：瀏覽器不讓這一頁暫存正在改的內容；先按儲存再複製。", "notice");
    return;
  }
  leavingAsked = true;  // 剛改的跟著帶去設計器，不算丟
  location.assign(designerUrl(current.entry.id, true));
}
byId("copy-to-designer").addEventListener("click", copyToDesigner);
byId("new-construction").addEventListener("click", () => leavePage("/materials/designer"));
byId("new-optimizable").addEventListener("click", () => { if (!draftMayGo()) return; openEntry({entry: newEntry("optimizable"), builtin: false}, true); say("新材料，還沒存。", ""); });
byId("new-fixed").addEventListener("click", () => { if (!draftMayGo()) return; openEntry({entry: newEntry("fixed"), builtin: false}, true); say("新材料，還沒存。", ""); });
byId("save").addEventListener("click", save);
// 自己的材料從畫面上正在改的那一份複製，不是打開時那一份（Astra 補審 #1090，第十二批第 14 條：修前剛改的全不見）；
// 草稿有一格填不對就講出來、不複製，草稿原樣留著。內建唯讀，打開時那一份就是畫面上那一份。
byId("copy").addEventListener("click", () => current && copyFromList(current.entry));
byId("close").addEventListener("click", () => { if (draftMayGo()) closeEditor(); });
byId("curve-redraw").addEventListener("click", redrawCurve);
function noteEdit() { editRevision += 1; markCurveStale(); }
for (const event of ["input", "change"]) byId("editor-body").addEventListener(event, noteEdit);
// 加層、刪層、上下移是按鈕，不會觸發 input／change，也算改過。
byId("editor-body").addEventListener("click", (event) => { if (event.target.closest("button")) noteEdit(); });
function resizeEditorPlot() {
  if (plot && !byId("entry-workspace").hidden) plot.setSize({width: chartWidth(), height: 320});
}
window.addEventListener("resize", resizeEditorPlot);
initCatalog();
if (location.hash === "#param") selectCatalog("optimizable");
void loadElements();
// 從設計器回來（返回連結帶 ?show=代號，#1257-f）：那一筆所在的分頁照開、收著它的那一組打開，跟表單編輯器存好後一樣
// （revealSavedEntry）；網址上的代號用完就拿掉，重新整理不會再跳一次。
function revealReturned() {
  const id = new URLSearchParams(location.search).get("show");
  if (id === null) return;
  history.replaceState(null, "", location.pathname + location.hash);
  const row = listing.materials.find((item) => item.entry.id === id);
  if (row) revealSavedEntry(row.entry);
}
loadListing().then((listed) => { if (listed) revealReturned(); })
  .catch((error) => { byId("list-state").textContent = `讀不到材料庫：${error.message}`; byId("list-state").className = "notice"; });

window.materialPreferences.load();
document.addEventListener("material-preferences-error", event => {
  byId("list-state").textContent = event.detail;
  byId("list-state").className = "notice";
});
