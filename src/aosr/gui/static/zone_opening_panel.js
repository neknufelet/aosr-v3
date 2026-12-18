/* 03 貼什麼：門窗那一區的面板（#2010；後端判法 #1979、#1985，Florian 2026-12-16、12-17 拍板）。
   鎖著（預設）：指定材料只列可拆的做法（窗：厚窗簾、活動板；門：厚門簾、門面貼板），最佳化材料只列伺服器准的（不貼＋活動板／門面貼板，
   不列窗簾：搜尋不會自己換上窗簾）；這幾種一律走 /api/zone-opening/treat，伺服器記下處置之前那一片，改回原樣才找得回原本的玻璃。
   解鎖要在站內確認框按「解鎖＜那一區＞」；解鎖後照一般的路（換材料、最佳化清單）走，請求帶著解鎖的紀錄。
   重新鎖回：清單裡的固定構造拿掉、指定的封窗構造放回原樣，回話點名拿掉了哪幾筆。准不准仍是伺服器判（限制檢查、換材料同一份紀錄）。 */
const OPENING_LOCKED_WORDS = "已鎖，限可拆做法";
const OPENING_OPEN_WORDS = "已解鎖，尚未選固定構造";
const OPENING_SEAL_WORDS = {door: "候選含封門做法，採用後門打不開", window: "候選含封窗做法，採用後窗戶打不開"};
// 拿掉紀錄就變回「沒紀錄」的那幾格（其餘的換做法時照留）。
const OPENING_LOCAL_KEYS = ["picked_entry", "replaced_entry", "mounted_wall_scattering", "kept_wall", "allowed", "ranges",
  "backing_entry", "backing_wall", "backing_scattering"];

// 選了剛好一區、它是門窗：回那一區，不然 null。
function openingSingle(items) { return items.length === 1 && items[0].opening ? items[0] : null; }
// 選了剛好一區、它是鎖著的門窗。
function openingLockedSingle(items) {
  const item = openingSingle(items);
  return item && zoneOpeningLocked(item.wall, item.key) ? item : null;
}
function openingKindOf(item) { return zoneOpeningKind(item.wall, item.key, item.entry); }
// 判決給的可拆做法候選（removable：指定材料、searchable：最佳化）；判決還沒回來是空的。
function openingChoices(item, which) { return zoneOpeningMark(item.wall, item.key)?.[which] ?? []; }
// 說好的可拆做法：不貼、厚窗簾、紀錄裡說好的活動板與門面貼板（後端 OpeningScene.judge 的 told 同一份）。
function openingTold(item) {
  const record = zoneOpeningRecord(item.wall, item.key) ?? {};
  const chosen = record.treatment?.panel_entry ? [record.treatment.panel_entry] : [];
  return new Set([ZONE_NONE, ZONE_CURTAIN_ID, ...chosen, ...(record.panels ?? []), ...(record.door_faces ?? [])]);
}
// 現在指定的那一筆（貼死的構造、窗簾、活動板）；不是指定材料是 null。
function openingFixedId(item) {
  if (zoneMethodMode(item.method) !== "fixed" || item.shown !== "fixed") return null;
  return item.construction?.id ?? item.entry?.id ?? null;
}
// 這一區的做法含封窗封門（貼死的固定構造）：指定的那一筆不是說好的可拆做法，或最佳化清單裡有（沒寫清單＝全部可調材料，也算）。
function openingSealed(item) {
  const told = openingTold(item), setting = zoneSetting(item.wall, item.key);
  if (setting.mode === "search") return !setting.allowed || setting.allowed.some(id => !told.has(id));
  const fixed = openingFixedId(item);
  return Boolean(fixed) && !told.has(fixed);
}
// 一區門窗現在的狀態與那一句：locked 鎖著、open 解鎖但還沒選封窗、sealed 解鎖且做法含封窗。
function openingStatus(item) {
  if (zoneOpeningLocked(item.wall, item.key)) return {state: "locked", text: OPENING_LOCKED_WORDS};
  if (!openingSealed(item)) return {state: "open", text: OPENING_OPEN_WORDS};
  return {state: "sealed", text: OPENING_SEAL_WORDS[openingKindOf(item)] ?? OPENING_SEAL_WORDS.window};
}
window.zoneOpeningStatus = openingStatus;
// 鎖著時指定材料那一格列的：厚窗簾（門叫厚門簾）加判決准的活動板／門面貼板。
// 門窗本身那一筆：這一區現在指定的就是那一扇門、那一扇窗（不是窗簾、也不是說好的活動板／門面貼板），鎖著時它就是「原樣」。
function openingOwnEntry(item) {
  const fixed = openingFixedId(item);
  if (!fixed || openingTold(item).has(fixed) || openingChoices(item, "removable").includes(fixed)) return null;
  const entry = libraryEntry(fixed);
  return entry && materialOpeningKind(entry) ? entry : null;
}
function openingFixedCatalog(item) {
  const own = openingOwnEntry(item);
  return [...(own ? [own] : []), ...[ZONE_CURTAIN_ID, ...openingChoices(item, "removable")].map(libraryEntry).filter(Boolean)];
}
function openingChoiceName(item, entry, words = label => label) {
  const door = openingKindOf(item) === "door";
  if (entry.id === openingOwnEntry(item)?.id) return `原樣：${words(entry.label)}`;
  if (entry.id === ZONE_CURTAIN_ID) return door ? "厚門簾" : "厚窗簾";
  return `${door ? "門面貼板" : "活動板"}：${words(entry.label)}`;
}
function openingTreatment(item, id) {
  if (id === openingOwnEntry(item)?.id) return {kind: "original"};
  if (id === ZONE_CURTAIN_ID) return {kind: "heavy_curtain"};
  return {kind: openingKindOf(item) === "door" ? "door_face_absorber" : "sliding_panel", panel_entry: id};
}
// 送一種可拆做法：成功就把那一區的材料與散射換進方案、回伺服器給的門窗紀錄；不成講一句、回 null。
async function treatOpening(item, treatment) {
  const generation = zoneDesignGeneration;
  if (inputBusy) return null;
  inputBusy = true;
  document.querySelector("main").inert = true; $("zone-page").inert = true;
  try {
    const record = zoneOpeningRecord(item.wall, item.key);
    const {response, data} = await reply(fetch("/api/zone-opening/treat", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({scheme: wallDocument(), original_scheme_id: zoneDesign?.original_scheme_id ?? null, wall: item.wall,
        zone: item.key, treatment, ...(record ? {opening: record} : {})})}));
    if (generation !== zoneDesignGeneration) return null;
    if (!response.ok) { zoneNote(`沒有改：${data.error}`, "notice"); return null; }
    const zone = scheme.scene.surface_zones_by_wall[item.wall].find(entry => zoneKey(entry) === item.key);
    zone.material = data.material;
    if (data.scattering) zone.scattering = data.scattering; else delete zone.scattering;
    return data.opening;
  } catch (error) {
    if (generation === zoneDesignGeneration) zoneNote(`沒有改：${errorText(error)}`, "notice");
    return null;
  } finally {
    document.querySelector("main").inert = false; $("zone-page").inert = false;
    inputBusy = false;
  }
}
function settingWithout(setting) {
  const next = {...setting};
  for (const key of OPENING_LOCAL_KEYS) delete next[key];
  return next;
}
// 解鎖後按「不貼」、而紀錄記得原本那一片：一樣走可拆做法那一條放回原樣（一般的路沒指原方案找不回窗簾後面的玻璃）。
function openingRoute(items, draft) {
  const item = openingSingle(items);
  if (!item || !draft) return null;
  // 不貼（原本的牆）：有門窗紀錄記著處置之前那一片才走門窗那條（拿掉窗簾、活動板，找回原本的玻璃）；沒紀錄照一般的路
  // （原方案那裡本來是牆、門是後來在 01 放上去的，放回原牆照舊；伺服器照樣判）。
  if (draft.mode === "keep_original") return zoneOpeningRecord(item.wall, item.key)?.original ? item : null;
  return zoneOpeningLocked(item.wall, item.key) && draft.mode !== null ? item : null;
}
// 面板那幾樣（套用、最佳化清單、狀態列、解鎖確認框、重新鎖回）：03 的畫面工具在 zone_overview.js 自己的範圍裡，由它交進來
// （page：el、button、svg、vprWords、select、markDraftEdited、draft()、dropDraft()、written(那一句, 輕重)＝講一句、標未存、等限制檢查）。
function zoneOpeningPanel(page) {
  const {el, button, svg, vprWords, select, markDraftEdited} = page;
  // 鎖著的門窗按「套用」：指定材料＝那一種可拆做法；不貼＝原樣；最佳化材料＝先放回原樣，清單只放不貼與勾的活動板／門面貼板。
  async function applyOpeningDraft(item) {
    const door = openingKindOf(item) === "door", mode = page.draft().mode;
    const treatment = mode === "fixed" ? openingTreatment(item, page.draft().materialId) : {kind: "original"};
    const own = item.entry && item.entry.id !== ZONE_CURTAIN_ID && materialOpeningKind(item.entry) ? `「${item.entry.label}」` : `原本的${openingWord(openingKindOf(item))}`;
    const made = await treatOpening(item, treatment);
    if (!made) return false;
    const next = {...settingWithout(zoneSetting(item.wall, item.key)), mode, opening: made};
    let what = mode === "fixed" ? openingChoiceName(item, libraryEntry(page.draft().materialId), vprWords) : "原樣";
    if (mode === "search") {
      const ticked = openingSearchTicks(item);
      next.allowed = [ZONE_NONE, ...ticked];
      next.opening = {...made, [door ? "door_faces" : "panels"]: [...new Set([...(made[door ? "door_faces" : "panels"] ?? []), ...ticked])]};
      what = ZONE_MODE_WORDS.search;
    }
    setZoneSetting(item.wall, item.key, next);
    select([]);
    // 跟一般套用同一個寫法（zone_overview.js applyMethod）：先講幾區改成什麼、再點名；最佳化時門窗本身就是背後那一面（門面貼板、活動板貼在它前面）。
    const backing = mode === "search" ? `：把${own}當作最佳化時背後的${faceWord(item.wall)}` : "";
    await page.written(`1 區改成「${what}」 ${item.label.name}${backing}`);
    return true;
  }
  function openingSearchTicks(item) {
    if (page.draft()?.openingTicks) return page.draft().openingTicks;
    const allowed = zoneSetting(item.wall, item.key).allowed ?? [];
    return openingChoices(item, "searchable").filter(id => allowed.includes(id));
  }
  // 鎖著的門窗選最佳化材料：只列伺服器准的（不貼一定在，活動板／門面貼板可以勾），不列窗簾與貼死的構造。
  function openingSearchForm(item, sync) {
    const form = el("section", "zv-form zv-opening-form"); form.id = "zone-panel-form"; form.dataset.candidates = "checked";
    const door = openingKindOf(item) === "door";
    form.append(el("p", "zv-form-note", `鎖著的${openingWord(openingKindOf(item))}只讓程式從下面幾種可拆做法裡選`));
    const row = (id, words, checked, disabled) => {
      const line = el("label", "zv-opening-choice"); line.id = `zone-opening-choice-${id}`;
      const box = el("input"); box.type = "checkbox"; box.checked = checked; box.disabled = disabled; box.value = id;
      box.onchange = () => {
        const now = new Set(openingSearchTicks(item));
        if (box.checked) now.add(id); else now.delete(id);
        page.draft().openingTicks = openingChoices(item, "searchable").filter(code => now.has(code));
        markDraftEdited(); sync();
      };
      line.append(box, el("span", null, words));
      return line;
    };
    form.append(row(ZONE_NONE, "不貼（原樣）", true, true));
    const ticked = new Set(openingSearchTicks(item));
    for (const entry of openingChoices(item, "searchable").map(libraryEntry).filter(Boolean)) {
      form.append(row(entry.id, `${door ? "門面貼板" : "活動板"}：${vprWords(entry.label)}`, ticked.has(entry.id), false));
    }
    if (!openingChoices(item, "searchable").length) form.append(el("p", "zv-list-hint", "材料庫裡沒有能做成活動板的吸音構造：程式只會留原樣"));
    return form;
  }
  // 面板頂上那一條：狀態一句＋解鎖／重新鎖回。只在選了剛好一區門窗時畫。
  function openingLockBar(item) {
    const status = openingStatus(item);
    const bar = el("div", "zv-lock"); bar.id = "zone-panel-lock"; bar.dataset.state = status.state;
    const words = el("span", "zv-lock-words", status.text); words.id = "zone-panel-lock-words";
    bar.append(openingLockIcon(status.state), words);
    if (status.state === "locked") bar.append(button("zv-link", `解鎖${openingWord(openingKindOf(item))}`, "zone-panel-unlock", () => askUnlock(item)));
    else bar.append(button("zv-link", "重新鎖回", "zone-panel-relock", () => action(() => relockOpening(item))));
    return bar;
  }
  // 狀態列的圖示跟那一句同一個狀態（#2010 第 1 輪 F4）：鎖著＝閉鎖；已解鎖還沒封＝開鎖（鎖鉤右腳抬起）；封了窗＝警示三角
  // （門窗打不開了）。清單列與單牆視圖那一句只在鎖著時畫，照舊用閉鎖。
  function openingLockIcon(state = "locked") {
    const icon = svg("svg", {class: "zv-lock-icon", viewBox: "0 0 12 14", width: 12, height: 14, "aria-hidden": "true"});
    const kind = state === "sealed" ? "warning" : state === "open" ? "unlocked" : "locked";
    icon.dataset.icon = kind;
    if (kind === "warning") {
      icon.append(svg("path", {class: "zv-warn-shape", d: "M6 1.5 L11.5 12.5 H0.5 Z"}),
        svg("path", {class: "zv-warn-mark", d: "M6 5.5 V8.8 M6 10.3 V10.9", fill: "none"}));
      return icon;
    }
    const shackle = kind === "unlocked" ? "M3 6V4a3 3 0 0 1 6 0" : "M3 6V4a3 3 0 0 1 6 0v2";
    icon.append(svg("path", {d: shackle, fill: "none", ...(kind === "unlocked" ? {transform: "translate(0 -1.5)"} : {})}),
      svg("rect", {x: 1, y: 6, width: 10, height: 7, rx: 1.5}));
    return icon;
  }
  // 站內確認框（不是瀏覽器的 confirm）：焦點先在「取消」；開著時整頁其他東西按不到（showModal），底列「開始」也是。
  function askUnlock(item) {
    $("zone-unlock-dialog")?.remove();
    const kind = openingKindOf(item);
    const dialog = document.createElement("dialog"); dialog.id = "zone-unlock-dialog"; dialog.className = "zv-dialog";
    dialog.setAttribute("aria-labelledby", "zone-unlock-title");
    const title = el("h2", null, `解鎖${item.label.name}？`); title.id = "zone-unlock-title";
    const why = el("p", null, `解鎖後可以指定貼死的固定構造；裝上去${kind === "door" ? "門就打不開" : kind === "window" ? "窗戶就打不開" : "門窗就打不開"}了。`);
    const cancel = button("zv-btn", "取消", "zone-unlock-cancel", () => dialog.close());
    const confirm = button("zv-btn zv-danger-btn", `解鎖${item.label.name}`, "zone-unlock-confirm", () => {
      dialog.close();
      action(() => unlockOpening(item));
    });
    const row = el("div", "zv-dialog-actions"); row.append(cancel, confirm);
    dialog.append(title, why, row);
    dialog.addEventListener("close", () => { dialog.remove(); $("zone-panel-unlock")?.focus({preventScroll: true}); });
    document.body.append(dialog);
    dialog.showModal();
    cancel.focus();
  }
  async function unlockOpening(item) {
    const record = zoneOpeningRecord(item.wall, item.key), kind = openingKindOf(item);
    const opening = {...(record ?? {}), ...(kind && !record?.kind ? {kind} : {}), unlocked: true};
    setZoneSetting(item.wall, item.key, {...zoneSetting(item.wall, item.key), opening});
    page.dropDraft();
    renderZoneOverview();
    await page.written(`${item.label.name} 已解鎖：可以指定固定構造`, "notice");
  }
  // 重新鎖回：最佳化清單裡的固定構造拿掉（全拿掉就只剩不貼）；指定的是封窗構造就放回原樣（放不回來就不鎖回、照講）。
  async function relockOpening(item) {
    const setting = zoneSetting(item.wall, item.key), told = openingTold(item);
    const removed = [];
    let next = {...setting};
    if (setting.mode === "search") {
      if (!setting.allowed) removed.push("全部可調材料");
      else {
        removed.push(...setting.allowed.filter(id => !told.has(id)).map(id => choiceName(id)));
        const kept = setting.allowed.filter(id => told.has(id));
        next.allowed = kept.length ? kept : [ZONE_NONE];
      }
    } else if (openingSealed(item)) {
      const fixed = openingFixedId(item);
      const made = await treatOpening(item, {kind: "original"});
      if (!made) { zoneNote(`沒有鎖回：${item.label.name} 放不回原樣；${zoneNoteText}`.trim(), "notice"); return false; }
      removed.push(libraryEntry(fixed)?.label ?? item.entry?.label ?? "貼死的構造");
      next = {...settingWithout(setting), mode: "keep_original", opening: made};
    }
    const opening = {...(next.opening ?? {})};
    delete opening.unlocked;
    if (Object.keys(opening).length) next.opening = opening; else delete next.opening;
    setZoneSetting(item.wall, item.key, next);
    page.dropDraft();
    const said = removed.length ? `拿掉了${removed.map(name => `「${name}」`).join("、")}` : "沒有要拿掉的固定構造";
    renderZoneOverview();
    await page.written(`${item.label.name} 已重新鎖回，${said}`);
    return true;
  }
  return {applyDraft: applyOpeningDraft, searchForm: openingSearchForm, lockBar: openingLockBar, lockIcon: openingLockIcon};
}
