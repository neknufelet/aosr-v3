"use strict";
/* 02 右欄「用途門窗」（#2009，Florian 2026-12-16 第 2／3 波拍板；指揮 12-18 核准做法 A）：
   - 房間用途兩選一（家用聆聽室／專業控制室（RFZ））：存回方案（PUT /api/schemes/{名字}），門檻照登記簿讀、這裡只寫給人看。
   - 門窗處置：玻璃窗「原樣／厚吸音窗簾／軌道活動吸音板」、實心木門「原樣／厚門簾／門面貼板」；要板子的那兩種另外一行選材料庫裡
     哪一筆（內建與自訂都列，全名）。存在方案旁邊（PUT /api/search-jobs/schemes/{名字}/openings），開跑時一起送，方案檔不動。
   改了用途或門窗，舊擺位照樣能點來比，但要重新搜才能採用（placement_view.js 的 placementStale）。
   第 1 輪審查返工（PR #2011）：按下去那一刻（存檔還在路上）就算改了，存不成照伺服器那一份復原（F1）；寫回方案那一段不收改動；
   存檔讀不回給「全部改回原樣」就地重設、存著的構造不在材料庫時下拉不冒充別筆（F4）。
   第 2 輪複查：存檔途中重讀同一份方案，存好照伺服器回的寫進讀回來的那一份（不退回重讀前的原樣）；存著的構造用不了時也給重設，
   逐扇重選先留在畫面上，全部改好才一起存（不送明知會被拒的整包）。 */
(() => {
const byId = (id) => document.getElementById(id);
const NAMED = new Set(["sliding_panel", "door_face_absorber"]);
let saving = null;   // 正在存的那一筆（Promise，存成回 true；用途那一筆連重讀方案一起算）
let choices = null;  // 畫面上每一扇門窗現在選的（牆:區 → {kind, panel_entry}）；存好照伺服器回的換掉
let choicesOf = null;  // 那幾筆是對哪一份讀回來的方案選的：換讀、重讀之後（沒在存）就作廢，不套到別份同名的門窗上
let saveSeq = 0;     // 第幾次存門窗：只收最新那一次的回覆
let pendingPurpose = null;  // 按了、還沒存好讀回的用途（F1：存檔途中也算已經改了）
const APPLYING = "寫回方案中，這時不收用途與門窗的改動";
const GONE = "原本那一筆已不在材料庫，請重選";

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  node.append(...children.filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}
async function call(path, method, body) {
  const reply = await fetch(path, {method, cache: "no-store", headers: body === undefined ? {} : {"content-type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body)});
  const found = await reply.json().catch(() => ({error: `伺服器出錯（狀態 ${reply.status}）`}));
  const problems = Array.isArray(found.problems) ? found.problems.map((item) => item?.text).filter(Boolean).join("；") : "";
  if (!reply.ok) throw new Error(found.error || problems || `伺服器出錯（狀態 ${reply.status}）`);
  return found;
}
const say = (id, text, bad = false) => { const node = byId(id); node.textContent = text; node.classList.toggle("notice", bad); };
const key = (item) => `${item.wall}:${item.key}`;

// 右欄別處排著的存檔（search_cloud.js）加上這一塊正在存的：開跑、採用、開新房間都等兩邊存完（存不成回 false）。
const others = window.pendingSaves;
window.pendingSaves = () => {
  const theirs = others?.();
  if (!saving) return theirs;
  return Promise.all([theirs ?? true, saving]).then(([a, b]) => a !== false && b !== false);
};

// ---- 用途 ----

function purposeWords(purpose) {
  if (!purpose?.thresholds_db) return "";
  const names = {front: "前", lateral: "側", rear: "後", vertical: "上下"}, groups = new Map();
  for (const [zone, value] of Object.entries(purpose.thresholds_db)) {
    if (!groups.has(value)) groups.set(value, []);
    groups.get(value).push(names[zone] ?? zone);
  }
  const window = Number.isFinite(purpose.window_ms) ? `早期反射看直達聲之後 0–${Math.round(purpose.window_ms)} 毫秒。` : "";
  const sorted = [...groups].sort((a, b) => b[1].length - a[1].length);
  if (sorted.length === 1) return `${window}前、側、後、上下四區一律要比直達聲低 ${-sorted[0][0]} dB。`;
  const [[first, firstNames], ...rest] = sorted;
  return `${window}${firstNames.join("、")}要比直達聲低 ${-first} dB，` +
    rest.map(([value, words]) => `${words.join("、")}${value > first ? "放寬到" : "要"}低 ${-value} dB`).join("，") + "。";
}
function drawPurpose(facts, locked) {
  const box = byId("purpose"), list = facts?.purposes || [], picked = pendingPurpose ?? facts?.purpose;
  box.replaceChildren(...list.map((item) => el("button", {type: "button", "data-purpose": item.name, "aria-pressed": String(item.name === picked),
    disabled: locked || Boolean(saving)}, item.label)));
  const now = list.find((item) => item.name === picked);
  byId("purpose-words").textContent = now ? purposeWords(now) : list.length ? `這份方案的用途是「${facts?.purpose_label ?? "其他用途"}」，不在這兩套裡` : "";
}
async function pickPurpose(name) {
  const facts = window.searchFacts?.(), scheme = window.searchSchemeName?.();
  if (!facts || !scheme || saving || name === facts.purpose) return;
  if (window.searchApplying?.()) { say("purpose-message", APPLYING, true); return; }
  say("purpose-message", "存檔中…");
  pendingPurpose = name;
  saving = (async () => {
    try {
      // 右欄別處排著的先存完，再讀伺服器那一份改用途：不拿舊的整份蓋回去。
      for (let waiting = others?.(); waiting; waiting = others?.()) if (!(await waiting)) throw new Error("右欄別的改動沒存成，用途沒有改");
      const {scheme: document} = await call(`/api/schemes/${encodeURIComponent(scheme)}`, "GET");
      document.purpose = name;
      await call(`/api/schemes/${encodeURIComponent(scheme)}`, "PUT", document);
      say("purpose-message", "");
    } catch (error) {
      say("purpose-message", `用途沒有改：${error.message}`, true);
      return false;
    }
    // 重讀也算在這一筆裡：採用、開跑等這一筆時，等到的就是讀回新用途之後的方案（F1）。
    await window.reloadSearchScheme?.();
    return true;
  })();
  draw();
  await saving;
  saving = null;
  pendingPurpose = null;
  window.searchChanged?.();
  draw();
}

// ---- 門窗 ----

function picked() {
  if (choices && !saving && choicesOf !== window.searchFacts?.()) { choices = null; say("openings-message", ""); }
  return choices;
}
function chosen(item) { return picked()?.get(key(item)) ?? item.chosen ?? {kind: "original"}; }
// 那一扇選的構造還在不在它能用的清單裡（F4（d））：不在就照講，下拉不冒充第一筆。
const gone = (item, now) => NAMED.has(now.kind) && !(item.materials?.[now.kind] || []).some((entry) => entry.id === now.panel_entry);
// 還用不了的那幾扇：存著的不能用、這次也還沒重選（第 2 輪 F4（d）：別扇還壞著就不送整包，送了只會整包被拒）。
const unfixed = (items) => items.filter((item) => (!picked()?.has(key(item)) && item.problem) || gone(item, chosen(item)));
const savedBad = (items) => items.some((item) => item.problem || gone(item, item.chosen ?? {kind: "original"}));
function drawOpenings(facts, locked) {
  const box = byId("openings"), found = facts?.openings;
  if (!found) { box.replaceChildren(); byId("opening-title").hidden = true; return; }
  byId("opening-title").hidden = false;
  if (found.state !== "done") {
    // 存檔讀不回（F4（b））：照講原因，給一顆就地重設的鈕（存一份全部原樣），不讓人卡在這裡。
    box.replaceChildren(el("p", {class: "ss-small notice", text: found.reason || "門窗讀不出來"}),
      el("button", {type: "button", "data-reset": "", disabled: locked || Boolean(saving)}, "全部改回原樣"));
    return;
  }
  if (!found.items.length) { box.replaceChildren(el("p", {class: "ss-small", text: "這份方案沒有看得出來的門窗"})); return; }
  const rows = found.items.map((item) => {
    const now = chosen(item), choice = item.choices.find((one) => one.kind === now.kind) ?? item.choices[0];
    const name = `${item.wall_name}${item.kind_name}`;
    const seg = el("span", {class: "seg ss-full-seg", role: "group", "aria-label": `${name}怎麼處理`},
      ...item.choices.map((one) => {
        const needs = NAMED.has(one.kind), list = item.materials?.[one.kind] || [];
        return el("button", {type: "button", "data-kind": one.kind, "aria-pressed": String(one.kind === now.kind),
          disabled: locked || Boolean(saving) || (needs && !list.length), title: needs && !list.length ? "材料庫裡沒有能用在這裡的構造" : null}, one.label);
      }));
    const block = el("div", {class: "ss-opening", "data-opening": key(item)},
      el("p", {class: "ss-opening-head"}, el("b", {text: name}), el("span", {class: "ss-say", text: choice?.say ?? ""})), seg);
    if (NAMED.has(now.kind)) {
      const list = item.materials?.[now.kind] || [];
      const missing = gone(item, now);
      const select = el("select", {"data-list": key(item), "aria-label": `${name}用材料庫裡哪一筆`, disabled: locked || Boolean(saving)},
        missing ? el("option", {value: "", selected: true, disabled: true}, GONE) : null,
        ...list.map((entry) => el("option", {value: entry.id, selected: !missing && entry.id === now.panel_entry}, entry.label)));
      block.append(el("label", {class: "ss-choose"}, el("span", {text: now.kind === "sliding_panel" ? "用哪一種構造" : "貼哪一種材料"}), select),
        el("p", {class: "ss-small ss-full-name", "data-full": key(item), hidden: true}));
    }
    const problem = choices?.has(key(item)) ? "" : item.problem || (gone(item, now) ? GONE : "");
    if (problem) block.append(el("p", {class: "ss-small notice", "data-problem": key(item), text: problem}));
    if (item.hint) block.append(el("p", {class: "ss-small ss-hint", text: item.hint}));
    return block;
  });
  // 存著的處置有用不了的（第 2 輪 F4（d））：逐扇重選之外，也給一顆一次全部改回原樣的鈕。
  const reset = savedBad(found.items) ? el("button", {type: "button", "data-reset": "", disabled: locked || Boolean(saving)}, "全部改回原樣") : null;
  box.replaceChildren(...rows, reset, found.library_hint ? el("p", {class: "ss-small ss-hint", text: found.library_hint}) : null);
  fitNames();
}
// 下拉收起來只放得下一行：選的那一筆全名放不下（窄畫面、長名字）就整句寫在下面一行，不讓字被切掉。
const measure = document.createElement("canvas").getContext("2d");
function fitNames() {
  for (const select of byId("openings")?.querySelectorAll("select[data-list]") || []) {
    const line = byId("openings").querySelector(`[data-full="${CSS.escape(select.dataset.list)}"]`);
    const text = select.selectedOptions[0]?.textContent ?? "";
    if (!line) continue;
    if (!select.clientWidth) { line.hidden = true; continue; }
    const style = getComputedStyle(select);
    measure.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const room = select.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - 16;
    line.textContent = text;
    line.hidden = !text || measure.measureText(text).width <= room;
  }
}

async function saveOpenings(focus, reset = false) {
  const facts = window.searchFacts?.(), scheme = window.searchSchemeName?.();
  if (!facts?.openings?.items || !scheme || saving) return;
  if (window.searchApplying?.()) { choices = null; say("openings-message", APPLYING, true); draw(); return; }
  if (reset) choices = null;
  const left = reset ? [] : unfixed(facts.openings.items);
  if (left.length) {
    // 還有別扇用不了：剛選的留在畫面上（黃框、採用與開跑照樣鎖著），全部改好才一起存。
    say("openings-message", `還有 ${left.length} 扇（${left.map((item) => `${item.wall_name}${item.kind_name}`).join("、")}）要重選，` +
      "全部選好才會一起存；或按「全部改回原樣」", true);
    draw();
    if (focus) byId("openings").querySelector(focus)?.focus({preventScroll: true});
    return;
  }
  const body = {openings: reset ? [] : facts.openings.items.map((item) => ({wall: item.wall, key: item.key, ...chosen(item)}))};
  const mine = ++saveSeq;
  say("openings-message", "存檔中…");
  saving = call(`/api/search-jobs/schemes/${encodeURIComponent(scheme)}/openings`, "PUT", body).then(async (reply) => {
    // 存好照伺服器回的那一份換（門窗換過、構造不在了，伺服器說了算）。存的路上重讀了同一份方案（第 2 輪 F1）：等重讀落地，
    // 寫進讀回來的那一份，不讓重讀前的舊門窗蓋掉已經存好的；這段等待期間選的那一筆照樣算數，採用一直鎖著。頁面已換別份方案就不寫。
    if (window.searchReading?.()) await window.searchSettledReadOf?.(scheme);
    const now = window.searchFacts?.();
    if (mine === saveSeq && now?.openings && window.searchSchemeName?.() === scheme) now.openings = reply.openings;
    say("openings-message", "");
    return true;
  }, (error) => {
    say("openings-message", `門窗處置沒有存：${error.message}`, true);
    return false;
  });
  draw();
  await saving;
  saving = null;
  choices = null;
  window.searchChanged?.();
  draw();
  if (focus) byId("openings").querySelector(focus)?.focus({preventScroll: true});
}
// 開跑本文帶的門窗處置：照伺服器存著的（存不成就是存不成，不拿畫面上沒存進去的開跑）；沒有門窗那一格就不帶。
window.searchOpeningChoices = () => {
  const items = window.searchFacts?.()?.openings?.items;
  return Array.isArray(items) && items.length ? items.map((item) => ({wall: item.wall, key: item.key, ...(item.chosen ?? {kind: "original"})})) : null;
};
// 開跑前問的（search_start.js 的檢查）：門窗處置讀不回、或存著的構造用不了，就不准默默照全部原樣開跑（F4）。
window.searchOpeningProblem = () => {
  const found = window.searchFacts?.()?.openings;
  if (!found) return "";
  if (found.state !== "done") return `門窗處置讀不回（${found.reason || "原因不明"}）；先到右欄「用途門窗」按「全部改回原樣」或重選`;
  const bad = (found.items || []).find((item) => item.problem || gone(item, item.chosen ?? {kind: "original"}));
  return bad ? `${bad.wall_name}${bad.kind_name}的門窗處置用不了：${bad.problem || GONE}；先到右欄「用途門窗」重選` : "";
};
// 過時判定（placement_view.js）讀的「現在選的」：存檔還在路上的那一筆也算（F1）。
window.searchOpeningNow = (item) => chosen(item);
window.searchPurposeNow = () => pendingPurpose ?? window.searchFacts?.()?.purpose ?? null;

function draw() {
  const facts = window.searchFacts?.(), block = byId("room-block");
  if (!block) return;
  block.hidden = !facts;
  if (!facts) return;
  const locked = document.body.dataset.ssRunning === "1" || Boolean(window.searchApplying?.());
  drawPurpose(facts, locked);
  drawOpenings(facts, locked);
  window.drawPlacementBoard?.();
  window.renderPlacementGo?.();  // 採用鈕當下就照「現在選的」停用，不等下一格畫面（F1）
}
window.drawSearchRoom = draw;

window.addEventListener("DOMContentLoaded", () => {
  byId("purpose")?.addEventListener("click", (event) => {
    const button = event.target.closest?.("button[data-purpose]");
    if (button && !button.disabled) pickPurpose(button.dataset.purpose);
  });
  byId("openings")?.addEventListener("click", (event) => {
    if (event.target.closest?.("button[data-reset]") && !event.target.closest("button").disabled) { saveOpenings("[data-reset]", true); return; }
    const button = event.target.closest?.("button[data-kind]"), block = button?.closest(".ss-opening");
    if (!button || button.disabled || !block) return;
    const item = window.searchFacts?.()?.openings?.items?.find((one) => key(one) === block.dataset.opening);
    if (!item || chosen(item).kind === button.dataset.kind) return;
    const kind = button.dataset.kind, list = item.materials?.[kind] || [];
    choices = new Map(picked() ?? []).set(key(item), NAMED.has(kind) ? {kind, panel_entry: list[0]?.id} : {kind});
    choicesOf = window.searchFacts?.();
    saveOpenings(`[data-opening="${block.dataset.opening}"] [data-kind="${kind}"]`);
  });
  byId("openings")?.addEventListener("change", (event) => {
    const select = event.target.closest?.("select[data-list]");
    const item = select && window.searchFacts?.()?.openings?.items?.find((one) => key(one) === select.dataset.list);
    if (!item) return;
    choices = new Map(picked() ?? []).set(key(item), {kind: chosen(item).kind, panel_entry: select.value});
    choicesOf = window.searchFacts?.();
    saveOpenings(`select[data-list="${select.dataset.list}"]`);
  });
  new MutationObserver(draw).observe(document.body, {attributes: true, attributeFilter: ["data-ss-running"]});
  // 換到「用途門窗」那一格（之前寬度是 0）、或視窗變寬變窄：重量一次全名放不放得下。
  if (byId("openings")) new ResizeObserver(fitNames).observe(byId("openings"));
});
})();
