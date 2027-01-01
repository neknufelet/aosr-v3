// 04 結果的第一層與第二層（#1342 設計稿 IA04）：總覽一行、一句結論、左邊 3D（實心＝要貼的位置）、右邊五個數字（原牆 → 貼後）加原牆那一行，
// 底下「聲學數據」分頁（頻響／低頻／反射／衰減／聽位能量，右邊一直是「這一間要注意 N 處」與收起來的計算假設）、最下面施工表。
// 字與數字都由伺服器給（結果頁的 summary、caveats、分區附表的 build）；這裡只排版與畫圖。
// 第三層是底下原本那幾節（全部明細），每一頁的「▸」打開明細並捲到那一節；打開與否、看哪一頁記在這台瀏覽器（只是看法的偏好）。
// 施工表沿用 results.js 的 tableElement。
// 原牆自動算（KKT 12-01）：開算設計時一起開、結果頁打開時沒有就由 zone_result.js 自己開；這裡沒有按鈕，只照狀態寫一行。
// 結果頁的圖區與頻響明細共用按鈕、色票及至少留一個聲道的規則。
const resultChannelLetter = (role) => ({left: "L", right: "R"})[role] ?? role;
function setupResultChannels(holder, onChange, groupLabel = "看哪一支喇叭") {
  const template = document.getElementById("result-channel-template");
  const group = template.content.firstElementChild.cloneNode(true);
  group.setAttribute("aria-label", groupLabel);
  holder.append(group);
  const buttons = [...group.querySelectorAll("[data-channel]")];
  const selected = new Set(buttons.map((button) => button.dataset.channel));
  for (const button of buttons) {
    const role = button.dataset.channel;
    button.style.setProperty("--rs-channel-color", frequencyStroke(role));
    button.onclick = () => {
      if (button.disabled || button.hidden) return;
      if (!selected.delete(role)) selected.add(role);
      onChange();
    };
  }
  return (roles) => {
    const available = new Set(roles);
    const enabled = new Set([...available].filter((role) => selected.has(role)));
    // 頻段或方案只剩另一聲道時，仍顯示有資料的曲線。
    const shown = enabled.size ? enabled : available;
    for (const button of buttons) {
      const role = button.dataset.channel, pressed = shown.has(role);
      button.hidden = !available.has(role);
      button.disabled = pressed && shown.size === 1;
      button.setAttribute("aria-pressed", String(pressed));
    }
    return shown;
  };
}

// 頻響：每支喇叭到某些位置的曲線（照 results.js 對齊好的那一份）；upTo 只留這個頻率以下。
// smooth：這張圖要不要照「平滑」選單畫；相減用的（聽位）一律拿原始的。整條先平滑再截頻率，截斷處才不會失真。
function resultFrequencyCurves(view, keep, upTo = Infinity, smooth = false) {
  const out = [];
  for (const role of new Set(view.frequency_responses.map((item) => item.role))) {
    const all = view.frequency_responses.filter((item) => item.role === role), data = view.frequency_plot_data[role];
    all.forEach((item, index) => { if (keep(item)) out.push({role, item, x: data[0], raw: data[index + 1],
      y: smooth ? smoothedLevels(data[0], data[index + 1]) : data[index + 1]}); });
  }
  if (upTo === Infinity) return out;
  return out.map((curve) => {
    const last = curve.x.findLastIndex((value) => value <= upTo) + 1;
    return {...curve, x: curve.x.slice(0, last), y: curve.y.slice(0, last)};
  });
}
// 低頻計分用的曲線（伺服器給的 summary.low_frequency.curves，不含幾何聲學）；形狀同 resultFrequencyCurves。
function resultScoredCurves(view, keep, upTo) {
  return view.summary.low_frequency.curves.filter(keep).map((item) => {
    const last = item.frequencies_hz.findLastIndex((value) => value <= upTo) + 1;
    return {role: item.role, item, x: item.frequencies_hz.slice(0, last), raw: item.level_db,
      y: smoothedLevels(item.frequencies_hz, item.level_db).slice(0, last)};
  });
}
const sameAxis = (a, b) => a.length === b.length && a.every((value, at) => value === b[at]);

// 兩聲道頻率點不同時並列原有頻率點，不內插。undefined 是另一聲道的點，null 仍保留原曲線的缺口。
function resultPlotData(lines) {
  const x = lines[0].x;
  if (lines.every((line) => sameAxis(line.x, x))) return [x, ...lines.map((line) => line.y)];
  const union = [...new Set(lines.flatMap((line) => line.x))].sort((a, b) => a - b);
  return [union, ...lines.map((line) => {
    const values = new Map(line.x.map((frequency, index) => [frequency, line.y[index]]));
    return union.map((frequency) => values.get(frequency));
  })];
}

(() => {
const NS = "http://www.w3.org/2000/svg";
const MORE_KEY = "aosr-result-more", TAB_KEY = "aosr-result-tab", VIEW_KEY = "aosr-result-view";
const TABS = ["overview", "response", "low", "reflect", "decay", "seats", "unsure", "build"];
const VIEWS = ["3d", "plan", "side"];
const FIGURE_KEYS = {response: ["low_frequency"], low: ["low_frequency", "low_worst", "left_right", "low_ripple"], reflect: ["reflection", "flutter"],
  decay: ["reverberation"], seats: ["seats"], unsure: [], build: []};
const first = {view: null, zones: null, baseline: null, baselineFor: null, baselineError: "", charts: [], tab: "overview", view3: "3d", wantBuild: false, path: null};
let responseRange = "low";
let pickedChoice = null;
const room = {yaw: -2.35, pitch: 0.55, drag: null};
const byId = (id) => document.getElementById(id);
const showMainChannels = setupResultChannels(byId("result-channels"), drawPane);
let smoothingPicker = null;  // 「平滑」選單，頁面備妥時建

function svg(tag, attrs = {}, text) {
  const element = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, String(value));
  if (text !== undefined) element.textContent = text;
  return element;
}
function element(tag, className, text) {
  const made = document.createElement(tag);
  if (className) made.className = className;
  if (text !== undefined) made.textContent = text;
  return made;
}
function remembered(key, fallback) { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } }
function remember(key, value) { try { localStorage.setItem(key, value); } catch { /* 只是偏好 */ } }
function showMore(open) {
  byId("result-more").hidden = !open;
  remember(MORE_KEY, open ? "open" : "closed");
}
// 第三層：打開明細、打開那一節的摺疊、捲過去。
function goMore(target) {
  showMore(true);
  const place = byId(target);
  if (!place) return;
  if (place.tagName === "DETAILS") place.open = true;
  place.scrollIntoView({block: "start"});
}
// 標題列「全部明細」：按了列出這一份有的每一節，挑一節就打開明細、捲到那裡。這一份沒有的節（藏著的）不列。
const MORE_PARTS = [["result-more", "各類結果"], ["zone-result", "逐區表與改善多少"], ["measured-walls", "實測阻抗表與接縫"],
  ["construction-notes", "牆面材料計算提醒"], ["result-plan", "平面圖與側面圖"], ["response-section", "每個位置的頻響"],
  ["listening-section", "聆聽區逐點"], ["modal-diagnosis", "低頻模態診斷"], ["alerts-fold", "警戒明細"], ["reverb-section", "殘響"],
  ["reflections-fold", "反射明細"], ["furniture", "家具"], ["not-modeled", "模型沒算到、要人工確認"]];
function showJump(open) {
  const list = byId("result-jump-list"), button = byId("result-more-open");
  if (open) list.replaceChildren(...MORE_PARTS.filter(([id]) => id === "result-more" || !byId(id).closest("#result-more [hidden]")).map(([id, text]) => {
    const item = element("button", "", text);
    item.type = "button"; item.setAttribute("role", "menuitem");
    item.onclick = () => { showJump(false); goMore(id); };
    return item;
  }));
  list.hidden = !open;
  button.setAttribute("aria-expanded", String(open));
  if (open) list.firstElementChild.focus({preventScroll: true});
}
function bindJump() {
  const box = byId("result-jump"), list = byId("result-jump-list"), button = byId("result-more-open");
  button.onclick = () => showJump(list.hidden);
  document.addEventListener("pointerdown", (event) => { if (!event.target.closest?.("#result-jump")) showJump(false); });
  box.addEventListener("keydown", (event) => {
    if (list.hidden) return;
    const items = [...list.children], at = items.indexOf(document.activeElement);
    const next = {ArrowDown: (at + 1) % items.length, ArrowUp: (at + items.length - 1) % items.length, Home: 0, End: items.length - 1}[event.key];
    if (next !== undefined) { event.preventDefault(); items[next].focus(); }
    if (event.key === "Escape") { showJump(false); button.focus(); }
  });
}
function moreLink(target, text) {
  const link = element("button", "rs-deeper", `${text} ▸`);
  link.type = "button"; link.dataset.more = target;
  link.onclick = () => goMore(target);
  return link;
}

// 幾處不確定：只算「不確定」那一種，編號 N1、N2…；一格數字標它那一類有關的那幾條（整份結果都適用的不標在格子上）。
function unsure() { return (first.view.caveats || []).filter((item) => item.kind === "uncertainty"); }
function tagsFor(category) {
  return unsure().map((item, index) => ({item, index})).filter(({item}) => item.categories.includes(category));
}
// 兩層（#2263）：這一份自己觸發的先列、算進標題的數字；每次都適用的假設收成一組。沒寫層次的（舊格式）算要注意，不藏。
const isAssumption = (item) => item.layer === "assumption";
const attentionCount = () => unsure().filter((item) => !isAssumption(item)).length;
function tag(index) { return element("span", "rs-tag", `N${index + 1}`); }

// 原牆算好了：數字寫成「原牆 → 貼後」（原牆那個小一號、淡一點）；還沒算好只寫貼後，原牆的狀態只在原牆那一格講一次。
function figureCard(figure, before) {
  const card = element("div", "rs-figure");
  card.dataset.key = figure.key; card.dataset.verdict = figure.verdict;
  const value = element("p", "rs-value");
  if (before) value.append(element("span", "rs-before", before.value_text), element("span", "rs-arrow", "→"));
  value.append(element("span", "rs-number", figure.value_text), ...(pickedChoice ? [] : tagsFor(figure.category).map(({index}) => tag(index))));
  const example = first.tab === "overview" && first.zones?.build ? {
    seats: "越小越好", reflection: "建議低於 −10 dB（待定）",
    flutter: "越少越好",
  }[figure.key] : null;
  const notes = [example || figure.target_text, figure.detail_text].filter(Boolean);
  card.append(element("p", "rs-label", figure.label), value, element("p", "rs-note", notes.join(" · ")));
  return card;
}
function headline() {
  if (pickedChoice) return "搜尋時存下的數字，這一組沒有可對照的原牆結果。";
  const summary = first.view.summary;
  const say = (...texts) => texts.some(Boolean) ? `${texts.filter(Boolean).join("，")}。` : "";
  // 淘汰是最重要的一句，放最前面；伺服器那一句開頭就是它，後面接的要拿掉那一段才不會講兩次（#1843）。
  const out = summary.eliminated_text || "", rest = out ? summary.issues_text.slice(out.length + 1) : summary.issues_text;
  // 跟原牆比的結論自己一句、照印伺服器的字（#2166，最佳化材料頁印同一句）；原牆還沒比時伺服器還沒重評，淘汰由這裡接上。
  const verdict = first.zones?.verdict?.text;
  if (verdict) return say(verdict.startsWith(out) ? "" : out, verdict) + (treatmentWords(say, rest, "", "") || say(rest));
  if (!first.zones?.build) return summary.issues_text;
  return treatmentWords(say, rest, out, first.zones.improvement?.total_text) || summary.issues_text;
}
// 第一句後半：哪幾項改善、變差；還沒有原牆可比就寫貼後的前兩個數字。out、total 是還沒講過的淘汰與總分；沒有可講的回空字串。
function treatmentWords(say, rest, out, total) {
  const summary = first.view.summary;
  const changes = first.zones.improvement?.rows || [];
  const direction = [["better", "改善"], ["worse", "變差"]];
  const parts = direction.flatMap(([verdict, text]) => {
    const categories = changes.filter((row) => row.verdict === verdict).map((row) => row.category);
    return categories.length ? [`${categories.join("、")}${text}`] : [];
  });
  if (parts.length && first.baseline) return say(out, total, ...parts, summary.unjudged_text);
  if (first.baseline && changes.some((row) => row.verdict === "same")) return say(out, total, "可比的項目沒有變化", rest);
  const known = summary.figures.filter((figure) => figure.value_text !== "量不到").slice(0, 2);
  if (!known.length) return "";
  return say(out, total, `這次貼後${known.map((figure) => `${figure.label} ${figure.value_text}`).join("、")}`, rest);
}
const allFigures = (summary) => summary ? [...summary.figures, ...summary.low_frequency.figures] : [];
function drawFigures() {
  const summary = first.view.summary, before = pickedChoice ? null : first.baseline?.summary;
  const worst = first.baseline && first.zones?.improvement?.low_frequency_worst;
  const everything = [...allFigures(summary), ...(worst ? [worst] : [])], was = allFigures(before);
  const figures = first.tab === "overview" ? pickedChoice?.preview.figures || summary.figures
    : (FIGURE_KEYS[first.tab] ?? []).map((key) => everything.find((figure) => figure.key === key)).filter(Boolean);
  byId("result-figure-before").hidden = !before;
  byId("result-figures").replaceChildren(...figures.map((figure) =>
    figureCard(figure, was.find((item) => item.key === figure.key))), byId("baseline-box"));
  byId("result-headline").textContent = headline();
}
function drawChoiceScope() {
  const selection = byId("result-choice-context");
  selection.hidden = !pickedChoice;
  selection.textContent = pickedChoice ? `正在看 ${pickedChoice.label}` : "";
  byId("rs-cols").classList.toggle("rs-previewing", Boolean(pickedChoice));
  const details = byId("result-more-scope");
  const opened = first.view.result_choices?.cards.find((card) => card.current);
  details.hidden = !pickedChoice;
  details.textContent = pickedChoice ? `全部明細只顯示這一跑${opened ? `（${opened.label}）` : ""}。` : "";
}
function pickChoice(choice) {
  pickedChoice = choice?.preview ? choice : null;
  drawChoiceScope();
  for (const label of byId("result-choices").querySelectorAll("label")) {
    label.querySelector("input").checked = pickedChoice ? label.choice === pickedChoice : label.choice.current;
  }
  byId("result-opened").hidden = !pickedChoice;
  drawFigures(); drawBaseline(); drawPieces(); drawPane();
}
// 跟原牆比的那兩列（#2166）：推薦哪一邊由伺服器給，另一邊列備選；先不推薦時不出。搜尋挑出來的那幾組自己有清單，只多維持原牆那一列。
function wallChoices(groups) {
  const recommend = first.zones?.verdict?.recommend;
  if (!recommend) return [];
  const names = {original: "維持原牆", design: "這次貼法"}, other = recommend === "original" ? "design" : "original";
  return [recommend, ...(groups ? [] : [other])].map((side) => {
    const row = element("div", "rs-choice rs-choice-wall"), words = element("span", "rs-choice-text");
    row.dataset.recommended = String(side === recommend);
    words.append(element("b", "", names[side]), element("span", "rs-choice-badge", side === recommend ? "推薦" : "備選"));
    row.append(words);
    return row;
  });
}
function drawChoices() {
  const choices = first.view.result_choices;
  const cards = choices?.cards || [], walls = wallChoices(cards.length);
  const box = byId("result-choice-box"), group = byId("result-choices");
  const notice = byId("result-choice-notice");
  notice.textContent = choices?.notice || "";
  notice.hidden = !notice.textContent;
  byId("result-stability-note").textContent = choices?.stability_note || "這一跑沒有可顯示的 2 公分擺位檢查。";
  byId("result-opened").hidden = !pickedChoice;
  group.setAttribute("role", cards.length ? "radiogroup" : "group");
  group.replaceChildren(...walls);
  group.hidden = !cards.length && !walls.length;
  box.hidden = group.hidden && notice.hidden;
  for (const choice of cards) {
    const label = element("label", "rs-choice");
    const recommended = choice.recommended && !walls.length;  // 推薦維持原牆時，貼了材料的那幾組都不再是推薦
    label.dataset.recommended = String(recommended);
    label.choice = choice;
    const radio = element("input");
    radio.type = "radio"; radio.name = "rs-choice"; radio.checked = pickedChoice ? choice === pickedChoice : choice.current;
    radio.setAttribute("aria-label", choice.label);
    radio.addEventListener("change", () => pickChoice(choice));
    const words = element("span", "rs-choice-text");
    const badge = recommended ? "推薦" : choice.top_score ? "分數最好" : "備選";
    words.append(element("b", "", choice.label), element("span", "rs-choice-badge", badge));
    if (choice.current && cards.length > 1) words.append(element("span", "rs-cap", "這一跑"));
    words.append(element("small", "", choice.note));
    label.append(radio, words);
    group.append(label);
  }
}
function drawPieces() {
  const build = pickedChoice ? pickedChoice.preview.build : first.zones?.build;
  const pieces = build?.rows.reduce((count, row) => count + row.patches.length, 0) || 0;
  byId("result-pieces-title").textContent = pieces ? `貼了 ${pieces} 塊` : "貼了哪幾塊";
  const list = byId("result-pieces-list"), picture = byId("result-pieces-plan");
  list.hidden = !pieces;
  picture.toggleAttribute("hidden", !pieces || Boolean(pickedChoice));
  list.replaceChildren(...(build?.rows || []).map((row) =>
    element("li", "", `${row.where_text} · ${row.method_text}`)));
  let note = "";
  if (!pieces) {
    if (pickedChoice) note = "這一組沒有存下可列的貼材清單。";
    else if (!first.zones) note = window.zoneBaselineProblem ? "貼材清單讀不到，重新整理這一頁再試" : "貼材清單讀取中";
    else note = first.zones.state === "same" ? "這一跑的牆面和原牆相同。" : "這一跑沒有存下可列的貼材清單。";
  }
  byId("result-pieces-note").textContent = note;
  if (pieces && !pickedChoice) drawPiecesPlan(picture, build.rows, first.view.plan);
}
function drawOverview() {
  const size = first.view.plan.room, build = first.zones?.build;
  const pieces = build ? build.rows.reduce((sum, row) => sum + row.patches.length, 0) : 0;
  const area = build?.lead_text.replace(/^貼\s*/, "").replace(/\s*以後$/, "");
  const shown = byId("result-overview");
  shown.textContent = build ? `貼 ${pieces} 塊　${area}` : first.zones?.zoned ? "沒有貼東西" : "";
  shown.title = `${[size.Lx, size.Ly, size.Lz].map((value) => Number(value.toFixed(2))).join(" × ")} m`;
}

// 一條不確定：點開是三小段（原因、影響、做法），字照伺服器給的印；開著的那幾條重畫後照樣開著。
const openedCaveats = new Set();
function caveatRow(item, index) {
  const line = element("li"), fold = element("details", "rs-caveat");
  fold.dataset.code = item.code;
  fold.open = openedCaveats.has(item.code);
  fold.ontoggle = () => { if (fold.open) openedCaveats.add(item.code); else openedCaveats.delete(item.code); };
  const names = item.categories.map((category) => first.view.labels[category] ?? category).join("、");
  const head = element("summary", "rs-why");
  head.append(element("small", "", `N${index + 1}`), element("span", "", item.short));
  fold.append(head, ...(item.why ?? []).map((text) => element("p", "", text)));
  for (const [title, text] of [["影響", `${item.impact ?? ""}${names ? `（${names}）` : ""}`], ["做法", item.advice]]) {
    if (!text) continue;
    const part = element("p"); part.append(element("b", "", title), text);
    fold.append(part);
  }
  line.append(fold);
  return line;
}
function drawUnsure() {
  const items = unsure().map((item, index) => ({item, row: caveatRow(item, index)}));
  const count = attentionCount(), assumed = items.filter(({item}) => isAssumption(item));
  document.querySelector('#result-tabs [data-tab="unsure"]').textContent = count ? `不確定 ${count}` : "不確定";
  byId("unsure-none").hidden = Boolean(count);
  byId("unsure-list").replaceChildren(...items.filter(({item}) => !isAssumption(item)).map(({row}) => row));
  let fold = byId("unsure-assumptions");
  if (!fold) {
    fold = element("details", "rs-assumptions"); fold.id = "unsure-assumptions";
    fold.append(element("summary"), element("p", "rs-cap", "每一份結果都有，換方案也消不掉。"), element("ol"));
    byId("unsure-section").append(fold);
  }
  fold.hidden = !assumed.length;
  fold.firstElementChild.textContent = `計算假設（${assumed.length}）`;
  fold.lastElementChild.replaceChildren(...assumed.map(({row}) => row));
}

// 施工：依厚度與做法分行（分區附表的 build）；總表＝第三層的逐區表；匯出一份 CSV。
function drawBuild() {
  const build = first.zones?.build;
  byId("build-block").hidden = !build;
  byId("export-build").hidden = !build;
  if (!build) { byId("build-list").replaceChildren(); return; }
  byId("build-sub").textContent = "依厚度與做法分行";
  byId("build-list").replaceChildren(tableElement(["厚度", "做法", "貼哪裡", "面積"],
    build.rows.map((row) => [row.depth_text, row.method_text, row.where_text, row.area_text])));
}
// 匯出施工清單：一份 CSV（Excel 打得開，前面帶 BOM），欄位同畫面那張表。
function exportBuild() {
  const build = first.zones?.build;
  if (!build) return;
  const cell = (text) => `"${String(text).replaceAll('"', '""')}"`;
  const lines = [["厚度", "做法", "貼哪裡", "面積"], ...build.rows.map((row) =>
    [row.depth_text, row.method_text, row.where_text, row.area_text])].map((row) => row.map(cell).join(","));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(["﻿" + lines.join("\r\n")], {type: "text/csv"}));
  link.download = `施工清單-${first.view.scheme_id}.csv`;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// 3D：細線房間，要貼的地方塗實心；喇叭與主位照 01 畫成箱子、腳架與椅子（room3d.js 的 room3dParts）；拖曳轉。
function onFace(wall, size, u, v) {
  return {x0: [0, u, v], xL: [size.Lx, u, v], y0: [u, 0, v], yL: [u, size.Ly, v],
          floor: [u, v, 0], ceiling: [u, v, size.Lz]}[wall];
}
// 切角房的斜牆（ends_m 是地板上兩端）：u 沿斜邊量、v 是高度（4a-01）；六面牆照 onFace。
function patchPoint(patch, size, u, v) {
  if (!patch.ends_m) return onFace(patch.wall, size, u, v);
  const [[ax, ay], [bx, by]] = patch.ends_m, t = patch.u_m[1] > 0 ? u / patch.u_m[1] : 0;
  return [ax + (bx - ax) * t, ay + (by - ay) * t, v];
}
function drawPiecesPlan(picture, rows, plan) {
  const {Lx, Ly} = plan.room;
  const rotate = ([x, y]) => ({
    x0: [Ly - y, x], xL: [y, Lx - x], y0: [x, y], yL: [Lx - x, Ly - y],
  })[plan.front_wall] || [x, y];
  const wide = ["x0", "xL"].includes(plan.front_wall);
  const span = wide ? [Ly, Lx] : [Lx, Ly];
  const scale = Math.min(112 / span[0], 126 / span[1]);
  const project = (point) => rotate(point).map((value, axis) =>
    (axis ? 72 : 66) + (value - span[axis] / 2) * scale);
  const outline = plan.outline || [[0, 0], [Lx, 0], [Lx, Ly], [0, Ly]];
  const points = (path) => path.map(project).join(" ");
  picture.setAttribute("viewBox", "0 0 132 144");
  const marks = [svg("polygon", {points: points(outline), class: "rs-piece-outline"})];
  rows.forEach((row, index) => {
    for (const patch of row.patches) {
      const [u0, u1] = patch.u_m, [v0, v1] = patch.v_m;
      const area = patch.wall === "ceiling" || patch.wall === "floor";
      const path = patch.polygon_m || [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
        .map(([u, v]) => patchPoint(patch, plan.room, u, v)).filter(Boolean);
      if (!path.length) continue;
      const tag = path.map(project).reduce(([x, y], [u, v]) => [x + u, y + v], [0, 0]);
      const name = svg("text", {x: tag[0] / path.length, y: tag[1] / path.length, class: "rs-piece-index"}, index + 1);
      marks.push(svg("polygon", {points: points(path), class: area ? "rs-piece-area" : "rs-piece-edge"}), name);
    }
  });
  for (const item of [...plan.speakers, ...plan.receivers.filter((seat) => seat.role === "primary")]) {
    const [cx, cy] = project([item.point.x, item.point.y]);
    marks.push(svg("circle", {cx, cy, r: 2.6, class: "rs-piece-point"}));
  }
  picture.replaceChildren(...marks);
}

function drawRoom() {
  const picture = byId("result-room"), size = first.view.plan.room;
  const width = 560, height = 400, c = [size.Lx / 2, size.Ly / 2, size.Lz / 2];
  picture.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const turn = ([x, y, z]) => {
    const dx = x - c[0], dy = y - c[1], dz = z - c[2];
    const u = dx * Math.cos(room.yaw) - dy * Math.sin(room.yaw), w = dx * Math.sin(room.yaw) + dy * Math.cos(room.yaw);
    return [u, w * Math.sin(room.pitch) + dz * Math.cos(room.pitch)];
  };
  const corner = (i) => [i & 4 ? size.Lx : 0, i & 2 ? size.Ly : 0, i & 1 ? size.Lz : 0];
  const corners = [...Array(8).keys()].map((i) => turn(corner(i)));
  const us = corners.map((p) => p[0]), vs = corners.map((p) => p[1]);
  const scale = 0.9 * Math.min(width / (Math.max(...us) - Math.min(...us)), height / (Math.max(...vs) - Math.min(...vs)));
  const mu = (Math.max(...us) + Math.min(...us)) / 2, mv = (Math.max(...vs) + Math.min(...vs)) / 2;
  const at = (point) => { const [u, v] = turn(point); return [width / 2 + (u - mu) * scale, height / 2 - (v - mv) * scale]; };
  const parts = [];
  for (const row of first.zones?.build?.rows ?? []) for (const patch of row.patches) {
    // 空陣列 [] 表示這一區被切角裁空或幾何不可用：不退回外框矩形畫假牆；長方形房不帶 polygon_m（undefined）才照 u_m、v_m 畫。
    if (patch.polygon_m && !patch.polygon_m.length) continue;
    const [u0, u1] = patch.u_m, [v0, v1] = patch.v_m;
    const points = (patch.polygon_m
      ? patch.polygon_m.map((point) => at(point))
      : [[u0, v0], [u1, v0], [u1, v1], [u0, v1]].map(([u, v]) => at(patchPoint(patch, size, u, v)))
    ).map((point) => point.map((n) => n.toFixed(1)).join(","));
    parts.push(svg("polygon", {points: points.join(" "), class: "rs-patch", "data-wall": patch.wall}));
  }
  // 切角或推牆的房間（plan_view 的 outline）照真的地板輪廓畫：地板、天花各一圈，每個角一條直立邊；長方形照外框。
  const outline = first.view.plan.outline, edges = [];
  if (outline) outline.forEach(([x, y], i) => {
    const [nx, ny] = outline[(i + 1) % outline.length];
    edges.push([[x, y, 0], [nx, ny, 0]], [[x, y, size.Lz], [nx, ny, size.Lz]], [[x, y, 0], [x, y, size.Lz]]);
  });
  else for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) edges.push([corner(i), corner(i | bit)]);
  for (const [from, to] of edges) {
    const [a, b] = [at(from), at(to)];
    parts.push(svg("line", {x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "rs-edge"}));
  }
  const xyz = (point) => [point.x, point.y, point.z];
  const seat = first.view.plan.receivers.find((item) => item.role === "primary");
  // 看得出是哪個階段（KKT 12-05）：還沒選喇叭（全向聲源，伺服器不給朝向 aim）喇叭與主位只畫點；選了喇叭才畫箱子與人頭。
  const kit = first.view.plan.speakers.some((item) => item.aim) ? window.room3dParts : null, lines = [];
  const setup = first.view.speaker_setup;
  for (const speaker of first.view.plan.speakers) {
    const where = xyz(speaker.point), [x, y] = at(kit ? [where[0], where[1], kit.cabinetTop(where, setup) + 0.25] : where);
    if (kit) lines.push(...kit.speakerLines(where, seat ? xyz(seat.point) : [size.Lx / 2, size.Ly / 2, where[2]], setup));
    else parts.push(svg("circle", {cx: x, cy: y, r: 3.5, class: "rs-mark"}));
    parts.push(svg("text", {x, y: y - 4, class: "rs-mark-word", "text-anchor": "middle"},
      {left: "左", right: "右"}[speaker.role] ?? speaker.role_label));
  }
  if (seat) {
    const where = xyz(seat.point), speakers = first.view.plan.speakers;
    const from = speakers.length ? [speakers.reduce((sum, item) => sum + item.point.x, 0) / speakers.length,
      speakers.reduce((sum, item) => sum + item.point.y, 0) / speakers.length] : [0, size.Ly / 2];
    const [x, y] = at(where);
    if (kit) {  // 主位畫成一顆頭：圓、兩耳、肩膀（同 01）
      const head = kit.headParts(where, from), [rx, ry] = at(head.rim), radius = Math.max(4, Math.hypot(rx - x, ry - y));
      lines.push(...kit.chairLines(where, from), ...head.shoulders);
      parts.push(svg("circle", {cx: x, cy: y, r: radius.toFixed(1), class: "rs-mark"}),
        ...head.ears.map((ear) => { const [ux, uy] = at(ear); return svg("circle", {cx: ux, cy: uy, r: 2, class: "rs-ear"}); }),
        svg("text", {x: x + radius + 6, y: y - radius, class: "rs-mark-word"}, "主位"));
    } else parts.push(svg("circle", {cx: x, cy: y, r: 4.5, class: "rs-mark"}), svg("text", {x: x + 9, y: y - 6, class: "rs-mark-word"}, "主位"));
  }
  if (lines.length) parts.push(svg("path", {class: "rs-figure-line", d: lines.map(([a, b]) => {
    const [x1, y1] = at(a), [x2, y2] = at(b);
    return `M${x1.toFixed(1)},${y1.toFixed(1)}L${x2.toFixed(1)},${y2.toFixed(1)}`;
  }).join("")}));
  picture.replaceChildren(...parts);
  fitPictures();  // 拖轉、附表晚到重畫後，房間的上緣照樣對齊圖表
}
function dragRoom(picture) {
  picture.addEventListener("pointerdown", (event) => {
    room.drag = {x: event.clientX, y: event.clientY, yaw: room.yaw, pitch: room.pitch};
    picture.setPointerCapture(event.pointerId);
  });
  picture.addEventListener("pointermove", (event) => {
    if (!room.drag) return;
    room.yaw = room.drag.yaw + (event.clientX - room.drag.x) * 0.01;
    room.pitch = Math.max(0.08, Math.min(1.45, room.drag.pitch + (event.clientY - room.drag.y) * 0.01));
    drawRoom();
  });
  const stop = () => { room.drag = null; };
  picture.addEventListener("pointerup", stop);
  picture.addEventListener("pointercancel", stop);
}

// 頻率軸刻度照設計稿（20、50、100、200、500、1k…）；只留資料範圍裡的。
const TICKS = [20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000, 2000, 5000, 10000, 20000];
const tickText = (value) => value == null ? "" : value >= 1000 ? `${value / 1000}k` : String(value);
// 圖寬跟著它那一格：建立時量一次，之後視窗縮放（左圖右欄下左邊變窄）再照格子寬重畫，不跨進右欄。
// 沒有下限：手機上格子比 320 px 窄時圖也跟著窄，不撐出格子；量不到寬（藏起來）先用 760，顯示後再重算。
const chartWidth = (box) => Math.min(box.clientWidth || 760, 1400);
// 桌機並排時圖表是主角：頻響、低頻、聽位的圖跟著畫面高度長高（約半個畫面，320～560）。
const chartHeight = (height) => SIDE?.matches ? Math.max(height, Math.min(560, Math.round(window.innerHeight * 0.5))) : height;
// 欄寬或畫面高度變了：已畫的圖照新的寬、高重設（高度照它原本要的基準重算），再把房間小圖對齊。
function resizeCharts() {
  for (const made of first.charts) {
    const box = made.root.parentElement, height = chartHeight(made.baseHeight ?? made.height);
    if (box && (chartWidth(box) !== made.width || height !== made.height)) made.setSize({width: chartWidth(box), height});
  }
  fitPictures();
}
if (typeof ResizeObserver !== "undefined") {
  const pane = document.getElementById("rs-pane");
  if (pane) new ResizeObserver(() => resizeCharts()).observe(pane);
}
window.addEventListener("resize", () => resizeCharts());
// range：縱軸固定範圍（沒給就照畫出來的線自動）；places：圖上標的淡底（伺服器給的位置；給了就在上緣留一行字的高，沒有東西要標也留，圖才不跳）。
function chart(target, lines, height = 320, spreads = [], {range, places} = {}) {
  if (!lines.length || typeof uPlot === "undefined") return;
  const plotted = [...lines], bands = [], keys = [];
  for (const {role, curves} of spreads) {
    if (curves.length < 2) continue;
    const x = curves[0].x, stroke = frequencyStroke(role);
    const envelope = (how) => x.map((_, at) => {
      const values = curves.map((line) => line.y[at]).filter(Number.isFinite);
      return values.length ? how(...values) : null;
    });
    const upper = plotted.length + 1;
    plotted.push({x, y: envelope(Math.max), stroke, width: 0.6},
      {x, y: envelope(Math.min), stroke, width: 0.6});
    const fill = `color-mix(in srgb, ${stroke} 24%, transparent)`;
    bands.push({series: [upper, upper + 1], fill});
    keys.push({label: `${resultChannelLetter(role)} 座位範圍`, fill});
  }
  const series = [{}, ...plotted.map(({label, stroke, width = 1.5, dash}) => ({label, stroke, width, dash}))];
  const made = new uPlot({width: chartWidth(target), height: chartHeight(height), legend: {show: false},
    scales: {x: {time: false, distr: 3, range: (u, min, max) => [min, max]}, ...(range ? {y: {range}} : {})}, bands, series,
    ...(places ? {padding: [26, null, null, null], plugins: [chartPlaces(places)]} : {}),
    axes: [{...frequencyAxis(), space: 30, filter: (_plot, values) => values, splits: (u) => {
      const [low, high] = [u.scales.x.min, u.scales.x.max], inside = TICKS.filter((value) => value >= low && value <= high);
      return high / low > 30 ? inside.filter((value) => ![30, 40, 60, 80, 150, 300, 20000].includes(value)) : inside;
    }, values: (u, splits) => splits.map(tickText)}, {label: "dB", ...frequencyAxis()}]}, resultPlotData(plotted), target);
  made.baseHeight = height;
  first.charts.push(made);
  // 圖例先寫實線再寫虛線；畫的時候原牆墊在下面，所以順序在這裡排。
  target.append(chartKey([...lines.filter((line) => line.label && !line.dash), ...lines.filter((line) => line.label && line.dash), ...keys]));
}
// 圖上標的那幾段：淡底墊在曲線下面、字放在畫圖區上緣外面，不蓋線；兩個標註靠太近就各往外讓。
function chartPlaces(places) {
  const made = places.map((place) => {
    const shade = element("div", "rs-place-shade"), name = element("span", "rs-place-name", place.mark_text);
    shade.dataset.component = name.dataset.component = place.component;
    return {place, shade, name};
  }).sort((a, b) => a.place.low_hz - b.place.low_hz);
  return {hooks: {
    init: (u) => { for (const {shade, name} of made) { u.under.append(shade); u.over.append(name); } },
    draw: (u) => {
      const wide = u.over.clientWidth, spots = made.map(({place, shade, name}) => {
        const left = Math.max(0, u.valToPos(place.low_hz, "x")), right = Math.min(wide, u.valToPos(place.high_hz, "x"));
        shade.style.left = `${left}px`; shade.style.width = `${Math.max(0, right - left)}px`;
        const width = name.offsetWidth;
        return {name, width, at: Math.max(0, Math.min(wide - width, (left + right - width) / 2))};
      });
      const [low, high] = spots, gap = 8;
      if (high && low.at + low.width + gap > high.at) {
        low.at = Math.max(0, high.at - gap - low.width);
        high.at = Math.max(high.at, low.at + low.width + gap);
      }
      for (const {name, at} of spots) name.style.left = `${at}px`;
    },
  }};
}

function chartKey(entries) {
  const key = element("p", "rs-key");
  for (const item of entries) {
    const mark = element("i", "rs-swatch");
    if (item.fill) {
      mark.classList.add("rs-swatch-band");
      mark.style.background = item.fill;
    } else {
      mark.style.borderTop = `${Math.max(1.5, item.width ?? 1.5)}px ${item.dash ? "dashed" : "solid"} ${item.stroke}`;
    }
    key.append(mark, element("span", "", item.label));
  }
  return key;
}

const isPrimary = (item) => item.receiver_role === "primary";
const isSurrounding = (item) => item.receiver_role === "surrounding";
function responseLine(curve, original) {
  const treatment = original ? "原牆" : "貼後";
  const label = `${resultChannelLetter(curve.role)} ${treatment}`;
  return {...curve, label, stroke: frequencyStroke(curve.role), dash: original ? FREQUENCY_DASH : undefined};
}

function chartWithOriginal(pane, box, after, upTo, {height = 320} = {}) {
  const baseline = pickedChoice ? null : first.baseline;
  byId("result-overlay-label").hidden = !baseline;
  const roles = new Set(after.map((curve) => curve.role));
  const before = baseline && byId("result-overlay").checked
    ? resultFrequencyCurves(baseline, (item) => isPrimary(item) && roles.has(item.role), upTo, true) : [];
  const matching = before.filter((curve) => after.some((line) => line.role === curve.role && sameAxis(curve.x, line.x)));
  chart(box, [...after.map((curve) => responseLine(curve, false)),
    ...matching.map((curve) => responseLine(curve, true))], height);
  placeSmoothingNote(box, smoothingNote(...[...after, ...matching].map((curve) => curve.raw)));
  if (!after.length) box.append(element("p", "rs-cap", "這個範圍沒有可畫的主位頻響。"));
  if (before.length !== matching.length)
    pane.append(element("p", "rs-cap", "原牆與貼後的頻率點不同，這張圖只顯示能一起畫的曲線。"));
}

function panePrimaryResponse(pane) {
  const overview = first.tab === "overview";
  const read = pickedChoice?.preview || first.view;
  const upTo = overview && responseRange === "low" ? 300 : Infinity;
  const lines = resultFrequencyCurves(read, isPrimary, upTo, true).filter((curve) => curve.x.length > 1);
  const roles = showMainChannels(lines.map((curve) => curve.role));
  const after = lines.filter((curve) => roles.has(curve.role));
  const box = element("div", "rs-chart");
  box.id = "summary-chart";
  const note = first.view.summary.full_range_note;
  const notes = element("div", "chart-notes");
  notes.append(element("p", "rs-cap", note));
  pane.append(notes, box);
  chartWithOriginal(pane, box, after, upTo, {height: overview ? 420 : 320});
  if (!overview) pane.append(moreLink("response-section", "每個位置的頻響"));
}

function seatChannels(curves = resultFrequencyCurves) {
  const lines = curves(first.view, (item) => isPrimary(item) || isSurrounding(item), 300);
  const mains = lines.filter((line) => isPrimary(line.item) && line.x.length > 1);
  const roles = showMainChannels(mains.map((curve) => curve.role));
  return mains.filter((main) => roles.has(main.role)).map((main) => ({
    role: main.role, main,
    others: lines.filter((line) => line.role === main.role && isSurrounding(line.item) && sameAxis(line.x, main.x)),
  }));
}

function surroundingPointCount(groups) {
  return new Set(groups.flatMap(({others}) => others.map(({item}) => item.receiver_id))).size;
}

function channelNumbers(groups, figures) {
  const numbers = element("div", "rs-big");
  for (const {role} of groups) {
    const line = element("span", "rs-channel-values");
    line.dataset.channel = resultChannelLetter(role);
    line.style.setProperty("--rs-channel-color", frequencyStroke(role));
    line.append(element("strong", "rs-channel-name", resultChannelLetter(role)));
    for (const [name, figure] of figures) {
      const metric = element("span", "rs-cap", name);
      metric.append(element("b", "", figure?.channels?.[role] ?? "量不到"));
      line.append(metric);
    }
    numbers.append(line);
  }
  // 舊結果若只有合在一起的數字，仍列一次，避免把同一個數標成兩個聲道各自量到。
  if (groups.length) for (const [name, figure] of figures) {
    if (figure?.value_text && figure.value_text !== "量不到" && groups.some(({role}) => !figure.channels?.[role]))
      numbers.append(element("small", "rs-cap", `整體${name} ${figure.value_text}`));
  }
  return numbers;
}

// 低頻：上面兩格講哪裡不好（扣最多的那一項、左右差主要在哪一段），圖上只有貼後兩條實線當主角，那兩處墊淡底。
// 原牆是墊底的灰細虛線，左右各一條、疊在一起就看成一條；勾「原牆分左右」才上左右的顏色。座位範圍預設不畫。
const ORIGINAL_DASH = {left: [9, 9], right: [0, 9, 9, 0]};  // 右邊錯開半格：兩條疊在一起時藍、橘輪流出現，看得出有兩條
function originalLines(before, split) {
  if (split) return before.map((curve) => ({...responseLine(curve, true), width: 1.4, dash: ORIGINAL_DASH[curve.role] ?? ORIGINAL_DASH.left}));
  return before.map((curve, at) => ({...responseLine(curve, true), width: 1, dash: [5, 5], stroke: css("--faint", "#a3a7ae"),
    ...(before.length > 1 ? {label: at ? "" : "原牆（L、R 各一條）"} : {})}));
}
// 縱軸照這份結果所有畫得出來的線（含沒勾的座位範圍與原牆）取整到 5 dB：關開哪一個，刻度都不跳。
// 每一條都平在同一個 5 dB 整數上時，上下各留 5 dB（不然高度是 0，畫不出來）。
function lowRange(curves) {
  const levels = curves.flatMap((curve) => curve.y).filter(Number.isFinite);
  if (!levels.length) return undefined;
  const low = Math.floor(Math.min(...levels) / 5) * 5, high = Math.ceil(Math.max(...levels) / 5) * 5;
  return low < high ? [low, high] : [low - 5, high + 5];
}
function lowPlaces(places) {
  const box = element("div", "rs-places");
  for (const place of places) {
    const card = element("div");
    card.dataset.component = place.component;
    card.append(element("p", "rs-label", place.title_text), element("p", "rs-place-at", place.place_text), element("p", "rs-note", place.note_text));
    box.append(card);
  }
  return box;
}
function paneLow(pane) {
  const upTo = 300, summary = first.view.summary, low = summary.low_frequency;
  const figures = Object.fromEntries(allFigures(summary).map((figure) => [figure.key, figure]));
  const groups = seatChannels(resultScoredCurves), roles = new Set(groups.map(({role}) => role));
  const baseline = first.baseline, original = byId("result-overlay").checked;
  const spread = groups.some(({others}) => others.length), bands = spread && byId("result-bands").checked;  // 沒有周圍點可畫：開關收起來，圖說也不講
  const every = baseline ? resultScoredCurves(baseline, isPrimary, upTo) : [];
  const before = every.filter((curve) => groups.some(({role, main}) => role === curve.role && sameAxis(main.x, curve.x)));
  byId("result-overlay-label").hidden = !baseline;
  byId("result-split-label").hidden = !original || before.length < 2;
  byId("result-bands-label").hidden = !spread;
  const box = element("div", "rs-chart");
  box.id = "low-chart";
  const around = bands ? `淡帶＝主位與 ${surroundingPointCount(groups)} 個周圍點的範圍` : "";
  if (low.places.length) pane.append(lowPlaces(low.places));
  pane.append(element("p", "rs-cap", [`主位聽到的低頻${low.scored_range_text ? `，扣分看 ${low.scored_range_text}` : ""}`,
    "線越平、L 和 R 越貼近越好", "不含幾何聲學", around].filter(Boolean).join(" · ")), box);
  chart(box, [...(original ? originalLines(before, byId("result-split").checked) : []),
    ...groups.map(({main}) => ({...responseLine(main, false), width: 2.2}))], 329,  // 多的 9 是上緣那一行字，畫圖區照舊高
  bands ? groups.map(({role, main, others}) => ({role, curves: [main, ...others]})) : [], {
    range: lowRange([...resultScoredCurves(first.view, () => true, upTo), ...every]),
    places: low.places.filter((place) => place.marked && place.roles.every((role) => roles.has(role))),
  });
  placeSmoothingNote(box, smoothingNote(...[...groups.flatMap(({main, others}) => bands ? [main, ...others] : [main]), ...(original ? before : [])].map((curve) => curve.raw)));
  if (!groups.length) box.append(element("p", "rs-cap", "這個範圍沒有可畫的主位頻響。"));
  if (original && every.filter((curve) => roles.has(curve.role)).length !== before.length)
    pane.append(element("p", "rs-cap", "原牆與貼後的頻率點不同，這張圖只顯示能一起畫的曲線。"));
  const own = channelNumbers(groups, [["起伏", figures.low_ripple], ["座位差異", figures.seats]]);
  own.classList.add("rs-quiet");
  own.prepend(element("span", "rs-cap", "每支喇叭各自（起伏不計分）"));
  pane.append(own, moreLink("modal-diagnosis", "低頻模態診斷"), moreLink("alerts-fold", "峰谷與顫動明細"));
}

// 聽位：每聲道的周圍點減同一聲道的主位，0 dB 是主位。只有一個周圍點時畫一條差值線。
function paneSeats(pane) {
  const figure = first.view.summary.figures.find((item) => item.key === "seats");
  const groups = seatChannels();
  const box = element("div", "rs-chart");
  box.id = "seats-chart";
  pane.append(element("p", "rs-cap", `${surroundingPointCount(groups)} 個周圍點各自減主位 · 0 dB 線＝主位、淡帶＝各點差的範圍`),
    channelNumbers(groups, [["座位差異", figure]]), box);
  const lines = [], spreads = [];
  for (const {role, main, others} of groups) {
    const name = resultChannelLetter(role), stroke = frequencyStroke(role);
    const differences = others.map((curve) => ({...curve, y: curve.y.map((value, at) =>
      value === null || main.y[at] === null ? null : value - main.y[at])}));
    // 左、右的 0 dB 重合，底下的線略寬，讓兩個顏色都看得見。
    lines.push({x: main.x, y: main.x.map(() => 0), label: `${name} 主位（0 dB）`, stroke,
      width: groups.length === 1 ? 1.8 : (lines.length ? 1.2 : 2.6)});
    if (differences.length === 1) lines.push({...differences[0], label: `${name} 周圍點減主位`, stroke});
    spreads.push({role, curves: differences});
  }
  chart(box, lines, 320, spreads);
  pane.append(moreLink("listening-section", "各座位逐點比較"));
}

// 反射：主位在顯示的聲道上的早期反射。點一條看細節，時間窗外的畫虛線。
function paneReflect(pane) {
  const channels = first.view.reflections;
  const roles = showMainChannels(channels.map((channel) => channel.role));
  const paths = channels.filter((channel) => roles.has(channel.role)).flatMap(({role, paths}) =>
    paths.map((path, index) => ({path, role, index, key: `${role}:${index}`, ms: parseFloat(path.delay_text),
      db: Number.isFinite(path.level_db_raw) ? path.level_db_raw : parseFloat(path.level_text)}))
  ).filter((item) => Number.isFinite(item.ms) && Number.isFinite(item.db));
  const row = element("div", "rs-split");
  const left = element("div"), right = element("div", "rs-picked");
  left.append(element("p", "rs-cap", "主位早期反射 · 直達＝0 dB"));
  const width = 620, height = 300, pad = {l: 34, r: 10, t: 14, b: 34};
  const minDb = -30, maxMs = Math.max(20, ...paths.filter((item) => item.db >= minDb).map((item) => Math.ceil(item.ms / 5) * 5));
  const X = (ms) => pad.l + (width - pad.l - pad.r) * ms / maxMs, Y = (db) => pad.t + (height - pad.t - pad.b) * Math.min(1, db / minDb);
  const plot = svg("svg", {viewBox: `0 0 ${width} ${height}`, class: "rs-stems", id: "reflect-chart", role: "img", "aria-label": "早期反射"});
  for (let db = 0; db >= minDb; db -= 5) {
    plot.append(svg("line", {x1: pad.l, x2: width - pad.r, y1: Y(db), y2: Y(db), class: "rs-grid-line"}),
      svg("text", {x: pad.l - 6, y: Y(db) + 4, class: "rs-tick", "text-anchor": "end"}, String(db)));
  }
  for (let ms = 0; ms <= maxMs; ms += maxMs > 40 ? 10 : 2) plot.append(svg("text", {x: X(ms), y: height - pad.b + 16, class: "rs-tick", "text-anchor": "middle"}, String(ms)));
  plot.append(svg("text", {x: (pad.l + width - pad.r) / 2, y: height - 4, class: "rs-tick", "text-anchor": "middle"}, "直達後 ms"),
    svg("line", {x1: X(0), x2: X(0), y1: Y(0), y2: Y(minDb), class: "rs-stem rs-direct"}));
  const inside = paths.filter((item) => item.path.within_window);
  const strongest = (inside.length ? inside : paths).reduce((best, item) => !best || item.db > best.db ? item : best, null);
  if (!paths.some((item) => item.key === first.path)) first.path = strongest?.key ?? null;
  const shown = paths.filter((path) => path.db >= minDb);
  const frame = element("div", "rs-stem-frame"), tip = element("div", "rs-tip");
  tip.hidden = true;
  for (const item of shown) {
    const group = svg("g", {class: "rs-stem-group", "data-index": item.index, "data-channel": item.role,
      "data-selected": String(item.key === first.path), "data-window": String(item.path.within_window)});
    group.style.setProperty("--rs-channel-color", frequencyStroke(item.role));
    group.append(svg("line", {x1: X(item.ms), x2: X(item.ms), y1: Y(minDb), y2: Y(Math.max(item.db, minDb)), class: "rs-stem"}),
      svg("circle", {cx: X(item.ms), cy: Y(Math.max(item.db, minDb)), r: 3.5, class: "rs-stem-dot"}),
      svg("line", {x1: X(item.ms), x2: X(item.ms), y1: Y(minDb), y2: Y(0), class: "rs-stem-hit"}));
    group.onclick = () => { first.path = item.key; drawPane(); };
    // 滑過：浮出全名、延遲、大小（老闆 12-06：字疊在一起，其他條滑過再看）。
    group.onpointerenter = () => {
      tip.replaceChildren(element("strong", "", `${resultChannelLetter(item.role)} · ${pathName(item.path)}`), element("span", "", `${item.path.delay_text} · ${item.path.level_text}`));
      tip.hidden = false;
      // 圖有上限寬度、不一定佔滿外框：照圖實際畫在哪裡換算，不用外框的百分比。
      const area = plot.getBoundingClientRect(), box = frame.getBoundingClientRect();
      tip.style.left = `${area.left - box.left + area.width * X(item.ms) / width}px`;
      tip.style.top = `${area.top - box.top + area.height * Y(Math.max(item.db, minDb)) / height}px`;
    };
    group.onpointerleave = () => { tip.hidden = true; };
    plot.append(group);
  }
  for (const mark of stemLabels(shown, X, Y, minDb, {left: pad.l, right: width - pad.r, top: 0, bottom: Y(minDb)})) plot.append(mark);
  frame.append(plot, tip);
  new ResizeObserver(() => { tip.hidden = true; }).observe(frame);  // 圖一縮放，浮窗的位置就不準了：收起來，滑過再出
  left.append(frame, chartKey([...roles].map((role) => ({label: resultChannelLetter(role), stroke: frequencyStroke(role)}))));
  const picked = paths.find((item) => item.key === first.path);
  right.append(element("p", "rs-cap", "選中的反射"));
  if (picked) {
    right.append(element("h3", "", pathName(picked.path)));
    const facts = [["聲道", resultChannelLetter(picked.role)], ["延遲", picked.path.delay_text], ["大小", picked.path.level_text], ["反射次數", `${picked.path.wall_sequence.length} 次`],
      ["方向", `${label(picked.path.zone)} · 水平 ${picked.path.azimuth_text} · 仰角 ${picked.path.elevation_text}`],
      ["時間窗", picked.path.within_window ? "窗內" : "窗外"]];
    const list = element("dl");
    for (const [name, value] of facts) list.append(element("dt", "", name), element("dd", "", value));
    right.append(list);
  } else right.append(element("p", "rs-note", "這一支沒有量到的反射"));
  row.append(left, right);
  pane.append(row, moreLink("reflections-fold", "逐條路徑"));
}

// 路徑全名：家具反射有自己的面名，牆面反射照撞到的順序。
function pathName(path) {
  return path.surface_text || path.wall_sequence.join(" → ");
}

// 一面牆一個字：前牆→前、天花→天、地板→地、家具→家；其他名字照原字。
const SHORT_WALL = {天花: "天", 地板: "地", 家具: "家"};
function shortWalls(path) {
  return path.wall_sequence.map((name) => SHORT_WALL[name] ?? (name.length === 2 && name.endsWith("牆") ? name[0] : name)).join("＋");
}

// 圖上只標最強的幾條（選中的那條先占位），一字縮寫；跟已經標的字重疊就換到左邊，兩邊都疊就不標，靠滑過看。
// 字寬按一格 12（字級 12、中文全形一字一格）再多留一成；先放點上方，上方滿了或頂到圖頂再放下方，下緣不准過繪圖區底線（時間刻度在底線下）。
const STEM_LABELS = 5;
function stemLabels(shown, X, Y, minDb, bounds) {
  const picked = shown.find((item) => item.key === first.path);
  const ranked = [...shown].sort((a, b) => b.db - a.db || a.ms - b.ms || a.index - b.index).slice(0, STEM_LABELS);
  const order = picked ? [picked, ...ranked.filter((item) => item !== picked)] : ranked;
  const boxes = [], marks = [];
  for (const item of order) {
    const text = shortWalls(item.path);
    const wide = 13.2 * [...text].length, x = X(item.ms), y = Y(Math.max(item.db, minDb));
    const tries = [[x + 6, y - 6, "start"], [x - 6, y - 6, "end"], [x + 6, y + 16, "start"], [x - 6, y + 16, "end"]];
    for (const [tx, ty, anchor] of tries) {
      const box = {l: anchor === "start" ? tx : tx - wide, r: anchor === "start" ? tx + wide : tx, t: ty - 12, b: ty + 3};
      if (box.l < bounds.left || box.r > bounds.right || box.t < bounds.top || box.b > bounds.bottom) continue;
      if (boxes.some((other) => box.l < other.r && other.l < box.r && box.t < other.b && other.t < box.b)) continue;
      boxes.push(box);
      marks.push(svg("text", {x: tx, y: ty, class: "rs-tick rs-stem-label", "text-anchor": anchor, "data-index": item.index, "data-channel": item.role}, text));
      break;
    }
  }
  return marks;
}

// 衰減：每個頻帶的 T20（秒），目標上下限畫成一條淡帶；量不到的頻帶空著。
function paneDecay(pane) {
  const bands = first.view.reverberation.bands.map((band) => ({band, f: band.center_frequency_hz, t: parseFloat(band.t20_text),
    low: parseFloat(band.target_low_text ?? ""), high: parseFloat(band.target_high_text ?? "")}));
  const width = 760, height = 280, pad = {l: 46, r: 12, t: 14, b: 34};
  const top = Math.max(0.2, ...bands.flatMap((item) => [item.t, item.high]).filter(Number.isFinite)) * 1.15;
  const X = (index) => pad.l + (width - pad.l - pad.r) * (index + 0.5) / bands.length, Y = (t) => pad.t + (height - pad.t - pad.b) * (1 - t / top);
  const plot = svg("svg", {viewBox: `0 0 ${width} ${height}`, class: "rs-stems", id: "decay-chart", role: "img", "aria-label": "各頻帶殘響"});
  const step = top > 1.2 ? 0.5 : top > 0.5 ? 0.2 : 0.05;
  for (let t = 0; t <= top; t += step) plot.append(svg("line", {x1: pad.l, x2: width - pad.r, y1: Y(t), y2: Y(t), class: "rs-grid-line"}),
    svg("text", {x: pad.l - 6, y: Y(t) + 4, class: "rs-tick", "text-anchor": "end"}, t.toFixed(2)));
  // 目標：一條淡色帶（各帶上下限連起來）；本方案：折線，每個量得到的頻帶一點（KKT 12-05「比較習慣看折線」）。
  // 缺帶不跨過去：按連著的頻帶分段畫；只有一帶的目標留一格寬，不縮成一條線。
  const half = (width - pad.l - pad.r) / bands.length / 2;
  const runs = (has) => bands.reduce((out, item, index) => {
    if (!has(item)) out.push([]);
    else out.at(-1).push([index, item]);
    return out;
  }, [[]]).filter((run) => run.length);
  const at = (run, value) => run.length === 1
    ? [[X(run[0][0]) - half * 0.35, value(run[0][1])], [X(run[0][0]) + half * 0.35, value(run[0][1])]]
    : run.map(([index, item]) => [X(index), value(item)]);
  const joined = (points) => points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join("L");
  for (const run of runs((item) => Number.isFinite(item.low) && Number.isFinite(item.high)))
    plot.append(svg("path", {class: "rs-target", d: `M${joined(at(run, (item) => Y(item.high)))}L${joined(at(run, (item) => Y(item.low)).reverse())}Z`}));
  bands.forEach((item, index) => plot.append(svg("text", {x: X(index), y: height - pad.b + 16, class: "rs-tick", "text-anchor": "middle"},
    item.band.center_text.replace(" Hz", ""))));
  for (const run of runs((item) => Number.isFinite(item.t))) {
    if (run.length > 1) plot.append(svg("path", {class: "rs-decay-line", d: `M${joined(run.map(([index, item]) => [X(index), Y(item.t)]))}`}));
    for (const [index, item] of run)
      plot.append(svg("circle", {cx: X(index), cy: Y(item.t), r: 3.5, class: "rs-decay-dot", "data-verdict": item.band.verdict}));
  }
  plot.append(svg("text", {x: (pad.l + width - pad.r) / 2, y: height - 4, class: "rs-tick", "text-anchor": "middle"}, "頻帶 Hz"));
  pane.append(element("p", "rs-cap", `殘響 T20 · 各頻帶（秒）· 折線＝本方案、淡帶＝目標`), plot, moreLink("reverb-section", "逐帶表"));
}

const PANES = {overview: panePrimaryResponse, response: panePrimaryResponse, low: paneLow, reflect: paneReflect,
  decay: paneDecay, seats: paneSeats, unsure: panePrimaryResponse};
function drawPane() {
  for (const made of first.charts) made.destroy();
  first.charts = [];
  const pane = byId("rs-pane");
  pane.replaceChildren();
  pane.dataset.pane = first.tab;
  const controls = byId("result-response-controls");
  controls.hidden = first.tab === "decay" || first.tab === "build";
  if (smoothingPicker) smoothingPicker.hidden = first.tab === "reflect" || first.tab === "seats";
  for (const id of ["result-overlay-label", "result-split-label", "result-bands-label"]) byId(id).hidden = true;
  for (const item of controls.querySelectorAll("[data-overview-only]")) item.hidden = first.tab !== "overview";
  byId("result-primary-word").hidden = PANES[first.tab] !== panePrimaryResponse;
  byId("result-stability").hidden = first.tab !== "overview";
  byId("result-data").hidden = first.tab === "build";
  for (const tab of document.querySelectorAll("#result-tabs [data-tab]"))
    tab.setAttribute("aria-selected", String(tab.dataset.tab === first.tab));
  if (first.tab !== "build") PANES[first.tab](pane);
  fitPictures();
}
function syncTabVisibility() {
  const build = Boolean(first.zones?.build);
  const overview = first.tab === "overview";
  byId("result-choice-box").toggleAttribute("data-other-tab", !overview);
  for (const id of ["result-treatment-title", "result-pieces", "result-figure-head"])
    byId(id).hidden = !overview;
  byId("rs-cols").dataset.tab = first.tab;
  const unsureTab = first.tab === "unsure";  // 不確定自己一頁：只列那幾條，別的分頁不再跟著重複一次
  byId("unsure-section").hidden = !unsureTab;
  document.querySelector(".rs-headrow").hidden = unsureTab;
  byId("build-block").hidden = !build || first.tab !== "build";
  byId("result-data").hidden = first.tab === "build";
  document.querySelector(".rs-grid").hidden = unsureTab || !document.querySelector("#result-figures .rs-figure");
  document.querySelector('#result-tabs [data-tab="build"]').hidden = !build;
}
function selectTab(tab) {
  if (tab !== "overview" && pickedChoice) pickChoice(null);
  first.tab = tab === "build" && !first.zones?.build ? "overview" : tab;
  first.wantBuild = false;
  remember(TAB_KEY, first.tab);
  drawFigures(); drawBaseline(); drawPane(); syncTabVisibility();
}
// 記得的是「施工」：附表還沒到（或讀不到）先看總覽，不留一個空白的施工頁；附表到了有施工表再回施工，沒有就改記總覽。
function fallBackWithoutBuild() {
  const build = Boolean(first.zones?.build);
  if (first.wantBuild && build) first.tab = "build";
  if (first.tab === "build" && !build) {
    first.tab = "overview";
    first.wantBuild = !first.zones;
    if (first.zones) remember(TAB_KEY, first.tab);
  } else if (first.zones) {  // 附表還沒到就不下結論：結果重畫幾次都還記得要回施工
    if (first.wantBuild) remember(TAB_KEY, first.tab);
    first.wantBuild = false;
  }
}

// 原牆那一格：算好了講一次怎麼讀（每一格「原牆 → 貼後」、頻響虛線＝原牆）；在算或正要自己開就只寫「原牆計算中」；
// 開不了（舊版程式算的、原牆推不出來、沒算成已到次數、伺服器要重開、算好卻讀不到）照那一句講原因。沒有按鈕。
function drawBaseline() {
  const zones = first.zones, box = byId("baseline-box"), problem = window.zoneBaselineProblem;
  const show = !pickedChoice && first.tab === "overview" && (problem || !zones || (zones.zoned && zones.state !== "same"));
  box.hidden = !show;
  box.dataset.state = zones?.state ?? "";
  if (!show) return;
  byId("baseline-say").textContent = zones?.state === "done"
    ? (first.baseline ? "每一格：原牆 → 貼後 · 頻響虛線＝原牆" : first.baselineError || "原牆讀取中")
    : problem || (!zones ? "原牆讀取中" : zones.running || zones.auto_start ? "原牆還在算" : zones.state_text);
}
// 讀原牆那一份的數字；讀不到就照講、下一次讀到附表時再試（不記成讀過）。
async function loadBaseline() {
  const id = first.zones?.state === "done" ? first.zones.baseline_run_id : null;
  if (!id || first.baselineFor === id) return;
  first.baselineFor = id;
  first.baselineError = "";
  let response = null, got = null;
  try {
    response = await fetch(`/api/results/${id}`);
    if (response.ok) got = await response.json();
  } catch { got = null; }
  if (first.baselineFor !== id || first.zones?.baseline_preview) return;  // 讀的時候換了一份，或附表已送來數字
  first.baseline = got;
  if (!got) {
    first.baselineFor = null;
    first.baselineError = `原牆算好了，但數字讀不到（${response ? `網頁伺服器回應 ${response.status}` : "連不上網頁伺服器"}）；重新整理這一頁再試`;
  }
  drawFigures(); drawPane(); drawBaseline();
}

// 平面、側面沿用 plan.js（全部明細那兩張同一套）；只在看得到時畫：plan.js 照畫面上的大小定字級，藏著畫字會太大。
function drawFlatViews() {
  if (!first.view?.plan?.views || !["plan", "side"].includes(first.view3)) return;
  window.drawPlan(first.view.plan, {planXY: "result-view-plan", planXZ: "result-view-side",
    detail: byId("result-view-detail"), legend: byId("result-view-legend")});
  // 大圖只是看的：plan.js 給圖上的點 tabindex（明細那兩張可以點來看說明），這裡的說明欄是藏著的，所以拿掉。
  for (const node of document.querySelectorAll(".rs-flat [tabindex]")) node.removeAttribute("tabindex");
}
// 左欄寬度變了（拉視窗、窄版換成一欄）：照新的大小重畫看得到的那張，字不跟著畫框放大縮小。
if (typeof ResizeObserver !== "undefined") {
  let flatWidth = 0;
  const column = document.querySelector(".rs-roomcol");
  if (column) new ResizeObserver(() => {
    if (column.clientWidth === flatWidth) return;
    flatWidth = column.clientWidth;
    fitPictures();
  }).observe(column);
}
function showView(view) {
  first.view3 = view;
  remember(VIEW_KEY, view);
  for (const button of document.querySelectorAll("#room-views [data-view]"))
    button.setAttribute("aria-pressed", String(button.dataset.view === view));
  byId("result-room").toggleAttribute("hidden", view !== "3d");
  byId("result-view-plan").toggleAttribute("hidden", view !== "plan");
  byId("result-view-side").toggleAttribute("hidden", view !== "side");
  byId("result-room-cap").hidden = view !== "3d";
  drawFlatViews();
  fitPictures();
}
// 並排時左右像格子：大圖裡畫的東西（房間框）上下緣跟圖表的畫圖區在同一條線上。
// 大圖等比縮放到房間框跟畫圖區一樣高（寬度不夠就再縮、上下置中），平面／側面照新的大小重畫字。
const SIDE = typeof matchMedia === "function" ? matchMedia("(min-width:1600px)") : null;
function plotBox() {
  const over = document.querySelector("#rs-pane .uplot .u-over");
  if (over) return over.getBoundingClientRect();
  const lines = [...document.querySelectorAll("#rs-pane svg.rs-stems .rs-grid-line")].map((line) => line.getBoundingClientRect());
  if (!lines.length) return null;
  const top = Math.min(...lines.map((box) => box.top));
  return {top, height: Math.max(...lines.map((box) => box.bottom)) - top};
}
function alignPictures() {
  const pictures = [byId("result-room"), byId("result-view-plan"), byId("result-view-side")];
  for (const picture of pictures) for (const name of ["margin-top", "height", "max-height"]) picture.style.removeProperty(name);
  const beside = SIDE?.matches && first.tab !== "overview" && first.tab !== "build";
  const shown = pictures.find((picture) => !picture.hasAttribute("hidden")), plot = beside ? plotBox() : null;
  const frame = shown?.viewBox?.baseVal;
  if (!shown || !plot || plot.height < 40 || !frame?.width || !frame.height) return;
  let inner;
  try { inner = shown.getBBox(); } catch { return; }
  if (!inner.width || !inner.height) return;
  // SVG 等比縮放看的是整個 viewBox：寬度放不下時比例照 viewBox 的寬算，房間比畫圖區矮，就跟畫圖區頂端對齊（引導小、靠上）。
  const scale = Math.min(plot.height / inner.height, shown.clientWidth / frame.width);
  const top = shown.getBoundingClientRect().top;
  shown.style.height = `${frame.height * scale}px`;
  shown.style.maxHeight = "none";
  shown.style.marginTop = `${plot.top - (inner.y - frame.y) * scale - top}px`;
}
// 頻響圖（uPlot）的畫圖區要到下一格畫面才量得到大小，所以排到下一格畫面再對；連叫幾次只對一次。
let fitting = 0;
function fitPictures() {
  if (fitting) return;
  const later = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (run) => setTimeout(run, 0);
  fitting = later(() => {
    fitting = 0;
    alignPictures();
    if (first.view3 !== "3d") { drawFlatViews(); alignPictures(); drawFlatViews(); }
  });
}
SIDE?.addEventListener?.("change", () => resizeCharts());

// results.js 讀到結果時叫（view）；zone_result.js 每次讀到分區附表時叫（zones）。
window.drawFirstLayer = (view) => {
  first.view = view;
  pickedChoice = null;
  drawChoices();
  drawChoiceScope();
  fallBackWithoutBuild();
  drawOverview(); drawFigures(); drawPieces(); drawUnsure(); drawBuild(); drawRoom(); drawPane();
  drawBaseline();
  loadBaseline();
  syncTabVisibility();
  showView(first.view3);
};
// 原牆開不了、或附表重讀不到時叫：之前那句「還在算」不算數了，第一句跟著重寫，不跟下面的原因打架（#2166）。
window.drawFirstLayerBaseline = () => {
  if (first.zones?.verdict?.waiting) first.zones = {...first.zones, verdict: null};
  if (first.view) { byId("result-headline").textContent = headline(); drawBaseline(); drawPieces(); }
};
window.drawFirstLayerZones = (zones) => {
  const baselineId = zones.state === "done" ? zones.baseline_run_id : null;
  if (first.baselineFor && first.baselineFor !== baselineId) {
    first.baseline = null;
    first.baselineFor = null;
  }
  if (baselineId && zones.baseline_preview) {
    first.baseline = zones.baseline_preview;
    first.baselineFor = baselineId;
    first.baselineError = "";
  }
  const advised = first.zones?.verdict?.recommend ?? null;
  first.zones = zones;
  if (!first.view) return;
  const shown = first.tab;
  fallBackWithoutBuild();
  if ((zones.verdict?.recommend ?? null) !== advised) drawChoices();
  drawOverview(); drawFigures(); drawPieces(); drawBuild(); drawRoom(); drawBaseline(); loadBaseline();
  if (first.tab !== shown || zones.baseline_preview) drawPane();  // 有新的原牆曲線才重畫，避免洗掉正在看的圖
  syncTabVisibility();
};
window.addEventListener("DOMContentLoaded", () => {
  showMore(remembered(MORE_KEY, "closed") === "open");
  const tab = remembered(TAB_KEY, "overview");
  first.tab = TABS.includes(tab) ? tab : "overview";
  const view = remembered(VIEW_KEY, "3d");
  first.view3 = VIEWS.includes(view) ? view : "3d";
  for (const button of document.querySelectorAll("#result-tabs [data-tab]"))
    button.onclick = () => selectTab(button.dataset.tab);
  for (const button of document.querySelectorAll("#room-views [data-view]"))
    button.onclick = () => showView(button.dataset.view);
  bindJump();
  byId("result-opened").onclick = () => pickChoice(null);
  for (const id of ["result-overlay", "result-split", "result-bands"]) byId(id).onchange = drawPane;
  const controls = byId("result-response-controls");
  smoothingPicker = smoothingControl(() => { if (first.view) drawPane(); });
  controls.append(smoothingPicker);
  const ranges = controls.querySelectorAll("[data-range]");
  for (const button of ranges) {
    button.onclick = () => {
      responseRange = button.dataset.range;
      for (const other of ranges)
        other.setAttribute("aria-pressed", String(other === button));
      drawPane();
    };
  }
  byId("result-more-close").onclick = () => { showMore(false); byId("result-first").scrollIntoView({block: "start"}); };
  byId("build-more").onclick = () => goMore("zone-result");
  byId("export-build").onclick = exportBuild;
  dragRoom(byId("result-room"));
});
})();
