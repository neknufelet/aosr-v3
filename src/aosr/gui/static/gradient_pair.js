"use strict";
// 同一次按下去的兩份（#2081）：並排顯示起點、進度、分數，各自停止、接著跑、完整重算；跟「同樣的跑過了」那一塊；
// 紀錄怎麼分組（#2110，arrangeRecords，只算不畫，考卷直接拿來核）。
// 哪兩份算同一次、開不開得了都由伺服器給（job.group、start_from、not_opened，預覽的 actions），這裡照實排。
// 共用 gradient.js 的 byId、el、say、api、materialShort 等；載入排在它前面，函式要等頁面好了才叫。

// 搜尋本身已經跑完的狀態：兩份都到這裡才比分數。
const SEARCHED = new Set(["searched", "endpoint_running", "endpoint_stopping", "endpoint_stopped", "endpoint_interrupted",
  "endpoint_failed", "endpoint_blocked", "done"]);
const PAIR_BAD = new Set(["failed", "surrogate_refused", "interrupted", "endpoint_failed", "endpoint_interrupted", "endpoint_blocked", "unknown"]);

function groupOf(job) { return job.group || job.job_id; }
function cardOf(job) { return job.plan.request.gpu_index ?? null; }
// 沒指定卡就開的沒有卡號。
function cardText(card) { return card === null ? "卡未指定" : `卡 ${card + 1}`; }
// 同一次的那幾份怎麼排、怎麼叫：各在一張卡上就照卡號排、叫「卡 1」「卡 2」；沒指定卡、或先後開在同一張卡上的照開的順序叫「第 1 份」「第 2 份」。
function onOwnCards(members) {
  const cards = [...members.map(cardOf), ...(members.length === 1 && members[0].not_opened ? [members[0].not_opened.card ?? null] : [])];
  return !cards.includes(null) && new Set(cards).size === cards.length;
}
function inOrder(members) {
  const own = onOwnCards(members);
  return [...members].sort((a, b) => (own ? cardOf(a) - cardOf(b) : 0) || a.created_at - b.created_at);
}
function runName(job, members) {
  return onOwnCards(members) ? cardText(cardOf(job)) : `第 ${inOrder(members).findIndex((one) => one.job_id === job.job_id) + 1} 份`;
}
function missingName(missing, other) { return onOwnCards([other]) ? cardText(missing.card) : "第 2 份"; }
// 這一份用哪個算；用顯卡、沒指定哪一張的只說顯卡。
function whereText(job) { return job.plan.request.device === "cpu" ? "處理器" : cardOf(job) === null ? "顯卡" : cardText(cardOf(job)); }

// 這一跑所在的那一次：兩份、或一份加上沒開起來的那一份；只有自己一份時是空的（畫面照舊）。
// 看著的那一份查明沒開起來、從清單收掉了，照樣找得到同一次。
const groupSeen = new Map();
function pairOf(jobId) {
  for (const job of knownJobs) groupSeen.set(job.job_id, groupOf(job));
  const chosen = knownJobs.find((job) => job.job_id === jobId) || knownJobs.find((job) => groupOf(job) === groupSeen.get(jobId));
  if (!chosen) return [];
  const members = inOrder(knownJobs.filter((job) => groupOf(job) === groupOf(chosen)));
  return members.length > 1 || chosen.not_opened ? members : [];
}

function namesText(names) {
  const found = [...new Set(names)];
  if (found.length === 1) return found[0];
  return found.length <= 3 ? `${found.join("、")}（各區不同）` : `${found.length} 種材料（各區不同）`;
}

function startFromText(from) { return namesText(Object.values(from || {}).map(brief)); }
// 每一面從哪種材料開始；舊紀錄算不出來的照講。
function startLine(from) { return Object.keys(from || {}).length ? `從 ${startFromText(from)} 開始` : "起點未記錄"; }
// 會開的那幾份：「卡 1 從 48K 玻璃棉、卡 2 從 24K 玻璃棉 開始」；沒有卡號的不寫卡。
function runsLine(runs) { return `${runs.map((run) => `${run.card ? `${run.card} ` : ""}從 ${startFromText(run.start_from)}`).join("、")} 開始`; }

// 給人看的分數：伺服器給了就照它（跑完的是結果檔裡的最終分數，讀不到就是沒有）；一張卡的電腦沒有那一格，照舊用進度裡的。
function lastValue(job) {
  const value = job.score ? job.score.value : job.progress ? job.progress.last_value : null;
  return Number.isFinite(value) ? value : null;
}

// 04 總分、原牆的 04 總分、搜尋自己的分數，都由伺服器給；沒有的不猜。
function scoresOf(job) {
  const given = pageJobs.get(job.job_id)?.scores || {}, search = given.search ?? lastValue(job);
  return {total: given.stage_four ?? null, original: given.original ?? null, search: search ?? null};
}
function versusWall({total, original}) {
  if (total === null || original === null) return null;
  const gap = original - total, shown = Math.abs(gap).toFixed(2);
  return shown === "0.00" ? "跟原牆差不多" : `比原牆${gap > 0 ? "好" : "差"} ${shown}`;
}

// 哪一份較好由伺服器照正式 04 判（gradient_carry.py 的 comparison，自動接著做也用它），搜尋分數不參與；沒分出高下就沒有。
const PAIR_WAITS = "兩份都算完 04，才比哪份好。";
const VERDICT_WORDS = {
  decided: "用 04 總分比，搜尋分數只供參考。",
  tied: "兩份的 04 總分一樣。",
  same_spec: "兩份挑出同一套材料，結果一樣。",
  incomplete: PAIR_WAITS,
  stopped: "有一份停了，先不比哪份好。",
  failed: "有一份沒算成，先不比哪份好。",
  not_comparable: "兩份的計算條件不同，不能比。",
  unranked: "兩份都沒過 04 的底線，不比哪份好。",
};
function comparisonOf(members) { return members.length < 2 ? null : pageJobs.get(members[0].job_id)?.comparison ?? null; }
function betterOf(members) { return comparisonOf(members)?.winner ?? null; }
function verdictWords(members) {
  const found = comparisonOf(members);
  if (!found) return "";
  const totals = members.map((job) => scoresOf(job).total), close = found.state === "decided" && totals.every((value) => value !== null)
    && Math.max(...totals).toFixed(2) === Math.min(...totals).toFixed(2);
  return `${close ? "兩份差不到 0.01。" : ""}${VERDICT_WORDS[found.state] || "這一刻比不出哪份好。"}`;
}
function pairState(job) { return {done: "04 算好了", endpoint_running: "正在算 04"}[job.state] || plainWords(job.state_text); }

function ranFor(job) {
  const step = job.steps[job.steps.length - 1];
  const seconds = step && Number.isFinite(step.finished_at) ? step.finished_at - step.launched_at : job.elapsed_s;
  return Number.isFinite(seconds) ? `跑了 ${window.durationWords(Math.max(0, Math.round(seconds)))}` : null;
}

function pairCard(job, better, name) {
  // 這一份自己讀不到（不管現在看的是哪一份）：清單上的舊狀態不能拿來按，跟頁底、jobAction 同一個讀取結果。
  const lost = jobLost(job.job_id), actions = lost ? {} : job.actions;
  const rounds = job.progress && Number.isFinite(job.progress.rounds_done) ? `做完 ${job.progress.rounds_done} 輪` : null;
  const button = (id, text, shown, action, css) => shown
    ? el("button", {type: "button", class: css, "data-action": id, text, on: {click: action}}) : null;
  const scores = scoresOf(job), wall = versusWall(scores);
  return el("div", {class: "pair-card" + (better === job.job_id ? " better" : ""), "data-job": job.job_id},
    el("h3", {text: name}),
    el("p", {class: "pair-score"}, el("span", {text: "04 總分 "}), el("b", {text: scores.total === null ? "還沒有" : scores.total.toFixed(2)}),
      better === job.job_id ? el("span", {class: "pair-better", text: "較好（總分較低）"}) : null),
    el("p", {class: "pair-wall", text: wall || ""}),
    el("p", {class: "pair-search", text: scores.search === null ? "" : `搜尋分數 ${scores.search.toFixed(2)}`}),
    el("p", {class: "pair-from", text: startLine(job.start_from)}),
    el("p", {class: "pair-state" + (!lost && PAIR_BAD.has(job.state) ? " bad-word" : ""), text: lost ? "這一刻讀不到" : pairState(job)}),
    el("p", {class: "pair-progress", text: [rounds, ranFor(job)].filter(Boolean).join(" · ")}),
    ...(lost ? [] : job.search_now?.lines || []).map((text) => el("p", {class: "pair-progress pair-now", text})),
    el("p", {class: "actions"},
      button("stop", "停止", actions.stop, () => pairAction(job.job_id, "stop"), "danger"),
      button("resume", "接著跑", actions.resume, () => pairAction(job.job_id, "resume"), null),
      button("endpoint", "計算完整數據", actions.endpoint, () => pairAction(job.job_id, "endpoint"), null),
      button("open", "看細節", true, () => openDetail(job.job_id), "quiet")));
}

// 細節在右欄同一塊的下面，按了捲過去。
function openDetail(jobId) {
  if (jobId !== selectedJob) selectJob(jobId);
  byId("job-block").scrollIntoView({block: "start"});
}

// 沒真的開始的那一份：開不起來、或還沒送出網頁就中斷。另一份還在跑、或跑完了，再按一次才補得進同一次。
function missingText(missing) { return missing.job_id ? "還沒送出" : "沒開起來"; }

function missingCard(missing, other) {
  const running = ["checking", "searching", "stopping"].includes(other.state);
  return el("div", {class: "pair-card missing", "data-job": `missing:${other.job_id}`},
    el("h3", {text: missingName(missing, other)}),
    el("p", {class: "pair-from", text: startLine(missing.start_from)}),
    el("p", {class: "pair-state bad-word", text: missingText(missing) + (running ? "，另一份照跑" : "")}),
    running || SEARCHED.has(other.state) ? el("p", {class: "hint", text: "按「另開一次最佳化材料…」再開始，可以補開這一份。"}) : null,
    el("details", {}, el("summary", {text: "原因"}), el("pre", {text: missing.detail})));
}

// 並排那一塊每 5 秒整塊重畫：先記住焦點在哪一份的哪一顆，畫好放回去。按鈕已經不該出現時落在同一份的「看細節」，不跳到別份。
let heldSpot = null;  // 送出動作時按鈕會先停用、焦點就掉了，所以先記著
function spotOn(job, action) {
  return {job, action, others: [...byId("pair-cards").children].map((card) => card.dataset.job).filter((id) => id !== job)};
}
function pairSpot() {
  const at = document.activeElement;
  const card = at && at.closest("#pair-cards .pair-card");
  if (card) return spotOn(card.dataset.job, at.dataset.action || (at.tagName === "SUMMARY" ? "reason" : "open"));
  return !at || at === document.body ? heldSpot : null;  // 人已經移到別處：不搶回來
}

function restoreSpot(spot) {
  if (!spot) return;
  const cards = [...byId("pair-cards").children];
  // 沒開起來跟補開成的代號不同：不是原本旁邊那一份，就是它。兩份可能同一張卡，不照卡找。
  const card = cards.find((item) => item.dataset.job === spot.job) || cards.find((item) => !spot.others.includes(item.dataset.job));
  if (!card) return;
  const target = card.querySelector(spot.action === "reason" ? "summary" : `button[data-action=${spot.action}]`)
    || card.querySelector("button[data-action=open], summary");
  target.focus({preventScroll: true});
}

function showPair() {
  const members = pairOf(selectedJob || (look.runs ? null : followed()));
  const block = byId("pair-block");
  const changed = block.dataset.group !== (members.length ? groupOf(members[0]) : "");
  block.hidden = !members.length;
  block.dataset.group = members.length ? groupOf(members[0]) : "";
  if (changed) { say("pair-message", ""); heldSpot = null; }  // 換看別的一次：送出時記的焦點作廢
  if (!members.length) { byId("pair-cards").replaceChildren(); byId("pair-verdict").textContent = ""; return; }
  byId("pair-title").textContent = `這一次開了 ${members.length + (members[0].not_opened ? 1 : 0)} 份`;
  const better = betterOf(members);
  byId("pair-verdict").textContent = verdictWords(members);
  const missing = members.length === 1 ? members[0].not_opened : null;
  const spot = pairSpot();
  // 點開看原因的那一格不要被每 5 秒的更新關掉。
  const open = Boolean(byId("pair-cards").querySelector(".missing details[open]"));
  byId("pair-cards").replaceChildren(...members.map((job) => pairCard(job, better, runName(job, members))), ...(missing ? [missingCard(missing, members[0])] : []));
  if (open && missing) byId("pair-cards").querySelector(".missing details").open = true;
  restoreSpot(changed ? null : spot);
}

let pairLine = 0;  // 並排那一行現在寫的是第幾次送出的
async function pairAction(jobId, action, stopFor = "", from = null) {
  if (jobLost(jobId)) { say("pair-message", "這一份還沒讀到，等畫面換好再按", true); showPair(); return; }
  const group = byId("pair-block").dataset.group;
  const here = from ?? (() => byId("pair-block").dataset.group === group);  // 回覆到的時候還看著同一次，才把話寫上去；問過才停的那一趟沿用第一次按的
  const stale = newTurn(jobId), line = ++pairLine, spot = heldSpot = spotOn(jobId, action);
  if (here()) {
    say("pair-message", "送出中…");
    for (const button of byId("pair-cards").querySelectorAll("button[data-action]")) button.disabled = true;
  }
  const reply = await api(`/api/gradient/jobs/${jobId}/${action}${window.finishSteps.agreed(stopFor)}`, {}, "pair-message", here);
  if (reply.body.stop_asks) {  // 會丟掉算到一半的那一段：先問，還沒停（#2137）
    if (here() && line === pairLine) say("pair-message", "");
    showPair();  // 按鈕放回來，焦點也回到那一顆：問完要回得去
    if (heldSpot === spot) heldSpot = null;
    if (here() && !stale() && await window.finishSteps.askStop(reply.body.stop_asks)) await pairAction(jobId, action, reply.body.stop_for, here);
    return;
  }
  if (reply.ok) { ++stateEpoch; ++busyEpoch; }
  const late = !reply.ok && stale();  // 同一份後來又送了一個：這一次沒做成的原因不寫，只收掉自己那句「送出中…」
  if (here() && (!late || line === pairLine)) say("pair-message", late ? "" : reply.ok ? {stop: window.finishSteps.stopSaid(reply.body), resume: "接著跑了。", endpoint: "開始計算完整數據了。"}[action]
    : errorText(reply), !reply.ok);
  await refreshJobs();
  showPair();  // 清單沒讀到時也要把按鈕放回來
  if (heldSpot === spot) heldSpot = null;
  await refreshJob();
}

// 清單那一列：同一次的兩份合成一列，狀態分開寫。
function groupRows(jobs) {
  const groups = new Map();
  for (const job of jobs) groups.set(groupOf(job), [...(groups.get(groupOf(job)) || []), job]);
  return [...groups.values()];
}

// ---- 紀錄分組（#2110） ----
// 五組照這個順序，空的不列；細節還在讀、讀不到的不猜，另外排在最後。
const RECORD_GROUPS = [["wait", "等你收尾"], ["running", "正在跑"], ["stop", "停在半路"], ["done", "已進 04"], ["bad", "沒算成"], ["reading", "讀取中"], ["unread", "這一刻讀不到"]];
// 一份的狀態怎麼寫：照三步收尾那張表（finish_steps.js 的 judge）；停在半路的講還能不能接。
function recordWords(seen) {
  if (seen.kind === "done") return "在 04 結果";
  if (seen.running && seen.note === "正在停。") return `${seen.head}，正在停`;
  if (seen.kind === "stop") return ["resume", "endpoint"].includes(seen.button?.act) ? `${seen.head}，能接著跑` : seen.button?.act === "again" ? `${seen.head}，接不下去了` : seen.head;
  return seen.head;
}
// 一共花了多久：每一步跑的加起來；正在跑的那一步照伺服器給的已經多久。
function spentWords(job) {
  let total = 0, known = false;
  for (const step of job.steps || []) {
    const seconds = Number.isFinite(step.finished_at) ? step.finished_at - step.launched_at : step === job.steps.at(-1) ? job.elapsed_s : null;
    if (Number.isFinite(seconds)) { total += Math.max(0, seconds); known = true; }
  }
  return known ? spentText(total) : "";
}
function spentText(seconds) { return seconds < 60 ? "不到 1 分" : window.durationWords(Math.round(seconds)); }
// found：[{members: 同一次的一份或兩份, seen: 每一份的判定}]。兩份不在同一組時照還要人管的那一份排：等你按 > 正在跑 > 停在半路 > 已進 04 > 沒算成；
// 放進 04 的是另一份時，這一份不算在等人，照放進去的那一份排。
function arrangeRecords(found) {
  const order = RECORD_GROUPS.map(([key]) => key), rows = found.map((group) => {
    const members = inOrder(group.members), seen = members.map((job) => group.seen[group.members.indexOf(job)]);
    const placed = seen.some((one) => one.kind === "done");
    const ranks = seen.map((one) => { const at = order.indexOf(one.kind); return at < 0 ? order.length - 1 : one.kind === "wait" && placed ? order.length : at; });
    const lead = ranks.indexOf(Math.min(...ranks)), missing = members.length === 1 ? members[0].not_opened : null, alone = members.length === 1 && !missing;
    const words = members.map((job, index) => ({text: `${alone ? "" : `${runName(job, members)}：`}${recordWords(seen[index])}`, bad: seen[index].kind === "bad"}));
    if (missing) words.push({text: `${missingName(missing, members[0])}：${missingText(missing)}`, bad: true});
    return {members, lead, key: order[ranks[lead]] || "wait", words, at: members[0].created_at, time: dayWords(members[0].created_at), spent: spentWords(members[lead])};
  }).sort((a, b) => b.at - a.at);
  return RECORD_GROUPS.map(([key, title]) => ({key, title, rows: rows.filter((row) => row.key === key)})).filter((group) => group.rows.length);
}

// ---- 同樣的跑過了 ----

function hideRepeat() { byId("repeat-ask").hidden = true; }

// actions：伺服器給的那幾個選法（要問的那一句、鈕上的字、各會開哪幾份）；按了哪一個才送哪一個。只有一個、又只開一份時不必再寫會開什麼。
function askRerun(actions) {
  const choice = (id, text, css, run) => el("button", {type: "button", id, class: css, text, on: {click: run}});
  const ids = {fresh: "repeat-new", rerun: "repeat-all"}, plain = actions.length === 1 && actions[0].runs.length === 1;
  byId("repeat-ask").replaceChildren(el("p", {text: actions[0].confirm}), ...actions.map((action) => el("p", {class: "actions"},
    choice(ids[action.id], action.label, null, () => start(action)), plain ? choice("repeat-cancel", "不跑了", "quiet", hideRepeat) : el("span", {class: "hint", text: runsLine(action.runs)}))),
    ...(plain ? [] : [el("p", {class: "actions"}, choice("repeat-cancel", "不跑了", "quiet", hideRepeat))]));
  byId("repeat-ask").hidden = false;
  byId("repeat-cancel").focus({preventScroll: true});
}
