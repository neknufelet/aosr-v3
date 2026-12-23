"use strict";
// 同一次按下去的兩份搜尋（#2081）：並排顯示起點、進度、分數，各自停止、接續、跑終點；跟「同樣的跑過了」那一塊。
// 哪兩份算同一次、開不開得了都由伺服器給（job.group、start_from、not_opened，回覆的 repeat），這裡照實排。
// 共用 gradient.js 的 byId、el、say、api、materialShort 等；載入排在它前面，函式要等頁面好了才叫。

// 搜尋本身已經跑完的狀態：兩份都到這裡才比分數。
const SEARCHED = new Set(["searched", "endpoint_running", "endpoint_stopping", "endpoint_stopped", "endpoint_interrupted",
  "endpoint_failed", "endpoint_blocked", "done"]);
const PAIR_BAD = new Set(["failed", "surrogate_refused", "interrupted", "endpoint_failed", "endpoint_interrupted", "endpoint_blocked", "unknown"]);

function groupOf(job) { return job.group || job.job_id; }
function cardOf(job) { return job.plan.request.gpu_index ?? null; }
// 沒指定卡就開的舊紀錄沒有卡號。
function cardText(card) { return card === null ? "卡未指定" : `卡 ${card + 1}`; }

// 這一跑所在的那一次：兩份、或一份加上沒開起來的那一份；只有自己一份時是空的（畫面照舊）。
// 看著的那一份查明沒開起來、從清單收掉了，照樣找得到同一次。
const groupSeen = new Map();
function pairOf(jobId) {
  for (const job of knownJobs) groupSeen.set(job.job_id, groupOf(job));
  const chosen = knownJobs.find((job) => job.job_id === jobId) || knownJobs.find((job) => groupOf(job) === groupSeen.get(jobId));
  if (!chosen) return [];
  const members = knownJobs.filter((job) => groupOf(job) === groupOf(chosen))
    .sort((a, b) => (cardOf(a) ?? -1) - (cardOf(b) ?? -1) || a.created_at - b.created_at);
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

// 給人看的分數：伺服器給了就照它（跑完的是結果檔裡的最終分數，讀不到就是沒有）；一張卡的電腦沒有那一格，照舊用進度裡的。
function lastValue(job) {
  const value = job.score ? job.score.value : job.progress ? job.progress.last_value : null;
  return Number.isFinite(value) ? value : null;
}

function scoreText(job) {
  const value = lastValue(job);
  return value !== null ? value.toFixed(4) : job.score && job.score.unreadable ? "讀不到結果" : "還沒有";
}

// 兩份都跑完、都讀得到最終分數才標；一樣就兩份都講一樣。
function betterOf(members) {
  if (members.length < 2 || !members.every((job) => SEARCHED.has(job.state) && job.score && job.score.final)) return null;
  const best = Math.min(...members.map(lastValue));
  const winners = members.filter((job) => lastValue(job) === best);
  return winners.length === 1 ? winners[0].job_id : "same";
}

function ranFor(job) {
  const step = job.steps[job.steps.length - 1];
  const seconds = step && Number.isFinite(step.finished_at) ? step.finished_at - step.launched_at : job.elapsed_s;
  return Number.isFinite(seconds) ? `跑了 ${window.durationWords(Math.max(0, Math.round(seconds)))}` : null;
}

function pairCard(job, better) {
  const rounds = job.progress && Number.isFinite(job.progress.rounds_done) ? `做完 ${job.progress.rounds_done} 輪` : null;
  const button = (id, text, shown, action, css) => shown
    ? el("button", {type: "button", class: css, "data-action": id, text, on: {click: action}}) : null;
  return el("div", {class: "pair-card" + (better === job.job_id ? " better" : ""), "data-job": job.job_id},
    el("h3", {text: cardText(cardOf(job))}),
    el("p", {class: "pair-from", text: startLine(job.start_from)}),
    el("p", {class: "pair-state" + (PAIR_BAD.has(job.state) ? " notice" : ""), text: job.state_text}),
    el("p", {class: "pair-progress", text: [rounds, ranFor(job)].filter(Boolean).join(" · ")}),
    el("p", {class: "pair-score"}, el("span", {text: "分數 "}), el("b", {text: scoreText(job)}),
      better === job.job_id ? el("span", {class: "pair-better", text: "較好（分數較低）"}) :
        better === "same" ? el("span", {class: "pair-same", text: "兩份一樣"}) : null),
    el("p", {class: "actions"},
      button("stop", "停止", job.actions.stop, () => pairAction(job.job_id, "stop"), "danger"),
      button("resume", "接續", job.actions.resume, () => pairAction(job.job_id, "resume"), null),
      button("endpoint", "跑終點", job.actions.endpoint, () => pairAction(job.job_id, "endpoint"), null),
      button("open", "看細節", true, () => openDetail(job.job_id), "quiet")));
}

// 細節在同一頁的下面（房間圖與清單之後），按了捲過去。
function openDetail(jobId) {
  if (jobId !== selectedJob) selectJob(jobId);
  byId("job-block").scrollIntoView({block: "start"});
}

// 沒真的開始的那一份：開不起來、或還沒送出網頁就中斷。另一份還在跑、或跑完了，再按一次才補得進同一次。
function missingText(missing) { return missing.job_id ? "還沒送出" : "沒開起來"; }

function missingCard(missing, other) {
  const running = ["checking", "searching", "stopping"].includes(other.state);
  return el("div", {class: "pair-card missing", "data-job": `missing:${other.job_id}`},
    el("h3", {text: cardText(missing.card)}),
    el("p", {class: "pair-from", text: startLine(missing.start_from)}),
    el("p", {class: "pair-state notice", text: missingText(missing) + (running ? "，另一份照跑" : "")}),
    running || SEARCHED.has(other.state) ? el("p", {class: "hint", text: "再按一次「開始挑材料」可以補開這一份。"}) : null,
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
  const members = pairOf(selectedJob);
  const block = byId("pair-block");
  const changed = block.dataset.group !== (members.length ? groupOf(members[0]) : "");
  block.hidden = !members.length;
  block.dataset.group = members.length ? groupOf(members[0]) : "";
  if (changed) { say("pair-message", ""); heldSpot = null; }  // 換看別的一次：送出時記的焦點作廢
  if (!members.length) { byId("pair-cards").replaceChildren(); return; }
  byId("pair-title").textContent = `這一次：${members[0].scheme_id}`;
  const better = betterOf(members);
  const missing = members.length === 1 ? members[0].not_opened : null;
  const spot = pairSpot();
  // 點開看原因的那一格不要被每 5 秒的更新關掉。
  const open = Boolean(byId("pair-cards").querySelector(".missing details[open]"));
  byId("pair-cards").replaceChildren(...members.map((job) => pairCard(job, better)), ...(missing ? [missingCard(missing, members[0])] : []));
  if (open && missing) byId("pair-cards").querySelector(".missing details").open = true;
  restoreSpot(changed ? null : spot);
}

async function pairAction(jobId, action) {
  const group = byId("pair-block").dataset.group;
  const here = () => byId("pair-block").dataset.group === group;  // 回覆到的時候還看著同一次，才把話寫上去
  const spot = heldSpot = spotOn(jobId, action);
  say("pair-message", "送出中…");
  for (const button of byId("pair-cards").querySelectorAll("button[data-action]")) button.disabled = true;
  const reply = await api(`/api/gradient/jobs/${jobId}/${action}`, {}, "pair-message", here);
  if (reply.ok) { ++stateEpoch; ++busyEpoch; }
  if (here()) say("pair-message", reply.ok ? {stop: "已送出停止（下一次求值之前停）。", resume: "接續了。", endpoint: "終點開跑了。"}[action]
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

// ---- 同樣的跑過了 ----

function hideRepeat() { byId("repeat-ask").hidden = true; }

// 每一種選法下面寫它會開哪幾份，按下去時把那幾份帶回去：伺服器這一刻分到的不一樣就不開、照現在的再問一次。
function askRepeat(message, repeat) {
  const runs = repeat.runs || {};
  const will = (listed) => listed && listed.length ? el("span", {class: "hint", text: runsLine(listed)}) : null;
  const choice = (id, text, css, action) => el("button", {type: "button", id, class: css, text, on: {click: action}});
  const done = repeat.done[0];
  const ran = done && knownJobs.find((job) => job.job_id === done.job_id);
  const text = repeat.done.length === 1 && repeat.fresh.length && ran && Object.keys(ran.start_from || {}).length
    ? message.replace("其中一份", `從 ${startFromText(ran.start_from)} 開始的那份`) : message;
  // 沒有一份跑過（按下去那一刻空著的卡變了）：只剩「照這樣開始」。
  const again = choice("repeat-all", done ? "照樣再跑" : "照這樣開始", done ? null : "primary", () => start("all", runs.all));
  // 沒有的選法要先拿掉：空的直接放進去，畫面會印出「null」。
  byId("repeat-ask").replaceChildren(...[el("p", {text: `${text}。`}),
    done && repeat.fresh.length ? el("p", {class: "actions"}, choice("repeat-new", "只跑沒跑過的", "primary", () => start("new", runs.new)), will(runs.new)) : null,
    el("p", {class: "actions"}, again, will(runs.all)), el("p", {class: "actions"},
    done ? choice("repeat-open", "看跑過的", "quiet", () => { hideRepeat(); selectJob(done.job_id); }) : null,
    choice("repeat-cancel", "不跑了", "quiet", hideRepeat))].filter(Boolean));
  byId("repeat-ask").hidden = false;
}
