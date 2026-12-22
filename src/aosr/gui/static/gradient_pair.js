"use strict";
// 同一次按下去的兩份搜尋（#2081）：並排顯示起點、進度、分數，各自停止、接續、跑終點；跟「同樣的跑過了」那一塊。
// 哪兩份算同一次、開不開得了都由伺服器給（job.group、start_from、not_opened，回覆的 repeat），這裡照實排。
// 共用 gradient.js 的 byId、el、say、api、materialShort 等；載入排在它前面，函式要等頁面好了才叫。

// 搜尋本身已經跑完的狀態：兩份都到這裡才比分數。
const SEARCHED = new Set(["searched", "endpoint_running", "endpoint_stopping", "endpoint_stopped", "endpoint_interrupted",
  "endpoint_failed", "endpoint_blocked", "done"]);
const PAIR_BAD = new Set(["failed", "surrogate_refused", "interrupted", "endpoint_failed", "endpoint_interrupted", "endpoint_blocked"]);

function groupOf(job) { return job.group || job.job_id; }
function cardOf(job) { return job.plan.request.gpu_index; }

// 這一跑所在的那一次：兩份、或一份加上沒開起來的那一份；只有自己一份時是空的（畫面照舊）。
function pairOf(jobId) {
  const chosen = knownJobs.find((job) => job.job_id === jobId);
  if (!chosen) return [];
  const members = knownJobs.filter((job) => groupOf(job) === groupOf(chosen))
    .sort((a, b) => cardOf(a) - cardOf(b) || a.created_at - b.created_at);
  return members.length > 1 || chosen.not_opened ? members : [];
}

function namesText(names) {
  const found = [...new Set(names)];
  if (found.length === 1) return found[0];
  return found.length <= 3 ? `${found.join("、")}（各區不同）` : `${found.length} 種材料（各區不同）`;
}

function startFromText(from) { return namesText(Object.values(from || {}).map(brief)); }

// 分數用伺服器算好的那一格（換過材料之後的）；沒指定卡的跑沒有那一格，照舊用進度裡的。
function lastValue(job) {
  const value = "score" in job ? job.score : job.progress ? job.progress.last_value : null;
  return Number.isFinite(value) ? value : null;
}

// 兩份都跑完、都有分數才標；一樣就兩份都講一樣。
function betterOf(members) {
  if (members.length < 2 || !members.every((job) => SEARCHED.has(job.state) && lastValue(job) !== null)) return null;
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
  const value = lastValue(job);
  const rounds = job.progress && Number.isFinite(job.progress.rounds_done) ? `做完 ${job.progress.rounds_done} 輪` : null;
  const button = (id, text, shown, action, css) => shown
    ? el("button", {type: "button", class: css, "data-action": id, text, on: {click: action}}) : null;
  return el("div", {class: "pair-card" + (better === job.job_id ? " better" : ""), "data-job": job.job_id},
    el("h3", {text: `卡 ${cardOf(job) + 1}`}),
    el("p", {class: "pair-from", text: `從 ${startFromText(job.start_from)} 開始`}),
    el("p", {class: "pair-state" + (PAIR_BAD.has(job.state) ? " notice" : ""), text: job.state_text}),
    el("p", {class: "pair-progress", text: [rounds, ranFor(job)].filter(Boolean).join(" · ")}),
    el("p", {class: "pair-score"}, el("span", {text: "分數 "}), el("b", {text: value === null ? "還沒有" : value.toFixed(4)}),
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

function missingCard(missing) {
  return el("div", {class: "pair-card missing", "data-job": ""},
    el("h3", {text: `卡 ${missing.card + 1}`}),
    el("p", {class: "pair-from", text: `從 ${startFromText(missing.start_from)} 開始`}),
    el("p", {class: "pair-state notice", text: "沒開起來，另一份照跑"}),
    el("p", {class: "hint", text: "再按一次「開始挑材料」可以補開這一份。"}),
    el("details", {}, el("summary", {text: "原因"}), el("pre", {text: missing.detail})));
}

function showPair() {
  const members = pairOf(selectedJob);
  const block = byId("pair-block");
  const changed = block.dataset.group !== (members.length ? groupOf(members[0]) : "");
  block.hidden = !members.length;
  block.dataset.group = members.length ? groupOf(members[0]) : "";
  if (changed) say("pair-message", "");
  if (!members.length) { byId("pair-cards").replaceChildren(); return; }
  byId("pair-title").textContent = `這一次：${members[0].scheme_id}`;
  const better = betterOf(members);
  const missing = members.length === 1 ? members[0].not_opened : null;
  // 點開看原因的那一格不要被每 5 秒的更新關掉。
  const open = Boolean(byId("pair-cards").querySelector(".missing details[open]"));
  byId("pair-cards").replaceChildren(...members.map((job) => pairCard(job, better)), ...(missing ? [missingCard(missing)] : []));
  if (open && missing) byId("pair-cards").querySelector(".missing details").open = true;
}

async function pairAction(jobId, action) {
  say("pair-message", "送出中…");
  for (const button of byId("pair-cards").querySelectorAll("button[data-action]")) button.disabled = true;
  const reply = await api(`/api/gradient/jobs/${jobId}/${action}`, {}, "pair-message");
  if (reply.ok) { ++stateEpoch; ++busyEpoch; }
  say("pair-message", reply.ok ? {stop: "已送出停止（下一次求值之前停）。", resume: "接續了。", endpoint: "終點開跑了。"}[action]
    : errorText(reply), !reply.ok);
  await refreshJobs();
  showPair();  // 清單沒讀到時也要把按鈕放回來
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

function askRepeat(message, repeat) {
  const choice = (id, text, css, action) => el("button", {type: "button", id, class: css, text, on: {click: action}});
  const done = repeat.done[0];
  const ran = knownJobs.find((job) => job.job_id === done.job_id);
  const text = repeat.done.length === 1 && repeat.fresh.length && ran && ran.start_from
    ? message.replace("其中一份", `從 ${startFromText(ran.start_from)} 開始的那份`) : message;
  byId("repeat-ask").replaceChildren(el("p", {text: `${text}。`}), el("p", {class: "actions"},
    repeat.fresh.length ? choice("repeat-new", "只跑沒跑過的", "primary", () => start("new")) : null,
    choice("repeat-all", "照樣再跑", null, () => start("all")),
    choice("repeat-open", "看跑過的", "quiet", () => { hideRepeat(); selectJob(done.job_id); }),
    choice("repeat-cancel", "不跑了", "quiet", hideRepeat)));
  byId("repeat-ask").hidden = false;
}
