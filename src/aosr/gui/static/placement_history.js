"use strict";
(() => {
  const {describe, date, resultUrl, restartUrl, resume} = window.placementProgress;
  const byId = (id) => document.getElementById(id);
  const el = (tag, text = "") => Object.assign(document.createElement(tag), {textContent: text});
  const link = (text, href) => Object.assign(el("a", text), {href, className: "button-link"});
  let loading = false, signature;

  function details(run, progress) {
    const fold = el("details");
    fold.append(el("summary", "詳細"));
    if (Number.isInteger(progress.scored)) {
      fold.append(el("p", `${progress.scored} 題有分數，${progress.skipped} 題放不進去，${progress.excluded} 題排除，${progress.timed_out} 題超時。`));
    }
    for (const step of run.steps || []) {
      const original = [step.error, ...(step.log_tail || [])].filter(Boolean).join("\n");
      if (original) fold.append(el("pre", original));
    }
    if (run.search_id) fold.append(link("全部明細", `/searches/${encodeURIComponent(run.search_id)}`));
    return fold;
  }

  function resumeButton(run, fold) {
    const button = el("button", "接著跑");
    button.type = "button";
    button.onclick = async () => {
      button.disabled = true;
      byId("history-action-message").textContent = "";
      try {
        await resume(run);
        location.href = resultUrl(run);
      } catch (error) {
        byId("history-action-message").textContent = "這次接不起來。稍後可再試，原因放在這筆紀錄的詳細。";
        fold.append(el("pre", error.message));
        button.disabled = false;
      }
    };
    return button;
  }

  function row(run) {
    const progress = run.progress || {}, info = describe(run, progress);
    const tr = el("tr"), identity = el("th"), status = el("td"), best = el("td"), actions = el("td");
    identity.scope = "row";
    identity.append(el("b", run.scheme_id || "未能辨認方案"), el("small", date(run.created_at)));
    tr.dataset.state = info.settled && info.isRunning ? "settled" : run.state;
    const words = [info.heading, info.count, info.reason].filter(Boolean).join(" · ");
    status.append(el("b", words));
    if (Number.isInteger(progress.best_trial)) status.append(el("small", info.verdict));
    best.textContent = Number.isInteger(progress.best_trial)
      ? `第 ${progress.best_trial + 1} 題${Number.isFinite(progress.best_score) ? ` · 扣分 ${progress.best_score.toFixed(3)}` : ""}`
      : "沒有結果";
    const buttons = el("div");
    buttons.className = "placement-run-actions";
    if (info.isRunning || Number.isInteger(progress.best_trial)) {
      buttons.append(link(info.isRunning ? "看進度" : "看結果", resultUrl(run)));
    }
    if (!info.isRunning && run.scheme_id) buttons.append(link("重新開一次", restartUrl(run)));
    const fold = details(run, progress);
    if (!info.isRunning && run.actions?.resume) buttons.append(resumeButton(run, fold));
    actions.append(buttons, fold);
    tr.append(identity, status, best, actions);
    return tr;
  }

  async function refresh() {
    if (loading) return;
    loading = true;
    const status = byId("history-message"), table = byId("history-table");
    try {
      const reply = await fetch("/api/placement-runs", {cache: "no-store"});
      const {runs} = await reply.json();
      if (!reply.ok || !Array.isArray(runs)) throw new Error("沒有紀錄");
      const key = JSON.stringify(runs);
      if (key !== signature) {
        // 開著詳細、正在按按鈕或用鍵盤看紀錄時，等使用者看完再換列。
        if (table.querySelector("details[open], button:disabled") || table.contains(document.activeElement)) return;
        table.tBodies[0].replaceChildren(...runs.sort((a, b) => b.created_at - a.created_at).map(row));
        signature = key;
      }
      table.hidden = !runs.length;
      status.textContent = runs.length ? "" : "還沒有搜過擺位。";
    } catch {
      status.textContent = table.hidden ? "暫時無法載入搜尋紀錄。" : "目前無法更新，仍顯示上次取得的紀錄。";
    } finally {
      loading = false;
    }
  }

  const scheme = new URLSearchParams(location.search).get("scheme") || window.lastSchemeName?.();
  if (scheme) byId("history-start").href = `/search-start?scheme=${encodeURIComponent(scheme)}&restart=`;
  refresh();
  setInterval(refresh, 5000);
})();
