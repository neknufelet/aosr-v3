"use strict";
(() => {
  // Florian 12-14：只用來顯示收斂狀況，搜尋仍照原設定跑。
  const CONVERGENCE_DISPLAY_TRIALS = 30;
  const running = new Set(["starting", "searching", "finishing", "stopping"]);
  const stopped = new Set(["stopped", "interrupted", "paused_time_limit"]);
  const headings = {
    starting: "搜擺位中", searching: "搜擺位中", finishing: "搜擺位中", stopping: "停止中",
    done: "跑完了", concluded: "跑完了", interrupted: "跑到一半停了", stopped: "跑到一半停了",
    paused_time_limit: "跑到一半停了", failed: "失敗了", unavailable: "這份紀錄暫時無法顯示",
  };
  const reasons = {
    stopped: "你按了停止，可以重新開一次", interrupted: "計算意外中斷了", paused_time_limit: "超過當時的計算時間上限",
    failed: "這次計算遇到問題，原因可看詳細",
  };

  function describe(run, progress = {}) {
    const {state} = run;
    const ended = stopped.has(state);
    const heading = headings[state] || headings.unavailable;
    const isRunning = running.has(state);
    const {best_trial: best, streak, finished, budget} = progress;
    const settled = Number.isInteger(best) && streak >= CONVERGENCE_DISPLAY_TRIALS;
    let verdict = "還沒有可比較的分數。";
    if (Number.isInteger(best) && Number.isInteger(streak)) {
      const conclusion = ended ? (settled ? "停之前看起來已收斂" : "停的時候還在變好")
        : isRunning ? (settled ? "看起來收斂了" : "還在變好") : settled ? "收斂了" : "題數可能不夠";
      verdict = `${conclusion}：第 ${best + 1} 題找到最好的一組，之後連續 ${streak} 題沒變好。`;
    }
    const count = Number.isInteger(finished) ? `已算 ${finished}${Number.isInteger(budget) ? `／${budget}` : ""} 題` : "";
    return {heading, isRunning, ended, settled, verdict, count, reason: reasons[state] || ""};
  }

  function date(seconds) {
    return seconds > 0 ? new Intl.DateTimeFormat("zh-TW", {month: "numeric", day: "numeric",
      hour: "2-digit", minute: "2-digit", hour12: false}).format(seconds * 1000) : "";
  }

  function resultUrl(run) {
    const query = new URLSearchParams();
    if (run.scheme_id) query.set("scheme", run.scheme_id);
    if (run.job_id) query.set("run", run.job_id);
    else query.set("saved", run.search_id);
    return `/search-start?${query}`;
  }

  function restartUrl(run) {
    const query = new URLSearchParams();
    if (run.scheme_id) query.set("scheme", run.scheme_id);
    query.set("restart", run.search_id ?? "");
    return `/search-start?${query}`;
  }

  function canResume(run) {
    return run?.state === "interrupted" && run.actions?.resume === true;
  }

  async function resume(run) {
    const reply = await fetch(`/api/search-jobs/${encodeURIComponent(run.job_id)}/resume`, {
      method: "POST", headers: {"content-type": "application/json"}, body: "{}",
    });
    if (!reply.ok) throw new Error((await reply.json()).error || "接著跑沒有啟動");
    return reply.json();
  }

  window.placementProgress = {describe, date, resultUrl, restartUrl, canResume, resume};
})();
