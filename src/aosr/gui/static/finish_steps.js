/* 三步收尾（#2089）：最佳化材料 → 完整重算 → 放進 04 結果。04 結果、每一頁右上角的房間選單共用；最佳化材料頁之後也掛同一條頁底。
   這一支做四件事：
   - judge：把後端的狀態判成一句話、三步各到哪、右下角那一顆（純函式，考卷整張表逐列比）；
   - 記著伺服器最近一次回的清單與細節（清單由 app_shell.js 每 5 秒問一次，這裡不另外輪詢清單）；
   - 送出：完整重算、接著跑、放進 04、停止。同一跑同時只送一個，回覆就地更新；送出以前問的舊清單晚到就丟掉；
   - 畫：頁底一條、三步小格、選單第一層「這一間」。樣子也住這裡，沒連 home.css 的頁照樣有。
   能不能接著跑、接哪一步一律照後端回的 actions，注定接不起來的原因照 cannot_resume 那一句（#2132），這裡不自己推；讀不到就寫讀不到，不猜。
   接不起來、可是說不定早就算完了的（completion_unknown）不叫人另開一次，也沒有下一步可以按。 */
(() => {
const NAMES = ["1 最佳化材料", "2 計算完整數據", "3 放進 04 結果"];
const WORDS = {todo: "還沒", run: "正在做", done: "好了", wait: "等你按", stop: "停在半路"};
const RECALC = "下一步：計算完整數據", PUT = "下一步：放進 04 結果", KEEP_GOING = "關掉網頁也會繼續。", ON_ITS_OWN = "關掉網頁也會自己做完。";
const WAIT_TURN = "等正在跑的那一次做完，才能接這一次。", ANEW = "另開一次最佳化材料";
const steps = (...states) => states.map((state, index) => ({name: NAMES[index], state, word: WORDS[state]}));
const button = (act, text, disabled = false, href = "") => ({act, text, disabled, href});

// ---- 判定 ----
// 第 2 步伺服器與命令列叫「終點」，畫面上叫「計算完整數據」；整句的排前面，換完才通順。最佳化材料頁也用這一份。
const STEP_WORDS = [["做完了：終點算好、方案已匯出", "完整數據算好了"], ["終點計算中（完整模型重算）", "計算完整數據中"], ["終點計算中", "計算完整數據中"],
  ["完整模型重算", "完整模型"], ["終點停止中", "正在停止計算完整數據"], ["終點已停止", "完整數據算到一半停了"], ["終點的服務", "計算完整數據的服務"],
  ["梯度搜尋終點失敗", "完整數據沒算成"], ["終點失敗", "完整數據沒算成"], ["終點被中斷", "完整數據算到一半停了"], ["終點做完", "完整數據算好"], ["可以重跑終點", "可以再算一次"], ["再重試終點", "再算一次"], ["重跑終點", "再算一次完整數據"],
  ["跑終點", "計算完整數據"], ["終點", "完整數據"]];
function stepWords(text) { return STEP_WORDS.reduce((said, [inside, shown]) => said.replaceAll(inside, shown), String(text ?? "")); }
// 命令列與伺服器的原因換成看得懂的話：拿掉「…失敗：<例外名>：」那一段開頭，內部用詞換成畫面上的用詞。
function plain(text) {
  const said = String(text || "").split("\n").filter(line => line.trim()).at(-1) || "";
  const cut = said.replace(/^.*?失敗：(?:[A-Za-z_][\w.]*：)?/u, "") || said;
  if (/\.json/.test(cut)) return "上次留下的檔案核對不過，不能接著用。";
  return stepWords(cut.replaceAll("替身", "先準備的資料")).trim();
}
function reason(job) {
  const last = job.steps?.at(-1);
  if (job.progress?.state === "failed" && job.progress.message) return plain(job.progress.message);
  if (last?.error) return plain(last.error);
  if (["surrogate_refused", "endpoint_blocked"].includes(job.state)) return plain(job.state_text);
  const line = last?.log_tail?.filter(text => text.includes("失敗：")).at(-1);
  return line ? plain(line) : `${plain(job.state_text)}；原因沒有留下來`;
}
function shape(kind, head, note, list, go, more = {}) {
  return {kind, head, note, steps: list, button: go, bad: false, pending: true, running: false, stop: false, job: null, ...more};
}
const unread = (note = "這一刻讀不到，不代表沒有在算。") =>
  shape("unread", "還沒取得進度", note, null, button("reread", "重新讀取"));
const reading = () => shape("reading", "讀取中…", "", null, null);
function spent(job) {
  const words = window.durationWords?.(job.elapsed_s);
  return `${words ? `已經 ${words}，` : ""}${job.carry ? ON_ITS_OWN : KEEP_GOING}`;
}
// 做完自動接著做（#2114）：開著的那一次才有 job.carry（後端給的，這裡不自己推）。正在接下一步、等另一張卡都算正在做；
// 接下去的是另一份（passed）、沒接下去（held）才輪到人按。還沒做完的、已經放進 04 的照舊判，回 null。
function carried(job, id, detail, known) {
  const now = job.carry?.state, going = (head, list, text, note = ON_ITS_OWN) =>
    shape("running", head, note, list, button("none", text, true), {...id, running: true, stop: Boolean(job.actions?.stop)});
  if (job.state === "searched" && now === "going") return going("正在計算完整數據", steps("done", "run", "todo"), PUT);
  if (job.state === "searched" && now === "waiting") return going("最佳化好了，等另一張卡做完", steps("done", "todo", "todo"), RECALC);
  // 放好了、手上的細節還是之前問的：等它跟上。細節還沒讀到的不算，照樣寫讀取中。
  if (job.state === "done" && !detail?.adopted && (now === "going" || (now === "adopted" && known))) return going("正在放進 04 結果", steps("done", "done", "run"), "看結果");
  return null;
}
// facts：listing（wait 還沒讀到／ok／failed）、job（這一間最近一次最佳化材料）、prepare（這一間正在或剛才先準備資料的那一段）、
// detail 與 detailState（那一跑的細節，只有 done 要看：放進 04 了沒、一般計算到哪）、busy（別的在跑）、
// gone（放進 04 的那一份方案已經不在了）、count（有幾區要最佳化，不知道就不給）。
function judge({listing, job = null, prepare = null, detail = null, detailState = "wait", busy = false, gone = false, count = null}) {
  if (listing === "failed") return unread();
  if (listing !== "ok") return reading();
  if (prepare && (!job || prepare.created_at > job.created_at)) {
    if (prepare.state === "preparing") return shape("running", "正在最佳化材料", `先準備資料，${KEEP_GOING}`, steps("run", "todo", "todo"),
      button("none", RECALC, true), {running: true});
    if (["failed", "interrupted", "stale"].includes(prepare.state)) return shape("bad", "沒算成", plain(prepare.message), steps("stop", "todo", "todo"),
      button("zones", "回去核對分區"), {bad: true});
  }
  if (!job) return shape("none", count === null ? "還沒最佳化過材料" : `${count} 區還沒最佳化過`, KEEP_GOING, steps("todo", "todo", "todo"),
    button("start", "開始最佳化材料"), {pending: false});
  const id = {job: job.job_id}, actions = job.actions || {};
  // 接下一步那一顆：後端給才有；別的在跑時停用、講原因。
  const next = act => button(act, "接著跑", busy);
  // 注定接不起來的那一次：主按鈕是另開一次。只是回到開始前那一頁，別的在跑時也按得到。
  const dead = job.cannot_resume, cannot = (kind, head) => shape(kind, head, dead, steps("stop", "todo", "todo"), button("again", ANEW), {...id, bad: kind === "bad"});
  if (dead && job.completion_unknown) return {...unread(dead), head: "還不確定算完了沒", button: null, ...id};
  const held = job.carry?.state === "held" ? `沒有自動接下去：${plain(job.carry.text)}。` : "";
  const note = text => `${held}${busy ? WAIT_TURN : held ? "" : text}`;
  const broke = (list, act) => shape("bad", "沒算成", busy && actions[act] ? `${reason(job)}　${WAIT_TURN}` : reason(job), list,
    actions[act] ? next(act) : button("zones", "回去核對分區"), {...id, bad: true});
  const onItsOwn = carried(job, id, detail, detailState === "ok");
  if (onItsOwn) return onItsOwn;
  switch (job.state) {
    case "checking": case "searching": case "stopping":
      return shape("running", "正在最佳化材料", job.state === "stopping" ? "正在停。" : spent(job), steps("run", "todo", "todo"),
        button("none", RECALC, true), {...id, running: true, stop: Boolean(actions.stop) && job.state !== "stopping"});
    case "searched":
      return shape("wait", job.carry?.state === "passed" ? "最佳化好了，先留著" : "最佳化好了，還差 2 步", note(job.carry?.state === "passed" ? "自動接著做的是另一份，這一份要按才會接。" : "下一步用最佳化好的材料，把完整的數據算出來。"),
        steps("done", "wait", "todo"), button("endpoint", RECALC, busy || !actions.endpoint), {...id, passed: job.carry?.state === "passed"});
    case "endpoint_running": case "endpoint_stopping":
      return shape("running", "正在計算完整數據", job.state === "endpoint_stopping" ? "正在停。" : spent(job), steps("done", "run", "todo"),
        button("none", PUT, true), {...id, running: true, stop: Boolean(actions.stop) && job.state !== "endpoint_stopping"});
    case "stopped": case "interrupted":
      return dead ? cannot("stop", "最佳化到一半停了") : shape("stop", "最佳化到一半停了", note("前面做的都還在。"), steps("stop", "todo", "todo"),
        actions.resume ? next("resume") : button("zones", "回去核對分區"), id);
    case "endpoint_stopped": case "endpoint_interrupted":
      return shape("stop", "完整數據算到一半停了", note("前面做的都還在。"), steps("done", "stop", "todo"),
        actions.endpoint ? next("endpoint") : button("zones", "回去核對分區"), id);
    case "failed": case "surrogate_refused": return dead ? cannot("bad", "沒算成") : broke(steps("stop", "todo", "todo"), "resume");
    case "endpoint_failed": case "endpoint_blocked": return broke(steps("done", "stop", "todo"), "endpoint");
    case "done": break;
    default: return {...unread(), ...id};
  }
  // 重算好了：放進 04 了沒、那一筆一般計算到哪，細節才有。
  if (detailState === "failed") return {...unread(), ...id};
  if (detailState !== "ok" || !detail) return {...reading(), ...id};
  const put = detail.adopted;
  if (!put) return shape("wait", "完整數據算好了，還差 1 步", held || "放進去就能跟以前的結果比。", steps("done", "done", "wait"), button("adopt", PUT), id);
  const adopted = {...id, scheme: put.scheme_id, run: put.run_id};
  if (put.run_status === "running") return shape("running", "正在整理結果", "快好了。", steps("done", "done", "run"),
    button("none", "看結果", true), {...adopted, running: true});
  if (gone || put.run_status === "done") return shape("done", "都做完了", "結果在 04。", steps("done", "done", "done"),
    gone ? null : button("result", "看結果", false, put.result_url), {...adopted, pending: false});
  if (["failed", "stopped", "interrupted"].includes(put.run_status)) return shape("bad", "沒算成",
    plain(put.run_error) || "整理結果那一步沒做完，到 03 再算一次就好。", steps("done", "done", "stop"),
    button("zones", "回去核對分區"), {...adopted, bad: true});
  return {...unread(), ...id};
}
// 04 頁底：一次只有一顆橘色。讀取失敗 > 待收尾 > 剛做完、清單還沒跟上 > 勾兩份 > 看最新 > 空白。
// finish：judge 的結果；results：結果清單讀到沒；latest：最新一份 {label, when, href}；picks：勾了兩份 {href}；opened：有沒有開著一間。
function resultFoot({finish, results, latest = null, picks = null, opened = true, behind = false}) {
  const foot = (head, note, go, more = {}) => shape("results", head, note, null, go, {pending: false, compareAside: false, ...more});
  if (results === "failed") return foot("還沒取得結果清單", "這一刻讀不到，不代表沒有結果。", button("reread-results", "重新讀取"), {compareAside: Boolean(picks)});
  if (finish.pending) return {...finish, compareAside: Boolean(picks)};
  if (behind && finish.kind === "done") return {...finish, compareAside: Boolean(picks)};
  if (results !== "ok") return foot("讀取中…", "", null);
  if (picks) return foot("勾了 2 份", "再點一下可以取消。", button("compare", "比較這 2 份", false, picks.href));
  if (latest) return foot(`最新一份：${latest.label}`, latest.when, button("latest", "看最新結果", false, latest.href));
  if (!opened) return foot("還沒有開任何方案", "先開一間房。", button("new-room", "開新房間"));
  return foot("先決定貼什麼", "算完就會出現在這裡。", button("zones", "前往 03 材料"));
}

// ---- 記著伺服器最近一次回的 ----
// 號碼：每問一次清單、每送出一次動作各拿一個。清單的號碼比「最後一次動作」小，就是動作之前問的，晚到的丟掉。
let numbers = 0, acted = 0, listing = null, listingState = "wait", misses = 0;
const details = new Map();   // 哪一跑 → {state, data, at, asking}
const sending = new Map(), problems = new Map(), listeners = new Set();
const DETAIL_AGAIN_MS = 30000;  // 重算好、還沒放進 04：別的分頁可能已經放進去了，隔這麼久再問一次（隨手定的）
const ticket = () => ++numbers;
function changed() { for (const tell of listeners) tell(); }
// app_shell.js 每問完一次清單就交來（沒讀到交 null）。讀到過之後漏一次先照舊，連兩次才算讀不到（一次多半是伺服器正忙）。
function listed(data, asked = 0) {
  if (asked < acted) return;
  if (data && Array.isArray(data.jobs)) { listing = data; listingState = "ok"; misses = 0; }
  else if ((misses += 1) >= 2 || listingState !== "ok") listingState = "failed";
  changed();
}
// 同一次開的兩份：這一份接不起來、另一份還有下一步可按（或還在跑）就看那一份，不叫人整次重開。
// 另一份說不定已經算完了（completion_unknown）也先看它。
function partnerOf(job, all) {
  const same = item => item.job_id !== job.job_id && (item.group || item.job_id) === (job.group || job.job_id);
  const open = item => Object.values(item.actions || {}).some(Boolean) || Boolean(item.completion_unknown && !job.completion_unknown);
  return job?.cannot_resume ? all.find(item => same(item) && open(item)) || null : null;
}
// 送接續被擋、伺服器回了接不起來的原因：清單是舊的，照那個回覆把這一份換成現在的樣子。
const refusedWith = (job, {cannot_resume, completion_unknown}) => ({...job, cannot_resume, completion_unknown, actions: {...job.actions, resume: false}});
function factsOf(scheme) {
  const newest = rows => rows.filter(item => item?.scheme_id === scheme).sort((a, b) => b.created_at - a.created_at)[0] || null;
  const last = newest(listing?.jobs || []);
  // 自動接著做的那一次開了兩份時，跟後端說的那一份（正在做的、或接下去的）；沒開自動的照舊看最近一份。
  const lead = last?.carry?.follow ? listing.jobs.find(item => item.job_id === last.carry.follow) || last : last;
  const job = partnerOf(lead, listing?.jobs || []) || lead;
  // 先準備資料：這一間自己的那一段；準備好已經接著開跑的（started）看那一跑就好。
  const builds = (listing?.running_builds || []).map(item => ({...item, state: "preparing"}));
  const prepare = newest([listing?.prepare?.state === "started" ? null : listing?.prepare, ...builds]);
  const kept = job && details.get(job.job_id);
  return {listing: listingState, job, prepare, detail: kept?.data ?? null, detailState: kept?.state ?? "wait",
    busy: Boolean(listing?.busy && listing.busy !== job?.job_id)};
}
// 收下的那一份清單裡的工作：04 判哪些結果算這一間的，跟收尾進度用同一份（漏讀一次時兩邊一起照舊，不會一邊清空）。
const jobs = () => listing?.jobs || [];
// 這一間現在到哪。schemes：現在存著的方案名字（給了才判得出放進 04 的那一份是不是已經刪掉）。
function judged(scheme, {schemes = null, count = null} = {}) {
  const facts = factsOf(scheme), put = facts.detail?.adopted;
  return {facts, seen: judge({...facts, count, gone: Boolean(put && schemes && put.run_status !== "running" && !schemes.includes(put.scheme_id))})};
}
function view(scheme, known = {}) {
  if (!scheme) return shape("none", "還沒有開任何方案", "", null, null, {pending: false});
  const {facts, seen} = judged(scheme, known);
  if (seen.job && facts.job?.state === "done") askDetail(seen.job, false, facts.job.carry?.state === "adopted");
  const busyHere = sending.get(seen.job), problem = facts.job?.cannot_resume ? "" : problems.get(seen.job);  // 接不起來的不說「再按一次」
  return {...seen, of: scheme, created: facts.job?.created_at ?? facts.prepare?.created_at ?? null, sending: Boolean(busyHere),
    note: busyHere ? "送出中…" : problem ? `${problem}　可以再按一次。` : seen.note, trouble: Boolean(problem && !busyHere)};
}
async function read(path, body) {
  let response;
  try {
    response = await fetch(path, body === undefined ? {cache: "no-store"} :
      {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  } catch { throw new Error("連不上本機的網頁伺服器，請確認它還開著"); }
  let data;
  try { data = await response.json(); } catch { throw new Error(`伺服器沒有做成（狀態碼 ${response.status}）`); }
  if (!response.ok) throw Object.assign(new Error(plain(data.error) || `伺服器沒有做成（狀態碼 ${response.status}）`), {reply: data});
  return data;
}
// placed：清單說已經放進 04 了，手上的細節還沒跟上就不用等滿那段時間。
function askDetail(id, force = false, placed = false) {
  const kept = details.get(id) || {state: "wait", data: null, at: 0, asking: false};
  if (kept.asking || sending.has(id)) return false;
  const status = kept.data?.adopted?.run_status, age = Date.now() - kept.at;
  const due = kept.state === "wait" || (status === undefined ? age > (placed ? 1500 : DETAIL_AGAIN_MS) : ["running", "unknown"].includes(status) && age > 1500)
    || (kept.state === "failed" && age > 4000);
  if (!force && !due) return false;
  kept.asking = true; details.set(id, kept);
  const asked = ticket();
  read(`/api/gradient/runs/${encodeURIComponent(id)}/detail`).then(data => ({state: "ok", data}), () => ({state: "failed", data: kept.data}))
    .then(got => {
      // 問的途中送出過動作：這份是動作之前的，丟掉（動作的回覆已經寫進來了）。
      const now = details.get(id);
      if (asked < acted && now !== kept) return;
      details.set(id, {...got, at: Date.now(), asking: false});
      changed();
    });
  return true;
}
// 「切換別間」攤開時看得到的那幾間：重算好的要有細節才知道放進 04 了沒、有沒有整理完。同時最多問兩份，回來一份再問下一份
// （changed 會讓選單重畫、再叫這一支）；細節記在那一跑的代號底下，晚到的蓋不到別間。
function lookInto(schemes) {
  let asking = [...details.values()].filter(kept => kept.asking).length;
  for (const scheme of schemes) {
    if (asking >= 2) return;
    const job = factsOf(scheme).job;
    if (job?.state === "done" && askDetail(job.job_id, false, job.carry?.state === "adopted")) asking += 1;
  }
}
function replaceJob(fresh) {
  if (!listing || !fresh?.job_id) return;
  const running = ["checking", "searching", "stopping", "endpoint_running", "endpoint_stopping"].includes(fresh.state);
  listing = {...listing, jobs: listing.jobs.map(item => item.job_id === fresh.job_id ? fresh : item),
    busy: running ? fresh.job_id : listing.busy === fresh.job_id ? null : listing.busy};
}
// 送出一步。同一跑還在路上就不送第二次（連按、兩個地方各按一次都只有一次）；送成了照回覆就地換，不等下一次輪詢。
// 停止會丟掉算到一半的那一段時（#2137），伺服器先不停、回要問的那一句（stop_asks）；人說停才帶著問的是哪一段（stop_for）再送一次。
// 視窗開著時換了一段，伺服器不認那一聲「停」、照現在的再回一句：再問一次。
// 03、04 的頁底、最佳化材料頁、兩份並排的卡片共用這一個視窗。回真是要停，按「不要停」、Esc 都是不要。
function askStop(text) {
  const box = make("dialog", "zv-dialog"), title = make("h2", "", "現在停止？"), words = make("p", "", text), row = make("div", "zv-dialog-actions");
  const no = make("button", "", "不要停"), yes = make("button", "", "停止");
  box.id = "stop-ask"; title.id = "stop-ask-title"; box.setAttribute("aria-labelledby", title.id);
  no.type = yes.type = "button"; no.id = "stop-no"; yes.id = "stop-yes"; no.autofocus = true;
  no.onclick = () => box.close(); yes.onclick = () => box.close("stop");
  row.append(no, yes); box.append(title, words, row); document.body.append(box);
  return new Promise(resolve => {
    box.onclose = () => { box.remove(); resolve(box.returnValue === "stop"); };
    box.showModal();
  });
}
// 送出停止之後的那一句：正在一次一次算的才說「算完手上這一次」；開跑前核對、兩步之間、計算完整數據都不是。
const stopSaid = job => job?.state === "stopping" && job.folder && job.search_now?.phase !== "prepare" ? "已送出停止，算完手上這一次就停。" : "已送出停止。";
const agreed = stopFor => stopFor ? `?confirmed=${encodeURIComponent(stopFor)}` : "";
async function send(id, act, stopFor = "") {
  if (!id || sending.has(id)) return false;
  sending.set(id, act); problems.delete(id); acted = ticket();
  changed();
  let asks = "";
  try {
    if (act === "adopt") {
      const data = await read(`/api/gradient/runs/${encodeURIComponent(id)}/adopt`, {});
      details.set(id, {state: "ok", data, at: Date.now(), asking: false});
    } else replaceJob(await read(`/api/gradient/jobs/${encodeURIComponent(id)}/${act}${agreed(stopFor)}`, {}));
    return true;
  } catch (error) {
    const job = jobs().find(item => item.job_id === id);
    asks = act === "stop" && error.reply?.stop_asks || "";
    if (asks) askStop(asks).then(yes => yes && send(id, act, error.reply.stop_for));
    else if (job && error.reply?.cannot_resume) replaceJob(refusedWith(job, error.reply));
    else problems.set(id, error.message);
    return false;
  } finally {
    acted = ticket(); sending.delete(id);
    changed();
    refresh();  // 成不成都再問一次：沒成常常是別的分頁先按了
  }
}
// 重新讀取：清單請 app_shell.js 馬上再問一次；讀不到的細節也重問。
async function refresh() {
  for (const [id, kept] of details) if (kept.state === "failed" || kept.data?.adopted?.run_status === "unknown") askDetail(id, true);
  await window.aosrRefreshRunning?.();
}

// ---- 畫 ----
const PATHS = {done: "M2 7.5L5.5 11L12 3.5", wait: "M2 2H12V12H2Z", run: "M2 12L12 2M2 7L7 2M7 12L12 7", stop: "M5 2V12M9 2V12", bad: "M3 3L11 11M11 3L3 11",
  right: "M5 2L10 7L5 12"};
function icon(kind) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), path = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", "0 0 14 14"); svg.setAttribute("aria-hidden", "true"); svg.setAttribute("class", "finish-icon");
  path.setAttribute("d", PATHS[kind]); svg.append(path);
  return svg;
}
function make(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}
function drawSteps(list) {
  const bar = make("div", "finish-steps");
  bar.setAttribute("role", "group"); bar.setAttribute("aria-label", "進度");
  for (const step of list) {
    const cell = make("div"); cell.dataset.state = step.state;
    cell.append(make("b", "", step.name), make("i"), make("span", "", step.word));
    bar.append(cell);
  }
  return bar;
}
// 換一頁：01、03、04 在輸入頁上、而且就是開著的那一份，按頂列那一格（不重新載入）；其餘換網址（先等排著的存檔，app_shell.js 的 aosrGo）。
function goStep(step, scheme) {
  const here = typeof openedId !== "undefined" && location.pathname === "/" && (!scheme || openedId === scheme);
  const tab = here && [...document.querySelectorAll(".app-steps a")].find(link => link.querySelector("b")?.textContent === step);
  if (tab) { tab.click(); return; }
  const query = new URLSearchParams(scheme ? {scheme} : {});
  if (step !== "01") query.set("step", step);
  (window.aosrGo || (href => location.assign(href)))(`/?${query}`);
}
const gradientPage = seen => `/gradient?scheme=${encodeURIComponent(seen.of || "")}${seen.job ? `&job=${encodeURIComponent(seen.job)}` : ""}`;
function press(seen, more = {}) {
  const act = seen.button?.act;
  if (more[act]) return more[act](seen);
  if (["endpoint", "resume", "adopt"].includes(act)) return send(seen.job, act);
  if (act === "reread") return refresh();
  if (act === "zones") return goStep("03", seen.scheme || seen.of);
  if (act === "again") return (window.aosrGo || (href => location.assign(href)))(`/gradient?scheme=${encodeURIComponent(seen.of || "")}&again=1`);
  if (act === "start") return (window.aosrGo || (href => location.assign(href)))(gradientPage(seen));
}
// 頁底一條。內容沒變就不重畫（每 5 秒一次輪詢不動到正在按、正在看的那一顆）；重畫時游標留在原本那一顆。
// more：這一頁自己接的按鈕（例如 04 的「重新讀取」清單）。
function renderFoot(home, seen, more = {}) {
  style();
  home._press = () => press(seen, more);
  const mark = JSON.stringify([seen.head, seen.note, seen.steps, seen.button, seen.bad, seen.stop, seen.sending, seen.trouble, seen.kind, seen.job]);
  if (home._mark === mark) return;
  home._mark = mark;
  const held = home.contains(document.activeElement) ? [...document.activeElement.classList].find(name => /^finish-(go|stop|log)$/.test(name)) : null;
  const foot = make("div", "finish-foot"); foot.dataset.kind = seen.kind;
  const say = make("div", seen.bad ? "finish-say bad" : "finish-say"), head = make("b"), note = make("small", seen.trouble ? "trouble" : "", seen.note);
  say.setAttribute("role", "status");
  if (seen.bad) { const cross = icon("bad"); cross.classList.add("finish-cross"); head.append(cross); }
  head.append(seen.head); note.title = seen.note || "";
  if (seen.stop) {
    const stop = make("button", "finish-link finish-stop", "停止"); stop.type = "button";
    stop.onclick = () => send(seen.job, "stop");
    note.append("　", stop);
  } else if (seen.bad && seen.job) {
    const log = make("a", "finish-link finish-log", "看出錯紀錄"); log.href = gradientPage(seen); log.dataset.keepScheme = "1";
    note.append("　", log);
  }
  say.append(head, note);
  foot.append(say);
  if (seen.steps) foot.append(drawSteps(seen.steps));
  if (seen.button) {
    const {text, disabled, href} = seen.button, go = make(href ? "a" : "button", "finish-go", text);
    if (href) { go.href = href; go.dataset.keepScheme = "1"; }
    else { go.type = "button"; go.disabled = disabled; go.onclick = () => { if (!seen.sending) home._press(); }; }
    if (seen.sending) go.setAttribute("aria-disabled", "true");
    foot.append(go);
  } else foot.append(make("span", "finish-gap"));
  home.replaceChildren(foot);
  if (held) (foot.querySelector(`.${held}`) || foot.querySelector(".finish-go:not(:disabled)"))?.focus({preventScroll: true});
}
// 選單第一層「這一間」：房名、真實進度、三步、一顆直達。直達那一顆不是橘色（橘色只給頁底那一顆）。
// hasResult：這一間已經有結果（沒最佳化過材料、只照牆上貼的算過也算）。
function directOf(seen, hasResult) {
  if (seen.kind === "unread") return {text: "重新讀取", go: refresh};
  if (seen.kind === "reading") return null;
  if (seen.running && seen.kind === "running") return {text: "看進度", href: gradientPage(seen)};
  if (seen.pending) return {text: seen.bad ? "看原因" : "去收尾", go: () => goStep("04", seen.of)};
  if (seen.kind === "done" || hasResult) return {text: "看結果", go: () => goStep("04", seen.of)};
  return {text: "去最佳化材料", go: () => goStep("03", seen.of)};
}
function renderCard(home, seen, {name, hasResult = false, close = () => {}} = {}) {
  style();
  const direct = directOf(seen, hasResult);
  const words = !seen.pending && seen.kind !== "done" && hasResult ? "算過了，結果在 04" : seen.head;
  const mark = JSON.stringify([name, words, seen.bad, seen.steps, direct?.text, direct?.href, seen.kind, seen.job]);
  home._go = () => { close(); direct.go(); };
  if (home._mark === mark) return;
  home._mark = mark;
  const held = home.contains(document.activeElement);
  const title = make("h3", "", "這一間"), me = make("div", "room-me"), who = make("div"), now = make("span", seen.bad ? "bad" : "");
  if (seen.bad) { const cross = icon("bad"); cross.classList.add("finish-cross"); now.append(cross); }
  now.append(words); now.setAttribute("role", "status");
  who.append(make("b", "", name), now); me.append(who);
  if (direct) {
    const go = make(direct.href ? "a" : "button", "room-direct", direct.text);
    go.setAttribute("role", "menuitem");
    if (direct.href) { go.href = direct.href; go.dataset.keepScheme = "1"; } else { go.type = "button"; go.onclick = () => home._go(); }
    go.append(icon("right")); me.append(go);
  }
  home.replaceChildren(title, me);
  if (seen.steps && seen.kind !== "none") home.append(drawSteps(seen.steps));
  if (held) home.querySelector(".room-direct")?.focus({preventScroll: true});
}
// 房間名旁的小方點：正在跑、等你按、停在半路。後端不給接續的不亮（那一次沒有下一步可以按）。
const needsYou = seen => Boolean(seen.running || (seen.pending && !["unread", "reading"].includes(seen.kind) && !["zones", "again"].includes(seen.button?.act)));
// 「等你收尾」「沒算成」這種一句短的（切換別間那一列）：{text, bad}。bad 是紅字。
// running：這一間有一般計算在跑；finished：這一間有沒有算好的結果，null 是結果清單還沒讀到。
// 只有清單、細節、結果都讀到了、真的什麼都沒有，才寫「還沒算過」。
function brief(scheme, {schemes = null, running = false, finished = null} = {}) {
  const {seen, facts} = judged(scheme, {schemes}), said = text => ({text, bad: false});
  const recalculated = facts.job?.state === "done" && Boolean(seen.job);
  if (seen.kind === "bad") return {text: seen.head, bad: true};
  if (seen.kind === "running") return said(seen.run ? seen.head : "正在最佳化材料");
  if (seen.kind === "wait") return said(recalculated ? seen.head : "等你收尾");
  if (seen.kind === "stop") return said("停在半路");
  if (running) return said("正在算");
  if (seen.kind === "reading" && recalculated) return said(seen.head);
  if (finished || seen.kind === "done") return said("算過");
  // 放進 04 的那一份自己也是一列：那一筆沒算完，這一列也寫沒算成，不寫還沒算過。
  if ([...details.values()].some(({data}) => data?.adopted?.scheme_id === scheme && data.adopted.run_status === "failed")) return {text: "沒算成", bad: true};
  if (seen.kind !== "none") return said(seen.head);
  return said(finished === null ? "還沒取得結果" : "還沒算過");
}
// 那一句寫進選單的一格：一樣就不動；沒算成是紅字。before 是前面那幾個字（輸入頁的存檔時間）。
function sayBrief(node, {text, bad}, before = "") {
  if (node.textContent === before + text && Boolean(node.querySelector(".room-bad")) === bad) return;
  style();
  node.replaceChildren(before, bad ? make("span", "room-bad", text) : text);
}

const CSS = `
.app .finish-foot{display:flex;align-items:center;gap:20px;box-sizing:border-box;width:100%;height:76px;padding:0 24px;background:#3a3c41;border-top:1px solid #6b6f76;color:#e4e5e7;white-space:nowrap}
.app .finish-foot *,.app .room-now *{box-sizing:border-box}
.app .finish-say{flex:1;min-width:0}
.app .finish-say b{display:block;font-size:15px;font-weight:600;line-height:1.4;overflow:hidden;text-overflow:ellipsis}
.app .finish-say small{display:block;font-size:12.5px;line-height:1.5;color:#c4c7cb;overflow:hidden;text-overflow:ellipsis}
.app .finish-say.bad b,.app .finish-say small.trouble,.app .room-me span.bad,.app .room-bad{color:#e88f86}
.app .room-none{margin:0;padding:7px 0 9px 22px;border-top:1px solid #6b6f76;color:#c4c7cb;font-size:12.5px}
.app .finish-icon{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:1.6;flex:none}
.app .finish-cross{display:inline-block;vertical-align:-1px;margin-right:7px}
.app .finish-link{display:inline;margin:0;padding:0;border:0;background:none;color:#e4e5e7;font:inherit;text-decoration:underline;text-underline-offset:3px;cursor:pointer}
.app button.finish-link:hover:not(:disabled){box-shadow:none}
.app .finish-steps{display:grid;grid-template-columns:repeat(3,minmax(104px,150px));gap:10px;flex:none}
.app .finish-steps div{font-size:12.5px;line-height:1.4;color:#a3a7ae}
.app .finish-steps b{display:block;font-size:13px;font-weight:600}
.app .finish-steps i{display:block;height:8px;margin:3px 0 2px;border:1px solid #6b6f76}
.app .finish-steps span{color:inherit}
.app .finish-steps div:not([data-state=todo]){color:#c4c7cb}.app .finish-steps div:not([data-state=todo]) b{color:#e4e5e7}
.app .finish-steps [data-state=done] i{background:#c4c7cb;border-color:#c4c7cb}
.app .finish-steps [data-state=run] i{border-color:#e4e5e7;background:repeating-linear-gradient(135deg,#c4c7cb 0 3px,transparent 3px 8px)}
.app .finish-steps [data-state=wait] i{border:2px solid #e4e5e7}
.app .finish-steps [data-state=stop] i{border-color:#e4e5e7;background:linear-gradient(90deg,#c4c7cb 0 45%,transparent 45%)}
.app .finish-foot .finish-go,.app .finish-gap{flex:none;width:208px;height:44px}
.app .finish-foot .finish-go{display:flex;align-items:center;justify-content:center;margin:0;padding:0 6px;border:1.5px solid #f39a5b;border-radius:0;background:#f39a5b;color:#2a2018;font-size:15px;font-weight:700;line-height:1.2;text-decoration:none;cursor:pointer;clip-path:polygon(12px 0,100% 0,100% 100%,0 100%,0 12px)}
.app .finish-foot .finish-go:hover:not(:disabled){box-shadow:none;filter:brightness(1.06)}
.app .finish-foot .finish-go:focus-visible{outline:0;box-shadow:inset 0 0 0 2px #2a2018,inset 0 0 0 4px #f39a5b}
.app .finish-foot .finish-go:disabled{clip-path:none;border-color:#6b6f76;background:none;color:#a3a7ae;font-weight:400;font-size:14px;cursor:not-allowed}
.app .finish-foot .finish-go[aria-disabled=true]{filter:saturate(.4);cursor:progress}
.app .room-now h3{margin:0 0 4px;font-size:12.5px;font-weight:400;color:#a3a7ae}
.app .room-me{display:flex;align-items:center;gap:12px}
.app .room-me>div{flex:1;min-width:0}
.app .room-me b{display:block;overflow:hidden;text-overflow:ellipsis;font-size:16px;font-weight:600;color:#e4e5e7;white-space:nowrap}
.app .room-me span{font-size:13px;color:#c4c7cb}
.app .room-me .room-direct{display:inline-flex;flex:none;align-items:center;gap:8px;width:auto;margin:0;padding:6px 18px;border:1.5px solid #e4e5e7;border-radius:0;background:#e4e5e7;color:#26282b;font-size:14px;font-weight:600;text-decoration:none;white-space:nowrap;cursor:pointer}
.app .room-me .room-direct:hover,.app .room-me .room-direct:focus-visible{background:#fff}
.app .room-me .room-direct .finish-icon{width:11px;height:11px}
.app .room-now .finish-steps{grid-template-columns:repeat(3,1fr);margin-top:10px}
.app .room-dot{display:inline-block;flex:none;width:7px;height:7px;margin-right:7px;background:#f39a5b}
@media (max-width:900px){.app .finish-foot{flex-wrap:wrap;height:auto;min-height:76px;padding:12px 16px;gap:12px;white-space:normal}.app .finish-foot .finish-steps{order:3;width:100%;grid-template-columns:repeat(3,1fr)}}
`;
function style() {
  if (document.getElementById("finish-steps-style")) return;
  const node = document.createElement("style"); node.id = "finish-steps-style"; node.textContent = CSS;
  document.head.append(node);
}
window.finishSteps = {judge, resultFoot, stepWords, view, jobs, brief, sayBrief, lookInto, send, askStop, agreed, stopSaid, press, partnerOf, refusedWith, refresh, listed, ticket, goStep, renderFoot, renderCard, needsYou, icon,
  onChange: tell => { listeners.add(tell); return () => listeners.delete(tell); }, gradientPage, style};
// 沒把這一支寫進網頁的頁由 app_shell.js 叫來：清單可能先回來了，補交一次。
if (window.aosrGradientListing) listed(...window.aosrGradientListing);
})();
