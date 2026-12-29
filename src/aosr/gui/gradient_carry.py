"""第三階段「做完自動接著做」（#2114、#1382）的記號與判斷：最佳化好了接完整重算，重算好了放進 04 結果。

這一支只讀檔、只判斷，網頁用它把狀態寫對；真的接下去的是 :mod:`aosr.gui.gradient_carry_run`，由上一步那個服務做完時自己叫
（``gradient_exec --then``），不靠網頁、也沒有常駐的程式。所以網頁重開不影響接續；機器重開或那個服務被強制結束就停在做完的那一步，
照實寫「中斷了」，由人按下一步。

- ``carry.json`` 在工作資料夾裡就是開著（開跑時寫）；沒有這個檔的（關掉的、舊紀錄）一切照舊。裡面另記沒接下去的原因。
- 同一次的兩份：搜尋都結束了，一份一份把完整的 04 算出來；都算完才照正式判定（:data:`formal_judge`，只看 04 總分，搜尋分數不參與）
  把較好的那一份放進 04，畫面標「較好」用的也是同一個判定（:func:`comparison`）。一份沒算成就放算成的那一份。
- 後來才補開的那一份（一張卡一次一份、或只開沒跑過的）：同一次的另一份早就放進 04 了，它照樣自動算完自己的 04 再比；比較好才放進去，
  不然就留著原來那一份。兩份一起開、人自己先挑了一份放進去的，另一份照舊不再往下接。
- 停止：被停的那一步不接下一步。剛好在兩步之間按停止，記在正要接下去的那一份上（:func:`stop_target`，跟畫面同一個判斷）；
  停掉還在跑的那一份，已經做完、在等它的另一份也記下不接（:func:`hold_waiting`）。接續那一支在開跑鎖裡重讀，看到就不開。
- 舊流程的工作只准看（#2208）：記號照讀，但不替它寫任何一格，也不接下一步。
- 同一步只自動試一次：沒接下去的原因寫好了，另一份的接續就不再替它開；人按了接著跑（:func:`new_round`）才重新算起。
"""
from __future__ import annotations

import json
import logging
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, Protocol

from pydantic import BaseModel, ConfigDict, Field

from aosr.gradient.formal_verdict import FormalCandidate, formal_candidate, formal_verdict
from aosr.gui.gradient_records import GradientJob, job_admitted, refuse_read_only, write_text_atomic
from aosr.gui.systemd_launcher import LaunchFailed

if TYPE_CHECKING:
    from aosr.gui.gradient_jobs import GradientJobs
    from aosr.gui.gradient_launch import Groups

_LOG = logging.getLogger(__name__)
CARRY_FILE: Final = "carry.json"
ADOPTED_FILE: Final = "adopted.json"
STOPPED_TEXT: Final = "你按了停止"
PARTNER_STOPPED_TEXT: Final = "同一次的另一份被停掉了"
LOST_TEXT: Final = "接續的服務中斷了（可能是機器重開過）"
ABNORMAL_TEXT: Final = "這一步沒有正常結束"
GOING_TEXT: Final = "這一步剛做完，正在自動接著做，不用再按；過幾秒看進度"
UNDECIDED_TEXT: Final = "兩份的 04 分不出哪一份比較好，要自己挑一份放進 04"
# ahead：這一步還沒做完、停在這一步，或放進 04 的是另一份；going：正在開下一步；waiting：等同一次的另一份；
# held：沒接下去，原因在 text；adopted：已經放進 04。
State = Literal["ahead", "going", "waiting", "held", "adopted"]


class CarryProblem(BaseModel):
    """第 ``step`` 步做完之後沒接下去的原因；之後又走了新的一步就不算數了。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    step: int = Field(ge=0)
    text: str = Field(min_length=1)


class Carry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    problem: CarryProblem | None = None


class Standing(NamedTuple):
    """這一跑現在接到哪：狀態、沒接下去的原因、這一次現在該看哪一份（說不準是 None）。"""

    state: State
    text: str | None
    follow: str | None


def read_carry(directory: Path) -> Carry | None:
    """沒開就是 None；讀不懂也當沒開（由人按），留記錄。"""
    try:
        return Carry.model_validate_json((directory / CARRY_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        _LOG.warning("自動接著做的記號讀不懂：%s", directory, exc_info=True)
        return None


def write_carry(directory: Path, problem: CarryProblem | None = None) -> None:
    """記下這一份開著自動（或沒接下去的原因）；不准動的工作在寫之前就拒絕。"""
    refuse_read_only(directory, new=True)
    write_text_atomic(directory / CARRY_FILE, Carry(problem=problem).model_dump_json())


def then_arguments(jobs: GradientJobs, job_id: str, index: int) -> tuple[str, ...]:
    """這一步的服務做完之後要叫的那一支；沒開自動就是空的，命令列跟以前逐字相同。"""
    directory = jobs._dir(job_id)
    if read_carry(directory) is None:
        return ()
    settings = () if jobs.settings_path is None else ("--settings", str(jobs.settings_path))
    return ("--then", jobs.python, "-m", "aosr.gui.gradient_carry_run", str(directory), str(index),
            "--engine-commit", jobs.engine_commit, "--capabilities", str(jobs.capabilities), *settings)


# ---- 同一次的兩份 ----

def _card_order(job: GradientJob) -> tuple[int, float]:
    card = job.plan.request.gpu_index
    return (-1 if card is None else card, job.created_at)


class Contender(NamedTuple):
    """拿去比正式 04 的一份。``folder`` 是 04 算好了的那個搜尋資料夾，還沒算好是 None；沒算成、被停掉的各自記著。"""

    name: str
    folder: Path | None
    error: str | None
    stopped: bool


class FormalJudge(Protocol):
    """正式 04 的比較：回 ``state``、``winner`` 與每一份的 ``rows``（形狀照 ``aosr.gradient.formal_verdict.FormalVerdict``）。"""

    def __call__(self, contenders: Sequence[Contender]) -> Mapping[str, object]: ...


def _judge(contenders: Sequence[Contender]) -> Mapping[str, object]:
    """正式判定：讀每一份的兩份 04 報告，只比 04 總分（:func:`aosr.gradient.formal_verdict.formal_verdict`）。"""
    found = [FormalCandidate(one.name, error=one.error, stopped=one.stopped) if one.folder is None
             else formal_candidate(one.folder, one.name) for one in contenders]
    return formal_verdict(found, expected=len(found)).model_dump(mode="json")


# 讀不出來就不比，不拿搜尋分數頂替。
formal_judge: FormalJudge | None = _judge
_JUDGED: dict[tuple[object, ...], Mapping[str, object]] = {}
_MOST_JUDGED: Final = 64  # 記住最近幾次比過的（隨手定的，只省重讀報告檔）


class Comparison(NamedTuple):
    """現在比到哪：``state`` 照正式判定，讀不到是 ``unread``；分出高下才有 ``winner``（工作代號）。
    ``totals``：每一份的（04 總分, 原牆的 04 總分）。"""

    state: str
    winner: str | None
    totals: Mapping[str, tuple[float | None, float | None]]


def _stamps(folder: Path) -> tuple[tuple[str, int, int], ...]:
    return tuple((str(path), info.st_mtime_ns, info.st_size) for path in sorted(folder.rglob("*.json")) for info in (path.stat(),))


def _judged(contenders: Sequence[Contender]) -> Mapping[str, object] | None:
    """檔案沒變就沿用上次的判定；清單每 5 秒問一次，不每次都重讀整份報告。"""
    judge = formal_judge
    if judge is None or all(one.folder is None for one in contenders):
        return None
    try:
        key = (judge, tuple(contenders), tuple(_stamps(one.folder) for one in contenders if one.folder is not None))
        if key not in _JUDGED:
            found = judge(contenders)
            while len(_JUDGED) >= _MOST_JUDGED:
                _JUDGED.pop(next(iter(_JUDGED)))
            _JUDGED[key] = found
        return _JUDGED[key]
    except Exception:  # 報告檔壞了、正在換檔：不比，不讓整張清單跟著壞
        _LOG.warning("正式 04 的比較讀不出來", exc_info=True)
        return None


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _totals(verdict: Mapping[str, object]) -> dict[str, tuple[float | None, float | None]]:
    rows = verdict.get("rows")
    found: dict[str, tuple[float | None, float | None]] = {}
    for row in rows if isinstance(rows, list | tuple) else ():
        if isinstance(row, Mapping):
            scores = row.get("scores")
            found[str(row.get("name"))] = (_number(scores.get("total")) if isinstance(scores, Mapping) else None, _number(row.get("original_total")))
    return found


def comparison(jobs: GradientJobs, members: Sequence[GradientJob], states: Mapping[str, str]) -> Comparison:
    """這幾份（一份也可以，只拿它的 04 總分）現在比到哪。還沒全部算完、有停掉的、沒算成的，都不會有較好的那一份。"""
    contenders = [Contender(one.job_id, jobs.folder(one) if states[one.job_id] == "done" else None,
                            states[one.job_id] if states[one.job_id] in _FAILED_STATES else None, states[one.job_id] in _STOPPED_STATES)
                  for one in members]
    verdict = _judged(contenders)
    if verdict is not None:
        winner = verdict.get("winner")
        return Comparison(str(verdict.get("state")), winner if isinstance(winner, str) else None, _totals(verdict))
    waiting = ("stopped" if any(one.stopped for one in contenders) else "failed" if any(one.error for one in contenders)
               else "incomplete" if any(one.folder is None for one in contenders) else "unread")
    return Comparison(waiting, None, {})


_FAILED_STATES: Final = frozenset(("failed", "surrogate_refused", "endpoint_failed", "endpoint_blocked"))
_STOPPED_STATES: Final = frozenset(("stopped", "stopping", "interrupted", "endpoint_stopped", "endpoint_stopping", "endpoint_interrupted"))


def chosen_of(jobs: GradientJobs, members: Sequence[GradientJob], states: Mapping[str, str]) -> GradientJob | None:
    """04 都算完之後放哪一份：正式判定較好的；總分一樣或挑出同一套材料就留著已經在 04 的、
    都還沒放就放最近開的；只有一份算成就是那一份。分不出來是 None。"""
    done = [one for one in members if states[one.job_id] == "done"]
    if len(done) < 2:
        return done[0] if done else None
    found = comparison(jobs, done, states)
    if found.state in ("tied", "same_spec"):
        return max(done, key=lambda one: (_adopted(jobs, one), one.created_at))
    return next((one for one in done if one.job_id == found.winner), None)


def carried_members(jobs: GradientJobs, job: GradientJob, groups: Groups) -> list[GradientJob]:
    """同一次裡開著自動的那幾份（含自己），照卡的順序；沒真的開始的不算。"""
    alive = groups.alive.get(job.group) or [job]
    return sorted((one for one in alive if one.steps and (one.job_id == job.job_id or read_carry(jobs._dir(one.job_id)) is not None)),
                  key=_card_order)


def ended_well(jobs: GradientJobs, job: GradientJob) -> bool:
    """最後一步正常結束（離開碼 0）、也沒有人按過停止：只有這樣才准自動開下一步。"""
    record = jobs._exit(job.job_id, len(job.steps) - 1) if job.steps else None
    return record is not None and record.exit_code == 0 and not job.steps[-1].stop_requested


def _problem(jobs: GradientJobs, job: GradientJob) -> CarryProblem | None:
    """最後一步做完之後記下的「沒接下去」；較早那幾步的不算。"""
    carry = read_carry(jobs._dir(job.job_id))
    return carry.problem if carry is not None and carry.problem is not None and carry.problem.step == len(job.steps) - 1 else None


def still_wanted(jobs: GradientJobs, job: GradientJob, members: Sequence[GradientJob] = ()) -> bool:
    """這一份還准不准自動接：上一步正常結束、沒人按停止、這一步也還沒試過或取消。拿著開跑鎖讀才算數。
    ``members``：同一次的那幾份；還停在搜尋那一步的試過沒接成，一樣算試過。"""
    return ended_well(jobs, job) and all(_problem(jobs, one) is None for one in (job, *_searches(members)))


def _searches(members: Sequence[GradientJob]) -> list[GradientJob]:
    """還停在搜尋那一步、沒往下走的那幾份。"""
    return [one for one in members if one.steps[-1].kind != "endpoint"]


def is_running(jobs: GradientJobs, job: GradientJob) -> bool:
    return bool(job.steps) and jobs._step_state(job, len(job.steps) - 1)[0] == "running"


def member_states(jobs: GradientJobs, members: Sequence[GradientJob]) -> dict[str, str]:
    return {job.job_id: jobs._state(job, jobs.folder(job), probe=False) for job in members}


def chain_alive(jobs: GradientJobs, members: Sequence[GradientJob]) -> bool:
    """有沒有哪一份的步驟做完了、服務還在：接續那一支就在那個服務裡。"""
    return any(jobs._exit(job.job_id, len(job.steps) - 1) is not None and jobs.launcher.is_active(job.steps[-1].unit) for job in members)


class NextStep(NamedTuple):
    """正要自動接的那一步：哪一份、算完整的 04 還是放進 04。"""

    job: GradientJob
    kind: Literal["endpoint", "adopt"]


def _adopted(jobs: GradientJobs, job: GradientJob) -> bool:
    return (jobs._dir(job.job_id) / ADOPTED_FILE).is_file()


def _placed(jobs: GradientJobs, members: Sequence[GradientJob]) -> GradientJob | None:
    """這一次已經放進 04、之後也沒有再補開別份的那一份；補開過就回 None，新的那一份照樣往下接。"""
    placed = [one for one in members if _adopted(jobs, one)]
    if not placed or any(one.created_at > _adopted_at(jobs, placed[0]) for one in members if one not in placed):
        return None
    return placed[0]


def _adopted_at(jobs: GradientJobs, job: GradientJob) -> float:
    """什麼時候放進 04 的；讀不到就當成最晚，不再自動往下接。"""
    try:
        found = json.loads((jobs._dir(job.job_id) / ADOPTED_FILE).read_text(encoding="utf-8"))
        return float(found["created_at"])
    except (OSError, ValueError, TypeError, KeyError):
        return math.inf


def next_step(jobs: GradientJobs, members: Sequence[GradientJob], states: Mapping[str, str]) -> NextStep | None:
    """同一次的都沒在跑時接哪一步：搜尋做完的先一份一份算 04（整台一次一件，照卡的順序），都算完才挑一份放進 04。
    還有一份在跑、已經有一份放進 04（之後沒再補開別份）、較好的那一份早就在 04、那一步試過或取消過，都是 None。"""
    if any(is_running(jobs, one) for one in members) or _placed(jobs, members) is not None:
        return None
    left = [one for one in members if states[one.job_id] == "searched" and ended_well(jobs, one)]
    if left:
        return NextStep(left[0], "endpoint") if still_wanted(jobs, left[0], members) else None
    chosen = chosen_of(jobs, members, states)
    return NextStep(chosen, "adopt") if chosen is not None and not _adopted(jobs, chosen) and still_wanted(jobs, chosen) else None


def _going(jobs: GradientJobs, members: Sequence[GradientJob], states: Mapping[str, str]) -> NextStep | None:
    """做完的那一步的服務還在，正要接的那一步；由最後結束的那一份的服務來做，被停掉的那一份不接。"""
    alive = chain_alive(jobs, [one for one in members if not one.steps[-1].stop_requested])
    return next_step(jobs, members, states) if alive else None


# ---- 停止與接著跑（呼叫端拿著開跑鎖） ----

def stop_target(jobs: GradientJobs, job: GradientJob, groups: Groups) -> GradientJob | None:
    """沒有在算的這一份按了停止，要記在哪一份：同一次正要接下去的那一份（可能是另一份的服務在替它接），
    或這一份自己剛做完、服務還在。都不是就是 None，沒有東西可以停。"""
    directory = jobs._dir(job.job_id)
    if read_carry(directory) is None or not job.steps:
        return None
    members = carried_members(jobs, job, groups)
    following = _going(jobs, members, member_states(jobs, members))
    if following is not None:
        return following.job
    return job if between_steps(jobs, job) and not (directory / ADOPTED_FILE).is_file() else None


def _others(jobs: GradientJobs, job: GradientJob, groups: Groups) -> list[GradientJob]:
    """同一次裡還沒放進 04 的另外那幾份；這一份沒開自動就沒有。"""
    if read_carry(jobs._dir(job.job_id)) is None:
        return []
    return [one for one in carried_members(jobs, job, groups)
            if one.job_id != job.job_id and job_admitted(jobs._dir(one.job_id)) and not _adopted(jobs, one)]


def hold_waiting(jobs: GradientJobs, stopped: GradientJob, groups: Groups) -> None:
    """停掉這一份：已經做完、在等它的另一份這次也不接。還在算的那一份不記，它自己好好做完照樣接下去。"""
    for one in _others(jobs, stopped, groups):
        if still_wanted(jobs, one):
            write_carry(jobs._dir(one.job_id), CarryProblem(step=len(one.steps) - 1, text=PARTNER_STOPPED_TEXT))


def new_round(jobs: GradientJobs, resumed: GradientJob, groups: Groups) -> None:
    """這一份又跑起來了（接著跑、再算一次 04）：這一次又要等兩份都算完再選，先前記下的「不接」不再擋。"""
    for one in _others(jobs, resumed, groups):
        write_carry(jobs._dir(one.job_id))


# ---- 畫面 ----

def _held(jobs: GradientJobs, job: GradientJob, members: Sequence[GradientJob], states: Mapping[str, str]) -> str:
    problem = _problem(jobs, job)
    if problem is not None:
        return problem.text
    if job.steps[-1].stop_requested:
        return STOPPED_TEXT
    if not ended_well(jobs, job):
        return ABNORMAL_TEXT
    others = [one for one in members if one.job_id != job.job_id]
    if any(one.steps[-1].stop_requested for one in others):
        return PARTNER_STOPPED_TEXT
    if (found := next((found for one in others if (found := _problem(jobs, one)) is not None), None)) is not None:
        return found.text
    done = [one for one in members if states[one.job_id] == "done"]
    return UNDECIDED_TEXT if len(done) > 1 and chosen_of(jobs, members, states) is None else LOST_TEXT


def standing(jobs: GradientJobs, job: GradientJob, state: str, groups: Groups) -> Standing | None:
    """這一跑自動接到哪；沒開自動是 None。查不到服務在不在就丟錯，由叫的那一邊決定怎麼講。"""
    directory = jobs._dir(job.job_id)
    if read_carry(directory) is None or not job.steps:
        return None
    members = carried_members(jobs, job, groups)
    states = member_states(jobs, members)
    running = next((one for one in members if is_running(jobs, one)), None)
    step, chosen = _going(jobs, members, states), chosen_of(jobs, members, states)
    placed = _placed(jobs, members)
    if placed is None and running is None and step is None and chosen is not None and _adopted(jobs, chosen):
        placed = chosen  # 補開的那一份算完、比輸了：放進 04 的還是原來那一份
    follow = running or placed or (None if step is None else step.job) or chosen or next(
        (one for kind in ("done", "searched") for one in members if states[one.job_id] == kind), None)
    seen = None if follow is None else follow.job_id
    if state not in ("searched", "done"):
        return Standing("ahead", None, seen)
    if _adopted(jobs, job):
        return Standing("adopted", None, seen)
    if placed is not None:
        return Standing("ahead", None, seen)
    if running is not None and still_wanted(jobs, job):
        return Standing("waiting", None, seen)
    if step is not None:
        return Standing("going" if step.job.job_id == job.job_id else "waiting", None, seen)
    return Standing("held", _held(jobs, job, members, states), seen)


def _said(text: str, state: str, now: Standing) -> str:
    """狀態那一句接上自動接到哪；內部用詞照舊，畫面自己換成白話。"""
    head = "搜尋做完了" if state == "searched" else "做完了：終點算好、方案已匯出"
    if now.state == "going":
        return f"{head}，正在自動{'接著跑終點' if state == 'searched' else '放進 04 結果'}"
    if now.state == "waiting":
        return f"{head}，等同一次的另一份做完"
    return f"{text}（沒有自動接下去：{now.text}）" if now.state == "held" else text


def carry_extras(jobs: GradientJobs, job: GradientJob, state: str, text: str, actions: dict[str, bool],
                 groups: Groups) -> dict[str, object]:
    """工作檢視裡跟自動接著做有關的幾格；沒開自動的一格都不多。"""
    try:
        now = standing(jobs, job, state, groups)
    except (LaunchFailed, subprocess.TimeoutExpired):  # 查不到服務在不在：不猜，照這一步自己的狀態寫
        return {}
    if now is None:
        return {}
    carry = {"state": now.state, "text": now.text, "follow": now.follow}
    if now.state == "going":
        actions = {"stop": True, "resume": False, "endpoint": False}
    return {"carry": carry, "state_text": _said(text, state, now), "actions": actions}


def page_scores(jobs: GradientJobs, job: GradientJob, groups: Groups) -> tuple[tuple[float | None, float | None], dict[str, object] | None]:
    """最佳化材料新頁要的：這一份的（04 總分, 原牆的 04 總分），與同一次兩份的比較（只有一份是 None）。"""
    members = sorted(groups.alive.get(job.group) or [job], key=_card_order)
    try:
        found = comparison(jobs, members, member_states(jobs, members))
    except (LaunchFailed, subprocess.TimeoutExpired):
        found = Comparison("unread", None, {})
    pair: dict[str, object] | None = {"state": found.state, "winner": found.winner} if len(members) > 1 else None
    return found.totals.get(job.job_id, (None, None)), pair


def between_steps(jobs: GradientJobs, job: GradientJob) -> bool:
    """這一步的紀錄寫好了、服務還在：接續那一支正在決定下一步，這時候不收同一件事的手動動作。"""
    return read_carry(jobs._dir(job.job_id)) is not None and bool(job.steps) and chain_alive(jobs, [job])
