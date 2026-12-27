"""第三階段「做完自動接著做」（#2114、#1382）的記號與判斷：最佳化好了接完整重算，重算好了放進 04 結果。

這一支只讀檔、只判斷，網頁用它把狀態寫對；真的接下去的是 :mod:`aosr.gui.gradient_carry_run`，由上一步那個服務做完時自己叫
（``gradient_exec --then``），不靠網頁、也沒有常駐的程式。所以網頁重開不影響接續；機器重開或那個服務被強制結束就停在做完的那一步，
照實寫「中斷了」，由人按下一步。

- ``carry.json`` 在工作資料夾裡就是開著（開跑時寫）；沒有這個檔的（關掉的、舊紀錄）一切照舊。裡面另記沒接下去的原因。
- 同一次的兩份：都結束了才接，只接分數較好的那一份（:func:`better_of`，畫面標「較好」用的也是它）；一份沒算成就接算成的那一份。
- 停止：被停的那一步不接下一步。剛好在兩步之間按停止，記在正要接下去的那一份上（:func:`stop_target`，跟畫面同一個判斷）；
  停掉還在跑的那一份，已經做完、在等它的另一份也記下不接（:func:`hold_waiting`）。接續那一支在開跑鎖裡重讀，看到就不開。
- 舊流程的工作只准看（#2208）：記號照讀，但不替它寫任何一格，也不接下一步。
- 同一步只自動試一次：沒接下去的原因寫好了，另一份的接續就不再替它開；人按了接著跑（:func:`new_round`）才重新算起。
"""
from __future__ import annotations

import logging
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from aosr.gui.gradient_launch import SEARCHED_STATES
from aosr.gui.gradient_progress import final_score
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
# ahead：這一步還沒做完（或停在這一步）；going：正在開下一步；waiting：等同一次的另一份；passed：接下去的是另一份；
# held：沒接下去，原因在 text；adopted：已經放進 04。
State = Literal["ahead", "going", "waiting", "passed", "held", "adopted"]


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


def _scores(jobs: GradientJobs, states: Mapping[str, str], members: Sequence[GradientJob]) -> dict[str, float]:
    """搜尋跑完、結果檔讀得到最終分數的那幾份。"""
    found = {job.job_id: final_score(jobs.folder(job))[1] for job in members if states[job.job_id] in SEARCHED_STATES}
    return {job_id: value for job_id, value in found.items() if value is not None}


def better_of(members: Sequence[GradientJob], scores: Mapping[str, float]) -> str | None:
    """兩份都跑完、都讀得到最終分數才比：分數低的那一份；一樣是 ``same``；比不了是 None。"""
    if len(members) < 2 or any(job.job_id not in scores for job in members):
        return None
    best = [job.job_id for job in members if scores[job.job_id] == min(scores.values())]
    return best[0] if len(best) == 1 else "same"


def chosen_of(jobs: GradientJobs, members: Sequence[GradientJob], states: Mapping[str, str]) -> GradientJob | None:
    """都結束之後接哪一份：算成的裡面較好的；分不出來就是最近開的那一份（跟頁底一直以來跟著的同一份）。都沒算成是 None。"""
    done = [job for job in members if states[job.job_id] in SEARCHED_STATES]
    scores = _scores(jobs, states, done)
    done = [job for job in done if job.job_id in scores] or done
    better = better_of(done, scores)
    return next((job for job in done if job.job_id == better), max(done, key=lambda job: job.created_at, default=None))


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
    ``members``：同一次的那幾份；選哪一份之前就失敗的，原因記在試的那一份身上，一樣算試過。"""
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


def going_next(jobs: GradientJobs, members: Sequence[GradientJob], chosen: GradientJob | None) -> GradientJob | None:
    """搜尋都結束了、服務還在，正要替它開下一步的是哪一份；沒有就是 None。接續由最後結束的那一份的服務來做，被停掉的那一份不接。"""
    if chosen is None or chosen.steps[-1].kind == "endpoint" or not still_wanted(jobs, chosen, members):
        return None
    if any(is_running(jobs, one) for one in members):
        return None
    return chosen if chain_alive(jobs, [one for one in members if not one.steps[-1].stop_requested]) else None


# ---- 停止與接著跑（呼叫端拿著開跑鎖） ----

def stop_target(jobs: GradientJobs, job: GradientJob, groups: Groups) -> GradientJob | None:
    """沒有在算的這一份按了停止，要記在哪一份：同一次正要接下去的那一份（可能是另一份的服務在替它接），
    或這一份自己剛做完、服務還在。都不是就是 None，沒有東西可以停。"""
    directory = jobs._dir(job.job_id)
    if read_carry(directory) is None or not job.steps:
        return None
    members = carried_members(jobs, job, groups)
    following = going_next(jobs, members, chosen_of(jobs, members, member_states(jobs, members)))
    if following is not None:
        return following
    return job if between_steps(jobs, job) and not (directory / ADOPTED_FILE).is_file() else None


def _others(jobs: GradientJobs, job: GradientJob, groups: Groups) -> list[GradientJob]:
    """同一次裡還停在搜尋那一步的另外那幾份；這一份沒開自動、或已經在完整重算就沒有。"""
    if read_carry(jobs._dir(job.job_id)) is None or job.steps[-1].kind == "endpoint":
        return []
    return _searches([one for one in carried_members(jobs, job, groups)
                      if one.job_id != job.job_id and job_admitted(jobs._dir(one.job_id))])


def hold_waiting(jobs: GradientJobs, stopped: GradientJob, groups: Groups) -> None:
    """停掉這一份：已經做完、在等它的另一份這次也不接。還在算的那一份不記，它自己好好做完照樣接下去。"""
    for one in _others(jobs, stopped, groups):
        if still_wanted(jobs, one):
            write_carry(jobs._dir(one.job_id), CarryProblem(step=len(one.steps) - 1, text=PARTNER_STOPPED_TEXT))


def new_round(jobs: GradientJobs, resumed: GradientJob, groups: Groups) -> None:
    """人按了接著跑：這一次又要等兩份都結束再選，先前記下的「不接」不再擋。"""
    for one in _others(jobs, resumed, groups):
        write_carry(jobs._dir(one.job_id))


# ---- 畫面 ----

def _held(jobs: GradientJobs, job: GradientJob, members: Sequence[GradientJob]) -> str:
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
    return next((found.text for one in others if (found := _problem(jobs, one)) is not None), LOST_TEXT)


def standing(jobs: GradientJobs, job: GradientJob, state: str, groups: Groups) -> Standing | None:
    """這一跑自動接到哪；沒開自動是 None。查不到服務在不在就丟錯，由叫的那一邊決定怎麼講。"""
    directory = jobs._dir(job.job_id)
    if read_carry(directory) is None or not job.steps:
        return None
    members = carried_members(jobs, job, groups)
    states = member_states(jobs, members)
    chosen = chosen_of(jobs, members, states)
    going = next((one for one in members if is_running(jobs, one)), None)
    follow = going or chosen
    seen = None if follow is None else follow.job_id
    if state not in ("searched", "done"):
        return Standing("ahead", None, seen)
    if state == "done" and (directory / ADOPTED_FILE).is_file():
        return Standing("adopted", None, seen)
    if state == "done":
        alive = chain_alive(jobs, [job]) and still_wanted(jobs, job)
        return Standing("going", None, seen) if alive else Standing("held", _held(jobs, job, [job]), seen)
    if going is not None and going.steps[-1].kind != "endpoint":
        return Standing("waiting", None, seen)
    if chosen is not None and chosen.job_id != job.job_id and chosen.steps[-1].kind == "endpoint":
        return Standing("passed", None, seen)
    following = going_next(jobs, members, chosen)
    if following is not None:
        return Standing("going" if following.job_id == job.job_id else "passed", None, seen)
    return Standing("held", _held(jobs, job, members), seen)


def _said(text: str, state: str, now: Standing) -> str:
    """狀態那一句接上自動接到哪；內部用詞照舊，畫面自己換成白話。"""
    head = "搜尋做完了" if state == "searched" else "做完了：終點算好、方案已匯出"
    if now.state == "going":
        return f"{head}，正在自動{'接著跑終點' if state == 'searched' else '放進 04 結果'}"
    if now.state == "waiting":
        return f"{head}，等同一次的另一份做完"
    if now.state == "passed":
        return f"{head}，自動接著做的是另一份"
    return f"{text}（沒有自動接下去：{now.text}）" if now.state == "held" else text


def carry_extras(jobs: GradientJobs, job: GradientJob, state: str, text: str, actions: dict[str, bool],
                 groups: Groups) -> dict[str, object]:
    """工作檢視裡跟自動接著做有關的幾格；沒開自動、也沒有另一份的一格都不多。``better`` 兩份都有，不管開沒開自動。"""
    members = groups.alive.get(job.group, [])
    found: dict[str, object] = {}
    try:
        if len(members) > 1:
            found["better"] = better_of(members, _scores(jobs, member_states(jobs, members), members))
        now = standing(jobs, job, state, groups)
    except (LaunchFailed, subprocess.TimeoutExpired):  # 查不到服務在不在：不猜，照這一步自己的狀態寫
        return found
    if now is None:
        return found
    carry = {"state": now.state, "text": now.text, "follow": now.follow}
    if now.state == "going":
        actions = {"stop": True, "resume": False, "endpoint": False}
    return {**found, "carry": carry, "state_text": _said(text, state, now), "actions": actions}


def between_steps(jobs: GradientJobs, job: GradientJob) -> bool:
    """這一步的紀錄寫好了、服務還在：接續那一支正在決定下一步，這時候不收同一件事的手動動作。"""
    return read_carry(jobs._dir(job.job_id)) is not None and bool(job.steps) and chain_alive(jobs, [job])
