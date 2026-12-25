"""按一次開始最佳化材料，開一份還是兩份、各在哪張卡、從哪裡開始（#2081）。

「自動」照這一刻空著的卡分：兩張都空就開兩份（第 1 份照設定的起點，第 2 份照 ``second_start``），只空一張就開一份；
同樣輸入的某一種起點正在跑，就只開還沒在跑的那一種。指定了卡、或這台只有一張卡時照舊只開一份。

:func:`open_searches` 整支在開跑鎖與工作鎖裡跑：數卡、查忙、比對跑過沒有、寫快照、開服務之間沒有別人插得進來。
兩份的快照都寫好才開服務。

沒真的開始的那一份（開不起來、兩份之間網頁中斷、逾時後查明沒有開始）都照同一條規則：它不佔同一次的第二個位置，原因記在
另一份的 ``not_opened``，下次補開同一種起點就回到同一次。送第一份之前先記下「第二份還沒送出」，兩份都送出才拿掉。
開服務逾時、分不出開了沒有的那一份留著（可能真的在跑），擋住再開。算不算沒開始由 :func:`read_groups` 現算；資料夾只在下一次
開跑、拿著兩把鎖時才清，搜尋資料夾裡有東西、或服務寫過輸出檔的一律不碰。
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.material_gradient import NONE_TARGET, MaterialGradientSettings, is_fixed_target
from aosr.gradient.start_config import SETTINGS_CHANGED_TEXT
from aosr.gui.gradient_cards import UNCOUNTED_TEXT, ActionRefused, CardRefused, Running, blocker, selectable, unit_card
from aosr.gui.gradient_carry import write_carry
from aosr.gui.gradient_exec import StepExit, classify_launch_error, launch_timed_out, take, write_exit
from aosr.gui.gradient_plan import SearchPlan, library_depth_targets, start_arguments
from aosr.gui.gradient_progress import final_score, search_now, search_score
from aosr.gui.gradient_records import GradientJob, JobBusy, NotOpened, only_settings_changed, write_snapshot_atomic, write_text_atomic
from aosr.gui.gradient_same import SEARCHED_STATES, Presets, SameRuns, SearchInput, engine_settings
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.gui.second_start import no_second_reason, second_start, start_families
from aosr.gui.systemd_launcher import UNIT_PREFIX, LaunchFailed
from aosr.gui.zone_design import DesignSettings
from aosr.materials.library import LibraryEntry, dump_user_library, load_user_library
from aosr.reporting.scheme import Scheme

if TYPE_CHECKING:
    from aosr.gui.gradient_jobs import GradientJobs

_LOG = logging.getLogger(__name__)
# 同樣輸入、同樣起點已經跑完時：ask＝先問、什麼都不開；new＝只開還沒跑過的起點；all＝照樣再跑。
Repeat = Literal["ask", "new", "all"]
Which = Literal[1, 2]
MOVED_TEXT: Final = "能用的卡剛變了，還沒開跑"
NOT_SENT_TEXT: Final = "網頁中斷了，這一份還沒送出。"
NOT_STARTED_TEXT: Final = "開服務沒有回應，後來查明沒有開始。"
UNSETTLED_TEXT: Final = "一時查不到有沒有在跑，先不能再開"


class SeenRun(BaseModel):
    """畫面上列出來的一份：哪張卡、每一面從哪種材料開始（:func:`~aosr.gui.second_start.start_families` 的寫法）。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    card: int = Field(ge=0, strict=True)
    start: tuple[str | None, ...]


# 提醒時的兩種選法（照樣再跑、只跑沒跑過的）各會開哪幾份。
Offers = Mapping[Literal["all", "new"], Sequence[SeenRun]]


class RepeatFound(ActionRefused):
    """要開的裡面有同樣輸入、同樣起點已經跑完的：會得到一樣的結果，先問人。``moved``：人確認的那幾份跟這一刻分得到的
    不一樣了，照現在的再問一次。"""

    def __init__(self, found: Mapping[Which, str], fresh: Sequence[Which], offers: Offers, *, moved: bool = False) -> None:
        which = "兩份都跑過了" if len(found) == 2 else "這一份跑過了" if not fresh else "其中一份跑過了"
        super().__init__("；".join([*([MOVED_TEXT] if moved else []), *([f"{which}，再跑會得到一樣的結果"] if found else [])]))
        self.found, self.fresh, self.offers = dict(found), tuple(fresh), offers

    def extra(self) -> dict[str, object]:
        runs = {choice: [run.model_dump(mode="json") for run in listed] for choice, listed in self.offers.items()}
        return {"repeat": {"done": [{"which": which, "job_id": job_id} for which, job_id in self.found.items()],
                           "fresh": list(self.fresh), **({"runs": runs} if runs else {})}}


@dataclass(frozen=True)
class Opening:
    """這一次要開的搜尋，輸入都核過了；``plan`` 的起點是第 1 份的。``settings`` 已接上材料庫；``settings_fingerprint`` 是
    按下開始時讀的那一份搜尋設定檔本身的指紋。"""

    scheme_id: str
    text: str
    scheme: Scheme
    design: DesignSettings | None
    plan: SearchPlan
    entries: tuple[LibraryEntry, ...]
    surrogate: Path
    settings: MaterialGradientSettings
    settings_fingerprint: str

    def same(self, jobs: GradientJobs) -> SameRuns:
        return SameRuns(jobs, SearchInput(self.scheme_id, self.text, self.plan, self.entries, self.surrogate))


@dataclass(frozen=True)
class Run:
    """要開的一份：第幾種起點、用哪張卡（None＝不指定，佔整台）。"""

    which: Which
    presets: Presets
    card: int | None


@dataclass(frozen=True)
class Shares:
    """空著的卡與還沒在跑的起點怎麼配；``why`` 是只開得了一份（或一份都不開）的原因，兩份都開是 None。"""

    runs: tuple[Run, ...]
    idle: dict[Which, Presets]
    free: tuple[int, ...]
    same: str | None
    why: str | None


def _starts(plan: SearchPlan, settings: MaterialGradientSettings) -> dict[Which, Presets]:
    second = second_start(plan, settings)
    return {1: plan.presets} if second is None else {1: plan.presets, 2: second}


def _shares(plan: SearchPlan, settings: MaterialGradientSettings, cards: Sequence[int], running: Running, same: SameRuns | None) -> Shares:
    starts = _starts(plan, settings)
    going = {which: found[0] for which, presets in starts.items() if same is not None and (found := same.running(presets))}
    idle = {which: presets for which, presets in starts.items() if which not in going}
    free = tuple(card for card in cards if blocker(running, card) is None)
    runs = tuple(Run(which, presets, card) for (which, presets), card in zip(idle.items(), free, strict=False))
    why = None
    if len(runs) < 2:
        job = next(iter(going.values()), None)
        where = "" if job is None or job.plan.request.gpu_index is None else f"卡 {job.plan.request.gpu_index + 1} "
        taken = [card for card in cards if card not in free]
        if job is not None:
            why = f"{where}正在跑另一個起點" if idle else f"{where}正在跑同樣的搜尋，{no_second_reason(plan)}"
        elif len(starts) == 1:
            why = no_second_reason(plan)
        elif taken:
            why = f"卡 {taken[0] + 1} 在用"
    return Shares(runs, idle, free, next((job.job_id for job in going.values()), None), why)


def auto_view(jobs: GradientJobs, opening: Opening, *, built: bool) -> dict[str, object]:
    """預覽給畫面的 ``auto``：現在按「自動」會開哪幾份、各在哪張卡、每一面從哪種材料開始，只開一份時的原因。
    還沒有替身時要整台空著才能建，建好兩張卡都空，照兩張都空講。只在有兩張卡以上時叫。"""
    cards = jobs.cards.refresh()
    if not selectable(cards):
        return {}
    try:
        shares = _shares(opening.plan, opening.settings, cards, jobs._running_cards() if built else (), opening.same(jobs) if built else None)
    except LaunchFailed:  # 查不到服務清單：清單那一格已經照講原因、不准開
        return {}
    return {"auto": {"runs": [run.model_dump(mode="json") for run in _seen(opening.plan, opening.settings, shares.runs)], "why": shares.why}}


def _seen(plan: SearchPlan, settings: MaterialGradientSettings, runs: Sequence[Run]) -> tuple[SeenRun, ...]:
    """這幾份在畫面上的寫法；沒指定卡的（一張卡的電腦）不列。"""
    return tuple(SeenRun(card=run.card, start=tuple(start_families(run.presets, plan, settings))) for run in runs if run.card is not None)


def seen_before_build(jobs: GradientJobs, plan: SearchPlan, settings: MaterialGradientSettings) -> tuple[SeenRun, ...]:
    """還沒有替身時預覽會列的那幾份（同 :func:`auto_view` 的 ``built=False``）；沒有兩張以上連號的卡就不列。"""
    cards = jobs.cards.now()
    return _seen(plan, settings, _shares(plan, settings, cards, (), None).runs) if selectable(cards) else ()


def refuse_busy(jobs: GradientJobs, card: int | None) -> None:
    """要在這張卡開搜尋（None＝要整台）而有別的在算就丟 :class:`JobBusy`，帶著擋住的那一件在哪張卡。"""
    busy = jobs.cards.conflicting(card)
    if busy is not None:
        raise JobBusy(busy, card=jobs.cards.blocked_on(card))


def refuse_changed_input(checked: str | None, now: str, auto: bool) -> None:
    """預覽之後輸入改過了就不開；只有搜尋設定檔改過就照實講，不怪到方案或材料庫。沒帶 ``checked`` 不核。
    自動分卡的頁面收到時還沒重新預覽好，後半句不說已經好了（#2097）。"""
    if checked in (None, now):
        return
    if only_settings_changed(checked, now):
        raise ActionRefused(SETTINGS_CHANGED_TEXT)
    raise ActionRefused("方案、每一區的做法或材料庫在預覽之後改過了（可能是別的分頁存的），這次沒有開跑；"
                         + ("重新看過再按一次" if auto else "已照現在的內容重新預覽，看過再按一次"))


# ---- 送出去沒回應的那一步（#2095） ----

def grant(jobs: GradientJobs, unit: str) -> Path:
    """送出服務之前放好它的准跑記號（:func:`~aosr.gui.gradient_exec.take`）；放不了就丟 ``OSError``，不送。"""
    permit = jobs.launcher.permits() / unit
    permit.parent.mkdir(parents=True, exist_ok=True)
    permit.touch()
    return permit


def revoke(permit: Path) -> bool:
    """網頁拿走准跑記號：回真＝撤銷了；回假＝那個服務已經先起來了。"""
    return take(permit)


def turned_out_running(jobs: GradientJobs, job: GradientJob, error: Exception) -> bool:
    """開服務丟錯之後：最後一步其實起來了回真；其餘先撤銷它（拿走准跑記號），晚到的服務會自己退出。
    撤銷掉、也查得清楚才記「沒開起來」；撤銷不掉的記號留著，下次要開時 :func:`refuse_unsettled` 再撤銷一次。"""
    index = len(job.steps) - 1
    unit, record = job.steps[index].unit, jobs._exit_path(job.job_id, index)
    verdict = classify_launch_error(error, is_active=lambda: jobs.launcher.is_active(unit),
                                    has_exit=lambda: jobs._exit(job.job_id, index) is not None)
    if verdict == "running":
        return True
    try:
        if not revoke(jobs.launcher.permits() / unit):
            return True
    except OSError:
        _LOG.warning("開服務沒開成，也撤銷不掉：%s", unit, exc_info=True)
        return False
    if verdict == "failed":
        message = "啟動服務逾時，沒有回應" if isinstance(error, subprocess.TimeoutExpired) else str(error)
        try:
            write_exit(record, StepExit(exit_code=None, error=message, finished_at=time.time(),
                                        unanswered=job.batch is not None and launch_timed_out(error)))  # 只有同一次兩份的才記
        except OSError:
            _LOG.warning("服務已經撤銷，沒開起來的原因寫不進 %s", record, exc_info=True)
    return False


def refuse_unsettled(jobs: GradientJobs, cards: Sequence[int | None]) -> None:
    """要在這幾張卡（None＝整台）開服務之前：同一張卡上還留著的准跑記號，不管哪一個網頁、哪一個工作資料夾送的，都要先撤銷。
    撤銷不掉就不開；撤銷時發現它剛好先起來了、還在跑，照有別的在算擋。呼叫端拿著開跑鎖與工作鎖、查過忙不忙：這時還在的
    記號，不是逾時那一刻沒撤銷成、送出它的網頁中斷了，就是服務早就沒了。"""
    folder = jobs.launcher.permits()
    try:
        left = sorted(folder.iterdir()) if folder.is_dir() else []
        for permit in left:
            used = unit_card(permit.name)
            if None not in cards and used is not None and used not in cards:
                continue
            if jobs.launcher.is_active(permit.name) or (not revoke(permit) and jobs.launcher.is_active(permit.name)):
                owner = permit.name.removeprefix(UNIT_PREFIX).partition("-")[0]
                raise JobBusy(owner if (jobs.root / owner).is_dir() else permit.name, card=used)
    except OSError as error:
        raise LaunchFailed(UNSETTLED_TEXT) from error


@dataclass(frozen=True)
class Asked:
    """人按的是哪一種（:data:`Repeat`），與畫面當時列給他看的那幾份（``seen``；指定了卡、只有一張卡的才可以不帶，不帶就不核）。"""

    repeat: Repeat
    seen: Sequence[SeenRun] | None = None


def _repeat(opening: Opening, same: SameRuns, starts: Mapping[Which, Presets], cards: Sequence[int | None], asked: Asked) -> tuple[Run, ...]:
    """照 ``asked`` 決定真的要開哪幾份：``starts`` 是還沒在跑的起點，照順序配到 ``cards``。
    這一刻分到的跟畫面列的不一樣（剛好有卡空出來、變忙，或別頁先開了）就一份都不開，照現在的再問。"""
    def deal(chosen: Mapping[Which, Presets]) -> tuple[Run, ...]:
        return tuple(Run(which, presets, card) for (which, presets), card in zip(chosen.items(), cards, strict=False))

    planned = deal(starts)
    if asked.repeat == "all" and asked.seen is None:
        return planned
    done = {which: found[0].job_id for which, presets in starts.items() if (found := same.finished(presets))}
    fresh = {which: presets for which, presets in starts.items() if which not in done}
    unrun = deal(fresh)
    met = {run.which: done[run.which] for run in planned if run.which in done}
    all_seen, new_seen = (_seen(opening.plan, opening.settings, runs) for runs in (planned, unrun))
    chosen, listed = (unrun, new_seen) if asked.repeat == "new" else (planned, all_seen)
    moved = asked.seen is not None and listed != tuple(asked.seen)
    if moved and not all_seen:  # 剩一張卡，沒有「哪張卡」可列
        raise CardRefused(f"{MOVED_TEXT}；重新整理這一頁再按一次")
    if moved or (asked.repeat == "ask" and met):
        raise RepeatFound(met, tuple(fresh), {"all": all_seen, "new": new_seen} if all_seen else {}, moved=moved)
    if not chosen:
        raise ActionRefused("沒有還沒跑過的起點，這次沒有開跑")
    return chosen


# ---- 同一次的兩份 ----

@dataclass(frozen=True)
class Groups:
    """現在有哪幾次。``dead``：沒開始、也沒有搜尋資料的那幾份 → 清單上由哪一份代表它（同一次的另一份；兩份都沒開始的，
    是這份方案後來再開的那一次；都沒有是 None）。
    ``notes``：每一份該不該講「另一份沒開起來」。``joined``：有伴、但自己沒記起點的舊紀錄。"""

    dead: dict[str, GradientJob | None]
    notes: dict[str, NotOpened | None]
    joined: frozenset[str]
    alive: dict[str, list[GradientJob]]

    @property
    def hidden(self) -> frozenset[str]:
        """清單上不單獨列的：原因已經寫在另一份上，或後來又開過了。"""
        return frozenset(job_id for job_id, partner in self.dead.items() if partner is not None)


def _has_data(directory: Path) -> bool:
    """這個資料夾真的跑過東西：搜尋資料夾裡有任何東西、或服務那一層寫過輸出檔（一起來就開檔）。"""
    root, steps = directory / "root", directory / "steps"
    return (root.is_dir() and any(root.iterdir())) or (steps.is_dir() and any(steps.glob("*.log")))


def _never_started(jobs: GradientJobs, job: GradientJob) -> bool:
    """確定沒開始：只有開跑那一步、什麼都沒寫、服務不在、也沒有真的離開碼。服務查不到就是還不確定，不算。"""
    if job.batch is None or len(job.steps) != 1 or _has_data(jobs._dir(job.job_id)):
        return False
    try:
        state, record = jobs._step_state(job, 0)
    except (LaunchFailed, OSError, ValueError, subprocess.TimeoutExpired):
        return False
    return state != "running" and (record is None or record.exit_code is None)


def _note(jobs: GradientJobs, job: GradientJob) -> NotOpened:
    record = jobs._exit(job.job_id, 0)
    return _not_opened(job, NOT_STARTED_TEXT if record is None or record.error is None else record.error)


def _not_opened(job: GradientJob, detail: str, *, sent: bool = True) -> NotOpened:
    return NotOpened(card=job.plan.request.gpu_index or 0, start_from=job.start_from or {}, detail=detail,
                     job_id=None if sent else job.job_id)


def read_groups(jobs: GradientJobs, found: Sequence[GradientJob]) -> Groups:
    """只讀不改：``found`` 裡哪幾份是同一次、哪幾份沒真的開始。真的有另一份在，記在紀錄裡的「沒開起來」就不算數。"""
    dead: dict[str, GradientJob | None] = {}
    notes: dict[str, NotOpened | None] = {}
    joined: set[str] = set()
    groups: dict[str, list[GradientJob]] = {}
    newest: dict[str, GradientJob] = {}  # 每份方案最近開的那一份（``found`` 是新的在前）
    for job in found:
        groups.setdefault(job.group, []).append(job)
        newest.setdefault(job.scheme_id, job)
    alive: dict[str, list[GradientJob]] = {}
    for group, members in groups.items():
        gone = [job for job in members if _never_started(jobs, job)]
        alive[group] = left = [job for job in members if job not in gone]
        later = newest[members[0].scheme_id]
        dead.update((job.job_id, left[0] if left else later if later.group != group else None) for job in gone)
        lone = len(left) == 1
        # 記在紀錄裡的是最近一次的；沒記、或記「還沒送出」而其實送過了，才看沒開始的那一份自己怎麼寫。
        told = left[0].not_opened if lone else None
        if lone and gone and (told is None or told.job_id in {job.job_id for job in gone}):
            told = _note(jobs, gone[0])
        notes.update((job.job_id, told) for job in left)
        joined.update(job.job_id for job in left if job.start_from is None and (len(members) > 1 or job.not_opened is not None))
    return Groups(dead, notes, frozenset(joined), alive)


def _drop(jobs: GradientJobs, job_id: str) -> None:
    """清掉只準備到一半的資料夾。有 ``job.json`` 的一律不碰：送出前就會寫，那個服務可能晚一點才起來。"""
    directory = jobs._dir(job_id)
    if directory.is_dir() and not (directory / "job.json").is_file() and not _has_data(directory):
        shutil.rmtree(directory, ignore_errors=True)


def _write_note(jobs: GradientJobs, job_id: str, note: NotOpened | None) -> None:
    """改這一份記的「另一份沒開起來」。寫不進去只留記錄：服務已經開了，殘留的記號遇到真的在的另一份就不算數。"""
    try:
        job = jobs._job(job_id)
        if job.not_opened != note:
            jobs._save(job.model_copy(update={"not_opened": note}))
    except OSError:
        _LOG.warning("同一次的另一份沒開起來，原因寫不進 %s", job_id, exc_info=True)


def _was_sent(jobs: GradientJobs, job_id: str) -> bool:
    """確定這一份的服務真的開了：寫過東西（一起來就開輸出檔）、還在跑或有離開碼。查不到、或只是準備好還沒開的都不算。"""
    try:
        job = jobs._job(job_id)
        if not job.steps:
            return False
        if _has_data(jobs._dir(job_id)):
            return True
        state, record = jobs._step_state(job, 0)
    except (LaunchFailed, OSError, ValueError, subprocess.TimeoutExpired):
        return False
    return state == "running" or (record is not None and record.exit_code is not None)


def _not_sent_is_stale(jobs: GradientJobs, job: GradientJob) -> bool:
    """這一份還記著「另一份還沒送出」，其實另一份已經送出了：兩份送完、網頁在回寫之前中斷才會這樣（#2095）。"""
    return job.not_opened is not None and job.not_opened.job_id is not None and _was_sent(jobs, job.not_opened.job_id)


def _clear_sent_notes(jobs: GradientJobs) -> None:
    """清掉上面那種殘留的記號。呼叫端拿著開跑鎖與工作鎖。"""
    for job in jobs._jobs():
        if _not_sent_is_stale(jobs, job):
            _write_note(jobs, job.job_id, None)


def tidy_sent_notes(jobs: GradientJobs, found: Sequence[GradientJob]) -> None:
    """清單輪詢順手清那種殘留：``found`` 裡真的有才去拿開跑鎖（改工作紀錄要拿著它），拿不到就下次再清。"""
    if any(_not_sent_is_stale(jobs, job) for job in found):
        try:
            with jobs.launching():
                _clear_sent_notes(jobs)
        except LaunchFailed:
            _LOG.warning("拿不到開跑鎖，「還沒送出」的殘留記號下次再清", exc_info=True)


def _clear_unsent(jobs: GradientJobs, scheme_id: str) -> None:
    """真的要開之前（兩把鎖都在手上）收掉這份方案上次準備好、還沒送出網頁就中斷的資料夾。"""
    for job in jobs._jobs():
        if job.scheme_id == scheme_id and job.not_opened is not None and job.not_opened.job_id is not None:
            _drop(jobs, job.not_opened.job_id)


def _joined(same: SameRuns, opening: Opening, which: Which, groups: Groups) -> GradientJob | None:
    """只補開一份時，跟同樣輸入、另一種起點的那一份算同一次；它已經有伴就不併。"""
    other = next((presets for key, presets in _starts(opening.plan, opening.settings).items() if key != which), None)
    if other is None:
        return None
    return next((job for job in (*same.running(other), *same.finished(other)) if len(groups.alive[job.group]) == 1), None)


@dataclass(frozen=True)
class Chosen:
    """這一刻要開的：哪幾份、補進哪一份的那一次（None＝自己新的一次）、現在有哪幾次。"""

    runs: tuple[Run, ...]
    partner: GradientJob | None
    groups: Groups


def _choose(jobs: GradientJobs, opening: Opening, auto: bool, asked: Asked, same: SameRuns) -> Chosen:
    """這一刻要開哪幾份、併進哪一次。開不了就丟原因，什麼都還沒寫。"""
    request = opening.plan.request
    cards = jobs.cards.now() if auto else None
    if auto and cards is None:  # 只有看過兩張卡的畫面會要自動分卡：一時數不到就講，不默默改成佔整台的一份
        raise CardRefused(UNCOUNTED_TEXT)
    if auto and asked.seen is None:  # 自動分卡沒有清單就沒得核對；空清單往下走，每一種卡況都對不上
        raise CardRefused("沒有記下畫面列的是哪幾份，還沒開跑；看過現在列的再按一次")
    if auto and not selectable(cards):  # 不默默改成佔整台、沒指定卡的一份
        raise CardRefused(f"{MOVED_TEXT}；重新整理這一頁再按一次")
    if not selectable(cards):
        jobs.cards.check(request)  # 指定了卡：等鎖的這段時間卡可能不見了，寫工作之前再數一次（#2080）
        refuse_busy(jobs, request.gpu_index)
        runs = _repeat(opening, same, {1: opening.plan.presets}, (request.gpu_index,), asked)
        return Chosen(runs, None, read_groups(jobs, jobs._jobs()))
    shares = _shares(opening.plan, opening.settings, cards, running := jobs._running_cards(), same)
    if not shares.free:
        whole = next((who for who, card in running if card is None), None)
        raise JobBusy(whole or running[0][0], text=None if whole else "每張卡都有搜尋在跑，等其中一份做完或先停掉")
    if not shares.idle:
        raise JobBusy(shares.same or "", text=f"{shares.why}，沒有再開一份")
    runs = _repeat(opening, same, shares.idle, shares.free, asked)
    groups = read_groups(jobs, jobs._jobs())
    return Chosen(runs, _joined(same, opening, runs[0].which, groups) if len(runs) == 1 else None, groups)


def _start_names(settings: MaterialGradientSettings, entries: Sequence[LibraryEntry], plan: SearchPlan) -> dict[str, str]:
    """每一面交給搜尋的從哪種材料開始（顯示名；不貼照寫）。有一面認不出是哪一種就回空的，不猜。"""
    labels = library_depth_targets(settings, entries).labels
    found = {}
    for surface, mode, preset in zip(plan.surfaces, plan.modes, plan.presets, strict=True):
        if mode == "search":
            family = None if preset is None else settings.family_of(preset)
            if preset is not None and family is None:
                return {}
            found[surface] = labels.get(NONE_TARGET, "不貼") if family is None else labels.get(family.id, family.id)
    return found


def _old_start(jobs: GradientJobs, job: GradientJob) -> dict[str, str]:
    """沒記起點的舊紀錄：照它自己的方案與開跑時的材料庫快照算；算不出來回空的，畫面寫「起點未記錄」。"""
    library = jobs._dir(job.job_id) / USER_LIBRARY_NAME
    try:
        entries = load_user_library(library) if library.is_file() else ()
        return _start_names(engine_settings(jobs.search_settings(), job.plan, job.plan.presets, entries), entries, job.plan)
    except (OSError, ValueError):
        return {}


def _write_inputs(jobs: GradientJobs, opening: Opening, run: Run, job_id: str, batch: str | None,
                  same: SameRuns) -> tuple[GradientJob, list[str]]:
    """開一跑的資料夾：方案、設計設定與材料庫的快照；回工作紀錄（還沒寫檔，開服務那一步才寫）與命令列參數。"""
    directory = jobs._dir(job_id)
    (directory / "root").mkdir(parents=True)
    (directory / "steps").mkdir()
    snapshot = directory / "scheme.json"
    write_snapshot_atomic(snapshot, opening.text)
    if opening.design is not None:
        write_text_atomic(directory / "design.json", opening.design.model_dump_json())
    request = opening.plan.request if run.card is None else opening.plan.request.model_copy(update={"gpu_index": run.card})
    plan = opening.plan.model_copy(update={"presets": run.presets, "request": request})
    # 每一跑都照規定表比對實際用什麼跑，不合就停下報錯（老闆 12-04，compute_devices.toml）。
    arguments = ["start", "--scheme", str(snapshot), "--surrogate", str(opening.surrogate), "--purpose", opening.scheme.purpose,
                 "--root", str(directory / "root"), "--capabilities", str(jobs.capabilities),
                 "--engine-commit", jobs.engine_commit, "--compute-check", "--settings-fingerprint", opening.settings_fingerprint]
    if jobs.settings_path is not None:
        arguments.extend(("--settings", str(jobs.settings_path)))
    if opening.entries:
        library = directory / USER_LIBRARY_NAME
        write_text_atomic(library, dump_user_library(opening.entries))
        arguments.extend(("--materials", str(library)))
    if any(is_fixed_target(target) for targets in plan.allowed.values() for target in targets):
        # 准用清單有固定材料：開跑前每個各做一組完整解留出驗證。顯卡一律 1 個工人（命令列自己定）；
        # 人選了退回處理器時照規定表開多核（109 實量 4 行程，#1036；老闆 12-04 不准單核）。
        from aosr.config.compute_devices import stage_cpu_cores

        arguments.extend(("--workers", str(stage_cpu_cores("fixed_material_check"))))
    job = GradientJob(job_id=job_id, scheme_id=opening.scheme_id, created_at=time.time(), plan=plan, surrogate=str(opening.surrogate),
                      batch=batch, start_from=None if run.card is None else _start_names(opening.settings, opening.entries, plan),
                      started_with=None if run.card is None else same.started_with(run.presets))
    return job, [*arguments, *start_arguments(plan)]


def _refuse_changed_settings(jobs: GradientJobs, opening: Opening) -> None:
    """搜尋設定檔在按下開始之後改過（或讀不進來了）就不開（#2102）。之後才改的由引擎讀檔時比同一個指紋。"""
    try:
        now = jobs.search_settings().full_fingerprint
    except (OSError, ValueError):
        now = None
    if now != opening.settings_fingerprint:
        raise ActionRefused(SETTINGS_CHANGED_TEXT)


def open_searches(jobs: GradientJobs, opening: Opening, *, auto: bool, asked: Asked,
                  after_job_lock: Callable[[], None] | None = None, carry_on: bool = False) -> dict[str, object]:
    """開一份或兩份，回開成的第一份；呼叫端已經拿著開跑鎖與工作鎖。``after_job_lock`` 是緊貼開服務前的最後一道核對，
    它不讓開就什麼都不留。``carry_on``：做完自動接著做（#2114），記在每一份自己的資料夾。"""
    _clear_sent_notes(jobs)
    same = opening.same(jobs)
    chosen = _choose(jobs, opening, auto, asked, same)
    refuse_unsettled(jobs, [run.card for run in chosen.runs])
    ids = [uuid.uuid4().hex for _run in chosen.runs]
    batch = ids[0] if len(ids) > 1 else None if chosen.partner is None else chosen.partner.group
    try:
        written = [_write_inputs(jobs, opening, run, job_id, batch, same) for run, job_id in zip(chosen.runs, ids, strict=True)]
        for job_id in ids if carry_on else ():
            write_carry(jobs._dir(job_id))
        if after_job_lock is not None:
            after_job_lock()  # 查忙、寫快照的空檔裡關站或被判中斷就不開（#1742 HIGH-1 尾巴）
        _refuse_changed_settings(jobs, opening)
    except BaseException:
        for job_id in ids:
            shutil.rmtree(jobs._dir(job_id), ignore_errors=True)
        raise
    _clear_unsent(jobs, opening.scheme_id)
    if len(written) == 2:
        return jobs.view(_launch_both(jobs, written[0], written[1]))
    return jobs.view(_launch_one(jobs, written[0], chosen.partner))


Written = tuple[GradientJob, list[str]]


def _did_not_open(jobs: GradientJobs, job: GradientJob, error: Exception) -> bool:
    """有離開碼、或還沒走到開服務就寫檔失敗＝確定沒開；逾時又查不出來的回假，可能真的在跑。"""
    if isinstance(error, OSError):
        return True
    try:
        return jobs._exit(job.job_id, 0) is not None
    except (OSError, ValueError):
        return False


def _launch_one(jobs: GradientJobs, written: Written, partner: GradientJob | None) -> GradientJob:
    """只開一份。補進 ``partner`` 那一次的，確定沒開就把原因記在 ``partner``；沒有伴的照舊留一筆失敗的紀錄。"""
    job, arguments = written
    if partner is not None:
        _write_note(jobs, partner.job_id, _not_opened(job, NOT_SENT_TEXT, sent=False))
    try:
        opened = jobs._launch(job, "start", arguments, card=job.plan.request.gpu_index)
    except (LaunchFailed, OSError) as error:
        if partner is not None:
            missed = _did_not_open(jobs, job, error)
            _write_note(jobs, partner.job_id, _not_opened(job, str(error)) if missed else None)
            if missed:
                _drop(jobs, job.job_id)
        raise
    if partner is not None:
        _write_note(jobs, partner.job_id, None)
    return opened


def _launch_both(jobs: GradientJobs, first: Written, second: Written) -> GradientJob:
    """兩份各開一次，回開成的第一份；都開不起來才丟錯。送第一份之前先在它的紀錄記「第二份還沒送出」。"""
    opened: list[GradientJob] = []
    errors: list[Exception] = []
    missed: list[GradientJob] = []
    sent: list[str] = []
    for (job, arguments), waiting in ((first, second[0]), (second, None)):
        note = None if waiting is None else _not_opened(waiting, NOT_SENT_TEXT, sent=False)
        if missed:  # 第一份確定沒開：原因先寫進第二份自己的紀錄，再送
            note = _not_opened(missed[0], str(errors[0]))
        job = job.model_copy(update={"not_opened": note})
        try:
            opened.append(jobs._launch(job, "start", arguments, card=job.plan.request.gpu_index))
        except (LaunchFailed, OSError) as error:
            _LOG.warning("同一次的兩份裡有一份沒開起來：%s", error)
            errors.append(error)
            if _did_not_open(jobs, job, error):
                missed.append(job)
                continue
        sent.append(job.job_id)
    if sent and not (missed and missed[0].job_id == first[0].job_id):  # 第一份送出了：換成第二份的結果
        _write_note(jobs, first[0].job_id, _not_opened(missed[0], str(errors[-1])) if missed else None)
    for job in missed:
        _drop(jobs, job.job_id)
    if not opened:
        raise errors[0]
    return jobs._job(opened[0].job_id)


def job_extras(jobs: GradientJobs, job: GradientJob, folder: Path | None, progress: Mapping[str, object] | None,
               state: str, groups: Groups) -> dict[str, object]:
    """工作檢視多的那幾格。還在搜尋的多 ``search_now``：這一段現在算到哪（#2137）。其餘指定了卡的、或跟它同一次的舊紀錄
    才有：哪一次、從哪種材料開始、分數、同一次沒開起來的那一份。

    ``score``：``value`` 是現在給人看的分數，``final`` 是不是結果檔裡的最終分數；兩份都是最終的才比高低。搜尋跑完了、
    結果檔卻讀不到分數的，``value`` 是 None、``unreadable`` 是真，不拿進度裡的分數頂替。"""
    now = search_now(folder, progress, job.steps[-1].launched_at) if state in ("searching", "stopping") else {}
    if job.start_from is None and job.job_id not in groups.joined:
        return now
    note = groups.notes.get(job.job_id, job.not_opened)
    written, value = final_score(folder)
    ended = written or state in SEARCHED_STATES
    if not ended and folder is not None:
        value = search_score(folder, progress)
    return {**now, "group": job.group, "start_from": _old_start(jobs, job) if job.start_from is None else job.start_from,
            "score": {"value": value, "final": ended and value is not None, "unreadable": ended and value is None},
            **({} if note is None else {"not_opened": note.model_dump(mode="json")})}
