"""按一次開始挑材料，開一份還是兩份、各在哪張卡、從哪裡開始（#2081）。

「自動」照這一刻空著的卡分：兩張都空就開兩份（第 1 份照設定的起點，第 2 份照 ``second_start``），只空一張就開一份；
同樣輸入的某一種起點正在跑，就只開還沒在跑的那一種。指定了卡、或這台只有一張卡時照舊只開一份。

:func:`open_searches` 整支在開跑鎖與工作鎖裡跑：數卡、查忙、比對跑過沒有、寫快照、開服務之間沒有別人插得進來。
兩份的快照都寫好才開服務；其中一份確定開不起來就清掉它的資料夾，原因記在開成的那一份（``not_opened``）。
開服務逾時、分不出開了沒有的那一份留著（可能真的在跑），也不再開一次。
"""
from __future__ import annotations

import logging
import shutil
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from aosr.config.material_gradient import NONE_TARGET, MaterialGradientSettings, is_fixed_target
from aosr.gui.gradient_cards import UNCOUNTED_TEXT, ActionRefused, CardRefused, Running, blocker, selectable
from aosr.gui.gradient_plan import SearchPlan, library_depth_targets, start_arguments
from aosr.gui.gradient_progress import search_score
from aosr.gui.gradient_records import GradientJob, JobBusy, NotOpened, write_snapshot_atomic, write_text_atomic
from aosr.gui.gradient_same import Presets, SameRuns, SearchInput
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.gui.second_start import no_second_reason, second_start, start_families
from aosr.gui.systemd_launcher import LaunchFailed
from aosr.gui.zone_design import DesignSettings
from aosr.materials.library import LibraryEntry, dump_user_library
from aosr.reporting.scheme import Scheme

if TYPE_CHECKING:
    from aosr.gui.gradient_jobs import GradientJobs

_LOG = logging.getLogger(__name__)
# 同樣輸入、同樣起點已經跑完時：ask＝先問、什麼都不開；new＝只開還沒跑過的起點；all＝照樣再跑。
Repeat = Literal["ask", "new", "all"]
Which = Literal[1, 2]


class RepeatFound(ActionRefused):
    """要開的裡面有同樣輸入、同樣起點已經跑完的：會得到一樣的結果，先問人。"""

    def __init__(self, found: Mapping[Which, str], fresh: Sequence[Which]) -> None:
        which = "兩份都跑過了" if len(found) == 2 else "這一份跑過了" if not fresh else "其中一份跑過了"
        super().__init__(f"{which}，再跑會得到一樣的結果")
        self.found, self.fresh = dict(found), tuple(fresh)

    def extra(self) -> dict[str, object]:
        return {"repeat": {"done": [{"which": which, "job_id": job_id} for which, job_id in self.found.items()],
                           "fresh": list(self.fresh)}}


@dataclass(frozen=True)
class Opening:
    """這一次要開的搜尋，輸入都核過了；``plan`` 的起點是第 1 份的。"""

    scheme_id: str
    text: str
    scheme: Scheme
    design: DesignSettings | None
    plan: SearchPlan
    entries: tuple[LibraryEntry, ...]
    surrogate: Path
    settings: MaterialGradientSettings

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
    return {"auto": {"runs": [{"card": run.card, "start": start_families(run.presets, opening.plan, opening.settings)}
                              for run in shares.runs], "why": shares.why}}


def refuse_busy(jobs: GradientJobs, card: int | None) -> None:
    """要在這張卡開搜尋（None＝要整台）而有別的在算就丟 :class:`JobBusy`，帶著擋住的那一件在哪張卡。"""
    busy = jobs.cards.conflicting(card)
    if busy is not None:
        raise JobBusy(busy, card=jobs.cards.blocked_on(card))


def _repeat(same: SameRuns, starts: Mapping[Which, Presets], cards: Sequence[int | None], repeat: Repeat) -> tuple[Run, ...]:
    """照 ``repeat`` 決定真的要開哪幾份：``starts`` 是還沒在跑的起點，照順序配到 ``cards``。"""
    def deal(chosen: Mapping[Which, Presets]) -> tuple[Run, ...]:
        return tuple(Run(which, presets, card) for (which, presets), card in zip(chosen.items(), cards, strict=False))

    if repeat == "all":
        return deal(starts)
    done = {which: found[0].job_id for which, presets in starts.items() if (found := same.finished(presets))}
    fresh = {which: presets for which, presets in starts.items() if which not in done}
    planned = deal(starts)
    if repeat == "ask":
        met = {run.which: done[run.which] for run in planned if run.which in done}
        if met:
            raise RepeatFound(met, tuple(fresh))
        return planned
    if not fresh:
        raise ActionRefused("沒有還沒跑過的起點，這次沒有開跑")
    return deal(fresh)


def _joined(jobs: GradientJobs, same: SameRuns, plan: SearchPlan, settings: MaterialGradientSettings, which: Which) -> str | None:
    """只補開一份時，跟同樣輸入、另一種起點的那一份算同一次；它已經有伴就不併。"""
    other = next((presets for key, presets in _starts(plan, settings).items() if key != which), None)
    if other is None:
        return None
    groups = [job.group for job in jobs._jobs()]
    return next((job.group for job in (*same.running(other), *same.finished(other)) if groups.count(job.group) == 1), None)


def _choose(jobs: GradientJobs, opening: Opening, auto: bool, repeat: Repeat) -> tuple[tuple[Run, ...], str | None]:
    """這一刻要開哪幾份、併進哪一次（None＝自己新的一次）。開不了就丟原因，什麼都還沒寫。"""
    request, same = opening.plan.request, opening.same(jobs)
    cards = jobs.cards.now() if auto else None
    if auto and cards is None:  # 只有看過兩張卡的畫面會要自動分卡：一時數不到就講，不默默改成佔整台的一份
        raise CardRefused(UNCOUNTED_TEXT)
    if not selectable(cards):
        jobs.cards.check(request)  # 指定了卡：等鎖的這段時間卡可能不見了，寫工作之前再數一次（#2080）
        refuse_busy(jobs, request.gpu_index)
        return _repeat(same, {1: opening.plan.presets}, (request.gpu_index,), repeat), None
    shares = _shares(opening.plan, opening.settings, cards, running := jobs._running_cards(), same)
    if not shares.free:
        whole = next((who for who, card in running if card is None), None)
        raise JobBusy(whole or running[0][0], text=None if whole else "每張卡都有搜尋在跑，等其中一份做完或先停掉")
    if not shares.idle:
        raise JobBusy(shares.same or "", text=f"{shares.why}，沒有再開一份")
    runs = _repeat(same, shares.idle, shares.free, repeat)
    return runs, _joined(jobs, same, opening.plan, opening.settings, runs[0].which) if len(runs) == 1 else None


def _start_from(opening: Opening, plan: SearchPlan) -> dict[str, str]:
    """每一面交給搜尋的從哪種材料開始（顯示名；不貼照寫）。"""
    labels = library_depth_targets(opening.settings, opening.entries).labels
    found = {}
    for surface, mode, preset in zip(plan.surfaces, plan.modes, plan.presets, strict=True):
        if mode == "search":
            family = None if preset is None else opening.settings.family_of(preset)
            found[surface] = labels.get(NONE_TARGET, "不貼") if family is None else labels.get(family.id, family.id)
    return found


def _write_inputs(jobs: GradientJobs, opening: Opening, run: Run, job_id: str, batch: str | None) -> tuple[GradientJob, list[str]]:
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
                 "--engine-commit", jobs.engine_commit, "--compute-check"]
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
                      batch=batch, start_from=None if run.card is None else _start_from(opening, plan))
    return job, [*arguments, *start_arguments(plan)]


def open_searches(jobs: GradientJobs, opening: Opening, *, auto: bool, repeat: Repeat,
                  after_job_lock: Callable[[], None] | None = None) -> dict[str, object]:
    """開一份或兩份，回開成的第一份；呼叫端已經拿著開跑鎖與工作鎖。``after_job_lock`` 是緊貼開服務前的最後一道核對，
    它不讓開就什麼都不留。"""
    runs, joined = _choose(jobs, opening, auto, repeat)
    ids = [uuid.uuid4().hex for _run in runs]
    batch = ids[0] if len(runs) > 1 else joined
    try:
        written = [_write_inputs(jobs, opening, run, job_id, batch) for run, job_id in zip(runs, ids, strict=True)]
        if after_job_lock is not None:
            after_job_lock()  # 查忙、寫快照的空檔裡關站或被判中斷就不開（#1742 HIGH-1 尾巴）
    except BaseException:
        for job_id in ids:
            shutil.rmtree(jobs._dir(job_id), ignore_errors=True)
        raise
    if len(written) == 1:
        job, arguments = written[0]
        return jobs.view(jobs._launch(job, "start", arguments, card=runs[0].card))
    return jobs.view(_launch_both(jobs, written))


def _launch_both(jobs: GradientJobs, written: Sequence[tuple[GradientJob, list[str]]]) -> GradientJob:
    """兩份各開一次，回開成的第一份；都開不起來才丟錯。"""
    opened: list[GradientJob] = []
    errors: list[Exception] = []
    lost: tuple[GradientJob, Exception] | None = None
    for job, arguments in written:
        try:
            opened.append(jobs._launch(job, "start", arguments, card=job.plan.request.gpu_index))
        except (LaunchFailed, OSError) as error:
            _LOG.warning("同一次的兩份裡有一份沒開起來：%s", error)
            errors.append(error)
            # 有離開碼、或還沒走到開服務就寫檔失敗＝確定沒開，清掉；逾時又查不出來的留著，可能真的在跑。
            if isinstance(error, OSError) or jobs._exit(job.job_id, 0) is not None:
                shutil.rmtree(jobs._dir(job.job_id), ignore_errors=True)
                lost = (job, error)
    if not opened:
        raise errors[0]
    if lost is None:
        return opened[0]
    missed, reason = lost
    kept = opened[0].model_copy(update={"not_opened": NotOpened(
        card=missed.plan.request.gpu_index or 0, start_from=missed.start_from or {}, detail=str(reason))})
    jobs._save(kept)
    return kept


def job_extras(job: GradientJob, folder: Path | None, progress: Mapping[str, object] | None) -> dict[str, object]:
    """工作檢視多的那幾格（指定了卡的才有）：哪一次、從哪種材料開始、現在交得出來的分數、同一次沒開起來的那一份。"""
    score = None if folder is None else search_score(folder, progress)
    return {**({} if job.start_from is None else {"group": job.group, "start_from": job.start_from, "score": score}),
            **({} if job.not_opened is None else {"not_opened": job.not_opened.model_dump(mode="json")})}
