"""開一跑與看一跑，跟用哪一套算法無關的部分（#2208 M1 從 ``gradient_start``、``gradient_same`` 原樣搬出）。

- 送出去沒回應的那一步（#2095）：准跑記號的放、撤銷，開服務丟錯之後查它到底起來了沒有，要開新的之前先收掉殘留的記號；
- 忙碌與「預覽之後改過了」兩種拒收；
- 哪幾份是同一次、哪幾份沒真的開始（:func:`read_groups`，只讀不改），與工作檢視多的那幾格（:func:`job_extras`）；
- 同一次的一份或兩份真的送出去（:func:`launch_runs`）：快照都寫好才送，沒開成的那一份記在另一份上，不收回已經開的。

直接求解的開跑在 :mod:`aosr.gui.gradient_direct`；舊流程的開跑留在 ``gradient_start``（停掛，不再有人叫得到）。
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from aosr.config.material_gradient import MOUNT_RIGID, NONE_TARGET, MaterialGradientSettings, with_max_steps
from aosr.gradient.fixed_surfaces import listed_material_ids
from aosr.gradient.start_config import SETTINGS_CHANGED_TEXT, presets_table, reachable_families
from aosr.gui.gradient_cards import ActionRefused, unit_card
from aosr.gui.gradient_exec import LostExit, StepExit, classify_launch_error, launch_timed_out, take, write_exit
from aosr.gui.gradient_plan import SearchPlan, fixed_depths, library_depth_targets
from aosr.gui.gradient_progress import final_score, search_now, search_score
from aosr.gui.gradient_records import GradientJob, JobBusy, NotOpened, job_admitted, only_settings_changed
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.gui.systemd_launcher import LaunchFailed
from aosr.gui.wall_words import face_words
from aosr.gui.zone_block_names import face_labels
from aosr.gui.zone_construction import OriginalReader
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import DepthTargets
from aosr.gui.zone_map import zone_map
from aosr.gui.zone_result import baseline_warning
from aosr.materials.library import LibraryEntry, builtin_entries, load_user_library
from aosr.materials.search_library import with_user_materials
from aosr.reporting.scheme import Scheme

if TYPE_CHECKING:
    from aosr.gui.gradient_jobs import GradientJobs

Presets = tuple[str | None, ...]
_LOG = logging.getLogger(__name__)
NOT_SENT_TEXT: Final = "網頁中斷了，這一份還沒送出。"
NOT_STARTED_TEXT: Final = "開服務沒有回應，後來查明沒有開始。"
UNSETTLED_TEXT: Final = "一時查不到有沒有在跑，先不能再開"
# 搜尋本身已經跑完的狀態（終點怎樣都不影響搜尋的結果）。
SEARCHED_STATES: Final = frozenset(("searched", "endpoint_running", "endpoint_stopping", "endpoint_stopped", "endpoint_interrupted",
                                    "endpoint_failed", "endpoint_blocked", "done"))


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


def plan_reachable(plan: SearchPlan, settings: MaterialGradientSettings) -> frozenset[str]:
    """這一跑搜尋走得到的家族：交給搜尋的每一片照計畫的准用清單（就是交給命令列的 ``--allowed``），沒清單的片＝全部家族
    （:func:`~aosr.gradient.start_config.reachable_families`）。"""
    search = [surface for surface, mode in zip(plan.surfaces, plan.modes, strict=True) if mode == "search"]
    return reachable_families(settings, search, plan.allowed, plan.fixed_surfaces.values())


def plan_view(scheme: Scheme, design: DesignSettings | None, plan: SearchPlan, entries: tuple[LibraryEntry, ...],
              targets: DepthTargets, labels: Mapping[str, str], original: OriginalReader) -> dict[str, object]:
    """一份搜尋計畫給畫面看的那幾格：材料的名字、牆名、每一面的位置、房間圖、固定區的深度，與結果頁會把哪些區當成沒動。"""
    known = (*builtin_entries(), *entries)
    named = None if design is None else design.original_scheme_id
    return {"labels": dict(labels),
            # 牆名跟著方案走（#1134）：定得出前牆時叫前後左右。
            "wall_names": face_words(scheme),
            # 每一面的字母、名字與在平面上的那一段（#2110）：小俯視圖與可轉的 3D 用，跟 03 同一份。
            "face_labels": face_labels(scheme.model_dump(mode="json"), scheme.scene.room_m),
            "fixed_depths": fixed_depths(plan, scheme, design, targets),
            # 開跑之前先講結果頁會把哪些區當成沒動（#1128）：要指原方案就在跑幾個小時之前指。
            "baseline_warning": baseline_warning(scheme, design, rigid=plan.request.mount == MOUNT_RIGID, library=known, planned=plan.allowed),
            # 原本的房間指了哪一份（最佳化材料頁左欄那一行；沒指是 None）。
            "original_scheme_id": named,
            # 房間圖（跟「03 材料」同一套號碼，取代代號表；老闆 11-29）。
            "zone_map": zone_map(scheme, design, plan, known, frozenset(entry.id for entry in builtin_entries()), labels,
                                 original(named) if named else None)}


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


def refuse_unsettled(jobs: GradientJobs, card: int | None) -> None:
    """拿到開跑鎖、還沒列服務查忙之前先叫：這張卡（None＝每一張）留下的准跑記號，不管哪個網頁送的，服務不在就撤銷，撤銷不掉就不開。
    順序不能倒：記號不是這裡拿走（它再也不會跑），就是它起來時拿走了，之後列的服務清單一定看得到它。服務在的不動，由查忙擋。"""
    folder = jobs.launcher.permits()
    try:
        left = sorted(folder.iterdir()) if folder.is_dir() else []
        for permit in left:
            if (card is None or unit_card(permit.name) in (None, card)) and not jobs.launcher.is_active(permit.name):
                revoke(permit)
    except OSError as error:
        raise LaunchFailed(UNSETTLED_TEXT) from error


# ---- 同一次的幾份 ----

@dataclass(frozen=True)
class Groups:
    """現在有哪幾次。``dead``：沒開始、也沒有搜尋資料的那幾份 → 清單上由哪一份代表它（同一次的另一份；兩份都沒開始的，
    是這份方案後來再開的那一次；都沒有是 None）。
    ``notes``：每一份該不該講「另一份沒開起來」。``joined``：有伴、但自己沒記起點的舊紀錄。
    ``alive``：每一次真的在的那幾份；只收准動的，配對、份數與正式比較都從這裡拿。"""

    dead: dict[str, GradientJob | None]
    notes: dict[str, NotOpened | None]
    joined: frozenset[str]
    alive: dict[str, list[GradientJob]]

    @property
    def hidden(self) -> frozenset[str]:
        """清單上不單獨列的：原因已經寫在另一份上，或後來又開過了。"""
        return frozenset(job_id for job_id, partner in self.dead.items() if partner is not None)


def has_data(directory: Path) -> bool:
    """這個資料夾真的跑過東西：搜尋資料夾裡有任何東西、或服務那一層寫過輸出檔（一起來就開檔）。"""
    root, steps = directory / "root", directory / "steps"
    return (root.is_dir() and any(root.iterdir())) or (steps.is_dir() and any(steps.glob("*.log")))


def never_started(jobs: GradientJobs, job: GradientJob) -> bool:
    """確定沒開始：只有開跑那一步、什麼都沒寫、服務不在、也沒有真的離開碼。服務查不到、檔案讀不開就是還不確定，不算。"""
    if job.batch is None or len(job.steps) != 1:
        return False
    try:
        if has_data(jobs._dir(job.job_id)):
            return False
        state, record = jobs._step_state(job, 0)
    except (LaunchFailed, OSError, ValueError, subprocess.TimeoutExpired):
        return False
    return state != "running" and (record is None or (record.exit_code is None and not isinstance(record, LostExit)))


def not_opened(job: GradientJob, detail: str, *, sent: bool = True) -> NotOpened:
    return NotOpened(card=job.plan.request.gpu_index, start_from=job.start_from or {}, detail=detail,
                     job_id=None if sent else job.job_id)


def _note(jobs: GradientJobs, job: GradientJob) -> NotOpened:
    record = jobs._exit(job.job_id, 0)
    return not_opened(job, NOT_STARTED_TEXT if record is None or record.error is None else record.error)


def read_groups(jobs: GradientJobs, found: Sequence[GradientJob]) -> Groups:
    """只讀不改：``found`` 裡哪幾份是同一次、哪幾份沒真的開始。真的有另一份在，記在紀錄裡的「沒開起來」就不算數。
    只准看的（舊版、新舊混在一起）跟直解的分開算：它記的 ``batch`` 不管指到誰，都不算同一次（#2208）。"""
    dead: dict[str, GradientJob | None] = {}
    notes: dict[str, NotOpened | None] = {}
    joined: set[str] = set()
    groups: dict[tuple[bool, str], list[GradientJob]] = {}
    newest: dict[str, GradientJob] = {}  # 每份方案最近開的那一份（``found`` 是新的在前）
    for job in found:
        groups.setdefault((job_admitted(jobs._dir(job.job_id)), job.group), []).append(job)
        newest.setdefault(job.scheme_id, job)
    alive: dict[str, list[GradientJob]] = {}
    for (admitted, group), members in groups.items():
        gone = [job for job in members if never_started(jobs, job)]
        left = [job for job in members if job not in gone]
        if admitted:
            alive[group] = left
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


# ---- 開一份或兩份（#2081；舊流程與直解共用） ----

def drop_unsent(jobs: GradientJobs, job_id: str) -> None:
    """清掉只準備到一半的資料夾。有 ``job.json`` 的一律不碰：送出前就會寫，那個服務可能晚一點才起來。
    呼叫端要有持有證明：剛才自己開的，或直解工作的紀錄上記著它（舊工作記的不算，由呼叫端擋）。"""
    directory = jobs._dir(job_id)
    if directory.is_dir() and not (directory / "job.json").is_file() and not has_data(directory):
        shutil.rmtree(directory, ignore_errors=True)


def write_note(jobs: GradientJobs, job_id: str, note: NotOpened | None) -> None:
    """改這一份記的「另一份沒開起來」。寫不進去只留記錄：服務已經開了，殘留的記號遇到真的在的另一份就不算數。"""
    try:
        job = jobs._job(job_id)
        if job.not_opened != note and job_admitted(jobs._dir(job_id)):
            jobs._save(job.model_copy(update={"not_opened": note}))
    except OSError:
        _LOG.warning("同一次的另一份沒開起來，原因寫不進 %s", job_id, exc_info=True)


def _was_sent(jobs: GradientJobs, job_id: str) -> bool:
    """確定這一份的服務真的開了：寫過東西（一起來就開輸出檔）、還在跑或有離開碼。查不到、或只是準備好還沒開的都不算。"""
    try:
        job = jobs._job(job_id)
        if not job.steps:
            return False
        if has_data(jobs._dir(job_id)):
            return True
        state, record = jobs._step_state(job, 0)
    except (LaunchFailed, OSError, ValueError, subprocess.TimeoutExpired):
        return False
    return state == "running" or (record is not None and (record.exit_code is not None or isinstance(record, LostExit)))


def _not_sent_is_stale(jobs: GradientJobs, job: GradientJob) -> bool:
    """這一份還記著「另一份還沒送出」，其實另一份已經送出了：兩份送完、網頁在回寫之前中斷才會這樣（#2095）。"""
    return job.not_opened is not None and job.not_opened.job_id is not None and _was_sent(jobs, job.not_opened.job_id)


def clear_sent_notes(jobs: GradientJobs) -> None:
    """清掉上面那種殘留的記號。呼叫端拿著開跑鎖與工作鎖；只在真的要開跑時叫，看清單不清（:func:`read_groups` 本來就不算它）。"""
    for job in jobs._jobs():
        if job_admitted(jobs._dir(job.job_id)) and _not_sent_is_stale(jobs, job):
            write_note(jobs, job.job_id, None)


def clear_unsent(jobs: GradientJobs, scheme_id: str) -> None:
    """真的要開之前（兩把鎖都在手上）收掉這份方案上次準備好、還沒送出網頁就中斷的資料夾。"""
    for job in jobs._jobs():
        if (job.scheme_id == scheme_id and job.not_opened is not None and job.not_opened.job_id is not None
                and job_admitted(jobs._dir(job.job_id))):
            drop_unsent(jobs, job.not_opened.job_id)


Written = tuple[GradientJob, list[str]]


def _did_not_open(jobs: GradientJobs, job: GradientJob, error: Exception) -> bool:
    """有離開碼、或還沒走到開服務就寫檔失敗＝確定沒開；逾時又查不出來的回假，可能真的在跑。"""
    if isinstance(error, OSError):
        return True
    try:
        return jobs._exit(job.job_id, 0) is not None
    except (OSError, ValueError):
        return False


def launch_runs(jobs: GradientJobs, written: Sequence[Written], partner: GradientJob | None) -> GradientJob:
    """快照都寫好的一份或兩份，照順序開；回開成的第一份。``partner``：只開一份時要併進去的那一份（它那一次）。"""
    return _launch_both(jobs, written[0], written[1]) if len(written) == 2 else _launch_one(jobs, written[0], partner)


def _launch_one(jobs: GradientJobs, written: Written, partner: GradientJob | None) -> GradientJob:
    """只開一份。補進 ``partner`` 那一次的，確定沒開就把原因記在 ``partner``；沒有伴的照舊留一筆失敗的紀錄。"""
    job, arguments = written
    if partner is not None:
        write_note(jobs, partner.job_id, not_opened(job, NOT_SENT_TEXT, sent=False))
    try:
        opened = jobs._launch(job, "start", arguments, card=job.plan.request.gpu_index)
    except (LaunchFailed, OSError) as error:
        if partner is not None:
            missed = _did_not_open(jobs, job, error)
            write_note(jobs, partner.job_id, not_opened(job, str(error)) if missed else None)
            if missed:
                drop_unsent(jobs, job.job_id)
        raise
    if partner is not None:
        write_note(jobs, partner.job_id, None)
    return opened


def _launch_both(jobs: GradientJobs, first: Written, second: Written) -> GradientJob:
    """兩份各開一次，回開成的第一份；都開不起來才丟錯。送第一份之前先在它的紀錄記「第二份還沒送出」。"""
    opened: list[GradientJob] = []
    errors: list[Exception] = []
    missed: list[GradientJob] = []
    sent: list[str] = []
    for (job, arguments), waiting in ((first, second[0]), (second, None)):
        note = None if waiting is None else not_opened(waiting, NOT_SENT_TEXT, sent=False)
        if missed:  # 第一份確定沒開：原因先寫進第二份自己的紀錄，再送
            note = not_opened(missed[0], str(errors[0]))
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
        write_note(jobs, first[0].job_id, not_opened(missed[0], str(errors[-1])) if missed else None)
    for job in missed:
        drop_unsent(jobs, job.job_id)
    if not opened:
        raise errors[0]
    return jobs._job(opened[0].job_id)


# ---- 工作檢視 ----

def engine_settings(settings: MaterialGradientSettings, plan: SearchPlan, presets: Presets,
                    entries: Sequence[LibraryEntry]) -> MaterialGradientSettings:
    """命令列真的拿去跑的那一份設定：設定檔接上這一場用得到的使用者材料、換成指定的步數（``cli._start_materials`` 同三步）。
    設定指紋算的是這一份，不是設定檔本身。"""
    required = listed_material_ids(plan.surfaces, plan.allowed, plan.fixed_surfaces, presets)
    merged = with_user_materials(settings, presets_table(), entries, required=required).settings
    return merged if plan.request.max_steps is None else with_max_steps(merged, plan.request.max_steps)


def start_names(settings: MaterialGradientSettings, entries: Sequence[LibraryEntry], plan: SearchPlan) -> dict[str, str]:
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
        return start_names(engine_settings(jobs.search_settings(), job.plan, job.plan.presets, entries), entries, job.plan)
    except (OSError, ValueError):
        return {}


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
