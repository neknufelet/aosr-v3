"""開一跑與看一跑，跟用哪一套算法無關的部分（#2208 M1 從 ``gradient_start``、``gradient_same`` 原樣搬出）。

- 送出去沒回應的那一步（#2095）：准跑記號的放、撤銷，開服務丟錯之後查它到底起來了沒有，要開新的之前先收掉殘留的記號；
- 忙碌與「預覽之後改過了」兩種拒收；
- 哪幾份是同一次、哪幾份沒真的開始（:func:`read_groups`，只讀不改），與工作檢視多的那幾格（:func:`job_extras`）。

直接求解的開跑在 :mod:`aosr.gui.gradient_direct`；舊流程的開跑留在 ``gradient_start``（停掛，不再有人叫得到）。
"""
from __future__ import annotations

import logging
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
from aosr.gui.gradient_records import GradientJob, JobBusy, NotOpened, only_settings_changed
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
    ``notes``：每一份該不該講「另一份沒開起來」。``joined``：有伴、但自己沒記起點的舊紀錄。"""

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
    return NotOpened(card=job.plan.request.gpu_index or 0, start_from=job.start_from or {}, detail=detail,
                     job_id=None if sent else job.job_id)


def _note(jobs: GradientJobs, job: GradientJob) -> NotOpened:
    record = jobs._exit(job.job_id, 0)
    return not_opened(job, NOT_STARTED_TEXT if record is None or record.error is None else record.error)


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
        gone = [job for job in members if never_started(jobs, job)]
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
