"""最佳化材料頁的預覽與開跑，只走直接求解（#2208 M1）。

分區頁上的每一種設定（准用清單、可調範圍、深度上限、背後換材料、左右對稱、固定區）都照單交給計算；直接求解排不出來的
（:class:`aosr.gradient.direct_plan.UnsupportedDirectScheme`）當場講明，不默默丟掉、也不改走別的算法。

**預覽**　讀現在的方案、設計設定與材料庫，排出搜尋計畫、連每一片切在哪都排一次，把整份內容（快照、參數、設定與程式指紋、會開哪幾份、
已經跑完的同一份、確認碼）存成 ``gradient-plans/<plan_id>.json`` 才回覆；``plan_id`` 就是那份內容的雜湊，內容一樣就是同一份。

**會開哪幾份**　有兩張以上的卡、又沒指定用哪一張：空著的卡各開一份，第 2 份從別種材料開始（:mod:`aosr.gui.second_start`），兩份算同一次
（``batch`` 相同）。指定了卡、用處理器、只有一張卡：一次一份。只開一份時，同一題（除了從哪種材料開始、用哪張卡，其餘都一樣）
已經有一份從別種材料開始、還沒有伴的，就跟它算同一次，畫面才比得到兩份的 04。裡面有跑完過的先問：「只開沒跑過的」照樣併進那一次，
「全部重跑」是新的一次。沒有開得了的就一個動作都不給。

**開跑**　只收預覽的代號、選哪個動作、要不要自動接到 04、確認碼。整段拿著整台共用的開跑鎖：

1. 這一份預覽已經送出過就回原來那個工作（連按、回覆遺失重送都一樣），不再開；
2. 照現在的內容重新預覽一次，跟按下的那一份不同（空著的卡變了也算）就不開，附新的預覽；
3. 別份預覽開的同一個搜尋正在跑，也回那一個；已經跑完的要先確認；別的計算在跑就不開；
4. 先記「這份預覽送出的是哪幾個工作」再開服務。中途當掉的，下次按只有確定那幾個服務都沒跑過、也不會再跑，才重開；
   兩份只送出一份的，再預覽一次補得開另一份。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.material_gradient import NONE_TARGET, MaterialGradientSettings, fixed_target_id, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient.direct_cuts import WallCuts, wall_cuts
from aosr.gradient.direct_plan import SearchRoom, SearchSetup, UnsupportedDirectScheme, bare_start, checked_room, search_setup, this_run
from aosr.gradient.fixed_surfaces import fixed_targets_of
from aosr.gradient.result_documents import StartRequest
from aosr.gui.gradient_cards import UNCOUNTED_TEXT, ActionRefused, CardRefused, Running, blocker, selectable
from aosr.gui.gradient_carry import write_carry
from aosr.gui.gradient_exec import LostExit
from aosr.gui.gradient_launch import (
    SEARCHED_STATES, clear_sent_notes, clear_unsent, launch_runs, plan_view, read_groups, refuse_busy, refuse_unsettled,
)
from aosr.gui.gradient_page import without_codes
from aosr.gui.gradient_plan import (
    DEFAULT_MOUNT, DepthTooShallow, DirectPlan, DirectRequest, PlanRefused, SearchPlan, cache_arguments, library_depth_targets, start_arguments, zone_of,
)
from aosr.gui.gradient_progress import StopAsks
from aosr.gui.gradient_records import (
    DIRECT_JOB_VERSION, GradientJob, JobBusy, ReadOnlyJob, StartedWith, dispatch_fingerprint, input_version, write_snapshot_atomic,
    write_text_atomic,
)
from aosr.gui.gradient_resumable import CannotResume, program_now
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.gui.own_files import managed_cache_root
from aosr.gui.second_start import no_second_reason, second_start
from aosr.gui.systemd_launcher import LaunchFailed
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.gui.zone_construction import OriginalReader
from aosr.gui.zone_design import DesignSettings, file_words
from aosr.gui.zone_limits import DepthTargets, zone_words
from aosr.materials.library import LibraryEntry, dump_user_library
from aosr.materials.search_library import SearchMaterials, user_fixed_entries
from aosr.reporting.scheme import Scheme
from aosr.reporting.scheme_coordinates import scheme_slab_room

if TYPE_CHECKING:
    from aosr.gui.gradient_jobs import AutoOriginal, GradientJobs

_LOG = logging.getLogger(__name__)
PLANS_DIR: Final = "gradient-plans"
PLAN_VERSION: Final = "aosr.gui.gradient_plan.v1"
_SHA256: Final = r"^[0-9a-f]{64}$"
# fresh＝只開還沒跑過的起點；rerun＝這幾份都重跑。
ActionId = Literal["start", "fresh", "rerun"]
Execution = Literal["gpu", "local"]
# 計算裝置，第一個是預設（``local`` 是這台電腦的處理器）。顯卡用不了時照講，不會自己改用處理器。
SOLVED_ON: tuple[Execution, ...] = ("gpu", "local")
_FROZEN: Final = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
_STORED: Final = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

CPU_TEXT: Final = "用處理器算，可能要好幾天。"
SETTINGS_COPY: Final = "search-settings.toml"
_SECONDS_PER_HOUR: Final = 3600
_MOST_TEMPLATE_HOURS: Final = 8760  # 一年；只擋填錯的（再大換成秒會溢位），不是建議值
_TEMPLATE_LIMIT: Final = re.compile(r"(?ms)(^\[templates\][^\n]*\n(?:(?!^\[).)*?^max_seconds[ \t]*=[ \t]*)\d[\d_]*")
CHANGED_TEXT: Final = "預覽之後有東西改過了，這次沒有開跑；已照現在的內容重新預覽，看過再按一次"
MOVED_TEXT: Final = "能用的卡剛變了，這次沒有開跑；已照現在的重新預覽，看過再按一次"
ALL_TAKEN_TEXT: Final = "每張卡都有搜尋在跑，等其中一份做完或先停掉"
SAME_GOING_TEXT: Final = "同樣的搜尋正在跑，不用再開"
REPEAT_TEXT: Final = "同樣的搜尋已經跑完，再跑會得到一樣的結果"
HALF_REPEAT_TEXT: Final = "其中一份已經跑完，再跑會得到一樣的結果"
_LOOK_AGAIN: Final = "看過新的預覽再按一次"


# ---- 送進來的 ----

class PlanParameters(BaseModel):
    """預覽時人選的那幾格；多一格就拒收。``execution``、``card`` 是伺服器給的代號，原樣送回；``execution`` 沒給就照預設，
    ``card`` 沒給就是自動。``template_hours`` 沒給就照搜尋設定檔。"""

    model_config = _FROZEN
    family: str | None = Field(default=None, min_length=1)
    mount: Literal["on_wall"] = "on_wall"
    max_steps: int | None = Field(default=None, ge=1)
    template_hours: float | None = Field(default=None, gt=0)
    max_depths: dict[str, dict[str, float]] = Field(default_factory=dict)
    execution: Execution | None = None
    card: int | None = Field(default=None, ge=0)


class PlanOrder(BaseModel):
    model_config = _FROZEN
    parameters: PlanParameters = PlanParameters()


class StartParameters(BaseModel):
    model_config = _FROZEN
    carry_on: bool = False


class StartOrder(BaseModel):
    """按下開始送的那幾格：按的是哪一份預覽、哪個動作。"""

    model_config = _FROZEN
    plan_id: str = Field(pattern=_SHA256)
    action: ActionId
    parameters: StartParameters = StartParameters()
    confirmation_id: str | None = Field(default=None, pattern=_SHA256)


# ---- 存下來的 ----

class PlannedRun(BaseModel):
    """會開的一份：整份搜尋參數（起點與哪張卡都在裡面），與每一片從哪種材料開始（顯示名）。"""

    model_config = _STORED
    plan: DirectPlan
    start_from: dict[str, str]

    @property
    def card(self) -> int | None:
        return self.plan.request.gpu_index

    @property
    def presets(self) -> tuple[str | None, ...]:
        return self.plan.presets

    def on(self, card: int | None) -> PlannedRun:
        request = self.plan.request.model_copy(update={"gpu_index": card})
        return self.model_copy(update={"plan": self.plan.model_copy(update={"request": request})})


class Offer(BaseModel):
    """一個按得下去的動作：會開哪幾份、跟哪一份工作算同一次（沒有是 None）；裡面有跑完過的才有確認碼。"""

    model_config = _STORED
    id: ActionId
    runs: tuple[PlannedRun, ...]
    joins: str | None
    confirmation_id: str | None


class PlanContent(BaseModel):
    """一份預覽的全部內容；``plan_id`` 就是它的雜湊。``plan``、``start_from`` 是照人選的那一種起點排的；真的會開的在 ``offers``。"""

    model_config = _STORED
    schema_version: Literal["aosr.gui.gradient_plan.v1"] = PLAN_VERSION
    scheme_id: str
    input_version: str
    parameters: PlanParameters
    plan: DirectPlan
    start_from: dict[str, str]
    dispatch: str = Field(pattern=_SHA256)
    started_with: StartedWith
    finished: tuple[str, ...]
    ended: tuple[str, ...]  # 同一個搜尋跑過、沒搜完就停了的那幾個：多一個就是新的一份預覽，按下去才會另開
    offers: tuple[Offer, ...]
    fewer_reason: str | None  # 兩張卡卻只開一份、或一份都開不了的原因
    scheme: str
    design: str | None
    library: str | None

    @property
    def plan_id(self) -> str:
        return _digest(self.model_dump(mode="json"))


class SentRecord(BaseModel):
    """這份預覽送出的是哪幾個工作；寫好才開服務。"""

    model_config = _STORED
    plan_id: str = Field(pattern=_SHA256)
    job_ids: tuple[Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")], ...] = Field(min_length=1)


def _digest(document: object) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


class PlanChanged(ActionRefused):
    """現在的內容跟按下的那一份預覽不同；``parameters`` 照原本選的重新預覽。"""

    def __init__(self, parameters: PlanParameters | None, text: str = CHANGED_TEXT) -> None:
        super().__init__(text)
        self.parameters = parameters


class NeedsConfirmation(PlanChanged):
    """同樣的搜尋已經跑完，要帶確認碼才再跑一次。"""

    def __init__(self, parameters: PlanParameters) -> None:
        super().__init__(parameters, REPEAT_TEXT)


# ---- 預覽 ----

class Prepared(NamedTuple):
    """排好的一份：存檔的內容，與畫面另外要的那幾格。``original`` 是程式替這一跑定的原牆（``gradient_jobs.AutoOriginal``），開跑時
    另存一個檔；它不進存檔的內容也不寫進設計設定，貼過的與從沒貼過的才是同一份計畫，預覽與細節也才講同一句提醒（#2260）。"""

    content: PlanContent
    scheme: Scheme
    design: DesignSettings | None
    entries: tuple[LibraryEntry, ...]
    targets: DepthTargets
    reader: OriginalReader
    materials: SearchMaterials
    notes: tuple[str, ...]
    original: AutoOriginal | None


def _check_room(room: SearchRoom, cuts: WallCuts, places: Mapping[str, str]) -> None:
    """切面放不放得進這間房：跟計算行程交給網格的同一道檢查（面片、切面、深度上限、喇叭與座位）。頻率軸要排好評分才知道，
    這裡只放一個合法的數字佔位，不核。對不上的牆寫畫面上的叫法。"""
    try:
        scheme_slab_room(room.scheme, cuts.slabs, frequencies_hz=(FEM_GEOMETRIC_CROSSOVER_CAP_HZ,), source_version="preview")
    except ValueError as error:
        text = str(error)
        for (surface, zone), name in room.names.items():
            text = text.replace(f"面片 {surface.wall_name()} {zone!r}", places.get(name, name))
        raise UnsupportedDirectScheme(f"切面跟這間房對不上：{text}") from error


def _check_direct(jobs: GradientJobs, scheme: Scheme, plan: DirectPlan, materials: SearchMaterials, entries: tuple[LibraryEntry, ...],
                  places: Mapping[str, str]) -> SearchSetup:
    """跟計算行程開跑時同一支排一次設定、切面與房間輸入：排不出來就當場講是哪一區，不等按下開始才失敗。不切網格、不求解。
    回計算行程會看到的那一份設定。"""
    inputs = StartRequest(
        input_version="preview", scheme_path="", purpose=scheme.purpose, settings_path="", capabilities_path=str(jobs.capabilities),
        presets=plan.presets, mount=plan.request.mount, fixed_surfaces=plan.fixed_surfaces, max_depths=plan.max_depths,
        device=plan.request.device, max_steps=plan.request.max_steps, allowed_targets=plan.allowed, ties=plan.ties, ranges=plan.ranges)
    try:
        room = checked_room(bare_start(scheme, inputs), capabilities=load_capabilities(jobs.capabilities),
                            directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), purpose=scheme.purpose)
        fixed = user_fixed_entries([fixed_target_id(target) for target in fixed_targets_of(plan.allowed)], entries)
        setup = search_setup(room, inputs, this_run(materials, inputs, fixed))
        _check_room(room, wall_cuts(setup), places)
        return setup
    except UnsupportedDirectScheme as error:
        if error.surface is None:
            raise
        raise UnsupportedDirectScheme(f"{places.get(error.surface, error.surface)}：{error.text}") from error


def _template_seconds(hours: float) -> int:
    """人填的小時數換成設定檔記的整數秒；太大、太小當場講。"""
    if hours > _MOST_TEMPLATE_HOURS:
        raise PlanRefused(f"換樣板最多幾小時填得太大，最多填 {_MOST_TEMPLATE_HOURS}（一年）")
    seconds = round(hours * _SECONDS_PER_HOUR)
    if seconds < 1:
        raise PlanRefused("換樣板最多幾小時填得太小，不到 1 秒")
    return seconds


def _timed(settings: MaterialGradientSettings, hours: float | None) -> MaterialGradientSettings:
    """換樣板那一段的時間上限換成人填的；沒填、或跟設定檔一樣就是原來那一份。"""
    if hours is None or (seconds := _template_seconds(hours)) == settings.templates.max_seconds:
        return settings
    return settings.model_copy(update={"templates": settings.templates.model_copy(update={"max_seconds": seconds})})


def _runs_on(asked: PlanParameters) -> Execution:
    execution = asked.execution or SOLVED_ON[0]
    if asked.card is not None and execution != "gpu":
        raise PlanRefused("用處理器算的時候不能選卡")
    return execution


def _executions(jobs: GradientJobs) -> list[dict[str, object]]:
    """「用哪個算」的選項；顯卡有兩張以上時另帶選卡那一格。"""
    found: list[dict[str, object]] = []
    for name in SOLVED_ON:
        if name == "local":
            found.append({"id": name, "label": "處理器", "warning": CPU_TEXT, "cards": []})
            continue
        cards = jobs.cards.refresh()
        listed: list[dict[str, object]] = [{"id": card, "label": f"卡 {card + 1}"} for card in cards] if selectable(cards) else []
        found.append({"id": name, "label": "顯卡", "warning": None, "cards": [{"id": None, "label": "自動"}, *listed] if listed else []})
    return found


def _short(label: str) -> str:
    """材料名只留前面那一段（「48K 玻璃棉（可調厚度與空腔）」→「48K 玻璃棉」），下拉選單才不會切字。"""
    return label.partition("（")[0].strip() or label


def _start_names(plan: SearchPlan, settings: MaterialGradientSettings, labels: Mapping[str, str], idle: frozenset[str]) -> dict[str, str]:
    """每一片交給搜尋的從哪種材料開始（顯示名；從原本的牆開始寫不貼那個名字）；計算行程不會搜的（``idle``）不列。"""
    found = {}
    for surface, mode, preset in zip(plan.surfaces, plan.modes, plan.presets, strict=True):
        if mode == "search" and surface not in idle:
            family = None if preset is None else settings.family_of(preset)
            code = NONE_TARGET if preset is None else preset if family is None else family.id
            found[surface] = labels.get(code, code)
    return found


class _Before(NamedTuple):
    """同一題以前開過的工作（新的在前），照現在的樣子分三種；從來沒真的跑起來的都不算。"""

    going: tuple[GradientJob, ...]
    finished: tuple[GradientJob, ...]
    ended: tuple[GradientJob, ...]


def _question(plan: DirectPlan) -> str:
    """同一題：除了從哪種材料開始、用哪張卡，其餘搜尋參數都一樣。步數比真的會跑的那個數字：沒填跟明寫預設值是同一題。"""
    request = plan.request.model_copy(update={"gpu_index": None, "family": None, "max_steps": None})
    return _digest(plan.model_copy(update={"presets": (), "family": "", "request": request}).model_dump(mode="json"))


def _before(jobs: GradientJobs, scheme_id: str, version: str, started: StartedWith, plan: DirectPlan) -> _Before:
    """同樣的輸入、設定與程式開過的同一題。呼叫端拿著工作鎖。"""
    question, kinds = _question(plan), dict[str, list[GradientJob]](going=[], finished=[], ended=[])
    for job in jobs._jobs():
        if (not job.steps or not isinstance(job.plan, DirectPlan) or job.started_with != started
                or (job.scheme_id, job.input_version) != (scheme_id, version) or _question(job.plan) != question):
            continue
        if jobs._state(job, jobs.folder(job), probe=False) in SEARCHED_STATES:
            kinds["finished"].append(job)
        elif jobs._step_state(job, len(job.steps) - 1)[0] == "running":
            kinds["going"].append(job)
        elif _ran(jobs, job):
            kinds["ended"].append(job)
    return _Before(**{kind: tuple(found) for kind, found in kinds.items()})


def _presets(jobs: Iterable[GradientJob]) -> frozenset[tuple[str | None, ...]]:
    return frozenset(job.plan.presets for job in jobs)


def _ids(jobs: Iterable[GradientJob], runs: Sequence[PlannedRun]) -> tuple[str, ...]:
    """這幾種起點開過的那幾份的代號。"""
    wanted = {run.presets for run in runs}
    return tuple(sorted(job.job_id for job in jobs if job.plan.presets in wanted))


def _idle(plan: DirectPlan, setup: SearchSetup) -> frozenset[str]:
    """網頁上交給搜尋、計算行程卻不會搜的那幾片（房間裡沒有牆面，#2243）。"""
    return frozenset(surface for surface, mode in zip(plan.surfaces, plan.modes, strict=True) if mode == "search") - setup.starts.keys()


def _second(jobs: GradientJobs, found: tuple[Scheme, DirectPlan, SearchMaterials, tuple[LibraryEntry, ...]], labels: Mapping[str, str],
            places: Mapping[str, str], idle: frozenset[str]) -> tuple[PlannedRun | None, str]:
    """第 2 種起點，或沒有的原因。它是程式挑的：排不出來就只開第 1 種，不把整間擋掉。"""
    scheme, plan, materials, entries = found
    presets = second_start(plan, materials.settings, idle=idle)
    if presets is None:
        return None, no_second_reason(plan, idle=idle)
    other = plan.model_copy(update={"presets": presets})
    try:
        _check_direct(jobs, scheme, other, materials, entries, places)
    except UnsupportedDirectScheme as error:
        return None, f"另一種起點排不出來：{error}"
    return PlannedRun(plan=other, start_from=_start_names(other, materials.settings, labels, idle)), ""


def _deal(runs: Iterable[PlannedRun], cards: Iterable[int | None]) -> tuple[PlannedRun, ...]:
    """照順序一份配一張卡；卡不夠的不開。"""
    return tuple(run.on(card) for run, card in zip(runs, cards, strict=False))


def _joins(jobs: GradientJobs, runs: Sequence[PlannedRun], starts: Sequence[PlannedRun], before: _Before) -> str | None:
    """只開一份時跟哪一份工作算同一次：同一題、從別種材料開始、在跑或跑完了、還沒有伴的；這次的另一種起點優先，其次最近開的。"""
    if len(runs) != 1:
        return None
    mine, alive = {run.presets for run in starts}, read_groups(jobs, jobs._jobs()).alive
    alone = [job for job in (*before.going, *before.finished) if job.plan.presets != runs[0].presets
             and [one.job_id for one in alive.get(job.group, ())] == [job.job_id]]
    return min(alone, key=lambda job: (job.plan.presets not in mine, -job.created_at)).job_id if alone else None


def _running(jobs: GradientJobs) -> Running:
    """查不到服務清單時當成沒有：預覽照講原因、不給按，真的要開時照舊丟錯。"""
    try:
        return jobs._running_cards()
    except LaunchFailed:
        return ()


class _Choice(NamedTuple):
    """這一刻按得下去的動作，與兩張卡卻只開一份、或一份都開不了的原因。"""

    offers: tuple[Offer, ...]
    fewer_reason: str | None


def _choose(jobs: GradientJobs, starts: Sequence[PlannedRun], cards: tuple[int, ...], why: str, before: _Before, bound: object) -> _Choice:
    """``cards``：要自動分的那幾張；空的是照指定的（或整台）只開一份。``bound``：確認碼另外要綁的內容。呼叫端拿著工作鎖。"""
    going, done = _presets(before.going), _presets(before.finished)
    running = _running(jobs) if cards else ()
    free = [card for card in cards if blocker(running, card) is None] if cards else [starts[0].card]
    idle = [run for run in starts if not cards or run.presets not in going]
    planned, fresh = _deal(idle, free), _deal([run for run in idle if run.presets not in done], free)
    if not planned:
        return _Choice((), SAME_GOING_TEXT if free else ALL_TAKEN_TEXT)
    reason = None
    if cards and len(planned) == 1:
        other = next((job for job in before.going if job.plan.presets in {run.presets for run in starts}), None)
        taken = next((card for card in cards if card not in free), None)
        reason = (why if len(starts) == 1 else f"{_card_label(other.plan.request.gpu_index) or ''} 正在跑另一個起點".strip() if other is not None
                  else f"{_card_label(taken)} 在用" if taken is not None else None)
    if not any(run.presets in done for run in planned):
        return _Choice((Offer(id="start", runs=planned, joins=_joins(jobs, planned, starts, before), confirmation_id=None),), reason)

    def confirmed(action: ActionId, runs: tuple[PlannedRun, ...], joins: str | None) -> Offer:
        code = _digest([bound, action, [run.model_dump(mode="json") for run in runs], joins, _ids(before.finished, starts)])
        return Offer(id=action, runs=runs, joins=joins, confirmation_id=code)

    left = (confirmed("fresh", fresh, _joins(jobs, fresh, starts, before)),) if fresh else ()
    return _Choice((*left, confirmed("rerun", planned, None)), reason)


def _card_label(card: int | None) -> str | None:
    return None if card is None else f"卡 {card + 1}"


def _prepare(jobs: GradientJobs, scheme_id: str, asked: PlanParameters) -> Prepared:
    """讀現在的輸入排一份計畫；收不下就丟原因。不寫檔、不切網格、不求解。"""
    text, scheme, design, original = jobs.start_inputs(scheme_id)
    settings, execution = _timed(jobs.search_settings(), asked.template_hours), _runs_on(asked)
    request = DirectRequest(family=asked.family, mount=DEFAULT_MOUNT, device="gpu" if execution == "gpu" else "cpu", max_steps=asked.max_steps,
                            max_depths=asked.max_depths, gpu_index=asked.card)
    reader, notes = cache(jobs._read_original), list[str]()  # 一次預覽只讀一份原方案
    base, materials, entries = jobs.plan(scheme, design, request, settings=settings, read_original=reader, material_warnings=notes)
    plan = DirectPlan.model_validate(dict(base))
    names = wall_words(scheme) | CORNER_WORDS
    places = {surface: zone_words(*zone_of(surface), names) for surface in plan.surfaces}
    idle = _idle(plan, _check_direct(jobs, scheme, plan, materials, entries, places))
    # 不會搜的片一律記成從原本的牆開始：只有它不同的兩份是同一個搜尋，換一種起點再開才認得出已經在跑、或跑完了。
    plan = plan.model_copy(update={"presets": tuple(None if name in idle else preset
                                                    for name, preset in zip(plan.surfaces, plan.presets, strict=True))})
    managed_cache_root(jobs.data_dir)  # 快取要放的位置不是自己的就先講，不等開跑
    jobs.cards.check(plan.request)
    program = program_now(jobs.capabilities)
    if program is None:
        raise LaunchFailed("程式正在更新，等一下再試")
    version = input_version(text, design, entries, settings)
    targets = library_depth_targets(materials.settings, entries, read_original=reader)
    start_from = _start_names(plan, materials.settings, targets.labels, idle)
    dispatch = dispatch_fingerprint(input_version=version, scheme_id=scheme_id, plan=plan, batch=None, start_from=start_from)
    started = StartedWith(surrogate=None, program=program.fingerprint, settings=settings.full_fingerprint)
    starts, why, cards = [PlannedRun(plan=plan, start_from=start_from)], "", jobs.cards.refresh() if execution == "gpu" and asked.card is None else None
    if selectable(cards):
        second, why = _second(jobs, (scheme, plan, materials, entries), targets.labels, places, idle)
        starts += [] if second is None else [second]
    with jobs.lock:
        before = _before(jobs, scheme_id, version, started, plan)
        choice = _choose(jobs, starts, cards if selectable(cards) else (), why, before, [dispatch, started.model_dump(mode="json")])
    content = PlanContent(
        scheme_id=scheme_id, input_version=version, parameters=asked, plan=plan, start_from=start_from, dispatch=dispatch,
        started_with=started, finished=_ids(before.finished, starts), ended=_ids(before.ended, starts), offers=choice.offers,
        fewer_reason=choice.fewer_reason, scheme=text,
        design=None if design is None else design.model_dump_json(), library=dump_user_library(entries) if entries else None)
    return Prepared(content, scheme, design, entries, targets, reader, materials, tuple(notes), original)


def _plan_path(jobs: GradientJobs, plan_id: str) -> Path:
    return jobs.data_dir / PLANS_DIR / f"{plan_id}.json"


def _sent_path(jobs: GradientJobs, plan_id: str) -> Path:
    return jobs.data_dir / PLANS_DIR / f"{plan_id}.sent.json"


def preview(jobs: GradientJobs, scheme_id: str, asked: PlanParameters) -> dict[str, object]:
    """不開跑：排好計畫、存檔，回給畫面看的那幾格。"""
    found = _prepare(jobs, scheme_id, asked)
    content, plan_id = found.content, found.content.plan_id
    path = _plan_path(jobs, plan_id)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, content.model_dump_json())
    planned = content.offers[-1].runs if content.offers else ()  # 全部的那一個動作排在最後
    try:
        with jobs.lock:
            busy, problem = not planned or any(jobs.cards.conflicting(run.card) is not None for run in planned), None
    except LaunchFailed as error:
        busy, problem = False, without_codes(f"查不到整台機器現在忙不忙，先不開新的一跑：{error}")
    labels, plan, families = found.targets.labels, content.plan, [family.id for family in found.materials.settings.family]
    return {"version": 1, "scheme_id": scheme_id, "plan_id": plan_id, "input_version": content.input_version,
            "starts": [{"surface": surface, "start": text,
                        "choices": [_short(labels.get(code, code)) for code in plan.allowed.get(surface, (*families, NONE_TARGET))]}
                       for surface, text in content.start_from.items()],
            "runs": _shown_runs(planned), "fewer_reason": content.fewer_reason,
            "actions": _actions(content), "warnings": list(found.notes), "busy": busy, "busy_problem": problem,
            "defaults": {"family": plan.family, "families": families, "family_names": {code: _short(labels.get(code, code)) for code in families},
                         "mount": DEFAULT_MOUNT, "max_steps": plan.max_steps,
                         "template_hours": jobs.search_settings().templates.max_seconds / _SECONDS_PER_HOUR,
                         "execution": SOLVED_ON[0], "executions": _executions(jobs)},
            "plan": plan.model_dump(mode="json", exclude={"request"}),
            **plan_view(found.scheme, found.design, plan, found.entries, found.targets, labels, found.reader)}


def _shown_runs(runs: Sequence[PlannedRun]) -> list[dict[str, object]]:
    """會開哪幾份給人看的寫法：哪張卡（沒指定是 None）、每一片從哪種材料開始。"""
    return [{"card": _card_label(run.card), "start_from": run.start_from} for run in runs]


def _actions(content: PlanContent) -> list[dict[str, object]]:
    """現在按得下去的動作，各會開哪幾份；裡面有跑完過的，每一個都要確認。"""
    ran = len(content.offers) > 1
    said = f"{HALF_REPEAT_TEXT if ran else REPEAT_TEXT}。" + ("要開哪幾份？" if ran else "還要再跑一次嗎？")
    found: list[dict[str, object]] = []
    for offer in content.offers:
        label = {"start": "開始搜尋", "fresh": "只開沒跑過的", "rerun": "全部重跑" if len(offer.runs) > 1 or ran else "照樣再跑一次"}[offer.id]
        found.append({"id": offer.id, "label": label, "confirmation_id": offer.confirmation_id,
                      "confirm": None if offer.confirmation_id is None else said, "runs": _shown_runs(offer.runs)})
    return found


# ---- 開跑 ----

def _read_plan(jobs: GradientJobs, plan_id: str) -> PlanContent:
    """按下的那一份預覽；不在、讀不懂或被改過就當成要重新預覽。"""
    try:
        content = PlanContent.model_validate_json(_plan_path(jobs, plan_id).read_bytes())
    except (OSError, ValueError) as error:
        raise PlanChanged(None) from error
    if content.plan_id != plan_id:
        raise PlanChanged(None)
    return content


def _sent(jobs: GradientJobs, plan_id: str) -> str | None:
    """這份預覽已經送出的工作（真的跑過的第一份）；沒送過、或確定送出去的服務都沒跑過也不會再跑，回 None。

    呼叫端先叫過 :func:`~aosr.gui.gradient_launch.refuse_unsettled`：沒起來的服務，准跑記號都撤了，晚到也會自己退出。"""
    try:
        record = SentRecord.model_validate_json(_sent_path(jobs, plan_id).read_bytes())
    except FileNotFoundError:
        return None
    # 還沒寫下工作紀錄就中斷的那一份：它的服務一定還沒送。
    written = [job_id for job_id in record.job_ids if (jobs._dir(job_id) / "job.json").is_file()]
    return next((job_id for job_id in written if _ran(jobs, jobs._job(job_id))), None)


def _ran(jobs: GradientJobs, job: GradientJob) -> bool:
    """這個工作真的跑過（或正在跑）。服務查不到就照實丟錯，不猜。"""
    if len(job.steps) != 1 or jobs.folder(job) is not None or jobs._log_path(job.job_id, 0).is_file():
        return True
    state, exited = jobs._step_state(job, 0)
    return state == "running" or (exited is not None and (exited.exit_code is not None or isinstance(exited, LostExit)))


def start(jobs: GradientJobs, scheme_id: str, order: StartOrder, checked: str) -> str:
    """照 ``order`` 開一份或兩份，回第一份的代號；已經送出過、或同一個搜尋正在跑就回原來那一個。"""
    # 讀方案要拿存方案那把鎖，所以不能包在工作鎖裡（「放進 04」是先拿存方案的鎖再拿工作鎖，倒過來會互等）。
    with jobs.launcher.starting():
        with jobs.lock:
            refuse_unsettled(jobs, None)
            clear_sent_notes(jobs)
            already = _sent(jobs, order.plan_id)
            if already is not None and jobs._job(already).scheme_id == scheme_id:
                return already
        asked = _read_plan(jobs, order.plan_id)
        if asked.scheme_id != scheme_id:
            raise PlanChanged(None)
        jobs.cards.now()  # 真的要開：現數一次有哪幾張卡，不沿用畫面那一份
        ready = _prepare_again(jobs, asked, checked)
        found = ready.content
        with jobs.lock:
            wanted = next((offer for offer in asked.offers if offer.id == order.action), None)
            if wanted is not None and (going := _going(jobs, asked, wanted)) is not None:
                return going
            if found.plan_id != order.plan_id:
                raise _moved(jobs, asked, found)
            if wanted is None or wanted.confirmation_id != order.confirmation_id:
                repeated = any(offer.confirmation_id is not None for offer in found.offers)
                raise NeedsConfirmation(asked.parameters) if repeated else PlanChanged(asked.parameters)
            for run in wanted.runs:
                refuse_busy(jobs, run.card)
            return _open(jobs, ready, wanted, order.parameters.carry_on)


def _going(jobs: GradientJobs, asked: PlanContent, wanted: Offer) -> str | None:
    """別份預覽開的同樣那幾份都正在跑（不算它的終點）：回第一份；有一份沒在跑就是 None。"""
    before = _before(jobs, asked.scheme_id, asked.input_version, asked.started_with, asked.plan)
    found = [next((job.job_id for job in before.going if job.plan.presets == run.presets), None) for run in wanted.runs]
    return found[0] if all(found) else None


def _cards_of(content: PlanContent) -> set[int | None]:
    return {run.card for offer in content.offers for run in offer.runs}


def _moved(jobs: GradientJobs, asked: PlanContent, found: PlanContent) -> Exception:
    """現在排出來的跟按下的那一份不同：數不到卡、整台沒有空的卡照原因講；只差在哪張卡空著就說卡變了，其餘是內容改過。"""
    if asked.parameters.card is None and _cards_of(asked) - {None}:
        if jobs.cards.refresh() is None:
            return CardRefused(UNCOUNTED_TEXT)
        if not found.offers and (running := jobs._running_cards()):
            whole = next((who for who, card in running if card is None), None)
            return JobBusy(whole or running[0][0], text=None if whole else ALL_TAKEN_TEXT)
        if _cards_of(found) != _cards_of(asked):
            return PlanChanged(asked.parameters, MOVED_TEXT)
    return PlanChanged(asked.parameters)


def _prepare_again(jobs: GradientJobs, asked: PlanContent, checked: str) -> Prepared:
    """照現在的內容再排一次；輸入換過版本、或現在連計畫都排不出來，就是改過了。"""
    if checked != asked.input_version:
        raise PlanChanged(asked.parameters)
    try:
        ready = _prepare(jobs, asked.scheme_id, asked.parameters)
    except (FileNotFoundError, ActionRefused, LaunchFailed):
        raise
    except ValueError as error:
        raise PlanChanged(asked.parameters) from error
    found = ready.content
    if (found.input_version, found.dispatch, found.started_with) != (asked.input_version, asked.dispatch, asked.started_with):
        raise PlanChanged(asked.parameters)
    return ready


def _open(jobs: GradientJobs, ready: Prepared, offer: Offer, carry_on: bool) -> str:
    """每一份的快照都寫好、記下送出的是哪幾個工作，再開服務。開服務之前出錯就把剛建的資料夾清掉。"""
    content = ready.content
    ids = [uuid.uuid4().hex for _run in offer.runs]
    partner = None if offer.joins is None else jobs._job(offer.joins)
    batch = ids[0] if len(ids) > 1 else None if partner is None else partner.group
    try:
        written = [_write_inputs(jobs, ready, run, job_id, batch) for run, job_id in zip(offer.runs, ids, strict=True)]
        for job_id in ids if carry_on else ():
            write_carry(jobs._dir(job_id))
        write_text_atomic(_sent_path(jobs, content.plan_id), SentRecord(plan_id=content.plan_id, job_ids=tuple(ids)).model_dump_json())
    except BaseException:
        for job_id in ids:
            shutil.rmtree(jobs._dir(job_id), ignore_errors=True)  # 這一次剛建的，還沒有工作紀錄
        raise
    clear_unsent(jobs, content.scheme_id)  # 上次兩份只送出一份、網頁就中斷的：留下的半個資料夾收掉
    return launch_runs(jobs, written, partner).job_id


def _write_inputs(jobs: GradientJobs, ready: Prepared, run: PlannedRun, job_id: str, batch: str | None) -> tuple[GradientJob, list[str]]:
    """開一份的資料夾：方案、設計設定、材料庫與搜尋設定的快照；回工作紀錄（還沒寫檔，開服務那一步才寫）與命令列參數。"""
    directory, content = jobs._dir(job_id), ready.content
    (directory / "root").mkdir(parents=True)
    (directory / "steps").mkdir()
    write_snapshot_atomic(directory / "scheme.json", content.scheme)
    for name, text in (("design.json", content.design), (USER_LIBRARY_NAME, content.library)):
        if text is not None:
            write_text_atomic(directory / name, text)
    if ready.original is not None:
        ready.original.save(directory)
    dispatch = dispatch_fingerprint(input_version=content.input_version, scheme_id=content.scheme_id, plan=run.plan, batch=batch,
                                    start_from=run.start_from)
    job = GradientJob(schema_version=DIRECT_JOB_VERSION, job_id=job_id, scheme_id=content.scheme_id, created_at=time.time(), plan=run.plan,
                      input_version=content.input_version, dispatch=dispatch, batch=batch, start_from=run.start_from,
                      started_with=content.started_with)
    return job, _command(jobs, content, run, directory, _settings_file(jobs, content, directory))


def _settings_file(jobs: GradientJobs, content: PlanContent, directory: Path) -> Path | None:
    """命令列要讀的那一份搜尋設定。時間上限照設定檔時就是網頁用的那一份；人改過時照抄一份、只換那一個數字，放在這個工作裡
    （接著跑、算 04 都讀命令列記下的這個位置）。讀回來的指紋要跟預覽那一份一樣，不一樣就不開。"""
    if content.parameters.template_hours is None or jobs.search_settings().full_fingerprint == content.started_with.settings:
        return jobs.settings_path
    source = jobs.settings_path or config_path("material_gradient.toml")
    seconds = _template_seconds(content.parameters.template_hours)
    text, changed = _TEMPLATE_LIMIT.subn(lambda found: f"{found[1]}{seconds}", source.read_text(encoding="utf-8"), count=1)
    path = directory / SETTINGS_COPY
    write_text_atomic(path, text)
    if changed != 1 or load_material_gradient_settings(path).full_fingerprint != content.started_with.settings:
        raise PlanChanged(content.parameters)
    return path


def _command(jobs: GradientJobs, content: PlanContent, run: PlannedRun, directory: Path, settings_path: Path | None) -> list[str]:
    """命令列：方案快照、設定（連指紋，讀到的不同就不跑）、材料庫快照、能力表、提交與輸入版本，加上計畫那幾格與快取。"""
    purpose = Scheme.model_validate_json(content.scheme).purpose
    arguments = ["start", "--scheme", str(directory / "scheme.json"), "--purpose", purpose, "--root", str(directory / "root"),
                 "--capabilities", str(jobs.capabilities), "--engine-commit", jobs.engine_commit, "--input-version", content.input_version,
                 "--compute-check"]
    if content.started_with.settings is not None:
        arguments.extend(("--settings-fingerprint", content.started_with.settings))
    if settings_path is not None:
        arguments.extend(("--settings", str(settings_path)))
    if content.library is not None:
        arguments.extend(("--materials", str(directory / USER_LIBRARY_NAME)))
    return [*arguments, *start_arguments(run.plan), *cache_arguments(managed_cache_root(jobs.data_dir))]


# ---- 回覆 ----

class Problem(NamedTuple):
    """一種錯誤怎麼回：狀態碼、代號、可不可以照樣重試、下一步。"""

    status: int
    code: str
    retryable: bool
    next_step: str | None


# 由上往下比，第一個對得上的算數：子類要排在父類前面。
_PROBLEMS: Final[tuple[tuple[type[Exception], Problem], ...]] = (
    (FileNotFoundError, Problem(404, "not_found", False, "重新整理這一頁")),
    (ReadOnlyJob, Problem(409, "read_only", False, None)),
    (NeedsConfirmation, Problem(409, "needs_confirmation", False, "要再跑就按「開始」，再選一次")),
    (PlanChanged, Problem(409, "plan_changed", False, _LOOK_AGAIN)),
    (StopAsks, Problem(409, "needs_confirmation", False, "確定要停就再按一次")),
    (CannotResume, Problem(409, "cannot_resume", False, "另開一次")),
    (JobBusy, Problem(409, "busy", True, None)),
    (ActionRefused, Problem(409, "refused", False, None)),
    (LaunchFailed, Problem(503, "service_unavailable", True, "等一下再試")),
    (subprocess.TimeoutExpired, Problem(503, "service_unavailable", True, "等一下再試")),
    (UnsupportedDirectScheme, Problem(400, "unsupported", False, "照上面講的改好再預覽")),
    (DepthTooShallow, Problem(400, "refused_input", False, "請回 03 放寬深度上限再重新預覽")),
    (PlanRefused, Problem(400, "refused_input", False, "照上面講的改好再預覽")),
    (ValueError, Problem(400, "bad_request", False, None)),
    (OSError, Problem(409, "refused", True, "修好之後再試一次")),
)


def problem_of(error: Exception) -> Problem | None:
    return next((problem for kind, problem in _PROBLEMS if isinstance(error, kind)), None)


def problem_body(error: Exception, problem: Problem) -> dict[str, object]:
    """新頁看的錯誤：代號、白話（不含服務名與工作代號）、可不可以重試、下一步。停止要先問的另附要問的那一句，接不起來的另附原因，
    名字跟共用頁的一樣。"""
    said = file_words(error) if isinstance(error, OSError) else str(error)
    message = "服務指令逾時，沒有回應" if isinstance(error, subprocess.TimeoutExpired) else without_codes(said)
    more = error.extra() if isinstance(error, StopAsks) else error.dead.fields() if isinstance(error, CannotResume) else {}
    return {"version": 1, "error": {"code": problem.code, "message": message, "retryable": problem.retryable, "next_step": problem.next_step}, **more}


def answered(call: Callable[[], dict[str, object]], again: Callable[[PlanParameters], dict[str, object]] | None = None) -> JSONResponse:
    """跑 ``call``，丟錯就換成新頁看的錯誤；預覽過期的另附現在的預覽（``again``）。不認得的錯照舊往外丟。"""
    try:
        return JSONResponse(call())
    except Exception as error:
        problem = problem_of(error)
        if problem is None:
            raise
        body = problem_body(error, problem)
        if isinstance(error, PlanChanged) and error.parameters is not None and again is not None:
            body["plan"] = _fresh(error.parameters, again)
        return JSONResponse(body, status_code=problem.status)


def _fresh(parameters: PlanParameters, again: Callable[[PlanParameters], dict[str, object]]) -> dict[str, object] | None:
    """現在的預覽；現在排不出來就不附，由畫面自己重新預覽時講原因。"""
    try:
        return again(parameters)
    except (ValueError, OSError, LaunchFailed, subprocess.TimeoutExpired):
        _LOG.info("附不出新的預覽", exc_info=True)
        return None


# 人自己填的那兩格填錯時怎麼講；其餘的是頁面自己送的，照格子名講。
_FIELD_WORDS: Final[Mapping[str, str]] = {"max_steps": "最多幾步要填 1 以上的整數", "template_hours": "換樣板最多幾小時要填大於 0 的數字"}


def _format_problem(error: ValidationError) -> str:
    """哪幾格不對；多出來的格子點名。"""
    wrong = [item for item in error.errors() if item["type"] != "extra_forbidden"]
    typed = [_FIELD_WORDS.get(str(item["loc"][-1])) if item["loc"] else None for item in wrong]
    if wrong and len(wrong) == error.error_count() and all(typed):
        return "；".join(dict.fromkeys(text for text in typed if text))
    places = {kind: "、".join(sorted({".".join(str(part) for part in item["loc"]) or "整份" for item in error.errors()
                                     if (item["type"] == "extra_forbidden") is kind})) for kind in (True, False)}
    said = [f"不收的格子：{places[True]}"] if places[True] else []
    return "開跑選項格式不對；" + "；".join([*said, *([f"填的不對：{places[False]}"] if places[False] else [])])


async def _order[Order: BaseModel](request: Request, model: type[Order]) -> Order | JSONResponse:
    """嚴格讀請求；空的當成什麼都沒填。"""
    raw = await request.body()
    try:
        return model.model_validate_json(raw if raw.strip() else b"{}")
    except ValidationError as error:
        problem = Problem(400, "bad_request", False, None)
        return JSONResponse(problem_body(ValueError(_format_problem(error)), problem), status_code=400)


async def handle_plan(jobs: GradientJobs, request: Request) -> Response:
    """``POST schemes/{name}/plan``。"""
    order = await _order(request, PlanOrder)
    if isinstance(order, JSONResponse):
        return order
    name = str(request.path_params["name"])
    return await run_in_threadpool(answered, lambda: preview(jobs, name, order.parameters))


async def handle_start(jobs: GradientJobs, request: Request) -> Response:
    """``POST schemes/{name}/start?checked=…``；回新頁那一種工作檢視。"""
    order = await _order(request, StartOrder)
    if isinstance(order, JSONResponse):
        return order
    name, checked = str(request.path_params["name"]), request.query_params.get("checked")

    def call() -> dict[str, object]:
        if not checked:
            raise ValueError("要帶預覽的版本（checked）才能開跑")
        return jobs.page_item(start(jobs, name, order, checked))

    return await run_in_threadpool(answered, call, lambda parameters: preview(jobs, name, parameters))
