"""最佳化材料頁的預覽與開跑，只走直接求解（#2208 M1）。

分區頁上的每一種設定（准用清單、可調範圍、深度上限、背後換材料、左右對稱、固定區）都照單交給計算；直接求解排不出來的
（:class:`aosr.gradient.direct_plan.UnsupportedDirectScheme`）當場講明，不默默丟掉、也不改走別的算法。

**預覽**　讀現在的方案、設計設定與材料庫，排出搜尋計畫、連每一片切在哪都排一次，把整份內容（快照、參數、設定與程式指紋、起點、分派、
已經跑完的同一份、確認碼）存成 ``gradient-plans/<plan_id>.json`` 才回覆；``plan_id`` 就是那份內容的雜湊，內容一樣就是同一份。

**開跑**　只收預覽的代號、選哪個動作、要不要自動接到 04、確認碼。整段拿著整台共用的開跑鎖：

1. 這一份預覽已經送出過就回原來那個工作（連按、回覆遺失重送都一樣），不再開；
2. 照現在的內容重新預覽一次，跟按下的那一份不同就不開，附新的預覽；
3. 別份預覽開的同一個搜尋正在跑，也回那一個；已經跑完的要先確認；別的計算在跑就不開；
4. 先記「這份預覽送出的是哪個工作」再開服務。中途當掉的，下次按只有確定那個服務沒跑過、也不會再跑，才補開。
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
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.material_gradient import NONE_TARGET, MaterialGradientSettings, fixed_target_id, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient.direct_cuts import wall_cuts
from aosr.gradient.direct_plan import UnsupportedDirectScheme, checked_room, search_setup, this_run
from aosr.gradient.fixed_surfaces import fixed_targets_of
from aosr.gradient.result_documents import StartRequest
from aosr.gui.gradient_cards import ActionRefused, selectable
from aosr.gui.gradient_carry import write_carry
from aosr.gui.gradient_exec import LostExit
from aosr.gui.gradient_launch import SEARCHED_STATES, plan_view, refuse_busy, refuse_unsettled
from aosr.gui.gradient_plan import (
    DEFAULT_MOUNT, DirectPlan, DirectRequest, PlanRefused, SearchPlan, cache_arguments, library_depth_targets, start_arguments, zone_of,
)
from aosr.gui.gradient_progress import StopAsks
from aosr.gui.gradient_records import (
    DIRECT_JOB_VERSION, GradientJob, JobBusy, ReadOnlyJob, StartedWith, dispatch_fingerprint, input_version, write_snapshot_atomic,
    write_text_atomic,
)
from aosr.gui.gradient_resumable import CannotResume, program_now
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.gui.own_files import managed_cache_root
from aosr.gui.systemd_launcher import LaunchFailed
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.gui.zone_construction import OriginalReader
from aosr.gui.zone_limits import DepthTargets, zone_words
from aosr.materials.library import LibraryEntry, dump_user_library
from aosr.materials.search_library import SearchMaterials, user_fixed_entries
from aosr.reporting.scheme import Scheme

if TYPE_CHECKING:
    from aosr.gui.gradient_jobs import GradientJobs
    from aosr.gui.zone_design import DesignSettings

_LOG = logging.getLogger(__name__)
PLANS_DIR: Final = "gradient-plans"
PLAN_VERSION: Final = "aosr.gui.gradient_plan.v1"
_SHA256: Final = r"^[0-9a-f]{64}$"
ActionId = Literal["start", "rerun"]
Execution = Literal["gpu", "local"]
# 計算裝置，第一個是預設（``local`` 是這台電腦的處理器）。顯卡用不了時照講，不會自己改用處理器。
SOLVED_ON: tuple[Execution, ...] = ("gpu", "local")
_FROZEN: Final = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

CPU_TEXT: Final = "用處理器算，可能要好幾天。"
SETTINGS_COPY: Final = "search-settings.toml"
_SECONDS_PER_HOUR: Final = 3600
_MOST_TEMPLATE_HOURS: Final = 8760  # 一年；只擋填錯的（再大換成秒會溢位），不是建議值
_TEMPLATE_LIMIT: Final = re.compile(r"(?ms)(^\[templates\][^\n]*\n(?:(?!^\[).)*?^max_seconds[ \t]*=[ \t]*)\d[\d_]*")
CHANGED_TEXT: Final = "預覽之後有東西改過了，這次沒有開跑；已照現在的內容重新預覽，看過再按一次"
REPEAT_TEXT: Final = "同樣的搜尋已經跑完，再跑會得到一樣的結果"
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

class PlanContent(BaseModel):
    """一份預覽的全部內容；``plan_id`` 就是它的雜湊。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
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
    confirmation_id: str | None
    scheme: str
    design: str | None
    library: str | None

    @property
    def plan_id(self) -> str:
        return _digest(self.model_dump(mode="json"))


class SentRecord(BaseModel):
    """這份預覽送出的是哪個工作；寫好才開服務。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    plan_id: str = Field(pattern=_SHA256)
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")


def _digest(document: object) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


class PlanChanged(ActionRefused):
    """現在的內容跟按下的那一份預覽不同；``parameters`` 照原本選的重新預覽。"""

    def __init__(self, parameters: PlanParameters | None) -> None:
        super().__init__(CHANGED_TEXT)
        self.parameters = parameters


class NeedsConfirmation(PlanChanged):
    """同樣的搜尋已經跑完，要帶確認碼才再跑一次。"""

    def __init__(self, parameters: PlanParameters) -> None:
        super().__init__(parameters)
        self.args = (REPEAT_TEXT,)


# ---- 預覽 ----

class Prepared(NamedTuple):
    """排好的一份：存檔的內容，與畫面另外要的那幾格。"""

    content: PlanContent
    scheme: Scheme
    design: DesignSettings | None
    entries: tuple[LibraryEntry, ...]
    targets: DepthTargets
    reader: OriginalReader
    materials: SearchMaterials
    notes: tuple[str, ...]


def _check_direct(jobs: GradientJobs, scheme: Scheme, plan: DirectPlan, materials: SearchMaterials, entries: tuple[LibraryEntry, ...],
                  places: Mapping[str, str]) -> None:
    """跟計算行程開跑時同一支排一次設定與切面：排不出來就當場講是哪一區，不等按下開始才失敗。不切網格、不求解。"""
    inputs = StartRequest(
        input_version="preview", scheme_path="", purpose=scheme.purpose, settings_path="", capabilities_path=str(jobs.capabilities),
        presets=plan.presets, mount=plan.request.mount, fixed_surfaces=plan.fixed_surfaces, max_depths=plan.max_depths,
        device=plan.request.device, max_steps=plan.request.max_steps, allowed_targets=plan.allowed, ties=plan.ties, ranges=plan.ranges)
    try:
        room = checked_room(scheme, capabilities=load_capabilities(jobs.capabilities),
                            directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), purpose=scheme.purpose)
        fixed = user_fixed_entries([fixed_target_id(target) for target in fixed_targets_of(plan.allowed)], entries)
        wall_cuts(search_setup(room, inputs, this_run(materials, inputs, fixed)))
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


def _start_names(plan: SearchPlan, settings: MaterialGradientSettings, labels: Mapping[str, str]) -> dict[str, str]:
    """每一片交給搜尋的從哪種材料開始（顯示名；從原本的牆開始寫不貼那個名字）。"""
    found = {}
    for surface, mode, preset in zip(plan.surfaces, plan.modes, plan.presets, strict=True):
        if mode == "search":
            family = None if preset is None else settings.family_of(preset)
            code = NONE_TARGET if preset is None else preset if family is None else family.id
            found[surface] = labels.get(code, code)
    return found


def _prepare(jobs: GradientJobs, scheme_id: str, asked: PlanParameters) -> Prepared:
    """讀現在的輸入排一份計畫；收不下就丟原因。不寫檔、不切網格、不求解。"""
    text, scheme, design = jobs.inputs(scheme_id)
    settings, execution = _timed(jobs.search_settings(), asked.template_hours), _runs_on(asked)
    request = DirectRequest(family=asked.family, mount=DEFAULT_MOUNT, device="gpu" if execution == "gpu" else "cpu", max_steps=asked.max_steps,
                            max_depths=asked.max_depths, gpu_index=asked.card)
    reader, notes = cache(jobs._read_original), list[str]()  # 一次預覽只讀一份原方案
    base, materials, entries = jobs.plan(scheme, design, request, settings=settings, read_original=reader, material_warnings=notes)
    plan = DirectPlan.model_validate(dict(base))
    names = wall_words(scheme) | CORNER_WORDS
    _check_direct(jobs, scheme, plan, materials, entries, {surface: zone_words(*zone_of(surface), names) for surface in plan.surfaces})
    managed_cache_root(jobs.data_dir)  # 快取要放的位置不是自己的就先講，不等開跑
    jobs.cards.check(plan.request)
    program = program_now(jobs.capabilities)
    if program is None:
        raise LaunchFailed("程式正在更新，等一下再試")
    version = input_version(text, design, entries, settings)
    targets = library_depth_targets(materials.settings, entries, read_original=reader)
    start_from = _start_names(plan, materials.settings, targets.labels)
    dispatch = dispatch_fingerprint(input_version=version, scheme_id=scheme_id, plan=plan, batch=None, start_from=start_from)
    started = StartedWith(surrogate=None, program=program.fingerprint, settings=settings.full_fingerprint)
    with jobs.lock:
        finished, ended = _before(jobs, dispatch, started)
    confirmation = None if not finished else _digest([dispatch, started.model_dump(mode="json"), finished])
    content = PlanContent(
        scheme_id=scheme_id, input_version=version, parameters=asked, plan=plan, start_from=start_from, dispatch=dispatch,
        started_with=started, finished=finished, ended=ended, confirmation_id=confirmation, scheme=text,
        design=None if design is None else design.model_dump_json(), library=dump_user_library(entries) if entries else None)
    return Prepared(content, scheme, design, entries, targets, reader, materials, tuple(notes))


def _alike(jobs: GradientJobs, dispatch: str, started: StartedWith) -> list[GradientJob]:
    """同樣的輸入、參數、起點、設定與程式開的那幾個工作（新的在前）。"""
    return [job for job in jobs._jobs() if job.steps and job.dispatch == dispatch and job.started_with == started]


def _before(jobs: GradientJobs, dispatch: str, started: StartedWith) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """同一個搜尋以前開過的：（搜完了的, 跑過但沒搜完就停了的）。還在跑的、從來沒真的跑起來的都不算。"""
    finished: list[str] = []
    ended: list[str] = []
    for job in _alike(jobs, dispatch, started):
        if jobs._state(job, jobs.folder(job), probe=False) in SEARCHED_STATES:
            finished.append(job.job_id)
        elif jobs._step_state(job, len(job.steps) - 1)[0] != "running" and _ran(jobs, job):
            ended.append(job.job_id)
    return tuple(sorted(finished)), tuple(sorted(ended))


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
    try:
        with jobs.lock:
            busy, problem = jobs.cards.conflicting(content.plan.request.gpu_index), None
    except LaunchFailed as error:
        busy, problem = None, f"查不到整台機器現在忙不忙，先不開新的一跑：{error}"
    labels, plan, families = found.targets.labels, content.plan, [family.id for family in found.materials.settings.family]
    return {"version": 1, "scheme_id": scheme_id, "plan_id": plan_id, "input_version": content.input_version,
            "starts": [{"surface": surface, "start": text,
                        "choices": [_short(labels.get(code, code)) for code in plan.allowed.get(surface, (*families, NONE_TARGET))]}
                       for surface, text in content.start_from.items()],
            "actions": _actions(content), "warnings": list(found.notes), "busy": busy is not None, "busy_problem": problem,
            "defaults": {"family": plan.family, "families": families, "family_names": {code: _short(labels.get(code, code)) for code in families},
                         "mount": DEFAULT_MOUNT, "max_steps": plan.max_steps,
                         "template_hours": jobs.search_settings().templates.max_seconds / _SECONDS_PER_HOUR,
                         "execution": SOLVED_ON[0], "executions": _executions(jobs)},
            "plan": plan.model_dump(mode="json", exclude={"request"}),
            **plan_view(found.scheme, found.design, plan, found.entries, found.targets, labels, found.reader)}


def _actions(content: PlanContent) -> list[dict[str, object]]:
    """現在按得下去的動作；同一份已經跑完的，只給要確認的那一個。"""
    if content.confirmation_id is None:
        return [{"id": "start", "label": "開始搜尋", "confirmation_id": None, "confirm": None}]
    return [{"id": "rerun", "label": "照樣再跑一次", "confirmation_id": content.confirmation_id, "confirm": f"{REPEAT_TEXT}。還要再跑一次嗎？"}]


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
    """這份預覽已經送出的工作；沒送過、或確定送出去的那個服務沒跑過也不會再跑，回 None。

    呼叫端先叫過 :func:`~aosr.gui.gradient_launch.refuse_unsettled`：沒起來的服務，准跑記號都撤了，晚到也會自己退出。"""
    try:
        record = SentRecord.model_validate_json(_sent_path(jobs, plan_id).read_bytes())
    except FileNotFoundError:
        return None
    if not (jobs._dir(record.job_id) / "job.json").is_file():  # 還沒寫下工作紀錄就中斷：服務一定還沒送
        return None
    job = jobs._job(record.job_id)
    return record.job_id if _ran(jobs, job) else None


def _ran(jobs: GradientJobs, job: GradientJob) -> bool:
    """這個工作真的跑過（或正在跑）。服務查不到就照實丟錯，不猜。"""
    if len(job.steps) != 1 or jobs.folder(job) is not None or jobs._log_path(job.job_id, 0).is_file():
        return True
    state, exited = jobs._step_state(job, 0)
    return state == "running" or (exited is not None and (exited.exit_code is not None or isinstance(exited, LostExit)))


def start(jobs: GradientJobs, scheme_id: str, order: StartOrder, checked: str) -> str:
    """照 ``order`` 開一個工作，回它的代號；已經送出過、或同一個搜尋正在跑就回原來那一個。"""
    # 讀方案要拿存方案那把鎖，所以不能包在工作鎖裡（「放進 04」是先拿存方案的鎖再拿工作鎖，倒過來會互等）。
    with jobs.launcher.starting():
        with jobs.lock:
            refuse_unsettled(jobs, None)
            already = _sent(jobs, order.plan_id)
            if already is not None and jobs._job(already).scheme_id == scheme_id:
                return already
        asked = _read_plan(jobs, order.plan_id)
        if asked.scheme_id != scheme_id:
            raise PlanChanged(None)
        found = _prepare_again(jobs, asked, checked)
        with jobs.lock:
            if (going := _going(jobs, asked)) is not None:
                return going
            if found.plan_id != order.plan_id:
                raise PlanChanged(asked.parameters)
            if (order.action == "rerun", order.confirmation_id) != (found.confirmation_id is not None, found.confirmation_id):
                raise NeedsConfirmation(asked.parameters) if found.confirmation_id is not None else PlanChanged(asked.parameters)
            refuse_busy(jobs, found.plan.request.gpu_index)
            return _open(jobs, found, order.parameters.carry_on)


def _going(jobs: GradientJobs, asked: PlanContent) -> str | None:
    """別份預覽開的同一個搜尋正在跑（不算它的終點）；沒有是 None。"""
    return next((job.job_id for job in _alike(jobs, asked.dispatch, asked.started_with)
                 if job.steps[-1].kind != "endpoint" and jobs._step_state(job, len(job.steps) - 1)[0] == "running"), None)


def _prepare_again(jobs: GradientJobs, asked: PlanContent, checked: str) -> PlanContent:
    """照現在的內容再排一次；輸入換過版本、或現在連計畫都排不出來，就是改過了。"""
    if checked != asked.input_version:
        raise PlanChanged(asked.parameters)
    try:
        found = _prepare(jobs, asked.scheme_id, asked.parameters).content
    except (FileNotFoundError, ActionRefused, LaunchFailed):
        raise
    except ValueError as error:
        raise PlanChanged(asked.parameters) from error
    if (found.input_version, found.dispatch, found.started_with) != (asked.input_version, asked.dispatch, asked.started_with):
        raise PlanChanged(asked.parameters)
    return found


def _open(jobs: GradientJobs, content: PlanContent, carry_on: bool) -> str:
    """寫好快照、記下送出的是哪個工作，再開服務。開服務之前出錯就把剛建的資料夾清掉。"""
    job_id = uuid.uuid4().hex
    directory = jobs._dir(job_id)
    try:
        (directory / "root").mkdir(parents=True)
        (directory / "steps").mkdir()
        write_snapshot_atomic(directory / "scheme.json", content.scheme)
        for name, text in (("design.json", content.design), (USER_LIBRARY_NAME, content.library)):
            if text is not None:
                write_text_atomic(directory / name, text)
        settings_path = _settings_file(jobs, content, directory)
        if carry_on:
            write_carry(directory)
        plan_id = content.plan_id
        write_text_atomic(_sent_path(jobs, plan_id), SentRecord(plan_id=plan_id, job_id=job_id).model_dump_json())
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)  # 這一次剛建的，還沒有工作紀錄
        raise
    job = GradientJob(schema_version=DIRECT_JOB_VERSION, job_id=job_id, scheme_id=content.scheme_id, created_at=time.time(), plan=content.plan,
                      input_version=content.input_version, dispatch=content.dispatch, start_from=content.start_from,
                      started_with=content.started_with)
    jobs._launch(job, "start", _command(jobs, content, directory, settings_path), card=content.plan.request.gpu_index)
    return job_id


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


def _command(jobs: GradientJobs, content: PlanContent, directory: Path, settings_path: Path | None) -> list[str]:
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
    return [*arguments, *start_arguments(content.plan), *cache_arguments(managed_cache_root(jobs.data_dir))]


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
    (NeedsConfirmation, Problem(409, "needs_confirmation", False, "要再跑一次就按「照樣再跑一次」")),
    (PlanChanged, Problem(409, "plan_changed", False, _LOOK_AGAIN)),
    (StopAsks, Problem(409, "needs_confirmation", False, "確定要停就再按一次")),
    (CannotResume, Problem(409, "cannot_resume", False, "另開一次")),
    (JobBusy, Problem(409, "busy", True, "等它做完，或先停掉")),
    (ActionRefused, Problem(409, "refused", False, None)),
    (LaunchFailed, Problem(503, "service_unavailable", True, "等一下再試")),
    (subprocess.TimeoutExpired, Problem(503, "service_unavailable", True, "等一下再試")),
    (UnsupportedDirectScheme, Problem(400, "unsupported", False, "照上面講的改好再預覽")),
    (PlanRefused, Problem(400, "refused_input", False, "照上面講的改好再預覽")),
    (ValueError, Problem(400, "bad_request", False, None)),
)


def problem_of(error: Exception) -> Problem | None:
    return next((problem for kind, problem in _PROBLEMS if isinstance(error, kind)), None)


def problem_body(error: Exception, problem: Problem) -> dict[str, object]:
    """新頁看的錯誤：代號、白話、可不可以重試、下一步。"""
    message = "服務指令逾時，沒有回應" if isinstance(error, subprocess.TimeoutExpired) else str(error)
    return {"version": 1, "error": {"code": problem.code, "message": message, "retryable": problem.retryable, "next_step": problem.next_step}}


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
