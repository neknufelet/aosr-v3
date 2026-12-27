"""兩跑第三階段搜尋是不是同樣輸入、同樣起點（#2081）：再跑一次會不會得到一樣的結果。

網頁算不出搜尋本體的身分（``gradient_id`` 要載入物理），所以照開跑時留下的東西逐樣比，全部相同才算一樣：

- 方案快照逐位元組、使用者材料庫快照逐字、交給命令列的設計參數（起跑樣板、可用清單、深度、步數…，卡號不算）、替身的位置；
- 它自己記的三樣（:class:`~aosr.gui.gradient_records.StartedWith`，命令列寫在 ``project.json``）：替身重建過、計算程式或
  設定換過就不算一樣。少記一樣的舊搜尋比不出來，當成不一樣（不提醒、不併成同一次，照開）。

舊流程的工作不算（#2208）：它的結果不能當成「再跑會一樣」，也不跟新開的併成同一次。

正在跑的也比這三樣；還沒寫 ``project.json`` 的那一段照開跑時記在工作紀錄的那一份。只讀檔、不開行程。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Final

from aosr.config.material_gradient import MaterialGradientSettings, with_max_steps
from aosr.gradient.fixed_surfaces import listed_material_ids
from aosr.gradient.folder_files import PROJECT_FILE
from aosr.gradient.start_config import presets_table
from aosr.gui.gradient_plan import SearchPlan, start_arguments
from aosr.gui.gradient_records import StartedWith, job_admitted
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.materials.library import LibraryEntry, dump_user_library
from aosr.materials.search_library import MaterialsRefused, with_user_materials
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint

if TYPE_CHECKING:
    from aosr.gui.gradient_jobs import GradientJob, GradientJobs

Presets = tuple[str | None, ...]
# 搜尋本身已經跑完的狀態（終點怎樣都不影響搜尋的結果）。
SEARCHED_STATES: Final = frozenset(("searched", "endpoint_running", "endpoint_stopping", "endpoint_stopped", "endpoint_interrupted",
                                    "endpoint_failed", "endpoint_blocked", "done"))


@dataclass(frozen=True)
class SearchInput:
    """這一次要開的搜尋讀進來的東西（還沒決定用哪張卡、從哪裡開始）。"""

    scheme_id: str
    text: str
    plan: SearchPlan
    entries: tuple[LibraryEntry, ...]
    surrogate: Path


def _arguments(plan: SearchPlan) -> list[str]:
    """交給命令列的設計參數，拿掉卡號、把沒填的步數上限換成實際用的：這兩樣不同，搜尋還是同一個。"""
    request = plan.request.model_copy(update={"gpu_index": None, "max_steps": plan.max_steps})
    return start_arguments(plan.model_copy(update={"request": request}))


def engine_settings(settings: MaterialGradientSettings, plan: SearchPlan, presets: Presets,
                    entries: Sequence[LibraryEntry]) -> MaterialGradientSettings:
    """命令列真的拿去跑的那一份設定：設定檔接上這一場用得到的使用者材料、換成指定的步數（``cli._start_materials`` 同三步）。
    設定指紋算的是這一份，不是設定檔本身。"""
    required = listed_material_ids(plan.surfaces, plan.allowed, plan.fixed_surfaces, presets)
    merged = with_user_materials(settings, presets_table(), entries, required=required).settings
    return merged if plan.request.max_steps is None else with_max_steps(merged, plan.request.max_steps)


def _document(path: Path) -> dict[str, object]:
    """讀一份 JSON 物件；不在、讀不懂或不是物件回空的（比不出來就當不一樣）。"""
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


class SameRuns:
    """這個資料夾裡，跟 ``given`` 同樣輸入的搜尋；起點另外交（同一份輸入有兩種起點）。"""

    def __init__(self, jobs: GradientJobs, given: SearchInput) -> None:
        self._jobs, self._given = jobs, given
        self._materials = dump_user_library(given.entries) if given.entries else None

    @cached_property
    def _surrogate_and_program(self) -> tuple[str | None, str]:
        digest = _document(manifest_path(self._given.surrogate)).get("manifest_sha256")
        return (digest if isinstance(digest, str) else None), calculation_fingerprint(capabilities_path=self._jobs.capabilities)

    def started_with(self, presets: Presets) -> StartedWith:
        """現在從 ``presets`` 開跑會用的那三樣。"""
        surrogate, program = self._surrogate_and_program
        try:
            settings = engine_settings(self._jobs.search_settings(), self._given.plan, presets, self._given.entries).full_fingerprint
        except MaterialsRefused:  # 命令列也會拒收：比不出來
            settings = None
        return StartedWith(surrogate=surrogate, program=program, settings=settings)

    def _recorded(self, job: GradientJob) -> StartedWith | None:
        """這一跑自己在 ``project.json`` 記的三樣；少一樣就是比不出來。"""
        folder = self._jobs.folder(job)
        project = {} if folder is None else _document(folder / PROJECT_FILE)
        surrogate, program, settings = (project.get(key) for key in (
            "surrogate_manifest_sha256", "program_fingerprint", "template_settings_fingerprint"))
        if not (isinstance(surrogate, str) and isinstance(program, str) and isinstance(settings, str)):
            return None
        return StartedWith(surrogate=surrogate, program=program, settings=settings)

    @cached_property
    def _candidates(self) -> Sequence[GradientJob]:
        return [job for job in self._jobs._jobs() if job.scheme_id == self._given.scheme_id and job.steps
                and job_admitted(self._jobs._dir(job.job_id)) and self._same_files(job)]

    def _same_files(self, job: GradientJob) -> bool:
        directory = self._jobs._dir(job.job_id)
        library = directory / USER_LIBRARY_NAME
        try:
            return (job.surrogate == str(self._given.surrogate)
                    and (directory / "scheme.json").read_bytes() == self._given.text.encode("utf-8")
                    and (library.read_text(encoding="utf-8") if library.is_file() else None) == self._materials)
        except OSError:
            return False

    def _from(self, presets: Presets) -> list[GradientJob]:
        wanted = _arguments(self._given.plan.model_copy(update={"presets": presets}))
        return [job for job in self._candidates if _arguments(job.plan) == wanted]

    def running(self, presets: Presets) -> list[GradientJob]:
        """正在跑（或正在停）的同一份搜尋。"""
        going = [job for job in self._from(presets)
                 if job.steps[-1].kind != "endpoint" and self._jobs._step_state(job, len(job.steps) - 1)[0] == "running"]
        return self._alike(presets, [(job, self._recorded(job) or job.started_with) for job in going])

    def finished(self, presets: Presets) -> list[GradientJob]:
        """搜尋已經跑完、那三樣也沒換過的同一份：再跑會得到一樣的結果。"""
        done = [job for job in self._from(presets)
                if self._jobs._state(job, self._jobs.folder(job), probe=False) in SEARCHED_STATES]
        return self._alike(presets, [(job, self._recorded(job)) for job in done])

    def _alike(self, presets: Presets, found: Sequence[tuple[GradientJob, StartedWith | None]]) -> list[GradientJob]:
        """只留記的三樣跟現在相同的；一份都沒記就不必算現在的。"""
        if all(recorded is None for _job, recorded in found):
            return []
        now = self.started_with(presets)
        return [job for job, recorded in found if now.settings is not None and recorded == now]
