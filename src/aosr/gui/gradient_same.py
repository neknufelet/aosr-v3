"""兩跑第三階段搜尋是不是同樣輸入、同樣起點（#2081）：再跑一次會不會得到一樣的結果。

網頁算不出搜尋本體的身分（``gradient_id`` 要載入物理），所以照開跑時留下的東西逐樣比，全部相同才算一樣：

- 方案快照逐位元組、使用者材料庫快照逐字、交給命令列的設計參數（起跑樣板、可用清單、深度、步數…，卡號不算）、替身的位置；
- 已經跑完的那一跑另外比它自己記的替身摘要與計算程式指紋（``project.json``）：替身重建過、計算程式或設定換過就不算一樣。
  沒記這兩格的舊搜尋比不出來，當成不一樣（不提醒，照開）。

正在跑的不比後面那兩格：有搜尋在跑時換不了替身，而且它可能還沒寫 ``project.json``。只讀檔、不開行程。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Final

from aosr.gradient.folder_files import PROJECT_FILE
from aosr.gui.gradient_plan import SearchPlan, start_arguments
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.materials.library import LibraryEntry, dump_user_library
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
    def _identity(self) -> tuple[object, object]:
        """現在這份替身的摘要與計算程式的指紋。"""
        manifest = _document(manifest_path(self._given.surrogate))
        return manifest.get("manifest_sha256"), calculation_fingerprint(capabilities_path=self._jobs.capabilities)

    @cached_property
    def _candidates(self) -> Sequence[GradientJob]:
        return [job for job in self._jobs._jobs() if job.scheme_id == self._given.scheme_id and job.steps and self._same_files(job)]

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
        return [job for job in self._from(presets)
                if job.steps[-1].kind != "endpoint" and self._jobs._step_state(job, len(job.steps) - 1)[0] == "running"]

    def finished(self, presets: Presets) -> list[GradientJob]:
        """搜尋已經跑完、替身與計算程式也沒換過的同一份：再跑會得到一樣的結果。"""
        return [job for job in self._from(presets) if self._finished(job)]

    def _finished(self, job: GradientJob) -> bool:
        folder = self._jobs.folder(job)
        if folder is None or self._jobs._state(job, folder, probe=False) not in SEARCHED_STATES:
            return False
        project = _document(folder / PROJECT_FILE)
        recorded = project.get("surrogate_manifest_sha256"), project.get("program_fingerprint")
        return None not in recorded and recorded == self._identity
