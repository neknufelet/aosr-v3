"""上一步的服務做完之後，由它自己叫這一支接下一步（#2114、#1382；``gradient_exec --then``）。

``python -m aosr.gui.gradient_carry_run <工作資料夾> <第幾步> --engine-commit <提交> --capabilities <檔> [--settings <檔>]``

- 最佳化那一步（開始、接著跑）做完：同一次的都結束了，就替較好的那一份開完整重算。走的是手動按「完整重算」那一支
  （:meth:`GradientJobs.endpoint`），服務名、佔哪張卡、查忙、只開一次全部跟手動一樣。
- 完整重算做完：放進 04 結果，走的是手動按「放進 04 結果」那一支（:meth:`GradientFollow.adopt`）。
- 上一步不是正常結束、或有人按過停止，什麼都不開。開不了就把原因記在 ``carry.json``，不重試；兩張卡各一份時另一份的接續也不重試。

叫這一支的服務這時候還在，查忙會看到它自己：:class:`Finished` 把已經做完、只剩接續的那幾個服務當成不在，別人的照算。
從讀這一步的紀錄、選哪一份、開服務（放進 04）到記下沒接成的原因，整段只拿一次開跑鎖（:func:`carry_on`），跟網頁那一邊的手動動作、
停止、另一份的接續排隊，誰先拿到誰算數，後到的看得到前一個寫了什麼。

舊流程的工作（#2208）在建任何東西之前就停下：不接下一步、不記原因、也不在例外時補寫。

一般計算平常是網頁的子行程；這裡的服務一結束，系統會把它底下的行程全部收掉，所以計算包一層 ``systemd-run --scope`` 放到
自己的範圍（行程代號、組號、環境都不變，網頁照樣認得、停得掉）。
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.gui.construction_input import web_scheme_problems
from aosr.gui.fem_device import FemDeviceSetting
from aosr.gui.gradient_carry import (
    CarryProblem, carried_members, chosen_of, is_running, member_states, read_carry, still_wanted, write_carry,
)
from aosr.gui.gradient_follow import GradientFollow
from aosr.gui.gradient_jobs import GradientJob, GradientJobs, JobBusy, Launcher, SystemdLauncher
from aosr.gui.gradient_launch import read_groups
from aosr.gui.gradient_records import ReadOnlyJob, job_admitted, refuse_read_only
from aosr.gui.jobs import JobManager
from aosr.gui.problem_text import plain_problems
from aosr.gui.systemd_launcher import USER_RUNTIME_ROOT, LaunchFailed
from aosr.gui.zone_result_routes import BaselineDeps, start_baseline_alongside
from aosr.reporting.physics_identity import physics_identity

_LOG = logging.getLogger(__name__)
# 跟網頁開一般計算用的同一支（app.py 的預設；考卷核兩邊相同）。
RUN_SCHEME: Final = (sys.executable, "-m", "aosr.reporting.scheme_cli", "run")
BUSY_TEXT: Final = "整台機器同時只跑一件，那時候別的計算正在跑"
BROKEN_TEXT: Final = "接續的程式出錯了，原因在這一次的紀錄裡"
# 這幾種照錯誤自己那一句寫給人看，其餘是程式出錯（:data:`BROKEN_TEXT`）。
EXPECTED: Final = (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired)


class Finished:
    """同一個開服務的層，只是 ``units`` 這幾個（步驟做完了、正在接續）查起來是不在；開跑鎖 :func:`carry_on` 已經拿著，不再拿一次。"""

    def __init__(self, launcher: Launcher, units: frozenset[str]) -> None:
        self._launcher, self._units = launcher, units

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self._launcher.launch(unit, argv, env=env, cwd=cwd)

    def is_active(self, unit: str) -> bool:
        return unit not in self._units and self._launcher.is_active(unit)

    def active_units(self) -> set[str]:
        return self._launcher.active_units() - self._units

    def stop(self, unit: str) -> None:
        self._launcher.stop(unit)

    def starting(self) -> AbstractContextManager[object]:
        return nullcontext()

    def permits(self) -> Path:
        return self._launcher.permits()


def _beside(jobs: GradientJobs, units: frozenset[str]) -> GradientJobs:
    """同一個資料夾的另一個管理員，只差 :class:`Finished`。選卡規則綁著管理員自己，所以整個重建，不只換開服務那一層。"""
    return GradientJobs(jobs.data_dir, launcher=Finished(jobs.launcher, units), engine_commit=jobs.engine_commit,
                        capabilities=jobs.capabilities, scheme_lock=jobs.scheme_lock, settings_path=jobs.settings_path, python=jobs.python)


def _why(error: Exception) -> str:
    if not isinstance(error, EXPECTED):
        return BROKEN_TEXT
    if isinstance(error, JobBusy):
        return BUSY_TEXT
    if isinstance(error, subprocess.TimeoutExpired):
        return "開服務沒有回應"
    if isinstance(error, ValidationError):
        return "完整數據匯出的方案讀不進來"
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__


def _hold(jobs: GradientJobs, job: GradientJob, error: Exception) -> None:
    """沒接下去：原因記在做完的那一步上（還拿著開跑鎖）。已經走了新的一步（開服務那一刻才失敗）就由那一步自己講。"""
    now = jobs._job(job.job_id)
    if len(now.steps) == len(job.steps) and job_admitted(jobs._dir(job.job_id)):
        write_carry(jobs._dir(job.job_id), CarryProblem(step=len(job.steps) - 1, text=_why(error)))
    _LOG.warning("%s 第 %d 步做完，沒有自動接下去：%s", job.job_id, len(job.steps) - 1, error, exc_info=not isinstance(error, EXPECTED))


def _recalculate(jobs: GradientJobs, job: GradientJob) -> None:
    """同一次的都結束了：替較好的那一份開完整重算。還有一份在跑就什麼都不做，由最後結束的那一份來接；
    選中的那一份被停過、或這一次已經試過沒接成（不管記在哪一份），也不再開。"""
    members = carried_members(jobs, job, read_groups(jobs, jobs._jobs()))
    if any(is_running(jobs, one) for one in members):
        return
    chosen = chosen_of(jobs, members, member_states(jobs, members))
    if chosen is None or chosen.steps[-1].kind == "endpoint" or not still_wanted(jobs, chosen, members):
        return
    try:
        _beside(jobs, frozenset(one.steps[-1].unit for one in members)).endpoint(chosen.job_id)
    except Exception as error:
        _hold(jobs, chosen, error)


def carry_on(follow: GradientFollow, job_id: str, index: int) -> None:
    """第 ``index`` 步的服務做完了：照這一步是哪一種接下一步。沒開自動、已經走了別的一步、被停掉的都不動。
    從頭到尾拿著開跑鎖，沒接成的原因也在鎖裡寫好才放。"""
    jobs = follow.gradient
    refuse_read_only(jobs._dir(job_id))
    with jobs.launcher.starting():
        refuse_read_only(jobs._dir(job_id))
        job = jobs._job(job_id)
        if read_carry(jobs._dir(job_id)) is None or len(job.steps) != index + 1 or job.steps[-1].stop_requested:
            return
        try:
            if job.steps[-1].kind != "endpoint":
                _recalculate(jobs, job)
            elif still_wanted(jobs, job):
                follow.adopt(job_id)
        except Exception as error:
            _hold(jobs, job, error)


def own_scope(command: Sequence[str]) -> tuple[str, ...]:
    """把一支計算放到自己的範圍跑：叫它的服務結束時不會一起被收掉。計算的環境不帶這一格，所以另外給。"""
    return ("env", f"XDG_RUNTIME_DIR={USER_RUNTIME_ROOT / str(os.getuid())}", "systemd-run", "--user", "--scope", "--quiet", "--collect",
            *command)


def build_follow(data_dir: Path, *, engine_commit: str, capabilities: Path, settings: Path | None) -> GradientFollow:
    """跟網頁（``app.GuiHandlers``）同一套接法，只有計算多包一層 :func:`own_scope`。不建整個網頁：那會把正在先準備資料的標成中斷。"""
    table, directivity = load_capabilities(capabilities), load_directivity_defaults(config_path("directivity_defaults.toml"))
    device = FemDeviceSetting(data_dir)
    runs = JobManager(data_dir, own_scope(RUN_SCHEME), engine_commit, capabilities, save_views=True,
                      fem=lambda: device.compute("room_run_fem"))
    lock = threading.RLock()
    runs._lock = lock
    jobs = GradientJobs(data_dir, launcher=SystemdLauncher(), engine_commit=engine_commit, capabilities=capabilities,
                        scheme_lock=lock, settings_path=settings)
    baseline = BaselineDeps(data_dir, runs, table, directivity, physics_identity(capabilities=table, directivity=directivity))

    def problems(document: object) -> list[str]:
        found = web_scheme_problems(document, capabilities=table, directivity=directivity)
        return [str(item["text"]) for item in plain_problems(found, document)] if found else []

    return GradientFollow(jobs, runs, problems, lambda scheme, run_id: start_baseline_alongside(baseline, scheme, run_id))


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m aosr.gui.gradient_carry_run")
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("--engine-commit", required=True)
    parser.add_argument("--capabilities", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default=None)
    given = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    job_dir: Path = given.job_dir.resolve()
    try:
        refuse_read_only(job_dir)  # 建管理員之前就判：建它會動到網頁資料夾
        follow = build_follow(job_dir.parent.parent, engine_commit=given.engine_commit, capabilities=given.capabilities,
                              settings=given.settings)
        carry_on(follow, job_dir.name, given.index)
    except ReadOnlyJob as refused:
        sys.stderr.write(f"不自動接下去：{refused}\n")
        return 1
    except Exception as error:
        _LOG.exception("自動接著做出錯")
        if not job_admitted(job_dir):
            return 1
        write_carry(job_dir, CarryProblem(step=given.index, text=_why(error) if isinstance(error, LaunchFailed) else BROKEN_TEXT))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
