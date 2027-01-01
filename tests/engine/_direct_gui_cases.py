"""第三階段網頁考卷共用的直解夾具（#2216）：假房間、工作管理員、開好的網頁、停在各步的直解工作。

工作一律走產品自己的預覽與開跑（:mod:`aosr.gui.gradient_direct`）開出來，只有「開服務」那一層是假的（``_fake_launcher``）；
搜尋資料夾裡的檔由這裡寫，格式照產品的文件模型，沒有一格是算出來的。名字與數字全是編的。

這一支不碰舊替身、不載入 JAX、不匯入任何考卷檔。``_direct_page_case`` 經由 ``_finish_page_case`` 連著舊考卷、會載入 JAX，
所以這裡不從它拿東西。真瀏覽器那幾支要的瀏覽器夾具與開頁也在這裡（``test_gui_browser`` 是考卷檔，不能匯入）；
只有真的開瀏覽器時才載入 Playwright，不開瀏覽器的考卷不多花那一段。
"""
from __future__ import annotations

import functools
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast
from urllib.parse import urlsplit

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.config.capabilities import load_capabilities
from aosr.config.construction_presets import load_construction_presets
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.porous_model_ranges import load_porous_model_ranges
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.result_documents import (
    DIRECT_ENDPOINT_VERSION, DIRECT_PROJECT_VERSION, DIRECT_RESULT_VERSION, DirectProject, StartCheck, direct_gradient_id,
)
from aosr.gui import gradient_carry_run, gradient_direct
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_carry import write_carry
from aosr.gui.gradient_exec import StepExit, write_exit
from aosr.gui.gradient_follow import GradientFollow
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed
from aosr.gui.gradient_records import write_text_atomic
from aosr.gui.jobs import JobManager
from aosr.gui.zone_design import DesignSettings, read_design, write_design
from aosr.materials import library
from aosr.materials.construction_models import MeasuredImpedance
from aosr.materials.library import LibraryEntry
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gui_cache import _startup_identity
from tests.engine._gradient_gui_cases import NAME, SEARCH, STATUS, Record, _design, _finish, _scheme
from tests.engine._result_more import PLAN_VIEW_PLAN, RESULT_MORE_OPEN

if TYPE_CHECKING:
    from playwright.sync_api import Browser, ConsoleMessage, Error, Page, Request, Response, Route

VIEW = {"X-AOSR-View": "1"}
JOBS = "/api/gradient/jobs"
RUNS = "/api/gradient/runs"
NOTHING = (sys.executable, "-c", "pass")  # 一般計算、模態與房間模型的執行程式都換成什麼都不做的


# ---- 同一支考卷裡不會變的幾份 ----

def _by_file[T](read: Callable[[Path], T]) -> Callable[[Path | str], T]:
    """讀一份設定檔的結果照路徑與內容記著：檔沒變就不重讀；回的都是凍結的資料，題跟題之間共用不會互相改到。"""
    kept: dict[tuple[str, bytes], T] = {}

    def remembered(path: Path | str) -> T:
        key = (str(path), Path(path).read_bytes())
        if key not in kept:
            kept[key] = read(Path(path))
        return kept[key]

    return remembered


_CATALOG = functools.cache(library.catalog_entries)
_PRESETS, _SEARCH_SETTINGS = _by_file(load_construction_presets), _by_file(load_material_gradient_settings)
_PROGRAM = _by_file(lambda path: calculation_fingerprint(capabilities_path=path))
_TABLES: dict[int, tuple[library.MeasuredTable, MeasuredImpedance]] = {}
_TO_PHYSICS = library.MeasuredTable.to_physics


def _table_once(table: library.MeasuredTable) -> MeasuredImpedance:
    """同一張凍結的阻抗表只換算一次（認物件本身，連表一起留著，代號不會被別張表重用）；認材料名字時每一區都要換算整個材料庫。"""
    if id(table) not in _TABLES:
        _TABLES[id(table)] = (table, _TO_PHYSICS(table))
    return _TABLES[id(table)][1]


@pytest.fixture
def steady_program(monkeypatch: pytest.MonkeyPatch) -> None:
    """內建材料表、構造預設、搜尋設定、程式指紋與物理身分在一支考卷跑完之前都不會變：每個工人真的算、真的讀一次，之後沿用（#2072）。
    只換讀的次數，值是產品那幾支自己算的。會改程式檔或內建材料的題不要掛。"""
    monkeypatch.setattr(library, "catalog_entries", _CATALOG)
    monkeypatch.setattr(library, "load_construction_presets", _PRESETS)
    monkeypatch.setattr(library.MeasuredTable, "to_physics", _table_once)
    monkeypatch.setattr("aosr.gui.gradient_resumable.physics_identity", _startup_identity)
    for module in ("aosr.materials.library", "aosr.gui.gradient_jobs", "aosr.gui.gradient_direct"):
        monkeypatch.setattr(f"{module}.load_material_gradient_settings", _SEARCH_SETTINGS)
    for module in ("aosr.gui.app", "aosr.gui.gradient_resumable"):
        monkeypatch.setattr(f"{module}.calculation_fingerprint", lambda *, capabilities_path: _PROGRAM(capabilities_path))


# ---- 資料夾 ----

def _direct_data(tmp_path: Path, kind: str = "zoned", design: dict[str, dict[str, str]] | None = None) -> Path:
    """網頁資料夾：一份方案與它的分區做法。沒有任何替身檔。"""
    return _direct_room(tmp_path / "data", _scheme(kind), _design(SEARCH if design is None else design))


def _direct_room(data_dir: Path, scheme: Scheme, design: DesignSettings | None = None) -> Path:
    """再放一間房（方案與做法照產品的格式存）；回網頁資料夾。"""
    for folder in ("schemes", "designs"):
        (data_dir / folder).mkdir(parents=True, exist_ok=True)
    (data_dir / "schemes" / f"{scheme.scheme_id}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    if design is not None:
        write_design(data_dir, design, scheme)
    return data_dir


def _direct_zone(path: Path, wall: str, zone_id: str, **changes: object) -> None:
    """一份方案檔（存著的、或某一跑的快照）裡那一區換掉幾格；存回去照產品的格式。"""
    document = json.loads(path.read_bytes())
    zone, = (item for item in document["scene"]["surface_zones_by_wall"][wall] if item["id"] == zone_id)
    zone.update(changes)
    path.write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")


def _direct_forget_original(data_dir: Path, name: str) -> None:
    """放進 04 時自動指回開跑那一刻的房間（#1742），結果頁就不提醒；這裡清掉它，等於之前存的舊資料、或人手清掉的。"""
    design = read_design(data_dir, name)
    assert design is not None and design.original_scheme_id is not None
    scheme = Scheme.model_validate_json((data_dir / "schemes" / f"{name}.json").read_bytes())
    write_design(data_dir, design.model_copy(update={"original_scheme_id": None}), scheme)


def _direct_jobs(data_dir: Path, launcher: FakeLauncher, cards: int | Callable[[], int | None] | None = None,
                 *, settings: Path | None = None) -> GradientJobs:
    """這個資料夾的工作管理員；``cards`` 是這台有幾張卡（給函式就每次現問），沒給就是沒指定。"""
    count = cards if callable(cards) or cards is None else lambda: cards
    return GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), settings_path=settings, gpu_cards=count)


def _direct_follow(jobs: GradientJobs) -> GradientFollow:
    """明細與「放進 04」那一層，照產品接在同一個工作管理員上；一般計算是真的登記，執行程式什麼都不做。"""
    return GradientFollow(jobs, JobManager(jobs.data_dir, NOTHING, "a" * 40, config_path("capabilities.toml")), lambda document: [])


# ---- 不經網址開跑（跟網址走同一支） ----

def _direct_order(shown: Record, pick: str | None = None, *, carry_on: bool = False) -> gradient_direct.StartOrder:
    """照預覽給的那一份按下去：預覽代號、動作與它的確認碼；給了兩個動作時 ``pick`` 要講按哪一個。"""
    action, = (one for one in cast(list[Record], shown["actions"]) if pick in (None, one["id"]))
    return gradient_direct.StartOrder.model_validate({
        "plan_id": shown["plan_id"], "action": action["id"], "parameters": {"carry_on": carry_on}, "confirmation_id": action["confirmation_id"]})


def _direct_press(jobs: GradientJobs, name: str = NAME, *, carry_on: bool = False, pick: str | None = None, **parameters: object) -> str:
    """看著現在的預覽按下去；回（第一份的）工作代號，已經在跑的回原來那個。開不起來照丟。"""
    shown = gradient_direct.preview(jobs, name, gradient_direct.PlanParameters.model_validate(parameters))
    return gradient_direct.start(jobs, name, _direct_order(shown, pick, carry_on=carry_on), str(shown["input_version"]))


def _direct_open(jobs: GradientJobs, name: str = NAME, *, carry_on: bool = False, pick: str | None = None, **parameters: object) -> list[str]:
    """按下去真的開了新的；回這一次開的每一份，照開的順序（兩份時就是卡 1、卡 2）。"""
    before = {path.name for path in jobs.root.iterdir()}
    first = _direct_press(jobs, name, carry_on=carry_on, pick=pick, **parameters)
    opened = [job.job_id for job in reversed(jobs._jobs()) if job.job_id not in before]
    assert first in opened
    return opened


# ---- 搜尋資料夾裡的檔 ----

@functools.cache
def _current_program() -> tuple[str, str]:
    """現在這一份程式的物理身分與計算程式指紋（整輪考卷不會變，算一次）。"""
    table = config_path("capabilities.toml")
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    return _startup_identity(capabilities=load_capabilities(table), directivity=directivity), calculation_fingerprint(capabilities_path=table)


@functools.cache
def _scoring(purpose: str) -> str:
    """現在開跑時專案檔會記的評分目標身分；沒登記過的用途算不出來，給一串假的。"""
    try:
        return gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), purpose).fingerprint
    except KeyError:
        return "3" * 64


def _direct_folder(data_dir: Path, job_id: str, status: Record | None = None, **changes: object) -> Path:
    """命令列開好了自己的資料夾：格式完整的直解專案檔，記的每一樣都跟現在相同（接得起來）；``changes`` 換掉其中幾格，
    ``status`` 順便寫一份狀態檔。回搜尋資料夾。"""
    directory = data_dir / "gradient" / job_id
    physics, program = _current_program()
    point, purpose = ("0x1.0p+0",) * 3, str(json.loads((directory / "scheme.json").read_bytes())["purpose"])
    fields: Record = {
        "format_version": DIRECT_PROJECT_VERSION, "solver": "direct", "input_version": "v-a", "direct_model_digest": "4" * 64,
        "slab_cuts": {"x0@r0_c0": (0.05, 0.1)}, "refinement_target": 1e-13, "residual_limit": 1e-9,
        "start_check": StartCheck(frequencies=3, max_residual=1e-14, max_refinement_steps=1, seconds=0.5),
        "scheme_path": str(directory / "scheme.json"), "scheme_sha256": hashlib.sha256((directory / "scheme.json").read_bytes()).hexdigest(),
        "presets": ("x", None), "purpose": purpose, "settings_path": str(config_path("material_gradient.toml")),
        "settings_fingerprint": "1" * 64, "template_settings_fingerprint": "2" * 64, "objective_settings_fingerprint": _scoring(purpose),
        "program_fingerprint": program, "capabilities_path": str(config_path("capabilities.toml")), "physics_identity": physics,
        "mesh_hash": "mesh", "source_points": {"left": point}, "receiver_points": {"main": point}, "engine_commit": None,
        "started_at": "2026-12-27T09:25:00+08:00"} | changes
    name = direct_gradient_id(DirectProject.model_construct(None, **{"gradient_id": "0" * 32, **fields}))
    project = DirectProject.model_validate({**fields, "gradient_id": name})
    folder = directory / "root" / name
    folder.mkdir(exist_ok=True)
    (folder / folder_files.PROJECT_FILE).write_text(project.model_dump_json(), encoding="utf-8")
    if status is not None:
        (folder / folder_files.STATUS_FILE).write_text(json.dumps(status), encoding="utf-8")
    return folder


def _direct_stopped(jobs: GradientJobs, launcher: FakeLauncher, job_id: str) -> Path:
    """這一份停在半路、接得起來。回搜尋資料夾。"""
    folder = _direct_folder(jobs.data_dir, job_id, STATUS)
    _direct_ended(jobs, launcher, job_id, EXIT_STOPPED)
    return folder


def _direct_ended(jobs: GradientJobs, launcher: FakeLauncher, job_id: str, code: int | None = 0, *, error: str | None = None) -> None:
    """最後那一步的服務結束了，寫下離開碼。"""
    _finish(jobs.data_dir, launcher, jobs.get(job_id), code, error=error)


def _direct_searched(jobs: GradientJobs, launcher: FakeLauncher, job_id: str, score: float = 2.0) -> Path:
    """這一份搜尋做完了：專案檔、記著搜尋分數的結果檔、離開碼 0。回搜尋資料夾。"""
    folder = _direct_folder(jobs.data_dir, job_id)
    (folder / folder_files.RESULT_FILE).write_text(json.dumps({"format_version": DIRECT_RESULT_VERSION, "value": score}), encoding="utf-8")
    _direct_ended(jobs, launcher, job_id)
    return folder


def _direct_exported(folder: Path, scheme_id: str | None = None, **changes: object) -> Path:
    """完整重算留下的兩個檔：匯出的方案（開跑快照換個代號，``changes`` 換掉其中幾格）與核它的那一份。回匯出的方案。"""
    source = json.loads((folder.parents[1] / "scheme.json").read_bytes())
    exported = folder / folder_files.EXPORTED_SCHEME_FILE
    exported.write_text(json.dumps(source | {"scheme_id": scheme_id or f"{source['scheme_id']}-gradient-0123abcd"} | changes), encoding="utf-8")
    sha = hashlib.sha256(exported.read_bytes()).hexdigest()
    (folder / folder_files.ENDPOINT_FILE).write_text(
        json.dumps({"format_version": DIRECT_ENDPOINT_VERSION, "exported_scheme_sha256": sha}), encoding="utf-8")
    return exported


def _direct_answer_zone(folder: Path, wall: str, zone_id: str, **changes: object) -> None:
    """完整重算匯出的方案裡那一區換掉幾格，核它的那一份跟著重記。"""
    exported, record = folder / folder_files.EXPORTED_SCHEME_FILE, folder / folder_files.ENDPOINT_FILE
    _direct_zone(exported, wall, zone_id, **changes)
    sha = hashlib.sha256(exported.read_bytes()).hexdigest()
    record.write_text(json.dumps(json.loads(record.read_bytes()) | {"exported_scheme_sha256": sha}), encoding="utf-8")


def _direct_recalculated(jobs: GradientJobs, launcher: FakeLauncher, job_id: str, scheme_id: str | None = None, **changes: object) -> Path:
    """完整重算也做完、方案匯出了，等著放進 04。回搜尋資料夾。"""
    folder = _direct_searched(jobs, launcher, job_id)
    jobs.endpoint(job_id)
    _direct_exported(folder, scheme_id, **changes)
    _direct_ended(jobs, launcher, job_id)
    return folder


def _direct_carrying(jobs: GradientJobs, job_id: str) -> None:
    """這一份是開著自動接續開的。"""
    write_carry(jobs._dir(job_id))


# 晚到的那個服務真的跑包一層的執行入口（``gradient_exec``），只有最後那支搜尋命令換成這個：記一行自己的服務名，等放行。
_SEARCHING = """
import pathlib, sys, time
with open(sys.argv[1], "a", encoding="utf-8") as stream:
    print(sys.argv[2], file=stream)
while not pathlib.Path(sys.argv[3]).exists():
    time.sleep(0.02)
"""


class DirectRaces(FakeLauncher):
    """開不起來、沒回應、晚一點才起來的假服務層。``endings``：服務名的尾巴 → 這一次怎麼收場：``refused`` 明確開不起來、
    ``gone`` 逾時且查到不在、``unreachable`` 逾時且查不到在不在（記進 ``dark``）；沒列到的照常開。``down``：整個服務管理查不到。
    ``timed_out``、``opening``、``asked``、``listed``、``stopping``：逾時那一刻、照常開之前、問完在不在、拿著開跑鎖列完服務、停服務，
    各另外發生什麼事。"""

    def __init__(self, **endings: str) -> None:
        super().__init__()
        self.endings = {f"-{tail}": what for tail, what in endings.items()}
        self.why = "考卷"
        self.sent: list[tuple[str, list[str]]] = []
        self.dark: set[str] = set()
        self.down = False
        self.timed_out: Callable[[str], object] = lambda unit: None
        self.opening: Callable[[], object] = lambda: None
        self.asked: Callable[[str], object] = lambda unit: None
        self.listed: Callable[[], object] = lambda: None
        self.stopping: Callable[[], object] = lambda: None
        self.running: list[subprocess.Popen[bytes]] = []
        self._work = Path(tempfile.mkdtemp(prefix="aosr-late-"))
        weakref.finalize(self, shutil.rmtree, self._work, ignore_errors=True)

    @property
    def units(self) -> list[str]:
        """送出去過的每一個服務，不管開成沒有。"""
        return [unit for unit, _argv in self.sent]

    def settle(self) -> None:
        """服務那一層好了：之後照常開、每一個都查得到。"""
        self.endings.clear()
        self.dark.clear()
        self.down = False

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.sent.append((unit, list(argv)))
        what = next((what for tail, what in self.endings.items() if unit.endswith(tail)), None)
        if what == "refused":
            raise LaunchFailed(f"服務開不起來：{self.why}")
        if what is not None:
            if what == "unreachable":
                self.dark.add(unit)
            self.timed_out(unit)
            raise LaunchFailed("啟動服務逾時，沒有回應") from subprocess.TimeoutExpired("systemd-run", 30)
        self.opening()
        super().launch(unit, argv, env=env, cwd=cwd)

    def is_active(self, unit: str) -> bool:
        if self.down or unit in self.dark:
            raise LaunchFailed("服務管理沒有回應")
        answer = super().is_active(unit)
        self.asked(unit)
        return answer

    def active_units(self) -> set[str]:
        if self.down:
            raise LaunchFailed("服務管理沒有回應")
        units = super().active_units()
        if self.start_lock.locked():
            self.listed()
        return units

    def stop(self, unit: str) -> None:
        super().stop(unit)
        self.stopping()

    def enters(self, unit: str) -> None:
        """這個服務這一刻才起來：等到它進了搜尋（先不放行）或自己退出。"""
        self.active.add(unit)
        argv = dict(self.sent)[unit]
        command = [sys.executable, "-c", _SEARCHING, str(self._work / "searched"), unit, str(self._work / "release")]
        process = subprocess.Popen([*argv[:argv.index("--") + 1], *command], env=forward_cpu_pins(child_process_env()), cwd=self._work)
        self.running.append(process)
        deadline = time.monotonic() + 60
        while unit not in self.searched() and process.poll() is None:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        if process.poll() is not None:
            self.active.discard(unit)

    def released(self) -> list[str]:
        """放行，等每一個都結束；回真的進到搜尋的是哪幾個服務，照先後。"""
        (self._work / "release").touch()
        for process in self.running:
            process.wait(timeout=60)
        return self.searched()

    def searched(self) -> list[str]:
        path = self._work / "searched"
        return path.read_text(encoding="utf-8").split() if path.is_file() else []

    def together(self, units: Sequence[str] | None = None) -> list[str]:
        """送出去的（或 ``units`` 那幾個）都起來、後送的先起來、都不放行；回同時進到搜尋的是哪幾份。"""
        try:
            for unit in reversed(self.units) if units is None else units:
                self.enters(unit)
        finally:
            found = self.released()
        return found


class DirectChain(FakeLauncher):
    """會自動接著做的假服務層：:meth:`ends` 是「這一步的命令列結束了」，跟真的服務一樣先寫離開碼、再叫接續那一支、服務才不見。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, cards: int = 2) -> None:
        super().__init__()
        monkeypatch.setattr(gradient_carry_run, "SystemdLauncher", lambda: self)
        monkeypatch.setattr(gradient_carry_run, "card_numbers", lambda: tuple(range(cards)))
        monkeypatch.setattr(gradient_carry_run, "own_scope", lambda command: (sys.executable, "-c", "pass"))

    def ends(self, job_id: str, code: int = 0, *, between: Callable[[], object] = lambda: None) -> None:
        """``between`` 在離開碼寫好、接續那一支還沒動的那一刻跑。"""
        unit, argv = next((unit, argv) for unit, argv, _, _ in reversed(self.launched) if unit.startswith(f"aosr-gradient-{job_id}-"))
        write_exit(Path(argv[3]), StepExit(exit_code=code, finished_at=time.time()))
        between()
        if "--then" in argv and code != EXIT_STOPPED:
            gradient_carry_run.main(argv[argv.index("--then") + 4:argv.index("--")])
        self.active.discard(unit)

    def opened(self) -> list[str]:
        """開過的每一步：哪一個工作的第幾步，照開的順序。"""
        return ["-".join(unit.split("-")[2:4]) for unit, *_ in self.launched]


# ---- 一段算到一半的搜尋 ----

def _iso(moment: float) -> str:
    return datetime.fromtimestamp(moment, UTC).isoformat(timespec="seconds")


def _direct_computing(folder: Path, **changes: object) -> None:
    """最後一步改成 74 分鐘前開的、工作行程 73 分鐘前起來寫的狀態檔，加上一份進度：往下走算了 23 次、從 72 分半前算起、
    上一次 40 秒前算完花了 77 秒。``changes`` 裡時刻那幾格給數字就是幾秒前（負的是未來）。
    跟產品一樣寫好才換上去：網頁同時在讀，直接改寫會被讀到寫了一半的檔。"""
    now = time.time()
    started = _iso(now - 73 * 60)
    record = folder.parents[1] / "job.json"
    job = json.loads(record.read_text(encoding="utf-8"))
    job["steps"][-1]["launched_at"] = now - 74 * 60
    write_text_atomic(record, json.dumps(job))
    write_text_atomic(folder / folder_files.STATUS_FILE, json.dumps({**STATUS, "started_at": started}))
    progress = {"started_at": started, "phase": "descent", "round_number": None, "phase_started_at": 72.5 * 60,
                "redo_from": 72.5 * 60, "evaluations": 23, "last_finished_at": 40, "last_seconds": 77.0,
                "usual_seconds": 78.0, **changes}
    for key in ("phase_started_at", "redo_from", "last_finished_at"):
        if isinstance(ago := progress[key], (int, float)):
            progress[key] = _iso(now - ago)
    write_text_atomic(folder / folder_files.SEARCH_PROGRESS_FILE, json.dumps(progress))


# ---- 開好的網頁 ----

class DirectPage(NamedTuple):
    """真的網頁程式（路由、鎖、錯誤回覆都是產品的），用不開瀏覽器的客戶端打。"""

    app: Starlette
    client: TestClient
    launcher: FakeLauncher
    data_dir: Path
    jobs: GradientJobs  # 同一個資料夾、同一個假服務的另一個工作管理員：寫檔、寫離開碼與直接讀狀態用

    def plan(self, name: str = NAME, /, **parameters: object) -> httpx.Response:
        return cast(httpx.Response, self.client.post(f"/api/gradient/schemes/{name}/plan", json={"parameters": parameters}, headers=VIEW))

    def shown(self, name: str = NAME, /, **parameters: object) -> Record:
        answer = self.plan(name, **parameters)
        assert answer.status_code == 200, answer.text
        return cast(Record, answer.json())

    def start(self, shown: Record, pick: str | None = None, /, **changes: object) -> httpx.Response:
        """照畫面給的那一份送；``changes`` 換掉請求裡的幾格。"""
        order = _direct_order(shown, pick).model_dump(mode="json") | changes
        return cast(httpx.Response, self.client.post(
            f"/api/gradient/schemes/{shown['scheme_id']}/start?checked={shown['input_version']}", json=order, headers=VIEW))

    def opened(self, **parameters: object) -> str:
        """預覽再按開始，回（第一份的）工作代號。"""
        answer = self.start(self.shown(**parameters))
        assert answer.status_code == 200, answer.text
        return str(answer.json()["job_id"])

    def act(self, job_id: str, action: str, **query: str) -> httpx.Response:
        """最佳化材料頁的停止、接續、跑終點。"""
        return cast(httpx.Response, self.client.post(f"{JOBS}/{job_id}/{action}", params=query, json={}, headers=VIEW))

    def adopt(self, job_id: str) -> httpx.Response:
        """收尾清單的「放進 04」。"""
        return cast(httpx.Response, self.client.post(f"{RUNS}/{job_id}/adopt", json={}))

    def items(self) -> dict[str, Record]:
        """新頁的清單，照工作代號。"""
        return {str(item["job_id"]): item for item in self.client.get(JOBS, headers=VIEW).json()["jobs"]}

    def view(self, job_id: str) -> Record:
        """共用頁讀的那一份完整檢視。"""
        return cast(Record, self.client.get(f"{JOBS}/{job_id}").json())

    def detail(self, job_id: str) -> Record:
        answer = self.client.get(f"{RUNS}/{job_id}/detail", headers=VIEW)
        assert answer.status_code == 200, answer.text
        return cast(Record, answer.json())

    def job_ids(self) -> list[str]:
        """真的寫下工作紀錄的那幾個。"""
        return sorted(path.name for path in (self.data_dir / "gradient").iterdir() if (path / "job.json").is_file())

    def command(self, index: int = -1) -> list[str]:
        """第幾個服務交給搜尋命令列的那一串（從 ``start``／``resume``／``endpoint`` 起）。"""
        argv = self.launcher.launched[index][1]
        return argv[argv.index("aosr.gradient.cli") + 1:]


def _direct_app(data_dir: Path, launcher: FakeLauncher, *, settings: Path | None = None,
                cards: int | Callable[[], int | None] | None = None) -> Starlette:
    return create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher, gradient_settings=settings,
                                  runner=NOTHING, modal_runner=NOTHING, room_model_runner=NOTHING, room_model_high_runner=NOTHING,
                                  gpu_cards=cards if callable(cards) or cards is None else lambda: cards))


@contextmanager
def _direct_serve(data_dir: Path, launcher: FakeLauncher | None = None, *, settings: Path | None = None,
                  cards: int | Callable[[], int | None] | None = None) -> Iterator[DirectPage]:
    """開一份網頁；``cards`` 同 :func:`_direct_jobs`。"""
    launcher = launcher or FakeLauncher()
    app = _direct_app(data_dir, launcher, settings=settings, cards=cards)
    with TestClient(app, base_url="http://localhost") as client:
        yield DirectPage(app, client, launcher, data_dir, _direct_jobs(data_dir, launcher, cards, settings=settings))


def _flags(command: list[str], name: str) -> list[str]:
    """命令列裡這個參數給過的每一個值，照順序。"""
    return [command[index + 1] for index, word in enumerate(command) if word == name]


def _refused(answer: httpx.Response, status: int, code: str) -> str:
    """新頁看的那種拒絕：狀態碼、代號都對，回那一句白話。"""
    assert answer.status_code == status, answer.text
    error = cast(Record, answer.json()["error"])
    assert set(error) == {"code", "message", "retryable", "next_step"} and error["code"] == code, error
    return str(error["message"])


# ---- 真的瀏覽器 ----

NEVER_MATCHES = "**/__aosr_keep_intercepting__"  # 什麼都對不到、從頭掛到尾的那一條（見 tests/test_browser_keeps_interception.py）
GONE = ("/prepare", "/build", "/reach", "/original-walls", "/surrogate", "/surrogates")  # 舊替身那幾條請求，新頁不准再問
_FLAT_ZONE_VIEW = "try { if (localStorage.getItem('aosr-zone-view') === null) localStorage.setItem('aosr-zone-view', 'flat'); } catch {}"


@functools.cache
def _once() -> tuple[tuple[str, Callable[..., object], Callable[..., object]], ...]:
    """只看程式自己帶的檔、整輪考卷不會變，卻佔每次預覽一大半時間的那幾張內建表，與每一筆材料換成物理用的那一份：
    （名字、原來那一支、只真算一次的那一支）。同 _gui_cache 的做法。"""
    surfaces: dict[int, tuple[LibraryEntry, object]] = {}
    real = library.fixed_surface

    def surface(entry: LibraryEntry) -> object:
        """照物件本身記（連物件一起留著，代號不會被重用）：材料是不可改的，同一個物件換出來的永遠一樣。"""
        if id(entry) not in surfaces:
            surfaces[id(entry)] = entry, real(entry)
        return surfaces[id(entry)][1]

    tables = (library.catalog_entries, library.builtin_entries, load_construction_presets, load_porous_model_ranges)
    return (*((table.__name__, table, functools.cache(table)) for table in tables), ("fixed_surface", real, surface))


def _count_once(patch: pytest.MonkeyPatch) -> None:
    """這段期間網頁程式讀那幾張表、算啟動的物理身分都只真的算一次。"""
    for module in [module for name, module in sys.modules.items() if name.startswith("aosr.")]:
        for name, table, once in _once():
            if vars(module).get(name) is table:
                patch.setattr(module, name, once)
    patch.setattr("aosr.gui.app.physics_identity", _startup_identity)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """這一支考卷共用的一個瀏覽器；開著的期間內建表與網頁啟動的物理身分只真算一次。"""
    from playwright.sync_api import sync_playwright

    with pytest.MonkeyPatch.context() as patch, sync_playwright() as playwright:
        _count_once(patch)
        launched = playwright.chromium.launch()
        try:
            yield launched
        finally:
            launched.close()


@dataclass
class DirectTab:
    """一個開好的分頁，加上它開著期間送出的寫入、沒成功的回覆與每一種錯。路徑都不含問號後面。"""

    page: Page
    base: str
    posts: list[tuple[str, Record]] = field(default_factory=list)
    missed: list[tuple[int, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    asked: list[str] = field(default_factory=list)
    waiting: set[Request] = field(default_factory=set)

    def settled(self) -> None:
        """等到送出去的都有了下文、又靜了一小段（頁面讀完一份才會再問下一份）。"""
        quiet = 0
        for _ in range(1200):
            quiet = 0 if self.waiting else quiet + 1
            if quiet == 5:
                return
            self.page.wait_for_timeout(20)
        raise AssertionError(f"一直有沒回的：{[request.url for request in self.waiting]}")

    def sent(self, action: str) -> list[Record]:
        """送出過的這一種寫入（路徑的最後一段），照先後。"""
        return [body for path, body in self.posts if path.rsplit("/", 1)[-1] == action]

    def paths(self, *actions: str) -> list[str]:
        """這幾種寫入各送到哪裡，照先後。"""
        return [path for path, _ in self.posts if path.rsplit("/", 1)[-1] in actions]


@contextmanager
def _direct_site(data_dir: Path, launcher: FakeLauncher, *, settings: Path | None = None,
                 cards: int | Callable[[], int | None] | None = None) -> Iterator[str]:
    """同一份網頁程式真的開在本機一個空的埠上，給瀏覽器連；回網址開頭。"""
    app = _direct_app(data_dir, launcher, settings=settings, cards=cards)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "本機網頁沒有起來"
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


@contextmanager
def _direct_visit(browser: Browser, data_dir: Path, launcher: FakeLauncher, address: str = f"/gradient?scheme={NAME}", *,
                  missed: Sequence[int] = (), settings: Path | None = None, cards: int | Callable[[], int | None] | None = None,
                  timezone_id: str | None = None) -> Iterator[DirectTab]:
    """開一份網頁、用真的瀏覽器打開 ``address``（沒給就是這一間的最佳化材料頁）。離開時核：沒有腳本錯與主控台錯、
    沒有問舊替身那幾條、沒成功的回覆剛好就是 ``missed`` 那幾種狀態碼。
    假時鐘在導覽前裝上：時間照走，另可快轉，不真等每 5 秒的更新。"""
    with (_direct_site(data_dir, launcher, settings=settings, cards=cards) as base,
          _direct_tab(browser, base, address, missed=missed, timezone_id=timezone_id) as tab):
        yield tab


@contextmanager
def _direct_tab(browser: Browser, base: str, address: str, *, missed: Sequence[int] = (), timezone_id: str | None = None) -> Iterator[DirectTab]:
    context = browser.new_context(viewport={"width": 1400, "height": 1100}, timezone_id=timezone_id)
    page = context.new_page()
    page.clock.install()
    for script in (RESULT_MORE_OPEN, PLAN_VIEW_PLAN, _FLAT_ZONE_VIEW):
        page.add_init_script(script)
    page.route(NEVER_MATCHES, lambda route: route.continue_())
    tab = DirectTab(page, base)

    def on_request(request: Request) -> None:
        path = urlsplit(request.url).path
        tab.asked.append(path)
        tab.waiting.add(request)
        if request.method == "POST":
            tab.posts.append((path, cast(Record, json.loads(request.post_data or "{}"))))

    def on_done(request: Request) -> None:
        tab.waiting.discard(request)

    def on_response(response: Response) -> None:
        if response.status >= 400:
            tab.missed.append((response.status, urlsplit(response.url).path))

    def on_console(message: ConsoleMessage) -> None:
        if message.type == "error" and "Failed to load resource" not in message.text:  # 那一種由 missed 核
            tab.errors.append(message.text)

    def on_page_error(error: Error) -> None:
        tab.errors.append(str(error))
    page.on("request", on_request)
    page.on("response", on_response)
    page.on("requestfinished", on_done)
    page.on("requestfailed", on_done)
    page.on("console", on_console)
    page.on("pageerror", on_page_error)
    try:
        page.goto(f"{base}{address}", wait_until="load")
        tab.settled()
        yield tab
        assert tab.errors == []
        assert {status for status, _ in tab.missed} == set(missed), tab.missed
        assert not [path for path in tab.asked if path.endswith(GONE)]
    finally:
        context.close()


def _same_path(path: str) -> Callable[[str], bool]:
    """只比網址的路徑，不管問號後面。"""
    return lambda url: urlsplit(url).path == path


def _hold(page: Page, path: str) -> list[Route]:
    """扣住這條路徑的每一個請求不回。"""
    held: list[Route] = []
    page.route(_same_path(path), lambda route: held.append(route))
    return held


def _until(page: Page, ready: Callable[[], object]) -> None:
    """等到考卷這一頭看到了（扣到請求、檔寫好了）；頁面的時鐘停住也等得到。"""
    for _ in range(600):
        if ready():
            return
        page.wait_for_timeout(25)
    raise AssertionError("等不到")


def _release(page: Page, held: list[Route]) -> None:
    """放行扣住的每一個，等回覆整份回到瀏覽器、頁面處理完。"""
    _until(page, lambda: held)
    for route in held:
        path = urlsplit(route.request.url).path
        with page.expect_response(_reply_from(path)) as event:
            route.continue_()
        assert event.value.ok
    _flush(page)


def _reply_from(path: str) -> Callable[[Response], bool]:
    return lambda reply: urlsplit(reply.url).path == path


def _flush(page: Page) -> None:
    """跟伺服器來回兩趟：在這之前已經回到瀏覽器的回覆，頁面都處理完了。"""
    for _ in range(2):
        page.evaluate("() => fetch('/api/schemes').then((reply) => reply.json())")


def _pause(page: Page) -> None:
    """停住頁面的時鐘，之後的更新由考卷推；剛好在更新就等它做完。"""
    page.clock.pause_at(datetime.fromtimestamp(float(page.evaluate("Date.now()")) / 1000 + 1, UTC))
    page.wait_for_function("() => !polling")


def _polled(page: Page) -> None:
    """推一次每 5 秒的更新，等它整趟做完。"""
    with page.expect_response(_reply_from(JOBS)):
        page.clock.run_for(5000)
    page.wait_for_function("() => !polling", polling=20)
    _flush(page)


def _tab_to(page: Page, selector: str) -> None:
    """用鍵盤走到那一顆。"""
    for _ in range(80):
        if page.locator(f"{selector}:focus").count():
            return
        page.keyboard.press("Tab")
    raise AssertionError(f"按 Tab 走不到 {selector}")
