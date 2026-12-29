"""#1751 G3：開跑邊角——開服務那一層失敗時，怎麼判斷服務實際有沒有起來。

只考三條規矩加兩條路：
- 逾時後第一次查離開碼回「沒有」、第二次才丟 OSError：查不動就不准當成失敗去寫離開碼檔（要留著原檔、回白話錯誤）；
- LaunchFailed 包著 TimeoutExpired（__cause__）仍算逾時，照樣去查離開碼與服務；
- 非逾時的失敗不准去查離開碼與服務（直接算失敗）；
- 接續與終點兩條路都走同一套判斷。

注定接不起來的那一次（#2132）：不給接續、講一句人話；命令列照樣拒收的也不再給第二次；接得起來的照舊。

同一次兩份的（#2097）另考：查不到服務時，明確被拒、逾時、有離開碼的各照已知的事實講；按下去開的就是畫面列的那幾份。

開服務那一層一律換成假的（不碰本機的 systemd），搜尋命令列不真的跑；小工具借 test_gui_gradient_jobs 那一支的。
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import subprocess
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Literal, cast

import pytest

from aosr.config.paths import config_path
from aosr.gradient import cli, folder_files
from aosr.gradient.surrogate_files import EXIT_INSTALLED, EXIT_STOPPED
from aosr.gui import gradient_completion, gradient_exec, gradient_resumable, gradient_same
from aosr.gui.gradient_cards import ActionRefused, CardRefused
from aosr.gui.gradient_completion import FolderCheck
from aosr.gui.gradient_exec import StepExit
from aosr.gui.gradient_jobs import GradientJobs, JobBusy, LaunchFailed, NeedsSurrogate, StepKind
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare, PrepareStartBody
from aosr.gui.gradient_start import RepeatFound, SeenRun
from aosr.gui.surrogate_builds import SurrogateBuilds
from aosr.gui.surrogate_slots import surrogate_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.materials import library
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.scheme import Scheme
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import OLD_PHYSICS, current_program, halted
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data as _bare_data
from tests.engine.test_gui_gradient_gpu_recheck import Cards, _files, _jobs as _card_jobs
from tests.engine.test_gui_gradient_jobs import NAME, _data, _finish, _folder, _jobs, _place_surrogate, _scheme
from tests.engine.test_gui_gradient_prepare import _finish_build, _wait_until
from tests.engine.test_gui_gradient_two_starts import (
    AUTO, FAMILIES, SETTINGS, PickyLauncher, _auto, _done, _known_surrogate, _one_group, _views,
)

Record = dict[str, object]
_fingerprint, _catalog = functools.cache(calculation_fingerprint), functools.cache(library.catalog_entries)


@pytest.fixture(autouse=True)
def _counted_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """計算程式的指紋與內建的文獻材料整支考卷不會變：只算一次（每預覽、每開一跑就要好幾次，佔掉一半時間）。"""
    monkeypatch.setattr(library, "catalog_entries", _catalog)
    monkeypatch.setattr(gradient_same, "calculation_fingerprint", _fingerprint)


class _Probe:
    """開服務失敗「之後」才開始記錄的查詢：考卷控制「查離開碼」「查服務」各回什麼。

    失敗之前（查忙、完成核對）照原本的實作走，不混進記錄裡。
    """

    def __init__(self, jobs: GradientJobs, launcher: FakeLauncher, edge: str) -> None:
        self.edge = edge
        self.calls: list[str] = []
        self.armed = False
        self.real_exit = jobs._exit
        self.real_active = launcher.is_active

    def exit(self, job_id: str, index: int) -> StepExit | None:
        if not self.armed:
            return self.real_exit(job_id, index)
        self.calls.append("exit")
        if self.edge == "timeout":
            # 第一次查回「沒有離開碼」，第二次查才丟 OSError（檔在兩次之間被換掉、權限被收走）。
            if self.calls.count("exit") == 1:
                return None
            raise OSError("exit.json 讀不到")
        return None  # quiet-timeout 與 wrapped-timeout：沒有離開碼

    def active(self, unit: str) -> bool:
        if not self.armed:
            return self.real_active(unit)
        self.calls.append("active")
        return self.edge == "wrapped-timeout"

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.armed = True
        if self.edge == "plain-failure":
            raise LaunchFailed("systemd-run 開不了服務")
        if self.edge == "quiet-timeout":
            raise subprocess.TimeoutExpired(cmd=list(argv), timeout=30)
        if self.edge == "wrapped-timeout":
            raise LaunchFailed("啟動服務逾時，沒有回應") from subprocess.TimeoutExpired(cmd=list(argv), timeout=30)
        raise subprocess.TimeoutExpired(cmd=list(argv), timeout=30)


def _ready(tmp_path: Path, action: str) -> tuple[GradientJobs, FakeLauncher, str, Path]:
    """開好一跑並收尾到「可以接續」（離開碼 1）／「可以跑終點」（離開碼 0）的狀態。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _folder(data_dir, view)
    _finish(data_dir, launcher, view, 1 if action == "resume" else 0)
    return jobs, launcher, str(view["job_id"]), data_dir


def _install(monkeypatch: pytest.MonkeyPatch, jobs: GradientJobs, launcher: FakeLauncher, edge: str) -> _Probe:
    probe = _Probe(jobs, launcher, edge)
    monkeypatch.setattr(jobs, "_exit", probe.exit)
    monkeypatch.setattr(launcher, "is_active", probe.active)
    monkeypatch.setattr(launcher, "launch", probe.launch)
    return probe


def _attempt(jobs: GradientJobs, job_id: str, action: str) -> Record | LaunchFailed:
    try:
        return cast(Record, getattr(jobs, action)(job_id))
    except LaunchFailed as error:
        return error


def _exit_file(data_dir: Path, job_id: str, index: int) -> Path:
    return data_dir / "gradient" / job_id / "steps" / f"{index}.exit.json"


@pytest.mark.parametrize("action", ["resume", "endpoint"])
def test_a_second_exit_probe_that_fails_keeps_the_record_and_answers_plainly(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓逾時後第二次查離開碼才丟 OSError 時被當成「確定沒起來」：不准寫離開碼檔蓋掉原檔，要回白話錯誤。"""
    jobs, launcher, job_id, data_dir = _ready(tmp_path, action)
    probe = _install(monkeypatch, jobs, launcher, "timeout")
    answer = _attempt(jobs, job_id, action)
    assert isinstance(answer, LaunchFailed) and "逾時" in str(answer), answer
    assert probe.calls == ["exit", "active", "exit"]
    assert not _exit_file(data_dir, job_id, 1).exists(), "查不動時要保留離開碼檔，不准寫一份失敗紀錄蓋上去"


def test_the_classifier_calls_the_exit_probe_twice_and_reports_unknown() -> None:
    """同一條規矩直接考分類器：第一次回 False、第二次丟 OSError，沒有啟動證據又有查詢失敗＝unknown。"""
    seen: list[int] = []

    def has_exit() -> bool:
        seen.append(1)
        if len(seen) == 1:
            return False
        raise OSError("exit.json 讀不到")

    verdict = gradient_exec.classify_launch_error(
        subprocess.TimeoutExpired(cmd="systemd-run", timeout=30), is_active=lambda: False, has_exit=has_exit,
    )
    assert verdict == "unknown" and seen == [1, 1]


@pytest.mark.parametrize("action", ["resume", "endpoint"])
def test_a_launch_failure_wrapping_a_timeout_is_still_probed(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓 LaunchFailed 包著 TimeoutExpired（__cause__）被當成非逾時：服務其實起來了卻被寫成失敗。"""
    jobs, launcher, job_id, data_dir = _ready(tmp_path, action)
    probe = _install(monkeypatch, jobs, launcher, "wrapped-timeout")
    answer = _attempt(jobs, job_id, action)
    assert isinstance(answer, dict), answer
    assert probe.calls[:2] == ["exit", "active"]
    assert cast(list[Record], answer["steps"])[-1]["state"] == "running"
    assert not _exit_file(data_dir, job_id, 1).exists()


@pytest.mark.parametrize("action", ["resume", "endpoint"])
def test_a_failure_that_is_not_a_timeout_never_asks_for_the_exit_record(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓非逾時的失敗也跑去查離開碼與服務：逾時以外沒有「服務可能起來了」這回事，直接算失敗。"""
    jobs, launcher, job_id, data_dir = _ready(tmp_path, action)
    probe = _install(monkeypatch, jobs, launcher, "plain-failure")
    answer = _attempt(jobs, job_id, action)
    assert isinstance(answer, LaunchFailed) and "開不了" in str(answer), answer
    assert probe.calls == [], probe.calls
    record = StepExit.model_validate_json(_exit_file(data_dir, job_id, 1).read_text(encoding="utf-8"))
    assert record.exit_code is None and "開不了" in str(record.error)


@pytest.mark.parametrize("action", ["resume", "endpoint"])
def test_resume_and_endpoint_judge_a_timed_out_launch_the_same_way(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓接續與終點兩條路沒走同一套判斷：兩條路逾時後都要查離開碼與服務、查不到證據就照失敗記下來。"""
    jobs, launcher, job_id, data_dir = _ready(tmp_path, action)
    probe = _install(monkeypatch, jobs, launcher, "quiet-timeout")
    answer = _attempt(jobs, job_id, action)
    assert isinstance(answer, LaunchFailed) and "逾時" in str(answer), answer
    assert probe.calls == ["exit", "active", "exit"]
    record = StepExit.model_validate_json(_exit_file(data_dir, job_id, 1).read_text(encoding="utf-8"))
    assert record.exit_code is None and "逾時" in str(record.error)


# ---- 查不到服務時照已知的事實講（#2097） ----

KINDS: tuple[StepKind, ...] = ("start", "resume", "endpoint")
# 這一步的結局：明確被拒、逾時後查到不在、逾時後才起來、逾時又查不到、有離開碼。
ENDINGS = ("refused", "gone", "late", "unreachable", "exited")


class StepLauncher(FakeLauncher):
    """只有名字以 ``target`` 結尾的那一步照 ``ending`` 收場，做過一次就照常。逾時跟真的那一層一樣包成 ``LaunchFailed``。
    ``dark``：查不到在不在的那幾個服務；``down``：整個服務管理都查不到。"""

    def __init__(self, target: str, ending: str) -> None:
        super().__init__()
        self.target, self.ending = target, ending
        self.asked: list[str] = []
        self.dark: set[str] = set()
        self.down = False

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.asked.append(unit)
        if not unit.endswith(self.target) or self.ending == "exited":
            super().launch(unit, argv, env=env, cwd=cwd)
            return
        self.target = "做過了"
        if self.ending == "refused":
            raise LaunchFailed("systemd-run 開不了服務")
        if self.ending == "unreachable":
            self.dark.add(unit)
        raise LaunchFailed("啟動服務逾時，沒有回應") from subprocess.TimeoutExpired("systemd-run", 30)

    def is_active(self, unit: str) -> bool:
        if self.down or unit in self.dark:
            raise LaunchFailed("服務管理沒有回應")
        return super().is_active(unit)

    def active_units(self) -> set[str]:
        if self.down:
            raise LaunchFailed("服務管理沒有回應")
        return super().active_units()


def _step_ended(tmp_path: Path, kind: StepKind, ending: str) -> tuple[Path, StepLauncher, GradientJobs, str]:
    """同一次的兩份：第一份跑完了，第二份的 ``kind`` 那一步照 ``ending`` 收場。回第二份的代號。"""
    launcher = StepLauncher({"start": "-0-gpu1", "resume": "-1-gpu1", "endpoint": "-1"}[kind], ending)
    data_dir = _data(tmp_path)
    _known_surrogate(data_dir)
    jobs = _card_jobs(data_dir, launcher, Cards(2))
    _auto(jobs)
    first, second = (unit.split("-")[2] for unit in launcher.asked)
    _done(data_dir, launcher, jobs.get(first))
    if kind == "resume":
        _finish_with(data_dir, launcher, jobs, second, EXIT_STOPPED)
        _follow(jobs.resume, second)
    elif kind == "endpoint":
        _done(data_dir, launcher, jobs.get(second))
        _follow(jobs.endpoint, second)
    if ending == "late":
        launcher.active.add(launcher.asked[-1])
    return data_dir, launcher, jobs, second


def _follow(action: Callable[[str], Record], job_id: str) -> None:
    try:
        action(job_id)
    except LaunchFailed:
        pass  # 這一步開不起來就是要考的收場


def _finish_with(data_dir: Path, launcher: FakeLauncher, jobs: GradientJobs, job_id: str, code: int) -> None:
    """有搜尋資料夾、最後一步以 ``code`` 結束。"""
    folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / folder_files.PROJECT_FILE).is_file():
        (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    _finish(data_dir, launcher, jobs.get(job_id), code)


def _shown(jobs: GradientJobs, job_id: str) -> tuple[object, list[str], list[object]]:
    """畫面拿到的：整份的狀態、按得到的按鈕、每一步自己的狀態。"""
    view = jobs.get(job_id)
    return (view["state"], [name for name, on in cast(dict[str, bool], view["actions"]).items() if on],
            [step["state"] for step in cast(list[Record], view["steps"])])


@pytest.mark.parametrize("ending", ENDINGS)
@pytest.mark.parametrize("kind", KINDS)
def test_the_last_step_says_what_is_known_when_the_service_cannot_be_asked(tmp_path: Path, kind: StepKind, ending: str) -> None:
    """抓明確被拒、已有離開碼的那一步，服務一失聯就變成「一時查不到」；逾時的才再問，晚到的看得到、停得掉。"""
    data_dir, launcher, jobs, job_id = _step_ended(tmp_path, kind, ending)
    if ending == "exited":
        _finish_with(data_dir, launcher, jobs, job_id, 0)
    running = {"start": "checking", "resume": "searching", "endpoint": "endpoint_running"}[kind]
    failed = {"start": ("failed", [], "finished"), "resume": ("failed", ["resume"], "finished"),
              "endpoint": ("endpoint_failed", ["endpoint"], "finished")}[kind]
    unknown: tuple[str, list[str], str] = ("unknown", [], "unknown")
    ended = ("done", [], "finished") if kind == "endpoint" else ("searched", ["endpoint"], "finished")
    now, lost = {"refused": (failed, failed), "gone": (failed, unknown), "late": ((running, ["stop"], "running"), unknown),
                 "unreachable": (unknown, unknown), "exited": (ended, ended)}[ending]
    before = [] if kind == "start" else ["finished"]
    assert _shown(jobs, job_id) == (now[0], now[1], [*before, now[2]])
    launcher.down = True
    assert _shown(jobs, job_id) == (lost[0], lost[1], [*before, lost[2]])
    launcher.down = False
    launcher.dark.clear()
    if ending == "unreachable":  # 查得到了：沒有離開碼、服務也不在
        assert _shown(jobs, job_id)[0] in ("interrupted", "endpoint_interrupted")
    else:
        assert _shown(jobs, job_id) == (now[0], now[1], [*before, now[2]])


@pytest.mark.parametrize("ending", ENDINGS)
@pytest.mark.parametrize("kind", KINDS)
def test_an_earlier_step_that_cannot_be_asked_only_changes_its_own_line(tmp_path: Path, kind: StepKind, ending: str) -> None:
    """抓上一步查不到，這次重試在跑卻沒有停止、跑完了卻不能跑終點。晚到的那一步後來又不見了，才重試得了。"""
    data_dir, launcher, jobs, job_id = _step_ended(tmp_path, kind, ending)
    earlier = launcher.asked[-1]
    launcher.dark.clear()
    launcher.active.discard(earlier)
    if ending == "exited" or kind == "start":  # 開跑那一步沒開成的沒有資料夾、重試不了：補上資料夾演它後來有寫
        folder = data_dir / "gradient" / job_id / "root" / ("f" * 32)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / folder_files.PROJECT_FILE).touch()
    if ending == "exited":
        _finish(data_dir, launcher, jobs.get(job_id), 1)
    (jobs.endpoint if kind == "endpoint" else jobs.resume)(job_id)
    before = [] if kind == "start" else ["finished"]
    line = "finished" if ending in ("refused", "exited") else "unknown"
    launcher.dark.add(earlier)  # 只有上一步那個服務查不到
    state = "endpoint_running" if kind == "endpoint" else "searching"
    assert _shown(jobs, job_id) == (state, ["stop"], [*before, line, "running"])
    listing = jobs.listing()
    assert listing["busy"] == job_id and listing["busy_problem"] is None and "gpu_cards" in listing
    _finish(data_dir, launcher, jobs.get(job_id), 0)
    ended = ("done", []) if kind == "endpoint" else ("searched", ["endpoint"])
    for down in (False, True):  # 跑完了：上一步查不到、整個服務管理都查不到，都還是跑完了
        launcher.down = down
        assert _shown(jobs, job_id) == (*ended, [*before, line, "finished"])


@pytest.mark.parametrize("bad", [(1,), (0, 1)])
def test_a_lost_service_brings_no_refused_run_back(tmp_path: Path, bad: tuple[int, ...]) -> None:
    """抓被拒兩次、之後開成功的，服務一失聯舊的那幾筆又列出來：清單多幾列、並排變四張、「較好」不見。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=bad)
    jobs = _card_jobs(data_dir, launcher, Cards(2))
    for attempt in range(2):
        if len(bad) == 1 and attempt == 0:
            _auto(jobs)
        else:
            with pytest.raises(LaunchFailed):
                _auto(jobs)
    launcher.refuse.clear()
    _auto(jobs)
    _one_group(jobs, launcher)
    pair = [view["job_id"] for view in _views(jobs)]
    launcher.down = True
    assert [(view["job_id"], view["state"]) for view in _views(jobs)] == [(job_id, "unknown") for job_id in pair]
    launcher.down = False
    for value, view in enumerate(_views(jobs), start=1):
        _done(data_dir, launcher, view, value=float(value))
    known = _views(jobs)
    assert [view["job_id"] for view in known] == pair and all(cast(Record, view["score"])["final"] for view in known)
    launcher.down = True
    keys = ("job_id", "group", "state", "actions", "score")
    assert [[view[key] for key in keys] for view in _views(jobs)] == [[view[key] for key in keys] for view in known]


@pytest.mark.parametrize("card", [None, 0])
def test_a_single_run_keeps_its_exit_record_as_before(tmp_path: Path, card: int | None) -> None:
    """控制組：不是同一次兩份的，逾時後不在的離開紀錄不多一格；同一次的少了那一格（舊檔）照樣讀得到，當成沒開起來。"""
    data_dir, launcher = _data(tmp_path), StepLauncher("-0" if card is None else "-0-gpu0", "gone")
    jobs = _card_jobs(data_dir, launcher, Cards(2))
    with pytest.raises(LaunchFailed, match="逾時"):
        jobs.start(NAME, GradientRequest(gpu_index=card))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    path, = (data_dir / "gradient").rglob("0.exit.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    assert set(document) == {"exit_code", "error", "signals", "finished_at"} and document["exit_code"] is None
    pair_dir, _launcher, pair, job_id = _step_ended(tmp_path / "pair", "start", "gone")
    (pair_dir / "gradient" / job_id / "steps" / "0.exit.json").write_text(json.dumps(document), encoding="utf-8")
    assert _shown(pair, job_id) == ("failed", [], ["finished"])


# ---- 按下去開的，就是畫面列的那幾份（#2097 返工） ----

Choice = Literal["ask", "new", "all"]
OTHER = f"aosr-gradient-{'a' * 32}-0-gpu0"  # 別的資料夾在卡 1 開的搜尋
OTHER_TOO = f"aosr-gradient-{'b' * 32}-0-gpu1"


class QueueLauncher(FakeLauncher):
    """``waiting`` 有東西時，下一個來拿開跑鎖的人排隊的那段時間裡發生這件事（只發生一次）。"""

    def __init__(self) -> None:
        super().__init__()
        self.waiting: Callable[[], object] | None = None
        self.queue = threading.RLock()

    def starting(self) -> AbstractContextManager[object]:
        with self.queue:  # 事情發生完之前，別的執行緒也拿不到鎖
            happens, self.waiting = self.waiting, None
            if happens is not None:
                happens()
        return super().starting()


Page = tuple[Path, QueueLauncher, GradientJobs, GradientPrepare, Cards]


def _open_page(data_dir: Path) -> Iterator[Page]:
    """兩張卡的一台：資料夾、假的開服務那一層、工作、網頁按「開始」走的那一支、數卡。設定檔是自己一份，考卷改得了。"""
    launcher, cards = QueueLauncher(), Cards(2)
    jobs = _card_jobs(data_dir, launcher, cards)
    jobs.settings_path = data_dir / "settings.toml"
    jobs.settings_path.write_text(config_path("material_gradient.toml").read_text(encoding="utf-8"), encoding="utf-8")
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)
    try:
        yield data_dir, launcher, jobs, prepare, cards
    finally:
        prepare.close()


@pytest.fixture
def page(tmp_path: Path) -> Iterator[Page]:
    """有替身的。"""
    data_dir = _data(tmp_path)
    _known_surrogate(data_dir)
    yield from _open_page(data_dir)


@pytest.fixture
def bare_page(tmp_path: Path) -> Iterator[Page]:
    """還沒有替身的。"""
    yield from _open_page(_bare_data(tmp_path, surrogate=False))


def _runs(listed: object) -> tuple[SeenRun, ...]:
    return tuple(SeenRun.model_validate(run) for run in cast(list[Record], listed))


def _line(prepare: GradientPrepare) -> tuple[SeenRun, ...]:
    """「開始」上面那一行現在列的。"""
    return _runs(cast(Record, prepare.preview(NAME, AUTO)["auto"])["runs"])


def _offered(found: RepeatFound, choice: str) -> tuple[SeenRun, ...]:
    return _runs(cast(Record, cast(Record, found.extra()["repeat"])["runs"])[choice])


def _press(prepare: GradientPrepare, choice: Choice, seen: tuple[SeenRun, ...] | None, checked: str | None = None) -> Record:
    return prepare.start(NAME, AUTO, auto=True, repeat=choice, seen=seen, checked=checked)


def _listed(prepare: GradientPrepare, choice: Choice) -> tuple[SeenRun, ...]:
    """按那一顆時畫面列的：第一次按是上面那一行，另外兩顆是提醒那一格。"""
    if choice == "ask":
        return _line(prepare)
    with pytest.raises(RepeatFound) as asked:
        _press(prepare, "ask", _line(prepare))
    return _offered(asked.value, choice)


def _opened(data_dir: Path, launcher: FakeLauncher, since: int) -> tuple[SeenRun, ...]:
    """第 ``since`` 個以後真的送出去的命令列，寫成畫面那種列法：指定哪張卡、每一面（照順序）從哪種材料開始。"""
    family = {item.template_preset: item.id for item in SETTINGS.family} | {"none": "none"}
    opened = []
    for unit, argv, _, _ in launcher.launched[since:]:
        job = json.loads((data_dir / "gradient" / unit.split("-")[2] / "job.json").read_text(encoding="utf-8"))
        presets, modes = argv[argv.index("--presets") + 1].split(","), job["plan"]["modes"]
        card = int(argv[argv.index("--gpu-index") + 1])
        assert unit.endswith(f"-gpu{card}")
        opened.append(SeenRun(card=card, start=tuple(family[preset] if mode == "search" else None
                                                      for preset, mode in zip(presets, modes, strict=True))))
    return tuple(opened)


def _allow(data_dir: Path, scheme: Scheme, *families: str) -> None:
    zones = {"x0": {"r0_c0": ZoneDesign(mode="search", allowed=families)}}
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones=zones), scheme)


def _change(page: Page, what: str, choice: Choice = "ask") -> None:
    """按的人不知道的一件事。"""
    data_dir, launcher, jobs, _, cards = page
    if what == "freed":
        launcher.active.discard(OTHER)
    elif what in ("busy", "full"):
        launcher.active.update({OTHER} if what == "busy" else {OTHER, OTHER_TOO})
    elif what == "flicker":  # 變忙又恢復原狀
        launcher.active.add(OTHER)
        launcher.active.discard(OTHER)
    elif what in ("gone", "gap", "uncounted"):  # 少一張、中間缺號、一時數不到
        cards.answer = 1 if what == "gone" else (0, 2) if what == "gap" else None
    elif what in ("taken", "finished"):  # 別頁先開了其中一種起點（還在跑、已經跑完）
        view = jobs.start(NAME, GradientRequest(gpu_index=0)) if choice == "ask" else _auto(jobs, "new")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        if what == "finished":
            _done(data_dir, launcher, view)
    elif what == "design":
        _allow(data_dir, jobs.inputs(NAME)[1], FAMILIES[0], FAMILIES[2])
    elif what == "families":  # 設定檔裡第 2、第 3 種材料對調
        assert jobs.settings_path is not None
        head, first, second, third = jobs.settings_path.read_text(encoding="utf-8").split("[[family]]")
        jobs.settings_path.write_text("[[family]]".join([head, first, third + "\n", second]), encoding="utf-8")


def _settle(page: Page) -> tuple[SeenRun, ...]:
    """擋住的都沒了（卡數得到、別的都做完）之後，畫面現在列的。"""
    _, launcher, jobs, prepare, cards = page
    launcher.active -= {OTHER, OTHER_TOO}
    cards.answer = 2
    jobs.cards.now()
    return _line(prepare)


CHANGES = ("same", "one", "flicker", "freed", "busy", "full", "gone", "gap", "uncounted", "taken", "finished", "design", "families")
CELLS = [*((choice, "listed", change) for choice in ("ask", "new", "all") for change in CHANGES),
         *(("ask", "waiting", change) for change in ("freed", "busy", "gone", "uncounted", "taken", "design", "families")),
         *((choice, "waiting", change) for choice in ("new", "all") for change in ("busy", "gone", "taken", "families"))]


@pytest.mark.parametrize(("choice", "when", "change"), CELLS)
def test_what_opens_is_what_the_page_listed(page: Page, choice: Choice, when: str, change: str) -> None:
    """抓真的送出去的卡號與每一面起點，跟按下去那一刻畫面列的不一樣。變在列出之後，或變在按了、排隊等開跑鎖的時候。
    不一樣就一份都不開、一個檔都不多；照新列的再按一次，開的就是新列的。``same``、``one``（只列一份）是照開的控制組，``flicker`` 是變忙又恢復原狀。"""
    data_dir, launcher, jobs, prepare, _ = page
    if choice != "ask":  # 第 1 種起點跑過了，才有「只跑沒跑過的」「照樣再跑」
        _done(data_dir, launcher, jobs.start(NAME, GradientRequest(gpu_index=0)))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    if change in ("one", "freed"):
        launcher.active.add(OTHER)
    seen, version = _listed(prepare, choice), prepare._current_input_version(NAME)
    assert len(seen) == (1 if change in ("one", "freed") or choice == "new" else 2)
    if when == "listed":
        _change(page, change, choice)
    before, since = _files(data_dir), len(launcher.launched)

    def meanwhile() -> None:
        nonlocal before, since
        _change(page, change, choice)
        before, since = _files(data_dir), len(launcher.launched)
    if when == "waiting":
        launcher.waiting = meanwhile
    # 等鎖時才改的方案不算：送出去的是按下去時讀的那一版。搜尋設定檔改了就不開（#2102）。
    # 別頁跑完了，「照樣再跑」列的還是一樣。
    as_listed = (change in ("same", "one", "flicker") or (choice, change) == ("all", "finished")
                 or (when == "waiting" and change == "design" and choice != "new"))
    if as_listed:
        _press(prepare, choice, seen, version)
        assert _opened(data_dir, launcher, since) == seen
        return
    with pytest.raises((ActionRefused, JobBusy)) as refused:
        _press(prepare, choice, seen, version)
    assert launcher.waiting is None and len(launcher.launched) == since and _files(data_dir) == before
    if isinstance(refused.value, RepeatFound):
        now = _line(prepare)
        assert when == "waiting" or now == _offered(refused.value, "all")  # 提醒那一格與上面那一行講的一樣
    else:
        assert change in ("full", "gone", "gap", "uncounted", "design", "families")
        now = _settle(page)
    _press(prepare, "all", now)
    assert _opened(data_dir, launcher, since) == now and (now != seen or change in ("full", "gone", "gap", "uncounted", "finished"))


@pytest.mark.parametrize("change", ["same", "freed", "busy", "taken"])
@pytest.mark.parametrize("first_press", [True, False])
def test_a_surrogate_that_must_be_rebuilt_is_built_only_for_the_listed_runs(page: Page, first_press: bool, change: str) -> None:
    """按下去才知道替身要重建：抓默默先建了。只有第一次按、而且建好會開的就是畫面列的那幾份才先建，其餘不建也不開。"""
    data_dir, launcher, jobs, prepare, _ = page
    choices: tuple[Choice, ...] = ("ask",) if first_press else ("new", "all")
    if not first_press:
        _done(data_dir, launcher, jobs.start(NAME, GradientRequest(gpu_index=0)))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    if change == "freed":
        launcher.active.add(OTHER)
    listed = {choice: _listed(prepare, choice) for choice in choices}
    _change(page, change, choices[0])
    surrogate_path(data_dir, _scheme()).unlink()
    before, since = _files(data_dir), len(launcher.launched)
    now = _line(prepare)
    if change != "same" or not first_press:
        for choice, seen in listed.items():
            with pytest.raises((ActionRefused, JobBusy)):
                _press(prepare, choice, seen)
        if change in ("busy", "taken"):  # 建替身要整台空著
            with pytest.raises(JobBusy):
                _press(prepare, "ask", now)
        assert len(launcher.launched) == since and _files(data_dir) == before
        launcher.active.clear()
    else:
        assert listed["ask"] == now
    assert _press(prepare, "ask", now)["preparing"] is True and len(launcher.launched) == since + 1


def _installed(page: Page, build_id: str) -> Record:
    """替身建好、伺服器接著處理完。回準備那一格。"""
    data_dir, launcher, _, prepare, _ = page
    _place_surrogate(data_dir, _axis_scheme())
    _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")

    def view() -> Record:
        return cast(Record, prepare.status()["prepare"])
    _wait_until(lambda: view()["state"] != "preparing")
    return view()


BUILT = [*((when, case) for when in ("building", "handing_over")
           for case in ("both", "one_material", "flicker", "card_taken", "full", "gone", "gap", "uncounted", "design_changed", "families")),
         ("building", "design_added"),  # 列的時候只有一種起點，建的時候改成兩種
         ("handing_over", "taken")]  # 建的時候整台有人用，別頁開不了：只能趁建好、還沒接著開


@pytest.mark.parametrize(("when", "case"), BUILT)
def test_a_finished_build_opens_what_was_listed_or_nothing(bare_page: Page, case: str, when: str) -> None:
    """抓建替身的時候（或建好、正在排隊接著開的時候）卡或材料變了，建好自己開出畫面沒列過的。一樣就照開；
    不一樣就零份、替身留著、講原因，畫面列現在的，照著再按一次就開那幾份、不再建。"""
    data_dir, launcher, _, prepare, _ = bare_page
    if case in ("one_material", "design_added"):
        _allow(data_dir, _axis_scheme(), FAMILIES[0])
    seen = _line(prepare)
    assert len(seen) == (1 if case in ("one_material", "design_added") else 2)
    build = cast(Record, _press(prepare, "ask", seen)["build"])
    change = {"both": "same", "one_material": "same", "card_taken": "busy", "design_changed": "design", "design_added": "design"}.get(case, case)
    if when == "building":
        _change(bare_page, change)
    else:
        launcher.waiting = lambda: _change(bare_page, change)
    view = _installed(bare_page, str(build["build_id"]))
    kept = len(launcher.launched)
    if change in ("same", "flicker"):
        assert view["state"] == "started" and _opened(data_dir, launcher, 1) == seen
        return
    assert view["state"] == "stale" and kept == (2 if change == "taken" else 1) and surrogate_path(data_dir, _axis_scheme()).is_file()
    assert re.search("沒有(自動)?開跑", str(view["message"])) or change in ("design", "families")
    now = _settle(bare_page)
    assert (now == seen) == (change in ("busy", "full", "gone", "gap", "uncounted"))
    if change == "taken":
        assert len(now) == 1
    _press(prepare, "ask", now)
    assert _opened(data_dir, launcher, kept) == now


def test_a_build_ordered_before_the_list_was_kept_opens_nothing(bare_page: Page) -> None:
    """抓舊版留下、沒有存畫面列了哪幾份的準備紀錄：讀不進來，或建好照樣自己開（沒得核對）。請人看過再按。"""
    data_dir, launcher, _, prepare, _ = bare_page
    build = cast(Record, _press(prepare, "ask", _line(prepare))["build"])
    record = json.loads(prepare.path.read_text(encoding="utf-8"))
    record.pop("seen", None)
    prepare.path.write_text(json.dumps(record), encoding="utf-8")
    view = _installed(bare_page, str(build["build_id"]))
    assert view["state"] == "stale" and "沒有記下畫面列的是哪幾份" in str(view["message"]) and len(launcher.launched) == 1
    now = _line(prepare)
    _press(prepare, "ask", now)
    assert _opened(data_dir, launcher, 1) == now


@pytest.mark.parametrize("listed", [None, ()])
def test_an_automatic_start_must_say_what_was_listed(listed: tuple[SeenRun, ...] | None) -> None:
    """抓網頁那一層收下沒帶、或帶空的「畫面列了哪幾份」的自動分卡（就沒得比）；指定了卡的不必帶。"""
    for body in ({"repeat": "ask"}, {"repeat": "all", "prepare": True}, {"repeat": "new"}):
        with pytest.raises(ValueError, match="畫面列的那幾份"):
            PrepareStartBody.model_validate({"auto_cards": True, **body, **({} if listed is None else {"seen": []})})
    assert PrepareStartBody.model_validate({"gpu_index": 1, "repeat": "ask"}).seen is None


@pytest.mark.parametrize("cards", [2, 1, None, (0, 2)])
@pytest.mark.parametrize("surrogate", ["ready", "missing"])
def test_a_start_that_lists_nothing_or_something_else_opens_nothing(page: Page, surrogate: str, cards: int | tuple[int, ...] | None) -> None:
    """抓沒帶清單、空清單、卡對調、少一份、面對調的，在某一種卡況下開得成或先建了：不管哪一顆、有沒有替身、要不要先建。"""
    data_dir, launcher, jobs, prepare, counted = page
    first, second = _line(prepare)
    swapped = (first.model_copy(update={"start": second.start}), second.model_copy(update={"start": first.start}))
    turned = tuple(run.model_copy(update={"start": (*run.start[1:], run.start[0])}) for run in (first, second))
    assert turned != (first, second)
    if surrogate == "missing":
        surrogate_path(data_dir, _scheme()).unlink()
    counted.answer, before = cards, _files(data_dir)
    choices: tuple[Choice, ...] = ("ask", "new", "all")
    # 改過的清單每一顆都是同一支比對，按第一顆就好；卡數不對時，原本列的也不行，三顆都按。
    wrong = [(choice, seen) for seen in (None, (), *([] if cards == 2 else [(first, second)])) for choice in choices]
    for choice, seen in [*wrong, ("ask", swapped), ("ask", (first,)), ("ask", turned)]:
        with pytest.raises((ActionRefused, NeedsSurrogate)):
            _press(prepare, choice, seen)
        if surrogate == "ready" and seen in (None, ()):  # 不先建的那一條路
            with pytest.raises(ActionRefused):
                jobs.start(NAME, AUTO, auto=True, repeat=choice, seen=seen)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert launcher.launched == [] and _files(data_dir) == before


@pytest.mark.parametrize("cards", [1, (0, 2)])
def test_a_card_that_disappeared_opens_nothing(page: Page, cards: int | tuple[int, ...]) -> None:
    """抓列的是兩張卡、按下去時剩一張或缺號：默默改成佔整台的一份，或沒講是卡變了。"""
    data_dir, launcher, jobs, prepare, counted = page
    seen = _line(prepare)
    counted.answer, before = cards, _files(data_dir)
    with pytest.raises(CardRefused, match="能用的卡剛變了"):
        jobs.start(NAME, AUTO, auto=True, repeat="ask", seen=seen)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert launcher.launched == [] and _files(data_dir) == before


# ---- 注定接不起來的那一次（#2132） ----

LONG_CODE = re.compile(r"[0-9a-f]{12}|phys-v1|calc-v1|sha256", re.IGNORECASE)
PROGRAM_CHANGED = "程式更新過，這一次接不下去，要另開一次"
OLD_RECORD, OLD_REFUSED = "當時的舊版程式沒有記全，這一次接不下去，要另開一次", "這份是舊版算的"
INPUT_CHANGED = "當時留下的房間或材料檔變了，這一次接不下去，要另開一次"
SURROGATE_CHANGED = "先準備的資料重做過，這一次接不下去，要另開一次"
# （換掉 project.json 的哪幾格、命令列拒收那一句、畫面講的那一句）
DEAD: dict[str, tuple[Record, str, str]] = {
    "物理身分": ({"physics_identity": OLD_PHYSICS}, "物理身分跟開始時不同", PROGRAM_CHANGED),
    "評分程式": ({"program_fingerprint": "calc-v1:" + "0" * 64}, "評分程式跟開始時不同", PROGRAM_CHANGED),
    "方案快照": ({"scheme_sha256": "0" * 64}, "scheme_sha256 變了", INPUT_CHANGED),
    "舊版沒記評分程式": ({"program_fingerprint": None}, OLD_REFUSED, OLD_RECORD),
    "舊版沒記換樣板設定": ({"template_settings_fingerprint": None}, OLD_REFUSED, OLD_RECORD),
    "替身換過": ({"surrogate_manifest_sha256": "0" * 64}, "", SURROGATE_CHANGED),
    "收據換過": ({"receipt_sha256": "0" * 64}, "", SURROGATE_CHANGED),
    "材料快照": ({"materials_path": __file__, "materials_sha256": "0" * 64}, "", INPUT_CHANGED),
}


def _job_view(jobs: GradientJobs, job_id: str) -> Record:
    return next(view for view in _views(jobs) if view["job_id"] == job_id)


def _can_resume(view: Record) -> bool:
    return cast(dict[str, bool], view["actions"])["resume"]


@pytest.mark.parametrize("code", [cli.EXIT_STOPPED, 1])
@pytest.mark.parametrize("why", DEAD)
def test_a_run_that_cannot_go_on_says_so_and_never_launches(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
                                                            why: str, code: int) -> None:
    """抓命令列一定拒收的還給「接著跑」、原因露出長代碼、狀態那一句還說可以接續，或硬送接續時真的開了服務。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    changes, refusal, words = DEAD[why]
    job_id = halted(data_dir, launcher, code=code, changes=changes)
    jobs = _jobs(data_dir, launcher)
    view = _job_view(jobs, job_id)
    assert not _can_resume(view)
    said = str(view["cannot_resume"])
    assert said == words and not LONG_CODE.search(said)
    assert said in str(view["state_text"]) and "可以接續" not in str(view["state_text"])
    assert jobs.get(job_id)["cannot_resume"] == said
    launched = len(launcher.launched)
    with pytest.raises(ActionRefused, match=said):
        jobs.resume(job_id)
    assert len(launcher.launched) == launched and len(cast(list[object], jobs.get(job_id)["steps"])) == 1
    if refusal:  # 同一個資料夾交給命令列：它也拒收，不是網頁自己多擋
        folder = Path(str(view["folder"]))
        if refusal == OLD_REFUSED:  # 舊版缺欄命令列最後才看；前面要真的替身，考卷只有假的，放它過去才考得到這一條
            monkeypatch.setattr("aosr.gradient.run.check_inputs", lambda _project: None)
        try:
            assert cli._resume(argparse.Namespace(folder=folder, gpu_index=None, compute_check=False)) == cli.EXIT_FAILED
            assert refusal in capsys.readouterr().err
        except ValueError as error:
            assert refusal in str(error)


@pytest.mark.parametrize("how", ["stopped", "failed", "vanished", "unchecked"])
def test_a_run_whose_records_still_match_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """抓把接得起來的停止、中斷、沒算成也擋掉；完成狀態一時核不出來的也照舊給。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    job_id = halted(data_dir, launcher, code=1 if how == "failed" else cli.EXIT_STOPPED)
    if how == "vanished":
        (data_dir / "gradient" / job_id / "steps" / "0.exit.json").unlink()
    if how == "unchecked":
        monkeypatch.setattr(gradient_completion, "_checked_folder", lambda _snapshot: FolderCheck(unavailable=True))
        (data_dir / "gradient" / job_id / "root" / ("f" * 32) / folder_files.RESULT_FILE).write_text("{}", encoding="utf-8")
    jobs = _jobs(data_dir, launcher)
    view = _job_view(jobs, job_id)
    assert view["state"] == {"vanished": "interrupted", "unchecked": "stopped"}.get(how, how)
    assert _can_resume(view) and "cannot_resume" not in view
    jobs.resume(job_id)
    assert len(launcher.launched) == 2


@pytest.mark.parametrize("text", ["", "[]", "{", '{"physics_identity": 3}', '{"scheme_sha256": "x"}'])
def test_a_record_that_cannot_be_read_is_not_called_dead(tmp_path: Path, text: str) -> None:
    """抓紀錄讀不懂就猜它接不起來：不知道的照舊給接續，由命令列自己核。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    job_id = halted(data_dir, launcher)
    (data_dir / "gradient" / job_id / "root" / ("f" * 32) / folder_files.PROJECT_FILE).write_text(text, encoding="utf-8")
    assert _can_resume(_job_view(_jobs(data_dir, launcher), job_id))


# 接續那一步被命令列拒收時留在紀錄裡的話（那時候檔案是錯的，現在都對了）。
OLD_REFUSALS = {
    "設定": "梯度搜尋接續失敗：ValueError：搜尋設定跟開始時不同（設定指紋變了），不接續",
    "檔案那一刻不在": "梯度搜尋接續失敗：FileNotFoundError：[Errno 2] No such file or directory: 'scheme.json'",
    "物理身分": f"物理身分跟開始時不同（現在 phys-v1:1，開始時 {OLD_PHYSICS}），替身是舊程式建的，不接續",
}


@pytest.mark.parametrize("line", OLD_REFUSALS)
def test_a_past_refusal_does_not_lock_a_run_whose_files_are_right_now(tmp_path: Path, line: str) -> None:
    """抓以前被拒過一次就永遠不給：檔案換回來了，清單照舊給「接著跑」，直接送也真的開得了。只看現在的檔案，不看紀錄裡的話。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    job_id = halted(data_dir, launcher)
    jobs = _jobs(data_dir, launcher)
    refused = jobs.resume(job_id)
    (data_dir / "gradient" / job_id / "steps" / "1.log").write_text(f"第三階段搜材料 用處理器\n{OLD_REFUSALS[line]}\n", encoding="utf-8")
    _finish(data_dir, launcher, refused, 1)
    view = _job_view(jobs, job_id)
    assert view["state"] == "failed" and _can_resume(view) and "cannot_resume" not in view
    jobs.resume(job_id)
    assert len(launcher.launched) == 3


UNCHECKED = "完成狀態一時核不出來"


@pytest.mark.parametrize("code", [cli.EXIT_STOPPED, 1])
def test_a_dead_run_that_may_be_finished_waits_for_the_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    """抓結果檔已經在、算完了沒卻一時核不出來時，還給必敗的「接著跑」，或叫人另開一次（說不定早就算完了）。
    核出沒算完才是另開一次；核出算完了照舊走下一步。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    job_id = halted(data_dir, launcher, code=code, changes={"physics_identity": OLD_PHYSICS})
    result = data_dir / "gradient" / job_id / "root" / ("f" * 32) / folder_files.RESULT_FILE
    answer = [FolderCheck(unavailable=True)]
    monkeypatch.setattr(gradient_completion, "_checked_folder", lambda _snapshot: answer[0])
    jobs = _jobs(data_dir, launcher)
    result.write_text("{}", encoding="utf-8")
    view = _job_view(jobs, job_id)
    assert not _can_resume(view) and view["completion_unknown"] is True
    said, state_text = str(view["cannot_resume"]), str(view["state_text"])
    assert UNCHECKED in said and "程式更新過" in said and "另開一次" not in said and not LONG_CODE.search(said)
    assert said in state_text and state_text.count(UNCHECKED) == 1 and "可以接續" not in state_text
    with pytest.raises(ActionRefused, match=UNCHECKED):
        jobs.resume(job_id)
    assert len(launcher.launched) == 1
    answer[0] = FolderCheck()
    result.write_text("{ }", encoding="utf-8")
    view = _job_view(jobs, job_id)
    assert not _can_resume(view) and view["cannot_resume"] == PROGRAM_CHANGED and "completion_unknown" not in view
    answer[0] = FolderCheck(completed=True)
    result.write_text("{  }", encoding="utf-8")
    view = _job_view(jobs, job_id)
    assert view["state"] == "searched" and "cannot_resume" not in view and cast(dict[str, bool], view["actions"])["endpoint"]


@pytest.mark.parametrize("error", [SyntaxError("'(' was never closed"), KeyError("source_directivity")], ids=["half-written", "missing-entry"])
def test_a_program_that_cannot_be_weighed_keeps_the_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                                                         error: Exception) -> None:
    """抓程式檔正寫到一半（語法不通）、能力表缺格時整張清單讀不到；或每一筆各量一次、各記一則；或修好了還記著壞的。
    量不出來就不猜：照舊給接續。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    alive = [halted(data_dir, launcher) for _ in range(2)]
    dead = halted(data_dir, launcher, changes={"physics_identity": OLD_PHYSICS})
    broken, tries, clock = [True], [0], [0.0]

    def physics(**_inputs: object) -> str:
        tries[0] += 1
        if broken[0]:
            raise error
        return current_program()[0]

    monkeypatch.setattr(gradient_resumable, "physics_identity", physics)
    monkeypatch.setattr(gradient_resumable, "_program_files", lambda: (("a.py", 1, 1),))
    monkeypatch.setattr(gradient_resumable, "_clock", lambda: clock[0])
    monkeypatch.setattr(gradient_resumable, "_SEEN", {})
    jobs = _jobs(data_dir, launcher)
    with caplog.at_level("WARNING", logger=gradient_resumable.__name__):
        assert {str(view["job_id"]) for view in _views(jobs) if _can_resume(view)} == {*alive, dead}
        assert _can_resume(jobs.get(dead))
        assert tries == [1] and len(caplog.records) == 1
    broken[0] = False
    clock[0] += 5.0
    assert {str(view["job_id"]) for view in _views(jobs) if _can_resume(view)} == set(alive)
    assert tries == [2]


def test_polling_does_not_weigh_the_program_again_every_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓清單每次輪詢、每一筆都重算身分（各約 80 毫秒）：程式檔沒變就只算一次；程式檔變了要重算、當場改口。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    job_ids = [halted(data_dir, launcher) for _ in range(3)]
    weighed: list[str] = []
    answer, files, clock = [current_program()[0]], [("a.py", 1, 1)], [0.0]

    def physics(**_inputs: object) -> str:
        weighed.append(answer[0])
        return answer[0]

    monkeypatch.setattr(gradient_resumable, "physics_identity", physics)
    monkeypatch.setattr(gradient_resumable, "_program_files", lambda: tuple(files))
    monkeypatch.setattr(gradient_resumable, "_clock", lambda: clock[0])
    monkeypatch.setattr(gradient_resumable, "_SEEN", {})
    jobs = _jobs(data_dir, launcher)
    for _ in range(4):
        assert all(_can_resume(_job_view(jobs, job_id)) for job_id in job_ids)
        clock[0] += 5.0
    assert len(weighed) == 1
    answer[0], files[0] = OLD_PHYSICS, ("a.py", 2, 1)
    assert not any(_can_resume(_job_view(jobs, job_id)) for job_id in job_ids)
    assert len(weighed) == 2
