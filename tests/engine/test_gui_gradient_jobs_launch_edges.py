"""#1751 G3：開跑邊角——開服務那一層失敗時，怎麼判斷服務實際有沒有起來。

只考三條規矩加兩條路：
- 逾時後第一次查離開碼回「沒有」、第二次才丟 OSError：查不動就不准當成失敗去寫離開碼檔（要留著原檔、回白話錯誤）；
- LaunchFailed 包著 TimeoutExpired（__cause__）仍算逾時，照樣去查離開碼與服務；
- 非逾時的失敗不准去查離開碼與服務（直接算失敗）；
- 接續與終點兩條路都走同一套判斷。

同一次兩份的（#2097）另考：查不到服務時，明確被拒、逾時、有離開碼的各照已知的事實講；按下去開的就是畫面列的那幾份。

開服務那一層一律換成假的（不碰本機的 systemd），搜尋命令列不真的跑；小工具借 test_gui_gradient_jobs 那一支的。
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal, cast

import pytest

from aosr.gradient import folder_files
from aosr.gradient.surrogate_files import EXIT_INSTALLED, EXIT_STOPPED
from aosr.gui import gradient_exec
from aosr.gui.gradient_cards import ActionRefused, CardRefused
from aosr.gui.gradient_exec import StepExit
from aosr.gui.gradient_jobs import GradientJobs, JobBusy, LaunchFailed, StepKind
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare, PrepareStartBody
from aosr.gui.gradient_start import RepeatFound, SeenRun
from aosr.gui.surrogate_builds import SurrogateBuilds
from aosr.gui.surrogate_slots import surrogate_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data as _bare_data
from tests.engine.test_gui_gradient_gpu_recheck import Cards, _files, _jobs as _card_jobs
from tests.engine.test_gui_gradient_jobs import NAME, _data, _finish, _folder, _jobs, _place_surrogate, _scheme
from tests.engine.test_gui_gradient_prepare import _finish_build, _wait_until
from tests.engine.test_gui_gradient_two_starts import (
    AUTO, FAMILIES, SETTINGS, PickyLauncher, _done, _known_surrogate, _one_group, _presets, _views,
)

Record = dict[str, object]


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
    view = jobs.start(NAME, GradientRequest())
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
    jobs.start(NAME, AUTO, auto=True)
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
            jobs.start(NAME, AUTO, auto=True)
        else:
            with pytest.raises(LaunchFailed):
                jobs.start(NAME, AUTO, auto=True)
    launcher.refuse.clear()
    jobs.start(NAME, AUTO, auto=True)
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
        jobs.start(NAME, GradientRequest(gpu_index=card))
    path, = (data_dir / "gradient").rglob("0.exit.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    assert set(document) == {"exit_code", "error", "signals", "finished_at"} and document["exit_code"] is None
    pair_dir, _launcher, pair, job_id = _step_ended(tmp_path / "pair", "start", "gone")
    (pair_dir / "gradient" / job_id / "steps" / "0.exit.json").write_text(json.dumps(document), encoding="utf-8")
    assert _shown(pair, job_id) == ("failed", [], ["finished"])


# ---- 按下去開的，就是畫面列的那幾份（#2097 返工） ----

Choice = Literal["ask", "new", "all"]
OTHER = f"aosr-gradient-{'a' * 32}-0-gpu0"  # 別的資料夾在卡 1 開的搜尋


@pytest.fixture
def page(tmp_path: Path) -> Iterator[tuple[Path, FakeLauncher, GradientJobs, GradientPrepare]]:
    """兩張卡、有替身的一台：資料夾、假的開服務那一層、工作、網頁按「開始」走的那一支。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known_surrogate(data_dir)
    jobs = _card_jobs(data_dir, launcher, Cards(2))
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)
    try:
        yield data_dir, launcher, jobs, prepare
    finally:
        prepare.close()


def _runs(listed: object) -> tuple[SeenRun, ...]:
    return tuple(SeenRun.model_validate(run) for run in cast(list[Record], listed))


def _line(prepare: GradientPrepare) -> tuple[SeenRun, ...]:
    """「開始」上面那一行現在列的。"""
    return _runs(cast(Record, prepare.preview(NAME, AUTO)["auto"])["runs"])


def _offered(found: RepeatFound, choice: str) -> tuple[SeenRun, ...]:
    return _runs(cast(Record, cast(Record, found.extra()["repeat"])["runs"])[choice])


def _press(prepare: GradientPrepare, choice: Choice, seen: tuple[SeenRun, ...]) -> Record:
    return prepare.start(NAME, AUTO, auto=True, repeat=choice, seen=seen)


def _listed(prepare: GradientPrepare, choice: Choice) -> tuple[SeenRun, ...]:
    """按那一顆時畫面列的：第一次按是上面那一行，另外兩顆是提醒那一格。"""
    if choice == "ask":
        return _line(prepare)
    with pytest.raises(RepeatFound) as asked:
        _press(prepare, "ask", _line(prepare))
    return _offered(asked.value, choice)


def _opened(launcher: FakeLauncher, since: int) -> list[tuple[int, set[str]]]:
    """第 ``since`` 個以後真的開出去的：哪張卡、從哪幾種材料。"""
    family = {item.template_preset: item.id for item in SETTINGS.family}
    return [(int(launcher.launched[index][0][-1]), {family[name] for name in _presets(launcher, index)})
            for index in range(since, len(launcher.launched))]


def _shown_as(seen: tuple[SeenRun, ...]) -> list[tuple[int, set[str]]]:
    return [(run.card, {name for name in run.start if name is not None}) for run in seen]


@pytest.mark.parametrize("change", ["same", "freed", "busy", "taken"])
@pytest.mark.parametrize("surrogate", ["ready", "build"])
@pytest.mark.parametrize("choice", ["ask", "new", "all"])
def test_what_opens_is_what_the_page_listed(page: tuple[Path, FakeLauncher, GradientJobs, GradientPrepare],
                                            choice: Choice, surrogate: str, change: str) -> None:
    """抓畫面列的跟按下去開的不一樣。列完之後：沒變、卡 1 空出來、卡 1 變忙、有一種起點被別頁先開；替身還在、或按下去才知道要重建。
    一樣就照開（要重建的只有第一次按會先建），不一樣就一份都不開、一個檔都不多；照新列的再按一次開得成。"""
    data_dir, launcher, jobs, prepare = page
    if choice != "ask":  # 第 1 種起點跑過了，才有「只跑沒跑過的」「照樣再跑」
        _done(data_dir, launcher, jobs.start(NAME, GradientRequest(gpu_index=0)))
    if change == "freed":
        launcher.active.add(OTHER)
    seen = _listed(prepare, choice)
    if change == "freed":
        launcher.active.discard(OTHER)
    elif change == "busy":
        launcher.active.add(OTHER)
    elif change == "taken" and choice == "ask":
        jobs.start(NAME, GradientRequest(gpu_index=0))
    elif change == "taken":
        jobs.start(NAME, AUTO, auto=True, repeat="new")
    if surrogate == "build":
        surrogate_path(data_dir, _scheme()).unlink()
    before, since = _files(data_dir), len(launcher.launched)
    if change == "same" and surrogate == "ready":
        _press(prepare, choice, seen)
        assert _opened(launcher, since) == _shown_as(seen)
        return
    if change == "same" and choice == "ask":
        assert _press(prepare, choice, seen)["preparing"] is True and len(launcher.launched) == since + 1
        return
    with pytest.raises((ActionRefused, JobBusy)) as refused:
        _press(prepare, choice, seen)
    assert len(launcher.launched) == since and _files(data_dir) == before
    if surrogate == "ready":
        assert isinstance(refused.value, RepeatFound)
        now = _offered(refused.value, "all")
        _press(prepare, "all", now)
        assert _opened(launcher, since) == _shown_as(now) and _shown_as(now) != _shown_as(seen)
        return
    if change in ("busy", "taken"):  # 建替身要整台空著
        with pytest.raises(JobBusy):
            _press(prepare, "ask", _line(prepare))
        launcher.active.clear()
    assert _press(prepare, "ask", _line(prepare))["preparing"] is True and len(launcher.launched) == since + 1


@pytest.mark.parametrize("case", ["both", "one_material", "card_taken", "design_changed"])
def test_a_finished_build_opens_no_more_than_was_listed(tmp_path: Path, case: str) -> None:
    """抓建好之後自動開的比按下去時列的多：只有一種材料時列一份、開一份；建的時候卡被用了只會更少，做法改過就不開。"""
    data_dir, launcher = _bare_data(tmp_path, surrogate=False), FakeLauncher()

    def allow(*families: str) -> None:
        zones = {"x0": {"r0_c0": ZoneDesign(mode="search", allowed=families)}}
        write_design(data_dir, DesignSettings(scheme_id=NAME, zones=zones), _axis_scheme())
    if case in ("one_material", "design_changed"):
        allow(FAMILIES[0])
    jobs = _card_jobs(data_dir, launcher, Cards(2))
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)

    def state() -> object:
        return cast(Record, prepare.status()["prepare"])["state"]
    try:
        seen = _line(prepare)
        assert len(seen) == (1 if case in ("one_material", "design_changed") else 2)
        build = cast(Record, _press(prepare, "ask", seen)["build"])
        if case == "design_changed":
            allow(FAMILIES[0], FAMILIES[1])  # 現在有兩種可換了
        elif case == "card_taken":
            launcher.active.add(OTHER)
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, str(build["build_id"]), exit_code=EXIT_INSTALLED, verdict="installed")
        _wait_until(lambda: state() != "preparing")
        assert state() == ("stale" if case == "design_changed" else "started")
        expected = {"both": _shown_as(seen), "one_material": _shown_as(seen), "card_taken": [(1, {FAMILIES[0]})], "design_changed": []}[case]
        assert _opened(launcher, 1) == expected
    finally:
        prepare.close()


def test_an_automatic_start_must_say_what_was_listed() -> None:
    """抓網頁那一層收下沒帶畫面列了哪幾份的自動分卡（就沒得比）；指定了卡的不必帶。"""
    with pytest.raises(ValueError, match="畫面列的那幾份"):
        PrepareStartBody.model_validate({"auto_cards": True, "repeat": "ask"})
    assert PrepareStartBody.model_validate({"gpu_index": 1, "repeat": "ask"}).seen is None


def test_a_card_that_disappeared_opens_nothing(tmp_path: Path) -> None:
    """抓列的是兩張卡、按下去時剩一張：默默改成佔整台的一份。"""
    data_dir, launcher, cards = _data(tmp_path), FakeLauncher(), Cards(2)
    jobs = _card_jobs(data_dir, launcher, cards)
    seen = _runs(cast(Record, jobs.preview(NAME, AUTO)["auto"])["runs"])
    cards.answer, before = 1, _files(data_dir)
    with pytest.raises(CardRefused, match="能用的卡剛變了"):
        jobs.start(NAME, AUTO, auto=True, repeat="ask", seen=seen)
    assert launcher.launched == [] and _files(data_dir) == before
