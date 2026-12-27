"""#1751 G1：開跑逾時、服務不在、離開碼檔又讀不到時判不出來——只回白話錯誤，不寫也不覆寫離開碼檔。

這一題從 test_gui_gradient_jobs.py 原樣搬過來（舊檔回到行數上限內）；共用的夾具與小工具直接從舊檔拿。

逾時之後服務晚到（#2095）：開服務那一層是假的，先後由考卷排；晚到的服務真的走包一層的執行入口（``gradient_exec``，子行程），
只有最後那支搜尋命令換成「記一行自己的服務名」，所以數得出真的進到搜尋的有幾份。
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest

from aosr.gui import gradient_exec, gradient_start
from aosr.gui.gradient_jobs import GradientJobs, JobBusy, LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_records import GradientJob
from aosr.gui.gradient_start import RepeatFound
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_gpu_recheck import Cards, _files, _jobs as _card_jobs
from tests.engine.test_gui_gradient_jobs import NAME, _data, _finish, _folder, _jobs
from tests.engine.test_gui_gradient_two_starts import _auto, _saved, _views


@pytest.mark.parametrize("already_written", [False, True], ids=["nothing-there", "already-there"])
def test_launch_timeout_that_cannot_be_judged_leaves_the_exit_record_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, already_written: bool) -> None:
    """#1751 G1：開跑逾時、服務不在（``is_active()`` 回 False）、離開碼檔又讀不到（``has_exit()`` 丟 OSError）時判不出來，
    只回白話錯誤——不准寫、也不准覆寫第 0 步的離開碼檔（包裝行程自己寫的那一份要留著）。退化成判 failed 就會蓋上去。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()  # 逾時的開跑不會把服務放進 active：is_active() 回 False
    before = gradient_exec.StepExit(exit_code=0, error=None, finished_at=1.0).model_dump_json().encode()
    asked: list[Path] = []

    def timing_out(unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        raise subprocess.TimeoutExpired(cmd=list(argv), timeout=30)

    def unreadable(job_id: str, index: int) -> None:
        path = data_dir / "gradient" / job_id / "steps" / f"{index}.exit.json"
        asked.append(path)
        if already_written and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(before)  # 包裝行程已經寫好的那一份，這一格不准動它
        raise OSError("exit.json 讀不到")

    monkeypatch.setattr(launcher, "launch", timing_out)
    jobs = _jobs(data_dir, launcher)
    monkeypatch.setattr(jobs, "_exit", unreadable)
    with pytest.raises(LaunchFailed) as refused:
        jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert "逾時" in str(refused.value), str(refused.value)
    assert not launcher.active and asked, "這一格要走到：服務不在、離開碼檔讀不到"
    path, = set(asked)
    if already_written:
        assert path.read_bytes() == before, "判不出來時不准覆寫離開碼檔"
    else:
        assert not path.exists(), "判不出來時不准寫離開碼檔"


# ---- 逾時之後服務晚到（#2095） ----

# 代替搜尋命令列：記下自己是哪一個服務，等放行檔出現才結束。
SEARCH = """
import pathlib, sys, time
with open(sys.argv[1], "a", encoding="utf-8") as stream:
    print(sys.argv[2], file=stream)
while not pathlib.Path(sys.argv[3]).exists():
    time.sleep(0.02)
"""


class LateLauncher(FakeLauncher):
    """第 ``late`` 次開服務逾時（跟真的那一層一樣包成 ``LaunchFailed``），那個服務要考卷叫它才起來（:meth:`arrive`）。
    ``timed_out``、``opening``、``asked`` 是逾時那一刻、下一份正要開、問完「在不在」之後各發生什麼事；``down``：服務管理查不到。"""

    def __init__(self, folder: Path, *, late: int) -> None:
        super().__init__()
        self.folder, self.late = folder, late
        self.sent: list[tuple[str, list[str]]] = []
        self.timed_out: Callable[[str], object] = lambda unit: None
        self.opening: Callable[[], object] = lambda: None
        self.asked: Callable[[str], object] = lambda unit: None
        self.down = False
        self.stopping: Callable[[], object] = lambda: None
        self.listed: Callable[[], object] = lambda: None  # 拿著開跑鎖查忙：服務清單列好了、還沒交回去的那一刻
        self.waiting: list[subprocess.Popen[bytes]] = []

    def stop(self, unit: str) -> None:
        super().stop(unit)
        self.stopping()

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.sent.append((unit, list(argv)))
        if len(self.sent) - 1 == self.late:
            self.timed_out(unit)
            raise LaunchFailed("啟動服務逾時，沒有回應") from subprocess.TimeoutExpired("systemd-run", 30)
        self.opening()
        super().launch(unit, argv, env=env, cwd=cwd)

    def is_active(self, unit: str) -> bool:
        if self.down:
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

    def begin(self, unit: str) -> subprocess.Popen[bytes]:
        """那個服務這一刻才起來：照送出去的命令列跑包一層的執行入口。"""
        argv = dict(self.sent)[unit]
        command = [sys.executable, "-c", SEARCH, str(self.folder / "searched"), unit, str(self.folder / "release")]
        process = subprocess.Popen([*argv[:argv.index("--") + 1], *command], env=forward_cpu_pins(child_process_env()),
                                   cwd=self.folder)
        self.waiting.append(process)
        return process

    def arrive(self, unit: str) -> None:
        """起來、做完（或自己退出）。"""
        (self.folder / "release").touch()
        self.begin(unit).wait(timeout=60)

    def searched(self) -> list[str]:
        """真的進到搜尋的是哪幾個服務，照先後。"""
        path = self.folder / "searched"
        return path.read_text(encoding="utf-8").split() if path.is_file() else []


def _press_twice(tmp_path: Path, what: str, arrives: str) -> tuple[LateLauncher, str]:
    """第一次按逾時、查到不在；再按一次；第一份在 ``arrives`` 那一刻才起來。回第一份的服務名。"""
    data_dir = _data(tmp_path)
    launcher = LateLauncher(tmp_path, late=0 if what.startswith("start") else 1)
    jobs = _card_jobs(data_dir, launcher, Cards(2))
    job_id = ""
    if what == "resume":
        view = jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        _folder(data_dir, view)
        _finish(data_dir, launcher, view, 1)
        job_id = str(view["job_id"])

    def press() -> None:
        if what == "resume":
            jobs.resume(job_id)
        elif what == "pair":
            _auto(jobs, "ask")
        else:
            jobs.start(NAME, GradientRequest(gpu_index=0 if what == "start-card" else None))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

    if what == "pair":  # 卡 1 那一份開成、卡 2 那一份逾時：整次不算失敗
        press()
    else:
        with pytest.raises(LaunchFailed, match="逾時"):
            press()
    late = launcher.sent[-1][0]
    if arrives == "as-the-second-opens":
        launcher.opening = lambda: launcher.arrive(late)
    kept = {folder.name for folder in (data_dir / "gradient").iterdir()}
    press()
    if arrives == "after-the-second":
        launcher.arrive(late)
    assert kept <= {folder.name for folder in (data_dir / "gradient").iterdir()}, "工作資料夾一律不刪"
    return launcher, late


@pytest.mark.parametrize("arrives", ["as-the-second-opens", "after-the-second"])
@pytest.mark.parametrize("what", ["start", "start-card", "pair", "resume"])
def test_a_launch_that_timed_out_never_searches_beside_the_second(tmp_path: Path, what: str, arrives: str) -> None:
    """抓逾時、查到不在、再按一次之後，第一份才起來，同一張卡兩份一起搜尋。不管晚到哪一刻，只有後來開的那一份進到搜尋。"""
    launcher, late = _press_twice(tmp_path, what, arrives)
    second = launcher.sent[-1][0]
    assert late != second and second in launcher.active
    launcher.arrive(second)
    assert launcher.searched() == [second]


def test_a_service_that_got_going_first_is_the_run(tmp_path: Path) -> None:
    """抓問完「不在」之後服務剛好起來、已經在搜尋，網頁還說沒開起來（或又開一份）：它就是這一跑，再按要擋。"""
    data_dir, launcher = _data(tmp_path), LateLauncher(tmp_path, late=0)
    jobs = _jobs(data_dir, launcher)

    def got_going(unit: str) -> None:
        if launcher.sent and not launcher.waiting:
            launcher.active.add(unit)
            launcher.begin(unit)
            deadline = time.monotonic() + 60
            while not launcher.searched():
                assert time.monotonic() < deadline
                time.sleep(0.02)

    launcher.asked = got_going
    try:
        view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        assert view["state"] == "checking" and view["actions"] == {"stop": True, "resume": False, "endpoint": False}
        with pytest.raises(JobBusy):
            jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        assert launcher.searched() == [launcher.sent[0][0]] and len(launcher.sent) == 1
    finally:
        (tmp_path / "release").touch()
        for process in launcher.waiting:
            process.wait(timeout=60)


@contextmanager
def _cannot_revoke(error: BaseException, launcher: LateLauncher) -> Iterator[None]:
    """逾時的那一份撤銷不掉（寫不進去，或網頁剛好在這一刻中斷）；別份照常。"""
    real = gradient_start.revoke  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

    def fail(path: Path) -> bool:
        if len(launcher.sent) > max(launcher.late, 0) and launcher.sent[launcher.late][0].split("-")[2] in str(path):
            raise error
        return real(path)  # type: ignore[no-any-return]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gradient_start, "revoke", fail)
        yield


def _enters(launcher: LateLauncher, unit: str) -> None:
    """這個服務起來，等到它進了搜尋（不放行）或自己退出。"""
    launcher.active.add(unit)
    process, deadline = launcher.begin(unit), time.monotonic() + 60
    while unit not in launcher.searched() and process.poll() is None:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    if process.poll() is not None:
        launcher.active.discard(unit)


def _together(launcher: LateLauncher, units: Sequence[str] | None = None) -> list[str]:
    """送出去的都起來、都不放行，後送的先起來（``units``：只有這幾個還沒起來的）；回同時進到搜尋的是哪幾份。"""
    try:
        for unit in [unit for unit, _argv in reversed(launcher.sent)] if units is None else units:
            _enters(launcher, unit)
        return launcher.searched()
    finally:
        (launcher.folder / "release").touch()
        for process in launcher.waiting:
            process.wait(timeout=60)


@pytest.mark.parametrize("why", ["cannot-revoke", "page-died"])
def test_a_page_on_another_folder_never_opens_beside_the_late_one(tmp_path: Path, why: str) -> None:
    """抓兩個網頁各用一個工作資料夾、共用開跑鎖：第一份逾時後撤銷寫不進去，或撤銷前網頁就中斷，另一個網頁在同一張卡再開，
    兩份一起搜尋。撤銷不掉的時候兩邊都不准開（別張卡照開）；撤得掉了就開，晚到的自己退出。"""
    launcher = LateLauncher(tmp_path, late=0)
    first, second = (_card_jobs(_data(tmp_path / name), launcher, Cards(2)) for name in ("first", "second"))
    on_card, kept = GradientRequest(gpu_index=0), 1
    with _cannot_revoke(PermissionError("寫不進去") if why == "cannot-revoke" else KeyboardInterrupt(), launcher):
        with pytest.raises((LaunchFailed, KeyboardInterrupt)):
            first.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        if why == "cannot-revoke":
            for page in (second, first):
                with pytest.raises(LaunchFailed, match="先不能再開"):
                    page.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
            second.start(NAME, GradientRequest(gpu_index=1))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
            kept = 2
    assert len(launcher.sent) == kept
    second.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert _together(launcher) == [unit for unit, _argv in reversed(launcher.sent[1:])]


@pytest.mark.parametrize("comes", ["as-services-are-listed", "just-after-asked"])
@pytest.mark.parametrize("entry", ["start", "resume", "auto"])
def test_the_late_one_is_settled_before_the_services_are_listed(tmp_path: Path, entry: str, comes: str) -> None:
    """抓先列服務、後看准跑記號：撤銷不掉的那一份在兩者之間拿走記號進了搜尋，兩邊都看不到它，另一個網頁在同一張卡又開一份。
    開始、接續、自動分卡都一樣。``just-after-asked`` 是對照：問完「不在」它才起來，就算它的，另一個網頁不開那張卡。"""
    launcher = LateLauncher(tmp_path, late=1 if entry == "resume" else 0)
    first, second = (_card_jobs(_data(tmp_path / name), launcher, Cards(2)) for name in ("first", "second"))
    on_card, stopped = GradientRequest(gpu_index=0), ""
    if entry == "resume":
        view = second.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        _folder(tmp_path / "second" / "data", view)
        _finish(tmp_path / "second" / "data", launcher, view, 1)
        stopped = str(view["job_id"])
    with _cannot_revoke(PermissionError("寫不進去"), launcher), pytest.raises(LaunchFailed):
        first.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    late, before = launcher.sent[-1][0], len(launcher.sent)

    def comes_now(*_unit: str) -> None:
        if launcher.start_lock.locked() and not launcher.waiting:
            _enters(launcher, late)

    if comes == "as-services-are-listed":
        launcher.listed = comes_now
    else:
        launcher.asked = comes_now
    try:
        if entry == "start":
            second.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        elif entry == "resume":
            second.resume(stopped)
        else:
            _auto(second)
    except (JobBusy, RepeatFound):
        assert comes == "just-after-asked"
    assert launcher.waiting, "晚到的那一份要真的在這一刻起來"
    searched = _together(launcher, [unit for unit, _argv in launcher.sent[before:]])
    assert len([unit for unit in searched if unit.endswith("-gpu0")]) == 1, searched
    assert (late in searched) == (comes == "just-after-asked")


def test_a_run_that_was_just_sent_is_not_revoked_by_the_next_press(tmp_path: Path) -> None:
    """控制組：正常送出、服務在了、還沒拿走准跑記號的那一份，別人再按（同一張卡、另一張卡、自動）都不能把它撤銷掉。"""
    launcher = LateLauncher(tmp_path, late=-1)
    first, second = (_card_jobs(_data(tmp_path / name), launcher, Cards(2)) for name in ("first", "second"))
    first.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(JobBusy):
        second.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _auto(second)
    assert [unit[-5:] for unit, _argv in launcher.sent] == ["-gpu0", "-gpu1"]
    assert sorted(_together(launcher)) == sorted(unit for unit, _argv in launcher.sent)


def test_a_step_folder_that_is_gone_for_a_while_is_not_a_revocation(tmp_path: Path) -> None:
    """抓逾時那一刻步驟的資料夾剛好不見（改名、掛載斷了），就當成撤銷掉了；資料夾回來、晚到的那一份照樣搜尋。"""
    data_dir, launcher = _data(tmp_path), LateLauncher(tmp_path, late=0)
    jobs = _card_jobs(data_dir, launcher, Cards(2))
    gone: list[Path] = []

    def vanish(unit: str) -> None:
        steps = data_dir / "gradient" / unit.split("-")[2] / "steps"
        gone.append(steps.rename(steps.with_name("steps-away")))

    launcher.timed_out = vanish
    with _cannot_revoke(PermissionError("寫不進去"), launcher):
        for _again in range(2):  # 沒有真的寫下撤銷：資料夾在不在都不准開第二份
            with pytest.raises((LaunchFailed, OSError)):
                jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert len(launcher.sent) == 1
    jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    gone[0].rename(gone[0].with_name("steps"))
    assert _together(launcher) == [launcher.sent[1][0]]


@pytest.mark.parametrize("page", ["same-folder", "other-folder"])
@pytest.mark.parametrize("then", ["rebooted", "folder-gone", "ended-long-ago"])
def test_a_card_is_never_blocked_for_good(tmp_path: Path, then: str, page: str) -> None:
    """抓擋住之後再也開不了：重開過機（執行期資料夾清空、服務都不在了）、那份工作整個搬走了、或早就結束但沒留離開碼，都要開得了。"""
    data_dir, launcher = _data(tmp_path / "first"), LateLauncher(tmp_path, late=-1 if then == "ended-long-ago" else 0)
    first = _card_jobs(data_dir, launcher, Cards(2))
    other = first if page == "same-folder" else _card_jobs(_data(tmp_path / "second"), launcher, Cards(2))
    on_card = GradientRequest(gpu_index=0)
    if then == "ended-long-ago":
        first.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        launcher.active.clear()
    else:
        with _cannot_revoke(PermissionError("寫不進去"), launcher):
            for _again in range(2):
                with pytest.raises(LaunchFailed):
                    first.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
            if then == "rebooted":
                shutil.rmtree(launcher.permits())
                other.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        if then == "folder-gone":
            folder = data_dir / "gradient" / launcher.sent[0][0].split("-")[2]
            folder.rename(tmp_path / "moved-away")
    if then != "rebooted":
        other.start(NAME, on_card)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert len(launcher.sent) == 2 and launcher.sent[1][0] in launcher.active


@pytest.mark.parametrize("trouble", ["cannot-revoke", "cannot-ask"])
def test_nothing_opens_on_that_card_until_the_late_one_is_settled(tmp_path: Path, trouble: str) -> None:
    """抓撤銷不掉、或查不出在不在的時候照樣開第二份。別張卡照開；查得清楚之後再按就開，晚到的那一份自己退出。"""
    data_dir, launcher = _data(tmp_path), LateLauncher(tmp_path, late=0)
    jobs = _card_jobs(data_dir, launcher, Cards(2))

    def fail(unit: str) -> None:
        launcher.down = trouble == "cannot-ask"

    launcher.timed_out = fail
    with _cannot_revoke(PermissionError("寫不進去"), launcher):
        with pytest.raises(LaunchFailed):
            jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        late = launcher.sent[0][0]
        for _again in range(2):
            with pytest.raises(LaunchFailed, match="先不能再開" if trouble == "cannot-revoke" else "沒有回應"):
                jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
            assert len(launcher.sent) == 1
        if trouble == "cannot-revoke":
            jobs.start(NAME, GradientRequest(gpu_index=1))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    launcher.down = False
    jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    launcher.arrive(late)
    for unit in sorted(launcher.active):
        launcher.arrive(unit)
    assert late not in launcher.searched() and sorted(launcher.searched()) == sorted(launcher.active)
    assert set(_saved(data_dir)) == {unit.split("-")[2] for unit, _argv in launcher.sent}, "工作資料夾一律不刪"


def test_on_time_launches_search_as_before(tmp_path: Path) -> None:
    """控制組：正常開跑、兩張卡各一份，兩份都進到搜尋。"""
    data_dir, launcher = _data(tmp_path), LateLauncher(tmp_path, late=-1)
    _auto(_card_jobs(data_dir, launcher, Cards(2)))
    units = [unit for unit, _argv in launcher.sent]
    for unit in units:
        launcher.arrive(unit)
    assert launcher.searched() == units and [unit[-1] for unit in units] == ["0", "1"]


def _dies_before_writing_back(data_dir: Path, launcher: FakeLauncher) -> tuple[GradientJobs, str, str]:
    """兩份都送出去了，網頁在回寫第一份之前中斷：磁碟上第一份還寫著「另一份還沒送出」。回重開的網頁與兩份的代號。"""
    def dies(*_given: object) -> None:
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gradient_start, "_write_note", dies)
        with pytest.raises(KeyboardInterrupt):
            _auto(_card_jobs(data_dir, launcher, Cards(2)))
    first, second = (unit.split("-")[2] for unit, *_rest in launcher.launched)
    assert _waiting(data_dir, first) == second
    return _card_jobs(data_dir, launcher, Cards(2)), first, second


def _waiting(data_dir: Path, job_id: str) -> str | None:
    """磁碟上這一份記的「還沒送出」是哪一份。"""
    note = _saved(data_dir)[job_id].not_opened
    return None if note is None else note.job_id


@pytest.mark.parametrize("seen", ["listing", "pressing"])
@pytest.mark.parametrize("second_is", ["running", "finished"])
def test_the_not_sent_note_is_cleared_once_the_other_is_known_to_be_sent(tmp_path: Path, second_is: str, seen: str) -> None:
    """抓第二份明明送出了、網頁在回寫前中斷，磁碟上第一份一直寫著「另一份還沒送出」。只改這一格，別的檔都不動。"""
    data_dir, launcher = _data(tmp_path), LateLauncher(tmp_path, late=-1)
    jobs, first, second = _dies_before_writing_back(data_dir, launcher)
    if second_is == "finished":
        _finish(data_dir, launcher, {"job_id": second, "steps": [{"unit": launcher.sent[1][0]}]}, 1)
    before = _files(data_dir)
    if seen == "listing":
        jobs.listing()
    else:
        with pytest.raises(JobBusy):
            jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert _waiting(data_dir, first) is None and _saved(data_dir)[first].not_opened is None
    after = _files(data_dir)
    assert {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)} == {str(Path("gradient", first, "job.json"))}


@pytest.mark.parametrize("last_to_write", ["tidying", "stopping"])
def test_tidying_the_note_and_stopping_keep_each_other(tmp_path: Path, last_to_write: str) -> None:
    """抓兩個網頁同一刻改同一份工作紀錄、拿舊內容整份蓋掉對方：一邊輪詢清殘留記號，一邊按停止。兩件都要留下。"""
    data_dir, launcher = _data(tmp_path), LateLauncher(tmp_path, late=-1)
    tidying, first, _second = _dies_before_writing_back(data_dir, launcher)
    stopping = _card_jobs(data_dir, launcher, Cards(2))
    if last_to_write == "tidying":
        save = tidying._save

        def stopped_meanwhile(job: GradientJob) -> None:
            stopping.stop(first)
            save(job)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tidying, "_save", stopped_meanwhile)
            tidying.listing()
    else:
        launcher.stopping = tidying.listing
        stopping.stop(first)
    assert launcher.stopped == [launcher.sent[0][0]]
    saved = _saved(data_dir)[first]
    assert saved.not_opened is None and saved.steps[-1].stop_requested and tidying.get(first)["state"] == "stopping"


@pytest.mark.parametrize("why", ["cannot-ask", "never-came"])
def test_the_not_sent_note_stays_while_nobody_knows(tmp_path: Path, why: str) -> None:
    """控制組：查不到第二份在不在、或查明它沒有起來，就不當成送出了。"""
    data_dir, launcher = _data(tmp_path), LateLauncher(tmp_path, late=-1)
    jobs, first, second = _dies_before_writing_back(data_dir, launcher)
    if why == "cannot-ask":
        launcher.down = True
    else:
        launcher.active.discard(launcher.sent[1][0])
    jobs.listing()
    assert _waiting(data_dir, first) == second
    if why == "never-came":
        (view,) = _views(jobs)
        assert "後來查明沒有開始" in str(view["not_opened"])
