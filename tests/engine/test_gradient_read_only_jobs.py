"""#2208 K3：舊替身流程留下的工作一律唯讀，網頁與引擎每一個入口都不准動它一個位元。

2026-12 直解取代舊替身。舊工作可看、可另算，但修前開清單會清掉殘留記號、同一份方案再開會刪掉準備到一半的資料夾、
直接叫命令列或工人會寫狀態與停止記號、接續會截掉帳本沒寫完的那一列。這裡用自己編的舊紀錄走現有的入口，
前後比整個資料夾（遞迴名冊、逐檔位元、空目錄、修改時間），另外攔中途的寫入（建了又刪也抓）。
"""
from __future__ import annotations

import fcntl
import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from aosr.config.paths import config_path
from aosr.gradient import cli, direct_finish, folder_files, result_documents, worker
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gui import gradient_carry, gradient_carry_run, gradient_exec, gradient_launch, gradient_prepare
from aosr.gui.gradient_follow import GradientFollow
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_records import ReadOnlyJob
from aosr.gui.gradient_start import Repeat
from aosr.gui.jobs import JobManager
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_gui_cases import _direct_data
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._old_job_case import (
    OLD_TEXT, TAIL, Record, Snapshot, book, compact, nothing_written, old_header, old_job, read_only, snapshot, turn_old, write_direct_job,
    write_job, write_search,
)
from tests.engine._gradient_gui_cases import NAME, _jobs

FIRST, SECOND, HALF = "1" * 32, "2" * 32, "3" * 32
BATCH = "a" * 32


def _note(job_id: str) -> Record:
    return {"card": 1, "start_from": {}, "detail": "還沒送出", "job_id": job_id}


@pytest.fixture
def two_old_jobs(tmp_path: Path) -> Path:
    """合成的舊雙份：第一份還記著「第二份沒送出」（其實送過了），第二份反過來記著一個只準備到一半的資料夾。"""
    data_dir = _direct_data(tmp_path)
    first = write_job(data_dir, FIRST, NAME, job={"batch": BATCH, "not_opened": _note(SECOND)})
    write_search(first, tail=TAIL)
    second = write_job(data_dir, SECOND, NAME, codes=(1,), job={"batch": BATCH, "not_opened": _note(HALF), "created_at": 1_790_000_001.0})
    write_search(second, result=False, tail=TAIL)
    half = data_dir / "gradient" / HALF  # 舊工作記著的半成品：沒有 job.json，也沒有東西跑過
    half.mkdir()
    (half / "scheme.json").write_text("{}", encoding="utf-8")
    return data_dir


def _folder(data_dir: Path, job_id: str = FIRST) -> Path:
    return data_dir / "gradient" / job_id / "root" / ("f" * 32)


def _follow(data_dir: Path, jobs: GradientJobs) -> GradientFollow:
    return GradientFollow(jobs, JobManager(data_dir, (sys.executable, "-c", "pass"), "c" * 40, config_path("capabilities.toml")),
                          problems=lambda document: [])


# ---- 網頁 ----

def test_listing_and_reading_twice_leave_old_pairs_untouched(two_old_jobs: Path) -> None:
    """抓開清單順手清殘留記號：連開兩次清單、各讀一次單筆，兩份舊工作與半成品一個位元都不變。"""
    jobs = _jobs(two_old_jobs, FakeLauncher())
    with nothing_written(two_old_jobs):
        for _ in range(2):
            jobs.listing()
            for job_id in (FIRST, SECOND):
                jobs.get(job_id)


@pytest.mark.parametrize("repeat", ("new", "all"))
def test_starting_the_same_scheme_again_leaves_old_folders_alone(two_old_jobs: Path, repeat: Repeat) -> None:
    """抓同一份方案再開一次時照舊工作的記號刪資料夾、改它的紀錄；舊流程本身也不再開新的，服務一個都沒送。"""
    launcher = FakeLauncher()
    jobs = _jobs(two_old_jobs, launcher)
    with nothing_written(two_old_jobs / "gradient"), pytest.raises(ActionRefused, match="舊的搜尋流程已經停用"):
        gradient_prepare.old_start(jobs, NAME, GradientRequest(), repeat=repeat)
    assert launcher.launched == [] and not list(launcher.permits().iterdir())


@pytest.mark.parametrize("action", ("stop", "resume", "endpoint"))
@pytest.mark.parametrize("running", (False, True))
def test_page_actions_on_an_old_job_are_refused_before_any_write(two_old_jobs: Path, action: str, running: bool) -> None:
    """抓停止、接續、終點先寫記號或清段落檔再拒絕；還在跑的舊工作也一樣，停止要用它自己的那一版停。"""
    launcher = FakeLauncher()
    if running:
        (two_old_jobs / "gradient" / FIRST / "steps" / "0.exit.json").unlink()
        launcher.active.add(f"aosr-gradient-{FIRST}-0")
    jobs = _jobs(two_old_jobs, launcher)
    with nothing_written(two_old_jobs, launcher.permits()), pytest.raises(ActionRefused, match=OLD_TEXT):
        getattr(jobs, action)(FIRST)
    assert launcher.launched == [] and launcher.stopped == []


def test_adopting_an_old_job_is_refused_without_a_lock_file(two_old_jobs: Path) -> None:
    """抓採用在舊工作裡建鎖檔或寫採用紀錄；終點做完的那一份也一樣。"""
    done = "4" * 32
    directory = write_job(two_old_jobs, done, NAME, kinds=("start", "endpoint"), codes=(0, 0))
    write_search(directory, exported=(directory / "scheme.json").read_bytes())
    follow = _follow(two_old_jobs, _jobs(two_old_jobs, FakeLauncher()))
    with nothing_written(two_old_jobs), pytest.raises(ActionRefused, match=OLD_TEXT):
        follow.adopt(done)


def test_carrying_on_from_an_old_job_does_nothing(two_old_jobs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓自動接續替舊工作開下一步、或把沒接成的原因寫回舊工作（整支叫一次、只叫核心一次）。"""
    (two_old_jobs / "gradient" / FIRST / gradient_carry.CARRY_FILE).write_text("{}", encoding="utf-8")
    launcher = FakeLauncher()
    follow = _follow(two_old_jobs, _jobs(two_old_jobs, launcher))
    with nothing_written(two_old_jobs):
        with pytest.raises(ActionRefused, match=OLD_TEXT):
            gradient_carry_run.carry_on(follow, FIRST, 0)
        monkeypatch.setattr(gradient_carry_run, "build_follow", _broken)
        code = gradient_carry_run.main([str(two_old_jobs / "gradient" / FIRST), "0", "--engine-commit", "c" * 40,
                                        "--capabilities", str(config_path("capabilities.toml")),
                                        "--settings", str(config_path("material_gradient.toml"))])
    assert code == 1 and launcher.launched == []


def _broken(*args: object, **kwargs: object) -> GradientFollow:
    raise RuntimeError("背景接續壞在一開始")


def test_writing_a_carry_note_into_an_old_job_is_refused(two_old_jobs: Path) -> None:
    """背景失敗要補寫原因的那一支，單獨叫也不准動舊工作。"""
    directory = two_old_jobs / "gradient" / FIRST
    with nothing_written(two_old_jobs), pytest.raises(ValueError, match=OLD_TEXT):
        gradient_carry.write_carry(directory, gradient_carry.CarryProblem(step=0, text="沒接成"))


def test_the_step_wrapper_stops_before_the_permit_and_the_log(two_old_jobs: Path, tmp_path: Path) -> None:
    """抓晚到的舊服務一起來就拿走准跑記號、開輸出檔、寫離開碼。"""
    directory, permit, ran = two_old_jobs / "gradient" / FIRST, tmp_path / "permits" / "unit", tmp_path / "ran"
    permit.parent.mkdir()
    permit.touch()
    with nothing_written(two_old_jobs, permit.parent):
        code = gradient_exec.main([str(directory / "steps" / "1.exit.json"), str(directory / "steps" / "1.log"), "--permit", str(permit),
                                   "--", sys.executable, "-c", f"open({str(ran)!r}, 'w').close()"])
    assert code == 1 and not ran.exists()


def test_a_restarted_page_still_reads_and_never_writes(two_old_jobs: Path) -> None:
    """網頁重開：新的管理員讀同一批舊工作，照樣只讀。"""
    _jobs(two_old_jobs, FakeLauncher()).listing()
    with nothing_written(two_old_jobs / "gradient"):
        again = _jobs(two_old_jobs, FakeLauncher())
        assert again.get(FIRST)["job_id"] == FIRST
        again.listing()


def test_cleaning_up_for_a_new_start_skips_what_old_jobs_point_at(two_old_jobs: Path) -> None:
    """開新的一份之前那三支清理：舊工作記著的半成品不刪、殘留記號不清、原因不改寫。直解的開跑接上之後，這三道是唯一的防線。"""
    jobs = _jobs(two_old_jobs, FakeLauncher())
    with nothing_written(two_old_jobs):
        gradient_launch.clear_unsent(jobs, NAME)
        gradient_launch.clear_sent_notes(jobs)
        for job_id in (FIRST, SECOND):
            gradient_launch.write_note(jobs, job_id, None)
    assert (two_old_jobs / "gradient" / HALF / "scheme.json").is_file()


class _TurnsOld(FakeLauncher):
    """排到開跑鎖的那一刻，別的行程剛好把這份工作的搜尋資料夾換成舊的。"""

    def __init__(self, folder: Path) -> None:
        super().__init__()
        self.folder = folder
        self.after: Snapshot = {}

    @contextmanager
    def starting(self) -> Iterator[None]:
        with self.start_lock:
            turn_old(self.folder)
            self.after = snapshot(self.folder)
            yield


@pytest.mark.parametrize(("action", "kinds", "codes"), (
    ("resume", ("start",), (3,)), ("endpoint", ("start",), (0,)), ("stop", ("start",), (None,)), ("carry", ("start",), (0,))))
def test_page_entries_judge_again_once_they_hold_the_lock(tmp_path: Path, action: str, kinds: tuple[str, ...],
                                                         codes: tuple[int | None, ...]) -> None:
    """鎖前是直解的、排到鎖時已經是舊的：接續、終點、停止、自動接續都要拒絕，不清段落檔、不放記號、不開服務。
    認拒絕的種類：後面看狀態那一道也會拒絕、字裡也有同一句，只比字分不出是不是重驗擋的。"""
    data_dir = _direct_data(tmp_path)
    folder = write_direct_job(data_dir, FIRST, NAME, kinds=kinds, codes=codes)
    (folder / "endpoint-phase.json").write_text("{}", encoding="utf-8")
    gradient_carry.write_carry(data_dir / "gradient" / FIRST)
    launcher = _TurnsOld(folder)
    if action == "stop":
        launcher.active.add(f"aosr-gradient-{FIRST}-0")
    jobs = _jobs(data_dir, launcher)
    with pytest.raises(ReadOnlyJob, match=folder_files.MIXED_TEXT):
        if action == "carry":
            gradient_carry_run.carry_on(_follow(data_dir, jobs), FIRST, 0)
        else:
            getattr(jobs, action)(FIRST)
    assert launcher.after and snapshot(folder) == launcher.after
    assert launcher.launched == [] and launcher.stopped == [] and not list(launcher.permits().iterdir())


def test_adopting_judges_again_once_it_holds_the_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """採用排到鎖時工作已經是舊的：不存方案、不記採用。"""
    data_dir = _direct_data(tmp_path)
    folder = write_direct_job(data_dir, FIRST, NAME, kinds=("start", "endpoint"), codes=(0, 0))
    real = fcntl.flock

    def turns_old(handle: int, operation: int) -> None:
        real(handle, operation)
        turn_old(folder)
    monkeypatch.setattr(fcntl, "flock", turns_old)
    follow = _follow(data_dir, _jobs(data_dir, FakeLauncher()))
    with pytest.raises(ReadOnlyJob, match=folder_files.MIXED_TEXT):
        follow.adopt(FIRST)
    assert not (data_dir / "gradient" / FIRST / "adopted.json").exists() and len(list((data_dir / "schemes").iterdir())) == 1


def test_permission_is_checked_again_after_the_lock(two_old_jobs: Path) -> None:
    """拿鎖之前看是新的、排到鎖的時候已經變成舊的（別的行程換了紀錄）：拿到鎖要重驗，不照鎖前的答案做。"""
    directory = two_old_jobs / "gradient" / FIRST
    started, passed = threading.Event(), threading.Event()
    standings = iter(("direct",))

    def standing(path: Path) -> folder_files.Standing:
        found = next(standings, None)
        started.set()
        return "legacy" if found is None else "direct"

    before = snapshot(directory)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(folder_files, "job_standing", standing)
        with pytest.raises(folder_files.ReadOnlyFolder, match=OLD_TEXT):
            with folder_files.holding(directory, folder_files.require_direct_job):
                passed.set()
    assert started.is_set() and not passed.is_set() and snapshot(directory) == before


# ---- 引擎 ----

def _command(*arguments: str) -> Callable[[Path], int]:
    return lambda folder: cli.main([argument.replace("@", str(folder)) for argument in arguments])


@pytest.mark.parametrize("call", (
    _command("resume", "@"), _command("stop", "@"), _command("endpoint", "@"),
    lambda folder: worker.run_worker(folder, "start"),
    lambda folder: worker.run_worker(folder, "resume"),
    lambda folder: worker.run_endpoint_worker(folder)), ids=("resume", "stop", "endpoint", "worker-start", "worker-resume", "worker-endpoint"))
@pytest.mark.parametrize("job_id", (FIRST, SECOND))
def test_engine_entries_refuse_an_old_folder_before_any_write(
        two_old_jobs: Path, call: Callable[[Path], int], job_id: str, capsys: pytest.CaptureFixture[str]) -> None:
    """抓直接叫命令列或工人：建停止記號鎖、寫 running／failed、清段落檔、截帳本尾巴。替身早就不在，也照樣是舊的。"""
    folder = _folder(two_old_jobs, job_id)
    with nothing_written(two_old_jobs):
        code = call(folder)
    assert code == 1 and OLD_TEXT in capsys.readouterr().err


@pytest.mark.parametrize("arguments", (("aosr.gradient.cli", "stop"), ("aosr.gradient.cli", "resume"), ("aosr.gradient.worker", "resume")),
                         ids=("cli-stop", "cli-resume", "worker"))
def test_a_real_child_process_on_a_read_only_old_folder_gets_the_plain_refusal(two_old_jobs: Path, arguments: tuple[str, str]) -> None:
    """真的另開行程、資料夾連寫入權限都拿掉：要先判權才拒絕，不是撞到寫不進去才失敗。"""
    folder, module, word = _folder(two_old_jobs), *arguments
    argv = [str(folder), word] if module.endswith("worker") else [word, str(folder)]
    before = snapshot(two_old_jobs)
    with read_only(two_old_jobs):
        done = subprocess.run([sys.executable, "-m", module, *argv], env=forward_cpu_pins(child_process_env()), capture_output=True,
                              text=True, encoding="utf-8", timeout=120)
    assert done.returncode != 0 and OLD_TEXT in done.stderr and "Permission" not in done.stderr, done.stderr
    assert snapshot(two_old_jobs) == before


@pytest.mark.parametrize("command", ("resume", "endpoint", "stop"))
def test_the_command_line_judges_again_once_it_holds_the_lock(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str) -> None:
    """命令列鎖前看是直解的、拿到鎖時已經換成舊的：不放停止記號、不清舊記號、不起子行程。"""
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "project.json").write_text(compact({"format_version": "aosr.material_gradient_project.v2", "solver": "direct"}), encoding="utf-8")
    (folder / "stop").write_text("old-stop", encoding="utf-8")
    name = "_stop_marker_lock" if command == "stop" else "_locked"
    real = getattr(cli, name)
    after: Snapshot = {}

    @contextmanager
    def turns_old(where: Path) -> Iterator[object]:
        with real(where) as held:
            turn_old(folder)
            after.update(snapshot(folder))
            yield held
    monkeypatch.setattr(cli, name, turns_old)
    monkeypatch.setattr(result_documents, "read_direct_project", lambda _: SimpleNamespace(device="cpu", physics_identity="x"))
    monkeypatch.setattr(cli, "_spawn_and_wait", lambda *a, **kw: pytest.fail("拒絕之前起了子行程"))
    assert cli.main([command, str(folder)]) == cli.EXIT_FAILED
    assert OLD_TEXT in capsys.readouterr().err and after and snapshot(folder) == after


def _old_books(folder: Path) -> tuple[ledger.MaterialGradientHeader, templates.TemplateHeader]:
    """檔案層的考法只要版本格對：標頭不經驗證直接組。"""
    return (ledger.MaterialGradientHeader.model_construct(ledger_version=_version(folder / "ledger.jsonl")),
            templates.TemplateHeader.model_construct(ledger_version=_version(folder / "templates.jsonl")))


def _version(path: Path) -> str:
    return str(json.loads(path.read_bytes().split(b"\n", 1)[0])["ledger_version"])


def test_ledger_repair_never_touches_an_old_book(two_old_jobs: Path) -> None:
    """抓接續前修帳本尾巴：沒寫完的那一列先另存再截掉。兩本帳的每一支寫入端都要在碰檔之前拒絕。"""
    folder = _folder(two_old_jobs)
    main, template = _old_books(folder)
    book_path, template_path = folder / "ledger.jsonl", folder / "templates.jsonl"
    calls: tuple[Callable[[], object], ...] = (
        lambda: ledger.trim_partial_tail(book_path, main), lambda: ledger.truncate_rows(book_path, main, 1),
        lambda: ledger.append_rows(book_path, main, ()), lambda: ledger.write_ledger(book_path, main, ()),
        lambda: templates.append_template_rows(template_path, template, ()),
        lambda: templates.truncate_template_rows(template_path, template, 0),
        lambda: templates.create_template_ledger(template_path, template))
    for call in calls:  # 認拒絕的種類：標頭對不上也是 ValueError，只認那個就分不出是不是判權擋的
        with nothing_written(two_old_jobs), pytest.raises(folder_files.ReadOnlyFolder):
            call()


def test_nothing_new_is_written_beside_an_old_record(two_old_jobs: Path) -> None:
    """抓繞過入口、直接用共用的寫檔那一支往舊資料夾塞檔，與終點匯出那一支。真的搜尋進度檔不經這一支，靠工人入口擋（上面那題）。"""
    folder = _folder(two_old_jobs)
    status = folder_files.GradientStatus(state="running", started_at="x", updated_at="x", evaluations=0, rounds_done=0, last_value=None,
                                stop_reason=None, pid=1)
    with nothing_written(two_old_jobs):
        for name, words in (("status.json", OLD_TEXT), ("search-progress.json", OLD_TEXT), ("result.json", "舊的搜尋流程已經停用")):
            with pytest.raises(ValueError, match=words):
                result_documents.write_json_atomic(folder / name, status)
        with pytest.raises(ValueError, match=OLD_TEXT):
            direct_finish.run_direct_endpoint(folder)


def test_a_new_job_beside_old_ones_can_still_be_written(tmp_path: Path) -> None:
    """對照組：直解的資料夾照樣寫得進去，擋的只有舊的、混的與認不出的。"""
    folder = tmp_path / "new"
    folder.mkdir()
    (folder / "project.json").write_text(compact({"format_version": "aosr.material_gradient_project.v2", "solver": "direct"}), encoding="utf-8")
    status = folder_files.GradientStatus(state="running", started_at="x", updated_at="x", evaluations=0, rounds_done=0, last_value=None,
                                stop_reason=None, pid=1)
    result_documents.write_json_atomic(folder / "status.json", status)
    assert (folder / "status.json").is_file()
    (folder / "ledger.jsonl").write_bytes(book(old_header("aosr.material_gradient_ledger.v7")))  # 混進一本舊帳
    with nothing_written(folder), pytest.raises(ValueError, match="混在一起"):
        result_documents.write_json_atomic(folder / "status.json", status)


def test_an_old_job_whose_project_was_never_written_is_still_read_only(tmp_path: Path) -> None:
    """網頁先建了工作、專案檔還沒生出來就停下：看 ``job.json`` 就知道是舊的，不准清、不准接。"""
    data_dir = _direct_data(tmp_path)
    directory = write_job(data_dir, FIRST, NAME, codes=(None,))
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    with nothing_written(data_dir):
        assert jobs.get(FIRST)["folder"] is None
        for action in (jobs.stop, jobs.resume, jobs.endpoint):
            with pytest.raises(ActionRefused, match=OLD_TEXT):
                action(FIRST)
        assert folder_files.job_standing(directory) == "legacy"


def test_the_guard_itself_sees_a_file_made_and_removed(tmp_path: Path) -> None:
    """反證：攔截真的抓得到「建了又刪」與改回原樣；抓不到的話上面每一題都不算數。"""
    folder = tmp_path / "watched"
    folder.mkdir()
    marker = folder / ".stop-lock"
    with pytest.raises(AssertionError, match="stop-lock"), nothing_written(folder):
        marker.touch()
        marker.unlink()
    (folder / "job.json").write_text(compact(old_job(FIRST, NAME, tmp_path / "gone")), encoding="utf-8")
    kept = (folder / "job.json").read_bytes()
    with pytest.raises(AssertionError), nothing_written(folder):
        time.sleep(0.01)
        (folder / "job.json").write_bytes(kept)
