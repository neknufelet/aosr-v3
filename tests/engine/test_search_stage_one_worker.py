"""真子行程替身驗兩波指令與結果核對；不求解。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from aosr.config.compute_devices import ComputeSpecMismatch
from aosr.reporting.result import ResultOrigin
from aosr.reporting.stage_one_result import load_stage_one_result, run_stage_one
from aosr.runtime import FemCompute
from aosr.search.run import CandidateJob, ComputeFailed, IdentityChanged
from aosr.search.stage_one_worker import StageOneCompute, StageOneComputed
from aosr.search.store import SearchIdentity, SearchStore
from aosr.search.worker import CardTally, _Active, _open_log, _Slice, _stop_all
from tests.engine import _stage_one_cases as cases
from tests.engine._search_store_cases import purpose_settings

SCRIPT = '''
import json, sys
from pathlib import Path
phase = sys.argv[1]
args = sys.argv[2:]
root = Path(args[args.index('--capabilities') + 1])
out = Path(args[args.index('--out') + 1])
if (root / (phase + '-changed')).exists():
    sys.stderr.write('AOSR_IDENTITY_CHANGED\\n')
    sys.exit(3)
(root / (phase + '-' + out.stem)).write_text(json.dumps(args))
if phase == 'fem-slice':
    if (root / 'fail').exists():
        sys.exit(7)
    out.write_text('{}')
else:
    specific = root / ('template-' + args[args.index('--trial-number') + 1])
    fresh = out.with_name(out.name + '.new')  # 跟正式存檔一樣先寫暫存再換名
    fresh.write_bytes((specific if specific.exists() else root / 'template').read_bytes())
    fresh.replace(out)
'''


def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str = "") -> tuple[StageOneCompute, CandidateJob]:
    from aosr.search.stage_one_worker import StageOneCompute
    item = cases.scheme()
    result = run_stage_one(item, shards=cases.shards(monkeypatch, item), origin=ResultOrigin(
        kind="search_candidate", search_id="test", trial_number=0), **cases.run_kwargs())
    if damage == "origin":
        result = result.model_copy(update={"origin": ResultOrigin(kind="run")})
    elif damage == "scheme":
        renamed = result.model_dump(mode="json")
        cases.rename_candidate(renamed, "other")
        result = type(result).model_validate(renamed)
    elif damage in ("physics_identity", "program_fingerprint"):
        result = result.model_copy(update={damage: ("phys-v1:" if damage == "physics_identity" else "calc-v1:") + "a" * 64})
    (tmp_path / "template").write_text(result.model_dump_json())
    script = tmp_path / "child.py"
    script.write_text(SCRIPT)
    worker = StageOneCompute(capabilities_path=tmp_path, engine_commit="test", search_id="test", fem_root=tmp_path / "parts",
        identity=SearchIdentity(cases.run_kwargs()["physics_identity"], cases.run_kwargs()["program_fingerprint"], purpose_settings(item.purpose)),
        runner=(sys.executable, str(script), "stage-one"), slice_runner=(sys.executable, str(script), "fem-slice"))
    return worker, CandidateJob(0, item, tmp_path / "result.json")


def _second_job(tmp_path: Path, job: CandidateJob) -> CandidateJob:
    other = CandidateJob(1, job.scheme.model_copy(update={"scheme_id": "other"}), tmp_path / "other.json")
    document = json.loads((tmp_path / "template").read_bytes())
    cases.rename_candidate(document, "other")
    document["origin"]["trial_number"] = 1
    (tmp_path / "template-1").write_text(json.dumps(document))
    return other


def test_two_waves_only_slice_then_stage_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker, job = setup(tmp_path, monkeypatch)
    other = _second_job(tmp_path, job)
    results = list(worker((job, other), 2))
    assert {r.job.trial_number for r in results} == {job.trial_number, other.trial_number}
    slices = list(tmp_path.glob("fem-slice-*"))
    assert slices
    argv = json.loads((tmp_path / "stage-one-result").read_text())
    assert argv[argv.index("--search-id") + 1] == "test"
    assert argv[argv.index("--trial-number") + 1] == "0"
    assert "run" not in argv
    parts = argv[argv.index("--fem-parts") + 1:]
    assert set(parts) == {json.loads(p.read_text())[json.loads(p.read_text()).index("--out") + 1] for p in slices}
    other_argv = json.loads((tmp_path / "stage-one-other").read_text())
    assert other_argv[other_argv.index("--fem-parts") + 1:] == parts
    for path in slices:
        arguments = json.loads(path.read_text())
        assert arguments[:arguments.index("--slice")] == [str(SearchStore.scheme_path_for(item.result_path)) for item in (job, other)]


def test_slice_failure_stops_before_second_wave(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker, job = setup(tmp_path, monkeypatch)
    (tmp_path / "fail").touch()
    with pytest.raises(ComputeFailed, match="分片"):
        list(worker((job,), 2))
    assert not list(tmp_path.glob("stage-one-*"))


@pytest.mark.parametrize("damage", ["origin", "scheme", "physics_identity", "program_fingerprint"])
def test_wrong_result_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    worker, job = setup(tmp_path, monkeypatch, damage)
    error = IdentityChanged if damage in ("physics_identity", "program_fingerprint") else ComputeFailed
    with pytest.raises(error):
        list(worker((job,), 1))


@pytest.mark.parametrize("phase", ["fem-slice", "stage-one"])
def test_child_identity_exit_is_interruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    worker, job = setup(tmp_path, monkeypatch)
    (tmp_path / (phase + "-changed")).touch()
    with pytest.raises(IdentityChanged):
        list(worker((job,), 1))


def test_candidate_seconds_stop_when_the_child_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 兩個完成通知都排進佇列之後才把時鐘撥快 100 秒；父行程這時才讀第二個，那 100 秒不准算進它的秒數。
    from aosr.search import stage_one_worker
    now = [0.]
    monkeypatch.setattr(stage_one_worker, "_clock", lambda: now[0])
    queued = threading.Semaphore(0)
    put = stage_one_worker._StampedQueue.put
    def counted(self: stage_one_worker._StampedQueue, item: _Active, block: bool = True, timeout: float | None = None) -> None:
        put(self, item, block, timeout)
        queued.release()
    monkeypatch.setattr(stage_one_worker._StampedQueue, "put", counted)
    worker, job = setup(tmp_path, monkeypatch)
    results = worker((job, _second_job(tmp_path, job)), 2)
    assert next(results).seconds == 0.
    assert queued.acquire(timeout=60) and queued.acquire(timeout=60)
    now[0] = 100.
    assert next(results).seconds == 0.
    assert not list(results)


def _neighbour(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[StageOneCompute, CandidateJob, Path, bytes]:
    """旁邊那一席已經算完存好；回這一席的工作、旁邊那份結果與它的內容。"""
    worker, job = setup(tmp_path, monkeypatch)
    (done,) = worker((_second_job(tmp_path, job),), 1)
    saved = done.job.result_path
    return worker, job, saved, saved.read_bytes()


@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_error_log_linked_to_a_neighbour_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    link: Callable[[Path, Path], None]) -> None:
    """錯誤紀錄的名字其實是旁邊那一席的結果檔（符號或硬連結）：這一席報沒算成，旁邊的一個位元組都不動。"""
    worker, job, saved, before = _neighbour(tmp_path, monkeypatch)
    link(saved, SearchStore.stderr_path_for(job.result_path))
    with pytest.raises(ComputeFailed, match="result.stderr.*不寫"):
        list(worker((job,), 1))
    assert saved.read_bytes() == before and not job.result_path.exists()


def test_error_log_that_is_read_only_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """上一輪留下、設成唯讀的錯誤紀錄：這一席報沒算成，那一份原封不動，不會被刪掉重開一份空的。"""
    worker, job = setup(tmp_path, monkeypatch)
    log = SearchStore.stderr_path_for(job.result_path)
    log.write_bytes(b"last failure")
    log.chmod(0o444)
    before = log.stat()
    with pytest.raises(PermissionError, match="result.stderr"):
        list(worker((job,), 1))
    assert log.read_bytes() == b"last failure" and not job.result_path.exists()
    assert (log.stat().st_ino, log.stat().st_mode) == (before.st_ino, before.st_mode)


@pytest.mark.parametrize("moment", ["opening", "emptying"])
@pytest.mark.parametrize("kind", ["read_only", "hard_link", "symbolic_link"])
def test_file_swapped_in_as_the_error_log_is_never_removed_or_emptied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      kind: str, moment: str) -> None:
    """原來那一份好好的，正要打開、或看完正要清空的那一刻，同名的位置被換成別的檔：換進來的檔名與內容都還在。

    換檔排在第一個會動到它的動作前面：照檔名刪、照檔名開、清空，誰先到就在誰前面。"""
    worker, job, saved, before = _neighbour(tmp_path, monkeypatch)
    log, fresh, planted = SearchStore.stderr_path_for(job.result_path), tmp_path / "fresh", list[os.stat_result]()
    log.write_bytes(b"kept")
    if kind == "read_only":
        fresh.write_bytes(b"someone else")
        fresh.chmod(0o444)
    elif kind == "hard_link":
        os.link(saved, fresh)
    else:
        fresh.symlink_to(saved)
    original_open, original_truncate, original_unlink = os.open, os.ftruncate, Path.unlink

    def swap() -> None:
        if not planted:
            fresh.replace(log)
            planted.append(log.lstat())

    def opening(path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        if path == log and moment == "opening":
            swap()
        return original_open(path, flags, mode, dir_fd=dir_fd)

    def emptying(descriptor: int, length: int) -> None:
        if log.exists() and os.path.samestat(os.fstat(descriptor), log.stat()):  # 只認這一席那一份，不是分片的
            swap()
        original_truncate(descriptor, length)

    def removing(path: Path, missing_ok: bool = False) -> None:
        if path == log:
            swap()
        original_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(os, "open", opening)
    monkeypatch.setattr(os, "ftruncate", emptying)
    monkeypatch.setattr(Path, "unlink", removing)
    with log.open("rb") as earlier:
        if moment == "opening":  # 開到的就是換進來的那一份：不寫，這一席報沒算成
            with pytest.raises((ComputeFailed, PermissionError), match="result.stderr"):
                list(worker((job,), 1))
            assert earlier.read() == b"kept"
        else:  # 開到的是原來那一份：照常算完，換進來的沒人碰
            assert len(list(worker((job,), 1))) == 1
    assert len(planted) == 1 and os.path.samestat(log.lstat(), planted[0]) and log.lstat().st_mode == planted[0].st_mode
    assert log.read_bytes() == (b"someone else" if kind == "read_only" else before) and saved.read_bytes() == before


@pytest.mark.parametrize("moment", ["opened", "relinked", "name_checked"])
def test_error_log_judges_the_file_it_opened_not_the_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moment: str) -> None:
    """打開到的是跟旁邊那一席共用內容的檔，檢查途中檔名被人動過：兩次查詢都真的走到，還是不准清空旁邊的。

    ``opened``：開完就換成一份乾淨的，照檔名看是別的檔。``relinked``：開完拿掉檔名、看過手上這一份之後又連回同一份，
    照檔名看有兩個名字。``name_checked``：同上，照檔名看完再換成乾淨的，這時手上這一份又只剩一個名字。"""
    log, saved, clean = tmp_path / "a.stderr", tmp_path / "neighbour.json", tmp_path / "clean"
    saved.write_bytes(b"neighbour")
    clean.write_bytes(b"unrelated")  # 跟旁邊那份一樣大：只比大小分不出來
    os.link(saved, log)
    shared, seen = saved.stat(), list[tuple[str, bool, int]]()
    original_open, original_fstat, original_lstat = os.open, os.fstat, Path.lstat

    def opening(path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if path == log and moment == "opened":
            clean.replace(log)
        elif path == log:
            log.unlink()
        return descriptor

    def looking_at_the_file(descriptor: int) -> os.stat_result:
        found = original_fstat(descriptor)
        if os.path.samestat(found, shared):
            seen.append(("fstat", True, found.st_nlink))
            if moment != "opened":
                os.link(saved, log)
        return found

    def looking_at_the_name(path: Path) -> os.stat_result:
        found = original_lstat(path)
        if path == log:
            seen.append(("lstat", os.path.samestat(found, shared), found.st_nlink))
            if moment == "name_checked":
                clean.replace(log)
        return found

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", opening)
        patch.setattr(os, "fstat", looking_at_the_file)
        patch.setattr(Path, "lstat", looking_at_the_name)
        with pytest.raises(ComputeFailed, match="a.stderr.*不寫"):
            _open_log(log)
    assert seen == [("fstat", True, 1), ("lstat", False, 1) if moment == "opened" else ("lstat", True, 2)]
    assert saved.read_bytes() == b"neighbour" and log.read_bytes() == (b"neighbour" if moment == "relinked" else b"unrelated")


def test_error_log_reuses_only_its_own_plain_file(tmp_path: Path) -> None:
    """自己上一輪那一份（寫得進去、沒跟別的檔名共用）清空重用，不留舊字；不准寫的資料夾開不成；
    同名的是管道就報錯，不會卡住；同名的是連結就不開，連到的檔還不存在也不會替它建一份出來。"""
    log, shut, pipe = tmp_path / "a.stderr", tmp_path / "shut", tmp_path / "pipe.stderr"
    log.write_bytes(b"a long message from the last run")
    with _open_log(log) as stream:
        stream.write(b"new")
    assert log.read_bytes() == b"new"
    shut.mkdir()
    shut.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            _open_log(shut / "a.stderr")
        assert list(shut.iterdir()) == []
    finally:
        shut.chmod(0o755)
    absent, dangling = tmp_path / "elsewhere", tmp_path / "dangling.stderr"
    dangling.symlink_to(absent)
    with pytest.raises(ComputeFailed, match="dangling.stderr.*是連結.*不寫"):
        _open_log(dangling)
    assert dangling.is_symlink() and not absent.exists()
    os.mkfifo(pipe)
    with pytest.raises((OSError, ComputeFailed), match="pipe.stderr"):
        _open_log(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(ComputeFailed, match="pipe.stderr.*不寫"):
            _open_log(pipe)
    finally:
        os.close(reader)


def test_linked_result_and_scheme_are_replaced_not_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """結果檔與方案檔的名字連到旁邊那一席：換掉的是連結自己，這一席照常算完，旁邊的不動。"""
    worker, job, saved, before = _neighbour(tmp_path, monkeypatch)
    beside = SearchStore.scheme_path_for(saved)
    scheme = beside.read_bytes()
    job.result_path.symlink_to(saved)
    SearchStore.scheme_path_for(job.result_path).symlink_to(beside)
    (done,) = worker((job,), 1)
    assert isinstance(done, StageOneComputed)
    assert saved.read_bytes() == before and beside.read_bytes() == scheme
    assert not job.result_path.is_symlink() and load_stage_one_result(job.result_path) == done.result != load_stage_one_result(saved)


def test_result_swapped_for_a_link_right_before_reading_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """子行程寫完、父行程正要讀的那一刻，結果檔被換成連到別的檔的連結：不讀，這一席報沒算成。"""
    worker, job = setup(tmp_path, monkeypatch)
    original, planted = Path.read_text, list[Path]()

    def read(path: Path, encoding: str | None = None, errors: str | None = None) -> str:
        if path == job.result_path and not planted:
            planted.append(path.replace(tmp_path / "elsewhere"))
            job.result_path.symlink_to(planted[0])
        return original(path, encoding, errors)

    monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(ComputeFailed, match="結果讀回失敗"):
        list(worker((job,), 1))
    assert planted == [tmp_path / "elsewhere"] and job.result_path.is_symlink()


def _sleeping_slice(tmp_path: Path) -> _Slice:
    return _Slice(0, subprocess.Popen(("sleep", "60"), start_new_session=True), tmp_path / "unused.stderr")


def test_slice_that_ends_while_the_next_is_opening_is_not_counted_as_beside_it(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """第二片還在開檔時第一片就算完：兩片沒有同時跑過，只記一張；第三片開起來時第二片還在，才記同時兩個。"""
    tally, opened = CardTally("room_search_fem"), list[_Slice]()
    try:
        for ends_meanwhile in (False, True, False):
            with tally.opening() as add:
                if ends_meanwhile:
                    _stop_all(opened)
                opened.append(_sleeping_slice(tmp_path))
                add(opened[-1])
            if len(opened) == 2:
                assert capsys.readouterr().err == "room_search_fem 實際：顯卡 1 張\n"
    finally:
        _stop_all(opened)
    assert capsys.readouterr().err == "room_search_fem 實際：顯卡，同時 2 個工作\n"


def test_opening_without_a_slice_leaves_no_record(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """進了開片那一段卻沒交回分片（沒開成、出錯、忘了登記）：不記顯卡、不算進同時幾片；一次也只准交回一片，多的沒核過上限。"""
    tally, opened = CardTally("room_search_fem"), list[_Slice]()
    with tally.opening():
        pass
    with pytest.raises(OSError, match="開不了"), tally.opening():
        raise OSError("開不了")
    assert tally.most == 0 and capsys.readouterr().err == ""
    try:
        with tally.opening() as add:
            opened.append(_sleeping_slice(tmp_path))
            add(opened[-1])
        assert capsys.readouterr().err == "room_search_fem 實際：顯卡 1 張\n"
        with tally.opening():
            pass  # 旁邊還有一片活著，沒開新的也不能記成兩片
        with pytest.raises(OSError, match="開好才壞"), tally.opening() as add:
            opened.append(_sleeping_slice(tmp_path))
            add(opened[-1])
            raise OSError("開好才壞")
        assert tally.most == 1 and capsys.readouterr().err == ""
        with pytest.raises(RuntimeError, match="一次只核一片"), tally.opening() as add:
            opened.append(_sleeping_slice(tmp_path))
            add(opened[-1])
            add(opened[-1])
        with pytest.raises(ComputeSpecMismatch, match="同時最多 3 個工作"), tally.opening():
            pass  # 出錯那兩片還活著，照樣佔上限
    finally:
        _stop_all(opened)


def test_card_limit_is_not_a_record_and_a_fourth_slice_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    """問上限不留紀錄；分頭送的幾間合起來數，第四片照規定表擋下，算完空出來才准再開，也不重記。"""
    worker, _ = setup(tmp_path, monkeypatch)
    worker.processes.fem = FemCompute("gpu", 6)
    assert [worker.rooms_at_once(rooms, 6) for rooms in (1, 2, 5)] == [1, 2, 3] and capsys.readouterr().err == ""
    tally = worker.stopping_on(lambda: False).processes.card_tally
    assert tally is not None and worker.processes.card_tally is None
    opened: list[_Slice] = []

    def open_one() -> None:
        with tally.opening() as add:
            opened.append(_sleeping_slice(tmp_path))
            add(opened[-1])
    try:
        for _ in range(3):
            open_one()
        with pytest.raises(ComputeSpecMismatch, match="同時最多 3 個工作"):
            open_one()
        assert len(opened) == 3
        _stop_all(opened[:1])
        open_one()
    finally:
        _stop_all(opened)
    assert capsys.readouterr().err.splitlines() == [
        f"room_search_fem 實際：{line}" for line in ("顯卡 1 張", "顯卡，同時 2 個工作", "顯卡，同時 3 個工作")]
