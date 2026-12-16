"""搜尋父行程怎麼共用房間預備（#1974）：只開一次、跨批重用、停止與失敗不留半份；預備與候選都是小替身，不算物理。"""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from queue import Queue

import pytest

from aosr.reporting.room_prep_name import room_prep_name
from aosr.reporting.scheme_cli import PROGRAM_CHANGED_EXIT, PROGRAM_CHANGED_MARKER
from aosr.search.run import CandidateJob, ComputeFailed, IdentityChanged, UserStopped
from aosr.search.store import SearchStore
from aosr.search.worker import SubprocessCompute
from tests.engine._search_run_cases import make_store
from tests.engine.test_search_worker import assert_dead, events, setup_worker

PHYSICS = "phys-v1:" + "1" * 64
PREP_SCRIPT = '''
import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("scheme")
parser.add_argument("--out")
parser.add_argument("--engine-commit")
parser.add_argument("--capabilities")
parser.add_argument("--physics-identity")
args = parser.parse_args()
root = Path(args.capabilities)
options = json.loads((root / "prep-options").read_text())
record = {"pid": os.getpid(), "out": args.out, "identity": args.physics_identity, "env": dict(os.environ),
          "scheme": json.loads(Path(args.scheme).read_text())}
out = Path(args.out)
if options.get("half"):
    out.write_text("half")
temporary = root / ("tmp-prep-" + str(os.getpid()))
temporary.write_text(json.dumps(record))
os.replace(temporary, root / ("prep-event-" + str(os.getpid())))
time.sleep(options.get("sleep", 0))
sys.stderr.write(options.get("stderr", ""))
if options.get("exit"):
    sys.exit(options["exit"])
out.write_text("ready")
'''


def sharing_worker(tmp_path: Path, options: dict[str, object], numbers: tuple[int | None, ...],
                   should_stop: Callable[[], bool] | None = None) -> tuple[SubprocessCompute, tuple[CandidateJob, ...]]:
    plain, jobs = setup_worker(tmp_path, {}, numbers)
    script = tmp_path / "prep-runner"
    script.write_text(PREP_SCRIPT, encoding="utf-8")
    (tmp_path / "prep-options").write_text(json.dumps(options), encoding="utf-8")
    worker = SubprocessCompute(
        capabilities_path=tmp_path, engine_commit="test", search_id="search", fem_root=tmp_path / "fem",
        slice_runner=plain.slice_runner, runner=plain.runner, poll_s=0.005, should_stop=should_stop,
        room_prep_root=tmp_path / "room-prep", physics_identity=PHYSICS, room_prep_runner=(sys.executable, str(script)))
    return worker, jobs


def prep_events(tmp_path: Path) -> list[dict[str, object]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("prep-event-*")]


def prep_files(tmp_path: Path) -> list[str]:
    """預備資料夾裡除了子行程錯誤輸出以外的全部東西。"""
    return sorted(path.name for path in (tmp_path / "room-prep").glob("*") if path.suffix != ".stderr")


def test_one_preparation_serves_every_candidate_in_two_batches(tmp_path: Path) -> None:
    """兩批三題（含原方案）只開一支預備；每題都拿到同一個絕對路徑，預備子行程的環境跟候選一樣單緒。"""
    worker, jobs = sharing_worker(tmp_path, {}, (None, 1, 2))
    assert [item.job for item in worker(jobs[:1], 2)] == [jobs[0]]
    assert {item.job.trial_number for item in worker(jobs[1:], 2)} == {1, 2}
    event, = prep_events(tmp_path)
    name, = prep_files(tmp_path)
    ready = (tmp_path / "room-prep" / name).resolve()
    assert ready.read_text(encoding="utf-8") == "ready" and name.endswith(".roomprep")
    assert {str(item["room_prep"]) for item in events(tmp_path)} == {str(ready)} and len(events(tmp_path)) == 3
    assert event["identity"] == PHYSICS
    env, candidate = event["env"], events(tmp_path)[0]["env"]
    assert isinstance(env, dict) and isinstance(candidate, dict)
    threads = [key for key in candidate if key.endswith("_NUM_THREADS")]
    assert threads and all(env[key] == candidate[key] == "1" for key in threads)


def test_another_worker_on_the_same_search_reuses_the_file(tmp_path: Path) -> None:
    """續跑、細算、穩定度附加各建自己的計算物件，但指同一個資料夾：一樣不重算。"""
    worker, jobs = sharing_worker(tmp_path, {}, (1, 2))
    assert len(list(worker(jobs[:1], 1))) == 1
    again, _ = sharing_worker(tmp_path, {}, (1, 2))
    assert len(list(again(jobs[1:], 1))) == 1
    assert len(prep_events(tmp_path)) == 1


def test_each_distinct_room_gets_its_own_preparation(tmp_path: Path) -> None:
    worker, (first, second, third) = sharing_worker(tmp_path, {}, (1, 2, 3))
    scene = first.scheme.scene.model_copy(update={"sound_speed_m_s": 344.0})
    second = CandidateJob(2, second.scheme.model_copy(update={"scene": scene}), second.result_path)
    assert len(list(worker((first, second, third), 2))) == 3
    assert len(prep_events(tmp_path)) == len(prep_files(tmp_path)) == 2
    used = {json.loads(path.read_text(encoding="utf-8"))["room_prep"]: path.name for path in sorted(tmp_path.glob("event-*"))}
    by_job = {path.name: json.loads(path.read_text(encoding="utf-8"))["room_prep"] for path in tmp_path.glob("event-*")}
    assert len(used) == 2 and by_job["event-1"] == by_job["event-3"] != by_job["event-2"]


def test_without_a_folder_nothing_changes(tmp_path: Path) -> None:
    """沒給資料夾（第一階段、考卷與手動呼叫端）：不開預備、命令裡沒有那個參數。"""
    worker, jobs = setup_worker(tmp_path, {}, (1,))
    assert len(list(worker(jobs, 1))) == 1
    assert events(tmp_path)[0]["room_prep"] is None and not (tmp_path / "room-prep").exists()
    with pytest.raises(ValueError, match="物理身分"):
        SubprocessCompute(capabilities_path=tmp_path, engine_commit="test", search_id="s", fem_root=tmp_path,
                          room_prep_root=tmp_path / "room-prep")


@pytest.mark.parametrize(("options", "kind", "message"), [
    ({"half": True, "exit": 1, "stderr": "非長方形房間還不收剛性牆：y0\n"}, ComputeFailed, "非長方形房間還不收剛性牆：y0"),
    ({"half": True, "exit": PROGRAM_CHANGED_EXIT, "stderr": PROGRAM_CHANGED_MARKER + "\n物理身分不同\n"}, IdentityChanged, "物理身分不同"),
], ids=["算不了", "程式改了"])
def test_failed_preparation_stops_before_any_candidate(tmp_path: Path, options: dict[str, object],
                                                       kind: type[ComputeFailed], message: str) -> None:
    """預備失敗照原來兩種錯往外丟、保留原句；沒有候選開跑，也沒有半份檔留下來給下一次用。"""
    worker, jobs = sharing_worker(tmp_path, options, (1, 2))
    with pytest.raises(ComputeFailed, match=message) as caught:
        list(worker(jobs, 2))
    assert type(caught.value) is kind
    assert not events(tmp_path) and prep_files(tmp_path) == []
    (tmp_path / "prep-options").write_text("{}", encoding="utf-8")
    assert len(list(worker(jobs, 2))) == 2 and len(prep_files(tmp_path)) == 1


def _when_prep_started(tmp_path: Path) -> bool:
    return bool(list(tmp_path.glob("prep-event-*")))


def test_stop_during_preparation_kills_it_and_leaves_nothing(tmp_path: Path) -> None:
    """預備算到一半按停止：收掉子行程、丟停止、沒有候選開跑；半份檔跟工作資料夾都不在，續跑時重新算。"""
    worker, jobs = sharing_worker(tmp_path, {"half": True, "sleep": 60}, (1,),
                                  should_stop=lambda: _when_prep_started(tmp_path))
    before = time.monotonic()
    with pytest.raises(UserStopped):
        list(worker(jobs, 1))
    assert time.monotonic() - before < 30
    event, = prep_events(tmp_path)
    assert_dead(int(str(event["pid"])))
    assert not events(tmp_path) and prep_files(tmp_path) == []
    for path in tmp_path.glob("prep-event-*"):
        path.unlink()
    again, _ = sharing_worker(tmp_path, {}, (1,))
    assert len(list(again(jobs, 1))) == 1 and len(prep_files(tmp_path)) == 1


def test_interruption_during_preparation_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """終止訊號（轉成 KeyboardInterrupt）打斷等待：一樣收乾淨。"""
    worker, jobs = sharing_worker(tmp_path, {"half": True, "sleep": 60}, (1,))
    real = Queue.get

    def interrupted(self: Queue[object], block: bool = True, timeout: float | None = None) -> object:
        if _when_prep_started(tmp_path):
            raise KeyboardInterrupt
        return real(self, block, timeout)

    monkeypatch.setattr(Queue, "get", interrupted)
    with pytest.raises(KeyboardInterrupt):
        list(worker(jobs, 1))
    event, = prep_events(tmp_path)
    assert_dead(int(str(event["pid"])))
    assert prep_files(tmp_path) == []


def test_existing_file_is_left_for_the_candidate_to_judge(tmp_path: Path) -> None:
    """已經有的檔原封不動交給候選核對：父行程不重算、不覆寫，壞檔由候選子行程報錯。"""
    worker, jobs = sharing_worker(tmp_path, {}, (1, 2))
    list(worker(jobs[:1], 1))
    name, = prep_files(tmp_path)
    path = tmp_path / "room-prep" / name
    path.write_text("damaged", encoding="utf-8")
    list(worker(jobs[1:], 1))
    assert path.read_text(encoding="utf-8") == "damaged" and len(prep_events(tmp_path)) == 1


@pytest.mark.parametrize(("options", "kind", "message"), [
    ({"stderr": "順手一提\n"}, None, "順手一提"),
    ({"half": True, "exit": 1, "stderr": "算到一半壞掉\n"}, ComputeFailed, "算到一半壞掉"),
    ({"half": True, "exit": PROGRAM_CHANGED_EXIT, "stderr": PROGRAM_CHANGED_MARKER + "\n物理身分不同\n"}, IdentityChanged, "物理身分不同"),
], ids=["成功", "算不了", "程式改了"])
def test_error_log_never_writes_through_a_planted_link(tmp_path: Path, options: dict[str, object],
                                                       kind: type[ComputeFailed] | None, message: str) -> None:
    """錯誤紀錄的正式位置先被放了連到搜尋資料夾外的符號連結：外面那個檔一個位元組都不動，連結本身換成這一次的紀錄，
    診斷原句與錯誤種類照舊讀得到。"""
    search, outside = tmp_path / "search", tmp_path / "outside.txt"
    search.mkdir()
    outside.write_bytes(b"preserve")
    worker, jobs = sharing_worker(search, options, (1,))
    log = SearchStore.stderr_path_for(search / "room-prep" / room_prep_name(jobs[0].scheme, PHYSICS))
    log.parent.mkdir()
    log.symlink_to(outside)
    if kind is None:
        assert len(list(worker(jobs, 1))) == 1
    else:
        with pytest.raises(ComputeFailed, match=message) as caught:
            list(worker(jobs, 1))
        assert type(caught.value) is kind and not events(search)
    assert outside.read_bytes() == b"preserve"
    assert not log.is_symlink() and message in log.read_text(encoding="utf-8")
    assert len(prep_files(search)) == (1 if kind is None else 0)


@pytest.mark.parametrize("exists", [True, False], ids=["連到既有資料夾", "連到還沒有的位置"])
def test_linked_preparation_folder_is_refused(tmp_path: Path, exists: bool) -> None:
    """預備資料夾本身是連到別處的符號連結：明講拒收，不開預備也不開候選，外面什麼都不多。"""
    search, outside = tmp_path / "search", tmp_path / "outside"
    search.mkdir()
    if exists:
        outside.mkdir()
    worker, jobs = sharing_worker(search, {}, (1,))
    (search / "room-prep").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="符號連結.*room-prep"):
        list(worker(jobs, 1))
    assert not prep_events(search) and not events(search)
    assert outside.exists() is exists and not list(outside.glob("*"))


def test_unkeepable_error_log_does_not_hide_the_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """正式位置被一個資料夾佔住、紀錄換不過去：照樣丟原來那個錯與診斷，另外明講紀錄沒留下來。"""
    worker, jobs = sharing_worker(tmp_path, {"exit": 1, "stderr": "算到一半壞掉\n"}, (1,))
    log = SearchStore.stderr_path_for(tmp_path / "room-prep" / room_prep_name(jobs[0].scheme, PHYSICS))
    log.mkdir(parents=True)
    with pytest.raises(ComputeFailed, match="算到一半壞掉"):
        list(worker(jobs, 1))
    assert f"房間預備的錯誤紀錄沒留下來：{log.name}" in capsys.readouterr().err
    assert prep_files(tmp_path) == []


def test_product_search_shares_one_folder_and_the_frozen_identity(tmp_path: Path) -> None:
    """命令列建的計算物件（主搜尋、細算與穩定度附加同一支）都指搜尋資料夾的 room-prep，身分取搜尋快照。"""
    from aosr.search.cli import _compute

    store, _ = make_store(tmp_path)
    for fem_root in (None, tmp_path / "other-fem"):
        worker = _compute(store, tmp_path / "capabilities", "commit", fem_root=fem_root)
        assert isinstance(worker, SubprocessCompute)
        assert worker.room_prep_root == store.room_prep_path == store.path / "room-prep"
        assert worker.physics_identity == store.identity.physics_identity
    assert not store.room_prep_path.exists()


def test_product_search_refuses_a_linked_preparation_folder(tmp_path: Path) -> None:
    """命令列建計算物件時就拒收，不等低頻分片算完才發現。"""
    from aosr.search.cli import _compute

    store, _ = make_store(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (store.path / "room-prep").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="符號連結.*room-prep"):
        _compute(store, tmp_path / "capabilities", "commit")
    assert not list(outside.iterdir())
