"""#2208 R4-1：新開的搜尋不准落在舊的、混版的、認不出的工作或搜尋資料夾裡，連「開跑前檢沒過」也不准留下一個位元。

修前命令列「開始」只看 ``--root`` 叫不叫 ``searches``，就先建 ``.start-*`` 再叫工人；工人只看那個新建的空資料夾，實際清檔與寫前檢
紀錄的卻是它的上一層。把舊工作的 ``root/`` 或舊搜尋本身當輸出位置，前檢拒跑仍會多兩個檔、改掉修改時間、刪掉同名檔。

三層各自考：命令列（建任何東西之前）、直接叫工人（清檔之前，另放同名檔當哨兵）、直接叫寫檔那幾支。舊紀錄全部自己編。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Final, NoReturn, cast

import pytest

from aosr.gradient import cli, folder_files, formal_04, result_documents, worker
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gradient.direct_cache import ManagedRoot
from aosr.gradient.folder_files import LEGACY_TEXT, MIXED_TEXT, UNKNOWN_TEXT, StartCheckProgress
from aosr.runtime import child_process_env
from tests.engine import _direct_case as case
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_start_probe import coarse_rooms, staged
from tests.engine._old_job_case import Record, compact, nothing_written, old_job, snapshot, write_search

OLD, NEW, GOOD = "1" * 32, "2" * 32, "e" * 32
DIRECT_PROJECT: Final = compact({"format_version": "aosr.material_gradient_project.v2", "solver": "direct"})
DIRECT_JOB: Final = compact({"schema_version": "aosr.gui.gradient_job.v2"})
SAID: Final = {"legacy": LEGACY_TEXT, "mixed": MIXED_TEXT, "unknown": UNKNOWN_TEXT}
KEPT: Final = ("start-check.json", "start-refused.json")


def _old(jobs: Path, standing: str = "legacy") -> Path:
    """一份不准動的工作，它自己跟底下那個搜尋資料夾都判成 ``standing``；多留兩個空資料夾當「裡面的子目錄」。"""
    directory = jobs / OLD
    (directory / "root" / "empty").mkdir(parents=True)
    (directory / "steps").mkdir()
    (directory / "job.json").write_text(compact(old_job(OLD, "direct-small", jobs / "gone.npz")), encoding="utf-8")
    search = write_search(directory)
    (search / "notes").mkdir()
    if standing == "mixed":
        (search / "result.json").write_text(compact({"format_version": "aosr.material_gradient_result.v10"}), encoding="utf-8")
    if standing == "unknown":
        for path in search.glob("*.json*"):
            path.unlink()
        (search / "project.json").write_text(compact({"format_version": "aosr.material_gradient_project.v9"}), encoding="utf-8")
        (directory / "job.json").write_text(compact({"schema_version": "aosr.gui.gradient_job.v9"}), encoding="utf-8")
    assert folder_files.job_standing(directory) == folder_files.folder_standing(search) == standing
    return directory


def _direct_search(root: Path, name: str = GOOD) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "project.json").write_text(DIRECT_PROJECT, encoding="utf-8")
    return folder


def _new_job(jobs: Path) -> Path:
    """網頁新開的一份：``job.json`` 是直解那一版，``root/`` 還是空的。"""
    directory = jobs / NEW
    (directory / "root").mkdir(parents=True)
    (directory / "job.json").write_text(DIRECT_JOB, encoding="utf-8")
    return directory


SEARCH: Final = "root/" + "f" * 32
PLACES: Final[tuple[str, ...]] = (".", "root", "root/empty", "root/not-yet/deep", "steps", SEARCH, f"{SEARCH}/notes", f"{SEARCH}/not-yet")


def _links(base: Path, old: Path) -> dict[str, Path]:
    """舊工作裡外的位置，加上三條從外面指進來的連結。"""
    for name, target in (("to-root", "root"), ("to-search", SEARCH)):
        (base / name).symlink_to(old / target)
    return {**{place: old / place for place in PLACES}, "連到 root": base / "to-root", "連到舊搜尋": base / "to-search",
            "連到舊搜尋的子目錄": base / "to-search" / "not-yet"}


# ---- 命令列：建任何東西之前 ----

def _not_reached(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError("拒絕之前起了子行程")


def _start(root: Path, *more: str) -> list[str]:
    return ["start", "--device", "cpu", "--root", str(root), "--scheme", str(root.parent / "missing.json"), "--purpose",
            "dedicated_two_channel_listening_room", "--input-version", "v1", "--presets", "none", *more]


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """物理身分給定值（這裡不考它）、子行程換成記一筆：開得成的，那一刻臨時資料夾與開跑請求都要在。"""
    opened: list[Path] = []

    def spawn(folder: Path, mode: str, lock_fd: int, *, card: cli.Card, extra: Sequence[str] = ()) -> int:
        assert mode == "start" and folder.name.startswith(cli.STAGING_PREFIX) and (folder / "start-request.json").is_file()
        opened.append(folder)
        return 0
    monkeypatch.setattr(cli, "_physics_now", lambda path: "phys-v1:" + "a" * 64)
    monkeypatch.setattr(cli, "_spawn_and_wait", spawn)
    return opened


@pytest.mark.parametrize("standing", ("legacy", "mixed", "unknown"))
@pytest.mark.parametrize("where", (*PLACES, "連到 root", "連到舊搜尋", "連到舊搜尋的子目錄"))
def test_start_refuses_every_place_inside_an_old_record(
        tmp_path: Path, quick: list[Path], capsys: pytest.CaptureFixture[str], where: str, standing: str) -> None:
    """工作本身、它的 ``root/``、更裡面（還不存在的也算）、舊搜尋本身與裡面、從外面連進來的：都在建資料夾之前就拒絕，不起子行程。"""
    root = _links(tmp_path, _old(tmp_path / "jobs", standing))[where]
    with nothing_written(tmp_path):
        code = cli.main(_start(root))
    assert (code, quick) == (cli.EXIT_FAILED, []) and f"ReadOnlyFolder：{SAID[standing]}" in capsys.readouterr().err


@pytest.mark.parametrize("where", (".", "root", "root/empty", SEARCH, f"{SEARCH}/notes"))
def test_an_old_job_that_lost_its_record_is_still_refused(
        tmp_path: Path, quick: list[Path], capsys: pytest.CaptureFixture[str], where: str) -> None:
    """``job.json`` 不見了，看它 ``root/`` 底下的舊搜尋仍認得出是舊的。"""
    old = _old(tmp_path / "jobs")
    (old / "job.json").unlink()
    with nothing_written(tmp_path):
        code = cli.main(_start(old / where))
    assert (code, quick) == (cli.EXIT_FAILED, []) and LEGACY_TEXT in capsys.readouterr().err


def test_an_old_job_above_a_new_one_still_counts(tmp_path: Path, quick: list[Path], capsys: pytest.CaptureFixture[str]) -> None:
    """有人把一份直解工作放進舊工作裡：往上看到舊的照樣拒絕，不因為中間隔了一份新的就放行。"""
    root = _new_job(_old(tmp_path / "jobs") / "steps") / "root"
    with nothing_written(tmp_path):
        assert cli.main(_start(root)) == cli.EXIT_FAILED
    assert quick == [] and LEGACY_TEXT in capsys.readouterr().err


def _real(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "aosr.gradient.cli", *argv], env=forward_cpu_pins(child_process_env()), capture_output=True,
                          text=True, encoding="utf-8", timeout=300)


def _speaker_inside_the_lining() -> Record:
    """左喇叭離前牆 15 cm，那一區最深可以貼到 18 cm：前檢第 2 項一定不過。"""
    document = cast(Record, json.loads(json.dumps(case.scheme_document(bare=True))))
    cast(Record, document["speakers"])["left"] = {"x": 0.15, "y": 1.3, "z": 1.2}
    return document


def test_the_real_command_never_reaches_the_checks_inside_an_old_job(tmp_path: Path) -> None:
    """總複核的重現 A：真的命令列、方案正常但前檢第 2 項會不過。修前舊工作多了 ``start-check.json`` 與 ``start-refused.json``。"""
    old, scheme = _old(tmp_path / "jobs"), tmp_path / "scheme.json"
    scheme.write_text(compact(_speaker_inside_the_lining()), encoding="utf-8")
    argv = ["start", "--device", "cpu", "--root", str(old / "root"), "--scheme", str(scheme), "--purpose", "dedicated_two_channel_listening_room",
            "--input-version", "v1", "--presets", "none,none,none,glass_wool_48k_50mm_gap50,none,none,none", "--mount", "on_wall",
            "--allowed", "x0@a=glass_wool_48k,none", "--range", "x0@a=glass_wool_48k:0.05,0.1:0,0.08"]
    for name in case.NAMES:
        argv += [] if name == "x0@a" else ["--fixed-surface", f"{name}=scheme-material"]
    before = snapshot(tmp_path)
    done = _real(argv)
    assert snapshot(tmp_path) == before
    assert done.returncode == cli.EXIT_FAILED and done.stderr.strip() == f"梯度搜尋開始失敗：ReadOnlyFolder：{LEGACY_TEXT}"


def test_the_real_command_never_touches_an_old_search(tmp_path: Path) -> None:
    """總複核的重現 B：拿舊搜尋本身當輸出位置、方案檔不存在，裡面剛好有同名的 ``start-check.json``。修前那個檔會被刪、修改時間會變。"""
    search = _old(tmp_path / "jobs") / SEARCH
    (search / "start-check.json").write_text("keep", encoding="utf-8")
    before = snapshot(tmp_path)
    done = _real(_start(search))
    assert snapshot(tmp_path) == before
    assert done.returncode == cli.EXIT_FAILED and done.stderr.strip() == f"梯度搜尋開始失敗：ReadOnlyFolder：{LEGACY_TEXT}"


@pytest.mark.parametrize("option", ("--model-cache", "--formal-store"))
def test_the_other_output_places_follow_the_same_rule(
        tmp_path: Path, quick: list[Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], option: str) -> None:
    """快取根與共用 04 的夾也是要寫的位置：指到舊工作裡一樣在動手之前拒絕。"""
    old = _old(tmp_path / "jobs")
    if option == "--formal-store":
        monkeypatch.setattr(result_documents, "read_direct_project", lambda folder: None)
        monkeypatch.setattr(cli, "_spawn_and_wait", _not_reached)
        argv = ["endpoint", str(_direct_search(tmp_path / "alone")), option, str(old / "not-yet")]
    else:
        argv = _start(tmp_path / "alone", option, str(old))
    with nothing_written(tmp_path):
        assert cli.main(argv) == cli.EXIT_FAILED
    assert quick == [] and LEGACY_TEXT in capsys.readouterr().err


# ---- 命令列：該開得成的照開 ----

def _beside(tmp_path: Path, where: str) -> Path:
    """跟舊紀錄並列、但不在它裡面的四種新位置。"""
    old = _old(tmp_path / "jobs")
    if where == "隔壁的新工作":
        return _new_job(old.parent) / "root"
    if where == "隔壁的空位置":
        return old.parent / "alone" / "root"
    if where == "舊搜尋根的旁邊":  # 沒有 job.json 的命令列舊根叫 root，新的開在它隔壁
        (old / "job.json").unlink()
        return old / "another"
    up = tmp_path / "up"
    (up / "root").mkdir(parents=True)
    (up / "root").chmod(0)  # 檔案系統最上層就是這樣：有一個別人的 /root，讀不到
    return up / "mine" / "runs"


@pytest.mark.parametrize("where", ("隔壁的新工作", "隔壁的空位置", "舊搜尋根的旁邊", "上層有讀不到的 root"))
def test_a_new_place_beside_old_records_still_opens(tmp_path: Path, quick: list[Path], where: str) -> None:
    """正向對照：並列的新位置照常建臨時資料夾、起子行程；舊工作一個位元不變。"""
    root = _beside(tmp_path, where)
    kept = tmp_path / "jobs" / OLD / "root"
    try:
        with nothing_written(kept):
            assert cli.main(_start(root)) == 0
        assert [folder.parent for folder in quick] == [root] and list(root.iterdir()) == []
    finally:
        if (tmp_path / "up").exists():
            (tmp_path / "up" / "root").chmod(0o700)


def test_a_cache_root_only_answers_for_its_own_cache(tmp_path: Path, quick: list[Path]) -> None:
    """快取只寫根底下的 ``cache/``：同一層另有一個放舊搜尋的 ``root``，不算把快取開進舊紀錄裡。"""
    root = _beside(tmp_path, "舊搜尋根的旁邊")
    with nothing_written(root.parent / "root"):
        assert cli.main(_start(root, "--model-cache", str(root.parent))) == 0
    assert len(quick) == 1


def test_a_stray_file_far_above_never_stops_a_new_job(tmp_path: Path, quick: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """網頁資料夾上層剛好有別的程式的 ``result.json``：直解工作照開、照停、照寫。沒有工作紀錄的位置分不出是誰的，寧可不開。"""
    (tmp_path / "result.json").write_text("{}", encoding="utf-8")
    new = _new_job(tmp_path / "jobs")
    assert cli.main(_start(new / "root")) == 0 and len(quick) == 1
    folder = _direct_search(new / "root")
    monkeypatch.setattr(result_documents, "read_direct_project", lambda place: None)
    assert cli.main(["stop", str(folder)]) == 0 and (folder / "stop").is_file()
    result_documents.write_json_atomic(folder / "start-check.json", StartCheckProgress(done=1, total=6))
    _direct_search(tmp_path / "alone" / "root")
    with nothing_written(tmp_path):
        for unnamed in (tmp_path / "alone", tmp_path / "alone" / "root"):
            assert cli.main(_start(unnamed)) == cli.EXIT_FAILED


# ---- 命令列與工人：動一個既有的直解搜尋 ----

@pytest.mark.parametrize("command", ("resume", "stop", "endpoint"))
def test_a_direct_search_inside_an_old_job_is_left_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str) -> None:
    """舊工作的 ``root/`` 裡混進一個直解搜尋：整份工作是混版，接續、停止、終點都不放記號、不清記號、不寫狀態；直接叫工人也一樣。"""
    folder = _direct_search(_old(tmp_path / "jobs") / "root")
    (folder / "stop").write_text("old-stop", encoding="utf-8")
    monkeypatch.setattr(result_documents, "read_direct_project", lambda place: SimpleNamespace(device="cpu", physics_identity="x", capabilities_path="x"))
    monkeypatch.setattr(cli, "_physics_now", lambda path: "x")
    monkeypatch.setattr(cli, "_check_inputs", lambda project: None)
    monkeypatch.setattr(cli, "_spawn_and_wait", _not_reached)
    with nothing_written(tmp_path):
        assert cli.main([command, str(folder)]) == cli.EXIT_FAILED
        assert MIXED_TEXT in capsys.readouterr().err
        if command != "stop":
            assert (worker.run_endpoint_worker(folder) if command == "endpoint" else worker.run_worker(folder, "resume")) == worker.EXIT_FAILED
            assert MIXED_TEXT in capsys.readouterr().err


@pytest.mark.parametrize("command", ("resume", "stop", "endpoint"))
def test_the_job_is_judged_again_once_the_lock_is_held(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str) -> None:
    """拿鎖之前整份工作還是直解的、拿到時已經混進舊搜尋：拿到鎖要連所屬工作一起重驗。"""
    new = _new_job(tmp_path / "jobs")
    folder = _direct_search(new / "root")
    (folder / "stop").write_text("old-stop", encoding="utf-8")
    name = "_stop_marker_lock" if command == "stop" else "_locked"
    real = getattr(cli, name)

    class TurnsOld:
        def __init__(self, where: Path) -> None:
            self.held = real(where)

        def __enter__(self) -> object:
            given = self.held.__enter__()
            older = new / "root" / OLD
            older.mkdir()
            (older / "project.json").write_text("{}", encoding="utf-8")
            return given

        def __exit__(self, *problem: object) -> object:
            return self.held.__exit__(*problem)
    monkeypatch.setattr(cli, name, TurnsOld)
    monkeypatch.setattr(result_documents, "read_direct_project", lambda place: SimpleNamespace(device="cpu", physics_identity="x", capabilities_path="x"))
    monkeypatch.setattr(cli, "_physics_now", lambda path: "x")
    monkeypatch.setattr(cli, "_check_inputs", lambda project: None)
    monkeypatch.setattr(cli, "_spawn_and_wait", _not_reached)
    assert cli.main([command, str(folder)]) == cli.EXIT_FAILED
    assert MIXED_TEXT in capsys.readouterr().err and (folder / "stop").read_text(encoding="utf-8") == "old-stop"


def test_a_broken_neighbour_never_blocks_a_healthy_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """命令列自己的根（沒有工作紀錄）剛好叫 ``root``、裡面另一場寫壞了：好的那一場照樣停得下來。"""
    folder = _direct_search(tmp_path / "root")
    (_direct_search(tmp_path / "root", OLD) / "result.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(result_documents, "read_direct_project", lambda place: None)
    assert cli.main(["stop", str(folder)]) == 0 and (folder / "stop").is_file()


# ---- 直接叫工人：清檔之前 ----

@pytest.fixture
def coarse() -> Iterator[None]:
    with coarse_rooms():
        yield


def _handed(tmp_path: Path, place: Path) -> Path:
    """繞過命令列：把一份會在第 2 項不過的開跑請求放進 ``place``，旁邊放兩個同名檔當哨兵。"""
    ready = staged(tmp_path / "request", _speaker_inside_the_lining())
    shutil.copytree(ready, place / ready.name)
    for name in KEPT:
        (place / name).write_text("keep", encoding="utf-8")
    return place / ready.name


@pytest.mark.parametrize("standing", ("legacy", "mixed", "unknown"))
@pytest.mark.parametrize("where", ("root", "root/empty", "steps", SEARCH, f"{SEARCH}/notes"))
def test_the_worker_judges_where_it_really_cleans_and_writes(
        tmp_path: Path, coarse: None, capsys: pytest.CaptureFixture[str], where: str, standing: str) -> None:
    """直接叫工人：臨時資料夾是乾淨的，上一層卻在舊工作裡。清哨兵、寫前檢進度、寫沒過的證據之前就要拒絕。"""
    staging = _handed(tmp_path, _old(tmp_path / "jobs", standing) / where)
    with nothing_written(tmp_path):
        assert worker.run_worker(staging, "start") == worker.EXIT_FAILED
    assert SAID[standing] in capsys.readouterr().err


@pytest.mark.parametrize("way", ("連進舊工作", "從舊工作連出去", "工作本身"))
def test_the_worker_sees_through_links_and_the_folder_itself(
        tmp_path: Path, coarse: None, capsys: pytest.CaptureFixture[str], way: str) -> None:
    """臨時資料夾是連結時，連到哪裡、連結自己放在哪裡都要看；把舊工作本身當成臨時資料夾交進來也拒絕。"""
    old = _old(tmp_path / "jobs")
    if way == "連進舊工作":
        given = tmp_path / "outside" / "link"
        given.parent.mkdir()
        given.symlink_to(_handed(tmp_path, old / "root"))
        for name in KEPT:
            (given.parent / name).write_text("keep", encoding="utf-8")
    elif way == "從舊工作連出去":
        given = old / "root" / "link"
        given.symlink_to(staged(tmp_path / "request", _speaker_inside_the_lining()))
        for name in KEPT:
            (old / "root" / name).write_text("keep", encoding="utf-8")
    else:
        given = old
        (old.parent / "start-check.json").write_text("keep", encoding="utf-8")
    with nothing_written(tmp_path):
        assert worker.run_worker(given, "start") == worker.EXIT_FAILED
    assert LEGACY_TEXT in capsys.readouterr().err


@pytest.mark.parametrize("mode", ("start", "resume", "endpoint"))
def test_the_worker_never_opens_a_shared_place_inside_an_old_job(
        tmp_path: Path, coarse: None, capsys: pytest.CaptureFixture[str], mode: str) -> None:
    """快取根或共用 04 的夾指到舊工作：直接叫工人也不在裡面建東西。"""
    old = _old(tmp_path / "jobs")
    with nothing_written(old):
        if mode == "start":
            code = worker.run_worker(staged(tmp_path / "alone", case.scheme_document(bare=True), model_cache=str(old)), "start")
        elif mode == "endpoint":
            code = worker.run_endpoint_worker(_direct_search(tmp_path / "alone"), store=old / "not-yet")
        else:
            code = worker.run_worker(_direct_search(tmp_path / "alone"), "resume", cache=ManagedRoot(old, may_clean=True))
    assert code == worker.EXIT_FAILED and LEGACY_TEXT in capsys.readouterr().err


@pytest.mark.parametrize("with_job", (True, False), ids=("網頁的新工作", "命令列自己的根"))
def test_a_refused_check_beside_an_old_job_still_leaves_its_reason(tmp_path: Path, coarse: None, with_job: bool) -> None:
    """正向對照：開在舊工作隔壁，真的跑到第 2 項不過，前檢進度與沒過的證據照常寫在自己的 ``root/``；上一次留下的先清掉。"""
    old = _old(tmp_path / "jobs")
    root = _new_job(old.parent) / "root" if with_job else old.parent / "alone" / "root"
    staging = staged(root, _speaker_inside_the_lining())
    for name in KEPT:
        (root / name).write_text("上一次留下的", encoding="utf-8")
    with nothing_written(old):
        assert worker.run_worker(staging, "start") == worker.EXIT_FAILED
    seen, evidence = (json.loads((root / name).read_bytes()) for name in KEPT)
    assert (seen["done"], [item["kind"] for item in seen["failures"]]) == (2, ["too_deep"])
    assert [item["number"] for item in evidence["checks"] if item["status"] == "failed"] == [2]


# ---- 直接叫寫檔那幾支 ----

def _hold(store: Path) -> None:
    with formal_04.FormalStore(store).holding("0" * 64):
        raise AssertionError("在舊工作裡開了共用夾")


WRITERS: Final[dict[str, Callable[[Path], object]]] = {
    "整檔換寫": lambda place: result_documents.write_json_atomic(place / "start-check.json", StartCheckProgress(done=1, total=6)),
    "步驟帳本": lambda place: ledger.write_ledger(
        place / "new.jsonl", ledger.MaterialGradientHeader.model_construct(ledger_version=ledger.DIRECT_LEDGER_VERSION), ()),
    "換樣板帳本": lambda place: templates.create_template_ledger(
        place / "new.jsonl", templates.TemplateHeader.model_construct(ledger_version=templates.DIRECT_TEMPLATE_LEDGER_VERSION)),
    "共用 04 的夾": lambda place: _hold(place / "shared")}


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("standing", ("legacy", "mixed", "unknown"))
def test_the_writers_themselves_refuse_the_whole_old_job(tmp_path: Path, writer: str, standing: str) -> None:
    """繞過命令列與工人、單獨叫寫檔的函式：舊工作裡的每一層都寫不進去，不只有紀錄的那一層。"""
    old = _old(tmp_path / "jobs", standing)
    for where in (".", "root", "root/empty", "steps", SEARCH, f"{SEARCH}/notes"):
        with nothing_written(tmp_path), pytest.raises(folder_files.ReadOnlyFolder, match=SAID[standing]):
            WRITERS[writer](old / where)


def test_the_searches_board_stays(tmp_path: Path, quick: list[Path], capsys: pytest.CaptureFixture[str]) -> None:
    """對照：原本就有的那塊擋板照舊，而且同樣不建資料夾。"""
    with nothing_written(tmp_path):
        assert cli.main(_start(tmp_path / "searches")) == cli.EXIT_FAILED
    assert quick == [] and "--root 不要放在 searches/" in capsys.readouterr().err
