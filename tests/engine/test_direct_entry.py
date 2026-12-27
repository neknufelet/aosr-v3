"""#2208：直接求解搜尋的入口——網頁行程不載入 JAX、命令列沒有舊替身那幾格、被拒時一個檔都不留、交給計算行程的東西一格不差。

計算行程在這裡換成假的（只記它拿到的命令、環境與開跑請求）；真的前檢、定名與搜尋在 ``test_direct_start_run.py``。
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, cast

import jax
import pytest

from aosr import runtime
from tests.engine import _direct_case as case
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._old_job_case import Record, nothing_written

LIGHT = ("aosr.gradient.cli", "aosr.gradient.direct_plan", "aosr.gradient.direct_cuts", "aosr.gradient.result_documents",
         "aosr.gradient.legacy_documents", "aosr.gradient.folder_files", "aosr.gradient.job_actions", "aosr.gradient.direct_report",
         "aosr.gradient.formal_verdict", "aosr.gradient.formal_records", "aosr.gradient.surface_design", "aosr.gradient.start_config",
         "aosr.gradient.fixed_surfaces", "aosr.reporting.scheme_coordinates", "aosr.gui.gradient_direct", "aosr.gui.gradient_plan",
         "aosr.gui.gradient_completion", "aosr.gui.gradient_carry", "aosr.gui.gradient_jobs", "aosr.gui.own_files")
CHILD = """
import importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
    heavy = sorted(item for item in ("jax", "cupy", "pydiso", "aosr.physics.direct_api") if item in sys.modules)
    print(name, heavy)
"""
START = "glass_wool_48k_50mm_gap50"
PRESETS = ("--presets", f"none,none,none,{START},none,none,none", "--mount", "on_wall")
FIXED = tuple(item for name in case.NAMES if name != "x0@a" for item in ("--fixed-surface", f"{name}=scheme-material"))


def test_page_side_never_loads_the_solver() -> None:
    """網頁、命令列入口與讀檔那幾支逐支載入：一支都不帶 JAX、顯卡或直接求解進來。"""
    done = subprocess.run([sys.executable, "-B", "-c", CHILD, *LIGHT], capture_output=True, text=True, timeout=120,
                          env=forward_cpu_pins(runtime.child_process_env(threads=1)))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [f"{name} []" for name in LIGHT]


# ---- 假的計算行程 ----

class _Spawned(NamedTuple):
    """假的計算行程看到的：命令（模組之後的參數）、環境、那一刻資料夾裡的檔、鎖是不是真的被拿著。"""

    arguments: list[str]
    env: dict[str, str]
    files: dict[str, bytes]
    locked: bool


class _Done:
    pid = 0

    def wait(self, timeout: float | None = None) -> int:
        return 0


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[_Spawned]:
    from aosr.gradient import cli

    seen: list[_Spawned] = []

    def popen(command: Sequence[str], *, env: dict[str, str], pass_fds: tuple[int, ...], **options: object) -> _Done:
        assert list(command[:3]) == [sys.executable, "-m", "aosr.gradient.worker"] and options["start_new_session"] and len(pass_fds) == 1
        folder = Path(command[3])
        try:
            with cli._locked(folder):
                locked = False
        except cli.FolderBusy:
            locked = True
        seen.append(_Spawned(list(command[3:]), dict(env), {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}, locked))
        return _Done()
    monkeypatch.setattr(subprocess, "Popen", popen)
    return seen


def _start(tmp_path: Path, *extra: str, presets: Sequence[str] = PRESETS) -> list[str]:
    path = tmp_path / "scheme.json"
    path.write_text(json.dumps(case.scheme_document(bare=True)), encoding="utf-8")
    return ["start", "--scheme", str(path), "--purpose", "dedicated_two_channel_listening_room", "--root", str(tmp_path / "root"),
            "--input-version", "v-a", *presets, *extra]


# ---- 開始 ----

@pytest.mark.parametrize("flag", [("--surrogate", "x.npz"), ("--frequency-batch", "4"), ("--workers", "2")], ids=lambda flag: flag[0])
def test_command_line_has_no_way_back_to_the_surrogate(tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: tuple[str, str]) -> None:
    """舊替身那幾格命令列一律不認得：參數錯、離開碼 2，資料夾連建都沒建。"""
    from aosr.gradient import cli

    with pytest.raises(SystemExit) as stopped:
        cli.main(_start(tmp_path, *FIXED, *flag))
    assert stopped.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
    assert not (tmp_path / "root").exists()


@pytest.mark.parametrize(("extra", "said"), [
    (("--settings-fingerprint", "0" * 64), "設定"), (("--gpu-index", "0"), "--gpu-index 只有用顯卡算才給"),
    (("--clean-model-cache",), "--model-cache"), (("--model-cache", "/沒有這個資料夾"), "不存在"),
    (("--materials", "沒有這一份.json"), "不存在"),
    (("--fixed-surface", "floor=scheme-material"), "floor"), (("--allowed", "x0@a="), "x0@a"), (("--tie", "y0"), "y0")],
    ids=["設定不是按下去那一版", "處理器卻指定卡", "清快取沒給快取", "快取夾不在", "材料庫不在", "同一面給兩次", "准用清單是空的", "成對只給一片"])
def test_refused_start_leaves_nothing_behind(tmp_path: Path, capsys: pytest.CaptureFixture[str], spawned: list[_Spawned],
                                             extra: tuple[str, ...], said: str) -> None:
    """參數不對：離開碼 1、講原因、不起計算行程，資料夾根連建都沒建。"""
    from aosr.gradient import cli

    assert cli.main(_start(tmp_path, *FIXED, *extra)) == cli.EXIT_FAILED
    assert said in capsys.readouterr().err and not (tmp_path / "root").exists() and not spawned


def test_the_start_request_carries_every_choice(tmp_path: Path, spawned: list[_Spawned]) -> None:
    """命令列每一格都原樣寫進開跑請求；暫存資料夾點開頭、鎖交到計算行程手上，行程結束就收掉。"""
    from aosr.gradient import cli
    from aosr.gradient.depth_fit import ZoneRange
    from aosr.gradient.result_documents import StartRequest

    choices = ("--max-depth", "x0@a=0.18", "--allowed", "x0@a=glass_wool_48k,none", "--range", "x0@a=glass_wool_48k:0.05,0.1:0,0.08",
               "--tie", "y0=yL", "--max-steps", "7", "--model-cache", str(tmp_path / "cache"), "--clean-model-cache", "--engine-commit", "c" * 40)
    (tmp_path / "cache").mkdir()
    fixed = tuple(item for name in case.NAMES if name not in ("x0@a", "y0", "yL") for item in ("--fixed-surface", f"{name}=scheme-material"))
    presets = ("--presets", f"none,none,none,{START},none,{START},{START}", "--mount", "on_wall")
    assert cli.main(_start(tmp_path, *fixed, *choices, presets=presets)) == 0
    (seen,), root = spawned, tmp_path / "root"
    folder = Path(seen.arguments[0])
    assert folder.parent == root and folder.name.startswith(cli.STAGING_PREFIX) and seen.arguments[1:] == ["start"] and seen.locked
    assert set(seen.files) == {"start-request.json"} and not list(root.iterdir())
    request = StartRequest.model_validate_json(seen.files["start-request.json"])
    assert request.presets == (None, None, None, START, None, START, START) and request.mount == "on_wall" and request.device == "cpu"
    assert request.fixed_surfaces == {name: "scheme-material" for name in ("floor", "ceiling", "x0@b", "xL")}
    assert request.max_depths == {"x0@a": 0.18} and request.allowed_targets == {"x0@a": ("glass_wool_48k", "none")}
    assert request.ranges == {"x0@a": {"glass_wool_48k": ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.08))}}
    assert request.ties == (("y0", "yL"),) and request.max_steps == 7 and request.engine_commit == "c" * 40
    assert request.model_cache == str(tmp_path / "cache") and request.may_clean_cache and request.materials_path is None
    assert request.settings_fingerprint and request.input_version == "v-a"


def test_the_material_library_is_frozen_into_the_folder(tmp_path: Path, spawned: list[_Spawned]) -> None:
    """使用者材料庫：只存這一場用得到的，內文與摘要一起交；材料庫之後改了，這一場不受影響。"""
    from aosr.gradient import cli
    from aosr.gradient.result_documents import StartRequest
    from aosr.materials.library import OptimizableEntry, ThicknessSpec, dump_user_library

    def entry(name: str) -> OptimizableEntry:
        return OptimizableEntry(kind="optimizable", id=name, label=f"自編棉 {name}", provenance="model", source="考卷自編", porous=case.wool(),
                                porous_thickness=ThicknessSpec(adjustable=True, range_m=(0.05, 0.10), choices_m=(0.05, 0.10), initial_m=0.05),
                                cavity=ThicknessSpec(adjustable=True, range_m=(0.0, 0.08), initial_m=0.05))
    path = tmp_path / "materials.json"
    path.write_text(dump_user_library((entry("user_wool"), entry("other_wool"))), encoding="utf-8")
    presets = ("--presets", "none,none,none,user_wool,none,none,none", "--mount", "on_wall")
    assert cli.main(_start(tmp_path, *FIXED, "--allowed", "x0@a=user_wool", "--materials", str(path), presets=presets)) == 0
    (seen,) = spawned
    request = StartRequest.model_validate_json(seen.files["start-request.json"])
    assert request.materials_path is not None and Path(request.materials_path).parent == Path(seen.arguments[0])
    snapshot = seen.files[Path(request.materials_path).name]
    assert hashlib.sha256(snapshot).hexdigest() == request.materials_sha256
    assert b"user_wool" in snapshot and b"other_wool" not in snapshot


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_the_start_request_carries_the_identity_the_formal_run_will_have(tmp_path: Path, spawned: list[_Spawned], two_cards: None,
                                                                         device: str) -> None:
    """用顯卡搜也一樣：請求裡的物理身分是正式 04 那個環境（處理器＋雙精度）量的，搜完接得到 04、停下也接得回來。"""
    from aosr.config.paths import config_path
    from aosr.gradient import cli
    from aosr.gradient.formal_04 import formal_context
    from aosr.gradient.result_documents import StartRequest

    assert cli.main(_start(tmp_path, *FIXED, "--device", device)) == 0
    (seen,) = spawned
    request = StartRequest.model_validate_json(seen.files["start-request.json"])
    formal = formal_context(request.purpose, capabilities_path=config_path("capabilities.toml"), engine_commit=None)
    assert request.device == device and request.physics_identity == formal.version.physics_identity
    assert seen.env["JAX_PLATFORMS"] == ("cuda,cpu" if device == "gpu" else "cpu")


@pytest.fixture
def two_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import gpu_cards

    monkeypatch.setattr(gpu_cards, "card_numbers", lambda: (0, 1))


def _shown(env: dict[str, str]) -> tuple[str | None, ...]:
    return tuple(env.get(name) for name in ("JAX_PLATFORMS", "JAX_ENABLE_X64", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "XLA_PYTHON_CLIENT_PREALLOCATE"))


@pytest.mark.usefixtures("two_cards")
def test_the_search_child_sees_only_the_chosen_card(tmp_path: Path, spawned: list[_Spawned], monkeypatch: pytest.MonkeyPatch) -> None:
    """處理器與顯卡都是雙精度行程；顯卡那一條看得見指定的那一張、不預先佔滿記憶體，處理器那一條看不到平台上的卡。"""
    from aosr.gradient import cli

    for name in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "XLA_PYTHON_CLIENT_PREALLOCATE"):
        monkeypatch.delenv(name, raising=False)
    for extra in ((), ("--device", "gpu"), ("--device", "gpu", "--gpu-index", "1")):
        assert cli.main(_start(tmp_path, *FIXED, *extra)) == 0
    assert [_shown(item.env) for item in spawned] == [
        ("cpu", "true", None, None, None), ("cuda,cpu", "true", None, None, "false"), ("cuda,cpu", "true", "PCI_BUS_ID", "1", "false")]
    assert [json.loads(item.files["start-request.json"])["device"] for item in spawned] == ["cpu", "gpu", "gpu"]


@pytest.mark.usefixtures("two_cards")
def test_a_missing_card_is_refused_not_replaced(tmp_path: Path, spawned: list[_Spawned], capsys: pytest.CaptureFixture[str]) -> None:
    from aosr.gradient import cli

    assert cli.main(_start(tmp_path, *FIXED, "--device", "gpu", "--gpu-index", "5")) == cli.EXIT_FAILED
    assert "沒有 5 號" in capsys.readouterr().err and not spawned and not (tmp_path / "root").exists()


# ---- 接續與終點 ----

@pytest.fixture
def written(tmp_path: Path) -> Path:
    """一個寫好專案檔的搜尋資料夾；物理身分是現在的正式 04 那一把，接續時命令列真的重量一次來比。"""
    from tests.engine._direct_search_case import one_plan, written_project

    folder = tmp_path / "search"
    with jax.enable_x64(), one_plan():
        written_project(folder)
    return folder


def _main(arguments: Sequence[str]) -> int:
    from aosr.gradient import cli
    from tests.engine._direct_search_case import one_plan

    with jax.enable_x64(), one_plan():
        return cli.main(list(arguments))


def test_resume_hands_over_the_cache_and_clears_the_old_stop(written: Path, spawned: list[_Spawned], tmp_path: Path) -> None:
    (tmp_path / "cache").mkdir()
    (written / "stop").write_text("舊的停止記號\n", encoding="utf-8")
    assert _main(["resume", str(written), "--model-cache", str(tmp_path / "cache"), "--clean-model-cache"]) == 0
    assert _main(["resume", str(written)]) == 0
    assert [item.arguments for item in spawned] == [
        [str(written), "resume", "--model-cache", str(tmp_path / "cache"), "--clean-model-cache"], [str(written), "resume"]]
    assert all(item.locked and "stop" not in item.files and _shown(item.env)[:2] == ("cpu", "true") for item in spawned)


@pytest.mark.parametrize(("change", "said"), [
    ("方案", "方案檔"), ("做法", "資料夾名"), ("切面", "資料夾名"), ("設定", "資料夾名")])
def test_resume_refuses_changed_inputs_without_writing(written: Path, capsys: pytest.CaptureFixture[str], spawned: list[_Spawned], change: str, said: str) -> None:
    """接續前逐格核輸入：方案改一個位元組、專案檔的做法、切面或設定被改過（資料夾名是照它們算的）
    都不接；資料夾不多一個檔、停止記號原樣。"""
    from aosr.gradient.result_documents import read_direct_project

    (written / "stop").write_text("舊的停止記號\n", encoding="utf-8")
    path = written / "project.json"
    record = cast(Record, json.loads(path.read_bytes()))
    if change == "方案":
        with Path(read_direct_project(written).scheme_path).open("ab") as target:
            target.write(b"\n")
    elif change == "做法":
        record["max_depths"] = {"x0@a": 0.1}  # 跟原本的切面一樣，只有做法變了
    elif change == "切面":
        record["slab_cuts"] = {"x0@a": [0.05, 0.09]}
    else:
        record["settings_fingerprint"] = "0" * 64
    if change != "方案":
        path.write_text(json.dumps(record), encoding="utf-8")
    with nothing_written(written):
        assert _main(["resume", str(written)]) == 1
    assert said in capsys.readouterr().err and not spawned


def test_resume_refuses_another_program_without_writing(tmp_path: Path, capsys: pytest.CaptureFixture[str], spawned: list[_Spawned]) -> None:
    """專案記的物理身分不是現在的正式 04 那一把（程式、設定或平台換過）：不接續，資料夾一個位元都不動。"""
    from tests.engine._direct_search_case import one_plan, written_project

    folder = tmp_path / "search"
    with jax.enable_x64(), one_plan():
        written_project(folder, physics_identity="phys-v1:" + "0" * 64)
    with nothing_written(folder):
        assert _main(["resume", str(folder)]) == 1
    assert "物理身分跟開始時不同" in capsys.readouterr().err and not spawned


@pytest.mark.usefixtures("two_cards")
def test_the_endpoint_child_stays_off_the_card(written: Path, spawned: list[_Spawned], tmp_path: Path) -> None:
    """終點行程自己是處理器雙精度；用什麼裝置、哪一張卡、共用哪個 04 夾用參數交過去。"""
    assert _main(["endpoint", str(written)]) == 0
    assert _main(["endpoint", str(written), "--device", "gpu", "--gpu-index", "1", "--formal-store", str(tmp_path / "formal")]) == 0
    assert [item.arguments for item in spawned] == [
        [str(written), "endpoint", "--device", "cpu"],
        [str(written), "endpoint", "--device", "gpu", "--gpu-index", "1", "--formal-store", str(tmp_path / "formal")]]
    assert all(_shown(item.env)[:2] == ("cpu", "true") and item.locked for item in spawned)


def test_an_existing_folder_is_told_apart_from_a_running_one(written: Path) -> None:
    """同一組輸入已經開始過：沒人在跑就講接續用哪一支，還在跑就講在跑；兩種都不碰那個資料夾。"""
    from aosr.gradient import cli

    with nothing_written(written):
        assert "要接續用 resume" in cli.existing_folder(written)
        with cli._locked(written):
            assert "還有計算在跑" in cli.existing_folder(written)


def test_the_step_log_is_not_flooded_by_the_graphics_solver(tmp_path: Path) -> None:
    """顯卡分解器每一頻的提醒不進這一步的紀錄；它的錯誤、別的程式的提醒照印。"""
    from aosr.gradient.worker import worth_keeping

    def said(level: int, path: str) -> bool:
        return worth_keeping(logging.LogRecord("root", level, path, 1, "話", None, None))
    solver, own = str(tmp_path / "nvmath" / "solver.py"), str(tmp_path / "aosr" / "formal.py")
    assert [said(logging.WARNING, solver), said(logging.ERROR, solver), said(logging.WARNING, own)] == [False, True, True]
