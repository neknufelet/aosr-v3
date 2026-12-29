"""各段計算用什麼跑的規定表與開跑比對（老闆 12-04：先寫規定、開跑比實際、不合就停下報錯、不准單核）。

考卷不碰真的顯卡與環境：規定表用 tmp 檔或正式檔唯讀，顯卡的樣子全換成假的。
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal, NoReturn

import pytest

from aosr import runtime
from aosr.config import compute_devices
from aosr.config.compute_devices import (
    ActualCompute, ComputeSpecMismatch, actual_line, checked_compute, load_compute_devices, stage_cpu_cores,
    stage_gpu_processes,
)
from aosr.gradient import cli, surrogate_build
from tests.engine.test_jax_compilation_cache import CACHE_SETTINGS

FEM_STAGES = ("room_search_fem", "placement_search_fem", "room_run_fem", "room_model_fem")
THREAD_SETTINGS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PJRT_NPROC")

TABLE = """
[machine]
max_cpu_cores = 8
default_cpu_cores = 6

[[stage]]
key = "card"
name = "顯卡段"
device = "gpu"
downgrade_cpu_cores = 6

[[stage]]
key = "card_only"
name = "只准顯卡"
device = "gpu"

[[stage]]
key = "cores"
name = "處理器段"
device = "cpu"
cpu_cores = 6

[[stage]]
key = "pair"
name = "兩支上卡"
device = "gpu"
gpu_processes = 2
"""


@pytest.fixture
def table(tmp_path: Path) -> Path:
    path = tmp_path / "compute_devices.toml"
    path.write_text(TABLE, encoding="utf-8")
    return path


def change_reflection_table(path: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    path.write_text(TABLE + f'\n[[stage]]\nkey = "{stage}"\nname = "{stage}"\ndevice = "cpu"\ncpu_cores = 2\n',
                    encoding="utf-8")
    monkeypatch.setattr(compute_devices, "config_path", lambda name: path)


@pytest.mark.parametrize("reason", ["", "   "])
def test_blank_single_core_reason_is_refused(table: Path, reason: str) -> None:
    table.write_text(TABLE + f'\n[[stage]]\nkey = "blank"\nname = "單核"\ndevice = "cpu"\ncpu_cores = 1\n'
                     f'single_core_reason = "{reason}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="單核理由不得空白"):
        load_compute_devices(table)


def test_product_table_records_gpu_fem_and_single_thread_reflections() -> None:
    """低頻有限元素走顯卡；鏡像法與 ART 兩種入口各自記錄處理器排版。"""
    spec = load_compute_devices()
    assert spec.machine.max_cpu_cores == 8 and spec.machine.default_cpu_cores == 6
    for key in FEM_STAGES:
        assert spec.spec(key).device == "gpu", key
    reflections = {"ism_search", "ism_room_run", "art_search", "art_room_run"}
    assert {item.key for item in spec.stage} == {*FEM_STAGES, "modal_check", "surrogate_build", "fixed_material_check",
                                                  "gradient_search", "endpoint", *reflections}
    for key in reflections:
        item = spec.spec(key)
        assert item.device == "cpu" and item.cpu_cores == 1 and item.single_core_reason, key
        assert item.cpu_processes_from == ("search.max_workers" if key.endswith("_search") else None), key
    for item in spec.stage:
        if item.key in reflections:
            continue
        for cores in (item.cpu_cores, item.downgrade_cpu_cores):
            assert cores is None or 2 <= cores <= spec.machine.max_cpu_cores, item.key


def test_single_core_reason_requires_one_core_in_table_and_at_runtime(table: Path) -> None:
    text = TABLE.replace('name = "處理器段"\ndevice = "cpu"\ncpu_cores = 6',
                         'name = "處理器段"\ndevice = "cpu"\ncpu_cores = 1')
    table.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="不准單核"):
        load_compute_devices(table)
    text = text.replace('name = "處理器段"', 'name = "處理器段"\nsingle_core_reason = "考卷單緒原因"')
    table.write_text(text, encoding="utf-8")
    assert checked_compute("cores", ActualCompute("cpu", 1, 1), path=table) == "實際：處理器 1 核（1 行程 × 1 緒）"
    for processes, threads in ((1, 2), (2, 1)):
        with pytest.raises(ComputeSpecMismatch, match="1 行程 × 1 緒"):
            checked_compute("cores", ActualCompute("cpu", processes, threads), path=table)
    table.write_text(text.replace("\ncpu_cores = 1", "\ncpu_cores = 2"), encoding="utf-8")
    with pytest.raises(ValueError, match="cpu_cores 必須是 1"):
        load_compute_devices(table)


def test_search_reflection_layout_checks_processes_and_threads_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compute_devices, "allowed_cpu_cores", lambda: 8)
    assert checked_compute("ism_search", ActualCompute("cpu", 2, 1), max_workers=6).startswith(
        "實際：處理器 2 核（2 行程 × 1 緒")
    assert checked_compute("ism_search", ActualCompute("cpu", 1, 1), max_workers=6).startswith(
        "實際：處理器 1 核（1 行程 × 1 緒")
    for actual in (ActualCompute("cpu", 1, 2), ActualCompute("cpu", 3, 1)):
        with pytest.raises(ComputeSpecMismatch, match="2 行程 × 1 緒"):
            checked_compute("ism_search", actual, max_workers=2)


@pytest.mark.parametrize(("stage", "actual", "line"), [
    ("card", ActualCompute("gpu", 1, 1), "實際：顯卡 1 張"),
    ("card", ActualCompute("cpu", 6, 1, chosen_cpu=True), "實際：處理器 6 核（6 行程 × 1 緒；人選了退回處理器）"),
    ("card", ActualCompute("cpu", 1, 8, chosen_cpu=True), "實際：處理器 8 核（1 行程 × 8 緒；人選了退回處理器）"),
    ("cores", ActualCompute("cpu", 6, 1), "實際：處理器 6 核（6 行程 × 1 緒）"),
    ("cores", ActualCompute("cpu", 2, 1), "實際：處理器 2 核（2 行程 × 1 緒）"),
    ("pair", ActualCompute("gpu", 2, 1), "實際：顯卡，同時 2 個工作"),
    ("pair", ActualCompute("gpu", 1, 1), "實際：顯卡 1 張"),
])
def test_matching_layout_returns_the_line_for_progress_and_records(table: Path, stage: str, actual: ActualCompute,
                                                                   line: str) -> None:
    assert checked_compute(stage, actual, path=table) == line == actual_line(actual)


@pytest.mark.parametrize(("stage", "actual", "words"), [
    ("card", ActualCompute("cpu", 6, 1), "沒有人選退回處理器"),       # 默默退回處理器＝錯
    ("card", ActualCompute("cpu", 1, 1, chosen_cpu=True), "不准單核"),  # 選了退回也不准單核
    ("card", ActualCompute("cpu", 9, 1, chosen_cpu=True), "2 到 8 核"),
    ("card", ActualCompute("gpu", 2, 1), "一次只准一個工作"),
    ("pair", ActualCompute("gpu", 3, 1), "同時最多 2 個工作"),
    ("card_only", ActualCompute("cpu", 6, 1, chosen_cpu=True), "沒准這一段退回處理器"),
    ("cores", ActualCompute("cpu", 1, 1), "不准單核"),
    ("cores", ActualCompute("gpu", 1, 1), "實際卻在顯卡上跑"),
    ("missing", ActualCompute("gpu", 1, 1), "規定表裡沒有"),
])
def test_mismatch_stops_with_a_plain_reason(table: Path, stage: str, actual: ActualCompute, words: str) -> None:
    with pytest.raises(ComputeSpecMismatch, match=words):
        checked_compute(stage, actual, path=table)


@pytest.mark.parametrize("text", [
    TABLE.replace("cpu_cores = 6", "cpu_cores = 1"),                       # 處理器段單核
    TABLE.replace("downgrade_cpu_cores = 6", "downgrade_cpu_cores = 1"),   # 退回處理器單核
    TABLE.replace("downgrade_cpu_cores = 6", "downgrade_cpu_cores = 9"),   # 超過上限
    TABLE.replace('key = "cores"', 'key = "card"'),                        # 同一段兩次
    TABLE.replace("cpu_cores = 6\n", ""),                                  # 處理器段沒寫核數
    TABLE.replace("default_cpu_cores = 6", "default_cpu_cores = 9"),
    TABLE.replace("gpu_processes = 2", "gpu_processes = 0"),               # 顯卡同時零支
    TABLE.replace("cpu_cores = 6\n\n[[stage]]\nkey = \"pair\"", "cpu_cores = 6\ngpu_processes = 2\n\n[[stage]]\nkey = \"pair\""),  # 處理器段寫上卡支數
])
def test_bad_tables_are_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_compute_devices(path)


def test_stage_gpu_processes_reads_the_table(table: Path) -> None:
    assert stage_gpu_processes("pair", path=table) == 2 and stage_gpu_processes("card", path=table) == 1
    with pytest.raises(ComputeSpecMismatch, match="規定用處理器"):
        stage_gpu_processes("cores", path=table)


def test_product_table_lets_only_room_search_put_two_slices_on_the_card() -> None:
    """老闆 12-05 准（#1672）：只有找房型的低頻同時三支上卡；其他顯卡段照舊一次一個工作。"""
    spec = load_compute_devices()
    assert {item.key: item.card_processes for item in spec.stage if item.device == "gpu"
            and item.card_processes != 1} == {"room_search_fem": 3}


def test_stage_cpu_cores_reads_the_table(table: Path) -> None:
    assert stage_cpu_cores("card", path=table) == 6 and stage_cpu_cores("cores", path=table) == 6
    with pytest.raises(ComputeSpecMismatch, match="沒准它退回處理器"):
        stage_cpu_cores("card_only", path=table)


@pytest.mark.parametrize(("processes", "threads"), [(0, 1), (1, 0), (True, 1)])
def test_actual_needs_positive_counts(processes: int, threads: int) -> None:
    with pytest.raises(ValueError, match="正整數"):
        ActualCompute("cpu", processes, threads)


def test_allowed_cpu_cores_is_positive() -> None:
    assert compute_devices.allowed_cpu_cores() >= 1


@pytest.mark.parametrize(("device", "workers", "ok"), [("gpu", 1, True), ("cpu", 6, True), ("cpu", 1, False),
                                                       ("cpu", 9, False)])
def test_endpoint_check_uses_the_table(device: Literal["cpu", "gpu"], workers: int, ok: bool) -> None:
    if ok:
        assert cli.checked_endpoint_compute(device, workers).startswith("實際：")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    else:
        with pytest.raises(ComputeSpecMismatch):
            cli.checked_endpoint_compute(device, workers)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_single_core_endpoint_is_refused_before_any_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓網頁開的算終點選處理器時只開 1 個工人（修前整段一核）：比對在開子行程之前就停。"""
    from aosr.gradient import run

    monkeypatch.setattr(run, "read_project", lambda folder: None)

    def forbidden(*args: object, **kwargs: object) -> int:
        pytest.fail("比對沒過就不准開子行程")

    monkeypatch.setattr(cli, "_spawn_and_wait", forbidden)
    args = cli._parser().parse_args(["endpoint", str(tmp_path), "--device", "cpu", "--compute-check"])
    with pytest.raises(ComputeSpecMismatch, match="不准單核"):
        cli._endpoint(args)


def test_endpoint_reports_single_process_reflections_before_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    class SpawnReached(Exception):
        pass

    def intercept(*args: object, **kwargs: object) -> NoReturn:
        raise SpawnReached

    for name in THREAD_SETTINGS:
        monkeypatch.setenv(name, "2")
    monkeypatch.setattr(subprocess, "Popen", intercept)
    with pytest.raises(SpawnReached):
        cli._spawn_and_wait(tmp_path, "endpoint", 0, device="gpu")  # type: ignore[call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    layout = "實際：處理器 1 核（1 行程 × 1 緒）"
    assert capsys.readouterr().err.splitlines() == [f"算終點 ism_room_run {layout}", f"算終點 art_room_run {layout}"]


def forbid_child_spawn(*args: object, **kwargs: object) -> NoReturn:
    pytest.fail("反射核對未通過就不准開子行程")


def test_endpoint_stops_before_spawn_when_reflection_table_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    change_reflection_table(tmp_path / "compute_devices.toml", monkeypatch, "ism_room_run")
    monkeypatch.setattr(subprocess, "Popen", forbid_child_spawn)
    with pytest.raises(ComputeSpecMismatch, match="ism_room_run.*不准單核"):
        cli._spawn_and_wait(tmp_path, "endpoint", 0)  # type: ignore[call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_endpoint_checks_thread_count_in_child_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def wrong_threads(**kwargs: object) -> dict[str, str]:
        return dict.fromkeys(THREAD_SETTINGS, "2")

    for name in THREAD_SETTINGS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(runtime, "child_process_env", wrong_threads)
    monkeypatch.setattr(subprocess, "Popen", forbid_child_spawn)
    with pytest.raises(ComputeSpecMismatch, match="實際是 1 行程 × 2 緒"):
        cli._spawn_and_wait(tmp_path, "endpoint", 0)  # type: ignore[call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_gradient_web_cache_reaches_the_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class SpawnReached(Exception):
        pass

    cache = tmp_path / "compile"
    monkeypatch.setenv(CACHE_SETTINGS[0], str(cache))
    captured: list[dict[str, str]] = []

    def intercept(*args: object, env: dict[str, str], **kwargs: object) -> NoReturn:
        captured.append(env)
        raise SpawnReached

    monkeypatch.setattr(subprocess, "Popen", intercept)
    with pytest.raises(SpawnReached):
        cli._spawn_and_wait(tmp_path, "start", 0)  # type: ignore[call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert captured[0].get(CACHE_SETTINGS[0]) == str(cache)


def test_web_endpoint_arguments_follow_the_table(tmp_path: Path) -> None:
    """網頁開的算終點一定帶比對；人選處理器時照規定表開多核。"""
    from aosr.gui.gradient_jobs import endpoint_arguments

    assert endpoint_arguments(tmp_path, "gpu") == ["endpoint", str(tmp_path), "--device", "gpu", "--compute-check"]  # type: ignore[arg-type, call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert endpoint_arguments(tmp_path, "cpu") == ["endpoint", str(tmp_path), "--device", "cpu", "--compute-check",  # type: ignore[arg-type, call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                                                   "--workers", str(stage_cpu_cores("endpoint"))]
    args = cli._parser().parse_args(endpoint_arguments(tmp_path, "cpu"))  # type: ignore[arg-type, call-arg]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert cli.checked_endpoint_compute(args.device, args.workers).startswith("實際：處理器 6 核")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_search_check_on_cpu_reports_the_allowed_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compute_devices, "allowed_cpu_cores", lambda: 16)
    assert cli.checked_search_compute("cpu") == "實際：處理器 8 核（1 行程 × 8 緒；人選了退回處理器）"  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert cli.checked_search_compute("gpu") == "實際：顯卡 1 張"  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    monkeypatch.setattr(compute_devices, "allowed_cpu_cores", lambda: 1)
    with pytest.raises(ComputeSpecMismatch, match="不准單核"):
        cli.checked_search_compute("cpu")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def _start_arguments(tmp_path: Path, *extra: str) -> list[str]:
    return ["start", "--scheme", str(tmp_path / "s.json"), "--surrogate", str(tmp_path / "r.npz"), "--presets", ",".join(["none"] * 6),
            "--purpose", "mixing", "--root", str(tmp_path / "root"), *extra]


def test_start_check_stops_before_any_file_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓開跑比對被拿掉、或排在讀檔與組完整模型之後：處理器搜尋、准用只剩 1 核時一開始就停，方案檔與替身都還沒讀。"""
    monkeypatch.setattr(compute_devices, "allowed_cpu_cores", lambda: 1)

    def forbidden(*args: object, **kwargs: object) -> object:
        pytest.fail("比對沒過就不准讀方案檔與替身")

    monkeypatch.setattr(cli.StartInputs, "read", forbidden)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(ComputeSpecMismatch, match="第三階段搜材料.*不准單核"):
        cli._start(cli._parser().parse_args(_start_arguments(tmp_path, "--device", "cpu", "--compute-check")))


def test_single_worker_fixed_check_on_cpu_stops_before_any_file_is_read(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """抓准用清單有固定材料、選處理器卻只開 1 個完整解工人（命令列預設）：搜尋那一段合格，固定材料核對那一段在讀檔前就停。"""
    monkeypatch.setattr(compute_devices, "allowed_cpu_cores", lambda: 8)

    def forbidden(*args: object, **kwargs: object) -> object:
        pytest.fail("比對沒過就不准讀方案檔與替身")

    monkeypatch.setattr(cli.StartInputs, "read", forbidden)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    args = cli._parser().parse_args(_start_arguments(tmp_path, "--device", "cpu", "--allowed", "x0=fixed:a",
                                                     "--compute-check"))
    with pytest.raises(ComputeSpecMismatch, match="開跑前固定材料核對.*不准單核"):
        cli._start(args)
    assert cli.checked_fixed_compute("cpu", 4).startswith("實際：處理器 4 核")  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(ComputeSpecMismatch, match="不准單核"):
        cli.checked_fixed_compute("cpu", 1)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_resume_check_stops_before_the_lock_and_any_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓網頁開的接續沒帶比對：處理器接續、准用只剩 1 核，在拿鎖與開子行程之前就停。"""
    from types import SimpleNamespace

    from aosr.gradient import run

    monkeypatch.setattr(run, "read_project", lambda folder: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(compute_devices, "allowed_cpu_cores", lambda: 1)

    def forbidden(*args: object, **kwargs: object) -> object:
        pytest.fail("比對沒過就不准拿鎖")

    monkeypatch.setattr(cli, "_locked", forbidden)
    with pytest.raises(ComputeSpecMismatch, match="不准單核"):
        cli._resume(cli._parser().parse_args(["resume", str(tmp_path), "--compute-check"]))


def test_fixed_check_on_gpu_tries_the_card_and_uses_one_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """開跑前固定材料核對跟搜尋同一個裝置：顯卡先試解、1 個工人、完整解交顯卡；顯卡用不了就停，不退回處理器。"""
    from aosr.gradient import fixed_candidates, surrogate_coverage

    seen: dict[str, object] = {}
    monkeypatch.setattr(surrogate_build, "resolved_device",
                        lambda requested, workers, free: seen.setdefault("tried", (requested, workers)) and ("gpu", ""))
    monkeypatch.setattr(surrogate_coverage, "read_coverage", lambda path, *, model=None: None)

    def check(*args: object, **kwargs: object) -> tuple[()]:
        seen.update(device=kwargs.get("device"), workers=kwargs.get("workers"))
        return ()

    monkeypatch.setattr(fixed_candidates, "check_fixed_candidates", check)
    monkeypatch.setattr(fixed_candidates, "table_range_notes", lambda *args: ())
    _call_fixed_checks(monkeypatch, device="gpu", workers=4)
    assert seen == {"tried": ("gpu", 1), "device": "gpu", "workers": 1}

    def broken(requested: str, workers: int, free: int) -> tuple[str, str]:
        raise RuntimeError("--device gpu 用不了：沒裝顯卡選用依賴")

    monkeypatch.setattr(surrogate_build, "resolved_device", broken)
    seen.clear()
    with pytest.raises(RuntimeError, match="用不了"):
        _call_fixed_checks(monkeypatch, device="gpu", workers=4)
    assert "device" not in seen


def _call_fixed_checks(monkeypatch: pytest.MonkeyPatch, *, device: Literal["cpu", "gpu"], workers: int) -> None:
    from types import SimpleNamespace
    from typing import cast

    from aosr.gradient import fixed_surfaces
    from aosr.physics.fem_reduced import FullOperators, ReducedModel
    from aosr.reporting.scheme import Scheme

    monkeypatch.setattr(fixed_surfaces, "fixed_targets_of", lambda allowed: ("fixed:a",))
    monkeypatch.setattr(fixed_surfaces, "ranged_starts", lambda designs, ranges: ())
    model = cast(ReducedModel, SimpleNamespace(frequencies_hz=(20.0,)))
    scheme = cast(Scheme, SimpleNamespace(scene=SimpleNamespace(density_kg_m3=1.2, sound_speed_m_s=343.0)))
    cli._fixed_candidate_checks(model, cast(FullOperators, object()), (), {}, (), scheme, workers, Path("rom.npz"),  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                                configuration={}, carryover=True, device=device, compute_check=True)

