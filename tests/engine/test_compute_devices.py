"""各段計算用什麼跑的規定表與開跑比對（老闆 12-04：先寫規定、開跑比實際、不合就停下報錯、不准單核）。

考卷不碰真的顯卡與環境：規定表用 tmp 檔或正式檔唯讀，顯卡的樣子全換成假的。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.config import compute_devices
from aosr.config.compute_devices import (
    ActualCompute, ComputeSpecMismatch, actual_line, checked_compute, load_compute_devices, stage_cpu_cores,
    stage_gpu_processes,
)
pass

FEM_STAGES = ("room_search_fem", "placement_search_fem", "room_run_fem", "room_model_fem")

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
    assert {item.key for item in spec.stage} == {*FEM_STAGES, "modal_check", "gradient_search", "endpoint", *reflections}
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
