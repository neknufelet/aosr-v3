"""#1639 低頻有限元素的顯卡路線：雲端沒有顯卡，顯卡分解器用真算 complex64 的替身（_full_gpu_fake）。

守的事：顯卡那一路修正到既有殘差上限、plan 只一次、非零位置變了就停；顯卡不能用一律報錯、不改用處理器；
沒設裝置照舊單緒處理器；分片記裝置、混用就停；搜尋父行程照裝置排分片並把裝置交給每支子行程。
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr import runtime
from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.geometry.room_shell import RoomShell
from aosr.geometry.room_shell_mesh import generate_room_shell_mesh
from aosr.physics import fem_helmholtz as fem
from aosr.physics import fem_sweep
from aosr.physics import fem_sweep_systems as sweep_systems
from aosr.physics.fem_shell import ShellOperators, assemble_shell_operators, solve_shell_responses, solve_shell_responses_many
from aosr.physics.fem_sweep import FemDeviceUnavailable, GpuSweep, relative_residual
from aosr.runtime import FEM_CPU_CORES_VAR, FEM_DEVICE_VAR, FemCompute
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._full_gpu_fake import SingleFactor
from tests.engine._precision_contracts import MUTANT_MARGIN, contract_value
from tests.engine.test_fem_shell import LENGTHS, WELD_M, box
from tests.engine.test_three_lane_reports_batch import (
    DENSITY, FEM_RECEIVERS, FEM_SOURCES, SOUND_SPEED, WALLS,
    operators as operators,
)

LIMIT = load_reduced_model_settings(config_path("fem_reduced.toml")).full_solve_max_relative_residual
TARGET = contract_value("fem_gpu_refinement_target")
FREQUENCIES = (40.0, 80.0, 160.0)

# 掃描迴圈兩支：原本的 fem_helmholtz 與照抄、只換組矩陣的 fem_sweep_systems（#1672）。
SWEEPS = ("fem_helmholtz", "fem_sweep_systems")


def _factories() -> tuple[list[SingleFactor], Callable[[csr_matrix[np.complex64], NDArray[np.complex64]], SingleFactor]]:
    made: list[SingleFactor] = []

    def factory(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        made.append(SingleFactor(a, b))
        return made[-1]

    return made, factory


def _use_gpu(monkeypatch: pytest.MonkeyPatch, factory: Callable[..., object] | None) -> None:
    """把這個行程的裝置換成顯卡、登記替身分解器；不碰真的環境變數。"""
    monkeypatch.setattr(runtime, "fem_compute", lambda **_: FemCompute("gpu", 6))
    monkeypatch.setattr(fem_sweep._GpuFactory, "factory", factory)
    monkeypatch.setattr(fem_sweep._GpuFactory, "max_relative_residual", LIMIT)
    monkeypatch.setattr(fem_sweep._GpuFactory, "refinement_target", TARGET)


# ---- 裝置設定 ----

def test_fem_compute_reads_both_cells_or_none() -> None:
    assert runtime.fem_compute(env={}) == FemCompute("cpu", 1, explicit=False)
    assert runtime.fem_compute(env={FEM_DEVICE_VAR: "gpu", FEM_CPU_CORES_VAR: "6"}) == FemCompute("gpu", 6)
    assert runtime.fem_compute(env={FEM_DEVICE_VAR: "cpu", FEM_CPU_CORES_VAR: "8"}) == FemCompute("cpu", 8)
    for bad in ({FEM_DEVICE_VAR: "gpu"}, {FEM_CPU_CORES_VAR: "6"}, {FEM_DEVICE_VAR: "cuda", FEM_CPU_CORES_VAR: "6"},
                {FEM_DEVICE_VAR: "cpu", FEM_CPU_CORES_VAR: "six"}, {FEM_DEVICE_VAR: "cpu", FEM_CPU_CORES_VAR: "0"}):
        with pytest.raises(ValueError):
            runtime.fem_compute(env=bad)


def test_child_env_carries_device_only_when_the_parent_says_so() -> None:
    inherited = {"PATH": "/bin", FEM_DEVICE_VAR: "gpu", FEM_CPU_CORES_VAR: "6"}
    silent = forward_cpu_pins(runtime.child_process_env(threads=1, env=inherited))
    # 父行程自己的那兩格不會悄悄傳下去：要交就明寫 fem=。
    assert FEM_DEVICE_VAR not in silent and FEM_CPU_CORES_VAR not in silent
    told = forward_cpu_pins(runtime.child_process_env(threads=1, env=inherited, fem=FemCompute("cpu", 6)))
    assert (told[FEM_DEVICE_VAR], told[FEM_CPU_CORES_VAR], told["MKL_NUM_THREADS"]) == ("cpu", "6", "1")


# ---- 顯卡求解器本身 ----

def _small_system() -> tuple[csr_matrix[np.complex128], list[NDArray[np.complex128]]]:
    # float32 看不見 1e-8 的差：單精度直出的殘差一定超過上限，要靠修正。兩個右側量級不同。
    system = csr_matrix(np.diag(np.array([1 + 1e-8, 2 + 3e-8, 3 + 2e-8], dtype=np.complex128)))
    loads = [np.array([1, 2, 3], dtype=np.complex128), np.array([3, 1, 2], dtype=np.complex128) * 1e-4]
    return system, loads


def test_gpu_sweep_refines_every_column_to_the_existing_limit() -> None:
    made, factory = _factories()
    sweep = GpuSweep(max_relative_residual=LIMIT, factor_factory=factory)
    system, loads = _small_system()
    try:
        for frequency in (40.0, 63.0):
            solutions = sweep.solve(system, loads, frequency)
            for load, solution in zip(loads, solutions, strict=True):
                assert solution.dtype == np.complex128 and solution.shape == load.shape
                assert relative_residual(system, solution, load) <= LIMIT
        assert len(made) == 1 and made[0].plans == 1 and made[0].factorizations == 2
        assert all(steps > 0 for steps in sweep.refinement_steps)
    finally:
        sweep.close()
    assert made[0].freed


def test_gpu_sweep_refuses_a_changed_pattern() -> None:
    _, factory = _factories()
    sweep = GpuSweep(max_relative_residual=LIMIT, factor_factory=factory)
    system, loads = _small_system()
    try:
        sweep.solve(system, loads, 40.0)
        moved = csr_matrix(system.toarray() + np.eye(3, k=1))
        with pytest.raises(ValueError, match="非零位置"):
            sweep.solve(moved, loads, 63.0)
    finally:
        sweep.close()


class _NanFactor(SingleFactor):
    def solve(self) -> NDArray[np.complex64]:
        return np.full_like(super().solve(), np.nan)


class _StuckFactor(SingleFactor):
    """每次都回同一個錯的解：修正不會前進，修滿上限步數就要報錯。"""

    def solve(self) -> NDArray[np.complex64]:
        return np.zeros_like(super().solve())


@pytest.mark.parametrize("factor", [_NanFactor, _StuckFactor])
def test_gpu_sweep_fails_instead_of_returning_a_bad_answer(factor: type[SingleFactor]) -> None:
    sweep = GpuSweep(max_relative_residual=LIMIT, factor_factory=factor)
    system, loads = _small_system()
    try:
        with pytest.raises(RuntimeError, match="完整解殘差失常"):
            sweep.solve(system, loads, 40.0)
    finally:
        sweep.close()


@pytest.mark.parametrize("sweep", SWEEPS)
def test_gpu_unavailable_is_an_error_not_a_cpu_fallback(operators: fem.P2Operators,
                                                       monkeypatch: pytest.MonkeyPatch, sweep: str) -> None:
    """顯卡建不起來（驅動、套件、記憶體）與沒登記分解器都報 FemDeviceUnavailable；處理器那一支一次都不准碰。"""
    def broken(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        raise OSError("libcudss.so: cannot open shared object file")

    runtime.preload_mkl()
    from pydiso import mkl_solver

    def no_cpu(*args: object, **kwargs: object) -> None:
        raise AssertionError("選了顯卡卻用了處理器")

    monkeypatch.setattr(mkl_solver, "MKLPardisoSolver", no_cpu)
    for factory in (broken, None):
        _use_gpu(monkeypatch, factory)
        with pytest.raises(FemDeviceUnavailable, match="顯卡不能用"):
            _responses(operators, sweep)


# ---- 四條迴圈接上顯卡路線 ----

def _responses(ops: fem.P2Operators, sweep: str) -> dict[tuple[str, str], NDArray[np.complex128]]:
    """照抄的那一支（#1672 起找房型與自訂房間的分片走它）與原本那一支都考。"""
    solve = fem.solve_frequency_responses_many if sweep == "fem_helmholtz" else sweep_systems.solve_frequency_responses_many
    return solve(
        ops, right_hand_sides={name: fem.point_source_load(ops, point) for name, point in FEM_SOURCES.items()},
        receivers=FEM_RECEIVERS, frequencies_hz=FREQUENCIES, wall_impedances=WALLS,
        density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED)


@pytest.mark.parametrize("sweep", SWEEPS)
def test_helmholtz_gpu_route_matches_the_cpu_answer(operators: fem.P2Operators,
                                                    monkeypatch: pytest.MonkeyPatch, sweep: str) -> None:
    cpu = _responses(operators, sweep)
    made, factory = _factories()
    _use_gpu(monkeypatch, factory)
    gpu = _responses(operators, sweep)
    assert set(gpu) == set(cpu)
    for pair, values in cpu.items():
        # 兩邊都把殘差修到同一個上限以下：聲壓差只剩那個量級（乘上條件數），比聽得出的差小好幾個數量級。
        np.testing.assert_allclose(gpu[pair], values, rtol=1e-6)
    assert len(made) == 1 and made[0].plans == 1 and made[0].factorizations == len(FREQUENCIES)
    assert made[0].freed


def _shell_ops() -> ShellOperators:
    from aosr.config.physics_constants import load_physics_constants
    air = load_physics_constants(config_path("physics_constants.toml"))
    mesh = generate_room_shell_mesh(RoomShell("m", box(0, 0, 0, *LENGTHS, "Wall", inward=True), (), (), ()),
                                    weld_m=WELD_M, max_frequency_hz=60.0, elements_per_wavelength=6,
                                    sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    return assemble_shell_operators(mesh)


def test_shell_gpu_routes_match_the_cpu_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    operators = _shell_ops()
    walls = {"Wall": 4.0 * SOUND_SPEED * DENSITY}
    frequencies = [25.0, 47.0]
    sources = {"a": (1.1, 0.9, 1.2), "b": (2.0, 1.5, 1.0)}
    receivers = {"r": (3.7, 2.6, 1.4)}

    def both() -> tuple[NDArray[np.complex128], dict[tuple[str, str], tuple[complex, ...]]]:
        single = solve_shell_responses(operators, layer_impedances=walls, source=sources["a"],
                                       receivers=[receivers["r"]], frequencies_hz=frequencies,
                                       density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED)
        many = solve_shell_responses_many(operators, layer_impedances=walls, sources=sources, receivers=receivers,
                                          frequencies_hz=frequencies, density_kg_m3=DENSITY,
                                          sound_speed_m_s=SOUND_SPEED)
        return single, many

    cpu_single, cpu_many = both()
    made, factory = _factories()
    _use_gpu(monkeypatch, factory)
    gpu_single, gpu_many = both()
    np.testing.assert_allclose(gpu_single, cpu_single, rtol=1e-6)
    for pair, values in cpu_many.items():
        np.testing.assert_allclose(gpu_many[pair], values, rtol=1e-6)
    assert len(made) == 2 and all(item.plans == 1 and item.freed for item in made)


# ---- 分片記裝置、不混用 ----

def test_shards_record_the_device_and_refuse_to_mix(monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.reporting import fem_slices

    def shard(device: str | None) -> fem_slices.FemShard:
        return fem_slices.FemShard.model_construct(device=device)

    assert fem_slices.shard_device([shard(None), shard("cpu")]) == "cpu"
    assert fem_slices.shard_device([shard("gpu"), shard("gpu")]) == "gpu"
    for mixed in ([shard("gpu"), shard("cpu")], [shard("gpu"), shard(None)]):
        with pytest.raises(ValueError, match="混用"):
            fem_slices.shard_device(mixed)


# ---- 搜尋父行程照裝置排分片 ----

@pytest.mark.parametrize(("fem_compute", "slices", "child"), [
    (FemCompute("gpu", 6), 1, ("gpu", "6")),
    (FemCompute("cpu", 3), 3, ("cpu", "1")),
])
def test_search_parent_lays_out_slices_by_device(tmp_path: Path, fem_compute: FemCompute, slices: int,
                                                 child: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    from tests.engine.test_search_worker import setup_worker
    from tests.engine.test_search_worker_fem import slice_events

    worker, jobs = setup_worker(tmp_path, {}, (0, 1))
    worker.fem = fem_compute
    list(worker(jobs, 6))
    records = slice_events(tmp_path)
    assert len(records) == slices and {row["slices"] for row in records} == {slices}
    for row in records:
        assert (row["env"][FEM_DEVICE_VAR], row["env"][FEM_CPU_CORES_VAR]) == child
        assert row["env"]["OMP_NUM_THREADS"] == "1"
        assert row["gpu_slots"] == 1  # 找擺位那一段一個位子，命令列不寫（跟以前一樣）
    # 同時活著的分片不超過裝置允許的支數（顯卡一支、處理器照核心數）。
    spans = sorted((row["start"], row.get("end", row["start"])) for row in records)
    for index, (start, _end) in enumerate(spans):
        alive = sum(1 for other_start, other_end in spans if other_start <= start < other_end)
        assert alive <= (1 if fem_compute.device == "gpu" else fem_compute.cpu_cores), index
    line = capsys.readouterr().err
    assert ("顯卡 1 張" if fem_compute.device == "gpu" else f"處理器 {slices} 核") in line


def test_room_search_runs_as_many_gpu_slices_at_once_as_the_table_allows(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """#1672（老闆 12-05 准）：找房型那一段照規定表准幾支上卡就同時開幾片。正式是三支；這裡把那一格換成兩支、給三組場景，
    看得出上限：同時活著的最多兩片、真的有兩片一起跑，子行程拿到位子數。找擺位那一段沒寫，照舊一次一片（上面那一題）。"""
    from aosr.config.compute_devices import stage_gpu_processes
    from tests.engine.test_search_worker import setup_worker
    from tests.engine.test_search_worker_fem import slice_events

    assert stage_gpu_processes("room_search_fem") == 3 and stage_gpu_processes("placement_search_fem") == 1
    worker, jobs = setup_worker(tmp_path, {"slice-0": {"sleep": 0.4}}, (0, 1, 2))
    jobs = tuple(replace(job, scheme=job.scheme.model_copy(update={
        "scene": job.scheme.scene.model_copy(update={"low_frequency_axis": axis})}))
        for job, axis in zip(jobs, (LowFrequencyAxis.SEARCH, LowFrequencyAxis.SEARCH_48,
                                    LowFrequencyAxis.VERIFICATION), strict=True))
    worker.fem, worker.fem_stage = FemCompute("gpu", 6), "room_search_fem"
    monkeypatch.setattr(worker, "_card_processes", lambda: 2)  # 規定表那一格換成兩支，三組場景才看得出上限
    list(worker(jobs, 6))
    records = slice_events(tmp_path)
    assert len(records) == 3 and all(row["gpu_slots"] == 2 for row in records)
    spans = sorted((row["start"], row["end"]) for row in records)
    alive = [sum(1 for begin, end in spans if begin <= start < end) for start, _ in spans]
    assert max(alive) == 2, alive


def test_gpu_slots_give_each_process_its_own_card_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """每支行程佔一個位子、顯卡鎖用那個位子的檔；第 0 個位子跟只有一個位子的入口同一個鎖檔（檔名帶實體卡，#2208），位子全滿就排第 0 個。"""
    import fcntl

    from aosr.reporting import fem_devices

    card = "GPU-simulated"
    base = f"aosr-fem-gpu-{os.getuid()}-{card}"
    monkeypatch.setattr(fem_devices, "_RESERVED", [])
    assert fem_devices.gpu_lock_path(card=card, directory=tmp_path) == tmp_path / f"{base}.lock"
    assert fem_devices._RESERVED == []  # 只有一個位子就不佔
    others = []
    for slot in (0, 1):  # 別支行程先佔走的位子（同一行程另開一份也互斥）
        handle = (tmp_path / f"{base}.slot{slot}").open("a", encoding="utf-8")
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        others.append(handle)
        expected = tmp_path / (f"{base}-1.lock" if slot == 0 else f"{base}.lock")
        monkeypatch.setattr(fem_devices, "_RESERVED", [])
        assert fem_devices.gpu_lock_path(slots=2, card=card, directory=tmp_path) == expected
        if slot == 0:
            assert fem_devices.gpu_lock_path(slots=2, card=card, directory=tmp_path) == expected  # 同一支行程只挑一次
            fem_devices._RESERVED[0][0].close()
    for handle in others:
        handle.close()
    monkeypatch.setattr(fem_devices, "_RESERVED", [])
    with pytest.raises(ValueError, match="顯卡位子數至少一個"):
        fem_devices.gpu_lock_path(slots=0, card=card, directory=tmp_path)


def test_search_parent_refuses_a_one_core_layout(tmp_path: Path) -> None:
    """選處理器卻只給一核：開分片之前規定表就擋下（不准單核），一支分片都不開。"""
    from aosr.config.compute_devices import ComputeSpecMismatch
    from tests.engine.test_search_worker import setup_worker
    from tests.engine.test_search_worker_fem import slice_events

    worker, jobs = setup_worker(tmp_path, {}, (0,))
    worker.fem = FemCompute("cpu", 1)
    with pytest.raises(ComputeSpecMismatch, match="不准單核"):
        list(worker(jobs, 6))
    assert slice_events(tmp_path) == []


def test_search_cli_and_modal_children_get_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """搜尋行程從環境拿到裝置才交給分片；模態子行程一律處理器、核心數照搜尋行程那一格；沒寫的照舊不寫。"""
    from aosr.search import cli, modal_attach

    from aosr.reporting.fem_devices import fem_cores

    legacy = FemCompute("cpu", 1, explicit=False)
    monkeypatch.setattr(runtime, "fem_compute", lambda **_: legacy)
    monkeypatch.setattr(modal_attach, "fem_compute", lambda **_: legacy)
    assert cli._fem("room_search_fem") is None and modal_attach.modal_compute() is None
    monkeypatch.setattr(runtime, "fem_compute", lambda **_: FemCompute("gpu", 3))
    monkeypatch.setattr(modal_attach, "fem_compute", lambda **_: FemCompute("gpu", 3))
    # 核心數不照環境那一格，照規定表那一段。
    assert cli._fem("room_search_fem") == FemCompute("gpu", fem_cores("room_search_fem"))
    assert modal_attach.modal_compute() == FemCompute("cpu", fem_cores("modal_check"))


# ---- 命令列：顯卡不能用照實報錯、不寫分片 ----

def test_fem_slice_reports_gpu_unavailable_and_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    from aosr.physics import gpu_factor
    from aosr.reporting import scheme_cli
    from tests.engine import _fem_shared_cases as cases

    def no_device(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        raise RuntimeError("CUDA driver: no CUDA-capable device is detected")

    monkeypatch.setattr(runtime, "fem_compute", lambda **_: FemCompute("gpu", 6))
    monkeypatch.setattr(gpu_factor, "nvmath_factor", no_device)
    from aosr.reporting import fem_devices
    monkeypatch.setattr(fem_devices, "gpu_lock_path", lambda slots: tmp_path / "gpu.lock")  # 不碰這台機器真的顯卡鎖
    monkeypatch.setattr(fem_sweep._GpuFactory, "factory", None)
    monkeypatch.setattr(fem_sweep._GpuFactory, "max_relative_residual", None)
    monkeypatch.setattr(fem_sweep._GpuFactory, "refinement_target", None)
    scheme = tmp_path / "trial.json"
    scheme.write_text(cases.small_scheme("trial").model_dump_json(), encoding="utf-8")
    out = tmp_path / "part.json"
    code = scheme_cli.main(["fem-slice", str(scheme), "--slice", "0", "--slices", "1", "--out", str(out),
                            "--capabilities", str(config_path("capabilities.toml")), "--engine-commit", "test"])
    assert code == 1 and not out.exists()
    error = capsys.readouterr().err
    assert "顯卡不能用" in error and "no CUDA-capable device" in error and "處理器" in error


def test_fem_slice_records_the_device_only_when_the_parent_wrote_it(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """父行程寫了裝置，分片記下來；沒寫（考卷、手動命令列）分片不多一格，舊分片逐字不變。"""
    from aosr.reporting import scheme_cli
    from tests.engine import _fem_cli_cases

    paths, common = _fem_cli_cases.prepare(tmp_path, monkeypatch)
    legacy, told = tmp_path / "legacy.json", tmp_path / "told.json"
    assert scheme_cli.main(_fem_cli_cases.slice_args(paths, common, legacy, 0, 1)) == 0
    monkeypatch.setattr(runtime, "fem_compute", lambda **_: FemCompute("cpu", 6))
    assert scheme_cli.main(_fem_cli_cases.slice_args(paths, common, told, 0, 1)) == 0
    assert "device" not in json.loads(legacy.read_text(encoding="utf-8"))["shard"]
    assert json.loads(told.read_text(encoding="utf-8"))["shard"]["device"] == "cpu"


# ---- 第一輪審查（Codex，#1645）補的三題 ----

def test_gpu_sweeps_take_turns_on_the_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查高 1：同一台機器上好幾支行程都選顯卡（例如算這間房同時開原牆基準），卡上同時只准一支在算。

    鎖住的是「拿到顯卡分解器到收掉」那一段；第二支照順序等，不是失敗、也不是換處理器。
    """
    import fcntl

    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(fem_sweep._GpuFactory, "lock_path", lock)
    _, factory = _factories()
    sweep = GpuSweep(max_relative_residual=LIMIT, factor_factory=factory)
    system, loads = _small_system()
    sweep.solve(system, loads, 40.0)
    with lock.open("a", encoding="utf-8") as other:
        with pytest.raises(BlockingIOError):
            fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        sweep.close()
        fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


class _OutOfMemory(SingleFactor):
    def factorize(self) -> None:
        raise MemoryError("cuDSS: out of device memory")


def test_gpu_failure_after_plan_is_not_swallowed_as_a_drawing_failure() -> None:
    """審查中 2：分解器建好之後才失敗（顯存不夠、驅動錯）也要報「顯卡」錯，不能是 MemoryError／ValueError／OSError：
    算這間房存圖那條會把那三種當成「聲壓場沒算成」吞掉、改走一般算法，顯卡的錯就被藏起來了。"""
    sweep = GpuSweep(max_relative_residual=LIMIT, factor_factory=_OutOfMemory)
    system, loads = _small_system()
    try:
        with pytest.raises(FemDeviceUnavailable, match="out of device memory"):
            sweep.solve(system, loads, 40.0)
    finally:
        sweep.close()


def test_gpu_shards_from_another_residual_limit_are_refused() -> None:
    """審查中 3：顯卡分片記下當時的收解上限；上限改了，舊的顯卡分片不准再拿來拼（處理器分片沒有這一格，不管）。"""
    from aosr.reporting.fem_slices import FemShard, check_gpu_limit

    def shard(device: str, limit: float | None, target: float | None) -> FemShard:
        return FemShard.model_construct(device=device, gpu_residual_limit_hex=None if limit is None else limit.hex(),
                                        gpu_refinement_target_hex=None if target is None else target.hex())

    fresh = shard("gpu", LIMIT, TARGET)
    check_gpu_limit([fresh, shard("cpu", None, None)], LIMIT, TARGET)
    for stale in (shard("gpu", LIMIT * 10, TARGET), shard("gpu", LIMIT, TARGET * 10), shard("gpu", None, None)):
        with pytest.raises(ValueError, match="收解上限或修正目標"):
            check_gpu_limit([fresh, stale], LIMIT, TARGET)


# ---- 第二輪審查（agy，物理角度）補的一題 ----

class _FlatFactor(SingleFactor):
    """單一右側時回一維 (N,)：別家分解器可能這樣回；修正那一步不准把 (N, 1) 跟 (N,) 廣播成 (N, N)。"""

    def solve(self) -> NDArray[np.complex64]:
        return super().solve().reshape(-1)


def test_refinement_keeps_the_solution_shape_for_a_single_right_hand_side() -> None:
    sweep = GpuSweep(max_relative_residual=LIMIT, factor_factory=_FlatFactor)
    system, loads = _small_system()
    try:
        [solution] = sweep.solve(system, loads[:1], 40.0)
        assert solution.shape == loads[0].shape
        assert relative_residual(system, solution, loads[0]) <= LIMIT
        assert sweep.refinement_steps[0] > 0
    finally:
        sweep.close()


# ---- 修正目標（精度契約 fem_gpu_refinement_target，低頻有限元素那把 FEniCS 尺定的）----

class _ExactTwo:
    """系統是 2·I：每次修正都解得精確（單精度也精確），修一步殘差就掉到捨入等級。"""

    b: NDArray[np.complex64] | None = None

    def plan(self) -> None: ...
    def factorize(self) -> None: ...
    def free(self) -> None: ...

    def reset_operands(self, *, a: csr_matrix[np.complex64] | None = None,
                       b: NDArray[np.complex64] | None = None) -> None:
        self.b = b

    def solve(self) -> NDArray[np.complex64]:
        assert self.b is not None
        return np.asarray(self.b / 2, dtype=np.complex64)


SYSTEM_2I = csr_matrix(np.eye(4, dtype=np.complex128) * 2.0)
LOAD_2I = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.complex128)


class _StuckTwo(_ExactTwo):
    """修正量永遠是零：殘差停在起點那個值，看修正迴圈在第幾步收（或修滿才收）。"""

    def solve(self) -> NDArray[np.complex64]:
        return np.zeros((4, 1), dtype=np.complex64)


def _steps_at(epsilon: float, target: float | None = TARGET) -> int:
    """雙精度的起點解跟精確解差 ε（相對殘差正好是 ε、修正不動它），看修正迴圈修幾步才收。"""
    from aosr.physics.fem_sweep import refine_to_limit

    start = LOAD_2I / 2 * (1.0 - epsilon)
    assert relative_residual(SYSTEM_2I, start[:, 0], LOAD_2I[:, 0]) == pytest.approx(epsilon, rel=1e-3)
    _, steps = refine_to_limit(SYSTEM_2I, LOAD_2I, start, _StuckTwo(), limit=LIMIT, target=target,
                               frequency_hz=40.0, names=["左"])
    return steps


def test_refinement_target_mutant_beyond_tolerance_is_red() -> None:
    """殘差在目標內推 δ：修完第一步就收（第 0 步的單精度解再好也不收，3c 1）；目標外推 δ：不收，修滿上限步數
    才照收解上限收（不能拿收解上限 1e-9 就提早收）。"""
    from aosr.physics.fem_sweep import MAX_REFINEMENT_STEPS

    assert _steps_at((1.0 - MUTANT_MARGIN) * TARGET) == 1
    assert _steps_at((1.0 + MUTANT_MARGIN) * TARGET) == MAX_REFINEMENT_STEPS
    # 收解上限與目標之間的殘差：沒有目標（建替身那一路）第一步就收，有目標就修滿。
    assert TARGET < LIMIT and _steps_at(LIMIT / 2, target=None) == 1 and _steps_at(LIMIT / 2) == MAX_REFINEMENT_STEPS


def test_exact_start_still_refines_once_and_does_not_divide_by_zero() -> None:
    """起點已是精確解（殘差剛好是零）：照樣要走一步才收，而且那一步不除以零（主線 #1648 的兩條，共用迴圈也守）。"""
    from aosr.physics.fem_sweep import refine_to_limit

    exact = LOAD_2I / 2
    solution, steps = refine_to_limit(SYSTEM_2I, LOAD_2I, exact, _StuckTwo(), limit=LIMIT, target=TARGET,
                                      frequency_hz=40.0, names=["左"])
    assert steps == 1 and np.array_equal(solution, exact)


def test_refinement_accepts_at_the_fail_limit_only_after_the_last_step() -> None:
    """修滿上限步數還沒到目標、但每一欄都不超過收解上限：照收（記修滿的步數）；超過就報錯。"""
    from aosr.physics.fem_sweep import MAX_REFINEMENT_STEPS, refine_to_limit

    class _Stuck(_ExactTwo):
        """修正量永遠是零：殘差停在一開始那個值。"""

        def solve(self) -> NDArray[np.complex64]:
            return np.zeros((4, 1), dtype=np.complex64)

    within = LOAD_2I / 2 * (1.0 - LIMIT / 2)
    solution, steps = refine_to_limit(SYSTEM_2I, LOAD_2I, within, _Stuck(), limit=LIMIT, target=TARGET,
                                      frequency_hz=40.0, names=["左"])
    assert steps == MAX_REFINEMENT_STEPS and np.array_equal(solution, within)
    with pytest.raises(RuntimeError, match="完整解殘差失常"):
        refine_to_limit(SYSTEM_2I, LOAD_2I, LOAD_2I / 2 * (1.0 - 2 * LIMIT), _Stuck(), limit=LIMIT, target=TARGET,
                        frequency_hz=40.0, names=["左"])


def test_points_accepted_only_at_the_fail_limit_are_counted_and_said(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """修滿步數只到收解上限、沒到修正目標：照收，但頻點要記下來、寫到 stderr（協調者 12-04：不准默默收）。"""
    from aosr.physics.fem_sweep import MAX_REFINEMENT_STEPS, take_short_of_target

    def stuck_at_limit(system: csr_matrix[np.complex128], loads: NDArray[np.complex128],
                       solution: NDArray[np.complex128], factor: object, **_: object
                       ) -> tuple[NDArray[np.complex128], int]:
        return loads / 2 * (1.0 - LIMIT / 4), MAX_REFINEMENT_STEPS

    monkeypatch.setattr(fem_sweep, "refine_to_limit", stuck_at_limit)
    take_short_of_target()
    def factory(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> _ExactTwo:
        made = _ExactTwo()
        made.reset_operands(b=b)
        return made

    sweep = GpuSweep(max_relative_residual=LIMIT, refinement_target=TARGET, factor_factory=factory)
    try:
        sweep.solve(SYSTEM_2I, [LOAD_2I[:, 0]], 63.5)
    finally:
        sweep.close()
    assert sweep.short_of_target == [63.5]
    assert take_short_of_target() == (63.5,) and take_short_of_target() == ()
    assert "1 個頻點" in capsys.readouterr().err
