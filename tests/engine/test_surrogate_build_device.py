"""#1591：建替身、固定材料核對與留出驗證的完整解可選顯卡；雲端不需顯卡或 nvmath（假分解器真算 complex64）。"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.gradient import surrogate_build
from aosr.gradient.fixed_candidates import judge_candidates
from aosr.gradient.run import holdout_rulers
from aosr.physics import fem_full_gpu, fem_reduced_check
from aosr.physics import fem_reduced_build as builder
from aosr.physics.fem_reduced import FullOperators, FullSolver, ReducedModel
from aosr.physics.fem_reduced_check import validate_reduced
from tests.engine._full_gpu_fake import SingleFactor
from tests.engine._parallel_full_solves_probe import AXIS, SETTINGS, WALLS, _operators


@pytest.fixture(scope="module")
def operators() -> FullOperators:
    return _operators()


@pytest.fixture
def factors(monkeypatch: pytest.MonkeyPatch) -> list[SingleFactor]:
    """把 nvmath 換成假分解器並記下每一個；顯卡路一定經過這裡，CPU 路一次都不准用。"""
    made: list[SingleFactor] = []

    def factory(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        factor = SingleFactor(a, b)
        made.append(factor)
        return factor

    monkeypatch.setattr(fem_full_gpu, "nvmath_factor", factory)
    return made


def _build(operators: FullOperators, device: Literal["cpu", "gpu"]) -> ReducedModel:
    return builder.build_reduced_model(operators, AXIS, WALLS[:2], settings=SETTINGS, dense_threads=1, device=device)


def test_gpu_build_solves_every_snapshot_on_gpu_and_matches_cpu_choices(
        operators: FullOperators, factors: list[SingleFactor], monkeypatch: pytest.MonkeyPatch) -> None:
    """顯卡建模每一次完整解都走假分解器、不碰 pydiso；解次、秩與停止原因跟 CPU 那一份一樣，留出判決也一樣。"""
    cpu = _build(operators, "cpu")
    cpu_report = validate_reduced(cpu, operators, WALLS[2:], dense_threads=1)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("顯卡建模不准退回 CPU 完整解")

    monkeypatch.setattr(FullSolver, "solve", forbidden)
    gpu = _build(operators, "gpu")
    assert len(factors) == 1 and factors[0].plans == 1 and factors[0].freed
    assert factors[0].factorizations == gpu.ledger.full_solves == cpu.ledger.full_solves
    # 兩種裝置守同一個殘差上限但不逐位相同，只比解次、秩與停止原因，不比每輪選點。
    assert gpu.ledger.rank == cpu.ledger.rank and gpu.ledger.stop_reason == cpu.ledger.stop_reason
    gpu_report = validate_reduced(gpu, operators, WALLS[2:], dense_threads=1, device="gpu")
    assert len(factors) == 2 and factors[1].freed
    rulers = holdout_rulers()  # 產品閘門那兩把留出尺，只從登記簿讀
    verdicts = {fem_reduced_check.within_reduced_contract(report, frequency_db=rulers.frequency.value,
                                                          band_db=rulers.band.value)
                for report in (cpu_report, gpu_report)}
    assert len(verdicts) == 1


def test_cpu_build_never_touches_gpu(operators: FullOperators, factors: list[SingleFactor]) -> None:
    """預設 CPU：不載入、不建顯卡分解器。"""
    _build(operators, "cpu")
    assert factors == []


@pytest.mark.parametrize("workers", [2, 4])
def test_gpu_builder_rejects_multiple_workers(operators: FullOperators, workers: int) -> None:
    with pytest.raises(ValueError, match="gpu.*workers"):
        builder.ReducedModelBuilder(operators, AXIS, WALLS[:2], settings=SETTINGS, workers=workers, device="gpu")


def test_builder_rejects_unknown_device(operators: FullOperators) -> None:
    with pytest.raises(ValueError, match="device"):
        builder.ReducedModelBuilder(operators, AXIS, WALLS[:2], settings=SETTINGS,
                                    device=cast(Literal["cpu", "gpu"], "tpu"))


def test_judge_candidates_passes_device_to_full_solves(operators: FullOperators,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """固定材料核對的完整解那一側照呼叫端給的裝置。"""
    model = _build(operators, "cpu")
    seen: list[object] = []

    class Stop(Exception):
        pass

    def record(*args: object, **kwargs: object) -> None:
        seen.append(kwargs.get("device"))
        raise Stop

    monkeypatch.setattr(fem_reduced_check, "validate_reduced", record)
    with pytest.raises(Stop):
        judge_candidates(model, operators, {"一組": WALLS[2]}, {}, device="gpu")
    assert seen == ["gpu"]


def _args(tmp_path: Path, *extra: str) -> list[str]:
    return ["--scheme", str(tmp_path / "scheme.json"), "--capabilities", str(tmp_path / "capabilities.toml"),
            "--work", str(tmp_path / "work"), "--slot", str(tmp_path / "slot"), *extra]


@pytest.mark.parametrize("workers", ["2", "3"])
def test_cli_gpu_with_many_workers_refused_before_any_folder(tmp_path: Path, workers: str) -> None:
    parser = surrogate_build._parser()
    args = parser.parse_args(_args(tmp_path, "--device", "gpu", "--workers", workers))
    with pytest.raises(ValueError, match="gpu.*workers"):
        surrogate_build._open(args, code_identity="x")
    assert not (tmp_path / "work").exists()


def test_cli_device_defaults_to_cpu() -> None:
    parser = surrogate_build._parser()
    device = next(action for action in parser._actions if action.dest == "device")
    assert device.default == "cpu" and tuple(device.choices or ()) == ("cpu", "gpu")


def test_gpu_extend_opens_a_fresh_solver_and_counts_all_solves(operators: FullOperators,
                                                                factors: list[SingleFactor]) -> None:
    """補訓練另開一份顯卡分解器；兩份都釋放，合計解次等於兩份分解次數相加。"""
    # 預算放寬到解得完兩組訓練材料全部的點（建模停在「候選用完」），補訓練那一段才真的有點可解。
    roomy = SETTINGS.model_copy(update={"max_full_solves": 4 * len(AXIS)})
    gpu = builder.ReducedModelBuilder(operators, AXIS, WALLS[:2], settings=roomy, dense_threads=1, device="gpu")
    gpu.build()
    built = gpu.full_solves
    gpu.extend([WALLS[2]], max_rounds=1)
    assert gpu.full_solves > built
    assert len(factors) == 2 and all(factor.freed for factor in factors)
    assert [factor.factorizations for factor in factors] == [built, gpu.full_solves - built]


@pytest.mark.parametrize(("device", "given", "expected"), [("gpu", None, 1), ("cpu", None, 4), ("gpu", 1, 1),
                                                           ("cpu", 2, 2)])
def test_workers_default_to_one_on_gpu(device: Literal["cpu", "gpu"], given: int | None, expected: int) -> None:
    assert surrogate_build.resolved_workers(device, given, 4) == expected


def test_cli_gpu_without_solver_package_refused_before_any_folder(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *rest: None if name == "nvmath" else real(name, *rest))
    args = surrogate_build._parser().parse_args(_args(tmp_path, "--device", "gpu"))
    with pytest.raises(RuntimeError, match="nvmath"):
        surrogate_build._open(args, code_identity="x")
    assert not (tmp_path / "work").exists()


class _Stop(Exception):
    pass


def _quiet_progress() -> SimpleNamespace:
    return SimpleNamespace(phase=lambda *args, **kwargs: None, build_round=None, validation=None)


def test_built_passes_device_to_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def record(*args: object, **kwargs: object) -> None:
        seen.append(kwargs.get("device"))
        raise _Stop

    monkeypatch.setattr(builder, "ReducedModelBuilder", record)
    job = SimpleNamespace(progress=_quiet_progress(), settings=SETTINGS, workers=1, dense_threads=None, device="gpu")
    prepared = SimpleNamespace(operators=SimpleNamespace(p2=SimpleNamespace(basis=SimpleNamespace(N=1))), axis=AXIS,
                               training=(), holdout=())
    with pytest.raises(_Stop):
        surrogate_build._built(cast(surrogate_build._Run, job), cast(surrogate_build._Prepared, prepared))
    assert seen == ["gpu"]


def test_fixed_check_passes_device_to_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gradient import fixed_candidates

    seen: list[object] = []

    def record(*args: object, **kwargs: object) -> None:
        seen.append(kwargs.get("device"))
        raise _Stop

    monkeypatch.setattr(fixed_candidates, "judge_candidates", record)
    job = SimpleNamespace(progress=_quiet_progress(), start=SimpleNamespace(ties=()), workers=1, device="gpu")
    prepared = SimpleNamespace(axis=AXIS, configurations={"一組": WALLS[2]}, operators=None, expanded={})
    with pytest.raises(_Stop):
        surrogate_build._fixed_checked(cast(surrogate_build._Run, job), cast(builder.ReducedModelBuilder, None),
                                       cast(ReducedModel, None), cast(surrogate_build._Prepared, prepared))
    assert seen == ["gpu"]


def test_build_passes_device_to_holdout_validation(operators: FullOperators, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.physics import fem_reduced_store

    model = _build(operators, "cpu")
    seen: list[object] = []

    def record(*args: object, **kwargs: object) -> None:
        seen.append(kwargs.get("device"))
        raise _Stop

    job = SimpleNamespace(progress=_quiet_progress(), stage=tmp_path, workers=1, dense_threads=None, device="gpu")
    prepared = SimpleNamespace(operators=operators, axis=AXIS, holdout=(WALLS[2],))
    monkeypatch.setattr(surrogate_build, "_identity_before_loading", lambda: "x")
    monkeypatch.setattr(surrogate_build, "_open", lambda args, identity: job)
    monkeypatch.setattr(surrogate_build, "_prepare", lambda job, capabilities: prepared)
    monkeypatch.setattr(surrogate_build, "_built", lambda job, prepared: (model, None))
    monkeypatch.setattr(fem_reduced_store, "save_reduced", lambda model, path: None)
    monkeypatch.setattr(fem_reduced_check, "validate_reduced", record)
    with pytest.raises(_Stop):
        surrogate_build.build(argparse.Namespace(capabilities=tmp_path / "capabilities.toml"))
    assert seen == ["gpu"]
