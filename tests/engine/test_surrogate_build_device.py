"""#1591：建替身、固定材料核對與留出驗證的完整解可選顯卡；雲端不需顯卡或 nvmath（假分解器真算 complex64）。"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr import runtime
from aosr.gradient import surrogate_build
from aosr.gradient.surrogate_files import device_warning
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


def test_cli_device_defaults_to_settings() -> None:
    """命令列不給就照 surrogate_training.toml；正式檔是 auto。"""
    from aosr.config.paths import config_path
    from aosr.config.surrogate_training import load_surrogate_training_settings

    parser = surrogate_build._parser()
    device = next(action for action in parser._actions if action.dest == "device")
    assert device.default is None and tuple(device.choices or ()) == ("auto", "cpu", "gpu")
    assert load_surrogate_training_settings(config_path("surrogate_training.toml")).compute.device == "auto"


def _gpu_state(monkeypatch: pytest.MonkeyPatch, *, installed: bool, free: int | None, hidden: bool = False,
               problem: str | None = None) -> None:
    """這台顯卡的樣子全換成假的：卡藏不藏、套件在不在、剩多少記憶體、試解通不通；考卷不碰真的顯卡與環境。"""
    monkeypatch.setattr(runtime, "cuda_devices_hidden", lambda: hidden)
    monkeypatch.setattr(surrogate_build, "_has_gpu_solver", lambda: installed)
    monkeypatch.setattr(surrogate_build, "gpu_free_mib", lambda: free)
    monkeypatch.setattr(surrogate_build, "gpu_solver_problem", lambda: problem)


@pytest.mark.parametrize(("installed", "free", "workers", "hidden", "problem", "reason"), [
    (True, 8000, None, False, None, "剩 8000 MiB"),
    (True, 8000, 1, False, None, "剩 8000 MiB"),
    (True, 2048, None, False, None, "剩 2048 MiB"),
])
def test_auto_follows_the_spec_table_and_picks_gpu(
        monkeypatch: pytest.MonkeyPatch, installed: bool, free: int | None, workers: int | None, hidden: bool,
        problem: str | None, reason: str) -> None:
    """auto＝照規定表 compute_devices.toml（建替身規定顯卡）：顯卡用得了就用顯卡。"""
    _gpu_state(monkeypatch, installed=installed, free=free, hidden=hidden, problem=problem)
    device, text = surrogate_build.resolved_device("auto", workers, 2048)
    assert device == "gpu" and reason in text


@pytest.mark.parametrize(("installed", "free", "workers", "hidden", "problem", "reason"), [
    (True, 2047, None, False, None, "只剩 2047 MiB"),
    (True, None, None, False, None, "問不到"),
    (False, 8000, None, False, None, "nvmath"),
    (True, 8000, 4, False, None, "4 個工人"),
    (True, 8000, None, True, None, "CUDA_VISIBLE_DEVICES"),
    (True, 8000, None, False, "顯卡分解器試解失敗（壞了）", "試解失敗"),
])
def test_auto_never_falls_back_to_cpu(
        monkeypatch: pytest.MonkeyPatch, installed: bool, free: int | None, workers: int | None, hidden: bool,
        problem: str | None, reason: str) -> None:
    """老闆 12-04：顯卡用不了就停下報錯、講原因，不默默退回處理器（修前 auto 這幾種都回 cpu）。"""
    _gpu_state(monkeypatch, installed=installed, free=free, hidden=hidden, problem=problem)
    with pytest.raises(RuntimeError, match=reason) as refused:
        surrogate_build.resolved_device("auto", workers, 2048)
    assert "不退回處理器" in str(refused.value)


@pytest.mark.parametrize("requested", ["cpu", "gpu"])
def test_named_device_is_never_second_guessed(monkeypatch: pytest.MonkeyPatch,
                                              requested: Literal["cpu", "gpu"]) -> None:
    def forbidden() -> int | None:
        pytest.fail("指定裝置時不問顯卡記憶體")

    _gpu_state(monkeypatch, installed=True, free=None)
    monkeypatch.setattr(surrogate_build, "gpu_free_mib", forbidden)
    device, reason = surrogate_build.resolved_device(requested, None, 2048)
    assert device == requested and "指定" in reason


@pytest.mark.parametrize(("hidden", "installed", "problem", "words"), [
    (True, True, None, "CUDA_VISIBLE_DEVICES"), (False, False, None, "nvmath"),
    (False, True, "顯卡分解器試解失敗（壞了）", "試解失敗"),
])
def test_named_gpu_that_cannot_work_is_refused_before_any_folder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hidden: bool, installed: bool, problem: str | None,
        words: str) -> None:
    """指定 gpu 不退回 CPU：卡藏起來、沒裝套件、試解不通都在開資料夾之前拒收。"""
    _gpu_state(monkeypatch, installed=installed, free=8000, hidden=hidden, problem=problem)
    args = surrogate_build._parser().parse_args(_args(tmp_path, "--device", "gpu"))
    with pytest.raises(RuntimeError, match=words):
        surrogate_build._open(args, code_identity="x")
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize(("env", "hidden"), [({}, False), ({"CUDA_VISIBLE_DEVICES": "0"}, False),
                                             ({"CUDA_VISIBLE_DEVICES": ""}, True),
                                             ({"CUDA_VISIBLE_DEVICES": "-1"}, True),
                                             ({"CUDA_VISIBLE_DEVICES": " -1 "}, True)])
def test_cuda_devices_hidden_reads_the_given_environment(env: dict[str, str], hidden: bool) -> None:
    assert runtime.cuda_devices_hidden(env=env) is hidden


def test_trial_solve_runs_the_gpu_factor_once_and_frees_it(factors: list[SingleFactor]) -> None:
    """試解真的走顯卡分解器那一條（這裡是假分解器真算 complex64），解完一定釋放。"""
    fem_full_gpu.trial_solve()
    assert len(factors) == 1 and factors[0].freed and factors[0].factorizations == 1


def test_trial_solve_raises_when_the_factor_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        raise OSError("libcudss.so 找不到")

    monkeypatch.setattr(fem_full_gpu, "nvmath_factor", broken)
    with pytest.raises(OSError, match="libcudss"):
        fem_full_gpu.trial_solve()


def _trial_run(monkeypatch: pytest.MonkeyPatch, *, code: int = 0, stderr: str = "",
               error: BaseException | None = None) -> list[list[str]]:
    import subprocess

    seen: list[list[str]] = []

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        assert kwargs.get("timeout") == surrogate_build.GPU_TRIAL_TIMEOUT_S
        if error is not None:
            raise error
        return subprocess.CompletedProcess(args=argv, returncode=code, stdout="", stderr=stderr)

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def test_gpu_trial_runs_in_a_child_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """驅動壞掉可能讓行程當掉或卡住：試解在子行程裡、有時限，建模行程自己不碰 CUDA。"""
    seen = _trial_run(monkeypatch)
    assert surrogate_build.gpu_solver_problem() is None
    assert seen[0][1:] == ["-c", surrogate_build.GPU_TRIAL] and "trial_solve" in surrogate_build.GPU_TRIAL


@pytest.mark.parametrize(("code", "stderr", "error", "words"), [
    (1, "Traceback...\nOSError: libcudss.so 找不到\n", None, "libcudss.so 找不到"),
    (-11, "", None, "離開碼 -11"),
    (0, "", subprocess.TimeoutExpired(cmd="python", timeout=1), "秒沒回"),
    (0, "", OSError("沒有這支程式"), "開不起來"),
])
def test_gpu_trial_failure_becomes_the_reason(monkeypatch: pytest.MonkeyPatch, code: int, stderr: str,
                                              error: BaseException | None, words: str) -> None:
    _trial_run(monkeypatch, code=code, stderr=stderr, error=error)
    problem = surrogate_build.gpu_solver_problem()
    assert problem is not None and words in problem


@pytest.mark.parametrize(("device", "reason", "warned"), [
    ("gpu", "顯卡剩 8000 MiB", None), ("cpu", "沒裝顯卡選用依賴 nvmath", "沒裝顯卡選用依賴 nvmath"),
    ("cpu", "指定用處理器", "指定用處理器"), ("cpu", None, "舊紀錄沒寫原因"),
])
def test_device_warning_only_when_gpu_was_not_used(device: Literal["cpu", "gpu"], reason: str | None,
                                                   warned: str | None) -> None:
    text = device_warning(device, reason)
    if warned is None:
        assert text is None
    else:
        assert text is not None and "沒用顯卡" in text and warned in text


@pytest.mark.parametrize(("stdout", "code", "expected"), [
    ("11000\n", 0, 11000), ("9000\n3000\n", 0, 3000), ("", 0, None), ("N/A\n", 0, None), ("11000\n", 9, None),
])
def test_gpu_free_mib_reads_nvidia_smi(monkeypatch: pytest.MonkeyPatch, stdout: str, code: int,
                                       expected: int | None) -> None:
    import shutil
    import subprocess

    monkeypatch.setattr(shutil, "which", lambda name: "/fake/nvidia-smi")

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=code, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert surrogate_build.gpu_free_mib() == expected


def test_gpu_free_mib_without_nvidia_smi_or_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    import subprocess

    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert surrogate_build.gpu_free_mib() is None
    monkeypatch.setattr(shutil, "which", lambda name: "/fake/nvidia-smi")

    def slow(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=1)

    monkeypatch.setattr(subprocess, "run", slow)
    assert surrogate_build.gpu_free_mib() is None


def test_auto_without_gpu_is_refused_before_any_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """auto 卻沒有顯卡：在開資料夾之前就停下報錯（修前照 CPU 往下走、只在頁上提醒）。"""
    _gpu_state(monkeypatch, installed=False, free=None)
    args = surrogate_build._parser().parse_args(_args(tmp_path))
    with pytest.raises(RuntimeError, match="nvmath"):
        surrogate_build._open(args, code_identity="x")
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize(("workers", "allowed"), [("1", False), ("2", True), ("4", True), ("9", False)])
def test_chosen_cpu_must_be_multi_core(tmp_path: Path, workers: str, allowed: bool) -> None:
    """明確選退回處理器：照規定表要 2 到 8 核，一核或超過上限都在開資料夾之前停下（老闆 12-04 不准單核）。"""
    args = surrogate_build._parser().parse_args(_args(tmp_path, "--device", "cpu", "--workers", workers))
    if allowed:
        with pytest.raises(FileNotFoundError):  # 過了比對、照 CPU 往下走，停在讀方案檔那一步
            surrogate_build._open(args, code_identity="x")
    else:
        with pytest.raises(RuntimeError, match="處理器要用 2 到 8 核"):
            surrogate_build._open(args, code_identity="x")
        assert not (tmp_path / "work").exists()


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

    job = SimpleNamespace(progress=_quiet_progress(), stage=tmp_path, workers=1, dense_threads=None, device="gpu",
                          scheme=SimpleNamespace(purpose="dedicated_two_channel_listening_room"))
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
