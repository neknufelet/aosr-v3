"""#2208 M2（e5657 差異審查退修）：第 4 項的梯度「這個起點該比什麼」只有一個答案，開跑時照它比，接續時照它核。

* 上下界設成相同的尺寸這一場不准動，不算能調：全鎖就退回逐個係數比，部分鎖只比剩下的。
* 接續由重建的起點重推同一題：比的是哪一種、哪 8 頻、准出現哪些名字，有一樣對不上就不接續。

開跑與接續走產品自己的入口（:func:`prepared`、:func:`reopened`）：真的切網格、真的材料導數、處理器真解。「顯卡」是假的單精度分解器、
第 5 項的兩份分數寫成相同，所以只證明接線與拒收，不算顯卡過尺。
"""
from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.gradient import direct_checks, direct_start
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.direct_checks import (
    GradientQuestion, ScoreReading, SharedScoreInput, SizeSlopes, StartCheck, StartRefused, received_fingerprints, require_start_check,
)
from aosr.gradient.direct_start import Compute, DirectMaterials, Prepared, cpu_compute, prepared, reopened, start_theta
from aosr.gradient.folder_files import PREFLIGHT_FILE, REQUEST_FILE
from aosr.gradient.gpu import DirectSweepComparison, Device, PrecisionReading, direct_sweep_comparison
from aosr.gradient.result_documents import DirectProject, StartRequest
from aosr.physics import fem_sweep
from aosr.physics.direct_api import BackendSettings, DirectSolver, SolverBackend, SweepInput, SweepResult
from tests.engine import _direct_case as case
from tests.engine import test_direct_cache_and_preflight as preflight
from tests.engine._direct_start_probe import coarse_rooms, staged
from tests.engine._full_gpu_fake import SingleFactor
from tests.engine._old_job_case import Record
from tests.engine._precision_contracts import contract_value
from tests.engine.test_direct_cache_and_preflight import scores as scores, world as world

if TYPE_CHECKING:
    from tests.engine.test_direct_cache_and_preflight import Scores, World

RULER = contract_value("stage_three_direct_gpu_gradient_vs_cpu")
BEYOND = 1024.0 * RULER  # 審查席那兩個反例植的就是這麼多
WOOL, CAVITY = "x 起點牆（a 區）的棉厚", "x 起點牆（a 區）的空腔"
FREE = ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.08))
WOOL_ONLY = ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.05, 0.05))
LOCKED = ZoneRange(porous_m=(0.05, 0.05), cavity_m=(0.05, 0.05))


@pytest.fixture(autouse=True, scope="module")
def coarse() -> Iterator[None]:
    with coarse_rooms():
        yield


@pytest.fixture(autouse=True, scope="module")
def no_registered_card() -> Iterator[None]:
    """同一個考卷行程裡別題登記過的顯卡分解器不算數。"""
    with pytest.MonkeyPatch.context() as patch:
        for name in ("factory", "max_relative_residual", "refinement_target", "lock_path"):
            patch.setattr(fem_sweep._GpuFactory, name, None)
        patch.setattr(fem_sweep._GpuFactory, "short_of_target", [])
        yield


# ---- 真的開跑一次 ----

def _same_score(shared: SharedScoreInput, device: Device) -> ScoreReading:
    return ScoreReading(device=device, precision="single" if device == "gpu" else "double", received=received_fingerprints(shared),
                        score=PrecisionReading(objective_total=1.0, product_total=1.0, categories=(1.0,) * 6))


def _compute(lease: direct_start.Lease = nullcontext) -> Compute:
    cpu = cpu_compute(1).cpu
    gpu = BackendSettings(backend=SolverBackend.GPU_CUDSS, max_relative_residual=cpu.max_relative_residual, factor_factory=SingleFactor,
                          refinement_target=contract_value("fem_gpu_refinement_target"))
    return Compute("gpu", cpu, gpu, lease)


def _solver(wrong: str | None) -> type[DirectSolver]:
    """「顯卡」那一份伴隨導數在第三個抽樣頻點、``wrong`` 那一個係數偏掉 1,024 倍上限；處理器那一份不動。"""
    class Planted(DirectSolver):
        def solve(self, request: SweepInput) -> SweepResult:
            found = super().solve(request)
            if request.backend.backend is not SolverBackend.GPU_CUDSS or found.dp_dc is None or wrong is None:
                return found
            slope = found.dp_dc.copy()
            slope[2, ..., found.coefficient_keys.index(wrong)] *= 1.0 + BEYOND
            return dataclasses.replace(found, dp_dc=slope)

    return Planted


@contextmanager
def _started(root: Path, limits: ZoneRange, wrong: str | None = None) -> Iterator[Prepared]:
    staging = staged(root, case.scheme_document(bare=True), device="gpu", ranges={"x0@a": {"glass_wool_48k": limits}})
    request = StartRequest.model_validate_json((staging / REQUEST_FILE).read_bytes())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_start, "DirectSolver", _solver(wrong))
        patch.setattr(direct_start, "run_start_checks", functools.partial(
            direct_checks.run_start_checks, gpu_score=lambda shared: _same_score(shared, "gpu"), cpu_score=lambda shared: _same_score(shared, "cpu")))
        with prepared(request, _compute(), root=root, on_step=lambda done: None) as ready:
            yield ready


class _Kept(NamedTuple):
    """六項都過的一場留下來的東西，與起點沒篩過的材料導數：每個係數對棉厚、對空腔有沒有份 [係數, 兩格]。"""

    folder: Path
    project: DirectProject
    check: StartCheck
    keys: tuple[str, ...]
    touches: NDArray[np.bool_]

    def comparison(self) -> Record:
        return cast(Record, json.loads(json.dumps(self.check.checks[3].values["comparison"])))

    def reopen(self, comparison: Record | None = None, lease: direct_start.Lease = nullcontext) -> None:
        """照產品的接續入口重核；給了 ``comparison`` 就先把存檔裡第 4 項的讀數換掉。"""
        record = json.loads(self.check.model_dump_json())
        if comparison is not None:
            record["checks"][3]["values"]["comparison"] = comparison
        (self.folder / PREFLIGHT_FILE).write_text(json.dumps(record), encoding="utf-8")
        with reopened(self.folder, self.project, _compute(lease), cache=None):
            pass


def _kept(folder: Path, limits: ZoneRange) -> _Kept:
    with _started(folder, limits) as ready:
        plan, engine = ready.engine.plan, ready.engine
        found, columns = DirectMaterials(plan, engine.layout, plan.designs).evaluate(start_theta(plan.setup), derivative=True)
        assert columns == (0, 1)
        touches = np.any(found.dc_dtheta("right"), axis=0) | np.any(found.dc_dtheta("left"), axis=0)
        return _Kept(folder, ready.project, ready.check, engine.fixed.coefficient_keys, touches)


@pytest.fixture(scope="module")
def free(tmp_path_factory: pytest.TempPathFactory) -> _Kept:
    return _kept(tmp_path_factory.mktemp("free") / "root", FREE)


@pytest.fixture(scope="module")
def wool_only(tmp_path_factory: pytest.TempPathFactory) -> _Kept:
    return _kept(tmp_path_factory.mktemp("wool") / "root", WOOL_ONLY)


@pytest.fixture(scope="module")
def locked(tmp_path_factory: pytest.TempPathFactory) -> _Kept:
    return _kept(tmp_path_factory.mktemp("locked") / "root", LOCKED)


def _refused(root: Path, limits: ZoneRange, wrong: str) -> tuple[str, Record]:
    with pytest.raises(StartRefused) as caught, _started(root, limits, wrong):
        pass
    assert caught.value.number == 4
    fourth = caught.value.check.checks[3]
    return fourth.detail, cast(Record, fourth.values["comparison"])


# ---- 上下界相同的尺寸不算能調 ----

def test_locked_sizes_leave_every_coefficient_to_the_ruler(locked: _Kept, tmp_path: Path) -> None:
    """兩個尺寸的上下界都鎖死：沒有東西能調，退回逐個係數比；地板那一格牆面係數超標，不准當成固定係數放過。"""
    fourth = locked.check.checks[3]
    assert locked.check.gpu_verified and "沒有能連續調的尺寸" in fourth.detail and locked.touches.any()
    assert locked.comparison()["gradient_of"] == "coefficients" and "fixed_coefficients" not in fourth.values
    detail, comparison = _refused(tmp_path / "root", LOCKED, "wall:floor")
    assert comparison["gradient_of"] == "coefficients" and cast("list[str]", comparison["gradient_keys"])[2] == "wall:floor"
    assert "沒有能連續調的尺寸" in detail and "拒絕搜尋" in detail


def test_only_the_sizes_that_can_still_move_are_compared(wool_only: _Kept, tmp_path: Path) -> None:
    """空腔鎖死、棉厚能調：只有棉厚的梯度上尺。只動得到空腔的係數錯了照列不擋，也不拿空腔的名字擋人；動得到棉厚的錯了一定擋。"""
    ours = {f"{WOOL}（{way}）" for way in ("往大調", "往小調")}
    by_wool, by_cavity = wool_only.touches.T
    only_cavity, wool = (wool_only.keys[int(np.flatnonzero(mask)[0])] for mask in (by_cavity & ~by_wool, by_wool))
    assert "1 個能連續調的尺寸" in wool_only.check.checks[3].detail and set(cast("list[str]", wool_only.comparison()["gradient_keys"])) <= ours

    with _started(tmp_path / "passes", WOOL_ONLY, only_cavity) as ready:
        fourth = ready.check.checks[3]
    noted = cast(Record, fourth.values["fixed_coefficients"])
    assert fourth.status == "passed" and (noted["key"], noted["over_limit"]) == (only_cavity, 1)
    assert noted["cells"] == 8 * int(np.sum(~by_wool)) and cast(float, fourth.values["largest_gradient"]) <= RULER

    detail, comparison = _refused(tmp_path / "stops", WOOL_ONLY, wool)
    assert comparison["gradient_of"] == "sizes" and set(cast("list[str]", comparison["gradient_keys"])) <= ours
    assert WOOL in detail and "空腔" not in detail


# ---- 接續：存下的讀數要是同一題 ----

def _set(name: str, value: object, at: int | None = None) -> Callable[[Record], object]:
    def change(record: Record) -> None:
        if at is None:
            record[name] = value
        else:
            cast("list[object]", record[name])[at] = value
    return change


# 審查席 saved.py 的十種竄改，另加三種：讀數自己就說不通，或寫的不是那一種該有的名字。理由要對，不能是後面那一關碰巧擋下。
TAMPERED: dict[str, tuple[Callable[[Record], object], str]] = {
    "缺了比哪一種": (lambda record: record.pop("gradient_of"), "gradient_of"),
    "不認得的種類": (_set("gradient_of", "legacy"), "gradient_of"),
    "尺寸讀數改標成係數": (_set("gradient_of", "coefficients"), "名字空白，或跟"),
    "名字是空的": (_set("gradient_keys", "", 0), "名字空白，或跟"),
    "尺寸讀數放係數鍵": (_set("gradient_keys", ["x0@b/tangent"] * 8), "名字空白，或跟"),
    "負的差": (_set("gradient", -1.0, 0), "負的"),
    "不是數": (_set("gradient", float("nan"), 0), "finite"),
    "無限大": (_set("gradient", float("inf"), 0), "finite"),
    "少一格": (lambda record: cast("list[float]", record["gradient"]).pop(), "逐頻各一格"),
    "布林當零": (_set("gradient", False, 0), "要是數字"),
    "名字全是空白": (_set("gradient_keys", "  （往大調）", 0), "名字空白，或跟"),
    "聲壓那一格放布林": (_set("pressure", False, 3), "要是數字"),
    "文字當數字": (_set("gradient", "0", 0), "要是數字"),
}


@pytest.mark.parametrize("name", list(TAMPERED))
def test_resume_refuses_a_reading_that_does_not_add_up(free: _Kept, name: str) -> None:
    change, words = TAMPERED[name]
    record = free.comparison()
    change(record)
    with pytest.raises(ValueError, match=words):
        free.reopen(record)


def test_resume_refuses_a_sound_reading_of_another_question(free: _Kept, wool_only: _Kept, locked: _Kept) -> None:
    """讀數自己完全說得通、也都在尺內，可是比的不是這個起點該比的那一題。"""
    sizes, coefficients = free.comparison(), locked.comparison()
    swapped = sizes | {"gradient_of": "coefficients", "gradient_keys": [free.keys[0]] * 8}
    elsewhere, retuned = free.comparison(), free.comparison()
    cast("list[str]", elsewhere["gradient_keys"])[5] = "地板的棉厚（往大調）"
    cast("list[float]", retuned["frequencies_hz"])[3] += 1.0
    unknown, frozen = locked.comparison(), wool_only.comparison()
    cast("list[str]", unknown["gradient_keys"])[0] = "wall:nowhere"
    cast("list[str]", frozen["gradient_keys"])[0] = f"{CAVITY}（往小調）"  # 這一場鎖死的那個尺寸
    for start, record, words in ((free, swapped, "比的是逐個材料係數"), (locked, sizes, "比的是能連續調的尺寸"), (free, elsewhere, "不屬於這個起點"),
                                 (wool_only, frozen, "不屬於這個起點"), (locked, unknown, "不屬於這個起點"), (free, retuned, "頻率")):
        DirectSweepComparison.model_validate(record)
        with pytest.raises(ValueError, match=words):
            start.reopen(record)
    assert coefficients["gradient_of"] == "coefficients"


def test_resume_accepts_the_evidence_the_start_left(free: _Kept, wool_only: _Kept, locked: _Kept) -> None:
    """沒動過的存檔都接得起來：比尺寸的、只剩一個尺寸的，與真的退回逐個係數的。"""
    assert [kept.comparison()["gradient_of"] for kept in (free, wool_only, locked)] == ["sizes", "sizes", "coefficients"]
    for kept in (free, wool_only, locked):
        kept.reopen()


def test_the_card_is_held_while_the_question_is_rebuilt(free: _Kept, monkeypatch: pytest.MonkeyPatch) -> None:
    """顯卡工作的材料導數也在卡上算：接續重推那一題時要拿著整張卡的外鎖，算完就放。"""
    events, given = list[str](), DirectMaterials.slopes

    @contextmanager
    def lease() -> Iterator[None]:
        events.append("拿鎖")
        yield
        events.append("放鎖")

    def watched(self: DirectMaterials, theta: NDArray[np.float64], rows: Sequence[int]) -> SizeSlopes:
        events.append("算")
        return given(self, theta, rows)

    monkeypatch.setattr(DirectMaterials, "slopes", watched)
    free.reopen(lease=lease)
    assert events == ["拿鎖", "算", "放鎖"]


def test_a_card_job_cannot_skip_the_question(free: _Kept) -> None:
    """顯卡工作沒交出「該比什麼」就不收，不當作不用核。"""
    room, model = free.check.room_digest, cast(str, free.check.model_digest)
    comparison = DirectSweepComparison.model_validate(free.comparison())
    asked = GradientQuestion("sizes", comparison.frequencies_hz, tuple(f"{name}（{way}）" for way in ("往大調", "往小調") for name in (WOOL, CAVITY)))
    require_start_check(free.check, room_digest=room, model_digest=model, device="gpu", asked=asked)
    with pytest.raises(ValueError, match="該比什麼"):
        require_start_check(free.check, room_digest=room, model_digest=model, device="gpu", asked=None)


# ---- 內部防呆：形狀、負值與布林 ----

def _shaped(larger: tuple[int, ...], smaller: tuple[int, ...], value: complex) -> SizeSlopes:
    return SizeSlopes((WOOL,), np.full(larger, value, dtype=np.complex128), np.full(smaller, value, dtype=np.complex128))


@pytest.mark.parametrize(("larger", "smaller", "value"), [
    ((2, 2, 1), (2, 2, 1), 0.0), ((8, 5, 2), (8, 5, 0), 1.0), ((8, 5, 1), (8, 4, 1), 0.0), ((8, 5), (8, 5), 0.0)],
    ids=["兩側全零但形狀錯", "兩側欄數湊起來才對", "只有一側形狀錯", "少一個軸"])
def test_a_misshapen_derivative_is_refused_not_read_as_zero(
        world: World, scores: Scores, larger: tuple[int, ...], smaller: tuple[int, ...], value: complex) -> None:
    """形狀錯的材料導數要停下來，不能被當成「沒有斜率」退回逐個係數，也不能兩側湊數混過去。"""
    detail, _ = preflight._refused(4, lambda: preflight._run(world, scores, slopes=lambda fixed, rows: _shaped(larger, smaller, value)))
    assert "形狀" in detail and "材料導數" in detail


def test_raw_differences_must_be_nonnegative_numbers() -> None:
    """取最大值之前就要擋：負的會被旁邊的 0 蓋掉，布林會被當成 0 或 1。"""
    keys, hz = [f"{WOOL}（往大調）", f"{WOOL}（往小調）"], (20.0, 40.0)
    good, zero = np.array([[0.0, 1e-12], [2e-12, 0.0]]), np.zeros(2)
    read: Callable[..., DirectSweepComparison] = functools.partial(direct_sweep_comparison, frequencies_hz=hz, gradient_keys=keys, gradient_of="sizes")
    assert read(pressure=zero, gradient=good).gradient == (1e-12, 2e-12)
    for pressure, gradient in ((zero, np.array([[-1.0, 0.0], [0.0, 0.0]])), (np.array([0.0, -1.0]), good),
                               (zero, np.zeros((2, 2), dtype=np.bool_)), (np.zeros(2, dtype=np.bool_), good)):
        with pytest.raises(ValueError, match="不為負的數字"):
            read(pressure=pressure, gradient=gradient)


def test_a_whole_number_zero_is_still_a_reading(free: _Kept) -> None:
    """拒收布林不順手拒收整數：存檔裡差剛好是 ``0`` 的那一格照收。"""
    record = free.comparison()
    cast("list[float]", record["gradient"])[0] = 0
    assert DirectSweepComparison.model_validate(record).gradient[0] == 0.0
