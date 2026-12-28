"""#2208 GPU-M1：伴隨可以只算挑出來的係數；沒算的不當成零，會動卻沒算就拒收。

這一支看三個零件：求解那一側、評分的轉接點、「哪幾個係數會動」。答案一律跟「全部都算」的那一次逐位比。接成產品的一場搜尋在
``test_direct_active_search``。
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterator, Sequence
from typing import cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.gradient.direct_objective import DirectInputError
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.slab_coefficients import SweepCoefficients
from aosr.physics import direct_api
from aosr.physics.direct_api import BackendSettings, DirectContractError, DirectSolver, compare_along_sizes, compare_sweeps
from aosr.physics.fem_adjoint import BasisBlock, coefficient_sensitivity
from tests.engine import test_direct_objective as scoring
from tests.engine import test_fem_adjoint as adjoint
from tests.engine import test_slab_coefficients as slabs
from tests.engine._old_job_case import Record
from tests.engine.test_direct_objective import case as scored_room

type Mask = NDArray[np.bool_]
scored_room = scored_room  # 評分那一題的底座：同一間公開小房的正式常數


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


def bits(array: NDArray[np.generic]) -> bytes:
    return np.ascontiguousarray(array).tobytes()


# ---- 求解那一側 ----

BACKENDS: dict[str, Callable[[], BackendSettings]] = {"處理器": lambda: adjoint.CPU, "顯卡替身": lambda: adjoint._gpu(adjoint._factory()[1])}


def _masks(count: int) -> list[Mask]:
    rng = np.random.default_rng(2208)
    lone = np.zeros(count, dtype=np.bool_)
    lone[count // 2] = True
    return [rng.random(count) < 0.4, rng.random(count) < 0.8, lone, ~lone, np.zeros(count, dtype=np.bool_)]


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_the_coefficients_asked_for_equal_the_full_answer_bit_for_bit(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """只算一部分：真的只乘了那幾個係數的矩陣；那幾格逐位同拿同一組解把每一個係數都算一遍，聲壓、殘差、步數也逐位不變。"""
    room, solutions, worked = adjoint._room("cloth"), list[tuple[adjoint.Complex, adjoint.Complex]](), list[int]()
    slabs_of_room = adjoint._slab_system(room)

    def counted(forward: adjoint.Complex, back: adjoint.Complex, blocks: Sequence[BasisBlock], scales: adjoint.Complex) -> adjoint.Complex:
        worked.append(len(blocks))
        solutions.append((forward.copy(), back.copy()))
        return coefficient_sensitivity(forward, back, blocks, scales)

    monkeypatch.setattr(direct_api, "coefficient_sensitivity", counted)
    with DirectSolver() as solver:
        request = adjoint._request(room, solver.open_model(room.fixed), need=True, backend=BACKENDS[backend]())
        whole = solver.solve(request)
        assert whole.dp_dc is not None and whole.every_coefficient and set(worked) == {len(room.keys)}
        for mask in _masks(len(room.keys)):
            worked.clear()
            solutions.clear()
            found = solver.solve(dataclasses.replace(request, active_coefficients=mask))
            assert found.dp_dc is not None and found.computed_coefficients is not None and not found.every_coefficient
            assert found.computed_coefficients.tolist() == mask.tolist() and not found.computed_coefficients.flags.writeable
            assert found.dp_dc.shape == (*whole.dp_dc.shape[:3], int(mask.sum())) and set(worked) == {int(mask.sum())}
            for row, (frequency, (forward, back)) in enumerate(zip(request.frequencies_hz, solutions, strict=True)):
                every = coefficient_sensitivity(forward, back, slabs_of_room.blocks(), slabs_of_room.scales(frequency))
                assert bits(found.dp_dc[row]) == bits(every[..., mask])
            assert bits(found.dp_dc) == bits(whole.dp_dc[..., mask]) and bits(found.pressure) == bits(whole.pressure)
            assert bits(found.residual) == bits(whole.residual) and found.refinement_steps == whole.refinement_steps


def test_a_result_without_derivatives_names_no_computed_coefficients() -> None:
    result = adjoint._solve(adjoint._room("volume"), need=False)
    assert result.dp_dc is None and result.computed_coefficients is None and not result.every_coefficient


@pytest.mark.parametrize(("change", "words"), [
    ({"active_coefficients": np.ones(3, dtype=np.bool_)}, "布林陣列"), ({"active_coefficients": np.ones(24, dtype=np.int64)}, "布林陣列"),
    ({"active_coefficients": np.ones(24, dtype=np.bool_), "need_derivative": False}, "沒有要導數")], ids=["長度不對", "不是布林", "沒要導數"])
def test_a_malformed_choice_of_coefficients_is_refused(change: Record, words: str) -> None:
    room = adjoint._room("cloth")
    assert len(room.keys) == 24
    with pytest.raises(DirectContractError, match=words):
        dataclasses.replace(adjoint._request(room, "m", need=True), **change)  # type: ignore[arg-type]  # expires=2027-12-31 reason=故意給壞的一格


def test_the_two_devices_are_only_compared_with_every_coefficient_computed() -> None:
    """裝置對照的兩支比較都不收只算一部分的結果，不管少算的在哪一邊；兩邊少算同一批也不收。"""
    room = adjoint._room("volume")
    with DirectSolver() as solver:
        request = adjoint._request(room, solver.open_model(room.fixed), need=True)
        whole = solver.solve(request)
        part = solver.solve(dataclasses.replace(request, active_coefficients=np.arange(len(room.keys)) != 1))
    slope = np.ones((len(room.frequencies), len(room.keys), 2), dtype=np.complex128)
    assert compare_along_sizes(whole, whole, slope).tolist() == [[0.0, 0.0]] * len(room.frequencies)
    for ours, theirs in ((part, whole), (whole, part), (part, part)):
        for compare in (compare_sweeps, functools.partial(compare_along_sizes, dc_dsize=slope)):
            with pytest.raises(DirectContractError, match="只算了一部分"):
                compare(ours, theirs)


# ---- 評分的轉接點：沒算的不是零 ----

def _partly(whole: scoring.Sweep, mask: Mask) -> scoring.Sweep:
    assert whole.dp_dc is not None
    return dataclasses.replace(whole, dp_dc=whole.dp_dc[..., mask], computed_coefficients=mask)


def test_scoring_marks_what_was_not_computed_and_refuses_to_use_it(scored_room: scoring.Case) -> None:
    """算過的那幾格逐位同全算；沒算的是非數字，不是零。材料導數碰到沒算的係數，只要有一格不是零就拒收；全是零才逐位同全算。"""
    whole, material, mask = scoring.sweep_at(scored_room), scoring.material_at(scored_room), np.asarray([True, False, True])
    full = scored_room.objective.evaluate(whole, material, need_derivative=True)
    part = scored_room.objective.evaluate(_partly(whole, mask), material, need_derivative=True)
    assert full.partials is not None and part.partials is not None and part.objective_total == full.objective_total
    assert bits(part.partials.d_coefficient[:, mask]) == bits(full.partials.d_coefficient[:, mask])
    assert np.isnan(part.partials.d_coefficient[:, ~mask]).all() and part.partials.computed.tolist() == [mask.tolist()] * len(whole.frequencies_hz)

    mapping = scoring.mapping_at(scored_room)
    still = mapping.dc_dtheta.copy()
    still[:, 1] = 0.0
    frozen = dataclasses.replace(mapping, dc_dtheta=still)
    for ours, theirs in zip(part.partials.gradient(frozen), full.partials.gradient(frozen), strict=True):
        assert bits(np.asarray(ours)) == bits(np.asarray(theirs))
    still = still.copy()
    still[7, 1, 2] = 1e-300  # 一頻、一個參數、再小也算會動
    with pytest.raises(DirectInputError, match="wool/b"):
        part.partials.gradient(dataclasses.replace(mapping, dc_dtheta=still))


def test_a_derivative_that_does_not_say_what_was_computed_is_refused(scored_room: scoring.Case) -> None:
    whole, material = scoring.sweep_at(scored_room), scoring.material_at(scored_room)
    assert whole.dp_dc is not None
    for bad in (None, np.ones(2, dtype=np.bool_), cast(Mask, np.ones(3))):
        with pytest.raises(DirectInputError, match="哪幾個係數"):
            scored_room.objective.evaluate(dataclasses.replace(whole, computed_coefficients=bad), material, need_derivative=True)
    with pytest.raises(DirectInputError, match="聲壓導數"):  # 標明算了兩個，卻交來三個的格子
        scored_room.objective.evaluate(
            dataclasses.replace(whole, computed_coefficients=np.asarray([True, False, True])), material, need_derivative=True)


@pytest.mark.parametrize("moving", [np.ones(2, dtype=np.bool_), np.ones(3)], ids=["長度不對", "不是布林"])
def test_a_malformed_moving_mask_is_refused(scored_room: scoring.Case, moving: Mask) -> None:
    score = scored_room.objective.evaluate(scoring.sweep_at(scored_room), scoring.material_at(scored_room), need_derivative=True)
    assert score.partials is not None
    with pytest.raises(DirectInputError, match="會動的係數"):
        score.partials.for_slopes(moving)


# ---- 哪幾個係數會動 ----

def moving_by_hand(coefficients: SweepCoefficients) -> Mask:
    """考卷自己數：直接項，或任何一個材料面的任何一段，有一格不是零。"""
    direct = coefficients.direct_derivatives
    assert direct is not None
    found = np.any(direct != 0, axis=(0, 2))
    for item in coefficients.interfaces:
        for columns, values in item.segments:
            for place, column in enumerate(columns):
                found[column] |= bool(np.any(values[:, place] != 0))
    return np.asarray(found)


KINDS: dict[str, tuple[SurfaceMaterial, tuple[str, ...]]] = {
    "棉厚": (slabs._mounted(slabs._wool(0.075)), ("layer1.thickness_m",)),
    "孔徑": (slabs._perforated(0.125), ("layer1.hole_diameter_m",)),
    "空腔與孔徑": (slabs._perforated(0.125), ("layer3.thickness_m", "layer1.hole_diameter_m")),
}


def test_moving_coefficients_cover_both_kinds_of_slope() -> None:
    """會動的係數兩種來源都算：棉厚只走材料面那一份（而且每一段都算），板材的孔徑只走直接項。"""
    found = {name: slabs._model(*kind).evaluate(slabs._model(*kind).baseline, derivative=True) for name, kind in KINDS.items()}
    for name, item in found.items():
        assert item.moving_coefficients.tolist() == moving_by_hand(item).tolist() and item.moving_coefficients.any(), name
        assert not item.moving_coefficients.all(), name
    assert not np.any(found["棉厚"].direct_derivatives) and len(found["棉厚"].interfaces[0].segments) > 1
    assert not found["孔徑"].interfaces
    with pytest.raises(ValueError, match="沒有導數"):
        _ = slabs._model(*KINDS["棉厚"]).evaluate([0.075], derivative=False).moving_coefficients
