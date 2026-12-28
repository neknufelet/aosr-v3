"""#2208 GPU-M1：伴隨可以只算挑出來的係數；沒算的不當成零，會動卻沒算就拒收。

這一支看三個零件：求解那一側、評分的轉接點、「哪幾個係數會動」。答案一律跟「全部都算」的那一次逐位比。接成產品的一場搜尋在
``test_direct_active_search``。

``SweepResult.v1`` 的 ``dp_dc`` 只有兩種：沒有，或每一個係數一欄。只算一部分的住在另一格 ``active_derivatives``，拿欄要報名字；照舊寫法
直接取欄或乘整排權重的程式要當場出錯，不准默默讀到別人的那一欄。
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterator, Sequence
from types import SimpleNamespace
from typing import cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.gradient.direct_objective import DirectInputError
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.slab_coefficients import SweepCoefficients
from aosr.physics import direct_api
from aosr.physics.direct_api import BackendSettings, DirectContractError, DirectSolver, SweepResult, compare_along_sizes, compare_sweeps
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


def _only(count: int, *places: int) -> Mask:
    return np.isin(np.arange(count), places)


def _masks(count: int) -> dict[str, Mask]:
    """空集與整排都要：交回哪一種，看的是有沒有指定，不看挑了幾個。"""
    rng = np.random.default_rng(2208)
    return {"隨便挑四成": rng.random(count) < 0.4, "只有第 22 號": _only(count, 22), "不相連的三個": _only(count, 3, 9, 22), "只少一個": ~_only(count, count // 2),
            "空集": _only(count), "整排": np.ones(count, dtype=np.bool_)}


def _solved(material: str, active: Mask | None = None) -> SweepResult:
    room = adjoint._room(material)
    with DirectSolver() as solver:
        return solver.solve(dataclasses.replace(adjoint._request(room, solver.open_model(room.fixed), need=True), active_coefficients=active))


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
        assert whole.dp_dc is not None and whole.active_derivatives is None and set(worked) == {len(room.keys)}
        assert whole.dp_dc.shape == (*whole.pressure.shape, len(room.keys))
        for name, mask in _masks(len(room.keys)).items():
            worked.clear()
            solutions.clear()
            found = solver.solve(dataclasses.replace(request, active_coefficients=mask))
            part = found.active_derivatives
            assert found.dp_dc is None and part is not None and found.version == "SweepResult.v1", name
            assert part.mask.tolist() == mask.tolist() and part.indices.tolist() == np.flatnonzero(mask).tolist()
            assert part.keys == tuple(room.keys[index] for index in np.flatnonzero(mask)) and part.coefficient_keys == found.coefficient_keys
            assert not any(held.flags.writeable for held in (part.mask, part.indices, part.values))
            assert part.values.shape == (*whole.dp_dc.shape[:3], int(mask.sum())) and set(worked) == {int(mask.sum())}
            for row, (frequency, (forward, back)) in enumerate(zip(request.frequencies_hz, solutions, strict=True)):
                every = coefficient_sensitivity(forward, back, slabs_of_room.blocks(), slabs_of_room.scales(frequency))
                assert bits(part.values[row]) == bits(every[..., mask])
            assert bits(part.values) == bits(whole.dp_dc[..., mask]) and bits(found.pressure) == bits(whole.pressure)
            assert bits(found.residual) == bits(whole.residual) and found.refinement_steps == whole.refinement_steps


def test_a_result_without_derivatives_has_neither_kind() -> None:
    result = adjoint._solve(adjoint._room("volume"), need=False)
    assert result.dp_dc is None and result.active_derivatives is None


@pytest.mark.parametrize("places", [(22,), (3, 9, 22), (0,), (), tuple(range(24))], ids=["只選第 22 號", "不相連", "只選第 0 號", "空集", "整排都選"])
def test_old_style_readers_of_a_partial_result_fail_loudly(places: tuple[int, ...]) -> None:
    """照舊寫法取第 0 欄、照原鍵號取欄、乘整排權重、收縮、沿尺寸合起來：每一種都當場出錯，沒有一種拿得到數字。"""
    found, weights = _solved("cloth", _only(24, *places)), np.eye(24)[0]
    whole, held = cast(adjoint.Complex, found.dp_dc), cast(adjoint.Complex, found.active_derivatives)  # 舊寫法就是把它們當成整排的陣列
    readers: dict[str, Callable[[], object]] = {
        "取第 0 欄": lambda: whole[..., 0], "照原鍵號取": lambda: whole[0, 0, 0, 22], "乘整排權重": lambda: whole * weights,
        "權重乘它": lambda: weights * whole, "矩陣乘": lambda: whole @ weights, "收縮": lambda: np.einsum("fsrk,k->fsr", whole, weights),
        "看形狀": lambda: whole.shape, "整個物件乘": lambda: held * weights, "整個物件取欄": lambda: held[..., 0]}
    for name, read in readers.items():
        with pytest.raises((TypeError, ValueError, AttributeError)):
            pytest.fail(f"{name}：拿到了 {read()!r}")


def test_columns_are_taken_by_name_and_a_missing_one_is_refused() -> None:
    """拿欄要報名字：次序照問的，值逐位同全算；問到沒算的、不認得的、重複的都拒，點名是哪一個。"""
    whole, room = _solved("cloth"), adjoint._room("cloth")
    part = _solved("cloth", _only(24, 3, 9, 22)).active_derivatives
    assert part is not None and whole.dp_dc is not None
    for places in ((3, 9, 22), (22, 3), (9,), ()):
        assert bits(part.columns(tuple(room.keys[place] for place in places))) == bits(whole.dp_dc[..., list(places)])
    for asked, words in (((room.keys[3], room.keys[0]), room.keys[0]), (("nobody",), "nobody"), ((room.keys[9], room.keys[9]), "重複")):
        with pytest.raises(DirectContractError, match=words):
            part.columns(asked)


def test_the_first_version_never_carries_a_shortened_derivative() -> None:
    """``dp_dc`` 只收整排或沒有：少幾欄、只剩一欄、多一欄、少一軸都進不了結果；兩種一起帶、鍵不同名或不同序、形狀不合也拒。"""
    whole, part = _solved("cloth"), _solved("cloth", _only(24, 3, 9, 22))
    held, full = part.active_derivatives, whole.dp_dc
    assert held is not None and full is not None
    short = (full[..., [3, 9, 22]], full[..., :1], full[..., :0], np.concatenate((full, full[..., :1]), axis=-1), full[..., 0], full[:, :, :1], full[:1])
    for wrong in short:
        with pytest.raises(DirectContractError, match="每一個係數一欄"):
            dataclasses.replace(whole, dp_dc=wrong)
    with pytest.raises(DirectContractError, match="不能一起帶"):
        dataclasses.replace(part, dp_dc=full)
    keys = whole.coefficient_keys
    renamed, turned = (*keys[:-1], "someone/else"), (keys[1], keys[0], *keys[2:])
    for other in (renamed, turned):  # 一樣長、一樣的遮罩，名字或次序不同
        with pytest.raises(DirectContractError, match="係數"):
            dataclasses.replace(part, active_derivatives=dataclasses.replace(held, coefficient_keys=other))
        with pytest.raises(DirectContractError, match="係數"):
            dataclasses.replace(part, coefficient_keys=other)
    changes: tuple[Record, ...] = (
        {"mask": np.ones(3, dtype=np.bool_)}, {"mask": held.mask.astype(np.int64)}, {"mask": _only(24, 3, 9)}, {"values": held.values[..., :2]},
        {"values": np.asarray(held.values, dtype=np.complex64)}, {"values": held.values[0]}, {"coefficient_keys": (*keys[:-1], keys[0])})
    for change in changes:
        with pytest.raises(DirectContractError):
            dataclasses.replace(held, **change)  # type: ignore[arg-type]  # expires=2027-12-31 reason=故意給壞的一格
    for cut in (held.values[:1], held.values[:, :1], held.values[:, :, :1], np.swapaxes(held.values, 0, 1)):  # 聲壓齊全，只有子集導數少一塊
        with pytest.raises(DirectContractError, match="子集"):
            dataclasses.replace(part, active_derivatives=dataclasses.replace(held, values=cut))


CUTS: dict[str, Callable[[adjoint.Complex], adjoint.Complex]] = {
    "少兩頻": lambda array: array[:1], "少一支聲源": lambda array: array[:, :1], "少六個座位": lambda array: array[:, :, :1], "少一軸": lambda array: array[0],
    "多一軸": lambda array: array[None], "沒有頻率": lambda array: array[:0], "多一頻": lambda array: np.concatenate((array, array[:1])),
    "頻率與聲源對調": lambda array: np.swapaxes(array, 0, 1),
}


@pytest.mark.parametrize("kind", ["整排", "子集", "只有聲壓"])
@pytest.mark.parametrize("name", list(CUTS))
def test_a_result_that_does_not_fill_its_own_axes_is_refused(name: str, kind: str) -> None:
    """三份名單說了算：聲壓與導數一起少頻、少聲源、少座位或少一軸也建不起來，不會有缺一塊的結果拿去比出零差。"""
    cut, found = CUTS[name], _solved("cloth", _only(24, 3, 9, 22) if kind == "子集" else None)
    whole, held = found.dp_dc, found.active_derivatives
    assert found.pressure.shape == (3, 2, 7) == tuple(map(len, (found.frequencies_hz, found.sources, found.receivers)))
    changed: Record = {"pressure": cut(found.pressure)}
    if held is not None and cut(held.values).ndim == 4:  # 軸數不對的子集自己就建不起來；那時留著原本那一塊，看聲壓擋不擋
        changed["active_derivatives"] = dataclasses.replace(held, values=cut(held.values))
    elif whole is not None:
        changed["dp_dc"] = cut(whole) if kind == "整排" else None

    def built() -> SweepResult:
        return dataclasses.replace(found, **changed)  # type: ignore[arg-type]  # expires=2027-12-31 reason=故意給壞的一格

    with pytest.raises(DirectContractError, match="聲壓要照"):
        pytest.fail(f"建起來了，還能拿去比：{compare_sweeps(built(), built())}")


@pytest.mark.parametrize("axis", ["frequencies_hz", "sources", "receivers"])
def test_shortening_one_list_of_names_is_refused_too(axis: str) -> None:
    """反過來也一樣：陣列齊全、名單少一個，不知道哪一格是誰的。"""
    for active in (None, _only(24, 22)):
        found = _solved("cloth", active)
        with pytest.raises(DirectContractError, match="聲壓要照"):
            dataclasses.replace(found, **{axis: getattr(found, axis)[:-1]})


def test_callers_that_never_heard_of_the_new_field_still_build_results() -> None:
    """舊寫法不帶新的那一格照樣建得起來，兩種裝置照樣能比。"""
    whole = _solved("volume")
    old = {field.name: getattr(whole, field.name) for field in dataclasses.fields(SweepResult) if field.name != "active_derivatives"}
    again = SweepResult(**old)
    assert again.active_derivatives is None and compare_sweeps(again, whole).pressure.tolist() == [0.0] * len(whole.frequencies_hz)


@pytest.mark.parametrize(("change", "words"), [
    ({"active_coefficients": np.ones(3, dtype=np.bool_)}, "布林陣列"), ({"active_coefficients": np.ones(24, dtype=np.int64)}, "布林陣列"),
    ({"active_coefficients": np.ones(24, dtype=np.bool_), "need_derivative": False}, "沒有要導數")], ids=["長度不對", "不是布林", "沒要導數"])
def test_a_malformed_choice_of_coefficients_is_refused(change: Record, words: str) -> None:
    room = adjoint._room("cloth")
    assert len(room.keys) == 24
    with pytest.raises(DirectContractError, match=words):
        dataclasses.replace(adjoint._request(room, "m", need=True), **change)  # type: ignore[arg-type]  # expires=2027-12-31 reason=故意給壞的一格


def test_the_two_devices_are_only_compared_with_every_coefficient_computed() -> None:
    """裝置對照的兩支比較都不收只算一部分的結果，不管少算的在哪一邊；兩邊少算同一批、或挑了整排也不收，不會默默只比聲壓。"""
    room = adjoint._room("volume")
    with DirectSolver() as solver:
        request = adjoint._request(room, solver.open_model(room.fixed), need=True)
        whole, value = solver.solve(request), solver.solve(dataclasses.replace(request, need_derivative=False))
        part, every = (solver.solve(dataclasses.replace(request, active_coefficients=mask)) for mask in (~_only(22, 1), np.ones(22, dtype=np.bool_)))
    slope = np.ones((len(room.frequencies), len(room.keys), 2), dtype=np.complex128)
    assert compare_along_sizes(whole, whole, slope).tolist() == [[0.0, 0.0]] * len(room.frequencies)
    for ours, theirs in ((part, whole), (whole, part), (part, part), (part, value), (value, part), (every, whole), (every, every)):
        for compare in (compare_sweeps, functools.partial(compare_along_sizes, dc_dsize=slope)):
            with pytest.raises(DirectContractError, match="只算了一部分"):
                compare(ours, theirs)


# ---- 評分的轉接點：沒算的不是零 ----

def _partial(whole: scoring.Sweep, mask: Mask, **changed: object) -> direct_api.ActiveDerivatives:
    assert whole.dp_dc is not None
    given = {"coefficient_keys": whole.coefficient_keys, "mask": mask, "values": whole.dp_dc[..., mask]} | changed
    return direct_api.ActiveDerivatives(**given)  # type: ignore[arg-type]  # expires=2027-12-31 reason=逐格換成壞的


def _carrying(whole: scoring.Sweep, part: object, **changed: object) -> scoring.Sweep:
    """只算一部分的結果：聲壓與各軸照舊，整排的那一格空著，子集放在自己那一格。"""
    fields = {field.name: getattr(whole, field.name) for field in dataclasses.fields(whole)}
    return cast(scoring.Sweep, SimpleNamespace(**(fields | {"dp_dc": None, "active_derivatives": part} | changed)))


def test_scoring_marks_what_was_not_computed_and_refuses_to_use_it(scored_room: scoring.Case) -> None:
    """算過的那幾格逐位同全算；沒算的是非數字，不是零。材料導數碰到沒算的係數，只要有一格不是零就拒收；全是零才逐位同全算。"""
    whole, material, mask = scoring.sweep_at(scored_room), scoring.material_at(scored_room), np.asarray([True, False, True])
    full = scored_room.objective.evaluate(whole, material, need_derivative=True)
    part = scored_room.objective.evaluate(_carrying(whole, _partial(whole, mask)), material, need_derivative=True)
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


@pytest.mark.parametrize("mask", [(False, False, True), (False, False, False), (True, True, True)], ids=["只選最後一個", "空集", "整排都選"])
def test_scoring_puts_every_partial_column_back_where_it_belongs(scored_room: scoring.Case, mask: tuple[bool, ...]) -> None:
    """只選非首欄時，那一欄要回到自己的位置，不是第 0 欄；空集與整排都照樣算得完。"""
    whole, material, chosen = scoring.sweep_at(scored_room), scoring.material_at(scored_room), np.asarray(mask)
    full = scored_room.objective.evaluate(whole, material, need_derivative=True).partials
    part = scored_room.objective.evaluate(_carrying(whole, _partial(whole, chosen)), material, need_derivative=True).partials
    assert full is not None and part is not None and full.computed.all()
    assert bits(part.d_coefficient[:, chosen]) == bits(full.d_coefficient[:, chosen]) and np.isnan(part.d_coefficient[:, ~chosen]).all()
    assert part.computed.tolist() == [list(mask)] * len(whole.frequencies_hz)


def test_scoring_accepts_an_old_result_that_never_heard_of_partial_answers(scored_room: scoring.Case) -> None:
    """舊的全量 v1 物件沒有新的那一格：照收、當成每一個都算過，跟明寫「沒有子集」逐位相同。"""
    whole, material = scoring.sweep_at(scored_room), scoring.material_at(scored_room)
    assert not hasattr(whole, "active_derivatives")
    old = scored_room.objective.evaluate(whole, material, need_derivative=True).partials
    said = scored_room.objective.evaluate(_carrying(whole, None, dp_dc=whole.dp_dc), material, need_derivative=True).partials
    assert old is not None and said is not None and old.computed.all() and np.isfinite(old.d_coefficient).all()
    assert bits(old.d_coefficient) == bits(said.d_coefficient)


def test_scoring_checks_a_partial_answer_itself(scored_room: scoring.Case) -> None:
    """替身不經過 ``SweepResult`` 的檢查，評分自己也要核：縮短的 ``dp_dc``、兩種一起帶、同長異鍵、換過序、自稱算過卻沒有那一欄都拒收。"""
    whole, material, mask = scoring.sweep_at(scored_room), scoring.material_at(scored_room), np.asarray([True, False, True])
    assert whole.dp_dc is not None
    keys = whole.coefficient_keys
    part = _partial(whole, mask)

    def told(**changed: object) -> SimpleNamespace:
        said = {"coefficient_keys": keys, "mask": mask, "keys": part.keys, "indices": part.indices, "values": part.values, "columns": part.columns}
        return SimpleNamespace(**(said | changed))

    bad: dict[str, tuple[scoring.Sweep, str]] = {
        "縮短的整排": (_carrying(whole, None, dp_dc=whole.dp_dc[..., mask]), "聲壓導數"),
        "只剩一欄": (_carrying(whole, None, dp_dc=whole.dp_dc[..., :1]), "聲壓導數"),
        "兩種一起帶": (_carrying(whole, part, dp_dc=whole.dp_dc), "不能一起帶"),
        "同長異鍵": (_carrying(whole, _partial(whole, mask, coefficient_keys=("x", "y", "z"))), "係數鍵"),
        "同長換序": (_carrying(whole, _partial(whole, mask, coefficient_keys=(keys[2], keys[1], keys[0]))), "係數鍵"),
        "遮罩長度不對": (_carrying(whole, told(mask=mask[:2])), "哪幾個係數"),
        "遮罩不是布林": (_carrying(whole, told(mask=mask.astype(np.int64))), "哪幾個係數"),
        "自稱算過": (_carrying(whole, told(mask=np.ones(3, dtype=np.bool_))), keys[1]),
        "少交一欄": (_carrying(whole, told(columns=lambda asked: part.values[..., :1])), "聲壓導數"),
        "非有限": (_carrying(whole, _partial(whole, mask, values=np.full_like(part.values, np.nan))), "有限"),
        "都沒有": (_carrying(whole, None), "沒有導數"),
    }
    for name, (sweep, words) in bad.items():
        with pytest.raises(ValueError, match=words):
            pytest.fail(f"{name} 被收下了：{scored_room.objective.evaluate(sweep, material, need_derivative=True).objective_total}")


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
        with pytest.raises(ValueError, match="read-only"):  # 請求跟事後的檢查共用這一份，外面改得動就會兩邊一起漏
            item.moving_coefficients[:] = False
        assert item.moving_coefficients.any(), name
    assert not np.any(found["棉厚"].direct_derivatives) and len(found["棉厚"].interfaces[0].segments) > 1
    assert not found["孔徑"].interfaces
    with pytest.raises(ValueError, match="沒有導數"):
        _ = slabs._model(*KINDS["棉厚"]).evaluate([0.075], derivative=False).moving_coefficients
