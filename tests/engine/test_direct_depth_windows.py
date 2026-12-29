"""#2208 M2：總深只能在驗過的那一段裡連續走。係數那一支算出每一區現在走得到哪裡，找法的每一次試走都要守。

板材（穿孔、開槽、微穿孔）的總深跨過一刀是跳階，離刀不到 2 mm、或深到沒驗過的地方，斜率不能拿來走：就算那裡的真分數更好，
也只能由換樣板、取規格那種「整個換掉、拿真分數比」的試法過去。真分數都是考卷給的一條直線（越深越好、或越淺越好），
範圍的答案手算：切面 50／100／150／200 mm、離刀 2 mm，所以總深 125 mm 的穿孔板只能在 102～148 mm 之間走。
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from types import SimpleNamespace
from typing import cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.gradient import descent as search
from aosr.gradient import extra_depth
from aosr.gradient.direct_start import DirectChainObjective, DirectMaterials, search_plan
from aosr.gradient.direct_objective import DirectScore, FourRoutes, ScorePartials
from aosr.gradient.ties import Cells
from aosr.materials.slab_coefficients import SlabCoefficients, SweepCoefficients
from tests.engine import test_slab_coefficients as slabs
from tests.engine.test_direct_plan import START, _request, _scheme
from tests.engine.test_direct_search_kink import DESCENT, _Direct, _values

type Vector = NDArray[np.floating]
FULL_CUTS = (0.05, 0.10, 0.15, 0.20, 0.30)


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    """薄層係數只收雙精度；開關只在這一題裡，不留給同一個行程的別題。"""
    with jax.enable_x64(True):
        yield


def _only_direct(coefficients: SweepCoefficients, columns: tuple[int, ...], still: Sequence[bool], pull: Sequence[float]) -> extra_depth.KinkedGradient:
    """走產品自己那一支把斜率與總深範圍組起來；聲壓那一份給零，只剩 ``pull`` 這一格一個的直接項。"""
    nothing, every = np.zeros_like(coefficients.coefficients), np.ones(coefficients.coefficients.shape, dtype=np.bool_)
    score = SimpleNamespace(partials=ScorePartials(coefficients.frequencies_hz, coefficients.coefficient_keys, nothing, every, cast(FourRoutes, ())))
    owner = SimpleNamespace(_still=np.asarray(still, dtype=bool))
    return DirectChainObjective._slope(cast(DirectChainObjective, owner), cast(DirectScore, score), coefficients, columns, lambda _: np.asarray(pull))


def _pulled(model: SlabCoefficients, pull: Sequence[float]) -> _Direct:
    """真分數就是 ``pull`` 那條直線：每一格往哪邊走、走多遠都一直變好，跨過刀也一樣。"""
    return _Direct(lambda theta: 1.0 + float(np.asarray(pull) @ np.asarray(theta)),
                   lambda theta: _only_direct(model.evaluate(theta.tolist()), tuple(range(len(pull))), [False] * len(pull), pull))


def _walk(direct: _Direct, start: Sequence[float], high: float, *, steps: int = 6, ties: Cells = ()) -> search.DescentResult:
    theta = np.asarray(start)
    return search._descend(direct.objective(), theta, (np.zeros(theta.size), np.full(theta.size, high)),
                           DESCENT.model_copy(update={"initial_step": 0.03}), max_steps=steps, stop_on_gradient=False, tied_cells=ties)


# ---- 一塊貼材 ----

@pytest.mark.parametrize(("pull", "stops_at"), [(-3.0, 0.148), (3.0, 0.102)], ids=["往深處走", "往淺處走"])
def test_a_panel_never_walks_across_a_cut_even_when_the_far_side_scores_better(pull: float, stops_at: float) -> None:
    """總深 125 mm 的穿孔板：每一次試走都停在 102～148 mm 之間；刀的另一邊真分數更好也不走過去。"""
    model = slabs._model(slabs._perforated(0.125), ("layer3.thickness_m",))
    direct = _pulled(model, (pull,))
    found = _walk(direct, model.baseline, 0.15)
    beyond = np.asarray([0.1125 if pull < 0 else 0.0525])  # 總深 155 或 95 mm：刀的另一邊
    assert float(direct.score(beyond)) < min(_values(found))
    tried = [0.0425 + float(theta[0]) for theta in direct.full]
    assert len(tried) > 1 and all(0.102 - 1e-12 <= depth <= 0.148 + 1e-12 for depth in tried)
    assert 0.0425 + float(found.theta[0]) == pytest.approx(stops_at, abs=1e-12)


@pytest.mark.parametrize(("depth", "why"), [(0.151, "離 150 mm 那一刀 1 mm"), (0.22, "超過驗過的 200 mm")])
def test_a_panel_near_a_cut_or_beyond_the_verified_depth_does_not_move(depth: float, why: str) -> None:
    model = slabs._models({slabs.ZONE: (slabs._perforated(depth), ("layer3.thickness_m",))}, slabs._layout({slabs.ZONE: FULL_CUTS}))
    direct = _pulled(model, (-3.0,))
    found = _walk(direct, model.baseline, 0.25)
    assert found.theta.tolist() == list(model.baseline) and len(direct.full) == 1, why


def test_wool_walks_freely_up_to_the_verified_depth_and_stays_put_beyond_it() -> None:
    """純棉沒有跳階：50～200 mm 照走、跨刀也走；已經在 220 mm 的一步都不連續走，就算斜率說更厚更好。"""
    layout = slabs._layout({slabs.ZONE: FULL_CUTS})
    inside = slabs._models({slabs.ZONE: (slabs._mounted(slabs._wool(0.12)), ("layer1.thickness_m",))}, layout)
    direct = _pulled(inside, (-3.0,))
    assert _walk(direct, inside.baseline, 0.30).theta.tolist() == pytest.approx([0.20], abs=1e-12)
    assert max(float(theta[0]) for theta in direct.full) <= 0.20 + 1e-12
    outside = slabs._models({slabs.ZONE: (slabs._mounted(slabs._wool(0.22)), ("layer1.thickness_m",))}, layout)
    direct = _pulled(outside, (-3.0,))
    assert _walk(direct, outside.baseline, 0.30).theta.tolist() == [0.22] and len(direct.full) == 1


def test_trading_wool_for_cavity_at_the_edge_is_still_allowed() -> None:
    """管的是合計深度，不是逐格：總深貼在 200 mm 時，棉加厚、空腔減一樣多照走。"""
    lining = slabs._mounted(slabs._wool(0.10), slabs._air(0.10))
    model = slabs._models({slabs.ZONE: (lining, ("layer1.thickness_m", "layer2.thickness_m"))}, slabs._layout({slabs.ZONE: FULL_CUTS}))
    direct = _pulled(model, (-3.0, -1.0))
    found = _walk(direct, model.baseline, 0.18)
    assert float(found.theta[0]) > 0.15 and float(found.theta.sum()) == pytest.approx(0.20, abs=1e-12)
    assert all(float(theta.sum()) <= 0.20 + 1e-12 for theta in direct.full) and len(found.steps) > 2


def test_other_sizes_of_a_held_panel_still_move() -> None:
    """只釘會改總深的那幾格：離刀太近的穿孔板，孔徑照樣調得動。"""
    model = slabs._model(slabs._perforated(0.151), ("layer3.thickness_m", "layer1.hole_diameter_m"))
    direct = _pulled(model, (-3.0, -3.0))
    found = search._descend(direct.objective(), np.asarray(model.baseline), (np.zeros(2), np.asarray([0.25, 0.012])), DESCENT,
                            max_steps=2, stop_on_gradient=False)
    assert found.theta[0] == model.baseline[0] and found.theta[1] > model.baseline[1]


# ---- 綁定的兩片 ----

def _two(first: float, second: float, cuts: tuple[float, ...]) -> tuple[SlabCoefficients, str]:
    other = "xL"
    layout = slabs._layout({slabs.ZONE: FULL_CUTS, other: cuts})
    return slabs._models({slabs.ZONE: (slabs._perforated(first), ("layer3.thickness_m",)),
                          other: (slabs._perforated(second), ("layer3.thickness_m",))}, layout), other


@pytest.mark.parametrize(("cuts", "stops_at"), [(FULL_CUTS, 0.148), ((0.06, 0.14, 0.30), 0.138), ((0.06, 0.126, 0.30), 0.125)],
                         ids=["同一套切面", "另一片的刀較近", "另一片離刀太近"])
def test_two_tied_panels_keep_to_the_tighter_of_their_ranges(cuts: tuple[float, ...], stops_at: float) -> None:
    """兩面牆的刀不同：一起走到兩片都還沒跨刀為止；有一片動不得就兩片都不動。每一次試走兩片逐位相等。"""
    model, _ = _two(0.125, 0.125, cuts)
    direct = _pulled(model, (-3.0, -3.0))
    found = _walk(direct, model.baseline, 0.15, ties=((0, 1),))
    assert found.theta[0].tobytes() == found.theta[1].tobytes() and all(theta[0] == theta[1] for theta in direct.full)
    assert 0.0425 + float(found.theta[0]) == pytest.approx(stops_at, abs=1e-12)


# ---- 產品的一場搜尋 ----

@pytest.mark.parametrize(("start", "free", "total"), [((0.10, 0.12), False, 0.22), ((0.05, 0.05), True, 0.20)],
                         ids=["已經超過驗過的深度", "從 100 mm 往深處走"])
def test_a_built_in_wool_with_a_cavity_keeps_to_the_verified_depth(start: tuple[float, float], free: bool, total: float) -> None:
    """公開小房、內建 48K 棉加空腔，總深上限 300 mm：合計超過驗過的 200 mm 就不連續走，上限以內也到 200 mm 為止。"""
    scheme = _scheme()
    plan = search_plan(scheme, _request(scheme), source_version="probe")
    layout = slabs._layout({zone: plan.cuts_m.get(key, ()) for key, zone in plan.zones.items()}, cloth=False)
    materials = DirectMaterials(plan, layout, plan.designs)
    bounds, limits, pull = search.design_bounds(plan.designs), search.depth_limits(plan.designs), (0.0, -3.0)

    def slopes(theta: Vector) -> extra_depth.KinkedGradient:
        found, columns = materials.evaluate(np.asarray(theta, dtype=np.float64), derivative=True)
        return _only_direct(found, columns, (bounds[0] == bounds[1]).tolist(), pull)
    direct = _Direct(lambda theta: 1.0 - 3.0 * float(theta[1]), slopes)
    found = search.projected_descent(direct.objective(), np.asarray(start), bounds, DESCENT.model_copy(update={"initial_step": 0.03}), limits=limits)
    assert float(found.theta.sum()) == pytest.approx(total, abs=1e-12) and (len(direct.full) > 1) is free
    assert all(float(theta.sum()) <= total + 1e-12 for theta in direct.full)


def test_the_start_check_gets_every_adjustable_size_on_both_sides() -> None:
    """開跑前那把梯度尺收到的材料導數（#2208，e5657）：每個能連續調的尺寸往大、往小各一份，名字給人看；兩區的接縫對哪個尺寸都沒有份。"""
    from aosr.gradient.direct_start import start_theta

    scheme = _scheme()
    plan = search_plan(scheme, _request(scheme, searched={"x0@a": START, "x0@b": START}), source_version="probe")
    seams = tuple(f"between:x0.a|x0.b:{place}" for place in range(len(FULL_CUTS)))
    layout = slabs._layout({zone: FULL_CUTS if key.startswith("x0@") else () for key, zone in plan.zones.items()}, cloth=False, extra=seams)
    theta, rows = start_theta(plan.setup), (0, 7, 11)
    materials = DirectMaterials(plan, layout, plan.designs)
    found, whole = materials.slopes(theta, rows), materials.evaluate(theta, derivative=True)[0]
    assert found.names == tuple(f"x 起點牆（{zone} 區）的{size}" for zone in "ba" for size in ("棉厚", "空腔"))
    assert found.larger.tobytes() == whole.dc_dtheta("right")[list(rows)].tobytes()
    assert found.smaller.tobytes() == whole.dc_dtheta("left")[list(rows)].tobytes()
    assert np.any(found.larger != found.smaller, axis=(0, 1)).all()  # 起點總深 100 mm 正好在刀上：兩側走進不同的兩片
    seam = [layout.coefficient_keys.index(key) for key in seams]
    assert not found.larger[:, seam].any() and not found.smaller[:, seam].any() and whole.coefficients[:, seam].any()
    stuck = DirectMaterials(plan, layout, plan.designs)
    stuck.frozen = {1: "考卷：這一格不能連續調"}
    assert stuck.slopes(theta, rows).names == (found.names[0], *found.names[2:])


@pytest.mark.parametrize("locked", [(1,), (0, 2), (0, 1, 2, 3)], ids=["一個空腔", "兩個棉厚", "全部"])
def test_a_size_with_equal_bounds_is_left_out_of_the_start_check(locked: tuple[int, ...]) -> None:
    """上下界設成相同的尺寸這一場不准動：名字與兩側導數一起拿掉，其餘的逐位不動；材料值與搜尋用的那一份導數照舊。"""
    from aosr.gradient.direct_start import start_theta

    scheme, cells = _scheme(), [(zone, size) for zone in ("x0@b", "x0@a") for size in ("porous_m", "cavity_m")]
    at = {cell: (0.05, 0.05) if index in locked else (0.05, 0.1) for index, cell in enumerate(cells)}
    ranges = {zone: {"glass_wool_48k": {size: at[zone, size] for size in ("porous_m", "cavity_m")}} for zone in ("x0@a", "x0@b")}
    plan = search_plan(scheme, _request(scheme, searched={"x0@a": START, "x0@b": START}, ranges=ranges), source_version="probe")
    layout = slabs._layout({zone: FULL_CUTS if key.startswith("x0@") else () for key, zone in plan.zones.items()}, cloth=False)
    theta, rows, materials = start_theta(plan.setup), (0, 7, 11), DirectMaterials(plan, layout, plan.designs)
    (whole, columns), found = materials.evaluate(theta, derivative=True), materials.slopes(theta, rows)
    moving = [place for place in range(4) if place not in locked]
    assert columns == (0, 1, 2, 3) and np.any(whole.dc_dtheta("left"), axis=(0, 1)).all()  # 鎖死的格照樣算得出非零導數
    assert found.names == tuple(materials.words[place] for place in moving)
    assert found.larger.tobytes() == whole.dc_dtheta("right")[list(rows)][:, :, moving].tobytes()
    assert found.smaller.tobytes() == whole.dc_dtheta("left")[list(rows)][:, :, moving].tobytes()
    assert found.larger.shape == found.smaller.shape == (3, len(layout.coefficient_keys), len(moving))


def test_sizes_are_named_in_plain_words() -> None:
    """每一種可調的格都講得出是哪一面、哪一區、哪一個尺寸；牆的叫法跟方案輸入頁、斜牆分區同一套。"""
    from aosr.config.material_gradient import EXTRA_LABELS, WOOL_FIELDS
    from aosr.gradient.direct_start import _WALL_WORDS, size_words
    from aosr.gradient.surface_design import SurfaceDesign
    from aosr.gui.labels import WALLS
    from aosr.gui.wall_words import CORNER_WORDS

    assert _WALL_WORDS == WALLS | CORNER_WORDS
    fields = (*EXTRA_LABELS, *WOOL_FIELDS)
    design = SimpleNamespace(surface_id="back_left@z2", thickness_variable="layer3.thickness_m", cavity_variable="layer4.thickness_m",
                             variables=("layer3.thickness_m", "layer4.thickness_m", *(f"layer1.{field}" for field in fields)))
    floor = SimpleNamespace(surface_id="floor", thickness_variable="layer1.thickness_m", cavity_variable=None, variables=("layer1.thickness_m",))
    words = size_words(cast("list[SurfaceDesign]", [design, floor]))
    assert words[:4] == tuple(f"左後斜牆（z2 區）的{size}" for size in ("棉厚", "空腔", "第 1 層的板厚", "第 1 層的縫寬"))
    assert words[-2:] == ("左後斜牆（z2 區）的棉的流阻率", "地板的棉厚") and len(set(words)) == len(words)


# ---- 投影自己 ----

def _nearest(values: Vector, low: Vector, high: Vector, least: float, most: float) -> Vector:
    """另一條路：對分位移量求同一個最近點，不走產品那支。"""
    def moved(shift: float) -> Vector:
        return cast(Vector, np.clip(values - shift, low, high))
    total = float(moved(0.0).sum())
    if least <= total <= most:
        return moved(0.0)
    target, left, right = (most if total > most else least), -2.0, 2.0
    for _ in range(200):
        middle = (left + right) / 2.0
        left, right = (middle, right) if float(moved(middle).sum()) > target else (left, middle)
    return moved((left + right) / 2.0)


def test_the_projection_onto_a_total_depth_band_is_the_nearest_point() -> None:
    """2～4 格、任意盒子與範圍：跟對分法求的最近點一樣，且一定在盒子裡、合計在範圍裡。"""
    random = np.random.default_rng(2208)
    for _ in range(400):
        size = int(random.integers(1, 5))
        low = random.uniform(0.0, 0.05, size)
        high = low + random.uniform(0.0, 0.15, size) * random.integers(0, 2, size)
        here = low + random.uniform(0.0, 1.0, size) * (high - low)
        least, most = float(here.sum()) - random.uniform(0.0, 0.03), float(here.sum()) + random.uniform(0.0, 0.03)
        moved = here + random.normal(0.0, 0.2, size)
        span = extra_depth.DepthSpan("試", tuple(range(size)), 0.01, least + 0.01, most + 0.01)
        found = extra_depth.within_span(moved, np.clip(moved, low, high), low, high, span)
        assert np.all((low <= found) & (found <= high)) and least - 1e-12 <= float(found.sum()) <= most + 1e-12
        assert found == pytest.approx(_nearest(moved, low, high, least, most), abs=1e-10)


@pytest.mark.parametrize("change", [
    {"cells": (0, 0)}, {"cells": (5,)}, {"cells": ()}, {"low_m": 0.3, "high_m": 0.2}, {"high_m": float("nan")}],
    ids=["格號重複", "格號在外面", "沒有格", "上下顛倒", "不是數字"])
def test_malformed_depth_ranges_are_refused(change: dict[str, object]) -> None:
    span = extra_depth.DepthSpan("x0", (0, 1), 0.0, 0.1, 0.2)._replace(**change)  # type: ignore[arg-type]  # expires=2027-12-31 reason=故意給壞的格子
    with pytest.raises(ValueError, match="總深"):
        extra_depth.checked_kinks(extra_depth.KinkedGradient(np.zeros(2), (), (span,)), 2)


def test_a_cell_that_cannot_move_is_not_pushed_by_the_total_limit() -> None:
    """不能連續調的棉厚，旁邊的空腔想加深到超過總深上限：投影只准縮空腔，不准把棉一起推薄。"""
    direct = _Direct(lambda theta: -float(theta[1]), lambda theta: extra_depth.KinkedGradient(np.asarray([0.0, -3.0]), pinned=(0,)))
    limit = search.DepthLimit(0, 1, 0.2)
    found = search.projected_descent(direct.objective(), np.asarray([0.1, 0.05]), (np.zeros(2), np.full(2, 0.3)),
                                     DESCENT.model_copy(update={"initial_step": 0.1}), limits=(limit,))
    assert found.theta.tolist() == pytest.approx([0.1, 0.1], abs=1e-12) and all(theta[0] == 0.1 for theta in direct.full)


def test_ranges_do_not_change_a_walk_that_never_meets_them() -> None:
    """範圍寬到碰不到時，每一步逐位同沒有範圍的那一條。"""
    def run(spans: tuple[extra_depth.DepthSpan, ...]) -> search.DescentResult:
        def slopes(theta: Vector) -> extra_depth.KinkedGradient:
            return extra_depth.KinkedGradient(np.asarray([2.0 * (theta[0] - 0.12), 2.0 * (theta[1] - 0.04)]), (), spans)
        score: Callable[[Vector], float] = lambda theta: float((theta[0] - 0.12) ** 2 + (theta[1] - 0.04) ** 2)
        return search.projected_descent(_Direct(score, slopes).objective(), np.asarray([0.05, 0.1]), (np.zeros(2), np.full(2, 0.3)),
                                        DESCENT.model_copy(update={"initial_step": 0.2, "max_steps": 12}), limits=(search.DepthLimit(0, 1, 0.3),))
    plain, ranged = run(()), run((extra_depth.DepthSpan("x0", (0, 1), 0.0, 0.0, 0.5),))
    assert [step.theta for step in ranged.steps] == [step.theta for step in plain.steps] and len(plain.steps) > 3
