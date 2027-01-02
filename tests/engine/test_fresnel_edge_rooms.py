"""#702 房間層級的板邊考卷：五條界線、厚沙發、斜天雲、多件、貼天花板雙穿、斜牆房、直達硬判。

全部從報表路徑表與早期路的產品入口進；獨立答案用 ``_fresnel_edge_cases`` 的數值積分。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from aosr.geometry.furniture import FaceDirection, Vec3
from aosr.geometry.shoebox import Point, Wall
from aosr.physics.geometric_lane import GeometricEarlyResult, solve_geometric_early_lane
from aosr.physics.plan_report_paths import plan_path_table
from aosr.geometry.report_furniture import AbsoluteFurniture
from aosr.physics.report_path_table import PathTableData
from tests.engine import _fresnel_edge_cases as cases
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan

Build = Callable[[float], tuple[AbsoluteFurniture, ...]]
HALF_STEP_M = 2e-4  # 界線兩側各 0.2 mm
# 暫定，合併前請 Florian 核准：家具挪 0.4 mm，任一頻率的路徑聲壓倍率、或早期總聲壓相對直達的最大變化。
FACTOR_STEP_LIMIT = 0.01

# 稽核的五條界線：（名字, 位置 → 家具, 界線位置 m）。喇叭在 x=1，所以方案的前後距離都加 1。
BOUNDARIES: tuple[tuple[str, Build, float], ...] = (
    ("desk_reflection_far_edge", lambda x: (cases.desk(x),), 1.3),
    ("desk_blocks_floor", lambda x: (cases.desk(x),), 1.425),
    ("cloud_reflection", lambda x: (cases.cloud(x),), 1.4),
    ("cloud_blocks_ceiling", lambda x: (cases.cloud(x),), 2.9 + 1.0 / 30.0),
    ("desk_reflection_near_edge", lambda x: (cases.desk(x),), 2.0),
)
IDS = [name for name, _build, _edge in BOUNDARIES]
OCTAVES = tuple(62.5 * 2.0 ** step for step in range(8))


def _row_amplitudes(data: PathTableData) -> dict[tuple[object, ...], cases.FloatArray]:
    """每一列的相對直達聲壓振幅；鍵是牆面序列或家具面。"""
    return {(row.wall_sequence, row.furniture_id, row.furniture_face):
            np.sqrt(np.asarray(row.relative_direct_energy)) for row in data.rows}


def _high_mean(factor: cases.FloatArray) -> float:
    """4 kHz 以上的平均；單一頻率的漣波不算漏聲。"""
    return float(np.mean(factor[np.asarray(cases.AXIS) > 4000.0]))


def _largest_row_step(tables: Sequence[PathTableData]) -> float:
    """相鄰兩張表之間任一列任一頻率最大的變化；某一邊沒有的列當 0。"""
    worst = 0.0
    for before, after in zip(tables, tables[1:]):
        a, b = _row_amplitudes(before), _row_amplitudes(after)
        assert a and b
        for key in a.keys() | b.keys():
            zero = np.zeros(len(before.frequencies_hz))
            worst = max(worst, float(np.max(np.abs(a.get(key, zero) - b.get(key, zero)))))
    return worst


def _early(items: Sequence[AbsoluteFurniture], source: Point = cases.SOURCE) -> GeometricEarlyResult:
    return solve_geometric_early_lane(
        source_model=cases.OMNI, room=cases.ROOM, source=source, receiver=cases.RECEIVER,
        sound_speed_m_s=cases.SPEED, rho_c_pa_s_per_m=cases.RHO_C, frequencies_hz=cases.AXIS,
        impedance_by_wall={wall.wall_name(): cases.WALL_Z for wall in Wall.all()},
        furniture=cases.lane(items) if items else None)


# ── 五條界線 ──


@pytest.mark.parametrize(("name", "build", "edge"), BOUNDARIES, ids=IDS)
def test_boundary_rows_are_continuous_up_to_third_order(name: str, build: Build, edge: float) -> None:
    """三階以內每一列（牆面與家具）跨過界線 0.4 mm 都連續；舊模型整條開關。"""
    tables = [cases.table(build(edge + shift), order=3) for shift in (-HALF_STEP_M, HALF_STEP_M)]
    assert _largest_row_step(tables) < FACTOR_STEP_LIMIT, name


@pytest.mark.parametrize(("name", "build", "edge"), BOUNDARIES, ids=IDS)
def test_boundary_early_pressure_is_continuous(name: str, build: Build, edge: float) -> None:
    """能量那一路：早期總聲壓（相對直達）跨過界線 0.4 mm 的變化在上限內。"""
    before, after = (_early(build(edge + shift)) for shift in (-HALF_STEP_M, HALF_STEP_M))
    assert before.direct_energy == after.direct_energy
    change = np.abs(np.asarray(after.geometric_pressure) - np.asarray(before.geometric_pressure))
    assert float(np.max(change / np.sqrt(np.asarray(before.direct_energy)))) < FACTOR_STEP_LIMIT, name


# ── 遮擋對獨立積分：薄板一面、厚沙發兩面 ──


def _floor_occlusion(low: Vec3, high: Vec3, frequency: float) -> float:
    """一階地板反射被盒子 ``low``～``high`` 擋的倍率；地板上的反射點手算。"""
    source, receiver = cases.SOURCE.as_tuple(), cases.RECEIVER.as_tuple()
    t = source[2] / (source[2] + receiver[2])
    hit = (source[0] + t * (receiver[0] - source[0]), source[1] + t * (receiver[1] - source[1]), 0.0)
    return cases.integrated_occlusion((source, hit, receiver), low, high, frequency)


@pytest.mark.parametrize("near", (1.05, 1.2, 1.36, 2.2))
def test_panel_occlusion_matches_independent_integration(near: float) -> None:
    """3 cm 桌板：倍率是 min(1,|1−W|)，距離用整條折線攤平後的兩段；2.2 那一組擋的是上行段。"""
    expected = [_floor_occlusion((near, 1.0, 0.69), (near + 0.7, 3.0, 0.72), f) for f in OCTAVES]
    assert min(expected) < 0.3
    actual = cases.wall_factor((cases.desk(near),), ("floor",), frequencies=OCTAVES)
    assert np.allclose(actual, expected, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("front", (1.3, 1.4, 1.4 + 7.0 / 120.0, 1.6, 1.8, 1.99))
def test_thick_sofa_occlusion_adds_the_entered_faces(front: float) -> None:
    """0.65 m 沙發：頂面與前面都是下行段的受光面，W 先相加再取 |1−W|；前面含地板下的鏡像（−H～H）。"""
    expected = [_floor_occlusion((front, 1.0, -0.65), (front + 0.9, 3.0, 0.65), f) for f in OCTAVES]
    actual = cases.wall_factor((cases.sofa(front),), ("floor",), frequencies=OCTAVES)
    assert np.allclose(actual, expected, rtol=0.0, atol=1e-9)


def test_sofa_does_not_leak_through_a_ridge_or_under_the_front_edge() -> None:
    """聲線正好擦過頂面與前面共用的稜線、或反射點正好在前緣：高頻平均都要擋住，漏掉一半的話會在 0.5 附近。"""
    for front in (1.0 + 11.0 / 24.0, 2.0):
        assert _high_mean(cases.wall_factor((cases.sofa(front),), ("floor",))) < 0.2, front


def test_sofa_occlusion_is_continuous_while_it_slides() -> None:
    """沙發從擋不到一路推到整個擋住再推出去：每挪 1 mm 的變化都小，兩個端點真的是一通一擋。"""
    high = (500.0, 2000.0, 8000.0)

    def floor(front: float) -> cases.FloatArray:
        return cases.wall_factor((cases.sofa(front),), ("floor",), frequencies=high)

    positions = np.arange(1.2, 2.8, 1e-3).tolist()
    assert cases.largest_step(floor, positions) < 0.05
    assert floor(2.0)[-1] < 0.2 < 0.9 < floor(2.8)[-1]


# ── 斜天雲 ──


@pytest.mark.parametrize("tilt", (-12.0, 12.0))
def test_tilted_cloud_is_continuous_while_it_slides(tilt: float) -> None:
    """斜天雲沿 x 滑過整段：自己的反射列與天花板遮擋每挪 2 mm 都小，而且兩個效果都真的出現過。"""
    high = (500.0, 2000.0, 8000.0)
    tables = [cases.table((cases.cloud(float(x), tilt=tilt),), frequencies=high) for x in np.arange(1.0, 3.2, 2e-3)]
    assert _largest_row_step(tables) < 0.05
    ceiling = [cases.wall_row(one, ("ceiling",)) for one in tables]
    clear = cases.wall_row(cases.table((), frequencies=high), ("ceiling",))
    assert clear is not None
    levels = [0.0 if row is None else (row.relative_direct_energy[-1] / clear.relative_direct_energy[-1]) ** 0.5
              for row in ceiling]
    assert min(levels) < 0.15 and max(levels) > 0.85


# ── 多件家具 ──


def test_different_furniture_factors_multiply() -> None:
    """桌板擋下行段、茶几擋上行段：兩件一起的倍率是各自倍率相乘，而且兩件都是半擋。"""
    desk = cases.desk(1.4)
    table = cases.item("coffee_table", (0.6, 0.8, 0.04), (2.33 + 0.3, 1.8, 0.36), name="table")
    alone = [cases.wall_factor((one,), ("floor",)) for one in (desk, table)]
    for row in alone:
        assert np.any((row > 0.2) & (row < 0.8))
    assert np.allclose(cases.wall_factor((desk, table), ("floor",)), alone[0] * alone[1], rtol=1e-12, atol=0.0)


def test_furniture_reflection_fades_behind_another_item() -> None:
    """桌面反射被上方層板擋住也走同一套係數：層板邊緣跨過入射段 0.4 mm 不跳，完全遮住時高頻剩很少。"""
    def top(near: float, *, shelf: bool = True) -> cases.FloatArray:
        items = [cases.desk(1.3, length=1.4)]
        if shelf:
            items.append(cases.item("desk", (0.8, 1.2, 0.02), (near + 0.4, 1.6, 0.94), name="shelf"))
        row = next((row for row in cases.table(items).rows
                    if row.furniture_id == "desk" and row.furniture_face == FaceDirection.TOP), None)
        return np.zeros(len(cases.AXIS)) if row is None else np.sqrt(np.asarray(row.relative_direct_energy))

    assert cases.largest_step(top, (1.5 - HALF_STEP_M, 1.5 + HALF_STEP_M)) < FACTOR_STEP_LIMIT
    open_path, half, covered = top(1.5, shelf=False), top(1.5), top(1.1)
    assert abs(_high_mean(half / open_path) - 0.5) < 0.1
    assert _high_mean(covered / open_path) < 0.35


# ── 貼近天花板：同一片板去回各穿一次 ──


def test_cloud_against_the_ceiling_is_one_obstacle_not_two() -> None:
    """天雲越貼越近天花板、最後貼齊：倍率連續收斂；反射點在板緣時高頻剩一半，不是四分之一，也不是整條刪。"""
    def ceiling(gap: float, *, center: float = 1.4) -> cases.FloatArray:
        cloud = cases.cloud(center, bottom=3.0 - 0.02 - gap, thick=0.02)
        return cases.wall_factor((cloud,), ("ceiling",))

    gaps = (4e-4, 2e-4, 1e-4, 1e-5, 0.0)
    assert cases.largest_step(ceiling, gaps) < FACTOR_STEP_LIMIT
    assert abs(_high_mean(ceiling(0.0)) - 0.5) < 0.1
    assert _high_mean(ceiling(0.0, center=2.0)) < 0.2
    assert cases.largest_step(lambda x: ceiling(1e-3, center=x), (1.4 - HALF_STEP_M, 1.4 + HALF_STEP_M)
                              ) < FACTOR_STEP_LIMIT


# ── 同一件家具，去回兩段從不同面各穿一次（PR #2002 第 1 輪審查反例） ──


def _double_pass(lift: float) -> tuple[AbsoluteFurniture, Point, Point]:
    """沙發 1.4×2 m；x0 牆反射點 (0,2,z)：去程從 −y 面穿進、回程從 −x 面穿進。``lift`` 把沙發、聲源、耳朵一起墊高。"""
    sofa = cases.item("sofa", (1.4, 2.0, 0.65 + lift), (0.9, 2.46, 0.0))
    return sofa, Point(1.5, 1.1, 0.45 + lift), Point(3.0, 3.8, 0.45 + lift)


@pytest.mark.parametrize("lift", (0.0, 0.55))
def test_same_sofa_entered_on_two_legs_through_different_faces_still_blocks(lift: float) -> None:
    """兩次穿越各自擋得很多，取擋得最多的那一次；舊寫法把兩個 W 加在一起，倍率回到 1（0 dB）。"""
    sofa, source, receiver = _double_pass(lift)
    frequencies = (4000.0, 8000.0, 1e9)
    low, high = (0.2, 1.46, -(0.65 + lift)), (1.6, 3.46, 0.65 + lift)
    line = (source.as_tuple(), (0.0, 2.0, source.z), receiver.as_tuple())
    # 獨立數值積分的段數跟頻率成正比，1 GHz 只核產品值（極限測試），不拿手算。
    expected = [cases.integrated_occlusion(line, low, high, f) for f in frequencies[:2]]
    actual = cases.wall_factor((sofa,), ("x0",), frequencies=frequencies, source=source, receiver=receiver)
    assert np.allclose(actual[:2], expected, rtol=0.0, atol=1e-9)
    assert actual[0] < 0.4 and actual[1] < 0.3 and actual[2] < 0.01
    data = cases.table((sofa,), source=source, receiver=receiver)
    assert data.blocked_wall_paths == (("x0",),)
    assert data.blocked_wall_path_loss_db is not None and data.blocked_wall_path_loss_db[0] > 3.0


def test_tilted_cloud_extension_plane_through_the_ceiling_hit_is_continuous() -> None:
    """15° 斜天雲的底面延伸平面正好經過天花板反射點：挪 0.4 mm 不跳（舊寫法沿線段找穿越，去回兩次一起出現或消失，
    跳 0.218；PR #2002 返工改沿攤平直線找）。"""
    from aosr.physics.fresnel_edge import transmission_factors

    line = [(1.0, 3.0, 1.2), (2.0, 3.35, 3.0), (3.0, 3.7, 1.2)]
    center = 3.35 - 0.4 / np.tan(np.deg2rad(15.0))

    def factor(shift: float) -> cases.FloatArray:
        cloud = cases.cloud(2.0, tilt=15.0, center_y=center + shift, bottom=2.6)
        box = cases.lane((cloud,)).furniture[0].box
        return np.asarray(transmission_factors([line], [box], cases.AXIS, c=cases.SPEED, margin_m=1e-12)[0],
                          dtype=np.float64)

    assert cases.largest_step(factor, (-HALF_STEP_M, HALF_STEP_M)) < FACTOR_STEP_LIMIT


CORNER_PATHS = ((0, -1, 0, -1, 0, 1), (0, -1, 0, -1, 1, -1))  # 先 y0／x0 牆角二階、再加天花板的三階
# 沙發 0.5×1 m 的底心：貼 x0 牆、離 x0 牆 1e-6 m、離 5 cm，以及同時貼 x0 與 y0 兩面牆、正好塞在牆角。
CORNER_SOFAS = {"flush": (0.25, 1.5), "gap_1e-6": (0.25 + 1e-6, 1.5), "gap_5cm": (0.30, 1.5), "in_corner": (0.25, 0.5)}


@pytest.mark.parametrize("height", (1.25, 0.65))
@pytest.mark.parametrize("where", CORNER_SOFAS)
def test_corner_path_with_a_vanishing_middle_leg_is_continuous(height: float, where: str) -> None:
    """座位挪過牆角對角線（h 從負到正）：兩次牆反射之間的中段縮到 0 再長回來、兩面牆先後對調。那一段極短的中段
    沿直線往房外延伸不准撞到沙發面的延伸平面；兩側與正中三點連續（PR #2002 第 2 輪審查反例：沙發貼 x0 牆、中段
    3.5e-9 m，325 Hz 從 0.980 跳到 0.799）。塞在牆角的沙發：1.25 m 高時聲線真的穿過它，0.65 m 時從它上方 0.55 m
    經過；都不准除以零或出 NaN。單點軸與核准的密軸都要連續。"""
    from aosr.config.frequency_axis import GEOMETRIC_BAND_FREQUENCIES_HZ
    from aosr.physics.furniture_paths import room_path_transmission
    from aosr.physics.room_paths import image_source_paths

    source = Point(1.0, 1.0, 1.2)
    sofa = cases.item("sofa", (0.5, 1.0, height), (*CORNER_SOFAS[where], 0.0))
    furniture = cases.lane((sofa,), (325.0,))

    def factor(h: float, axis: tuple[float, ...]) -> cases.FloatArray:
        receiver = Point(3.0, 3.0 + h, 1.2)
        paths = [path for path in image_source_paths(cases.ROOM, source, receiver, cases.SPEED, max_order=3)
                 if path.identity in CORNER_PATHS]
        assert len(paths) == len(CORNER_PATHS)
        return np.asarray(room_path_transmission(paths, source.as_tuple(), receiver.as_tuple(), furniture.furniture,
                                                 axis, c=cases.SPEED, margin_m=furniture.margin_m), dtype=np.float64)

    for axis in ((325.0,), GEOMETRIC_BAND_FREQUENCIES_HZ):
        middle = factor(0.0, axis)
        for h in (1e-10, 1e-8, HALF_STEP_M):
            for side in (-h, h):
                row = factor(side, axis)
                assert np.all(np.isfinite(row))
                assert float(np.max(np.abs(row - middle))) < FACTOR_STEP_LIMIT, (len(axis), side)


# 其他稜與三面牆角：（家具, 聲源, 座位 → h, 路徑打到的牆）。座位沿對角線挪，兩次（三次）反射之間的段縮到 0 再長回來。
EDGE_CASES = {
    "floor_x0_edge_sofa_against_wall": (("sofa", (0.5, 1.0, 0.65), (0.25, 2.0, 0.0)), (1.0, 1.0, 1.0),
                                        (2.0, 3.0, 2.0), ("floor", "x0")),
    "ceiling_x0_edge_cloud_in_the_corner": (("ceiling_cloud", (1.2, 1.2, 0.05), (0.6, 2.0, 2.95)), (1.0, 1.0, 2.0),
                                            (2.0, 3.0, 1.0), ("ceiling", "x0")),
    "floor_x0_y0_corner_sofa_in_the_corner": (("sofa", (0.5, 1.0, 0.65), (0.25, 0.5, 0.0)), (1.0, 1.0, 1.0),
                                              (2.0, 2.0, 2.0), ("floor", "x0", "y0")),
}


@pytest.mark.parametrize("name", EDGE_CASES)
def test_edge_and_triple_corner_paths_with_a_vanishing_middle_leg_are_continuous(name: str) -> None:
    """地板與 x0 的稜（貼地沙發貼牆，反射點落在沙發貼牆的那一面上）、天花板與 x0 的稜（天雲貼頂又貼牆）、x0／y0／
    地板三面牆角（沙發塞在角落）：座位沿對角線挪 ±1e-10、±1e-8、±0.2 mm 都跟正中連續。地板那一格守的是極短段
    方向只準到捨入誤差、地板鏡像併段沒併上時多擋 0.329（PR #2002 第 2 輪補掃）；天雲那一格舊寫法對正中差 0.033。"""
    from aosr.config.frequency_axis import GEOMETRIC_BAND_FREQUENCIES_HZ
    from aosr.physics.furniture_paths import room_path_transmission
    from aosr.physics.room_paths import image_source_paths

    (kind, size, bottom), source_at, receiver_at, walls = EDGE_CASES[name]
    source = Point(*source_at)
    furniture = cases.lane((cases.item(kind, size, bottom),), (325.0,))

    def factor(h: float, axis: tuple[float, ...]) -> cases.FloatArray:
        receiver = Point(receiver_at[0], receiver_at[1], receiver_at[2] + h)
        paths = [path for path in image_source_paths(cases.ROOM, source, receiver, cases.SPEED, max_order=3)
                 if tuple(sorted(wall for wall, _, _ in path.bounce_cells)) == walls]
        assert len(paths) == 1
        return np.asarray(room_path_transmission(paths, source.as_tuple(), receiver.as_tuple(), furniture.furniture,
                                                 axis, c=cases.SPEED, margin_m=furniture.margin_m), dtype=np.float64)

    for axis in ((325.0,), GEOMETRIC_BAND_FREQUENCIES_HZ):
        middle = factor(0.0, axis)
        for h in (1e-10, 1e-8, HALF_STEP_M):
            for side in (-h, h):
                row = factor(side, axis)
                assert np.all(np.isfinite(row))
                assert float(np.max(np.abs(row - middle))) < FACTOR_STEP_LIMIT, (len(axis), side)


def test_panel_against_a_side_wall_stays_finite_and_continuous() -> None:
    """側牆邊一片直立薄盒（貼地、離牆 0～0.4 mm）：側牆反射去回各穿一次，結果有限、連續。"""
    def side(gap: float) -> cases.FloatArray:
        board = cases.item("sofa", (1.0, 0.05, 1.5), (2.0, 0.025 + gap, 0.0), name="board")
        return cases.wall_factor((board,), ("y0",), frequencies=OCTAVES)

    rows = [side(gap) for gap in (4e-4, 2e-4, 0.0)]
    assert all(np.all((row >= 0.0) & (row <= 1.0)) for row in rows)
    assert cases.largest_step(side, (4e-4, 2e-4, 0.0)) < FACTOR_STEP_LIMIT
    assert 0.0 < rows[-1][0] and rows[-1][-1] < 0.2


# ── 非長方形房 ──


@pytest.mark.parametrize(("name", "build", "edge"), BOUNDARIES, ids=IDS)
def test_cut_room_path_table_is_continuous(name: str, build: Build, edge: float) -> None:
    """後兩角切掉的房間：同五條界線每一列都連續。"""
    plan = _plan(back_left=BACK_CUT, back_right=BACK_CUT)

    def built(items: tuple[AbsoluteFurniture, ...]) -> PathTableData:
        return plan_path_table(
            plan=plan, room_m=cases.ROOM, source=cases.SOURCE, receiver=cases.RECEIVER, sound_speed_m_s=cases.SPEED,
            density_kg_m3=cases.DENSITY, materials_by_wall=cases.WALLS, frequencies_hz=cases.AXIS,
            scattering_coefficient=(0.1,) * len(cases.AXIS), reflection_order_k=2, source_model=cases.OMNI,
            furniture=cases.lane(items))

    tables = [built(build(edge + shift)) for shift in (-HALF_STEP_M, HALF_STEP_M)]
    assert any({"back_left", "back_right"} & set(row.wall_sequence) for row in tables[0].rows)
    assert _largest_row_step(tables) < FACTOR_STEP_LIMIT, name


# ── 直達硬判、沒有家具 ──


def test_direct_path_is_still_all_or_nothing() -> None:
    """控制組（新舊都綠）：板頂比直達線低 0.2 mm 直達逐位不變，高 0.2 mm 整份拒收。"""
    def panel(top: float) -> tuple[AbsoluteFurniture, ...]:
        return (cases.item("desk", (0.4, 1.5, 0.03), (2.0, 1.7, top - 0.03), name="desk"),)

    below, empty = _early(panel(1.2 - HALF_STEP_M)), _early(())
    assert below.direct_energy == empty.direct_energy
    assert set(cases.table(panel(1.2 - HALF_STEP_M)).rows[0].relative_direct_energy) == {1.0}
    for solve in (_early, cases.table):
        with pytest.raises(ValueError, match="家具擋住"):
            solve(panel(1.2 + HALF_STEP_M))


def test_room_without_furniture_never_touches_the_edge_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """控制組（新舊都綠）：沒有家具時整條路不呼叫板邊模組；逐位不變另由既有主線答案與前後快照核對。"""
    from aosr.physics import furniture_paths

    before_table, before_lane = cases.table((), order=2), _early(())

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("沒有家具不該算板邊係數")

    monkeypatch.setattr(furniture_paths, "transmission_factors", refuse, raising=False)
    monkeypatch.setattr(furniture_paths, "reflection_factor", refuse, raising=False)
    assert cases.table((), order=2) == before_table
    assert _early(()) == before_lane
