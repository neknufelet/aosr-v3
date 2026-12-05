"""票 #1468：長方體補算窗的第 4～8 階逐條守數（「高階守數」）。

**獨立參考。** 兩支住 ``blueprint/`` 的獨立程式，都不 import 產品：
``reference_room_geometry.enumerate_identities`` 獨立列舉 identity 六元組；
``reference_amplitude_check.recompute_path`` 只用標準庫重算一條路徑的距離（平方和開根號）、
整面牆反射乘積（``R = (Z·cosθ − ρc)/(Z·cosθ + ρc)``、攤開直線的 cos、同面 ``r ** count`` 連乘）
與路徑壓力（``(1/dist)·refl·exp(−iωτ)``，``τ = dist/c``）。延遲＝距離／聲速。
補算列的能量照產品 ``report_path_table._path_row`` 的定義（每條路徑
``(1−s)^階數 × |p|² ÷ |p_直達|²``，s 是整房合成散射係數），在這裡拿獨立重算的壓力自己算。

**尺：逐位相同，不設容差。** 跟幾何契約（``docs/decisions/precision-contracts-geometry-energy-amplitude-fem.md``
「幾何量逐位元相同」）與 ``test_amplitude.py::test_check_and_src_amplitude_bit_exact`` 的「雙精度對雙精度逐位相同」
同一種比法：距離、延遲、鏡像座標、反射乘積、路徑壓力、補算列能量全部比 ``float.hex()``；沒有借登記簿的容差，也不新加數字。
路徑數目跟獨立列舉比（不寫死條數），牆面用每面撞幾次的簽名比（擺位都避開交線）。

**哪一題修前會紅。** 前兩題守數字，產品沒錯時修前修後都綠；``test_shoebox_window_past_order_three_is_validated``
與 ``test_plan_room_window_past_order_three_stays_unvalidated`` 的長方體那一行，修前是 ``unvalidated``（數值驗證範圍只到第 3 階）。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from functools import cache

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.physics import report_io
from aosr.physics.amplitude import Materials
from aosr.physics.reflection_window import ReflectionWindow, build_reflection_window
from aosr.physics.report_io import PathRow
from aosr.physics.room_paths import NUMERICALLY_GUARDED_ORDER_K, SUPPORTED_MAX_ORDER, image_source_paths
from blueprint import reference_amplitude_check as reference
from blueprint.reference_room_geometry import enumerate_identities
from tests.engine import _directivity

_IDENTITY_DIRECT = (0, 1, 0, 1, 0, 1)
# 六面阻抗各不相同（牆對錯才看得出來）；數值跟 test_reflection_window 的 _IMPEDANCE 一樣，抄一份不 import
# （那一支跟著修法改過；只拿掉修法的 src 反向驗紅時，這一支不能連帶收集失敗）。
_IMPEDANCE: dict[str, float] = {
    "floor": 900.0, "ceiling": 1300.0, "x0": 1646.4,
    "xL": 2500.0, "y0": 4000.0, "yL": 6000.0,
}
_FREQUENCIES = (125.0, 1000.0, 8000.0)
_SCATTERING = (0.2, 0.1, 0.05)
# 兩間房：小房（同 test_reflection_window 的 _SMALL 房與擺位）與更小的房，後者 20 ms 內就要補到第 6～8 階。
_SCENES: dict[str, tuple[dict[str, float], tuple[float, float, float], tuple[float, float, float]]] = {
    "small": ({"Lx": 4.5, "Ly": 3.5, "Lz": 2.6}, (1.0, 2.2, 1.2), (3.2, 1.9, 1.2)),
    "tiny": ({"Lx": 2.5, "Ly": 2.5, "Lz": 2.4}, (0.7, 0.9, 1.1), (1.9, 1.6, 1.3)),
}
_TARGET_ORDERS = tuple(range(NUMERICALLY_GUARDED_ORDER_K + 1, SUPPORTED_MAX_ORDER + 1))

Impedance = Callable[[str, int], complex]
# 一條獨立重算的路徑：（階數、identity、獨立重算結果、延遲＝距離／聲速）。
IndependentPath = tuple[int, tuple[int, int, int, int, int, int], reference.Recompute, float]


@cache
def _inputs(scene: str) -> report_io.ReportInput:
    """六面阻抗各不相同（牆對錯才看得出來），主報表 K 用預設 3。"""
    room, source, receiver = _SCENES[scene]
    return report_io.load_input_document({
        "room_m": room,
        "source_model": {"kind": "omnidirectional"},
        "source_m": dict(zip("xyz", source, strict=True)),
        "receiver_m": dict(zip("xyz", receiver, strict=True)),
        "sound_speed_m_s": 343.0,
        "density_kg_m3": 1.2,
        "impedance_pa_s_per_m_by_wall": dict(_IMPEDANCE),
        "reflection_order_k": NUMERICALLY_GUARDED_ORDER_K,
    }, load_capabilities(config_path("capabilities.toml")), _directivity.DIRECTIVITY)


def _reference_inputs(inputs: report_io.ReportInput, frequencies: tuple[float, ...]) -> reference.Inputs:
    solved = report_io.solver_inputs(inputs)
    return reference.Inputs(
        lx=solved.room.Lx, ly=solved.room.Ly, lz=solved.room.Lz, c=solved.sound_speed_m_s,
        rho_c=solved.density_kg_m3 * solved.sound_speed_m_s,
        src=solved.source.as_tuple(), recv=solved.receiver.as_tuple(), freqs_hz=frequencies,
    )


def _whole_wall(wall: str, band: int) -> complex:
    del band
    return complex(_IMPEDANCE[wall])


def _varied(wall: str, band: int) -> complex:
    """y0 牆逐頻不同、帶虛部（走逐頻帶那條分支）；其餘五面照整面固定值。"""
    if wall == "y0":
        return complex(_IMPEDANCE[wall] * (1.0 + 0.25 * band), 150.0 * (band + 1))
    return _whole_wall(wall, band)


_IMPEDANCES: dict[str, Impedance] = {"whole_wall": _whole_wall, "varied_y0": _varied}


@cache
def _independent_paths(scene: str) -> tuple[IndependentPath, ...]:
    """獨立列舉第 0～8 階全部 identity，逐條用獨立程式重算（補算窗用的頻率軸）。"""
    inputs = _reference_inputs(_inputs(scene), _FREQUENCIES)
    recomputed = (reference.recompute_path(inputs, _whole_wall, 0, identity)
                  for identity in sorted(enumerate_identities(SUPPORTED_MAX_ORDER)))
    return tuple((path.order, path.identity, path, path.dist_m / inputs.c) for path in recomputed)


def _direct(scene: str) -> IndependentPath:
    return next(item for item in _independent_paths(scene) if item[1] == _IDENTITY_DIRECT)


@cache
def _first_relative_by_order(scene: str) -> dict[int, float]:
    """獨立算：每一階最早那一條相對直達的延遲。"""
    direct_delay = _direct(scene)[3]
    first: dict[int, float] = {}
    for order, _, _, delay in _independent_paths(scene):
        if order:
            first[order] = min(first.get(order, delay - direct_delay), delay - direct_delay)
    return first


def _walls(identity: tuple[int, int, int, int, int, int]) -> tuple[str, ...]:
    """每面牆撞幾次的簽名攤成排好的牆名清單（獨立程式的拆法）。"""
    return tuple(sorted(Counter(reference.wall_count_signature(identity)).elements()))


@cache
def _window(scene: str, target: int) -> ReflectionWindow:
    """窗上限剛好等於第 target 階最早那一條：那一條要收進來、補算至少補到第 target 階。"""
    inputs = _inputs(scene)
    return build_reflection_window(
        inputs, frequencies_hz=_FREQUENCIES, scattering_coefficient=_SCATTERING,
        window_s=_first_relative_by_order(scene)[target],
        materials_by_wall=report_io.solver_inputs(inputs).materials_by_wall,
    )


def _row_key(row: PathRow) -> tuple[object, ...]:
    return (row.order, row.delay_s.hex(), row.distance_m.hex(), tuple(sorted(row.wall_sequence)),
            tuple(value.hex() for value in row.relative_direct_energy))


def _complex_hex(values: tuple[complex, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((value.real.hex(), value.imag.hex()) for value in values)


@pytest.mark.parametrize("impedance", sorted(_IMPEDANCES))
@pytest.mark.parametrize("scene", sorted(_SCENES))
def test_image_source_paths_through_order_eight_match_independent_recompute(scene: str, impedance: str) -> None:
    """產品鏡像法算到第 8 階：路徑集合、逐階條數、鏡像座標、距離、延遲、反射乘積、路徑壓力逐位等於獨立重算。"""
    inputs = _inputs(scene)
    solved = report_io.solver_inputs(inputs)
    frequencies = (125.0, 250.0, 1000.0, 4000.0)
    independent = _reference_inputs(inputs, frequencies)
    table = _IMPEDANCES[impedance]
    materials = Materials(
        rho_c=independent.rho_c, frequencies_hz=frequencies,
        walls={wall: tuple(table(wall, band) for band in range(len(frequencies)))
               for wall in reference.canonical_walls()},
    )
    paths = image_source_paths(solved.room, solved.source, solved.receiver, solved.sound_speed_m_s,
                               max_order=SUPPORTED_MAX_ORDER, materials=materials)
    identities = enumerate_identities(SUPPORTED_MAX_ORDER)

    assert sorted(path.identity for path in paths) == sorted(identities)
    assert Counter(path.order for path in paths) == Counter(reference.order_of(item) for item in identities)
    assert set(_TARGET_ORDERS) <= {path.order for path in paths}
    mismatched: list[tuple[int, tuple[int, ...], str]] = []
    for path in paths:
        again = reference.recompute_path(independent, table, path.index, path.identity)
        image = reference.image_from_identity(
            independent.lx, independent.ly, independent.lz, path.identity, independent.src)
        checks = {
            "order": path.order == again.order,
            "image": tuple(value.hex() for value in path.image) == tuple(value.hex() for value in image),
            "dist": path.dist_m.hex() == again.dist_m.hex(),
            "delay": path.delay_s.hex() == (again.dist_m / independent.c).hex(),
            "reflection_product": _complex_hex(path.reflection_product) == _complex_hex(again.reflection_product),
            "path_pressure": _complex_hex(path.path_pressure) == _complex_hex(again.path_pressure),
            "walls": tuple(sorted(wall for bounce in path.bounces for wall in bounce.walls)) == _walls(path.identity),
        }
        mismatched.extend((path.order, path.identity, name) for name, same in checks.items() if not same)
    assert not mismatched, f"跟獨立重算不逐位相同：{mismatched[:10]}（共 {len(mismatched)} 格）"


@pytest.mark.parametrize("target", _TARGET_ORDERS)
@pytest.mark.parametrize("scene", sorted(_SCENES))
def test_window_rows_through_order_eight_match_independent_paths(scene: str, target: int) -> None:
    """補算窗：補到第幾階、覆蓋、下一階下界、補算列（階數、延遲、距離、牆、逐頻能量）逐位等於獨立重算的窗內路徑。"""
    result = _window(scene, target)
    first = _first_relative_by_order(scene)
    _, _, direct, direct_delay = _direct(scene)
    report_k = NUMERICALLY_GUARDED_ORDER_K
    expected_order = report_k
    while expected_order < SUPPORTED_MAX_ORDER and first[expected_order + 1] <= result.window_s:
        expected_order += 1
    basis = tuple(abs(value) ** 2 for value in direct.path_pressure)
    expected_rows = sorted(
        (order, delay.hex(), path.dist_m.hex(), _walls(identity), tuple(
            ((1.0 - scattering) ** order * abs(pressure) ** 2 / energy).hex()
            for pressure, energy, scattering in zip(path.path_pressure, basis, _SCATTERING, strict=True)))
        for order, identity, path, delay in _independent_paths(scene)
        if report_k < order <= expected_order and delay - direct_delay <= result.window_s
    )

    # 窗上限剛好等於第 target 階最早那一條：那一條（上界包含）一定在補算列裡
    assert any(row.order == target and row.delay_s - result.direct_delay_s == result.window_s for row in result.rows)
    assert expected_order >= target
    assert result.computed_order_k == expected_order
    assert result.direct_delay_s.hex() == direct_delay.hex()
    if expected_order < SUPPORTED_MAX_ORDER:
        assert (result.coverage, result.next_uncomputed_earliest_relative_s) == ("complete", first[expected_order + 1])
    else:
        assert (result.coverage, result.next_uncomputed_earliest_relative_s) == ("not_provable", None)
    assert {row.order for row in result.rows} == set(range(report_k + 1, expected_order + 1))
    assert sorted(_row_key(row) for row in result.rows) == expected_rows


@pytest.mark.parametrize("target", _TARGET_ORDERS)
@pytest.mark.parametrize("scene", sorted(_SCENES))
def test_shoebox_window_past_order_three_is_validated(scene: str, target: int) -> None:
    """長方體補到第 4～8 階、窗內路徑全部由上面兩題逐位守住：路徑數值驗證要是已驗證（修前是 unvalidated）。"""
    result = _window(scene, target)

    assert result.computed_order_k >= target > NUMERICALLY_GUARDED_ORDER_K
    assert result.validation == "validated"


def test_plan_room_window_past_order_three_stays_unvalidated() -> None:
    """非長方形房（平面描出的房間殼）沒有這兩題守：同一個場景、零切角平面跟長方體補到同一階（第 3 階以上），
    長方體標已驗證、平面照舊未驗證——不准讓沒守到的房型順便被標驗過。"""
    from tests.engine.test_plan_furniture import _inputs as plan_inputs
    from tests.engine.test_stage_two_plan_room import _plan

    windows = []
    for plan in (None, _plan()):
        inputs = plan_inputs(plan=plan)
        windows.append(build_reflection_window(
            inputs, frequencies_hz=(125.0, 1000.0), scattering_coefficient=(0.1, 0.2), window_s=0.02,
            materials_by_wall=report_io.solver_inputs(inputs).materials_by_wall))
    box, flat = windows

    assert flat.computed_order_k == box.computed_order_k > NUMERICALLY_GUARDED_ORDER_K
    assert flat.validation == "unvalidated"
    assert box.validation == "validated"
