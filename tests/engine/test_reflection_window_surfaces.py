"""票 #1468：長方體補算窗第 4～8 階的分區與構造牆逐條守數，以及哪些組合不在守數範圍。

**構造牆拆兩層。** 構造的隨角阻抗 Z(f,θ) 跟反射階數無關，照舊由 TMM 凍結答案守
（``blueprint/tmm_reference_*``，``test_transfer_matrix_*_reference.py``），這一支不碰。這一支守跟階數有關的
「路徑組裝」：把產品取阻抗的入口 ``wall_reflections.wall_path_impedances`` 換成這裡用標準庫寫的解析替身
``_standin_z``，獨立參考用同一個式子照產品定義重算——每面撞牆的 cos 取攤開直線那一軸、
``R=(Z·cos−ρc)/(Z·cos+ρc)``、同面（分區時同區）先合計次數取 ``r ** 次數``、照規範牆序（分區照輸入區序）連乘，
構造牆與固定牆混在同一條路徑。

**分區。** 反彈點用 ``blueprint/reference_room_geometry.expand_bounces``（標準庫、任何階）；查區照產品
``report_surfaces.rectangle_zone_at`` 的規則另寫一份標準庫的 ``_zone_at``：u、v 軸是牆面以外兩軸照 x、y、z 順序，
內界左閉右開，只有整面最外緣收右端點。擺位先用幾何證明每個反彈點離內部區界都超過
``SHELL_GEOMETRY_TOL_M``（既有常數），兩邊才不會因為剛好壓線各判一邊。

**尺：逐位相同，不設容差**（同 ``test_reflection_window_high_order.py``）。距離用 blueprint 的 ``dist``
（逐項平方相加開根號；不用 ``sum()``——3.12 起浮點 ``sum`` 是補償加法，會跟產品差最後一位）。

**哪一題修前會紅。** 前兩題守數字，產品沒錯時修前修後都綠；指向性與家具那兩題，修前補到第 4 階以上一律標已驗證（紅）。
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Mapping
from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import Assembly, BoardLayer, ConstructionNote, SurfaceMaterial
from aosr.physics import report_io, wall_reflections
from aosr.physics.reflection_window import build_reflection_window
from aosr.physics.room_paths import NUMERICALLY_GUARDED_ORDER_K, SUPPORTED_MAX_ORDER, image_source_paths
from aosr.physics.wall_reflections import lane_reflection_sources
from blueprint import reference_amplitude_check as amplitude_reference
from blueprint import reference_room_geometry as geometry_reference
from tests.engine import _directivity

Document: TypeAlias = dict[str, object]
ZoneSpec: TypeAlias = dict[str, object]
Point3: TypeAlias = tuple[float, float, float]

_IDENTITY_DIRECT = (0, 1, 0, 1, 0, 1)
_FREQUENCIES = (125.0, 1000.0, 8000.0)
_SCATTERING = (0.2, 0.1, 0.05)
_TARGET_ORDERS = tuple(range(NUMERICALLY_GUARDED_ORDER_K + 1, SUPPORTED_MAX_ORDER + 1))
_WALL_AXIS = {"floor": 2, "ceiling": 2, "x0": 0, "xL": 0, "y0": 1, "yL": 1}
# 兩間房同 test_reflection_window_high_order 的擺位；小的那間 20 ms 內就要補到第 6～8 階。
_ROOMS: dict[str, tuple[Point3, Point3, Point3]] = {
    "small": ((4.5, 3.5, 2.6), (1.0, 2.2, 1.2), (3.2, 1.9, 1.2)),
    "tiny": ((2.5, 2.5, 2.4), (0.7, 0.9, 1.1), (1.9, 1.6, 1.3)),
}


def _assembly(surface_mass_kg_m2: float) -> Document:
    return {"kind": "assembly", "layers": [
        {"kind": "board", "surface_mass_kg_m2": surface_mass_kg_m2, "resistance_pa_s_m": 80.0},
        {"kind": "air", "thickness_m": 0.43}], "backing": "rigid"}


def _fixed(impedance: float) -> Document:
    return {"kind": "constant_impedance", "impedance_pa_s_m": impedance}


def _whole(material: Document) -> list[ZoneSpec]:
    return [{"area": "whole_wall", "material": material}]


def _rectangle(zone_id: str, u: tuple[float, float], v: tuple[float, float], material: Document) -> ZoneSpec:
    return {"area": "rectangle", "id": zone_id, "u_m": list(u), "v_m": list(v), "material": material}


_LIGHT, _HEAVY = _assembly(0.15), _assembly(4.0)


def _surfaces(room: str, kind: str) -> dict[str, list[ZoneSpec]]:
    """構造：兩種構造與四面固定牆混在同一間。分區：天花板 2×2、y0 兩區，區內固定與構造混著放；分界取非整齊值。"""
    lx, ly, lz = _ROOMS[room][0]
    if kind == "construction":
        return {"floor": _whole(_LIGHT), "ceiling": _whole(_fixed(1300.0)), "x0": _whole(_HEAVY),
                "xL": _whole(_fixed(2500.0)), "y0": _whole(_fixed(4000.0)), "yL": _whole(_LIGHT)}
    u, v, y_split = round(lx * 0.4547, 3), round(ly * 0.3653, 3), round(lx * 0.6841, 3)
    return {
        "floor": _whole(_HEAVY), "x0": _whole(_fixed(1646.4)), "xL": _whole(_fixed(2500.0)),
        "yL": _whole(_fixed(6000.0)),
        "ceiling": [_rectangle("c00", (0.0, u), (0.0, v), _fixed(1300.0)), _rectangle("c01", (u, lx), (0.0, v), _LIGHT),
                    _rectangle("c10", (0.0, u), (v, ly), _HEAVY), _rectangle("c11", (u, lx), (v, ly), _fixed(2200.0))],
        "y0": [_rectangle("y0a", (0.0, y_split), (0.0, lz), _fixed(4000.0)),
               _rectangle("y0b", (y_split, lx), (0.0, lz), _LIGHT)],
    }


def _inputs(room: str, surfaces: Mapping[str, list[ZoneSpec]]) -> report_io.ReportInput:
    size, source, receiver = _ROOMS[room]
    return report_io.load_input_document({
        "room_m": dict(zip(("Lx", "Ly", "Lz"), size, strict=True)),
        "source_model": {"kind": "omnidirectional"},
        "source_m": dict(zip("xyz", source, strict=True)), "receiver_m": dict(zip("xyz", receiver, strict=True)),
        "sound_speed_m_s": 343.0, "density_kg_m3": 1.2,
        "surface_zones_by_wall": dict(surfaces), "reflection_order_k": NUMERICALLY_GUARDED_ORDER_K,
    }, load_capabilities(config_path("capabilities.toml")), _directivity.DIRECTIVITY)


def _standin_z(surface_mass_kg_m2: float, frequency_hz: float, cosine: float) -> complex:
    """構造阻抗的解析替身：只用來考路徑組裝，不是任何材料模型；隨面密度、頻率與入射 cos 都會變。"""
    return complex(450.0 * (1.5 + 0.8 * cosine) + 900.0 * surface_mass_kg_m2,
                   -(frequency_hz / 50.0) * (1.0 + surface_mass_kg_m2) * (1.2 - 0.5 * cosine))


def _standin_rows(
    material: SurfaceMaterial, frequencies_hz: tuple[float, ...], cosines: tuple[float, ...], *,
    wall_name: str, density_kg_m3: float, sound_speed_m_s: float,
    notes_by_wall: dict[Wall, tuple[ConstructionNote, ...]] | None = None, note_walls: tuple[str, ...] = (),
) -> dict[float, NDArray[np.complex128]]:
    """替產品的 wall_path_impedances：同一張簽名，回每個 cos 一列逐頻 Z。"""
    del wall_name, density_kg_m3, sound_speed_m_s, notes_by_wall, note_walls
    assert isinstance(material, Assembly) and isinstance(material.layers[0], BoardLayer)
    mass = material.layers[0].surface_mass_kg_m2
    return {cos: np.array([_standin_z(mass, f, cos) for f in frequencies_hz], dtype=np.complex128) for cos in cosines}


def _zone_at(wall: str, point: Point3, zones: list[ZoneSpec]) -> ZoneSpec:
    """標準庫查區：牆面以外兩軸照 x、y、z 順序當 u、v；內界左閉右開，整面最外緣收右端點。"""
    u_axis, v_axis = (axis for axis in range(3) if axis != _WALL_AXIS[wall])
    u, v = point[u_axis], point[v_axis]
    width = max(_span(zone, "u_m")[1] for zone in zones)
    height = max(_span(zone, "v_m")[1] for zone in zones)
    for zone in zones:
        (u0, u1), (v0, v1) = _span(zone, "u_m"), _span(zone, "v_m")
        if (u0 <= u < u1 or u == u1 == width) and (v0 <= v < v1 or v == v1 == height):
            return zone
    raise AssertionError(f"{wall} 的反彈點 {point!r} 不在任何區內")


def _span(zone: ZoneSpec, key: str) -> tuple[float, float]:
    values = zone[key]
    assert isinstance(values, list) and len(values) == 2
    return float(values[0]), float(values[1])


def _edge_margin(wall: str, point: Point3, zones: list[ZoneSpec]) -> float:
    """反彈點離這面內部區界（扣掉整面外緣）最近的距離；沒有內部區界回 inf。"""
    u_axis, v_axis = (axis for axis in range(3) if axis != _WALL_AXIS[wall])
    width = max(_span(zone, "u_m")[1] for zone in zones)
    height = max(_span(zone, "v_m")[1] for zone in zones)
    u_edges = {edge for zone in zones for edge in _span(zone, "u_m")} - {0.0, width}
    v_edges = {edge for zone in zones for edge in _span(zone, "v_m")} - {0.0, height}
    return min([abs(point[u_axis] - edge) for edge in u_edges] + [abs(point[v_axis] - edge) for edge in v_edges]
               + [math.inf])


def _zone_z(zone: ZoneSpec, frequency_hz: float, cosine: float) -> complex:
    material = zone["material"]
    assert isinstance(material, dict)
    if material["kind"] == "constant_impedance":
        return complex(material["impedance_pa_s_m"])
    layers = material["layers"]
    assert isinstance(layers, list)
    return _standin_z(float(layers[0]["surface_mass_kg_m2"]), frequency_hz, cosine)


IndependentPath: TypeAlias = tuple[int, float, float, tuple[complex, ...], tuple[complex, ...], dict[tuple[str, str], int]]


def _independent(room: str, surfaces: Mapping[str, list[ZoneSpec]], c: float, rho_c: float,
                 frequencies: tuple[float, ...]) -> dict[tuple[int, ...], IndependentPath]:
    """獨立列舉第 0～8 階：（階數、延遲、距離、反射乘積、路徑壓力、每（牆, 區）撞幾次）。"""
    size, source, receiver = _ROOMS[room]
    geometry = geometry_reference.Room(*size, c)
    out: dict[tuple[int, ...], IndependentPath] = {}
    for identity in sorted(geometry_reference.enumerate_identities(SUPPORTED_MAX_ORDER)):
        image = geometry_reference.image_from_identity(geometry, identity, source)
        dist = geometry_reference.dist(image, receiver)
        hits: dict[tuple[str, str], int] = {}
        entries: dict[tuple[str, str], ZoneSpec] = {}
        for bounce in geometry_reference.expand_bounces(geometry, identity, source, receiver):
            zones = surfaces[bounce.wall]
            if zones[0]["area"] == "rectangle":
                assert _edge_margin(bounce.wall, bounce.point, zones) > SHELL_GEOMETRY_TOL_M, (identity, bounce)
                zone = _zone_at(bounce.wall, bounce.point, zones)
                key = (bounce.wall, str(zone["id"]))
            else:
                zone, key = zones[0], (bounce.wall, "")
            hits[key], entries[key] = hits.get(key, 0) + 1, zone
        products = []
        for frequency in frequencies:
            product = complex(1.0, 0.0)
            for wall in amplitude_reference.canonical_walls():
                for zone in surfaces[wall]:
                    key = (wall, str(zone["id"]) if zone["area"] == "rectangle" else "")
                    if key not in hits:
                        continue
                    cosine = amplitude_reference.incidence_cos(_WALL_AXIS[wall], dist, receiver, image)
                    r = amplitude_reference.reflection_coefficient(_zone_z(entries[key], frequency, cosine), cosine, rho_c)
                    product *= r if hits[key] == 1 else r ** hits[key]
            products.append(product)
        pressures = tuple((1.0 / dist) * product * cmath.exp(complex(0.0, -(2.0 * math.pi * frequency) * (dist / c)))
                          for product, frequency in zip(products, frequencies, strict=True))
        out[identity] = (geometry_reference.order_of(identity), dist / c, dist, tuple(products), pressures, hits)
    return out


def _complex_hex(values: tuple[complex, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((value.real.hex(), value.imag.hex()) for value in values)


_CASES = [(room, kind) for room in sorted(_ROOMS) for kind in ("construction", "zones")]


@pytest.mark.parametrize(("room", "kind"), _CASES)
def test_surface_paths_through_order_eight_match_independent_assembly(
    room: str, kind: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """產品鏡像法到第 8 階（構造牆、分區）：路徑集合、反射乘積與路徑壓力逐位等於獨立組裝。"""
    monkeypatch.setattr(wall_reflections, "wall_path_impedances", _standin_rows)
    surfaces = _surfaces(room, kind)
    solved = report_io.solver_inputs(_inputs(room, surfaces))
    rho_c = solved.density_kg_m3 * solved.sound_speed_m_s
    frequencies = (125.0, 250.0, 1000.0, 4000.0)
    sources = lane_reflection_sources(
        solved.materials_by_wall if solved.surface_zones_by_wall is None else {}, frequencies,
        rho_c_pa_s_per_m=rho_c, sound_speed_m_s=solved.sound_speed_m_s, density_kg_m3=solved.density_kg_m3,
        surface_zones_by_wall=solved.surface_zones_by_wall, room=solved.room)
    paths = image_source_paths(solved.room, solved.source, solved.receiver, solved.sound_speed_m_s,
                               max_order=SUPPORTED_MAX_ORDER, reflection_sources=sources)
    independent = _independent(room, surfaces, solved.sound_speed_m_s, rho_c, frequencies)

    assert sorted(path.identity for path in paths) == sorted(independent)
    hits = [independent[path.identity][5] for path in paths if path.order in _TARGET_ORDERS]
    construction_walls = {wall for wall, zones in surfaces.items() for zone in zones
                          if isinstance(zone["material"], dict) and zone["material"]["kind"] == "assembly"}
    # 不是空考：第 4～8 階裡有路徑同時打到構造牆與固定牆、有同一面（同一區）撞兩次以上
    assert any({wall for wall, _ in hit} & construction_walls and {wall for wall, _ in hit} - construction_walls
               for hit in hits)
    assert any(count > 1 for hit in hits for count in hit.values())
    if kind == "zones":
        # 每一區在第 4～8 階都至少被打到一次
        assert {key for hit in hits for key in hit if key[1]} == {
            (wall, str(zone["id"])) for wall, zones in surfaces.items() for zone in zones if zone["area"] == "rectangle"}
    mismatched = [
        (path.order, path.identity, name)
        for path in paths
        for name, same in (
            ("reflection_product", _complex_hex(path.reflection_product) == _complex_hex(independent[path.identity][3])),
            ("path_pressure", _complex_hex(path.path_pressure) == _complex_hex(independent[path.identity][4])),
            ("delay", path.delay_s.hex() == independent[path.identity][1].hex()),
        )
        if not same
    ]
    assert not mismatched, f"跟獨立組裝不逐位相同：{mismatched[:10]}（共 {len(mismatched)} 格）"


@pytest.mark.parametrize("target", _TARGET_ORDERS)
@pytest.mark.parametrize(("room", "kind"), _CASES)
def test_surface_window_rows_through_order_eight_match_independent_paths(
    room: str, kind: str, target: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """補算窗（構造牆、分區）窗上限剛好等於第 target 階最早那一條：補算列逐頻能量逐位等於獨立組裝；已驗證。"""
    monkeypatch.setattr(wall_reflections, "wall_path_impedances", _standin_rows)
    surfaces = _surfaces(room, kind)
    inputs = _inputs(room, surfaces)
    solved = report_io.solver_inputs(inputs)
    independent = _independent(room, surfaces, solved.sound_speed_m_s,
                               solved.density_kg_m3 * solved.sound_speed_m_s, _FREQUENCIES)
    direct = independent[_IDENTITY_DIRECT]
    first: dict[int, float] = {}
    for order, delay, *_ in independent.values():
        if order:
            first[order] = min(first.get(order, delay - direct[1]), delay - direct[1])
    result = build_reflection_window(inputs, frequencies_hz=_FREQUENCIES, scattering_coefficient=_SCATTERING,
                                     window_s=first[target], materials_by_wall=solved.materials_by_wall)
    expected_order = NUMERICALLY_GUARDED_ORDER_K
    while expected_order < SUPPORTED_MAX_ORDER and first[expected_order + 1] <= first[target]:
        expected_order += 1
    basis = tuple(abs(value) ** 2 for value in direct[4])
    expected = sorted(
        (order, delay.hex(), dist.hex(), tuple(
            ((1.0 - scattering) ** order * abs(pressure) ** 2 / energy).hex()
            for pressure, energy, scattering in zip(pressures, basis, _SCATTERING, strict=True)))
        for order, delay, dist, _, pressures, _ in independent.values()
        if NUMERICALLY_GUARDED_ORDER_K < order <= expected_order and delay - direct[1] <= first[target]
    )

    assert result.computed_order_k == expected_order >= target
    assert sorted((row.order, row.delay_s.hex(), row.distance_m.hex(),
                   tuple(value.hex() for value in row.relative_direct_energy)) for row in result.rows) == expected
    assert result.validation == "validated"


def test_analytic_directivity_window_past_order_three_stays_unvalidated() -> None:
    """解析指向性沒有逐條考卷：長方體補到第 4 階以上照舊標未驗證（修前一律已驗證）。"""
    from tests.engine import test_report_source_model as source_cases

    inputs = report_io.load_input_document(source_cases._document(source_cases._analytic_input()),
                                           source_cases._table(), _directivity.DIRECTIVITY)
    result = build_reflection_window(inputs, frequencies_hz=(1000.0,), scattering_coefficient=(0.0,), window_s=0.05,
                                     materials_by_wall=report_io.solver_inputs(inputs).materials_by_wall)

    assert inputs.plan is None
    assert result.computed_order_k > NUMERICALLY_GUARDED_ORDER_K
    assert result.validation == "unvalidated"


def test_furnished_window_past_order_three_stays_unvalidated() -> None:
    """家具過濾沒有逐條考卷：同一間房有家具補到第 4 階以上標未驗證，沒家具照舊已驗證（修前兩邊都已驗證）。"""
    from tests.engine import test_furniture_reflection_window_wiring as furniture_cases

    empty = furniture_cases.window(furniture_cases.inputs(furnished=False, order=3), 0.04)
    furnished = furniture_cases.window(furniture_cases.inputs(order=3), 0.04)

    assert furnished.computed_order_k == empty.computed_order_k > NUMERICALLY_GUARDED_ORDER_K
    assert empty.validation == "validated"
    assert furnished.validation == "unvalidated"
