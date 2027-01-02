"""分區材料自己的散射係數（#1400）：整面一區或矩形分區帶了散射係數，長方體那幾路計算就照它算；沒帶的照舊。

比法都是「換一種寫法、結果逐位相同」：整面一區帶 0.5，跟場景在那面牆填 0.5 一模一樣；矩形兩區都帶 0.5，跟整面填 0.5
一模一樣；沒帶的場景不多寫一格、求解輸入的散射那一格照舊是 None。數字是考卷自填的，不是哪一種真材料。
固定實數阻抗不走算數函式庫，整份在行程內算。
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import three_lane_report_geometry as report_geometry
from aosr.physics.geometric_lane import GeometricLaneResult
from aosr.physics.reflection_screen import build_reflection_screen
from aosr.physics.report_io import ReportInput, load_input_document, scene_fingerprint, solver_inputs
from aosr.geometry.report_source import SourceModelKind, SourceModelSpec
from aosr.scoring._six_category_build import _scattering_by_patch

ROOM, SOURCE, RECEIVER = Room(6., 4., 3.), Point(1.1, .9, 1.2), Point(3.7, 2.1, 1.45)
RHO, C = 1.19, 347.
AXIS = (125., 251., 503., 1009., 2017., 4031.)
MODEL = SourceModelSpec(kind=SourceModelKind.OMNIDIRECTIONAL)
WALLS = {wall.wall_name(): 900. + 173. * i for i, wall in enumerate(Wall.all())}
SOURCE_WORDS = "考卷自填"
BANDS: dict[str, object] = {"bands": [{"frequency_hz": 250.0, "value": 0.1}, {"frequency_hz": 2000.0, "value": 0.7}], "source": SOURCE_WORDS}


def _whole(name: str, scattering: dict[str, object] | None = None) -> list[dict[str, object]]:
    zone: dict[str, object] = {"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": WALLS[name]}}
    return [zone if scattering is None else {**zone, "scattering": scattering}]


def _split(a: dict[str, object] | None, b: dict[str, object] | None) -> list[dict[str, object]]:
    """x0（4 m × 3 m）切成左右兩區，材料跟整面一樣，只差各自帶不帶散射係數。"""
    zones = []
    for name, u, scattering in (("a", [0.0, 2.0], a), ("b", [2.0, 4.0], b)):
        zone: dict[str, object] = {"area": "rectangle", "id": name, "u_m": u, "v_m": [0.0, 3.0],
                                   "material": {"kind": "constant_impedance", "impedance_pa_s_m": WALLS["x0"]}}
        zones.append(zone if scattering is None else {**zone, "scattering": scattering})
    return zones


def _input(zones: dict[str, list[dict[str, object]]] | None = None, scattering: dict[str, float] | None = None) -> ReportInput:
    walls = {name: _whole(name) for name in WALLS}
    walls.update(zones or {})
    document: dict[str, object] = {"room_m": asdict(ROOM), "source_m": asdict(SOURCE), "receiver_m": asdict(RECEIVER),
        "source_model": {"kind": "omnidirectional"}, "density_kg_m3": RHO, "sound_speed_m_s": C,
        "surface_zones_by_wall": walls, "reflection_order_k": 3}
    if scattering is not None:
        document["scattering_by_wall"] = scattering
    return load_input_document(document, load_capabilities(config_path("capabilities.toml")),
                               load_directivity_defaults(config_path("directivity_defaults.toml")))


def _lane(inputs: ReportInput) -> GeometricLaneResult:
    solved = solver_inputs(inputs)
    return report_geometry._solve_geometric_report_lane(source_model=MODEL, room=ROOM, source=SOURCE, receiver=RECEIVER,
        scattering_by_wall=solved.scattering_by_wall, rho_c_pa_s_per_m=RHO * C, sound_speed_m_s=C, reflection_order_k=3,
        frequencies_hz=AXIS, density_kg_m3=RHO, materials_by_wall=solved.materials_by_wall,
        surface_zones_by_wall=solved.surface_zones_by_wall)


def _screen(inputs: ReportInput) -> object:
    return build_reflection_screen(inputs, AXIS, materials_by_wall=solver_inputs(inputs).materials_by_wall).pairs


def _typed(x0: float) -> dict[str, float]:
    return {name: (x0 if name == "x0" else 0.1) for name in WALLS}


def test_zones_without_scattering_write_nothing_and_solve_as_before() -> None:
    """六面都是整面固定阻抗、都沒帶：照舊折回六個數字；切了矩形也一樣不多寫一格。"""
    plain, split = _input(), _input({"x0": _split(None, None)})
    assert plain.surface_zones_by_wall is None and plain.impedance_pa_s_per_m_by_wall == WALLS
    assert '"scattering"' not in split.model_dump_json()
    assert solver_inputs(plain).scattering_by_wall is None and solver_inputs(split).scattering_by_wall is None
    carried = _input({"x0": _whole("x0", {"value": 0.5, "source": SOURCE_WORDS})})
    assert carried.surface_zones_by_wall is not None  # 帶了就不折，不然那一格會丟
    assert scene_fingerprint(carried) != scene_fingerprint(plain)


def test_whole_wall_zone_scattering_equals_typing_it_for_that_wall() -> None:
    carried = _input({"x0": _whole("x0", {"value": 0.5, "source": SOURCE_WORDS})})
    typed, plain = _input(scattering=_typed(0.5)), _input()
    assert _lane(carried) == _lane(typed) != _lane(plain)
    assert _screen(carried) == _screen(typed) != _screen(plain)
    # 分區材料自己帶的贏過場景那面牆填的數。
    assert _lane(_input({"x0": _whole("x0", {"value": 0.5, "source": SOURCE_WORDS})}, _typed(0.3))) == _lane(typed)


def test_banded_zone_scattering_follows_frequency() -> None:
    lane = _lane(_input({name: _whole(name, BANDS) for name in WALLS}))
    values = lane.scattering
    assert values[0] == 0.1 and values[-2:] == (0.7, 0.7)
    assert all(earlier < later for earlier, later in zip(values[:-1], values[1:-1]))


def test_rectangle_zones_carry_their_own_scattering() -> None:
    half = {"value": 0.5, "source": SOURCE_WORDS}
    both, typed = _input({"x0": _split(half, half)}), _input({"x0": _split(None, None)}, _typed(0.5))
    one, plain = _input({"x0": _split(half, None)}), _input({"x0": _split(None, None)})
    assert _lane(both) == _lane(typed)
    assert _screen(both) == _screen(typed)
    assert _lane(one) not in (_lane(both), _lane(plain))
    assert _screen(one) not in (_screen(both), _screen(plain))


def test_stage_three_patch_scattering_is_flat_until_a_zone_carries_bands() -> None:
    patches = (*(name for name in WALLS if name != "x0"), "x0@a", "x0@b")
    flat = _scattering_by_patch(_input({"x0": _split(None, None)}, _typed(0.3)), patches, AXIS)
    assert flat.shape == (len(patches),) and flat.tolist() == [0.1] * 5 + [0.3, 0.3]
    banded = _scattering_by_patch(_input({"x0": _split(BANDS, None)}, _typed(0.3)), patches, AXIS)
    assert banded.shape == (len(patches), len(AXIS))
    np.testing.assert_array_equal(banded[-1], [0.3] * len(AXIS))
    assert banded[-2].tolist()[0] == 0.1 and banded[-2].tolist()[-2:] == [0.7, 0.7]
