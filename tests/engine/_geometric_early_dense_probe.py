"""密軸早期路陣列版對舊的逐路徑逐頻路的題目：逐組逐欄最大絕對差（考卷 test_geometric_early_dense）。"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from aosr.config.directivity_defaults import TwoParameterCurve
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.physics import geometric_lane, wall_reflections
from aosr.physics.geometric_early_dense import solve_dense_early_lanes
from aosr.physics.report_source import SourceModelKind, SourceModelSpec
from aosr.runtime import double_precision
from aosr.physics.report_surfaces import RectangleZone, WholeWallZone, ZonesByWall
from tests.engine._zone_reflections_probe import materials

ROOM = Room(6., 4., 3.)
SOURCES = {"L": Point(1.1, .9, 1.2), "R": Point(4.9, .9, 1.2)}
RECEIVERS = {"main": Point(3.0, 2.6, 1.2), "side": Point(3.6, 2.9, 1.25)}
AXIS = tuple(float(f) for f in np.arange(120.0, 140.0, 0.5)) + (503.0, 2000.5)
RHO, C = 1.19, 347.
OMNI = SourceModelSpec(kind=SourceModelKind.OMNIDIRECTIONAL)
AIMED = SourceModelSpec(kind=SourceModelKind.ANALYTIC_AXISYMMETRIC_TWO_PARAMETER_V1, aim=Point(3.0, 2.6, 1.2),
                        parameters=TwoParameterCurve(beta_limit=2.0, beta_corner_hz=700.0, beta_exponent=1.5,
                                                     power_floor_limit_db=-15.0, power_floor_corner_hz=1200.0,
                                                     power_floor_exponent=2.0))
FIELDS = ("direct_energy", "reflected_energy", "interference_energy", "scattering")
CASES = tuple((kind, aimed) for kind in ("fixed", "construction", "zones") for aimed in (False, True))


def _grid() -> tuple[RectangleZone, ...]:
    return tuple(RectangleZone(area="rectangle", id=f"r{row}c{col}", u_m=(u0, u1), v_m=(v0, v1),
                               material=ConstantImpedance(impedance_pa_s_m=800. + 600. * (2 * row + col)))
                 for row, (v0, v1) in enumerate(((0., 2.), (2., 4.)))
                 for col, (u0, u1) in enumerate(((0., 3.), (3., 6.))))


def reflection_sources(kind: str) -> wall_reflections.WallReflectionSources:
    walls: Mapping[Wall, SurfaceMaterial] = materials(kind == "construction")
    if kind != "zones":
        return wall_reflections.wall_reflection_sources(walls, AXIS, density_kg_m3=RHO, sound_speed_m_s=C)
    zones: ZonesByWall = {w.wall_name(): (WholeWallZone(area="whole_wall", material=m),) for w, m in walls.items()}
    zones["floor"] = _grid()
    return wall_reflections.zoned_reflection_sources(ROOM, zones, AXIS, density_kg_m3=RHO, sound_speed_m_s=C)


def differences(kind: str, aimed: bool, *, scale: float = 1.0) -> dict[str, float]:
    """這一題每一欄跨全部組的最大絕對差；``scale`` 只給變異考卷把陣列版反射欄放大。"""
    sources = reflection_sources(kind)
    model = AIMED if aimed else OMNI
    scattering = {w.wall_name(): .05 + .03 * i for i, w in enumerate(Wall.all())}
    new = solve_dense_early_lanes(source_model=model, room=ROOM, sources=SOURCES, receivers=RECEIVERS,
                                  sound_speed_m_s=C, rho_c_pa_s_per_m=RHO * C, reflection_sources=sources,
                                  scattering_by_wall=scattering, reflection_order_k=3)
    if set(new) != {(s, r) for s in SOURCES for r in RECEIVERS}:
        raise AssertionError(f"組數不對：{sorted(new)}")
    worst = dict.fromkeys(FIELDS, 0.0)
    for (s, r), result in new.items():
        with double_precision():  # 舊路的構造牆要雙精度才肯算；陣列版刻意留在外面，守它自己會開雙精度
            old = geometric_lane.solve_geometric_early_lane(
                source_model=model, room=ROOM, source=SOURCES[s], receiver=RECEIVERS[r], sound_speed_m_s=C,
                rho_c_pa_s_per_m=RHO * C, frequencies_hz=AXIS,
                impedance_by_wall={} if sources.has_rectangle_zones else sources.normal_rows(),
                reflection_sources=sources, scattering_by_wall=scattering, reflection_order_k=3)
        if result.frequencies_hz != old.frequencies_hz or result.reflection_order_k != old.reflection_order_k:
            raise AssertionError("頻率軸或交接階數不同")
        for field in FIELDS:
            a = np.asarray(getattr(result, field)) * (scale if field == "reflected_energy" else 1.0)
            worst[field] = max(worst[field], float(np.max(np.abs(a - np.asarray(getattr(old, field))))))
    return worst

