"""原牆基準與求解入口也照分區帶的散射係數走（#1400 審查後補）：基準換回哪一份牆，散射係數就跟哪一份；
只差散射係數也算動過；直接帶分區進批次求解的呼叫者也拿得到整面一區帶的。數字是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

import numpy as np

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.reporting.scheme_coordinates import scene_with_materials
from aosr.gui.zone_result import derive_baseline, original_walls
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_surfaces import RectangleZone, WholeWallZone, wall_scattering_by_wall
from aosr.reporting.scheme import Scheme
from aosr.scoring._six_category_build import _scattering_by_patch
from tests.engine._directivity import DIRECTIVITY
from tests.engine._zone_result_cases import design_scheme, original_x0
from tests.engine._zoned_report_cases import small_scheme, split_x0, with_x0
from tests.engine.test_zone_scattering import AXIS, _input, _split, _typed

CAPABILITIES = load_capabilities(config_path("capabilities.toml"))
S = MaterialScattering(value=0.4, source="考卷自填")


def _with(scheme: Scheme, *, x0: tuple[WholeWallZone | RectangleZone, ...] | None = None,
          scattering_by_wall: dict[str, float] | None = None) -> Scheme:
    zones = dict(scheme.scene.surface_zones_by_wall or {})
    if x0 is not None:
        zones["x0"] = x0
    update: dict[str, object] = {"surface_zones_by_wall": zones}
    if scattering_by_wall is not None:
        update["scattering_by_wall"] = scattering_by_wall
    scene = scheme.scene.model_copy(update=update)
    return Scheme.model_validate(scheme.model_copy(update={"scene": scene, "scheme_id": "s"}).model_dump())


def _carried(wall: ConstantImpedance) -> tuple[RectangleZone, ...]:
    a, b = split_x0(wall, wall)
    return a.model_copy(update={"scattering": S}), b


def test_baseline_from_an_original_scheme_takes_that_schemes_zone_and_wall_scattering() -> None:
    design = design_scheme()
    whole = WholeWallZone(area="whole_wall", material=original_x0(), scattering=S)
    typed = {name: 0.3 for name in design.scene.surface_zones_by_wall or {}}
    original = _with(small_scheme(zoned=True), x0=(whole,), scattering_by_wall=typed)
    baseline = derive_baseline(design, original_walls(original, design, capabilities=CAPABILITIES, directivity=DIRECTIVITY))
    x0 = [zone for zone in baseline.zones if zone.wall == "x0"]
    assert [zone.baseline_scattering for zone in x0] == [S, S]
    laid = (baseline.scheme.scene.surface_zones_by_wall or {})["x0"]
    assert [zone.scattering for zone in laid] == [S, S]
    assert baseline.scheme.scene.scattering_by_wall == typed  # 那面牆填的也跟原方案，不跟設計
    assert derive_baseline(design).scheme.scene.scattering_by_wall == design.scene.scattering_by_wall


def test_only_the_scattering_differing_still_counts_as_changed() -> None:
    """材料一模一樣、只差散射係數：沒指原方案時照舊（沒東西可比），指了不帶散射的原方案就算動過。"""
    wall = original_x0()
    design = _with(with_x0(_carried(wall)))
    assert not derive_baseline(design).changed
    plain = small_scheme(zoned=True)
    pointed = derive_baseline(design, original_walls(plain, design, capabilities=CAPABILITIES, directivity=DIRECTIVITY))
    assert all(zone.design == zone.baseline for zone in pointed.zones) and pointed.changed
    walls = {name: 0.2 for name in plain.scene.surface_zones_by_wall or {}}
    typed = derive_baseline(design, original_walls(_with(plain, x0=_carried(wall), scattering_by_wall=walls), design,
                                                   capabilities=CAPABILITIES, directivity=DIRECTIVITY))
    assert typed.changed and typed.wall_scattering_changed


def test_wall_keyed_merge_lets_direct_solver_callers_see_whole_wall_zone_scattering() -> None:
    whole, rectangle = _input({"x0": [{"area": "whole_wall", "material": {"kind": "constant_impedance",
        "impedance_pa_s_m": 900.0}, "scattering": S.model_dump(mode="json")}]}), _input({"x0": _split(None, None)})
    assert whole.surface_zones_by_wall is not None
    merged = wall_scattering_by_wall({Wall.X0: 0.3, Wall.Y0: 0.2}, whole.surface_zones_by_wall)
    assert merged == {Wall.X0: S, Wall.Y0: 0.2}
    assert wall_scattering_by_wall(None, rectangle.surface_zones_by_wall) is None
    assert wall_scattering_by_wall({Wall.X0: 0.3}, None) == {Wall.X0: 0.3}


def test_endpoint_whole_wall_export_keeps_the_zone_scattering() -> None:
    scheme = _with(small_scheme(zoned=True), x0=(WholeWallZone(area="whole_wall", material=original_x0(), scattering=S),))
    other = ConstantImpedance(impedance_pa_s_m=2000.0)
    exported = scene_with_materials(scheme.scene, {wall: other for wall in Wall.all()})
    zones = exported.surface_zones_by_wall or {}
    assert zones["x0"][0].scattering == S and zones["x0"][0].material == other
    assert all(cells[0].scattering is None for name, cells in zones.items() if name != "x0")


def test_a_single_number_material_scattering_stays_one_dimensional() -> None:
    patches = (*(wall.wall_name() for wall in Wall.all() if wall is not Wall.X0), "x0@a", "x0@b")
    one = _scattering_by_patch(_input({"x0": _split({"value": 0.3, "source": "考卷自填"}, None)}, _typed(0.3)), patches, AXIS)
    np.testing.assert_array_equal(one, [0.1] * 5 + [0.3, 0.3])
