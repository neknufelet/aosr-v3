"""非長方形房間的牆面分區從正式入口走一趟（#1454、#1458 回頭審：原本那幾題繞過正式入口，入口壞了照綠）。

- 單一方案那一路真的呼叫有限元素，收到的分區與每一區的阻抗是方案寫的（原本那幾題都注入能量，呼叫零次）。
- 有限元素正式入口（``fem_batch``）自己貼焊接距離：區界離牆端 1.6 µm 時網格建得起來（原本那題自己傳 snap_m）。
- 第二階段搜尋目錄建的時候方案就帶分區，重開目錄分區還在（原本那題建完才換方案）。
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import cast

import math
import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import ZoneCell
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstantImpedance
from aosr.physics import three_lane_report_plan
from aosr.physics.fem_batch import solve_plan_fem_energies_many
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting import pipeline
from aosr.reporting.scheme import Scheme
from aosr.search.store import SearchStore
from tests.engine._directivity import DIRECTIVITY
from aosr.reporting.evaluation import purpose_settings
from aosr.search.settings import SearchSettings
from aosr.search.store import SearchIdentity
from tests.engine._search_run_cases import ENGINE, registry_copy
from tests.engine._search_store_cases import reference_project, settings_document
from tests.engine._surface_zone_cases import NEW, rectangle_scene
from tests.engine.test_plan_zones_fem import _cut_zoned
from tests.engine.test_stage_two_plan_room import _plan


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def test_single_scheme_lane_hands_the_zones_to_the_fem(capabilities: CapabilityTable,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """抓：單一方案那一路的有限元素呼叫換成別的（或不給分區、給錯阻抗），考卷照綠。"""
    seen: list[dict[str, object]] = []

    def record(**kwargs: object) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
        seen.append(kwargs)
        candidates = cast(dict[str, tuple[dict[str, object], dict[str, object]]], kwargs["candidates"])
        count = len(cast(tuple[float, ...], kwargs["frequencies_hz"]))
        return {name: {(s, r): (1e-3,) * count for s in sources for r in receivers}
                for name, (sources, receivers) in candidates.items()}

    monkeypatch.setattr(three_lane_report_plan, "solve_plan_fem_energies_many", record)
    item = _cut_zoned()
    pipeline.run_scheme(
        item, capabilities=capabilities, directivity=DIRECTIVITY, quality_targets_path=config_path("quality_targets.toml"),
        engine_commit="0" * 40, program_fingerprint="calc-v1:" + "0" * 64, physics_identity="phys-v1:" + "0" * 64,
        run_date=date(2026, 12, 1))
    assert seen, "單一方案那一路沒有呼叫有限元素"
    scene = item.scene.surface_zones_by_wall
    assert scene is not None
    for call in seen:
        zones = cast(dict[str, tuple[RectangleZone, ...]], call["zones"])
        assert {wall: [cell.id for cell in cells] for wall, cells in zones.items()} == {
            wall: [cast(RectangleZone, cell).id for cell in cells] for wall, cells in scene.items()
            if any(isinstance(cell, RectangleZone) for cell in cells)}
        layers = cast(dict[str, object], call["layer_impedances"])
        # 左牆（外框 y0）每一區照方案寫的阻抗；平面上它叫 left，子圖層名「left.區代號」。
        for cell in scene["y0"]:
            zone = cast(RectangleZone, cell)
            assert layers[f"left.{zone.id}"] == cast(ConstantImpedance, zone.material).impedance_pa_s_m


def test_fem_entry_snaps_a_zone_edge_microns_from_the_wall_end() -> None:
    """抓：正式入口漏傳焊接距離（考卷自己傳就看不出來），區界離牆端 1.6 µm 時網格報重疊的面。"""
    room = Room(5.3, 4.1, 2.7)
    frame = PlanFrame("x0", room)
    depth, width = frame.depth_width()
    plan = PlanWalls(depth, width, SideWall(0.01, 0.0), SideWall(0.0, 0.0), (CornerCut(0.9, 0.9),) * 4)
    zones = {"y0": tuple(ZoneCell(name, u, (0.0, 2.7))
                         for name, u in (("a", (0.0, 0.9)), ("b", (0.9, 4.4)), ("c", (4.4, 5.3))))}
    energies = solve_plan_fem_energies_many(
        plan=plan, frame=frame, limits=PlanLimits(0.5, 1e-9),
        candidates={"c": ({"s": Point(1.5, 1.2, 1.2)}, {"r": Point(3.6, 2.4, 1.1)})},
        wall_impedances=dict.fromkeys(Wall.all(), 2000.0), frequencies_hz=(63.0,), density_kg_m3=1.2,
        sound_speed_m_s=343.0, zone_impedances={Wall.Y0: {"a": 900.0, "b": 2000.0, "c": 900.0}}, zones=zones)
    value = energies["c"][("s", "r")][0]
    assert math.isfinite(value) and value > 0.0


@pytest.mark.parametrize("extra", [{Wall.Y0: {"d": 900.0}}, {Wall.X0: {"a": 900.0}}], ids=["zone", "wall"])
def test_fem_entry_refuses_zone_impedances_without_a_zone(extra: dict[Wall, dict[str, float]]) -> None:
    """抓（#1458 回頭審）：阻抗給了分區清單裡沒有的區（或沒分區的牆）被悄悄略過，63 Hz 結果跟沒給逐位相同。"""
    room = Room(5.3, 4.1, 2.7)
    frame = PlanFrame("x0", room)
    depth, width = frame.depth_width()
    plan = PlanWalls(depth, width, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (CornerCut(0.9, 0.9),) * 4)
    zones = {"y0": (ZoneCell("a", (0.0, 2.0), (0.0, 2.7)), ZoneCell("b", (2.0, 5.3), (0.0, 2.7)))}
    given = {Wall.Y0: {"a": 900.0, "b": 2000.0}}
    for wall, rows in extra.items():
        given[wall] = given.get(wall, {}) | rows
    with pytest.raises(ValueError, match="分區清單裡沒有"):
        solve_plan_fem_energies_many(
            plan=plan, frame=frame, limits=PlanLimits(0.5, 1e-9),
            candidates={"c": ({"s": Point(1.5, 1.2, 1.2)}, {"r": Point(3.6, 2.4, 1.1)})},
            wall_impedances=dict.fromkeys(Wall.all(), 2000.0), frequencies_hz=(63.0,), density_kg_m3=1.2,
            sound_speed_m_s=343.0, zone_impedances=given, zones=zones)


def test_stage_two_directory_keeps_the_plan_zones(tmp_path: Path) -> None:
    """抓：搜尋目錄建的時候不收（或悄悄丟掉）分區，考卷照綠（原本那題建完目錄才把分區換進方案）。"""
    work = tmp_path / "work"
    work.mkdir()
    project = reference_project(work)
    scene = project.scene.model_dump(mode="json")
    scene.pop("impedance_pa_s_per_m_by_wall")
    zoned = Scheme.model_validate(project.model_dump(mode="json") | {"scene": scene | {
        "plan": _plan().model_dump(mode="json"), NEW: rectangle_scene(only_wall="ceiling")[NEW]}})
    settings = SearchSettings.model_validate(settings_document() | {"purpose": zoned.purpose, "budget": 3})
    identity = SearchIdentity("phys-v1:" + "b" * 64, ENGINE, purpose_settings(registry_copy(work), zoned.purpose))
    store = SearchStore.create(work / "searches", project=zoned, settings=settings, identity=identity,
                               versions={"python": "test", "optuna": "test", "numpy": "test"})
    reopened = SearchStore.open(store.path)
    zones = reopened.project.scene.surface_zones_by_wall
    assert zones is not None and [cast(RectangleZone, cell).id for cell in zones["ceiling"]] == [
        "r0_c0", "r0_c1", "r1_c0", "r1_c1"]
    assert zones == zoned.scene.surface_zones_by_wall
    assert reopened.project.scene.plan == _plan()
