"""H1 切角房實測表門窗的雙精度子行程探針；不在父行程改 JAX 全域設定（底構造求值只收雙精度，#309）。

``shard``：有限元素分片收到的 y0 實測那一區是逐頻阻抗；``seams``：逐區接縫表裡有 y0 的實測木門那一區。
"""
from __future__ import annotations

import sys
from collections.abc import Sized
from typing import cast

from aosr.runtime import configure_calculation_jax
configure_calculation_jax()

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.materials import library
from aosr.physics.report_zone_seams import zone_measured_seams
from aosr.reporting import fem_slices
from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import NEW
from tests.engine.test_plan_zones import _zoned_document
from tests.engine.test_plan_zones_fem import _cut_zoned, _recording, _shard


def _measured_door_scheme() -> Scheme:
    door_wood_solid = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    door = library.fixed_surface(door_wood_solid)
    assert door is not None
    document = _zoned_document()
    cells = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    cells["y0"][0]["material"] = door.model_dump(mode="json")
    return _cut_zoned(document)


def shard_contract() -> None:
    """分片收到的 y0 實測那一區是長度＝頻點數的逐頻阻抗，不是單一個數。"""
    seen: list[dict[str, object]] = []
    setattr(fem_slices, "solve_plan_fem_energies_many", _recording(seen))
    capabilities = load_capabilities(config_path("capabilities.toml"))
    item = _measured_door_scheme()
    shard = _shard(item, capabilities)
    assert seen, "分片沒有呼叫有限元素"
    rows = cast(dict[Wall, dict[str, object]], seen[0]["zone_impedances"])
    n = len(shard.fem_key.frequency_hex)
    door = rows[Wall.Y0]["r0_c0"]
    assert isinstance(door, Sized) and len(door) == n, f"實測表那一區要是長度＝頻點數的逐頻值（不是單一個數）：{rows!r}"


def seams_contract() -> None:
    """逐區接縫表裡有 y0 的實測木門那一區。"""
    item = _measured_door_scheme()
    zones = item.scene.surface_zones_by_wall
    assert zones is not None
    seams = zone_measured_seams(zones, density_kg_m3=item.scene.density_kg_m3,
                                sound_speed_m_s=item.scene.sound_speed_m_s)
    assert seams is not None and "y0" in seams and "r0_c0" in seams["y0"]


if __name__ == "__main__":
    {"shard": shard_contract, "seams": seams_contract}[sys.argv[1]]()
