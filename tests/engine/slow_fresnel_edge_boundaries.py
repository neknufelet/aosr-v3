"""#702 五條板邊界線的總代價跳動，整套單一方案跑完（本機合併前驗收；雲端不收 ``slow_*``）。

合成參考房 ``blueprint/scheme_reference_room.json``，喇叭、座位固定，只挪一片板子；低頻有限元素注入同一份能量，
所以總代價的變化全部來自幾何路徑。改動前的主線在界線兩側 0.4 mm 跳 0.013～0.811。
"""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.reporting.compare import compare_results
from aosr.reporting.scheme import Scheme
from tests.engine.test_stage_two_plan_room import _run

REPO_ROOT = Path(__file__).resolve().parents[2]
# 兩個數字都是暫定，合併前請 Florian 核准。
STEP_LIMIT = 0.002       # 界線兩側合計 0.4 mm 的總代價變化
PER_MM_LIMIT = 0.003     # 界線前後 2 公分內，每挪 1 mm 的總代價變化
OFFSETS_MM = (-20.0, -10.0, -5.0, -1.0, -0.2, 0.2, 1.0, 5.0, 10.0, 20.0)

SPEAKERS = {"left": {"x": 1.0, "y": 1.4, "z": 1.2}, "right": {"x": 1.0, "y": 2.6, "z": 1.2}}
RECEIVERS = {"main": (3.0, 2.0, 1.2), "front": (2.9, 2.0, 1.2), "back": (3.1, 2.0, 1.2), "left": (3.0, 1.9, 1.2),
             "right": (3.0, 2.1, 1.2), "up": (3.0, 2.0, 1.3), "down": (3.0, 2.0, 1.1)}
Item = dict[str, object]


def _desk(near: float) -> Item:
    """桌板寬 2 m、深 0.7 m、頂面高 0.72 m；``near`` 是近喇叭那一邊的 x。座位在 x=3、面向喇叭。"""
    return {"furniture_id": "desk", "kind": "desk", "material": "wood", "width_m": 2.0, "depth_m": 0.7, "height_m": 0.03,
            "placement": {"forward_m": 3.0 - (near + 0.35), "left_m": 0.0, "bottom_height_m": 0.69, "yaw_deg": 0.0}}


def _cloud(center: float) -> Item:
    """1.2×1.2 m、厚 5 cm、底面離地 2.4 m 的水平天雲；``center`` 是中心的 x。"""
    return {"furniture_id": "cloud", "kind": "ceiling_cloud", "material": "wood", "width_m": 1.2, "depth_m": 1.2,
            "height_m": 0.05, "placement": {"bottom_center_m": [center, 2.0, 2.4], "yaw_deg": 0.0}}


BOUNDARIES: dict[str, tuple[Callable[[float], Item], float]] = {
    "desk_reflection_far_edge": (_desk, 1.3),
    "desk_blocks_floor": (_desk, 1.425),
    "desk_reflection_near_edge": (_desk, 2.0),
    "cloud_reflection": (_cloud, 1.4),
    "cloud_blocks_ceiling": (_cloud, 2.9 + 1.0 / 30.0),
}


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _scheme(item: Item) -> Scheme:
    document = json.loads((REPO_ROOT / "blueprint/scheme_reference_room.json").read_text(encoding="utf-8"))
    document["speakers"] = SPEAKERS
    for point in document["receiver_set"]["points"]:
        point["position_m"] = list(RECEIVERS[point["receiver_id"]])
    document["furniture"] = [item]
    return Scheme.model_validate(document)


def _total_cost(item: Item, capabilities: CapabilityTable) -> float:
    result = _run(_scheme(item), capabilities)
    targets = load_quality_targets(config_path("quality_targets.toml"))
    row, = compare_results([result], quality_targets=targets, run_date=date(2026, 12, 17)).rankable
    return float(row.total_cost)


@pytest.mark.parametrize("name", BOUNDARIES)
def test_total_cost_does_not_jump_at_the_panel_edge(name: str, capabilities: CapabilityTable,
                                                    record_property: Callable[[str, object], None]) -> None:
    build, edge = BOUNDARIES[name]
    costs = [_total_cost(build(edge + offset / 1000.0), capabilities) for offset in OFFSETS_MM]
    changes = {(a, b): abs(y - x) for a, b, x, y in zip(OFFSETS_MM, OFFSETS_MM[1:], costs, costs[1:])}
    per_mm = max(change / (b - a) for (a, b), change in changes.items())
    record_property("step_0.4mm", round(changes[(-0.2, 0.2)], 6))  # 實測值留在 JUnit 收據
    record_property("largest_per_mm", round(per_mm, 6))
    record_property("total_costs", [round(cost, 6) for cost in costs])
    assert max(costs) > min(costs)  # 板子真的有影響，不是兩邊都沒算到
    assert changes[(-0.2, 0.2)] < STEP_LIMIT, (name, changes)
    assert per_mm < PER_MM_LIMIT, (name, changes)
