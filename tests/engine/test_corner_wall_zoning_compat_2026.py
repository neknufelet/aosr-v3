"""#2026 第一棒向下相容：沒用斜牆分區的切角房，加了 ``corner_zones`` 之後逐位不變（主線上就綠）。

兩份方案（四角整面材質；另一份前牆再切兩區）：方案 JSON（沒有 ``corner_zones`` 這一格）、房間預備的鑰匙、
有限元素分片鑰匙、第三階段斜牆阻抗、牆面身分、圖層名、可搜的面片與固定的斜牆、六類評分的圖層對面片表、鏡像法反彈的牆
逐位比；面積、反彈點座標、Eyring 殘響時間照跨處理器容差第 ① 級比。答案在改動前的主線錄（見 _corner_wall_compat_answers）。
答案檔裡 ``RETIRED`` 那兩格（替身放哪一格、替身的面片對圖層表）只有舊的替身流程才有，直接求解沒有，不比（#2216）。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Final

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.geometry.patch_keys import surface_ids
from aosr.geometry.shoebox import Point
from aosr.physics.three_lane_report_plan import PlanRoom
from aosr.reporting import fem_slices
from aosr.reporting.physics_stage import prepare_checked_room
from aosr.reporting.run_views_plan import plan_path_bounces
from aosr.scoring.scheme import Scheme
from aosr.geometry.report_plan import effective_plan
from aosr.reporting.scheme_coordinates import scheme_patch_keys
from aosr.reporting.stage_one_walls import own_walls_key
from aosr.reporting.stage_three_plan import corner_rows
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring._six_category_plan import plan_shell
from tests.engine._corner_wall_compat_answers import ANSWERS
from tests.engine._corner_zoning_cases import FOUR_CUTS, WHOLE_CORNERS, plan_document, scheme
from tests.engine._cross_cpu_tolerance import GEOMETRIC_REL, Cell, assert_within, cell
from tests.engine._directivity import DIRECTIVITY

SCHEMES: Final = ("four_cut", "zoned_front")
RETIRED: Final = frozenset({"slot_key", "surrogate_patch_layers"})


def build(name: str) -> Scheme:
    """四角都切、四角都給整面材質；``zoned_front`` 另把前牆 x0 切成兩區。"""
    return scheme(f"compat-{name}", plan_document(cuts=FOUR_CUTS, corner_materials=WHOLE_CORNERS), zoned_walls=name == "zoned_front")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hex(value: object) -> object:
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, complex):
        return [value.real.hex(), value.imag.hex()]
    if isinstance(value, (list, tuple)):
        return [_hex(item) for item in value]
    return value


def _corner_impedances(item: Scheme) -> dict[str, dict[float, object]]:
    """第三階段每一面斜牆在低頻軸上的阻抗（直接求解排計畫用的同一支），照圖層名排。"""
    plan, scene = effective_plan(item.scene.plan, item.scene.room_m), item.scene
    assert plan is not None and scene.low_frequency_axis is not None
    axis = tuple(low_frequency_axis_frequencies(scene.low_frequency_axis)[0])
    rows = corner_rows(plan, scene.room_m, axis, density_kg_m3=scene.density_kg_m3, sound_speed_m_s=scene.sound_speed_m_s)
    return {name: dict(zip(axis, rows[name], strict=True)) for name in sorted(rows)}


def _hex_keys(rows: Mapping[str, Mapping[float, object]]) -> dict[str, dict[str, object]]:
    return {layer: {float(frequency).hex(): _hex(value) for frequency, value in sorted(values.items())} for layer, values in rows.items()}


def compute(name: str) -> dict[str, dict[str, object]]:
    """一份方案的全部釘值；``exact`` 逐位、``geometric`` 是 float.hex() 字串的清單（照第 ① 級容差比）。取值的方法照錄答案的那一支。"""
    item = build(name)
    plan = item.scene.plan
    assert plan is not None
    capabilities = load_capabilities(config_path("capabilities.toml"))
    _checked, documents = checked_scheme_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
    preparation = prepare_checked_room(documents)
    _fem_checked, fem_inputs = fem_slices._checked_fem_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
    patches, corners = scheme_patch_keys(item), _corner_impedances(item)
    six = plan_shell(next(iter(documents.values()))[1], surface_ids(patches))
    areas = PlanRoom.of(plan, item.scene.room_m, item.scene.surface_zones_by_wall).layer_areas_m2()
    bounces = plan_path_bounces(plan=plan, room_m=item.scene.room_m, source=Point(0.5, 0.65, 0.6), receiver=Point(1.6, 0.95, 0.6),
                                reflection_order_k=2, furniture=None, zones_by_wall=item.scene.surface_zones_by_wall)
    exact: dict[str, object] = {
        "plan_json": plan.model_dump_json(),
        "scheme_json_sha256": _sha(item.model_dump_json()),
        "room_preparation_key": preparation.key,
        "fem_key_sha256": _sha(fem_slices.FemKey.from_inputs(fem_inputs).model_dump_json()),
        "corner_rows_sha256": _sha(json.dumps({layer: _hex(list(row)) for layer, row in corners.items()}, sort_keys=True)),
        "own_walls_key": own_walls_key(item),
        "layer_names": list(areas),
        "surrogate_patch_keys": [[wall.wall_name(), zone] for wall, zone in patches],
        "surrogate_fixed_layers": list(corners),
        "surrogate_fixed_impedances_sha256": _sha(json.dumps(_hex_keys(corners), sort_keys=True)),
        "six_category_layers": list(six.layers),
        "six_category_patch_ids": list(six.patch_ids),
        "six_category_fixed_patch_ids": list(six.fixed_patch_ids),
        "six_category_layer_patch": [int(value) for value in six.layer_patch],
        "bounce_walls": [[[[wall, zone] for wall, zone in walls] for walls, _point in path] for path in bounces],
    }
    geometric: dict[str, object] = {
        "layer_areas_m2": [value.hex() for value in areas.values()],
        "bounce_points": [coordinate.hex() for path in bounces for _walls, point in path for coordinate in point],
        "t60": [float(value).hex() for _band, value in sorted(preparation.solved.t60.items())],
    }
    return {"exact": exact, "geometric": geometric}


def test_unzoned_plan_json_has_no_corner_zones_field() -> None:
    """舊方案照存：平面那一格不寫 ``corner_zones``（沒給就不寫出），讀回來也一樣。"""
    for name in SCHEMES:
        item = build(name)
        assert item.scene.plan is not None
        assert "corner_zones" not in item.model_dump_json()
        assert item.scene.plan.model_dump_json() == ANSWERS[name]["exact"]["plan_json"]


@pytest.mark.parametrize("name", SCHEMES)
def test_unzoned_corner_room_is_bit_identical_to_main(name: str) -> None:
    """未切區的切角房：每一個逐位項跟主線一樣，浮點項在第 ① 級容差內（實測兩邊逐位相同）。"""
    answer = ANSWERS[name]
    found = compute(name)
    pinned = {key: value for key, value in answer["exact"].items() if key not in RETIRED}
    assert len(answer["exact"]) - len(pinned) == len(RETIRED) and found["exact"].keys() == pinned.keys()
    for key, expected in pinned.items():
        assert found["exact"][key] == expected, key
    assert found["geometric"].keys() == answer["geometric"].keys()
    # 反彈點座標可能正好是 0（落在 x0、y0 或地板上）：絕對容差取外框最長邊 3 m 乘同一個相對容差。
    floors = {"bounce_points": GEOMETRIC_REL * 3.0}
    cells: list[Cell] = []
    for key, expected in answer["geometric"].items():
        actual = found["geometric"][key]
        assert isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected), key
        cells.extend(cell(f"{name}.{key}[{index}]", got, want, rel=GEOMETRIC_REL, abs_=floors.get(key, 0.0))
                     for index, (got, want) in enumerate(zip(actual, expected, strict=True)))
    assert_within(cells)
