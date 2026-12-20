"""#2026 第一棒向下相容：未切區的切角房（四角整面材質；另一份前牆 x0 再切兩區）此刻算出來的值。

釘值考卷（``test_corner_wall_zoning_compat_2026.py``）跟錄答案的腳本共用這一支，兩邊取值的方法逐字相同。
只用改動前主線就有的入口。``exact`` 那一半逐位比（字串、鑰匙、名字、閉式的固定阻抗）；``geometric`` 那一半是
鏡像法與閉式公式算出的浮點數（面積、反彈點、Eyring 殘響時間），照跨處理器容差第 ① 級比。
有限元素能量不在這裡：直接解法器跨處理器會差末位、也沒有對應的容差級，逐位證據在交件報告的本機基準比對。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Final

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point
from aosr.reporting.scheme import Scheme
from tests.engine._corner_zoning_cases import FOUR_CUTS, WHOLE_CORNERS, plan_document, scheme
from tests.engine._directivity import DIRECTIVITY

SCHEMES: Final = ("four_cut", "zoned_front")


def build(name: str) -> Scheme:
    """四角都切、四角都給整面材質；``zoned_front`` 另把前牆 x0 切成兩區（_zoned_report_cases 的切法）。"""
    return scheme(f"compat-{name}", plan_document(cuts=FOUR_CUTS, corner_materials=WHOLE_CORNERS),
                  zoned_walls=name == "zoned_front")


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


def compute(name: str) -> dict[str, dict[str, object]]:
    """一份方案的全部釘值；``exact`` 逐位、``geometric`` 是 float.hex() 字串的清單（照第 ① 級容差比）。"""
    from aosr.gradient.boundary import scheme_patch_keys, surface_ids
    from aosr.gui.surrogate_slots import slot_key
    from aosr.physics.three_lane_report_plan import PlanRoom
    from aosr.reporting import fem_slices
    from aosr.reporting.fem_reduced_scheme import export_operators, scheme_corner_rows
    from aosr.reporting.physics_stage import prepare_checked_room
    from aosr.reporting.run_views_plan import plan_path_bounces
    from aosr.reporting.stage_one_walls import own_walls_key
    from aosr.reporting.validation import checked_scheme_inputs
    from aosr.scoring._six_category_plan import plan_shell

    item = build(name)
    plan = item.scene.plan
    assert plan is not None
    capabilities = load_capabilities(config_path("capabilities.toml"))
    _checked, documents = checked_scheme_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
    inputs = next(iter(documents.values()))[1]
    preparation = prepare_checked_room(documents)
    _fem_checked, fem_inputs = fem_slices._checked_fem_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
    operators = export_operators(item, capabilities=capabilities, directivity=DIRECTIVITY)
    shell = operators.shell
    assert shell is not None
    six = plan_shell(inputs, surface_ids(scheme_patch_keys(item)))
    areas = PlanRoom.of(plan, item.scene.room_m, item.scene.surface_zones_by_wall).layer_areas_m2()
    bounces = plan_path_bounces(plan=plan, room_m=item.scene.room_m, source=Point(0.5, 0.65, 0.6),
                                receiver=Point(1.6, 0.95, 0.6), reflection_order_k=2, furniture=None,
                                zones_by_wall=item.scene.surface_zones_by_wall)
    corner_rows = {layer: _hex(list(row)) for layer, row in sorted(scheme_corner_rows(item).items())}
    fixed = {layer: {frequency: value for frequency, value in sorted(rows.items())}
             for layer, rows in sorted(shell.fixed_impedances.items())}
    exact: dict[str, object] = {
        "plan_json": plan.model_dump_json(),
        "scheme_json_sha256": _sha(item.model_dump_json()),
        "slot_key": slot_key(item),
        "room_preparation_key": preparation.key,
        "fem_key_sha256": _sha(fem_slices.FemKey.from_inputs(fem_inputs).model_dump_json()),
        "corner_rows_sha256": _sha(json.dumps(corner_rows, sort_keys=True)),
        "own_walls_key": own_walls_key(item),
        "layer_names": list(areas),
        "surrogate_patch_keys": [[wall.wall_name(), zone] for wall, zone in operators.patch_keys],
        "surrogate_fixed_layers": list(shell.fixed_layers()),
        "surrogate_patch_layers": sorted(f"{wall.wall_name()}|{zone}={layer}"
                                         for (wall, zone), layer in shell.patch_layers.items()),
        "surrogate_fixed_impedances_sha256": _sha(json.dumps(_hex_keys(fixed), sort_keys=True)),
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


def _hex_keys(rows: Mapping[str, Mapping[float, object]]) -> dict[str, dict[str, object]]:
    return {layer: {float(frequency).hex(): _hex(value) for frequency, value in values.items()}
            for layer, values in rows.items()}
