"""#2026 第一棒向下相容：沒用斜牆分區的切角房，加了 ``corner_zones`` 之後逐位不變（主線上就綠）。

兩份方案（四角整面材質；另一份前牆再切兩區）：方案 JSON（沒有 ``corner_zones`` 這一格）、替身槽位與房間預備的鑰匙、
有限元素分片鑰匙、第三階段斜牆阻抗、牆面身分、圖層名、替身的面片與固定圖層、六類評分的圖層對面片表、鏡像法反彈的牆
逐位比；面積、反彈點座標、Eyring 殘響時間照跨處理器容差第 ① 級比。答案在改動前的主線錄（見 _corner_wall_compat_answers）。
"""
from __future__ import annotations

import pytest

from tests.engine._corner_wall_compat_answers import ANSWERS
from tests.engine._corner_wall_compat_values import SCHEMES, build, compute
from tests.engine._cross_cpu_tolerance import GEOMETRIC_REL, Cell, assert_within, cell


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
    assert found["exact"].keys() == answer["exact"].keys()
    for key, expected in answer["exact"].items():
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
