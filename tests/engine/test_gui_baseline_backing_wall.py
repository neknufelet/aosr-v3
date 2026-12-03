"""背後換過的區，原牆基準要照設計設定記的那一份換之前的牆（Astra 補審第十二批 #1141 r2-A）。

x0 的 a 交給搜尋，背後先換成材料庫的「磚牆（上漆）」（整塊當牆，網頁把換之前的原牆 1646.4 記進設計設定 ``backing_wall``），
再貼一層棉；沒指原方案。修前結果頁拆掉棉就拿貼在後面的那一面當原牆＝新換的磚牆，背後換牆這一步看不見，改善與施工清單都
算錯。分區編輯器的先後是：指了原方案照原方案、沒指時背後換過的照設計設定記的那一份、再來才拆加貼層；結果頁照同一個先後。
期望值手寫。
"""
from __future__ import annotations

from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_result import derive_baseline
from aosr.materials.construction_models import MountedOnWall
from aosr.materials.library import FixedEntry, builtin_entries
from tests.engine._zone_result_cases import mounted, original_x0
from tests.engine._zoned_report_cases import split_x0, with_x0

BRICK = next(entry for entry in builtin_entries() if isinstance(entry, FixedEntry) and entry.id == "brick_painted")


def _case() -> tuple[MountedOnWall, DesignSettings]:
    wool = mounted(original_x0())
    on_brick = MountedOnWall(kind="mounted_on_wall", layers=wool.layers, wall=BRICK.surface_material())
    a = ZoneDesign.model_validate({"mode": "search", "backing_entry": BRICK.id,
                                   "backing_wall": original_x0().model_dump(mode="json")})
    return on_brick, DesignSettings(scheme_id="backed", zones={"x0": {"a": a, "b": ZoneDesign(mode="fixed")}})


def test_a_zone_whose_backing_was_swapped_falls_back_to_the_wall_recorded_before_the_swap() -> None:
    """抓 r2-A：沒指原方案，背後換成磚牆再貼棉；修前基準拿磚牆當原牆。"""
    on_brick, design = _case()
    scheme = with_x0(split_x0(on_brick, original_x0()))
    row = next(item for item in derive_baseline(scheme, settings=design).zones if (item.wall, item.zone_id) == ("x0", "a"))
    assert (row.baseline, row.source) == (original_x0(), "unwrapped")


def test_without_a_recorded_backing_the_mounted_layers_are_still_unwrapped() -> None:
    """對照：設計設定沒記換之前的牆（沒換過背後）照舊拆加貼層；沒給設計設定也一樣。"""
    on_brick, _ = _case()
    scheme = with_x0(split_x0(on_brick, original_x0()))
    plain = DesignSettings(scheme_id="backed", zones={"x0": {"a": ZoneDesign(mode="search"), "b": ZoneDesign(mode="fixed")}})
    for settings in (plain, None):
        row = next(item for item in derive_baseline(scheme, settings=settings).zones if (item.wall, item.zone_id) == ("x0", "a"))
        assert (row.baseline, row.source) == (BRICK.surface_material(), "unwrapped")
