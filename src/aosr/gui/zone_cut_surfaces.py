"""切牆時比對補滿區的材料、散射及分區設定。"""
import json
from collections.abc import Mapping, Sequence

from aosr.gui.zone_design import DEFAULT_MODE, ZoneDesign
from aosr.geometry.zone_fill import Box, is_fill_id

type MaterialBox = tuple[Box, dict[str, object]]


def surface_key(source: str, surface: dict[str, object], settings: Mapping[str, object] | None) -> str:
    """沒寫做法與產品預設同義；已寫的其餘設定原樣比較。"""
    setting = settings.get(source) if settings else None
    if setting is None:
        setting = ZoneDesign(mode=DEFAULT_MODE).model_dump(mode="json")
    return json.dumps([surface, setting], sort_keys=True, ensure_ascii=False, default=str)


def uniform_fill_source(rectangles: Sequence[MaterialBox], settings: Mapping[str, object] | None) -> MaterialBox | None:
    """舊補滿區全同做法時，任一區都能把設定交給從頭補滿的新區。"""
    fills = [(box, surface) for box, surface in rectangles if is_fill_id(box.id)]
    wall_settings = settings or {}
    # 換初始牆材時，前端只保留明寫 fixed 的區，連設定有沒有寫都得相同。
    keys = {
        json.dumps([surface, box.id in wall_settings, wall_settings.get(box.id)],
                   sort_keys=True, ensure_ascii=False, default=str)
        for box, surface in fills
    }
    return fills[0] if len(keys) == 1 else None
