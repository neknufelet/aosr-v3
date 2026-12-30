"""牆名考卷共用的房間：109 號房 part2d 的喇叭與主位，和把整間房轉 90 度的寫法（不碰瀏覽器、不碰舊替身）。

本體原樣來自 ``test_gui_wall_words.py``（#2216 B1）：那一支跑在考卷專用的舊程式樹、會跟舊替身一起退，
現行考卷改從這裡拿；它自己照舊留著原來那一份，退役時一起走。
"""
from __future__ import annotations

from typing import cast

from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import room109_document

# 109 part2d 存檔裡的喇叭與主位（公尺）。
LEFT_109 = (0.36810808858895405, 0.937648486381631)
RIGHT_109 = (0.36810808858895405, 3.4822329683114788)
PRIMARY_109 = (2.3865101734352736, 2.209940727346555)
Doc = dict[str, object]


def _part2d_layout() -> Doc:
    """109 號房、part2d 的喇叭與主位；周圍點跟著主位平移。"""
    document = room109_document("part2d-layout")
    speakers = cast(dict[str, dict[str, float]], document["speakers"])
    for name, (x, y) in (("left", LEFT_109), ("right", RIGHT_109)):
        speakers[name]["x"], speakers[name]["y"] = x, y
    points = cast(list[dict[str, object]], cast(Doc, document["receiver_set"])["points"])
    primary = next(cast(list[float], point["position_m"]) for point in points if point["role"] == "primary")
    dx, dy = PRIMARY_109[0] - primary[0], PRIMARY_109[1] - primary[1]
    for point in points:
        position = cast(list[float], point["position_m"])
        point["position_m"] = [position[0] + dx, position[1] + dy, position[2]]
    return document


def _turned(document: Doc, quarter_turns: int) -> Scheme:
    """整間房連喇叭、座位逆時針轉 90 度 × 次數（左右手不變，不是鏡像）：(x, y) → (Ly − y, x)，房間長寬互換。"""
    for _ in range(quarter_turns % 4):
        room = cast(dict[str, float], cast(Doc, document["scene"])["room_m"])
        ly = room["Ly"]

        def turn(x: float, y: float, ly: float = ly) -> tuple[float, float]:
            return ly - y, x

        for point in cast(dict[str, dict[str, float]], document["speakers"]).values():
            point["x"], point["y"] = turn(point["x"], point["y"])
        for receiver in cast(list[dict[str, object]], cast(Doc, document["receiver_set"])["points"]):
            position = cast(list[float], receiver["position_m"])
            receiver["position_m"] = [*turn(position[0], position[1]), position[2]]
        room["Lx"], room["Ly"] = room["Ly"], room["Lx"]
    return Scheme.model_validate(document)
