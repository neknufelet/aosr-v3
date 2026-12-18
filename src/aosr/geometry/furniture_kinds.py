"""家具種類（#2000 從 :mod:`aosr.geometry.furniture` 搬出，那一支照舊轉出同名）。

輸入關（報表輸入、方案）只要種類名與貼不貼地；鏡射、遮擋與盒子幾何留在 ``furniture``。
分開住，有限元素分片身分 ``fem-v1`` 的閉包才不會把家具反射幾何一起收進去。
"""
from __future__ import annotations

from enum import StrEnum


class FurnitureKind(StrEnum):
    """家具種類；沙發／座椅貼地，其餘只表示懸空的板。

    側板（#2013）只從方案的 ``side_panels`` 成對展開而來，不能當一件家具單獨擺；它是唯一准任意水平偏角的種類。
    """

    SOFA = "sofa"
    CHAIR = "chair"
    COFFEE_TABLE = "coffee_table"
    DESK = "desk"
    CEILING_CLOUD = "ceiling_cloud"
    SIDE_PANEL = "side_panel"

    @property
    def grounded(self) -> bool:
        """底面是否須在地板接觸帶內。"""
        return self in (FurnitureKind.SOFA, FurnitureKind.CHAIR)
