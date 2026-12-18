"""家具種類（#2000 從 :mod:`aosr.geometry.furniture` 搬出，那一支照舊轉出同名）。

輸入關（報表輸入、方案）只要種類名與貼不貼地；鏡射、遮擋與盒子幾何留在 ``furniture``。
分開住，有限元素分片身分 ``fem-v1`` 的閉包才不會把家具反射幾何一起收進去。
"""
from __future__ import annotations

from enum import StrEnum


class FurnitureKind(StrEnum):
    """家具種類；沙發／座椅貼地，其餘只表示懸空的板。"""

    SOFA = "sofa"
    CHAIR = "chair"
    COFFEE_TABLE = "coffee_table"
    DESK = "desk"
    CEILING_CLOUD = "ceiling_cloud"

    @property
    def grounded(self) -> bool:
        """底面是否須在地板接觸帶內。"""
        return self in (FurnitureKind.SOFA, FurnitureKind.CHAIR)
