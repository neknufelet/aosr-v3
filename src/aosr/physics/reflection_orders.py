"""鏡像法反射階數的合法範圍（#2000 從 :mod:`aosr.physics.room_paths` 搬出，那一支照舊轉出同名）。

報表輸入關只要這兩格界線；分開住，有限元素分片身分 ``fem-v1`` 的閉包才不會為了兩個整數收進整個幾何路徑一族。
"""
from __future__ import annotations

from typing import Final

# max_order 合法範圍（含）1 到 8；0 與負數不成合約。上限是**量過的地方**，兩句理由：①排名鑑別力最高只量到
# K=8（反序率 K=3 的 2.6% → K=5 的 1.2% → K=8 的 0.3%，見 docs/decisions/stage-nine-reflection-order-is-a-setting.md）；
# ②路徑數立方成長（票 #341 實跑，量的時候把這一格暫時放寬才量得到上限以外那兩點：K=3 是 63 條、K=8 是 833 條、K=16 是 6017 條）。再往上要先量、要帶新的決策紙。
SUPPORTED_MIN_ORDER: Final[int] = 1
SUPPORTED_MAX_ORDER: Final[int] = 8
