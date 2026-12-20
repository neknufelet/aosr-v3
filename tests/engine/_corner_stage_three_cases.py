"""#2026 第二棒考卷共用：斜牆分區當第三階段可調面片的合成切角房（數字考卷自己編，不是客戶資料）。

兩間房：
- 小房（3.0×2.0×1.5 m，第一棒那一間）：前兩角沿寬切兩區（a 在前牆那一端、b 在側牆那一端），後兩角整面材質（固定圖層），
  側牆 y0 也切兩區且代號同樣是 a、b（撞名題）。建真的完整模型與替身用。
- 六類房（六類考卷的 4.5×3.5×2.6 m 分區房）：後兩角斜切、各沿寬切兩區，兩區都是跟固定原牆同一種固定阻抗；
  配合成替身矩陣考六類鏈、合併與綁定（同 #2024 探針的作法，不建完整模型）。

這一支只用主線本來就有的入口、只回字典或方案，在改動前的主線上也匯入得了；新功能的符號一律在考卷函式或探針裡匯入。
"""
from __future__ import annotations

import math
from functools import cache

from aosr.reporting.scheme import Scheme
from tests.engine._corner_zoning_cases import (
    FOUR_CUTS, FRONT_CUT, FRONT_WIDTH_M, HEIGHT_M, WHOLE_CORNERS, cell, plan_document, scheme, u_split, v_split, BACK_WIDTH_M,
)

# 小房：前兩角 a 區 300、b 區 5000（Pa·s/m）；後兩角整面（第一棒的整面材質）。
ZONE_A = 300.0
ZONE_B = 5000.0
SPLIT_M = 0.2
BACK_WHOLE = {"back_left": WHOLE_CORNERS["back_left"], "back_right": WHOLE_CORNERS["back_right"]}
SIDE_ZONES = [cell("a", (0.0, 1.5), (0.0, HEIGHT_M), 2000.0), cell("b", (1.5, 3.0), (0.0, HEIGHT_M), 2000.0)]
# 小房的面片代號（外框牆照牆序、斜牆分區接在後面、角照前左前右後左後右）。
MIXED_SURFACES = ("floor", "ceiling", "x0@a", "x0@b", "xL", "y0@a", "y0@b", "yL",
                  "front_left@a", "front_left@b", "front_right@a", "front_right@b")


def mixed(scheme_id: str = "cs3-mixed", *, right_split_m: float = SPLIT_M) -> Scheme:
    """小房：前兩角分區（可調面片）、後兩角整面（固定圖層）、側牆 y0 同代號兩區；``right_split_m`` 改前右的切點就不對稱。"""
    zones = {"front_left": u_split(FRONT_WIDTH_M, SPLIT_M, ZONE_A, ZONE_B),
             "front_right": u_split(FRONT_WIDTH_M, right_split_m, ZONE_A, ZONE_B)}
    return scheme(scheme_id, plan_document(cuts=FOUR_CUTS, corner_materials=BACK_WHOLE, corner_zones=zones),
                  zoned_walls=True, side_wall_zones=SIDE_ZONES)


def all_zoned(scheme_id: str = "cs3-all") -> Scheme:
    """小房四角都分區：前兩角沿寬（垂直界線）、後兩角沿高（水平界線）；沒有整面斜牆，替身沒有固定圖層。"""
    zones = {"front_left": u_split(FRONT_WIDTH_M, SPLIT_M, ZONE_A, ZONE_B),
             "front_right": u_split(FRONT_WIDTH_M, SPLIT_M, ZONE_A, ZONE_B),
             "back_left": v_split(BACK_WIDTH_M, 0.6, 800.0, 2500.0),
             "back_right": v_split(BACK_WIDTH_M, 0.6, 800.0, 2500.0)}
    return scheme(scheme_id, plan_document(cuts=FOUR_CUTS, corner_zones=zones))


def one_corner(scheme_id: str = "cs3-one") -> Scheme:
    """小房只切前左一角、沿寬在 0.28 m 分兩區（a 355、b 1990 Pa·s/m），外框六面是六個固定阻抗（沒有分區清單）：
    #2026 第二棒 R1 審查擋項 1 那一間（外框沒分區、只有斜牆分區）。"""
    return scheme(scheme_id, plan_document(cuts={"front_left": FRONT_CUT},
                                           corner_zones={"front_left": u_split(FRONT_WIDTH_M, 0.28, 355.0, 1990.0)}))


def front_only_back_uneven(scheme_id: str = "cs3-front-ok") -> Scheme:
    """前兩角對稱分區、後左分區而後右整面：只綁前面那一對時不受後面那一對不對稱影響。"""
    zones = {"front_left": u_split(FRONT_WIDTH_M, SPLIT_M, ZONE_A, ZONE_B),
             "front_right": u_split(FRONT_WIDTH_M, SPLIT_M, ZONE_A, ZONE_B),
             "back_left": v_split(BACK_WIDTH_M, 0.6, 800.0, 2500.0)}
    return scheme(scheme_id, plan_document(cuts=FOUR_CUTS, corner_materials={"back_right": WHOLE_CORNERS["back_right"]},
                                           corner_zones=zones))


# ---- 六類房 ----

SAME = 411.6 * 130.0
"""同一種固定原牆（Pa·s/m），同 #2024 探針。"""
OTHER = 411.6 * 150.0
CUT = {"along_end_m": 0.8, "along_side_m": 0.8}
SIX_WIDTH_M = math.hypot(0.8, 0.8)
SIX_HEIGHT_M = 2.6
SIX_SPLIT_M = 0.4
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
# 開跑固定的面片：外框四片與兩面斜牆的 a 區同一種固定阻抗（要併成一片）；ceiling 另一種；y0 同材質但不固定；
# x0@b 與兩面斜牆的 b 區可調（b 區原牆也是同一種固定阻抗，可調就不准併）。
SIX_FROZEN = ("floor", "ceiling", "x0@a", "xL", "yL", "back_left@a", "back_right@a")
SIX_TUNED = ("x0@b", "back_left@b", "back_right@b")
SIX_TIE = ("back_left@b", "back_right@b")


def _constant(value: float) -> dict[str, object]:
    return {"kind": "constant_impedance", "impedance_pa_s_m": value}


def _six_cells(split_m: float) -> list[dict[str, object]]:
    return [{"area": "rectangle", "id": "a", "u_m": [0.0, split_m], "v_m": [0.0, SIX_HEIGHT_M], "material": _constant(SAME)},
            {"area": "rectangle", "id": "b", "u_m": [split_m, SIX_WIDTH_M], "v_m": [0.0, SIX_HEIGHT_M],
             "material": _constant(SAME)}]


@cache
def six_scheme(right_split_m: float = SIX_SPLIT_M) -> Scheme:
    """六類考卷的分區房（x0 兩區），原牆換成兩種固定阻抗，後兩角斜切、各切兩區；``right_split_m`` 改後右切點就不對稱。"""
    from tests.engine import _six_category_jax_cases as cases

    document = cases.scheme_case("zoned").model_dump(mode="json")
    zones = document["scene"]["surface_zones_by_wall"]
    for wall in ("floor", "xL", "y0", "yL"):
        zones[wall][0]["material"] = _constant(SAME)
    zones["ceiling"][0]["material"] = _constant(OTHER)
    for item in zones["x0"]:
        if item["id"] == "a":
            item["material"] = _constant(SAME)
    document["scene"]["plan"] = {
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": CUT, "back_right": CUT,
        "corner_zones": {"back_left": _six_cells(SIX_SPLIT_M), "back_right": _six_cells(right_split_m)}}
    document["scheme_id"] = f"cs3-six-{right_split_m}"
    return Scheme.model_validate(document)
