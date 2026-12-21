"""斜牆分區的左右對稱配對（#2026 第三棒）：前左↔前右、後左↔後右，兩面斜牆切法一樣時同一代號的兩區成一對。

配對只認引擎開跑前那一套斜牆檢查（``stage_three_plan.checked_corner_ties``）：這一對斜牆整面切法要左右對稱
（寬一樣、區代號一樣、同一代號的位置一樣），綁上去的才保證開跑時照樣過。對稱軸不在房間正中時，跟左右兩面側牆一樣不配。
給人看的句子不寫角名或子圖層名，只寫「左前斜牆」這種白話；``{first}``／``{second}``／``{other}`` 由畫面換成號碼。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from aosr.gui.wall_words import CORNER_WORDS
from aosr.physics.report_plan import corner_widths, ordered_corner_zones
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_three_plan import CORNER_PAIRS, MIRROR_CORNER, checked_corner_ties, corner_surface_id

# 這三種沒配成的說法：對面那一角沒切斜牆、切法不一樣、對面那一區不是最佳化材料。
NO_TWIN_CORNER: Final = "對面那一角沒有斜牆"
CUT_DIFFERS: Final = "兩面斜牆的切法不一樣"


def symmetric_corner_pairs(scheme: Scheme) -> dict[tuple[str, str], bool]:
    """每一對斜牆（左邊那一角在前）的切法左右對不對稱：兩角都切了分區、而且開跑前那一套斜牆檢查過得了才算對稱。
    兩角都沒分區的那一對不列。"""
    plan = scheme.scene.plan
    if plan is None:
        return {}
    zones = dict(ordered_corner_zones(plan.corner_zones))
    found: dict[tuple[str, str], bool] = {}
    for left, right in CORNER_PAIRS:
        if left not in zones and right not in zones:
            continue
        source = left if left in zones else right
        ties = [(corner_surface_id(left, cell.id), corner_surface_id(right, cell.id)) for cell in zones[source]]
        try:
            checked_corner_ties(plan, scheme.scene.room_m, ties)
        except ValueError:
            found[(left, right)] = False
        else:
            found[(left, right)] = True
    return found


def twin_surface(surface: str) -> str:
    """斜牆一區對面那一角同一代號的面片代號（「前左@a」→「前右@a」）。"""
    corner, _, zone = surface.partition("@")
    return corner_surface_id(MIRROR_CORNER[corner], zone)


def corner_miss_words(scheme: Scheme, surface: str) -> tuple[str, str, str]:
    """這一區（最佳化材料）配不成的原因：（摘要、原因、細節）三句；對面那一區不是最佳化材料不在這裡（呼叫端自己寫）。"""
    corner = surface.partition("@")[0]
    twin = MIRROR_CORNER[corner]
    plan = scheme.scene.plan
    cut = set(corner_widths(plan, scheme.scene.room_m)) if plan is not None else set()
    if twin not in cut:
        return (f"{NO_TWIN_CORNER}，各自調", NO_TWIN_CORNER,
                f"{{first}} 在{CORNER_WORDS[corner]}，對面那一角沒有斜牆，所以沒有對象可以配。")
    return (f"{CORNER_WORDS[twin]}切法跟這一面不一樣，各自調", CUT_DIFFERS,
            f"{{first}} 在{CORNER_WORDS[corner]}，{CORNER_WORDS[twin]}的寬度或切法跟這一面不一樣，所以不配成一對；"
            "兩面切成一樣（可以用「兩邊一起畫」）就會配成一對。")


def corner_partners(scheme: Scheme, surfaces: Sequence[str]) -> dict[str, str]:
    """畫面「這一區跟哪一區左右對稱」那一句要的：切法對稱的兩面斜牆，同一代號的兩區雙向登記（不看做法）。"""
    symmetric = symmetric_corner_pairs(scheme)
    listed = set(surfaces)
    partners: dict[str, str] = {}
    for surface in surfaces:
        corner = surface.partition("@")[0]
        pair = next((pair for pair in CORNER_PAIRS if corner in pair), None)
        if pair is None or not symmetric.get(pair, False):
            continue
        twin = twin_surface(surface)
        if twin in listed:
            partners[surface] = twin
    return partners


def corner_projections(scheme: Scheme) -> dict[str, tuple[str, None]]:
    """真的切出來的每一面斜牆鏡像落在哪一面（對面那一角，兩面的 u 都從前或後牆那一端量起，所以兩軸都不翻）。"""
    plan = scheme.scene.plan
    if plan is None:
        return {}
    cut = corner_widths(plan, scheme.scene.room_m)
    return {corner: (MIRROR_CORNER[corner], None) for corner in cut}


def corner_zone_surfaces(scheme: Scheme) -> list[str]:
    """方案裡每一區斜牆分區的面片代號（角照 CORNERS、區照方案）。"""
    plan = scheme.scene.plan
    return [] if plan is None else [corner_surface_id(corner, cell.id)
                                    for corner, cells in ordered_corner_zones(plan.corner_zones) for cell in cells]
