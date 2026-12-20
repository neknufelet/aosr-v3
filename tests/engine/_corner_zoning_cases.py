"""#2026 第一棒考卷共用：合成切角房（3.0×2.0×1.5 m，數字考卷自己編，不是客戶資料）與斜牆分區的寫法。

這一支只用主線本來就有的入口、只回字典或方案，在改動前的主線上也匯入得了；新功能的符號一律在考卷函式裡匯入，
所以主線上是逐題紅，不是整檔收集失敗。
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from aosr.reporting.scheme import Scheme
from tests.engine._zoned_report_cases import small_scheme

HEIGHT_M = 1.5
NO_CUT: dict[str, float] = {"along_end_m": 0.0, "along_side_m": 0.0}
FRONT_CUT: dict[str, float] = {"along_end_m": 0.4, "along_side_m": 0.4}
BACK_CUT: dict[str, float] = {"along_end_m": 0.5, "along_side_m": 0.6}
FRONT_WIDTH_M = math.hypot(0.4, 0.4)
BACK_WIDTH_M = math.hypot(0.5, 0.6)
FOUR_CUTS: dict[str, dict[str, float]] = {
    "front_left": FRONT_CUT, "front_right": FRONT_CUT, "back_left": BACK_CUT, "back_right": BACK_CUT}
WIDTHS: dict[str, float] = {
    "front_left": FRONT_WIDTH_M, "front_right": FRONT_WIDTH_M, "back_left": BACK_WIDTH_M, "back_right": BACK_WIDTH_M}
# 四面斜牆整面各自的材料（未切區那一種寫法），前右另帶散射。
WHOLE_CORNERS: dict[str, dict[str, object]] = {
    "front_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 900.0}},
    "front_right": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1100.0},
                    "scattering": {"value": 0.35, "source": "考卷自填"}},
    "back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}},
    "back_right": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 700.0}},
}


def constant(value: float) -> dict[str, object]:
    return {"kind": "constant_impedance", "impedance_pa_s_m": value}


def cell(zone_id: str, u_m: tuple[float, float], v_m: tuple[float, float], impedance: float) -> dict[str, object]:
    """一區矩形（斜牆座標：u 從前牆或後牆那一端量起，v 是離地高）。"""
    return {"area": "rectangle", "id": zone_id, "u_m": list(u_m), "v_m": list(v_m), "material": constant(impedance)}


def u_split(width_m: float, at_m: float, a: float, b: float) -> list[dict[str, object]]:
    """沿斜牆寬切兩區：a 在 u=0 那一端（前牆或後牆那一側）、b 在側牆那一端，都是整面高。"""
    return [cell("a", (0.0, at_m), (0.0, HEIGHT_M), a), cell("b", (at_m, width_m), (0.0, HEIGHT_M), b)]


def v_split(width_m: float, at_m: float, a: float, b: float) -> list[dict[str, object]]:
    """沿高切兩區：a 在下、b 在上，都是整面寬。"""
    return [cell("a", (0.0, width_m), (0.0, at_m), a), cell("b", (0.0, width_m), (at_m, HEIGHT_M), b)]


def plan_document(*, front_wall: str = "x0", cuts: dict[str, dict[str, float]] | None = None,
                  corner_materials: Mapping[str, object] | None = None,
                  corner_zones: dict[str, list[dict[str, object]]] | None = None) -> dict[str, object]:
    """平面那一格的 JSON；沒給的角不切，``corner_zones`` 沒給就不寫這一格（舊方案的寫法）。"""
    plan: dict[str, object] = {
        "front_wall": front_wall, "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT, **(cuts or {})}
    if corner_materials is not None:
        plan["corner_materials"] = dict(corner_materials)
    if corner_zones is not None:
        plan["corner_zones"] = corner_zones
    return plan


def scheme(scheme_id: str, plan: dict[str, object], *, zoned_walls: bool = False,
           side_wall_zones: list[dict[str, object]] | None = None) -> Scheme:
    """小房（_zoned_report_cases.small_scheme）換上平面；``side_wall_zones`` 給了就把 y0 那一面換成這幾區。"""
    document = small_scheme(zoned=zoned_walls or side_wall_zones is not None).model_dump(mode="json")
    document["scene"]["plan"] = plan
    document["scene"]["low_frequency_axis"] = "search_octave_24"
    if side_wall_zones is not None:
        document["scene"]["surface_zones_by_wall"]["y0"] = side_wall_zones
    document["scheme_id"] = scheme_id
    return Scheme.model_validate(document)


def zoned_four_corners(*, a: float = 300.0, b: float = 5000.0, at_m: float = 0.2) -> dict[str, list[dict[str, object]]]:
    """四面斜牆都沿寬切兩區（a 窄、在前牆或後牆那一端），左右兩角同代號、同座標。"""
    return {corner: u_split(width, at_m, a, b) for corner, width in WIDTHS.items()}
