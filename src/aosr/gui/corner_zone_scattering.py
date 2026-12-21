"""03 頁斜牆分區畫面上的散射那一句（#2026 第三棒）。

斜牆分區沒自帶散射時，引擎照那一角對到的外框側牆整面散射算（``gradient.boundary.scheme_corner_walls``、
``physics.plan_layer_materials.PlanLayerMaterials.scattering_on_axis``）；畫面照同一條講，不顯示產品預設值冒充。
側牆自己也沒填，引擎才用產品預設值，畫面照實講是一般值。這一支只排字，不改存檔。
"""
from __future__ import annotations

from collections.abc import Mapping

from pydantic import ValidationError

from aosr.gradient.boundary import scheme_corner_walls
from aosr.gui.wall_words import wall_words
from aosr.materials.scattering import MaterialScattering
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.report_plan import ordered_corner_zones
from aosr.physics.report_surfaces import WallScattering, wall_scattering
from aosr.reporting.scheme import Scheme


def _number(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def scattering_text(scattering: WallScattering) -> str:
    """一個數照寫；逐頻帶的寫最低到最高。"""
    if isinstance(scattering, MaterialScattering):
        if scattering.value is not None:
            return _number(scattering.value)
        values = [band.value for band in scattering.bands or ()]
        return f"逐頻帶 {_number(min(values))}–{_number(max(values))}"
    return _number(float(scattering))


def corner_scattering(document: Mapping[str, object]) -> dict[str, dict[str, str]]:
    """角名 → 區代號 → 那一區畫面上的散射一句。草稿還不是合法方案、或沒有斜牆分區時是空的。"""
    try:
        scheme = Scheme.model_validate(document)
    except ValidationError:
        return {}
    walls = scheme_corner_walls(scheme)
    plan = scheme.scene.plan
    if not walls or plan is None:
        return {}
    sides = wall_scattering(scheme.scene.scattering_by_wall, scheme.scene.surface_zones_by_wall) or {}
    names = wall_words(scheme)
    found: dict[str, dict[str, str]] = {}
    for corner, cells in ordered_corner_zones(plan.corner_zones):
        side = walls[corner]
        rows: dict[str, str] = {}
        for cell in cells:
            if cell.scattering is not None:
                rows[cell.id] = f"散射 {scattering_text(cell.scattering)}（這一區的材料自帶）"
            elif side in sides:
                rows[cell.id] = f"散射 {scattering_text(sides[side])}（跟{names[side]}一樣）"
            else:
                rows[cell.id] = f"散射 {_number(MATERIAL_SCATTERING_DEFAULT_S)}（{names[side]}沒填散射，用一般值）"
        found[corner] = rows
    return found
