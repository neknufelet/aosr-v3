"""03 頁斜牆分區畫面上的散射那一句（#2026 第三棒）。

斜牆分區沒自帶散射時，引擎照那一角對到的外框側牆整面散射算（``RoomPlan.frame().box_wall``，同 ``gradient.boundary.scheme_corner_walls``、
``physics.plan_layer_materials.PlanLayerMaterials.scattering_on_axis``）；畫面照同一條講，不顯示產品預設值冒充。
側牆自己也沒填，引擎才用產品預設值，畫面照實講是一般值。這一支只排字，不改存檔。
"""
from __future__ import annotations

from collections.abc import Mapping

from pydantic import ValidationError

from aosr.geometry.plan_walls import CORNERS
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.materials.scattering import MaterialScattering
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.report_plan import corner_widths, ordered_corner_zones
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


def _words(own: MaterialScattering | None, side: str, sides: Mapping[str, WallScattering], names: Mapping[str, str]) -> str:
    if own is not None:
        return f"散射 {scattering_text(own)}（這一區的材料自帶）"
    if side in sides:
        return f"散射 {scattering_text(sides[side])}（跟{names[side]}一樣）"
    return f"散射 {_number(MATERIAL_SCATTERING_DEFAULT_S)}（{names[side]}沒填散射，用一般值）"


def corner_scattering(document: Mapping[str, object]) -> dict[str, dict[str, str]]:
    """角名 → 區代號 → 那一區畫面上的散射一句。切了分區的斜牆照每一區；沒切過的整面一區記在 ``whole_wall`` 下
    （01 給的斜牆材質自帶散射就照它，沒帶照側牆，同引擎）。草稿還不是合法方案、或沒有切出斜牆時是空的。"""
    try:
        scheme = Scheme.model_validate(document)
    except ValidationError:
        return {}
    plan, room = scheme.scene.plan, scheme.scene.room_m
    widths = {} if plan is None else corner_widths(plan, room)
    if plan is None or not widths:
        return {}
    frame = plan.frame(room)
    sides = wall_scattering(scheme.scene.scattering_by_wall, scheme.scene.surface_zones_by_wall) or {}
    names = wall_words(scheme)
    zoned = dict(ordered_corner_zones(plan.corner_zones))
    own = {str(name): item for name, item in (plan.corner_materials or {}).items()}
    found: dict[str, dict[str, str]] = {}
    for corner in (name for name in CORNERS if name in widths):
        side = frame.box_wall(corner)
        cells = zoned.get(corner)
        if cells:
            found[corner] = {cell.id: _words(cell.scattering, side, sides, names) for cell in cells}
        else:
            whole = own.get(corner)
            found[corner] = {WHOLE_WALL_KEY: _words(whole.scattering if whole is not None else None, side, sides, names)}
    return found
