"""方案比較表的房型列（#1403）：平面的前牆與十二格推切各一列；斜牆自己的材質與散射各一列（第四刀 a2）；
斜牆分區一區一列、帶散射的另一列（#2026）。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from aosr.gui.problem_text import material_summary, rectangle_zone_summary
from aosr.gui.wall_words import CORNER_WORDS
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme


# 房型（#1403）：前牆是外框哪一面，兩面側牆前後端各推多少、四個角的斜牆兩條邊各多長，一格一列。
_PLAN_CELLS: tuple[tuple[str, str], ...] = (
    *((f"{side}.{end}_inset_m", f"{name}側牆{word}端內推") for side, name in (("left", "左"), ("right", "右"))
      for end, word in (("front", "前"), ("back", "後"))),
    *((f"{corner}.along_{leg}_m", f"{name}角斜牆沿{end if leg == 'end' else '側'}牆")
      for corner, name, end in (("front_left", "左前", "前"), ("front_right", "右前", "前"),
                                ("back_left", "左後", "後"), ("back_right", "右後", "後"))
      for leg in ("end", "side")),
)
RECTANGLE = "長方形（不推不切）"
CORNER_PREFIX = "scene.plan.corner_materials."
CORNER_ZONE_PREFIX = "scene.plan.corner_zones."
_SAME_AS_SIDE = "跟側牆一樣"


def scattering_words(scattering: MaterialScattering, *, exact: bool = False) -> str:
    """一份材料散射係數的白話（整面分區與斜牆共用）；``exact`` 印到分得出任兩個不同數的位數（浮點最短還原寫法）。"""
    number = repr if exact else (lambda item: f"{item:g}")
    value = (number(scattering.value) if scattering.bands is None
             else "、".join(f"{number(band.frequency_hz)} Hz {number(band.value)}" for band in scattering.bands))
    return f"{value}（出處：{scattering.source}）"


@dataclass(frozen=True)
class ScatteringCell:
    """比較表分區散射與斜牆散射那一格（審查 4a 16）：兩邊比的是原始係數，不是先印成 6 位有效數字的字；印出來是白話。
    兩邊白話一樣、係數卻不同時，比較表改印 repr（compare_view.scheme_differences 的老規矩），這裡的 repr 印到分得出來的位數。"""

    scattering: MaterialScattering

    def __str__(self) -> str:
        return scattering_words(self.scattering)

    def __repr__(self) -> str:
        return scattering_words(self.scattering, exact=True)


@dataclass(frozen=True)
class ZoneCell:
    """比較用的一區（牆面分區與斜牆分區共用）：照那一區的完整值比（座標不縮位），顯示時座標取六位有效數字；
    兩邊縮完字一樣（例如邊只挪了 1 微米）時，比較表照舊印 repr，也就是完整座標（審查第 A 條）。"""

    zone: RectangleZone

    def __str__(self) -> str:
        return rectangle_zone_summary(self.zone)

    def __repr__(self) -> str:
        return rectangle_zone_summary(self.zone, exact=True)


def plan_missing_text(path: str, absent: Scheme) -> str:
    """一邊有、一邊沒有的房型列（``absent`` 是沒有這一列的那一份）：斜牆材質那幾列寫「跟側牆一樣」，
    那一角在 ``absent`` 分了區就寫「分區（見各區）」；斜牆分區那幾列照那一角在 ``absent`` 怎麼給的照實寫（#2026）；其餘是長方形。"""
    plan = absent.scene.plan
    if path.startswith(CORNER_ZONE_PREFIX) and plan is not None:
        corner, zone, *rest = path.removeprefix(CORNER_ZONE_PREFIX).split(".")
        ids = {item.id for name, items in (plan.corner_zones or {}).items() if name == corner for item in items}
        if ids:
            return "沒帶（照側牆）" if rest and zone in ids else "沒有這一區"
        return "整面一種材質" if corner in (plan.corner_materials or {}) else _SAME_AS_SIDE
    if path.startswith(CORNER_PREFIX):
        zoned = plan is not None and path.removeprefix(CORNER_PREFIX).split(".")[0] in (plan.corner_zones or {})
        return "分區（見各區）" if zoned else _SAME_AS_SIDE
    return RECTANGLE


def collect_plan(scheme: Scheme, into: dict[str, object], labels: dict[str, tuple[str, str]],
                 walls: Mapping[str, str]) -> None:
    """有平面才列各格；另一邊是長方形時那幾格照實寫長方形，不寫成「未設定」。"""
    plan = scheme.scene.plan
    if plan is None:
        return
    into["scene.plan.front_wall"] = walls.get(plan.front_wall, plan.front_wall)
    labels["scene.plan.front_wall"] = ("房型前牆", "")
    for cell, name in _PLAN_CELLS:
        part, field = cell.split(".")
        into[f"scene.plan.{cell}"] = getattr(getattr(plan, part), field)
        labels[f"scene.plan.{cell}"] = (name, "公尺")
    # 斜牆自己的材質：材料照整面一區那一格的同一句白話比，散射另列一格；沒給的角不列（兩邊都沒給就不多一列）。
    for corner, item in (plan.corner_materials or {}).items():
        name = CORNER_WORDS[corner]
        into[f"{CORNER_PREFIX}{corner}.material"] = material_summary(item.material)
        labels[f"{CORNER_PREFIX}{corner}.material"] = (f"{name}材質", "")
        if item.scattering is not None:
            into[f"{CORNER_PREFIX}{corner}.scattering"] = ScatteringCell(item.scattering)  # 比原始係數（審查 4a 16）
            labels[f"{CORNER_PREFIX}{corner}.scattering"] = (f"{name}散射", "")
    # 斜牆分區（#2026）比法同牆面分區：一區一格（鍵「角名.區代號」，位置與材料，散射拿掉），帶散射的那一區另一格；沒分區不列。
    for corner, zones in (plan.corner_zones or {}).items():
        for zone in zones:
            path, name = f"{CORNER_ZONE_PREFIX}{corner}.{zone.id}", f"{CORNER_WORDS[corner]} › 分區 {zone.id}"
            into[path], labels[path] = ZoneCell(zone.model_copy(update={"scattering": None})), (name, "")
            if zone.scattering is not None:
                into[f"{path}.scattering"] = ScatteringCell(zone.scattering)
                labels[f"{path}.scattering"] = (f"{name}散射", "")
