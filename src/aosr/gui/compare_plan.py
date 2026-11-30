"""方案比較表的房型列（#1403）：平面的前牆與十二格推切各一列。"""
from __future__ import annotations

from collections.abc import Mapping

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
