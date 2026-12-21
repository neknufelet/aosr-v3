"""分區頁限制檢查的可信範圍那幾條（從 ``zone_limits`` 拆出來，#2026 第三棒為了那一支不超過一千行）。

可信範圍要查的那一份材料、查出來的幾條、同一份材料一次判決只核一次；判法本身是材料頁那一支（``RangeCheck``）。
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import cast

from aosr.gui.zone_limit_context import Problem
from aosr.materials.construction_models import Assembly, MeasuredImpedance, MountedOnWall, PorousLayer, SurfaceMaterial

RangeCheck = Callable[[SurfaceMaterial], dict[str, object]]


def range_target(material: SurfaceMaterial) -> SurfaceMaterial | None:
    """可信範圍要查的那一份：貼在原牆上的只查加貼的那幾層（當一份多層構造）；沒有小松纖維層的不必查（沒有登記範圍）。"""
    # 參數範圍只看層本身，背後接什麼不影響；跟材料頁的初值排法一樣當硬背。
    target: SurfaceMaterial = Assembly(layers=material.layers, backing="rigid") if isinstance(material, MountedOnWall) else material
    layers = (target.base_assembly.layers if isinstance(target, MeasuredImpedance)
              else target.layers if isinstance(target, Assembly) else ())
    if not any(isinstance(layer, PorousLayer) and layer.model == "komatsu" for layer in layers):
        return None
    return target


def range_problems(check: RangeCheck, material: SurfaceMaterial) -> list[Problem]:
    target = range_target(material)
    if target is None:
        return []
    result = check(target)
    status = result.get("status")
    if status == "uncomputable":
        return [Problem(code="range_uncomputable", level="red", text=f"材料參數算不出來：{result.get('message')}")]
    if status == "no_precision":
        return [Problem(code="range_unchecked", level="note", text="這個網頁行程沒有開雙精度，這一跑查不了可信範圍")]
    strong = cast(list[dict[str, object]], result.get("warnings", []))
    return [Problem(code=str(line["code"]), level="warn", text=f"警告（不擋）：{line['text']}")
            for line in strong if line.get("level") == "strong"]


def range_lines(check: RangeCheck, material: SurfaceMaterial, checked: dict[str, list[Problem]]) -> list[Problem]:
    """一份材料可信範圍那幾條；同一份材料只核一次（``checked`` 記著核過的）。"""
    text = json.dumps(material.model_dump(mode="json"), sort_keys=True)
    if text not in checked:
        checked[text] = range_problems(check, material)
    return checked[text]
