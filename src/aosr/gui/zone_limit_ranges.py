"""分區頁限制檢查的可信範圍那幾條（從 ``zone_limits`` 拆出來，#2026 第三棒為了那一支不超過一千行）。

可信範圍要查的那一份材料、查出來的幾條、同一份材料同一種查法一次判決只核一次；判法本身是材料頁那一支（``RangeCheck``）。

兩種查法分開記（#2260），哪一區先查都不影響另一區：

- 固定區（:func:`range_lines`）：只查登記過範圍的小松層，用行程現在的精度；沒開雙精度就講查不了。
- 最佳化材料的區（:func:`start_wall_lines`）：背後那面牆要拿來開跑，多層構造與實測表都問算不算得出來，一律用雙精度。
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import cast

from aosr.gui.zone_limit_context import Problem
from aosr.materials.construction_models import Assembly, ConstantImpedance, MeasuredImpedance, MountedOnWall, PorousLayer, SurfaceMaterial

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
    return [] if target is None else _judged(check, target)


def _judged(check: RangeCheck, target: SurfaceMaterial) -> list[Problem]:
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
    """固定區一份材料可信範圍那幾條；同一份材料只核一次（``checked`` 記著核過的）。"""
    return _once("fixed", material, checked, lambda: range_problems(check, material))


def start_wall_lines(check: RangeCheck, material: SurfaceMaterial, checked: dict[str, list[Problem]], *, backed: bool) -> list[Problem]:
    """最佳化材料那一區背後的牆：算不出來的，開跑之後引擎一定拒收，先標紅。``backed``（背後換過材料庫的一筆）連提醒也照固定區那樣列；
    原本的牆算得出來就一個字都不多。固定阻抗只有一個正的有限數，沒有東西會算不出來，不查（也不為它載入計算套件）。"""
    if isinstance(material, ConstantImpedance):
        return []

    def judged() -> list[Problem]:
        from aosr.runtime import double_precision

        with double_precision():  # 沒開雙精度的行程查不了，會把算不出來的牆當成沒事；離開就還原（正式入口本來就開著）
            return _judged(check, material)

    found = _once("search", material, checked, judged)
    return [line for line in found if line.level == "red" or (backed and range_target(material) is not None)]


def _once(way: str, material: SurfaceMaterial, checked: dict[str, list[Problem]], judge: Callable[[], list[Problem]]) -> list[Problem]:
    key = f"{way}:{json.dumps(material.model_dump(mode='json'), sort_keys=True)}"
    if key not in checked:
        checked[key] = judge()
    return checked[key]
