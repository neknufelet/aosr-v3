"""最佳化材料頁上「計畫長什麼樣」那幾格（牆名、每一面、房間圖、固定區深度）的考卷入口（#2208）。

整頁預覽只收直解骨架認得的那一間房；房間圖怎麼畫跟求解方法無關，所以考圖的題目直接叫產品組這幾格的兩支——排計畫
``GradientJobs.plan`` 與 ``gradient_launch.plan_view``，預覽也是這樣接的。這裡只接線，不自己算任何一格。
"""
from __future__ import annotations

from functools import cache

from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_launch import plan_view
from aosr.gui.gradient_plan import GradientRequest, library_depth_targets


def plan_page(jobs: GradientJobs, scheme_id: str) -> dict[str, object]:
    _, scheme, design = jobs.inputs(scheme_id)
    reader = cache(jobs._read_original)
    plan, materials, entries = jobs.plan(scheme, design, GradientRequest(), read_original=reader)
    targets = library_depth_targets(materials.settings, entries, read_original=reader)
    return plan_view(scheme, design, plan, entries, targets, targets.labels, reader)
