"""網頁用的小查詢：只取整面一區的牆。它認得方案的整面分區型別，所以留在物理資料夾。

補滿與牆面寬高那些純幾何工具住在 :mod:`aosr.geometry.zone_fill`（#2206），這裡只把同一份轉手給報表那一側；
網頁直接從幾何層拿，不准繞回這裡。

這一支故意不改 ``report_surfaces``：那一支在物理身分的程式摘要裡，動一個字所有存下的物理結果都要重算；
這裡不在任何計算入口的匯入範圍內。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from aosr.geometry.zone_fill import FILL_PREFIX as FILL_PREFIX
from aosr.geometry.zone_fill import Box as Box
from aosr.geometry.zone_fill import FillResult as FillResult
from aosr.geometry.zone_fill import ZoneBox as ZoneBox
from aosr.geometry.zone_fill import fill_wall as fill_wall
from aosr.geometry.zone_fill import is_fill_id as is_fill_id
from aosr.geometry.zone_fill import wall_size_m as wall_size_m
from aosr.materials.construction_models import SurfaceMaterial
from aosr.physics.report_surfaces import SurfaceZone, WholeWallZone


def whole_wall_entries(zones_by_wall: Mapping[str, Sequence[SurfaceZone]]) -> dict[str, SurfaceMaterial]:
    """只取整面一區的牆；有矩形分區的牆不在裡面。給只會畫整面表單、整面接縫的頁面用，分區牆另外照區列。"""
    return {name: zones[0].material for name, zones in zones_by_wall.items()
            if len(zones) == 1 and isinstance(zones[0], WholeWallZone)}
