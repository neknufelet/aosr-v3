"""只取整面一區的牆（#2206 第二批從物理夾的 ``zone_fill`` 下移）：給只會畫整面表單、整面接縫的頁面用。

補滿與牆面寬高那些純幾何工具住在 :mod:`aosr.geometry.zone_fill`；這一支要認得方案的整面分區型別，所以另外住，
也不在任何計算入口的匯入範圍內。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from aosr.materials.construction_models import SurfaceMaterial
from aosr.geometry.report_surfaces import SurfaceZone, WholeWallZone


def whole_wall_entries(zones_by_wall: Mapping[str, Sequence[SurfaceZone]]) -> dict[str, SurfaceMaterial]:
    """只取整面一區的牆；有矩形分區的牆不在裡面。給只會畫整面表單、整面接縫的頁面用，分區牆另外照區列。"""
    return {name: zones[0].material for name, zones in zones_by_wall.items()
            if len(zones) == 1 and isinstance(zones[0], WholeWallZone)}
