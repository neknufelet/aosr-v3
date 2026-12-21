"""分區頁限制檢查逐面判的那一面與一次判決共用的設定（從 ``zone_limits`` 拆出來，#2026 第三棒：斜牆分區也照六面那一套判）。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from aosr.geometry.shoebox import Room
from aosr.gui.wall_words import CORNER_WORDS
from aosr.gui.zone_limit_context import Problem
from aosr.gui.zone_limit_ranges import RangeCheck


@dataclass(frozen=True)
class Face:
    """判一面：房間、哪一面（六面的牆名或斜牆的角名）、那一面的分區、六面折成數字時那一面的阻抗。"""

    room: Room
    wall: str
    entries: Sequence[Mapping[str, object]]
    folded: float | None


@dataclass(frozen=True)
class Judging:
    """一次判決共用的：核過可信範圍的材料、可信範圍那一支、要不要列候選、範圍用毫米講。"""

    checked: dict[str, list[Problem]]
    range_check: RangeCheck | None
    include_candidate_rows: bool
    range_mm: bool


def corner_entries(scene: Mapping[str, object]) -> list[tuple[str, list[Mapping[str, object]]]]:
    """草稿裡切了分區的斜牆（角照 CORNERS）；讀不出來的那一角不列（方案驗證那一關會講）。"""
    plan = scene.get("plan")
    corners = plan.get("corner_zones") if isinstance(plan, Mapping) else None
    if not isinstance(corners, Mapping):
        return []
    return [(corner, cast(list[Mapping[str, object]], corners[corner])) for corner in CORNER_WORDS
            if isinstance(corners.get(corner), list) and all(isinstance(entry, Mapping) for entry in corners[corner])]
