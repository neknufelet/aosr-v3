"""開搜尋前擋下的那幾句（#2208 M2）：深度上限太淺、一種材料都貼不上的區，收成一兩句——哪一區、現在多少、至少要多少。

判法是 ``zone_limits`` 那一把，這裡只換寫法：03 分區頁那一格照舊逐種材料列（那一頁自己收成一句結論、點開才看細節）；
開搜尋前擋下的時候，同一個原因不必每一種材料、每一區各抄一遍。只要裡面有一種不是「太淺」就講得完的（薄板沒填板厚、
直接取代牆面、大到算不出來），放寬上限就不是唯一的路，那一區照舊整段講。"""
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple, cast

from aosr.gui.wall_words import CORNER_WORDS, draft_wall_words
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import DepthTargets, RangeCheck, depth_cap, metres_words, saved_refusals, target_fits, zone_limits, zone_range_problems, zone_words
from aosr.gui.zone_targets import default_candidates, depths_outside_cap

# 一句裡最多點名幾區、最多分幾組講；其餘只講還有幾區（03 立面圖上每一區都標紅，看得到是哪幾塊）。
_MOST_NAMES: Final = 3
_MOST_GROUPS: Final = 3


class _Shallow(NamedTuple):
    """一區太淺要講的三個數字，已經寫成字（兩個深度差一點點也寫到看得出不一樣）：現在的上限、至少要多少、背後換上去的那一筆多深（沒換是空的）。"""

    cap: str
    least: str
    backing: str


def refused_words(document: Mapping[str, object], design: DesignSettings | None, range_check: RangeCheck | None,
                  targets: DepthTargets) -> tuple[list[str], str]:
    """開搜尋前要擋的：（別的原因，一條一句；太淺的那幾區合成的一句，沒有是空字串）。都沒有就是開得了。"""
    refusals = saved_refusals(document, design, range_check, targets)
    if not refusals or design is None:
        return refusals, ""
    result = zone_limits(document, design.model_dump(mode="json"), None, lambda: targets)
    names = draft_wall_words(document) | CORNER_WORDS
    groups: dict[_Shallow, list[str]] = {}
    said: set[str] = set()
    for wall, zones in cast(Mapping[str, Mapping[str, Sequence[Mapping[str, str]]]], result["zones"]).items():
        for key, lines in zones.items():
            text = next((line["text"] for line in lines if line["code"] == "depth_no_group"), None)
            shallow = None if text is None else _only_shallow(design, wall, key, cast(Mapping[str, Mapping[str, Mapping[str, object]]], result["caps"])[wall][key], targets)
            if shallow is not None:
                name = zone_words(wall, key, names)
                groups.setdefault(shallow, []).append(name)
                said.add(f"{name}：{text}")
    return [line for line in refusals if line not in said], _sentence(groups)


def _only_shallow(design: DesignSettings, wall: str, key: str, cap: Mapping[str, object], targets: DepthTargets) -> _Shallow | None:
    """這一區准用的每一種都只是放不下時，要講的數字；有一種是別的原因就回 None。上限是從原牆量的，背後換過的那一筆也算在裡面。"""
    item, whole = design.zones[wall][key], depth_cap(design, wall, key)
    _, ranges = zone_range_problems(item.ranges, targets)
    left, backing = cast(float, cap["value_m"]), cast(float, cap.get("backing_m", 0.0))
    fits = target_fits(item.allowed if item.allowed is not None else default_candidates(targets, wall), left, targets, ranges)
    needed = depths_outside_cap(fits, left)
    if whole is None or len(needed) != len(fits):
        return None
    least = min(needed.values()) + backing
    return _Shallow(metres_words(whole.value_m, least), metres_words(least, whole.value_m),
                    f"（含背後那一筆 {backing:g} 公尺）" if backing > 0 else "")


def _sentence(groups: Mapping[_Shallow, Sequence[str]]) -> str:
    if not groups:
        return ""
    told = [f"{'、'.join(zones[:_MOST_NAMES])}{f'等 {len(zones)} 區' if len(zones) > _MOST_NAMES else ''}"
            f"深度上限 {given.cap}太淺，至少要 {given.least}{given.backing}" for given, zones in groups.items()]
    more = sum(len(zones) for zones in list(groups.values())[_MOST_GROUPS:])
    return "；".join(told[:_MOST_GROUPS]) + "才貼得上材料" + (f"；另外還有 {more} 區也太淺" if more else "")
