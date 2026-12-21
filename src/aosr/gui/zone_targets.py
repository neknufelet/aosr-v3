"""分區頁與開跑共用的材料組：一場的搜尋設定、固定材料與顯示名（:class:`DepthTargets`），一區准用清單換成引擎的目標，
每一組在深度上限下的判決。從 ``zone_limits`` 拆出來（那一支檔有行數上限），判法不變。"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel

from aosr.config.material_gradient import NONE_TARGET, MaterialGradientSettings, fixed_target
from aosr.gradient.depth_fit import TargetFit, ZoneRange, fixed_fit, target_fit
from aosr.geometry.plan_walls import CORNERS
from aosr.gui.material_surfaces import HEAVY_CURTAIN_ID, WALLS, Placement, placement
from aosr.gui.zone_construction import OriginalReader
from aosr.materials.library import LibraryEntry, builtin_entries, catalog_stand_in


class CandidateSelection(BaseModel):
    """一區原來的勾選、草稿可調範圍、當下生效的總深上限。"""

    allowed: tuple[str, ...]
    ranges: dict[str, ZoneRange] | None = None
    cap: float | None = None


class EffectiveCandidates(BaseModel):
    allowed: tuple[str, ...]
    covered: dict[str, str]
    too_deep: dict[str, float] | None = None


@dataclass(frozen=True)
class DepthTargets:
    """判一區准用材料組放不放得進上限要的三樣：這一場的搜尋設定（家族，含使用者可最佳化材料）、固定材料（代號 → 材料，
    內建構造與使用者固定材料）與顯示名（代號 → 材料庫的名字，沒有就照代號）。"""

    settings: MaterialGradientSettings
    fixed: Mapping[str, object]
    labels: Mapping[str, str]
    standalone_constructions: frozenset[str] = frozenset()
    wall_dependent: frozenset[str] = frozenset()
    read_original: OriginalReader | None = None
    legacy_replacements: frozenset[str] = frozenset()
    # 這一份是接了整個材料庫的（網頁那一份）：清單裡它不認識的代號才確定是材料庫裡沒有的。只有內建那一份時
    # （命令列、考卷）使用者的材料本來就不在裡面，那幾筆照開跑那邊的代號清單判（``gradient_plan._targets``）。
    whole_library: bool = False
    # 整份材料庫（內建加使用者）；核「這一筆能用在哪幾面」用（逐塊審主線第五步 Astra 5b 5-06）。沒給就是內建那一份。
    entries: tuple[LibraryEntry, ...] = ()

    def label(self, identifier: str) -> str:
        return self.labels.get(identifier, identifier)


def catalog_fixed_fit(target: str, material: object, cap: float) -> TargetFit:
    """``depth_fit.fixed_fit`` 加一條：型錄表面（底構造只是補值用的 1 mm 空氣，不是施工構造）有上限時看不出多深，
    跟背後那一條路（第二步高 2-05）同一個判法（逐塊審主線第五步 Astra 5-02：修前照 1 mm 量，雙層石膏板牆過得了 2 cm 上限）。
    加在這一層、不改 ``depth_fit``：那一支在固定材料核對的程式身分裡，改了每一筆固定候選都要重核。"""
    if math.isfinite(cap) and catalog_stand_in(material):
        return TargetFit(target, False, "fixed_not_comparable", None, "case")
    return fixed_fit(target, material, cap)


def wrong_face(targets: DepthTargets, wall: str, code: str) -> Placement | None:
    """這一筆不能用在這一面時回它的位置說明（一句白話理由）；能用、或材料庫裡沒有這個代號就回 None
    （逐塊審主線第五步 Astra 5b 5-06：修前只核代號在不在、不核能用在哪一面）。分區頁與開跑共用這一支。"""
    library = targets.entries or builtin_entries()
    entry = next((found for found in library if found.id == code), None)
    if entry is None:
        return None
    found = placement(entry)
    # 斜牆（#2026 第三棒）是直立的牆：能用在牆上的就能用在斜牆上，照第一面直立牆判。
    face = WALLS[0] if wall in CORNERS else wall
    return None if face in found.surfaces else found


def default_candidates(targets: DepthTargets, wall: str | None = None) -> tuple[str, ...]:
    """沒寫准用清單時的候選：全部家族加不貼。``wall`` 給了就濾掉不能用在那一面的（5-06 收窄：沒寫清單不整個拒收，
    改照面別濾；濾完只剩「不貼」就是沒有可調材料能貼在這一面，起點照現有的判法走「不貼」）。"""
    families = [family.id for family in targets.settings.family]
    if wall is not None:
        families = [code for code in families if wrong_face(targets, wall, code) is None]
    return (*families, NONE_TARGET)


def catalog_candidates(allowed: Sequence[str] | None, targets: DepthTargets) -> list[str]:
    """准用清單裡的型錄表面（門、窗、石膏板牆這類原有表面，只有吸音數字、不是施工構造）：不當最佳化候選
    （逐塊審主線第五步 Astra 5b 5-08；分區頁與開跑兩邊同一份）。"""
    return [item for item in dict.fromkeys(allowed or ())
            if item != NONE_TARGET and catalog_stand_in(targets.fixed.get(item))]


def catalog_refusal(code: str, targets: DepthTargets) -> str:
    """型錄表面不當最佳化候選的那一句（分區頁標紅與開跑拒收同一份）。厚吸音窗簾不是原有表面，另講怎麼放（#1979）。"""
    label = targets.label(code)
    if code == HEAVY_CURTAIN_ID:
        return f"「{label}」是整套掛法的表面數字，程式不會自己換上去：請在清單裡拿掉它，要掛就把這一區改成「指定材料」選它"
    return f"「{label}」是型錄表面（門、窗、石膏板牆這類原有表面），不能當最佳化候選：請在清單裡拿掉它"


def unknown_codes(allowed: Sequence[str] | None, targets: DepthTargets) -> list[str]:
    """准用清單裡材料庫找不到的代號（刪了、或從沒有過）：不是不貼、不是可最佳化材料、也不是固定材料（要接原牆的構造另有一句紅）。"""
    families = {family.id for family in targets.settings.family}
    return [item for item in dict.fromkeys(allowed or ())
            if item != NONE_TARGET and item not in families and item not in targets.fixed and item not in targets.wall_dependent]


def zone_targets(allowed: Sequence[str] | None, targets: DepthTargets) -> tuple[str, ...]:
    """一區可選的目標（引擎的寫法：家族代號、``fixed:<代號>``、none）：沒寫清單是全部家族加不貼。清單裡不認識的代號
    跳過、其餘照判（逐塊審主線第五步 agy 5B-04：修前整區回 None，深度判決全部跳過）；那幾筆由 :func:`unknown_codes`
    在分區頁與開跑標紅。"""
    families = {family.id for family in targets.settings.family}
    if allowed is None:
        return default_candidates(targets)
    found: list[str] = []
    for item in allowed:
        if item == NONE_TARGET or item in families:
            found.append(item)
        elif item in targets.fixed:
            found.append(fixed_target(item))
    return tuple(found)


def target_fits(allowed: Sequence[str] | None, cap: float, targets: DepthTargets,
                ranges: Mapping[str, ZoneRange] | None = None) -> tuple[TargetFit, ...]:
    """一區每一個材料組（不含不貼）在上限 ``cap`` 下的判決；清單裡不認識的代號不判（:func:`zone_targets`）。
    ``ranges`` 是這一區核過的可調範圍（``zone_limits.zone_range_problems`` 回的）：有範圍的組照收窄後的判。"""
    listed = zone_targets(allowed, targets)
    fixed = {fixed_target(key): material for key, material in targets.fixed.items()}
    return tuple(catalog_fixed_fit(target, fixed[target], cap) if target in fixed else target_fit(target, cap, targets.settings, fixed, ranges)
                 for target in listed if target != NONE_TARGET)

def depths_outside_cap(fits: Sequence[TargetFit], cap: float) -> dict[str, float]:
    """供材料選擇顯示已判定放不下的厚度。放不下但厚度未知的理由仍由原判決處理。"""
    depths = {}
    for fit in fits:
        needed = fit.shallowest_m if fit.reason == "shallower_than_family" else fit.material_m
        if fit.reason in ("shallower_than_family", "fixed_too_deep") and needed is not None and math.isfinite(needed) and needed > cap:
            depths[fit.target.removeprefix("fixed:")] = needed
    return depths
