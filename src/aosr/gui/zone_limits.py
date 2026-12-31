"""超過限制的區塊標紅、寫出是哪一條擋住（#1111，#1082 第 1-4 段）。

一份方案（可以是網頁上還沒存的草稿）加上它的設計設定，逐面逐區列出哪幾條限制沒過：

- 位置：超出牆面（房間尺寸改小以後最常見）、太小（寬或高不到最小邊）、跟別區重疊；一面沒蓋滿另列在那一面。
  判法跟切牆面（``zone_edit``）同一把：同一個最小邊、同一個邊的容差；蓋滿與不重疊照方案自己那一把精確判法
  （``validate_surface_partition``）。
- 深度：一區的上限取「房間預設／這面牆／這一塊」三層裡最小的那一個（一樣小時取範圍最小的那一層），並記是哪一層擋的；
  固定區貼上去的總深（``MountedOnWall`` 加貼的每一層厚度加總，薄板填了板厚照板厚、沒填與布當 0）超過上限加 ``EDGE_MERGE_TOL`` 就紅（跟搜尋的固定材料候選 ``depth_fit.layers_exceed`` 同一把）。
  分區的固定阻抗與實測表若按物理內容認出材料庫那一筆（:func:`picked_entry`），優先用搜尋的同一把尺判深度。
  裸構造要跟原方案同位置比過才知道是不是選上去的；相同就保留原牆，不同才判深度，六個數字代表六面整面固定阻抗，一定與裸構造不同。
  原牆比不出時，改查設計設定記的選料。紀錄失配仍按方案現有構造判上限，量不出深度要重選；能證明未更換的材料照原判。
  六個數字的固定阻抗與分區存法照同一面牆的阻抗值比對。
  放回原牆另外需要取得材料；六個數字要轉成材料時，放進設計擺位過不了檢查也用不上。
  搜尋區的上限交給搜尋（開跑請求的 ``max_depths``）；保留原牆的區不加層、管不到。
- 搜尋區的上限跟材料組自己的限制取較嚴（#1082 段 2-4，判法只在引擎一份 ``fixed_surfaces.target_fit``）：准用的每一組
  （沒寫清單就是全部可調材料）列出生效上限與是哪一條擋住的（個案哪一層／材料組自己）；比一組最淺排法還淺、或固定材料
  總深超過（量不出多深也算）＝那一組在這一區不可用（列在 ``caps`` 的 ``targets``、不擋，搜尋不換過去）；准用的材料組一組都不可用＝紅
  （「不貼」不算救：交給搜尋卻什麼都貼不上）。清單本來只有「不貼」的區不判。沒傳材料組（``depth_targets``）就不判這一項。
- 每一區自己的可調範圍（#1199，設計設定 ``ZoneDesign.ranges``；判法在引擎一份 ``depth_fit``）：對材料庫核（:func:`zone_range_problems`，
  跟准用清單認代號那一支 :func:`zone_targets` 放在一起）——不是可最佳化材料、超出材料頁的範圍（只准收窄，要放寬到材料頁改）、
  棉厚不是產品厚度、空腔超出或材料不調空腔、收窄後放不進材料自己的總深，都紅；有上限時寫了範圍的那一組照收窄後的判，
  放不下就紅（``depth_fit.ranged_misfits``，開跑前檢查同一把），不像沒寫範圍的組只列「不可用」。沒寫範圍時一個字都不多。
- 已經貼著一層的搜尋區照貼層背後那面牆判（#2260）：開跑是從那面牆重新排的，門窗的鎖、扣掉背後那一筆的深度與底下的可信範圍都用它。
- 可信範圍（固定區的材料參數，跟材料頁同一個出處 ``material_curves.range_check``；搜尋區只問原本的牆算不算得出來，換過背後的照固定區那樣列）：物理拒算的標紅；照算但醒目提醒的
  標「警告」、不擋（計畫段 2-2b 寫的是「超出可信範圍警告」，物理那邊也照算）。沒傳檢查函式就不判這一項；
  網頁的限制檢查、開跑預覽、開跑與建替身都傳材料頁那一支（正式入口開機釘中央處理器＋雙精度）。

紅的會擋「開始最佳化材料」與開跑（``refusals``，``gradient_plan.plan_search`` 也照它擋）；警告與說明只顯示。

「鋼板直接貼在棉上」的構造不進程式最佳化（#1208，判斷與字句在 ``reference_only``）：准用清單裡有這種固定材料的區，
:func:`reference_only_refusals` 照清單分組、一組一句列出開跑會拒收的那一句（開跑計畫丟的就是第一句）；限制檢查的介面有才多回一格
``reference_only``，沒有這種構造時回覆一個位元都不多。不算進 ``red``／``refusals``（那兩格照舊只是位置、深度、可信範圍）。
這一支只讀不寫；草稿有一格讀不出來就照實列，不丟錯誤碼（畫面在改到一半時也要能問）。
"""
from __future__ import annotations

from decimal import Decimal

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.config.material_gradient import NONE_TARGET, SCHEME_MATERIAL, MaterialGradientSettings, centimeters, fixed_target, is_fixed_target
from aosr.geometry.shoebox import Room
from aosr.gradient.depth_fit import (
    TargetFit, ZoneRange, fixed_fit, fixed_material_depth_m, layers_total_m, material_boards_unmeasured, narrowed_family, range_problem,
    ranged_misfits, target_fit, unmeasured_boards,
)
from aosr.gui.corner_zone_scattering import corner_scattering
from aosr.gui.labels import WALLS as WALL_WORDS
from aosr.gui.problem_text import range_problem_mm
from aosr.gui.reference_only import plan_refused, reference_only
from aosr.gui.wall_words import CORNER_WORDS, draft_wall_words
from aosr.gui.zone_areas import draft_zone_areas
from aosr.gui.zone_block_names import FaceLabel, limit_block_name, show_limit_faces
from aosr.gui.zone_limit_context import Problem as Problem, ZoneLimitContext, has_effective_area
from aosr.gui.zone_limit_faces import Face, Judging, corner_entries
from aosr.gui.zone_limit_ranges import RangeCheck as RangeCheck, range_lines, range_target as range_target
from aosr.gui.zone_design import (
    DEFAULT_MODE, WHOLE_WALL_KEY, DesignSettings, ZoneDesign, ZoneMode, design_format_words, opening_records,
)
from aosr.gui.zone_construction import (
    Bounds, ComparisonMaterial, ComparisonWalls, ConstructionPick, OriginalProblem, OriginalReader, construction_pick,
    different_from_original, mismatch_words,
)
from aosr.gui.zone_symmetric_cut import symmetric_cut_route
from aosr.gui.zone_tally import draft_tally
from aosr.gui.zone_targets import (
    CandidateSelection as CandidateSelection, DepthTargets as DepthTargets, EffectiveCandidates, catalog_candidates,
    catalog_fixed_fit, catalog_refusal, default_candidates, depths_outside_cap, target_fits as target_fits, unknown_codes,
)
from aosr.gui.zone_edit import EDGE_MERGE_TOL, MIN_SIDE_M, ZoneCutError, draft_room, too_small
from aosr.gui.zone_symmetry import SWITCHED_OFF
from aosr.materials.construction_models import (
    Assembly, ConstantImpedance, MeasuredImpedance, MountedOnWall, SurfaceMaterial,
)
from aosr.materials.library import MeasuredTable, catalog_stand_in
from aosr.materials.search_library import zone_wall_words
from aosr.physics.report_surfaces import RectangleZone, validate_surface_partition
from aosr.reporting.scheme import FROZEN as SCHEME_CONFIG
from aosr.geometry.zone_fill import Box, is_fill_id, wall_size_m

DepthLevel = Literal["zone", "wall", "room"]
LEVEL_WORDS: dict[DepthLevel, str] = {"zone": "這一塊", "wall": "這面牆", "room": "房間預設"}
WALLS = ("floor", "ceiling", "x0", "xL", "y0", "yL")
_MATERIAL: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
_SCENE_NUMBER: TypeAdapter[float] = TypeAdapter(float, config=SCHEME_CONFIG)


def effective_candidates(selection: CandidateSelection, targets: DepthTargets) -> EffectiveCandidates:
    """畫面與開跑共用；設計檔保留原勾選，以便移除家族時回復固定款。"""
    covered: dict[str, str] = {}
    for family in targets.settings.family:
        if family.id not in selection.allowed:
            continue
        given = (selection.ranges or {}).get(family.id)
        bounds = narrowed_family(family, given) if given else family
        cap = min(family.max_total_depth_m, selection.cap if selection.cap is not None else family.max_total_depth_m)
        for member in family.presets:
            material = targets.fixed.get(member)
            if not isinstance(material, Assembly) or member == family.id:
                continue
            wool = sum(layer.thickness_m for layer in material.layers if layer.kind == "porous")
            air = sum(layer.thickness_m for layer in material.layers if layer.kind == "air")
            cavity = bounds.cavity_range_m if bounds.initial_cavity_m is not None else (0.0, 0.0)
            if wool in bounds.thicknesses_m and cavity[0] <= air <= cavity[1] and wool + air <= cap + 1e-12:
                covered[member] = family.id
    excluded = set(covered) | set(catalog_candidates(selection.allowed, targets))
    too_deep: dict[str, float] = {}
    if selection.cap is not None:
        _, valid = zone_range_problems(selection.ranges, targets)
        fits = target_fits(selection.allowed, selection.cap, targets, valid)
        excluded.update(fit.target.removeprefix("fixed:") for fit in fits if not fit.usable)
        too_deep = depths_outside_cap(fits, selection.cap)
    return EffectiveCandidates(allowed=tuple(code for code in selection.allowed if code not in excluded),
                               covered=covered, too_deep=too_deep or None)


@dataclass(frozen=True)
class DepthCap:
    """一區實際的深度上限：值（公尺）與是哪一層擋的。"""

    value_m: float
    level: DepthLevel
    # 背後換成材料庫一筆時那一筆的總深（#1330）：``value_m`` 已經扣掉它，是前面那幾層能用的深度；沒換是 0。
    backing_m: float = 0.0

    def to_json(self) -> dict[str, object]:
        """分區檢查回給畫面的那一格；背後換過才多一格 ``backing_m``（沒換的逐位同舊版）。"""
        found: dict[str, object] = {"value_m": self.value_m, "level": self.level, "words": self.words()}
        if self.backing_m > 0:
            found["backing_m"] = self.backing_m
        return found

    def words(self) -> str:
        if self.backing_m > 0:
            return f"{self.value_m:g} 公尺（{LEVEL_WORDS[self.level]}的上限扣掉背後 {self.backing_m:g} 公尺）"
        return f"{self.value_m:g} 公尺（{LEVEL_WORDS[self.level]}的上限）"


def depth_cap(design: DesignSettings | None, wall: str, zone: str) -> DepthCap | None:
    """三層取最小；一樣小時取範圍最小的那一層（這一塊 → 這面牆 → 房間預設）。都沒給就是 None。"""
    if design is None:
        return None
    item = design.zones.get(wall, {}).get(zone)
    given: list[tuple[float, DepthLevel]] = []
    if item is not None and item.max_depth_m is not None:
        given.append((item.max_depth_m, "zone"))
    if wall in design.wall_max_depth_m:
        given.append((design.wall_max_depth_m[wall], "wall"))
    if design.room_max_depth_m is not None:
        given.append((design.room_max_depth_m, "room"))
    if not given:
        return None
    value, level = min(given, key=lambda pair: pair[0])
    return DepthCap(value, level)


def backing_depth_m(design: DesignSettings | None, wall: str, zone: str, material: object) -> float | None:
    """這一區背後換成材料庫一筆時（#1330，設計設定有 ``backing_entry``）那一筆的總深；沒換回 None。
    量的是方案那一區現在的材料（換上去的就是它，搜尋也照它當背材），量法同固定材料（``fixed_material_depth_m``，
    沒有厚度的層計零；量不出來當 0）。"""
    item = design.zones.get(wall, {}).get(zone) if design is not None else None
    if item is None or item.mode != "search" or item.backing_entry is None:
        return None
    return fixed_material_depth_m(material) or 0.0


def minus_backing(total_m: float, backing_m: float) -> float:
    """最深扣掉背後：照寫下來的十進位相減（0.15－0.1 是 0.05，不是 0.04999…），剛好放得下的前層才不會被浮點尾數擋掉。"""
    return float(Decimal(repr(total_m)) - Decimal(repr(backing_m)))


def backing_too_deep(total_m: float, backing_m: float) -> bool:
    """背後那一筆把最深吃光（一樣深也算）：前面一層都放不了，引擎也不收零上限。"""
    return minus_backing(total_m, backing_m) <= EDGE_MERGE_TOL


def backing_depth_unknown(material: object) -> bool:
    """背後那一筆看不出多深：薄板沒填板厚、型錄表面（只有吸音數字），或固定阻抗（只有阻抗、沒有厚度；逐塊審主線第五步
    Astra 5b 5-07：修前當 0，整個上限都留給前面那幾層）。"""
    return material_boards_unmeasured(material) or catalog_stand_in(material) or isinstance(material, ConstantImpedance)


def front_cap(design: DesignSettings | None, wall: str, zone: str, material: object) -> DepthCap | None:
    """搜尋那幾層實際能用的上限：「最深」從原牆往房間量、含背後換上去的那一筆，所以扣掉它（#1330）；
    最深比背後那一筆還淺時回 None：前面那幾層不必再判，那一區由 :func:`backing_problems` 那一條紅字擋、只講那一句。
    沒換背後就是 :func:`depth_cap`。"""
    cap = depth_cap(design, wall, zone)
    backing = backing_depth_m(design, wall, zone, material)
    if cap is not None and backing is not None and backing_depth_unknown(material):
        # 背後那一筆有薄板沒填板厚、是型錄表面或只有阻抗（不知道施工多厚）：前面還剩多深算不出來，由 backing_problems
        # 那一條紅字擋（#1118 r1-1；逐塊審主線第二步高 2-05；第五步 Astra 5b 5-07）
        return None
    if cap is None or backing is None or backing <= 0:
        return cap
    if backing_too_deep(cap.value_m, backing):
        return None
    return DepthCap(minus_backing(cap.value_m, backing), cap.level, backing)


def backing_problems(design: DesignSettings | None, wall: str, zone: str, material: object,
                     label: Callable[[str], str], fixed_in_front: Callable[[], list[str]]) -> list[Problem]:
    """背後換過的區（#1330）兩條擋：最深被背後那一筆吃光（一樣深也算，前面放不了東西）；程式實際會挑的候選裡有固定成品
    （引擎選到固定成品會整塊換掉那一面，背後那一筆就不見了，只准可調材料與「不貼」）。``fixed_in_front`` 回實際候選
    （``effective_candidates``：被勾的可調材料包含的、放不下的已拿掉）裡的固定成品，材料庫讀不到回空的（不判第二條）。"""
    item = design.zones.get(wall, {}).get(zone) if design is not None else None
    backing = backing_depth_m(design, wall, zone, material)
    if item is None or item.backing_entry is None or backing is None:
        return []
    name = label(item.backing_entry)
    found: list[Problem] = []
    cap = depth_cap(design, wall, zone)
    if cap is not None and backing_too_deep(cap.value_m, backing):
        found.append(Problem(code="depth_backing", level="red",
                             text=f"最深 {cap.value_m:g} 公尺（{LEVEL_WORDS[cap.level]}的上限）沒有比背後的「{name}」{backing:g} 公尺深，"
                                  "前面放不了東西；把最深加大，或背後換回原牆"))
    elif cap is not None and material_boards_unmeasured(material):
        # 背後那一筆的薄板沒填板厚：照 0 扣，前面那幾層會被多放（Astra 補審第十一批 #1118 r1-1，審查補背後這一條路）。
        found.append(Problem(code="depth_unknown", level="red",
                             text=f"背後的「{name}」{BOARD_UNKNOWN}，算不出前面還放得下多少（上限 {cap.words()}）。"
                                  "請到材料設計補這一筆的「板厚」，或背後換回原牆"))
    elif cap is not None and catalog_stand_in(material):
        # 型錄表面只有吸音數字、底構造是補值用的 1 mm 空氣：照 1 mm 扣，前面多放了板材的深度（逐塊審主線第二步高 2-05）。
        found.append(Problem(code="depth_unknown", level="red",
                             text=f"背後的「{name}」是型錄表面，只有吸音數字、不知道施工多厚，算不出前面還放得下多少（上限 {cap.words()}）。"
                                  "背後換成有分層的材料，或換回原牆"))
    elif cap is not None and isinstance(material, ConstantImpedance):
        # 固定阻抗只有阻抗、沒有厚度：修前當 0 扣，整個上限都留給前面那幾層（逐塊審主線第五步 Astra 5b 5-07）。
        found.append(Problem(code="depth_unknown", level="red",
                             text=f"背後的「{name}」只有阻抗、沒有厚度，算不出前面還放得下多少（上限 {cap.words()}）。"
                                  "背後換成有分層的材料，或換回原牆"))
    fixed = fixed_in_front()
    if fixed:
        found.append(Problem(code="backing_fixed_candidate", level="red",
                             text=f"背後換成「{name}」的區只能讓程式調可調材料或不貼；清單裡的固定成品（{'、'.join(label(code) for code in fixed)}）"
                                  "會整塊換掉背後那一筆，先取消勾選"))
    return found


def added_depth(material: SurfaceMaterial) -> float | None:
    """貼上去的總深（公尺）：只算得出貼在原牆上的構造；直接取代牆面的材料回 None（看不出貼了多深）。"""
    if not isinstance(material, MountedOnWall):
        return None
    return layers_total_m(material.layers)


def metres_words(value: float, beside: float | None = None) -> str:
    """總深寫給人看：有限照 ``:g`` 寫幾公尺；每層加起來超過能計算的範圍（:func:`~aosr.gradient.depth_fit.layers_total_m`
    回無限大）不寫英文字，寫白話。``beside`` 是同一句裡跟它比的上限：兩個照 ``:g`` 寫出來一樣（1.000002 與 1 都寫成 1）時，
    總深一位一位多寫，寫到跟上限分得開為止，看得出差多少（Astra 補審 #1285 第 8 條）。"""
    if not math.isfinite(value):
        return "大到算不出來（每層加起來超過能計算的範圍）"
    shown = f"{value:g}"
    if beside is None or value == beside or shown != f"{beside:g}":
        return f"{shown} 公尺"
    digits = 1
    while f"{value:.{digits}g}" == f"{beside:.{digits}g}":
        digits += 1
    return f"{value:.{digits}g} 公尺"


def _wall_impedance(number: object) -> float | None:
    """六面阻抗那一格的數字：照正式方案驗證（``reporting.scheme.Scene``，寬鬆轉浮點、不收無限大與非數）那一把讀，
    JSON 字串 ``"2451"`` 也收成 2451.0；再要正、有限。讀不出來回 None（草稿跟存檔判得一樣，Astra 補審 #1285 第 5 條）。"""
    try:
        value = _SCENE_NUMBER.validate_python(number)
    except ValidationError:
        return None
    return value if 0 < value <= sys.float_info.max else None


def _number_pair(value: object) -> tuple[float, float] | None:
    if not isinstance(value, list | tuple) or len(value) != 2:
        return None
    if not all(isinstance(n, int | float) and not isinstance(n, bool) and math.isfinite(n) for n in value):
        return None
    return float(value[0]), float(value[1])


def zone_words(wall: str, key: str, names: Mapping[str, str] = WALL_WORDS) -> str:
    """一區在畫面上叫什麼（擋下的原文給人看，不露內部代號）：牆名照表單（``names``，方案驗得過時是
    ``wall_words`` 排的前後左右，否則 ``labels.WALLS``），區名同逐區表——整面、自動補的寫「自動 代號」、畫的框寫它的代號。"""
    zone = "整面" if key == WHOLE_WALL_KEY else f"自動 {key}" if is_fill_id(key) else key
    return f"{names.get(wall, wall)}「{zone}」"


def _zone_order(scheme: Mapping[str, object]) -> list[tuple[str, str]]:
    """方案裡現在有的區，照限制檢查自己逐面逐區走的順序（:data:`WALLS` 的面序，同一面照方案裡那一面的區序）。
    草稿是壞的時候哪些區算在方案裡：某一面的區清單不是清單（例如是數字）→ 那一面沒有區；某一區不是物件（例如是字串）→
    那一區不算（矩形沒有字串代號的也不算）；某一面沒寫或是空清單 → 整面一區。"""
    scene = scheme.get("scene")
    by_wall = scene.get("surface_zones_by_wall") if isinstance(scene, Mapping) else None
    found: dict[tuple[str, str], None] = {}
    for wall in WALLS:
        entries = by_wall.get(wall) if isinstance(by_wall, Mapping) else None
        if entries is None or entries == []:
            entries = [{"area": "whole_wall"}]
        for entry in entries if isinstance(entries, list) else []:
            key = _key(entry) if isinstance(entry, Mapping) else None
            if key is not None:
                found[wall, key] = None
    return list(found)


def reference_only_refusals(scheme: Mapping[str, object], design: DesignSettings | None, targets: DepthTargets,
                            names: Mapping[str, str], *, display: Callable[[str, str], str] | None = None) -> list[dict[str, object]]:
    """准用清單原文裡的「鋼板直接貼在棉上」的固定材料（#1208）：照（哪一筆, 那一區清單去重排序）分組，一組一句
    （分區頁的清單卡也是照清單去重排序分的，同一張卡的區在同一組）。每一組回 ``id``、``zones``（``{wall, zone}``）與
    ``text``（開跑會拒收的那一句，區名用「、」接）。只收方案裡現在有的區（:func:`_zone_order`；設計設定裡方案沒有的區
    不進任何一組、不出現在句子裡），區照那一支的順序，組照組裡第一區；同一份清單有兩筆命中時，兩組照第一區那份清單裡
    寫的先後。設計設定檔裡區寫的先後不影響結果。清單原文＝設計設定存的那一份，放不放得下深度都算。"""
    zones = design.zones if design is not None else {}
    groups: dict[tuple[str, tuple[str, ...]], list[tuple[str, str]]] = {}
    for wall, zone in _zone_order(scheme):
        item = zones.get(wall, {}).get(zone)
        allowed = item.allowed if item is not None and item.allowed else []
        for identifier in dict.fromkeys(allowed):
            if identifier not in targets.standalone_constructions and reference_only(targets.fixed.get(identifier)):
                groups.setdefault((identifier, tuple(sorted(set(allowed)))), []).append((wall, zone))
    display_name = display or (lambda wall, zone: zone_words(wall, zone, names))
    return [{"id": identifier, "zones": [{"wall": wall, "zone": zone} for wall, zone in listed],
             "text": plan_refused("、".join(display_name(wall, zone) for wall, zone in listed), targets.label(identifier))}
            for (identifier, _), listed in groups.items()]


def reference_zones(scheme: Mapping[str, object]) -> dict[str, list[str]]:
    """方案裡哪幾區現在的材料是「鋼板直接貼在棉上」的構造（#1208，判斷照 ``reference_only.reference_only``；貼在原牆上的連
    原牆一起看）：牆 → 區代號（照 :func:`_zone_order` 的順序）。照方案裡存的構造判，不靠材料庫認不認得那一筆——那一筆刪了，
    方案裡的鋼板與黏住的背襯照樣在（Astra 補審 #1216 第 1 條）。草稿讀不出來的區不算。"""
    scene = scheme.get("scene")
    by_wall = scene.get("surface_zones_by_wall") if isinstance(scene, Mapping) else None
    found: dict[str, list[str]] = {}
    for wall in WALLS:
        entries = by_wall.get(wall) if isinstance(by_wall, Mapping) else None
        for entry in entries if isinstance(entries, list) else []:
            key = _key(entry) if isinstance(entry, Mapping) else None
            if key is not None and reference_only(_material(entry.get("material"))):
                found.setdefault(wall, []).append(key)
    return found


def _key(entry: Mapping[str, object]) -> str | None:
    if entry.get("area") == "rectangle":
        identifier = entry.get("id")
        return identifier if isinstance(identifier, str) else None
    return WHOLE_WALL_KEY


def _overlap(first: Box, second: Box) -> bool:
    du = min(first.u_m[1], second.u_m[1]) - max(first.u_m[0], second.u_m[0])
    dv = min(first.v_m[1], second.v_m[1]) - max(first.v_m[0], second.v_m[0])
    return du > EDGE_MERGE_TOL and dv > EDGE_MERGE_TOL


def _place_problems(room: Room, wall: str, entries: Sequence[Mapping[str, object]],
                    zones: dict[str, list[Problem]], walls: dict[str, list[Problem]]) -> None:
    width, height = wall_size_m(room, wall)
    boxes: list[Box] = []
    for entry in entries:
        if entry.get("area") != "rectangle":
            continue
        key, u, v = _key(entry), _number_pair(entry.get("u_m")), _number_pair(entry.get("v_m"))
        if key is None or u is None or v is None:
            walls[wall].append(Problem(code="unreadable", level="red", text="這一面有一區的代號或座標讀不出來；請重新打開方案或清掉這一面的切法"))
            continue
        box = Box(id=key, u_m=u, v_m=v)
        found = zones.setdefault(key, [])
        if not (-EDGE_MERGE_TOL <= u[0] < u[1] <= width + EDGE_MERGE_TOL and -EDGE_MERGE_TOL <= v[0] < v[1] <= height + EDGE_MERGE_TOL):
            found.append(Problem(code="outside", level="red",
                                 text=f"超出牆面（牆現在寬 {width:g}、高 {height:g} 公尺）"))
        elif too_small(box):
            found.append(Problem(code="too_small", level="red", text=f"太小：寬或高不到最小邊 {MIN_SIDE_M * 100:g} 公分"))
        for other in boxes:
            if _overlap(box, other):
                found.append(Problem(code="overlap", level="red", text=f"跟 {other.id} 重疊"))
                zones.setdefault(other.id, []).append(Problem(code="overlap", level="red", text=f"跟 {box.id} 重疊"))
        boxes.append(box)
    if not boxes or any(problem.level == "red" for key in (box.id for box in boxes) for problem in zones.get(key, [])) \
            or walls[wall]:
        return
    try:
        validate_surface_partition(room, {wall: tuple(RectangleZone.model_construct(
            area="rectangle", id=box.id, u_m=box.u_m, v_m=box.v_m) for box in boxes)})
    except ValidationError:
        walls[wall].append(Problem(code="not_covered", level="red", text="這一面的分區沒有正好蓋滿整面（留了空）；請重切這一面"))


def _zone_bounds(room: Room, wall: str, entry: Mapping[str, object]) -> Bounds | None:
    if entry.get("area") != "rectangle":
        width, height = wall_size_m(room, wall)
        return (0.0, width), (0.0, height)
    u, v = _number_pair(entry.get("u_m")), _number_pair(entry.get("v_m"))
    return None if u is None or v is None else (u, v)


def picked_entry(material: SurfaceMaterial | float, targets: DepthTargets) -> str | None:
    """固定阻抗與實測表照物理內容認材料庫代號。裸構造另跟原方案同位置比較。六面整面固定阻抗存成六個數的那一面是浮點，
    跟同值的固定阻抗同一筆（不在這裡另建固定阻抗：材料只有一個出生地，``test_material_flow``）。"""
    if isinstance(material, (MountedOnWall, Assembly)):
        return None
    for identifier, entry in targets.fixed.items():
        physics = entry.to_physics() if isinstance(entry, MeasuredTable) else entry
        if physics == material or (isinstance(material, float) and isinstance(physics, ConstantImpedance)
                                   and physics.impedance_pa_s_m == material):
            return identifier
    return None


def _picked_problems(identifier: str, cap: DepthCap, targets: DepthTargets) -> list[Problem]:
    """固定區選了材料庫直接取代牆面的那一筆：照搜尋的固定材料候選同一把判（``fixed_fit``，實測表照底構造算總深），
    句子同段 2-4 那一行（``target_line``）。"""
    fit = catalog_fixed_fit(fixed_target(identifier), targets.fixed[identifier], cap.value_m)
    text = str(target_line(fit, cap, targets)["text"])
    if fit.usable:
        return [Problem(code="depth_fits", level="note", text=text)]
    if fit.reason in ("fixed_not_comparable", "fixed_board_thickness_unknown"):
        return [Problem(code="depth_unknown", level="red", text=f"{text}；這一區的上限 {cap.words()}")]
    return [Problem(code="depth_over", level="red", text=text)]


BOARD_UNKNOWN = "薄板沒填板厚、看不出總深"


def _board_unknown(cap: DepthCap) -> Problem:
    """貼的薄板沒填板厚（#1118 r1-1）：總深照 0 算會把放不下的放行，有上限就標紅、請人補板厚。"""
    return Problem(code="depth_unknown", level="red",
                   text=f"{BOARD_UNKNOWN}，無法確認是否符合上限 {cap.words()}。請到材料設計補這一組薄板的「板厚」")


def _saved_depth_problems(material: ComparisonMaterial, cap: DepthCap, blocked: str = "") -> list[Problem]:
    """``blocked`` 是指了原方案、卻比不出原牆的原因（:meth:`_ZoneCatalog.blocked_original`）：這時換材料那一支也會先卡在
    原方案，拒收句先講原因、叫人先處理「原方案」，再重選材料（Astra 補審 #1285 第 6 條）。"""
    fit = catalog_fixed_fit(SCHEME_MATERIAL, material, cap.value_m)
    if fit.reason == "fixed_board_thickness_unknown":
        return [_board_unknown(cap)]
    if fit.material_m is None:
        reason = ("這一區存的是固定阻抗，從阻抗值看不出加貼厚度" if isinstance(material, (ConstantImpedance, float))
                  else "這一區存的是型錄表面，只有吸音數字、看不出施工多厚" if catalog_stand_in(material)
                  else "看不出這一區現在的材料有多深")
        first = f"原方案比不了（{blocked}），先把上面「原方案」清掉或重選，再" if blocked else "請"
        return [Problem(code="depth_unknown", level="red",
                        text=f"{reason}，無法確認是否符合上限 {cap.words()}。{first}回「03 材料」重選一筆材料")]
    depth = f"這一區現在的構造總深 {metres_words(fit.material_m, cap.value_m)}"
    if fit.usable:
        return [Problem(code="depth_fits", level="note", text=f"{depth}，放得進深度上限 {cap.words()}")]
    return [Problem(code="depth_over", level="red", text=f"{depth}，超過深度上限 {cap.words()}")]


def _replaced_problems(material: ComparisonMaterial, cap: DepthCap) -> list[Problem] | None:
    """這一區（或貼層背後那一塊）是材料庫選上去直接取代牆面的那一筆（設計設定記著 ``replaced_entry``、沒指原方案）：
    量方案裡存的整份，材料庫只拿來叫名字（逐塊審主線第五步 Astra 5-03：修前上面再貼一層只量貼的那一層、材料庫那一筆
    改了或刪了判決跟著變）。不是這幾種回 None，照原來的判法。"""
    if isinstance(material, MountedOnWall) and isinstance(material.wall, (Assembly, ConstantImpedance, MeasuredImpedance)):
        under = catalog_fixed_fit(SCHEME_MATERIAL, material.wall, cap.value_m)
        if under.material_m is None:
            return [Problem(code="depth_unknown", level="red",
                            text=f"貼層背後那一塊是之前選上去取代牆面的，看不出它有多深，無法確認是否符合上限 {cap.words()}。"
                                 "請回「03 材料」重選一筆材料")]
        total = under.material_m + layers_total_m(material.layers)
        if total > cap.value_m + EDGE_MERGE_TOL:
            return [Problem(code="depth_over", level="red",
                            text=f"貼上去總深 {metres_words(total, cap.value_m)}（連背後之前選上去的那一塊），超過深度上限 {cap.words()}")]
        if under.reason == "fixed_board_thickness_unknown" or unmeasured_boards(material.layers):
            return [_board_unknown(cap)]
        return []
    if isinstance(material, (Assembly, ConstantImpedance, MeasuredImpedance)):
        return _saved_depth_problems(material, cap)
    return None


def _depth_problems(material: ComparisonMaterial, mode: ZoneMode, cap: DepthCap | None,
                    targets: Callable[[], DepthTargets | None] = lambda: None, *, construction: ConstructionPick | None = None,
                    blocked: str = "", replaced: bool = False) -> list[Problem]:
    """固定區照已判的裸構造身分給深度與原因；其他直接取代牆面的材料有上限時才查。``replaced``：設計設定記著這一塊是
    選上去取代牆面的那一筆、沒指原方案（:func:`_replaced_problems`）。"""
    if mode != "fixed":
        return []
    if replaced and cap is not None and (found := _replaced_problems(material, cap)) is not None:
        return found
    # 跟原牆是同一塊就沒有新增深度（逐塊審主線第五步 Astra 5b 5-15：修前先拿材料庫那一筆量整塊，原方案與設計同一塊
    # 50 mm 實測板、設 40 mm 上限仍被判超深）：不拿材料庫那一筆量。型錄表面當指定材料、有上限時照擋（協調方決定）。
    # 實測表與固定阻抗照「沒有選料紀錄」那一路判（比不了的提醒），裸構造照舊回空的。
    same_as_original = construction is not None and construction.comparison.state == "original" and not catalog_stand_in(material)
    if same_as_original and not isinstance(material, Assembly):
        construction = None
    # 豁免不含固定阻抗（與型錄表面，上面那一句已經排除）：這兩種看不出多深，有上限的區照擋——材料庫有那一筆就照那一筆判
    # （5b 5-15 收窄：修前連材料庫有那一筆的固定阻抗也放行；材料庫沒有那一筆時照舊走「比不了」的提醒）。
    exempt = same_as_original and not isinstance(material, (ConstantImpedance, float))
    # 有上限的裸構造也要能查材料庫；讀取失敗由 required 記進拒收理由。六面都整面固定阻抗的方案存成六個數（浮點），
    # 跟草稿那一份（逐區的固定阻抗）同一條認材料庫（Astra 補審第十批 #1123 r1-3：修前存好的那一份只給提醒、開跑照放）。
    if cap is not None and not exempt and isinstance(material, (Assembly, ConstantImpedance, MeasuredImpedance, float)):
        loaded = targets()
        if loaded is not None and (picked := picked_entry(material, loaded)) is not None:
            return _picked_problems(picked, cap, loaded)
    if construction is not None and construction.comparison.state == "original":
        return []
    if construction is not None and construction.identifier is not None and not construction.mismatch:
        identifier, comparison = construction.identifier, construction.comparison
        loaded = targets()
        if loaded is None:
            return []
        if comparison.state == "picked":
            return _picked_problems(identifier, cap, loaded) if cap else []
        fit = catalog_fixed_fit(fixed_target(identifier), loaded.fixed[identifier], cap.value_m if cap else math.inf)
        relation = "放得進" if fit.usable else "看不出放不放得進" if fit.reason == "fixed_board_thickness_unknown" else "超過"
        limit = f"{relation}深度上限 {cap.words()}" if cap else "這一區沒設深度上限"
        return [Problem(code="depth_origin_unknown", level="note",
                        text=f"看不出：跟材料庫「{loaded.label(identifier)}」一樣，總深 {fit.material_m:g} 公尺，{limit}；{comparison.reason}")]
    if cap is None:
        return []
    depth = added_depth(material) if isinstance(material, MountedOnWall) else None
    if (depth is not None and construction is not None and construction.under_counts
            and isinstance(material, MountedOnWall) and isinstance(material.wall, Assembly)):
        total = layers_total_m((*material.wall.layers, *material.layers))
        if total > cap.value_m + EDGE_MERGE_TOL:
            return [Problem(code="depth_over", level="red",
                            text=f"貼上去總深 {metres_words(total, cap.value_m)}（連背後之前選上去的那一塊），超過深度上限 {cap.words()}")]
        return [_board_unknown(cap)] if unmeasured_boards((*material.wall.layers, *material.layers)) else []
    if depth is None:
        if construction is not None:
            # 有選料紀錄或已比出跟原牆不同，直接量方案裡保存的實物。
            return _saved_depth_problems(material, cap, blocked)
        if isinstance(material, float):
            return [Problem(code="depth_not_comparable", level="note", text=f"這面牆只記了固定阻抗值，沒有加貼厚度可與上限 {cap.words()} 比對")]
        return [Problem(code="depth_not_comparable", level="note",
                        text=f"這一區的材料直接取代牆面、看不出貼了多深，上限 {cap.words()} 比不了")]
    if depth > cap.value_m + EDGE_MERGE_TOL:
        return [Problem(code="depth_over", level="red",
                        text=f"貼上去總深 {metres_words(depth, cap.value_m)}，超過深度上限 {cap.words()}")]
    return [_board_unknown(cap)] if isinstance(material, MountedOnWall) and unmeasured_boards(material.layers) else []


def zone_range_problems(ranges: Mapping[str, ZoneRange] | None, targets: DepthTargets, *,
                        range_mm: bool = False) -> tuple[list[Problem], dict[str, ZoneRange]]:
    """一區的可調範圍對材料庫核（#1199，判法 ``depth_fit.range_problem``）：回紅的那幾條與核過的那幾種（給深度判法用）。
    代號要是這一場的可最佳化材料（家族代號就是材料庫代號）；不合的每一種一條紅，句子點名是哪一種材料。"""
    families = {family.id: family for family in targets.settings.family}
    problems: list[Problem] = []
    valid: dict[str, ZoneRange] = {}
    for code, given in (ranges or {}).items():
        name = targets.label(code)
        family = families.get(code)
        if family is None:
            text = (f"{name}是固定成品，沒有可調範圍（範圍只給可最佳化材料）" if code in targets.fixed
                    else f"可調範圍的材料 {code} 材料庫裡沒有")
            if code in targets.wall_dependent:
                text = f"{name}的背後要接這一區的原牆，不能整塊當候選，也沒有可調範圍"
            problems.append(Problem(code="range_unknown", level="red", text=text))
            continue
        problem = range_problem(family, given, targets.settings.export)
        if problem is not None:
            detail = range_problem_mm(problem) if range_mm else problem
            problems.append(Problem(code="range_invalid", level="red", text=f"{name}的可調範圍：{detail}"))
            continue
        valid[code] = given
    return problems, valid


def target_line(fit: TargetFit, cap: DepthCap, targets: DepthTargets, *, level_words: str | None = None) -> dict[str, object]:
    """一組在一區的判決給畫面：代號、名字、可不可用、生效上限、哪一條擋住（``case`` 個案／``material`` 材料組自己）與一句白話；
    放得下的可調材料多一格 ``thickest_m``：棉最厚走到哪個規格（#2162，跟搜尋的厚度上界同一個數字）。"""
    identifier = fit.target[len("fixed:"):] if is_fixed_target(fit.target) else fit.target
    name = targets.label(identifier)
    case = f"{cap.value_m:g} 公尺（{level_words or LEVEL_WORDS[cap.level]}的上限）"
    if fit.reason == "shallower_than_family":
        text = f"{name}：不可用——深度上限 {case}比這一組最淺排法 {fit.shallowest_m:g} 公尺還淺（個案上限擋住）"
    elif fit.reason == "fixed_too_deep":
        text = f"{name}：不可用——總深 {metres_words(cast(float, fit.material_m), cap.value_m)}超過深度上限 {case}（個案上限擋住）"
    elif fit.reason == "fixed_not_comparable":
        text = f"{name}：不可用——直接取代牆面、看不出多深，有深度上限的區不能用（限制是硬的）"
    elif fit.reason == "fixed_board_thickness_unknown":
        text = f"{name}：不可用——{BOARD_UNKNOWN}，有深度上限的區不能用（限制是硬的；到材料設計補「板厚」）"
    elif is_fixed_target(fit.target):
        text = f"{name}：總深 {fit.material_m:g} 公尺，放得進深度上限 {case}"
    elif fit.blocker == "material":
        text = f"{name}：生效 {fit.effective_m:g} 公尺（材料組自己的上限擋住；{case}比較寬）"
    else:
        own = "" if fit.material_m is None or fit.material_m <= cap.value_m else f"；材料組自己 {fit.material_m:g} 公尺比較寬"
        text = f"{name}：生效 {fit.effective_m:g} 公尺（{level_words or LEVEL_WORDS[cap.level]}的上限擋住{own}）"
    line: dict[str, object] = {"target": fit.target, "label": name, "usable": fit.usable, "effective_m": fit.effective_m,
                               "blocker": fit.blocker, "text": text}
    return line if fit.thickest_m is None else line | {"thickest_m": fit.thickest_m}


def no_group_words(lines: Sequence[Mapping[str, object]]) -> str:
    """准用的材料組一組都放不下時擋下的那一句（頁面紅、開跑擋同一句）。"""
    return "程式能選的材料沒有一種放得進深度上限，這一區什麼都貼不上（「不貼」不算）：" + "；".join(str(line["text"]) for line in lines)


def ranged_misfit_words(fit: TargetFit, cap: DepthCap, targets: DepthTargets, *,
                        level_words: str | None = None, range_mm: bool = False) -> str:
    """寫了範圍、收窄後放不下的那一組擋下的那一句（頁面紅、網頁開跑擋同一句）。``fit`` 是 ``depth_fit.ranged_misfits``
    挑出比最淺排法淺的家族。03 只轉換拒絕原因的單位，材料名照原樣接上。"""
    case = f"{centimeters(cap.value_m)} cm（{level_words or LEVEL_WORDS[cap.level]}的上限）"
    detail = (f"不可用——深度上限 {case}比這一組最淺排法 {centimeters(cast(float, fit.shallowest_m))} cm "
              "還淺（個案上限擋住）；這是照這一區的可調範圍收窄後的最淺排法（最薄棉加空腔下界），請調小範圍的下限或放寬上限")
    return f"{targets.label(fit.target)}：{range_problem_mm(detail) if range_mm else detail}"


def _target_problems(allowed: Sequence[str] | None, cap: DepthCap, targets: DepthTargets,
                     ranges: Mapping[str, ZoneRange] | None, *, range_mm: bool) -> tuple[list[Problem], list[dict[str, object]]]:
    fits = target_fits(allowed, cap.value_m, targets, ranges)
    if not fits:
        return [], []
    # 厚度尺另要兩格（#2162）：照規格組得出來、不超過上限的最深總深，與材料自己最深到多少。開跑預覽不畫尺，不帶。
    lines = [target_line(fit, cap, targets) | ({} if fit.reach_m is None else {"reach_m": fit.reach_m, "own_reach_m": fit.own_reach_m})
             for fit in fits]
    problems = [Problem(code="range_depth", level="red", text=ranged_misfit_words(fit, cap, targets, range_mm=range_mm))
                for fit in ranged_misfits(fits, ranges)]
    if not any(fit.usable for fit in fits):
        return [*problems, Problem(code="depth_no_group", level="red", text=no_group_words(lines))], lines
    return problems, lines


def _search_problems(item: ZoneDesign | None, cap: DepthCap | None, targets: Callable[[], DepthTargets | None],
                     wall: str, *, range_mm: bool) -> tuple[list[Problem], list[dict[str, object]]]:
    """交給搜尋的一區：寫了可調範圍就對材料庫核（#1199），有上限時准用的每一組放不放得下（有範圍的組照收窄後的判）。
    材料組（``targets``）每一個搜尋區都讀（同一份快取）：材料庫讀不進來，由 ``targets``（``_ZoneCatalog.required``）記一條紅，
    不當成通過——開跑那邊（``GradientJobs._materials``）不管寫沒寫清單、範圍或上限一律拒收（Astra 補審 #1216 第 2 條；
    #1468 分區線審查 M3：修前只有寫了清單、範圍或上限才讀，沒寫清單的搜尋區照回通過）。"""
    ranges = None if item is None else item.ranges
    problems: list[Problem] = []
    listed = targets()
    if item is not None and item.allowed and listed is not None:
        # 背後要接這一區原牆的構造不能整塊當候選：開跑那邊（``search_library.refuse_zone_wall``）會拒收，這裡同一句當場標紅
        # （Astra 補審 #1247 第 3 條）。
        problems = [Problem(code="zone_wall_candidate", level="red", text=zone_wall_words(listed.label(code)))
                    for code in dict.fromkeys(item.allowed) if code in listed.wall_dependent]
        # 材料庫找不到的代號（刪了）：當場標紅，其餘候選照判（逐塊審主線第五步 agy 5B-04）。
        problems += [Problem(code="allowed_unknown", level="red",
                             text=f"准用清單裡的「{code}」材料庫裡找不到（可能刪了）：請在清單裡拿掉它，或換一筆")
                     for code in (unknown_codes(item.allowed, listed) if listed.whole_library else ())]
        # 型錄表面（門、窗、石膏板牆這類原有表面）不當最佳化候選：當場標紅講白話理由（逐塊審主線第五步 Astra 5b 5-08）。
        problems += [Problem(code="catalog_candidate", level="red", text=f"准用清單裡的{catalog_refusal(code, listed)}")
                     for code in catalog_candidates(item.allowed, listed)]
    if ranges and (found := targets()) is not None:
        found_problems, ranges = zone_range_problems(ranges, found, range_mm=range_mm)
        problems = [*problems, *found_problems]
    if cap is None or (found := targets()) is None:
        return problems, []
    # 沒寫清單的區照面別濾過的預設候選判（5-06 收窄：濾掉不能用在這一面那一面的可調材料）；寫了清單的照清單。
    allowed = item.allowed if item is not None and item.allowed is not None else default_candidates(found, wall)
    depth, lines = _target_problems(allowed, cap, found, ranges, range_mm=range_mm)
    return [*problems, *depth], lines


def _design_of(value: object, scheme_id: str, document: Mapping[str, object]) -> tuple[DesignSettings | None, list[Problem]]:
    if value is None:
        return None, []
    try:
        return DesignSettings.model_validate(value), []
    except ValidationError as exc:
        names = draft_wall_words(document)
        text = design_format_words(exc, place=lambda wall, key: zone_words(wall, key, names))
        return DesignSettings(scheme_id=scheme_id), [Problem(code="design_invalid", level="red", text=text)]


def zone_limits(document: Mapping[str, object], design_value: object = None,
                range_check: RangeCheck | None = None, depth_targets: Callable[[], DepthTargets] | None = None, *,
                include_candidate_rows: bool = False, range_mm: bool = False) -> dict[str, object]:
    """一份方案（草稿也可以）逐面逐區的限制檢查；回 ``zones``（牆 → 區 → 幾條）、``walls``（整面的）、``caps``（每區生效上限；
    搜尋區另有 ``targets``：每一組的生效上限與哪一條擋住）、``red``（擋下的條數）與 ``refusals``（擋下的每一條，給開跑與
    「開始最佳化材料」照講）。``depth_targets`` 用來查裸構造的身分（即使沒有深度上限），也查固定區和搜尋區的深度、可調範圍。
    這次逐區檢查最多讀一次材料庫。"""
    scheme_id = str(document.get("scheme_id", ""))
    design, top = _design_of(design_value, scheme_id, document)
    try:
        room = draft_room(dict(document))
    except ZoneCutError as exc:
        return {"status": "room", "message": str(exc), "zones": {}, "walls": {}, "caps": {}, "red": 0, "refusals": []}
    scene = cast(Mapping[str, object], document.get("scene") or {})
    by_wall = scene.get("surface_zones_by_wall")
    impedances = scene.get("impedance_pa_s_per_m_by_wall") if by_wall is None else None
    walls: dict[str, list[Problem]] = {wall: [] for wall in WALLS}
    zones: dict[str, dict[str, list[Problem]]] = {}
    caps: dict[str, dict[str, dict[str, object]]] = {}
    checked: dict[str, list[Problem]] = {}
    catalog = _ZoneCatalog(depth_targets, design.original_scheme_id if design else None, top, document)

    for wall in WALLS:
        entries = cast(list[Mapping[str, object]], by_wall.get(wall) if isinstance(by_wall, dict) else None) or [{"area": "whole_wall"}]
        if not isinstance(entries, list) or not all(isinstance(entry, Mapping) for entry in entries):
            walls[wall].append(Problem(code="unreadable", level="red", text="這一面的分區讀不出來；請重新打開方案"))
            continue
        folded = _wall_impedance(impedances.get(wall)) if isinstance(impedances, Mapping) else None
        found: dict[str, list[Problem]] = {}
        _place_problems(room, wall, entries, found, walls)
        _judge_face(Face(room, wall, entries, folded), design, catalog, found, caps, Judging(checked, range_check, include_candidate_rows, range_mm))
        zones[wall] = {key: lines for key, lines in found.items() if lines}
    # 切了分區的斜牆（#2026 第三棒）每一區跟六面的區同一套判法（位置由切斜牆那一支與方案驗證核，這裡不再核）。
    for corner, entries in corner_entries(scene):
        found = {}
        _judge_face(Face(room, corner, entries, None), design, catalog, found, caps, Judging(checked, range_check, include_candidate_rows, range_mm))
        zones[corner] = {key: lines for key, lines in found.items() if lines}
    refusals, names = [problem.text for problem in top], draft_wall_words(document) | CORNER_WORDS
    refusals += [f"{names.get(wall, wall)}：{problem.text}" for wall, lines in walls.items() for problem in lines if problem.level == "red"]
    refusals += [f"{zone_words(wall, key, names)}：{problem.text}" for wall, items in zones.items() for key, lines in items.items()
                 for problem in lines if problem.level == "red"]
    return {**catalog.reply_extras(), "status": "checked", "design": [problem.model_dump() for problem in top],
            "zones": {wall: {key: [problem.model_dump() for problem in lines] for key, lines in items.items()}
                      for wall, items in zones.items() if items},
            "walls": {wall: [problem.model_dump() for problem in lines] for wall, lines in walls.items() if lines},
            "caps": caps, "red": len(refusals), "refusals": refusals}


def _in_doubles(check: RangeCheck) -> RangeCheck:
    """這一次檢查用雙精度算：沒開雙精度的行程查不了可信範圍，算不出來的牆會被當成沒事（正式入口本來就開著，結果不變）。"""
    def judged(material: SurfaceMaterial) -> dict[str, object]:
        from aosr.runtime import double_precision

        with double_precision():
            return check(material)

    return judged


def _judge_face(face: Face, design: DesignSettings | None, catalog: _ZoneCatalog, found: dict[str, list[Problem]],
                caps: dict[str, dict[str, dict[str, object]]], judging: Judging) -> None:
    """一面逐區的深度、做法、門窗與可信範圍幾條，寫進 ``found``（區 → 幾條）與 ``caps``（每區生效上限）。"""
    room, wall, entries, folded = face.room, face.wall, face.entries, face.folded
    checked, range_check, include_candidate_rows, range_mm = judging.checked, judging.range_check, judging.include_candidate_rows, judging.range_mm
    for entry in entries:
        key = _key(entry) if isinstance(entry, Mapping) else None
        if key is None:
            continue
        setting = design.zones.get(wall, {}).get(key) if design else None
        mode = setting.mode if setting else DEFAULT_MODE
        material = catalog.zone_material(wall, setting, _material(entry.get("material")), folded)
        current = folded if folded is not None else material
        lines = found.setdefault(key, [])
        construction = catalog.construction(room, wall, key, entry, current, setting, lines)
        if catalog.outside(wall, key, mode, current, construction, lines):
            continue
        # 最佳化材料的區已經貼著一層：搜尋從背後那面牆重新排（同開跑的 ``gradient_plan.wall_start``），底下幾條都照那面牆判（#2260）。
        # 固定的區照舊連貼層一起判；上面 ``construction`` 回給畫面的照舊是現在貼著的。房間殼外的區（開跑不拆）前一行已經跳過。
        if mode == "search" and isinstance(material, MountedOnWall):
            material = material.wall
        # 門窗那一區預設只准可拆的做法（#1979）：貼死的標紅，排在深度那幾條前面。
        setting = catalog.opening(room, wall, key, _zone_bounds(room, wall, entry), material, setting, lines)
        cap = front_cap(design, wall, key, material)
        if cap is not None and mode != "keep_original":
            caps.setdefault(wall, {})[key] = cap.to_json()
        lines.extend(_depth_problems(current, mode, cap, catalog.required, construction=construction,
                                     blocked=catalog.blocked_original(construction), replaced=catalog.replaced(setting, current)))
        if mode == "search":
            catalog.record_candidates(wall, key, setting, cap, include_candidate_rows)
            problems, lines_by_group = _search_problems(setting, cap, catalog.required, wall, range_mm=range_mm)
            lines.extend([*backing_problems(design, wall, key, material, catalog.label, lambda: catalog.fixed_in_front(setting, cap)),
                          *problems])
            if lines_by_group:
                caps[wall][key]["targets"] = lines_by_group
        # 搜尋區背後換上的那一筆（材料庫的多層構造）也要核可信範圍：修前只核固定區，超界或拒算要到建替身、計算時才失敗
        # （逐塊審主線第五步 agy 5B-10）。
        backing_set = mode == "search" and setting is not None and setting.backing_entry is not None
        if range_check is not None and material is not None and (mode == "fixed" or backing_set):
            lines.extend(range_lines(range_check, material, checked))
        elif range_check is not None and material is not None and mode == "search":
            # 沒換背後的最佳化材料區：原本的牆算不出來，開跑之後一定拒收，先標紅（#2260）；算得出來的照舊不多講。
            lines.extend(line for line in range_lines(_in_doubles(range_check), material, checked) if line.level == "red")


@dataclass
class _ZoneCatalog(ZoneLimitContext):
    """一份草稿或開跑計畫共用的查詢。逐區查身分時，材料庫與原方案各只讀一次。"""

    provider: Callable[[], DepthTargets] | None
    original_id: str | None
    problems: list[Problem]
    # 這份草稿或方案本身（帶的平面）；跟原方案的平面比（5B-09）。沒給就是長方體。
    document: Mapping[str, object] = field(default_factory=dict)
    picked: dict[str, dict[str, dict[str, str | None]]] = field(default_factory=dict)
    candidates: dict[str, dict[str, dict[str, object]]] = field(default_factory=dict)
    load_error: Problem | None = None

    def reply_extras(self) -> dict[str, object]:
        """判決回覆裡有才帶的那幾格（候選、選過的構造、門窗記號 #2010），照這個順序排在 status 前面。"""
        extras: dict[str, object] = {"candidates": self.candidates, "picked_constructions": self.picked, "openings": self.opening_marks}
        return {name: value for name, value in extras.items() if value}

    def record_candidates(self, wall: str, key: str, setting: ZoneDesign | None, cap: DepthCap | None, include_candidate_rows: bool) -> None:
        if setting is None or (setting.allowed is None and not include_candidate_rows) or self.targets is None:
            return
        allowed = setting.allowed if setting.allowed is not None else default_candidates(self.targets, wall)
        selection = CandidateSelection(allowed=allowed, ranges=setting.ranges, cap=cap.value_m if cap else None)
        effective = effective_candidates(selection, self.targets)
        if include_candidate_rows or effective.allowed != allowed:
            self.candidates.setdefault(wall, {})[key] = effective.model_dump(exclude_none=True)

    @cached_property
    def targets(self) -> DepthTargets | None:
        try:
            return self.provider() if self.provider else None
        except ValueError as error:
            self.load_error = Problem(code="materials_unreadable", level="red",
                                      text=f"查不了最佳化材料的區放不放得下清單裡的材料、也認不出指定材料的區是不是選了材料庫的材料：{error}")
            return None

    def fixed_in_front(self, setting: ZoneDesign | None, cap: DepthCap | None) -> list[str]:
        """這一區程式實際會挑的候選裡的固定成品（開跑計畫同一支 ``effective_candidates``）；沒寫清單是全部可調材料與不貼，沒有固定成品。"""
        targets = self.targets
        if setting is None or setting.allowed is None or targets is None:
            return []
        selection = CandidateSelection(allowed=setting.allowed, ranges=setting.ranges, cap=cap.value_m if cap else None)
        families = {family.id for family in targets.settings.family}
        return [code for code in effective_candidates(selection, targets).allowed if code != "none" and code not in families]

    def outside(self, wall: str, key: str, mode: ZoneMode, material: ComparisonMaterial,
                pick: ConstructionPick | None, lines: list[Problem]) -> bool:
        """這一區整塊在房間殼外（面積 0）嗎？是就只留一句看不出來的原因、不設上限（沒有紅、不擋開跑），回 True 讓呼叫端跳過
        深度、候選與可信範圍（逐塊審主線第五步 Astra 5b 5-09）。原因照講：平面跟原方案不同時要說出來（同一批 agy 5B-09）。"""
        if has_effective_area(self.areas, wall, key):
            return False
        lines.extend(_depth_problems(material, mode, None, lambda: self.targets, construction=pick))
        return True

    def blocked_original(self, pick: ConstructionPick | None) -> str:
        """指了原方案、卻比不出這一區的原牆（讀不進來、房間尺寸不同……）時的原因；沒指原方案或比得出回空字串。"""
        return pick.comparison.reason if self.original_id and pick is not None and pick.comparison.state == "unknown" else ""

    def label(self, identifier: str) -> str:
        """材料庫那一筆的名字；材料庫讀不進來就寫代號。"""
        return self.targets.label(identifier) if self.targets is not None else identifier

    def required(self) -> DepthTargets | None:
        targets = self.targets
        if self.load_error:
            self.problems.append(self.load_error)
            self.load_error = None
        return targets

    @cached_property
    def original(self) -> ComparisonWalls | None:
        if not self.original_id:
            return None
        if self.targets and self.targets.read_original:
            return self.targets.read_original(self.original_id)
        return OriginalProblem(f"指的原方案「{self.original_id}」讀不進來")

    @cached_property
    def standalone(self) -> dict[str, object]:
        targets = self.targets
        return {} if targets is None else {key: value for key, value in targets.fixed.items() if key in targets.standalone_constructions}

    def construction(self, room: Room, wall: str, key: str, entry: Mapping[str, object],
                     material: ComparisonMaterial, setting: ZoneDesign | None,
                     lines: list[Problem]) -> ConstructionPick | None:
        recorded = setting.picked_entry if setting else None
        if isinstance(material, (MeasuredImpedance, ConstantImpedance, float)) and recorded is None and self.original_id:
            # 實測表與固定阻抗正常選上去不記選料代號：材料庫那一筆刪掉之後就認不出是選上去的。指了原方案、比得出跟原牆
            # 不同，就是換過的，照方案裡存的量深度（Astra 補審 #1285 第 2 條；固定阻抗是再審 #1472 r1-2：修前降成提醒，
            # 超深的方案放行；固定阻抗看不出厚度，照「看不出多深」擋）。六面整面固定阻抗存成六個數（浮點）也一樣
            # （補審第十批 #1123 r1-3 審查補：修前存好的那一份走提醒、開跑照放）。
            comparison = different_from_original(self.original, room, wall, key, _zone_bounds(room, wall, entry), material,
                                                  self.design_plan)
            if comparison.state == "original":
                # 跟原牆是同一塊：沒有新增深度（逐塊審主線第五步 Astra 5b 5-15）。把「跟原牆一樣」帶出去，深度判法才不會
                # 先拿材料庫那一筆量整塊。
                return ConstructionPick(None, comparison)
            if comparison.state != "picked":
                return None
            # 比出換過、卻沒有選料代號：跟材料庫認不出那一筆同一格回「換過、代號留空」，畫面照存著的材料講，不寫成「沒貼東西」
            # （#1468 分區線審查 L2：#1285 第 4 條只補了組合件那條路，這條提早回的漏了）。
            self.picked.setdefault(wall, {})[key] = {"state": "picked", "id": None, "label": None}
            return ConstructionPick(None, comparison)
        if not isinstance(material, Assembly) and recorded is None:
            return None
        targets = self.required() if recorded else self.targets
        if targets is None and recorded is None:
            return None
        standalone = self.standalone
        if targets and recorded in targets.legacy_replacements and recorded is not None:
            standalone = {**standalone, recorded: targets.fixed[recorded]}
        pick = construction_pick(material, standalone, recorded, lambda: self.original,
                                 room, wall, key, _zone_bounds(room, wall, entry), self.design_plan)
        if pick is None:
            return None
        if pick.mismatch:
            label = targets.label(pick.mismatch) if targets else pick.mismatch
            lines.append(Problem(code="depth_pick_mismatch", level="note", text=mismatch_words(label)))
        if pick.identifier is not None and targets is not None:
            self.picked.setdefault(wall, {})[key] = {"state": pick.comparison.state, "id": pick.identifier, "label": targets.label(pick.identifier)}
        elif pick.comparison.state == "picked" and not isinstance(material, MountedOnWall):
            # 已確認換過、材料庫卻認不出是哪一筆（那一筆刪了）：「換過」跟代號分開回，代號留空，畫面照存著的構造講，
            # 不寫成「沒貼東西」（Astra 補審 #1285 第 4 條）。貼在原牆上的本來就講「已貼」，不回。
            self.picked.setdefault(wall, {})[key] = {"state": "picked", "id": None, "label": None}
        return pick


def _material(value: object) -> SurfaceMaterial | None:
    try:
        return _MATERIAL.validate_python(value)
    except ValidationError:
        return None


def saved_refusals(scheme_document: Mapping[str, object], design: DesignSettings | None,
                   range_check: RangeCheck | None = None, depth_targets: DepthTargets | None = None) -> list[str]:
    """存好的方案開搜尋（或建替身）前要擋的那幾條：跟立面圖標紅同一把；``range_check`` 給了就連可信範圍一起判
    （網頁開跑與建替身傳材料頁那一支，頁面紅的、伺服器就擋）；``depth_targets`` 給了就連准用材料組放不放得下一起判。"""
    value = None if design is None else design.model_dump(mode="json")
    provider = None if depth_targets is None else (lambda: depth_targets)
    return cast(list[str], zone_limits(scheme_document, value, range_check, provider)["refusals"])


def _draft_reference_only(scheme: Mapping[str, object], design_value: object,
                          depth_targets: Callable[[], DepthTargets] | None, faces: Mapping[str, FaceLabel] | None = None) -> list[dict[str, object]]:
    """草稿那一份的 :func:`reference_only_refusals`。沒有一區寫准用清單就不讀材料庫；設計設定格式不對、材料庫讀不進來
    都回空的（那兩件事限制檢查自己會講）。"""
    if depth_targets is None or design_value is None:
        return []
    try:
        design = DesignSettings.model_validate(design_value)
    except ValidationError:
        return []
    if not any(item.allowed for zones in design.zones.values() for item in zones.values()):
        return []
    try:
        targets = depth_targets()
    except ValueError:
        return []
    if faces is None:
        return reference_only_refusals(scheme, design, targets, draft_wall_words(scheme))
    return reference_only_refusals(scheme, design, targets, {}, display=lambda wall, key: limit_block_name(scheme, faces, wall, key, depth_targets, opening_records(design)))


def _read_once(provider: Callable[[], DepthTargets] | None) -> Callable[[], DepthTargets] | None:
    """一個請求只讀一次材料庫：第一次叫才讀，之後回同一份；讀不進來（``ValueError``）也記住，每次丟同一個錯。深度判法與
    開跑會拒收的那幾句判的是同一版材料庫（Astra 補審 #1216 第 4 條：修前各讀一次，中間材料庫改了就兩邊判不同版本）。"""
    if provider is None:
        return None
    found: list[DepthTargets | ValueError] = []

    def read() -> DepthTargets:
        if not found:
            try:
                found.append(provider())
            except ValueError as error:
                found.append(error)
        if isinstance(found[0], ValueError):
            raise found[0]
        return found[0]

    return read


def zone_limit_routes(range_check: RangeCheck | None,
                      depth_targets: Callable[[], DepthTargets] | None = None,
                      symmetry: Callable[[object, object], dict[str, object]] | None = None) -> list[Route]:
    """請求格式錯回 400，草稿內容有問題一律回 200 照實說明。分區頁每次確定改動後都會重查方案與設計限制。
    選填 ``symmetry`` 時，左右配對跟同一份草稿回來，前端依世代號過濾（#1206）；整間房關著另給 ``cut_mirror``，只供切區那一次照鏡子。include_candidate_rows 取各搜尋區候選，include_face_labels 取牆面字母和牆段。"""

    def judged(scheme: dict[str, object], design: object, include_candidate_rows: bool, include_face_labels: bool) -> dict[str, object]:
        snapshot = _read_once(depth_targets)
        result = zone_limits(scheme, design, range_check, snapshot, include_candidate_rows=include_candidate_rows, range_mm=True)
        faces = show_limit_faces(scheme, result, snapshot, opening_records(design)) if result["status"] == "checked" else {}
        if include_face_labels and faces:
            result["face_labels"] = faces
            result.update(draft_tally(scheme, design, result, snapshot, faces))  # 每一區算哪一類，跟最佳化材料頁同一份；讀不全給原因（#2088）
        refused = _draft_reference_only(scheme, design, snapshot, faces)
        if refused:
            result["reference_only"] = refused
        flagged = reference_zones(scheme)
        if flagged:
            result["reference_zones"] = flagged
        if symmetry is not None:
            result["symmetry"] = symmetry(scheme, design)
            if isinstance(design, dict) and design.get("left_right_symmetry") == SWITCHED_OFF:
                # 整間房關著，切區仍可以只這一次兩邊一起切（#2165）：鏡子在哪另外給，配對照舊是關的。
                result["cut_mirror"] = symmetry(scheme, None)
        result["areas"] = draft_zone_areas(scheme)  # 裁過的真面積（逐塊審主線第五步 H3）
        scattering = corner_scattering(scheme)  # 斜牆分區沒自帶散射照側牆（#2026 第三棒）；沒有斜牆分區時回覆逐位不變
        if scattering:
            result["corner_scattering"] = scattering
        return result

    async def limits(request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "限制檢查的請求不是 JSON"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("scheme"), dict):
            return JSONResponse({"error": "限制檢查的請求要有 scheme（整份方案）"}, status_code=400)
        return JSONResponse(await run_in_threadpool(judged, body["scheme"], body.get("design"),
                                                    body.get("include_candidate_rows") is True, body.get("include_face_labels") is True))

    async def candidates(request: Request) -> Response:
        if depth_targets is None:
            return JSONResponse({"error": "還沒有材料庫，無法核對候選"}, status_code=400)
        try:
            selections = TypeAdapter(list[CandidateSelection]).validate_python(await request.json())
            targets = await run_in_threadpool(depth_targets)
            return JSONResponse([effective_candidates(selection, targets).model_dump(exclude_none=True) for selection in selections])
        except (ValueError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    return [Route("/api/zone-limits", limits, methods=["POST"]), Route("/api/zone-candidates", candidates, methods=["POST"]),
            symmetric_cut_route(lambda scheme, design: judged(scheme, design, False, True))]  # 切成左右一樣（#2174）


