"""分區方案的結果頁附表（#1092）：逐區表、原牆基準、改善多少。

「改善多少」只有一個基準：**同一套切法**、每一區換回原牆的那一場，用同一把尺（同一份評分設定、同一版物理）比。
同一套切法是因為牆上一切矩形，低頻網格就不同（#1088 量到小房 1568→1583 節點、低頻逐點差 3.3%～13.9%），
拿整面原牆那一場比，會把網格的差也算成改善。所以基準方案逐區沿用設計的代號與座標，只換材料。

每一區的原牆怎麼來（一條規則，畫面逐區寫出來）：

- 設計設定指了原方案（``original_scheme_id``）：照原方案在那一區的材料。原方案要有一區整個蓋住設計的這一區；
  原方案的切線劃過設計的一區就照實拒收，不猜要取哪一邊。
- 沒指：拆掉這一區加貼的層（貼在原牆上的構造，取它記的原牆）；沒有加貼層的區看不出原牆，兩邊一樣，畫面點名。

基準方案的代號＝設計代號＋「-orig-」＋基準內容雜湊前 8 碼：設計或原方案改了，代號跟著換，舊的基準結果不會被誤認。
原方案六面都是整面固定阻抗時，方案檔存成六個數字；這裡不自己把數字建成材料（固定阻抗只在已驗輸入出生，
見 ``report_io.solver_inputs``），而是把原方案的牆放進設計的擺位、走同一條驗證拿那六面材料，見 ``original_walls``。
這一支不在物理身分範圍裡：只組方案、讀結果、排版，不算物理。
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aosr.config.capabilities import CapabilityTable
from aosr.config.material_gradient import FIXED_TARGET_PREFIX
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.quality_targets import QualityTargets
from aosr.gui import reference_only
from aosr.gui.labels import LABELS, WALLS
from aosr.gui.result_summary import SummaryFigure, eliminated_text, low_frequency_worst
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.gui.material_names import original_wall_words, plain_words, registered_entry, zone_material_words
from aosr.gui.material_surfaces import HEAVY_CURTAIN_ID
from aosr.gui.problem_text import material_brief, measured_rows, plain_plan_message, rounded_number
from aosr.gui.zone_areas import zone_areas, zone_has_area
from aosr.gui.zone_design import MODE_WORDS, WHOLE_WALL_KEY, DesignSettings, ZoneDesign, effective_modes, mismatches
from aosr.gui.zone_result_corners import (
    CornerBaselineRefused, CornerZoneBaseline, corner_zone_baselines, laid_corner_zones, original_corner_surface,
    overlapping_corner_zones, whole_face_originals,
)
from aosr.geometry.shoebox import Room
from aosr.materials.construction_models import ConstantImpedance, MeasuredImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.materials.library import BASIS_LABELS, Basis, LibraryEntry, builtin_entries, catalog_stand_in, fixed_surface, impedance_basis
from aosr.physics.report_io import solver_inputs
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.report_plan import CornerName, PlanCornerMaterial, RoomPlan, corner_widths, plan_limits, plan_zone_text
from aosr.geometry.report_surfaces import RectangleZone, SurfaceZone, WholeWallZone
from aosr.geometry.zone_fill import wall_size_m
from aosr.reporting.compare import compare_results
from aosr.reporting.result import SchemeResult
from aosr.scoring.scheme import Scheme
from aosr.reporting.validation import SchemeValidationError, checked_inputs
from aosr.scoring.contract import QualityCategory
from aosr.scoring.ranking import category_identity
from aosr.scoring.ranking_models import CandidateStatus, ComparisonIdentity

BaselineSource = Literal["original_scheme", "unwrapped", "unchanged"]
Verdict = Literal["better", "worse", "same", "missing", "incomparable"]
SUFFIX = "-orig-"
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
# 分區座標兩軸的白話：軸向同 RectangleZone 的說明（地板與天花 u＝x、v＝y；x 牆 u＝y；y 牆 u＝x；牆的 v＝z）。
AXES = {"floor": ("長向", "寬向"), "ceiling": ("長向", "寬向"), "x0": ("寬向", "高度"), "xL": ("寬向", "高度"),
        "y0": ("長向", "高度"), "yL": ("長向", "高度")}
PLACE_NOTE = "位置從房間座標原點那個角量起：長向＝x、寬向＝y、高度＝z（公尺）。"
STATUS_WORDS = {CandidateStatus.RANKABLE: "可排名", CandidateStatus.ELIMINATED: "被淘汰",
                CandidateStatus.NOT_EVALUATED: "有類別還沒評", CandidateStatus.NOT_COMPARABLE: "跟另一份算到的類別或評分身分不同、不能同表",
                CandidateStatus.ILLEGAL: "不合法"}
TOTAL_LABEL = "總分"
IMPROVEMENT_NOTE = "代價越低越好；兩邊用同一份評分設定、同一版物理、同一套切法，差只來自每一區換了什麼。"


RIGID_BASELINE_WARNING = (
    "這一跑選了「貼在硬底上」，開跑時的設計設定又沒指原方案：結果頁找原牆是拆「貼在原牆上」的加貼層，"
    "這一跑交給搜尋的區拆不回去、會被當成沒動，改善算不進來。要算改善，存成方案後在那份方案的設計設定指原方案。")


class BaselineRefused(ValueError):
    """原牆鋪不上這一套切法；訊息是給人看的一句話。"""


@dataclass(frozen=True)
class BaselineZone:
    """一區：位置照設計，設計與基準各一個材料，以及基準材料從哪裡來。"""

    wall: str
    zone_id: str
    u_m: tuple[float, float]
    v_m: tuple[float, float]
    design: SurfaceMaterial
    baseline: SurfaceMaterial
    source: BaselineSource
    design_scattering: MaterialScattering | None = None
    baseline_scattering: MaterialScattering | None = None
    # 真的在房間殼上的面積：非長方形房間裁掉平面外那一截，整塊被裁掉是 0（Astra 補審第九批 #1140 r2-N1）。
    area_m2: float = 0.0
    area_known: bool = True


@dataclass(frozen=True)
class OriginalWalls:
    """原方案鋪原牆要用的：代號、房間尺寸、每一面牆的分區（六個數字的方案已換成整面一區），以及它每面牆填的散射係數。"""

    scheme_id: str
    room_m: Room
    zones: Mapping[str, tuple[SurfaceZone, ...]]
    scattering_by_wall: Mapping[str, float] | None = None
    # 原方案的平面（推牆、切角與斜牆材質）；長方體是 None。基準的斜牆照它換回去（Astra 補審第十二批 #1096 第 7 條）。
    plan: RoomPlan | None = None


def original_walls(original: Scheme, design: Scheme, *, capabilities: CapabilityTable,
                   directivity: DirectivityDefaults) -> OriginalWalls:
    """原方案每一面牆的分區；只拿牆，原方案自己的喇叭、座位、家具不帶進基準，也不拿來擋。

    六面固定阻抗存成六個數字的：把原方案的場景放進設計的擺位（基準就是用設計的擺位算），走計算同一條驗證、
    從唯一出生地拿六面材料；過不了就是原方案的牆本身鋪不上這一場。切角或推牆的房間照單一方案那一路放行（只拿六面材料，
    不在這裡算；修前一律擋成「只會算長方形」，六個數字又切了斜牆分區的方案 03、04 都推不出原牆，#2063 R1 第 6 項）。
    """
    if original.scene.room_m != design.scene.room_m:
        raise BaselineRefused(f"原方案「{original.scheme_id}」的房間尺寸跟設計不同，原牆鋪不上去")
    zones = original.scene.surface_zones_by_wall
    if zones is not None:
        return OriginalWalls(original.scheme_id, original.scene.room_m, dict(zones), original.scene.scattering_by_wall,
                             original.scene.plan)
    try:
        placed = Scheme.model_validate(design.model_copy(update={"scene": original.scene}).model_dump())
        _, documents = checked_inputs(placed, capabilities=capabilities, directivity=directivity, allow_plan=True)
    except (SchemeValidationError, ValueError) as exc:
        raise BaselineRefused(f"原方案「{original.scheme_id}」的牆放進設計的擺位過不了檢查：{exc}") from exc
    _, inputs = next(iter(documents.values()))
    return OriginalWalls(original.scheme_id, original.scene.room_m, {
        wall.wall_name(): (WholeWallZone(area="whole_wall", material=material),)
        for wall, material in solver_inputs(inputs).materials_by_wall.items()}, original.scene.scattering_by_wall,
        original.scene.plan)


@dataclass(frozen=True)
class BaselineCorner:
    """切角房一面有切到的斜牆：設計與基準的材料、真的面積、地板上兩端（房間座標，公尺）與高度；施工清單照它列
    （逐塊審主線第四步 Astra 高 4a-01：修前斜牆改了，結果頁總覽寫「沒有貼東西」、3D 與 CSV 也沒有它）。"""

    corner: str
    design: SurfaceMaterial
    baseline: SurfaceMaterial | None
    area_m2: float
    ends_m: tuple[tuple[float, float], tuple[float, float]]
    height_m: float
    design_scattering: MaterialScattering | None = None
    baseline_scattering: MaterialScattering | None = None
    # 斜牆分區（#2026 第三棒）的一區：區代號、斜牆座標（u 從前牆或後牆那一端量起、v 是離地高度）；整面一種材質的斜牆是 None。
    zone_id: str | None = None
    u_m: tuple[float, float] | None = None
    v_m: tuple[float, float] | None = None


@dataclass(frozen=True)
class Baseline:
    scheme: Scheme
    zones: tuple[BaselineZone, ...]
    original_scheme_id: str | None
    wall_scattering_changed: bool = False
    # 切角房的斜牆（材料或散射）跟基準不同（Astra 補審第十二批 #1096 第 7 條）。
    corner_changed: bool = False
    corners: tuple[BaselineCorner, ...] = ()

    @property
    def changed(self) -> bool:
        """材料或散射係數（逐區、那面牆填的、或切角房的斜牆）有任何一處不同就算動過（#1400）。"""
        return self.wall_scattering_changed or self.corner_changed or any(
            zone.design != zone.baseline or zone.design_scattering != zone.baseline_scattering for zone in self.zones)


def is_zoned(scheme: Scheme) -> bool:
    """有任何一面牆切了矩形（或切了分區的斜牆，#2026 第三棒）才是分區方案；只有整面一區的方案不出這一節。"""
    plan = scheme.scene.plan
    return bool(plan is not None and plan.corner_zones) or any(
        isinstance(zone, RectangleZone) for zones in (scheme.scene.surface_zones_by_wall or {}).values() for zone in zones)


def _box(zone: SurfaceZone, size: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
    return (zone.u_m, zone.v_m) if isinstance(zone, RectangleZone) else ((0.0, size[0]), (0.0, size[1]))


def _zone_name(zone_id: str) -> str:
    return "整面" if zone_id == WHOLE_WALL_KEY else zone_id


def original_material(original: OriginalWalls, wall: str, zone_id: str,
                       box: tuple[tuple[float, float], tuple[float, float]]) -> SurfaceMaterial:
    """原方案在這一區的材料：要有一區整個蓋住它（邊照原值精確比，不加容差）；劃過兩區就拒收。"""
    return original_zone(original, wall, zone_id, box).material


def original_zone(original: OriginalWalls, wall: str, zone_id: str,
                  box: tuple[tuple[float, float], tuple[float, float]]) -> SurfaceZone:
    """原方案整個蓋住這一區的那一區（材料與它帶的散射係數一起取）；規則同 :func:`original_material`。
    斜牆分區（#2026 第三棒）照原方案那一角（:func:`_original_corner_zone`）。"""
    if wall in CORNERS:
        return _original_corner_zone(original, wall, zone_id, box)
    zones = original.zones.get(wall)
    if zones is None:
        raise BaselineRefused(f"原方案「{original.scheme_id}」沒有{WALLS[wall]}，原牆鋪不上去")
    size = wall_size_m(original.room_m, wall)
    (u0, u1), (v0, v1) = box
    for zone in zones:
        (a0, a1), (b0, b1) = _box(zone, size)
        if a0 <= u0 and u1 <= a1 and b0 <= v0 and v1 <= b1:
            return zone
    raise BaselineRefused(f"原方案「{original.scheme_id}」在{WALLS[wall]}的切線劃過設計的「{_zone_name(zone_id)}」"
                          "這一區，原牆鋪不上去；把設計這一區沿原方案的切線切開，或改設計設定指的原方案")


def _original_corner_zone(original: OriginalWalls, corner: str, zone_id: str,
                          box: tuple[tuple[float, float], tuple[float, float]]) -> SurfaceZone:
    """原方案在這一面斜牆蓋住這一區的材料與散射（整面一種或跟著側牆的，當成整面一區交回）。"""
    plan = original.plan
    width = corner_widths(plan, original.room_m).get(corner) if plan is not None else None
    if plan is None or width is None:
        raise BaselineRefused(f"原方案「{original.scheme_id}」沒有{CORNER_WORDS[corner]}，原牆鋪不上去")
    filled = _filled_corners(plan, original.room_m, original.zones, plan.corner_materials)
    try:
        material, scattering = original_corner_surface(plan, corner, zone_id, box, (width, original.room_m.Lz), filled,
                                                       original.scheme_id)
    except CornerBaselineRefused as exc:
        raise BaselineRefused(str(exc)) from exc
    return WholeWallZone(area="whole_wall", material=material, scattering=scattering)


def overlapping_zones(original: OriginalWalls, wall: str,
                      box: tuple[tuple[float, float], tuple[float, float]]) -> tuple[SurfaceZone, ...]:
    """原方案在這一面跟這一區有重疊面積的每一區（照原方案的先後；邊相接不算）。斜牆照原方案那一角
    （:func:`~aosr.gui.zone_result_corners.overlapping_corner_zones`）。"""
    if wall in CORNERS:
        plan = original.plan
        filled = None if plan is None else _filled_corners(plan, original.room_m, original.zones, plan.corner_materials)
        return overlapping_corner_zones(plan, original.room_m, wall, box, filled)
    size = wall_size_m(original.room_m, wall)
    (u0, u1), (v0, v1) = box
    found = []
    for zone in original.zones.get(wall, ()):
        (a0, a1), (b0, b1) = _box(zone, size)
        if min(u1, a1) > max(u0, a0) and min(v1, b1) > max(v0, b0):
            found.append(zone)
    return tuple(found)


def plan_shape(plan: RoomPlan | None) -> dict[str, object] | None:
    """平面的形狀（推牆、切角；不含斜牆材質）；沒推沒切的平面跟長方體同一個形狀。"""
    if plan is None:
        return None
    sides = (plan.left.front_inset_m, plan.left.back_inset_m, plan.right.front_inset_m, plan.right.back_inset_m)
    cuts = tuple(value for corner in (plan.front_left, plan.front_right, plan.back_left, plan.back_right)
                 for value in (corner.along_end_m, corner.along_side_m))
    if not any((*sides, *cuts)):
        return None
    # 斜牆分區（#2026 第三棒）的材料也不算形狀：斜牆整面給材質或切了分區，平面一樣就是同一個形狀。
    return plan.model_dump(mode="json", exclude={"corner_materials", "corner_zones"})


def _filled_corners(plan: RoomPlan, room: Room, zones_by_wall: Mapping[str, Sequence[SurfaceZone]],
                    given: Mapping[CornerName, PlanCornerMaterial] | None) -> dict[CornerName, PlanCornerMaterial]:
    """有切到的每一面斜牆實際用的材質：自己給了就是它；沒給的跟它那一側的側牆（整面一區）同一種材料與那一區帶的散射。

    原方案常常沒給（斜牆跟側牆走），設計的側牆一分區網頁就把斜牆寫死；基準要補成原方案側牆那一種，不然分了區的側牆旁
    斜牆沒材質、基準鋪不上去，比「動過沒」也會把寫死成同一種的斜牆當成動過（審查）。側牆分了區就不補；整面一區的實測表也照補
    （#1446 第 1 條）。"""
    found: dict[CornerName, PlanCornerMaterial] = dict(given or {})
    frame = plan.frame(room)
    cut = {edge.wall for edge in plan.plan_walls(room).edges(plan_limits())} & set(CORNERS)
    # 切了分區的斜牆（#2026 第三棒）每一區自己有材料，不跟側牆補。
    for corner in sorted(cut - set(found) - set(plan.corner_zones or {})):
        zones = tuple(zones_by_wall.get(frame.box_wall(corner), ()))
        if len(zones) == 1 and isinstance(zones[0], WholeWallZone):
            try:
                found[cast(CornerName, corner)] = PlanCornerMaterial(material=zones[0].material,
                                                                     scattering=zones[0].scattering)
            except ValidationError:
                continue
    return found


def _bare(material: SurfaceMaterial) -> SurfaceMaterial:
    return material.wall if isinstance(material, MountedOnWall) else material


def _swapped_corner(design: Scheme, corner: str, item: PlanCornerMaterial,
                    settings: DesignSettings | None) -> PlanCornerMaterial | None:
    """寫死的斜牆就是它那一側側牆（整面一區）換過的背牆時，換回設計設定記的換之前那一面（審查：第三階段把斜牆寫死成
    當下側牆的材料，背牆換過就寫成新的那一面，基準跟著拿新的、算成沒動）。對不上就 None，照舊拆。"""
    plan = design.scene.plan
    if (settings is None or plan is None
            or (settings.picked_corners is not None and corner in settings.picked_corners)):
        return None
    side = plan.frame(design.scene.room_m).box_wall(corner)
    zones = tuple((design.scene.surface_zones_by_wall or {}).get(side, ()))
    backing = settings.zones.get(side, {}).get(WHOLE_WALL_KEY)
    if (len(zones) != 1 or not isinstance(zones[0], WholeWallZone) or backing is None or backing.backing_wall is None
            or _bare(item.material) != _bare(zones[0].material)):
        return None
    try:
        return PlanCornerMaterial(material=backing.backing_wall, scattering=backing.backing_scattering)
    except ValidationError as error:  # 換之前那一面當不了斜牆材料：基準鋪不上去，講清楚、不讓結果頁壞掉
        raise BaselineRefused(f"斜牆跟著它那一側的側牆換回背後換之前那一面，可是那一面當不了斜牆材料（{error.errors()[0]['msg']}）；"
                              "要算這一份，請在設計設定指原方案") from error


def _baseline_corners(design: Scheme, original: OriginalWalls | None,
                      settings: DesignSettings | None = None) -> dict[CornerName, PlanCornerMaterial] | None:
    """基準斜牆：指原方案就照原方案；沒指時只保留設計設定明確自選的角，其餘跟側牆換回背牆或拆層。"""
    plan = design.scene.plan
    if original is not None:
        if plan_shape(original.plan) != plan_shape(plan):
            raise BaselineRefused(f"原方案「{original.scheme_id}」的平面（推牆、切角）跟設計不同，斜牆對不上，原牆鋪不上去")
        if original.plan is None:
            return None
        filled = _filled_corners(original.plan, original.room_m, original.zones, original.plan.corner_materials)
        try:  # 原方案分了區、設計沒分區的那幾面（#2063 R1 第 3 項）
            return {**filled, **whole_face_originals(original.plan, original.room_m, plan, original.scheme_id)}
        except CornerBaselineRefused as exc:
            raise BaselineRefused(str(exc)) from exc
    if plan is None or plan.corner_materials is None:
        return None
    picked = settings.picked_corners if settings is not None and settings.picked_corners is not None else ()
    return {name: item if name in picked else _swapped_corner(design, name, item, settings)
            or (PlanCornerMaterial(material=item.material.wall) if isinstance(item.material, MountedOnWall) else item)
            for name, item in plan.corner_materials.items()}


def _baseline_scheme(design: Scheme, zones: dict[str, tuple[SurfaceZone, ...]],
                     scattering_by_wall: Mapping[str, float] | None,
                     corners: Mapping[CornerName, PlanCornerMaterial] | None,
                     corner_rows: tuple[CornerZoneBaseline, ...] = ()) -> Scheme:
    plan = design.scene.plan
    if plan is not None:
        laid = laid_corner_zones(corner_rows, plan)
        # 切了分區的斜牆照分區換回原牆，不再另給整面材質（兩者只能有一個）。
        kept = None if corners is None else {name: item for name, item in corners.items() if name not in (laid or {})}
        plan = plan.model_copy(update={"corner_materials": kept, "corner_zones": laid})
        refused = plan_zone_text(plan, design.scene.room_m, zones)
        if refused is not None:
            raise BaselineRefused(f"原牆基準的斜牆鋪不上去：{plain_plan_message(refused)}")
    scene = design.scene.model_copy(update={"surface_zones_by_wall": zones, "impedance_pa_s_per_m_by_wall": None,
                                            "scattering_by_wall": scattering_by_wall, "plan": plan})
    body = Scheme.model_validate(design.model_copy(update={"scene": scene}).model_dump()).model_dump(mode="json")
    body.pop("scheme_id")
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:8]
    prefix = design.scheme_id[:180] if SAFE.fullmatch(design.scheme_id) else "scheme"
    return Scheme.model_validate({**body, "scheme_id": f"{prefix}{SUFFIX}{digest}"})


def derive_baseline(design: Scheme, original: OriginalWalls | None = None, *, settings: DesignSettings | None = None) -> Baseline:
    """同一套切法、每一區換回原牆的基準方案；鋪不上就丟 BaselineRefused。設計要有分區清單（切了矩形的方案一定有）。

    原牆的先後跟分區編輯器一樣（``zone_modes`` #1330）：指了原方案照原方案；沒指時背後換過的區照設計設定記的換之前那一面
    （``settings`` 那一區的 ``backing_wall``，Astra 補審第十二批 #1141 r2-A：修前拆加貼層拿到的是新換上的背牆）；
    再來才拆加貼層、或當成沒動。"""
    if design.scene.surface_zones_by_wall is None:
        raise BaselineRefused("這一份方案沒有分區，沒有逐區的原牆可推")
    if original is not None and original.room_m != design.scene.room_m:
        raise BaselineRefused(f"原方案「{original.scheme_id}」的房間尺寸跟設計不同，原牆鋪不上去")
    rows: list[BaselineZone] = []
    laid_by_wall: dict[str, tuple[SurfaceZone, ...]] = {}
    areas = zone_areas(design)
    for wall, zones in design.scene.surface_zones_by_wall.items():
        size = wall_size_m(design.scene.room_m, wall)
        laid: list[SurfaceZone] = []
        for zone in zones:
            zone_id = zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY
            box = _box(zone, size)
            material: SurfaceMaterial
            source: BaselineSource
            # 散射係數跟著放回去的那一份走（#1400）：原方案那一區帶的、拆下來的原牆照設計設定記的貼上去之前那一份
            # （沒記不帶，照牆或預設值；Astra 補審 #1109 r2-N2）、沒動的照舊。
            scattering = zone.scattering
            backing = settings.zones.get(wall, {}).get(zone_id) if settings is not None else None
            # 整塊在房間殼外的區（已確認面積 0）不跟原方案比：那一截不存在，鋪不上原牆也不擋整份基準（5-09）；算不出時照舊比。
            if original is not None and zone_has_area(areas, wall, zone_id):
                found = original_zone(original, wall, zone_id, box)
                material, scattering, source = found.material, found.scattering, "original_scheme"
            elif backing is not None and backing.backing_wall is not None:
                material, scattering, source = backing.backing_wall, backing.backing_scattering, "unwrapped"
            elif isinstance(zone.material, MountedOnWall):
                material, source = zone.material.wall, "unwrapped"
                scattering = backing.mounted_wall_scattering if backing is not None else None
            else:
                material, source = zone.material, "unchanged"
                if backing is not None and backing.kept_wall:
                    # 層跟原牆一樣、只換了散射（逐塊審主線第五步 agy 5B-02）：原牆基準照記的原牆自己那一份（沒記就是沒帶，複審 H2）。
                    scattering = backing.mounted_wall_scattering
            laid.append(zone.model_copy(update={"material": material, "scattering": scattering}))
            rows.append(BaselineZone(wall, zone_id, box[0], box[1], zone.material, material, source,
                                     zone.scattering, scattering, areas.get((wall, zone_id), 0.0), areas.known))
        laid_by_wall[wall] = tuple(laid)
    # 指了原方案，每一區都換回原方案那一區，那面牆填的散射係數也跟原方案走；沒指就是設計自己的牆。
    walls = design.scene.scattering_by_wall if original is None else original.scattering_by_wall
    # 切角房的斜牆也換回原牆（Astra 補審第十二批 #1096 第 7 條）：材料或散射不同就算動過。
    corners = _baseline_corners(design, original, settings)
    plan, room = design.scene.plan, design.scene.room_m
    built: tuple[BaselineCorner, ...] = ()
    corner_changed = False
    zoned = _corner_zone_rows(design, original, settings)
    if plan is not None:
        designed = _filled_corners(plan, room, design.scene.surface_zones_by_wall, plan.corner_materials)
        based = _filled_corners(plan, room, laid_by_wall, corners)
        corner_changed = designed != based or any(
            row.design != row.baseline or row.design_scattering != row.baseline_scattering for row in zoned)
        built = _corner_rows(plan, room, designed, based) + tuple(
            BaselineCorner(row.corner, row.design, row.baseline, row.area_m2, row.ends_m, room.Lz, row.design_scattering,
                           row.baseline_scattering, row.zone_id, row.u_m, row.v_m) for row in zoned)
    return Baseline(_baseline_scheme(design, laid_by_wall, walls, corners, zoned), tuple(rows),
                    original.scheme_id if original is not None else None,
                    dict(walls or {}) != dict(design.scene.scattering_by_wall or {}),
                    corner_changed, built)


def _corner_zone_rows(design: Scheme, original: OriginalWalls | None,
                      settings: DesignSettings | None) -> tuple[CornerZoneBaseline, ...]:
    """斜牆分區每一區的基準（#2026 第三棒）；原方案的斜牆鋪不上就照六面的說法拒收。"""
    try:
        if original is None:
            return corner_zone_baselines(design, settings)
        filled = (None if original.plan is None else
                  _filled_corners(original.plan, original.room_m, original.zones, original.plan.corner_materials))
        return corner_zone_baselines(design, settings, original_plan=original.plan, original_filled=filled,
                                     original_id=original.scheme_id)
    except CornerBaselineRefused as exc:
        raise BaselineRefused(str(exc)) from exc


def _corner_rows(plan: RoomPlan, room: Room, designed: Mapping[CornerName, PlanCornerMaterial],
                 based: Mapping[CornerName, PlanCornerMaterial]) -> tuple[BaselineCorner, ...]:
    """有切到、自己給了材質的每一面斜牆（照平面一圈的先後）：面積＝斜邊長乘房高，兩端換回房間座標。
    沒自己給的斜牆跟著側牆走，面積已算進那一面整面一區（``zone_areas``），這裡再列就算兩次（複審 H1）。"""
    frame = plan.frame(room)
    own = set(plan.corner_materials or {})
    found = []
    for edge in plan.plan_walls(room).edges(plan_limits()):
        item = designed.get(edge.wall) if edge.wall in own else None
        if item is None:
            continue
        base = based.get(cast(CornerName, edge.wall))
        found.append(BaselineCorner(edge.wall, item.material, None if base is None else base.material,
                                    edge.length_m() * room.Lz, (frame.to_room(edge.start), frame.to_room(edge.end)),
                                    room.Lz, item.scattering, None if base is None else base.scattering))
    return tuple(found)


def finished_products(library: Sequence[LibraryEntry]) -> tuple[LibraryEntry, ...]:
    """材料庫裡換上去才有的那幾筆（#2260）：型錄表面（磚牆、混凝土、一般硬牆面…，``catalog_stand_in``）不算，它們是原有牆面：
    開新房間的預設牆、01 選的原牆就是它們，搜尋也選不到（``zone_targets.catalog_refusal``，不分內建或自建）；在 03 換上去的
    另有選料紀錄（:func:`_picked`），``replaced_unseen`` 照紀錄點名，不靠這一份。看的是材料本身，不看是不是內建那一筆的代號：
    使用者材料庫有同一面牆的異名副本時，內建原牆照樣不算換上去的。"""
    return tuple(entry for entry in library if not catalog_stand_in(fixed_surface(entry)))


def _picked(setting: ZoneDesign | None, behind: SurfaceMaterial, library: Sequence[LibraryEntry]) -> str | None:
    """設計設定記著這一塊是在 03 選上去的哪一筆（代號）；沒有紀錄回 None。門窗面板掛上的厚窗簾走另一個網址
    （``/api/zone-opening/treat``），只記在門窗那一格、沒有 ``replaced_entry``；那一塊現在真的是窗簾才算，拿掉或換掉了的不算。"""
    if setting is None:
        return None
    recorded = setting.replaced_entry or setting.picked_entry
    if recorded is None and setting.opening is not None and setting.opening.treatment.kind == "heavy_curtain" and any(
            entry.id == HEAVY_CURTAIN_ID and fixed_surface(entry) == behind for entry in library):
        return HEAVY_CURTAIN_ID
    return recorded


def replaced_unseen(scheme: Scheme, settings: DesignSettings | None, library: Sequence[LibraryEntry]) -> tuple[str, ...]:
    """沒指原方案時結果頁會當成沒動、其實是整個換成材料庫材料的區（#1128）：設計設定記著那一塊是選上去的；沒有紀錄的，材料逐位等於
    材料庫的一筆成品（:func:`finished_products`，看起來是從材料庫選上去的，不是方案原本的牆）。固定區是使用者選的；交給搜尋的區是搜尋整塊
    換成固定材料候選（存成的方案那一區直接放那份材料）；保留原牆的區不算，除非設計設定記著那一塊是選上去的（哪一種做法都可以帶）。

    貼著一層的區（#2260）看貼層背後那一塊，不管哪一種做法：記著是選上去的、或它是成品，拆掉貼層拿到的就不是原牆。原有牆面
    （一般硬牆面、磚牆…）又沒有紀錄的就是原牆，不算；貼著、開跑前拆成裸面、本來就裸著都同一個答案。房間裡沒有牆面的區貼著的不算。

    斜牆切了分區的每一區同一套。每一區一句「左牆 z1「材料名」」；指了原方案是空的；六面是六個數字時只看斜牆。只看方案與設計設定，
    不算物理。"""
    if settings is not None and settings.original_scheme_id is not None:
        return ()
    modes, names = effective_modes(settings, scheme), wall_words(scheme) | CORNER_WORDS
    found: list[str] = []
    try:
        rows = () if scheme.scene.surface_zones_by_wall is None else derive_baseline(scheme, settings=settings).zones
    except BaselineRefused:  # 基準推不出來：結果頁自己講原因，這一句不點名（不讓第三階段頁跟著壞掉）
        return ()
    # 基準那一塊（貼著一層的是貼層背後那一塊）就是找得到的原牆；記著換之前那一面的，下面照紀錄略過。
    looked = [(row.wall, row.zone_id, row.design, row.baseline) for row in rows
              if not isinstance(row.design, MountedOnWall) or row.area_m2 > 0.0 or not row.area_known]
    looked += [(row.corner, row.zone_id, row.design, row.baseline) for row in corner_zone_baselines(scheme, settings)]
    products = finished_products(library)
    for wall, zone_id, design, behind in looked:
        setting = settings.zones.get(wall, {}).get(zone_id) if settings is not None else None
        lined = isinstance(design, MountedOnWall)
        recorded = _picked(setting, behind, library)
        kept = modes.get(wall, {}).get(zone_id) == "keep_original" and recorded is None and not lined
        if kept or (setting is not None and setting.backing_wall is not None):
            continue
        entry = (next((item for item in library if item.id == recorded), None) if recorded is not None
                 else registered_entry(behind, products))
        label = entry.label if entry is not None else recorded
        if label is not None:
            found.append(f"{names.get(wall, wall)} {_zone_name(zone_id)}「{label}」")
    return tuple(found)


def replaced_unseen_text(zones: Sequence[str]) -> str:
    """:func:`replaced_unseen` 那幾區的一句提醒（第三階段頁）：結果頁會當成沒動、怎麼補。"""
    return (f"設計設定沒有指原方案：{'、'.join(zones)} 跟材料庫的材料逐位相同（看起來是整個換上去的，不是貼在原牆上的層），結果頁找不到這幾區"
            "原本的牆，會當成沒動、改善算不進來。要算進來，到方案輸入頁替這一份（搜尋存成的方案也一樣）在設計設定指原方案"
            "（這間房還沒換材料的那一份），結果頁就會照它推原牆基準。")


def replaced_unseen_note(zones: Sequence[str]) -> str:
    """結果頁那一句（接在「沒有加貼層的區當成沒動」那條通則後面，點名這一份是哪幾區）。"""
    return (f"這一份照上面那條當成沒動的有：{'、'.join(zones)}——跟材料庫的材料逐位相同（看起來是整個換上去的），改善沒算進來；"
            "在方案輸入頁替這一份的設計設定指原方案（這間房還沒換材料的那一份）就算得進來。")


def _planned_fixed(planned: Mapping[str, Sequence[str]] | None) -> dict[tuple[str, str], tuple[str, ...]] | None:
    """開跑計畫的准用目標（``SearchPlan.allowed``：面片代號 → 目標）裡的固定材料，照（牆, 區）排好；沒給計畫是 None。"""
    if planned is None:
        return None
    found: dict[tuple[str, str], tuple[str, ...]] = {}
    for surface, targets in planned.items():
        wall, separator, zone = surface.partition("@")
        found[(wall, zone if separator else WHOLE_WALL_KEY)] = tuple(
            target.removeprefix(FIXED_TARGET_PREFIX) for target in targets if target.startswith(FIXED_TARGET_PREFIX))
    return found


def candidate_unseen(scheme: Scheme, settings: DesignSettings | None, library: Sequence[LibraryEntry], *,
                     planned: Mapping[str, Sequence[str]] | None = None) -> tuple[str, ...]:
    """沒指原方案時，交給搜尋、准用清單裡有材料庫固定材料（整塊取代那一區的牆，開跑計畫轉成 ``fixed:<代號>`` 的那幾個）
    的區：搜尋選上它，存成的方案那一區就是那份材料本身，結果頁找不到原牆、當成沒動（Astra 補審第十二批 #1141 r1-1：
    修前提醒只看方案現在的材料，開跑前那一區還是原牆，一句都沒講）。每一區一句「左牆 z1（准用「材料名」）」。

    給了開跑計畫（``planned``）就照計畫實際會跑的固定目標（被家族涵蓋、放不進上限的已經拿掉），沒給才照設計設定的清單。
    不點名的（審查）：設計設定記了換之前那一面（``backing_wall``，基準照它推得回來）、固定材料就是那一區現在的牆
    （換上去也沒動）。指了原方案、沒有設計設定、方案沒有分區（結果頁本來就沒有逐區表）都是空的。只看方案與設計設定，不算物理。"""
    zones_by_wall = scheme.scene.surface_zones_by_wall
    if settings is None or settings.original_scheme_id is not None or zones_by_wall is None:
        return ()
    entries = {entry.id: entry for entry in library if fixed_surface(entry) is not None}
    current = {(wall, zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY): _bare(zone.material)
               for wall, zones in zones_by_wall.items() for zone in zones}
    plan = scheme.scene.plan
    # 斜牆分區（#2026 第三棒）也是區：現在的牆照那一區，名字叫「左前斜牆」，不露角名。
    current |= {(str(corner), cell.id): _bare(cell.material)
                for corner, cells in ((plan.corner_zones if plan is not None else None) or {}).items() for cell in cells}
    fixed_by_zone, names = _planned_fixed(planned), wall_words(scheme) | CORNER_WORDS
    found: list[str] = []
    for wall, zones in effective_modes(settings, scheme).items():
        for zone, mode in zones.items():
            design = settings.zones.get(wall, {}).get(zone)
            if mode != "search" or design is None or design.backing_wall is not None:
                continue
            listed = design.allowed or () if fixed_by_zone is None else fixed_by_zone.get((wall, zone), ())
            labels = [entries[item].label for item in listed
                      if item in entries and fixed_surface(entries[item]) != current.get((wall, zone))]
            if labels:
                found.append(f"{names.get(wall, wall)} {_zone_name(zone)}（准用{'、'.join(f'「{label}」' for label in labels)}）")
    return tuple(found)


def candidate_unseen_text(zones: Sequence[str]) -> str:
    """:func:`candidate_unseen` 那幾區的一句提醒（第三階段頁，開跑前）。"""
    return (f"設計設定沒有指原方案：{'、'.join(zones)} 交給搜尋、准用清單有整塊換上去的固定材料。搜尋選上它，存成的方案那一區"
            "就是那份材料本身，結果頁找不到這幾區原本的牆，會當成沒動，改善與施工清單都算不進來。要算進來，開跑前到方案輸入頁"
            "替這一份在設計設定指原方案（這間房還沒換材料的那一份）。")


def baseline_warning(scheme: Scheme, settings: DesignSettings | None, *, rigid: bool,
                     library: Sequence[LibraryEntry], planned: Mapping[str, Sequence[str]] | None = None) -> str | None:
    """第三階段頁先講的那一句（#1128；預覽與這一跑的細節共用）：沒指原方案時結果頁會把哪些區當成沒動。
    選了「貼在硬底上」是交給搜尋的區（:data:`RIGID_BASELINE_WARNING`），固定成材料庫材料的區見 :func:`replaced_unseen`，准用清單有固定材料、可能被整塊換掉的搜尋區見 :func:`candidate_unseen`；
    指了原方案、或兩樣都沒有就是 None。"""
    if settings is not None and settings.original_scheme_id is not None:
        return None
    zones, candidates = replaced_unseen(scheme, settings, library), candidate_unseen(scheme, settings, library, planned=planned)
    texts = [*((RIGID_BASELINE_WARNING,) if rigid else ()), *((replaced_unseen_text(zones),) if zones else ()),
             *((candidate_unseen_text(candidates),) if candidates else ())]
    return "".join(texts) or None


class MaterialTag(BaseModel):
    """材料旁邊的標語（同材料頁「阻抗怎麼得到」那一條，``library.impedance_basis``）：代號、短字、滑過去看的整句。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    code: Basis
    text: str
    title: str


class MaterialFacts(BaseModel):
    """一格材料名字底下要看得到的（#1082 段 2-9）：標語、出處與網址、實測表自己帶的量測出處與條件、
    實測表的範圍一句與逐列數字（頁面收在自己那一層、預設收起來）。沒有的格是空的。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    tags: tuple[MaterialTag, ...] = ()
    source: str = ""
    links: tuple[str, ...] = ()
    conditions: str = ""
    table: str = ""
    table_rows: tuple[str, ...] = ()


def _tag(code: Basis, note: str = "") -> MaterialTag:
    words = BASIS_LABELS[code]
    return MaterialTag(code=code, text=words.split("，", 1)[0], title=words + note)


UNMATCHED_TABLE_NOTE = "（材料庫裡對不到這一張表，看不出虛部是量到的還是缺的）"


def material_facts(material: SurfaceMaterial, library: Sequence[LibraryEntry]) -> MaterialFacts:
    """標語照材料頁「阻抗怎麼得到」同一條規則（``library.impedance_basis``）：多層構造（含貼在原牆上、搜尋貼上去的）＝模擬；
    固定阻抗＝近似；實測表＝實測，沒有虛部（材料庫那一筆缺虛部、轉物理時寫 0）再加「近似」——材料頁那一格只寫近似，
    這裡兩個都標：看得出是實測表、也看得出是近似。缺不缺虛部只有材料庫那一筆知道：對不到（改了或刪了）只標實測、
    滑過去講看不出來，不猜。出處與網址也只住在材料庫那一筆；實測表自己帶的量測出處與條件與逐列數字照方案裡那一份。"""
    entry = registered_entry(material, library)
    table = (material if isinstance(material, MeasuredImpedance)
             else material.wall if isinstance(material, MountedOnWall) and isinstance(material.wall, MeasuredImpedance)
             else None)
    if isinstance(material, MeasuredImpedance):
        tags = ((_tag("measured"), *((_tag("approximate"),) if impedance_basis(entry) == "approximate" else ()))
                if entry is not None else (_tag("measured", UNMATCHED_TABLE_NOTE),))
    elif isinstance(material, ConstantImpedance):
        tags = (_tag("approximate"),)
    else:
        tags = (_tag("simulated"),)
    return MaterialFacts(
        tags=tags, source="" if entry is None else entry.source, links=() if entry is None else entry.links,
        conditions="" if table is None else table.source_and_conditions,
        table="" if table is None else table.coverage_text(),
        table_rows=() if table is None else measured_rows(table, rounded_number))


class ZoneRow(BaseModel):
    """逐區表一列；字都排好了，頁面只照印。

    ``design``／``baseline`` 是給人看的名字（材料庫的顯示名，對不到就依層的參數組名、照實標出來）；
    ``design_detail``／``baseline_detail`` 是收位後的工程參數，頁面收在可展開的細節裡（空字串就不出細節；
    實測表只寫範圍與列數，逐列數字在 ``*_facts.table_rows``）；``*_facts`` 是名字底下的標語與出處（#1082 段 2-9）。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    wall: str
    zone: str
    place: str
    size: str
    area: str
    mode: str
    design: str
    design_detail: str
    # 白話一句（#1134）：貼在原牆上的一層吸音材講成「玻璃棉 10 公分厚，離牆 2 公分」；空字串就照 design。
    design_plain: str = ""
    baseline: str
    baseline_detail: str
    baseline_source: str
    changed: bool
    design_facts: MaterialFacts = MaterialFacts()
    baseline_facts: MaterialFacts = MaterialFacts()


def _source_text(zone: BaselineZone, original: str | None) -> str:
    if zone.design == zone.baseline:
        if zone.design_scattering != zone.baseline_scattering:
            return "材料一樣、散射不一樣"
        return ("兩邊一樣：原方案這一區就是這個材料" if zone.source == "original_scheme"
                else "兩邊一樣：這一區沒有加貼的層，當成沒動")
    return {"original_scheme": f"照原方案「{original}」那一區", "unwrapped": "拆掉這一區加貼的層",
            "unchanged": ""}[zone.source]


def zone_rows(baseline: Baseline, settings: DesignSettings | None, scheme: Scheme, *,
              baseline_known: bool = True, library: Sequence[LibraryEntry] | None = None) -> tuple[ZoneRow, ...]:
    """逐區表：位置、尺寸、面積、做法、設計的材料、原牆基準的材料與它怎麼來。

    ``baseline_known`` 是假（原牆推不出來）時，基準兩欄印「—」，不拿別的規則補上去。
    兩邊一樣的區，基準材料印「同左」，免得同一段長字印兩次。
    材料先寫名字（``library`` 給名字用，沒給就只比內建材料），數字一律收位；「原牆」只寫在確定是原牆的地方：
    基準欄、做法是保留原牆的區、貼在原牆上的構造記的那面牆。
    """
    names = builtin_entries() if library is None else tuple(library)
    # 牆名跟著方案走（#1134）：定得出前牆時叫前後左右。
    walls = wall_words(scheme)
    modes = effective_modes(settings, scheme) if settings is None or not mismatches(settings, scheme) else {}
    rows = []
    for zone in baseline.zones:
        (u0, u1), (v0, v1) = zone.u_m, zone.v_m
        first, second = AXES[zone.wall]
        mode = modes.get(zone.wall, {}).get(zone.zone_id)
        changed = baseline_known and (zone.design != zone.baseline or zone.design_scattering != zone.baseline_scattering)
        rows.append(ZoneRow(
            wall=walls[zone.wall], zone=_zone_name(zone.zone_id),
            place=f"{first} {u0:.2f}–{u1:.2f}、{second} {v0:.2f}–{v1:.2f}",
            size=f"{u1 - u0:.2f} × {v1 - v0:.2f} m", area=f"{zone.area_m2:.2f} m²" if zone.area_known else "面積算不出來",
            mode=MODE_WORDS[mode] if mode is not None else "—",
            design=(original_wall_words(zone.design, names) if mode == "keep_original"
                    else zone_material_words(zone.design, names)),
            design_detail=material_brief(zone.design, rounded_number),
            design_plain="" if mode == "keep_original" else plain_words(zone.design, names),
            baseline=("—" if not baseline_known else original_wall_words(zone.baseline, names) if changed
                      else "同左"),
            baseline_detail=material_brief(zone.baseline, rounded_number) if changed else "",
            baseline_source=_source_text(zone, baseline.original_scheme_id) if baseline_known else "—",
            changed=changed, design_facts=material_facts(zone.design, names),
            baseline_facts=material_facts(zone.baseline, names) if changed else MaterialFacts()))
    return (*rows, *_corner_zone_table(baseline, modes, names, baseline_known=baseline_known))


def _corner_source_text(corner: BaselineCorner, original: str | None) -> str:
    """斜牆一區的基準從哪裡來（同六面的 :func:`_source_text` 說法）。"""
    if corner.design == corner.baseline:
        if corner.design_scattering != corner.baseline_scattering:
            return "材料一樣、散射不一樣"
        return "兩邊一樣：原方案這一區就是這個材料" if original is not None else "兩邊一樣：這一區沒有加貼的層，當成沒動"
    return f"照原方案「{original}」那一區" if original is not None else "拆掉這一區加貼的層"


def _corner_zone_table(baseline: Baseline, modes: Mapping[str, Mapping[str, str]], names: Sequence[LibraryEntry], *,
                       baseline_known: bool) -> tuple[ZoneRow, ...]:
    """斜牆分區（#2026 第三棒）每一區一列，接在六面後面：位置照斜牆座標（沿斜牆從前牆或後牆那一端量、高度），
    面積是那一區的寬乘高（一面斜牆各區加總正好是斜牆寬×房高）。"""
    rows = []
    for corner in baseline.corners:
        if corner.zone_id is None or corner.u_m is None or corner.v_m is None:
            continue
        (u0, u1), (v0, v1) = corner.u_m, corner.v_m
        mode = modes.get(corner.corner, {}).get(corner.zone_id)
        changed = baseline_known and (corner.design != corner.baseline or corner.design_scattering != corner.baseline_scattering)
        base = corner.baseline if corner.baseline is not None else corner.design
        rows.append(ZoneRow(
            wall=CORNER_WORDS[corner.corner], zone=_zone_name(corner.zone_id),
            place=f"沿斜牆 {u0:.2f}–{u1:.2f}、高度 {v0:.2f}–{v1:.2f}",
            size=f"{u1 - u0:.2f} × {v1 - v0:.2f} m", area=f"{corner.area_m2:.2f} m²",
            mode=MODE_WORDS[mode] if mode in MODE_WORDS else "—",
            design=(original_wall_words(corner.design, names) if mode == "keep_original"
                    else zone_material_words(corner.design, names)),
            design_detail=material_brief(corner.design, rounded_number),
            design_plain="" if mode == "keep_original" else plain_words(corner.design, names),
            baseline=("—" if not baseline_known else original_wall_words(base, names) if changed else "同左"),
            baseline_detail=material_brief(base, rounded_number) if changed else "",
            baseline_source=_corner_source_text(corner, baseline.original_scheme_id) if baseline_known else "—",
            changed=changed, design_facts=material_facts(corner.design, names),
            baseline_facts=material_facts(base, names) if changed else MaterialFacts()))
    return tuple(rows)


class ImprovementRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    category: str
    baseline: str
    design: str
    change: str
    verdict: Verdict


class Improvement(BaseModel):
    """改善多少：逐類與總分；總分只在兩邊同一張排名表都可排名時才比。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    rows: tuple[ImprovementRow, ...]
    total: ImprovementRow | None
    total_note: str
    note: str = IMPROVEMENT_NOTE
    # 設計或原牆基準的方案裡有「鋼板直接貼在棉上」的構造才有（#1208 第 3 支，字與要標的列都在
    # reference_only.improvement_block）；沒有時這一格不輸出，回覆逐位不變。
    reference_only: dict[str, object] | None = Field(default=None, exclude_if=lambda value: value is None)
    # 04 第一句的總分輸贏與低頻分頁「變差最多」那一項（#2163）；總分不能比、沒有變差的項目時不輸出。
    total_text: str = Field(default="", exclude_if=lambda value: not value)
    low_frequency_worst: SummaryFigure | None = Field(default=None, exclude_if=lambda value: value is None)


def total_words(baseline: float, design: float) -> str:
    """總分輸贏一句（越低越好）；不一樣但兩位小數看不出來，就寫不到 0.01。"""
    if design == baseline:
        return "總分跟原牆一樣"
    word, gap = "好" if design < baseline else "差", f"{abs(design - baseline):.2f}"
    return f"總分比原牆{word}" + ("（不到 0.01）" if gap == "0.00" else f" {gap}")


class WallVerdict(BaseModel):
    """跟原牆比的結論（#2166）：04 第一句與最佳化材料頁都照印 ``text``，推薦標在哪一邊照 ``recommend``，兩頁不各自比。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    text: str
    recommend: Literal["original", "design"] | None = None  # 維持原牆／這次貼法；None 是先不推薦
    waiting: bool = False  # 原牆還沒有結果，之後會換一句


NO_ADVICE, KEEP_ORIGINAL, USE_DESIGN = "先不推薦", "推薦維持原牆", "推薦這次貼法"


def wall_verdict(design: SchemeResult, baseline: SchemeResult, changes: Improvement, registry: QualityTargets) -> WallVerdict:
    """貼材輸給原牆就推薦維持原牆，贏了照常推薦這次貼法；輸贏照改善表的總分（:func:`total_words` 那一句），不另算。

    被淘汰的沒有正式總分，不編差多少：貼材被淘汰而原牆可排名，講淘汰原因、推薦維持原牆；其餘比不出總分的都不推薦。"""
    if changes.total is not None:
        if changes.total.verdict == "worse":
            return WallVerdict(text=f"{changes.total_text}，{KEEP_ORIGINAL}", recommend="original")
        if changes.total.verdict == "better":
            return WallVerdict(text=f"{changes.total_text}，{USE_DESIGN}", recommend="design")
        return WallVerdict(text=f"{changes.total_text}，{NO_ADVICE}")
    out = eliminated_text(compare_results((design,), quality_targets=registry, run_date=design.run_date))
    original = _side(baseline, registry)[2]
    if out and original is CandidateStatus.RANKABLE:
        return WallVerdict(text=f"{out}，{KEEP_ORIGINAL}", recommend="original")
    if original is CandidateStatus.ELIMINATED:
        why = "原牆也被淘汰" if out else "原牆被淘汰，總分不能比"
    else:
        why = "總分不能比"
    return WallVerdict(text="，".join(filter(None, (out, why, NO_ADVICE))))


def _cost_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _change(baseline: float | None, design: float | None) -> tuple[str, Verdict]:
    """設計減原牆；代價越低越好，所以負的是改善。百分比以原牆為分母，原牆是 0 就不算百分比。"""
    if baseline is None or design is None:
        return "缺分數，不比", "missing"
    difference = design - baseline
    if difference == 0:
        return "一樣", "same"
    verdict: Verdict = "better" if difference < 0 else "worse"
    word = "改善" if difference < 0 else "變差"
    amount = f"{abs(difference):.4f}" if f"{abs(difference):.4f}" != "0.0000" else f"{abs(difference):.2e}"
    share = (f"（{'少' if difference < 0 else '多'} {abs(difference) / baseline * 100:.1f}%）" if baseline > 0
             else "（原牆是 0，不算百分比）")
    return f"{word} {amount}{share}", verdict


_Costs = dict[QualityCategory, tuple[float | None, ComparisonIdentity | None]]
INCOMPARABLE_TEXT = "評分條件不同（例如計入的頻帶），不能直接比"


def _side(result: SchemeResult, registry: QualityTargets) -> tuple[_Costs, float | None, CandidateStatus]:
    """跟結果頁同一個取法：可排名就取排名表的逐類代價與總分，不然取評估裡算得出的那幾類、沒有總分。

    每類連同比較身分一起回（排名表同表核的那一格），改善表逐類要先核兩邊身分相同才相減。"""
    ranking = compare_results((result,), quality_targets=registry, run_date=result.run_date)
    name = result.scheme.scheme_id
    status = ranking.status_of(name)
    row = next((item for item in ranking.rankable if item.candidate_id == name), None)
    if row is not None:
        return ({line.identity.category: (line.category_cost, line.identity) for line in row.categories},
                row.total_cost, status)
    unranked = [item.evaluations for item in ranking.eliminated if item.candidate_id == name]
    unranked += [item.evaluations for item in ranking.not_evaluated if item.candidate_id == name]
    evaluations = unranked[0] if unranked else result.candidate.evaluations
    return ({item.category: (item.category_cost.value, category_identity(item)) if item.category_cost else (None, None)
             for item in evaluations}, None, status)


def improvement(design: SchemeResult, baseline: SchemeResult, registry: QualityTargets) -> Improvement:
    """兩份要先過同一套比較檢查（物理身分、用途、聲道組），不過就丟 ValueError，跟比較頁同一句。

    逐類跟各自結果頁的數字一樣（同一份評分設定各排一次）；總分另外把兩份放進同一張排名表，兩份都可排名才比。
    """
    joint = compare_results((design, baseline), quality_targets=registry, run_date=design.run_date)
    design_costs, design_total, design_status = _side(design, registry)
    baseline_costs, baseline_total, baseline_status = _side(baseline, registry)
    rows = []
    costed: dict[str, bool] = {}
    printed: dict[str, str] = {}
    worst = None
    design_hit, baseline_hit = (bool(reference_only.scheme_walls(result.scheme)) for result in (design, baseline))
    for category in QualityCategory:
        if category not in design_costs and category not in baseline_costs:
            continue
        (before, before_identity), (after, after_identity) = (baseline_costs.get(category, (None, None)),
                                                              design_costs.get(category, (None, None)))
        change, verdict = _change(before, after)
        # 兩邊都算得出、比較身分卻不同（例如計入的殘響頻帶不同）：並列兩邊、不相減（Astra 補審第十二批 #1096 第 5 條）。
        if None not in (before, after) and before_identity != after_identity:
            change, verdict = INCOMPARABLE_TEXT, "incomparable"
        elif category is QualityCategory.LOW_FREQUENCY_RESPONSE:
            worst = low_frequency_worst(baseline, design, registry)
        rows.append(ImprovementRow(category=LABELS.get(category.value, category.value), baseline=_cost_text(before),
                                   design=_cost_text(after), change=change, verdict=verdict))
        # 這一列有沒有受影響的數字：同一邊既有這類構造、又有數字才算（#1223-b）；沒有這類構造那一邊的數字不受影響。
        costed[category.value] = (before is not None and baseline_hit) or (after is not None and design_hit)
        printed[category.value] = rows[-1].category

    def block(in_total: dict[str, str]) -> dict[str, object] | None:
        # 改善是設計減原牆基準：任一邊的方案命中就標，牆名取兩邊的聯集（#1208 第 3 支）。用途取設計那一份：
        # 兩份用途不同過不了上面的比較檢查（src/aosr/reporting/compare.py::comparison_problems）。
        return reference_only.improvement_block(reference_only.scheme_walls(design.scheme, baseline.scheme), costed, in_total,
                                                registry, design.scheme.purpose, printed)

    # 各自排一次就不可排名的，講各自的原因；各自可排名、放進同一張表才不行的，講同表的原因。
    statuses = {side: own if own is not CandidateStatus.RANKABLE else joint.status_of(result.scheme.scheme_id)
                for side, own, result in (("設計", design_status, design), ("原牆基準", baseline_status, baseline))}
    if (all(status is CandidateStatus.RANKABLE for status in statuses.values())
            and design_total is not None and baseline_total is not None):
        change, verdict = _change(baseline_total, design_total)
        total = ImprovementRow(category=TOTAL_LABEL, baseline=_cost_text(baseline_total), design=_cost_text(design_total),
                               change=change, verdict=verdict)
        # 算進總分的類別＝設計那一邊排名列裡權重大於 0 的那幾類（總分就是它們加權相加；權重 0 的加權貢獻是 0，不算進去，
        # #1223-c）。只看一邊就夠：走到這裡兩份在同一張排名表都可排名，同表的條件是已評估的類別集合相同
        # （src/aosr/scoring/ranking.py::_identity、_split_tables，不同的那一份是「不可同表」、沒有總分），所以基準那一邊是同一組。
        row = next(item for item in joint.rankable if item.candidate_id == design.scheme.scheme_id)
        counted = {line.identity.category.value: TOTAL_LABEL for line in row.categories if line.category_weight > 0}
        return Improvement(rows=tuple(rows), total=total, total_note="", reference_only=block(counted),
                           total_text=total_words(baseline_total, design_total), low_frequency_worst=worst)
    note = "總分不比：" + "；".join(f"{side}{STATUS_WORDS[status]}" for side, status in statuses.items()
                                    if status is not CandidateStatus.RANKABLE)
    return Improvement(rows=tuple(rows), total=None, total_note=note, reference_only=block({}), low_frequency_worst=worst)
