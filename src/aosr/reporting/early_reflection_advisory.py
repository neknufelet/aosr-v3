"""純幾何 1–2 階早期反射提醒單（票 #1978；老闆 2026-12-16 第 2 波第 3 題）：只提醒、不計分、不淘汰。

**算什麼。** 每支喇叭到主位，比直達聲晚不超過 20 ms 的每一條 1 階、2 階牆面反射：晚多少、純距離衰減多少、打在哪、
落點有沒有在門窗上、500 Hz 的處理圈多大、圈有多少壓在門窗上；再整理三件設計提醒：門窗衝突、天花掛 2 m 天雲放不放得下
（與兩支喇叭一起蓋要多大）、切角多送回來的一次反射。長方形房與切角／斜側牆房走同一條路：路徑由產品的房間殼追蹤
（:func:`~aosr.physics.shell_paths.shell_path_table`）給，這裡不另寫一套鏡像法。

**每個量的定義（獨立核對用）。**

- ``delay_ms``＝（反射總長 − 直達距離）／聲速；剛好 20 ms 算在內，跟 20 差不到 1e-12 ms（多或少）的是浮點捨入，記成 20。``geometric_level_db``＝20·log10（直達距離／反射總長），永遠不大於零；
  **沒有**算牆面吸音、喇叭指向性、空氣與散射，家具與天雲的遮擋也不算。
- 處理圈＝第一菲涅耳區：短軸全長 ``2·√(λ·d₁·d₂／(d₁+d₂))``，``d₁``、``d₂`` 是沿反射路徑到喇叭、到主位的長度
  （2 階的每個落點照攤開的總路徑算）；長軸＝短軸／cos 入射角，順著入射面在牆上的方向。這是斜射拉長的近似橢圓，
  圓心就放在落點上。
- ``zone_on_wall_share``＝橢圓留在這面牆範圍內的比例；``opening_share``＝牆面內那一部分有多少壓在門窗上（精確面積，
  不是取樣）。落點剛好在門窗邊上算命中。
- 天雲是邊順著房間兩軸的正方形，只看平面上放不放得下，不看淨高、吊點、燈具與天窗。「一起蓋」的左右寬、前後深
  是兩個處理圈外框合起來的大小，沒有加施工餘量。要挪多遠量到真的牆邊。
- 切角多餘反射＝落在切出來的斜牆上的一次反射；斜的側牆不算切角。太短而沒切成的角（短於平面設定的最短牆長）不存在。

**前後左右。** 有平面的房照平面寫的前牆；沒有平面的長方形房，前牆是主位面向兩支喇叭中點的那一面
（:func:`~aosr.reporting.scheme.project_facing`）。``wall`` 是平面上的牆名（front、left、back_left…），``room_wall`` 是
外框牆名（x0、yL…，斜牆沿用平面牆名），跟結果頁的反射路徑同一套。

**門窗從哪來。** 方案裡沒有「這一區是門窗」的欄位。不另給清單時沿用第一階段那套認法（:func:`scheme_openings`）；
呼叫端知道得更清楚（例如照材料庫的門窗分類）就自己傳 ``openings``。認到的清單原樣寫回輸出。座標超出外框那一面的
直接拒收（方向或單位填錯）；在外框裡、只是被切角或斜牆裁掉的那一截不算。

**存檔讀回。** 建立與讀回時同一套檢查：摘要、切角、天花落點要跟逐條路徑對得上，落點說的門窗要在門窗清單裡，同一支喇叭
同一個牆序只有一條。存檔沒有帶整份方案，所以路徑本身的長度、延遲、角度與「一起蓋」的尺寸不重算。

這一支不在物理身分與低頻身分的匯入範圍裡（有考卷守著），也不讀品質登記簿。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.plan_walls import CEILING, CORNERS, FLOOR
from aosr.geometry.shoebox import Room
from aosr.physics.report_plan import PlanCorner, PlanSide, RoomPlan
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.shell_paths import ShellPathTable, shell_path_table
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces, report_wall_name
from aosr.physics.zone_fill import is_fill_id
from aosr.reporting.early_reflection_footprint import (
    Ellipse, Ring, Vec2, contains, intersection, panel_fits, panel_shift_m, rectangle,
)
from aosr.reporting.scheme import Scheme, project_facing, speaker_pair_ids

Vec3 = tuple[float, float, float]
SpeakerRole = Literal["left", "right"]
PlanWallName = Literal["front", "back", "left", "right", "front_left", "front_right", "back_left", "back_right", "floor", "ceiling"]
CornerWallName = Literal["front_left", "front_right", "back_left", "back_right"]
BoxWallName = Literal["x0", "xL", "y0", "yL", "floor", "ceiling"]
FrontWallName = Literal["x0", "xL", "y0", "yL"]

ADVISORY_SCHEMA_VERSION: Final = "aosr.early_reflection_advisory.v1"
NOTICE: Final = "只提醒、不計分、不淘汰"
BASIS: Final = "純幾何估算：dB 只算距離衰減，未含牆面吸音與喇叭指向性；家具與天雲的遮擋不算"
# 方案含固定側反射板（#2013）時才寫出；跟結果報表的那一句同一個意思。
SIDE_PANEL_NOTICE: Final = ("方案含固定側反射板：側板把聲音導向牆面再彈回的二次互射（#701）尚未計入；"
                            "這份提醒單也沒有算側板本身的反射與遮擋")
# 老闆 2026-12-05 定的早期反射時間窗（票 #1468）、派工單定的處理頻率與天雲邊長；值寫回輸出，考卷核時間窗跟登記簿同值。
ADVISORY_WINDOW_MS: Final = 20.0
ADVISORY_FREQUENCY_HZ: Final = 500.0
ADVISORY_CLOUD_M: Final = 2.0
ADVISORY_MAX_ORDER: Final = 2
# 剛好 20 ms 的反射，算出來會是 20 差一兩個末位（約 4e-15 ms）；多或少不到這麼多的是捨入，記成 20。不是把時間窗放寬。
_WINDOW_ROUNDING_MS: Final = 1e-12

_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
_UPRIGHT: Final[tuple[FrontWallName, ...]] = ("x0", "xL", "y0", "yL")
_CORNER_NAMES: Final[tuple[CornerWallName, ...]] = ("front_left", "front_right", "back_left", "back_right")


class WallOpening(BaseModel):
    """一個門或窗：在外框哪一面、佔哪一塊；兩軸座標跟方案的矩形分區同一套。"""

    model_config = _FROZEN
    room_wall: BoxWallName
    opening_id: str = Field(min_length=1)
    u_m: Vec2 = Field(description="直立牆是沿牆那一軸（x0/xL 是 y、y0/yL 是 x），地板天花是 x")
    v_m: Vec2 = Field(description="直立牆是離地高度，地板天花是 y")

    @model_validator(mode="after")
    def _has_area(self) -> Self:
        if not (self.u_m[0] < self.u_m[1] and self.v_m[0] < self.v_m[1]):
            raise ValueError(f"門窗 {self.opening_id} 的起點要小於終點")
        return self


class AdvisoryBounce(BaseModel):
    """一次落點（從喇叭那一側數起）與它的 500 Hz 處理圈。"""

    model_config = _FROZEN
    wall: PlanWallName
    room_wall: str
    point_m: Vec3
    incidence_deg: float = Field(ge=0.0, le=90.0, description="入射角，離牆面法線幾度")
    zone_diameter_m: float = Field(gt=0.0, description="處理圈短軸全長（不含斜射拉長）")
    zone_long_axis_m: float = Field(gt=0.0, description="處理圈沿入射面拉長後的長軸全長")
    zone_on_wall_share: float = Field(ge=0.0, le=1.0, description="處理圈留在這面牆範圍內的比例")
    opening_id: str | None = Field(description="落點在哪個門窗上；不在門窗上是 None")
    opening_share: float = Field(ge=0.0, le=1.0, description="處理圈在牆面內的部分有多少壓在門窗上（全部門窗合計）")


class AdvisoryPath(BaseModel):
    """一條反射：哪支喇叭、依序打哪幾面、比直達聲晚多少。"""

    model_config = _FROZEN
    speaker_role: SpeakerRole
    speaker_id: str
    order: Literal[1, 2]
    bounces: tuple[AdvisoryBounce, ...]
    length_m: float = Field(gt=0.0)
    delay_ms: float = Field(ge=0.0)
    geometric_level_db: float = Field(le=0.0, description="相對直達聲、只算距離衰減")
    hits_opening: bool = Field(description="任何一次落點在門窗上")

    @model_validator(mode="after")
    def _self_consistent(self) -> Self:
        if len(self.bounces) != self.order:
            raise ValueError(f"{self.order} 階反射要剛好 {self.order} 個落點")
        if self.hits_opening != any(item.opening_id is not None for item in self.bounces):
            raise ValueError("hits_opening 跟落點寫的門窗不一致")
        return self


class ReflectionCounts(BaseModel):
    """一群路徑的條數摘要；沒有路徑時最早時間是 None。"""

    model_config = _FROZEN
    first_order: int = Field(ge=0)
    second_order: int = Field(ge=0)
    first_order_on_opening: int = Field(ge=0, description="落點在門窗上的一次反射")
    second_order_on_opening: int = Field(ge=0, description="至少一次落點在門窗上的二次反射")
    first_order_zone_on_opening: int = Field(ge=0, description="處理圈壓到門窗的一次反射（含落點在門窗上的）")
    max_first_order_opening_share: float = Field(ge=0.0, le=1.0)
    first_order_on_corner: int = Field(ge=0, description="切角斜牆多送回來的一次反射")
    earliest_delay_ms: float | None


class AdvisorySummary(BaseModel):
    """左、右喇叭各自與合計的條數。"""

    model_config = _FROZEN
    left: ReflectionCounts
    right: ReflectionCounts
    total: ReflectionCounts


class CloudSpot(BaseModel):
    """一支喇叭的天花一次反射：處理圈外框多大、正上方掛一片方形天雲放不放得下。"""

    model_config = _FROZEN
    speaker_role: SpeakerRole
    point_m: Vec3
    zone_diameter_m: float = Field(gt=0.0)
    zone_width_m: float = Field(gt=0.0, description="處理圈的左右全寬")
    zone_depth_m: float = Field(gt=0.0, description="處理圈的前後全深")
    cloud_fits_centred: bool = Field(description="天雲中心對正落點，四角都在天花範圍內")
    cloud_shift_m: float | None = Field(ge=0.0, description="最少要挪開多遠才放得下、還蓋得到落點；對正就行是 0，怎麼挪都不行是 None")
    cloud_covers_zone: bool = Field(description="對正的一片蓋得住整個處理圈外框")


class CloudPair(BaseModel):
    """一整片同時蓋住兩支喇叭的處理圈要多大（不含施工餘量）。"""

    model_config = _FROZEN
    width_m: float = Field(gt=0.0, description="左右寬")
    depth_m: float = Field(gt=0.0, description="前後深")
    center_m: Vec2 = Field(description="這一整片的中心（房間座標 x, y）")
    fits_ceiling: bool = Field(description="這一整片四角都在天花範圍內")
    one_cloud_covers: bool = Field(description="一片標準方形天雲就夠大")


class CeilingAdvice(BaseModel):
    """天雲提醒；某支喇叭在時間窗內沒有天花一次反射就沒有那一筆，兩支都有才有 both。"""

    model_config = _FROZEN
    spots: tuple[CloudSpot, ...]
    both: CloudPair | None


class CornerReflection(BaseModel):
    """切角斜牆多送回來的一條一次反射。"""

    model_config = _FROZEN
    speaker_role: SpeakerRole
    wall: CornerWallName
    point_m: Vec3
    delay_ms: float = Field(ge=0.0)
    geometric_level_db: float = Field(le=0.0)


class CornerAdvice(BaseModel):
    """切角提醒：真的切到的角，與它們多送回來的一次反射。"""

    model_config = _FROZEN
    cut_walls: tuple[CornerWallName, ...]
    extra_first_order: tuple[CornerReflection, ...]


class EarlyReflectionAdvisory(BaseModel):
    """一份方案的早期反射提醒單。三個旗標與時間窗、頻率、天雲尺寸都釘死：拿它去計分或淘汰的改法過不了這張契約。"""

    model_config = _FROZEN
    schema_version: Literal["aosr.early_reflection_advisory.v1"]
    advisory_only: Literal[True]
    scored: Literal[False]
    eliminates: Literal[False]
    notice: Literal["只提醒、不計分、不淘汰"]
    basis: Literal["純幾何估算：dB 只算距離衰減，未含牆面吸音與喇叭指向性；家具與天雲的遮擋不算"]
    scheme_id: str
    room_m: Room
    front_wall: FrontWallName
    sound_speed_m_s: float = Field(gt=0.0)
    receiver_id: str
    window_ms: float = Field(ge=ADVISORY_WINDOW_MS, le=ADVISORY_WINDOW_MS)
    frequency_hz: float = Field(ge=ADVISORY_FREQUENCY_HZ, le=ADVISORY_FREQUENCY_HZ)
    cloud_size_m: float = Field(ge=ADVISORY_CLOUD_M, le=ADVISORY_CLOUD_M)
    openings: tuple[WallOpening, ...]
    summary: AdvisorySummary
    ceiling: CeilingAdvice
    corners: CornerAdvice
    paths: tuple[AdvisoryPath, ...]
    # 有固定側反射板才寫出這一句（#701 揭露）；沒有側板的提醒單逐字照舊。
    side_panel_notice: Literal[
        "方案含固定側反射板：側板把聲音導向牆面再彈回的二次互射（#701）尚未計入；這份提醒單也沒有算側板本身的反射與遮擋"
    ] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _digest_matches_paths(self) -> Self:
        if any(path.delay_ms > self.window_ms for path in self.paths):
            raise ValueError("逐條表裡有超過時間窗的路徑")
        if len({(path.speaker_role, *(item.wall for item in path.bounces)) for path in self.paths}) != len(self.paths):
            raise ValueError("逐條表裡同一支喇叭有重複的牆序")
        if self.summary != _summary(self.paths):
            raise ValueError("摘要跟逐條路徑對不上")
        if self.corners.extra_first_order != _corner_reflections(self.paths):
            raise ValueError("切角明細跟逐條路徑對不上")
        return self

    @model_validator(mode="after")
    def _advice_matches_paths(self) -> Self:
        _check_openings(self.openings, self.room_m)
        _check_bounces(self.paths, self.openings, self.corners.cut_walls)
        _check_ceiling(self.ceiling, self.paths)
        return self


@dataclass(frozen=True)
class _Face:
    """一面牆的平面座標：原點、兩軸單位向量、範圍多邊形，與落在範圍內的門窗。"""

    room_wall: str
    origin: Vec3
    u: Vec3
    v: Vec3
    ring: Ring
    openings: tuple[tuple[str, Ring], ...]

    def local(self, point: Vec3) -> Vec2:
        offset = _minus(point, self.origin)
        return _dot(offset, self.u), _dot(offset, self.v)


def _minus(a: Vec3, b: Vec3) -> Vec3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def scheme_openings(scheme: Scheme) -> tuple[WallOpening, ...]:
    """照第一階段的認法（:mod:`aosr.reporting.stage_one_walls`）列門窗：直立牆上不是補滿代號的矩形分區。

    補滿區的代號是 ``auto`` 接數字。牆上另外畫了吸音板之類的分區也會被算進來；要排除就自己傳清單。"""
    zones = scheme.scene.surface_zones_by_wall or {}
    return tuple(WallOpening(room_wall=wall, opening_id=zone.id, u_m=zone.u_m, v_m=zone.v_m)
                 for wall in _UPRIGHT for zone in zones.get(wall, ())
                 if isinstance(zone, RectangleZone) and not is_fill_id(zone.id))


def _check_openings(openings: Sequence[WallOpening], room: Room) -> None:
    """門窗都在外框那一面的範圍裡（貼齊邊算在內，同產品的分區規則）；同一面的代號不重複、彼此不重疊（重疊的話覆蓋比例會重複算）。"""
    for index, item in enumerate(openings):
        along = room.Ly if item.room_wall in ("x0", "xL") else room.Lx
        up = room.Lz if item.room_wall in _UPRIGHT else room.Ly
        for (low, high), size in ((item.u_m, along), (item.v_m, up)):
            if low < 0.0 or high > size:
                raise ValueError(f"牆面 {item.room_wall} 的門窗 {item.opening_id} 超出外框：{low:g} 到 {high:g} m，這一軸只有 0 到 {size:g} m")
        for other in openings[:index]:
            if item.room_wall != other.room_wall:
                continue
            if item.opening_id == other.opening_id:
                raise ValueError(f"牆面 {item.room_wall} 有兩個門窗用同一個代號 {item.opening_id}")
            if all(a[0] < b[1] and b[0] < a[1] for a, b in ((item.u_m, other.u_m), (item.v_m, other.v_m))):
                raise ValueError(f"牆面 {item.room_wall} 的門窗 {other.opening_id} 與 {item.opening_id} 重疊")


def _check_bounces(paths: Sequence[AdvisoryPath], openings: Sequence[WallOpening], cut_walls: Sequence[CornerWallName]) -> None:
    """每個落點說的門窗都在清單裡、而且在同一面；打到的斜牆都是真的切到的角。"""
    known = {(item.room_wall, item.opening_id) for item in openings}
    walls = {wall for wall, _ in known}
    for bounce in (item for path in paths for item in path.bounces):
        if bounce.opening_id is not None and (bounce.room_wall, bounce.opening_id) not in known:
            raise ValueError(f"落點在牆面 {bounce.room_wall} 的門窗 {bounce.opening_id} 上，門窗清單裡沒有這一個")
        if bounce.opening_share > 0.0 and bounce.room_wall not in walls:
            raise ValueError(f"牆面 {bounce.room_wall} 的處理圈壓在門窗上，門窗清單裡這一面沒有門窗")
        if bounce.wall in CORNERS and bounce.wall not in cut_walls:
            raise ValueError(f"有路徑打在切角 {bounce.wall}，切到的角裡沒有它")


def _check_ceiling(advice: CeilingAdvice, paths: Sequence[AdvisoryPath]) -> None:
    """天花落點跟逐條路徑的天花一次反射一一對應（哪支、落點、圈多大）；兩支都有才有、也一定要有「一起蓋」。"""
    hits = [(path.speaker_role, path.bounces[0]) for path in paths if path.order == 1 and path.bounces[0].wall == CEILING]
    if [(spot.speaker_role, spot.point_m, spot.zone_diameter_m) for spot in advice.spots] != [
            (role, hit.point_m, hit.zone_diameter_m) for role, hit in hits]:
        raise ValueError("天花落點跟逐條路徑的天花一次反射對不上")
    for spot, (_, hit) in zip(advice.spots, hits, strict=True):
        # 橢圓不管朝哪個方向，外框兩邊的平方和都等於長短軸的平方和。
        if not math.isclose(math.hypot(spot.zone_width_m, spot.zone_depth_m), math.hypot(hit.zone_diameter_m, hit.zone_long_axis_m), rel_tol=1e-9):
            raise ValueError("天花處理圈的外框跟逐條路徑的圈徑對不上")
        # 平方和對得上還不夠：外框每一邊都不會小於短軸、也不會大於長軸（容差同上，只給浮點捨入）。
        tol = 1e-9 * hit.zone_long_axis_m
        if not all(hit.zone_diameter_m - tol <= size <= hit.zone_long_axis_m + tol for size in (spot.zone_width_m, spot.zone_depth_m)):
            raise ValueError("天花處理圈外框的寬與深都要在逐條路徑的短軸與長軸之間")
    if (advice.both is not None) != (len(hits) == 2):
        raise ValueError("兩支喇叭都有天花一次反射時才有「一起蓋」那一筆，而且一定要有")


def _plan_of(scheme: Scheme) -> RoomPlan:
    """方案自己的平面；長方形房補一份沒推沒切的平面，前牆是主位面向喇叭的那一面。"""
    if scheme.scene.plan is not None:
        return scheme.scene.plan
    fx, fy = project_facing(scheme)
    front: FrontWallName = ("xL" if fx > 0.0 else "x0") if fx != 0.0 else ("yL" if fy > 0.0 else "y0")
    side, corner = PlanSide(front_inset_m=0.0, back_inset_m=0.0), PlanCorner(along_end_m=0.0, along_side_m=0.0)
    return RoomPlan(front_wall=front, left=side, right=side, front_left=corner, front_right=corner, back_left=corner, back_right=corner)


def _wall_faces(room: PlanRoom, openings: Sequence[WallOpening]) -> dict[str, _Face]:
    """每一面牆的座標與門窗；門窗超出牆面實際範圍的部分（被切角或斜牆裁掉的）不算。"""
    edges, height = room.plan.edges(room.limits), room.height_m
    by_wall: dict[str, list[WallOpening]] = {}
    for item in openings:
        by_wall.setdefault(item.room_wall, []).append(item)
    faces: dict[str, _Face] = {}
    corners = [room.frame.to_room(edge.start) for edge in edges]
    for index, edge in enumerate(edges):
        (ax, ay), (bx, by) = corners[index], corners[(index + 1) % len(edges)]
        length = math.hypot(bx - ax, by - ay)
        ring = rectangle((0.0, length), (0.0, height))
        found = []
        box = room.frame.box_wall(edge.wall)
        for item in () if edge.wall in CORNERS else by_wall.get(box, ()):  # 斜牆不收矩形分區，同產品的分區規則
            start, span = (ay, by - ay) if box in ("x0", "xL") else (ax, bx - ax)
            low, high = sorted(length * (value - start) / span for value in item.u_m)
            found.append((item.opening_id, intersection(rectangle((low, high), item.v_m), ring)))
        faces[edge.wall] = _Face(report_wall_name(room, edge.wall), (ax, ay, 0.0), ((bx - ax) / length, (by - ay) / length, 0.0),
                                 (0.0, 0.0, 1.0), ring, tuple(item for item in found if item[1]))
    for name, z in ((FLOOR, 0.0), (CEILING, height)):
        cut = ((item.opening_id, intersection(rectangle(item.u_m, item.v_m), tuple(corners))) for item in by_wall.get(name, ()))
        faces[name] = _Face(name, (0.0, 0.0, z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), tuple(corners), tuple(item for item in cut if item[1]))
    return faces


@dataclass(frozen=True)
class _Zone:
    """落點處理圈的中間量：輸出的那一筆，加上牆面座標裡的橢圓（天雲那一節要用外框）。"""

    bounce: AdvisoryBounce
    ellipse: Ellipse


def _zone(wall: str, face: _Face, point: Vec3, heading: Vec3, before_m: float, after_m: float, wavelength_m: float) -> _Zone:
    """一個落點：``heading`` 是打到牆之前的行進方向（單位向量），``before_m``、``after_m`` 是沿路徑到兩端的長度。"""
    du, dv = _dot(heading, face.u), _dot(heading, face.v)
    sliding = math.hypot(du, dv)
    cos = abs(_dot(heading, _normal(face)))
    diameter = 2.0 * math.sqrt(wavelength_m * before_m * after_m / (before_m + after_m))
    # 垂直入射時處理圈是圓，長軸朝哪都一樣。
    ellipse = Ellipse(face.local(point), (du / sliding, dv / sliding) if sliding > 0.0 else (1.0, 0.0), diameter / cos, diameter)
    on_wall = ellipse.share_inside(face.ring)
    covered = sum(ellipse.share_inside(ring) for _, ring in face.openings)
    hit = next((name for name, ring in face.openings if contains(ring, ellipse.center)), None)
    return _Zone(AdvisoryBounce.model_validate({
        "wall": wall, "room_wall": face.room_wall, "point_m": point, "incidence_deg": math.degrees(math.atan2(sliding, cos)),
        "zone_diameter_m": diameter, "zone_long_axis_m": diameter / cos, "zone_on_wall_share": on_wall,
        "opening_id": hit, "opening_share": min(1.0, covered / on_wall)}), ellipse)


def _normal(face: _Face) -> Vec3:
    (a, b, c), (x, y, z) = face.u, face.v
    return b * z - c * y, c * x - a * z, a * y - b * x


def _path_zones(table: ShellPathTable, index: int, faces: dict[str, _Face], wavelength_m: float) -> tuple[_Zone, ...]:
    """一條路徑依序的每個落點。行進方向從離開喇叭那一刻起逐面反射，同一點連撞兩面（牆角）時也有方向。"""
    total = float(table.dist_m[index])
    x, y, z = (float(value) for value in table.departure[index])
    heading, here, gone = (x, y, z), table.source, 0.0
    zones = []
    for bounce in range(int(table.order[index])):
        px, py, pz = (float(value) for value in table.bounce_points[index, bounce])
        wall = table.layers[int(table.bounce_layer[index, bounce])]
        point, normal = (px, py, pz), _normal(faces[wall])
        gone += math.dist(here, point)
        zones.append(_zone(wall, faces[wall], point, heading, gone, total - gone, wavelength_m))
        turn = 2.0 * _dot(heading, normal)
        heading = (heading[0] - turn * normal[0], heading[1] - turn * normal[1], heading[2] - turn * normal[2])
        here = point
    return tuple(zones)


def _speaker_paths(role: SpeakerRole, speaker_id: str, table: ShellPathTable, faces: dict[str, _Face],
                   sound_speed_m_s: float) -> tuple[tuple[AdvisoryPath, ...], _Zone | None]:
    """一支喇叭時間窗內的路徑，與它天花一次反射的處理圈（窗內沒有就是 None）。"""
    direct, paths, ceiling = float(table.dist_m[0]), [], None
    for index in range(1, table.path_count):
        length = float(table.dist_m[index])
        delay = 1000.0 * (length - direct) / sound_speed_m_s
        if abs(delay - ADVISORY_WINDOW_MS) <= _WINDOW_ROUNDING_MS:
            delay = ADVISORY_WINDOW_MS
        if delay > ADVISORY_WINDOW_MS:
            continue
        zones = _path_zones(table, index, faces, sound_speed_m_s / ADVISORY_FREQUENCY_HZ)
        if len(zones) == 1 and zones[0].bounce.wall == CEILING:
            ceiling = zones[0]
        paths.append(AdvisoryPath.model_validate({
            "speaker_role": role, "speaker_id": speaker_id, "order": len(zones), "bounces": tuple(zone.bounce for zone in zones),
            "length_m": length, "delay_ms": max(0.0, delay), "geometric_level_db": min(0.0, 20.0 * math.log10(direct / length)),
            "hits_opening": any(zone.bounce.opening_id is not None for zone in zones)}))
    return tuple(paths), ceiling


def _counts(paths: Sequence[AdvisoryPath]) -> ReflectionCounts:
    first = [path for path in paths if path.order == 1]
    second = [path for path in paths if path.order == 2]
    shares = [path.bounces[0].opening_share for path in first]
    return ReflectionCounts(
        first_order=len(first), second_order=len(second), first_order_on_opening=sum(path.hits_opening for path in first),
        second_order_on_opening=sum(path.hits_opening for path in second),
        first_order_zone_on_opening=sum(share > 0.0 for share in shares), max_first_order_opening_share=max(shares, default=0.0),
        first_order_on_corner=len(_corner_reflections(paths)), earliest_delay_ms=min((path.delay_ms for path in paths), default=None))


def _summary(paths: Sequence[AdvisoryPath]) -> AdvisorySummary:
    return AdvisorySummary(left=_counts([path for path in paths if path.speaker_role == "left"]),
                           right=_counts([path for path in paths if path.speaker_role == "right"]), total=_counts(paths))


def _corner_reflections(paths: Sequence[AdvisoryPath]) -> tuple[CornerReflection, ...]:
    return tuple(CornerReflection.model_validate({
        "speaker_role": path.speaker_role, "wall": path.bounces[0].wall, "point_m": path.bounces[0].point_m,
        "delay_ms": path.delay_ms, "geometric_level_db": path.geometric_level_db})
        for path in paths if path.order == 1 and path.bounces[0].wall in CORNERS)


def _ceiling_advice(hits: dict[SpeakerRole, _Zone], ring: Ring, front_wall: str) -> CeilingAdvice:
    """天花處理圈的外框與天雲放置；左右寬是跟前牆平行的那一軸。"""
    across = 1 if front_wall in ("x0", "xL") else 0
    side, spots = ADVISORY_CLOUD_M, []
    for role, hit in hits.items():
        zone = hit.ellipse
        (low, high), (near, far) = zone.extent(across), zone.extent(1 - across)
        shift = panel_shift_m(ring, zone.center, side)
        spots.append(CloudSpot(
            speaker_role=role, point_m=hit.bounce.point_m, zone_diameter_m=hit.bounce.zone_diameter_m,
            zone_width_m=high - low, zone_depth_m=far - near, cloud_fits_centred=shift == 0.0, cloud_shift_m=shift,
            cloud_covers_zone=high - low <= side and far - near <= side))
    if len(hits) < 2:
        return CeilingAdvice(spots=tuple(spots), both=None)
    spans = [[hit.ellipse.extent(axis) for hit in hits.values()] for axis in (0, 1)]
    (x0, x1), (y0, y1) = ((min(low for low, _ in span), max(high for _, high in span)) for span in spans)
    size, center = (x1 - x0, y1 - y0), ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    return CeilingAdvice(spots=tuple(spots), both=CloudPair(
        width_m=size[across], depth_m=size[1 - across], center_m=center, fits_ceiling=panel_fits(ring, center, size),
        one_cloud_covers=max(size) <= side))


def early_reflection_advisory(scheme: Scheme, *, openings: Sequence[WallOpening] | None = None) -> EarlyReflectionAdvisory:
    """算一份方案的早期反射提醒單；``openings`` 不給就用 :func:`scheme_openings`，給空的就是沒有門窗。

    喇叭或主位落在切角外面、貼在牆上，或長方形房的喇叭定不出前牆時，照既有的中文原因丟 ``ValueError``；門窗超出外框、重疊或
    代號重複也是。"""
    chosen = scheme_openings(scheme) if openings is None else tuple(openings)
    _check_openings(chosen, scheme.scene.room_m)
    scene, plan, primary = scheme.scene, _plan_of(scheme), scheme.receiver_set.primary
    # 不帶分區：路徑只看牆面，門窗另外用精確座標量。斜牆分區 PlanRoom.of 會自己從平面帶進來，也要拿掉，不然反射面叫
    # 「角名.區代號」，跟這裡用牆名記的座標對不上（#2117）。
    room = replace(PlanRoom.of(plan, scene.room_m), zones=())
    faces, shell = _wall_faces(room, chosen), plan_faces(room)
    left_id, right_id = speaker_pair_ids(scheme)
    speakers: tuple[tuple[SpeakerRole, str], ...] = (("left", left_id), ("right", right_id))
    paths: list[AdvisoryPath] = []
    zones: dict[SpeakerRole, _Zone] = {}
    for role, speaker_id in speakers:
        table = shell_path_table(shell, scheme.speakers[speaker_id].as_tuple(), primary.position_m, max_order=ADVISORY_MAX_ORDER,
                                 tol_m=SHELL_GEOMETRY_TOL_M)
        found, zone = _speaker_paths(role, speaker_id, table, faces, scene.sound_speed_m_s)
        paths.extend(found)
        if zone is not None:
            zones[role] = zone
    cut: tuple[CornerWallName, ...] = tuple(name for name in _CORNER_NAMES if name in faces)
    return EarlyReflectionAdvisory(
        schema_version=ADVISORY_SCHEMA_VERSION, advisory_only=True, scored=False, eliminates=False, notice=NOTICE, basis=BASIS,
        scheme_id=scheme.scheme_id, room_m=scene.room_m, front_wall=plan.front_wall, sound_speed_m_s=scene.sound_speed_m_s,
        receiver_id=primary.receiver_id, window_ms=ADVISORY_WINDOW_MS, frequency_hz=ADVISORY_FREQUENCY_HZ,
        cloud_size_m=ADVISORY_CLOUD_M, openings=chosen, summary=_summary(paths),
        ceiling=_ceiling_advice(zones, faces[CEILING].ring, plan.front_wall),
        corners=CornerAdvice(cut_walls=cut, extra_first_order=_corner_reflections(paths)), paths=tuple(paths),
        side_panel_notice=SIDE_PANEL_NOTICE if scheme.side_panels is not None else None)
