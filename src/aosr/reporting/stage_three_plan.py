"""第三階段的非長方形房間（#1403 第四刀 e3）：斜牆照開跑那一刻的初始材質固定，寫進方案。

沒自己給材質的斜牆本來跟它那一側的側牆一樣；第三階段會換側牆的材料，斜牆不能跟著換（KKT 11-30：斜牆照初始材質），
所以開跑（建替身、開搜尋）前把那一側側牆此刻的材質寫進 ``scene.plan.corner_materials``。
材質固定，散射仍照外框那一面的設計面片繼承；使用者自己指定的斜牆散射照原值。

斜牆分區（#2026 第一棒）：分了區的斜牆每一區自己給材料，算「有材質」、不補。
:func:`stage_three_corner_plan` 交出斜牆分區的「可調面片清單」與左右對稱的「配對表」，配對不對稱就停並點名。
第二棒起每一區是替身與梯度搜尋的設計面片（面片代號「角名@區代號」）；綁定表裡的斜牆分區開跑前照同一套對稱檢查核
（:func:`checked_corner_ties`）。
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from aosr.geometry.plan_walls import BACK_LEFT, BACK_RIGHT, CORNERS, FRONT_LEFT, FRONT_RIGHT
from aosr.geometry.plan_zones import zone_layer
from aosr.geometry.shoebox import Room, Wall
from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.physics.fem_helmholtz import Impedance, checked_impedance_rows
from aosr.physics.plan_layer_materials import PlanLayerMaterials, plan_wall_materials
from aosr.physics.report_io import solver_inputs
from aosr.physics.report_plan import (
    PlanCornerMaterial, RoomPlan, corner_widths, corner_zone_text, ordered_corner_zones,
)
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.corner_zone_rows import corner_surface_rows, snapped_span
from aosr.reporting.scheme import Scheme, plan_limits
from aosr.reporting.validation import checked_scheme_inputs

STAGE_THREE_CORNERS_TEXT = "第三階段的斜牆照固定材質，每一面切出來的斜牆都要自己給材質（不跟著側牆換）："

# 舊呼叫端仍匯入這份出處文字；自動補材質現在不再把散射寫死進斜牆。
SIDE_WALL_SCATTERING_SOURCE = "跟這一側的側牆一樣（第三階段開跑時照初始材質固定）"

# 左右對稱成對的兩面斜牆（左邊那一角在前）。
CORNER_PAIRS: Final[tuple[tuple[str, str], ...]] = ((FRONT_LEFT, FRONT_RIGHT), (BACK_LEFT, BACK_RIGHT))
MIRROR_CORNER: Final[dict[str, str]] = {a: b for left, right in CORNER_PAIRS for a, b in ((left, right), (right, left))}
CORNER_SURFACE_SEPARATOR: Final = "@"


def pinned_corner_materials(scheme: Scheme, *, capabilities: CapabilityTable, directivity: DirectivityDefaults) -> Scheme:
    """切了角卻沒自己給材質的斜牆，照那一側側牆的初始材質寫進 ``corner_materials``；長方體或都給了原樣交回。

    材質從驗過的求解輸入取（:func:`~aosr.physics.report_io.solver_inputs`，固定阻抗唯一的出生地），
    跟第二階段那一路「斜牆照側牆」取的是同一份。側牆分了區的那一側，斜牆本來就要自己給
    （方案驗證那一關擋了）；側牆是實測表的也照寫（#1446 第 1 條）。斜牆分了區的那一角已經自己有材料，不補。
    """
    scene = scheme.scene
    plan = scene.plan
    if plan is None:
        return scheme
    missing = corners_without_material(plan, scene.room_m)
    if not missing:
        return scheme
    _, documents = checked_scheme_inputs(scheme, capabilities=capabilities, directivity=directivity)
    solved = solver_inputs(next(iter(documents.values()))[1])
    zones = solved.surface_zones_by_wall or {}
    materials = plan_wall_materials(solved.materials_by_wall, solved.surface_zones_by_wall)
    frame = plan.frame(scene.room_m)
    added: dict[str, PlanCornerMaterial] = {}
    for corner in missing:
        wall = Wall.from_name(frame.box_wall(corner))
        if any(isinstance(cell, RectangleZone) for cell in zones.get(wall.wall_name(), ())):
            raise ValueError(f"{corner} 那一側的側牆 {wall.wall_name()} 分了區，斜牆要自己給材質（corner_materials）")
        added[corner] = PlanCornerMaterial(material=materials[wall])
    pinned = plan.model_copy(update={"corner_materials": {**(plan.corner_materials or {}), **added}})
    document = scheme.model_dump(mode="json")
    document["scene"]["plan"] = pinned.model_dump(mode="json")
    return Scheme.model_validate(document)


def corners_without_material(plan: RoomPlan, room: Room) -> tuple[str, ...]:
    """切出來（夠長、算數）卻沒有自己材質（整面 ``corner_materials`` 或分區 ``corner_zones``）的斜牆，照角名排序。"""
    cut = {edge.wall for edge in plan.plan_walls(room).edges(plan_limits())} & set(CORNERS)
    return tuple(sorted(cut - set(plan.corner_materials or {}) - set(plan.corner_zones or {})))


def corner_layers(plan: RoomPlan, room: Room) -> tuple[str, ...]:
    """平面每面牆的圖層名（逆時針）：斜牆分了區的那一角換成它每一區的子圖層「角名.區代號」（照方案的區序）。"""
    zones = dict(ordered_corner_zones(plan.corner_zones))
    return tuple(name for edge in plan.plan_walls(room).edges(plan_limits())
                 for name in ((zone_layer(edge.wall, cell.id) for cell in zones[edge.wall])
                              if edge.wall in zones else (edge.wall,)))


def corner_rows(plan: RoomPlan, room: Room, frequencies_hz: tuple[float, ...], *, density_kg_m3: float,
                sound_speed_m_s: float) -> dict[str, tuple[Impedance | None, ...]]:
    """每一面斜牆自己給的材質在這條頻率軸上的阻抗列（None＝硬牆）；切了角卻沒給材質就停。
    斜牆分了區的那一角每一區一列（「角名.區代號」）。

    求值跟第二階段有限元素那一路（``fem_slices`` 的斜牆阻抗）同一支：六面求值函式只算那一面、再借六面那一支驗。"""
    missing = corners_without_material(plan, room)
    if missing:
        raise ValueError(STAGE_THREE_CORNERS_TEXT + "、".join(missing))
    own = PlanLayerMaterials.of(plan.frame(room), corner_layers(plan, room), plan.corner_materials, None,
                                dict(ordered_corner_zones(plan.corner_zones))).own_normal_impedances(
        frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    return {corner: checked_impedance_rows(dict.fromkeys(Wall.all(), value), frequencies_hz)[Wall.X0]
            for corner, value in sorted(own.items())}


@dataclass(frozen=True)
class CornerZonePatch:
    """斜牆的一區：交給梯度搜尋挑材料的設計面片（#2026 第二棒；開跑時固定與否照 fixed_surfaces／preset none）。

    ``surface_id`` 是預定的面片代號「角名@區代號」（同外框牆分區的「牆名@區代號」寫法）；``layer`` 是房間殼與替身裡的
    子圖層名；``u_m``、``v_m`` 是斜牆座標（u 從前牆或後牆那一端量起）；面積是 u 寬乘 v 高（外緣貼齊斜牆寬與房高）。"""

    surface_id: str
    corner: str
    zone_id: str
    layer: str
    u_m: tuple[float, float]
    v_m: tuple[float, float]
    area_m2: float


@dataclass(frozen=True)
class CornerZonePlan:
    """第三階段的斜牆分區：可調面片清單（角照 CORNERS、區照方案），與左右對稱的配對表（照綁定表的固定存法）。"""

    patches: tuple[CornerZonePatch, ...]
    ties: tuple[tuple[str, str], ...]


def corner_surface_id(corner: str, zone: str) -> str:
    """斜牆一區的面片代號「角名@區代號」。"""
    if corner not in CORNERS:
        raise ValueError(f"不認識的斜牆角名 {corner!r}")
    return f"{corner}{CORNER_SURFACE_SEPARATOR}{zone}"


def stage_three_corner_plan(plan: RoomPlan, room: Room, *, symmetric: bool) -> CornerZonePlan:
    """斜牆分區的可調面片清單；``symmetric`` 時另交左右配對表（不對稱就停，見 :func:`corner_zone_ties`）。

    分區先照方案驗證同一條規則核（角真的切出來、剛好蓋滿斜牆）；座標與面積取 04 逐區列那一支（外緣貼齊斜牆寬與房高），
    沒有斜牆分區就是空清單。"""
    patches = tuple(
        CornerZonePatch(surface_id=corner_surface_id(row.corner, row.zone_id), corner=row.corner, zone_id=row.zone_id,
                        layer=row.layer, u_m=row.u_m, v_m=row.v_m, area_m2=row.area_m2)
        for row in corner_surface_rows(plan, room) if row.zone_id is not None)
    return CornerZonePlan(patches, corner_zone_ties(plan, room) if symmetric else ())


def corner_zone_ties(plan: RoomPlan, room: Room) -> tuple[tuple[str, str], ...]:
    """左右對稱的斜牆分區配對（前左↔前右、後左↔後右）：一對裡照字串排、對與對也照字串排（同 ``gradient.ties`` 的存法）。

    兩面斜牆的 u 都從前（後）牆那一端量起，所以鏡射的兩區座標相同。成對的兩角要都分了區或都沒分；都分了區時兩面斜牆
    寬要相同、區代號要一樣、同一代號的 u 與 v 範圍要相同（差不到平面長度容差算相同）。不對稱就停並點名哪一對、哪一項。"""
    problem = corner_zone_text(plan, room)
    if problem is not None:
        raise ValueError(problem)
    return tuple(sorted(pair for left, right in CORNER_PAIRS for pair in _pair_ties(plan, room, left, right)))


def _pair_ties(plan: RoomPlan, room: Room, left: str, right: str) -> list[tuple[str, str]]:
    """一對角（左邊那一角在前）的配對；兩角都沒分區是空的，不對稱就停並點名（訊息見 :func:`corner_zone_ties`）。"""
    zones = dict(ordered_corner_zones(plan.corner_zones))
    if left not in zones and right not in zones:
        return []
    widths = corner_widths(plan, room)
    tol = plan_limits().tolerance_m
    label = f"左右對稱配對 {left}↔{right}"
    if (left in zones) != (right in zones):
        only, other = (left, right) if left in zones else (right, left)
        raise ValueError(f"{label}：只有 {only} 分了區，{other} 沒有分區")
    if abs(widths[left] - widths[right]) > tol:
        raise ValueError(f"{label}：兩面斜牆寬不同（{widths[left]:.6f} m 對 {widths[right]:.6f} m）")
    mine, theirs = {cell.id: cell for cell in zones[left]}, {cell.id: cell for cell in zones[right]}
    if set(mine) != set(theirs):
        raise ValueError(f"{label}：分區代號不同（只在 {left}：{'、'.join(sorted(set(mine) - set(theirs))) or '無'}；"
                         f"只在 {right}：{'、'.join(sorted(set(theirs) - set(mine))) or '無'}）")
    pairs: list[tuple[str, str]] = []
    for zone, cell in mine.items():
        twin = theirs[zone]
        # 兩軸都先照方案驗證那一套貼齊外緣（u 貼各自的斜牆寬、v 貼房高）再比，內部界線照舊差不到容差才算相同（#2026 R1）。
        same_u = _close(snapped_span(cell.u_m, widths[left]), snapped_span(twin.u_m, widths[right]), tol)
        same_v = _close(snapped_span(cell.v_m, room.Lz), snapped_span(twin.v_m, room.Lz), tol)
        if not same_u or not same_v:
            raise ValueError(f"{label}：分區 {zone} 位置不對稱（{left} u={list(cell.u_m)} v={list(cell.v_m)}；"
                             f"{right} u={list(twin.u_m)} v={list(twin.v_m)}）")
        first, second = sorted((corner_surface_id(left, zone), corner_surface_id(right, zone)))
        pairs.append((first, second))
    return pairs


def checked_corner_ties(plan: RoomPlan | None, room: Room, ties: Iterable[Sequence[str]]) -> None:
    """綁定表裡的斜牆分區（#2026 第二棒）開跑前核一次：只能跟對面那一角的同一區成對（前左↔前右、後左↔後右），
    綁到的那一對斜牆要左右對稱（:func:`corner_zone_ties` 同一套檢查、同一句訊息；沒綁到的那一對不看）。
    不綁（表裡沒有斜牆分區）時什麼都不做。"""
    wanted: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for item in ties:
        first, second = sorted(str(name) for name in item)
        sides = [_corner_zone_of(name) for name in (first, second)]
        if sides == [None, None]:
            continue
        label = f"綁定 {first}={second}"
        if sides[0] is None or sides[1] is None or MIRROR_CORNER[sides[0][0]] != sides[1][0] or sides[0][1] != sides[1][1]:
            raise ValueError(f"{label}：斜牆分區只能跟對面那一角的同一區成對（前左↔前右、後左↔後右，"
                             f"例如 {corner_surface_id(FRONT_LEFT, 'a')}={corner_surface_id(FRONT_RIGHT, 'a')}）")
        pair = next(pair for pair in CORNER_PAIRS if sides[0][0] in pair)
        wanted.setdefault(pair, []).append((first, second))
    if not wanted:
        return
    if plan is None:
        raise ValueError("綁定表點名了斜牆分區，這一份方案卻沒有斜牆")
    problem = corner_zone_text(plan, room)
    if problem is not None:
        raise ValueError(problem)
    for (left, right), given in wanted.items():
        found = set(_pair_ties(plan, room, left, right))
        for first, second in given:
            if (first, second) not in found:
                raise ValueError(f"綁定 {first}={second}：方案的斜牆 {left}、{right} 沒有這一區")


def _corner_zone_of(name: str) -> tuple[str, str] | None:
    corner, separator, zone = name.partition(CORNER_SURFACE_SEPARATOR)
    return (corner, zone) if corner in CORNERS and separator and zone else None


def mirrored_corner_zones(zones: tuple[RectangleZone, ...], *, source_width_m: float,
                          target_width_m: float) -> tuple[RectangleZone, ...]:
    """把一面斜牆的分區照左右鏡射抄到對面那一角（代號、材料、散射照抄；兩面的 u 都從前（後）牆那一端量起，座標照抄）。

    兩面斜牆寬要相同（差不到平面長度容差）；外緣貼齊來源斜牆寬的那一格改寫成對面的斜牆寬，抄過去照樣蓋滿。"""
    tol = plan_limits().tolerance_m
    if abs(source_width_m - target_width_m) > tol:
        raise ValueError(f"兩面斜牆寬不同（{source_width_m:.6f} m 對 {target_width_m:.6f} m），分區不能照鏡射抄過去")

    def edge(value: float) -> float:
        return target_width_m if abs(value - source_width_m) <= tol else value

    return tuple(zone.model_copy(update={"u_m": (edge(zone.u_m[0]), edge(zone.u_m[1]))}) for zone in zones)


def _close(a: tuple[float, float], b: tuple[float, float], tol: float) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol
