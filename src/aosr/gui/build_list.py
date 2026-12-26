"""結果頁第一層的施工清單（#1342 04 結果）：改過的區照「做法＋總厚度」併成一行，寫貼哪裡與面積。

只讀原牆基準推出來的逐區（:class:`~aosr.gui.zone_result.Baseline`），跟逐區表同一份；設計跟原牆一樣的區不列。切角房改過的斜牆
也列（4a-01），貼哪裡寫角名、3D 照斜牆兩端塗。
名字照逐區表的叫法（材料庫對得到就用材料庫的名字，對不到就照層的參數組），沒有單片的棉厚另寫怎麼疊
（150 mm 寫「100＋50 兩層」；用登記名字的補在名字後面）。厚度只加有厚度的層（棉、空腔、孔板、填了板厚的薄板），
沒填板厚的薄板、布、固定阻抗、實測表沒有厚度，那一格空著。數字只是給人看的收位，不進任何計算。
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.geometry.plan_walls import CORNERS, PlanEdge
from aosr.gui.material_names import MaterialName, layers_name, material_name, scattered_material_name, scattering_numbers
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.gui.zone_result import Baseline
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, Layer, MicroPerforatedLayer, MountedOnWall, PerforatedLayer, PorousLayer, SlottedLayer,
    SurfaceMaterial, layer_depth_m)
from aosr.materials.library import ConstructionEntry, FixedEntry, LibraryEntry, OptimizableEntry
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_plan import RoomPlan, plan_limits
from aosr.reporting.scheme import Scheme

# 牆的順序：照人在房間裡看的順序排「貼哪裡」那一格；切角房的斜牆排在六面後面。
_WALL_ORDER = ("x0", "xL", "y0", "yL", "ceiling", "floor", *CORNER_WORDS)
# 分不出現場這一塊是買來就這麼厚、還是兩片疊的時候寫的那一句（#2162）。
_EITHER_WORDS = "單片或疊厚依選用的棉而定"


class BuildPatch(BaseModel):
    """一塊要貼的地方（方案座標：牆名、u、v 兩段，公尺）：結果頁的小 3D 照它塗實心。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    wall: str
    u_m: tuple[float, float]
    v_m: tuple[float, float]
    # 切角房的斜牆（``wall`` 是角名）：地板上兩端的房間座標，u 沿這一段量、v 是高度。六面牆沒有，不寫出來。
    ends_m: tuple[tuple[float, float], tuple[float, float]] | None = Field(default=None, exclude_if=lambda value: value is None)
    # 非長方形房間（有 plan）：裁切後的 3D 多邊形頂點（房間座標，公尺）；長方形房間沒有，不寫出來（4a 07）；
    # 裁空或幾何不可用時為空 tuple，前端據此略過而不退回畫假牆。
    polygon_m: tuple[tuple[float, float, float], ...] | None = Field(default=None, exclude_if=lambda value: value is None)


class BuildRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    depth_text: str
    method_text: str
    where_text: str
    area_text: str
    patches: tuple[BuildPatch, ...]


class BuildList(BaseModel):
    """``lead_text`` 是結論那一句的開頭（「貼 37.5 m² 以後」）；沒有改過的區時整份不給。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    lead_text: str
    rows: tuple[BuildRow, ...]


def _layers(material: SurfaceMaterial) -> tuple[Layer, ...]:
    return tuple(material.layers) if isinstance(material, MountedOnWall | Assembly) else ()


def depth_m(material: SurfaceMaterial) -> float | None:
    """從牆面算出來多厚：有厚度的層加起來（薄板填了板厚也算）；一層都沒有厚度（固定阻抗、實測表、沒填板厚的薄板）回 None。"""
    thick = tuple(layer_depth_m(layer) for layer in _layers(material)
                  if isinstance(layer, PorousLayer | AirLayer | MicroPerforatedLayer | PerforatedLayer | SlottedLayer)
                  or (isinstance(layer, BoardLayer) and layer.thickness_m is not None))
    return sum(thick) if thick else None


@dataclass(frozen=True)
class _Piece:
    """施工清單的一塊：一區或一面斜牆（面積是真的在房間殼上的那一份）。"""

    wall: str
    design: SurfaceMaterial
    area_m2: float
    patch: BuildPatch
    # 區與斜牆都帶設計散射：散射不同不併成一行，名字照材料與散射都相同的那一筆（第 3 組 2-16）。
    scattering: MaterialScattering | None = None
    scattering_known: bool = False
    area_known: bool = True


def _can_make(entry: OptimizableEntry, layers: Sequence[Layer], position: int, min_cavity_m: float) -> bool:
    """這種棉照它自己的可調範圍排不排得出這一整份：前面的層一樣多一樣種類，棉後面的空腔在它的範圍裡（薄於
    ``min_cavity_m`` 的匯出時整層拿掉，所以下限比它小的也做得出沒有空腔的），總深也在它自己的硬上限裡。"""
    behind = layers[position + 1:]
    if [layer.kind for layer in entry.front] != [layer.kind for layer in layers[:position]] or any(
            not isinstance(layer, AirLayer) for layer in behind):
        return False
    gap = sum(layer_depth_m(layer) for layer in behind)
    if not entry.within_own_cap(layer_depth_m(layers[position]), gap, layers[:position]):
        return False
    if entry.cavity is None:
        return not behind
    low, high = entry.cavity.range_m
    return low <= gap <= high or (not behind and low < min_cavity_m)


def _stack_words(layers: Sequence[Layer], position: int, library: Sequence[LibraryEntry], settings: MaterialGradientSettings) -> str:
    """第 ``position`` 層棉沒有這麼厚的單片、現場要疊時怎麼疊（#2162）：「100＋50 兩層」；不用疊是空字串。
    哪個厚度怎麼疊只讀搜尋設定的 ``[[stacked]]``，厚度要就是登記的那個數字。家族只能照多孔參數認：別的可最佳化材料參數一樣、
    也賣這個厚度的單片時分不出是哪一種，不替它斷言，只說看選用的棉；先看誰排得出這一整份，內建那一族排得出、它排不出就不算。"""
    layer = layers[position]
    if not isinstance(layer, PorousLayer):
        return ""
    alike = [entry for entry in library if isinstance(entry, OptimizableEntry)
             and entry.porous.model_copy(update={"thickness_m": layer.thickness_m}) == layer
             and layer.thickness_m in (entry.porous_thickness.choices_m or (entry.porous.thickness_m,))]
    boards = {entry.id: item.boards_m for item in settings.stacked if item.thickness_m == layer.thickness_m
              for entry in alike if entry.id in item.families}
    makers = [entry for entry in alike if _can_make(entry, layers, position, settings.export.min_cavity_m)]
    pool = makers if any(entry.id in boards for entry in makers) else alike
    found = {boards.get(entry.id) for entry in pool}
    if not boards:
        return ""
    if len(found) > 1:
        return _EITHER_WORDS
    (stack,) = found
    assert stack is not None
    return f"{'＋'.join(f'{board * 1000:g}' for board in stack)} {'兩' if len(stack) == 2 else len(stack)}層"


def _registered_as(layers: tuple[Layer, ...], library: Sequence[LibraryEntry]) -> set[bool]:
    """材料庫裡層逐位相同的那幾筆是不是整塊成品（買來就是一塊）：牆上的設計只留層、沒留選的是哪一筆，所以每一筆都看，
    跟材料庫的順序無關。"""
    kinds = {entry.product for entry in library if isinstance(entry, ConstructionEntry) and entry.layers == layers}
    return kinds | {False for entry in library if isinstance(entry, FixedEntry)
                    and isinstance(entry.material, Assembly) and entry.material.layers == layers}


def _name(piece: _Piece, library: Sequence[LibraryEntry], settings: MaterialGradientSettings) -> str:
    found: MaterialName = (scattered_material_name(piece.design, piece.scattering, library) if piece.scattering_known
                           else material_name(piece.design, library))
    layers = _layers(piece.design)
    notes = [_stack_words(layers, position, library, settings) for position in range(len(layers))]
    registered = _registered_as(layers, library)
    if True in registered:  # 有整塊成品長得一模一樣：分不出選的是哪一筆，不斷言要疊（#2162）。
        notes = [_EITHER_WORDS if note else "" for note in notes]
    if found.composed:
        return "＋".join(layers_name([layer], library).text + (f"（{note}）" if note else "")
                        for layer, note in zip(layers, notes, strict=True))
    # 材料庫登記過的一筆照它自己的名字，要疊的棉另外補一句（不然換了名字就看不到要疊兩層）。
    said = "、".join(f"{layer_depth_m(layer) * 1000:g} mm 棉：{note}" for layer, note in zip(layers, notes, strict=True) if note)
    # 登記的全是整塊成品就只寫名字：買來就是一塊，不拆開講。
    return found.text if not said or registered == {True} else f"{found.text}（{said}）"


def _clip_2d(points: list[tuple[float, float]], axis: int, bound: float, keep_above: bool) -> list[tuple[float, float]]:
    """凸多邊形對一條軸向直線裁（Sutherland–Hodgman），並去掉相鄰重複頂點。"""
    def inside(point: tuple[float, float]) -> bool:
        return point[axis] >= bound if keep_above else point[axis] <= bound

    clipped: list[tuple[float, float]] = []
    for index, here in enumerate(points):
        before = points[index - 1]
        if inside(here) != inside(before):
            t = (bound - before[axis]) / (here[axis] - before[axis])
            cut = (bound, before[1] + t * (here[1] - before[1])) if axis == 0 else (before[0] + t * (here[0] - before[0]), bound)
            clipped.append(cut)
        if inside(here):
            clipped.append(here)
    return [point for index, point in enumerate(clipped) if point != clipped[index - 1]]


def _is_rectangular(plan: RoomPlan, edges: Sequence[PlanEdge]) -> bool:
    """帶全零 plan（沒有側牆內推且沒有切角）幾何仍是長方形：不輸出 polygon_m，與無 plan 長方形回覆逐位元組相同。"""
    no_inset = (
        plan.left.front_inset_m == 0.0
        and plan.left.back_inset_m == 0.0
        and plan.right.front_inset_m == 0.0
        and plan.right.back_inset_m == 0.0
    )
    return no_inset and all(edge.wall not in CORNERS for edge in edges)


def _clipped_polygon(scheme: Scheme, wall: str, u_m: tuple[float, float], v_m: tuple[float, float]
                     ) -> tuple[tuple[float, float, float], ...] | None:
    """非長方形房間一塊區的裁切 3D 多邊形（房間座標）；長方形房回 None（前端照 u_m、v_m 畫），裁空或幾何不可用回 ()。"""
    if u_m[1] <= u_m[0] or v_m[1] <= v_m[0]:
        return ()
    plan = scheme.scene.plan
    if plan is None:
        return None
    room = scheme.scene.room_m
    limits = plan_limits()
    try:
        frame = plan.frame(room)
        edges = plan.plan_walls(room).edges(limits)
    except ValueError:
        return ()
    if _is_rectangular(plan, edges):
        return None
    if wall in ("floor", "ceiling"):
        ring = [frame.to_room(edge.start) for edge in edges]
        for axis, bound, keep_above in ((0, u_m[0], True), (0, u_m[1], False), (1, v_m[0], True), (1, v_m[1], False)):
            ring = _clip_2d(ring, axis, bound, keep_above)
            if len(ring) < 3:
                return ()
        z = 0.0 if wall == "floor" else room.Lz
        return tuple((x, y, z) for x, y in ring)
    edge = next((item for item in edges if item.wall not in CORNERS and frame.box_wall(item.wall) == wall), None)
    if edge is None:
        return ()
    start, end = frame.to_room(edge.start), frame.to_room(edge.end)
    axis = 1 if wall in ("x0", "xL") else 0
    span = end[axis] - start[axis]
    if span == 0.0:
        return ()
    low_u, high_u = sorted((start[axis], end[axis]))
    u0, u1 = max(u_m[0], low_u), min(u_m[1], high_u)
    if u1 <= u0:
        return ()
    t0, t1 = (u0 - start[axis]) / span, (u1 - start[axis]) / span
    p = (start[0] + t0 * (end[0] - start[0]), start[1] + t0 * (end[1] - start[1]))
    q = (start[0] + t1 * (end[0] - start[0]), start[1] + t1 * (end[1] - start[1]))
    return ((p[0], p[1], v_m[0]), (q[0], q[1], v_m[0]), (q[0], q[1], v_m[1]), (p[0], p[1], v_m[1]))


def _pieces(baseline: Baseline) -> tuple[_Piece, ...]:
    """改過的區與改過的斜牆；整塊被平面裁掉的區不用施工，不進清單（#1140 r2-N1）。斜牆改了也要列（4a-01）。"""
    zones = tuple(_Piece(zone.wall, zone.design, zone.area_m2,
                         BuildPatch(wall=zone.wall, u_m=zone.u_m, v_m=zone.v_m,
                                    polygon_m=_clipped_polygon(baseline.scheme, zone.wall, zone.u_m, zone.v_m)),
                         zone.design_scattering, scattering_known=True, area_known=zone.area_known)
                  for zone in baseline.zones if zone.design != zone.baseline and (not zone.area_known or zone.area_m2 > 0.0))
    # 斜牆分區（#2026 第三棒）每一區一塊：兩端是那一區在地板上的兩點，u 沿這一段量（0 到區寬）、v 照那一區的高度。
    corners = tuple(_Piece(corner.corner, corner.design, corner.area_m2, BuildPatch(
        wall=corner.corner,
        u_m=(0.0, corner.u_m[1] - corner.u_m[0]) if corner.u_m is not None else (0.0, corner.area_m2 / corner.height_m),
        v_m=corner.v_m if corner.v_m is not None else (0.0, corner.height_m), ends_m=corner.ends_m),
        corner.design_scattering, scattering_known=True)
        for corner in baseline.corners if (corner.design != corner.baseline
            or scattering_numbers(corner.design_scattering) != scattering_numbers(corner.baseline_scattering)) and corner.area_m2 > 0.0)
    return zones + corners


def _where(pieces: Sequence[_Piece], names: dict[str, str]) -> str:
    counts: dict[str, int] = {}
    for piece in pieces:
        counts[piece.wall] = counts.get(piece.wall, 0) + 1
    ordered = sorted(counts, key=lambda wall: _WALL_ORDER.index(wall) if wall in _WALL_ORDER else len(_WALL_ORDER))
    return "、".join(names.get(wall, wall) + (f" {counts[wall]} 塊" if counts[wall] > 1 else "") for wall in ordered)


def _cm(value_m: float) -> str:
    return f"{float(f'{value_m * 100:.1f}'):g} cm"


def _method_key(material: SurfaceMaterial) -> str:
    """同一個做法的鍵：貼在原牆上的只看貼上去的那幾層（原牆不一樣、貼的一樣，照樣是同一行施工），其餘看整份材料。"""
    if isinstance(material, MountedOnWall):
        return json.dumps([layer.model_dump(mode="json") for layer in material.layers], sort_keys=True)
    return material.model_dump_json()


def build_list(baseline: Baseline, scheme: Scheme, library: Sequence[LibraryEntry]) -> BuildList | None:
    """改過的區（與切角房改過的斜牆）併成施工清單：同一個做法（名字一樣）一行，厚的排前面、沒有厚度的排最後。"""
    changed = _pieces(baseline)
    if not changed:
        return None
    # 名字一樣、做法不一樣（例如孔徑開孔率相同、厚度不同的圓孔板）不准併成一行：總深只照第一塊、面積全掛在它底下
    # （Astra 補審第十批 #1120 r2-N1）。一行＝同一個名字而且同一份做法。
    # 散射不同也不併：阻抗相同、散射不同的兩種材料是兩種東西，面積不准全算到第一種（Astra 審第二步第 3 組 2-16）。
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    groups: dict[tuple[str, str, str], list[_Piece]] = {}
    for piece in changed:
        # 散射只比數字、不比出處文字（跟 03 換材料同一套判法，丙丁 Fable L1）：只差出處的兩區照樣併成一行。
        scattering = repr(scattering_numbers(piece.scattering))
        groups.setdefault((_name(piece, library, settings), _method_key(piece.design), scattering), []).append(piece)
    names = wall_words(scheme) | CORNER_WORDS

    def order(item: tuple[tuple[str, str, str], list[_Piece]]) -> tuple[float, str, str, str]:
        depth = depth_m(item[1][0].design)
        return (-(depth if depth is not None else -1.0), *item[0])

    rows = tuple(BuildRow(
        depth_text="" if (depth := depth_m(pieces[0].design)) is None else _cm(depth),
        method_text=key[0], where_text=_where(pieces, names),
        area_text=f"{sum(piece.area_m2 for piece in pieces):.1f} m²" if all(piece.area_known for piece in pieces) else "面積算不出來",
        patches=tuple(piece.patch for piece in pieces))
        for key, pieces in sorted(groups.items(), key=order))
    total = sum(piece.area_m2 for piece in changed)
    lead = f"貼 {total:.1f} m² 以後" if all(piece.area_known for piece in changed) else "改過的區面積算不出來"
    return BuildList(lead_text=lead, rows=rows)
