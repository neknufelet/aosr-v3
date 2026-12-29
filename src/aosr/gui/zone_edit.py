"""網頁立面圖畫框（#1091、#1082）：驗這一面的分區，補滿空位並沿用材料與散射。
邊先用既有容差對齊，補滿與驗分區再精確比對，別面有未修好的尺寸也可以先切這一面。
若整份方案一起核，兩面以上尺寸不合就哪面都切不動。材料原樣搬，半填的材料數字交正式方案驗證。
回覆中的 inherited 讓每區做法跟著來源分區。網頁所用的吸附格距與最小邊由進階參數提供。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.geometry.shoebox import Room
from aosr.gui.problem_text import SchemeProblemsError, checked_scheme
from aosr.gui.params_view import advanced_number
from aosr.gui.zone_cut_seams import (
    across_seam, door_covers_part_of_fill, door_head_strip, frame_splits_head_fill, head_seam_meets_frame, join_marks,
    side_seam_meets_frame, sliding_floor_door, window_seam_meets_frame,
)
from aosr.gui.zone_cut_surfaces import MaterialBox, surface_key, uniform_fill_source
from aosr.gui.zone_design import DEFAULT_MODE
from aosr.gui.wall_words import LEFT, OPPOSITE, RIGHT, draft_wall_words
from aosr.physics.report_surfaces import RectangleZone, validate_surface_partition
from aosr.reporting.scheme import Scheme
from aosr.geometry.zone_fill import FILL_PREFIX, Box, FillResult, fill_wall, is_fill_id, wall_size_m

if TYPE_CHECKING:
    from aosr.gui.zone_symmetry import Frame, ZoneFrame

SNAP_M = advanced_number("zone_cut.snap_m")
MIN_SIDE_M = advanced_number("zone_cut.min_side_m")
# 演算法容差（同 fem_lane 的 *_TOL：判「是不是同一條邊」，不是精度契約），單位公尺。
EDGE_MERGE_TOL = 1e-6
RESIZE_EDGE_M = 0.001
MAX_BOXES = 100
ZONE_FIELD = "surface_zones_by_wall"
WHOLE_WALL_KEY = "whole_wall"
WallName = Literal["floor", "ceiling", "x0", "xL", "y0", "yL"]
ROOM_ERROR = "先把房間的長、寬、高都填好正數，才能切牆面"
SHAPE_ERROR = "這一面的分區資料不完整，網頁讀不出來；請重新打開方案"


# 畫的框代號最多幾個字：跟 CutBox.id 的正則用同一個數（#1468 L2，別處講這條上限也來拿它，不寫死第二遍）。
CUT_ID_MAX_CHARS: Final = 64


class CutBox(BaseModel):
    """網頁畫的一個框：代號與兩軸公尺座標（軸向同方案的矩形分區）。"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=rf"^[A-Za-z0-9_-]{{1,{CUT_ID_MAX_CHARS}}}$")
    u_m: tuple[float, float]
    v_m: tuple[float, float]


class MirrorChange(BaseModel):
    """只允許一個畫框的前後差異；補畫時兩個值必須是同一個原框。"""

    model_config = ConfigDict(extra="forbid")
    before: CutBox | None
    after: CutBox | None
    complete: bool = False
    protected_walls: tuple[WallName, ...] = ()
    # 上次確認這個框的配對；只在草稿算不出軸時排結果文字，不用來切牆。
    previous_pair: Literal["left", "right", "same_wall", "unpaired"] | None = None


class ZoneCut(BaseModel):
    """一次切一面：整份方案（拿房間尺寸與切之前的材料）、哪一面、這一面所有畫的框。"""

    model_config = ConfigDict(extra="forbid")
    scheme: dict[str, object]
    wall: WallName
    boxes: list[CutBox] = Field(max_length=MAX_BOXES)
    mirror: MirrorChange | None = None
    # 網頁每一面每一區記的做法（設計設定，牆 → 區代號 → 那一區的設定，內容不在這裡核）：重補框外時，做法不同的兩區不併成一塊
    # （Astra 再審 #1473 r1-2）。舊呼叫端不送就只看材料與散射係數。
    zone_settings: dict[str, dict[str, object]] | None = None
    keep_fill_ids: bool = False  # 01 搬門窗：做法有差異的牆保留舊補滿區代號。


class ZoneCutError(ValueError):
    """``thin`` 標補滿窄條，``outside`` 標框外變更；畫面兩者都畫紅線，鏡像只把窄條當成放不下。"""

    def __init__(self, message: str, problems: Sequence[str] = (), thin: Sequence[Box] = (), outside: Sequence[Box] = (),
                 *, display_error: str | None = None, opening_near_partition: bool = False) -> None:
        super().__init__(message)
        self.problems = tuple(problems) or (message,)
        self.thin = tuple(thin)
        self.outside = tuple(outside)
        self.display_error = display_error
        self.opening_near_partition = opening_near_partition


def zone_cut_defaults() -> dict[str, object]:
    """網頁畫框要用的數字：吸附格距、最小邊、邊的容差、自動補滿的代號字首。"""
    return {"snap_m": SNAP_M, "min_side_m": MIN_SIDE_M, "edge_merge_tol_m": EDGE_MERGE_TOL,
            "fill_prefix": FILL_PREFIX}


def draft_room(document: dict[str, object]) -> Room:
    scene = document.get("scene")
    room = scene.get("room_m") if isinstance(scene, dict) else None
    if not isinstance(room, dict):
        raise ZoneCutError(ROOM_ERROR)
    values = [room.get(key) for key in ("Lx", "Ly", "Lz")]
    if not all(isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value > 0
               for value in values):
        raise ZoneCutError(ROOM_ERROR)
    lx, ly, lz = (float(cast(float, value)) for value in values)
    return Room(Lx=lx, Ly=ly, Lz=lz)


def _old_entries(document: dict[str, object], wall: str) -> list[dict[str, object]]:
    scene = cast(dict[str, object], document["scene"])
    zones = scene.get(ZONE_FIELD)
    entries = zones.get(wall) if isinstance(zones, dict) else None
    if not isinstance(entries, list) or not entries or not all(
            isinstance(entry, dict) and "material" in entry for entry in entries):
        raise ZoneCutError(SHAPE_ERROR)
    return cast(list[dict[str, object]], entries)


def _surface(entry: dict[str, object]) -> dict[str, object]:
    """切牆要一併保留材料與已設定的散射係數（#1272-3）。"""
    kept = {"material": entry["material"]}
    if entry.get("scattering") is not None:
        kept["scattering"] = entry["scattering"]
    return kept


def _old_rectangles(entries: Sequence[dict[str, object]]) -> list[MaterialBox]:
    """切之前這一面的矩形區（座標讀不出來的跳過，只拿來找材料與散射係數）。"""
    found = []
    for entry in entries:
        if entry.get("area") != "rectangle":
            continue
        u, v, identifier = entry.get("u_m"), entry.get("v_m"), entry.get("id")
        pairs = (u, v)
        if not isinstance(identifier, str) or not all(
                isinstance(pair, list | tuple) and len(pair) == 2
                and all(isinstance(n, int | float) and not isinstance(n, bool) and math.isfinite(n) for n in pair)
                for pair in pairs):
            continue
        box = Box(id=identifier, u_m=(float(cast(list[float], u)[0]), float(cast(list[float], u)[1])),
                  v_m=(float(cast(list[float], v)[0]), float(cast(list[float], v)[1])))
        found.append((box, _surface(entry)))
    return found


def _distance(box: Box, u: float, v: float) -> float:
    du = max(box.u_m[0] - u, 0.0, u - box.u_m[1])
    dv = max(box.v_m[0] - v, 0.0, v - box.v_m[1])
    return math.hypot(du, dv)


def _source_at(rectangles: Sequence[MaterialBox], u: float, v: float,
               whole: dict[str, object]) -> tuple[str, dict[str, object]]:
    """同物理查點，左閉右開，牆最外緣收右端點（#1104 r1-3）。
    交點若按輸入順序挑分區，換一下分區排列就可能換料。
    超出舊外框先拉回，有空洞取最近區，沒有矩形則取整面區。"""
    if not rectangles:
        return WHOLE_WALL_KEY, whole
    width = max(box.u_m[1] for box, _ in rectangles)
    height = max(box.v_m[1] for box, _ in rectangles)
    u, v = min(max(u, 0.0), width), min(max(v, 0.0), height)
    owned = [(box, material) for box, material in rectangles
             if (box.u_m[0] <= u < box.u_m[1] or u == box.u_m[1] == width)
             and (box.v_m[0] <= v < box.v_m[1] or v == box.v_m[1] == height)]
    box, material = owned[0] if owned else min(rectangles, key=lambda item: _distance(item[0], u, v))
    return box.id, material


def _split_lines(start: float, end: float, edges: Iterable[float]) -> list[float]:
    """沿舊補滿區切線，跳過離端點或已選切線太近的邊，避免留下窄條（#1468）。"""
    reach = MIN_SIDE_M - EDGE_MERGE_TOL
    lines = [start]
    for edge in sorted(set(edges)):
        if edge - lines[-1] >= reach and end - edge >= reach:
            lines.append(edge)
    return [*lines, end]


def _wall_default(rectangles: Sequence[MaterialBox], settings: Mapping[str, object] | None,
                  width: float, height: float, whole: dict[str, object]) -> tuple[str, dict[str, object]]:
    """刪到沒有框時取一致的舊自動區；不同則只在舊自動區裡查牆中心，全是畫框才查全部舊區（#1104）。"""
    autos = [(box, surface) for box, surface in rectangles if is_fill_id(box.id)]
    if not autos:
        return _source_at(rectangles, width / 2, height / 2, whole)
    first, surface = autos[0]
    key = surface_key(first.id, surface, settings)
    if any(surface_key(box.id, other, settings) != key for box, other in autos[1:]):
        return _source_at(autos, width / 2, height / 2, whole)
    return first.id, surface


def _kept_apart(result: FillResult, rectangles: Sequence[MaterialBox], whole: dict[str, object],
                settings: Mapping[str, object] | None, *, keep_fill_ids: bool = False) -> FillResult:
    """沿舊補滿區的邊切成格，按材料、散射與做法併格（先沿 u 併最長，再往 v 疊）。搬門窗時只併同一舊區的格。"""
    # 空出的舊畫框不另切出窄條，交由 _inherited 按共邊找材料。
    rectangles = [(box, surface) for box, surface in rectangles if is_fill_id(box.id)]
    if not rectangles:
        return result
    def key(source: str, surface: dict[str, object]) -> str:
        return source if keep_fill_ids else surface_key(source, surface, settings)
    drawn = [zone for zone in result.zones if zone.id not in result.filled_ids]
    pieces: list[tuple[float, float, float, float]] = []
    for zone in result.zones:
        if zone.id not in result.filled_ids:
            continue
        (u0, u1), (v0, v1) = zone.u_m, zone.v_m
        us = _split_lines(u0, u1, (edge for box, _ in rectangles for edge in box.u_m))
        vs = _split_lines(v0, v1, (edge for box, _ in rectangles for edge in box.v_m))
        cells = [[key(*_source_at(rectangles, (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2, whole))
                  for j in range(len(vs) - 1)] for i in range(len(us) - 1)]
        taken = [[False] * (len(vs) - 1) for _ in range(len(us) - 1)]
        for j in range(len(vs) - 1):
            for i in range(len(us) - 1):
                if taken[i][j]:
                    continue
                i_end = i
                while i_end + 1 < len(us) - 1 and not taken[i_end + 1][j] and cells[i_end + 1][j] == cells[i][j]:
                    i_end += 1
                j_end = j
                while j_end + 1 < len(vs) - 1 and all(not taken[k][j_end + 1] and cells[k][j_end + 1] == cells[i][j]
                                                      for k in range(i, i_end + 1)):
                    j_end += 1
                for k in range(i, i_end + 1):
                    for m in range(j, j_end + 1):
                        taken[k][m] = True
                pieces.append((us[i], us[i_end + 1], vs[j], vs[j_end + 1]))
    used = {zone.id for zone in drawn}
    filled: list[Box] = []
    counter = 0
    for u0, u1, v0, v1 in pieces:
        counter += 1
        while f"{FILL_PREFIX}{counter}" in used:
            counter += 1
        filled.append(Box(id=f"{FILL_PREFIX}{counter}", u_m=(u0, u1), v_m=(v0, v1)))
    return FillResult(zones=(*drawn, *filled), filled_ids=tuple(box.id for box in filled), problems=())


def _refuse_outside_changes(wall: str, result: FillResult, rectangles: Sequence[MaterialBox], whole: dict[str, object],
                            sources: Mapping[str, tuple[str, dict[str, object]]], drawn: Sequence[Box],
                            settings: Mapping[str, object] | None, *, fill_ids: Mapping[str, str] | None = None) -> None:
    """新舊框以外維持原材料、散射與做法，避免跳過太近的舊分界時偷偷換料。
    搬門窗時也盡量保留原本分界。"""
    autos = [(box, surface) for box, surface in rectangles if is_fill_id(box.id)]
    if not autos:
        return
    old_drawn = {box.id: box for box, _ in rectangles if not is_fill_id(box.id)}
    kept = [*old_drawn.values(), *drawn]

    def key(source: str, surface: dict[str, object]) -> str:
        return source if fill_ids is not None else surface_key(source, surface, settings)

    def lines(low: float, high: float, edges: Iterable[float]) -> list[float]:
        return sorted({low, high, *(edge for edge in edges if low < edge < high)})

    marks: list[tuple[Box, str, str]] = []
    for zone in result.zones:
        if zone.id not in result.filled_ids:
            continue
        new_source, new_surface = sources[zone.id]
        us = lines(*zone.u_m, (edge for box, _ in autos for edge in box.u_m))
        us = lines(*zone.u_m, (*us, *(edge for box in kept for edge in box.u_m)))
        vs = lines(*zone.v_m, (edge for box, _ in autos for edge in box.v_m))
        vs = lines(*zone.v_m, (*vs, *(edge for box in kept for edge in box.v_m)))
        for u0, u1 in zip(us, us[1:]):
            for v0, v1 in zip(vs, vs[1:]):
                if u1 - u0 <= EDGE_MERGE_TOL or v1 - v0 <= EDGE_MERGE_TOL:
                    continue
                u, v = (u0 + u1) / 2, (v0 + v1) / 2
                if any(box.u_m[0] <= u <= box.u_m[1] and box.v_m[0] <= v <= box.v_m[1] for box in kept):
                    continue
                old_source, old_surface = _source_at(rectangles, u, v, whole)
                if key(old_source, old_surface) == key(new_source, new_surface):
                    continue
                join_marks(marks, Box(id=zone.id, u_m=(u0, u1), v_m=(v0, v1)), old_source, new_source)
    if not marks:
        return
    height = max(box.v_m[1] for box in result.zones)
    if fill_ids is not None:
        autos_by_id = {box.id: (box, surface) for box, surface in autos}
        moves = [(old_drawn[box.id], box) for box in drawn if box.id in old_drawn and old_drawn[box.id] != box]
        retained = set(fill_ids.values())
        marks = [(box, old, new) for box, old, new in marks
                 if not _opening_seam_can_follow(box, old, new, autos_by_id, retained, moves, settings, height,
                                                 absorbs=old not in retained and fill_ids[box.id] == new)]
    change = "併入「{new}」" if fill_ids is not None else "換成「{new}」的材料或做法"
    problems = [f"牆面 {wall}：這一刀會把框外 u {box.u_m[0]:.3f}–{box.u_m[1]:.3f}、v {box.v_m[0]:.3f}–{box.v_m[1]:.3f} 公尺那一塊從「{old}」"
                f"{change.format(new=new)}（舊的分界離新框不到最小邊 {MIN_SIDE_M:g} 公尺，切不出那一條）；"
                f"請把框邊對齊舊的分界，或離開至少 {MIN_SIDE_M:g} 公尺" for box, old, new in marks]
    if problems:
        outside = [box for box, _, _ in marks]
        # 全高窄條沿用原提示，門窗局部碰到分界時由畫面顯示短句。
        raise ZoneCutError(
            "；".join(problems), problems, outside=outside,
            display_error=(f"門窗太靠近分區邊界，請貼齊邊界或留出最小邊 {MIN_SIDE_M:g} 公尺。"
                           if fill_ids is not None else None),
            opening_near_partition=fill_ids is not None and any(box.v_m != (0.0, height) for box in outside),
        )


def _shared_edge_length(first: Box, second: Box) -> float:
    """共邊總長；邊的位置用既有容差認，角點的重疊長度為零。"""
    du = max(0.0, min(first.u_m[1], second.u_m[1]) - max(first.u_m[0], second.u_m[0]))
    dv = max(0.0, min(first.v_m[1], second.v_m[1]) - max(first.v_m[0], second.v_m[0]))
    vertical = dv if min(abs(first.u_m[0] - second.u_m[1]), abs(first.u_m[1] - second.u_m[0])) <= EDGE_MERGE_TOL else 0.0
    horizontal = du if min(abs(first.v_m[0] - second.v_m[1]), abs(first.v_m[1] - second.v_m[0])) <= EDGE_MERGE_TOL else 0.0
    return vertical + horizontal


def _opening_seam_can_follow(strip: Box, old: str, new: str, autos: Mapping[str, MaterialBox],
                             retained: set[str], moves: Sequence[tuple[Box, Box]],
                             settings: Mapping[str, object] | None, height: float, *, absorbs: bool) -> bool:
    """舊框延長線兩側都須保住代號，包含沿延長線分居兩側、沒有直接共邊的區。
    固定區的窄條可併回。搜尋區優先各自保號；門擠掉原區、窄條併入保號鄰區時也可放行。"""
    if old not in autos or new not in autos or not too_small(strip):
        return False
    old_fill, old_surface = autos[old]
    new_fill, new_surface = autos[new]
    if surface_key(old, old_surface, settings) != surface_key(new, new_surface, settings):
        return False
    setting = settings.get(old) if settings else None
    mode = setting.get("mode") if isinstance(setting, dict) else None
    fixed = setting is None or mode == DEFAULT_MODE
    both_retained = old in retained and new in retained
    for before, after in moves:
        if mode == "search" and (both_retained or absorbs) and window_seam_meets_frame(
                strip, old_fill, new_fill, before, after, MIN_SIDE_M, EDGE_MERGE_TOL):
            return True
        search_follows = mode == "search" and (both_retained or (
            absorbs and after.v_m[1] < height - EDGE_MERGE_TOL
            and door_covers_part_of_fill(after, old_fill, EDGE_MERGE_TOL)
        ))
        if door_head_strip(strip, old_fill, new_fill, before, after, MIN_SIDE_M, EDGE_MERGE_TOL):
            follows = search_follows and head_seam_meets_frame(
                strip, old_fill, new_fill, before, after, EDGE_MERGE_TOL,
            )
            if fixed or follows:
                return True
        # 畫到牆頂的框沿用既有窄條判斷；有門楣的框才會留下分段的門側延長線。
        head_absorbs = mode == "search" and absorbs and frame_splits_head_fill(strip, old_fill, after, EDGE_MERGE_TOL)
        if (fixed or search_follows or head_absorbs) and after.v_m[1] < height - EDGE_MERGE_TOL:
            if sliding_floor_door(before, after, EDGE_MERGE_TOL) and side_seam_meets_frame(
                    strip, old_fill, new_fill, after, MIN_SIDE_M, EDGE_MERGE_TOL):
                return True
        if not both_retained:
            continue
        for span, old_span, new_span, fill_old, fill_new in zip(
                (strip.u_m, strip.v_m), (before.u_m, before.v_m), (after.u_m, after.v_m),
                (old_fill.u_m, old_fill.v_m), (new_fill.u_m, new_fill.v_m)):
            if span[1] - span[0] >= MIN_SIDE_M - EDGE_MERGE_TOL:
                continue
            for start, end in (span, span[::-1]):
                if (any(abs(start - edge) <= EDGE_MERGE_TOL for edge in old_span)
                        and any(abs(end - edge) <= EDGE_MERGE_TOL for edge in new_span)
                        and across_seam(fill_old, fill_new, start, EDGE_MERGE_TOL)):
                    return True
    return False


def _freed_source(zone: Box, fills: Sequence[MaterialBox],
                  settings: Mapping[str, object] | None, *,
                  freed_from: list[dict[str, object]] | None = None) -> tuple[str, dict[str, object]] | None:
    """沒蓋到舊自動區的空塊接共邊最長者；並列照 C-6 合計舊區面積，再照補滿的 v、u 遞增順序。"""
    neighbours = [(box, surface, _shared_edge_length(zone, box)) for box, surface in fills]
    longest = max((length for _, _, length in neighbours), default=0.0)
    if longest == 0.0:
        return None
    tied = [(box, surface) for box, surface, length in neighbours if length > 0.0 and longest - length <= EDGE_MERGE_TOL]
    # 同 zone_fill._free_blocks：由下往上、同排由左往右；同起點再比上緣、右緣與代號，避免輸入順序左右結果。
    tied.sort(key=lambda item: (item[0].v_m[0], item[0].u_m[0], item[0].v_m[1], item[0].u_m[1], item[0].id))
    first, surface = _largest_surface_group(None, tied, settings)
    # 只有原本會因異材或異做法並列而拒收的空塊才附來源；其餘回覆維持原位元組。
    if freed_from is not None and len({surface_key(box.id, other, settings) for box, other in tied}) > 1:
        freed_from.append({"u_m": list(zone.u_m), "v_m": list(zone.v_m), "source": first.id})
    return first.id, surface


def _largest_surface_group(zone: Box | None, overlapping: Sequence[MaterialBox],
                           settings: Mapping[str, object] | None) -> MaterialBox:
    """同材料、散射與設定合計占最多的組；組內取面積最大者，並列保留傳入順序。空位（zone=None）比舊區整塊面積。"""
    groups: dict[str, list[tuple[Box, dict[str, object], float]]] = {}
    for box, surface in overlapping:
        area = ((box.u_m[1] - box.u_m[0]) * (box.v_m[1] - box.v_m[0]) if zone is None else
                (min(zone.u_m[1], box.u_m[1]) - max(zone.u_m[0], box.u_m[0]))
                * (min(zone.v_m[1], box.v_m[1]) - max(zone.v_m[0], box.v_m[0])))
        groups.setdefault(surface_key(box.id, surface, settings), []).append((box, surface, area))
    group = max(groups.values(), key=lambda members: sum(area for _, _, area in members))
    box, surface, _ = max(group, key=lambda member: member[2])
    return box, surface


def _inherited(result: FillResult, rectangles: Sequence[MaterialBox], whole: dict[str, object],
               settings: Mapping[str, object] | None = None, *,
               freed_from: list[dict[str, object]] | None = None,
               uniform: MaterialBox | None = None) -> dict[str, tuple[str, dict[str, object]]]:
    """畫框與尺寸調整用同一份歸屬：原來畫的框認代號；自動補滿的框認同材料與設定合計面積最大的舊自動區組（``_kept_apart`` 併格就是
    照它併的，一塊裡每一格的材料與做法都一樣）。整塊在舊框空位時接共邊最長的舊自動區，沒共邊才認中心所在的原區。
    修前一律認中心：框改小或刪掉，空出來的地方跟旁邊的自動區併成一塊、中心落在舊框裡，整塊連框外那一區都換成舊框的材料
    （逐塊審主線第五步複審第三輪：框 u 1–3 改成 2.5–3，從沒動過的 u 0–1 也從 12000 變 20000）。"""
    old = {box.id: material for box, material in rectangles}
    fills = [(box, material) for box, material in rectangles if is_fill_id(box.id)]
    sources = {}
    for zone in result.zones:
        if uniform is not None and zone.id in result.filled_ids:
            sources[zone.id] = (uniform[0].id, uniform[1])
            continue
        if zone.id not in result.filled_ids and zone.id in old:
            sources[zone.id] = (zone.id, old[zone.id])
            continue
        overlapping = [(box, material) for box, material in fills
                       if min(zone.u_m[1], box.u_m[1]) - max(zone.u_m[0], box.u_m[0]) > EDGE_MERGE_TOL
                       and min(zone.v_m[1], box.v_m[1]) - max(zone.v_m[0], box.v_m[0]) > EDGE_MERGE_TOL]
        if zone.id in result.filled_ids and overlapping:
            box, material = _largest_surface_group(zone, overlapping, settings)
            sources[zone.id] = (box.id, material)
        else:
            neighbour = _freed_source(zone, fills, settings, freed_from=freed_from) if zone.id in result.filled_ids else None
            sources[zone.id] = neighbour or _source_at(rectangles, sum(zone.u_m) / 2, sum(zone.v_m) / 2, whole)
    return sources


def _fill_ids_after_move(result: FillResult, rectangles: Sequence[MaterialBox],
                         sources: Mapping[str, tuple[str, dict[str, object]]]) -> dict[str, str]:
    """舊自動區留給與原區重疊最多的那一塊。另切的塊用新的代號，跳過這一刀前所有的代號。"""
    previous = {box.id: box for box, _ in rectangles if is_fill_id(box.id)}
    retained: dict[str, tuple[float, str]] = {}
    for zone in result.zones:
        if zone.id not in result.filled_ids:
            continue
        source = sources[zone.id][0]
        old = previous.get(source)
        if old is None:
            continue
        du = min(zone.u_m[1], old.u_m[1]) - max(zone.u_m[0], old.u_m[0])
        dv = min(zone.v_m[1], old.v_m[1]) - max(zone.v_m[0], old.v_m[0])
        if du > EDGE_MERGE_TOL and dv > EDGE_MERGE_TOL and du * dv > retained.get(source, (0.0, ""))[0]:
            retained[source] = (du * dv, zone.id)
    ids = {zone_id: source for source, (_, zone_id) in retained.items()}
    counter = 0
    for zone_id in result.filled_ids:
        if zone_id in ids:
            continue
        counter += 1
        while f"{FILL_PREFIX}{counter}" in previous:
            counter += 1
        ids[zone_id] = f"{FILL_PREFIX}{counter}"
    return ids


def _pull(value: float, edges: list[float]) -> float:
    for edge in edges:
        if abs(value - edge) <= EDGE_MERGE_TOL:
            return edge
    edges.append(value)
    return value


def _pulled(boxes: Sequence[CutBox], width: float, height: float) -> list[Box]:
    """離牆邊或先出現的邊不到容差的邊，拉到那條邊的原值；牆邊先排，所以貼牆的框正好等於牆寬。"""
    u_edges, v_edges = [0.0, width], [0.0, height]
    return [Box(id=box.id, u_m=(_pull(box.u_m[0], u_edges), _pull(box.u_m[1], u_edges)),
                v_m=(_pull(box.v_m[0], v_edges), _pull(box.v_m[1], v_edges))) for box in boxes]


def too_small(box: Box) -> bool:
    return min(box.u_m[1] - box.u_m[0], box.v_m[1] - box.v_m[0]) < MIN_SIDE_M - EDGE_MERGE_TOL


def snap_edges(box: CutBox, others: Sequence[CutBox], width: float, height: float) -> CutBox:
    """網頁送框之前的吸邊：框的每一條邊，離牆邊或這一面別的畫框的邊差大於 0、又不到「最小邊扣容差」，就貼到最近的那一條
    （一樣近留先找到的：0、牆寬或牆高，再照別框的順序）。

    跟 ``src/aosr/gui/static/elevation.js`` 的 ``snapEdges`` 是同一把（畫新框、搬框先過它才送 ``/api/zone-cut``；打數字改框只吸改到的邊，見 :func:`snap_changed_edges`），
    改一邊要改兩邊；``test_gui_zone_symmetry_browser`` 有一題拿同一批框兩邊各算一次比。伺服器這一份只給
    「左右對稱」列切法時算「照打數字網頁會送出哪個框」，切牆面本身不吸。"""
    reach = MIN_SIDE_M - EDGE_MERGE_TOL

    def snap_one(value: float, targets: Sequence[float]) -> float:
        best, gap = value, reach
        for target in targets:
            distance = abs(value - target)
            if 0 < distance < gap:
                best, gap = target, distance
        return best

    u_targets = [0.0, width, *(edge for other in others for edge in other.u_m)]
    v_targets = [0.0, height, *(edge for other in others for edge in other.v_m)]
    return CutBox(id=box.id, u_m=(snap_one(box.u_m[0], u_targets), snap_one(box.u_m[1], u_targets)),
                  v_m=(snap_one(box.v_m[0], v_targets), snap_one(box.v_m[1], v_targets)))


def snap_changed_edges(box: CutBox, current: CutBox | None, others: Sequence[CutBox], width: float, height: float) -> CutBox:
    """打數字改一個已有的框（``elevation.js`` 的 ``editSelected``）：只吸這一次改到的邊，跟 ``current`` 差不到
    ``EDGE_MERGE_TOL`` 的邊照原值；``current`` 是 None（畫新框）四邊都吸，同 :func:`snap_edges`（#1104 r1-2）。"""
    snapped = snap_edges(box, others, width, height)
    if current is None:
        return snapped

    def edge(typed: tuple[float, float], old: tuple[float, float], moved: tuple[float, float], index: int) -> float:
        return old[index] if abs(typed[index] - old[index]) <= EDGE_MERGE_TOL else moved[index]

    return CutBox(id=box.id, u_m=(edge(box.u_m, current.u_m, snapped.u_m, 0), edge(box.u_m, current.u_m, snapped.u_m, 1)),
                  v_m=(edge(box.v_m, current.v_m, snapped.v_m, 0), edge(box.v_m, current.v_m, snapped.v_m, 1)))


def _check_drawn(wall: str, boxes: Sequence[Box]) -> None:
    for box in boxes:
        if is_fill_id(box.id):
            raise ZoneCutError(f"牆面 {wall} 分區 {box.id}：畫的框代號不能是 {FILL_PREFIX} 接數字（那是自動補滿用的）")
        if too_small(box):
            raise ZoneCutError(f"牆面 {wall} 分區 {box.id}：框的寬或高不到最小邊 {MIN_SIDE_M:g} 公尺")


def cut_wall(document: dict[str, object], wall: WallName, boxes: Sequence[CutBox],
             settings: Mapping[str, Mapping[str, object]] | None = None, *, keep_fill_ids: bool = False) -> dict[str, object]:
    """切一面牆，回 ``zones``（這一面新的分區清單）、``filled_ids``（自動補的代號）、``inherited``（每一塊沿用誰的材料）。
    ``settings`` 是網頁每一面每一區記的做法（牆 → 區代號 → 設定）：框外重補時做法不同的區不併。"""
    room = draft_room(document)
    entries = _old_entries(document, wall)
    width, height = wall_size_m(room, wall)
    drawn = _pulled(boxes, width, height)
    _check_drawn(wall, drawn)
    previous = _old_rectangles(entries)
    whole = _surface(entries[0])
    wall_settings = settings.get(wall) if settings else None
    if not drawn:
        source, surface = _wall_default(previous, wall_settings, width, height, whole)
        return {"zones": [{"area": "whole_wall", **deepcopy(surface)}], "filled_ids": [],
                "inherited": {WHOLE_WALL_KEY: source}}
    # 窄條自己判（最小邊扣掉容差：0.7 − 0.5 在浮點不到 0.2，不能因此說它太窄），補滿只管不重疊、不留空。
    result = fill_wall(wall, width, height, drawn, min_side_m=0.0)
    if result.problems:
        from aosr.gui.zone_block_names import cut_display_problems

        display = ("門窗超出牆面或互相重疊，請移開一點。" if keep_fill_ids
                   else cut_display_problems(document, room, wall, result.problems))
        raise ZoneCutError("；".join(result.problems), result.problems, display_error=display)
    uniform = uniform_fill_source(previous, wall_settings) if keep_fill_ids else None
    if uniform is None:
        result = _kept_apart(result, previous, whole, wall_settings, keep_fill_ids=keep_fill_ids)
    thin = [zone for zone in result.zones if zone.id in result.filled_ids and too_small(zone)]
    if thin:
        problems = [f"牆面 {wall}：補滿後剩一條 u {box.u_m[0]:.3f}–{box.u_m[1]:.3f}、v {box.v_m[0]:.3f}–{box.v_m[1]:.3f} 公尺的窄條，"
                    f"比最小邊 {MIN_SIDE_M:g} 公尺還窄；請把畫的框貼齊牆邊或鄰框，或離開至少 {MIN_SIDE_M:g} 公尺" for box in thin]
        raise ZoneCutError(
            "；".join(problems), problems, thin,
            display_error=(f"門窗太靠近牆邊或鄰框，請貼齊或留出最小邊 {MIN_SIDE_M:g} 公尺。"
                           if keep_fill_ids else None),
        )
    freed: list[dict[str, object]] = []
    sources = _inherited(result, previous, whole, wall_settings, freed_from=freed, uniform=uniform)
    preserve_ids = keep_fill_ids and uniform is None
    fill_ids = _fill_ids_after_move(result, previous, sources) if preserve_ids else {}
    if uniform is None:
        _refuse_outside_changes(wall, result, previous, whole, sources, drawn, wall_settings,
                                fill_ids=fill_ids if preserve_ids else None)
    zones: list[dict[str, object]] = []
    inherited: dict[str, str] = {}
    for zone in result.zones:
        source, surface = sources[zone.id]
        identifier = fill_ids.get(zone.id, zone.id)
        inherited[identifier] = source
        zones.append({"area": "rectangle", "id": identifier, "u_m": list(zone.u_m), "v_m": list(zone.v_m),
                      **deepcopy(surface)})
    try:
        # 只核這一面的蓋滿與不重疊（同方案那一把精確判法）；材料參數不在這裡核。
        validate_surface_partition(room, {wall: tuple(RectangleZone.model_construct(
            area="rectangle", id=zone.id, u_m=zone.u_m, v_m=zone.v_m) for zone in result.zones)})
    except ValidationError as exc:
        raise ZoneCutError("；".join(str(error["msg"]) for error in exc.errors())) from exc
    return {"zones": zones, "filled_ids": [fill_ids.get(key, key) for key in result.filled_ids], "inherited": inherited,
            **({"freed_from": freed} if freed else {})}


type Span = tuple[tuple[float, float], tuple[float, float]]


def _surface_at(zones: Sequence[dict[str, object]], width: float, height: float, u: float, v: float) -> dict[str, object] | None:
    for zone in zones:
        span = ((0.0, width), (0.0, height)) if zone.get("area") == "whole_wall" else (zone.get("u_m"), zone.get("v_m"))
        (u0, u1), (v0, v1) = cast(Span, span)
        if u0 < u < u1 and v0 < v < v1:
            return _surface(zone)
    return None


def changes_outside(document: dict[str, object], wall: WallName, zones: Sequence[dict[str, object]],
                    spared: Sequence[Span]) -> bool:
    """重切這一面後，``spared``（這一次畫、搬、刪的框）以外的地方有沒有哪裡材料或散射係數變了（Astra 補審 #1272-1）。
    重切會整面重補框外的區，新補的一塊跨過兩種舊材料時只認中心那一種，另一半就默默換了材料。切前切後的區邊與
    ``spared`` 的邊一起把牆切成格子，逐格比中心點；讀不出位置的舊區不比。"""
    width, height = wall_size_m(draft_room(document), wall)
    before = _old_entries(document, wall)
    spans = [cast(Span, ((0.0, width), (0.0, height)) if zone.get("area") == "whole_wall" else (zone.get("u_m"), zone.get("v_m")))
             for zone in (*before, *zones)]
    spans = [span for span in spans if all(isinstance(pair, list | tuple) and len(pair) == 2 for pair in span)]
    us = sorted({0.0, width, *(edge for span in (*spans, *spared) for edge in span[0])})
    vs = sorted({0.0, height, *(edge for span in (*spans, *spared) for edge in span[1])})
    for (u0, u1), (v0, v1) in ((pair_u, pair_v) for pair_u in zip(us, us[1:]) for pair_v in zip(vs, vs[1:])):
        u, v = (u0 + u1) / 2, (v0 + v1) / 2
        if any(a < u < b and c < v < d for (a, b), (c, d) in spared):
            continue
        old = _surface_at(before, width, height, u, v)
        if old is not None and old != _surface_at(zones, width, height, u, v):
            return True
    return False


def _drawn(document: dict[str, object], wall: str) -> list[CutBox]:
    return [CutBox(id=box.id, u_m=box.u_m, v_m=box.v_m) for box, _ in _old_rectangles(_old_entries(document, wall))
            if not is_fill_id(box.id)]


class MirrorChangeError(ZoneCutError):
    """送來的差異與牆上的框對不上。"""


def _changed_boxes(body: ZoneCut, change: MirrorChange) -> tuple[str, list[CutBox]]:
    """核對改前、改後及所有旁框；舊框留在原來的次序，免得改到別區的代號或吸邊。"""
    before, after = change.before, change.after
    active = after or before
    if active is None or (before and before.id != active.id) or (change.complete and before != after):
        raise MirrorChangeError("改框前後的代號或補畫的位置對不上，請重新選框")
    old = _drawn(body.scheme, body.wall)
    expected = {box.id: box for box in old}
    if expected.get(active.id) != before:
        raise MirrorChangeError("原來的框已改變，請重新選取這一區")
    if after:
        expected[active.id] = after
    else:
        del expected[active.id]
    if len(body.boxes) != len(expected) or {box.id: box for box in body.boxes} != expected:
        raise MirrorChangeError("送出的切法還改到其他區，請重新選框")
    return active.id, list(expected.values())


def _source_cut(body: ZoneCut, change: MirrorChange, key: str, source: list[CutBox],
                reason: str = "", other: str = "", fix: str = "", *, preview: bool = False) -> dict[str, object]:
    """鏡像不能切時仍套用手畫的那一面；補畫只動鏡像，失敗時兩面都保留。"""
    walls = {} if change.complete else {body.wall: cut_wall(body.scheme, body.wall, source, body.zone_settings)}
    if preview:
        return {"reason": reason, "other": other}
    verb = "畫" if change.after else "刪"
    if change.after is None:
        fix = "原來選的框已刪除。若也要刪另一邊，請選取那一塊再刪。"
    message = f"另一邊沒有跟著{verb}：{{first}} {reason}。{fix}" if reason else ""
    return {"walls": walls, "message": message, "first": f"{body.wall}@{key}", "other": other}


def _place_partner(peers: list[CutBox], partner_id: str | None, u: tuple[float, float],
                   v: tuple[float, float]) -> tuple[list[CutBox], str]:
    used = {box.id for box in peers}
    key = partner_id or next(f"z{i}" for i in range(1, len(used) + 2) if f"z{i}" not in used)
    mirrored = CutBox(id=key, u_m=u, v_m=v)
    if partner_id is None:
        return [*peers, mirrored], key
    return [mirrored if b.id == partner_id else b for b in peers], key


def _follow_mirror(change: MirrorChange, partner: str | None, before_refused: Callable[[], bool]) -> bool:
    """新畫或補畫會找另一邊；搬動落單框時，只有原先因幾何放不下的框才重試（``before_refused``：:func:`_before_refused`）。"""
    if change.before is None or change.complete:
        return partner is None
    if partner:
        return True
    return change.after is not None and before_refused()


def _before_refused(body: ZoneCut, change: MirrorChange, frame: Frame, shape: ZoneFrame) -> bool:
    """搬動前那一框的鏡像當初是不是因為放不下才落單：鏡像本身超出牆面、跨軸（``mirror_refusal``），或照鏡子翻過去切那一面
    才發現補滿會剩窄條（Astra 補審 #1275 第 1 條原文：「漏掉切牆時才發現的窄縫」）。翻過去會壓到別的框不算：對面本來就畫了
    別的框（可能是刻意不對稱），搬動這一框不替它長出鏡像。試切用搬動前的位置；那一面在舊位置就切不成、剩窄條（例如房間調矮後
    上方已有窄條），照「原本就被拒」算，不讓切牆錯誤（``ZoneCutError``）漏成 400。只看幾何，對面的實測阻抗草稿不算。"""
    from aosr.gui.zone_symmetry import ZoneFrame

    assert change.before is not None
    before = ZoneFrame(shape.surface, shape.wall, change.before.u_m, change.before.v_m)
    if frame.mirror_refusal(before) is not None:
        return True
    destination, u, v = frame.mirrored(before)
    target = cast(WallName, destination)
    try:
        boxes, _ = _place_partner(_drawn(body.scheme, target), None, u, v)
        cut_wall(body.scheme, target, boxes, body.zone_settings)
    except ZoneCutError as exc:
        return bool(exc.thin)
    except ValidationError:
        return False
    return False


def _edit_without_axis(body: ZoneCut, change: MirrorChange, problem: str) -> str:
    name = {"left": LEFT, "right": RIGHT}.get(change.previous_pair or "") or draft_wall_words(body.scheme)[body.wall]
    if name in (LEFT, RIGHT):
        other = RIGHT if name == LEFT else LEFT
        return f"只改了{name}，{other}沒跟著改：{problem}"
    return f"只改了選取的框，另一邊沒跟著改：{problem}"


def _try_mirror(body: ZoneCut, change: MirrorChange, *, preview: bool = False, repair: bool = False) -> dict[str, object]:
    """檢查鏡像畫框。拖曳預覽只回放置判決；放開才切牆、回傳新的分區。"""
    from aosr.gui.zone_symmetry import Frame, ZoneFrame, drawn_partners, same_frame, symmetry_axis

    wall, doc = body.wall, body.scheme
    key, source = _changed_boxes(body, change)
    source_only = partial(_source_cut, body, change, key, source, preview=preview)
    editing = change.before is not None and not change.complete
    try:
        scheme = checked_scheme(doc)
    except SchemeProblemsError as exc:
        if editing and change.previous_pair == "unpaired":
            return source_only()
        problem = exc.first_fix()
        if preview:
            return source_only(problem)
        message = _edit_without_axis(body, change, problem) if editing else f"另一邊沒有跟著畫：{problem}"
        return {**source_only(), "invalid_scheme": True, "message": message}
    axis = symmetry_axis(scheme)
    if isinstance(axis, str):
        if editing and change.previous_pair == "unpaired":
            return source_only()
        if editing:
            return source_only(axis) if preview else {**source_only(), "invalid_scheme": True, "message": _edit_without_axis(body, change, axis)}
        return source_only(axis, fix="請調整喇叭或主位，再選框按「補畫另一邊」。")
    frame = Frame(scheme, axis)
    active = change.after or change.before
    assert active is not None
    shape = ZoneFrame(f"{wall}@{key}", wall, active.u_m, active.v_m)
    partners = drawn_partners(scheme, frame, added=shape if change.before is None else None)
    partner = partners.get(shape.surface)
    if frame.side(wall) and not axis.centred and change.after:
        other = OPPOSITE[wall]
        if preview:
            return {**source_only(f"只切{frame.names[wall]}"), "single_wall": True}
        reply = source_only()
        if change.complete:
            result = "沒有補畫：鏡子不在正中"
        else:
            cuts = cast(dict[str, dict[str, list[object]]], reply["walls"])
            opposite = _old_entries(doc, other)
            remaining = "整面" if opposite[0]["area"] == "whole_wall" else f"{len(opposite)} 區"
            result = f"{frame.names[wall]}切成 {len(cuts[wall]['zones'])} 區，{frame.names[other]}仍是{remaining}"
        return {**reply, "reason": result, "message": result, "single_wall": True, "source_edit": editing}
    if not _follow_mirror(change, partner, partial(_before_refused, body, change, frame, shape)):
        if change.before is None and partner and not preview:
            return {**source_only(), "paired": partner, "left_wall": axis.left}
        return source_only()
    destination, u, v = frame.mirrored(shape)
    target = cast(WallName, destination)
    if change.after and same_frame(target, u, v, shape):
        reply = source_only()
        if partner:
            reply.update(message="{first_number} 現在跨在對稱軸正中，{other_number} 不再跟著它；要的話自己刪 {other_number}", other=partner)
        return {**reply, "centred": True}
    if change.after and (refused := frame.mirror_refusal(shape)):
        return {**source_only(refused[1]), "reason": refused[1], "refusal": refused[0]}
    reply = _cut_partner(body, change, source, partners, partner, target, u, v, preview=preview, repair=repair)
    if not preview and (reply.get("paired") or reply.get("completed")):
        reply["left_wall"] = axis.left
    return reply


def _cut_partner(body: ZoneCut, change: MirrorChange, source: list[CutBox], partners: dict[str, str],
                 partner: str | None, target: WallName, u: tuple[float, float], v: tuple[float, float],
                 *, preview: bool, repair: bool) -> dict[str, object]:
    from aosr.gui.zone_symmetry import ZoneFrame, overlap_area, same_frame

    wall, doc = body.wall, body.scheme
    active = change.after or change.before
    assert active is not None
    source_only = partial(_source_cut, body, change, active.id, source, preview=preview)
    if target in change.protected_walls:
        return source_only("的對面還有實測阻抗草稿", fix="請先套用或取消草稿，再補畫另一邊。")
    try:
        peers = source if target == wall else _drawn(doc, target)
    except ZoneCutError as exc:
        return source_only(f"對面的分區讀不出來（{exc}）", fix="請先檢查對面分區。")
    except ValidationError:
        return source_only("對面的既有框代號無法用來切牆", fix="請先修正對面框的代號，再補畫另一邊。")
    partner_id = partner.partition("@")[2] if partner else None
    boxes = [box for box in peers if box.id != partner_id]
    if change.after:
        for box in boxes:
            peer = ZoneFrame(f"{target}@{box.id}", target, box.u_m, box.v_m)
            if change.before and not change.complete and not partner and peer.surface not in partners and same_frame(target, u, v, peer):
                return {**source_only(), "paired": peer.surface}  # 鏡像位置已有另一塊。
            if overlap_area(u, v, peer):
                reply = source_only("照鏡子翻過去會壓到 {other}", f"{target}@{box.id}",
                                    "要另一邊的話，先把 {other} 改小或刪掉，再選 {first} 按「補畫另一邊」。")
                return {**reply, "blocked": {"wall": target, "u_m": u, "v_m": v}}
        if len(boxes) >= MAX_BOXES:
            return source_only("對面的畫框數量已滿", fix="請先刪除多餘的框，再補畫另一邊。")
        boxes, identifier = _place_partner(peers, partner_id, u, v)
    try:
        other_cut = cut_wall(doc, target, boxes, body.zone_settings)
    except ZoneCutError as exc:
        if repair:
            raise  # 試修保留分區問題，全部失敗時才一併換成畫面上的名稱。
        return source_only(f"翻過去切不成（{exc}）", fix="請調整框邊後再試。")
    spared = [(box.u_m, box.v_m) for box in (change.before, change.after) if box is not None and target == wall]
    spared += [(u, v)] + [(box.u_m, box.v_m) for box in peers if box.id == partner_id]
    if changes_outside(doc, target, cast(list[dict[str, object]], other_cut["zones"]), spared):
        return source_only("翻過去重切對面時，會改到框外別的區的材料",
                           fix="要的話請在對面自己畫這一塊。")
    walls = {} if target == wall or change.complete else {wall: cut_wall(doc, wall, source, body.zone_settings)}
    if preview:
        return {"reason": "", "paired": f"{target}@{identifier}" if change.after else None}
    walls[target] = other_cut
    if change.complete:
        return {"walls": walls, "completed": f"{target}@{identifier}"}
    if change.after is None:
        return {"walls": walls, "deleted_partner": partner}
    return {"walls": walls, "message": "", "paired": f"{target}@{identifier}"}


def cut_mirrored(body: ZoneCut, change: MirrorChange, *, preview: bool = False) -> dict[str, object]:
    """先判原操作。幾何不合時，從放開後的牆面試每種修法，保留能配對或自己置中的。"""
    from aosr.gui.zone_block_names import mirror_repair_failures
    from aosr.gui.zone_symmetry import Frame, ZoneFrame, symmetry_axis

    reply = _try_mirror(body, change, preview=preview)
    if "refusal" not in reply or not change.after:
        return reply
    wall = body.wall
    # 拒絕鏡像仍會切手畫的一面；舊夥伴留在原位，試修時也要把它當現場的框。
    scene = cast(dict[str, object], body.scheme["scene"])
    walls = dict(cast(dict[str, object], scene[ZONE_FIELD]))
    if not change.complete:
        changes = cast(dict[str, dict[str, object]], reply.get("walls", {}))
        if wall in changes:
            walls[wall] = changes[wall]["zones"]
        else:
            _, source = _changed_boxes(body, change)
            walls[wall] = cut_wall(body.scheme, wall, source, body.zone_settings)["zones"]
    document = {**body.scheme, "scene": {**scene, ZONE_FIELD: walls}}
    scheme = Scheme.model_validate(document)
    axis = symmetry_axis(scheme)
    assert not isinstance(axis, str)
    frame = Frame(scheme, axis)
    boxes = _drawn(document, wall)
    before = next(box for box in boxes if box.id == change.after.id)
    shape = ZoneFrame(f"{wall}@{before.id}", wall, before.u_m, before.v_m)
    repairs = []
    errors: list[ZoneCutError | dict[str, object]] = []
    for words, candidate in frame.repair_candidates(shape, str(reply["refusal"])):
        trial = MirrorChange(before=before, after=candidate, protected_walls=change.protected_walls)
        updated = [candidate if box.id == before.id else box for box in boxes]
        try:
            verdict = _try_mirror(ZoneCut(scheme=document, wall=wall, boxes=updated, mirror=trial, zone_settings=body.zone_settings),
                                  trial, preview=True, repair=True)
        except ZoneCutError as exc:
            errors.append(exc)
            continue
        if verdict.get("paired") or (reply["refusal"] == "跨軸" and verdict.get("centred")):
            repairs.append({**candidate.model_dump(), "action": words})
        else:
            errors.append(verdict)
    reason = str(reply["reason"])
    detail = ("，或".join(str(r["action"]) for r in reversed(repairs)) if repairs
              else mirror_repair_failures(document, scheme.scene.room_m, wall, errors))
    full = reason + "：" + detail
    if "message" in reply and not repairs:
        # 有試過放得下的修法時，提示列只留原因，修法由畫面用欄位數字寫一次（「改成：…」），不重複講兩種說法。
        reply["message"] = str(reply["message"]).replace(reason, full, 1)
    return {**reply, "reason": full, "cause": reason, "repairs": repairs}


async def zone_cut(request: Request) -> Response:
    try:
        body = ZoneCut.model_validate(await request.json())
    except (ValidationError, ValueError):
        return JSONResponse({"error": "切牆面的請求格式不完整：要有方案、哪一面牆與畫的框"}, status_code=400)
    try:
        if body.mirror is not None:
            draft_room(body.scheme)  # 跟一般切法同一把草稿驗證，再讀舊框（Astra 補審 #1272 第 7 條：修前缺 scene 回 500）
            return JSONResponse(cut_mirrored(body, body.mirror))
        return JSONResponse(cut_wall(body.scheme, body.wall, body.boxes, body.zone_settings, keep_fill_ids=body.keep_fill_ids))
    except ZoneCutError as exc:
        return JSONResponse({"error": str(exc), "problems": [{"text": text} for text in exc.problems],
                             **({"display_error": exc.display_error} if exc.display_error else {}),
                             **({"opening_near_partition": True} if exc.opening_near_partition else {}),
                             "thin": [{"u_m": list(box.u_m), "v_m": list(box.v_m)} for box in (*exc.thin, *exc.outside)]},
                            status_code=400)


async def zone_mirror_check(request: Request) -> Response:
    """拖曳時的鏡像預覽：跟放開後同一套判斷（``cut_mirrored``），只回放不放得下與原因，不切牆、不寫任何東西。"""
    try:
        body = ZoneCut.model_validate(await request.json())
    except (ValidationError, ValueError):
        return JSONResponse({"error": "鏡像預覽的請求格式不完整：要有方案、哪一面牆、畫的框與鏡像"}, status_code=400)
    if body.mirror is None:
        return JSONResponse({"error": "鏡像預覽要帶鏡像那一欄"}, status_code=400)
    try:
        draft_room(body.scheme)  # 草稿缺 scene 或房間沒填好照實回 400（Astra 補審 #1275 第 7 條：修前讀舊框回 500）
    except ZoneCutError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    try:
        return JSONResponse(cut_mirrored(body, body.mirror, preview=True))
    except MirrorChangeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except ZoneCutError as exc:
        return JSONResponse({"reason": f"這一面切不成（{exc.display_error or exc}）", "source_refused": True})


def _at_moving_edge(value: float, old: float, new: float) -> bool:
    # 邊長先相減，剛好 1 毫米的十進位輸入可能多出最後一位浮點誤差。
    return new != old and abs(value - old) <= RESIZE_EDGE_M + math.ulp(old)


def _anchored(rectangles: Sequence[MaterialBox], width: float, height: float, old_w: float,
              old_h: float) -> list[MaterialBox] | None:
    """貼著移動那一邊的區跟著伸縮，其餘不動（框的大小不變）；放不進新的牆面、縮得太窄或會碰到鄰區回 None（改整面照比例縮）。"""
    resized: list[MaterialBox] = []
    for box, material in rectangles:
        key = box.id
        u0, u1 = box.u_m
        v0, v1 = box.v_m
        new = Box(key, (u0, width if _at_moving_edge(u1, old_w, width) else u1),
                  (v0, height if _at_moving_edge(v1, old_h, height) else v1))
        if u0 >= width or v0 >= height or new.u_m[1] > width or new.v_m[1] > height:
            return None
        if (width < old_w or height < old_h) and too_small(new):
            return None
        if (u0 > 0 and _at_moving_edge(u0, old_w, width)) or (v0 > 0 and _at_moving_edge(v0, old_h, height)):
            return None
        resized.append((new, material))
    return resized


def _scaled(rectangles: Sequence[MaterialBox], width: float, height: float, old_w: float,
            old_h: float) -> list[MaterialBox]:
    """整面照比例縮放（房間改小、框放不進去時）：相鄰的區共用同一條邊，照同一個算式換算還是同一條，蓋滿不重疊照舊；
    原本貼著牆邊的那一條正好落在新的牆邊。縮完太窄的區照樣縮（03 的限制標紅，KKT 12-01：03 的問題不准擋 01 存檔）。"""
    def at(value: float, old: float, new: float) -> float:
        return value if old == new else new if value == old else value * new / old
    return [(Box(box.id, (at(box.u_m[0], old_w, width), at(box.u_m[1], old_w, width)),
                 (at(box.v_m[0], old_h, height), at(box.v_m[1], old_h, height))), material)
            for box, material in rectangles]


def _resize_wall(entries: list[dict[str, object]], wall: str, width: float, height: float) -> dict[str, object]:
    """方案座標沿房間正軸；每面用仍保留的分區外緣當舊尺寸。先照舊只動貼著移動那一邊的區；放不進新的牆面（房間改小、
    中間的框超出去）就整面照比例縮進牆內（回 ``scaled``），不叫人一區一區改；縮完太窄的區留給 03 標紅，不擋。"""
    rectangles = _old_rectangles(entries)
    if len(rectangles) != len(entries):
        raise ZoneCutError(SHAPE_ERROR)
    old_w = max(box.u_m[1] for box, _ in rectangles)
    old_h = max(box.v_m[1] for box, _ in rectangles)
    if (width, height) == (old_w, old_h):
        return {}
    resized = _anchored(rectangles, width, height, old_w, old_h)
    scaled = resized is None
    if resized is None:
        resized = _scaled(rectangles, width, height, old_w, old_h)
    # 跟畫框共用補滿。用調整後的矩形辨認原區，讓自動代號、材料和做法一起沿用；
    # 匯入的方案可能手動細分過補滿格，這些既有接縫也必須保留。
    moved = [box for box, _ in resized]
    drawn = [box for box in moved if not is_fill_id(box.id)]
    filled = fill_wall(wall, width, height, drawn, min_side_m=0.0)
    bounds = {(box.u_m, box.v_m) for box in moved}
    if {(box.u_m, box.v_m) for box in filled.zones} != bounds:
        filled = fill_wall(wall, width, height, moved, min_side_m=0.0)
    if filled.problems or any((box.u_m, box.v_m) not in bounds for box in filled.zones):
        return {"blocked": moved[0].id, "reason": "調整後的分區無法無縫蓋滿這一面"}
    sources = _inherited(filled, resized, resized[0][1])
    return {"zones": {sources[box.id][0]: {"u_m": box.u_m, "v_m": box.v_m} for box in filled.zones},
            **({"scaled": True} if scaled else {})}


async def zone_resize(request: Request) -> Response:
    try:
        document = await request.json()
        if not isinstance(document, dict):
            raise ZoneCutError(SHAPE_ERROR)
        room = draft_room(document)
        changes = {}
        for wall in ("x0", "xL", "y0", "yL", "floor", "ceiling"):
            entries = _old_entries(document, wall)
            if entries[0].get("area") != "whole_wall":
                changes[wall] = _resize_wall(entries, wall, *wall_size_m(room, wall))
        return JSONResponse(changes)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def zone_edit_routes() -> list[Route]:
    return [Route("/api/zone-cut", zone_cut, methods=["POST"]),
            Route("/api/zone-mirror-check", zone_mirror_check, methods=["POST"]),
            Route("/api/zone-resize", zone_resize, methods=["POST"])]
