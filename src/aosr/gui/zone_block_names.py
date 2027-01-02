"""03 的面字母、分塊號與真牆段。結果只用於顯示。"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from functools import cmp_to_key
from types import MappingProxyType
from typing import NotRequired, TypedDict, cast

from pydantic import TypeAdapter, ValidationError

from aosr.geometry.plan_walls import PlanEdge, PlanFrame, Vec2
from aosr.geometry.plan_zones import corner_u_ends
from aosr.geometry.shoebox import Room
from aosr.gui.material_names import registered_entry
from aosr.gui.material_surfaces import HEAVY_CURTAIN_ID, OPENING_KIND_WORDS, placement
from aosr.gui.opening_contract import OpeningZone
from aosr.gui.opening_lock import library_opening_kind
from aosr.gui.wall_words import BACK, CORNER_WORDS, FRONT, LEFT, LEFT_OF, OPPOSITE, RIGHT, draft_wall_words
from aosr.gui.zone_edit import EDGE_MERGE_TOL, ZoneCutError, draft_room
from aosr.gui.zone_targets import DepthTargets
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries
from aosr.geometry.zone_fill import is_fill_id
from aosr.geometry.report_plan import RoomPlan, plan_limits


class FaceLabel(TypedDict):
    letter: str
    name: str
    edge: tuple[Vec2, Vec2] | None
    # 斜牆（#2026 第三棒）才有：u=0 與 u=斜牆寬兩端（房間座標）、站在房間裡看時 u 是不是從右往左增（畫面左右翻）、
    # 兩端各接哪一面（u=0 那一端接前牆或後牆，u=寬那一端接側牆）。六面牆沒有這三格。
    u_ends: NotRequired[tuple[Vec2, Vec2]]
    flip_u: NotRequired[bool]
    beside: NotRequired[tuple[str, str]]


def _letter(index: int) -> str:
    """零起算，Z 後接 AA。"""
    if index < 26:
        return chr(ord("A") + index)
    return _letter(index // 26 - 1) + _letter(index % 26)


def _rectangle_edges(frame: PlanFrame) -> tuple[PlanEdge, ...]:
    depth, width = frame.depth_width()
    return (PlanEdge("left", (0, 0), (depth, 0)), PlanEdge("back", (depth, 0), (depth, width)),
            PlanEdge("right", (depth, width), (0, width)), PlanEdge("front", (0, width), (0, 0)))


def face_labels(document: Mapping[str, object], room: Room) -> dict[str, FaceLabel]:
    """從前牆起，沿房間輪廓順時針，最後才排地板與天花。"""
    scene = document.get("scene")
    raw = scene.get("plan") if isinstance(scene, Mapping) else None
    words = draft_wall_words(document)
    front = next((wall for wall, word in words.items() if word == FRONT), None)
    frame = PlanFrame(front or "x0", room)
    edges = _rectangle_edges(frame)
    if raw is not None:
        try:
            plan = RoomPlan.model_validate(raw)
            edges = plan.plan_walls(room).edges(plan_limits())
        except ValueError:
            pass  # 房型草稿還沒填好，六個矩形編輯面仍可用。
        else:
            frame = plan.frame(room)
            front = frame.front_wall
            left = LEFT_OF[front]
            words.update({front: FRONT, OPPOSITE[front]: BACK, left: LEFT, OPPOSITE[left]: RIGHT})

    def key(wall: str) -> str:
        return wall if wall in CORNER_WORDS else frame.box_wall(wall)

    clockwise = list(reversed(edges))
    first = next(index for index, edge in enumerate(clockwise) if edge.wall == "front")
    walls = [(key(edge.wall), (frame.to_room(edge.start), frame.to_room(edge.end)))
             for edge in clockwise[first:] + clockwise[:first]]
    found = {wall: FaceLabel(letter=_letter(index), name=words.get(wall, CORNER_WORDS.get(wall, "")), edge=edge)
             for index, (wall, edge) in enumerate([*walls, ("floor", None), ("ceiling", None)])}
    for edge in edges:
        if edge.wall in CORNER_WORDS and edge.wall in found:
            label = found[edge.wall]
            label["u_ends"], label["flip_u"], label["beside"] = _corner_view(frame, room, edge)
    return found


def _corner_view(frame: PlanFrame, room: Room, edge: PlanEdge) -> tuple[tuple[Vec2, Vec2], bool, tuple[str, str]]:
    """斜牆的方向（#2026 第三棒）：站在房間中央面向這一面時，畫面往右是不是 u 減少（要左右翻）；兩端各接哪一面。"""
    start, end = (frame.to_room(point) for point in corner_u_ends(edge))
    middle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    facing = (middle[0] - room.Lx / 2, middle[1] - room.Ly / 2)
    left = (-facing[1], facing[0])
    flip = (end[0] - start[0]) * left[0] + (end[1] - start[1]) * left[1] > 0
    ends = "front" if edge.wall.startswith("front") else "back"
    return (start, end), flip, (frame.box_wall(ends), frame.box_wall(edge.wall))


def _pair(value: object) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        if not all(isinstance(n, (int, float)) and math.isfinite(n) for n in value):
            return None
    except OverflowError:
        return None
    return float(value[0]), float(value[1])


def _screen_order(wall: str, entry: Mapping[str, object], flip_u: bool | None = None) -> tuple[int, float, float]:
    u, v = _pair(entry.get("u_m")), _pair(entry.get("v_m"))
    identifier = entry.get("id")
    if u is None or v is None or not isinstance(identifier, str):
        return 2, 0, 0
    # 與立面圖同方向。鏡像時省略尺寸常數，排序結果相同。斜牆（#2026 第三棒）照它自己的左右翻（``flip_u``）。
    flipped = flip_u if flip_u is not None else wall in {"xL", "y0"}
    return int(is_fill_id(identifier)), v[0] if wall == "ceiling" else -v[1], -u[1] if flipped else u[0]


def _corner_flip(document: Mapping[str, object], corner: str) -> bool | None:
    """斜牆畫面左右翻不翻（同 :func:`face_labels` 的 ``flip_u``）；房間或平面還沒填好回 None。"""
    try:
        label = face_labels(document, draft_room(dict(document))).get(corner)
    except ZoneCutError:
        return None
    return label.get("flip_u") if label is not None else None


def block_numbers(document: Mapping[str, object], wall: str) -> dict[str, int]:
    scene = document.get("scene")
    surfaces = scene.get("surface_zones_by_wall") if isinstance(scene, Mapping) else None
    entries = surfaces.get(wall) if isinstance(surfaces, Mapping) else None
    flip_u: bool | None = None
    if wall in CORNER_WORDS:
        # 斜牆分區（#2026 第三棒）住在 ``scene.plan.corner_zones``，號碼照它自己畫面的左右。
        plan = scene.get("plan") if isinstance(scene, Mapping) else None
        corners = plan.get("corner_zones") if isinstance(plan, Mapping) else None
        entries = corners.get(wall) if isinstance(corners, Mapping) else None
        flip_u = _corner_flip(document, wall) if entries else None
    if not isinstance(entries, list) or not entries:
        return {"whole_wall": 1}

    def compare(left: Mapping[str, object], right: Mapping[str, object]) -> int:
        group, top, x = _screen_order(wall, left, flip_u)
        other_group, other_top, other_x = _screen_order(wall, right, flip_u)
        difference = (group - other_group) or (top - other_top if abs(top - other_top) > EDGE_MERGE_TOL else x - other_x)
        return (difference > 0) - (difference < 0)

    ordered = sorted((entry for entry in entries if isinstance(entry, Mapping)), key=cmp_to_key(compare))
    keys = (entry.get("id") if entry.get("area") == "rectangle" else "whole_wall" for entry in ordered)
    return {key: index for index, key in enumerate(keys, 1) if isinstance(key, str)}


def special_block(material: SurfaceMaterial | None, entries: Sequence[LibraryEntry], opening: OpeningZone | None = None) -> str | None:
    """材料庫沿用門窗和地毯的分類，顯示名稱改過仍可認。有門窗紀錄的照紀錄：掛了窗簾、貼了板的門還是「門」（#1985）。"""
    kind = None if opening is None else opening.kind or library_opening_kind(opening.original, entries)
    if kind is not None:
        return OPENING_KIND_WORDS[kind]
    entry = registered_entry(material, entries) if material is not None else None
    if entry is None:
        return None
    if entry.id == HEAVY_CURTAIN_ID:
        return "門窗"  # 只看得到窗簾，後面是門是窗沒有紀錄，不猜
    group = placement(entry, builtin=any(item.id == entry.id for item in builtin_entries())).group
    label, code = entry.label, entry.id
    if group == "door_window":
        return "門" if "門" in label else "窗" if "窗" in label else "門" if "door" in code.lower() else "窗"
    if group == "surface_itself":
        if "門" in label or re.search(r"(?:^|_)door(?:_|$)", code, re.I):
            return "門"
        if "窗" in label or re.search(r"(?:^|_)window(?:_|$)", code, re.I):
            return "窗"
    return "地毯" if group == "floor" and "carpet" in code else None


def block_name(document: Mapping[str, object], faces: Mapping[str, FaceLabel], wall: str, key: str) -> str:
    number = block_numbers(document, wall).get(key)
    letter = faces[wall]["letter"]
    return f"{letter}-{number}" if number is not None else f"{letter} 上一區"


def cut_display_problems(document: Mapping[str, object], room: Room, wall: str, problems: Sequence[str]) -> str:
    """切區不成立時，點名圖上原有的區。新框還沒有分塊號。"""
    faces = face_labels(document, room)
    letter = faces[wall]["letter"]
    numbers = block_numbers(document, wall)
    prefix = f"牆面 {wall} 分區 "
    lines = []
    for problem in problems:
        keys, _, reason = problem.removeprefix(prefix).partition("：")
        names = [f"{letter}-{numbers[key]}" if key in numbers else f"{letter} 面新畫的框" for key in keys.split("、")]
        lines.append(f"{'、'.join(dict.fromkeys(names))}：{reason}" if problem.startswith(prefix) and reason else "這一面的畫框無法切區")
    return "；".join(lines)


def mirror_repair_failures(document: Mapping[str, object], room: Room, wall: str,
                           errors: Sequence[ZoneCutError | Mapping[str, object]]) -> str:
    """照手畫完、還沒試修的立面圖點名。試修的框可能已經換了位置。"""
    faces = face_labels(document, room)

    def cause(error: ZoneCutError | Mapping[str, object]) -> str:
        if isinstance(error, ZoneCutError):
            if error.thin:
                return "補滿後會剩窄條"
            if error.outside:
                return "會改到框外別的區的材料或做法"
            return error.display_error or cut_display_problems(document, room, wall, error.problems)
        reason = str(error.get("reason") or "沒有對應框")
        if other := error.get("other"):
            target, _, key = str(other).partition("@")
            return reason.replace("{other}", block_name(document, faces, target, key))
        return reason

    return "試過挪和收都不行（" + "；".join(dict.fromkeys(map(cause, errors))) + "）"


_MATERIAL: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)


def _special_for(document: Mapping[str, object], wall: str, key: str, provider: Callable[[], DepthTargets] | None,
                 opening: OpeningZone | None) -> str | None:
    scene = document.get("scene")
    walls = scene.get("surface_zones_by_wall") if isinstance(scene, Mapping) else None
    entries = walls.get(wall) if isinstance(walls, Mapping) else None
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if not isinstance(entry, Mapping) or (entry.get("id") if entry.get("area") == "rectangle" else "whole_wall") != key:
            continue
        try:
            material = _MATERIAL.validate_python(entry.get("material"))
            library = provider().entries if provider else ()
        except (ValidationError, ValueError):
            return None
        return special_block(material, library or builtin_entries(), opening)
    return None


def limit_block_name(document: Mapping[str, object], faces: Mapping[str, FaceLabel], wall: str, key: str,
                     provider: Callable[[], DepthTargets] | None,
                     openings: Mapping[str, Mapping[str, OpeningZone]] = MappingProxyType({})) -> str:
    """``openings`` 是設計設定裡每一區的門窗紀錄（``zone_design.opening_records``）。"""
    if wall not in faces:
        return "有問題的一區"
    base = block_name(document, faces, wall, key)
    special = _special_for(document, wall, key, provider, openings.get(wall, {}).get(key))
    return f"{base}（{special}）" if special else base


def show_limit_faces(document: dict[str, object], reply: dict[str, object],
                     provider: Callable[[], DepthTargets] | None,
                     openings: Mapping[str, Mapping[str, OpeningZone]] = MappingProxyType({})) -> dict[str, FaceLabel]:
    """用限制判決的結構組字，保留原有的拒絕原因與順序。"""
    faces = face_labels(document, draft_room(document))
    walls = cast(dict[str, list[dict[str, str]]], reply["walls"])
    zones = cast(dict[str, dict[str, list[dict[str, str]]]], reply["zones"])
    design = cast(list[dict[str, str]], reply["design"])
    refusals = [line["text"] for line in design]
    refusals.extend(f"{faces[wall]['letter']}：{line['text']}"
                    for wall, lines in walls.items() for line in lines if line["level"] == "red")
    for wall, items in zones.items():
        for key, lines in items.items():
            red = [line for line in lines if line["level"] == "red"]
            if not red:
                continue
            title = limit_block_name(document, faces, wall, key, provider, openings)
            for line in red:
                if line["code"] == "overlap":
                    peer = line["text"].removeprefix("跟 ").removesuffix(" 重疊")
                    line["text"] = f"跟 {limit_block_name(document, faces, wall, peer, provider, openings)} 重疊"
                refusals.append(f"{title}：{line['text']}")
    reply["refusals"] = refusals
    return faces
