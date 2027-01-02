"""方案的平面圖、側面圖與聆聽區圖面資料。"""
from __future__ import annotations

from typing import cast

from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.geometry.shoebox import Point
from aosr.gui.labels import DIRECTIONS, SPEAKERS, speaker_label
from aosr.gui.plan_objects import changed_furniture_keys as changed_furniture_keys, plan_objects
from aosr.gui.wall_words import (
    BACK, FACING, FRONT, LEFT, LEFT_OF, OPPOSITE, RIGHT, front_wall, front_wall_guess, wall_words,
)
from aosr.geometry.report_source import default_source_model
from aosr.scoring.scheme import Scheme
from aosr.geometry.report_plan import plan_limits

SPEAKER_MARKERS = {"left": "L", "right": "R"}
SPEAKER_ROLES = {"left": "左聲道", "right": "右聲道"}


def _point_detail(name: str, code: str, point: dict[str, float]) -> str:
    # 中文名在前、代號放括號，跟輸入頁每一列的寫法一樣；喇叭 left 與座位 left 靠中文名分開。
    return (f"{name}（{code}）：x {point['x']:.2f}、y {point['y']:.2f}、"
            f"z {point['z']:.2f} 公尺")


def _receiver_names(role: str, direction: tuple[str, str] | None, receiver_id: str,
                    seat_number: int) -> tuple[str, str]:
    """座位的（平面圖短標記, 中文名）；中文名跟顯示名稱表（labels.LISTENING_POINTS）同一套字。"""
    if role == "primary":
        return "主", "主位"
    if role == "surrounding":
        return direction if direction else (receiver_id, "方向未標示的周圍點")
    return f"座{seat_number}", "其他座位"


def _plan_views(speakers: list[dict[str, object]], receivers: list[dict[str, object]],
                vertical: bool, zoomed: bool = False) -> list[dict[str, object]]:
    groups: dict[tuple[float, float], list[tuple[str, dict[str, object]]]] = {}
    included = [item for item in receivers if item.get("role") in {"primary", "surrounding"}]
    for kind, items in (("speaker", [] if zoomed else speakers),
                        ("receiver", included if zoomed else receivers)):
        for item in items:
            point = cast(dict[str, float], item["point"])
            u, v = point["x"], point["z" if vertical else "y"]
            groups.setdefault((u, v), []).append((kind, item))
    return [{"keys": [str(item["key"]) for _, item in group],
             "kind": group[0][0] if all(kind == group[0][0] for kind, _ in group) else "mixed",
             "marker": "／".join(str(item["marker"]) for _, item in group),
             # 整間房的圖：喇叭與主位印短標記；其他座位只畫圓點不印字（座位一多字會擠出畫面），
             # 名字交給圖例、滑過與點選明細；周圍點在聆聽區虛線框裡、放大圖才畫。
             "drawn": zoomed or any(kind == "speaker" or item.get("role") in {"primary", "other_seat"}
                                    for kind, item in group),
             "caption": "／".join(str(item["marker"]) for kind, item in group
                                  if zoomed or kind == "speaker" or item.get("role") == "primary"),
             "detail_lines": [str(item["detail_text"]) for _, item in group],
             "u": u, "v": v}
            for (u, v), group in groups.items()]


def _listening_zoom(scheme: Scheme, vertical: bool) -> dict[str, list[float]]:
    primary = scheme.receiver_set.primary.position_m
    points = [point.position_m for point in scheme.receiver_set.points
              if point.role.value in {"primary", "surrounding"}]
    axis = 2 if vertical else 1
    du = max(abs(point[0] - primary[0]) for point in points) + 0.15
    dv = max(abs(point[axis] - primary[axis]) for point in points) + 0.15
    return {"u": [primary[0] - du, primary[0] + du],
            "v": [primary[axis] - dv, primary[axis] + dv]}


class _AnyPlacementScheme(Scheme):
    """只給圖面用：方案其餘規則照驗，只有「點要在房間閉區間內」不擋，跑出房間的點照樣畫得出來（#1265）。"""

    def _inside(self, point: Point, name: str) -> None:
        return None


# 拿掉分區畫圖時暫填的牆面阻抗（帕秒每公尺）：只為了湊齊必填欄，圖面不讀它。
_DRAWING_WALL_IMPEDANCE = 1.0e6


def out_of_room_scheme(document: object) -> Scheme:
    """嚴格驗證不過時畫圖用的方案：再驗一次、只放過點在房間外，別的錯照樣丟 ``ValueError``（長寬高不是數字就畫不出來）。
    房間縮小、牆面分區跑出牆外時，拿掉分區再畫一次：平面圖本來就不畫分區，房間、喇叭、座位、家具照樣畫得出來
    （上線後 01 縮房間，平面圖整片空白）；分區超出那一條仍列在問題清單。
    ``Scheme`` 本身的驗證規則不變，存檔、計算、檢查仍只收嚴格的那一份。"""
    try:
        return _AnyPlacementScheme.model_validate(document)
    except ValueError:
        if not isinstance(document, dict):
            raise
        scene = document.get("scene")
        zones = scene.get("surface_zones_by_wall") if isinstance(scene, dict) else None
        if not isinstance(scene, dict) or not isinstance(zones, dict) or not zones:
            raise
        # 新舊牆面欄位必須恰好給一個：換成一律硬牆（圖面不看牆的材料）。
        hard = {wall: _DRAWING_WALL_IMPEDANCE for wall in zones}
        walls = {key: value for key, value in scene.items() if key != "surface_zones_by_wall"}
        return _AnyPlacementScheme.model_validate(
            {**document, "scene": {**walls, "impedance_pa_s_per_m_by_wall": hard}})


def _outside_keys(scheme: Scheme) -> list[str]:
    """跑出房間的喇叭與座位（圖上標紅）；判準直接叫 ``Scheme._inside``，跟驗證同一條。
    帶平面時，外框裡被切掉或推進去的那一塊也算房外，判準跟求解入口（``check_inside_plan``）同一個帶號距離與容差。"""
    points = [(f"speaker:{name}", point) for name, point in scheme.speakers.items()]
    points += [(f"receiver:{item.receiver_id}", Point(*item.position_m)) for item in scheme.receiver_set.points]
    plan, room = scheme.scene.plan, scheme.scene.room_m
    walls = plan.plan_walls(room) if plan is not None else None
    limits = plan_limits()
    outside = []
    for key, point in points:
        try:
            Scheme._inside(scheme, point, key)
        except ValueError:
            outside.append(key)
            continue
        if plan is not None and walls is not None and \
                walls.inside_distance(plan.frame(room).to_plan((point.x, point.y)), limits) < -limits.tolerance_m:
            outside.append(key)
    return outside


def plan_outline(scheme: Scheme) -> list[list[float]] | None:
    """房型（#1403）的地板輪廓：房間座標 (x, y) 的角點，逆時針、不重複第一點；沒有平面（長方形）回 None。"""
    plan = scheme.scene.plan
    if plan is None:
        return None
    room = scheme.scene.room_m
    frame = plan.frame(room)
    return [list(frame.to_room(edge.start)) for edge in plan.plan_walls(room).edges(plan_limits())]


def plan_for(scheme: Scheme, directivity: DirectivityDefaults, *,
             mark_blockers: bool = False) -> dict[str, object]:
    primary = Point(*scheme.receiver_set.primary.position_m)
    roles = {channel.speaker_id: channel.role for channel in scheme.channel_group.channels}
    aim = (default_source_model(primary, directivity).model_dump(mode="json")["aim_m"]
           if scheme.source_model == "product_default" else None)
    room = scheme.scene.room_m
    speakers: list[dict[str, object]] = []
    for speaker_id, point in scheme.speakers.items():
        position = {"x": point.x, "y": point.y, "z": point.z}
        role = roles[speaker_id]
        role_name = SPEAKER_ROLES.get(role, f"聲道 {role}")
        name = speaker_label(role) if role in SPEAKERS else f"{role_name} 喇叭"
        speakers.append({"id": speaker_id, "key": f"speaker:{speaker_id}",
                         "role": role, "role_label": role_name,
                         "point": position, "aim": aim,
                         "marker": SPEAKER_MARKERS.get(role, role),
                         "detail_text": _point_detail(name, speaker_id, position)})
    receivers: list[dict[str, object]] = []
    seat_number = 0
    for receiver in scheme.receiver_set.points:
        role = receiver.role.value
        position = dict(zip(("x", "y", "z"), receiver.position_m, strict=True))
        direction = DIRECTIONS.get(receiver.direction_relative_to_primary or "")
        if role == "other_seat":
            seat_number += 1
        marker, name = _receiver_names(role, direction, receiver.receiver_id, seat_number)
        receivers.append({"id": receiver.receiver_id,
                          "key": f"receiver:{receiver.receiver_id}", "role": role,
                          "role_label": {"primary": "主位", "surrounding": "周圍點",
                                         "other_seat": "其他座位"}[role],
                          "point": position, "marker": marker,
                          "detail_text": _point_detail(name, receiver.receiver_id, position)})
    # 畫圖用的前牆：方案平面（切角房）記了前牆就照它（同 room_search.py 的搜房型），沒記才照喇叭與主位判斷、判不出用猜的。
    # 記了前牆時四面牆名也照它叫，免得圖轉向與牆名各說各話。
    declared = scheme.scene.plan.front_wall if scheme.scene.plan is not None else None
    front = declared or front_wall(scheme) or front_wall_guess(scheme)
    names = wall_words(scheme) if declared is None else {
        declared: FRONT, OPPOSITE[declared]: BACK, LEFT_OF[declared]: LEFT, OPPOSITE[LEFT_OF[declared]]: RIGHT}
    # 跑出房間的點才加房外記號。
    outside = _outside_keys(scheme)
    return {
        **({"outside_keys": outside} if outside else {}),
        "room": {"Lx": room.Lx, "Ly": room.Ly, "Lz": room.Lz},
        "front_wall": front,
        "wall_names": {wall: names[wall] for wall in FACING},
        # 帶平面才有這個鍵：俯視圖照它畫牆、側視圖畫它在 x 方向的投影，外框淡畫（牆一律直立）。
        **({"outline": outline} if (outline := plan_outline(scheme)) is not None else {}),
        "speakers": speakers, "receivers": receivers,
        "views": {"plan": _plan_views(speakers, receivers, False),
                  "side": _plan_views(speakers, receivers, True),
                  "zoom_plan": _plan_views(speakers, receivers, False, True),
                  "zoom_side": _plan_views(speakers, receivers, True, True)},
        "listening_zoom": {"plan": _listening_zoom(scheme, False),
                           "side": _listening_zoom(scheme, True)},
        # 已存結果的圖面只用記憶體中的方案；輸入有問題時才另判遮擋、讀接觸界線。
        **plan_objects(scheme, mark_blockers=mark_blockers),
    }
