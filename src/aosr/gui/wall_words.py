"""牆名跟著方案走（#1134）：畫面上把 x 起點牆、x 終點牆、y 起點牆、y 終點牆叫成前牆、後牆、左牆、右牆。

前牆：兩支喇叭水平中點離哪一面牆最近、而且主位正面向它，那一面就是前牆（``front_wall``）；
``/search-start`` 表單的前牆預設（``front_wall_guess``）只看主位面向，兩條在定得出前牆時給同一面。後牆是它對面；左右是聽的人面向前牆時的左右——
面向逆時針轉 90 度是左方（同 ``reporting.scheme.project_facing`` 的左方定義）。

定不出來就整組退回座標名（``labels.WALLS``），不猜：

- 方案不是一對左右聲道（例如第一階段範本只有一個聲源），``project_facing`` 拒收；
- 兩面牆離喇叭中點一樣近；
- 喇叭靠的那面牆跟主位面向（兩支喇叭中點相對主位的主軸）指的不是同一面——兩套規則說法不同時不挑一套。

這一支只排字、不改存檔，住在 gui 底下（不在計算指紋裡）。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from aosr.gui.labels import WALLS
from aosr.reporting.scheme import Scheme, project_facing

FRONT: Final = "前牆"
BACK: Final = "後牆"
LEFT: Final = "左牆"
RIGHT: Final = "右牆"
OPPOSITE: Final = {"x0": "xL", "xL": "x0", "y0": "yL", "yL": "y0"}
# 面向前牆時左手邊那一面：面向 f 逆時針轉 90 度是 (−f_y, f_x)。前牆 x0 時面向 −x，左方是 −y，也就是 y0。
LEFT_OF: Final = {"x0": "y0", "xL": "yL", "y0": "xL", "yL": "x0"}
# 面向前牆的單位向量（主位往前牆走的方向）。
FACING: Final = {"x0": (-1.0, 0.0), "xL": (1.0, 0.0), "y0": (0.0, -1.0), "yL": (0.0, 1.0)}


def _distances(scheme: Scheme) -> dict[str, float]:
    points = [scheme.speakers[name] for name in sorted(scheme.speakers)]
    x = sum(point.x for point in points) / len(points)
    y = sum(point.y for point in points) / len(points)
    room = scheme.scene.room_m
    return {"x0": x, "xL": room.Lx - x, "y0": y, "yL": room.Ly - y}


def _nearest(scheme: Scheme) -> str:
    """兩支喇叭中點離哪一面牆最近。"""
    distances = _distances(scheme)
    return min(distances, key=lambda wall: distances[wall])


def front_wall_guess(scheme: Scheme) -> str:
    """搜尋表單前牆的預設（可以改）：主位正面向哪面牆就是那面；面向定不出才退回喇叭中點最近的那面。
    以前只看最近：窄長房喇叭離前牆比離側牆遠就猜成側牆，01 整場朝側牆搜、02 鎖死（逐塊審主線 02 A3）。"""
    try:
        facing = project_facing(scheme)
    except (ValueError, KeyError):
        return _nearest(scheme)
    return next((wall for wall, way in FACING.items() if way == facing), _nearest(scheme))


def front_wall(scheme: Scheme) -> str | None:
    """畫面上能不能叫前牆：喇叭最近的那面、唯一最近、而且主位正面向它；任一條不成立回 None。"""
    try:
        facing = project_facing(scheme)
    except (ValueError, KeyError):
        return None
    distances = _distances(scheme)
    front = _nearest(scheme)
    if sum(1 for value in distances.values() if value == distances[front]) != 1:
        return None
    return front if FACING[front] == facing else None


# 非長方形房間四面斜牆給人看的名字（角名 → 字），跟比較頁房型那幾格的叫法一樣（左前、右後…）。
CORNER_WORDS = {"front_left": "左前斜牆", "front_right": "右前斜牆", "back_left": "左後斜牆", "back_right": "右後斜牆"}


def corner_zone_words(corner: str, zone: str) -> str:
    """斜牆分區給人看的名字（#2026 第三棒）：「左後斜牆（a 區）」，不露角名與子圖層名。"""
    return f"{CORNER_WORDS[corner]}（{zone} 區）"


def corner_zone_names(scheme: Scheme) -> dict[str, str]:
    """方案裡每一區斜牆分區的子圖層名（「角名.區代號」，構造註記與實測接縫記在這個名下）→ 給人看的名字；沒分區是空的。"""
    plan = scheme.scene.plan
    return {f"{corner}.{zone.id}": corner_zone_words(corner, zone.id)
            for corner, zones in ((plan.corner_zones if plan is not None else None) or {}).items() for zone in zones}


def reflection_words(scheme: Scheme) -> dict[str, str]:
    """反射路徑經過的每一面給人看的名字：六面牆照 wall_words，非長方形的四面斜牆照角名，打到家具寫「家具」。

    反射只記「furniture」、不記是哪一件，所以一律寫「家具」（02 早期反射圖與結果頁同一個叫法，老闆 12-06）。
    """
    return wall_words(scheme) | CORNER_WORDS | {"furniture": "家具"}


def wall_words(scheme: Scheme) -> dict[str, str]:
    """六面牆給人看的名字；地板、天花不變，四面牆定得出前牆時換成前後左右，否則照座標名。"""
    front = front_wall(scheme)
    if front is None:
        return dict(WALLS)
    left = LEFT_OF[front]
    named = {front: FRONT, OPPOSITE[front]: BACK, left: LEFT, OPPOSITE[left]: RIGHT}
    return {wall: named.get(wall, word) for wall, word in WALLS.items()}


def draft_layout(document: object) -> Scheme | None:
    """表單草稿裡的房間、喇叭、聲道、座位這四格：只拿這四格的原值、其餘換成不會錯的佔位值再驗（存檔名稱清空、
    別格填錯時照樣排得出來）；這四格本身驗不過回 None。佔位的聲速、密度只為了過驗證，不拿來算任何東西。
    牆名（下一支）與輸入頁右卡那幾句（``room_facts``）共用這一份。"""
    if not isinstance(document, Mapping):
        return None
    scene = document.get("scene")
    if not isinstance(scene, Mapping):
        return None
    probe = {"schema_version": "aosr.scheme.v1", "scheme_id": "wall-words", "purpose": "wall-words",
             "source_model": "omnidirectional",
             **{key: document.get(key) for key in ("speakers", "channel_group", "receiver_set")},
             "scene": {"room_m": scene.get("room_m"), "sound_speed_m_s": 1.0, "density_kg_m3": 1.0,
                       "impedance_pa_s_per_m_by_wall": dict.fromkeys(WALLS, 1.0)}}
    try:
        return Scheme.model_validate(probe)
    except ValueError:
        return None


def draft_wall_words(document: object) -> dict[str, str]:
    """表單草稿的牆名：前後左右只看房間、喇叭、聲道、座位這四格（``draft_layout``），同一頁的檢查訊息才跟表單同一套叫法；
    這四格本身驗不過照座標名。"""
    layout = draft_layout(document)
    return dict(WALLS) if layout is None else wall_words(layout)


def face_words(scheme: Scheme) -> dict[str, str]:
    """六面的牆名（:func:`wall_words`）加上切了分區的斜牆（「左前斜牆」）：第三階段的面片名照這一份叫；
    沒有斜牆分區的方案跟 :func:`wall_words` 逐字相同。"""
    plan = scheme.scene.plan
    zoned = (plan.corner_zones if plan is not None else None) or {}
    return wall_words(scheme) | {corner: CORNER_WORDS[corner] for corner in CORNER_WORDS if corner in zoned}
