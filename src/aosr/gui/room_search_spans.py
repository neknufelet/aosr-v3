"""01 搜房型找喇叭和座位的範圍（從 room_search.py 分出來）：模式表或自訂的三個距離與夾角、座位離後牆至少（#1414），
跟房間最大那一邊核過放不放得下。"""

from __future__ import annotations

import math

from pydantic import TypeAdapter

from aosr.gui.input_setup import MODE_WORDS, SHORTCUTS, current_posture, mode_ranges
from aosr.gui.params_view import advanced_number
from aosr.reporting.scheme import Scheme
from aosr.search.layout_settings import Span


class RoomSearchRefused(ValueError):
    """一鍵搜房型開不了的原因（白話，直接給人看）。"""


CUSTOM_KEYS = ("front_distance_m", "spacing_m", "listening_distance_m", "base_angle_deg")


def custom_ranges(body: dict[str, object]) -> dict[str, dict[str, float]] | None:
    """01 自訂模式（老闆 12-05）送來的四個範圍：喇叭離前牆、兩支間距、座位離喇叭（公尺）與夾角（度），各 {low, high}。

    沒送就是沒選自訂模式（照工作／聆聽模式那張表）。數字不對直接擋、講哪一格：一樣（固定）不收，搜尋的範圍要有寬度。
    """
    ranges = body.get("custom_ranges")
    if ranges is None:
        return None
    if not isinstance(ranges, dict):
        raise RoomSearchRefused("自訂模式的範圍要是一個 JSON 物件")
    words = {**MODE_WORDS, "base_angle_deg": "夾角"}
    checked: dict[str, dict[str, float]] = {}
    for key in CUSTOM_KEYS:
        span = ranges.get(key)
        values = [span.get(end) for end in ("low", "high")] if isinstance(span, dict) and set(span) == {"low", "high"} else []
        try:
            numbers = [float(value) for value in values
                       if not isinstance(value, bool) and isinstance(value, int | float)]
        except OverflowError:  # 大到 float 裝不下的整數：當成不是數字
            numbers = []
        if len(numbers) != 2 or not all(math.isfinite(value) for value in numbers):
            raise RoomSearchRefused(f"自訂模式的「{words[key]}」要填兩個數字")
        low, high = numbers
        if not 0 < low < high or (key == "base_angle_deg" and high >= 180):
            unit = "度，小於 180" if key == "base_angle_deg" else "公尺"
            raise RoomSearchRefused(f"自訂模式的「{words[key]}」要大於 0（{unit}），右邊比左邊大")
        checked[key] = {"low": low, "high": high}
    if extra := sorted(set(ranges) - set(CUSTOM_KEYS)):
        raise RoomSearchRefused(f"自訂模式多了認不得的格子：{'、'.join(map(str, extra))}")
    return checked


def seat_rear(scheme: Scheme, body: dict[str, object], custom: dict[str, dict[str, float]] | None) -> float | None:
    """01「座位離後牆至少」（#1414）：沒送照清單的預設；空白（null）或 0＝不限，回 None。

    工作、聆聽模式一律用清單的預設，請求裡送別的數字也不算數（Florian 12-16：自訂才有後牆距離的設定）。
    """
    default = advanced_number("seat_range.rear_wall_min_m")
    value = body.get("seat_rear_min_m", default)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value < math.inf):
        raise RoomSearchRefused("「座位離後牆至少」要是 0 以上的數字（公尺；空白＝不限）")
    if custom is None and current_posture(scheme.model_dump(mode="json")) is not None:
        return default
    return None if value is None else float(value) or None


def check_seat_rear(spans: dict[str, object], rear: float | None, largest_depth: float) -> None:
    """離前牆、離喇叭都取最近那一端還放不下這一段，整場一定全不合法：開跑前就講（建資料夾那一道也擋同一件事）。"""
    if rear is None:
        return
    front, listen = (TypeAdapter(Span).validate_python(spans[key]).low for key in ("front_distance_m", "listening_distance_m"))
    if front + listen + rear > largest_depth + 1e-9:
        raise RoomSearchRefused(f"房間太短，座位放不下：離前牆 {front:g}、離喇叭 {listen:g}、離後牆 {rear:g}，"
                                f"加起來要 {front + listen + rear:g} 公尺，這個房型範圍最長只有 {largest_depth:g} 公尺")


def search_spans(scheme: Scheme, largest_depth: float, largest_width: float,
           custom: dict[str, dict[str, float]] | None = None) -> dict[str, object]:
    """三個距離與夾角：自訂模式照自訂（老闆 12-05），不然有模式照模式；上限裁到房間最大那一邊；裁完放不下就擋
    （不跑一整輪全不合法）；都沒有就整間房。"""
    posture = current_posture(scheme.model_dump(mode="json"))
    low = advanced_number("room_search.min_distance_m")
    largest = {"front_distance_m": largest_depth, "spacing_m": largest_width, "listening_distance_m": largest_depth}
    if custom is None and posture is None:
        return {key: {"low": low, "high": high} for key, high in largest.items()}
    table = custom if custom is not None else mode_ranges(posture)
    assert isinstance(table, dict)
    label = "自訂" if custom is not None else SHORTCUTS[str(posture)]["label"]
    spans: dict[str, object] = {"base_angle_deg": dict(table["base_angle_deg"])}
    fix = "把範圍改小" if custom is not None else "換一個模式"
    for key, high in largest.items():
        wanted = table[key]
        # 下限碰到房間那一邊就沒得搜（裁完上下限一樣，搜尋設定收不下沒有寬度的範圍）。
        if wanted["low"] >= high:
            side = "寬" if key == "spacing_m" else "長"
            raise RoomSearchRefused(f"{label}模式{MODE_WORDS[key]}至少 {wanted['low']:g} 公尺，"
                                    f"這個房型範圍最{side}只有 {high:g} 公尺：{fix}，或把房間放大")
        spans[key] = {"low": wanted["low"], "high": min(wanted["high"], high)}
    # 喇叭離前牆與座位離喇叭疊在同一個方向：兩個下限加起來比房間最長那一邊還長，主位一定落在房外（Astra 審 #1557 第 8 條）。
    least = table["front_distance_m"]["low"] + table["listening_distance_m"]["low"]
    if least > largest_depth:
        raise RoomSearchRefused(f"{label}模式喇叭離前牆加座位離喇叭至少 {least:g} 公尺，"
                                f"這個房型範圍最長只有 {largest_depth:g} 公尺：{fix}，或把房間放大")
    return spans
