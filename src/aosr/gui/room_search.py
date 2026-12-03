"""01「確認，開始搜房型」（#1342 設計稿 v50 起）：第一階段整間房搜，按一次就開跑；搜完把細算的前幾間攤成一條。

整間房搜＝不另設範圍框：離前牆、間距、聆聽距離三個量從進階參數清單的下限搜到房間最大那一邊；
撞牆、出房間、箱體貼牆都由搜尋自己判成不合法（不花有限元素）。
選了工作／聆聽模式（老闆 12-03：01 一開始就選）就照那個模式的範圍與夾角（跟 02 同一張表 listening_modes.toml），
上限裁到房間最大那一邊；認不出模式（舊方案高度對不上）才整間房搜。左右對稱與主位在中線上是搜尋本來的擺法。
禁區、可放區域、夾角這些實際限制到 02 才加（老闆在設計稿 01 左欄寫的）。

取樣、工作行程、細算名額與對照照進階參數清單（``advanced_params.toml``）；搜尋設定的每一道檢查照開始擺位搜尋頁同一支。
"""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path

from aosr.gui.input_setup import MODE_WORDS, SHORTCUTS, current_posture, default_speaker_setup, mode_ranges
from aosr.gui.params_view import advanced_default, advanced_number
from aosr.gui.search_best import _stage_one_frequency
from aosr.gui.wall_words import front_wall_guess
from aosr.reporting.scheme import Scheme
from aosr.search.run import SearchStatus
from aosr.search.stage_one_shortlist import stage_one_shortlist
from aosr.search.store import SearchStore

DEPTH_AXIS = {"x0": "Lx", "xL": "Lx", "y0": "Ly", "yL": "Ly"}
EDGES = ("Lx", "Ly", "Lz")


class RoomSearchRefused(ValueError):
    """一鍵搜房型開不了的原因（白話，直接給人看）。"""


def _integer(key: str) -> int:
    value = advanced_default(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"進階參數 {key} 不是整數：{value!r}")
    return value


def _room_range(body: object) -> dict[str, object]:
    """01 送來的房型範圍：三邊各自 {low, high}（一樣＝固定就不送）與選填的地板最少；至少一邊要能動。"""
    if not isinstance(body, dict):
        raise RoomSearchRefused("長寬高三邊都固定：沒有房型可以搜，按「確認，算這間房」" if body in ([], None)
                                else "搜房型的設定要是一個 JSON 物件")
    room = body.get("room_range")
    if not isinstance(room, dict) or not any(isinstance(room.get(edge), dict) for edge in EDGES):
        raise RoomSearchRefused("長寬高三邊都固定：沒有房型可以搜，按「確認，算這間房」")
    return room


def _high(span: object, fixed: float) -> float:
    """那一邊最大多少：有範圍取上限（數字由搜尋設定那一道驗），固定就是方案的尺寸。"""
    if not isinstance(span, dict):
        return fixed
    high = span.get("high")
    if isinstance(high, bool) or not isinstance(high, int | float):
        raise RoomSearchRefused("房型範圍的「最多」要是數字")
    return float(high)


def _budget(body: dict[str, object]) -> int:
    """01 按鈕旁邊那一格「最多 N 題」；沒送照清單的預設。"""
    value = body.get("budget")
    if value is None:
        return _integer("room_search.budget")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RoomSearchRefused("「最多幾題」要是 1 以上的整數")
    return value


def _spans(scheme: Scheme, largest_depth: float, largest_width: float) -> dict[str, object]:
    """三個距離與夾角：有模式照模式、上限裁到房間最大那一邊；裁完放不下就擋（不跑一整輪全不合法）；沒模式就整間房。"""
    posture = current_posture(scheme.model_dump(mode="json"))
    low = advanced_number("room_search.min_distance_m")
    largest = {"front_distance_m": largest_depth, "spacing_m": largest_width, "listening_distance_m": largest_depth}
    if posture is None:
        return {key: {"low": low, "high": high} for key, high in largest.items()}
    table = mode_ranges(posture)
    assert isinstance(table, dict)
    spans: dict[str, object] = {"base_angle_deg": dict(table["base_angle_deg"])}
    for key, high in largest.items():
        wanted = table[key]
        if wanted["low"] > high:
            side = "寬" if key == "spacing_m" else "長"
            raise RoomSearchRefused(f"{SHORTCUTS[posture]['label']}模式{MODE_WORDS[key]}至少 {wanted['low']:g} 公尺，"
                                    f"這個房型範圍最{side}只有 {high:g} 公尺：換一個模式，或把房間放大")
        spans[key] = {"low": wanted["low"], "high": min(wanted["high"], high)}
    # 喇叭離前牆與座位離喇叭疊在同一個方向：兩個下限加起來比房間最長那一邊還長，主位一定落在房外（Astra 審 #1557 第 8 條）。
    least = table["front_distance_m"]["low"] + table["listening_distance_m"]["low"]
    if least > largest_depth:
        raise RoomSearchRefused(f"{SHORTCUTS[posture]['label']}模式喇叭離前牆加座位離喇叭至少 {least:g} 公尺，"
                                f"這個房型範圍最長只有 {largest_depth:g} 公尺：換一個模式，或把房間放大")
    return spans


def room_search_settings(scheme: Scheme, body: object, *, today: datetime.date) -> dict[str, object]:
    """01 的房型範圍 → 第一階段搜尋設定（還沒驗；開跑時照開始擺位搜尋頁同一支驗）。"""
    room_range = _room_range(body)
    assert isinstance(body, dict)
    room = scheme.scene.room_m
    largest = {edge: _high(room_range.get(edge), getattr(room, edge)) for edge in EDGES}
    front = front_wall_guess(scheme)
    depth = DEPTH_AXIS[front]
    width = "Ly" if depth == "Lx" else "Lx"
    budget = _budget(body)
    layout: dict[str, object] = {
        "front_wall": front, "axis_offset_m": 0.0, **_spans(scheme, largest[depth], largest[width]),
        "ear_height_m": scheme.receiver_set.primary.position_m[2],
        "room_range": room_range,
    }
    return {
        "stage": "stage_one_fem_only", "layout": layout,
        "budget": budget, "convergence_run": min(budget, _integer("room_search.convergence_run")),
        "seed": today.year * 10000 + today.month * 100 + today.day,
        "n_startup_trials": _integer("search.n_startup_trials"), "batch_size": _integer("search.batch_size"),
        "max_workers": _integer("search.max_workers"), "constant_liar": advanced_default("search.constant_liar") is not False,
        "stage_one_refine": {
            "top_n": _integer("room_search.top_n"),
            "far_control_min_front_distance_m": advanced_number("room_search.far_control_m"),
            "area_control_max_spread": advanced_number("room_search.area_spread"),
            "area_control_min_difference": advanced_number("room_search.area_difference"),
        },
    }


def stage_one_snapshot(scheme: Scheme) -> Scheme:
    """開跑那一份方案快照照第一階段的前提改：聲源當全向、家具與天雲拿掉（設計稿 01：第一階段有限元素不含家具，
    家具、天雲到 02 才進來）、六面牆與斜牆一律同一個頻率無關阻抗（進階參數幾倍 ρc，用方案自己的密度與聲速；老闆 11-30 選 B：
    第一階段只比房型，01 的初始材質到第二、三階段才用）。存著的方案不動；其餘前提（主位加六方向）照搜尋那一道檢查講。"""
    if scheme.speaker_setup is not None and scheme.speaker_setup.mount == "desk":
        raise RoomSearchRefused("搜房型只收書架腳架或落地，不收桌面")
    document = scheme.model_dump(mode="json") | {"source_model": "omnidirectional", "furniture": None}
    # 01 只放空間（老闆 12-01：喇叭在 02 設）：還沒設喇叭就照 02 勾喇叭設定的同一組補代表書架、放腳架，不叫人去設看不到的格子
    # （Astra 審 01 只放空間第 1 條）。
    if scheme.speaker_setup is None:
        document["speaker_setup"] = default_speaker_setup()
    scene = scheme.scene
    impedance = advanced_number("room_search.wall_rho_c_multiple") * scene.density_kg_m3 * scene.sound_speed_m_s
    walls = ("floor", "ceiling", "x0", "xL", "y0", "yL")
    document["scene"] = {key: value for key, value in document["scene"].items() if key != "surface_zones_by_wall"} | {
        "impedance_pa_s_per_m_by_wall": dict.fromkeys(walls, impedance)}
    plan = document["scene"].get("plan")
    if isinstance(plan, dict):
        # 斜牆也照六面同一個阻抗（老闆 11-30 選 B）：01 給斜牆的初始材質到第二、三階段才用。
        document["scene"]["plan"] = {key: value for key, value in plan.items() if key != "corner_materials"}
    return Scheme.model_validate(document)


def _from_front(scheme: Scheme, front: str) -> float:
    room, (x, y, _) = scheme.scene.room_m, scheme.receiver_set.primary.position_m
    return {"x0": x, "xL": room.Lx - x, "y0": y, "yL": room.Ly - y}[front]


def _progress(store: SearchStore) -> dict[str, object]:
    """搜到第幾題（題數上限）與目前搜尋第一名那一間的長寬高：01 的 3D 每算完一批跟著換外框。狀態檔還沒寫就是 0 題。"""
    try:
        status = SearchStatus.model_validate_json(store.status_path.read_bytes())
    except FileNotFoundError:
        status = SearchStatus()
    best = None
    if status.best_trial is not None:
        best = placed(json.loads(store.candidate_path(status.best_trial).read_bytes())["scheme"])
    # 這一場照哪個耳高搜（模式的耳高）：01 換了模式後「用第 N 間」要先比對，不把另一個模式的座位存回方案（Astra 審 #1557 第 1 條）。
    return {"asked": status.asked, "budget": store.settings.budget, "best": best,
            "ear_height_m": store.settings.layout.ear_height_m}


def placed(document: dict[str, object]) -> dict[str, object]:
    """01 的 3D 換成這一間、或「用這一間」填回表單要的：房間長寬高、兩支喇叭、主位與每一個座位點（都是那一題方案自己的座標）。"""
    scheme = Scheme.model_validate(document)
    room = scheme.scene.room_m
    return {"room_m": {"Lx": room.Lx, "Ly": room.Ly, "Lz": room.Lz},
            "speakers": {key: {"x": point.x, "y": point.y, "z": point.z} for key, point in scheme.speakers.items()},
            "primary_m": list(scheme.receiver_set.primary.position_m),
            "receivers": {point.receiver_id: list(point.position_m) for point in scheme.receiver_set.points}}


def room_rows(folder: Path) -> dict[str, object]:
    """細算完的前幾間（照細算名次）：房間長寬高、主位離前牆、主位低頻起伏；對照不列（01 只看前幾名）。

    細算還沒有摘要回空清單；某一間讀不回就那一列帶原因、不補數字。
    """
    store = SearchStore.open(folder)
    progress = _progress(store)
    shortlist = stage_one_shortlist(store)
    if shortlist is None:
        return {"rooms": [], **progress}
    front = store.settings.layout.front_wall
    rows: list[dict[str, object]] = []
    for row in shortlist.rows:
        if not row.is_top_n:
            continue
        item: dict[str, object] = {"trial": row.trial_number, "rank": row.refine_rank}
        if row.values is None:
            item["problem"] = row.reason
        else:
            document = json.loads(store.refine_result_path(row.trial_number).read_bytes())["scheme"]
            scheme = Scheme.model_validate(document)
            values = row.values
            item |= {"room_m": [values.length_m, values.width_m, values.height_m],
                     "seat_from_front_m": _from_front(scheme, front), "principal_db": values.principal_db,
                     "placed": placed(document)}
        rows.append(item)
    return {"rooms": rows, **progress}


def room_curve(folder: Path, trial: int) -> dict[str, object]:
    """那一間細算（每 1 Hz）的主位頻響：左右兩聲道各一條；只給細算過的前幾間。"""
    store = SearchStore.open(folder)
    shortlist = stage_one_shortlist(store)
    if shortlist is None or not any(row.trial_number == trial and row.values is not None for row in shortlist.rows):
        raise RoomSearchRefused(f"試算 {trial} 沒有細算結果")
    document = json.loads(store.refine_result_path(trial).read_bytes())
    curves = _stage_one_frequency(document)["curves"]
    assert isinstance(curves, list)
    return {"curves": [{"role": curve["role"], "points": [point for point in curve["points"]
                                                           if point[1] is not None and math.isfinite(point[1])]}
                       for curve in curves]}
