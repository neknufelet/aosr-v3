"""01「確認，開始搜房型」（#1342 設計稿 v50 起）：第一階段整間房搜，按一次就開跑；搜完把細算的前幾間攤成一條。

整間房搜＝不另設範圍框：離前牆、間距、聆聽距離三個量從進階參數清單的下限搜到房間最大那一邊；
撞牆、出房間、箱體貼牆都由搜尋自己判成不合法（不花有限元素）。
選了工作／聆聽模式（老闆 12-03：01 一開始就選）就照那個模式的範圍與夾角（跟 02 同一張表 listening_modes.toml），
選自訂模式（老闆 12-05）就照 01 自己填的四個範圍；上限都裁到房間最大那一邊；認不出模式（舊方案高度對不上）才整間房搜。左右對稱與主位在中線上是搜尋本來的擺法。
禁區、可放區域、夾角這些實際限制到 02 才加（老闆在設計稿 01 左欄寫的）。

取樣、工作行程、細算名額與對照照進階參數清單（``advanced_params.toml``）；搜尋設定的每一道檢查照開始擺位搜尋頁同一支。
"""

from __future__ import annotations

import copy
import datetime
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter, ValidationError

from aosr.geometry.plan_walls import BACK, FRONT, LEFT, RIGHT
from aosr.gui.input_setup import default_speaker_setup
from aosr.gui.material_editor import plain_error
from aosr.gui.params_view import advanced_default, advanced_number
from aosr.gui.plan_corners import (
    cut_corners, fill_corner_materials, is_wall_base_zone, missing_potential_corners, opening_matcher,
    picked_corner_materials, plan_has_shape, same_corner_surface, wall_base_candidates, zero_plan_document,
)
from aosr.gui.problem_text import plain_plan_message
from aosr.gui.room_search_spans import RoomSearchRefused as RoomSearchRefused
from aosr.gui.room_search_spans import check_seat_rear, custom_ranges, search_spans, seat_rear
from aosr.gui.search_best import _stage_one_frequency
from aosr.gui.search_clock import search_clock
from aosr.gui.wall_words import front_wall_guess, wall_words
from aosr.gui.zone_design import WHOLE_WALL_KEY, DesignSettings, ZoneDesign
from aosr.gui.zone_edit import _resize_wall
from aosr.gui.zone_result import BaselineRefused, derive_baseline
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries
from aosr.materials.scattering import MaterialScattering
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.report_plan import PlanCornerMaterial, plan_limits
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone, WholeWallZone
from aosr.physics.zone_fill import Box, fill_wall, is_fill_id, wall_size_m
from aosr.reporting.display import level_db
from aosr.reporting.scheme import Scene, Scheme
from aosr.reporting.stage_one_walls import CORNER_ZH, refit_walls
from aosr.scoring.stage_one_low_frequency_contract import StageOneSpeakerCurves
from aosr.scoring.stage_one_score import StageOneScore
from aosr.search import ledger
from aosr.search.layout_settings import RoomRange
from aosr.search.run import SearchStatus
from aosr.search.stage_one_nearby import own_path
from aosr.search.stage_one_real_walls import real_walls_result_path
from aosr.search.stage_one_refine_record import StageOneRefineStatus
from aosr.search.stage_one_reflections import reflections_path
from aosr.search.stage_one_reflections_record import ReflectionFile
from aosr.search.stage_one_shortlist import ShortlistRow, stage_one_shortlist
from aosr.search.stage_one_trial import adoption_scheme, real_walls_scheme
from aosr.search.store import SearchStore

DEPTH_AXIS = {"x0": "Lx", "xL": "Lx", "y0": "Ly", "yL": "Ly"}
EDGES = ("Lx", "Ly", "Lz")


def _integer(key: str) -> int:
    value = advanced_default(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"進階參數 {key} 不是整數：{value!r}")
    return value


def _room_range(body: object) -> dict[str, object]:
    """01 送來的房型範圍：三邊各自 {low, high}（一樣＝固定就不送）、多角形切角範圍與選填的地板最少；
    至少一邊或一個切角要能動。"""
    if not isinstance(body, dict):
        raise RoomSearchRefused("長寬高三邊都固定：沒有房型可以搜，按「確認，算這間房」" if body in ([], None)
                                else "搜房型的設定要是一個 JSON 物件")
    room = body.get("room_range")
    has_range = isinstance(room, dict) and (any(isinstance(room.get(edge), dict) for edge in EDGES)
                                           or isinstance(room.get("plan"), dict))
    if not has_range:
        raise RoomSearchRefused("長寬高三邊都固定：沒有房型可以搜，按「確認，算這間房」")
    assert isinstance(room, dict)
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


def _front_wall(scheme: Scheme) -> str:
    """方案指定了平面就照它的前牆，否則由喇叭與主位推定；房型搜尋與後續平面功能共用。"""
    plan = scheme.scene.plan
    return plan.front_wall if plan is not None else front_wall_guess(scheme)


def _opening_widths(scheme: Scheme, library: Sequence[LibraryEntry] | None = None,
                    settings: DesignSettings | None = None) -> dict[str, float]:
    """各牆門窗沿牆寬度的聯集長；材料庫與每區設設定的認法跟開跑快照相同，重疊只算一次。"""
    is_opening = _opening_ids(builtin_entries() if library is None else library)
    widths: dict[str, float] = {}
    for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items():
        listed = settings.zones.get(wall, {}) if settings is not None else {}
        intervals = sorted((min(zone.u_m), max(zone.u_m)) for zone in zones
                           if isinstance(zone, RectangleZone) and is_opening(zone.material, listed.get(zone.id)))
        merged: list[list[float]] = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        widths[wall] = sum(end - start for start, end in merged)
    return widths


def _fixed_plan(scheme: Scheme) -> dict[str, float]:
    """平面六格的固定值；省略範圍的格沿用方案，沒有平面就是 0。"""
    plan = scheme.scene.plan
    if plan is None:
        return dict.fromkeys(("side_front_inset_m", "side_back_inset_m", "front_corner_end_m",
                              "front_corner_side_m", "back_corner_end_m", "back_corner_side_m"), 0.0)
    return {"side_front_inset_m": plan.left.front_inset_m, "side_back_inset_m": plan.left.back_inset_m,
            "front_corner_end_m": plan.front_left.along_end_m, "front_corner_side_m": plan.front_left.along_side_m,
            "back_corner_end_m": plan.back_left.along_end_m, "back_corner_side_m": plan.back_left.along_side_m}


def _plan_ends(raw: object, fixed: float) -> tuple[float, float, bool]:
    """一格省略就是方案的固定值；有範圍就整理成下限、上限與是否可縮。"""
    if raw is None:
        return fixed, fixed, False
    if isinstance(raw, dict):
        low, high = raw.get("low"), raw.get("high")
        if isinstance(low, bool) or isinstance(high, bool) or not isinstance(low, int | float) \
                or not isinstance(high, int | float):
            raise RoomSearchRefused("切角範圍的上限與下限要是數字")
        return float(low), float(high), True
    raise RoomSearchRefused("切角範圍的上限與下限要是數字")


# 同一個角的兩條腿：一條最多是 0 時引擎當沒切。
_CORNER_PARTNER = {"front_corner_end_m": "front_corner_side_m", "front_corner_side_m": "front_corner_end_m",
                   "back_corner_end_m": "back_corner_side_m", "back_corner_side_m": "back_corner_end_m"}


def _plan_caps(scheme: Scheme, plan_range: dict[str, object], depth_low: float, width_low: float,
               library: Sequence[LibraryEntry] | None = None,
               settings: DesignSettings | None = None) -> dict[str, float]:
    """六格上限縮到原門窗放得下並直接回寫範圍；固定格也占預算，回傳只列真的縮過的格。"""
    widths = _opening_widths(scheme, library, settings)
    front = _front_wall(scheme)
    back = {"x0": "xL", "xL": "x0", "y0": "yL", "yL": "y0"}[front]
    side_walls = {"x0": ("y0", "yL"), "xL": ("yL", "y0"),
                  "y0": ("xL", "x0"), "yL": ("x0", "xL")}[front]
    needs = {"front": widths.get(front, 0.0), "back": widths.get(back, 0.0),
             "side": max(widths.get(side_walls[0], 0.0), widths.get(side_walls[1], 0.0))}
    words = {"front": "前牆", "back": "後牆", "side": "左右側牆"}
    fixed = _fixed_plan(scheme)
    caps: dict[str, float] = {}

    def shrink(cells: list[tuple[str, int]], available: float, wall: str) -> None:
        values: list[tuple[str, float, float, bool, int]] = []
        for key, copies in cells:
            low, high, ranged = _plan_ends(plan_range.get(key), fixed[key])
            partner = _CORNER_PARTNER.get(key)
            if partner is not None and _plan_ends(plan_range.get(partner), fixed[partner])[1] <= 0.0:
                # 角的另一條腿最多是 0：引擎當沒切（plan_walls._effective），這條腿不占牆長、也不用縮。
                low, high, ranged = 0.0, 0.0, False
            values.append((key, low, high, ranged, copies))
        total = sum(copies * high for _key, _low, high, _ranged, copies in values)
        if total <= available:
            return
        ranged_total = sum(copies * high for _key, _low, high, ranged, copies in values if ranged)
        fixed_total = total - ranged_total
        if fixed_total > available:
            raise RoomSearchRefused(f"門窗太寬，{words[wall]}切不了這麼多角：固定切角已占 {fixed_total:g} 公尺，"
                                    f"只剩 {available:g} 公尺")
        if ranged_total <= 0:
            raise RoomSearchRefused(f"門窗太寬，{words[wall]}切不了這麼多角：最多 "
                                    f"{max(0.0, available / sum(item[4] for item in values)):g} 公尺")
        ratio = (available - fixed_total) / ranged_total
        for key, low, high, ranged, _copies in values:
            if not ranged:
                continue
            capped = high * ratio
            if capped <= low:
                # 縮到等於下限也不行：引擎的範圍要下限小於上限（layout_settings.Span）。
                raise RoomSearchRefused(f"門窗太寬，{words[wall]}切不了這麼多角：最多 {capped:g} 公尺")
            span = plan_range[key]
            assert isinstance(span, dict)
            span["high"] = capped
            caps[key] = capped

    shrink([("front_corner_side_m", 1), ("back_corner_side_m", 1)], depth_low - needs["side"], "side")
    for end in ("front", "back"):
        shrink([(f"{end}_corner_end_m", 2), (f"side_{end}_inset_m", 2)], width_low - needs[end], end)
    return caps


def room_search_request(scheme: Scheme, body: object, *, today: datetime.date,
                        library: Sequence[LibraryEntry] | None = None,
                        settings: DesignSettings | None = None) -> tuple[dict[str, object], dict[str, float]]:
    """組第一階段設定與真正縮過的六格上限；上限寫進設定，額外回應資料不混進搜尋設定。"""
    # 縮過的上限要寫回設定：先整份複製，不改呼叫端送來的請求（修前連請求一起改掉，考卷比到的是同一個物件）。
    room_range = copy.deepcopy(_room_range(body))
    assert isinstance(body, dict)
    room = scheme.scene.room_m
    largest = {edge: _high(room_range.get(edge), getattr(room, edge)) for edge in EDGES}
    front = _front_wall(scheme)
    if scheme.scene.plan is not None and scheme.scene.plan.front_wall != front_wall_guess(scheme):
        # 平面記的前牆跟主位推定的不一樣：搜尋前後會用到不同方向（H5）。
        raise RoomSearchRefused("方案平面記的前牆跟主位推定的前牆不一樣，沒辦法搜房型")
    depth = DEPTH_AXIS[front]
    width = "Ly" if depth == "Lx" else "Lx"
    budget, custom = _budget(body), custom_ranges(body)
    rear = seat_rear(scheme, body, custom)
    spans = search_spans(scheme, largest[depth], largest[width], custom)
    check_seat_rear(spans, rear, largest[depth])
    layout: dict[str, object] = {
        "front_wall": front, "axis_offset_m": 0.0, **spans, **({} if rear is None else {"seat_rear_wall_min_m": rear}),
        "ear_height_m": scheme.receiver_set.primary.position_m[2],
        "room_range": room_range,
    }
    response: dict[str, object] = {
        "stage": "stage_one_fem_only", "layout": layout,
        "budget": budget, "convergence_run": min(budget, _integer("room_search.convergence_run")),
        "seed": today.year * 10000 + today.month * 100 + today.day,
        "n_startup_trials": _integer("room_search.n_startup_trials"), "batch_size": _integer("search.batch_size"),
        "max_workers": _integer("search.max_workers"), "constant_liar": advanced_default("search.constant_liar") is not False,
        "stage_one_refine": {
            "top_n": _integer("room_search.top_n"),
            "far_control_min_front_distance_m": advanced_number("room_search.far_control_m"),
            "area_control_max_spread": advanced_number("room_search.area_spread"),
            "area_control_min_difference": advanced_number("room_search.area_difference"),
        },
    }
    caps: dict[str, float] = {}
    plan_range = room_range.get("plan")
    for raw in plan_range.values() if isinstance(plan_range, dict) else ():
        _plan_ends(raw, 0.0)  # 切角格先照 01 的用字驗是不是數字，再驗範圍界線，最後才縮上限（#1933）
    try:  # 門窗縮切角上限前，先照搜尋設定同一份模型驗（含房型輸入界線），超界輸入不能被縮掉後開跑（#1933）
        RoomRange.model_validate(room_range)
    except ValidationError as exc:
        raise RoomSearchRefused(plain_error(exc)) from exc
    low = {edge: float(span["low"]) if isinstance(span := room_range.get(edge), dict) else float(getattr(room, edge))
           for edge in EDGES}
    if isinstance(plan_range, dict):
        caps = _plan_caps(scheme, plan_range, low[depth], low[width], library, settings)
        if not any(isinstance(room_range.get(edge), dict) for edge in EDGES) and not _plan_varies(scheme, plan_range):
            # 長寬高全固定、切角只給了一條腿而另一條腿最多是 0：引擎每題都當沒切，等於搜同一間房（sol 複查）。
            raise RoomSearchRefused("切角範圍搜不出不同的房間：角要兩條腿都能大於 0 才會切，請把另一條腿也給範圍或固定值")
    missing = missing_potential_corners(
        scheme, plan_range if isinstance(plan_range, dict) else {}, front, _fixed_plan(scheme),
        lambda raw, fixed: _plan_ends(raw, fixed)[:2], depth_low=low[depth], depth_high=largest[depth],
        width_high=largest[width], library=library, settings=settings,
    )
    if missing:
        raise RoomSearchRefused(plain_plan_message(
            f"側牆分了區，那一側切出來的斜牆要自己給材質（corner_materials）：{'、'.join(missing)}"
        ))
    return response, caps


def _plan_varies(scheme: Scheme, plan_range: dict[str, object]) -> bool:
    """六格裡至少一格的範圍真的會改變房型：側牆內推有範圍，或角的一條腿有範圍、另一條腿最多大於 0。"""
    fixed = _fixed_plan(scheme)
    for key in ("side_front_inset_m", "side_back_inset_m", *_CORNER_PARTNER):
        low, high, ranged = _plan_ends(plan_range.get(key), fixed[key])
        if not ranged or high <= low:
            continue
        partner = _CORNER_PARTNER.get(key)
        if partner is None or _plan_ends(plan_range.get(partner), fixed[partner])[1] > 0.0:
            return True
    return False


def room_search_settings(scheme: Scheme, body: object, *, today: datetime.date) -> dict[str, object]:
    """01 的房型範圍 → 第一階段搜尋設定（還沒驗；開跑時照開始擺位搜尋頁同一支驗）。"""
    settings, _caps = room_search_request(scheme, body, today=today)
    return settings


def _opening_ids(library: Sequence[LibraryEntry]) -> Callable[[SurfaceMaterial, ZoneDesign | None], bool]:
    """01 認門窗的同一條（與 ``plan_corners.opening_matcher`` 共用，含 construction 自製門窗，不看代號名字）。"""
    return opening_matcher(library)


def _under(zone: SurfaceZone, setting: ZoneDesign | None) -> tuple[SurfaceMaterial, MaterialScattering | None]:
    """一區底下的原牆（``wallBase`` 的 ``under``）：背後換過的照設計設定記的換之前那一面，貼上去的層拆掉，其餘就是它。"""
    if setting is not None and setting.backing_entry is not None and setting.backing_wall is not None:
        return setting.backing_wall, setting.backing_scattering
    if isinstance(zone.material, MountedOnWall):
        return zone.material.wall, setting.mounted_wall_scattering if setting is not None else None
    return zone.material, zone.scattering


def _zone_setting(listed: Mapping[str, ZoneDesign], zone: SurfaceZone) -> ZoneDesign | None:
    return listed.get(zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY)


def _wall_base(zones: Sequence[SurfaceZone], openings: Sequence[RectangleZone],
               listed: Mapping[str, ZoneDesign],
               library: Sequence[LibraryEntry] = (), *, side: str | None = None) -> tuple[SurfaceMaterial, MaterialScattering | None]:
    """一面牆沒圈的地方（補滿區）的初始材質與散射（與 ``plan_corners``／``wallBase`` 共用同一套三層優先序）。"""
    rest = [zone for zone in zones if zone not in openings] or list(zones)
    if len(rest) == 1:
        return _under(rest[0], _zone_setting(listed, rest[0]))
    active_library = library or builtin_entries()
    items = wall_base_candidates(rest, listed, active_library, _opening_ids(active_library), side=side)
    if items:
        return items[0]
    return _under(rest[0], _zone_setting(listed, rest[0]))


def _adopt_wall_base(zones: Sequence[SurfaceZone], openings: Sequence[RectangleZone],
                     listed: Mapping[str, ZoneDesign], library: Sequence[LibraryEntry],
                     wall_value: float | None = None, *, side: str | None = None) -> tuple[SurfaceMaterial, MaterialScattering | None] | None:
    """採用補新空隙的底材：跟搜房型快照同一支挑法（``_wall_base``）；挑出來的若不是一般底材（03 指定、取代原牆的區），
    就不補、交給驗證報，不把 03 的材料抄進新空隙（sol 審第六～八輪）。"""
    active_library = library or builtin_entries()
    target = _wall_base(zones, openings, listed, library, side=side)
    # 散射只比數值、出處文字不算；比中了就沿用那一塊一般底材自己的紀錄（sol 第二次最後複查）。
    return next((_under(zone, _zone_setting(listed, zone)) for zone in zones
                 if zone not in openings and is_wall_base_zone(zone.material, _zone_setting(listed, zone),
                                                               library=active_library, is_opening=lambda _m, _s: False)
                 and _same_surface(_under(zone, _zone_setting(listed, zone)), target, wall_value)), None)


def _blank_fill_base(zones: Sequence[SurfaceZone], openings: Sequence[RectangleZone],
                     listed: Mapping[str, ZoneDesign],
                     library: Sequence[LibraryEntry]) -> tuple[SurfaceMaterial, MaterialScattering | None] | None:
    """判「既有的哪些 autoN 是一般空白補滿、可以重補」用的材質（第七輪的規則：第一塊一般補滿）。
    跟補新空隙用的底材（``_adopt_wall_base``）分開判斷：換了補空隙的底材，不能連帶改變哪些既有分區會被拆掉（sol 審第八輪）。"""
    active_library = library or builtin_entries()
    opening_set = set(openings)
    base_zones = [zone for zone in zones if zone not in opening_set
                  and is_wall_base_zone(zone.material, _zone_setting(listed, zone), library=active_library,
                                        is_opening=lambda _m, _s: False)]
    fills = [zone for zone in base_zones if isinstance(zone, RectangleZone) and is_fill_id(zone.id)] or base_zones
    return (fills[0].material, fills[0].scattering) if fills else None


def _own_wall_with_map(wall: str, zones: Sequence[SurfaceZone], size: tuple[float, float],
                       settings: DesignSettings | None,
                       is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
                       library: Sequence[LibraryEntry] = (),
                       ) -> tuple[tuple[SurfaceZone, ...], dict[str, RectangleZone]]:
    """一面牆換成 01 看到的樣子並記下「重編後代號 → 原門窗分區」，讓採用候選房時能把挪好的門窗對回原區。"""
    listed = settings.zones.get(wall, {}) if settings is not None else {}
    openings = [zone for zone in zones
                if isinstance(zone, RectangleZone) and is_opening(zone.material, _zone_setting(listed, zone))]
    material, scattering = _wall_base(zones, openings, listed, library, side=wall)
    if len(openings) == len(zones):
        return tuple(zones), {zone.id: zone for zone in openings}
    if not openings:
        return (WholeWallZone(area="whole_wall", material=material, scattering=scattering),), {}
    # 門窗的代號剛好長得像補滿（auto 接數字）就換一個沒人用的：房型搜尋換尺寸時補滿區會整批重編。
    used = {zone.id for zone in openings}
    kept: list[RectangleZone] = []
    origin_by_id: dict[str, RectangleZone] = {}
    for zone in openings:
        original = zone
        if is_fill_id(zone.id):
            fresh = next(name for index in range(1, len(openings) + 2) if (name := f"opening{index}") not in used)
            used.add(fresh)
            zone = zone.model_copy(update={"id": fresh})
        kept.append(zone)
        origin_by_id[zone.id] = original
    filled = fill_wall(wall, *size, kept, min_side_m=0.0)
    if filled.problems:
        raise RoomSearchRefused(f"門窗跟牆對不上，沒辦法用初始材質搜房型：{'；'.join(filled.problems)}")
    return (*kept, *(RectangleZone(area="rectangle", id=box.id, u_m=box.u_m, v_m=box.v_m, material=material,
                                   scattering=scattering) for box in filled.zones if box.id in filled.filled_ids)), origin_by_id


def _own_wall(wall: str, zones: Sequence[SurfaceZone], size: tuple[float, float], settings: DesignSettings | None,
              is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
              library: Sequence[LibraryEntry] = ()) -> tuple[SurfaceZone, ...]:
    """一面牆換成 01 看到的樣子：門窗原地留著，其餘照 01 那一列的初始材質（``wallBase`` 的挑法）整面補滿。"""
    rebuilt, _origin = _own_wall_with_map(wall, zones, size, settings, is_opening, library)
    return rebuilt


def _own_corners(scheme: Scheme, settings: DesignSettings | None) -> dict[str, object] | None:
    """斜牆初始材質：自選的完整保留；自動跟側牆的才拆層、換回背牆（與 04 共用）。"""
    plan = scheme.scene.plan
    if plan is None or not plan.corner_materials:
        return None
    if scheme.scene.surface_zones_by_wall is None:
        picked = picked_corner_materials(scheme, settings)
        return {name: (PlanCornerMaterial(material=item.material.wall)
                       if name not in picked and isinstance(item.material, MountedOnWall)
                       else item).model_dump(mode="json") for name, item in plan.corner_materials.items()}
    try:
        baseline = derive_baseline(scheme, settings=settings).scheme.scene.plan
    except BaselineRefused as exc:
        raise RoomSearchRefused(f"斜牆的初始材質推不出來，沒辦法用初始材質搜房型：{exc}") from exc
    assert baseline is not None  # 原牆跟設計同一個平面
    return {name: item.model_dump(mode="json") for name, item in (baseline.corner_materials or {}).items()}


def stage_one_snapshot(scheme: Scheme, *, library: Sequence[LibraryEntry] = (), settings: DesignSettings | None = None) -> Scheme:
    """開跑那一份方案快照照第一階段的前提改：聲源當全向、家具與天雲拿掉（設計稿 01：第一階段有限元素不含家具，
    家具、天雲到 02 才進來）。牆面用這間房自己的（老闆 12-04 拍板，取代 11-30 的六面同一個阻抗）：每一面照 01 那一列的
    初始材質，門窗原地留著，03 貼上去的東西拿掉；斜牆照它自己的初始材質。``library`` 與 ``settings`` 是認門窗與原牆用的
    材料庫與設計設定。存著的方案不動；其餘前提（主位加六方向）照搜尋那一道檢查講。"""
    if scheme.speaker_setup is not None and scheme.speaker_setup.mount == "desk":
        raise RoomSearchRefused("搜房型只收書架腳架或落地，不收桌面")
    document = scheme.model_dump(mode="json") | {"source_model": "omnidirectional", "furniture": None}
    # 01 只放空間（老闆 12-01：喇叭在 02 設）：還沒設喇叭就照 02 勾喇叭設定的同一組補代表書架、放腳架，不叫人去設看不到的格子
    # （Astra 審 01 只放空間第 1 條）。
    if scheme.speaker_setup is None:
        document["speaker_setup"] = default_speaker_setup()
    scene = scheme.scene
    if scene.surface_zones_by_wall is not None:
        is_opening = _opening_ids(library)
        document["scene"]["surface_zones_by_wall"] = {
            wall: [zone.model_dump(mode="json") for zone in _own_wall(wall, zones, wall_size_m(scene.room_m, wall), settings,
                                                                      is_opening, library)]
            for wall, zones in scene.surface_zones_by_wall.items()}
    if scene.plan is not None and scene.plan.corner_materials:
        document["scene"]["plan"] = document["scene"]["plan"] | {"corner_materials": _own_corners(scheme, settings)}
    try:
        return Scheme.model_validate(document)
    except ValueError as exc:
        raise RoomSearchRefused(f"用初始材質整理出來的房間驗不過：{plain_error(exc)}") from exc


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
    if (number := status.best_trial) is not None:
        # 搜尋送算的是統一空殼；畫面要的是使用者自己的牆與門窗，所以重擺一次（舊資料夾存的本來就是真牆）；檔讀不到就不給圖，不拖累清單。
        best = _or_none(lambda: placed(real_walls_scheme(store, number).model_dump(mode="json") if status.pareto_front
                                       else json.loads(own_path(store.path, store.candidate_path(number)).read_bytes())["scheme"]))
    # 這一場照哪個耳高搜（模式的耳高）：01 換了模式後「用第 N 間」要先比對，不把另一個模式的座位存回方案（Astra 審 #1557 第 1 條）。
    return {"asked": status.asked, "budget": store.settings.budget, "best": best,
            "ear_height_m": store.settings.layout.ear_height_m, "best_trial": status.best_trial,
            **search_clock(status, store.settings.budget), "refine": _refine_count(store, status)}


def _refine_count(store: SearchStore, status: SearchStatus) -> dict[str, int] | None:
    """最後細算那一段做到第幾份（頁底「細算 2／7 間」）：入選的每一間都算（前幾名加對照）；還沒開始細算是 None。"""
    # 不看修改時間：外圈下結論會重寫 status.json，但搜尋停下後 state 不會回到 running，用 state 判斷才不會把這一輪的摘要誤判成上一輪的。
    if status.state == "running":
        return None
    path = store.path / "stage_one_refine.json"
    try:
        summary = StageOneRefineStatus.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    return {"done": sum(seat.state != "pending" for seat in summary.results), "total": len(summary.selection.candidates)}


def _wall_segments(scheme: Scheme) -> dict[str, list[list[float]]] | None:
    """四面直牆（x0／xL／y0／yL）在平面輪廓裡實際對應的逆時針牆段起訖點（房間座標）；長方形回 None。"""
    plan = scheme.scene.plan
    if plan is None:
        return None
    room = scheme.scene.room_m
    frame = plan.frame(room)
    segments: dict[str, list[list[float]]] = {}
    for edge in plan.plan_walls(room).edges(plan_limits()):
        if edge.wall in (FRONT, BACK, LEFT, RIGHT):
            segments[frame.box_wall(edge.wall)] = [list(frame.to_room(edge.start)), list(frame.to_room(edge.end))]
    return segments


def _is_plain_fill(zone: RectangleZone, base_mat: SurfaceMaterial,
                   base_scat: MaterialScattering | None, setting: ZoneDesign | None) -> bool:
    """只有完全無設計設定、材質散射同底牆的 autoN 才算一般空白補滿候選；有任何設定的 autoN 一律保留。"""
    return (
        is_fill_id(zone.id)
        and zone.material == base_mat
        and zone.scattering == base_scat
        and setting is None
    )


def _rect_overlaps(first: RectangleZone, second: RectangleZone) -> bool:
    return (
        first.u_m[0] < second.u_m[1]
        and second.u_m[0] < first.u_m[1]
        and first.v_m[0] < second.v_m[1]
        and second.v_m[0] < first.v_m[1]
    )


def _plain_fill_rects(
    wall_label: str,
    old_size: tuple[float, float],
    anchors: Sequence[RectangleZone],
) -> set[tuple[tuple[float, float], tuple[float, float]]]:
    """對原牆非一般補滿區跑一次標準補滿，得出原牆原本的「一般空白補滿」位置集合（有自己接縫的 autoN 不在裡面）。"""
    if not anchors:
        return set()
    baseline = fill_wall(wall_label, *old_size, [Box(zone.id, zone.u_m, zone.v_m) for zone in anchors], min_side_m=0.0)
    if baseline.problems:
        return set()
    return {(box.u_m, box.v_m) for box in baseline.zones if box.id in baseline.filled_ids}


def _resize_only_wall(
    wall: str,
    orig_zones: Sequence[SurfaceZone],
    new_size: tuple[float, float],
    moved_openings: Sequence[RectangleZone],
) -> tuple[SurfaceZone, ...] | None:
    """房間尺寸變動但這面牆沒挪門窗：走 01 調整尺寸（``zone_edit._resize_wall``），保住全部原代號且絕不合併 autoN。"""
    entries = [zone.model_dump(mode="json") for zone in orig_zones]
    resized = _resize_wall(entries, wall, *new_size)
    if "blocked" in resized:
        if not moved_openings:
            raise RoomSearchRefused(f"{resized.get('reason', '調整後的分區無法無縫蓋滿這一面')}")
        return None
    raw_coords = resized.get("zones")
    if not isinstance(raw_coords, dict):
        return tuple(orig_zones)
    coords = cast(dict[str, dict[str, tuple[float, float]]], raw_coords)
    # 若這面牆有門窗，只有 _resize_wall 沒改變任何門窗座標／大小（與 refit_walls 一致）才直接用，否則退回保大小重補。
    for opening in moved_openings:
        next_box = coords.get(opening.id)
        if next_box is None or tuple(next_box["u_m"]) != opening.u_m or tuple(next_box["v_m"]) != opening.v_m:
            return None
    return tuple(
        zone.model_copy(update={"u_m": tuple(coords[zone.id]["u_m"]), "v_m": tuple(coords[zone.id]["v_m"])})
        if isinstance(zone, RectangleZone) and zone.id in coords else zone
        for zone in orig_zones
    )


def _collect_kept_zones(
    wall_label: str,
    orig_zones: Sequence[SurfaceZone],
    old_size: tuple[float, float],
    moved_openings: Sequence[RectangleZone],
    opening_ids: set[str],
    base: tuple[SurfaceMaterial, MaterialScattering | None] | None,
    listed: Mapping[str, ZoneDesign],
) -> tuple[list[RectangleZone], list[RectangleZone]]:
    """保留挪好的門窗、非一般補滿區與使用者自切 autoN；門窗若蓋到自切 autoN 則白話拒絕。
    在標準補滿位置的一般空白補滿一律拆掉重補（回傳第二份）：留下來會變成不在標準位置的碎塊，下次採用就被當成自切的區拒絕
    （sol 審第八輪找碴第 6 條）。"""
    kept: list[RectangleZone] = [*moved_openings]
    anchors_orig: list[RectangleZone] = []
    plain_candidates: list[RectangleZone] = []
    for zone in orig_zones:
        if not isinstance(zone, RectangleZone):
            continue
        if zone.id in opening_ids:
            anchors_orig.append(zone)
            continue
        if base is not None and _is_plain_fill(zone, base[0], base[1], _zone_setting(listed, zone)):
            plain_candidates.append(zone)
            continue
        if is_fill_id(zone.id) and any(_rect_overlaps(zone, opening) for opening in moved_openings):
            raise RoomSearchRefused(f"這一間房的門窗會蓋到你在{wall_label}切開的區，先合併或移開再採用")
        anchors_orig.append(zone)
        kept.append(zone)
    plain_rects = _plain_fill_rects(wall_label, old_size, anchors_orig)
    dismantled: list[RectangleZone] = []
    for zone in plain_candidates:
        if (zone.u_m, zone.v_m) in plain_rects:
            dismantled.append(zone)
            continue
        if any(_rect_overlaps(zone, opening) for opening in moved_openings):
            raise RoomSearchRefused(f"這一間房的門窗會蓋到你在{wall_label}切開的區，先合併或移開再採用")
        kept.append(zone)
    return kept, dismantled


def _adopt_one_wall(wall: str, wall_label: str, orig_zones: Sequence[SurfaceZone], old_size: tuple[float, float],
                    new_size: tuple[float, float], refitted_wall: Sequence[SurfaceZone],
                    origin_map: Mapping[str, RectangleZone],
                    base: tuple[SurfaceMaterial, MaterialScattering | None] | None,
                    listed: Mapping[str, ZoneDesign],
                    blank_base: tuple[SurfaceMaterial, MaterialScattering | None] | None = None,
                    scored: Sequence[tuple[SurfaceMaterial | float, MaterialScattering | None]] = (),
                    wall_value: float | None = None,
                    ) -> tuple[SurfaceZone, ...]:
    """單一面牆採用：只碰 01 打新尺寸、手拖門窗會碰的牆；尺寸沒變且門窗未挪逐位元原樣；永不合併 autoN 分區。"""
    if not any(isinstance(zone, RectangleZone) for zone in orig_zones):
        return tuple(orig_zones)
    moved_openings: list[RectangleZone] = []
    moved_any = False
    for zone in refitted_wall:
        if isinstance(zone, RectangleZone) and zone.id in origin_map:
            orig = origin_map[zone.id]
            if zone.u_m != orig.u_m or zone.v_m != orig.v_m:
                moved_any = True
            moved_openings.append(orig.model_copy(update={"u_m": zone.u_m, "v_m": zone.v_m}))
    if new_size == old_size and not moved_any:
        return tuple(orig_zones)
    if not moved_any:
        try:
            resized = _resize_only_wall(wall, orig_zones, new_size, moved_openings)
        except RoomSearchRefused as exc:
            raise RoomSearchRefused(f"{wall_label}套不進這一間房：{exc}") from exc
        if resized is not None:
            # 01 調整尺寸長到原牆外的一般空白補滿也要跟搜尋算分的空白一樣；03 的區、只被裁短的不比（sol 最後複查）。
            grown = [zone for zone in resized if isinstance(zone, RectangleZone) and zone not in orig_zones
                     and (zone.u_m[1] > old_size[0] or zone.v_m[1] > old_size[1]) and blank_base is not None
                     and _is_plain_fill(zone, blank_base[0], blank_base[1], _zone_setting(listed, zone))]
            _check_new_gaps(wall_label, grown, scored, wall_value)
            return resized
    opening_ids = {zone.id for zone in origin_map.values()}
    kept, dismantled = _collect_kept_zones(wall_label, orig_zones, old_size, moved_openings,
                                           opening_ids, blank_base, listed)
    filled = fill_wall(wall_label, *new_size, [Box(zone.id, zone.u_m, zone.v_m) for zone in kept], min_side_m=0.0)
    if filled.problems:
        raise RoomSearchRefused(f"{wall_label}套不進這一間房：{'；'.join(filled.problems)}")
    if dismantled and base is not None and blank_base is not None and not _same_surface(blank_base, base, wall_value):
        # 重補的一塊會跨過兩種空白材料，分不開：寧可白話拒絕，不存錯材料（sol 審第八輪複查與找碴）。
        raise RoomSearchRefused(f"{wall_label}的門窗要挪、空白的地方要重補，但這面牆的空白有兩種材質，"
                                "分不清重補要用哪一種；先把這面牆的空白改成同一種初始材質再採用")
    if filled.filled_ids and base is None:
        raise RoomSearchRefused(f"{wall_label}沒有一般底材可補門窗挪出的空隙，沒辦法採用")
    if not filled.filled_ids:
        return tuple(kept)
    assert base is not None
    added = tuple(RectangleZone(area="rectangle", id=box.id, u_m=box.u_m, v_m=box.v_m,
                                material=base[0], scattering=base[1])
                  for box in filled.zones if box.id in filled.filled_ids)
    _check_new_gaps(wall_label, added, scored, wall_value)
    return (*kept, *added)


def _adopt_walls(user: Scheme, candidate: Scheme, library: Sequence[LibraryEntry],
                 settings: DesignSettings | None) -> dict[str, tuple[SurfaceZone, ...]]:
    """用搜尋同一支 ``stage_one_walls.refit_walls`` 只挪門窗，03 分區、貼層、原代號與有自訂設定的 autoN 原樣留著。"""
    user_zones = user.scene.surface_zones_by_wall
    assert user_zones is not None
    is_opening = _opening_ids(library)
    names = wall_words(user)
    wall_values = user.scene.scattering_by_wall or {}
    opening_only: dict[str, tuple[SurfaceZone, ...]] = {}
    origin_maps: dict[str, dict[str, RectangleZone]] = {}
    base_by_wall: dict[str, tuple[SurfaceMaterial, MaterialScattering | None] | None] = {}
    blank_by_wall: dict[str, tuple[SurfaceMaterial, MaterialScattering | None] | None] = {}
    for wall, zones in user_zones.items():
        listed = settings.zones.get(wall, {}) if settings is not None else {}
        openings = [zone for zone in zones
                    if isinstance(zone, RectangleZone) and is_opening(zone.material, _zone_setting(listed, zone))]
        # 跟搜房型快照、01 的 wallBase 同一支挑法，不另寫一套（sol 審第七、八輪）。
        base_by_wall[wall] = _adopt_wall_base(zones, openings, listed, library, wall_values.get(wall), side=wall)
        blank_by_wall[wall] = _blank_fill_base(zones, openings, listed, library)
        rebuilt, origin_map = _own_wall_with_map(wall, zones, wall_size_m(user.scene.room_m, wall), settings, is_opening, library)
        opening_only[wall] = rebuilt
        origin_maps[wall] = origin_map

    base_for_refit = user.model_copy(update={"scene": user.scene.model_copy(
        update={"surface_zones_by_wall": opening_only})})
    projected = base_for_refit.model_copy(update={"scene": base_for_refit.scene.model_copy(
        update={"room_m": candidate.scene.room_m, "plan": candidate.scene.plan})})
    try:
        refitted, short = refit_walls(projected, base_for_refit, plan_searched=False)
    except ValueError as exc:
        raise RoomSearchRefused(f"門窗放不進這一間房，沒辦法採用：{plain_plan_message(plain_error(exc))}") from exc
    if short > 0.0:
        raise RoomSearchRefused(f"門窗放不進這一間房（差 {short:.2f} 公尺），沒辦法採用")
    refitted_walls = refitted.scene.surface_zones_by_wall or {}

    return {
        wall: _adopt_one_wall(
            wall, names.get(wall, wall), orig_zones, wall_size_m(user.scene.room_m, wall),
            wall_size_m(candidate.scene.room_m, wall), refitted_walls.get(wall, ()),
            origin_maps[wall], base_by_wall[wall],
            settings.zones.get(wall, {}) if settings is not None else {},
            blank_by_wall[wall], _candidate_blanks(candidate, wall), wall_values.get(wall),
        )
        for wall, orig_zones in user_zones.items()
    }


def _same_surface(first: tuple[SurfaceMaterial, MaterialScattering | None],
                  second: tuple[SurfaceMaterial, MaterialScattering | None], wall_value: float | None = None) -> bool:
    """算起來是不是同一面牆：材料一樣、散射係數數值一樣；散射的出處文字不算（sol 最後複查第 2 條）。沒填散射的照引擎的取法
    （``scattering_row``）算成那面牆填的數、沒填就是產品預設值（sol 第三次最後複查）。"""
    def numbers(scattering: MaterialScattering | None) -> object:
        if scattering is None:
            return (MATERIAL_SCATTERING_DEFAULT_S if wall_value is None else wall_value), None
        return scattering.value, scattering.bands
    return first[0] == second[0] and numbers(first[1]) == numbers(second[1])


def _scored_fills(zones: Sequence[SurfaceZone]) -> list[tuple[SurfaceMaterial, MaterialScattering | None]]:
    """候選那一面牆搜尋算分用的空白材料：補滿區（autoN）或整面一區的材料。"""
    return [(zone.material, zone.scattering) for zone in zones
            if isinstance(zone, WholeWallZone) or (isinstance(zone, RectangleZone) and is_fill_id(zone.id))]


def _candidate_blanks(candidate: Scheme, wall: str) -> list[tuple[SurfaceMaterial | float, MaterialScattering | None]]:
    """候選那一面牆算分用的空白：補滿區或整面一區；六面固定阻抗格式只取阻抗數字來比（材料只有一個出生地）。"""
    zones = (candidate.scene.surface_zones_by_wall or {}).get(wall)
    if zones is not None:
        return list(_scored_fills(zones))
    fixed = (candidate.scene.impedance_pa_s_per_m_by_wall or {}).get(wall)
    return [] if fixed is None else [(fixed, None)]


def _matches_scored(zone: RectangleZone, item: tuple[SurfaceMaterial | float, MaterialScattering | None],
                    wall_value: float | None) -> bool:
    scored, scattering = item  # 候選是六面固定阻抗格式時只有阻抗數字可比
    if isinstance(scored, float):
        return (isinstance(zone.material, ConstantImpedance) and zone.material.impedance_pa_s_m == scored
                and _same_surface((zone.material, zone.scattering), (zone.material, scattering), wall_value))
    return _same_surface((zone.material, zone.scattering), (scored, scattering), wall_value)


def _check_new_gaps(wall_label: str, added: Sequence[RectangleZone],
                    scored: Sequence[tuple[SurfaceMaterial | float, MaterialScattering | None]],
                    wall_value: float | None = None) -> None:
    """採用補出來的空白（只看這一次補的，01 調整尺寸縮放的原區不算），材料要跟搜尋算分那一間的空白一樣；不一樣（例如搜尋
    之後改過牆面設定）就白話拒絕、請重新搜尋，不存一個沒算過的材料（sol 最後複查第 1 條）。"""
    if scored and any(not any(_matches_scored(zone, item, wall_value) for item in scored)
                      for zone in added):
        raise RoomSearchRefused(f"{wall_label}要補的空白跟搜尋算分那一間用的材料不一樣（可能是搜尋之後改過牆面設定），"
                                "請重新搜尋再採用")


def _check_new_corners(candidate: Scheme, scene: Scene) -> None:
    """採用時切到的角，存下的斜牆材料與引擎實際散射必須等於候選算分用的；挑過與沒挑都要比（H7 第五、六輪）。"""
    plan, cut = scene.plan, cut_corners(candidate.scene.plan, candidate.scene.room_m)
    if plan is None or not cut:
        return
    frame = plan.frame(scene.room_m)
    for corner in sorted(cut):
        if not same_corner_surface(scene, candidate, corner, frame.box_wall(corner)):
            raise RoomSearchRefused(f"這一間房的{CORNER_ZH.get(corner, corner)}跟搜尋算分時用的材料不一樣（可能是搜尋之後改過），請重新搜尋再採用")


def _adopted_scene(user: Scheme, candidate: Scheme, *, library: Sequence[LibraryEntry] = (),
                   settings: DesignSettings | None = None) -> Scene:
    """使用者原方案換成候選那一間的長寬高與平面，保住 03 分區／貼層／代號／自選斜牆材質與固定六面阻抗。"""
    room = candidate.scene.room_m
    scene_doc: dict[str, object] = user.scene.model_dump(mode="json")
    scene_doc["room_m"] = {"Lx": room.Lx, "Ly": room.Ly, "Lz": room.Lz}
    if user.scene.surface_zones_by_wall is not None:
        scene_doc["surface_zones_by_wall"] = {
            wall: [zone.model_dump(mode="json") for zone in zones]
            for wall, zones in _adopt_walls(user, candidate, library, settings).items()}
        scene_doc.pop("impedance_pa_s_per_m_by_wall", None)
    else:
        assert user.scene.impedance_pa_s_per_m_by_wall is not None
        scene_doc["impedance_pa_s_per_m_by_wall"] = dict(user.scene.impedance_pa_s_per_m_by_wall)
        scene_doc.pop("surface_zones_by_wall", None)
    user_corners = picked_corner_materials(user, settings)
    if not plan_has_shape(candidate.scene.plan, room):
        if user.scene.plan is not None and (user_corners or not plan_has_shape(user.scene.plan, user.scene.room_m)):
            scene_doc["plan"] = zero_plan_document(user.scene.plan.front_wall, user_corners)
        else:
            scene_doc.pop("plan", None)
    else:
        assert candidate.scene.plan is not None
        plan_doc = candidate.scene.plan.model_dump(mode="json")
        if user_corners:
            plan_doc["corner_materials"] = {name: item.model_dump(mode="json") for name, item in user_corners.items()}
        else:
            plan_doc.pop("corner_materials", None)
        scene_doc["plan"] = plan_doc
        filled = cast(dict[str, object], fill_corner_materials({"scene": scene_doc}, library=library, settings=settings))
        scene_doc = cast(dict[str, object], filled["scene"])
    try:
        scene = Scene.model_validate(scene_doc)
    except ValueError as exc:
        raise RoomSearchRefused(f"套用這一間房的牆面驗不過：{plain_plan_message(plain_error(exc))}") from exc
    _check_new_corners(candidate, scene)
    return scene


def adopt_room(user: Scheme, candidate: Scheme, *, library: Sequence[LibraryEntry] = (),
               settings: DesignSettings | None = None) -> Scheme:
    """把使用者自己的完整方案套成候選那一間的長寬高、平面與擺位，留住 03 分區、貼層、代號與自選斜牆材質。"""
    scene = _adopted_scene(user, candidate, library=library, settings=settings)
    doc = user.model_dump(mode="json")
    doc["scene"] = scene.model_dump(mode="json")
    cand_speakers = {key: {"x": pt.x, "y": pt.y, "z": pt.z} for key, pt in candidate.speakers.items()}
    doc["speakers"] = {key: cand_speakers.get(key, point) for key, point in doc["speakers"].items()}
    cand_receivers = {pt.receiver_id: list(pt.position_m) for pt in candidate.receiver_set.points}
    doc["receiver_set"]["points"] = [
        {**point, "position_m": cand_receivers.get(point["receiver_id"], point["position_m"])}
        for point in doc["receiver_set"]["points"]]
    try:
        return Scheme.model_validate(doc)
    except ValueError as exc:
        raise RoomSearchRefused(f"套用這一間房驗不過：{plain_error(exc)}") from exc


def adopt_placed(user: Scheme, candidate: Scheme, *, library: Sequence[LibraryEntry] = (),
                 settings: DesignSettings | None = None) -> dict[str, object]:
    """採用第 N 間 API 回給前端寫回表單的內容（房間、平面、分區／固定阻抗、擺位），不在前端重算。"""
    scene = _adopted_scene(user, candidate, library=library, settings=settings)
    room = scene.room_m
    return {
        "room_m": {"Lx": room.Lx, "Ly": room.Ly, "Lz": room.Lz},
        "speakers": {key: {"x": point.x, "y": point.y, "z": point.z} for key, point in candidate.speakers.items()},
        "primary_m": list(candidate.receiver_set.primary.position_m),
        "receivers": {point.receiver_id: list(point.position_m) for point in candidate.receiver_set.points},
        "plan": None if scene.plan is None else scene.plan.model_dump(mode="json"),
        "surface_zones_by_wall": None if scene.surface_zones_by_wall is None else {
            wall: [zone.model_dump(mode="json") for zone in zones]
            for wall, zones in scene.surface_zones_by_wall.items()},
        "impedance_pa_s_per_m_by_wall": None if scene.impedance_pa_s_per_m_by_wall is None else dict(
            scene.impedance_pa_s_per_m_by_wall),
    }


def placed(document: dict[str, object]) -> dict[str, object]:
    """01 的 3D 換成這一間、或候選預覽要的：房間長寬高、兩支喇叭、主位、每一個座位點、完整平面、牆段對應與牆面分區。"""
    scheme = Scheme.model_validate(document)
    room = scheme.scene.room_m
    return {"room_m": {"Lx": room.Lx, "Ly": room.Ly, "Lz": room.Lz},
            "speakers": {key: {"x": point.x, "y": point.y, "z": point.z} for key, point in scheme.speakers.items()},
            "primary_m": list(scheme.receiver_set.primary.position_m),
            "receivers": {point.receiver_id: list(point.position_m) for point in scheme.receiver_set.points},
            "plan": None if scheme.scene.plan is None else scheme.scene.plan.model_dump(mode="json"),
            "wall_segments": _wall_segments(scheme),
            "surface_zones_by_wall": None if scheme.scene.surface_zones_by_wall is None else {
                wall: [zone.model_dump(mode="json") for zone in zones]
                for wall, zones in scheme.scene.surface_zones_by_wall.items()}}


def _axes(values: Sequence[float] | None) -> dict[str, float] | None:
    """三項低頻尺（越小越好）：超低頻、中低頻、座位穩定度。"""
    return None if values is None else dict(zip(("low", "mid", "seat"), values, strict=True))


def _told(value: object, key: str = "") -> object:
    """要給網頁的回覆：每一句原因從夾著檔名、資料夾名、路徑或系統原文（都有英文或斜線）的那一截起不給，其餘原樣。"""
    if isinstance(value, dict):
        return {name: _told(inner, name) for name, inner in value.items()}
    if isinstance(value, list):
        return [_told(inner) for inner in value]
    if key not in ("problem", "reason") or not isinstance(value, str) or not value or value.startswith("不可估："):
        return value  # 「不可估」後面是計分的原因代號，照給
    return re.split(r"(?:^|：)[^：]*(?:[A-Za-z]{2,}|[/\\])", value, maxsplit=1)[0] or "目前讀不到"


def _linked_away(store: SearchStore, trial: int) -> bool:
    """細算結果檔或整個細算資料夾連到外面：共用讀檔端准資料夾搬走（#1991），給人看的這裡當讀不回。"""
    return _or_none(lambda: own_path(store.path, store.refine_result_path(trial))) is None


def _room_item(store: SearchStore, row: ShortlistRow, rebuild: Callable[[SearchStore, int], Scheme]) -> dict[str, object]:
    """一席要給 01 看的：三項、第幾層、真牆對照、兩份附件、房間與擺位；讀不回就帶原因、不補數字。"""
    linked = _linked_away(store, row.trial_number)
    values, check = (None, None) if linked else (row.values, row.real_walls)
    item: dict[str, object] = {"trial": row.trial_number, "rank": row.refine_rank,
        "axes": None if values is None else _axes(values.axes),
        "pareto": None if values is None or values.pareto_layer is None else {
            "front": values.pareto_layer == 1, "layer": values.pareto_layer},
        "real_walls": None if check is None else {"state": check.state, "axes": _axes(check.axes), "reason": check.reason},
        # 兩份只提醒的附件（#1991）：附近擺位的低頻穩健度、純幾何早反射；以前的資料夾沒有，兩格都是 None。
        "nearby_placements": None if row.nearby_placements is None else row.nearby_placements.model_dump(mode="json"),
        "early_reflections": None if row.early_reflections is None else row.early_reflections.model_dump(mode="json")}
    scheme: Scheme | None = None
    problem = "細算結果讀不回" if linked else row.reason
    try:
        scheme = None if values is None else rebuild(store, row.trial_number)
    except (OSError, ValueError) as error:
        problem = f"這一間的牆面重建不起來：{error}"
    if values is None or scheme is None or values.principal_db is None:
        return item | {"problem": problem or "這一間沒有主位低頻起伏"}
    return item | {"room_m": [values.length_m, values.width_m, values.height_m],
                   "seat_from_front_m": _from_front(scheme, store.settings.layout.front_wall), "principal_db": values.principal_db,
                   "placed": placed(scheme.model_dump(mode="json"))}


def room_rows(folder: Path) -> dict[str, object]:
    """細算完的前幾間（照細算名次）：房間長寬高、主位離前牆、主位低頻起伏。

    ``axes``（統一空殼的三項）、``pareto``（第幾層、在不在前緣）、``real_walls``（換回真牆的對照：狀態、三項、原因）三格並排給，
    不給總分；改成三項以前的資料夾三格都是 None（#1966）。``placed`` 一律是使用者自己的牆與門窗，不是空殼。
    細算還沒有摘要回空清單；某一間讀不回就那一列帶原因、不補數字。有摘要時另給 ``three_axis``（這一場是不是三項並排）、
    ``front_wall``，與 ``others``：一起細算但沒進決賽的對照席，同一種列多一格 ``roles``，只能看、不能採用（#1995）。
    """
    store = SearchStore.open(folder)
    progress = _progress(store)
    shortlist = stage_one_shortlist(store)
    if shortlist is None:
        return {"rooms": [], **progress}
    # 對照席不採用，只照同一份真牆重建給人看；舊的單一總分那一場不列（頁面也不畫），不白白重建。
    others = () if shortlist.single_score else tuple(row for row in shortlist.rows if not row.is_top_n)
    return {"rooms": _told([_room_item(store, row, adoption_scheme) for row in shortlist.rows if row.is_top_n]),
            "others": _told([_room_item(store, row, real_walls_scheme) | {"roles": list(row.roles)} for row in others]),
            "three_axis": not shortlist.single_score, "front_wall": store.settings.layout.front_wall, **progress}


def room_curve(folder: Path, trial: int) -> dict[str, object]:
    """那一間細算（每 1 Hz）的主位頻響（左右兩聲道各一條）與兩支一起的主位、周圍 6 點（畫成主位一條線＋範圍淡帶）；只給細算過的那幾間。

    ``real_together`` 是換回真實原牆重算的同一組曲線，``reflections`` 是逐條早反射（落點、晚多少）；沒有或讀不回就是 None（#1995）。"""
    store = SearchStore.open(folder)
    shortlist = stage_one_shortlist(store)
    row = None if shortlist is None else next((row for row in shortlist.rows if row.trial_number == trial), None)
    if row is None or row.values is None or _linked_away(store, trial):
        raise RoomSearchRefused(f"試算 {trial} 沒有細算結果")
    real = paths = None
    if row.real_walls is not None and row.real_walls.state == "scored":
        real = _or_none(lambda: _curves(json.loads(own_path(store.path, real_walls_result_path(store, trial)).read_bytes()))["together"])
    if row.early_reflections is not None and row.early_reflections.state == "done":
        paths = _or_none(lambda: ReflectionFile.model_validate_json(own_path(store.path, reflections_path(store, trial)).read_bytes())
                         .advisory.model_dump(mode="json", include={"paths"})["paths"])
    return {**_curves(json.loads(store.refine_result_path(trial).read_bytes())), "real_together": real, "reflections": paths}


def _or_none(read: Callable[[], object]) -> object:
    """附帶的那一份（對照曲線、逐條反射、目前第一名的圖）讀不到或讀到一半被換掉：那一份不給，其餘照給。"""
    try:
        return read()
    except (OSError, ValueError, KeyError):
        return None


def best_curve(folder: Path, trial: int) -> dict[str, object]:
    """搜尋中目前第一名那一題（搜的時候 01 房間圖下面那兩張）：跟細算那一份同樣的兩組曲線，加上兩個分項與比上一個第一名好幾成。

    只給帳本裡有分數的那一題；「上一個第一名」是試算編號比這一題小、有分數的各題裡分數最小的那一題
    （照編號、不照帳本的行序：一批裡誰先算完誰先寫，跟搜尋自己判第一名的順序一樣照編號）。
    三項並排的資料夾沒有第一名可比，``gain`` 是 None，另給 ``axes`` 三項（#1966）；舊的單一合分資料夾照舊、``axes`` 是 None。
    """
    store = SearchStore.open(folder)
    rows = ledger.read_for(store).rows
    index = next((i for i, row in enumerate(rows) if row.trial_number == trial and row.outcome == "scored"), None)
    if index is None:
        raise RoomSearchRefused(f"試算 {trial} 還沒有分數")
    document = json.loads(store.candidate_path(trial).read_bytes())
    before = [row.score for row in rows if row.trial_number < trial and row.outcome == "scored" and row.score is not None]
    score, previous = rows[index].score, min(before, default=None)
    gain = None if score is None or previous is None or previous <= 0 else (previous - score) / previous
    parts = {item.name: item.value_db for item in TypeAdapter(StageOneScore).validate_python(document["score"]).components}
    return {"trial": trial, **_curves(document), "principal_db": parts.get("own_line_ripple_rms_db"),
            "robustness_db": parts.get("seat_robustness_rms_db"), "gain": gain,
            "axes": _axes(rows[index].scores)}


def _curves(document: dict[str, object]) -> dict[str, object]:
    curves = _stage_one_frequency(document)["curves"]
    assert isinstance(curves, list)
    try:
        together = _together(TypeAdapter(tuple[StageOneSpeakerCurves, ...]).validate_python(document["curves"]))
    except RoomSearchRefused:
        together = None  # 各支頻率軸對不上：兩支一起那張不畫，主位那張照畫（不拖累原本就畫得出來的）
    return {"curves": [{"role": curve["role"], "points": [point for point in curve["points"]
                                                           if point[1] is not None and math.isfinite(point[1])]}
                       for curve in curves],
            "together": together}


def _together(speakers: Sequence[StageOneSpeakerCurves]) -> dict[str, object]:
    """兩支喇叭一起放時主位與周圍每一點的聲級（dB）：每一點把各支的能量相加再換 dB（各支分開算的，沒有相位，只能照能量加）。
    頁面畫成 04 低頻那一種：主位一條線、主位與周圍各點的上下範圍一條淡帶（老闆 12-05：六條全畫沒意思）。
    某一支在那個頻點沒有值、不是有限的正數，那一點那個頻點就不給（不拿另一支的能量補）。"""
    frequencies = speakers[0].primary.frequencies_hz
    if any(seat.frequencies_hz != frequencies for speaker in speakers for seat in (speaker.primary, *speaker.surrounding)):
        raise RoomSearchRefused("各支喇叭的頻率軸不一樣，兩支一起的聲級畫不出來")

    def together(columns: Sequence[tuple[float | None, ...]]) -> list[list[float]]:
        points: list[list[float]] = []
        for frequency, energies in zip(frequencies, zip(*columns, strict=True), strict=True):
            usable = [value for value in energies if value is not None and math.isfinite(value) and value > 0]
            level = level_db(math.fsum(usable)) if len(usable) == len(energies) else None
            if level is not None:
                points.append([frequency, level])
        return points

    by_direction = [{seat.direction_relative_to_primary: seat.fem_energy for seat in speaker.surrounding} for speaker in speakers]
    return {"main": together([speaker.primary.fem_energy for speaker in speakers]),
            "seats": [{"direction": seat.direction_relative_to_primary,
                       "points": together([energies[seat.direction_relative_to_primary] for energies in by_direction])}
                      for seat in speakers[0].surrounding]}
