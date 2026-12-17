"""決賽那幾間的純幾何 1–2 階早反射提醒單（#1991，核心是 #1978）：只提醒、不計分、不淘汰，不求解。

**門窗自己挑。** 第一階段把「牆上不是補滿的分區」都當門窗，那是給房間換尺寸用的；拿來提醒會把吸音板也算進去。
這裡只收認得出來的：內建材料裡名字是門或窗的那幾筆，或背後是空氣的構造（兩面都是空氣，跟材料頁同一個認法）。
貼了一層東西的看背後那一片。認不出來的（自己填的固定阻抗、不在內建庫的實測表）不當門窗，但逐塊列出來讓人知道。

**存檔綁幾何，也綁內容。** 房間、平面、音速、喇叭、座位與門窗任何一樣換了，指紋就不同，舊的提醒單不會掛到新方案上。
只看檔案自己寫的指紋擋不住「別席的內容貼上這一席的標頭」，所以續跑只沿用跟上次細算摘要一字不差的那一份，其餘照原幾何重算。
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path

from aosr.materials.construction_models import Assembly, MountedOnWall, SurfaceMaterial
from aosr.materials.library import builtin_entries, fixed_surface
from aosr.reporting.early_reflection_advisory import (
    ADVISORY_SCHEMA_VERSION, NOTICE, CeilingAdvice, WallOpening, early_reflection_advisory, scheme_openings,
)
from aosr.reporting.scheme import Scheme
from aosr.search.stage_one_nearby import own_path, plain_reason, without_paths
from aosr.search.stage_one_refine_record import write_atomic
from aosr.search.stage_one_reflections_record import ReflectionDigest, ReflectionFile, advisory_digest
from aosr.search.stage_one_trial import real_walls_scheme
from aosr.search.store import SearchStore

PREFIX = "refined-early-reflections-"
# 一塊牆面分區是不是門窗：是、不是、認不出來（None）。參數是哪一面、分區代號、材料。
OpeningRule = Callable[[str, str, SurfaceMaterial], bool | None]


@cache
def _builtin_surfaces() -> tuple[tuple[object, bool], ...]:
    """內建材料庫每一筆固定材料，與它的名字是不是門或窗。"""
    return tuple((surface, re.search("[門窗]", entry.label) is not None) for entry in builtin_entries()
                 if (surface := fixed_surface(entry)) is not None)


def builtin_opening(wall: str, zone_id: str, material: SurfaceMaterial) -> bool | None:
    """只靠方案裡存的材料認；搜尋資料夾沒有使用者自己的材料庫，自訂的固定阻抗與實測表認不出來就說認不出來。"""
    if isinstance(material, MountedOnWall):  # 貼上去的板子：背後認得出是門窗才算門窗，其餘就是一塊板子
        return builtin_opening(wall, zone_id, material.wall) is True
    known = next((opening for surface, opening in _builtin_surfaces() if surface == material), None)
    if known is not None:
        return known
    return material.backing == "air" if isinstance(material, Assembly) else None


def pick_openings(scheme: Scheme, rule: OpeningRule = builtin_opening) -> tuple[tuple[WallOpening, ...], tuple[str, ...]]:
    """（認得出來的門窗、認不出是不是門窗的分區「牆面:代號」）；確定不是門窗的（吸音板、一般牆材）兩邊都不列。"""
    zones = scheme.scene.surface_zones_by_wall or {}
    materials = {(wall, getattr(zone, "id", None)): zone.material for wall, items in zones.items() for zone in items}
    judged = [(item, rule(item.room_wall, item.opening_id, materials[item.room_wall, item.opening_id]))
              for item in scheme_openings(scheme)]
    return (tuple(item for item, opening in judged if opening),
            tuple(f"{item.room_wall}:{item.opening_id}" for item, opening in judged if opening is None))


def geometry_digest(scheme: Scheme, openings: Sequence[WallOpening]) -> str:
    """提醒單用到的全部幾何輸入：房間、平面、音速、喇叭、座位、聲道與門窗；方案名稱與牆面材料不算。"""
    scene = scheme.scene.model_dump(mode="json", include={"room_m", "plan", "sound_speed_m_s"})
    content = {"scene": scene, **scheme.model_dump(mode="json", include={"speakers", "receiver_set", "channel_group"}),
               "openings": [item.model_dump(mode="json") for item in openings]}
    return "early-reflection-geometry-v1:" + hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def reflections_path(store: SearchStore, number: int) -> Path:
    return store.refine_dir / f"{PREFIX}{store.refine_result_path(number).name}"


def pending_reflections(store: SearchStore, number: int) -> ReflectionDigest:
    return ReflectionDigest(trial_number=number, record_file=reflections_path(store, number).relative_to(store.path).as_posix())


def failed_reflections(store: SearchStore, number: int, reason: str) -> ReflectionDigest:
    """算不出來只記原因；那一席照樣留在決賽名單。"""
    return ReflectionDigest(trial_number=number, record_file=pending_reflections(store, number).record_file, state="failed",
                            reason=without_paths(reason))


def _verified(store: SearchStore, number: int, scheme: Scheme) -> ReflectionDigest:
    """存檔要是這一席、這一份幾何、現在這一版提醒單；對不上就不收。沿用與顯示都走這一支。"""
    digest = ReflectionFile.model_validate_json(own_path(store.path, reflections_path(store, number)).read_bytes()).digest
    openings, unrecognized = pick_openings(scheme)
    if digest.trial_number != number or digest.advisory_schema_version != ADVISORY_SCHEMA_VERSION:
        raise ValueError("早反射提醒的試算編號或版本跟現在的不同")
    if (digest.geometry_digest, digest.unrecognized_zones) != (geometry_digest(scheme, openings), unrecognized):
        raise ValueError("早反射提醒綁的房間、擺位或門窗跟這一席現在的真牆方案不同")
    return digest


def run_reflections(store: SearchStore, number: int, previous: ReflectionDigest | None = None) -> ReflectionDigest:
    """跟 ``previous``（上次細算摘要記的那一份）一字不差、又核對得過的存檔才沿用；沒有上次、對不上或壞了就照原幾何重算
    （純幾何、毫秒級）。喇叭貼牆、喇叭不是剛好兩支這類幾何算不出來的，接住並寫成白話原因；存檔位置連到外面就不讀不寫。"""
    try:
        path = own_path(store.path, reflections_path(store, number))
        scheme = real_walls_scheme(store, number)
    except ValueError as error:
        return failed_reflections(store, number, f"早反射提醒沒算成：{plain_reason(error)}")
    if previous is not None and previous.state == "done":
        try:
            if _verified(store, number, scheme) == previous:
                return previous
        except (OSError, ValueError):
            pass
    openings, unrecognized = pick_openings(scheme)
    try:
        advisory = early_reflection_advisory(scheme, openings=openings)
    except ValueError as error:
        return failed_reflections(store, number, f"早反射提醒沒算成：{error}")
    digest = ReflectionDigest(trial_number=number, state="done", record_file=pending_reflections(store, number).record_file,
        advisory_schema_version=advisory.schema_version, geometry_digest=geometry_digest(scheme, openings),
        advisory_digest=advisory_digest(advisory), openings=openings, unrecognized_zones=unrecognized,
        summary=advisory.summary, ceiling=advisory.ceiling, corners=advisory.corners)
    store.refine_dir.mkdir(exist_ok=True)
    write_atomic(path, ReflectionFile(digest=digest, advisory=advisory).model_dump_json())
    return digest


def shown_reflections(store: SearchStore, number: int, recorded: ReflectionDigest | None) -> ReflectionDigest | None:
    """要給人看之前重讀存檔；不見了、壞了、換過或綁的是別的幾何，就照實說讀不回。"""
    if recorded is None or recorded.state != "done":
        return recorded
    try:
        if _verified(store, number, real_walls_scheme(store, number)) != recorded:
            raise ValueError("存檔跟細算摘要記的不同（細算後被換過），要重跑細算")
    except (OSError, ValueError, KeyError) as error:
        return failed_reflections(store, number, f"早反射提醒讀不回：{plain_reason(error)}")
    return recorded


def _cloud_text(ceiling: CeilingAdvice) -> str:
    if not ceiling.spots:
        return "時間窗內沒有天花一次反射"
    speakers = {"left": "左", "right": "右"}
    spots = "、".join(speakers[spot.speaker_role] + (
        "放得下" if spot.cloud_fits_centred else "放不下" if spot.cloud_shift_m is None else f"要挪 {spot.cloud_shift_m:.2f} m")
        for spot in ceiling.spots)
    both = ceiling.both
    return f"2 m 天雲 {spots}" + ("" if both is None else
        f"，兩支一起蓋要寬 {both.width_m:.2f}×深 {both.depth_m:.2f} m（{'放得下' if both.fits_ceiling else '放不下'}）")


def reflections_text(recorded: ReflectionDigest | None) -> str:
    """報告與清單同一句：門窗衝突幾條、2 m 天雲、切角多幾條。"""
    head = f"早反射（{NOTICE}）"
    if recorded is None:
        return f"{head}：沒有這份附件"
    if recorded.summary is None or recorded.ceiling is None or recorded.corners is None:
        return f"{head}：{recorded.reason or '尚未完成'}"
    total = recorded.summary.total
    return (f"{head}：落在門窗上的一次反射 {total.first_order_on_opening} 條、二次 {total.second_order_on_opening} 條"
            f"（一次反射的處理圈壓到門窗 {total.first_order_zone_on_opening} 條）；{_cloud_text(recorded.ceiling)}；"
            f"切角多餘的一次反射 {len(recorded.corners.extra_first_order)} 條"
            + (f"；另有 {len(recorded.unrecognized_zones)} 塊分區認不出是不是門窗、沒算進去：{'、'.join(recorded.unrecognized_zones)}"
               if recorded.unrecognized_zones else ""))
