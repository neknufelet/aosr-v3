"""網頁去哪裡找一份切法的替身（surrogate，縮減模型；#1093；建替身見 ``aosr.gui.surrogate_builds``，#1098）。

一份切法一格：``data_dir/surrogates/<格子代號>/surrogate.npz``，旁邊照縮減模型存檔的規矩放 manifest 與留出驗證收據。
格子代號是方案裡「匯出完整模型、核替身會用到的那幾格」的雜湊（照 ``export_operators`` 與搜尋命令列的准用閘門讀）：
房間尺寸、每面牆的分區矩形（代號、座標、順序都算：閘門照名字與順序比面片）、喇叭與座位座標（座位照座位組的順序）、
空氣（密度、聲速）、低頻軸（替身的頻率軸要算得了它）、用途（#1628：留出驗證的分數跟用途走，換用途就要重建；家用那一個不寫進去，
已經放好的格子名字照舊）。材料、散射、反射階數都不算：同一份切法換材料共用同一份替身；
原牆或固定區存的材料換了，開跑與預覽照訓練說明核（``check_original_walls``，#1100），換過就要重建、新的蓋掉這一格。
非長方形房間另算平面（牆怎麼推）與斜牆的材料（斜牆照固定材質疊進替身，換了就是另一份替身；斜牆的散射不算）。

物理身分刻意不算進來：程式改了物理身分，舊替身由命令列的准用閘門判（核得過就沿用、不行就拒收並講原因），網頁不自己猜。
這裡只回答「去哪裡找」；准不准用一律交給命令列的閘門（網格雜湊、物理身分、座標、空氣、頻率軸逐項核），不拿別份切法的替身頂替。
唯一先講的是評分依據（用途、六類權重、評分設定、評分程式）：照收據寫的比，不照格子名字猜——加用途之前兩個用途共用一格，
現在家用那一格裡可能是控制室的收據（#1992 第 1 輪返工）。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.shoebox import Wall
from aosr.gradient.surrogate_coverage import FixedTarget
from aosr.gradient.surrogate_files import MODEL_FILE
from aosr.gradient.surrogate_fixed_checks import unchecked_reason
from aosr.gradient.surrogate_scoring_change import RECEIPT_UNREADABLE, receipt_scoring_problems, recorded_basis
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path
from aosr.physics.report_plan import ordered_corner_zones
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme, effective_scene_plan

SLOTS_DIR: Final = "surrogates"
SURROGATE_FILE: Final = MODEL_FILE
SLOT_VERSION: Final = "aosr.gui.surrogate_slot.v1"
# 格子加用途之前只有這一個正式用途，它的格子名字不帶用途、逐字照舊。
UNMARKED_PURPOSE: Final = "dedicated_two_channel_listening_room"
OTHER_PURPOSE_TEXT: Final = "這份切法的替身是照別的用途驗的，方案的用途換了，要重建替身"
OLD_SLOT_TEXT: Final = "這份切法的替身是舊版格式／舊格留下的，要照現在的設定重驗或重建替身"


def slot_document(scheme: Scheme) -> dict[str, object]:
    """算格子代號的那一份內容（照牆序；整面一區的牆不列矩形）。"""
    scene = scheme.scene
    zones = scene.surface_zones_by_wall or {}
    partitions = {wall.wall_name(): [[zone.id, list(zone.u_m), list(zone.v_m)]
                                     for zone in zones.get(wall.wall_name(), ()) if isinstance(zone, RectangleZone)]
                  for wall in Wall.all()}
    plan = effective_scene_plan(scene)
    return {
        "version": SLOT_VERSION,
        "room_m": [scene.room_m.length(axis) for axis in range(3)],
        "partitions": {wall: rectangles for wall, rectangles in partitions.items() if rectangles},
        "speakers": {name: list(point.as_tuple()) for name, point in sorted(scheme.speakers.items())},
        "receivers": [[point.receiver_id, list(point.position_m)] for point in scheme.receiver_set.points],
        "density_kg_m3": scene.density_kg_m3, "sound_speed_m_s": scene.sound_speed_m_s,
        "low_frequency_axis": None if scene.low_frequency_axis is None else scene.low_frequency_axis.value,
        # 非長方形房間（#1403 第四刀 e3）：平面決定網格，斜牆材質疊進替身（固定圖層）；長方體與全零平面照舊。
        **({} if plan is None else {
            "plan": plan.model_dump(mode="json", exclude={"corner_materials", "corner_zones"}),
            "corner_materials": {name: item.material.model_dump(mode="json")
                                 for name, item in sorted((plan.corner_materials or {}).items())}}),
        # 斜牆分區（#2026 第三棒）每一區是替身的設計面片（同六面的矩形）：只看切法（代號、u、v），材料與散射不進格子；
        # 沒切分區的方案沒有這一格，格子代號逐位不變。
        **({} if plan is None or not plan.corner_zones else {
            "corner_partitions": {corner: [[cell.id, list(cell.u_m), list(cell.v_m)] for cell in cells]
                                  for corner, cells in ordered_corner_zones(plan.corner_zones)}}),
        **({} if scheme.purpose == UNMARKED_PURPOSE else {"purpose": scheme.purpose}),
    }


def slot_key(scheme: Scheme) -> str:
    text = json.dumps(slot_document(scheme), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def slot_dir(data_dir: Path, scheme: Scheme) -> Path:
    return data_dir / SLOTS_DIR / slot_key(scheme)


def surrogate_path(data_dir: Path, scheme: Scheme) -> Path:
    """這份切法的替身該放的位置（不管在不在）。"""
    return slot_dir(data_dir, scheme) / SURROGATE_FILE


def missing_parts(path: Path) -> list[str]:
    """替身三件（模型、manifest、留出驗證收據）缺哪幾件；空的就是三件都在。"""
    parts = {"替身模型": path, "替身說明檔（manifest）": manifest_path(path), "留出驗證收據": receipt_path(path)}
    return [name for name, part in parts.items() if not part.is_file()]


def found_surrogate(data_dir: Path, scheme: Scheme) -> Path | None:
    """三件都在就回模型路徑，缺任何一件就當沒有（准不准用另由命令列閘門判）。"""
    path = surrogate_path(data_dir, scheme)
    return None if missing_parts(path) else path


def _unusable(reasons: str) -> str:
    return f"這份切法的替身不能沿用：{reasons}，要重建替身"


def _elsewhere(data_dir: Path, scheme: Scheme) -> str | None:
    """這一格缺件時，同一份切法、登記簿別的用途那幾格裡有沒有三件齊的替身；有就照它的收據講是哪一種，沒有回 None。"""
    texts = set()
    names = {item.name for item in load_quality_targets(config_path("quality_targets.toml")).purposes} - {scheme.purpose}
    for name in names:
        path = found_surrogate(data_dir, scheme.model_copy(update={"purpose": name}))
        if path is None:
            continue
        try:
            basis = recorded_basis(path)
        except (OSError, ValueError):
            texts.add(_unusable(RECEIPT_UNREADABLE))
            continue
        # 第 1、2 版收據沒記用途：只知道是舊的，不猜它是哪個用途的。
        texts.add(OLD_SLOT_TEXT if basis is None or basis["purpose"] == scheme.purpose else OTHER_PURPOSE_TEXT)
    return next((text for text in (OLD_SLOT_TEXT, OTHER_PURPOSE_TEXT) if text in texts), next(iter(texts), None))


def rebuild_reason(data_dir: Path, scheme: Scheme) -> str | None:
    """不必開跑就知道要重建的那一句；None 是沒有（還沒建過，或評分依據對得上）。預覽與開跑共用這一支。"""
    path = surrogate_path(data_dir, scheme)
    if missing_parts(path):
        return _elsewhere(data_dir, scheme)
    problems = receipt_scoring_problems(path, scheme.purpose)
    return _unusable("；".join(problems)) if problems else None


def surrogate_files(data_dir: Path, scheme: Scheme) -> list[Path]:
    """「要不要重建計算資料」那一行會碰的計算資料（第 2 輪 F6）：這份切法那一格、登記簿別的用途那幾格（這一格缺件時
    ``surrogate_slots`` 會去找），每格模型、說明檔、驗證收據三件。"""
    names = [item.name for item in load_quality_targets(config_path("quality_targets.toml")).purposes if item.name != scheme.purpose]
    files: list[Path] = []
    for purpose in [scheme.purpose, *names]:
        path = surrogate_path(data_dir, scheme.model_copy(update={"purpose": purpose}))
        files += [path, manifest_path(path), receipt_path(path)]
    return files


def unchecked(surrogate: Path, configuration: Mapping[str, object], fixed: Sequence[FixedTarget],
              ties: Iterable[Sequence[str]]) -> str | None:
    """准用清單有固定材料時：替身裝進格子之前有沒有用這一組起跑配置核過每個候選（#1082 段 2-8）；沒有就回原因、要重建
    （開跑那一道自己再比一次身分：逐欄相同才沿用紀錄的數字、否則照舊重核，#1142；這裡只讓網頁先講、不說「可以直接開搜尋」）。"""
    return unchecked_reason(surrogate.parent, manifest_path(surrogate), configuration, fixed, ties)
