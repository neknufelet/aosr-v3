"""結果頁要畫的資料，跟結果檔分開存一份（``<計算代號>.views.json``）。

三塊：早期反射（每條路徑的到達時間、大小、牆上的反射點，兩支喇叭、每一個座位）、聽位能量（每個座位逐頻的
總能量、直達加早期、晚期）、低頻聲壓場（:mod:`aosr.reporting.run_views_field` 在同一次有限元素求解裡取的）。

只給人看，不進任何分數：反射時間窗 :data:`REFLECTION_WINDOW_MS` 是結果頁畫圖用的，評分那一把住在品質登記簿
``quality_targets.toml`` 的 ``reflections_and_echo.window_upper_ms``（#1468 起兩邊都是 20 ms，考卷
``tests/engine/test_early_window_twenty_ms.py`` 綁兩邊同值）；這一支不在物理身分的閉包裡（``physics_stage`` 不載入它），
改它不會讓已存結果要重算。
"""
from __future__ import annotations

import base64
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from aosr.reporting.scheme import has_room_objects
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.shoebox import Point, Room
from aosr.physics.furniture_scene import FurnitureLaneInputs, furniture_lane_inputs
from aosr.physics.plan_report_paths import plan_path_table
from aosr.physics.report_io import ReportInput, ReportOutput, SolverInputs, solver_inputs
from aosr.physics.report_path_table import build_path_table
from aosr.physics.report_plan import RoomPlan, effective_plan
from aosr.physics.report_surfaces import RectangleZone, ZonesByWall, rectangle_zone_at
from aosr.physics.room_paths import image_source_paths
from aosr.reporting.result import SchemeResult
from aosr.reporting.run_views_field import FieldSolve, plane_slices
from aosr.reporting.run_views_plan import OutlineWall, plan_outline, plan_path_bounces

VIEWS_SCHEMA_VERSION: Literal["aosr.run_views.v1"] = "aosr.run_views.v1"
# 結果頁反射圖的時間窗與階數（老闆定的結果頁樣子：20 ms、一到三階）；評分不讀這兩格。
REFLECTION_WINDOW_MS = 20.0
REFLECTION_MAX_ORDER = 3
# 每條反射的大小取這一段的平均，跟自訂房間高音頁的回聲圖同一段（人耳最敏感、反射最分得出來）。
LEVEL_BAND_HZ = (500.0, 2000.0)
# 聲壓場以「每個頻點的最大值」為 0 dB；喇叭附近 NEAR_SOURCE_M 以內不算最大值（點聲源旁邊會無限大，
# 拿它當 0 dB 整張圖會全暗），那幾點照存、夾在 0 dB。每格存成 0～255 的整數，一格 FIELD_STEP_DB。
NEAR_SOURCE_M = 0.3
FIELD_STEP_DB = 0.25
FIELD_LEVELS = 255
FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
Vec3 = tuple[float, float, float]


class ReflectionPath(BaseModel):
    """一條路徑；直達是 order 0、``t_ms`` 0、``db`` 0。

    ``via`` 每一個反彈點一格（落在牆邊同時碰兩面時寫成 ``"x0+floor"``）；``zones`` 跟它一格對一格，列出那一點碰到的
    每一面牆與它落在哪一個分區（那一面沒切區就是 None）；家具反射寫成 ``"furniture:<家具代號>"``、分區那一格是空的。
    ``points`` 是喇叭、每一個反彈點、座位依序連成的折線。
    """

    model_config = FROZEN
    order: int = Field(ge=0)
    via: tuple[str, ...]
    zones: tuple[tuple[tuple[str, str | None], ...], ...]
    points: tuple[Vec3, ...]
    t_ms: float
    db: float


class PairReflections(BaseModel):
    model_config = FROZEN
    speaker_id: str
    receiver_id: str
    role: str
    direct_ms: float
    paths: tuple[ReflectionPath, ...]


class Reflections(BaseModel):
    model_config = FROZEN
    window_ms: float
    max_order: int
    level_band_hz: tuple[float, float]
    pairs: tuple[PairReflections, ...]


class PairEnergy(BaseModel):
    """一支喇叭到一個座位逐頻的能量（dB，同一個基準，四條可以直接疊在一張圖上）。"""

    model_config = FROZEN
    speaker_id: str
    receiver_id: str
    total_db: tuple[float, ...]
    direct_db: tuple[float, ...]
    early_db: tuple[float, ...]
    late_db: tuple[float, ...]


class SeatEnergy(BaseModel):
    model_config = FROZEN
    frequencies_hz: tuple[float, ...]
    pairs: tuple[PairEnergy, ...]


class FieldPlaneView(BaseModel):
    model_config = FROZEN
    name: str
    origin: Vec3
    u: Vec3
    v: Vec3
    nu: int = Field(ge=2)
    nv: int = Field(ge=2)


class SpeakerField(BaseModel):
    """一支喇叭：每個頻點的最大值（dB，跟聽位能量同一個基準），與每片面 base64 的 uint8（頻點 × nv × nu，0 是最大）。"""

    model_config = FROZEN
    max_db: tuple[float, ...]
    planes: dict[str, str]


class LowFrequencyField(BaseModel):
    model_config = FROZEN
    frequencies_hz: tuple[float, ...]
    step_db: float
    near_source_m: float
    planes: tuple[FieldPlaneView, ...]
    speakers: dict[str, SpeakerField]


class RunViews(BaseModel):
    model_config = FROZEN
    schema_version: Literal["aosr.run_views.v1"]
    scheme_id: str
    physics_identity: str
    scene_fingerprint: str
    room_m: Vec3
    speakers: dict[str, Vec3]
    receivers: dict[str, Vec3]
    primary_receiver_id: str
    reflections: Reflections
    seat_energy: SeatEnergy
    low_frequency_field: LowFrequencyField | None
    # 非長方形房間（#1450）才有：地板輪廓，逆時針每一段牆；``room_m`` 是它的外框。長方形不寫這一鍵。
    outline: tuple[OutlineWall, ...] | None = Field(default=None, exclude_if=lambda value: value is None)


def _db(value: float) -> float:
    return round(10.0 * math.log10(max(value, 1e-30)), 2)


def _round(point: Sequence[float]) -> Vec3:
    return (round(float(point[0]), 4), round(float(point[1]), 4), round(float(point[2]), 4))


Hit = tuple[tuple[str, ...], tuple[tuple[tuple[str, str | None], ...], ...], tuple[Vec3, ...]]


def _zone(wall: str, point: tuple[float, float, float], zones: ZonesByWall | None) -> str | None:
    cells = () if zones is None else zones.get(wall, ())
    rectangles = [cell for cell in cells if isinstance(cell, RectangleZone)]
    return rectangle_zone_at(wall, point, rectangles).id if rectangles else None


def _plan_geometry(plan: RoomPlan, solved: SolverInputs, furniture: FurnitureLaneInputs | None) -> tuple[Hit, ...]:
    """非長方形房間：路徑表每一列牆面列的反彈點，一列對一列；分區照求解實際命中的圖層（斜牆不分區，那一格是 None）。"""
    bounces = plan_path_bounces(plan=plan, room_m=solved.room, source=solved.source, receiver=solved.receiver,
                                reflection_order_k=REFLECTION_MAX_ORDER, furniture=furniture,
                                zones_by_wall=solved.surface_zones_by_wall)
    ends = (solved.source.as_tuple(), solved.receiver.as_tuple())
    return tuple((tuple("+".join(wall for wall, _zone in hits) for hits, _ in path),
                  tuple(hits for hits, _ in path),
                  tuple(_round(p) for p in (ends[0], *(point for _, point in path), ends[1])))
                 for path in bounces)


def _plan_hit(walls: tuple[Hit, ...], index: int, sequence: tuple[str, ...]) -> Hit:
    """路徑表第 ``index`` 列的反彈點；兩次列舉只靠列號接起來，所以先核牆名序列對得上（審查 #1450），
    日後路徑表自己重排或把家具列插進牆面列中間時直接擋下，不把甲路徑的點配上乙路徑的能量。"""
    hit = walls[index] if index < len(walls) else None
    if hit is None or tuple(wall for via in reversed(hit[0]) for wall in via.split("+")) != sequence:
        raise ValueError(f"結果頁反射圖的反彈點跟路徑表第 {index} 列對不上（{'、'.join(sequence)}）")
    return hit


def _geometry(inputs: ReportInput) -> dict[tuple[tuple[str, ...], float], Hit]:
    """同一組鏡像幾何的反彈點與所在分區，用牆名序列與路程當鑰匙（路徑表那一列沒有存反彈點）。"""
    paths = image_source_paths(inputs.room_m, inputs.source_m, inputs.receiver_m, inputs.sound_speed_m_s,
                               max_order=REFLECTION_MAX_ORDER, materials=None)
    zones = inputs.surface_zones_by_wall
    out = {}
    for path in paths:
        # 鑰匙照路徑表的牆名序列（從接收點那一側往回列）；畫的折線與 via 照聲音走的次序，從喇叭那一側數起。
        walls = tuple(wall for bounce in path.bounces for wall in bounce.walls)
        ahead = tuple(reversed(path.bounces))
        points = (inputs.source_m.as_tuple(), *(bounce.point for bounce in ahead), inputs.receiver_m.as_tuple())
        out[walls, round(path.dist_m, 9)] = (
            tuple("+".join(b.walls) for b in ahead),
            tuple(tuple((wall, _zone(wall, b.point, zones)) for wall in b.walls) for b in ahead),
            tuple(_round(p) for p in points))
    return out


def _pair_reflections(inputs: ReportInput, report: ReportOutput, *, speaker_id: str, receiver_id: str,
                      role: str, contact_rel: float | None) -> PairReflections:
    """一到三階、相對直達 :data:`REFLECTION_WINDOW_MS` 內的每一條；大小照路徑表同一支程式在反射頻段算。

    非長方形房間（``inputs.plan``）走房間殼那一支路徑表（:func:`plan_path_table`），反彈點一列對一列另取。"""
    solved = solver_inputs(inputs)
    points = report.points or ()
    band = [(row.frequency_hz, row.scattering) for row in points
            if LEVEL_BAND_HZ[0] <= row.frequency_hz <= LEVEL_BAND_HZ[1]]
    if not band:
        raise ValueError("報表逐點表沒有反射頻段的頻點，結果頁反射圖算不了")
    frequencies = tuple(f for f, _ in band)
    scattering = tuple(s for _, s in band)
    rho_c = solved.density_kg_m3 * solved.sound_speed_m_s
    furniture = furniture_lane_inputs(inputs.furniture, (solved.room.Lx, solved.room.Ly, solved.room.Lz),
                                      frequencies, rho_c, contact_rel=contact_rel)
    if inputs.plan is not None:
        table = plan_path_table(
            plan=inputs.plan, room_m=solved.room, source=solved.source, receiver=solved.receiver,
            sound_speed_m_s=solved.sound_speed_m_s, density_kg_m3=solved.density_kg_m3,
            materials_by_wall=solved.materials_by_wall, frequencies_hz=frequencies,
            scattering_coefficient=scattering, reflection_order_k=REFLECTION_MAX_ORDER,
            source_model=solved.source_model, furniture=furniture,
            surface_zones_by_wall=solved.surface_zones_by_wall)
        plan_walls = _plan_geometry(inputs.plan, solved, furniture)
    else:
        table = build_path_table(
            room=solved.room, source=solved.source, receiver=solved.receiver, sound_speed_m_s=solved.sound_speed_m_s,
            rho_c_pa_s_per_m=rho_c, density_kg_m3=solved.density_kg_m3,
            materials_by_wall=solved.materials_by_wall if solved.surface_zones_by_wall is None else {},
            surface_zones_by_wall=solved.surface_zones_by_wall, frequencies_hz=frequencies,
            scattering_coefficient=scattering, reflection_order_k=REFLECTION_MAX_ORDER,
            source_model=solved.source_model, furniture=furniture)
        box_walls = _geometry(inputs)
    direct = next(row for row in table.rows if row.order == 0)
    paths = []
    for index, row in enumerate(table.rows):
        relative_ms = (row.delay_s - direct.delay_s) * 1000.0
        if relative_ms > REFLECTION_WINDOW_MS:
            continue
        if row.reflection_point_m is not None:
            via: tuple[str, ...] = (f"furniture:{row.furniture_id}",)
            hits: tuple[tuple[tuple[str, str | None], ...], ...] = ((),)
            line: tuple[Vec3, ...] = (_round(solved.source.as_tuple()), _round(row.reflection_point_m),
                                      _round(solved.receiver.as_tuple()))
        elif inputs.plan is not None:
            via, hits, line = _plan_hit(plan_walls, index, row.wall_sequence)
        else:
            via, hits, line = box_walls[row.wall_sequence, round(row.distance_m, 9)]
        paths.append(ReflectionPath(order=row.order, via=via, zones=hits, points=line, t_ms=round(relative_ms, 3),
                                    db=_db(float(np.mean(row.relative_direct_energy)))))
    return PairReflections(speaker_id=speaker_id, receiver_id=receiver_id, role=role,
                           direct_ms=round(direct.delay_s * 1000.0, 3),
                           paths=tuple(sorted(paths, key=lambda path: (path.t_ms, path.order))))


def _seat_energy(result: SchemeResult) -> SeatEnergy:
    pairs = []
    frequencies: tuple[float, ...] | None = None
    for pair in result.pairs:
        points = pair.report.points or ()
        axis = tuple(row.frequency_hz for row in points)
        if frequencies is None:
            frequencies = axis
        elif axis != frequencies:
            raise ValueError("各對報表的逐點頻率軸不同")
        pairs.append(PairEnergy(
            speaker_id=pair.speaker_id, receiver_id=pair.receiver_id,
            total_db=tuple(_db(row.total_energy) for row in points),
            direct_db=tuple(_db(row.direct_energy) for row in points),
            early_db=tuple(_db(row.direct_energy + row.reflected_energy + row.interference_energy) for row in points),
            late_db=tuple(_db(row.late_energy) for row in points)))
    return SeatEnergy(frequencies_hz=frequencies or (), pairs=tuple(pairs))


def _encode(levels: np.ndarray) -> str:
    return base64.b64encode(levels.astype(np.uint8).tobytes()).decode("ascii")


def _field(solve: FieldSolve, room: Room, speakers: Mapping[str, Point]) -> LowFrequencyField:
    """每支喇叭每個頻點以最大值為 0 dB（喇叭附近不算），量成 :data:`FIELD_STEP_DB` 一格的整數。最大值是 0 的頻點沒有基準可比，
    聲壓是 0 的點（被貼材封死）直接記最暗那一級。"""
    planes = solve.planes
    points = np.concatenate([plane.points(room) for plane in planes])
    ranges = plane_slices(planes)
    out: dict[str, SpeakerField] = {}
    for name, energy in solve.energy_by_speaker.items():
        source = np.asarray(speakers[name].as_tuple())
        far = np.linalg.norm(points - source[None, :], axis=1) > NEAR_SOURCE_M
        reference = energy[:, far].max(axis=1) if bool(far.any()) else energy.max(axis=1)
        relative = 10.0 * np.log10(np.maximum(energy, 1e-30) / np.maximum(reference, 1e-30)[:, None])
        levels = np.clip(np.rint(-relative / FIELD_STEP_DB), 0, FIELD_LEVELS)
        levels[(reference == 0.0)[:, None] & (energy == 0.0)] = FIELD_LEVELS
        out[name] = SpeakerField(max_db=tuple(_db(float(value)) for value in reference),
                                 planes={plane.name: _encode(levels[:, ranges[plane.name]]) for plane in planes})
    return LowFrequencyField(
        frequencies_hz=tuple(round(f, 4) for f in solve.frequencies_hz), step_db=FIELD_STEP_DB,
        near_source_m=NEAR_SOURCE_M,
        planes=tuple(FieldPlaneView(name=p.name, origin=_round(p.origin), u=_round(p.u), v=_round(p.v), nu=p.nu, nv=p.nv)
                     for p in planes),
        speakers=out)


def build_views(result: SchemeResult, inputs_by_pair: Mapping[tuple[str, str], ReportInput],
                field: FieldSolve | None) -> RunViews:
    """從存好的結果與同一份已驗逐對輸入組結果頁資料；``field`` 是 None（有限元素從分片注入）時沒有聲壓場。

    非長方形房間（#1450）：反射照房間殼算、多存一份地板輪廓；聲壓切面還照外框取點，這種房間不收（``field`` 要是 None）。
    """
    scheme = result.scheme
    plan = effective_plan(scheme.scene.plan, scheme.scene.room_m)
    if any(item.plan != plan for item in inputs_by_pair.values()):
        raise ValueError("逐對輸入的房間平面跟方案不同")
    if plan is not None and field is not None:
        raise ValueError("聲壓切面還照長方形外框取點，非長方形房間不收")
    contact_rel = None if not has_room_objects(scheme) else furniture_contact_rel(default_precision_contracts_path())
    room = scheme.scene.room_m
    reflections = tuple(
        _pair_reflections(inputs_by_pair[pair.speaker_id, pair.receiver_id], pair.report,
                          speaker_id=pair.speaker_id, receiver_id=pair.receiver_id, role=pair.role,
                          contact_rel=contact_rel)
        for pair in result.pairs)
    return RunViews(
        schema_version=VIEWS_SCHEMA_VERSION, scheme_id=scheme.scheme_id, physics_identity=result.physics_identity,
        scene_fingerprint=result.candidate.scene_fingerprint, room_m=(room.Lx, room.Ly, room.Lz),
        speakers={name: _round(point.as_tuple()) for name, point in scheme.speakers.items()},
        receivers={point.receiver_id: _round(point.position_m) for point in scheme.receiver_set.points},
        primary_receiver_id=scheme.receiver_set.primary.receiver_id,
        reflections=Reflections(window_ms=REFLECTION_WINDOW_MS, max_order=REFLECTION_MAX_ORDER,
                                level_band_hz=LEVEL_BAND_HZ, pairs=reflections),
        seat_energy=_seat_energy(result),
        low_frequency_field=None if field is None else _field(field, room, scheme.speakers),
        outline=None if plan is None else plan_outline(plan, room))


def views_path(result_path: Path) -> Path:
    """結果檔旁邊那一份：``<代號>.json`` → ``<代號>.views.json``。"""
    return result_path.with_name(result_path.stem + ".views.json")


def save_views(views: RunViews, path: Path) -> None:
    """同目錄寫完才替換目的地；失敗清除暫存檔（同 :func:`aosr.reporting.result.save_result`）。"""
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(views.model_dump_json())
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
