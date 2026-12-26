"""驗方案、批次求解與組裝物理零件；品質登記簿與評估由呼叫端處理。"""
from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import SurfaceMaterial
from aosr.physics import report_io, three_lane_report
from aosr.physics.reflection_screen import ReflectionScreen, ScreenPairs, build_reflection_screen, screen_wall_pairs
from aosr.physics.report_io import ReportInput, ReportOutput, SolverInputs
from aosr.physics.report_plan import RoomPlan
from aosr.physics.plan_layer_materials import plan_wall_materials
from aosr.physics.plan_report_paths import PlanImpedance, plan_impedance
from aosr.physics.room_preparation import RoomPreparation
from aosr.physics.three_lane_report_batch import prepare_box_room
from aosr.physics.three_lane_report_plan import PlanRoom, prepare_plan_room, solve_plan_reports
from aosr.physics.report_output import WallSeams, output_from_report, report_capability, report_wall_seams
from aosr.physics.report_zone_seams import ZoneSeamTable, zone_measured_seams
from aosr.physics.third_octave_decay import ThirdOctaveDecay, build_third_octave_decay
from aosr.reporting.fem_slices import fem_inputs
from aosr.reporting.scheme import Scheme, expected_pairs
from aosr.reporting.validation import checked_scheme_inputs


FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class PhysicsPair(BaseModel):
    """一支喇叭到一個座位的物理零件，尚未依品質設定補算反射窗。"""

    model_config = FROZEN
    role: str
    speaker_id: str
    receiver_id: str
    report_id: str
    input_document: dict[str, object]
    report: ReportOutput
    screen: ReflectionScreen
    third_octave_decay: ThirdOctaveDecay
    measured_seams_by_zone: ZoneSeamTable | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="分區方案逐區的實測表接縫（牆名 → 區代號 → 低、高兩端）；整面一區的牆照舊在 report.measured_seams_by_wall")

    @model_validator(mode="after")
    def _seams_not_reported_twice(self) -> Self:
        """同一面牆不能同時在整面接縫與逐區接縫裡：一面牆要嘛整面一區、要嘛切了矩形。"""
        whole, zoned = self.report.measured_seams_by_wall or {}, self.measured_seams_by_zone or {}
        if set(whole) & set(zoned):
            raise ValueError(f"{sorted(set(whole) & set(zoned))} 同時出現在整面與逐區接縫")
        return self


class SchemePhysics(BaseModel):
    """依輸入宣告順序保存物理零件、同一份已驗輸入與求解／輸出牆鐘秒數。"""

    model_config = FROZEN
    pairs: tuple[PhysicsPair, ...]
    scene_fingerprint: str
    solve_s: float = Field(ge=0.0)
    output_s: float = Field(ge=0.0)
    inputs_by_pair: dict[tuple[str, str], ReportInput]
    materials_by_wall: dict[Wall, SurfaceMaterial]


class SharedOutputRows(NamedTuple):
    """輸出那一段只看房間與材料的幾格：同一份方案每一對的場景指紋都一樣，算一次、逐對共用（#1974）。"""

    wall_pairs: ScreenPairs
    wall_seams: WallSeams
    zone_seams: ZoneSeamTable | None
    plan_impedance: PlanImpedance | None


def shared_output_rows(inputs: ReportInput, solved: SolverInputs) -> SharedOutputRows:
    """每一格都呼叫逐對重算時的同一支函式，所以共用與逐對重算逐位相同。"""
    frequencies_hz = low_frequency_axis_frequencies(inputs.low_frequency_axis)[1]
    return SharedOutputRows(
        wall_pairs=screen_wall_pairs(inputs, frequencies_hz, materials_by_wall=solved.materials_by_wall),
        wall_seams=report_wall_seams(inputs),
        zone_seams=zone_measured_seams(inputs.surface_zones_by_wall, density_kg_m3=inputs.density_kg_m3,
                                       sound_speed_m_s=inputs.sound_speed_m_s),
        plan_impedance=None if inputs.plan is None else plan_impedance(
            plan=inputs.plan, room_m=inputs.room_m, materials_by_wall=solved.materials_by_wall,
            surface_zones_by_wall=inputs.surface_zones_by_wall, frequencies_hz=frequencies_hz,
            density_kg_m3=inputs.density_kg_m3, sound_speed_m_s=inputs.sound_speed_m_s))


def _pair(scheme: Scheme, key: tuple[str, str], document: dict[str, object],
          inputs: ReportInput, raw: three_lane_report.ThreeLaneReport, shared: SharedOutputRows | None = None,
          *, solved: SolverInputs, contact_rel: float | None) -> PhysicsPair:
    """``shared`` 是整份方案算一次的那幾格；沒給就照這一對重算（單獨組一對時用）。"""
    if shared is None:
        shared = shared_output_rows(inputs, solved)
    speaker_id, receiver_id = key
    role = next(role for speaker, receiver, role in expected_pairs(scheme)
                if (speaker, receiver) == key)
    lane = raw.geometric_lane
    return PhysicsPair(
        role=role, speaker_id=speaker_id, receiver_id=receiver_id,
        report_id=f"report-{speaker_id}-{receiver_id}", input_document=document,
        # 逐對的求解輸入照主線從這一對重算，只把材料換成整份方案共用的那一份。
        report=output_from_report(raw, inputs=inputs, with_points=True, contact_rel=contact_rel,
                                  path_table_inputs=report_io.solver_inputs(inputs)._replace(
                                      materials_by_wall=solved.materials_by_wall),
                                  wall_seams=shared.wall_seams, plan_impedance=shared.plan_impedance),
        screen=build_reflection_screen(inputs, lane.frequencies_hz, materials_by_wall=solved.materials_by_wall,
                                       wall_pairs=shared.wall_pairs),
        third_octave_decay=build_third_octave_decay(raw, inputs),
        measured_seams_by_zone=shared.zone_seams,
    )


def prepare_checked_room(documents: Mapping[tuple[str, str], tuple[dict[str, object], ReportInput]]) -> RoomPreparation:
    """已驗方案只看房間、材料與家具規格的那一段，給同一間房的其他擺位共用；輸入的取法跟 ``_solve_plan``／``_solve_box`` 一樣。"""
    first = next(iter(documents.values()))[1]
    solved = report_io.solver_inputs(first)
    if first.plan is not None:
        return prepare_plan_room(
            room=PlanRoom.of(first.plan, solved.room, solved.surface_zones_by_wall),
            sound_speed_m_s=solved.sound_speed_m_s, density_kg_m3=solved.density_kg_m3,
            materials_by_wall=plan_wall_materials(solved.materials_by_wall, solved.surface_zones_by_wall),
            scattering_by_wall=solved.scattering_by_wall, reflection_order_k=solved.reflection_order_k,
            low_frequency_axis=solved.low_frequency_axis, corner_materials=first.plan.corner_materials,
            furniture=solved.furniture)
    return prepare_box_room(
        room=solved.room, sound_speed_m_s=solved.sound_speed_m_s, density_kg_m3=solved.density_kg_m3,
        materials_by_wall=solved.materials_by_wall, scattering_by_wall=solved.scattering_by_wall,
        reflection_order_k=solved.reflection_order_k, low_frequency_axis=solved.low_frequency_axis,
        furniture=solved.furniture, surface_zones_by_wall=solved.surface_zones_by_wall)


def solve_scheme_physics(
    scheme: Scheme | object, *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
) -> tuple[Scheme, SchemePhysics]:
    """驗每一對、批次求解一次並組物理零件；回傳已驗方案與原輸入供呼叫端建窗。"""
    scheme, documents = checked_scheme_inputs(scheme, capabilities=capabilities,
                                              directivity=directivity)
    return scheme, solve_checked_physics(scheme, documents, capabilities=capabilities, directivity=directivity)


def solve_checked_physics(
    scheme: Scheme,
    documents: dict[tuple[str, str], tuple[dict[str, object], ReportInput]],
    *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
    fem_energies: Mapping[tuple[str, str], Sequence[float]] | None = None,
    preparation: RoomPreparation | None = None,
) -> SchemePhysics:
    """已經過 ``checked_inputs`` 的方案與逐對輸入：批次求解一次並組物理零件。

    主管線先驗每一對、再讀品質登記簿、最後才求解（錯誤先後跟拆分前一樣），所以驗與解分兩支。
    ``preparation`` 是同一間房、同一組材料已經算好的那一段（:func:`prepare_checked_room`，#1974）；鑰匙不符照實拒收，
    沒給就自己算，兩條路走同一段組裝、結果逐位相同。
    """
    first = next(iter(documents.values()))[1]
    solved = report_io.solver_inputs(first)
    contact_rel = (None if solved.furniture is None else furniture_contact_rel(default_precision_contracts_path()))
    # 這裡只拿喇叭、座位與房間，不求解：長方形房間的貼材體積由求解那一段自己算（#2168）；低頻能量由外面給時
    # （第三階段終點）只用表面阻抗，不該被體積的檢查擋。
    fem = fem_inputs(scheme, solved, materials_by_wall=solved.materials_by_wall, with_linings=first.plan is not None)
    before_solve = time.perf_counter()
    if first.plan is not None:
        raw = _solve_plan(solved, first.plan, fem.sources, fem.receivers, capabilities, fem_energies, contact_rel,
                          preparation)
    else:
        raw = _solve_box(solved, fem.room, fem.sources, fem.receivers, capabilities, fem_energies, contact_rel,
                          preparation)
    before_output = time.perf_counter()
    shared = shared_output_rows(first, solved)
    pairs = tuple(_pair(scheme, key, *documents[key], raw[key], shared, solved=solved, contact_rel=contact_rel)
                  for key in documents)
    del raw
    after_output = time.perf_counter()
    return SchemePhysics.model_validate({
        "pairs": pairs, "scene_fingerprint": report_io.scene_fingerprint(first),
        "solve_s": before_output - before_solve, "output_s": after_output - before_output,
        "inputs_by_pair": {key: inputs for key, (_document, inputs) in documents.items()},
        "materials_by_wall": solved.materials_by_wall,
    }, context={"table": capabilities, "directivity": directivity})


def _solve_plan(solved: SolverInputs, plan: RoomPlan, sources: Mapping[str, Point], receivers: Mapping[str, Point],
                capabilities: CapabilityTable, fem_energies: Mapping[tuple[str, str], Sequence[float]] | None,
                contact_rel: float | None, preparation: RoomPreparation | None = None,
                ) -> dict[tuple[str, str], three_lane_report.ThreeLaneReport]:
    """非長方形房間（#1403）走房間殼那一路；家具與天雲跟長方體那一路同一套（第四刀 b），牆面上的矩形分區照外框那一面的
    座標切開平面的牆（第四刀 d）；整面一種材料（含構造與實測）照外框那一面的材料走。"""
    materials = plan_wall_materials(solved.materials_by_wall, solved.surface_zones_by_wall)
    return solve_plan_reports(
        room=PlanRoom.of(plan, solved.room, solved.surface_zones_by_wall), source_model=solved.source_model,
        sources=sources, receivers=receivers, sound_speed_m_s=solved.sound_speed_m_s,
        density_kg_m3=solved.density_kg_m3, materials_by_wall=materials,
        scattering_by_wall=solved.scattering_by_wall,
        capability=report_capability(capabilities, solved.materials_by_wall, solved.surface_zones_by_wall, plan=True,
                                     corner_materials=plan.own_corner_materials()),
        reflection_order_k=solved.reflection_order_k, low_frequency_axis=solved.low_frequency_axis,
        fem_energies=fem_energies, corner_materials=plan.corner_materials,
        furniture=solved.furniture, contact_rel=contact_rel, preparation=preparation)


def _solve_box(solved: SolverInputs, room: Room, sources: Mapping[str, Point], receivers: Mapping[str, Point],
               capabilities: CapabilityTable, fem_energies: Mapping[tuple[str, str], Sequence[float]] | None,
               contact_rel: float | None, preparation: RoomPreparation | None = None,
               ) -> dict[tuple[str, str], three_lane_report.ThreeLaneReport]:
    return three_lane_report.solve_three_lane_reports(
        source_model=solved.source_model, room=room,
        sources=sources, receivers=receivers,
        sound_speed_m_s=solved.sound_speed_m_s,
        density_kg_m3=solved.density_kg_m3,
        impedance_by_wall=solved.impedance_by_wall, materials_by_wall=solved.materials_by_wall,
        scattering_by_wall=solved.scattering_by_wall,
        reflection_order_k=solved.reflection_order_k,
        low_frequency_axis=solved.low_frequency_axis,
        capability=(report_capability(capabilities, solved.materials_by_wall) if solved.surface_zones_by_wall is None else
                    report_capability(capabilities, solved.materials_by_wall, solved.surface_zones_by_wall)),
        surface_zones_by_wall=solved.surface_zones_by_wall,
        fem_energies=fem_energies,
        furniture=solved.furniture, contact_rel=contact_rel, preparation=preparation,
    )
