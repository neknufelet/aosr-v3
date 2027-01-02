"""把三路接合的報表物件組裝成輸出契約。

這一層做「求解後的報表物件 → :class:`ReportOutput`」轉換，也在求解前查能力表並拒收
不支援的條件；模型、驗證規則與場景指紋仍住 :mod:`aosr.physics.report_io`。獨立成單向依賴的新模組，是為了保留契約裡的
設計理由，同時讓每支產品檔維持在寫法警衛的行數上限內。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple

from aosr.geometry import report_validation

from aosr.config.capabilities import CapabilityTable, capability_for
from aosr.geometry.shoebox import Room, Wall
from aosr.materials.construction_models import MeasuredImpedance, SurfaceMaterial
from aosr.physics.report_measured import MeasuredSeam, measured_seams, table_seams
from aosr.geometry.plan_zones import zone_layer
from aosr.geometry.report_plan import RoomPlan, ordered_corner_zones
from aosr.geometry.report_surfaces import RectangleZone, ZonesByWall, report_materials_code
from aosr.physics import report_io
from aosr.physics.three_lane_report import ReportCapability
from aosr.geometry.report_source import SourceModelSection, source_model_spec
from aosr.physics.report_io import (
    BandRow,
    CapabilitySection,
    PointRow,
    ReportInput,
    ReportOutput,
    SceneSection,
    SolverInputs,
    TopFields,
    scene_fingerprint,
    solver_inputs,
)

if TYPE_CHECKING:  # 執行期由路徑表那一段延後匯入，避免成環
    from aosr.physics.plan_report_paths import PlanImpedance


def _whole_wall_zones(surface_zones_by_wall: ZonesByWall | None) -> ZonesByWall | None:
    """整面接縫只收沒有矩形的牆；有矩形的牆逐區報在 :mod:`aosr.physics.report_zone_seams`（#1084）。"""
    whole = {name: zones for name, zones in (surface_zones_by_wall or {}).items()
             if not any(isinstance(zone, RectangleZone) for zone in zones)}
    return whole or None


def _corner_seams(plan: RoomPlan | None, *, density_kg_m3: float,
                  sound_speed_m_s: float) -> dict[str, tuple[MeasuredSeam, ...]]:
    """斜牆自己給的材料是實測表時的接縫（角名）；貼在實測原牆上的構造跟整面一樣不報接縫。

    ``inputs.plan`` 進來時已經是 ``effective_plan``（只留真的切到的角），沒切到的角不報。沒挑材質的斜牆照它那一側的側牆算，
    那一面整面一區的表本來就報在牆名下，這裡不另外報一個角名。
    """
    corners = (plan.corner_materials if plan is not None else None) or {}
    tables: dict[str, MeasuredImpedance] = {name: item.material for name, item in corners.items()
                                         if isinstance(item.material, MeasuredImpedance)}
    # 斜牆分區（#2026）的實測表照子圖層名「角名.區代號」報，沒分區的方案這裡沒有東西。
    tables.update({zone_layer(corner, cell.id): cell.material
                   for corner, cells in ordered_corner_zones(None if plan is None else plan.corner_zones)
                   for cell in cells if isinstance(cell.material, MeasuredImpedance)})
    return table_seams(tables, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s) or {}


def report_capability(table: CapabilityTable, materials_by_wall: Mapping[Wall, SurfaceMaterial],
                      surface_zones_by_wall: ZonesByWall | None = None, *, plan: bool = False,
                      corner_materials: tuple[SurfaceMaterial, ...] = ()) -> ReportCapability:
    """依傳下來的材料查三路報表能力列；不支援的條件在求解前拒收。非長方形房間（``plan``）查 plan 那幾列，
    斜牆自己給的材料（``corner_materials``）一起分類。"""
    if surface_zones_by_wall is None and set(materials_by_wall) != set(Wall.all()):
        raise ValueError("materials_by_wall 必須恰好包含六面牆")
    materials = report_materials_code(materials_by_wall, surface_zones_by_wall, corner_materials)
    if materials == "real_frequency_independent_impedance" and not plan:
        return fixed_report_capability(table)
    entry, room = report_validation.CAPABILITY_ENTRY, "plan" if plan else "shoebox"
    record = capability_for(table, entry, room=room, materials=materials)
    if record.status == "unsupported":
        raise ValueError(f"{entry} × {room} × {materials}：{record.note}")
    return ReportCapability(entry=entry, room=room, materials=materials, record=record)


def fixed_report_capability(table: CapabilityTable) -> ReportCapability:
    """固定實數阻抗那一列；命令列在讀輸入之前先查，表上不支援就先拒收、不讓輸入錯誤蓋掉這個原因。"""
    entry = report_validation.CAPABILITY_ENTRY
    room = "shoebox"
    materials = "real_frequency_independent_impedance"
    record = capability_for(table, entry, room=room, materials=materials)
    if record.status == "unsupported":
        hint = report_validation.unsupported_materials_hint(table)
        raise ValueError(f"{entry} × {room} × {materials}：{hint}")
    return ReportCapability(entry=entry, room=room, materials=materials, record=record)


def _capability_section(report: object) -> CapabilitySection:
    """報表那一格能力：表上那一條本人；沒查表時狀態是 unchecked、範圍與收據是空的。"""
    record = report.capability.record  # type: ignore[attr-defined]  # expires=2027-03-08 reason=呼叫端已驗過型別，這一支只收報告物件的那一格
    return CapabilitySection(
        frequency_hz=record.frequency_hz if record is not None else (),
        outputs=record.outputs if record is not None else (),
        status=record.status if record is not None else "unchecked",
        evidence=record.evidence if record is not None else (),
    )


def _top_fields(report: object, room: Room, plan: RoomPlan | None = None) -> TopFields:
    """頂層那幾格；Schroeder 帶數從產品設定讀，不寫死第二份。非長方形房間的體積用平面算（#1403）。"""
    from aosr.config.three_lane_crossover import SCHROEDER_T60_BANDS_HZ

    if plan is None:
        volume = room.Lx * room.Ly * room.Lz
    else:
        from aosr.physics.three_lane_report_plan import PlanRoom

        volume = PlanRoom.of(plan, room).volume_m3()

    return TopFields(
        f_s_hz=report.f_s_hz,  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
        crossover_lower_hz=report.crossover_lower_hz,  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
        crossover_upper_hz=report.crossover_upper_hz,  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
        capped_by_upper_limit=report.capped_by_upper_limit,  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
        reflection_order_k=report.reflection_order_k,  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
        low_frequency_axis=report.low_frequency_axis,  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
        eyring_t60_by_band_s={
            str(frequency): value
            for frequency, value in report.eyring_t60_by_band_s.items()  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
        },
        room_volume_m3=volume,
        schroeder_band_count=len(SCHROEDER_T60_BANDS_HZ),
    )


def _band_rows(report: object) -> tuple[BandRow, ...]:
    """頻帶列；宣告順序不是印出來的順序（見 :class:`BandRow`）。"""
    return tuple(
        BandRow(
            center_frequency_hz=band.center_frequency_hz,
            fem_energy=band.fem_energy,
            fem_point_count=band.fem_point_count,
            direct_energy=band.direct_energy,
            reflected_energy=band.reflected_energy,
            interference_energy=band.interference_energy,
            late_energy=band.late_energy,
            geometric_energy=band.geometric_energy,
            fem_contribution=band.fem_contribution,
            geometric_contribution=band.geometric_contribution,
            total_energy=band.total_energy,
            w_fem=band.w_fem,
            w_geo=band.w_geo,
            f_s_hz=band.f_s_hz,
            capped_by_upper_limit=band.capped_by_upper_limit,
            t20_s=band.t20_s,
            t20_unavailable_reason=band.t20_unavailable_reason,
            t30_s=band.t30_s,
            t30_unavailable_reason=band.t30_unavailable_reason,
        )
        for band in report.bands  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
    )


def _point_rows(report: object) -> tuple[PointRow, ...]:
    """細軸逐點列；宣告順序不是印出來的順序（見 :class:`PointRow`）。"""
    return tuple(
        PointRow(
            frequency_hz=point.frequency_hz,
            fem_energy=point.fem_energy,
            direct_energy=point.direct_energy,
            reflected_energy=point.reflected_energy,
            interference_energy=point.interference_energy,
            late_energy=point.late_energy,
            scattering=point.scattering,
            geometric_energy=point.geometric_energy,
            w_fem=point.w_fem,
            w_geo=point.w_geo,
            total_energy=point.total_energy,
            fem_pressure_real=point.fem_pressure_real,
            fem_pressure_imag=point.fem_pressure_imag,
            geometric_pressure_real=point.geometric_pressure_real,
            geometric_pressure_imag=point.geometric_pressure_imag,
        )
        for point in report.points  # type: ignore[attr-defined]  # expires=2027-03-08 reason=同上
    )


def _scene_section(inputs: ReportInput) -> SceneSection:
    """由輸入組出共享場景身分與這一份自己的聲源／接收點座標。"""
    return SceneSection(
        scene_fingerprint=scene_fingerprint(inputs),
        source_m=inputs.source_m,
        source_model=SourceModelSection.from_spec(source_model_spec(inputs.source_model), inputs.source_m),
        receiver_m=inputs.receiver_m,
    )


class WallSeams(NamedTuple):
    """整面與斜牆的實測接縫（沒有就是 None）；只看房間與材料，同一個候選的每一對共用。"""

    by_wall: dict[str, tuple[MeasuredSeam, ...]] | None


def report_wall_seams(inputs: ReportInput) -> WallSeams:
    """報表那一格接縫；逐對重算時也走這一支，所以共用與重算逐位相同。"""
    return WallSeams({**(measured_seams(_whole_wall_zones(inputs.surface_zones_by_wall),
        density_kg_m3=inputs.density_kg_m3, sound_speed_m_s=inputs.sound_speed_m_s) or {}),
        **_corner_seams(inputs.plan, density_kg_m3=inputs.density_kg_m3, sound_speed_m_s=inputs.sound_speed_m_s)} or None)


def output_from_report(
    report: object,
    *,
    inputs: ReportInput,
    with_points: bool,
    path_table_inputs: SolverInputs | None = None,
    contact_rel: float | None = None,
    wall_seams: WallSeams | None = None,
    plan_impedance: PlanImpedance | None = None,
) -> ReportOutput:
    """把 :class:`~aosr.physics.three_lane_report.ThreeLaneReport` 收成 :class:`ReportOutput`。

    ``with_points`` 決定帶不帶細軸逐點表。``inputs`` 必須是產出這份報表的那一份輸入：
    場景一節從它算。報表物件不記完整輸入，這裡可對反射階數、報表軸與聲源模型；完整的綁定要等求解結果
    自己帶輸入指紋（票 #415 留言）。
    ``wall_seams``、``plan_impedance`` 是同一份方案已經算好、跟擺位無關的那幾格；沒給就照這一份輸入重算。
    """
    from aosr.physics.report_path_table import build_path_table_section as _build_path_table_section

    from aosr.physics.three_lane_report import ThreeLaneReport

    if not isinstance(report, ThreeLaneReport):
        raise ValueError(f"report 不是 ThreeLaneReport：{type(report).__name__}")
    # 平面只在報表輸入上：拿帶平面的輸入去配長方體那一路算出來的報表（或反過來），就是把外框當房間算了。
    # 只填了幾格的報表替身（考卷）沒有能力那一格，當長方體。
    computed_room = getattr(getattr(report, "capability", None), "room", "shoebox")
    if (inputs.plan is not None) != (computed_room == "plan"):
        raise ValueError(f"inputs {'有' if inputs.plan is not None else '沒有'}平面，report 卻是 "
                         f"{computed_room} 那一路算的：這一份輸入不是產出這份報表的那一份")
    if report.reflection_order_k != inputs.reflection_order_k:
        # 報表物件自己不記輸入，能對的只有兩邊都有的這一格；對不上就是拿錯輸入來組輸出。
        raise ValueError(
            f"inputs 的反射階數 {inputs.reflection_order_k} 跟 report 的 "
            f"{report.reflection_order_k} 不一樣：這一份輸入不是產出這份報表的那一份"
        )
    if report.low_frequency_axis is not inputs.low_frequency_axis:
        raise ValueError("inputs 的低頻軸跟 report 使用的低頻軸不同")
    if report.source_model != source_model_spec(inputs.source_model):
        raise ValueError("inputs 的 source_model 跟 report 使用的 source_model 不同")
    if report.furniture != inputs.furniture:
        raise ValueError("inputs 的家具跟 report 使用的家具不同")
    if path_table_inputs is not None:
        expected = solver_inputs(inputs)
        for field in SolverInputs._fields:
            if getattr(path_table_inputs, field) != getattr(expected, field):
                raise ValueError(
                    f"path_table_inputs 的 {field} 跟 inputs 的 {field} 不同："
                    "路徑表輸入不是這份報表輸入的同一份"
                )
    return ReportOutput(
        scene=_scene_section(inputs),
        construction_notes_by_wall=report.construction_notes_by_wall,
        measured_seams_by_wall=(report_wall_seams(inputs) if wall_seams is None else wall_seams).by_wall,
        capability=_capability_section(report),
        top=_top_fields(report, inputs.room_m, inputs.plan),
        bands=_band_rows(report),
        points=_point_rows(report) if with_points else None,
        path_table=(
            _build_path_table_section(report, path_table_inputs, contact_rel=contact_rel, plan=inputs.plan,
                                      plan_impedance=plan_impedance)
            if path_table_inputs is not None
            else None
        ),
    )
