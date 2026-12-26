"""物理身分範圍內的有限元素輸入、連續切段與可核對的 hex 分片（低頻核心；公開入口是 :mod:`aosr.reporting.fem_slices`）。

分片自帶模型，不借結果檔；它只保存有限元素相關條件與各候選自己的取值座標。
分片另帶有限元素自己的身分 ``fem-v1``（#1066，算法在 ``fem_identity``）：只改晚期一族時物理身分換、這個身分不換，分片照樣沿用。
#2000 起 ``fem-v1`` 的閉包從這一支算起：這裡不匯入家具幾何、路徑表與幾何反射一族。家具擺放關由公開入口
:mod:`~aosr.reporting.fem_slices` 固定交進來（``furniture_gate`` 參數只給那一支用，其他地方一律走公開入口）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Literal, Self, TypedDict, NotRequired, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr import runtime
from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.geometry.shoebox_mesh import MeshRectangle, checked_partitions
from aosr.physics import report_input
from aosr.physics.fem_batch import (
    FemEnergyValues, corner_zone_arguments, lining_arguments, solve_fem_energies_many, solve_plan_fem_energies_many,
)
from aosr.physics.fem_sweep import gpu_refinement_target, gpu_residual_limit, take_short_of_target
from aosr.physics.fem_helmholtz import (
    FrequencyWallImpedances, FrequencyZoneImpedances, Impedance, checked_impedance_rows, checked_zone_impedance_rows,
)
from aosr.materials.construction_models import SurfaceMaterial
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.plan_zones import ZoneCell, corner_partition_problem, corner_weld_problem, zone_layer
from aosr.physics.plan_corner_impedances import own_normal_impedance
from aosr.physics.plan_linings import LiningLayer, LiningSheet, MediumKind, PlanLining, plan_linings
from aosr.physics.wall_surfaces import wall_normal_impedances, zoned_wall_normal_impedances
from aosr.physics.report_surfaces import RectangleZone, mesh_partitions
from aosr.physics.report_plan import ordered_corner_zones, shell_snap_m
from aosr.reporting.scheme import RoomPlan, Scheme, effective_plan, plan_limits
from aosr.reporting.scheme_inputs import FurnitureGate, checked_inputs

FROZEN = ConfigDict(frozen=True, extra="forbid")
HexPoint = tuple[str, str, str]
Index = Annotated[int, Field(strict=True, ge=0)]
CornerRow = tuple[Impedance | None, ...]
HexRow = tuple[tuple[str, str], ...]


class _ZonedFemArguments(TypedDict):
    partitions: NotRequired[Mapping[Wall, tuple[MeshRectangle, ...]]]
    zone_impedances: NotRequired[FrequencyZoneImpedances]


def _hex_value(text: str) -> float:
    try:
        value = float.fromhex(text)
    except OverflowError as exc:
        raise ValueError("分片 hex 超過有限浮點數範圍") from exc
    if not math.isfinite(value) or value.hex() != text:
        raise ValueError("分片數值必須是有限、標準 float.hex 字串")
    return value


def _complex_hex(row: Sequence[complex]) -> HexRow:
    return tuple((complex(z).real.hex(), complex(z).imag.hex()) for z in row)


def _complex_row(row: HexRow) -> tuple[complex, ...]:
    return tuple(complex(_hex_value(real), _hex_value(imag)) for real, imag in row)


@dataclass(frozen=True)
class FemInputs:
    """已驗方案的有限元素輸入，兩條物理路共用同一份取值。"""

    room: Room
    wall_impedances: FrequencyWallImpedances
    density_kg_m3: float
    sound_speed_m_s: float
    frequencies_hz: tuple[float, ...]
    sources: Mapping[str, Point]
    receivers: Mapping[str, Point]
    partitions: Mapping[Wall, tuple[MeshRectangle, ...]] = field(default_factory=dict)
    zone_impedances: FrequencyZoneImpedances = field(default_factory=dict)
    plan: RoomPlan | None = None  # 新加的格排最後：舊的位置引數意思不變。
    # 斜牆自己給的材質（第四刀 c2）：角名 → 整條軸的垂直入射阻抗；沒給的角跟側牆同一格，不進這裡。
    # 斜牆分了區（#2026）的那一角不寫角名，改寫每一區的子圖層名「角名.區代號」。
    corner_impedances: Mapping[str, CornerRow] = field(default_factory=dict)
    # 斜牆分區的位置（#2026）：角名 → (區代號, u, v)，斜牆座標見 aosr.geometry.plan_zones；沒有就是空的。
    corner_partitions: Mapping[str, tuple[MeshRectangle, ...]] = field(default_factory=dict)
    # 非長方形房間貼在原牆上的材料佔的體積（#2167）：材料寫在哪裡 → 各層深度、係數與背後的阻抗；沒有就是空的。
    # 長方形房間照舊把貼材當牆面阻抗，不填這一格。
    linings: Mapping[str, PlanLining] = field(default_factory=dict)


def fem_inputs(
    scheme: Scheme, solved: report_input.SolverInputs,
    *, materials_by_wall: Mapping[Wall, SurfaceMaterial | None],
) -> FemInputs:
    """從驗過的逐對輸入（``report_input.solver_inputs``）取值，跟主流程求解吃的是同一份。

    主對話判斷：不直接讀原始方案的 scene——主流程一向吃驗過的輸入，兩邊各取各的就可能悄悄分岔。
    聲源模型、散射與反射階數不決定有限元素的任何輸入。
    """
    frequencies = low_frequency_axis_frequencies(solved.low_frequency_axis)[0]
    zones = solved.surface_zones_by_wall
    if zones:
        impedances, zone_impedances = zoned_wall_normal_impedances(solved.room, zones, frequencies,
            density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s)
    else:
        impedances = wall_normal_impedances(materials_by_wall, frequencies,
            density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s)
        zone_impedances = {}
    effective = effective_plan(scheme.scene.plan, solved.room)
    return FemInputs(
        room=solved.room, wall_impedances=impedances,
        density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s,
        frequencies_hz=frequencies, sources=scheme.speakers,
        receivers={point.receiver_id: Point(*point.position_m) for point in scheme.receiver_set.points},
        partitions=mesh_partitions(solved.room, zones) if zones else {}, zone_impedances=zone_impedances,
        plan=effective, corner_impedances=_corner_impedances(solved.room, effective, frequencies,
            density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s),
        corner_partitions={} if effective is None else {
            corner: tuple((cell.id, cell.u_m, cell.v_m) for cell in cells)
            for corner, cells in ordered_corner_zones(effective.corner_zones)},
        linings=_plan_linings(solved, effective, materials_by_wall, frequencies))


def _plan_linings(solved: report_input.SolverInputs, plan: RoomPlan | None,
                  materials_by_wall: Mapping[Wall, SurfaceMaterial | None],
                  frequencies: tuple[float, ...]) -> dict[str, PlanLining]:
    """非長方形房間的貼材（#2167），跟單一方案那一路（``three_lane_report_plan``）同一支；長方形房間沒有這一格。"""
    if plan is None:
        return {}
    walls = {wall.wall_name(): material for wall, material in materials_by_wall.items()}
    zones: dict[str, tuple[RectangleZone, ...]] = {}
    for name, cells in (solved.surface_zones_by_wall or {}).items():
        rectangles = tuple(cell for cell in cells if isinstance(cell, RectangleZone))
        if rectangles:
            zones[name] = rectangles
        else:
            walls[name] = cells[0].material
    cut = {edge.wall for edge in plan.plan_walls(solved.room).edges(plan_limits())}
    return plan_linings(
        walls=walls, zones=zones,
        corner_materials={str(name): item for name, item in (plan.corner_materials or {}).items() if name in cut},
        corner_zones=dict(ordered_corner_zones(plan.corner_zones)), frequencies_hz=frequencies,
        density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s)


def _corner_impedances(room: Room, plan: RoomPlan | None, frequencies: tuple[float, ...], *, density_kg_m3: float,
                       sound_speed_m_s: float) -> dict[str, CornerRow]:
    """斜牆自己給的材質在有限元素頻率軸上的阻抗列，跟單一方案那一路（``three_lane_report_plan``）同一支求值。
    斜牆分區（#2026）每一區一列，名字是子圖層名「角名.區代號」。"""
    if plan is None or not (plan.corner_materials or plan.corner_zones):
        return {}
    # 只匯入斜牆阻抗那一支，不匯入整個圖層材料（帶晚期吸音）：只改晚期不准換有限元素身分（#1453 回頭審）。
    layers = {edge.wall for edge in plan.plan_walls(room).edges(plan_limits())}
    rows: dict[str, CornerRow] = {
        corner: _corner_row(own_normal_impedance(item.material, frequencies, density_kg_m3=density_kg_m3,
                                                 sound_speed_m_s=sound_speed_m_s, label=corner)[0], frequencies, corner)
        for corner, item in sorted((plan.corner_materials or {}).items()) if corner in layers}
    for corner, cells in ordered_corner_zones(plan.corner_zones):
        for cell in cells:
            name, label = zone_layer(corner, cell.id), f"{corner} 分區 {cell.id}"
            rows[name] = _corner_row(own_normal_impedance(cell.material, frequencies, density_kg_m3=density_kg_m3,
                                                          sound_speed_m_s=sound_speed_m_s, label=label)[0],
                                     frequencies, label)
    return dict(sorted(rows.items()))


def _corner_row(value: Impedance | None | Sequence[Impedance | None], frequencies: Sequence[float],
                corner: str) -> CornerRow:
    """一個角的阻抗攤成整條軸，借六面那一支驗（有限、實部非負、不為零；剛性整條是 None）；錯誤訊息點名那一面斜牆。"""
    padded: dict[Wall, Impedance | None | Sequence[Impedance | None]] = dict.fromkeys(Wall.all(), None)
    padded[Wall.X0] = value
    try:
        return checked_impedance_rows(padded, frequencies)[Wall.X0]
    except ValueError as exc:
        text = str(exc)
        prefix = Wall.X0.wall_name()
        raise ValueError(f"斜牆 {corner}{text[len(prefix):] if text.startswith(prefix) else '：' + text}") from exc


def _checked_fem_inputs(scheme: Scheme, *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
                        furniture_gate: FurnitureGate) -> tuple[Scheme, FemInputs]:
    """先過 ``checked_inputs``，再從第一對驗過的輸入取有限元素的值。

    家具擺放關（直達被擋、喇叭高度）由公開入口 :mod:`~aosr.reporting.fem_slices` 固定交進來
    （:func:`~aosr.reporting.validation.furniture_gate`），在原來的位置擋；這一支不匯入家具幾何，
    有限元素身分 ``fem-v1`` 才不收家具反射與路徑一族（#2000）。
    """
    # 有限元素這一路算得了非長方形（票 #1403），所以放行平面；平面直接從驗過的方案取。斜牆自己的材質進鑰匙（第四刀 c2）。
    checked, documents = checked_inputs(scheme, capabilities=capabilities, directivity=directivity,
                                        furniture_gate=furniture_gate, allow_plan=True)
    solved = report_input.solver_inputs(next(iter(documents.values()))[1])
    return checked, fem_inputs(checked, solved, materials_by_wall=solved.materials_by_wall)


class FemLiningLayer(BaseModel):
    """鑰匙裡貼材的一層：離牆多深到多深、哪一種介質；棉另記整條軸的剛度與壓縮係數（實虛部 hex）。"""

    model_config = FROZEN
    start_hex: str
    end_hex: str
    kind: MediumKind
    stiffness_hex: HexRow = Field(default=(), exclude_if=lambda v: not v)
    mass_hex: HexRow = Field(default=(), exclude_if=lambda v: not v)


class FemLiningSheet(BaseModel):
    """鑰匙裡貼材的一片布：離牆多深、整條軸的壓力跳躍阻抗（實虛部 hex）。"""

    model_config = FROZEN
    depth_hex: str
    impedance_hex: HexRow


class FemLining(BaseModel):
    """鑰匙裡的一塊貼材（#2167）：材料寫在哪裡（外框牆名、「牆名.區代號」、角名或「角名.區代號」）、由牆往房間的各層、
    裡面或表面的布，以及原牆與這塊貼材那一片要套的阻抗列。只差貼材厚度、分層、布或原牆的兩間房，網格或矩陣不同，
    鑰匙一定不同。"""

    model_config = FROZEN
    address: str
    layers: tuple[FemLiningLayer, ...]
    wall_hex: HexRow
    face_hex: HexRow
    sheets: tuple[FemLiningSheet, ...] = Field(default=(), exclude_if=lambda v: not v)

    @classmethod
    def of(cls, address: str, lining: PlanLining) -> Self:
        return cls(address=address, wall_hex=_complex_hex(lining.wall), face_hex=_complex_hex(lining.face),
                   layers=tuple(FemLiningLayer(
                       start_hex=float(layer.start_m).hex(), end_hex=float(layer.end_m).hex(), kind=layer.kind,
                       stiffness_hex=_complex_hex(layer.stiffness), mass_hex=_complex_hex(layer.mass))
                       for layer in lining.layers),
                   sheets=tuple(FemLiningSheet(depth_hex=float(sheet.depth_m).hex(), impedance_hex=_complex_hex(sheet.impedance))
                                for sheet in lining.sheets))

    def lining(self) -> PlanLining:
        """讀回來的貼材；hex 不是標準寫法或不是有限數就報錯。"""
        return PlanLining(tuple(LiningLayer(_hex_value(layer.start_hex), _hex_value(layer.end_hex), layer.kind,
                                            _complex_row(layer.stiffness_hex), _complex_row(layer.mass_hex))
                                for layer in self.layers), _complex_row(self.wall_hex), _complex_row(self.face_hex),
                          tuple(LiningSheet(_hex_value(sheet.depth_hex), _complex_row(sheet.impedance_hex))
                                for sheet in self.sheets))

    def problem(self, frequencies: tuple[float, ...]) -> str | None:
        """深度要從牆面起一層接一層、每層有厚度；棉要有整條軸的係數，空腔與挖掉的不帶；挖掉的只能整塊一層、不帶布；
        布要剛好在某一層的外緣，由牆往房間排。"""
        lining = self.lining()
        ends = [0.0, *(layer.end_m for layer in lining.layers)]
        if not lining.layers or any(layer.start_m != before or layer.end_m <= before
                                    for before, layer in zip(ends, lining.layers, strict=False)):
            return "各層深度要從牆面起一層接一層"
        if lining.carved() and (len(lining.layers) != 1 or lining.sheets):
            return "沒有體積模型的貼材要整塊一層"
        places = [sheet.depth_m for sheet in lining.sheets]
        if places != sorted(set(places)) or not set(places) <= set(lining.ends_m()):
            return "布要剛好在某一層的外緣，由牆往房間排、不重複"
        for layer in lining.layers:
            expected = len(frequencies) if layer.kind == "fluid" else 0
            if len(layer.stiffness) != expected or len(layer.mass) != expected:
                return "體積係數列的長度不對"
        for name, row in (("原牆", lining.wall), ("貼材那一片", lining.face), *(("布", sheet.impedance) for sheet in lining.sheets)):
            if len(row) != len(frequencies):
                return f"{name}阻抗列的長度不對"
            _corner_row(row, frequencies, f"{self.address} {name}")
        return None


class FemKey(BaseModel):
    """固定牆序的六面阻抗與整條頻率軸；只有改變矩陣的條件進鑰匙。"""

    model_config = FROZEN
    room_hex: HexPoint
    impedance_hex: tuple[str | None | tuple[tuple[str, str], ...], ...]
    density_hex: str
    speed_hex: str
    frequency_hex: tuple[str, ...]
    partition_hex: tuple[tuple[str, str, str, str, str, str], ...] = Field(default=(), exclude_if=lambda v: not v)
    zone_impedance_hex: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = Field(default=(), exclude_if=lambda v: not v)
    # 非長方形房間的平面（票 #1403）：前牆名，接左、右側牆前後端內推，再接前左、前右、後左、後右四個角的兩腿，共 13 格。
    plan_hex: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)
    # 斜牆自己給的材質（第四刀 c2）：角名照字母序，接整條軸的實虛部 hex；剛性記 None。沒給就不寫，舊鑰匙逐字不變。
    # 斜牆分了區（#2026）的那一角改列每一區（子圖層名「角名.區代號」）。
    corner_impedance_hex: tuple[tuple[str, tuple[tuple[str, str], ...] | None], ...] = Field(
        default=(), exclude_if=lambda v: not v)
    # 斜牆分區的位置（#2026）：角名照 CORNERS、區照方案，接 u、v 起迄的 hex（斜牆座標）。沒有就不寫，舊鑰匙逐字不變。
    corner_partition_hex: tuple[tuple[str, str, str, str, str, str], ...] = Field(default=(), exclude_if=lambda v: not v)
    # 貼材佔的體積（#2167）：照材料寫在哪裡的字母序。沒貼材就不寫，舊鑰匙逐字不變；只跟著平面（長方形房間照舊只套阻抗）。
    lining_hex: tuple[FemLining, ...] = Field(default=(), exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def _valid_physics(self) -> Self:
        if len(self.impedance_hex) != len(Wall.all()) or not self.frequency_hex:
            raise ValueError("有限元素鑰匙必須含六面阻抗與非空頻率軸")
        values = (*self.room_hex, self.density_hex, self.speed_hex, *self.frequency_hex)
        if any(_hex_value(value) <= 0.0 for value in values):
            raise ValueError("有限元素鑰匙數值必須為正")
        frequencies = tuple(_hex_value(value) for value in self.frequency_hex)
        if any(left >= right for left, right in zip(frequencies, frequencies[1:])):
            raise ValueError("有限元素頻率軸必須嚴格遞增")
        walls = {}
        for wall, value in zip(Wall.all(), self.impedance_hex, strict=True):
            walls[wall] = (tuple(complex(_hex_value(real), _hex_value(imag)) for real, imag in value)
                           if isinstance(value, tuple) else None if value is None else _hex_value(value))
        checked_impedance_rows(walls, frequencies)
        self._valid_zones(walls, frequencies)
        if self.plan_hex:
            plan = plan_from_hex(self.plan_hex, Room(*(_hex_value(v) for v in self.room_hex)))
            self._valid_corners(plan, frequencies)
            self._valid_linings(frequencies)
        elif self.corner_impedance_hex or self.corner_partition_hex:
            raise ValueError("斜牆阻抗與斜牆分區只跟著平面")
        elif self.lining_hex:
            raise ValueError("貼材體積只跟著平面")
        return self

    def corner_partitions(self) -> dict[str, tuple[MeshRectangle, ...]]:
        """鑰匙讀回斜牆分區的位置（角名 → (區代號, u, v)）。"""
        found: dict[str, tuple[MeshRectangle, ...]] = {}
        for corner, zone, u0, u1, v0, v1 in self.corner_partition_hex:
            found[corner] = (*found.get(corner, ()), (zone, (_hex_value(u0), _hex_value(u1)),
                                                      (_hex_value(v0), _hex_value(v1))))
        return found

    def linings(self) -> dict[str, PlanLining]:
        """鑰匙讀回貼材（材料寫在哪裡 → 貼材）。"""
        return {item.address: item.lining() for item in self.lining_hex}

    def _valid_linings(self, frequencies: tuple[float, ...]) -> None:
        """貼材（#2167）：位置照字母序不重複，而且是這把鑰匙裡有阻抗的牆、分區、斜牆或斜牆分區。"""
        names = [item.address for item in self.lining_hex]
        if names != sorted(set(names)):
            raise ValueError("貼材的位置要照字母序、不重複")
        zoned = {name for name, *_rest in self.partition_hex}
        places = ({wall.wall_name() for wall in Wall.all()} - zoned
                  | {zone_layer(name, zone) for name, zone, *_rest in self.partition_hex}
                  | {name for name, _row in self.corner_impedance_hex})
        if not set(names) <= places:
            raise ValueError(f"貼材貼在鑰匙裡沒有的牆或分區：{sorted(set(names) - places)}")
        for item in self.lining_hex:
            problem = item.problem(frequencies)
            if problem is not None:
                raise ValueError(f"貼材 {item.address}：{problem}")

    def _valid_corners(self, plan: RoomPlan, frequencies: tuple[float, ...]) -> None:
        """斜牆阻抗：名字照字母序不重複、那個角真的有切，每一列整條軸照六面同一套驗。
        斜牆分區（#2026）：分區的角要真的有切、照斜牆座標剛好蓋滿，每一區恰好一列阻抗，分了區的角不准再有整面那一列。"""
        names = [name for name, _row in self.corner_impedance_hex]
        if names != sorted(set(names)):
            raise ValueError("斜牆阻抗的角名要照字母序、不重複")
        room = Room(*(_hex_value(v) for v in self.room_hex))
        edges = {edge.wall: edge for edge in plan.plan_walls(room).edges(plan_limits())}
        cut = set(edges) & set(CORNERS)
        partitions = self.corner_partitions()
        # 只看首見次序會放過交錯排的（前左 a、前右 a、前左 b）：整列照角名次序穩定排序後要跟原列一樣（#2026 R1）。
        order = [corner for corner, *_rest in self.corner_partition_hex]
        if not set(order) <= set(CORNERS) or order != sorted(order, key=CORNERS.index):
            raise ValueError("斜牆分區要照角名次序（前左、前右、後左、後右）、同一角連在一起")
        if not set(partitions) <= cut:
            raise ValueError(f"斜牆分區給了沒切的角：{sorted(set(partitions) - cut)}")
        for corner, cells in partitions.items():
            boxes = [ZoneCell(*cell) for cell in cells]
            # 同方案門口：蓋滿之後再看造殼會不會併掉哪一區（#2026 R1 第 3 條）。
            problem = (corner_partition_problem(corner, boxes, edges[corner].length_m(), room.Lz,
                                                plan_limits().tolerance_m)
                       or corner_weld_problem(corner, boxes, edges[corner].length_m(), room.Lz, shell_snap_m()))
            if problem is not None:
                raise ValueError(problem)
        zone_layers = {zone_layer(corner, cell[0]) for corner, cells in partitions.items() for cell in cells}
        whole = set(names) - zone_layers
        if not whole <= cut:
            raise ValueError(f"斜牆阻抗給了沒切的角：{sorted(whole - cut)}")
        if whole & set(partitions):
            raise ValueError(f"斜牆分了區，不能再有整面那一列阻抗：{sorted(whole & set(partitions))}")
        if zone_layers - set(names):
            raise ValueError(f"斜牆分區每一區都要有阻抗：{sorted(zone_layers - set(names))}")
        # 側牆分了區（#1455）：那一側切出來的斜牆沒有「跟側牆一樣」那一格可以跟，要自己有阻抗（同方案門口）。
        zoned = {name for name, *_rest in self.partition_hex}
        bare = sorted(corner for corner in cut - whole - set(partitions) if plan.frame(room).box_wall(corner) in zoned)
        if bare:
            raise ValueError(f"側牆分了區，這幾面斜牆要自己有阻抗：{bare}")
        for name, row in self.corner_impedance_hex:
            values = None if row is None else tuple(complex(_hex_value(real), _hex_value(imag)) for real, imag in row)
            _corner_row(values, frequencies, name)

    def _valid_zones(self, walls: FrequencyWallImpedances, frequencies: tuple[float, ...]) -> None:
        """分片鑰匙同時驗分界、區代號與全軸阻抗，不接受單邊缺資料。"""
        partitions: dict[Wall, tuple[MeshRectangle, ...]] = {}
        for name, zone, u0, u1, v0, v1 in self.partition_hex:
            wall = Wall.from_name(name)
            partitions[wall] = (*partitions.get(wall, ()), (zone, (_hex_value(u0), _hex_value(u1)),
                                                         (_hex_value(v0), _hex_value(v1))))
        checked_partitions(Room(*(_hex_value(v) for v in self.room_hex)), partitions)
        rows: dict[Wall, dict[str, tuple[complex, ...]]] = {}
        for name, zone, values in self.zone_impedance_hex:
            wall = Wall.from_name(name)
            if zone in rows.get(wall, {}):
                raise ValueError("分區阻抗代號不可重複")
            rows.setdefault(wall, {})[zone] = tuple(complex(_hex_value(r), _hex_value(i)) for r, i in values)
        checked_zone_impedance_rows(rows, frequencies)
        if {(wall, name) for wall, cells in partitions.items() for name, _u, _v in cells} != {
                (wall, name) for wall, cells in rows.items() for name in cells}:
            raise ValueError("分界與逐區阻抗必須完整相符")
        if any(walls[wall] is not None for wall in rows):
            raise ValueError("分區面不可同時有整面阻抗")

    @classmethod
    def from_inputs(cls, inputs: FemInputs) -> Self:
        room = inputs.room
        return cls(room_hex=(float(room.Lx).hex(), float(room.Ly).hex(), float(room.Lz).hex()),
                   impedance_hex=_impedance_hex(inputs.wall_impedances, inputs.frequencies_hz),
                   density_hex=float(inputs.density_kg_m3).hex(), speed_hex=float(inputs.sound_speed_m_s).hex(),
                   frequency_hex=tuple(float(value).hex() for value in inputs.frequencies_hz),
                   # 牆照固定牆序寫（同一份方案，分區寫的先後不能讓鑰匙變，#1458 回頭審）；同一面的區照方案的先後。
                   partition_hex=tuple((wall.wall_name(), name, float(u[0]).hex(), float(u[1]).hex(), float(v_range[0]).hex(), float(v_range[1]).hex())
                       for wall in Wall.all() for name, u, v_range in inputs.partitions.get(wall, ())),
                   zone_impedance_hex=tuple((wall.wall_name(), name,
                       tuple((complex(z).real.hex(), complex(z).imag.hex()) for z in row))
                       for wall, cells in sorted(checked_zone_impedance_rows(inputs.zone_impedances, inputs.frequencies_hz).items(),
                                                 key=lambda item: Wall.all().index(item[0]))
                       for name, row in cells.items()),
                   plan_hex=() if inputs.plan is None else plan_hex(inputs.plan),
                   corner_impedance_hex=tuple(
                       (name, None if row[0] is None else tuple(
                           (complex(z).real.hex(), complex(z).imag.hex()) for z in row if z is not None))
                       for name, row in ((name, _corner_row(row, inputs.frequencies_hz, name))
                                         for name, row in sorted(inputs.corner_impedances.items()))),
                   corner_partition_hex=tuple(
                       (corner, name, float(u[0]).hex(), float(u[1]).hex(), float(v[0]).hex(), float(v[1]).hex())
                       for corner in CORNERS for name, u, v in inputs.corner_partitions.get(corner, ())),
                   lining_hex=tuple(FemLining.of(address, lining) for address, lining in sorted(inputs.linings.items())))


_PLAN_SIDES = ("left", "right")
_PLAN_CORNERS = ("front_left", "front_right", "back_left", "back_right")


def plan_hex(plan: RoomPlan) -> tuple[str, ...]:
    """平面寫成鑰匙：前牆名，接兩面側牆的前後端內推，再接四個角的兩腿（float.hex）。"""
    sides = [getattr(plan, name) for name in _PLAN_SIDES]
    corners = [getattr(plan, name) for name in _PLAN_CORNERS]
    return (plan.front_wall,
            *(float(v).hex() for side in sides for v in (side.front_inset_m, side.back_inset_m)),
            *(float(v).hex() for corner in corners for v in (corner.along_end_m, corner.along_side_m)))


def plan_from_hex(values: tuple[str, ...], room: Room) -> RoomPlan:
    """鑰匙讀回平面；格數、數值與「牆不准太短」照方案同一套規則驗。"""
    if len(values) != 1 + 2 * len(_PLAN_SIDES) + 2 * len(_PLAN_CORNERS):
        raise ValueError("平面鑰匙格數不對")
    numbers = [_hex_value(value) for value in values[1:]]
    document: dict[str, object] = {"front_wall": values[0]}
    for index, name in enumerate(_PLAN_SIDES):
        document[name] = {"front_inset_m": numbers[2 * index], "back_inset_m": numbers[2 * index + 1]}
    offset = 2 * len(_PLAN_SIDES)
    for index, name in enumerate(_PLAN_CORNERS):
        document[name] = {"along_end_m": numbers[offset + 2 * index], "along_side_m": numbers[offset + 2 * index + 1]}
    plan = RoomPlan.model_validate(document)
    limits = plan_limits()
    if plan.plan_walls(room).shortfalls(limits):
        raise ValueError(f"平面鑰匙裡有牆短於 {limits.min_wall_m} m")
    return plan


def _impedance_hex(
    impedances: FrequencyWallImpedances, frequencies_hz: tuple[float, ...],
) -> tuple[str | None | tuple[tuple[str, str], ...], ...]:
    """固定實數保留舊字串；逐頻列完整記實虛部 hex，剛性記 None。

    房間、空氣與頻率仍必須為正；阻抗改守有限、實部非負且整個複數不為零。
    """
    rows = checked_impedance_rows(impedances, frequencies_hz)
    return tuple(float(value).hex() if isinstance(value := impedances[wall], (int, float)) else
                 None if rows[wall][0] is None else
                 tuple((complex(z).real.hex(), complex(z).imag.hex()) for z in rows[wall] if z is not None)
                 for wall in Wall.all())


def slice_indices(n: int, slices: int, slice_index: int) -> tuple[int, ...]:
    """連續切軸，餘數分給前段；段長最多差一且不允許空段。"""
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (n, slices, slice_index)):
        raise ValueError("切段參數必須是整數")
    if not 1 <= slices <= n or not 0 <= slice_index < slices:
        raise ValueError("slices 必須在 1..n，slice_index 必須在段數範圍內")
    size, remainder = divmod(n, slices)
    start = slice_index * size + min(slice_index, remainder)
    return tuple(range(start, start + size + (slice_index < remainder)))


class FemPair(BaseModel):
    """JSON 可存讀的一對喇叭與座位；能量與選配的複數聲壓都是 float 的 hex（#434）。"""

    model_config = FROZEN
    speaker_id: str
    receiver_id: str
    energy_hex: tuple[str, ...]
    # 新分片（#434）多存產生能量的複數聲壓；舊分片沒有這兩格，讀成 None，能量照舊。
    pressure_real_hex: tuple[str, ...] | None = Field(default=None, exclude_if=lambda v: v is None)
    pressure_imag_hex: tuple[str, ...] | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _pressure_hex_pairs_up(self) -> Self:
        if (self.pressure_real_hex is None) != (self.pressure_imag_hex is None):
            raise ValueError("分片聲壓的實部與虛部必須同時存在或同時省略")
        if self.pressure_real_hex is not None and self.pressure_imag_hex is not None:
            if len(self.pressure_real_hex) != len(self.energy_hex) or len(
                self.pressure_imag_hex
            ) != len(self.energy_hex):
                raise ValueError("分片聲壓長度必須等於能量長度")
            for value in (*self.pressure_real_hex, *self.pressure_imag_hex):
                _hex_value(value)
        return self


class FemCandidate(BaseModel):
    """候選自己的聲源、座位與逐對能量，避免跨候選取值。"""

    model_config = FROZEN
    speakers: dict[str, HexPoint]
    receivers: dict[str, HexPoint]
    energies: tuple[FemPair, ...]

    @model_validator(mode="after")
    def _valid_candidate(self) -> Self:
        if not self.speakers or not self.receivers:
            raise ValueError("分片候選的喇叭與座位不能為空")
        pairs = tuple((pair.speaker_id, pair.receiver_id) for pair in self.energies)
        if len(set(pairs)) != len(pairs) or set(pairs) != {
                (source, receiver) for source in self.speakers for receiver in self.receivers}:
            raise ValueError("分片能量必須恰好包含候選的每一對")
        for coordinates in (*self.speakers.values(), *self.receivers.values()):
            for coordinate in coordinates:
                _hex_value(coordinate)
        if any(math.copysign(1.0, _hex_value(value)) < 0.0
               for pair in self.energies for value in pair.energy_hex):
            raise ValueError("分片能量必須非負")
        return self


class FemShard(BaseModel):
    """一段完整候選批次；模型凍結、拒收額外欄位，格式不依賴結果檔。"""

    model_config = FROZEN
    physics_identity: str = Field(min_length=1)
    fem_identity: str | None = Field(default=None, min_length=1, exclude_if=lambda v: v is None)
    fem_key: FemKey
    slices: int = Field(strict=True, ge=1)
    slice_index: Index
    indices: tuple[Index, ...]
    frequency_hex: tuple[str, ...]
    candidates: dict[str, FemCandidate]
    # 用哪個裝置算的（#1639）：父行程明寫了才記；沒記的（舊分片、考卷與手動命令列）是單緒處理器。不進鑰匙。
    device: Literal["cpu", "gpu"] | None = Field(default=None, exclude_if=lambda v: v is None)
    # 顯卡分片當時的收解上限（float.hex）：上限改了，舊的顯卡分片不收（審查 #1645 中 3）。處理器分片沒有這一格。
    gpu_residual_limit_hex: str | None = Field(default=None, exclude_if=lambda v: v is None)
    # 顯卡分片當時的修正目標（float.hex，精度契約 fem_gpu_refinement_target）：目標改了，舊的顯卡分片同樣不收。
    gpu_refinement_target_hex: str | None = Field(default=None, exclude_if=lambda v: v is None)
    # 修滿步數只到收解上限、沒到修正目標的頻點（float.hex，照收但照實記）；沒有就不寫這一格。
    gpu_short_of_target_hz: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def _valid_slice(self) -> Self:
        if self.indices != slice_indices(len(self.fem_key.frequency_hex), self.slices, self.slice_index):
            raise ValueError("分片索引不符合連續切段")
        if self.frequency_hex != tuple(self.fem_key.frequency_hex[index] for index in self.indices):
            raise ValueError("分片頻率 hex 與索引不符")
        if not self.candidates:
            raise ValueError("分片候選不能為空")
        if any(len(pair.energy_hex) != len(self.indices)
               for candidate in self.candidates.values() for pair in candidate.energies):
            raise ValueError("分片能量長度與索引不符")
        return self


class ShardIdentityMismatch(ValueError):
    """分片來自另一個物理身分，呼叫端可分辨此拒收原因。"""


def _coordinate_hex(points: Mapping[str, Point]) -> dict[str, HexPoint]:
    return {name: (float(point.x).hex(), float(point.y).hex(), float(point.z).hex())
            for name, point in points.items()}


def _pair_row(source: str, receiver: str, values: tuple[float, ...]) -> FemPair:
    """能量 hex 照舊；有複數聲壓時一起寫進分片（舊呼叫端沒有就省略）。"""
    pressures = getattr(values, "pressures", None)
    return FemPair(
        speaker_id=source,
        receiver_id=receiver,
        energy_hex=tuple(value.hex() for value in values),
        pressure_real_hex=(None if not pressures else tuple(value.real.hex() for value in pressures)),
        pressure_imag_hex=(None if not pressures else tuple(value.imag.hex() for value in pressures)),
    )


def solve_slice(
    schemes: Sequence[Scheme], *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
    slices: int, slice_index: int, physics_identity: str, furniture_gate: FurnitureGate, fem_identity: str | None = None,
) -> FemShard:
    """整批先驗再比較有限元素鑰匙；不同就報錯，不偷偷拆批或換求解法。"""
    if not schemes or len({scheme.scheme_id for scheme in schemes}) != len(schemes):
        raise ValueError("方案不能為空，候選代號不可重複")
    inputs: dict[str, FemInputs] = {}
    for scheme in schemes:
        checked, item = _checked_fem_inputs(scheme, capabilities=capabilities, directivity=directivity,
                                            furniture_gate=furniture_gate)
        inputs[checked.scheme_id] = item
    first = next(iter(inputs.values()))
    key = FemKey.from_inputs(first)
    if any(FemKey.from_inputs(item) != key for item in inputs.values()):
        raise ValueError("整批候選的有限元素鑰匙必須相同")
    indices = slice_indices(len(first.frequencies_hz), slices, slice_index)
    zone_args: _ZonedFemArguments = {}
    if first.partitions:
        zone_args = _ZonedFemArguments(partitions=first.partitions, zone_impedances=first.zone_impedances)
    candidates = {name: (item.sources, item.receivers) for name, item in inputs.items()}
    take_short_of_target()  # 只記這一片自己的
    if first.plan is not None:
        energies = solve_plan_fem_energies_many(
            plan=first.plan.plan_walls(first.room), frame=first.plan.frame(first.room),
            limits=plan_limits(), candidates=candidates,
            wall_impedances=first.wall_impedances, frequencies_hz=first.frequencies_hz,
            density_kg_m3=first.density_kg_m3, sound_speed_m_s=first.sound_speed_m_s, frequency_indices=indices,
            layer_impedances=first.corner_impedances or None,
            zones={wall.wall_name(): tuple(ZoneCell(name, u, v) for name, u, v in cells)
                   for wall, cells in first.partitions.items()} or None,
            zone_impedances=first.zone_impedances or None,
            **corner_zone_arguments({corner: tuple(ZoneCell(name, u, v) for name, u, v in cells)
                                     for corner, cells in first.corner_partitions.items()}),
            **lining_arguments(first.linings))
    else:
        energies = solve_fem_energies_many(
            room=first.room, candidates=candidates,
            wall_impedances=first.wall_impedances, frequencies_hz=first.frequencies_hz,
            density_kg_m3=first.density_kg_m3, sound_speed_m_s=first.sound_speed_m_s,
            frequency_indices=indices, **zone_args)
    compute = runtime.fem_compute()
    limit = gpu_residual_limit() if compute.device == "gpu" else None
    target = gpu_refinement_target() if compute.device == "gpu" else None
    return FemShard(
        device=compute.device if compute.explicit else None,
        gpu_residual_limit_hex=None if limit is None else float(limit).hex(),
        gpu_refinement_target_hex=None if target is None else float(target).hex(),
        gpu_short_of_target_hz=tuple(float(value).hex() for value in take_short_of_target()),
        physics_identity=physics_identity, fem_identity=fem_identity, fem_key=key, slices=slices, slice_index=slice_index,
        indices=indices, frequency_hex=tuple(key.frequency_hex[index] for index in indices),
        candidates={name: FemCandidate(
            speakers=_coordinate_hex(item.sources), receivers=_coordinate_hex(item.receivers),
            energies=tuple(_pair_row(source, receiver, values)
                           for (source, receiver), values in energies[name].items()))
                    for name, item in inputs.items()})


def _checked_candidate(shard: FemShard, scheme: Scheme, inputs: FemInputs,
                       physics_identity: str, fem_identity: str | None) -> FemCandidate:
    # 分片與呼叫端都帶有限元素身分時只核這一格（#1066）；任一邊沒有（含 #1066 之前的分片）照舊核整份物理身分。
    if shard.fem_identity is not None and fem_identity is not None:
        if shard.fem_identity != fem_identity:
            raise ShardIdentityMismatch("分片有限元素身分不同")
    elif shard.physics_identity != physics_identity:
        raise ShardIdentityMismatch("分片物理身分不同")
    # model_copy 與可變容器不能繞過讀回時的完整模型驗證。
    shard = FemShard.model_validate(shard.model_dump())
    if shard.fem_key != FemKey.from_inputs(inputs):
        raise ValueError("分片有限元素鑰匙與方案不同")
    if scheme.scheme_id not in shard.candidates:
        raise ValueError("分片沒有這個候選")
    candidate = shard.candidates[scheme.scheme_id]
    if (candidate.speakers != _coordinate_hex(inputs.sources)
            or candidate.receivers != _coordinate_hex(inputs.receivers)):
        raise ValueError("分片喇叭或座位座標與方案不同")
    return candidate


def energies_from_shards(
    shards: Sequence[FemShard], *, scheme: Scheme, capabilities: CapabilityTable,
    directivity: DirectivityDefaults, physics_identity: str, furniture_gate: FurnitureGate,
    fem_identity: str | None = None,
) -> dict[tuple[str, str], tuple[float, ...]]:
    """核對身分、鑰匙、座標與完整覆蓋，依索引放回整條軸，檔案順序無關。"""
    if not shards:
        raise ValueError("分片不能為空")
    scheme, inputs = _checked_fem_inputs(scheme, capabilities=capabilities, directivity=directivity,
                                         furniture_gate=furniture_gate)
    n = len(inputs.frequencies_hz)
    values: dict[tuple[str, str], list[float]] = {
        (source, receiver): [0.0] * n for source in inputs.sources for receiver in inputs.receivers}
    pressures: dict[tuple[str, str], list[complex | None]] = {
        pair: [None] * n for pair in values}
    saw_pressure = False
    missing_pressure = False
    seen: set[int] = set()
    slices = shards[0].slices
    shard_device(shards)
    for shard in shards:
        candidate = _checked_candidate(shard, scheme, inputs, physics_identity, fem_identity)
        if shard.slices != slices:
            raise ValueError("分片 slices 不一致")
        if seen.intersection(shard.indices):
            raise ValueError("分片索引重疊")
        for index, frequency in zip(shard.indices, shard.frequency_hex, strict=True):
            if frequency != float(inputs.frequencies_hz[index]).hex():
                raise ValueError("分片頻率 hex 與方案不符")
        for pair in candidate.energies:
            pair_key = (pair.speaker_id, pair.receiver_id)
            for index, value in zip(shard.indices, pair.energy_hex, strict=True):
                values[pair_key][index] = _hex_value(value)
            if pair.pressure_real_hex is None or pair.pressure_imag_hex is None:
                missing_pressure = True
            else:
                saw_pressure = True
                real_values = (_hex_value(value) for value in pair.pressure_real_hex)
                imag_values = (_hex_value(value) for value in pair.pressure_imag_hex)
                for index, real, imag in zip(shard.indices, real_values, imag_values, strict=True):
                    pressures[pair_key][index] = complex(real, imag)
        seen.update(shard.indices)
    if seen != set(range(n)):
        raise ValueError("分片頻率索引有洞，必須覆蓋整條軸")
    if saw_pressure and missing_pressure:
        raise ValueError("分片混用有複數聲壓與無複數聲壓的資料，無法合併；請整組重算")
    if saw_pressure and all(
        pressure is not None for row in pressures.values() for pressure in row
    ):
        return {
            pair: FemEnergyValues(
                tuple(energy),
                tuple(cast(complex, pressure) for pressure in pressures[pair]),
            )
            for pair, energy in values.items()
        }
    return {pair: tuple(energy) for pair, energy in values.items()}


def shard_device(shards: Sequence[FemShard]) -> Literal["cpu", "gpu"]:
    """一組分片是哪個裝置算的；處理器與顯卡的分片混在一起就停（#1639），沒記裝置的舊分片算處理器。"""
    devices = {shard.device or "cpu" for shard in shards}
    if len(devices) != 1:
        raise ValueError("分片混用處理器與顯卡算的結果，不能拼成一條軸；請整組重算")
    return "gpu" if "gpu" in devices else "cpu"


def check_gpu_limit(shards: Sequence[FemShard], limit: float, target: float) -> None:
    """顯卡分片要是用現在這個收解上限與修正目標修出來的；改過（或沒記）就停，請整組重算。處理器分片不看這兩格。"""
    expected = (float(limit).hex(), float(target).hex())
    stale = [shard for shard in shards if shard.device == "gpu"
             and (shard.gpu_residual_limit_hex, shard.gpu_refinement_target_hex) != expected]
    if stale:
        raise ValueError(f"顯卡分片的收解上限或修正目標跟現在（{limit}、{target}）不同或沒記，不能沿用；請整組重算")
