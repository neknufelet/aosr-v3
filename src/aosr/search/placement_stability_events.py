"""讀結果路徑表，列擺位微移時家具反射的實質變化與基準點離板邊的距離；不重算。

票 #702 起反射在板邊逐頻漸變，每個朝得到的面都留著一列，「有沒有那一列」不再代表什麼。所以事件改看變化量：
同一條家具反射的八度平均振幅（相對直達）變化達 :data:`EVENT_AMPLITUDE_CHANGE` 才列。
"""
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel

from aosr.config.frequency_axis import GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ
from aosr.config.quality_targets import QualityPurpose
from aosr.geometry.furniture import FaceDirection, FurnitureBox, PanelFace, Vec3, face_name
from aosr.reporting.furniture_layout import furniture_boxes
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.scoring.direction_zones import zone_limits


# 暫定，待 Florian 合併前核准（#702）：±2 公分微移時，任一八度的平均振幅比（家具反射÷直達）變化達 0.1（約 −20 dB）才列事件。
EVENT_AMPLITUDE_CHANGE: Final = 0.1


class PathAngles(BaseModel):
    elevation_deg: float


class FurniturePath(BaseModel):
    """已讀回路徑列的所需欄位；不載入物理層，不改結果文件契約。"""

    wall_sequence: tuple[str, ...]
    furniture_id: str | None = None
    furniture_face: FaceDirection | PanelFace | None = None
    reflection_point_m: Vec3 | None = None
    direction_angles: PathAngles
    relative_direct_energy: tuple[float, ...]


class PathTable(BaseModel):
    frequencies_hz: tuple[float, ...]
    rows: tuple[FurniturePath, ...]


class PathReport(BaseModel):
    path_table: PathTable | None = None


class PathPair(BaseModel):
    speaker_id: str
    receiver_id: str
    report: PathReport


class PathResult(BaseModel):
    """完整結果文件的唯讀投影；忽略算術不需要的評分包，不求解也不重評。"""

    scheme: Scheme
    pairs: tuple[PathPair, ...]


@dataclass(frozen=True)
class FurnitureEvent:
    """一條家具反射的實質變化；``change`` 的代號沿用第一版存檔格式：appeared 是變強（含出現）、disappeared 是變弱（含消失）。"""

    speaker_id: str
    receiver_id: str
    furniture_id: str
    face: str
    change: Literal["appeared", "disappeared"]
    is_primary: bool


@dataclass(frozen=True)
class BoundaryDistance:
    speaker_id: str
    receiver_id: str
    furniture_id: str
    face: str
    edge_distance_m: float
    vertical_boundary_distance_deg: float


def _view(result: SchemeResult | dict[str, object]) -> PathResult:
    document = result.model_dump(include={"scheme", "pairs"}) if isinstance(result, SchemeResult) else result
    return PathResult.model_validate(document)


def _tables(result: PathResult) -> dict[tuple[str, str], PathTable]:
    rows: dict[tuple[str, str], PathTable] = {}
    for pair in result.pairs:
        key = pair.speaker_id, pair.receiver_id
        if key in rows or pair.report.path_table is None:
            raise ValueError("每對路徑表必須存在且不能重複")
        rows[key] = pair.report.path_table
    return rows


def _octave_amplitudes(energy: Sequence[float], frequencies_hz: Sequence[float]) -> tuple[float, ...]:
    """每個八度的平均能量比開根號；那個八度沒有頻點就不算。"""
    amplitudes = []
    for center in GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ:
        cell = [value for value, frequency in zip(energy, frequencies_hz, strict=True)
                if center / math.sqrt(2.0) <= frequency < center * math.sqrt(2.0)]
        if cell:
            amplitudes.append(math.sqrt(sum(cell) / len(cell)))
    return tuple(amplitudes)


def _amplitudes(table: PathTable) -> dict[tuple[str, str], tuple[float, ...]]:
    return {(row.furniture_id, row.furniture_face.value): _octave_amplitudes(row.relative_direct_energy, table.frequencies_hz)
            for row in table.rows if row.furniture_id is not None and row.furniture_face is not None}


def _largest_change(before: tuple[float, ...] | None, after: tuple[float, ...] | None) -> float:
    """變化最大的那個八度的振幅差（帶正負）；沒有那一列當 0。"""
    count = len(before if before is not None else after or ())
    old, new = before or (0.0,) * count, after or (0.0,) * count
    return max((b - a for a, b in zip(old, new, strict=True)), key=abs, default=0.0)


def furniture_events(baseline: SchemeResult | dict[str, object],
                     shifted: SchemeResult | dict[str, object]) -> tuple[FurnitureEvent, ...]:
    before, after = _view(baseline), _view(shifted)
    original, moved = _tables(before), _tables(after)
    primary = before.scheme.receiver_set.primary.receiver_id
    if original.keys() != moved.keys() or primary != after.scheme.receiver_set.primary.receiver_id:
        raise ValueError("比較必須保留同一組喇叭座位對與主位")
    events: list[FurnitureEvent] = []
    for speaker, receiver in sorted(original):
        old, new = _amplitudes(original[speaker, receiver]), _amplitudes(moved[speaker, receiver])
        changes = {key: _largest_change(old.get(key), new.get(key)) for key in sorted(old.keys() | new.keys())}
        kinds: tuple[tuple[Literal["appeared", "disappeared"], float], ...] = (("appeared", 1.0), ("disappeared", -1.0))
        for kind, sign in kinds:
            events.extend(FurnitureEvent(speaker, receiver, identifier, face, kind, receiver == primary)
                          for (identifier, face), change in changes.items() if sign * change >= EVENT_AMPLITUDE_CHANGE)
    return tuple(events)


def _boundary_distance(gaps: tuple[float, ...]) -> float:
    """反射點到矩形邊界的距離：在面內取最近的邊；同時超出兩條邊時取到角的歐氏距離。"""
    if any(gap < 0.0 for gap in gaps):
        return math.hypot(*(max(-gap, 0.0) for gap in gaps))
    return min(gaps)


def _edge_distance(row: FurniturePath, box: FurnitureBox) -> float:
    if row.furniture_face is None or row.reflection_point_m is None:
        raise ValueError("家具列缺面或反射點")
    face = next(item for item in box.faces if item.direction == face_name(row.furniture_face))
    # 不帶正負：反射點滑出板外照樣回到邊的距離；兩條相鄰邊都超出時是到角，不是只看到比較近的那一條邊。
    return _boundary_distance(tuple(length / 2.0 - abs(offset) for offset, length
                                    in zip(face.edge_offsets(row.reflection_point_m), face.edge_lengths_m, strict=True)))


def baseline_boundary_distances(result: SchemeResult | dict[str, object], *,
                                purpose: QualityPurpose, contact_rel: float) -> tuple[BoundaryDistance, ...]:
    """主位每支喇叭每條夠強的家具反射離板邊多遠；任何八度的振幅比都不到事件那條線的不列（每個朝得到的面都有一列，多半極弱）。"""
    view = _view(result)
    tables = _tables(view)
    boxes = {item.furniture_id: item.box for item in furniture_boxes(view.scheme, contact_rel=contact_rel).furniture}
    limit = zone_limits(purpose)[0].vertical_min_abs_elevation_deg
    primary = view.scheme.receiver_set.primary.receiver_id
    distances = []
    for (speaker, receiver), table in sorted(tables.items()):
        if receiver != primary:
            continue
        amplitudes = _amplitudes(table)
        for row in table.rows:
            if row.furniture_id is None or row.furniture_face is None:
                continue
            if max(amplitudes[row.furniture_id, row.furniture_face.value], default=0.0) < EVENT_AMPLITUDE_CHANGE:
                continue
            distances.append(BoundaryDistance(speaker, receiver, row.furniture_id, row.furniture_face.value,
                _edge_distance(row, boxes[row.furniture_id]), abs(abs(row.direction_angles.elevation_deg) - limit)))
    return tuple(distances)
