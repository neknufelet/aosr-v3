"""只看房間與材料、跟喇叭座位擺位無關的那一段求解結果，與辨認「是不是同一間房」的鑰匙（#1974）。

同一次搜尋的候選只差喇叭、座位與跟著主位走的家具位置：晚期分格與形狀因子、無規入射吸音、晚期能量、
衰減、各軸垂直入射阻抗、家具阻抗全部一樣。這裡定義它們放在哪一格（:class:`PlanSolved`、:class:`BoxSolved`），
以及帶著鑰匙交給下一個候選的外殼（:class:`RoomPreparation`）。

- **算式不在這裡。** 兩種房型各自在 ``three_lane_report_plan``／``three_lane_report_batch`` 求解；
  自己算與拿現成的走同一段組裝，所以逐位相同。
- **鑰匙從實際引數算**，不從檔名或呼叫端的說法：收到現成的那一份時，用這一次的引數重算一遍，對不上就拒收。
- 家具只收代號、種類、材質與尺寸（:class:`~aosr.geometry.report_furniture.FurnitureRecord`）：晚期吸音與阻抗只看這幾格，
  型別上拿不到位置，家具隨座位移動、天雲換高度或傾角都是同一把鑰匙；幾何遮擋與家具反射每個候選照自己的位置重算。
- 聲源模型、家具接觸界線不影響這裡的任何一格，不進鑰匙。散射也不影響，但保守列入：散射換了就不沿用。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum

from pydantic import BaseModel

from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstructionNote
from aosr.physics.fem_helmholtz import FrequencyWallImpedances
from aosr.physics.furniture_scene import FurnitureRows
from aosr.physics.late_energy import LateEnergyOrderResult
from aosr.geometry.report_furniture import AbsoluteFurniture, FurnitureRecord
from aosr.physics.shell_late_energy import ShellLateGeometry
from aosr.physics.three_lane_report import _ReportLateDecay
from aosr.physics.wall_surfaces import WallSurfaceResponse

LayerRows = dict[str, float | tuple[complex, ...]]


@dataclass(frozen=True)
class PlanSolved:
    """非長方形房間只看房間與材料的求解結果；拿到的人不准改。"""

    late_geometry: ShellLateGeometry
    fem_wall_impedances: dict[Wall, float | None | tuple[complex, ...]]
    fem_corner_impedances: dict[str, float | None | tuple[complex, ...]]
    impedance_fine: LayerRows
    impedance_dense: LayerRows
    construction_notes: dict[str, tuple[ConstructionNote, ...]]
    t60: dict[float, float]
    f_s_hz: float
    late_result: LateEnergyOrderResult
    decay: _ReportLateDecay
    furniture_rows: FurnitureRows | None


@dataclass(frozen=True)
class BoxSolved:
    """長方形房間只看房間與材料的求解結果；拿到的人不准改。"""

    fem_wall_impedances: FrequencyWallImpedances
    surfaces: WallSurfaceResponse
    construction_notes: dict[Wall, tuple[ConstructionNote, ...]]
    t60: dict[float, float]
    f_s_hz: float
    late_result: LateEnergyOrderResult
    decay: _ReportLateDecay
    furniture_rows: FurnitureRows | None


@dataclass(frozen=True)
class RoomPreparation:
    """一間房的求解結果與它的鑰匙。"""

    key: str
    solved: PlanSolved | BoxSolved


def furniture_records(items: Sequence[AbsoluteFurniture] | None) -> tuple[FurnitureRecord, ...] | None:
    """照原順序拿掉每件家具的位置、轉向與傾角；空的回 None。"""
    return tuple(FurnitureRecord(**{name: getattr(item, name) for name in FurnitureRecord.model_fields})
                 for item in items or ()) or None


def room_key(kind: str, **parts: object) -> str:
    """房型與全部輸入的摘要；浮點收完整位元，字典照原順序（順序會影響浮點加總）。"""
    document = [kind, [[name, canonical(value)] for name, value in parts.items()]]
    return hashlib.sha256(json.dumps(document, ensure_ascii=False).encode()).hexdigest()


def canonical(value: object) -> object:
    """輸入換成型別分明的 JSON 節點；沒看過的型別照實拒收，不用字串表示法矇混過去。"""
    if value is None or isinstance(value, (bool, str)) and not isinstance(value, Enum):
        return value
    if isinstance(value, Enum):
        return ["enum", type(value).__name__, value.name]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        return ["float", float(value).hex()]
    if isinstance(value, complex):
        return ["complex", value.real.hex(), value.imag.hex()]
    if isinstance(value, BaseModel):
        return ["model", type(value).__name__, [[name, canonical(getattr(value, name))] for name in type(value).model_fields]]
    if is_dataclass(value) and not isinstance(value, type):
        return ["record", type(value).__name__, [[item.name, canonical(getattr(value, item.name))] for item in fields(value)]]
    if isinstance(value, Mapping):
        return ["map", [[canonical(name), canonical(item)] for name, item in value.items()]]
    if isinstance(value, (tuple, list)):
        return ["list", [canonical(item) for item in value]]
    raise TypeError(f"房間預備的鑰匙不認得這種輸入：{type(value).__name__}")


def checked_solved(preparation: RoomPreparation, key: str) -> PlanSolved | BoxSolved:
    """現成的那一份要跟這一次的房間、材料與家具規格是同一把鑰匙，不然拒收。"""
    if preparation.key != key:
        raise ValueError("共用的房間預備不是這一間房：房間、材料、介質、反射階數、低頻軸或家具規格跟這一次不同")
    return preparation.solved
