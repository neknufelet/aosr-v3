"""房間預備檔（#1974）：同一次搜尋的候選共用「只看房間與材料」那一段求解結果的存檔格式。

一份檔＝一行檔頭（JSON）＋內容（numpy 的 ``.npz``，一律 ``allow_pickle=False``）。檔頭寫格式版本、物理身分、房間鑰匙、
內容長度，與蓋住前面這幾格加內容的 sha256。數字不經十進位：陣列存原始位元，單一浮點存 ``float.hex()``。

讀回先核摘要、再核格式、物理身分與鑰匙，全部對上才還原；只還原下面登記過的型別，檔裡的名字不會拿去載入別的東西。
壞檔（截斷、被改、摘要不符）照實報錯，不在這裡偷偷重算取代——要重算就刪掉那個檔再跑。
"""
from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Final
from zipfile import BadZipFile

import numpy as np

from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstructionNote
from aosr.physics.furniture_scene import FurnitureRows
from aosr.physics.late_decay import LateDecayBand, LateDecayResult
from aosr.physics.late_energy import LateEnergyOrderBand, LateEnergyOrderResult
from aosr.physics.room_preparation import BoxSolved, PlanSolved, RoomPreparation
from aosr.physics.shell_late_energy import ShellLateGeometry
from aosr.physics.three_lane_report import _BandDecayUnavailable, _ReportLateDecay
from aosr.physics.wall_surfaces import WallSurfaceResponse
from aosr.reporting.room_prep_name import ROOM_PREP_FORMAT

_TREE: Final = "tree"
_RECORDS: Final[dict[str, type]] = {item.__name__: item for item in (
    PlanSolved, BoxSolved, ShellLateGeometry, LateEnergyOrderResult, LateEnergyOrderBand, LateDecayResult, LateDecayBand,
    _ReportLateDecay, _BandDecayUnavailable, WallSurfaceResponse, FurnitureRows)}
_Array = np.ndarray[tuple[int, ...], np.dtype[np.generic]]


class RoomPrepIdentityMismatch(ValueError):
    """檔案本身完好，但是用別的物理身分算的：程式或設定改過了，這一跑不算。"""


class RoomPrepFileError(ValueError):
    """讀不回來的房間預備檔；訊息寫明是哪個檔、怎麼處理。"""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"共用的房間預備檔不能用（{reason}）：{path}；刪掉這個檔再續跑，會重新算一份")


@dataclass(frozen=True)
class _Writer:
    """把結果攤成 JSON 節點；整串同型的數字與陣列放進 ``arrays``，節點裡只留編號。"""

    arrays: dict[str, _Array]

    def _array(self, value: _Array) -> str:
        name = f"a{len(self.arrays)}"
        self.arrays[name] = value
        return name

    def node(self, value: object) -> object:
        kind = type(value)
        if value is None or kind is bool or kind is str:
            return value
        if isinstance(value, Wall):
            return {"wall": value.name}
        if kind is int:
            return {"int": value}
        if isinstance(value, float) and kind is float:
            return {"float": value.hex()}
        if isinstance(value, complex) and kind is complex:
            return {"complex": [value.real.hex(), value.imag.hex()]}
        if isinstance(value, tuple) and kind is tuple:
            return self._tuple(value)
        if isinstance(value, Mapping) and kind is dict:
            return {"dict": [[self.node(name), self.node(item)] for name, item in value.items()]}
        if isinstance(value, np.ndarray) and kind is np.ndarray and not value.dtype.hasobject:
            return {"array": self._array(value)}
        if isinstance(value, ConstructionNote):
            # 只記真的給過的欄位：沒給的還原後仍是沒給，兩份註記才相等。
            given = {name: getattr(value, name) for name in ConstructionNote.model_fields if name in value.model_fields_set}
            return {"note": [[name, self.node(item)] for name, item in given.items()]}
        if is_dataclass(value) and not isinstance(value, type) and _RECORDS.get(kind.__name__) is kind:
            return {"record": kind.__name__, "fields": [[item.name, self.node(getattr(value, item.name))] for item in fields(value)]}
        raise TypeError(f"房間預備檔沒有登記這種型別：{kind.__module__}.{kind.__qualname__}")

    def _tuple(self, value: tuple[object, ...]) -> object:
        kinds = {type(item) for item in value}
        if kinds == {float}:
            return {"floats": self._array(np.array(value, dtype=np.float64))}
        if kinds == {complex}:
            return {"complexes": self._array(np.array(value, dtype=np.complex128))}
        return {"tuple": [self.node(item) for item in value]}


@dataclass(frozen=True)
class _Reader:
    arrays: Mapping[str, _Array]

    def value(self, node: object) -> object:
        if node is None or isinstance(node, (bool, str)):
            return node
        if not isinstance(node, dict) or not node:
            raise ValueError("看不懂的節點")
        tag = next(iter(node))
        body = node[tag]
        if tag == "record":
            return self._record(str(body), node["fields"])
        if tag == "note":
            return ConstructionNote.model_validate({str(name): self.value(item) for name, item in body})
        if tag == "dict":
            return {self.value(name): self.value(item) for name, item in body}
        if tag == "tuple":
            return tuple(self.value(item) for item in body)
        if tag in ("floats", "complexes"):
            return tuple(self.arrays[body].tolist())
        if tag == "array":
            return self.arrays[body]
        return self._scalar(tag, body)

    def _scalar(self, tag: str, body: object) -> object:
        if tag == "wall" and isinstance(body, str):
            return Wall[body]
        if tag == "int" and isinstance(body, int):
            return int(body)
        if tag == "float" and isinstance(body, str):
            return float.fromhex(body)
        if tag == "complex" and isinstance(body, list):
            real, imag = body
            return complex(float.fromhex(real), float.fromhex(imag))
        raise ValueError(f"看不懂的節點：{tag}")

    def _record(self, name: str, given: list[list[object]]) -> object:
        kind = _RECORDS[name]
        assert is_dataclass(kind)
        values = {str(field): self.value(item) for field, item in given}
        if list(values) != [item.name for item in fields(kind)]:
            raise ValueError(f"{name} 的欄位跟這一版程式不同")
        return kind(**values)


def _digest(header: Mapping[str, object], payload: bytes) -> str:
    stamped = json.dumps({name: value for name, value in header.items() if name != "sha256"}, ensure_ascii=False)
    return hashlib.sha256(stamped.encode() + b"\n" + payload).hexdigest()


def room_prep_bytes(preparation: RoomPreparation, *, physics_identity: str) -> bytes:
    """整份檔的位元組：檔頭一行加內容。"""
    writer = _Writer({})
    tree = json.dumps(writer.node(preparation.solved), ensure_ascii=False, allow_nan=False).encode()
    stream = io.BytesIO()
    np.savez(stream, allow_pickle=False, **{_TREE: np.frombuffer(tree, dtype=np.uint8), **writer.arrays})
    payload = stream.getvalue()
    header: dict[str, object] = {"format": ROOM_PREP_FORMAT, "physics_identity": physics_identity,
                                 "room_key": preparation.key, "payload_bytes": len(payload)}
    header["sha256"] = _digest(header, payload)
    return json.dumps(header, ensure_ascii=False).encode() + b"\n" + payload


def save_room_preparation(preparation: RoomPreparation, path: Path, *, physics_identity: str) -> None:
    """先寫同資料夾的暫存檔、完整關檔後才換成正式檔名；中途失敗不留半份。"""
    content = room_prep_bytes(preparation, physics_identity=physics_identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _checked_header(path: Path, content: bytes) -> tuple[dict[str, object], bytes]:
    """檔頭與內容；內容長度與摘要在這裡核完。"""
    line, newline, payload = content.partition(b"\n")
    try:
        header = json.loads(line) if newline else None
    except ValueError:
        header = None
    if not isinstance(header, dict) or not isinstance(header.get("sha256"), str):
        raise RoomPrepFileError(path, "檔頭讀不懂")
    if header.get("payload_bytes") != len(payload):
        raise RoomPrepFileError(path, f"內容長度不對，檔頭寫 {header.get('payload_bytes')}、實際 {len(payload)} 位元組")
    if _digest(header, payload) != header["sha256"]:
        raise RoomPrepFileError(path, "內容跟存檔時的摘要不符")
    if header.get("format") != ROOM_PREP_FORMAT:
        raise RoomPrepFileError(path, f"格式是 {header.get('format')}，這一版只收 {ROOM_PREP_FORMAT}")
    return header, payload


def load_room_preparation(path: Path, *, physics_identity: str) -> RoomPreparation:
    """核過摘要、格式與物理身分才還原；鑰匙由求解那一段用實際輸入再核（這裡不知道候選是哪一間房）。"""
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise RoomPrepFileError(path, f"讀不到：{exc.strerror}") from exc
    header, payload = _checked_header(path, content)
    if header.get("physics_identity") != physics_identity:
        raise RoomPrepIdentityMismatch(f"共用的房間預備是用別的物理身分算的：檔案 {header.get('physics_identity')}，"
                                       f"本次 {physics_identity}；{path}")
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
            arrays = {name: stored[name] for name in stored.files}
        solved = _Reader(arrays).value(json.loads(arrays[_TREE].tobytes()))
    except (KeyError, TypeError, ValueError, OSError, BadZipFile) as exc:
        raise RoomPrepFileError(path, f"內容還原不了：{exc}") from exc
    if not isinstance(solved, (PlanSolved, BoxSolved)):
        raise RoomPrepFileError(path, "內容不是房間預備")
    return RoomPreparation(str(header["room_key"]), solved)
