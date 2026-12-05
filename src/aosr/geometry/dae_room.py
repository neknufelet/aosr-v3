"""讀 SketchUp 匯出的 COLLADA（.dae）成房間殼（老闆 12-05：為什麼不能直接傳 .dae）。

規則跟繪圖說明（SketchUp 五條規則）同一套，不另立：

- 名字叫 ``ROOM`` 的群組放外殼的面；名字以 ``TREAT`` 開頭的群組一個是一塊造型（天雲、側板），要封閉；
  名字以 ``REF`` 開頭的群組整個不讀。群組可以包在別的群組裡（SketchUp 匯出時最外面常常多包一層），照最近的
  那一層名字判斷。
- 每個面的材質名就是材料圖層名（同一個材質名＝網頁上同一列）。沒塗材質的面不帶圖層，匯入檢查會擋下。
- 喇叭與座位是元件，元件名（定義的名字）用 ``SPK_BOOKSHELF``、``SPK_FLOOR``、``SPK_INWALL``、``SEAT_MAIN``、
  ``SEAT`` 開頭；元件原點是聲學中心，綠軸（+Y）是朝向。
- 單位照檔頭（SketchUp 一律存英吋，換成公尺）；上方照檔頭（Y 朝上的換成 Z 朝上）。

SketchUp 的面正反常常沒人管：每一個面照 :func:`aosr.geometry.rhino_room.assemble` 同一條路，相鄰一致、整塊照體積
翻成外殼朝內、造型朝外。讀不了（不是 COLLADA、太大）丟 :class:`DaeRoomError`，訊息是白話。
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from aosr.geometry.rhino_room import Piece, assemble
from aosr.geometry.rhino_surfaces import Polygon, newell_normal
from aosr.geometry.room_shell import SEAT_KINDS, SPEAKER_KINDS, Placement, RoomShell, Solid

_NS = "{http://www.collada.org/2005/11/COLLADASchema}"
SHELL_NAME = "ROOM"
SOLID_PREFIX = "TREAT"
UNREAD_PREFIX = "REF"
MAX_DEPTH = 64          # 群組、元件最多包幾層（正常的房間模型十層以內）
MAX_NODES = 200_000     # 一份檔最多走幾個節點（含元件展開）
Matrix = NDArray[np.float64]


class DaeRoomError(ValueError):
    """整份檔讀不了；訊息是給人看的白話。"""


def _tag(name: str) -> str:
    return f"{_NS}{name}"


def _numbers(text: str | None) -> list[float]:
    return [float(value) for value in (text or "").split()]


def _transform(node: ElementTree.Element) -> Matrix:
    """節點自己的位移、旋轉、縮放、矩陣，照檔案裡的順序乘起來（COLLADA 是由外往內套）。"""
    out = np.eye(4)
    for child in node:
        values = _numbers(child.text)
        step = np.eye(4)
        if child.tag == _tag("matrix") and len(values) == 16:
            step = np.array(values).reshape(4, 4)
        elif child.tag == _tag("translate") and len(values) == 3:
            step[:3, 3] = values
        elif child.tag == _tag("scale") and len(values) == 3:
            step[:3, :3] = np.diag(values)
        elif child.tag == _tag("rotate") and len(values) == 4:
            axis = np.array(values[:3])
            length = float(np.linalg.norm(axis))
            if length > 0.0:
                x, y, z = axis / length
                angle = math.radians(values[3])
                c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
                step[:3, :3] = [[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                                [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                                [t * x * z - s * y, t * y * z + s * x, t * z * z + c]]
        else:
            continue
        out = out @ step
    return out


@dataclass
class _Scene:
    """讀到一半的東西：外殼的面、每一塊造型的面、喇叭、座位、略過與讀不了的說明。"""
    shell: list[tuple[Polygon, str]] = field(default_factory=list)
    solids: dict[str, list[tuple[Polygon, str]]] = field(default_factory=dict)
    speakers: list[Placement] = field(default_factory=list)
    seats: list[Placement] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)


class _Reader:
    def __init__(self, root: ElementTree.Element) -> None:
        self.ids = {element.get("id"): element for element in root.iter() if element.get("id")}
        asset = root.find(_tag("asset"))
        unit = asset.find(_tag("unit")) if asset is not None else None
        metre = float(unit.get("meter", "1")) if unit is not None else 1.0
        if not (math.isfinite(metre) and metre > 0.0):
            raise ValueError("單位不是正數")
        up = asset.findtext(_tag("up_axis"), "Z_UP") if asset is not None else "Z_UP"
        # 換成公尺、Z 朝上：Y 朝上的檔 (x, y, z) → (x, −z, y)。
        swap = np.eye(4)
        if up.strip() == "Y_UP":
            swap[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        self.world = np.diag([metre, metre, metre, 1.0]) @ swap
        self.scene = _Scene()
        self.solid_count = 0  # 走到第幾個 TREAT 群組（同名的各算一塊）
        self.visits = 0  # 走過幾個節點：元件一層包一層、互相參照時不會跑到天荒地老（Fable 審第 3 條）

    def material_names(self, instance: ElementTree.Element) -> dict[str, str]:
        """``instance_geometry`` 裡材質代號 → 材質名（材料圖層）。"""
        names = {}
        for bound in instance.iter(_tag("instance_material")):
            target = self.ids.get((bound.get("target") or "").lstrip("#"))
            name = target.get("name") if target is not None else None
            names[bound.get("symbol") or ""] = name or (bound.get("target") or "").lstrip("#").removesuffix("-id")
        return names

    def polygons(self, geometry: ElementTree.Element, matrix: Matrix,
                 materials: dict[str, str]) -> list[tuple[Polygon, str]]:
        """一個 geometry 的每一個面（三角形、多邊形）換到房間座標，帶它的材質名。"""
        mesh = geometry.find(_tag("mesh"))
        if mesh is None:
            return []
        out: list[tuple[Polygon, str]] = []
        for primitive in mesh:
            kind = primitive.tag.removeprefix(_NS)
            if kind not in ("triangles", "polylist", "polygons"):
                continue
            inputs = primitive.findall(_tag("input"))
            offsets = [int(item.get("offset", "0")) for item in inputs]
            if any(value < 0 for value in offsets):
                raise ValueError("負的 offset")
            stride = max(offsets, default=0) + 1
            vertex = next((item for item in inputs if item.get("semantic") == "VERTEX"), None)
            if vertex is None:
                continue
            positions = self.positions(vertex.get("source", ""), matrix)
            offset = int(vertex.get("offset", "0"))
            layer = materials.get(primitive.get("material") or "", "")
            for corners in self.faces(primitive, kind, stride):
                picked = [int(index) for index in corners[offset::stride]]
                if any(index < 0 for index in picked):
                    raise IndexError("負的頂點序號")
                polygon = tuple(positions[index] for index in picked)
                if len(polygon) >= 3:
                    out.append((polygon, layer))
        return out

    def positions(self, source: str, matrix: Matrix) -> list[tuple[float, float, float]]:
        vertices = self.ids.get(source.lstrip("#"))
        position = next((item for item in vertices.findall(_tag("input")) if item.get("semantic") == "POSITION"), None) \
            if vertices is not None else None
        data = self.ids.get((position.get("source") or "").lstrip("#")) if position is not None else None
        array = data.find(_tag("float_array")) if data is not None else None
        values = np.array(_numbers(array.text if array is not None else ""), dtype=np.float64)
        points = values[: len(values) // 3 * 3].reshape(-1, 3)
        moved = (self.world @ matrix @ np.c_[points, np.ones(len(points))].T).T[:, :3]
        return [(float(x), float(y), float(z)) for x, y, z in moved]

    @staticmethod
    def faces(primitive: ElementTree.Element, kind: str, stride: int) -> list[list[float]]:
        if kind == "polygons":
            return [_numbers(item.text) for item in primitive.findall(_tag("p"))]
        indices = _numbers(primitive.findtext(_tag("p")))
        sizes = [3] * (len(indices) // (3 * stride)) if kind == "triangles" else \
            [int(size) for size in _numbers(primitive.findtext(_tag("vcount")))]
        out, at = [], 0
        for size in sizes:
            out.append(indices[at: at + size * stride])
            at += size * stride
        return out

    def walk(self, node: ElementTree.Element, matrix: Matrix, role: str | None, label: str, depth: int = 0) -> None:
        """往下走一個節點：照最近那一層群組的名字決定外殼、造型、不讀；元件照定義的名字當喇叭、座位。"""
        self.visits += 1
        if depth > MAX_DEPTH or self.visits > MAX_NODES:
            raise DaeRoomError("這份 .dae 的群組、元件一層包一層太多（或互相包住），請在 SketchUp 炸開多餘的巢狀後重新匯出")
        name = node.get("name") or node.get("id") or ""
        if name == SHELL_NAME:
            role, label = "shell", name
        elif name.startswith(SOLID_PREFIX):
            # 同名的兩塊（SketchUp 複製一份群組名字不變）各算一塊，不併成一塊（Fable 審）。
            self.solid_count += 1
            role, label = "solid", f"{name}\x00{self.solid_count}"
        elif name.startswith(UNREAD_PREFIX):
            return
        matrix = matrix @ _transform(node)
        for instance in node.findall(_tag("instance_geometry")):
            geometry = self.ids.get((instance.get("url") or "").lstrip("#"))
            if geometry is None:
                continue
            found = self.polygons(geometry, matrix, self.material_names(instance))
            if role == "shell":
                self.scene.shell.extend(found)
            elif role == "solid":
                self.scene.solids.setdefault(label, []).extend(found)
            elif found:
                self.scene.skipped.append(f"不在 ROOM／TREAT 群組裡的面（{name or '沒有名字的群組'}）")
        for instance in node.findall(_tag("instance_node")):
            target = self.ids.get((instance.get("url") or "").lstrip("#"))
            if target is not None:
                self.component(target, matrix, role, label, depth + 1)
        for child in node.findall(_tag("node")):
            self.walk(child, matrix, role, label, depth + 1)

    def component(self, definition: ElementTree.Element, matrix: Matrix, role: str | None, label: str, depth: int) -> None:
        name = definition.get("name") or definition.get("id") or ""
        for kinds, into in ((SPEAKER_KINDS, self.scene.speakers), (SEAT_KINDS, self.scene.seats)):
            kind = next((k for k in kinds if name == k or name.startswith(f"{k}_")), None)
            if kind is not None:
                placed = self.world @ matrix
                origin = placed[:3, 3]
                # 綠軸換到房間座標；單位換算（英吋 → 公尺）也縮了它的長度，量回一單位長（只要方向）。
                axis = placed[:3, 1]
                length = float(np.linalg.norm(axis))
                facing = axis / length if length > 0.0 else axis
                into.append(Placement(kind, (float(origin[0]), float(origin[1]), float(origin[2])),
                                      (float(facing[0]), float(facing[1]), float(facing[2]))))
                return
        if name.startswith(("SPK", "SEAT")):
            self.scene.unreadable.append(f"認不出種類的元件「{name}」（元件名要用 "
                                         f"{'、'.join((*SPEAKER_KINDS, *SEAT_KINDS))} 開頭）")
            return
        self.walk(definition, matrix, role, label, depth)


def read_dae_room(path: Path, max_file_bytes: int, weld_m: float) -> RoomShell:
    """讀一份 SketchUp 匯出的 .dae；讀不了的東西記進 ``skipped`` 或擋下來的說明裡。"""
    try:
        size = path.stat().st_size
        if size > max_file_bytes:
            raise DaeRoomError(f"檔案 {size / 1e6:.1f} MB，超過上限 {max_file_bytes / 1e6:.0f} MB")
        root = ElementTree.parse(path).getroot()
    except OSError as exc:
        raise DaeRoomError(f"讀不到檔案 {path.name}，請重新匯出後再試一次") from exc
    except ElementTree.ParseError as exc:
        raise DaeRoomError("讀不出這份檔，請確認是 SketchUp 匯出的 COLLADA（.dae）檔") from exc
    if root.tag != _tag("COLLADA"):
        raise DaeRoomError("讀不出這份檔，請確認是 SketchUp 匯出的 COLLADA（.dae）檔")
    try:
        reader = _Reader(root)
    except ValueError as exc:
        raise DaeRoomError("這份 .dae 的檔頭單位讀不出來，請在 SketchUp 重新匯出") from exc
    scene_link = root.find(f"{_tag('scene')}/{_tag('instance_visual_scene')}")
    scene = reader.ids.get((scene_link.get("url") or "").lstrip("#")) if scene_link is not None else None
    if scene is None:
        raise DaeRoomError("這份 .dae 裡沒有場景，請在 SketchUp 重新匯出")
    try:
        for node in scene.findall(_tag("node")):
            reader.walk(node, np.eye(4), None, "")
    except (ValueError, IndexError, KeyError, RecursionError, ArithmeticError) as exc:
        if isinstance(exc, DaeRoomError):
            raise
        # 數字欄寫壞、面指到不存在的頂點：整份讀不了，講白話（不把英文原文接進句子）。
        raise DaeRoomError("這份 .dae 裡的面資料壞了（數字讀不出來或指到不存在的點），請在 SketchUp 重新匯出") from exc
    found = reader.scene
    shell = assemble(_pieces(found.shell), True, weld_m)
    solids = tuple(Solid(label.split("\x00")[0], assemble(_pieces(faces), False, weld_m)) for label, faces in found.solids.items())
    return RoomShell("m", shell, solids, tuple(found.speakers), tuple(found.seats),
                     tuple(dict.fromkeys(found.skipped)), tuple(found.unreadable))


def _pieces(faces: list[tuple[Polygon, str]]) -> list[Piece]:
    """照材質分成幾份（多邊形照它自己繞的方向；零面積的面不收）。
    同一個面出現兩次（SketchUp 勾了「匯出雙面」，正反各一份）只留一份，有塗材質的那一份優先（Fable 審第 2 條）：
    不然外殼每條邊接四個面、檢查說「沒有封起來」，看不出是匯出選項的事。"""
    kept: dict[frozenset[tuple[float, ...]], tuple[Polygon, str]] = {}
    for polygon, layer in faces:
        if not any(abs(value) > 0.0 for value in newell_normal(polygon)):
            continue
        key = frozenset(tuple(round(value, 6) for value in point) for point in polygon)
        if key not in kept or (layer and not kept[key][1]):
            kept[key] = (polygon, layer)
    layers = sorted({layer for _, layer in kept.values()})
    return [((), tuple(polygon for polygon, own in kept.values() if own == layer), layer) for layer in layers]
