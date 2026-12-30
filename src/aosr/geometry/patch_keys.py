"""面片鍵的唯一正本（#2208 K1）：斜牆角名、面片鍵與順序、分區名單的純檢核。只做幾何，不碰阻抗、求解與替身。

牆序固定、同牆區序來自方案，與網格首現順序無關（#561）。斜牆分區（#2026 第二棒）：切角房斜牆的每一區也是設計面片，
鍵的第一格是 :class:`CornerWall`（角名），第二格是區代號；排在六面外框牆之後，角照 ``CORNERS``（前左、前右、後左、後右）、
同一角的區照方案的區序。整面斜牆不是設計面片（照固定材質當固定圖層），所以斜牆鍵一定帶區代號。沒有斜牆分區時鍵與鍵序逐位照舊。

面片代號（「牆名@區代號」）的寫法也只住這裡。檔尾的 :class:`SlabRoomInput` 是「輸入與幾何 → 幾何離散」那一道交接的資料（第三階段直解）：房間殼、面片、切面、座標、頻率軸
與網格設定，建好就不能改。外層翻譯用 :func:`slab_room_input` 造，下游只收這個型別。
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Final, TypeAlias

from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.plan_zones import plan_wall_of, zone_of
from aosr.geometry.room_shell import RoomShell, Vec3
from aosr.geometry.shoebox import Point, Wall


@dataclass(frozen=True)
class CornerWall:
    """面片鍵第一格的斜牆（角名只收 ``CORNERS``）；``wall_name`` 跟外框牆同名同用（存檔、面片代號都寫角名）。"""

    name: str

    def __post_init__(self) -> None:
        if self.name not in CORNERS:
            raise ValueError(f"不認識的斜牆角名 {self.name!r}")

    def wall_name(self) -> str:
        return self.name


PatchSurface: TypeAlias = Wall | CornerWall
PatchKey: TypeAlias = tuple[PatchSurface, str]
PatchKeys: TypeAlias = tuple[PatchKey, ...]
# 只有外框牆的鍵（舊呼叫端與考卷用的寫法）；Mapping 的鍵型別不變（invariant），所以收阻抗的型別另外列它一格。
WallPatchKey: TypeAlias = tuple[Wall, str]
CORNER_WALLS: tuple[CornerWall, ...] = tuple(CornerWall(name) for name in CORNERS)


def surface_of(name: str) -> PatchSurface | None:
    """牆名或角名 → 面片鍵第一格；都不是回 None。"""
    found = next((wall for wall in Wall.all() if wall.wall_name() == name), None)
    return found if found is not None else CornerWall(name) if name in CORNERS else None


def boundary_patches(zones: Mapping[Wall, Sequence[str]] | None = None,
                     corner_zones: Mapping[str, Sequence[str]] | None = None) -> PatchKeys:
    """整面鍵為 (Wall, "")；分區鍵為 (Wall, 區代號)，依呼叫端（方案）列出的區序；斜牆分區鍵 (CornerWall, 區代號) 接在後面。"""
    zones = {} if zones is None else zones
    corners = {} if corner_zones is None else corner_zones
    if set(zones) - set(Wall.all()):
        raise ValueError("面片含未知牆面")
    if set(corners) - set(CORNERS):
        raise ValueError("面片含未知斜牆")
    for names in (*zones.values(), *corners.values()):
        if not names or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("分區面片代號必須非空且同面唯一")
    frame = tuple((wall, name) for wall in Wall.all() for name in zones.get(wall, ("",)))
    return frame + tuple((corner, name) for corner in CORNER_WALLS for name in corners.get(corner.name, ()))


def checked_patch_keys(keys: PatchKeys) -> PatchKeys:
    """六面皆覆蓋、不混整面與分區、無重複，並且牆序正確；區序保留。斜牆分區鍵只准接在六面之後、照角序。"""
    zones: dict[Wall, list[str]] = {}
    corners: dict[str, list[str]] = {}
    for surface, name in keys:
        if isinstance(surface, CornerWall):
            corners.setdefault(surface.name, []).append(name)
        elif name:
            zones.setdefault(surface, []).append(name)
    if keys != boundary_patches(zones, corners):
        # 斜牆分區鍵要接在六面之後、照角序；錯誤句照舊（既有考卷照這一句核）。
        raise ValueError("面片清單必須照牆序完整覆蓋，整面與分區不得混用")
    return keys


def wall_patch_keys(keys: PatchKeys) -> tuple[WallPatchKey, ...]:
    """只有外框牆的面片清單（長方體那一路）；帶斜牆鍵就停——長方體沒有斜牆。"""
    found = []
    for surface, name in keys:
        if not isinstance(surface, Wall):
            raise ValueError(f"長方體的面片清單不收斜牆：{surface.wall_name()} {name!r}")
        found.append((surface, name))
    return tuple(found)


# ── 面片代號 ──
# 搜尋、帳本與網頁用的寫法：外框牆「牆名」、分區「牆名@區代號」、斜牆分區「角名@區代號」。@ 不在區代號字集，
# 也不占變數的點或命令列的等號。整面斜牆不是設計面片，沒有面片代號。

BoundaryKey: TypeAlias = Wall | PatchKey
# 只有外框牆的鍵（長方體與舊呼叫端的寫法）；Mapping 的鍵型別不變（invariant），收材料表的型別另外列它一格。
WallBoundaryKey: TypeAlias = Wall | WallPatchKey


def surface_id(key: BoundaryKey) -> str:
    wall, zone = key if isinstance(key, tuple) else (key, "")
    return wall.wall_name() + ("@" + zone if zone else "")


def patch_key(name: str) -> PatchKey:
    """面片代號 → 面片鍵：外框牆「牆名」或「牆名@區代號」、斜牆分區「角名@區代號」（整面斜牆不是設計面片，不收）。"""
    wall, separator, zone = name.partition("@")
    found = surface_of(wall)
    if (found is None or (separator and (not zone or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in zone)))
            or (isinstance(found, CornerWall) and not zone)):
        raise ValueError(f"面片代號不認識：{name!r}")
    return found, zone


def is_corner_surface(name: str) -> bool:
    """面片代號是不是斜牆分區（「角名@區代號」）。"""
    return isinstance(surface_of(name.partition("@")[0]), CornerWall)


def surface_ids(keys: PatchKeys) -> tuple[str, ...]:
    return tuple(surface_id(key) for key in keys)


def design_patch_keys(names: Sequence[str]) -> PatchKeys:
    return checked_patch_keys(tuple(patch_key(name) for name in names))


def named_materials[K: BoundaryKey, V](materials: Mapping[K, V]) -> dict[str, V]:
    return {surface_id(key): value for key, value in materials.items()}


def material_keys[K: BoundaryKey, V](materials: Mapping[K, V]) -> PatchKeys:
    names = named_materials(materials)
    if all(isinstance(key, Wall) for key in materials):
        return boundary_patches()
    # 方案建立的字典已照 boundary_patches 排好；不要排序抹掉區序。
    return design_patch_keys(tuple(names))


def partition_identity(keys: PatchKeys) -> tuple[tuple[str, str], ...]:
    return tuple((w.wall_name(), z) for w, z in keys) if keys != boundary_patches() else ()


# ── 輸入與幾何 → 幾何離散的交接（SlabRoomInput.v1）──────────────────────────

SLAB_ROOM_INPUT_VERSION: Final = "SlabRoomInput.v1"
LENGTH_UNIT: Final = "m"
FREQUENCY_UNIT: Final = "Hz"
NamedPoints: TypeAlias = tuple[tuple[str, Point], ...]


@dataclass(frozen=True)
class SlabPatch:
    """一片設計面片：鍵、房間殼裡的圖層、是不是分區、朝房內的單位法向，與這一片從牆面往房內量的切面和深度上限（公尺）。

    ``layer`` 與 ``normal`` 是 None：那一區整塊落在切角外面，殼裡沒有它（鍵照留，順序才對得上係數）。
    切面只核「遞增、大於 0、不超過上限」；要切在哪裡由網格那一支決定，這裡不管。
    """

    key: PatchKey
    layer: str | None
    zoned: bool
    normal: Vec3 | None
    cuts_m: tuple[float, ...]
    depth_limit_m: float


@dataclass(frozen=True)
class SlabMeshSettings:
    """切網格要的設定；數值由呼叫端從各自的設定檔拿來，這裡不放預設。"""

    max_frequency_hz: float
    elements_per_wavelength: int
    sound_speed_m_s: float
    random_seed: int
    weld_m: float

    def __post_init__(self) -> None:
        for name, value in (("頻率上限", self.max_frequency_hz), ("每波長格數", self.elements_per_wavelength),
                            ("聲速", self.sound_speed_m_s), ("焊接距離", self.weld_m)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"網格設定的{name}必須是有限正數，拿到 {value!r}")


@dataclass(frozen=True)
class SlabRoomInput:
    """直解一間房的全部幾何輸入；建構時全部核過，之後不能改。長度一律公尺、頻率一律 Hz，兩個單位都要寫明。

    牆、分區、順序與法向拿房間殼自己的圖層當獨立參照重推一次、逐項精確比：交換兩區、同樣片數但鍵寫錯、面片接錯牆都拒收。
    ``fixed_layers`` 是殼裡不當設計面片的斜牆圖層（照固定材質算），照殼的次序列齊。只收平面描出來的凸殼、不收房內造型。
    """

    version: str
    source_version: str
    length_unit: str
    frequency_unit: str
    shell: RoomShell
    patches: tuple[SlabPatch, ...]
    fixed_layers: tuple[str, ...]
    sources: NamedPoints
    receivers: NamedPoints
    frequencies_hz: tuple[float, ...]
    mesh: SlabMeshSettings

    def __post_init__(self) -> None:
        if self.version != SLAB_ROOM_INPUT_VERSION:
            raise ValueError(f"只收 {SLAB_ROOM_INPUT_VERSION}，拿到 {self.version!r}")
        if not self.source_version.strip():
            raise ValueError("來源版本不能是空的")
        if (self.length_unit, self.shell.units, self.frequency_unit) != (LENGTH_UNIT, LENGTH_UNIT, FREQUENCY_UNIT):
            raise ValueError(f"長度只收 {LENGTH_UNIT}、頻率只收 {FREQUENCY_UNIT}：拿到 {self.length_unit!r}、"
                             f"房間殼 {self.shell.units!r}、{self.frequency_unit!r}")
        _canonical(self, "SlabRoomInput")
        if self.shell.solids or self.shell.unreadable:
            raise ValueError("這一版只收平面描出來的房間殼，不收房內造型或讀不了的東西")
        _check_patches(self)
        _check_depths(self)
        _check_points("喇叭", self.sources, self.shell)
        _check_points("座位", self.receivers, self.shell)
        axis = self.frequencies_hz
        if not axis or axis[0] <= 0.0 or any(low >= high for low, high in zip(axis, axis[1:])):
            raise ValueError("頻率軸必須非空、大於 0 且嚴格遞增")
        if axis[-1] > self.mesh.max_frequency_hz:
            raise ValueError(f"頻率軸到 {axis[-1]!r} Hz，超過網格的頻率上限 {self.mesh.max_frequency_hz!r} Hz")

    def patch_keys(self) -> PatchKeys:
        return tuple(patch.key for patch in self.patches)

    def digest(self) -> str:
        """整份輸入的 SHA-256：正規 JSON、數字一律寫 hex；欄位、順序、單位、版本任何一處不同就不同。"""
        text = json.dumps(_canonical(self, "SlabRoomInput"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def slab_room_input(
    shell: RoomShell, *, source_version: str, keys: PatchKeys, slabs: Mapping[PatchKey, tuple[Sequence[float], float]],
    sources: Mapping[str, Point], receivers: Mapping[str, Point], frequencies_hz: Sequence[float], mesh: SlabMeshSettings,
    length_unit: str, frequency_unit: str,
) -> SlabRoomInput:
    """外層翻譯的入口：面片照方案的 ``keys``，圖層與法向從房間殼推；``slabs`` 每一片給（切面, 深度上限），要恰好給齊。"""
    if set(slabs) != set(keys):
        raise ValueError("切面必須恰好覆蓋面片清單")
    table, normals = _shell_patches(shell)
    patches = []
    for key in keys:
        layer = table.get(key)
        cuts, limit = slabs[key]
        patches.append(SlabPatch(key, layer, bool(key[1]), None if layer is None else normals[layer], tuple(cuts), limit))
    claimed = {patch.layer for patch in patches}
    return SlabRoomInput(
        version=SLAB_ROOM_INPUT_VERSION, source_version=source_version, length_unit=length_unit, frequency_unit=frequency_unit,
        shell=shell, patches=tuple(patches), fixed_layers=tuple(name for name in normals if name not in claimed),
        sources=tuple(sources.items()), receivers=tuple(receivers.items()), frequencies_hz=tuple(frequencies_hz), mesh=mesh)


def _canonical(value: object, where: str) -> object:
    """核「全部是不可變的有限值」，順便轉成算摘要用的寫法（數字一律 hex，−0 併到 0）。"""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"{where} 有不是有限數的值：{value!r}")
        return (float(value) + 0.0).hex()
    if isinstance(value, Wall):
        return value.wall_name()
    if isinstance(value, tuple):
        return [_canonical(item, where) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _canonical(getattr(value, item.name), f"{where}.{item.name}") for item in fields(value)}
    raise ValueError(f"{where} 只收不可變的值，拿到 {type(value).__name__}")


def _dot(left: Vec3, right: Vec3) -> float:
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def _minus(left: Vec3, right: Vec3) -> Vec3:
    return (left[0] - right[0], left[1] - right[1], left[2] - right[2])


def _unit_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    u, v = _minus(b, a), _minus(c, a)
    cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    length = math.sqrt(_dot(cross, cross))
    if length == 0.0:
        raise ValueError("房間殼有面積是零的三角形")
    return (cross[0] / length, cross[1] / length, cross[2] / length)


def _toward(wall: Wall, normal: Vec3) -> float:
    """法向朝這面外框牆內側的分量。"""
    return normal[wall.axis()] if wall.kind() == "zero" else -normal[wall.axis()]


def _shell_patches(shell: RoomShell) -> tuple[dict[PatchKey, str], dict[str, Vec3]]:
    """房間殼自己講的面片：鍵 → 圖層，與圖層 → 法向，都照圖層在殼裡第一次出現的次序。

    斜牆看圖層名（角名）；其餘看法向最朝哪一面外框牆的內側（圖層名是平面牆名，前牆是外框哪一面要靠法向認）。
    整面斜牆不是設計面片，不進鍵表。
    """
    normals: dict[str, Vec3] = {}
    for triangle in shell.shell:
        normal = _unit_normal(triangle.a, triangle.b, triangle.c)
        if _dot(normals.setdefault(triangle.layer, normal), normal) <= 0.0:
            raise ValueError(f"圖層 {triangle.layer} 的三角形朝向不一致")
    table: dict[PatchKey, str] = {}
    for layer, normal in normals.items():
        name, zone = plan_wall_of(layer), zone_of(layer) or ""
        if name in CORNERS and not zone:
            continue
        surface = CornerWall(name) if name in CORNERS else max(Wall.all(), key=lambda wall: _toward(wall, normal))
        if (surface, zone) in table:
            raise ValueError(f"圖層 {table[surface, zone]} 與 {layer} 對到同一片 {surface.wall_name()} {zone!r}")
        table[surface, zone] = layer
    return table, normals


def shell_patch_keys(shell: RoomShell) -> frozenset[PatchKey]:
    """房間殼裡真的有牆面的面片。方案寫了、這裡卻沒有的，是整塊落在切角外，或窄到併進隔壁的分區。"""
    return frozenset(_shell_patches(shell)[0])


def _check_patches(room: SlabRoomInput) -> None:
    """面片的鍵、次序、圖層、分區標記與法向，逐片跟房間殼重推的那一份比。"""
    keys = checked_patch_keys(room.patch_keys())
    table, normals = _shell_patches(room.shell)
    for patch in room.patches:
        (surface, zone), layer = patch.key, table.get(patch.key)
        shown = f"面片 {surface.wall_name()} {zone!r}"
        if layer is None and (not zone or isinstance(surface, CornerWall)):
            raise ValueError(f"{shown} 在房間殼裡沒有圖層")
        if (patch.layer, patch.zoned, patch.normal) != (layer, bool(zone), None if layer is None else normals[layer]):
            raise ValueError(f"{shown} 的圖層、分區標記或法向跟房間殼對不上：殼裡是 {layer!r}")
    for surface in {key[0] for key in keys}:
        listed = [key for key in keys if key[0] == surface and key in table]
        if listed != [key for key in table if key[0] == surface and key in keys]:
            raise ValueError(f"{surface.wall_name()} 的分區順序跟房間殼不同：{[zone for _, zone in listed]}")
    rest = tuple(layer for layer in normals if layer not in {patch.layer for patch in room.patches})
    if any(plan_wall_of(layer) not in CORNERS for layer in rest):
        raise ValueError(f"房間殼有圖層沒有對到面片：{[layer for layer in rest if plan_wall_of(layer) not in CORNERS]}")
    if room.fixed_layers != rest:
        raise ValueError(f"固定圖層要照殼的次序列齊 {rest}，拿到 {room.fixed_layers}")


def _check_depths(room: SlabRoomInput) -> None:
    """切面遞增、不超過上限；上限要比房間沿那一片法向的深度淺（把毫米當公尺填就會撞到這一條）。"""
    corners = [corner for triangle in room.shell.shell for corner in (triangle.a, triangle.b, triangle.c)]
    planes = {triangle.layer: triangle.a for triangle in room.shell.shell}
    for patch in room.patches:
        shown = f"面片 {patch.key[0].wall_name()} {patch.key[1]!r}"
        cuts, limit = patch.cuts_m, patch.depth_limit_m
        if limit < 0.0 or any(low >= high for low, high in zip((0.0, *cuts), cuts)) or (cuts and cuts[-1] > limit):
            raise ValueError(f"{shown} 的切面要大於 0、嚴格遞增、不超過深度上限 {limit!r} m：{cuts}")
        if patch.layer is None or patch.normal is None:
            if cuts or limit:
                raise ValueError(f"{shown} 不在房間殼裡，不能有切面或深度上限")
            continue
        plane, normal = planes[patch.layer], patch.normal
        depth = max(_dot(_minus(corner, plane), normal) for corner in corners)
        if limit >= depth:
            raise ValueError(f"{shown} 的深度上限 {limit!r} m 超過房間那個方向的深度 {depth:g} m；單位要用公尺")


def _check_points(what: str, points: NamedPoints, shell: RoomShell) -> None:
    """名字不空不重複，每一點都在凸殼內（在每一個面朝房內的那一側）。"""
    names = [name for name, _ in points]
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError(f"{what}的名字必須非空且不重複")
    for name, point in points:
        for triangle in shell.shell:
            if _dot(_minus(point.as_tuple(), triangle.a), _unit_normal(triangle.a, triangle.b, triangle.c)) <= 0.0:
                raise ValueError(f"{what} {name} 在 {point.as_tuple()}，不在房間裡（{triangle.layer} 那一面之外）；單位要用公尺")


# ---- 座標的逐位寫法 ----

PointHex = tuple[str, str, str]


def points_hex(points: Mapping[str, Point]) -> dict[str, PointHex]:
    """名字 → 三個座標的 ``float.hex()``（逐位，不經十進位）。"""
    return {name: (float(point.x).hex(), float(point.y).hex(), float(point.z).hex()) for name, point in points.items()}
