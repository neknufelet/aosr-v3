"""替身的有序面片鍵（#561）：牆序固定、同牆區序來自方案，與網格首現順序無關。

斜牆分區（#2026 第二棒）：切角房斜牆的每一區也是設計面片，鍵的第一格是 :class:`CornerWall`（角名），第二格是區代號；
排在六面外框牆之後，角照 ``CORNERS``（前左、前右、後左、後右）、同一角的區照方案的區序。整面斜牆不是設計面片
（照固定材質當固定圖層），所以斜牆鍵一定帶區代號。沒有斜牆分區時鍵與鍵序逐位照舊。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shoebox import Wall
from aosr.physics.fem_helmholtz import FrequencyWallImpedances, Impedance, checked_impedance_rows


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
_Row: TypeAlias = Impedance | None | Sequence[Impedance | None]
FrequencyPatchImpedances: TypeAlias = Mapping[PatchKey, _Row]
FrequencyBoundaryImpedances: TypeAlias = FrequencyWallImpedances | FrequencyPatchImpedances | Mapping[WallPatchKey, _Row]
BoundaryImpedances: TypeAlias = (Mapping[Wall, Impedance | None] | Mapping[PatchKey, Impedance | None]
                                 | Mapping[WallPatchKey, Impedance | None])
ImpedanceRows: TypeAlias = Mapping[PatchKey, tuple[Impedance | None, ...]]

CORNER_WALLS: tuple[CornerWall, ...] = tuple(CornerWall(name) for name in CORNERS)
# 斜牆一列借六面閘門驗時借用的那一面（只取那一面的結果，其他面填剛性、不求值）。
_CARRIER = Wall.X0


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


def patch_values(values: BoundaryImpedances, keys: PatchKeys) -> dict[PatchKey, Impedance | None]:
    """舊六面輸入只適用於六個整面；有面片鍵時必須恰好給齊。"""
    if keys == boundary_patches() and set(values) == set(Wall.all()):
        whole = cast(Mapping[Wall, Impedance | None], values)
        return {(wall, ""): whole[wall] for wall in Wall.all()}
    if set(values) != set(keys):
        raise ValueError("阻抗必須恰好覆蓋面片清單")
    result = cast(Mapping[PatchKey, Impedance | None], values)
    for key in keys:
        if key[1] and result[key] is None:
            raise ValueError("分區面片一定要有材料阻抗，不能給 None")
    return {key: result[key] for key in keys}


def checked_patch_rows(values: FrequencyBoundaryImpedances, axis: tuple[float, ...], keys: PatchKeys) -> ImpedanceRows:
    """借用產品逐頻阻抗閘門，保留原數值型別、拒收分區剛性與不完整材料。"""
    if keys == boundary_patches() and set(values) == set(Wall.all()):
        whole = checked_impedance_rows(cast(FrequencyWallImpedances, values), axis)
        return {(wall, ""): whole[wall] for wall in Wall.all()}
    if set(values) != set(keys):
        raise ValueError("逐頻阻抗必須恰好覆蓋面片清單")
    patches = cast(Mapping[PatchKey, _Row], values)
    result = {}
    for key in keys:
        surface, zone = key
        # 單片借六面閘門驗一列；其餘整面剛性不參與算術。斜牆借 _CARRIER 那一面驗（同一道閘門、只取那一面）。
        wall = surface if isinstance(surface, Wall) else _CARRIER
        row = checked_impedance_rows({w: patches[key] if w == wall else None for w in Wall.all()}, axis)[wall]
        if zone and row[0] is None:
            raise ValueError("分區面片一定要有材料阻抗，不能給 None")
        result[key] = row
    return result
