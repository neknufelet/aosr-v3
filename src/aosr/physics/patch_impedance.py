"""面片阻抗的型別與檢核（#2208 K1，從 ``fem_reduced_boundary`` 抽出來）：照面片鍵給阻抗，恰好給齊、分區一定有材料。

逐頻那一支借第二階段同一道阻抗閘門（:func:`~aosr.physics.fem_helmholtz.checked_impedance_rows`）。不碰降階與替身。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias, cast

from aosr.geometry.patch_keys import PatchKey, PatchKeys, WallPatchKey, boundary_patches
from aosr.geometry.shoebox import Wall
from aosr.physics.fem_helmholtz import FrequencyWallImpedances, Impedance, checked_impedance_rows

_Row: TypeAlias = Impedance | None | Sequence[Impedance | None]
FrequencyPatchImpedances: TypeAlias = Mapping[PatchKey, _Row]
FrequencyBoundaryImpedances: TypeAlias = FrequencyWallImpedances | FrequencyPatchImpedances | Mapping[WallPatchKey, _Row]
BoundaryImpedances: TypeAlias = (Mapping[Wall, Impedance | None] | Mapping[PatchKey, Impedance | None]
                                 | Mapping[WallPatchKey, Impedance | None])
ImpedanceRows: TypeAlias = Mapping[PatchKey, tuple[Impedance | None, ...]]
# 斜牆一列借六面閘門驗時借用的那一面（只取那一面的結果，其他面填剛性、不求值）。
_CARRIER = Wall.X0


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
