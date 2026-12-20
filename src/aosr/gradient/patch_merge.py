"""載入期合併同材質固定面片（#2024）：顯卡搜尋只在裝置上放合併後的邊界算子，替身檔與格式不動。

替身每一片面片各存一份「階數²」的邊界算子；非長方形分區房常有十幾片固定原牆是同一種材料，
各自一份放上顯卡就佔掉一半以上的常駐記憶體。同一頻率下這幾片的係數 jωρ/Z 相同，
Σ c·B_i = c·Σ B_i，所以載入時先把它們加成一片，求值時只交代表那一片的阻抗（數學等價，只換相加次序）。

只併「整場搜尋都不會換材料」的片：開跑指定的固定面（``fixed_surfaces``，換樣板不碰），
而且保留材料相同、FEM 頻率軸上的雙精度阻抗逐位相同；有設計變數、或准用清單裡會被換樣板的片一律自己一組。
斜牆（固定圖層）的係數在替身裡就有，逐頻逐位相同的幾面才相加，不跟面片跨機制併。
左右對稱鎖定（``ties``）的兩片目標值會一樣，但只交領頭那片的阻抗時梯度會全落在領頭片的變數上，逐分量不等價，不併。

分組只在搜尋載入時（``run.load_problem``）決定一次，起點與所有換樣板候選共用同一份裝置常數；
每個候選建目標時再核一次（:func:`check_patch_groups`），組內任一片的材料變了就拒收，不會靜默算錯。
裝置常數跟建立它的分組與來源替身綁成一包（:class:`MergedDeviceConstants`，審查第 1 輪）：分開傳時份數相同、
組員不同的兩份分組會被當成相符，J 靜默算錯；建目標時逐組核對完整成員、來源替身要是同一個。
"""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.gradient.material_gradient import SurfaceDesign, kept_impedance_rows
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_jax import ReducedConstants, checked_index_groups, merged_reduced_constants, reduced_constants


class PatchGroups(NamedTuple):
    """面片分組與斜牆分組；每組是升冪的原始序號，組照第一片排序，每片恰在一組。"""

    patches: tuple[tuple[int, ...], ...]
    fixed_layers: tuple[tuple[int, ...], ...]

    def representatives(self) -> tuple[int, ...]:
        """每組代表那一片（第一片）的面片序：求值時只交這幾片的阻抗。"""
        return tuple(group[0] for group in self.patches)

    def matrix_count(self) -> int:
        """合併後常駐在裝置上的邊界算子份數（面片組＋斜牆組），自動分批照這個數估。"""
        return len(self.patches) + len(self.fixed_layers)

    def merges(self) -> bool:
        """真的有兩片以上併成一組；全是一片一組時呼叫端照沒合併的原路走。"""
        return any(len(group) > 1 for group in (*self.patches, *self.fixed_layers))


def _constant(design: SurfaceDesign) -> bool:
    """整塊常數材料的片：沒有樣板、沒有變數、有保留材料（保留原牆或固定材料）。"""
    return design.material is None and design.kept_material is not None and not design.variables


def _fixed_layer_groups(model: ReducedModel) -> tuple[tuple[int, ...], ...]:
    columns = np.asarray([model.fixed_coefficients(index) for index in range(len(model.frequencies_hz))],
                         dtype=np.complex128).reshape((len(model.frequencies_hz), len(model.fixed_layers)))
    groups: list[list[int]] = []
    for index in range(len(model.fixed_layers)):
        target = next((group for group in groups if columns[:, group[0]].tobytes() == columns[:, index].tobytes()), None)
        if target is None:
            groups.append([index])
        else:
            target.append(index)
    return tuple(tuple(group) for group in groups)


def patch_groups(designs: Sequence[SurfaceDesign], model: ReducedModel, *, frozen: Collection[str],
                 air: PhysicsConstants, ranges: PorousModelRanges) -> PatchGroups:
    """固定面裡保留材料相同、替身頻率軸上雙精度阻抗逐位相同的片併成一組；其餘一片一組。要在雙精度已開的行程裡呼叫。"""
    rows = kept_impedance_rows(designs, model.frequencies_hz, air=air, ranges=ranges)
    groups: list[list[int]] = []
    for index, design in enumerate(designs):
        row = rows[index]
        target = None
        if design.surface_id in frozen and _constant(design) and row is not None:
            target = next((group for group in groups
                           if designs[group[0]].surface_id in frozen and _constant(designs[group[0]])
                           and designs[group[0]].kept_material == design.kept_material
                           and (first := rows[group[0]]) is not None and first.tobytes() == row.tobytes()), None)
        if target is None:
            groups.append([index])
        else:
            target.append(index)
    return PatchGroups(tuple(tuple(group) for group in groups), _fixed_layer_groups(model))


def search_patch_groups(designs: Sequence[SurfaceDesign], model: ReducedModel, *, frozen: Collection[str],
                        air: PhysicsConstants, ranges: PorousModelRanges) -> PatchGroups | None:
    """:func:`patch_groups`；沒有任何兩片能併時回 None，呼叫端照沒合併的原路走（數字逐位照舊）。"""
    groups = patch_groups(designs, model, frozen=frozen, air=air, ranges=ranges)
    return groups if groups.merges() else None


def check_patch_groups(groups: PatchGroups, designs: Sequence[SurfaceDesign], *, fixed_layer_count: int) -> None:
    """序號照 :func:`~aosr.physics.fem_reduced_jax.checked_index_groups`（整數、非空、升冪、組照第一片排序、每片與每面斜牆
    各恰好一次）；兩片以上的組，每片都是整塊常數材料而且材料相同。不符就拒收。"""
    checked_index_groups(groups.patches, len(designs), "面片合併")
    checked_index_groups(groups.fixed_layers, fixed_layer_count, "斜牆合併")
    for group in groups.patches:
        if len(group) > 1 and not all(_constant(designs[index]) and designs[index].kept_material == designs[group[0]].kept_material
                                      for index in group):
            names = [designs[index].surface_id for index in group]
            raise ValueError(f"面片 {names} 合併成一片，但這一組設計裡它們不全是同一種固定材料；材料變了不能沿用合併的替身常數")


def merged_constants(model: ReducedModel, groups: PatchGroups) -> ReducedConstants:
    """替身常數照分組相加（主機雙精度）；替身本身不動。"""
    return merged_reduced_constants(reduced_constants(model), groups.patches, groups.fixed_layers)


@dataclass(frozen=True, eq=False)
class MergedDeviceConstants:
    """顯卡上合併過的替身常數，跟建立它的分組與來源替身綁成一包；只由 :func:`merged_device_constants` 建。

    ``source`` 是建它的那一份替身物件本身（同一場搜尋的起點與候選共用同一份）；建目標時要是同一個物件、分組逐組相同，
    才准用 ``constants``（:func:`bound_device_constants`）。"""

    constants: ReducedConstants
    groups: PatchGroups
    source: ReducedModel


def merged_device_constants(model: ReducedModel, groups: PatchGroups) -> MergedDeviceConstants:
    """照分組在主機雙精度相加、轉成顯卡單精度，連同分組與來源替身一起回。"""
    from aosr.gradient.gpu import single_precision_constants

    return MergedDeviceConstants(single_precision_constants(merged_constants(model, groups)), groups, model)


def bound_device_constants(device: MergedDeviceConstants, model: ReducedModel, groups: PatchGroups) -> ReducedConstants:
    """這一包是不是這一份替身、這一組分組建的：是才回裝置常數，不然拒收（份數相同、組員不同也拒收）。"""
    if device.source is not model:
        raise ValueError("合併過的裝置常數不是這一份替身建的：換了替身要照它重新合併，不能沿用別份替身的裝置常數")
    if device.groups != groups:
        raise ValueError("合併過的裝置常數是另一組分組合併的（組員不同，即使份數相同）：要用這一組分組重新合併的那一包")
    return device.constants
