"""固定薄層房間的幾何離散（#2208 第 2.1 塊）：``SlabRoomInput.v1`` 切成一張相合的四面體網格，標好每塊薄層與每片邊界屬於哪一片設計面片。

骨架，限公開合成小房各向同性範例，待波 2 A1／A2 擴充與 3 級審查。這一版只收：六面外框牆的長方形房（牆可以分區）、
恰好一片設計面片有切面、那一片恰好兩層（靠牆的空腔與朝房間的多孔棉，切面就是真的厚度）。其餘一律明講不支援，不改走別的算法。

網格跟正式 04 同一支切網格程式、同一份設定，所以同一間房切出來的節點與四面體逐位相同。這一支只有幾何，不碰材料、矩陣與求解；
把網格組成固定矩陣的是 :mod:`aosr.physics.direct_api`。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aosr.geometry.patch_keys import CornerWall, PatchKey, SlabPatch, SlabRoomInput
from aosr.geometry.room_shell_mesh import (
    ShellMesh, covered_layer, generate_lined_room_mesh, lining_space, points_in_linings, points_off_air,
)

# 這一版那一片薄層恰好幾層：靠牆的空腔、朝房間的棉。
SUPPORTED_SLAB_LAYERS = 2


class UnsupportedSlabRoom(ValueError):
    """這一版直解還不會切的房間；訊息講是哪一樣。"""


@dataclass(frozen=True, eq=False)
class SlabRegion:
    """一塊薄層：哪一片設計面片、由牆往房間數第幾層（0 起算）、離牆多深到多深（公尺）、佔哪些四面體。"""

    key: PatchKey
    index: int
    start_m: float
    end_m: float
    tetrahedra: NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class SlabRoomMesh:
    """切好的房間。

    ``mesh`` 的邊界圖層名是原牆圖層；角落那幾片前面蓋著薄層的叫「原圖層@薄層的圖層」。``boundary`` 逐圖層寫它屬於哪一片
    設計面片（蓋住的那幾片仍屬原牆），次序同 ``mesh.layer_names``。``regions`` 不含房間空氣。"""

    input_digest: str
    mesh: ShellMesh
    regions: tuple[SlabRegion, ...]
    boundary: tuple[tuple[str, PatchKey], ...]


def _slab_patch(room: SlabRoomInput) -> SlabPatch:
    """這一版收得下的房間裡，有切面的那一片；收不下就講是哪一樣。"""
    if room.fixed_layers or any(isinstance(patch.key[0], CornerWall) for patch in room.patches):
        raise UnsupportedSlabRoom("這一版直解只收長方形房間，還不收斜牆")
    lost = [f"{patch.key[0].wall_name()}.{patch.key[1]}" for patch in room.patches if patch.layer is None]
    if lost:
        raise UnsupportedSlabRoom(f"這一版直解不收整塊落在房間外的分區：{'、'.join(lost)}")
    cut = [patch for patch in room.patches if patch.cuts_m]
    if len(cut) != 1:
        raise UnsupportedSlabRoom(f"這一版直解只收恰好一片貼原牆的薄層，這間房有 {len(cut)} 片")
    if len(cut[0].cuts_m) != SUPPORTED_SLAB_LAYERS:
        raise UnsupportedSlabRoom(f"這一版直解的薄層只收「空腔加多孔棉」{SUPPORTED_SLAB_LAYERS} 層，拿到 {len(cut[0].cuts_m)} 層")
    return cut[0]


def _refuse_points(hits: Mapping[str, str | None]) -> None:
    if hits:
        shown = "、".join(name if layer is None else f"{name}（在 {layer} 的薄層裡）" for name, layer in hits.items())
        raise ValueError(f"喇叭與座位要在房間的空氣裡，這幾個不是：{shown}；請往房間裡移，或換薄一點的材料")


def slab_room_mesh(room: SlabRoomInput) -> SlabRoomMesh:
    """切網格。喇叭與座位切之前照同一份幾何先看一次，切完再用網格核一次。"""
    slab = _slab_patch(room)
    keys = {patch.layer: patch.key for patch in room.patches if patch.layer is not None}
    layer = next(name for name, key in keys.items() if key == slab.key)
    depths, settings = {layer: slab.cuts_m}, room.mesh
    points = {f"{kind} {name}": point.as_tuple()
              for kind, items in (("喇叭", room.sources), ("座位", room.receivers)) for name, point in items}
    space = lining_space(room.shell, depths, weld_m=settings.weld_m)
    _refuse_points(dict(points_in_linings(space, points, tol_m=settings.weld_m)))
    lined = generate_lined_room_mesh(
        room.shell, depths_m=depths, weld_m=settings.weld_m, max_frequency_hz=settings.max_frequency_hz,
        elements_per_wavelength=settings.elements_per_wavelength, sound_speed_m_s=settings.sound_speed_m_s,
        random_seed=settings.random_seed)
    _refuse_points(points_off_air(lined, points))
    regions = []
    for index, domain in enumerate(lined.domains):
        elements = np.flatnonzero(lined.tetrahedron_domain == index).astype(np.int64)
        if not len(elements):
            raise UnsupportedSlabRoom(f"{domain.layer} 第 {domain.index + 1} 層切不出體積")
        regions.append(SlabRegion(keys[domain.layer], domain.index, domain.start_m, domain.end_m, elements))
    if [region.end_m for region in regions] != list(slab.cuts_m):
        raise UnsupportedSlabRoom(f"切出來的薄層 {[region.end_m for region in regions]} 對不上切面 {list(slab.cuts_m)}")
    boundary = tuple((name, keys[covered_layer(name)[0]]) for name in lined.mesh.layer_names)
    missing = [name for name, key in keys.items() if key not in {owner for _, owner in boundary}]
    if missing:
        raise UnsupportedSlabRoom(f"切完之後這幾片牆沒有面積（太窄）：{'、'.join(missing)}")
    return SlabRoomMesh(room.digest(), lined.mesh, tuple(regions), boundary)
