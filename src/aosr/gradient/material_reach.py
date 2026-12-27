"""一份方案裡直接求解搜得到什麼：哪一片可調、有哪幾種規格、從哪一種開始；收不下的講是哪一樣（#2208 M1）。

骨架，限公開合成小房各向同性範例，待波 2 B3 擴充與 3 級審查。這一版只收長方形、沒有家具的方案，而且恰好一區貼著
「多孔棉（Komatsu 小松模型）＋空腔」、背後是固定阻抗的原牆；厚度與空腔照方案釘死，只有棉的流阻率會動。
收不下的方案一律丟 :class:`UnsupportedDirectScheme`，不改走別的算法。

網頁行程在預覽時就叫這一支，所以**不准載入 JAX**，也不切網格、不求解。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Final, NamedTuple

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.geometry.patch_keys import BoundaryKey, PatchKey, named_materials, surface_id
from aosr.materials.construction_models import AirLayer, MountedOnWall, PorousLayer, SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.materials.slab_support import UnsupportedSlabMaterial, check_surface, slab_layers
from aosr.reporting.scheme import Scheme
from aosr.reporting.scheme_coordinates import PairInputs, scheme_patch_keys, scheme_points, wall_materials_from_inputs
from aosr.reporting.validation import checked_scheme_inputs

# 骨架的那一種可調材料：棉的三個流阻率規格（Pa·s/m²）與起步用的那一個，公開合成範例用的數字，不是產品材料庫。
# 起步取中間：分數在中間凸起、兩頭都是低點，從頭或尾起步都只會停在原地。
WOOL_SPECS: Final = (8000.0, 12000.0, 16000.0)
START_SPEC: Final = 12000.0
# 這一種材料與它唯一一種構造在搜尋設定、帳本與網頁計畫裡的代號。
SKELETON_FAMILY: Final = "skeleton_wool"
SKELETON_PRESET: Final = "skeleton_wool_on_wall"


class UnsupportedDirectScheme(ValueError):
    """這一版直接求解還不會算的方案；訊息講是哪一樣。``surface`` 是出在哪一片（面片代號），畫面自己換成牆名。"""

    def __init__(self, text: str, surface: str | None = None) -> None:
        super().__init__(text if surface is None else f"{surface}：{text}")
        self.text, self.surface = text, surface


class SearchRoom(NamedTuple):
    """方案裡直解要的東西：恰好一片可調的薄層，其餘每一片照方案的材料。``kept`` 是每一片背後的原牆。"""

    scheme: Scheme
    names: dict[PatchKey, str]
    searched: PatchKey
    slab: MountedOnWall
    scattering: MaterialScattering | None
    kept: dict[BoundaryKey, SurfaceMaterial]

    @property
    def searched_name(self) -> str:
        return self.names[self.searched]

    @property
    def cuts_m(self) -> tuple[float, float]:
        """薄層每一層離牆的深度（由牆往房間：先空腔、再棉）。"""
        wool, gap = wool_and_gap(self.slab)
        return gap.thickness_m, gap.thickness_m + wool.thickness_m


def wool_and_gap(slab: MountedOnWall) -> tuple[PorousLayer, AirLayer]:
    """這一版收的兩層；不是「棉＋空腔」貼在固定阻抗的原牆上就丟錯。"""
    return slab_layers(slab)[:2]


def _refused_parts(scheme: Scheme) -> list[str]:
    """方案裡這一版不收的部分。"""
    given = (("非長方形的平面", scheme.scene.plan), ("家具", scheme.furniture), ("側反射板", scheme.side_panels), ("喇叭朝向與箱體設定", scheme.speaker_setup))
    return [name for name, value in given if value]


def _check_slab(slab: MountedOnWall) -> None:
    """貼牆的那一塊這一版收不收；收不下就丟，講是哪一樣。"""
    wool, _ = wool_and_gap(slab)
    if wool.flow_resistivity_pa_s_m2 not in WOOL_SPECS:
        raise UnsupportedDirectScheme(f"棉的流阻率只收 {'、'.join(f'{value:g}' for value in WOOL_SPECS)} Pa·s/m²")


def _check_material(name: str, material: SurfaceMaterial) -> None:
    """這一片的材料會不會算；不會就點名是哪一片、哪一樣。"""
    try:
        if isinstance(material, MountedOnWall):
            _check_slab(material)
        else:
            check_surface(material)
    except (UnsupportedSlabMaterial, UnsupportedDirectScheme) as error:
        raise UnsupportedDirectScheme(f"這一片的材料這一版還不收（{error}）", surface=name) from error


def search_room(scheme: Scheme, materials: Mapping[BoundaryKey, SurfaceMaterial]) -> SearchRoom:
    """方案與它每一片的材料 → 直解要的房間；收不下就講是哪一樣。"""
    if refused := _refused_parts(scheme):
        raise UnsupportedDirectScheme(f"這一版直接求解還不收：{'、'.join(refused)}")
    keys = scheme_patch_keys(scheme)
    by_name = named_materials(materials)
    names = {key: surface_id(key) for key in keys}
    mounted = [key for key in keys if isinstance(by_name[names[key]], MountedOnWall)]
    if len(mounted) != 1:
        raise UnsupportedDirectScheme(f"這一版直接求解只收恰好一區貼在原牆上的材料，這份方案有 {len(mounted)} 區")
    slab = by_name[names[mounted[0]]]
    assert isinstance(slab, MountedOnWall)
    for name in names.values():
        _check_material(name, by_name[name])
    wall, zone = mounted[0][0].wall_name(), mounted[0][1]
    cells = (scheme.scene.surface_zones_by_wall or {})[wall]
    scattering = next(cell.scattering for cell in cells if getattr(cell, "id", "") == zone)
    kept = {key: slab.wall if material is slab else material for key, material in materials.items()}
    return SearchRoom(scheme, names, mounted[0], slab, scattering, kept)


class CheckedRoom(NamedTuple):
    """照用途核過的方案、每一對喇叭座位的輸入（鍵是「喇叭、座位」），與可調的那一片。"""

    scored: Scheme
    pairs: PairInputs
    room: SearchRoom


def checked_room(scheme: Scheme, *, capabilities: CapabilityTable, directivity: DirectivityDefaults, purpose: str) -> CheckedRoom:
    """方案照正式評分的驗證核過、翻出可調的那一片；網頁預覽與真的開跑走同一支。"""
    # 求解結果的聲源照方案喇叭的次序，評分要同一個次序。
    channels = {channel.speaker_id: channel for channel in scheme.channel_group.channels}
    group = scheme.channel_group.model_copy(update={"channels": tuple(channels[name] for name in scheme_points(scheme)[0])})
    scored = scheme.model_copy(update={"purpose": purpose, "channel_group": group})
    _, pairs = checked_scheme_inputs(scored, capabilities=capabilities, directivity=directivity)
    return CheckedRoom(scored, pairs, search_room(scheme, wall_materials_from_inputs(scored, next(iter(pairs.values()))[1])))
