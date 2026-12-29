"""一組設計加 θ 變成每一面的材料與規格（#561 辛二；#2208 M1 從 ``endpoint`` 原樣搬出）。

材料只有一個來源：每面的 ``SurfaceDesign.material``（找法用的那一份），匯出時只換棉板厚度與其他可調參數、照設定檔
``[export] min_cavity_m`` 決定空氣層放不放；「不貼」的面（``kept_material``，保留方案原本的牆）原樣交出那份材料；
貼在原牆上（#990）的面交出 ``MountedOnWall``。構造與設計的身分摘要也在這裡，帳本、結果檔與終點用同一個定義。
不算聲壓、不讀方案、不寫檔。
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import NamedTuple

import jax
import numpy as np
from pydantic import TypeAdapter

from aosr.config.material_gradient import MOUNT_ON_WALL, MaterialGradientSettings
from aosr.geometry.patch_keys import BoundaryKey, design_patch_keys, patch_key
from aosr.geometry.shoebox import Wall
from aosr.gradient.descent import FloatVector, checked_theta, is_feasible
from aosr.gradient.surface_design import SurfaceDesign, design_template_material, designs_mount, layer_with_extras, wall_surface_ids
from aosr.materials.construction_models import AirLayer, Assembly, Layer, MountedOnWall, PorousLayer, SurfaceMaterial
from aosr.materials.library import cavity_layers, wool_layer
from aosr.materials.search_library import PresetMaterial


class SurfaceSpec(NamedTuple):
    """一面的規格：面代號（牆名）、preset id、棉板厚度與空腔（公尺）、材料摘要；沒有樣板的面前三格是 None，
    摘要在「不貼」面是保留原牆那份材料的、在真剛性面是 None。

    ``cavity_m`` 是搜尋給的原值（可能是 0 或小於設定的最小空腔）；放不放空氣層由 :func:`kept_cavity` 決定。
    樣板沒有空氣層的面 ``cavity_m`` 是 None。``material_digest`` 是換 θ 之前的樣板構造（``design.material``）
    的 :func:`material_digest`：這是換 θ 之前的樣板摘要，只改 θ 不會變；實際求解用的是換厚度、處理空腔後的材料。
    """

    surface_id: str
    preset_id: str | None
    thickness_m: float | None
    cavity_m: float | None
    material_digest: str | None
    # 其他可調參數（#1564）：(樣板變數名, 值)，照家族列的順序；舊家族是空的。
    extras: tuple[tuple[str, float], ...] = ()


def material_digest(material: SurfaceMaterial) -> str:
    """構造的身分摘要：驗證後內容的正規化 JSON（鍵排序、緊湊分隔、不轉義非 ASCII）做 SHA-256 十六進位。"""
    content = json.dumps(material.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def design_digest(design: SurfaceDesign) -> str | None:
    """一面設計的材料摘要：有樣板是換 θ 之前的樣板構造的（剛背是 ``design.material``；貼在原牆上是
    ``MountedOnWall(樣板的層, 原牆)``，安裝方式與原牆都在裡面），「不貼」是保留的原牆材料的，真剛性 None。
    終點報告與 ``result.json`` 用同一個定義。"""
    material = design_template_material(design) if design.material is not None else design.kept_material
    return None if material is None else material_digest(material)


def _cavity_floor(theta: jax.Array | FloatVector, settings: MaterialGradientSettings) -> float:
    """匯出判定用的最小空腔（#1237-a）：設定檔 ``[export] min_cavity_m`` 轉成 θ 自己的精度。盒界檢查
    （``descent.checked_theta``）把下界轉成 θ 的精度再比，單精度（float32）的 0.005 是 0.004999999888…；
    匯出這一頭用同一個精度比，恰等於下界、已被收下的空腔就不會被整層拿掉。雙精度的 θ 這個數就是設定值本身。"""
    return float(np.asarray(theta).dtype.type(settings.export.min_cavity_m))


def kept_cavity(cavity_m: float, min_cavity_m: float) -> float | None:
    """空腔匯出規則：小於 ``min_cavity_m``（設定檔 ``[export]``，含 0）就不放空氣層、回 None；否則原值照放。

    非有限數或負數拒收。
    """
    if not math.isfinite(cavity_m) or cavity_m < 0.0:
        raise ValueError(f"空腔必須是非負有限數，收到 {cavity_m}")
    # 空腔 0 一律拿掉：最小空腔轉成單精度時，極小的設定值可能變成 0，光比「小於」會放出厚度 0 的空氣層。
    return None if cavity_m == 0.0 or cavity_m < min_cavity_m else float(cavity_m)


def checked_wall_designs(designs: Sequence[SurfaceDesign]) -> tuple[SurfaceDesign, ...]:
    """分區照共用面片序且六牆齊全；整面照 Wall.all()，鏈按位置、匯出按名字，必須同序。"""
    ids = tuple(design.surface_id for design in designs)
    if any("@" in name for name in ids):
        design_patch_keys(ids)
        return tuple(designs)
    if ids != wall_surface_ids():
        raise ValueError(f"設計清單必須照 Wall.all() 的順序給六面 {list(wall_surface_ids())}，收到 {list(ids)}")
    return tuple(designs)


def checked_design_identity(designs: Sequence[SurfaceDesign], presets: Sequence[PresetMaterial]) -> None:
    """每面的樣板構造（``design.material``，換 θ 之前）必須等於它 preset id 在 ``presets`` 裡的構造（驗證後逐欄相等）；
    沒有樣板的面（``material`` 是 None：真剛性或「不貼」保留原牆，不是 preset）略過；有樣板構造卻沒有 preset id、
    preset id 找不到或構造不同都拒收，訊息指名面（與 preset id）。只核身分，匯出材料仍只從 ``design.material`` 來。"""
    by_id = {preset.id: preset for preset in presets}
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    for design in designs:
        if design.material is None:
            continue
        if design.preset_id is None:
            raise ValueError(f"面 {design.surface_id} 有樣板構造但沒有 preset id，終點不收沒核過身分的材料")
        preset = by_id.get(design.preset_id)
        if preset is None:
            raise ValueError(f"面 {design.surface_id} 的 preset {design.preset_id} 不在構造預設清單裡")
        if adapter.validate_python(preset.material) != design.material:
            raise ValueError(f"面 {design.surface_id} 的樣板構造跟 preset {design.preset_id} 的構造不同，"
                             "報告的 preset id 會認不出實際用的材料")


def surface_specs(designs: Sequence[SurfaceDesign], theta: jax.Array | FloatVector) -> tuple[SurfaceSpec, ...]:
    """θ（照 :func:`~aosr.gradient.descent.design_names` 的格序）切回每面規格；沒有樣板的面只有面代號
    與摘要（「不貼」面是保留原牆材料的摘要，真剛性面 None）。"""
    values = checked_theta(theta, designs)
    specs = []
    offset = 0
    for design in designs:
        if design.material is None:
            specs.append(SurfaceSpec(design.surface_id, design.preset_id, None, None, design_digest(design)))
            continue
        cavity = float(values[offset + 1]) if design.cavity_variable is not None else None
        first = offset + len(design.variables) - len(design.extras)
        extras = tuple((extra.name, float(values[first + index])) for index, extra in enumerate(design.extras))
        specs.append(SurfaceSpec(design.surface_id, design.preset_id, float(values[offset]), cavity,
                                 design_digest(design), extras))
        offset += len(design.variables)
    return tuple(specs)


def exported_theta(designs: Sequence[SurfaceDesign], theta: jax.Array | FloatVector,
                   settings: MaterialGradientSettings) -> FloatVector:
    """匯出後的 θ（與輸入同精度）：照 :func:`kept_cavity` 被拿掉空氣層的那幾格空腔設成 0，其餘逐位不變。

    替身鏈在空腔 0 跟「沒有空氣層」是同一個阻抗（傳遞矩陣厚度 0 是單位矩陣，終點考卷驗），
    所以拿這個 θ 算替身值，就是對匯出的材料算。
    """
    values = checked_theta(theta, designs).copy()
    minimum = _cavity_floor(values, settings)
    offset = 0
    for design in designs:
        if design.material is None:
            continue
        if (design.cavity_variable is not None
                and kept_cavity(float(values[offset + 1]), minimum) is None):
            values[offset + 1] = values.dtype.type(0.0)
        offset += len(design.variables)
    return values


def _design_material(design: SurfaceDesign, spec: SurfaceSpec, min_cavity_m: float) -> SurfaceMaterial | None:
    """這一面的材料：從 ``design.material``（替身鏈同一份）換棉板厚度，空氣層照規則換厚度或拿掉；
    「不貼」面原樣交出保留的原牆材料，真剛性面 None；貼在原牆上的面交出 ``MountedOnWall``（換過的層加原牆）。"""
    material = design.material
    if material is None:
        return design.kept_material
    wool, gaps = wool_layer(material.layers), cavity_layers(material.layers)
    if wool is None or len(gaps) > 1:
        raise ValueError(f"面 {design.surface_id} 的構造必須有棉板（換厚度的是最後一層棉）、棉後面最多一層空腔"
                         "（板、布、前面不調的薄棉與空隙原樣或換上搜到的參數）")
    if spec.thickness_m is None or bool(gaps) != (spec.cavity_m is not None):
        raise ValueError(f"面 {design.surface_id} 的規格跟樣板的層對不上")
    if tuple(name for name, _ in spec.extras) != tuple(extra.name for extra in design.extras):
        raise ValueError(f"面 {design.surface_id} 的其他可調參數跟樣板對不上")
    cavity = None if spec.cavity_m is None else kept_cavity(spec.cavity_m, min_cavity_m)
    # 其他可調參數（#1564）照層分：同一層的幾格一起換、板厚帶著板重（同可微樣板那一條）。
    by_layer: dict[int, dict[str, float]] = {}
    for name, value in spec.extras:
        layer_name, field = name.split(".", 1)
        by_layer.setdefault(int(layer_name.removeprefix("layer")), {})[field] = value
    layers: list[Layer] = []
    for index, layer in enumerate(material.layers, start=1):
        if index == wool:
            layers.append(PorousLayer.model_validate({**layer.model_dump(), **by_layer.get(index, {}), "thickness_m": float(spec.thickness_m)}))
        elif index in gaps:
            if cavity is not None:
                layers.append(AirLayer(thickness_m=cavity))
        else:
            layers.append(layer_with_extras(layer, by_layer[index]) if index in by_layer else layer)
    if design.mount == MOUNT_ON_WALL:
        assert design.backing_material is not None
        return MountedOnWall(layers=tuple(layers), wall=design.backing_material)
    return Assembly(layers=tuple(layers), backing=material.backing)


def materials_from_surfaces(designs: Sequence[SurfaceDesign], theta: jax.Array | FloatVector,
                            settings: MaterialGradientSettings) -> dict[BoundaryKey, SurfaceMaterial | None]:
    """六面設計＋θ → 每面牆的材料（照 ``Wall.all()`` 排）；「不貼」面是保留的原牆材料，真剛性面是 None。

    材料只從 ``design.material`` 來（替身鏈建樣板的同一份），不再拿 preset id 去另一份清單重查：棉板層換成
    θ 的厚度；空氣層照**空腔匯出規則**——空腔是 0、或小於設定檔 ``[export] min_cavity_m`` 轉成 θ 精度的那個數就整層拿掉、
    不放 ``AirLayer``（構造格式的空氣層厚度必須大於 0），否則放 ``AirLayer(thickness_m=空腔)``。
    設計清單必須照 ``Wall.all()`` 的順序給六面（:func:`checked_wall_designs`）、只有一種安裝方式（:func:`designs_mount`）。
    """
    checked = checked_wall_designs(designs)
    designs_mount(checked)
    if any(design.max_depth_m is not None for design in checked) and not is_feasible(theta, checked):
        raise ValueError("匯出 θ 不可行：棉厚須為合法規格，厚度＋空腔須守每面深度上限")
    specs = surface_specs(checked, theta)
    minimum = _cavity_floor(theta, settings)
    if any("@" in design.surface_id for design in checked):
        return {patch_key(design.surface_id): _design_material(design, spec, minimum)
                for design, spec in zip(checked, specs, strict=True)}
    return {wall: _design_material(design, spec, minimum)
            for wall, design, spec in zip(Wall.all(), checked, specs, strict=True)}
