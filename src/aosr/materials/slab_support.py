"""這一版直接求解會算哪幾種牆面材料（#2208 第 2.1 塊）；收不下的講是哪一樣。

骨架，限公開合成小房各向同性範例，待波 2 A1／A2 擴充與 3 級審查。算係數的 :mod:`aosr.materials.slab_coefficients` 與網頁預覽
（不准載入 JAX）用同一份判斷，所以這裡只看材料的寫法，不算任何數字。
"""
from __future__ import annotations

from typing import Final

from aosr.materials.construction_models import AirLayer, Assembly, ConstantImpedance, MountedOnWall, PorousLayer, SurfaceMaterial

_MODEL: Final = "komatsu"


class UnsupportedSlabMaterial(ValueError):
    """這一版直解還不會算的材料或變數；訊息講是哪一樣。"""


def porous_layer(layer: object, where: str) -> PorousLayer:
    """收得下的多孔棉；不是就丟錯。"""
    if not isinstance(layer, PorousLayer):
        raise UnsupportedSlabMaterial(f"這一版直解的{where}只收多孔棉，拿到 {type(layer).__name__}")
    if layer.model != _MODEL or layer.bonded() or layer.porosity is not None or layer.tortuosity is not None:
        raise UnsupportedSlabMaterial(f"這一版直解的{where}只收 Komatsu（小松）模型、只寫流阻率、沒有黏住薄板的棉")
    return layer


def check_surface(material: SurfaceMaterial) -> None:
    """不佔體積的牆面：固定阻抗，或剛背的棉與空腔。"""
    if isinstance(material, Assembly) and material.backing == "rigid":
        for layer in material.layers:
            if not isinstance(layer, AirLayer):
                porous_layer(layer, "剛背構造")
    elif not isinstance(material, ConstantImpedance):
        raise UnsupportedSlabMaterial(f"這一版直解的牆面只收固定阻抗或剛背的棉與空腔，拿到 {type(material).__name__}")


def slab_layers(material: SurfaceMaterial) -> tuple[PorousLayer, AirLayer, ConstantImpedance]:
    """貼在原牆上的薄層：多孔棉、空腔與背後的原牆。"""
    if not isinstance(material, MountedOnWall) or len(material.layers) != 2 or not isinstance(material.layers[1], AirLayer):
        raise UnsupportedSlabMaterial("這一版直解的薄層只收貼在原牆上的「多孔棉＋空腔」兩層")
    if not isinstance(material.wall, ConstantImpedance):
        raise UnsupportedSlabMaterial(f"這一版直解的薄層後面只收固定阻抗的原牆，拿到 {type(material.wall).__name__}")
    return porous_layer(material.layers[0], "薄層"), material.layers[1], material.wall
