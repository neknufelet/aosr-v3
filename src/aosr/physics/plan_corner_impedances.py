"""一個圖層自己給的材料（斜牆或分區）借用六面的求值函式求垂直入射阻抗：那一面以外填剛性（不求值），只取那一面。

拆成獨立一支（#1453 回頭審）：有限元素分片（``aosr.reporting.fem_slices``）只要斜牆的阻抗，不能整個匯入
:mod:`aosr.physics.plan_layer_materials`（它帶著散射與晚期的無規入射吸音率）：匯入了，只改晚期一族也會換有限元素身分
（``fem-v1``），存下的分片沿用不了。兩邊呼叫同一支，數字逐位相同。
"""
from __future__ import annotations

from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstructionNote, SurfaceMaterial
from aosr.physics.wall_surfaces import wall_normal_impedances

# 借用六面求值函式時，求值的那一面放在這一格；錯誤訊息裡的這個牆名換成圖層自己的名字。
CARRIER = Wall.X0

LayerImpedance = float | None | tuple[complex, ...]


def own_normal_impedance(material: SurfaceMaterial, frequencies_hz: tuple[float, ...], *, density_kg_m3: float,
                         sound_speed_m_s: float, label: str) -> tuple[LayerImpedance, tuple[ConstructionNote, ...]]:
    """一種材料的垂直入射阻抗 Z(f,0°) 與它的構造註記；錯誤訊息照 ``label``（斜牆角名或「外框牆 分區 代號」）。"""
    scratch: dict[Wall, tuple[ConstructionNote, ...]] = {}
    padded: dict[Wall, SurfaceMaterial | None] = {wall: material if wall is CARRIER else None for wall in Wall.all()}
    try:
        row = wall_normal_impedances(padded, frequencies_hz, density_kg_m3=density_kg_m3,
                                     sound_speed_m_s=sound_speed_m_s, notes_by_wall=scratch)[CARRIER]
    except ValueError as exc:
        raise ValueError(renamed(exc, label)) from exc
    return row, scratch.get(CARRIER, ())


def renamed(exc: ValueError, label: str) -> str:
    """把借位那一面的牆名換成圖層自己的名字。"""
    text = str(exc)
    prefix = f"{CARRIER.wall_name()}："
    return f"{label}：{text[len(prefix):] if text.startswith(prefix) else text}"
