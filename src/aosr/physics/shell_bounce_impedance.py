"""房間殼（斜牆、切角房與自訂房間）鏡像法每一次反彈的表面阻抗：照那一次自己的入射角取 ``Z(f,θ)``（#2077）。

跟長方體那一路同一條規矩（``docs/decisions/wall-constructions-three-lanes-komatsu-measured-table.md`` 第一節第 2 條）：

- 多層構造與貼在原牆上的構造：照每一次反彈的入射角求值；同一條路徑打到同一面兩次、角度不同，各用各的。
- 固定阻抗、硬牆、整條頻率軸都在表內的實測表：值不隨角度變，直接用那個圖層的垂直入射那一列。
- 只有一段在表內的實測表：表內照表值，表外由底構造照入射角補。

不是照頻率給定一個數的材料，一律從材料本身求值，不從垂直入射那一列推。求值只經
:func:`aosr.physics.wall_surfaces.wall_path_impedances`，跟長方體那一路同一支。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aosr.geometry.shell_faces import FloatArray
from aosr.materials.construction_models import ConstantImpedance, MeasuredImpedance, SurfaceMaterial
from aosr.physics.plan_corner_impedances import CARRIER, renamed
from aosr.physics.shell_paths import BounceImpedance, ComplexArray, ShellPathTable
from aosr.physics.wall_surfaces import wall_path_impedances

# 一次求幾個角：密軸兩萬多個頻點，整批一起求會把中間值全部留在記憶體；只管記憶體，不影響答案。
_ANGLES_PER_BATCH = 32


def _same_at_every_angle(material: SurfaceMaterial | None, frequencies_hz: tuple[float, ...]) -> bool:
    """阻抗在這條頻率軸上跟入射角無關：硬牆（None）、固定阻抗、整條軸都在表內的實測表（端點算表內）。"""
    if material is None or isinstance(material, ConstantImpedance):
        return True
    return (isinstance(material, MeasuredImpedance) and material.points[0].frequency_hz <= min(frequencies_hz)
            and max(frequencies_hz) <= material.points[-1].frequency_hz)


def incidence_cosines(bounce_cos: FloatArray) -> FloatArray:
    """拿來換角度的餘弦：正對牆面時浮點捨入會比 1 大一兩個末位，只在換角度這一步收回 1。"""
    return np.asarray(np.minimum(bounce_cos, 1.0), dtype=np.float64)


def angle_impedances(material: SurfaceMaterial | None, normal: ComplexArray, cosines: FloatArray,
                     frequencies_hz: tuple[float, ...], *, density_kg_m3: float, sound_speed_m_s: float,
                     label: str) -> ComplexArray:
    """一種材料在各個入射角的阻抗（角數, 頻點數）；``normal`` 是它垂直入射那一列，跟角度無關的材料就用它。"""
    if not len(cosines) or _same_at_every_angle(material, frequencies_hz):
        return np.broadcast_to(np.asarray(normal, dtype=np.complex128), (len(cosines), len(frequencies_hz)))
    assert material is not None
    rows = np.empty((len(cosines), len(frequencies_hz)), dtype=np.complex128)
    for start in range(0, len(cosines), _ANGLES_PER_BATCH):
        part = tuple(float(value) for value in cosines[start:start + _ANGLES_PER_BATCH])
        try:
            found = wall_path_impedances(material, frequencies_hz, part, wall_name=CARRIER.wall_name(),
                                         density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
        except ValueError as exc:
            raise ValueError(renamed(exc, label)) from exc
        for offset, cosine in enumerate(part):
            rows[start + offset] = found[cosine]
    return rows


@dataclass(frozen=True)
class BounceSurfaces:
    """每個圖層是哪一種材料（跟房間殼的圖層同序，硬牆是 None），給路徑表就求每一次反彈的阻抗。"""

    layers: tuple[str, ...]
    materials: tuple[SurfaceMaterial | None, ...]
    labels: tuple[str, ...]
    density_kg_m3: float
    sound_speed_m_s: float

    def __post_init__(self) -> None:
        if not len(self.layers) == len(self.materials) == len(self.labels):
            raise ValueError("每個圖層都要有一種材料與一個名字")

    def along(self, paths: ShellPathTable, normal: ComplexArray, frequencies_hz: tuple[float, ...]) -> BounceImpedance:
        """這張路徑表每一次反彈的阻抗；``normal`` 是每個圖層垂直入射那一列（圖層數 × 頻點數）。

        好幾個圖層用同一種材料時，把它們打到的角併起來求一次；構造核心逐角獨立，值跟分開求相同。"""
        if paths.layers != self.layers:
            raise ValueError("逐反彈求阻抗的圖層跟路徑表的圖層不同")
        shared = BounceImpedance.by_layer(paths, normal)
        groups: dict[str, list[int]] = {}
        for index, material in enumerate(self.materials):
            if material is not None and not _same_at_every_angle(material, frequencies_hz):
                groups.setdefault(material.model_dump_json(), []).append(index)
        values, row = [shared.values], shared.row.copy()
        count = len(shared.values)
        cosines = incidence_cosines(paths.bounce_cos)
        for members in groups.values():
            hit = np.isin(paths.bounce_layer, members)
            if not hit.any():
                continue
            unique, position = np.unique(cosines[hit], return_inverse=True)
            values.append(angle_impedances(self.materials[members[0]], normal[members[0]], unique, frequencies_hz,
                                           density_kg_m3=self.density_kg_m3, sound_speed_m_s=self.sound_speed_m_s,
                                           label="、".join(self.labels[index] for index in members)))
            row[hit] = count + position.reshape(-1)
            count += len(unique)
        return BounceImpedance(values[0] if len(values) == 1 else np.concatenate(values), row)
