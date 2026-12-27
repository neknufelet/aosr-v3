"""固定薄層的材料係數與導數（#2208 第 2.1 塊）：幾何不動，只有棉的流阻率會變。

骨架，限公開合成小房各向同性範例，待波 2 A1／A2 擴充與 3 級審查。這一版只收兩種牆面：

- 貼原牆的「多孔棉（Komatsu 小松模型）＋空腔」：棉與空腔各一塊介質，回每層的剛度係數、質量係數與背後原牆的導納，
  外加它們對棉流阻率的導數（空腔是純空氣，係數恰好 1、導數恰好 0；原牆不隨棉變，導數 0）。
- 不佔體積的牆面：固定阻抗，或剛背的棉與空腔構造；只回導納，沒有變數。

其餘材料與厚度變數一律明講不支援，不改走別的算法。數值全部取自材料層的正本（:func:`~aosr.materials.construction.lining_volume_coefficients`、
:func:`~aosr.materials.construction.surface_impedance`），導數是同一組算式的自動微分，這裡沒有第二套公式。層序由牆往房間，
跟幾何離散那一側的切面同向。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.materials import transfer_matrix as tmm
from aosr.materials.construction import lining_volume_coefficients, surface_impedance
from aosr.materials.construction_models import AirLayer, Assembly, ConstantImpedance, MountedOnWall, PorousLayer, SurfaceMaterial
from aosr.materials.volume_coefficients import SheetImpedance, fluid_coefficients

FLOW_RESISTIVITY_FIELD: Final = "flow_resistivity_pa_s_m2"
_MODEL: Final = "komatsu"


class UnsupportedSlabMaterial(ValueError):
    """這一版直解還不會算的材料或變數；訊息講是哪一樣。"""


@dataclass(frozen=True, eq=False)
class SlabCoefficients:
    """一片牆面的係數：``stiffness``、``mass`` 是 (F, L) 逐層（由牆往房間，沒有體積的牆 L＝0），``admittance`` 是 (F,) 的 1/Z。

    ``d_stiffness``、``d_mass`` 是 (F, L, P)、``d_admittance`` 是 (F, P)，P 照 ``variables``。全部是雙精度複數。"""

    variables: tuple[str, ...]
    stiffness: NDArray[np.complex128]
    mass: NDArray[np.complex128]
    admittance: NDArray[np.complex128]
    d_stiffness: NDArray[np.complex128]
    d_mass: NDArray[np.complex128]
    d_admittance: NDArray[np.complex128]


def _porous(layer: object, where: str) -> PorousLayer:
    if not isinstance(layer, PorousLayer):
        raise UnsupportedSlabMaterial(f"這一版直解的{where}只收多孔棉，拿到 {type(layer).__name__}")
    if layer.model != _MODEL or layer.bonded() or layer.porosity is not None or layer.tortuosity is not None:
        raise UnsupportedSlabMaterial(f"這一版直解的{where}只收 Komatsu（小松）模型、只寫流阻率、沒有黏住薄板的棉")
    return layer


def _admittance(material: SurfaceMaterial, axis: jax.Array, air: PhysicsConstants, ranges: PorousModelRanges) -> NDArray[np.complex128]:
    impedance = np.asarray(surface_impedance(material, axis, air=air, ranges=ranges)[0], dtype=np.complex128)
    if not np.all(np.isfinite(impedance)) or np.any(impedance == 0.0):
        raise ValueError("牆面阻抗要是有限、不為零的數")
    return 1.0 / impedance


def surface_coefficients(material: SurfaceMaterial, frequencies_hz: NDArray[np.float64], *, air: PhysicsConstants,
                         ranges: PorousModelRanges) -> SlabCoefficients:
    """不佔體積的牆面：只有導納，沒有變數。"""
    if isinstance(material, Assembly) and material.backing == "rigid":
        for layer in material.layers:
            if not isinstance(layer, AirLayer):
                _porous(layer, "剛背構造")
    elif not isinstance(material, ConstantImpedance):
        raise UnsupportedSlabMaterial(f"這一版直解的牆面只收固定阻抗或剛背的棉與空腔，拿到 {type(material).__name__}")
    values = _admittance(material, jnp.asarray(frequencies_hz), air, ranges)
    count = len(values)
    none, none_varied = np.zeros((count, 0), dtype=np.complex128), np.zeros((count, 0, 0), dtype=np.complex128)
    return SlabCoefficients((), none, none, values, none_varied, none_varied, none)


def slab_coefficients(material: SurfaceMaterial, frequencies_hz: NDArray[np.float64], *, air: PhysicsConstants,
                      ranges: PorousModelRanges, variables: tuple[str, ...] = (FLOW_RESISTIVITY_FIELD,)) -> SlabCoefficients:
    """貼原牆的「棉＋空腔」；``variables`` 只准是棉的流阻率，或空的（不要導數）。"""
    if variables not in ((), (FLOW_RESISTIVITY_FIELD,)):
        raise UnsupportedSlabMaterial(f"這一版直解的幾何固定，只有流阻率能當變數，拿到 {variables}")
    if not isinstance(material, MountedOnWall) or len(material.layers) != 2 or not isinstance(material.layers[1], AirLayer):
        raise UnsupportedSlabMaterial("這一版直解的薄層只收貼在原牆上的「多孔棉＋空腔」兩層")
    if not isinstance(material.wall, ConstantImpedance):
        raise UnsupportedSlabMaterial(f"這一版直解的薄層後面只收固定阻抗的原牆，拿到 {type(material.wall).__name__}")
    layer, axis = _porous(material.layers[0], "薄層"), jnp.asarray(frequencies_hz)
    rows = lining_volume_coefficients(material, axis, air=air, ranges=ranges)
    if rows is None or any(isinstance(row, SheetImpedance) for row in rows):
        raise UnsupportedSlabMaterial("這一版直解的薄層要每一層都有體積模型")
    fluids = [(row.normal, row.mass) for row in reversed(rows) if not isinstance(row, SheetImpedance)]
    stiffness, mass = (np.stack([np.asarray(row[k], dtype=np.complex128) for row in fluids], axis=1) for k in (0, 1))

    def fluid(sigma: jax.Array) -> tuple[jax.Array, jax.Array]:
        kc, zc = tmm.equivalent_fluid_model(axis, sigma, air=air, model=layer.model)
        found = fluid_coefficients(kc, zc, axis, air=air)
        return found.normal, found.mass

    count = len(variables)
    d_stiffness, d_mass = (np.zeros((*stiffness.shape, count), dtype=np.complex128) for _ in range(2))
    if count:
        sigma = jnp.asarray(layer.flow_resistivity_pa_s_m2)
        _, (d_normal, d_volume) = jax.jvp(fluid, (sigma,), (jnp.ones_like(sigma),))
        d_stiffness[:, -1, 0], d_mass[:, -1, 0] = np.asarray(d_normal), np.asarray(d_volume)  # 最後一層（朝房間）是棉
    admittance = _admittance(material.wall, axis, air, ranges)
    return SlabCoefficients(variables, stiffness, mass, admittance, d_stiffness, d_mass,
                            np.zeros((len(admittance), count), dtype=np.complex128))
