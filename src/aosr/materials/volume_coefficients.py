"""貼材的體積薄層係數（#2167）：一層材料在有限元素裡當一塊真的有厚度的介質，要乘在空氣矩陣上的三個數。

算式是 ``a·K法 + b·K切 − k²·m·M``：``normal``（a）乘沿牆面法向的剛度、``tangential``（b）乘沿牆面的剛度、
``mass``（m）乘壓縮那一項。空氣是 ``a＝b＝m＝1``，所以整層換成空氣就退回沒貼的房間。時間慣例 e^{+jωt}。

- 等向的棉（等效流體 kc、zc）：``ρ有效 = zc·kc/ω``、``K有效 = ω·zc/kc``，``a＝b＝ρ0/ρ有效``、``m＝ρ0c²/K有效``。
- 活塞（沒有體積模型的構造整塊當一塊）：只准沿法向整片進退、不壓縮、側邊不進聲，``a＝1``、``b＝m＝0``。

這一支只有算式，不匯入傳遞矩陣：kc、zc 由呼叫端給（唯一來源仍是 ``transfer_matrix.equivalent_fluid_model``，
經 :mod:`aosr.materials.construction` 取），第三階段可微分的那一路之後可以帶追蹤值進同一組算式。
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from aosr.config.physics_constants import PhysicsConstants
from aosr.materials.construction_models import AirLayer, Layer, MountedOnWall, PorousLayer


class VolumeCoefficients(NamedTuple):
    """逐頻的 a（法向）、b（切向）、m（壓縮），各是 (F,) 複數列。"""

    normal: jax.Array
    tangential: jax.Array
    mass: jax.Array


def fluid_coefficients(kc: jax.Array, zc: jax.Array, frequencies_hz: jax.Array, *,
                       air: PhysicsConstants) -> VolumeCoefficients:
    """等向等效流體：複數波數 kc [rad/m] 與特性阻抗 zc [Pa·s/m] 換成 a＝b、m。"""
    omega = 2 * jnp.pi * jnp.asarray(frequencies_hz)
    density_ratio = air.air_density_kg_m3 * omega / (zc * kc)
    mass = air.air_density_kg_m3 * air.sound_speed_m_s ** 2 * kc / (omega * zc)
    return VolumeCoefficients(density_ratio, density_ratio, mass)


def air_coefficients(frequencies_hz: jax.Array) -> VolumeCoefficients:
    """空腔：三個數都恰好是 1，跟房間空氣同一種介質。"""
    ones = jnp.ones(jnp.shape(frequencies_hz), dtype=jnp.complex128)
    return VolumeCoefficients(ones, ones, ones)


def piston_coefficients(frequencies_hz: jax.Array) -> VolumeCoefficients:
    """活塞：法向照空氣、切向與壓縮是 0；牆面阻抗要另外扣掉這一塊的 jωρ·深度（呼叫端做）。"""
    zeros = jnp.zeros(jnp.shape(frequencies_hz), dtype=jnp.complex128)
    return VolumeCoefficients(jnp.ones_like(zeros), zeros, zeros)


def has_volume_model(layer: Layer) -> bool:
    """這一層能不能當真的有厚度的介質：棉與空腔可以；板、布、微孔板、圓孔板、長縫板，以及黏住薄板的背襯
    （骨架彈簧算在牆面阻抗裡，不是空氣在棉裡走）不行。"""
    return isinstance(layer, AirLayer) or (isinstance(layer, PorousLayer) and not layer.bonded())


def is_volume_lining(material: MountedOnWall) -> bool:
    """貼材每一層都有體積模型才照體積算；有一層沒有，整塊貼材當活塞。"""
    return all(has_volume_model(layer) for layer in material.layers)
