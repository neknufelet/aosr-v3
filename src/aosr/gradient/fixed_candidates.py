"""准用清單裡的固定材料：列了它的片、換上它的設計、換上以後每片的阻抗、實測表沒蓋到的頻點、材料身分摘要（#1082 段 2-3b）。

阻抗一律走搜尋同一條材料鏈：固定材料是 surface_impedance（實測表在表內對數內插、表外用它的底構造補值），
跟終點 material_impedances 同一支函式、同一份材料，所以搜尋頻點與終點取到的是同一份表。
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from pydantic import TypeAdapter

from aosr.config.material_gradient import fixed_target_id
from aosr.gradient.boundary import patch_key
from aosr.gradient.surface_design import SurfaceDesign, fixed_candidate_design
from aosr.materials.construction_models import MeasuredImpedance, SurfaceMaterial
from aosr.materials.search_library import PresetMaterial
from aosr.physics.patch_impedance import FrequencyBoundaryImpedances


def candidate_surfaces(target: str, allowed: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """准用清單裡列了 ``target`` 的片（照名字排）：判決與開跑同一個寫法。"""
    return tuple(name for name, targets in sorted(allowed.items()) if target in targets)


def candidate_designs(designs: Sequence[SurfaceDesign], target: str, allowed: Mapping[str, Sequence[str]],
                      table: Sequence[PresetMaterial], only: Collection[str] | None = None) -> tuple[SurfaceDesign, ...]:
    """起跑設計裡、准用清單列了 ``target`` 的每一片換成那份固定材料（整塊、沒有變數），其他片原樣；``only`` 給了就只換
    那幾片（單獨一片那一組，#1103 r1-1）。"""
    by_id = {preset.id: preset for preset in table}
    return tuple(fixed_candidate_design(design.surface_id, target, by_id, design.mount)
                 if target in allowed.get(design.surface_id, ()) and (only is None or design.surface_id in only)
                 else design for design in designs)


def design_impedances(designs: Sequence[SurfaceDesign], frequencies_hz: Sequence[float], *,
                      density_kg_m3: float, sound_speed_m_s: float, ranged: Collection[str] = ()) -> FrequencyBoundaryImpedances:
    """設計清單在指定頻點的每片阻抗：保留原牆、固定材料與樣板全用搜尋同一條材料鏈；樣板片的 θ 取下降起點
    （投影到盒界與總深度內；``ranged`` 那幾面先照可調範圍投影，同 ``baseline_theta``，#1199）。空氣照方案場景
    （跟搜尋同一組）。要在雙精度已開的行程裡叫。"""
    import jax.numpy as jnp
    import numpy as np

    from aosr.config.construction_environment import construction_environment
    from aosr.gradient.descent import baseline_theta, depth_limits, descent_start, design_bounds
    from aosr.gradient.impedance_angles import design_templates, kept_impedance_rows, surface_parameters
    from aosr.materials.construction_diff import surface_impedance_from_parameters

    air, ranges = construction_environment(density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    theta = descent_start(baseline_theta(designs, ranged), design_bounds(designs), depth_limits(designs))
    axis = jnp.asarray(np.asarray(frequencies_hz, dtype=np.float64))
    templates = design_templates(designs, axis, air=air, ranges=ranges)
    parameters = surface_parameters(designs, theta)
    kept = kept_impedance_rows(designs, frequencies_hz, air=air, ranges=ranges)
    rows = {}
    for design, template, values, original in zip(designs, templates, parameters, kept, strict=True):
        impedance = (original if original is not None else None if template is None else
                     surface_impedance_from_parameters(template, values, axis, air=air))
        rows[patch_key(design.surface_id)] = None if impedance is None else tuple(complex(value) for value in np.asarray(impedance))
    return rows


def table_range_notes(targets: Sequence[str], table: Sequence[PresetMaterial],
                      frequencies_hz: Sequence[float]) -> tuple[str, ...]:
    """實測阻抗表沒蓋到的搜尋頻點（表外用它的底構造補值，之七紙）：每一筆照實一行。"""
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    by_id = {preset.id: preset for preset in table}
    notes = []
    low, high = min(frequencies_hz), max(frequencies_hz)
    for target in targets:
        material = adapter.validate_python(by_id[target].material)
        if not isinstance(material, MeasuredImpedance):
            continue
        first, last = material.points[0].frequency_hz, material.points[-1].frequency_hz
        if low < first or high > last:
            notes.append(f"固定材料 {fixed_target_id(target)} 的實測表只到 {first:g}～{last:g} Hz，搜尋頻點 {low:g}～{high:g} Hz "
                         "在表外的那幾點用它的底構造補值（跟終點同一條規則）")
    return tuple(notes)


def candidate_material_digest(target: str, table: Sequence[PresetMaterial]) -> str:
    """構造清單裡 ``target`` 那一份材料的身分摘要（``export_materials.material_digest``，``project.json`` 記的那一種）。"""
    from aosr.gradient.export_materials import material_digest

    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    material = next(preset.material for preset in table if preset.id == target)
    return material_digest(adapter.validate_python(material))
