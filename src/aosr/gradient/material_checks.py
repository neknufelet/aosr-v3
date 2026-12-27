"""開跑、建替身與網頁共用的材料拒收與閒置提醒；物理仍交給原有家族檢查。"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from aosr.materials.library import LibraryEntry, OptimizableEntry, TunableLayersEntry
from aosr.materials.search_library import (
    MaterialsRefused, SearchMaterials, cavity_notes, with_user_materials,
)

if TYPE_CHECKING:
    from aosr.reporting.scheme import Scheme


def checkable_entries(materials: SearchMaterials, entries: Sequence[LibraryEntry] | None = None,
                      ) -> tuple[OptimizableEntry | TunableLayersEntry, ...]:
    """只挑需要核物理的使用者家族，不讀頻點或方案。"""
    return tuple(entry for entry in (materials.entries if entries is None else entries)
                 if isinstance(entry, OptimizableEntry | TunableLayersEntry))


def check_user_families(materials: SearchMaterials, frequencies_hz: Sequence[float], *, density_kg_m3: float,
                        sound_speed_m_s: float, only: Collection[str] | None = None) -> None:
    """開跑前把每個接進來的使用者家族都真的建一次（#1082 段 2-3a）：換樣板會換到每一個家族，不先擋會在搜尋半路才壞。

    每一筆：用它的樣板建一面設計（調厚度的最後一層多孔、棉後面最多一層空腔、厚度界照合法厚度）、初值要在盒界內而且可行、
    樣板在這一場搜尋的頻點算得出垂直入射阻抗（空氣照方案場景、多孔範圍照產品設定，跟重建目標時同一組）。
    物理拒算（例如小松模型流阻出了手動試算範圍）原文照轉、前面點名是哪一筆材料的多孔層；範圍數字只住設定檔，這裡不重寫。
    """
    if not materials.entries:
        return
    import jax.numpy as jnp

    from aosr.config.construction_environment import construction_environment
    from aosr.gradient.descent import baseline_theta, is_feasible
    from aosr.gradient.surface_design import designs_from_presets
    from aosr.materials.construction import surface_impedance

    if jnp.asarray(0.0).dtype != jnp.float64:
        # 正式入口（命令列 main）開機就開雙精度；沒開時物理會拒算，那是行程設定的問題，不准講成材料參數的錯。
        raise RuntimeError("這個行程沒有開雙精度，算不了材料物理檢查；這是開機設定的問題，不是材料參數的問題")
    air, ranges = construction_environment(density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    axis = jnp.asarray(tuple(frequencies_hz), dtype=jnp.float64)
    for entry in (materials.entries if only is None else (item for item in materials.entries if item.id in only)):
        name = f"材料「{entry.label}」（{entry.id}）"
        family = materials.settings.family_by_id(entry.id)
        try:
            designs = designs_from_presets((("check", family.template_preset),), materials.settings, materials.presets)
            if not is_feasible(baseline_theta(designs), designs):
                raise ValueError("初值的厚度加空腔超過總深度上限")
        except ValueError as error:
            raise MaterialsRefused(f"{name}建不成搜尋樣板：{error}") from error
        template = designs[0].material
        if template is None:
            raise MaterialsRefused(f"{name}建不成搜尋樣板：樣板是空的")
        try:
            surface_impedance(template, axis, air=air, ranges=ranges)
        except ValueError as error:
            raise MaterialsRefused(f"{name}的多孔層（porous）參數物理拒算，搜尋不開：{error}") from error


def check_reachable_materials(materials: SearchMaterials, frequencies_hz: Sequence[float], *,
                              reachable: Collection[str], density_kg_m3: float, sound_speed_m_s: float,
                              entries: Sequence[LibraryEntry] | None = None) -> tuple[str, ...]:
    """在呼叫者執行緒以雙精度核物理：可達的照擋，閒置的只回提醒，離開即恢復原精度。"""
    selected = checkable_entries(materials, entries)
    if not selected:
        return ()
    notes: list[str] = []
    for entry in selected:
        try:
            if any(family.id == entry.id for family in materials.settings.family):
                chosen = materials._replace(entries=(entry,))
            else:
                chosen = with_user_materials(materials.settings, materials.presets, (entry,), required=(entry.id,))
            from aosr import runtime

            with runtime.double_precision():
                check_user_families(chosen, frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
        except MaterialsRefused as error:
            if entry.id in reachable:
                raise
            notes.append(f"這一跑用不到這筆材料，略過。{error}")
        else:
            if entry.id in reachable:
                notes.extend(cavity_notes(chosen))
    return tuple(notes)


def check_build_materials(materials: SearchMaterials, frequencies_hz: Sequence[float], scheme: Scheme,
                          allowed: Mapping[str, Sequence[str]], fixed: Mapping[str, str],
                          entries: Sequence[LibraryEntry]) -> tuple[str, ...]:
    """建替身照實際面片、准用與固定構造，與開跑用同一支可達判斷。"""
    if not checkable_entries(materials, entries):
        return ()
    from aosr.geometry.patch_keys import surface_ids
    from aosr.gradient.start_config import reachable_families
    from aosr.reporting.scheme_coordinates import scheme_patch_keys

    search = (name for name in surface_ids(scheme_patch_keys(scheme)) if name not in fixed)
    reachable = reachable_families(materials.settings, search, allowed, fixed.values())
    return check_reachable_materials(materials, frequencies_hz, reachable=reachable, entries=entries,
                                     density_kg_m3=scheme.scene.density_kg_m3,
                                     sound_speed_m_s=scheme.scene.sound_speed_m_s)
