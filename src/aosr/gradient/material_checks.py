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
            from aosr.gradient import run

            with runtime.double_precision():
                run.check_user_families(chosen, frequencies_hz, density_kg_m3=density_kg_m3,
                                        sound_speed_m_s=sound_speed_m_s)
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
    from aosr.gradient.boundary import scheme_patch_keys, surface_ids
    from aosr.gradient.surrogate_coverage import reachable_families

    search = (name for name in surface_ids(scheme_patch_keys(scheme)) if name not in fixed)
    reachable = reachable_families(materials.settings, search, allowed, fixed.values())
    return check_reachable_materials(materials, frequencies_hz, reachable=reachable, entries=entries,
                                     density_kg_m3=scheme.scene.density_kg_m3,
                                     sound_speed_m_s=scheme.scene.sound_speed_m_s)
