"""厚吸音窗簾的文獻數字（#1979）：跟 PTB 原表、pyroomacoustics 逐帶相同，走既有 Paris 反推得到有限、被動的阻抗，
歸門窗那一組、只在四面牆，舊有門窗的數字與分組不變。

數字另抄一份釘在這裡：PTB ``abstab_wf.xls`` 的 selection_table 材料編號 159（試算表第 179 行，轉錄自 Odeon Index 1105），
與 pyroomacoustics ``curtains_cotton_0.5``：0.5 kg/m² 棉布、打褶到 3/4 面積、離牆約 130 mm（2026-12-16 逐帶核過）。
"""
from __future__ import annotations

import math

import pytest

from aosr.config.catalog_surfaces import load_catalog_surfaces
from aosr.config.paths import config_path
from aosr.config.physics_constants import load_physics_constants
from aosr.gui.material_surfaces import WALLS, placement
from aosr.materials.catalog_absorption import MAX_RANDOM_INCIDENCE_ABSORPTION, random_incidence_absorption
from aosr.materials.construction_models import MeasuredImpedance
from aosr.materials.library import FixedEntry, basis_label, builtin_entries, catalog_stand_in, fixed_surface

CURTAIN = "curtain_heavy_cotton_draped"
PTB_BANDS = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
PTB_ALPHA = (0.30, 0.45, 0.65, 0.56, 0.59, 0.71, 0.71)


def test_the_curtain_carries_the_ptb_numbers_and_says_where_they_come_from() -> None:
    surfaces = {item.id: item for item in load_catalog_surfaces(config_path("catalog_surfaces.toml"))[1]}
    assert CURTAIN in surfaces, "材料庫還沒有厚吸音窗簾"
    found = surfaces[CURTAIN]
    assert (found.band_center_hz, found.absorption) == (PTB_BANDS, PTB_ALPHA)
    assert max(found.absorption) <= MAX_RANDOM_INCIDENCE_ABSORPTION
    assert "curtains_cotton_0.5" in found.source and "材料編號 159" in found.source and "Odeon" in found.source
    assert any("abstab_wf" in link for link in found.links) and any("pyroomacoustics" in link for link in found.links)
    words = "".join(found.notes)
    assert "估計，非本件實測" in words and "低頻" in words


def test_the_curtain_impedance_is_finite_passive_and_gives_the_handbook_absorption_back() -> None:
    entry = next((item for item in builtin_entries() if item.id == CURTAIN), None)
    assert entry is not None, "材料庫還沒有厚吸音窗簾"
    material = fixed_surface(entry)
    assert isinstance(material, MeasuredImpedance) and catalog_stand_in(material)
    assert all(math.isfinite(point.real_pa_s_m) and point.real_pa_s_m > 0.0 for point in material.points)
    rho_c = load_physics_constants(config_path("physics_constants.toml")).rho_c
    rows = {round(point.frequency_hz, 3): point.real_pa_s_m for point in material.points}
    for band, alpha in zip(PTB_BANDS, PTB_ALPHA, strict=True):
        assert random_incidence_absorption(rows[band] / rho_c) == pytest.approx(alpha, abs=1e-4), band
    assert isinstance(entry, FixedEntry) and entry.imaginary_missing and "近似" in basis_label(entry)


def test_the_curtain_sits_with_doors_and_windows_on_the_four_walls_only() -> None:
    entries = {item.id: item for item in builtin_entries()}
    assert CURTAIN in entries, "材料庫還沒有厚吸音窗簾"
    found = placement(entries[CURTAIN], builtin=True)
    assert (found.group, found.surfaces, found.family) == ("door_window", WALLS, "surface")
    assert "拆" in found.reason
    for door in ("door_wood_solid", "glass_double_gap30", "glass_single_3mm"):
        assert placement(entries[door], builtin=True).group == "surface_itself", "原本的門窗分組不准跟著動"
