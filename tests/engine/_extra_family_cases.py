"""棉厚、空腔以外還有可調參數的家族（板厚、縫寬，#1564）：考卷共用的合成構造、家族與六面設計（不碰舊替身）。

本體原樣來自 ``test_material_gradient_extras.py``（#2216 B1）：那一支跑在考卷專用的舊程式樹、會跟舊替身一起退，
現行考卷改從這裡拿；它自己照舊留著原來那一份，退役時一起走。
"""
from __future__ import annotations

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient.surface_design import SurfaceDesign, wall_designs_from_presets
from aosr.materials.search_library import LibraryPreset

PLATE = "plate_wool_gap"
SLOT = "slot_wool_gap"
_WOOL = {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05,
         "flow_resistivity_pa_s_m2": 19100.0}
PRESETS: dict[str, dict[str, object]] = {
    # 1 mm 鋼板（面密度 7.85）＋5 cm 棉＋5 cm 空腔：板厚是第一層的 thickness_m。
    PLATE: {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "board", "surface_mass_kg_m2": 7.85, "resistance_pa_s_m": 0.0, "thickness_m": 0.001},
        _WOOL, {"kind": "air", "thickness_m": 0.05}]},
    # 12 mm 開縫板（縫寬 5 mm、縫距 30 mm）＋5 cm 棉＋5 cm 空腔。
    SLOT: {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "slotted", "thickness_m": 0.012, "slot_width_m": 0.005, "slot_spacing_m": 0.03},
        _WOOL, {"kind": "air", "thickness_m": 0.05}]},
}
PLATE_EXTRA = {"layer": 1, "field": "thickness_m", "range_m": [0.0005, 0.003],
               "choices_m": [0.0005, 0.001, 0.002, 0.003], "initial_m": 0.001}


def _family(preset: str, extras: list[dict[str, object]], *, max_total: float = 0.2) -> dict[str, object]:
    fixed = 0.012 if preset == SLOT and not any(item["field"] == "thickness_m" for item in extras) else 0.0
    return {"id": preset.removesuffix("_gap"), "presets": [preset], "thicknesses_m": [0.05, 0.1], "fixed_depth_m": fixed,
            "cavity_range_m": [0.0, 0.15], "max_total_depth_m": max_total, "template_preset": preset,
            "initial_thickness_m": 0.05, "initial_cavity_m": 0.05, "extra": extras}


def _base() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def _settings(*families: dict[str, object]) -> MaterialGradientSettings:
    content = _base().model_dump(mode="python")
    content["family"] = [*content["family"], *families]
    return MaterialGradientSettings.model_validate(content)


def _presets() -> tuple[LibraryPreset, ...]:
    return tuple(LibraryPreset(id=name, material=material) for name, material in PRESETS.items())


def _designs(settings: MaterialGradientSettings, preset: str) -> tuple[SurfaceDesign, ...]:
    """六面：第一面貼 ``preset``，其餘剛性（合成題，不求值）。"""
    return wall_designs_from_presets((preset, None, None, None, None, None), settings, _presets())
