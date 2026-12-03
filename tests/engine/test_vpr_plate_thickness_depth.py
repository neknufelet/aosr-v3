"""固定 VPR 的鋼板要算進總深（Astra 補審 #1174 r1-1）：薄板層可以選填板厚，填了就算進每一把量總深的尺。

- 抓的形狀：3 mm 鋼板（23.55 kg/m²）黏 60 mm 背襯存成固定材料，實深 63 mm；薄板層沒有厚度欄時總深讀成 60 mm，
  放進上限 61 mm 的區。固定材料兩把尺（搜尋端 ``depth_fit``、分區頁 ``zone_limits.added_depth``）都要量成 63 mm。
- 舊檔不動：沒填板厚的薄板層存出來逐字跟以前一樣（沒有 thickness_m 這一鍵），總深照舊當 0；有深度上限時量不出真正多深、不放（#1118 r1-1）。
- 可調 VPR 的鋼板厚度由板重除以鋼板密度算，不准另寫一份板厚（兩份會打架）。
- 數字是考卷自編的例子（鋼密度 7850 kg/m³ 的常用值），不是量測值。
"""
from __future__ import annotations

import math

from typing import cast

import pytest
from pydantic import TypeAdapter, ValidationError

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient.depth_fit import fixed_fit, fixed_material_depth_m, layers_exceed
from aosr.gui.build_list import depth_m
from aosr.gui.material_names import material_name
from aosr.gui.zone_limits import added_depth
from aosr.gui.zone_map import section_layers
from aosr.materials import library, search_library
from aosr.materials.construction_models import Assembly, BoardLayer, MountedOnWall

Doc = dict[str, object]
_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
_BACKING: Doc = {"kind": "porous", "thickness_m": 0.06, "flow_resistivity_pa_s_m2": 9000.0, "material_class": "foam",
                 "frame_compression_modulus_pa": 60000.0, "frame_loss_factor": 0.1}
_PLATE: Doc = {"kind": "board", "surface_mass_kg_m2": 23.55, "resistance_pa_s_m": 0.0}
_HARD: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 12348.0}


def _fixed_vpr(plate: Doc) -> Assembly:
    return Assembly.model_validate({"kind": "assembly", "backing": "rigid", "layers": [plate, _BACKING]})


def test_a_fixed_vpr_with_its_plate_thickness_is_63_mm_and_misses_a_61_mm_cap() -> None:
    """修前：薄板層收不下板厚（欄位不准多），只能讀成 60 mm、放進 61 mm 的上限。"""
    vpr = _fixed_vpr(_PLATE | {"thickness_m": 0.003})
    assert fixed_material_depth_m(vpr) == pytest.approx(0.063, abs=1e-12)
    over = fixed_fit("fixed:vpr", vpr, 0.061)
    assert (over.usable, over.reason) == (False, "fixed_too_deep") and over.material_m == pytest.approx(0.063, abs=1e-12)
    assert layers_exceed(vpr.layers, 0.061) and not layers_exceed(vpr.layers, 0.063)
    assert fixed_fit("fixed:vpr", vpr, 0.063).usable  # 照寫下來的十進位相加：0.003＋0.06 就是 0.063


def test_the_zone_page_rulers_count_the_plate_too() -> None:
    """分區頁貼在原牆上的總深、施工清單的厚度、右欄剖面圖那一條板，都照同一個板厚。"""
    mounted = MountedOnWall.model_validate({"kind": "mounted_on_wall", "layers": [_PLATE | {"thickness_m": 0.003}, _BACKING],
                                            "wall": _HARD})
    assert added_depth(mounted) == pytest.approx(0.063, abs=1e-12)
    assert depth_m(mounted) == pytest.approx(0.063, abs=1e-12)
    drawn = section_layers(mounted)
    assert drawn is not None and drawn[0] == {"kind": "sheet", "word": "板", "m": 0.003}
    assert "3 mm" in material_name(_fixed_vpr(_PLATE | {"thickness_m": 0.003}), ()).shown()


def test_a_plate_without_thickness_saves_and_measures_exactly_as_before() -> None:
    """舊存檔：沒填板厚的薄板層存出來沒有 thickness_m 這一鍵，總深照舊只算背襯。有深度上限時量不出真正多深，不放
    （KKT 12-03 選「擋下」，#1118 r1-1：板子一定有厚度，照 0 算會把放不下的放行）；沒上限照舊可用。"""
    old = _fixed_vpr(_PLATE)
    assert old.model_dump(mode="json")["layers"][0] == _PLATE
    assert fixed_material_depth_m(old) == pytest.approx(0.06, abs=1e-12)
    capped = fixed_fit("fixed:vpr", old, 0.061)
    assert (capped.usable, capped.reason) == (False, "fixed_board_thickness_unknown")
    assert fixed_fit("fixed:vpr", old, math.inf).usable
    drawn = section_layers(MountedOnWall.model_validate({"kind": "mounted_on_wall", "layers": [_PLATE, _BACKING], "wall": _HARD}))
    assert drawn is not None and drawn[0]["m"] == 0.0


@pytest.mark.parametrize("thickness", [0.0, -0.001])
def test_a_plate_thickness_must_be_positive(thickness: float) -> None:
    with pytest.raises(ValidationError):
        BoardLayer.model_validate(_PLATE | {"thickness_m": thickness})


def test_a_tunable_vpr_plate_does_not_take_a_second_thickness() -> None:
    """可調 VPR 的板厚只有一個來源：板重除以鋼板密度。另寫一份就拒收，指去密度那一格。"""
    entry: Doc = {"kind": "tunable_layers", "id": "vpr_steel", "label": "鋼板 VPR（自編）", "provenance": "model",
                  "source": "考卷自編", "structure": "vpr", "plate_density_kg_m3": 7850.0,
                  "layers": [_PLATE | {"thickness_m": 0.003}, _BACKING],
                  "variables": [{"layer": 1, "field": "thickness_m", "range": [0.04, 0.06], "choices": [0.04, 0.06],
                                 "initial": 0.06}]}
    with pytest.raises(ValidationError, match="鋼板密度"):
        _ENTRY.validate_python(entry)
    plain = cast(library.TunableLayersEntry, _ENTRY.validate_python(entry | {"layers": [_PLATE, _BACKING]}))
    assert plain.initial_depth_m() == pytest.approx(0.003 + 0.06, rel=1e-12)


def test_a_front_board_with_a_thickness_counts_in_a_tunable_vpr() -> None:
    """可調 VPR 鋼板前面的固定薄板（不是被調的那一片）填了板厚，總深範圍與交給搜尋的前層深度都要算進去。"""
    entry: Doc = {"kind": "tunable_layers", "id": "vpr_faced", "label": "面板 VPR（自編）", "provenance": "model",
                  "source": "考卷自編", "structure": "vpr", "plate_density_kg_m3": 7850.0,
                  "layers": [_PLATE | {"thickness_m": 0.002}, _PLATE, _BACKING],
                  "variables": [{"layer": 2, "field": "thickness_m", "range": [0.04, 0.06], "choices": [0.04, 0.06],
                                 "initial": 0.06}]}
    faced = cast(library.TunableLayersEntry, _ENTRY.validate_python(entry))
    assert faced.depth_bounds() == pytest.approx((0.002 + 0.003 + 0.04, 0.002 + 0.003 + 0.06), rel=1e-12)
    # 接成搜尋家族（#1564 第 3 支）：板重不調，前面那片薄板與鋼板（23.55 ÷ 7850 ＝ 3 mm）都記成不調的層深度。
    family = search_library.with_user_materials(load_material_gradient_settings(config_path("material_gradient.toml")),
                                                (), (faced,)).settings.family[-1]
    assert family.fixed_depth_m == pytest.approx(0.002 + 0.003, abs=1e-15)
