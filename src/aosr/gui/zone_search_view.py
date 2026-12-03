"""分區頁看「交給搜尋」材料的那一份（#1564 第 4 支）：棉前面疊了板的可最佳化材料、可調 VPR 也排得進勾選表與深度條。

分區頁的勾選表、可調範圍小框與深度條讀的是「棉厚、空腔」那兩格（可最佳化材料原本的格子）。這一支替兩種新的材料補一份
同樣形狀的 ``search``（材料頁清單 ``/api/materials`` 每一列多一格，只有這兩種才有，舊材料的那一列逐位不變）：

- 可最佳化材料前面疊了層（``front``）：多 ``front``（前面的層，畫剖面用）、``front_depth_m``（前面的層佔的總深，最淺、最深：
  不調的層加給程式調的板厚兩端，跟搜尋同一個加法 :func:`~aosr.config.material_gradient.stack_total`）與 ``front_tuned``
  （給程式調的每一格：哪一層、調什麼、範圍公尺，畫面上一格一行）。
- 可調 VPR：背襯當「棉」（``porous``、``porous_thickness``，合法厚度＝背襯產品規格），沒有空腔，前面的層是固定前層加鋼板
  （鋼板寫上板厚＝板重 ÷ 鋼板密度）；板重能調就是一格「鋼板板厚」。數字照搜尋家族（``search_library.vpr_search_family``）。

畫面只拿來顯示與排勾選表；放不放得下、範圍合不合法照舊由伺服器用搜尋家族判（``zone_limits``）。
"""
from __future__ import annotations

from collections.abc import Sequence

from aosr.config.material_gradient import DEPTH_FIELD, ExtraVariableSettings, stack_total
from aosr.gui.problem_text import material_form_spec
from aosr.materials.construction_models import Layer
from aosr.materials.library import LibraryEntry, OptimizableEntry, TunableLayersEntry, untuned_depth_m
from aosr.materials.search_library import vpr_search_family

_PLATE_WORDS = "鋼板"


def _field_words(layer: Layer, field: str, *, plate: bool) -> str:
    spec = material_form_spec()[layer.kind]
    name = _PLATE_WORDS if plate else str(spec["label"])
    fields = spec["fields"]
    assert isinstance(fields, dict)
    what = "板厚" if field == DEPTH_FIELD else str(fields[field]["label"])
    return f"{name}{what}"


def _front_block(layers: Sequence[Layer], extra: Sequence[ExtraVariableSettings], fixed: float,
                 plate_layer: int | None) -> dict[str, object]:
    """``layers`` 是前面的層（樣板層號從 1 起），``extra`` 是家族的其他可調參數，``fixed`` 是不調的層深度。"""
    plates = [item.range_m for item in extra if item.counts_depth]
    return {
        "front": [layer.model_dump(mode="json") for layer in layers],
        "front_depth_m": [stack_total(0.0, 0.0, [low for low, _ in plates], fixed),
                          stack_total(0.0, 0.0, [high for _, high in plates], fixed)],
        "front_tuned": [{"label": _field_words(layers[item.layer - 1], item.field, plate=item.layer == plate_layer),
                         "field": item.field, "range_m": list(item.range_m),
                         "choices_m": None if item.choices_m is None else list(item.choices_m)} for item in extra],
    }


def search_view(entry: LibraryEntry) -> dict[str, object] | None:
    """一筆材料在分區頁的「交給搜尋」那一份；舊的可最佳化材料（沒有前面的層）與固定材料 None（那一列不多這一格）。"""
    if isinstance(entry, OptimizableEntry):
        if not entry.front:
            return None
        extra = [ExtraVariableSettings(layer=item.layer + 1, field=item.field, range_m=item.range, choices_m=item.choices,
                                       initial_m=item.initial) for item in entry.front_variables]
        fixed = untuned_depth_m(entry.front, {item.layer for item in extra if item.counts_depth})
        return _front_block(entry.front, extra, fixed, None)
    if not isinstance(entry, TunableLayersEntry):
        return None
    family, _ = vpr_search_family(entry)
    layers = entry.search_layers()
    backing = layers[-1]
    thickness = entry.variable(len(layers) - 1, DEPTH_FIELD)
    return {
        "porous": backing.model_dump(mode="json"),
        "porous_thickness": {"adjustable": thickness is not None, "range_m": [family.thicknesses_m[0], family.thicknesses_m[-1]],
                             "choices_m": list(family.thicknesses_m), "initial_m": family.initial_thickness_m},
        "cavity": None,
        "max_total_depth_m": family.max_total_depth_m,
        **_front_block(layers[:-1], family.extra, family.fixed_depth_m, len(layers) - 1),
    }
