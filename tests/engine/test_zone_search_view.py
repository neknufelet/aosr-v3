"""分區頁看「交給搜尋」材料的那一份（#1564 第 4 支，``gui.zone_search_view``）：棉前面疊了板的可最佳化材料、可調 VPR
在材料頁清單那一列多一格 ``search``，舊材料那一列不多（逐位守在 ``test_material_library_vpr`` 的釘值）。數字全部自編。"""
from __future__ import annotations

import copy
from typing import cast

import pytest

from aosr.gui.zone_search_view import search_view
from tests.engine.test_material_library_front_variables import _SLOT, _entry, _load
from tests.engine.test_material_library_vpr import _ENTRY, _faced, _thickness, _vpr, _wool


def test_old_entries_get_no_search_view() -> None:
    """沒有前面的層的可最佳化材料、固定材料：沒有這一格。"""
    assert search_view(_ENTRY.validate_python(_wool())) is None


def test_a_plate_in_front_adds_its_depth_and_the_tuned_cell() -> None:
    """1 mm 鋼板給程式調 0.5～3 mm：前面的層佔 0.5～3 mm、一格「薄板層板厚」，剖面多畫那一片。"""
    view = search_view(_load(_entry()))
    assert view is not None and view["front_depth_m"] == [0.0005, 0.003]
    assert view["front_tuned"] == [{"label": "薄板層板厚", "field": "thickness_m", "range_m": [0.0005, 0.003],
                                    "choices_m": [0.0005, 0.001, 0.002, 0.003]}]
    assert [layer["kind"] for layer in cast(list[dict[str, object]], view["front"])] == ["board"]


def test_an_untuned_slot_counts_as_fixed_depth() -> None:
    """開縫板只調縫寬：板厚 12 mm 不調，前面的層兩端都是 12 mm；那一格叫「長縫板縫寬」。"""
    width = {"layer": 0, "field": "slot_width_m", "range": [0.003, 0.01], "initial": 0.005}
    view = search_view(_load(_entry(front=[copy.deepcopy(_SLOT)], front_variables=[width])))
    assert view is not None and view["front_depth_m"] == [0.012, 0.012]
    assert [item["label"] for item in cast(list[dict[str, object]], view["front_tuned"])] == ["長縫板縫寬"]


def test_a_tunable_vpr_looks_like_a_search_material() -> None:
    """可調 VPR：背襯當棉（產品規格 6／8／10 cm）、沒有空腔、鋼板板厚 1～3 mm 一格；前面有固定層時前層深度算進去。"""
    view = search_view(_ENTRY.validate_python(_vpr()))
    assert view is not None
    assert view["porous_thickness"] == {"adjustable": True, "range_m": [0.06, 0.1], "choices_m": [0.06, 0.08, 0.1], "initial_m": 0.08}
    assert view["cavity"] is None and view["max_total_depth_m"] == 0.12 and view["front_depth_m"] == [0.001, 0.003]
    assert [item["label"] for item in cast(list[dict[str, object]], view["front_tuned"])] == ["鋼板板厚"]
    faced = search_view(_ENTRY.validate_python(_faced()))
    assert faced is not None
    low, high = cast(list[float], faced["front_depth_m"])
    assert [low, high] == pytest.approx([0.023, 0.025], abs=1e-15)
    backing_only = search_view(_ENTRY.validate_python(_vpr(variables=[_thickness()])))
    assert backing_only is not None and backing_only["front_tuned"] == [] and backing_only["front_depth_m"] == [0.0015, 0.0015]
