"""指定材料的區選了材料庫直接取代牆面的那一筆（設計設定記著 replaced_entry）：深度照方案裡存的整份量（逐塊審主線第五步 Astra 5-03）。

修前三個洞：①在那一塊上面再貼一層 10 mm 空氣，只量貼上的 10 mm，50 mm 的實測板加起來 60 mm 照過 40 mm 上限；②材料庫那一筆
改過（同代號），判決跟著變成「對不上」的提醒；③材料庫那一筆刪了，判成「比不了」、開跑照放。材料庫只拿來叫名字，深度量方案裡那一份。
房間與方案是 ``test_gui_zone_limits`` 那間（x0 左下 z1 固定成材料庫這一筆，底構造 5 cm 空腔）。
"""
from __future__ import annotations

from typing import cast

import pytest

from aosr.gui.zone_limits import DepthTargets, zone_limits
from aosr.materials.library import FixedEntry, LibraryEntry
from tests.engine.test_gui_zone_limits import _codes, _design, _library_targets, _picked, _zones
from tests.engine.test_material_gradient_allowed import _measured

ENTRY = _measured(imaginary=False)


def _setting(cap: float) -> dict[str, object]:
    return {"x0": {"z1": {"mode": "fixed", "max_depth_m": cap, "replaced_entry": ENTRY.id}, "auto1": {"mode": "search"}}}


def _z1(document: dict[str, object]) -> dict[str, object]:
    return next(zone for zone in _zones(document)["x0"] if zone.get("id") == "z1")


def _check(document: dict[str, object], *entries: FixedEntry) -> list[str]:
    targets = _library_targets(*entries)
    return _codes(zone_limits(document, _design(zones=_setting(0.04)).model_dump(), depth_targets=lambda: targets), "x0", "z1")


def _bare_wall_document() -> dict[str, object]:
    """x0 的 z1 是原牆自己的多層構造（5 cm 空腔、剛背），不是哪一筆選上去取代牆面的材料。"""
    from tests.engine.test_gui_zone_limits import _cut, _zones
    document = _cut(None)
    next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")["material"] = {
        "kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.05}], "backing": "rigid"}
    return document


def _check_replaced(document: dict[str, object], replaced: str, *entries: LibraryEntry) -> list[dict[str, str]]:
    from tests.engine.test_gui_zone_limits import _lines
    targets = _library_targets(*entries)
    setting = {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.02, "replaced_entry": replaced}, "auto1": {"mode": "search"}}}
    return _lines(zone_limits(document, _design(zones=setting).model_dump(), depth_targets=lambda: targets), "x0", "z1")


def test_a_replaced_entry_that_is_gone_is_not_added_depth() -> None:
    """Fable F-L4：設計設定記的 replaced_entry 那一筆已經刪了（材料庫沒有、方案那一塊也不是它）→ 過期。
    修前整面原牆被當成加貼深度（5 cm 超過 2 cm 上限）；修後不算加貼深度，這一區照它現在放的東西照常判。
    照協調方選 A：過期不另出紅（原本契約要的「材料庫找不到的代號」那一條紅拿掉）。"""
    lines = _check_replaced(_bare_wall_document(), "gone")
    assert "depth_over" not in [line["code"] for line in lines], lines
    assert not [line for line in lines if line["level"] == "red" and "找不到" in line["text"]], lines


def test_a_replaced_entry_that_is_not_this_zone_now_is_not_added_depth() -> None:
    """同一條的另一半：replaced_entry 記的那一筆材料庫還在，但這一區現在的東西已經不是那一筆 → 一樣過期、不算加貼深度。"""
    from tests.engine._construction_cases import construction
    from tests.engine.test_gui_zone_limits import _ENTRY
    other = _ENTRY.validate_python(construction("air", id="other_panel", label="另一筆面板"))
    lines = _check_replaced(_bare_wall_document(), other.id, other)
    assert "depth_over" not in [line["code"] for line in lines], lines


def test_a_layer_pasted_on_the_picked_panel_counts_the_panel_too() -> None:
    document = _picked(ENTRY)
    assert "depth_over" in _check(document, ENTRY)
    z1 = _z1(document)
    z1["material"] = {"kind": "mounted_on_wall", "wall": z1["material"], "layers": [{"kind": "air", "thickness_m": 0.01}]}
    assert "depth_over" in _check(document, ENTRY), "貼了一層 10 mm，只量貼上的那一層"


def test_editing_the_library_entry_does_not_change_the_verdict() -> None:
    document = _picked(ENTRY)
    edited = ENTRY.model_copy(update={"label": "改過的實測板"})
    material = cast(dict[str, object], ENTRY.model_dump(mode="json")["material"])
    material["base_assembly"] = {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.02}], "backing": "rigid"}
    shallower = type(ENTRY).model_validate({**ENTRY.model_dump(mode="json"), "material": material})
    assert "depth_over" in _check(document, edited)
    assert "depth_over" in _check(document, shallower), "材料庫那一筆改淺了，方案裡存的那一份還是 5 cm"


def test_deleting_the_library_entry_still_measures_the_scheme() -> None:
    assert "depth_over" in _check(_picked(ENTRY)), "材料庫那一筆刪了就比不了、開跑照放"


@pytest.mark.parametrize("with_reader", [True, False])
def test_a_library_read_failure_with_a_replaced_entry_still_answers(with_reader: bool) -> None:
    """F-L4 的另一半：材料庫讀失敗、或根本沒給材料庫讀取器時，記著 replaced_entry 的那一區照樣要回完整判決，不准丟例外。
    修前直接讀 self.targets.entries，材料庫讀不進來時那是 None，限制檢查整個炸掉（/api/zone-limits 回 500）。"""
    document = _picked(ENTRY)
    design = _design(zones=_setting(0.04)).model_dump()

    def unreadable() -> DepthTargets:
        raise ValueError("材料庫讀不進來")

    result: object
    try:
        result = zone_limits(document, design, depth_targets=unreadable if with_reader else None)
    except Exception as error:
        result = error
    assert isinstance(result, dict), f"限制檢查沒有回完整判決：{result!r}"
    assert {"status", "design", "zones", "walls", "caps", "red", "refusals"} <= result.keys(), result
    assert result["status"] == "checked", result
    assert isinstance(result["zones"], dict) and isinstance(result["refusals"], list), result
