"""沒指原方案時，交給搜尋、准用清單有固定材料的區也要在開跑前點名（Astra 補審第十二批 #1141 r1-1）。

固定材料（准用清單裡材料庫的固定材料）是整塊取代那一區的牆：搜尋選上它，存成的方案那一區就是那份材料本身，結果頁找不到
原牆、當成沒動，改善與施工清單都算不進來。修前第三階段頁的提醒只看方案現在的材料（開跑前那一區還是原牆），一句都沒講。
期望值手寫。
"""
from __future__ import annotations

from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_result import baseline_warning, candidate_unseen, candidate_unseen_text
from aosr.materials.library import FixedEntry, builtin_entries
from tests.engine._zone_result_cases import original_x0
from tests.engine._zoned_report_cases import split_x0, with_x0

CANDIDATE = next(entry for entry in builtin_entries() if isinstance(entry, FixedEntry) and entry.id == "glass_wool_24k_50mm")


def _design(allowed: tuple[str, ...] | None, mode: str = "search", original: str | None = None) -> DesignSettings:
    a = ZoneDesign.model_validate({"mode": mode, **({"allowed": list(allowed)} if allowed else {})})
    return DesignSettings(scheme_id="plain", zones={"x0": {"a": a, "b": ZoneDesign(mode="fixed")}},
                          original_scheme_id=original)


def test_a_search_zone_that_may_take_a_fixed_material_is_named_before_the_run() -> None:
    """抓 r1-1：x0 的 a 交給搜尋、准用「不貼」與材料庫的固定材料 24K 50 mm，沒指原方案：修前提醒是 None。"""
    scheme = with_x0(split_x0(original_x0(), original_x0()))
    library = builtin_entries()
    design = _design(("none", CANDIDATE.id))
    zones = candidate_unseen(scheme, design, library)
    assert zones == (f"{wall_words(scheme)['x0']} a（准用「{CANDIDATE.label}」）",)
    assert baseline_warning(scheme, design, rigid=False, library=library) == candidate_unseen_text(zones)
    assert "原方案" in candidate_unseen_text(zones) and "施工清單" in candidate_unseen_text(zones)


def test_families_only_other_modes_and_a_set_original_stay_quiet() -> None:
    """對照：准用清單只有家族與不貼、沒寫清單、固定區、指了原方案，都不多講。"""
    scheme = with_x0(split_x0(original_x0(), original_x0()))
    library = builtin_entries()
    for design in (_design(("none", "glass_wool_48k")), _design(None), _design(("none", CANDIDATE.id), original="room")):
        assert candidate_unseen(scheme, design, library) == ()
        assert baseline_warning(scheme, design, rigid=False, library=library) is None
    assert candidate_unseen(scheme, None, library) == ()
