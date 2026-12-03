"""真瀏覽器考「這間房貼什麼」那一頁跟可調範圍有關的邊界（#1468 分區 P3）：新的區預設帶哪一份清單、範圍格子打負數與反向、
代號撞到 JavaScript 物件內建名字。

資料全是考卷自己編的：區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，前牆 yL 五區、後牆 y0、左牆 x0 整面一區）、
合成材料庫（``_sample_material_library``）；可調的玻璃棉是產品內建那幾筆（48K 棉厚 5、10、20 cm，空腔 0～25 cm）。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import open_groups, wait_candidates_shown
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _open_overview, _prepare

Doc = dict[str, object]
WOOL, THIN = "glass_wool_48k", "glass_wool_24k"


def _ranged(cavity_high_m: float) -> Doc:
    """48K＋不貼、自己收窄過空腔的一區（每一區上限不同，清單卡拆成一區一張）。"""
    return {"mode": "search", "allowed": [WOOL, "none"], "ranges": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.0, cavity_high_m]}}}


def test_a_zone_newly_handed_to_the_program_starts_from_the_list_most_zones_use_before_splitting_by_range(
        tmp_path: Path, browser: Browser) -> None:
    """#1225-a（Astra 補審 #1225 第 2 條）：其他牆面不貼；前牆三區「48K＋不貼」各自收窄了不同的空腔，後牆兩區「24K＋不貼」沒寫範圍。
    清單卡照範圍拆成四張（48K 三張各一區、24K 一張兩區）。左牆整面改成最佳化材料：新的區從最多區用的那一份清單起，
    是 48K 那一份（三區），不是拆開後最大那一張卡的 24K（修前拿卡比，兩區那張贏）。"""
    _prepare(tmp_path, {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE, "left_right_symmetry": "off", "zones": {
        "yL": {"z3": _ranged(0.1), "auto1": _ranged(0.15), "auto2": _ranged(0.2)},
        "y0": dict.fromkeys(("auto2", "auto3"), {"mode": "search", "allowed": [THIN, "none"]})}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        expect(page.locator("#zone-page .zv-search-group")).to_have_count(4)
        _click_zone(page, "x0/whole_wall")
        page.locator("#zone-panel-mode-search").check()
        wait_candidates_shown(page)
        expect(page.locator(f"#zone-panel-row-{WOOL}")).to_have_count(1)
        expect(page.locator(f"#zone-panel-row-{THIN}")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []
