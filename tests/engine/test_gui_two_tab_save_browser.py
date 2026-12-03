"""真瀏覽器考兩個分頁存同一份（Astra 補審第十一批 #1109 r1-3、第十批 #1103 r1-2）：兩頁從同一版打開、各改一處，
先存的那一頁的改動不准被後存的那一頁整份蓋掉，後存的那一頁要講出為什麼沒存。每一區的做法同一條。
房間尺寸與做法都是考卷自己編的，不是任何真資料；伺服器是考卷自己起的。"""
import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave, press_save, set_room, wait_settled
from tests.engine._surface_zone_cases import zone_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write

NAME = "two-tabs"
DESIGN = {"schema_version": "aosr.zone_design.v1", "scheme_id": NAME, "room_max_depth_m": 0.11}


def _prepare(tmp_path: Path) -> None:
    document = zone_document() | {"scheme_id": NAME}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 5.0, "Ly": 3.0, "Lz": 2.5}
    _write(tmp_path, document)
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{NAME}.json").write_text(json.dumps(DESIGN), encoding="utf-8")


def _stored(tmp_path: Path, folder: str) -> dict[str, object]:
    return cast(dict[str, object], json.loads((tmp_path / folder / f"{NAME}.json").read_text(encoding="utf-8")))


def _length(tmp_path: Path) -> object:
    return cast(dict[str, dict[str, object]], _stored(tmp_path, "schemes")["scene"])["room_m"]["Lx"]


def test_the_second_tab_does_not_overwrite_what_the_first_tab_saved(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as first, _open(browser, base) as second:
        for page in (first.page, second.page):
            _open_scheme(page, NAME)
            no_autosave(page)
        set_room(second.page, "Lx", "5.4")
        press_save(second.page)
        wait_settled(second.page)
        assert _length(tmp_path) == 5.4
        set_room(first.page, "Lx", "4.6")
        press_save(first.page)
        wait_settled(first.page)
        expect(first.page.locator("#messages")).to_contain_text("別的分頁")
        assert _length(tmp_path) == 5.4


def test_zone_settings_saved_elsewhere_are_not_overwritten(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        no_autosave(page)
        # 這一頁打開之後，別的分頁把每一區的做法存成另一份（沒帶版本，跟舊頁面一樣直接存）。
        other = page.request.put(f"{base}/api/designs/{NAME}", data={**DESIGN, "room_max_depth_m": 0.23})
        assert other.ok, other.text()
        set_room(page, "Lx", "4.6")
        press_save(page)
        wait_settled(page)
        assert _length(tmp_path) == 4.6  # 方案那一份沒人動過，照存
        expect(page.locator("#messages")).to_contain_text("每一區的做法沒存成")
        expect(page.locator("#messages")).to_contain_text("別的分頁")
        assert _stored(tmp_path, "designs")["room_max_depth_m"] == 0.23
