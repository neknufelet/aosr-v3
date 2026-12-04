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
    """別的分頁先存了每一區的做法：這一頁存檔時做法那一邊被擋（舊版），#1468 起方案與做法一起送、一邊被擋兩邊都不寫，
    方案也不先存進去（以前方案照存、只講「每一區的做法沒存成」，留下這一頁的方案配那邊的做法）；那一句照舊指去「複製這一間」。"""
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
        assert _length(tmp_path) == 5.0  # 做法那一邊被擋，方案也不寫
        expect(page.locator("#messages")).to_contain_text("每一區的做法在別的分頁")
        expect(page.locator("#messages")).to_contain_text("複製這一間")
        assert _stored(tmp_path, "designs")["room_max_depth_m"] == 0.23


def test_edits_refused_as_stale_are_kept_by_copying_the_room(tmp_path: Path, browser: Browser) -> None:
    """被擋下的這一頁改動要留得住（審查 #1443 複查）：那一句告訴人按「複製這一間」，按了不問「不存走」，
    改的存成新的一間；別的分頁存的那一份照樣留著。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        other = _stored(tmp_path, "schemes")
        cast(dict[str, dict[str, object]], other["scene"])["room_m"]["Lx"] = 5.4
        saved = page.request.put(f"{base}/api/schemes/{NAME}", data=other)
        assert saved.ok, saved.text()
        set_room(page, "Lx", "4.6")
        page.evaluate("window.flushAutosave()")
        expect(page.locator("#messages")).to_contain_text("複製這一間")
        page.locator("#scheme-menu-button").click()
        page.locator("#copy-scheme").click()
        expect(page.locator("#open-note")).to_have_text(f"已複製成「{NAME}-2」，現在開著它")
        assert _length(tmp_path) == 5.4
        copied = json.loads((tmp_path / "schemes" / f"{NAME}-2.json").read_text(encoding="utf-8"))
        assert copied["scene"]["room_m"]["Lx"] == 4.6
        assert watched.page_errors == []


def test_back_from_the_search_page_picks_up_what_it_saved(tmp_path: Path, browser: Browser) -> None:
    """同一個分頁：按「開始挑材料」去搜尋頁、在那邊設「原本的房間」（直接寫每一區的做法那一檔）、按「上一頁」回來，
    之後存檔不准因為手上的版本舊了一直被擋，也不准把那邊設的蓋掉（審查 #1443 複查）。
    考卷的瀏覽器關掉了「上一頁原樣搬回來」那個快取：跳頁換成一個不換頁的回應（204），回來那一下照瀏覽器的樣子送一次 pageshow。"""
    _prepare(tmp_path)
    _write(tmp_path, zone_document() | {"scheme_id": "before"})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        no_autosave(page)
        page.route("**/search-stand-in", lambda route: route.fulfill(status=204))
        page.evaluate("() => { window.leftForSearch = leaveForSearch('/search-stand-in', openedId); }")
        baseline = page.request.post(f"{base}/api/gradient/schemes/{NAME}/baseline", data={"original_scheme_id": "before"})
        assert baseline.ok, baseline.text()
        page.evaluate("""async () => {
            window.dispatchEvent(new PageTransitionEvent("pageshow", {persisted: true}));
            await window.leftForSearch;
        }""")
        # 回來沒改什麼、直接再按「開始挑材料」：限制要已經重問過（換上重讀的做法會清掉判決）。
        page.wait_for_function("zoneLimitsFresh()")
        set_room(page, "Lx", "4.6")
        press_save(page)
        wait_settled(page)
        assert _length(tmp_path) == 4.6
        expect(page.locator("#messages")).not_to_contain_text("別的分頁")
        assert _stored(tmp_path, "designs")["original_scheme_id"] == "before"
        assert watched.page_errors == []
