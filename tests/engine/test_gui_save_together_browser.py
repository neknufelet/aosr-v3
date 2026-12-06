"""真瀏覽器考存檔途中方案被別頁刪掉（#1468 A-4）：方案與每一區的做法要一起進封存包，不准「新方案配舊做法」的半套；
本頁要走「這一頁的是舊版、複製這一間」那條另存的路，不是只講一句「每一區的做法沒存成」。
修前網頁先送方案、方案回來才送做法：方案寫好、做法還沒寫的空檔被刪掉，包裡是新方案配舊做法，做法那一支 404。
房間尺寸與做法都是考卷自己編的，不是任何真資料；只攔網路、伺服器是考卷自己起的，刪掉走它自己的封存端點。"""
import json
import urllib.request
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.zone_design import zone_places
from aosr.reporting.scheme import Scheme
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave, press_save, set_room, wait_settled
from tests.engine._surface_zone_cases import zone_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write

NAME = "gone-while-saving"
BROKEN = "broken-places"
DESIGN = {"schema_version": "aosr.zone_design.v1", "scheme_id": NAME, "room_max_depth_m": 0.11,
          "zones": {"x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k", "none"]}}}}
# 伺服器說「這一頁的是舊版、沒存」那一句（file_version.py 的 STALE_WORDS）裡指路的那一段：另存的路就是複製這一間。
COPY_WAY = "按房間名字的選單「複製這一間」"
UNSAVED = "每一區的做法沒存成"


def _prepare(tmp_path: Path) -> None:
    document = zone_document() | {"scheme_id": NAME}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 5.0, "Ly": 3.0, "Lz": 2.5}
    _write(tmp_path, document)
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{NAME}.json").write_text(json.dumps(DESIGN), encoding="utf-8")


def _archive_by_api(base: str) -> None:
    """別的分頁按了「刪掉這一間」：走伺服器自己的封存端點（收進封存包，不是直接刪檔）。"""
    request = urllib.request.Request(f"{base}/api/schemes/{NAME}/archive", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
    urllib.request.urlopen(request).read()


def _edit_both(page: Page) -> None:
    """方案改一格（房間長度）、每一區的做法改一格（關掉左右對稱），兩樣都要存。"""
    set_room(page, "Lx", "5.4")
    page.evaluate("window.zoneSymmetry.set(false)")
    wait_settled(page)


def _package(tmp_path: Path) -> Path:
    packages = sorted((tmp_path / "archive" / "packages").iterdir())
    assert len(packages) == 1, packages
    return packages[0]


def _settle(page: Page) -> None:
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
    page.wait_for_load_state("networkidle")


def test_a_scheme_archived_right_after_it_is_written_takes_its_design_along(tmp_path: Path, browser: Browser) -> None:
    """存檔那一次請求寫進伺服器之後、回到頁面之前，別的分頁刪掉這一份：封存包裡的方案與做法都是這一次存的
    （不是新方案配舊做法），頁面不講「每一區的做法沒存成」。接著再改一下存檔：方案已經不在，伺服器回「這一頁的是舊版」，
    頁面照那一句指去「複製這一間」（另存那條路）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        no_autosave(page)
        _edit_both(page)
        raced: list[int] = []

        def archive_after_write(route: Route) -> None:
            if route.request.method != "PUT" or raced:
                route.continue_()
                return
            response = route.fetch()  # 伺服器照常收下這一次存檔
            raced.append(response.status)
            _archive_by_api(base)  # 回到頁面之前，別的分頁刪掉它
            route.fulfill(response=response)

        page.route(f"**/api/schemes/{NAME}", archive_after_write)
        press_save(page)
        _settle(page)
        page.unroute(f"**/api/schemes/{NAME}")
        assert raced == [200], raced
        package = _package(tmp_path)
        stored = json.loads((package / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
        design = json.loads((package / "designs" / f"{NAME}.json").read_text(encoding="utf-8"))
        assert (stored["scene"]["room_m"]["Lx"], design.get("left_right_symmetry")) == (5.4, "off")
        expect(page.locator("#messages")).not_to_contain_text(UNSAVED)
        assert not (tmp_path / "designs" / f"{NAME}.json").exists()
        set_room(page, "Lx", "5.6")
        press_save(page)
        _settle(page)
        expect(page.locator("#messages")).to_contain_text(COPY_WAY)
        expect(page.locator("#messages")).not_to_contain_text(UNSAVED)
        assert not (tmp_path / "schemes" / f"{NAME}.json").exists() and not (tmp_path / "designs" / f"{NAME}.json").exists()
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        assert watched.page_errors == [] and watched.console_errors == []


def test_an_empty_design_still_rebuilds_a_broken_places_file(tmp_path: Path, browser: Browser) -> None:
    """審查第 4 條（前端這一半）：做法內容為空、也從來沒存過時，網頁存檔會省略做法本文，壞掉的分區位置檔就不會重建。
    伺服器讀做法時說「位置檔壞了，存一次就會重建」；網頁這一次要照樣把做法本文送出去：壞掉的那份在同一個資料夾另存備份
    （後綴 .broken-<時間>），位置檔照方案重建。修前這一頁只送方案，位置檔原封不動還是壞的。"""
    document = zone_document() | {"scheme_id": BROKEN}
    _write(tmp_path, document)
    places = tmp_path / "designs" / "places" / f"{BROKEN}.json"
    places.parent.mkdir(parents=True)
    places.write_text("{壞掉的", encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, BROKEN)
        no_autosave(page)
        press_save(page)
        _settle(page)
        backups = sorted(places.parent.glob(f"{BROKEN}.json.broken-*"))
        assert [backup.read_text(encoding="utf-8") for backup in backups] == ["{壞掉的"], "壞掉的那份沒有留下備份"
        saved_scheme = Scheme.model_validate(json.loads((tmp_path / "schemes" / f"{BROKEN}.json").read_text(encoding="utf-8")))
        assert json.loads(places.read_text(encoding="utf-8")) == zone_places(saved_scheme)  # 照這次存的方案重建
        assert watched.page_errors == []


def test_a_scheme_archived_before_the_save_arrives_goes_the_copy_way(tmp_path: Path, browser: Browser) -> None:
    """存檔那一次請求還沒到伺服器，別的分頁就刪掉這一份：方案與做法兩邊都不寫（不在包外長出一份孤立的做法、
    也不把刪掉的方案又存回來），頁面照「這一頁的是舊版」那一句指去「複製這一間」，不講「每一區的做法沒存成」。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        no_autosave(page)
        _edit_both(page)
        raced: list[str] = []

        def archive_first(route: Route) -> None:
            if route.request.method == "PUT" and not raced:
                _archive_by_api(base)
                raced.append(route.request.method)
            route.continue_()

        page.route(f"**/api/schemes/{NAME}", archive_first)
        press_save(page)
        _settle(page)
        page.unroute(f"**/api/schemes/{NAME}")
        assert raced == ["PUT"], raced
        expect(page.locator("#messages")).to_contain_text(COPY_WAY)
        expect(page.locator("#messages")).not_to_contain_text(UNSAVED)
        assert not (tmp_path / "schemes" / f"{NAME}.json").exists() and not (tmp_path / "designs" / f"{NAME}.json").exists()
        package = _package(tmp_path)
        assert json.loads((package / "designs" / f"{NAME}.json").read_text(encoding="utf-8")) == DESIGN
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        assert watched.page_errors == [] and watched.console_errors == []
