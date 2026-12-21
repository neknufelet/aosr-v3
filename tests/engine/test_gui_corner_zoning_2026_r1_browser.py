"""#2063 R1 審查退回的七項（#2026 第三棒）：真瀏覽器那幾題（第 1 項）。每一題在 H1（3df369a00）紅在那一項的行為上、
修補後綠；第 2、3、4、6 項與四朝向、四角在後端考卷 ``test_gui_corner_zoning_2026_r1.py``。

示範房同 ``_corner_zoning_2026_room``（前牆 4 m、深 5.6 m、高 2.8 m；房間與材料都是考卷自編，不是客戶資料）。
每一題都比「表單現在的樣子」（``collect()``）與磁碟上的方案、設計設定檔逐位元組，不只看訊息那一句；看得到的字不能有
角名代號。伺服器照例回 4xx 的那幾個（01 平面檢查 422）瀏覽器主控台各記一行，只認那幾個，5xx 一個都不准。
這一支只匯入 H1 就有的名字，H1 收集得到每一題。
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Request, Response

from aosr.gui.zone_design import DesignSettings, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._corner_zoning_2026_room import corner_design, write_demo
from tests.engine._input_page_steps import wait_autosaved
from tests.engine._input_step import show_setup_tab
from tests.engine._zone_view import flat_context
from tests.engine.test_gui_browser import _serve
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_corner_zoning_2026_browser import _chamfer
from tests.engine.test_gui_corner_zoning_2026_r1 import four_corners
from tests.engine.test_gui_zone_elevation_browser import _open_scheme

Doc = dict[str, object]
# 看得到的字裡不能有的角名代號（01 訊息列、03 整頁）。
_CODES = """() => { const text = document.body.innerText;
  return ['front_left', 'front_right', 'back_left', 'back_right', 'corner_zones'].filter(code => text.includes(code)); }"""
_FORM = "() => JSON.stringify(collect())"


@dataclass
class Seen:
    """一頁開著期間的錯誤、4xx 回覆與每一個存方案的請求。"""

    page: Page
    folder: Path
    name: str
    page_errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    puts: list[str] = field(default_factory=list)

    def disk(self) -> tuple[bytes, bytes | None]:
        """磁碟上這一份方案與它的設計設定（沒有設計設定是 None）。"""
        design = self.folder / "designs" / f"{self.name}.json"
        return (self.folder / "schemes" / f"{self.name}.json").read_bytes(), design.read_bytes() if design.exists() else None


@contextmanager
def _page(tmp_path: Path, browser: Browser, doc: Doc, design: Doc | None = None, *, allowed: tuple[int, ...] = ()) -> Iterator[Seen]:
    """示範房加 ``doc``（與它的設計設定）寫進暫存資料夾、1440×900 打開它停在 01。收尾時沒有頁面錯誤、沒有 5xx，主控台的錯只有伺服器照例回 ``allowed`` 那幾種狀態時各記的那一行。"""
    write_demo(tmp_path)
    name = cast(str, doc["scheme_id"])
    scheme = Scheme.model_validate(doc)
    (tmp_path / "schemes" / f"{name}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    if design is not None:
        (tmp_path / "designs").mkdir(exist_ok=True)
        write_design(tmp_path, DesignSettings.model_validate(design), scheme)
    context = flat_context(browser, 1440, 900)
    try:
        with _serve(tmp_path) as base:
            page = context.new_page()
            seen = Seen(page, tmp_path, name)
            page.on("pageerror", lambda error: seen.page_errors.append(str(error)))
            page.on("console", lambda message: seen.console_errors.append(message.text) if message.type == "error" else None)

            def answered(response: Response) -> None:
                if response.status >= 400:
                    seen.failed.append(f"{response.status} {response.url.split('/api/')[-1]}")

            def asked(request: Request) -> None:
                if request.method == "PUT" and "/api/schemes/" in request.url:
                    seen.puts.append(request.url.rsplit("/", 1)[-1])

            page.on("response", answered)
            page.on("request", asked)
            page.goto(base)
            page.wait_for_function("document.body.dataset.inputReady === 'true'")
            _open_scheme(page, name)
            yield seen
            page.close()
    finally:
        context.close()
    assert seen.page_errors == [], seen.page_errors
    assert not [line for line in seen.failed if not any(line.startswith(f"{status} ") for status in allowed)], seen.failed
    expected = [line for line in seen.console_errors if line.startswith("Failed to load resource: the server responded with a status of 4")]
    assert seen.console_errors == expected and len(expected) == len(seen.failed), (seen.console_errors, seen.failed)


def _modes(design: bytes | None) -> dict[str, dict[str, tuple[object, object]]]:
    """設計設定檔裡每一面每一區的做法與最深（打開方案時頁面會補上預設的候選清單、整理寫法，位元組不一定一樣；比內容）。"""
    zones = cast(dict[str, dict[str, dict[str, object]]], json.loads(design)["zones"]) if design is not None else {}
    return {wall: {zone: (item.get("mode"), item.get("max_depth_m")) for zone, item in cells.items()} for wall, cells in zones.items()}


def _corner_keys(page: Page) -> list[str]:
    return sorted(cast(list[str], page.evaluate("Object.keys(scheme.scene.plan?.corner_zones ?? {})")))


def _design_keys(page: Page) -> list[str]:
    return sorted(cast(list[str], page.evaluate("Object.keys(zoneDesign?.zones ?? {})")))


# ---- 第 1 項：01 暫時把前牆吃到太短再改回，四角分區與 03 做法都留著 ----

def test_a_wall_made_too_short_on_the_way_keeps_every_corner_zone_and_treatment(tmp_path: Path, browser: Browser) -> None:
    """四角都切、都分區、都有 03 做法：01 把前面兩角的切角改成 1.9 m（前牆剩 0.2 m，平面不合法），再改回 0.9 m。四角分區與
    做法一角都沒少，自動存檔存下的方案與設計設定跟開頁時逐位元組一樣（修前四角全被當成取消斜牆清掉、連沒動的後面兩角）。"""
    name = "demo-r1-four"
    doc = four_corners("x0", scheme_id=name)
    zones = {**cast(dict[str, object], corner_design("front")["zones"]), **cast(dict[str, object], corner_design("back")["zones"])}
    with _page(tmp_path, browser, doc, {"scheme_id": name, "zones": zones}, allowed=(422,)) as seen:
        page = seen.page
        corners = ["back_left", "back_right", "front_left", "front_right"]
        before, disk = page.evaluate(_FORM), seen.disk()
        assert _corner_keys(page) == corners and _design_keys(page) == corners
        show_setup_tab(page, "room")
        _chamfer(page, "front-end", "1.9")
        assert _corner_keys(page) == corners and _design_keys(page) == corners
        assert page.evaluate(_CODES) == [], "01 看得到角名代號"
        _chamfer(page, "front-end", "0.9")
        wait_autosaved(page)
        assert _corner_keys(page) == corners and _design_keys(page) == corners
        assert page.evaluate(_FORM) == before
        now = seen.disk()
        assert now[0] == disk[0] and _modes(now[1]) == _modes(disk[1]) and sorted(_modes(now[1])) == corners
