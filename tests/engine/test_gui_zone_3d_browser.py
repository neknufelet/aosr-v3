"""03 貼什麼的主畫面是可以轉的 3D 房間（#1342 定稿，zone_3d.js）：點一塊＝打開那一面的正視圖並選它（設計稿 IA03b）；
天花與靠近的兩面牆預設不畫、兩顆鈕打開；右欄頂上一排方格（老闆 12-05）：「全部」是 3D、六面各一格、「展開圖」換回四面牆攤開的那張圖，選哪一種記在這台瀏覽器。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine._input_page_steps import open_example_scheme
from tests.engine._input_step import show_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser


def test_the_3d_room_picks_a_zone_and_remembers_the_view(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        show_step(page, "03", zones=True)
        page.locator("#zone-tab-all").click()  # 考卷外殼先記成攤平（test_gui_browser._open）；這一題換回 3D
        picture = page.locator("#zone-3d")
        expect(picture).to_be_visible()
        expect(page.locator("#zone-map")).to_have_count(0)
        zones = picture.locator("polygon.zv3-zone")
        expect(zones.and_(page.locator("[data-wall=floor]"))).not_to_have_count(0)
        expect(zones.and_(page.locator("[data-wall=ceiling]"))).to_have_count(0)
        shown = len({wall for wall in zones.evaluate_all("nodes => nodes.map(node => node.dataset.wall)")})
        assert shown == 3  # 地板＋遠的兩面牆
        page.locator("#zone-3d-ceiling").click()
        expect(page.locator("#zone-3d-ceiling")).to_have_attribute("aria-pressed", "true")
        expect(zones.and_(page.locator("[data-wall=ceiling]"))).not_to_have_count(0)
        page.locator("#zone-3d-near").click()
        walls = {wall for wall in zones.evaluate_all("nodes => nodes.map(node => node.dataset.wall)")}
        assert walls == {"x0", "xL", "y0", "yL", "floor", "ceiling"}
        page.locator("#zone-3d-near").click()  # 全打開時天花與近牆擋在最前面：收回去，點遠的那一面
        page.locator("#zone-3d-ceiling").click()
        wall = zones.and_(page.locator(":not([data-wall=floor]):not([data-wall=ceiling])")).first
        name = wall.get_attribute("data-wall")
        wall.click()  # 點 3D 上一塊＝打開那一面的正視圖（設計稿 IA03b）並選那一塊
        expect(page.locator("#zone-panel")).to_be_visible()
        face = page.locator("#zone-face-map")
        expect(face.locator(f".zv-zone[data-wall={name}][data-selected=true]")).not_to_have_count(0)
        expect(picture).to_have_count(0)
        expect(page.locator(".zv-tabs")).to_have_count(0)  # 選了區：右欄整個是小框，分頁那排收起來、「切區」還在
        expect(page.locator("#zone-page-close")).to_be_visible()
        page.locator("#zone-face-back").click()  # 回 3D：選的那一塊放掉
        expect(picture).to_be_visible()
        expect(picture.locator("polygon[data-selected=true]")).to_have_count(0)
        expect(page.locator("#zone-tab-all")).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".zv-tabs #zone-page-close")).to_have_text("切區")
        page.locator(f"#zone-face-row-{name}").click()  # 右欄每一面那一列也打開那一面，不選區
        expect(face).to_be_visible()
        expect(page.locator("#zone-panel")).to_have_count(0)
        expect(page.locator(f"#zone-tab-{name}")).to_have_attribute("aria-pressed", "true")
        page.locator("#zone-tab-floor").press("Enter")  # 右欄那一格也換面；按完焦點留在那一格（鍵盤接著換）
        expect(page.locator("#zone-face-map")).to_have_attribute("aria-label", "地板正視")
        expect(page.locator("#zone-tab-floor")).to_be_focused()
        page.locator("#zone-tab-all").click()
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("#zone-3d")).to_be_visible()
        page.locator("#zone-tab-flat").click()
        expect(page.locator("#zone-map")).to_be_visible()
        expect(page.locator("#zone-3d")).to_have_count(0)
        assert watched.page_errors == []
