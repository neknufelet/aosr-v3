"""#1109 r2-N4：材料庫一筆固定阻抗直接取代牆面之後，「這間房貼什麼」那一頁要認得是指定材料，不能推成「初始材質」。

修前只看這一區的材料：直接取代的固定阻抗跟原牆一樣是一整塊阻抗，做法鍵算成「保留原牆」，圖上畫成初始材質；
推其他牆面、交給搜尋時也照「不貼」那一組算（Astra 補審第十一批 #1109 r2-N4）。現在照設計設定記的 ``replaced_entry`` 認。"""
import json
from pathlib import Path

from playwright.sync_api import Browser

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _prepare, _save
from tests.engine.test_gui_zone_page_v2_browser import _open_zone

SOLID = {"kind": "fixed", "id": "solid_q", "label": "實心板 Q（考卷自編）", "provenance": "measured", "source": "考卷自編",
         "material": {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}}
SHOWN = "() => window.zoneFaceZones('yL').find(item => item.key === 'z1').shown"


def test_a_fixed_impedance_that_replaced_the_wall_is_shown_as_a_picked_material(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/solid_q", data=SOLID).ok
        page.reload()
        _open_zone(page)
        page.locator("#zone-panel-mode-fixed").check()
        page.get_by_placeholder("找材料").fill("實心板")
        page.locator("#zone-panel-material-solid_q").click()
        _apply(page)
        zone = page.evaluate("() => scheme.scene.surface_zones_by_wall.yL.find(entry => entry.id === 'z1')")
        assert zone["material"] == SOLID["material"], zone
        assert page.evaluate("() => zoneSetting('yL', 'z1').replaced_entry") == "solid_q"
        assert page.evaluate(SHOWN) == "fixed"
        page.locator("#zone-page-close").click()
        _save(page, design=True)
        assert watched.page_errors == []
    design = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))
    assert design["zones"]["yL"]["z1"]["replaced_entry"] == "solid_q"
