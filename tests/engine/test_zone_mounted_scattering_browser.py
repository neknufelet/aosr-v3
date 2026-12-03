"""Astra 補審 #1109 r2-N2（網頁那一段）：分區頁貼上一筆材料再按「保留原牆」拆掉，這一區原本明寫的散射係數要回來。

貼上時伺服器另回原牆自己的散射（``mounted_wall_scattering``），網頁記進設計設定、拆掉時送回去；存檔後設計設定照樣記著。"""
import json
from pathlib import Path

from playwright.sync_api import Browser

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _prepare, _save
from tests.engine.test_gui_zone_page_v2_browser import _open_zone
from tests.engine.test_zone_mounted_scattering import OWN, ROUGH

PANEL = {"kind": "fixed", "id": "rough_panel", "label": "粗面板（考卷自編）", "provenance": "measured", "source": "考卷自填",
         "scattering": ROUGH, "material": {"kind": "assembly", "backing": "rigid", "layers": [
             {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}]}}
Z1 = "() => [zoneList('yL').find(z => zoneKey(z) === 'z1'), zoneSetting('yL', 'z1')]"


def test_pasting_then_keeping_the_wall_brings_back_the_zone_scattering(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    scheme = json.loads(path.read_text(encoding="utf-8"))
    zone, = [item for item in scheme["scene"]["surface_zones_by_wall"]["yL"] if item.get("id") == "z1"]
    # 範例房的這一區本來就貼著一層：先換回它背後的原牆、帶使用者填的散射，當成還沒貼過的區。
    zone["material"] = wall = zone["material"]["wall"]
    zone["scattering"] = OWN
    path.write_text(json.dumps(scheme), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/rough_panel", data=PANEL).ok
        page.reload()
        _open_zone(page)
        page.locator("#zone-panel-mode-fixed").check()
        page.get_by_placeholder("找材料").fill("粗面板")
        page.locator("#zone-panel-material-rough_panel").click()
        _apply(page)
        pasted, setting = page.evaluate(Z1)
        assert pasted["material"]["kind"] == "mounted_on_wall" and pasted["scattering"] == ROUGH, pasted
        assert setting.get("mounted_wall_scattering") == OWN, setting
        page.locator("#zone-page-close").click()
        _save(page, design=True)
        saved = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))
        assert saved["zones"]["yL"]["z1"]["mounted_wall_scattering"] == OWN
        _open_zone(page)
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        restored, setting = page.evaluate(Z1)
        assert restored["material"] == wall and restored.get("scattering") == OWN, restored
        assert "mounted_wall_scattering" not in setting, setting
        assert watched.page_errors == []
