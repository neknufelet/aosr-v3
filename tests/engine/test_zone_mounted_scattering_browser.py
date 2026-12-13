"""Astra 補審 #1109 r2-N2（網頁那一段）：分區頁貼上一筆材料再按「保留原牆」拆掉，這一區原本明寫的散射係數要回來。

貼上時伺服器另回原牆自己的散射（``mounted_wall_scattering``），網頁記進設計設定、拆掉時送回去；存檔後設計設定照樣記著。"""
import json
from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_initial_materials_browser import _pick, _row, _zoned_room
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _save as _save_room, _write
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _click_zone, _prepare, _save
from tests.engine.test_gui_zone_page_v2_browser import _open_zone
from tests.engine.test_zone_mounted_scattering import BUILT, OWN, PANEL, ROUGH, SAME_FIXED

SHINY = {"value": 0.6, "source": "考卷自填，不是真材料的數字"}
HARD_SHINY = {"kind": "fixed", "id": "shiny_wall", "label": "亮面硬牆（考卷自編）", "provenance": "measured", "source": "考卷自填",
              "scattering": SHINY, "material": {"kind": "constant_impedance", "impedance_pa_s_m": 52000.0}}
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
        page.get_by_role("searchbox", name="找材料").fill("粗面板")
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


def test_changing_the_wall_under_a_paste_on_page_one_records_the_new_walls_scattering(tmp_path: Path, browser: Browser) -> None:
    """複審：01 換初始材質時，貼層背後那一面跟著換；紀錄要換成新那一筆的散射（沒帶就拿掉），不是只丟掉——
    丟掉的話拆掉貼層、原牆基準都掉回預設值，跟沒貼的那一區（換成新那一筆的散射）對不上（#1109 r2-N2 複審）。"""
    document, _ = _zoned_room()
    _write(tmp_path, document)
    library = {"schema_version": "aosr.material_library.v1", "materials": [HARD_SHINY]}
    (tmp_path / "materials.json").write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "designs").mkdir(exist_ok=True)
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM,
              "zones": {"x0": {"a": {"mode": "fixed", "mounted_wall_scattering": OWN}}}}
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps(design), encoding="utf-8")
    record = "() => zoneSetting('x0', 'a').mounted_wall_scattering ?? null"
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        assert page.evaluate(record) == OWN
        _pick(page, "x0", "亮面硬牆")  # 自己做的固定阻抗列上寫名字（老闆 12-04），不再寫「固定阻抗 52,000」
        assert page.evaluate(record) == SHINY
        assert page.evaluate("() => zoneList('x0').find(z => zoneKey(z) === 'b').scattering") == SHINY
        _save_room(page, design=True)
        saved = json.loads((tmp_path / "designs" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert saved["zones"]["x0"]["a"]["mounted_wall_scattering"] == SHINY
        _pick(page, "x0", "一般硬牆面")
        assert page.evaluate(record) is None
        _assert_quiet(watched)


def test_a_same_layers_pick_then_keeping_the_wall_drops_the_picked_scattering(tmp_path: Path, browser: Browser) -> None:
    """第五步複審 H2 的網頁那一半：這一區原牆沒帶散射。選一筆層跟原牆一模一樣、散射 0.83 的成品：設計設定記下「層就是原牆」
    （kept_wall），改回「用初始材質」時送回去，散射拿掉（修前網頁沒記這一格，改回原牆照留 0.83）。"""
    _prepare(tmp_path)
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    scheme = json.loads(path.read_text(encoding="utf-8"))
    zone, = [item for item in scheme["scene"]["surface_zones_by_wall"]["yL"] if item.get("id") == "z1"]
    zone["material"] = wall = BUILT
    zone.pop("scattering", None)
    path.write_text(json.dumps(scheme), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/same_rough", data=SAME_FIXED).ok
        page.reload()
        _open_zone(page)
        page.locator("#zone-panel-mode-fixed").check()
        page.get_by_role("searchbox", name="找材料").fill("同層粗面")
        page.locator("#zone-panel-material-same_rough").click()
        _apply(page)
        picked, setting = page.evaluate(Z1)
        assert picked["material"] == wall and picked["scattering"] == ROUGH, picked
        assert setting.get("kept_wall") is True and "picked_entry" not in setting, setting
        # 同一頁直接再點那一區（不重開方案：重開會在自動存檔前重讀檔案，雲端偶爾那一次改動還沒進檔就被蓋回去）。
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        restored, setting = page.evaluate(Z1)
        assert restored["material"] == wall and "scattering" not in restored, (restored.get("scattering"), setting)
        assert "kept_wall" not in setting, setting
        assert watched.page_errors == []


def test_kept_wall_survives_saving_and_reopening(tmp_path: Path, browser: Browser) -> None:
    """層跟原牆一樣、只換散射：明確存檔再重開，仍記得原牆沒有散射，拆回去要拿掉選料的散射。"""
    _prepare(tmp_path)
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    scheme = json.loads(path.read_text(encoding="utf-8"))
    zone, = [item for item in scheme["scene"]["surface_zones_by_wall"]["yL"] if item.get("id") == "z1"]
    zone["material"] = BUILT
    zone.pop("scattering", None)
    path.write_text(json.dumps(scheme), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/same_rough", data=SAME_FIXED).ok
        page.reload()
        _open_zone(page)
        page.locator("#zone-panel-mode-fixed").check()
        page.get_by_role("searchbox", name="找材料").fill("同層粗面")
        page.locator("#zone-panel-material-same_rough").click()
        _apply(page)
        picked, setting = page.evaluate(Z1)
        assert picked["material"] == BUILT and picked["scattering"] == ROUGH
        assert setting.get("kept_wall") is True
        page.locator("#zone-page-close").click()
        _save(page, design=True)
        saved = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))
        stored = saved["zones"]["yL"]["z1"]
        assert stored["kept_wall"] is True and stored.get("mounted_wall_scattering") is None, stored
        page.reload()
        _open_zone(page)
        picked, setting = page.evaluate(Z1)
        assert picked["scattering"] == ROUGH and setting.get("kept_wall") is True
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        restored, setting = page.evaluate(Z1)
        assert restored["material"] == BUILT and "scattering" not in restored, (restored, setting)
        assert "kept_wall" not in setting and "mounted_wall_scattering" not in setting
        assert watched.page_errors == []
