"""#1109 r2-N4：材料庫一筆固定阻抗直接取代牆面之後，「這間房貼什麼」那一頁要認得是指定材料，不能推成「初始材質」。

修前只看這一區的材料：直接取代的固定阻抗跟原牆一樣是一整塊阻抗，做法鍵算成「保留原牆」，圖上畫成初始材質；
推其他牆面、交給搜尋時也照「不貼」那一組算（Astra 補審第十一批 #1109 r2-N4）。現在照設計設定記的 ``replaced_entry`` 認。"""
import json
from pathlib import Path

from playwright.sync_api import Browser

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_initial_materials_browser import _pick
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_overview_browser import SAMPLE, SAMPLE_DESIGN
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _prepare, _save
from tests.engine.test_gui_zone_page_v2_browser import _open_zone
from tests.engine.test_zone_replaced_entry import SOLID

SHOWN = "() => window.zoneFaceZones('yL').find(item => item.key === 'z1').shown"


def test_a_fixed_impedance_that_replaced_the_wall_is_shown_as_a_picked_material(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/solid_q", data=SOLID).ok
        page.reload()
        _open_zone(page)
        page.locator("#zone-panel-mode-fixed").check()
        page.get_by_role("searchbox", name="找材料").fill("實心板")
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


def test_the_zone_page_still_opens_after_the_recorded_entry_is_edited(tmp_path: Path, browser: Browser) -> None:
    """記著的那一筆後來在材料庫改了（認不出現在那一塊了）：「這間房貼什麼」照樣打得開，那一區照舊標指定材料（#1109 r1-1 審查）。"""
    design = {**SAMPLE_DESIGN, "zones": {"yL": {"z1": {"mode": "fixed", "replaced_entry": "solid_q"}}}}
    _prepare(tmp_path, design)
    scheme = json.loads((tmp_path / "schemes" / f"{SAMPLE}.json").read_text(encoding="utf-8"))
    zone, = [item for item in scheme["scene"]["surface_zones_by_wall"]["yL"] if item.get("id") == "z1"]
    zone["material"] = SOLID["material"]
    (tmp_path / "schemes" / f"{SAMPLE}.json").write_text(json.dumps(scheme), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        edited = {**SOLID, "material": {"kind": "constant_impedance", "impedance_pa_s_m": 6000.0}}
        assert page.request.put(f"{base}/api/materials/solid_q", data=edited).ok
        page.reload()
        _open_zone(page)
        assert page.evaluate(SHOWN) == "fixed"
        assert watched.page_errors == []


def test_changing_the_wall_on_page_one_drops_the_record(tmp_path: Path, browser: Browser) -> None:
    """整面被選上去的那一筆取代過，之後在 01 換了那一面的初始材質：那一塊不再是選上去的，紀錄拿掉（#1109 r1-1 審查）。"""
    _prepare(tmp_path, {**SAMPLE_DESIGN, "zones": {"x0": {"whole_wall": {"mode": "fixed", "replaced_entry": "solid_q"}}}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        assert page.evaluate("() => zoneSetting('x0', 'whole_wall').replaced_entry") == "solid_q"
        _pick(page, "x0", "一般硬牆面")
        assert page.evaluate("() => zoneSetting('x0', 'whole_wall').replaced_entry ?? null") is None
        assert watched.page_errors == []


def test_keeping_the_wall_behind_a_backing_puts_the_replacement_back_with_its_record(tmp_path: Path, browser: Browser) -> None:
    """之前選上去的那一塊換到背後、背後又換成另一筆，再按「保留原牆」：那一塊不是原牆、看不出原牆，這一區整區不動（方案還是背後那一筆、
    設計設定的背後幾格與紀錄都照留，兩份對得上），說一句請選原方案（逐塊審主線第五步 agy 5B-01：修前放回那一塊、記成用初始材質，
    深度上限與原牆基準都繞過；#1109 r1-1 複查要的「兩份對得上」照守）。"""
    replaced = {"kind": "constant_impedance", "impedance_pa_s_m": 7000.0}
    search = {"mode": "search", "allowed": ["glass_wool_48k_50mm", "none"]}
    z1 = {**search, "backing_entry": "solid_q", "backing_wall": replaced, "replaced_entry": "gone_r"}
    _prepare(tmp_path, {**SAMPLE_DESIGN, "zones": {"yL": {"z1": z1}}})
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    scheme = json.loads(path.read_text(encoding="utf-8"))
    zone, = [item for item in scheme["scene"]["surface_zones_by_wall"]["yL"] if item.get("id") == "z1"]
    zone["material"] = SOLID["material"]
    path.write_text(json.dumps(scheme), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/solid_q", data=SOLID).ok
        page.reload()
        _open_zone(page)
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        setting, material = page.evaluate("() => [zoneSetting('yL', 'z1'), zoneList('yL').find(z => zoneKey(z) === 'z1').material]")
        assert material == SOLID["material"]
        assert setting.get("backing_entry") == "solid_q" and setting.get("backing_wall") == replaced, setting
        assert setting.get("mode") == "search" and setting.get("replaced_entry") == "gone_r", setting
        assert "原方案" in page.evaluate("() => zoneNoteText"), page.evaluate("() => zoneNoteText")
        assert watched.page_errors == []
