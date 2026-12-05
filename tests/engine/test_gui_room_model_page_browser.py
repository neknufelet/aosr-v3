"""自訂房間頁（上傳房間模型）在真瀏覽器裡：結果跟著材料走、讀檔失敗留著原來那一份、選單只列那一面用得上的、
頂列與「長方形」回同一份方案（逐塊審主線第五步 g5c 的高：Astra 5-01～5-04、agy R2-01）。

模型是考卷資料夾裡的測試房（``room_shell_test_room.3dm``），上傳走真的伺服器；低頻計算的起算與輪詢用假回應
（``page.route``），不真的開有限元素。曲線的數字是考卷自己編的。
"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._input_page_steps import open_example_scheme
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser

MODEL = Path(__file__).parent / "data" / "room_shell_test_room.3dm"
RESULT = {"frequencies_hz": [20.0, 300.0], "curves": [{"label": "主位", "spl_db": [80.0, 82.0]}], "modes_hz": [43.0],
          "mesh_svg": "", "mesh": {"tetrahedra": 10, "volume_m3": 70.0}, "seconds": 1}


def _uploaded(page: Page, base: str) -> None:
    page.goto(f"{base}/room-model")
    page.set_input_files("#file", MODEL)
    page.wait_for_function("!document.getElementById('model').hidden && document.getElementById('model').dataset.id")


def _fake_runs(page: Page, state: dict[str, str]) -> None:
    """起算回一個工作代號；輪詢照 ``state["status"]`` 回（done 帶考卷自編的曲線）。"""
    page.route("**/api/room-models/*/runs", lambda route: route.fulfill(
        status=200, content_type="application/json", body=json.dumps({"run_id": "a" * 32, "display_text": "計算低頻中"})))

    def job(route: Route) -> None:
        body: dict[str, object] = {"status": state["status"], "text": "計算低頻中"}
        if state["status"] == "done":
            body["result"] = RESULT
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    page.route("**/api/room-model-jobs/*", job)


def _pick_other(page: Page, layer: str) -> str:
    """把那一層換成選單裡硬牆以外的第一筆，回那一筆的代號。"""
    select = page.locator(f"#layers select[data-layer='{layer}']")
    value = select.evaluate("node => [...node.options].find(option => option.value !== '-').value")
    select.select_option(value)
    return str(value)


def test_changing_a_material_drops_the_curve_of_the_old_materials(browser: Browser, tmp_path: Path) -> None:
    """Astra 5-01：算完低頻再改材料，畫著的是上一組材料的曲線：拿掉、說一句；算到一半改材料，舊的那一跑算完也不畫。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        state = {"status": "done"}
        _fake_runs(page, state)
        page.locator("#run").click()
        expect(page.locator("#result")).to_be_visible(timeout=10_000)
        _pick_other(page, "Wall_乳膠漆")
        expect(page.locator("#result")).to_be_hidden()
        expect(page.locator("#state")).to_contain_text("材料改了")
        state["status"] = "running"
        page.locator("#run").click()
        expect(page.locator("#state")).to_contain_text("計算低頻中")
        page.locator("#layers select[data-layer='Wall_乳膠漆']").select_option("-")
        state["status"] = "done"
        page.wait_for_timeout(4_000)  # 輪詢三秒一次：舊的那一跑已經算完，也不准畫上來
        expect(page.locator("#result")).to_be_hidden()
        expect(page.locator("#run")).to_be_enabled()


def test_a_failed_upload_keeps_the_room_and_the_materials_picked(browser: Browser, tmp_path: Path) -> None:
    """Astra 5-03：選好材料之後換一個檔、讀不成：原來那一份照舊在（模型、選好的材料、算低頻鈕），說一句沒讀成。
    agy R2-01：讀完選檔格清空，在 Rhino 改完存回同一個檔名再選一次才會再讀。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        assert page.locator("#file").input_value() == ""
        picked = _pick_other(page, "Wall_乳膠漆")
        page.route("**/api/room-models", lambda route: route.fulfill(
            status=400, content_type="application/json", body=json.dumps({"error": "考卷故意讓這一次讀不成"})))
        page.set_input_files("#file", MODEL)
        expect(page.locator("#state")).to_contain_text("沒讀成")
        expect(page.locator("#model")).to_be_visible()
        assert page.locator("#layers select[data-layer='Wall_乳膠漆']").input_value() == picked
        expect(page.locator("#run")).to_be_enabled()
        page.unroute("**/api/room-models")
        page.set_input_files("#file", MODEL)  # 同一份再讀成：選好的材料照留
        expect(page.locator("#state")).not_to_contain_text("沒讀成")
        assert page.locator("#layers select[data-layer='Wall_乳膠漆']").input_value() == picked


def test_each_layer_lists_only_what_its_face_can_take(browser: Browser, tmp_path: Path) -> None:
    """Astra 5-04：只鋪地板的那一筆不列在天花那一層，地板那一層有；造型（雲板）不限。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)

        def values(layer: str) -> list[str]:
            return list(page.locator(f"#layers select[data-layer='{layer}'] option").evaluate_all("nodes => nodes.map(n => n.value)"))

        assert "wood_floor_on_joists" not in values("Ceiling_石膏板")
        assert "wood_floor_on_joists" in values("Floor_木地板")
        assert "wood_floor_on_joists" in values("Cloud_木板")


def test_the_upload_page_goes_back_to_the_scheme_that_was_open(browser: Browser, tmp_path: Path) -> None:
    """Astra 5-02：01 按「自訂」帶上開著的那一份；上傳頁的「長方形」與頂列「03」都回那一份，不開最近存的別份。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path, "opened_one")
        in_step(page, "#room-upload").click()
        page.wait_for_url("**/room-model?scheme=opened_one")
        assert page.locator("#shape-box").get_attribute("href") == "/?scheme=opened_one"
        page.locator(".app-steps a[href*='step=03']").click()
        page.wait_for_url("**/?*scheme=opened_one*")
