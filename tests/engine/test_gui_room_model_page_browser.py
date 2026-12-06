"""自訂房間頁（上傳房間模型）在真瀏覽器裡：結果跟著材料走、讀檔失敗留著原來那一份、選單只列那一面用得上的、
頂列與「長方形」回同一份方案（逐塊審主線第五步 g5c 的高：Astra 5-01～5-04、agy R2-01）；起算與輪詢的舊回覆、輪詢斷一次、
畫圖失敗、回聲點提示、3D 拖曳被打斷、伺服器回的不是 JSON、重傳改過的同名檔（#1468 新庚：Astra 5-08②、5-17、5-19，
agy R2-02、R2-05、筆記-1，Fable F-L2、F-L3）。

模型是考卷資料夾裡的測試房（``room_shell_test_room.3dm``），上傳走真的伺服器；低頻計算的起算與輪詢用假回應
（``page.route``），不真的開有限元素。曲線的數字是考卷自己編的。
"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect
import pytest

from aosr.gui.jobs import JobManager
from aosr.gui.material_editor import user_library_path
from aosr.materials.library import builtin_entries, dump_user_library
from tests.engine._input_page_steps import open_example_scheme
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


def test_reselecting_a_material_after_another_tab_updates_it_can_start_the_run(
        browser: Browser, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    template = next(entry for entry in builtin_entries() if entry.id == "glass_wool_48k_50mm")
    mine = template.model_copy(update={"id": "my_panel", "label": "我的吸音板"})
    user_library_path(tmp_path).write_text(dump_user_library((mine,)), encoding="utf-8")
    # 保留真正的快照與版本核對，只拿掉最後啟動重計算的那一步。
    monkeypatch.setattr(JobManager, "start_snapshot", lambda *_args, **_kwargs: {
        "run_id": "a" * 32, "display_text": "計算低頻中"})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        panel = page.locator("#layers select[data-layer='Panel_吸音棉']")
        panel.select_option("my_panel")
        kept = _pick_other(page, "Wall_乳膠漆")
        old_version = panel.locator("option:checked").get_attribute("data-version")
        with _open(browser, base) as other:
            changed = mine.model_copy(update={"label": "另一頁改過的吸音板"})
            response = other.page.request.put(f"{base}/api/materials/my_panel", data=changed.model_dump(mode="json"))
            assert response.status == 200, response.text()
            version = response.json()["version"]
        assert version != old_version
        with page.expect_response("**/api/room-models/*/runs") as refused:
            page.locator("#run").click()
        assert refused.value.status == 400
        expect(page.locator("#state")).to_contain_text("材料已更新，請確認後再算")
        assert page.locator("#layers select[data-layer='Wall_乳膠漆']").input_value() == kept
        panel.select_option("-")
        panel.select_option("my_panel")
        assert panel.locator("option:checked").get_attribute("data-version") == version
        page.route("**/api/room-model-jobs/*", lambda route: _fulfill_json(route, {"status": "running", "text": "計算低頻中"}))
        with page.expect_response("**/api/room-models/*/runs") as started:
            page.locator("#run").click()
        assert started.value.status == 200, started.value.text()
        expect(page.locator("#state")).to_contain_text("計算低頻中")


def test_reselecting_a_material_after_another_tab_updates_it_can_start_the_high_run(
        browser: Browser, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    template = next(entry for entry in builtin_entries() if entry.id == "glass_wool_48k_50mm")
    mine = template.model_copy(update={"id": "my_panel", "label": "我的吸音板"})
    user_library_path(tmp_path).write_text(dump_user_library((mine,)), encoding="utf-8")
    # 保留真正的高音路由、快照與版本核對，只拿掉最後啟動重計算的那一步。
    monkeypatch.setattr(JobManager, "start_snapshot", lambda *_args, **_kwargs: {
        "run_id": "a" * 32, "display_text": "計算高音中"})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        panel = page.locator("#layers select[data-layer='Panel_吸音棉']")
        panel.select_option("my_panel")
        kept = _pick_other(page, "Wall_乳膠漆")
        old_version = panel.locator("option:checked").get_attribute("data-version")
        with _open(browser, base) as other:
            changed = mine.model_copy(update={"label": "另一頁改過的吸音板"})
            response = other.page.request.put(f"{base}/api/materials/my_panel", data=changed.model_dump(mode="json"))
            assert response.status == 200, response.text()
            version = response.json()["version"]
        assert version != old_version
        with page.expect_response("**/api/room-models/*/high-runs") as refused:
            page.locator("#run-high").click()
        assert refused.value.status == 400
        expect(page.locator("#high-state")).to_contain_text("材料已更新，請確認後再算")
        assert refused.value.json()["materials_changed"] is True
        assert page.locator("#layers select[data-layer='Wall_乳膠漆']").input_value() == kept
        panel.select_option("-")
        panel.select_option("my_panel")
        assert panel.locator("option:checked").get_attribute("data-version") == version
        page.route("**/api/room-model-high-jobs/*", lambda route: _fulfill_json(route, {"status": "running", "text": "計算高音中"}))
        with page.expect_response("**/api/room-models/*/high-runs") as started:
            page.locator("#run-high").click()
        assert started.value.status == 200, started.value.text()
        expect(page.locator("#high-state")).to_contain_text("計算高音中")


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
    """Astra 5-02：上傳頁網址帶著方案時，「長方形」與頂列「03」都回那一份，不開最近存的別份。
    （12-05 起 01 的「自訂」留在 01，不再換到這一頁：test_gui_room_shape_browser 守；這一頁直接打網址照舊開得到。）"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path, "opened_one")
        page.goto(f"{base}/room-model?scheme=opened_one")
        assert page.locator("#shape-box").get_attribute("href") == "/?scheme=opened_one"
        page.locator(".app-steps a[href*='step=03']").click()
        page.wait_for_url("**/?*scheme=opened_one*")


# 高音結果：考卷自編、只求畫得出來。兩條一階反射的抵達時間與大小一樣，只差打到哪一面（Wall_木板、Cloud_木板）。
HIGH = {"frequencies_hz": [500.0, 1000.0, 2000.0], "seat": [2.0, 2.0, 1.2], "seconds": 1, "hidden_area_m2": 0.0,
        "speakers": [{"label": "喇叭 1", "position": [1.0, 1.0, 1.2], "blocked": [],
                      "paths": [{"order": 0, "via": [], "t_ms": 4.0, "db": 0.0, "points": [[1.0, 1.0, 1.2], [2.0, 2.0, 1.2]]},
                                {"order": 1, "via": ["Wall_木板"], "t_ms": 10.0, "db": -6.0,
                                 "points": [[1.0, 1.0, 1.2], [1.5, 0.0, 1.2], [2.0, 2.0, 1.2]]},
                                {"order": 1, "via": ["Cloud_木板"], "t_ms": 10.0, "db": -6.0,
                                 "points": [[1.0, 1.0, 1.2], [1.5, 1.5, 2.5], [2.0, 2.0, 1.2]]}],
                      "energy_db": {"direct": [0.0, 0.0, 0.0], "early": [2.0, 1.0, 0.0], "late": [-3.0, -4.0, -5.0],
                                    "total": [3.0, 2.0, 1.0]}}],
        "decay": {"points": [{"t_ms": 10.0, "db": -5.0}, {"t_ms": 60.0, "db": -30.0}], "t60_s": 0.3},
        "layers": [{"name": "Cloud_木板", "color": "#ef8a2e"}, {"name": "Wall_木板", "color": "#6fa8dc"}],
        "triangles": {"Cloud_木板": [[[1.0, 1.0, 2.5], [3.0, 1.0, 2.5], [3.0, 3.0, 2.5]]],
                      "Wall_木板": [[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 3.0]], [[0.0, 0.0, 0.0], [4.0, 0.0, 3.0], [0.0, 0.0, 3.0]]]},
        "solid_layers": ["Cloud_木板"]}


def _fulfill_json(route: Route, body: object, status: int = 200) -> None:
    route.fulfill(status=status, content_type="application/json", body=json.dumps(body))


def _seen(page: Page, held: list[Route], what: str) -> None:
    """等攔下的請求出現（最多約 10 秒）。"""
    for _ in range(500):
        if held:
            return
        page.wait_for_timeout(20)
    raise AssertionError(f"{what}沒有出去")


def _held_first_poll(page: Page, pattern: str, state: dict[str, str], result: object, text: str) -> list[Route]:
    """輪詢那一條：第一次扣住（由考卷斷掉或放行），之後照 ``state["status"]`` 回（done 帶 ``result``）。"""
    held: list[Route] = []

    def job(route: Route) -> None:
        if not held:
            held.append(route)
            return
        body: dict[str, object] = {"status": state["status"], "text": text}
        if state["status"] == "done":
            body["result"] = result
        _fulfill_json(route, body)

    page.route(pattern, job)
    return held


def _fake_high(page: Page, state: dict[str, str]) -> None:
    """高音起算回一個工作代號；輪詢照 ``state["status"]`` 回（done 帶 :data:`HIGH`）。"""
    page.route("**/api/room-models/*/high-runs", lambda route: _fulfill_json(route, {"run_id": "b" * 32, "display_text": "計算高音中"}))

    def job(route: Route) -> None:
        body: dict[str, object] = {"status": state["status"], "text": "計算高音中"}
        if state["status"] == "done":
            body["result"] = HIGH
        _fulfill_json(route, body)

    page.route("**/api/room-model-high-jobs/*", job)


def _high_shown(page: Page, base: str) -> None:
    _uploaded(page, base)
    _fake_high(page, {"status": "done"})
    page.locator("#run-high").click()
    expect(page.locator("#high-body")).to_be_visible(timeout=10_000)
    expect(page.locator("#high-state")).to_have_text("")  # 前提：畫得出來，沒有「畫圖失敗」


def test_a_late_failure_of_the_old_room_does_not_unlock_a_room_that_failed_its_check(browser: Browser, tmp_path: Path) -> None:
    """Astra 5-08②：A 按了算低頻、起算還沒回，換成沒過檢查的 B；A 的起算失敗晚到，不准把 B 的低頻鈕解鎖、不准蓋掉「沒過檢查」。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        with page.expect_response("**/api/room-models") as first:
            _uploaded(page, base)
        broken = {**first.value.json(), "id": "b" * 64, "ok": False,
                  "problems": [{"text": "考卷編的：外殼沒有封閉", "blocking": True}]}
        held: list[Route] = []
        page.route("**/api/room-models/*/runs", lambda route: held.append(route))
        page.locator("#run").click()
        _seen(page, held, "A 的起算")
        page.route("**/api/room-models", lambda route: _fulfill_json(route, broken))
        page.set_input_files("#file", MODEL)
        expect(page.locator("#state")).to_have_text("沒過檢查，不能算")
        expect(page.locator("#run")).to_be_disabled()
        with page.expect_response("**/api/room-models/*/runs"):
            _fulfill_json(held[0], {"error": "考卷故意讓 A 起算失敗"}, status=500)
        page.wait_for_timeout(500)  # 回覆已到：讓頁面接完（接錯了就是解鎖、換字）
        expect(page.locator("#state")).to_have_text("沒過檢查，不能算")
        expect(page.locator("#run")).to_be_disabled()


def test_a_drawing_failure_of_the_low_curve_says_so(browser: Browser, tmp_path: Path) -> None:
    """Astra 5-17：低頻算完、畫曲線拋錯，畫面要說一句，不准空白沒原因。畫圖的程式庫換成一定拋錯的替身。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.route("**/static/vendor/uplot/uPlot.iife.min.js", lambda route: route.fulfill(
            status=200, content_type="text/javascript",
            body='window.uPlot = function () { throw new Error("考卷故意讓畫圖失敗"); };'))
        _uploaded(page, base)
        _fake_runs(page, {"status": "done"})
        page.locator("#run").click()
        expect(page.locator("#state")).to_contain_text("畫圖失敗", timeout=10_000)
        expect(page.locator("#run")).to_be_enabled()


def test_echo_hints_tell_apart_layers_with_the_same_short_name(browser: Browser, tmp_path: Path) -> None:
    """Astra 5-19：回聲點的提示要分得出打到哪一面：Wall_木板、Cloud_木板 不准都寫成「木板」。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _high_shown(page, base)
        titles = page.locator("#high-echo circle title").all_text_contents()
        via = [title.split("  ")[0] for title in titles]
        assert len(titles) == 3 and len(set(via)) == 3, titles


def test_a_dropped_low_poll_keeps_waiting_for_the_run(browser: Browser, tmp_path: Path) -> None:
    """agy R2-02（低頻）：輪詢斷一次（網路瞬斷，含被後一次超車的舊輪詢），後端其實還在算：不准停掉輪詢、解鎖報錯，
    之後算完照樣畫上來。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        state = {"status": "running"}
        page.route("**/api/room-models/*/runs", lambda route: _fulfill_json(route, {"run_id": "a" * 32, "display_text": "計算低頻中"}))
        held = _held_first_poll(page, "**/api/room-model-jobs/*", state, RESULT, "計算低頻中")
        page.locator("#run").click()
        _seen(page, held, "第一次輪詢")
        page.wait_for_timeout(3_500)  # 修前每三秒照樣再問一次（回「還在算」），扣住的那一次被超車
        held[0].abort()
        state["status"] = "done"
        expect(page.locator("#result")).to_be_visible(timeout=10_000)
        expect(page.locator("#run")).to_be_enabled()


def test_a_dropped_high_poll_keeps_waiting_for_the_run(browser: Browser, tmp_path: Path) -> None:
    """agy R2-02（高音）：同上，高音那一支。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        state = {"status": "running"}
        page.route("**/api/room-models/*/high-runs", lambda route: _fulfill_json(route, {"run_id": "b" * 32, "display_text": "計算高音中"}))
        held = _held_first_poll(page, "**/api/room-model-high-jobs/*", state, HIGH, "計算高音中")
        page.locator("#run-high").click()
        _seen(page, held, "第一次輪詢")
        page.wait_for_timeout(2_500)  # 修前每兩秒照樣再問一次（回「還在算」），扣住的那一次被超車
        held[0].abort()
        state["status"] = "done"
        expect(page.locator("#high-body")).to_be_visible(timeout=10_000)
        expect(page.locator("#run-high")).to_be_enabled()


def test_an_interrupted_drag_stops_turning_the_3d_view(browser: Browser, tmp_path: Path) -> None:
    """agy R2-05：拖曳被系統打斷（pointercancel，沒有 pointerup），之後不按鍵滑過畫布，視角不准再跟著轉。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _high_shown(page, base)
        canvas = page.locator("#high-3d")
        canvas.scroll_into_view_if_needed()  # 畫布在預覽圖下面，可能在畫面外：滑鼠只點得到畫面裡的
        box = canvas.bounding_box()
        assert box is not None
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        image = "node => node.toDataURL()"
        before = canvas.evaluate(image)
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 60, y)
        page.mouse.up()
        turned = canvas.evaluate(image)
        assert turned != before  # 控制組：真的拖曳會轉，比圖比得出差別
        page.mouse.move(x, y)
        page.mouse.down()
        canvas.dispatch_event("pointercancel", {"pointerId": 1, "pointerType": "mouse", "isPrimary": True})
        canvas.dispatch_event("pointermove", {"pointerId": 1, "pointerType": "mouse", "isPrimary": True,
                                              "clientX": x + 80, "clientY": y, "buttons": 0})
        after = canvas.evaluate(image)
        page.mouse.up()
        assert after == turned


def test_a_server_error_page_shows_its_status_on_upload(browser: Browser, tmp_path: Path) -> None:
    """agy 筆記-1（低頻那一支的 call）：伺服器回的不是 JSON（502 純文字、代理的錯誤頁），畫面要看得到 502，不准被
    JSON 解析的英文錯誤蓋掉。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.goto(f"{base}/room-model")
        page.route("**/api/room-models", lambda route: route.fulfill(status=502, content_type="text/plain", body="Bad Gateway"))
        page.set_input_files("#file", MODEL)
        expect(page.locator("#state")).to_contain_text("沒讀成")
        expect(page.locator("#state")).to_contain_text("502")


def test_a_server_error_page_shows_its_status_on_high_run(browser: Browser, tmp_path: Path) -> None:
    """agy 筆記-1（高音那一支的 call）：同上，按「算高音」時。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        page.route("**/api/room-models/*/high-runs", lambda route: route.fulfill(status=502, content_type="text/plain", body="Bad Gateway"))
        page.locator("#run-high").click()
        expect(page.locator("#run-high")).to_be_enabled()
        expect(page.locator("#high-state")).to_contain_text("502")


def test_changing_a_material_while_the_run_is_being_started_says_so(browser: Browser, tmp_path: Path) -> None:
    """Fable F-L2：按了「算低頻」、起算的回覆還在路上時改材料，畫面要說一句「材料改了」；回覆回來不接、不默默作廢。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        held: list[Route] = []
        page.route("**/api/room-models/*/runs", lambda route: held.append(route))
        page.locator("#run").click()
        _seen(page, held, "起算")
        _pick_other(page, "Wall_乳膠漆")
        with page.expect_response("**/api/room-models/*/runs"):
            _fulfill_json(held[0], {"run_id": "a" * 32, "display_text": "計算低頻中"})
        expect(page.locator("#state")).to_contain_text("材料改了")
        expect(page.locator("#run")).to_be_enabled()


def test_a_reloaded_edited_file_keeps_the_materials_picked_by_layer_name(browser: Browser, tmp_path: Path) -> None:
    """Fable F-L3：在 Rhino 改過、同檔名再上傳，內容變了代號跟著變；同名圖層選好的材料要帶過去，並說一句。
    改過的那一份用第一次的回覆換個代號假造（只有一個測試房檔）。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        with page.expect_response("**/api/room-models") as first:
            _uploaded(page, base)
        picked = _pick_other(page, "Wall_乳膠漆")
        edited = {**first.value.json(), "id": "e" * 64}
        page.route("**/api/room-models", lambda route: _fulfill_json(route, edited))
        page.set_input_files("#file", MODEL)
        page.wait_for_function(f"document.getElementById('model').dataset.id === '{'e' * 64}'")
        assert page.locator("#layers select[data-layer='Wall_乳膠漆']").input_value() == picked
        expect(page.locator("#state")).to_contain_text("帶過來")


def test_changing_a_material_while_the_high_run_is_being_started_says_so(browser: Browser, tmp_path: Path) -> None:
    """高音那一支的 F-L2（協調方 12-04 加進新庚）：按了「算高音」、起算的回覆還在路上時改材料，畫面要說一句「材料改了」；
    回覆回來不接、不默默作廢。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        held: list[Route] = []
        page.route("**/api/room-models/*/high-runs", lambda route: held.append(route))
        page.locator("#run-high").click()
        _seen(page, held, "高音起算")
        _pick_other(page, "Wall_乳膠漆")
        with page.expect_response("**/api/room-models/*/high-runs"):
            _fulfill_json(held[0], {"run_id": "b" * 32, "display_text": "計算高音中"})
        expect(page.locator("#high-state")).to_contain_text("材料改了")
        expect(page.locator("#run-high")).to_be_enabled()


def _upload_as(page: Page, name: str) -> None:
    """用指定的檔名上傳同一份測試房（考卷要的是「檔名不同、內容相同」）。"""
    page.set_input_files("#file", {"name": name, "mimeType": "application/octet-stream", "buffer": MODEL.read_bytes()})


def test_materials_carried_onto_the_same_content_drop_the_results_of_the_old_materials(browser: Browser, tmp_path: Path) -> None:
    """sol 審查 1：A 選了吸音材料；B（另一個檔名、內容不同）不改材料、以硬牆開算低頻與高音；最後把與 B 內容完全相同的
    檔案用 A 的檔名上傳——材料會被帶到 B，但代號仍是 B：帶過來的材料實際改了，低頻與高音的起算、輪詢與結果都要放掉。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        with page.expect_response("**/api/room-models") as first:
            _uploaded(page, base)
        picked = _pick_other(page, "Wall_乳膠漆")
        other = {**first.value.json(), "id": "b" * 64}
        page.route("**/api/room-models", lambda route: _fulfill_json(route, other))
        _upload_as(page, "other.3dm")
        page.wait_for_function(f"document.getElementById('model').dataset.id === '{'b' * 64}'")
        low, high = {"status": "running"}, {"status": "done"}
        _fake_runs(page, low)
        _fake_high(page, high)
        page.locator("#run").click()
        page.locator("#run-high").click()
        expect(page.locator("#high-body")).to_be_visible(timeout=10_000)
        _upload_as(page, MODEL.name)  # 與 B 內容相同、檔名回到 A 的那一個
        page.wait_for_function(f"[...document.querySelectorAll('#layers select')].some((s) => s.value === '{picked}')")
        low["status"] = "done"
        page.wait_for_timeout(4_000)  # 輪詢三秒一次：硬牆那一跑算完了也不准畫上來
        expect(page.locator("#result")).to_be_hidden()
        expect(page.locator("#high-body")).to_be_hidden()
        expect(page.locator("#state")).to_contain_text("材料改了")
        expect(page.locator("#run")).to_be_enabled()


def test_a_carried_material_that_no_longer_exists_is_named_not_claimed(browser: Browser, tmp_path: Path) -> None:
    """sol 審查 2（材料被刪）：上一版選的材料在這一份已經不存在，這一層回到硬牆；畫面要點名圖層與原因，
    不准照舊宣稱「照上一版帶過來」。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        with page.expect_response("**/api/room-models") as first:
            _uploaded(page, base)
        original = first.value.json()
        picked = _pick_other(page, "Wall_乳膠漆")
        edited = {**original, "id": "e" * 64, "choices": [c for c in original["choices"] if c["key"] != picked]}
        page.route("**/api/room-models", lambda route: _fulfill_json(route, edited))
        page.set_input_files("#file", MODEL)
        page.wait_for_function(f"document.getElementById('model').dataset.id === '{'e' * 64}'")
        assert page.locator("#layers select[data-layer='Wall_乳膠漆']").input_value() == "-"
        expect(page.locator("#state")).to_contain_text("Wall_乳膠漆")
        expect(page.locator("#state")).to_contain_text("不存在")
        expect(page.locator("#state")).not_to_contain_text("帶過來")


def test_a_carried_material_the_new_faces_cannot_take_is_named_not_claimed(browser: Browser, tmp_path: Path) -> None:
    """sol 審查 2（面別改變）：上一版選的是只鋪地板的那一筆，這一份的圖層變成天花板的面、那一筆不再適用，
    這一層回到硬牆；畫面要點名圖層與原因，不准照舊宣稱「照上一版帶過來」。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        with page.expect_response("**/api/room-models") as first:
            _uploaded(page, base)
        original = first.value.json()
        page.locator("#layers select[data-layer='Floor_木地板']").select_option("wood_floor_on_joists")
        ceiling = next(layer for layer in original["layers"] if layer["name"] == "Ceiling_石膏板")
        edited = {**original, "id": "f" * 64,
                  "layers": [{**layer, "faces": ceiling["faces"]} if layer["name"] == "Floor_木地板" else layer
                             for layer in original["layers"]]}
        page.route("**/api/room-models", lambda route: _fulfill_json(route, edited))
        page.set_input_files("#file", MODEL)
        page.wait_for_function(f"document.getElementById('model').dataset.id === '{'f' * 64}'")
        assert page.locator("#layers select[data-layer='Floor_木地板']").input_value() == "-"
        expect(page.locator("#state")).to_contain_text("Floor_木地板")
        expect(page.locator("#state")).not_to_contain_text("帶過來")


def test_an_empty_file_list_does_nothing(browser: Browser, tmp_path: Path) -> None:
    """逐塊審主線第五步 Astra 5-18（銷帳題，主線已修，這一題守住）：選檔視窗按取消（選檔格發出空的 FileList）時
    不出錯、不送請求；畫面上原來那一份、選好的材料與低頻、高音兩顆按鈕都照舊。"""
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _uploaded(page, base)
        picked = _pick_other(page, "Wall_乳膠漆")
        calls: list[str] = []

        def refuse(route: Route) -> None:
            calls.append(route.request.url)
            _fulfill_json(route, {"error": "考卷故意：空的選檔不該送出請求"}, status=400)

        page.route("**/api/room-models", refuse)
        page.evaluate("""() => {
            const input = document.getElementById("file");
            input.files = new DataTransfer().files;  // 空的 FileList：選檔視窗按取消
            input.dispatchEvent(new Event("change", {bubbles: true}));
        }""")
        page.wait_for_timeout(500)
        assert not calls
        expect(page.locator("#state")).not_to_contain_text("讀取中")  # 沒有檔案就該直接收手，不該開始讀
        expect(page.locator("#state")).not_to_contain_text("沒讀成")
        expect(page.locator("#model")).to_be_visible()
        assert page.locator("#layers select[data-layer='Wall_乳膠漆']").input_value() == picked
        expect(page.locator("#run")).to_be_enabled()
        expect(page.locator("#run-high")).to_be_enabled()
