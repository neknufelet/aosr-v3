"""牆名跟著方案走（#1134）：前牆照 /search-start 前牆預設那一條推（喇叭中點最近的牆），左右是面向前牆時的左右。

109 part2d 的擺位當考卷（左喇叭 y 0.94、主位面向 x0）：x0＝前牆、xL＝後牆、y0＝左牆、yL＝右牆。
同一間房轉 90、180、270 度再考一次——只考 109 分不出「推出來的」與「寫死 x0＝前牆」。
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.labels import WALLS
from aosr.gui.wall_words import draft_wall_words, front_wall, wall_words
from aosr.reporting.scheme import Scheme
from tests.engine._furniture_cases import reference_document
from tests.engine._input_page_steps import no_autosave, open_example_scheme, press_save, put_room_directly, reveal
from tests.engine._surface_zone_cases import ROOM_109, room109_document
from tests.engine.test_gui_browser import _assert_quiet, _assert_quiet_but_plan_refused, _open, _serve, browser
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _data, _jobs
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_elevation_browser import _drag
from tests.engine._input_step import in_step

# 109 part2d 存檔裡的喇叭與主位（公尺）。
LEFT_109 = (0.36810808858895405, 0.937648486381631)
RIGHT_109 = (0.36810808858895405, 3.4822329683114788)
PRIMARY_109 = (2.3865101734352736, 2.209940727346555)
Doc = dict[str, object]


def _part2d_layout() -> Doc:
    """109 號房、part2d 的喇叭與主位；周圍點跟著主位平移。"""
    document = room109_document("part2d-layout")
    speakers = cast(dict[str, dict[str, float]], document["speakers"])
    for name, (x, y) in (("left", LEFT_109), ("right", RIGHT_109)):
        speakers[name]["x"], speakers[name]["y"] = x, y
    points = cast(list[dict[str, object]], cast(Doc, document["receiver_set"])["points"])
    primary = next(cast(list[float], point["position_m"]) for point in points if point["role"] == "primary")
    dx, dy = PRIMARY_109[0] - primary[0], PRIMARY_109[1] - primary[1]
    for point in points:
        position = cast(list[float], point["position_m"])
        point["position_m"] = [position[0] + dx, position[1] + dy, position[2]]
    return document


def _turned(document: Doc, quarter_turns: int) -> Scheme:
    """整間房連喇叭、座位逆時針轉 90 度 × 次數（左右手不變，不是鏡像）：(x, y) → (Ly − y, x)，房間長寬互換。"""
    for _ in range(quarter_turns % 4):
        room = cast(dict[str, float], cast(Doc, document["scene"])["room_m"])
        ly = room["Ly"]

        def turn(x: float, y: float, ly: float = ly) -> tuple[float, float]:
            return ly - y, x

        for point in cast(dict[str, dict[str, float]], document["speakers"]).values():
            point["x"], point["y"] = turn(point["x"], point["y"])
        for receiver in cast(list[dict[str, object]], cast(Doc, document["receiver_set"])["points"]):
            position = cast(list[float], receiver["position_m"])
            receiver["position_m"] = [*turn(position[0], position[1]), position[2]]
        room["Lx"], room["Ly"] = room["Ly"], room["Lx"]
    return Scheme.model_validate(document)


def test_part2d_layout_names_x0_front_y0_left() -> None:
    names = wall_words(_turned(_part2d_layout(), 0))
    assert names == {"floor": "地板", "ceiling": "天花", "x0": "前牆", "xL": "後牆", "y0": "左牆", "yL": "右牆"}


@pytest.mark.parametrize(("turns", "front", "back", "left", "right"), [
    (1, "y0", "yL", "xL", "x0"), (2, "xL", "x0", "yL", "y0"), (3, "yL", "y0", "x0", "xL")])
def test_turned_room_moves_every_name_with_the_layout(turns: int, front: str, back: str, left: str, right: str) -> None:
    scheme = _turned(_part2d_layout(), turns)
    names = wall_words(scheme)
    assert (names[front], names[back], names[left], names[right]) == ("前牆", "後牆", "左牆", "右牆")
    # 獨立核一次「左」：左聲道喇叭離左牆比離右牆近（不經過 LEFT_OF 那張表）。
    room = scheme.scene.room_m
    speaker = scheme.speakers["left"]
    distance = {"x0": speaker.x, "xL": room.Lx - speaker.x, "y0": speaker.y, "yL": room.Ly - speaker.y}
    assert distance[left] < distance[right]


def test_names_fall_back_to_coordinates_when_the_two_rules_disagree_or_tie() -> None:
    # 主位坐在喇叭和最近那面牆之間：喇叭靠 x0，人卻面向 +x，兩套說法不同 → 不挑一套。
    document = _part2d_layout()
    for receiver in cast(list[dict[str, object]], cast(Doc, document["receiver_set"])["points"]):
        position = cast(list[float], receiver["position_m"])
        receiver["position_m"] = [position[0] - 2.2, position[1], position[2]]
    behind = Scheme.model_validate(document)
    assert front_wall(behind) is None and wall_words(behind) == WALLS
    # 喇叭中點離 x0 與 y0 一樣近：平手不猜。
    tied = _part2d_layout()
    speakers = cast(dict[str, dict[str, float]], tied["speakers"])
    middle_y = (speakers["left"]["y"] + speakers["right"]["y"]) / 2
    for point in speakers.values():
        point["x"] = middle_y
    room = cast(dict[str, float], cast(Doc, tied["scene"])["room_m"])
    assert room == ROOM_109
    assert wall_words(Scheme.model_validate(tied)) == WALLS


def test_input_preview_hands_the_page_the_names(tmp_path: Path) -> None:
    """首頁表單每改一格就問的那一支帶牆名（#1699 起俯視圖畫圖用的前牆與四面牆名另由 /api/plan 帶，凍結答案那題單獨核這兩鍵）。"""
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://localhost")
    document = _turned(_part2d_layout(), 2).model_dump(mode="json")
    preview = client.post("/api/input-preview", json=document)
    assert preview.status_code == 200, preview.text
    names = preview.json()["wall_names"]
    assert (names["xL"], names["x0"], names["yL"], names["y0"]) == ("前牆", "後牆", "左牆", "右牆")


def test_home_form_renames_walls_when_the_speakers_move_to_the_other_end(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        # 範例（參考房範本存成的那一份）喇叭靠 x0、主位面向 x0。
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("前牆材料")
        expect(in_step(page, "#wall-editor-y0")).to_contain_text("左牆材料")
        # #1265 單元 3 起牆名鈕寫「牆名＋幾區」：牆名在鈕裡的 .wall-name。
        expect(in_step(page, "#elevation-wall-xL .wall-name")).to_have_text("C 後牆")
        # 兩支喇叭搬到主位另一邊、靠 xL：前後左右整組換過來，表單與立面圖按鈕都跟著改。
        for name in ("left", "right"):
            reveal(page, f"#speaker-{name}-x").fill("5")
        expect(in_step(page, "#wall-editor-xL")).to_contain_text("前牆材料")
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("後牆材料")
        expect(in_step(page, "#wall-editor-yL")).to_contain_text("左牆材料")
        expect(in_step(page, "#elevation-wall-y0 .wall-name")).to_have_text("B 右牆")
        expect(page.locator("#scatter-xL").locator("xpath=..")).to_contain_text("前牆散射")
        # 重畫牆面表單會清空「約 ρc 的幾倍」那幾格：換名之後要重問、填回來（審查實測三次都被洗掉）。
        expect(page.locator("#multiple-x0")).to_contain_text("ρc")
        _assert_quiet(watched)


def _late_rename(page: Page) -> list[Route]:
    """清空寬 Ly，把伺服器回的牆名扣在路上（房間不完整推不出前牆，回的是座標名）；回傳扣住的那一份。
    #1264 第四刀起畫面上填空不改房間，直接清藏著的那一格。"""
    held: list[Route] = []
    page.route("**/api/input-preview", lambda route: held.append(route))
    with page.expect_request("**/api/input-preview"):
        put_room_directly(page, "Ly", "")
    return held


def _arrive(page: Page, held: list[Route]) -> None:
    """放行扣住的那一份，等頁面收下（牆名表換成座標名）。"""
    with page.expect_response("**/api/input-preview"):
        held[0].continue_()
    _release(held[1:])  # 後面又扣到的幾份也放掉，再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
    page.unroute("**/api/input-preview")
    page.wait_for_function("() => wallNames.x0 === 'x 起點牆'")


def test_a_late_rename_never_swaps_the_wall_box_being_typed_in(tmp_path: Path, browser: Browser) -> None:
    # #1145：換名那份回覆晚到時，人已經點進地板阻抗那一格。以前整排牆面表單當場重畫、那一格被換掉，
    # 下一個按鍵落到頁面本身：清空沒清到、打的字沒進去（雲端首頁另存考卷兩種偶發紅都是這樣來的）。
    # 現在游標在牆面表單裡就先不換名，在表單裡換格也不換；離開表單（包括直接去按按鈕）才換，打的字照留。
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("前牆材料")
        # #1265 單元 3 起牆面表單只露選中那一面、收在第 2 段「換原本的牆」裡：先選地板、打開（換名還沒扣住，不影響下面考的）。
        reveal(page, "#wall-floor")
        held = _late_rename(page)
        floor = in_step(page, "#wall-floor")
        floor.focus()
        floor.select_text()
        box = floor.element_handle()
        _arrive(page, held)
        assert box.evaluate("node => node.isConnected && node === document.activeElement")
        page.keyboard.press("Delete")
        assert floor.input_value() == ""
        page.keyboard.insert_text("2000")
        assert floor.input_value() == "2000"
        # 用滑鼠點表單裡的另一格（瀏覽器自己換焦點，不是程式呼叫 focus()）：點到的那一格也不准被換掉。
        # #1265 單元 3 起只露選中那一面的表單、別面的格子點不到：改點同一面的「地板材料」選單（點它的標籤字，
        # 點選單本身會打開下拉、接著的 Tab 落不到表單）。
        kind = page.locator("#material-kind-floor").element_handle()
        page.locator("#material-kind-floor").locator("xpath=..").click(position={"x": 4, "y": 4})
        assert kind.evaluate("node => node.isConnected && node === document.activeElement")
        assert box.evaluate("node => node.isConnected")
        # 用 Tab 換到表單裡的下一格（沒有按著滑鼠）：一樣不算離開。（單元 3 起：從材料選單換回同一面的阻抗格。）
        page.keyboard.press("Tab")
        assert box.evaluate("node => node.isConnected && node === document.activeElement")
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("前牆材料")
        # 從牆面表單直接去按頂條（#1265 單元 6 起沒有「檢查」鈕；存檔前照樣先做同一次圖面檢查）：那一下照樣按得到，
        # 按的時候換名，表單的值是剛打的那個。11-30 拿掉「儲存」鈕之後拿鎖存檔由頁面程式直接叫（press_save），
        # 不經滑鼠、焦點不會離開表單：先照真的滑鼠按一下頁底存檔狀態那一格（離開表單），再叫存檔。以前只靠鎖頁把焦點擠掉，
        # 擠不擠得掉看瀏覽器下一次重畫趕不趕在存檔做完之前，雲端偶發紅（#1443）。
        page.locator("#messages").evaluate("node => { node.textContent = ''; }")
        page.locator("#save-state").click()
        press_save(page)
        expect(page.locator("#messages")).to_have_text("寬 Ly（公尺）：空著沒填")
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("x 起點牆材料")
        assert floor.input_value() == "2000"
        # 換過名就沒有擱著的了：再點進來、再離開，不准又整排重畫一次。
        again = floor.element_handle()
        floor.click()
        press_save(page)
        # 放開滑鼠時排的那一次（setTimeout 0）先跑完：同樣延遲的計時器照排進去的先後跑。
        page.evaluate("() => new Promise(resolve => setTimeout(resolve, 0))")
        assert again.evaluate("node => node.isConnected")
        assert all("422" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_a_click_on_a_wall_label_while_a_rename_waits_lands_in_its_box(tmp_path: Path, browser: Browser) -> None:
    # 複查實測：換名擱著時點表單裡另一格的標籤字，以前在按下那一刻就重畫，標籤被換掉、那一下沒點到，
    # 焦點落到頁面本身、接著打的字落空。現在滑鼠按著不重畫，放開、點完才看游標在哪。
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("前牆材料")
        # #1265 單元 3 起牆面表單只露選中那一面、收在第 2 段「換原本的牆」裡：先選地板、打開（換名還沒扣住，不影響下面考的）。
        reveal(page, "#wall-floor")
        held = _late_rename(page)
        in_step(page, "#wall-floor").focus()
        _arrive(page, held)
        # #1265 單元 3 起只露選中那一面的表單：表單裡另一格的標籤字改用同一面「地板材料」那一格的。
        page.locator("#material-kind-floor").locator("xpath=..").click(position={"x": 4, "y": 4})
        assert page.evaluate("() => document.activeElement.id") == "material-kind-floor"
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("前牆材料")
        # 點表單外不能聚焦的地方（區塊標題）離開：放開之後換名，頁面不出錯。（單元 3 起牆面表單住在第 2 段「牆上切區」，
        # 標題換成那一段的。）
        in_step(page, "#wall-step-title").click()
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("x 起點牆材料")
        _assert_quiet_but_plan_refused(watched)


def test_the_bottom_calculate_button_pressed_from_the_wall_form_on_a_narrow_window_checks_and_renames_after(
        tmp_path: Path, browser: Browser) -> None:
    """600 寬、換名扣在牆面表單裡時，直接按頁底「照現在牆上貼的算一次」：按得到、那一下先做圖面檢查（寬 Ly 空著就不存、
    不開算，訊息列寫原因），放開之後換名才落地。

    這一題原本考「按著先不換」：換名讓牆名折行、下面的鈕往下移，按下與放開之間重畫就按到別處（按的是牆面表單底下的「檢查」）。
    #1265 單元 6 拿掉「檢查」之後找過：600 寬換名落地時位置會變的鈕只剩立面圖那排牆名鈕（焦點進那一區換名本來就先不換，
    考不到這一道）；頂條、第 1 段、第 2 段右欄、頁底那條都不動（#1265 單元 6 實測）。
    所以「按著先不換」這一道改由點標籤字那一題（test_a_click_on_a_wall_label_while_a_rename_waits_lands_in_its_box）守，
    這一題只考上面那幾件。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=600) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        # 這一題考按下那一下寫的訊息；自動存檔每秒那一次的圖面檢查也會把同一句寫回訊息列（雲端慢時寫在清掉之後），先關掉。
        no_autosave(page)
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("前牆材料")
        check = in_step(page, "#calculate")
        assert check.evaluate("""node => !node.closest('#walls, #elevation-panel')
          && Boolean(document.getElementById('walls').compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING)""")
        # #1265 單元 3 起牆面表單只露選中那一面、收在第 2 段「換原本的牆」裡：先選地板、打開（換名還沒扣住，不影響下面考的）。
        reveal(page, "#wall-floor")
        held = _late_rename(page)
        in_step(page, "#wall-floor").focus()
        _arrive(page, held)
        walls, button = in_step(page, "#walls").bounding_box(), check.bounding_box()
        assert walls is not None and button is not None and button["y"] >= walls["y"] + walls["height"]
        # #1265 單元 6 起寬 Ly 一離開就自動檢查、訊息列已經寫了那一句：等那一次回來、清掉訊息列，下面那一句才是按的那一下寫的。
        page.wait_for_function("document.getElementById('check-state').dataset.kind !== 'pending'")
        page.locator("#messages").evaluate("node => { node.textContent = ''; }")
        assert page.locator("#messages").inner_text() != "寬 Ly（公尺）：空著沒填"
        check.click()
        expect(page.locator("#messages")).to_have_text("寬 Ly（公尺）：空著沒填")
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("x 起點牆材料")
        # 寬 Ly 空著，檢查照設計回 422：離開那一格的自動檢查一次、按的那一下一次；主控台每一條都要對上一次，頁面不准有錯。
        _assert_quiet_but_plan_refused(watched)


def test_a_rename_waits_while_the_pointer_is_down_and_a_cancelled_press_releases_it(tmp_path: Path,
                                                                                      browser: Browser) -> None:
    # 按著（拖框、按住捲動）的時候離開也先不換；觸控被瀏覽器收回（pointercancel，不會有放開）一樣算放開，換名不准卡住。
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("前牆材料")
        # #1265 單元 3 起牆面表單只露選中那一面、收在第 2 段「換原本的牆」裡：先選地板、打開（換名還沒扣住，不影響下面考的）。
        reveal(page, "#wall-floor")
        held = _late_rename(page)
        in_step(page, "#wall-floor").focus()
        _arrive(page, held)
        page.evaluate("() => document.dispatchEvent(new PointerEvent('pointerdown'))")
        # 離開牆面表單、落到同一步（03 貼什麼）頁底那顆：房間尺寸 #1342 起在 01，換步要按頂列，那一下就是放開了。
        page.locator("#calculate").focus()
        expect(page.locator("#wall-editor-x0")).to_contain_text("前牆材料")
        page.evaluate("() => document.dispatchEvent(new PointerEvent('pointercancel'))")
        expect(in_step(page, "#wall-editor-x0")).to_contain_text("x 起點牆材料")
        _assert_quiet_but_plan_refused(watched)


def test_a_late_rename_never_swaps_the_elevation_box_being_typed_in(tmp_path: Path, browser: Browser) -> None:
    # 換名也重畫立面圖（按鈕與選取框那幾格都在那一區）：游標在立面圖裡一樣先不換，離開才換。
    # 以前用這一面的總厚度那一格考；那一格拿掉了（深度只在每一區設，老闆 11-29），改用選取框的「寬」。
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        in_step(page, "#elevation-wall-x0").click()
        room = cast(dict[str, float], page.evaluate("scheme.scene.room_m"))
        _drag(page, room["Ly"], room["Lz"], (0.3, 0.3), (1.3, 1.3))
        page.wait_for_function("() => zoneLimitsShown === zoneLimitsGeneration")
        in_step(page, "#elevation [data-zone-id=z1] rect").click()
        expect(in_step(page, "#elevation-width")).to_be_visible()
        # 換名改由喇叭搬到對面牆觸發（房間完整、立面圖照畫；清空寬會讓立面圖整個畫不出來，選取框那幾格也不在）。
        held: list[Route] = []
        page.route("**/api/input-preview", lambda route: held.append(route))
        with page.expect_request("**/api/input-preview"):
            page.evaluate("""room => { for (const box of document.querySelectorAll('#speakers input[id$="-x"]')) {
                box.value = String(room.Lx - 1); box.dispatchEvent(new Event('input', {bubbles: true})); } }""", room)
        depth = in_step(page, "#elevation-width")
        depth.focus()
        box = depth.element_handle()
        with page.expect_response("**/api/input-preview"):
            held[0].continue_()
        _release(held[1:])  # 兩支喇叭各觸發一次：後面那幾份也放掉，再拿掉攔截（同 _arrive）
        page.unroute("**/api/input-preview")
        page.wait_for_function("() => wallNames.x0 === '後牆'")
        assert box.evaluate("node => node.isConnected && node === document.activeElement")
        expect(in_step(page, "#elevation-wall-x0 .wall-name")).to_have_text("A 前牆")
        in_step(page, "#room-min-Lx").focus()
        expect(in_step(page, "#elevation-wall-x0 .wall-name")).to_have_text("C 後牆")
        _assert_quiet_but_plan_refused(watched)


def test_a_draft_with_a_bad_wall_value_still_names_walls_and_its_problem_says_front_wall(tmp_path: Path) -> None:
    """別格填錯（x0 阻抗填負的）不影響前後左右；同一頁的檢查訊息跟表單同一套叫法。"""
    document = reference_document()
    walls = cast(dict[str, float], cast(Doc, document["scene"])["impedance_pa_s_per_m_by_wall"])
    walls["x0"] = -5.0
    assert draft_wall_words(document)["x0"] == "前牆"
    # 存檔名稱清空（準備改名）、用途清空、密度填錯：一樣叫前牆（審查實測這幾樣都會整組退回座標名）。
    renaming = reference_document()
    renaming["scheme_id"], renaming["purpose"] = "", ""
    cast(Doc, renaming["scene"])["density_kg_m3"] = -1.0
    del cast(Doc, renaming["scene"])["sound_speed_m_s"]
    del renaming["source_model"]
    assert draft_wall_words(renaming)["x0"] == "前牆"
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://localhost")
    problems = cast(list[dict[str, str]], client.post("/api/validate", json=document).json()["problems"])
    texts = [problem["text"] for problem in problems]
    assert any(text.startswith("前牆阻抗") for text in texts), texts
    assert not any("x 起點牆" in text for text in texts), texts
    # 房間、喇叭、座位本身壞了才退回座標名。
    del document["speakers"]
    assert draft_wall_words(document) == WALLS


def test_gradient_preview_and_each_job_use_their_own_scheme_names(tmp_path: Path) -> None:
    """第三階段頁：預覽帶選的那份方案的牆名；工作清單跨方案，每一跑用自己那份快照的牆名。"""
    data_dir = _data(tmp_path)
    jobs = _jobs(data_dir, FakeLauncher())
    assert cast(dict[str, str], jobs.preview(NAME, GradientRequest())["wall_names"])["x0"] == "前牆"  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    view = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert cast(dict[str, str], view["wall_names"])["x0"] == "前牆"
    # 這一跑的快照換成喇叭靠 xL 的擺法（存著的方案不動）：看這一跑時 xL 是前牆。
    snapshot = data_dir / "gradient" / str(view["job_id"]) / "scheme.json"
    turned = _turned(Scheme.model_validate_json(snapshot.read_text(encoding="utf-8")).model_dump(mode="json"), 2)
    snapshot.write_text(turned.model_dump_json(), encoding="utf-8")
    names = cast(dict[str, str], jobs.get(str(view["job_id"]))["wall_names"])
    assert (names["xL"], names["x0"]) == ("前牆", "後牆")
