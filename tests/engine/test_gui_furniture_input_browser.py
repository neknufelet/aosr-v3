"""輸入頁家具提示、正式存檔與直達問題；畫面句照施工單，問題答案照決策紙第 12 條。"""
from pathlib import Path

from playwright.sync_api import Browser
from typing import cast

from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import open_example_scheme, open_scheme, press_save, reveal, wait_settled
from tests.engine import _furniture_cases as schemes
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _assert_quiet, _assert_text_is_formatted, _open, _serve, browser as browser
from tests.engine.test_gui_furniture_problem_text import assert_chinese_lines
from tests.engine import _speaker_setup_cases as speaker_cases
from tests.engine.test_scheme_furniture import _validation_document


def test_input_bad_furniture_plan_shows_chinese_problem_lines(browser: Browser, tmp_path: Path) -> None:
    # 有毛病的真方案：左右高度不符、書桌出房間；不攔網路、不替伺服器編答案。
    document = speaker_cases.document("desk", left_z=0.93501, right_z=0.93501)
    document["scheme_id"] = "bad-furniture"
    item = cast(list[dict[str, object]], document["furniture"])[0]
    item["furniture_id"] = "桌板"
    cast(dict[str, object], item["placement"])["forward_m"] = 10
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "bad-furniture.json").write_text(Scheme.model_validate(document).model_dump_json())
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        # 開頁那一下已經自己打開過這一份（最新存的那一份），訊息列早就有那兩句：等這一次打開讀到方案（之後鎖頁、檢查中，
        # 一直到它自己的檢查回來）、頁面靜下來再讀，不然頂條還在「檢查中」、字收掉了，截圖量到寬 0（#1473 雲端 shard-d）。
        with page.expect_response(lambda response: response.url.endswith("/api/schemes/bad-furniture") and response.request.method == "GET"):
            open_scheme(page, "bad-furniture")
        wait_settled(page)
        page.wait_for_function("document.getElementById('messages').textContent.includes('超出房間接觸界線')")
        lines = page.locator("#messages").inner_text().splitlines()
        assert_chinese_lines(lines)
        assert lines == [
            "左聲道喇叭 z 座標、右聲道喇叭 z 座標：高度 0.93501 m 跟擺法推出值不同：桌面頂 0.73 m＋聲學中心離箱底 0.205 m＝0.935 m",
            "第 1 件家具（書桌，桌板）：超出房間接觸界線"]
        _assert_text_is_formatted(page)
        # 底列那一行看得到的字要帶條數（審查 #1459 第 6 條：之前只截圖，拿掉「（共 2 條）」照樣綠）。
        assert page.locator("#check-plan").inner_text().endswith("（共 2 條） ▸")
        assert all("422" in error for error in watched.console_errors), watched.console_errors
        assert not watched.page_errors
        page.locator("#check-state").screenshot(path=str(tmp_path / "furniture-problems.png"))  # 平面圖問題寫在底列那一行，訊息列不再顯示第二次（#1264 IA01c 第三刀）


def test_input_furniture_notice_is_visible_paragraph_and_save_preserves_furniture(
    browser: Browser, tmp_path: Path,
) -> None:
    # 有家具那一份放兩件（座位沙發加天雲）：只放一件的話，件數寫死成 1 也看不出來。
    # 沒家具那一格（提示藏起來、存檔不多出家具）併進下面「先開有家具、再開沒家具」那一題（#972）。
    document = schemes.document(schemes.relative_item(), schemes.cloud_item())
    document["scheme_id"] = "loaded"
    scheme = Scheme.model_validate(document)
    assert scheme.furniture is not None and len(scheme.furniture) > 1
    (tmp_path / "schemes").mkdir()
    path = tmp_path / "schemes" / "loaded.json"
    path.write_text(scheme.model_dump_json())
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        open_example_scheme(page, url, tmp_path)
        reveal(page, "#furniture-notice")
        assert page.locator("#furniture-notice").evaluate("el => el.hidden")  # 「家具」那一頁平常收著，看不見不算數：要真的藏起來
        open_scheme(page, "loaded")
        page.wait_for_function("document.getElementById('save-id').value === 'loaded'")
        notice = reveal(page, "#furniture-notice")  # 右欄「家具」那一頁（12-05 分頁）
        assert notice.is_visible()
        assert notice.evaluate("el => el.hidden") is False
        assert notice.evaluate("el => el.tagName") == "P"
        # 12-01 起能改的在平面圖上點了就改，提示只講改不了的原件（代號 seat 的沙發；天雲能改，不算）。
        assert notice.inner_text() == "1 件這裡改不了，照原樣留著"
        with page.expect_response(lambda response: response.url.endswith("/api/schemes/loaded")
                                  and response.request.method == "PUT") as saved:
            press_save(page)
        assert saved.value.ok
        assert Scheme.model_validate_json(path.read_text()).furniture == scheme.furniture
        _assert_quiet(watched)
        page.screenshot(path=str(tmp_path / "input-furniture.png"), full_page=True)
        page.locator("#scheme-section").screenshot(path=str(tmp_path / "input-scheme-section.png"))


def test_input_furniture_notice_is_cleared_when_a_plain_scheme_is_opened_next(browser: Browser, tmp_path: Path) -> None:
    (tmp_path / "schemes").mkdir()
    for name, document in (("furnished", schemes.document(schemes.relative_item(), schemes.cloud_item())),
                           ("plain", schemes.document())):
        (tmp_path / "schemes" / f"{name}.json").write_text(
            Scheme.model_validate(document | {"scheme_id": name}).model_dump_json())
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        notice = reveal(page, "#furniture-notice")
        assert not notice.is_visible()
        for name, shown in (("furnished", True), ("plain", False)):
            open_scheme(page, name)
            page.wait_for_function(f"document.getElementById('save-id').value === '{name}'")
            reveal(page, "#furniture-notice")  # 右欄「家具」那一頁（12-05 分頁）；沒家具時提示本身藏著，不換頁
            assert notice.is_visible() is shown and notice.evaluate("el => el.hidden") is not shown
            assert notice.evaluate("el => el.tagName") == "P"
            assert ("1 件這裡改不了" in notice.inner_text()) is shown
        # 空的段落高度是 0，is_visible 本來就回 False；沒家具時要真的藏起來（hidden），畫面不多一行空白。
        assert notice.inner_text() == ""
        # 沒家具那一份存回去，家具照原樣是沒有：前一份的家具不准被帶進來（#972 由提示題的沒家具那一格併入）。
        plain = tmp_path / "schemes" / "plain.json"
        before = Scheme.model_validate_json(plain.read_text())
        with page.expect_response(lambda response: response.url.endswith("/api/schemes/plain")
                                  and response.request.method == "PUT") as saved:
            press_save(page)
        assert saved.value.ok
        assert before.furniture is None
        assert Scheme.model_validate_json(plain.read_text()).furniture == before.furniture
        _assert_quiet(watched)


def test_check_line_keeps_a_furniture_id_with_a_full_width_semicolon(browser: Browser, tmp_path: Path) -> None:
    """審查 #1459 第 5 條：家具代號可以有全形分號（「桌；左」）。書桌超出房間時，底列那一行照伺服器分開給的欄名照寫、只縮短白話，
    不准在代號裡的分號切斷，變成「第 1 件家具（書桌，桌」。"""
    document = speaker_cases.document("desk")
    document["scheme_id"] = "semicolon-desk"
    item = cast(list[dict[str, object]], document["furniture"])[0]
    item["furniture_id"] = "桌；左"
    cast(dict[str, object], item["placement"])["forward_m"] = 10
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "semicolon-desk.json").write_text(Scheme.model_validate(document).model_dump_json())
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        page.wait_for_function("openedId === 'semicolon-desk'")
        wait_settled(page)
        assert page.locator("#check-plan").inner_text() == "第 1 件家具（書桌，桌；左）：超出房間接觸界線 ▸"
        assert all("422" in error for error in watched.console_errors), watched.console_errors
        assert not watched.page_errors


def _check_line(browser: Browser, tmp_path: Path, document: dict[str, object]) -> str:
    """把 ``document`` 存成最新的那一份、開頁（開頁那一下自己打開它），等平面圖檢查回來，回底列平面圖那一顆的字。"""
    name = cast(str, document["scheme_id"])
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / f"{name}.json").write_text(Scheme.model_validate(document).model_dump_json())
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{name}'")
        wait_settled(page)
        words = page.locator("#check-plan").inner_text()
        assert all("422" in error for error in watched.console_errors), watched.console_errors
        assert not watched.page_errors
    return words


def test_check_line_keeps_a_semicolon_inside_the_message_of_a_blocked_pair(browser: Browser, tmp_path: Path) -> None:
    """審查 #1459 第 5 條複查：代號在白話本體裡（不在欄名的括號裡）也不准被「；」切掉。書桌代號「桌；左」擋住左喇叭到主位的
    直達路徑，底列那一行要寫完整的代號，不是「…直達路徑被家具 桌」。"""
    document = _validation_document("main") | {"scheme_id": "semicolon-blocked"}
    cast(list[dict[str, object]], document["furniture"])[0]["furniture_id"] = "桌；左"
    assert _check_line(browser, tmp_path, document) == "左聲道喇叭 → 主位：不符合擺位要求：直達路徑被家具 桌；左 擋住 ▸"


def test_check_line_keeps_a_semicolon_inside_a_seat_id_outside_brackets(browser: Browser, tmp_path: Path) -> None:
    """審查 #1459 第 5 條複查：座位代號寫在欄名裡、不在括號裡（「座位 側；後」）。書桌擋住左喇叭到這個座位的直達路徑，
    底列那一行照寫完整的欄名與白話，不是在代號的分號切成「左聲道喇叭 → 座位 側」。"""
    document = _validation_document("side") | {"scheme_id": "semicolon-seat"}
    for point in cast(list[dict[str, object]], cast(dict[str, object], document["receiver_set"])["points"]):
        if point["receiver_id"] == "side":
            point["receiver_id"] = "側；後"
    assert _check_line(browser, tmp_path, document) == (
        "左聲道喇叭 → 座位 側；後：不符合擺位要求：直達路徑被家具 desk 擋住 ▸")
