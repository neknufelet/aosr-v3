"""01 房間頁的自動存檔（老闆 11-30 點頭的「存檔與方案 · 簡化」）：沒有「儲存」「另存新名字」，改了就自己存；
算過的那一份留著比較，改動存成下一個沒用過的名字；存不進去才講、離開時才問。方案與結果都是考卷的臨時資料。"""
from __future__ import annotations

import json
import re
from pathlib import Path

from playwright.sync_api import Browser, Page, Request, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import open_scheme, press_save, reveal, scheme_open_button, set_room
from tests.engine._input_step import in_step
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _assert_quiet, _assert_quiet_but_plan_refused, _open, _serve, browser, result
from tests.engine.test_scheme_pipeline import _run_control

ROOM = "studio-west"
OTHER = "studio-east"


def _named(result: SchemeResult, name: str) -> SchemeResult:
    return _run_control(result.scheme.model_copy(update={"scheme_id": name}))


def _stored(root: Path, name: str) -> dict[str, object]:
    document: dict[str, object] = json.loads((root / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
    return document


def _speaker_x(document: dict[str, object]) -> float:
    speakers = document["speakers"]
    assert isinstance(speakers, dict)
    return float(speakers["left"]["x"])


def _open_room(page: Page, name: str) -> None:
    """按「打開」並等它真的打開完才回來。開頁時已經自己開著同一份（只有它一份、或它最近存），#save-id 早就是這個名字；
    按下去之後 openScheme 先等自動存檔（canLeaveForm）再重畫表單，等名字對上就改的話，改的那一格會被重畫蓋掉
    （本機穩定紅過）。先等開頁做完、在房間高度那一格做記號，按下去等那一格換新、鎖放開。"""
    page.wait_for_function("document.body.dataset.inputReady === 'true' && !inputBusy && !document.querySelector('main').inert")
    page.evaluate("document.getElementById('room-Lz').dataset.beforeOpen = 'yes'")
    open_scheme(page, name)
    page.wait_for_function("""name => !document.getElementById('room-Lz').dataset.beforeOpen && openedId === name
        && !inputBusy && !document.querySelector('main').inert""", arg=name)


def test_an_edit_saves_itself_with_no_save_buttons_on_the_page(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    path = _saved(tmp_path, _named(result, ROOM))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        for gone in ("#save", "#save-as-toggle", "#save-as-box", "#lock-bar", "#save-feedback"):
            expect(page.locator(gone)).to_have_count(0)
        set_room(page, "Lz", "3.7")
        expect(page.locator("#save-state")).to_have_text(re.compile(r"^已自動存好 \d\d:\d\d$"))
        assert json.loads(path.read_text(encoding="utf-8"))["scene"]["room_m"]["Lz"] == 3.7
        _assert_quiet(watched)


def test_an_edit_to_a_computed_scheme_goes_to_the_next_free_name_and_the_original_stays(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    room = _named(result, ROOM)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, "1" * 32)
    _saved(tmp_path, _named(result, f"{ROOM}-2"))  # 已經有人叫 -2：跳過它
    before = (tmp_path / "schemes" / f"{ROOM}.json").read_bytes()
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        expect(page.locator("#save-state")).to_have_text("算過了，改了會存成新的一份")
        reveal(page, "#speaker-left-x").fill("1.62")
        reveal(page, "#speaker-left-x").press("Tab")
        expect(page.locator("#save-id")).to_have_value(f"{ROOM}-3")
        expect(page.locator("#messages")).to_have_text(f"「{ROOM}」算過了，留著比較；改的存成新的一份「{ROOM}-3」")
        expect(page.locator("#save-state")).to_have_text(re.compile(r"^已自動存好 "))
        assert (tmp_path / "schemes" / f"{ROOM}.json").read_bytes() == before
        assert _speaker_x(_stored(tmp_path, f"{ROOM}-3")) == 1.62
        # 新的那一份沒算過：再改就存回它自己，不再長出 -4。
        reveal(page, "#speaker-left-x").fill("1.64")
        reveal(page, "#speaker-left-x").press("Tab")
        page.wait_for_function("name => !formHasEdits() && openedId === name", arg=f"{ROOM}-3")
        assert _speaker_x(_stored(tmp_path, f"{ROOM}-3")) == 1.64
        assert not (tmp_path / "schemes" / f"{ROOM}-4.json").exists()
        _assert_quiet(watched)


def test_opening_a_computed_scheme_without_touching_it_makes_no_copy(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    room = _named(result, ROOM)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, "1" * 32)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        expect(page.locator("#save-state")).to_have_text("算過了，改了會存成新的一份")
        # 自動存檔每秒看一次：多等幾輪，什麼都沒改就什麼都不存。
        page.wait_for_timeout(3000)
        assert sorted(path.name for path in (tmp_path / "schemes").iterdir()) == [f"{ROOM}.json"]
        expect(page.locator("#save-id")).to_have_value(ROOM)
        _assert_quiet(watched)


def test_an_edit_the_plan_check_refuses_stays_unsaved_and_is_not_rechecked_every_second(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    path = _saved(tmp_path, _named(result, ROOM))
    before = path.read_bytes()
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        reveal(page, "#speaker-left-x").fill("")
        reveal(page, "#speaker-left-x").press("Tab")
        expect(page.locator("#save-state")).to_have_text("還沒存，問題改好就自動存")
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "stuck")
        checks: list[Request] = []
        page.on("request", lambda request: checks.append(request) if request.url.endswith("/api/plan") else None)
        page.wait_for_timeout(3000)
        assert checks == []
        assert path.read_bytes() == before
        reveal(page, "#speaker-left-x").fill("1.62")
        reveal(page, "#speaker-left-x").press("Tab")
        expect(page.locator("#save-state")).to_have_text(re.compile(r"^已自動存好 "))
        assert _speaker_x(json.loads(path.read_text(encoding="utf-8"))) == 1.62
        _assert_quiet_but_plan_refused(watched)


# 頂條那一行每換一次 data-kind 就記一筆（MutationObserver），考卷回頭看它閃過什麼。
# 每一筆改動各記一次換成什麼（同一輪裡閃過又換回來的也記得到）。
WATCH_CHECK_KINDS = """() => { window.checkKinds = []; const node = document.getElementById('check-state');
  new MutationObserver(records => records.forEach(() => window.checkKinds.push(node.dataset.kind)))
    .observe(node, {attributes: true, attributeFilter: ['data-kind'], attributeOldValue: true}); }"""


def test_an_autosave_the_plan_check_refuses_does_not_flash_the_shown_problem_back_to_checking(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """改定一格的自動檢查已經在頂條寫了「沒過」：下一秒自動存檔問到同一份也沒過，不准再問一次、把頂條閃回「檢查中」（灰）
    再寫回紅字（12-02 #1513 那支合併請求的雲端那一跑：test_check_passed_is_green_and_problems_use_notice 在閃的那一下讀到灰色）。"""
    _saved(tmp_path, _named(result, ROOM))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        page.evaluate(WATCH_CHECK_KINDS)
        reveal(page, "#speaker-left-x").fill("")
        reveal(page, "#speaker-left-x").press("Tab")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "problem")
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "stuck")
        kinds: list[str] = page.evaluate("window.checkKinds")
        assert "pending" not in kinds[kinds.index("problem"):], kinds
        _assert_quiet_but_plan_refused(watched)


def test_leaving_an_edit_that_cannot_be_saved_asks_only_cancel_or_leave_without_saving(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    path = _saved(tmp_path, _named(result, ROOM))
    _saved(tmp_path, _named(result, OTHER))
    before = path.read_bytes()
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        reveal(page, "#speaker-left-x").fill("")
        reveal(page, "#speaker-left-x").press("Tab")
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "stuck")
        scheme_open_button(page, OTHER).click()
        dialog = page.locator("#leave-edits")
        expect(dialog).to_be_visible()
        expect(dialog.locator("button")).to_have_text(["取消", "不存走"])
        expect(page.locator("#leave-note")).not_to_be_empty()
        dialog.get_by_role("button", name="取消", exact=True).click()
        expect(page.locator("#save-id")).to_have_value(ROOM)
        scheme_open_button(page, OTHER).click()
        dialog.get_by_role("button", name="不存走", exact=True).click()
        expect(page.locator("#save-id")).to_have_value(OTHER)
        assert path.read_bytes() == before
        _assert_quiet_but_plan_refused(watched)


def test_switching_right_after_an_edit_saves_it_first_without_asking(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    path = _saved(tmp_path, _named(result, ROOM))
    _saved(tmp_path, _named(result, OTHER))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        set_room(page, "Lz", "3.6")
        scheme_open_button(page, OTHER).click()
        expect(page.locator("#save-id")).to_have_value(OTHER)
        expect(page.locator("#leave-edits")).to_be_hidden()
        assert json.loads(path.read_text(encoding="utf-8"))["scene"]["room_m"]["Lz"] == 3.6
        _assert_quiet(watched)


def test_speakers_that_follow_a_room_resize_are_saved_too(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1443 第 3 條：打了新房長、游標還在那一格時不存（還沒改定）；離開那一格喇叭跟著挪（程式改的格子不發 input），
    存下去的是新房長加挪過的喇叭，檔裡的喇叭跟畫面上一樣。"""
    path = _saved(tmp_path, _named(result, ROOM))
    before, before_bytes = _stored(tmp_path, ROOM), path.read_bytes()
    lx = float(json.loads(path.read_text(encoding="utf-8"))["scene"]["room_m"]["Lx"])
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        set_room(page, "Lx", str(lx * 1.5), leave=False)
        # 還在那一格裡（沒改定）：分區、喇叭還沒跟著改，不存（存了圖面檢查必定不過）。
        page.wait_for_timeout(2500)
        assert path.read_bytes() == before_bytes
        page.locator("#room-max-Lx").press("Tab")
        page.wait_for_function("!formHasEdits() && !autosaving")
        moved = float(page.locator("#speaker-left-x").evaluate("node => JSON.parse(node.dataset.originalValue)"))
        assert abs(moved - _speaker_x(before) * 1.5) < 1e-6
        assert abs(_speaker_x(_stored(tmp_path, ROOM)) - moved) < 1e-9
        assert json.loads(path.read_text(encoding="utf-8"))["scene"]["room_m"]["Lx"] == lx * 1.5
        _assert_quiet(watched)


def test_leaving_by_the_top_bar_right_after_an_edit_goes_to_the_copy_that_holds_it(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1443 第 6 條：算過的那一份改了一格、馬上按頂列「02 喇叭和座位」：離開前那一次自動存檔存成新的一份，02 開的是新的那一份。"""
    room = _named(result, ROOM)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, "1" * 32)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        reveal(page, "#speaker-left-x").fill("1.62")
        page.locator('.app-steps a[href^="/search-start"]').click()
        page.wait_for_url(re.compile(rf"/search-start\?scheme={ROOM}-2(&|$)"))
        assert _speaker_x(_stored(tmp_path, f"{ROOM}-2")) == 1.62


def test_a_new_name_already_holding_the_same_scheme_is_still_taken(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1443 第 7 條：存成新名字（只准新建）撞到內容一模一樣的檔也算撞名（409），不回「沒有變動」，
    兩個分頁才不會一起認領同一個 -2、後到的把每一區做法寫進別人那一份。"""
    _saved(tmp_path, _named(result, ROOM))
    document = _stored(tmp_path, ROOM)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        reply = watched.page.request.put(f"{base}/api/schemes/{ROOM}", data=document, headers={"If-None-Match": "*"})
        assert reply.status == 409, reply.text()
        same = watched.page.request.put(f"{base}/api/schemes/{ROOM}", data=document)
        assert same.ok and same.json()["message"] == "方案沒有變動"


def test_a_locking_action_locks_the_page_while_it_waits_for_the_autosave(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1443 第 1 條：自動存檔還在路上時按了拿鎖的動作（這裡用存檔那一段）：等自動存檔的那一段畫面就鎖住，
    「這間房貼什麼」那一頁的套用拿不到旗子、也不會在做完時把別人的鎖放掉。"""
    _saved(tmp_path, _named(result, ROOM))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        held: list[Route] = []
        page.route("**/api/plan", lambda route: held.append(route) if not held else route.continue_())
        set_room(page, "Lz", "3.6")  # 改定了才自動存
        page.wait_for_function("Boolean(autosaving)")
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(50)
        assert held
        press_save(page)
        assert page.evaluate("[inputBusy, document.querySelector('main').inert, document.getElementById('zone-page').inert]") == [True, True, True]
        held[0].continue_()
        page.wait_for_function("!inputBusy && !autosaving && !formHasEdits()")
        assert json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))["scene"]["room_m"]["Lz"] == 3.6
        _assert_quiet(watched)


def test_after_an_edit_is_saved_under_the_next_name_a_reload_opens_that_one(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """逐塊審主線第五步 5a M3 另一半：從 /?scheme=算過的那一份 開頁、改了一格，自動存成下一個名字（-2）之後，網址要跟著換成 -2，
    重新整理開的是 -2。修前網址一直停在算過的那一份，重新整理開回它，剛改的那一份像不見了。"""
    room = _named(result, ROOM)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, "1" * 32)
    copy = f"{ROOM}-2"
    with _serve(tmp_path) as base, _open(browser, f"{base}/?scheme={ROOM}") as watched:
        page = watched.page
        page.wait_for_function(f"""openedId === '{ROOM}' && document.body.dataset.inputReady === 'true'
            && !inputBusy && !document.querySelector('main').inert""")
        reveal(page, "#speaker-left-x").fill("1.62")
        reveal(page, "#speaker-left-x").press("Tab")
        page.wait_for_function("name => !formHasEdits() && openedId === name", arg=copy)
        assert f"scheme={copy}" in page.url, page.url
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true' && !inputBusy && !document.querySelector('main').inert")
        assert page.evaluate("openedId") == copy
        _assert_quiet(watched)


def test_switching_symmetry_off_on_a_computed_scheme_autosaves_it_into_the_new_copy(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """協調方轉來的 setSymmetry（agy 第二輪工作筆記）：03 只按左右對稱「關」，不改別的。工作筆記說它不叫 markStale、自動存檔不會存、
    重整就丟；讀程式看自動存檔照樣存（markUnsaved 讓「有沒存的改動」成立）。這一題用算過的方案（最容易出事的那一種）確認：
    自動存檔把它存成新的一份，新那一份的做法檔寫著「關」，頁底寫「已自動存好」（預期綠：綠就丟）。"""
    room = _named(result, ROOM)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, "1" * 32)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_room(page, ROOM)
        expect(page.locator("#save-state")).to_have_text("算過了，改了會存成新的一份")
        page.evaluate("window.zoneSymmetry.set(false)")
        expect(page.locator("#save-id")).to_have_value(f"{ROOM}-2")
        page.wait_for_function("name => !formHasEdits() && !autosaving && openedId === name", arg=f"{ROOM}-2")
        expect(page.locator("#save-state")).to_have_text(re.compile(r"^已自動存好 "))
        design = json.loads((tmp_path / "designs" / f"{ROOM}-2.json").read_text(encoding="utf-8"))
        assert design.get("left_right_symmetry") == "off", design
        assert not (tmp_path / "designs" / f"{ROOM}.json").exists()
        _assert_quiet(watched)
