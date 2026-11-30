"""輸入頁在老闆的螢幕寬（1440）上看起來對不對：量瀏覽器排出來的位置、字級與顏色。

#516 視覺一輪第 8、9、10、13、14 項。量的是排版結果（誰跟誰同一行、字幾像素、按鈕長得一不一樣），
不釘個數；難不難看仍要靠截圖親眼看。瀏覽器缺席就紅、不跳過（跟 test_gui_browser 同一個瀏覽器）。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import commit_and_settle, open_example_scheme, open_results, open_save_as, open_scheme, recheck, reveal
from tests.engine._gui_cache import gui_load_result_memo, gui_startup_identity_memo
from tests.engine.test_gui_browser import _assert_quiet, _assert_quiet_but_plan_refused, _open, _serve, browser
from tests.engine._input_step import in_step

WIDTH = 1440
# 同一行：兩格的垂直中線差不到幾個像素（按鈕比輸入格高一點，中線仍對齊）。
SAME_LINE_PX = 4
# 「對齊」「一樣寬」容許的小數像素誤差。
EDGE_PX = 1


def _box(page: Page, selector: str) -> dict[str, float]:
    box = page.locator(selector).bounding_box()
    assert box is not None, selector
    return {"x": box["x"], "y": box["y"], "width": box["width"], "height": box["height"]}


def _middle(box: dict[str, float]) -> float:
    return box["y"] + box["height"] / 2


def _same(first: float, second: float) -> bool:
    return abs(first - second) < EDGE_PX


def test_scheme_rows_keep_each_button_beside_its_field(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#plan-legend li").first.wait_for()
        for width in (1280, WIDTH):
            page.set_viewport_size({"width": width, "height": 900})
            for group in (("#save-id", "#top-room-size", "#scheme-menu-button"),
                          ("#show-results", "#save-as-toggle", "#save")):
                first, middle, last = (_box(page, selector) for selector in group)
                assert max(abs(_middle(first) - _middle(box)) for box in (middle, last)) < SAME_LINE_PX
                assert first["x"] + first["width"] <= middle["x"] < last["x"]
        # 峰谷配對容差那句講的是評分怎麼配對峰谷，不是聲源：不准擺在方案區（聲源模型底下）。
        # #1265 起跟聲源模型同收在第 1 段「進階」摺疊，但在自己的「比對設定」小標底下，不在聲源模型那一列。
        note = reveal(page, "#feature-note")
        assert "峰谷配對容差" in note.inner_text()
        assert note.evaluate("node => [node.previousElementSibling.textContent, !node.closest('.scheme-row')]") == ["比對設定", True]
        _assert_quiet(watched)


PANELS = ("#plan-xy", "#plan-xz", "#zoom-xy", "#zoom-xz")
# 每一個圖上的字實際畫出來幾像素：字級（畫框單位）乘上畫框換到螢幕的倍率。
LABEL_PX_JS = """svg => [...svg.querySelectorAll('text')].map(text =>
  Number(text.getAttribute('font-size')) * text.getScreenCTM().a)"""
# 畫出來的字有沒有跑出畫框（viewBox）：躲字往下挪的量寫錯，字會被推到圖外看不到。
LABELS_OUTSIDE_JS = """svg => {
  const [left, top, width, height] = svg.getAttribute('viewBox').split(' ').map(Number);
  return [...svg.querySelectorAll('text')].map(text => [text.textContent, text.getBBox()])
    .filter(([, box]) => box.x < left || box.y < top || box.x + box.width > left + width ||
                         box.y + box.height > top + height)
    .map(([words, box]) => [words, box.x, box.y, box.width, box.height]);
}"""


def test_plan_views_show_one_drawing_at_a_time_with_readable_labels(tmp_path: Path, browser: Browser) -> None:
    """#1265 起四張圖疊在第 1 段左邊同一格、上方切換一次露一張（原本兩欄兩列）：四張一樣寬、疊在同一處；
    字級、字在畫框裡、外框置中塞滿這幾條照舊逐張考（切到那一張再量）。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        in_step(page, "#zoom-xz circle").first.wait_for(state="attached")
        first = _box(page, PANELS[0])
        every_size: list[float] = []
        for name in PANELS:
            in_step(page, f"#view-{name[1:]}").click()
            expect(page.locator(name)).to_be_visible()
            for other in PANELS:
                if other != name:
                    expect(page.locator(other)).to_be_hidden()
            box = _box(page, name)
            # 疊在同一處：左緣、寬，還有上緣（#1265 單元 2 審查建議：只比 x 與寬，某一張往下掉也不會紅）。
            assert _same(box["x"], first["x"]) and _same(box["width"], first["width"]) and _same(box["y"], first["y"]), name
            sizes = cast(list[float], page.locator(name).evaluate(LABEL_PX_JS))
            assert sizes, name
            every_size += sizes
            # 老闆的螢幕上字約 12 像素以上（原本三欄時約 8 像素），也不會大到比內文還大。
            assert all(12 <= size <= 16 for size in sizes), (name, sizes)
            # 字躲開別的字與點之後，仍然整個在畫框裡。
            assert page.locator(name).evaluate(LABELS_OUTSIDE_JS) == [], name
            # 房間（或聆聽區）的外框置中、塞滿格子：寬或高至少佔四分之三，左右留白一樣。
            frame = page.locator(f"{name} rect").first.bounding_box()
            assert frame is not None
            assert max(frame["width"] / box["width"], frame["height"] / box["height"]) >= 0.75, name
            left_gap = frame["x"] - box["x"]
            right_gap = box["x"] + box["width"] - (frame["x"] + frame["width"])
            assert abs(left_gap - right_gap) < 2, (name, left_gap, right_gap)
        # 四張圖的畫框大小不同，字照樣一樣大（字級跟著畫框換算），不會放大圖的字特別大。
        assert max(every_size) - min(every_size) < 0.5, every_size
        _assert_quiet(watched)


def _message_style(page: Page) -> dict[str, str]:
    return cast(dict[str, str], page.locator("#messages").evaluate("""node => {
      const own = getComputedStyle(node), body = getComputedStyle(document.body);
      return {kind: node.className, color: own.color, size: own.fontSize, bodySize: body.fontSize,
              family: own.fontFamily, bodyFamily: body.fontFamily};
    }"""))


def test_check_passed_is_green_and_problems_use_notice(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        page.locator("#messages").evaluate("node => { node.textContent = ''; }")
        recheck(page)
        page.wait_for_function("() => document.getElementById('messages').textContent === '檢查通過'")
        passed = _message_style(page)
        # 成功用共用的 .ok（綠），字級與字型跟內文一樣（原本是等寬小字的紅褐色，看起來像錯誤）。
        assert passed["kind"] == "ok"
        red, green, blue = (int(part) for part in re.findall(r"\d+", passed["color"])[:3])
        assert green > red and green > blue, passed["color"]
        assert passed["size"] == passed["bodySize"] and passed["family"] == passed["bodyFamily"]
        # #1265 單元 6 起「檢查通過」使用者真正看到的是頂條那一句（訊息列同一句藏起來）：那一句也是綠的。
        top = page.locator("#check-state")
        expect(top).to_have_attribute("data-kind", "ok")
        top_ok = top.evaluate("node => getComputedStyle(node).color")
        red, green, blue = (int(part) for part in re.findall(r"\d+", top_ok)[:3])
        assert green > red and green > blue, top_ok
        in_step(page, "#room-Lx").fill("")
        recheck(page)
        page.wait_for_function("() => document.getElementById('messages').textContent.includes('空著沒填')")
        problem = _message_style(page)
        assert problem["kind"] == "notice"
        assert problem["color"] != passed["color"]
        expect(top).to_have_attribute("data-kind", "problem")
        top_problem = top.evaluate("node => getComputedStyle(node).color")
        red, green, blue = (int(part) for part in re.findall(r"\d+", top_problem)[:3])
        assert red > green and red > blue, top_problem
        assert problem["size"] == problem["bodySize"]
        # 長度清空時伺服器照設計回 422，瀏覽器會記一筆「載入失敗」，那是預期的；JS 自己不准拋錯。
        assert all("422" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_rows_and_legend_use_chinese_names_from_label_table(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#plan-legend li").first.wait_for()
        tables = page.request.get(f"{base}/api/labels").json()
        scheme = page.request.get(f"{base}/api/example").json()["scheme"]
        roles = {channel["speaker_id"]: channel["role"] for channel in scheme["channel_group"]["channels"]}
        expected = {**{f"speaker-{code}": tables["speakers"][role] for code, role in roles.items()},
                    **{f"receiver-{code}": tables["listening_points"][code]
                       for code in (point["receiver_id"] for point in scheme["receiver_set"]["points"])}}
        for field_prefix, name in expected.items():
            code = field_prefix.split("-", 1)[1]
            title = page.locator(f"#{field_prefix}-x").locator("xpath=ancestor::div[@class='row']/strong")
            # 每列：中文名在前，代號用小字放括號（輸入框的編號仍是代號）。
            assert title.inner_text() == f"{name}（{code}）"
            assert title.locator("small").inner_text() == f"（{code}）"
            sizes = title.evaluate(
                "node => [getComputedStyle(node).fontSize, getComputedStyle(node.querySelector('small')).fontSize]")
            assert float(sizes[1].removesuffix("px")) < float(sizes[0].removesuffix("px"))
        # 喇叭 left 與座位 left 看起來要不一樣。
        assert expected["speaker-left"] != expected["receiver-left"]
        # 平面圖底下的點清單用同一套名字：「標記－中文名（代號）：座標」。
        legend = dict(in_step(page, "#plan-legend li").evaluate_all(
            "nodes => nodes.map(node => [node.dataset.id, node.textContent])"))
        for field_prefix, name in expected.items():
            kind, code = field_prefix.split("-", 1)
            key = f"{'speaker' if kind == 'speaker' else 'receiver'}:{code}"
            assert legend[key].split("－", 1)[1].startswith(f"{name}（{code}）："), legend[key]
        assert legend["speaker:left"].split("（")[0] != legend["receiver:left"].split("（")[0]
        _assert_quiet(watched)


# 考卷紅的時候畫面上那幾格各是什麼：訊息列、另存旁邊那句、方案代號、兩格被清空又填回的值、游標在哪一格。
SHOWN_JS = """() => Object.fromEntries([['messages', 'textContent'], ['save-as-note', 'textContent'], ['save-id', 'value'],
  ['room-Ly', 'value'], ['wall-floor', 'value']].map(([id, key]) => [id, document.getElementById(id)?.[key]])
  .concat([['focus', document.activeElement?.id || document.activeElement?.tagName]]))"""


class _Trail:
    """這一頁的 /api/ 請求照送出、回來的先後記下，考卷紅的時候連畫面上那幾格一起印（#1145）。

    兩種偶發紅都是「哪一份回覆比哪一下按鍵早到」的先後問題；只印「等 30 秒逾時」看不出是哪一種。
    """

    def __init__(self, page: Page) -> None:
        self.page, self.lines = page, list[str]()
        page.on("request", lambda request: self._note(f"送 {request.method}", request.url))
        page.on("response", lambda response: self._note(f"回 {response.status} {response.request.method}", response.url))

    def _note(self, head: str, url: str) -> None:
        if (path := urlsplit(url).path).startswith("/api/"):
            self.lines.append(f"{head} {path}")

    def __str__(self) -> str:
        return f"畫面：{self.page.evaluate(SHOWN_JS)}\n請求先後：\n" + "\n".join(self.lines)


def _blank_and_press(page: Page, button: str, fields: tuple[str, ...], trail: object = "") -> None:
    # #1265 單元 3 起牆面表單收在第 2 段「換原本的牆」裡：先全部打開，清空那幾下之間才不夾別的操作。
    for field in fields:
        reveal(page, field)
    for field in fields:
        in_step(page, field).fill("")
    # 填了要真的留在格子裡：#1145 那次是按鍵落到頁面本身、格子沒清到，到後面才以別的樣子紅。
    # 全部填完才一起讀：每填一格就讀一次會在兩格之間多一趟來回，正好把那段先後蓋掉、病就看不到了。
    assert all(page.locator(field).input_value() == "" for field in fields), f"清空了沒留住\n{trail}"
    # #1265 單元 6 起離開一格就自動檢查：先離開最後一格、等那一次回來，再清訊息列、按鈕（考的是按鈕自己的回話）。
    commit_and_settle(page, fields[-1])
    page.locator("#messages").evaluate("node => { node.textContent = ''; }")
    if button == "#save-as":
        open_save_as(page)
    page.locator(button).click()
    page.wait_for_function("() => document.getElementById('messages').textContent !== ''")


def test_save_as_answers_beside_its_row_in_its_own_words(tmp_path: Path, browser: Browser) -> None:
    # 「另存新名字」在頁面最上面；以前空名字的提示、檢查沒過的問題都只寫在最底下的訊息列，按了像沒反應，
    # 空名字的提示還寫「新代號」，跟這一列的「新名字」對不上。
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        trail = _Trail(page)
        reveal(page, "#plan-legend li").first.wait_for()
        open_save_as(page)
        note, button = page.locator("#save-as-note"), _box(page, "#save-as")
        page.locator("#save-as").click()
        page.wait_for_function("() => document.getElementById('save-as-note').textContent !== ''")
        # 空名字：提示貼在按鈕右邊、同一行，用這一列的字（新名字、另存新名字），游標回到新名字那一格。
        hint, button = _box(page, "#save-as-note"), _box(page, "#save-as")  # 框往上長：按鈕跟著動，提示出來以後再量
        assert 0 <= hint["y"] - (button["y"] + button["height"]) < 24
        assert "「新名字」" in note.inner_text() and "「另存新名字」" in note.inner_text() and "代號" not in note.inner_text()
        assert note.get_attribute("class") == "notice"
        assert page.evaluate("() => document.activeElement.id") == "save-as-id"
        # 開始打字，提示就收掉。
        open_save_as(page)
        page.locator("#save-as-id").fill("next")
        assert note.inner_text() == ""
        # 檢查沒過：問題（伺服器寫好的白話，同一句只一行、列出哪幾格）寫在按鈕旁邊，也寫在底下的訊息列。
        before = {field: page.locator(field).input_value() for field in ("#room-Ly", "#wall-floor")}
        _blank_and_press(page, "#save-as", tuple(before), trail)
        below = page.locator("#messages").inner_text()
        assert below.split("\n") == ["寬 Ly（公尺）、地板阻抗：空著沒填"], f"{trail}"
        assert note.inner_text() == f"沒有另存：{below}", f"{trail}"
        # 按鈕旁邊那句不用捲動就看得到：整句落在視窗裡（bounding_box 以目前視窗的左上角為原點）。
        hint, viewport = _box(page, "#save-as-note"), page.viewport_size
        assert note.is_visible() and viewport is not None
        assert hint["y"] >= 0 and hint["y"] + hint["height"] <= viewport["height"]
        assert not (tmp_path / "schemes" / "next.json").exists()
        # 之後底下換了新的一句（例如按「儲存」；#1265 單元 6 起沒有「檢查」鈕，改定一格自動檢查不清按鈕旁邊的字），旁邊那句就過時了，一起清掉。
        page.locator("#save").click()
        page.wait_for_function("() => document.getElementById('save-as-note').textContent === ''")
        for field, value in before.items():
            in_step(page, field).fill(value)
        assert {field: page.locator(field).input_value() for field in before} == before, f"填回去沒留住\n{trail}"
        open_save_as(page)
        page.locator("#save-as").click()
        # 存好了、沒存成（「沒有另存：…」）都寫在旁邊：等旁邊有字就是有結局，沒存成立刻紅、印出原因，不空等逾時。
        page.wait_for_function("() => document.getElementById('save-as-note').textContent !== ''")
        assert note.inner_text() == "「next」：方案已儲存" and note.get_attribute("class") == "ok", f"{trail}"
        assert page.locator("#save-id").input_value() == "next", f"{trail}"
        assert (tmp_path / "schemes" / "next.json").exists()
        assert all("422" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_save_problems_show_right_under_the_buttons(tmp_path: Path, browser: Browser) -> None:
    # 按「儲存」與改定一格自動檢查（#1265 單元 6 起沒有「檢查」鈕）：伺服器寫好的白話問題（表單上的中文名、同一句只一行）印在按鈕正下方，不存檔
    # （開著的那一份存好的檔逐位沒變、沒有多出別的檔）。
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#plan-legend li").first.wait_for()
        name = page.locator("#save-id").input_value()
        before = {path.name: path.read_bytes() for path in (tmp_path / "schemes").glob("*.json")}
        _blank_and_press(page, "#save", ("#room-Ly", "#speaker-right-y"))
        shown = page.locator("#messages").inner_text()
        assert shown.split("\n") == ["寬 Ly（公尺）、右聲道喇叭 y 座標：空著沒填"], shown
        assert page.locator("#messages").get_attribute("class") == "notice"
        assert {path.name: path.read_bytes() for path in (tmp_path / "schemes").glob("*.json")} == before
        assert set(before) == {f"{name}.json"}
        page.locator("#messages").evaluate("node => { node.textContent = ''; }")
        recheck(page)
        page.wait_for_function("() => document.getElementById('messages').textContent !== ''")
        assert page.locator("#messages").inner_text() == shown
        # 訊息列緊貼在那一排按鈕上面：按的人眼睛就在那裡。#1342 照稿起「儲存」那一排在頁底那一列。
        buttons, messages = _box(page, "#doc-bar .bar-actions"), _box(page, "#messages")
        assert 0 <= buttons["y"] - (messages["y"] + messages["height"]) < 40
        assert all("422" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_browser_errors_are_said_in_plain_chinese(tmp_path: Path, browser: Browser) -> None:
    # 連不上伺服器、或伺服器回的不是 JSON 時，瀏覽器的錯是英文（Failed to fetch、Unexpected token …）；
    # 訊息列要寫白話，不印英文原文。
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#plan-legend li").first.wait_for()
        for answer, words in ((lambda route: route.abort(), "連不上本機的網頁伺服器"),
                              (lambda route: route.fulfill(status=500, content_type="text/html",
                                                           body="<html>Internal Server Error</html>"),
                               "伺服器的回覆讀不懂")):
            page.route("**/api/plan", answer)
            page.locator("#messages").evaluate("node => { node.textContent = ''; }")
            recheck(page)
            page.wait_for_function("() => document.getElementById('messages').textContent !== ''")
            shown = page.locator("#messages").inner_text()
            assert words in shown and not re.search(r"[A-Za-z]{3,}", shown), shown
            page.unroute("**/api/plan")
        assert all("500" in text or "ERR_FAILED" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


# 伺服器收不下的名字（方案代號的規則：英文字母、數字、_、-，第一個字是英文字母或數字）。
REFUSED_NAMES = ("客廳一號", "my room", "a/b", "..", "-x")


def test_save_as_refuses_unusable_names_beside_its_row(tmp_path: Path, browser: Browser) -> None:
    # 老闆第一個會打的是中文名字：以前送到伺服器才被擋，旁邊寫的卻是上面那一列「方案代號」的規則；
    # 有 / 或 .. 的名字更只拿到英文的「Not Found」。現在打字時就在旁邊說，按下去也不送出。
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#plan-legend li").first.wait_for()
        before = {path.name: path.read_bytes() for path in (tmp_path / "schemes").glob("*.json")}
        sent: list[str] = []
        page.on("request", lambda request: sent.append(request.url) if request.method == "PUT" else None)
        open_save_as(page)
        note, button = page.locator("#save-as-note"), _box(page, "#save-as")
        for name in REFUSED_NAMES:
            open_save_as(page)
            page.locator("#save-as-id").fill(name)
            # 一邊打就說：用這一列的字（新名字），講得出收哪些字、中文不收，不提別列的「方案代號」。
            live = note.inner_text()
            assert "「新名字」" in live and "中文" in live and "代號" not in live, live
            assert not re.search(r"[A-Za-z]{3,}", live), live
            assert note.get_attribute("class") == "notice"
            page.locator("#save-as").click()
            page.wait_for_function("() => document.getElementById('save-as-note').textContent.startsWith('沒有另存')")
            assert note.inner_text() == f"沒有另存：{live}"
            assert page.evaluate("() => document.activeElement.id") == "save-as-id"
            hint, button = _box(page, "#save-as-note"), _box(page, "#save-as")
            assert 0 <= hint["y"] - (button["y"] + button["height"]) < 24
        # 收得下的名字打出來，旁邊的提示就收掉；底下的訊息列沒被這些提示蓋掉。
        open_save_as(page)
        page.locator("#save-as-id").fill("living-room_2")
        assert note.inner_text() == ""
        assert page.locator("#messages").inner_text() == "檢查通過"
        assert not sent, sent
        assert {path.name: path.read_bytes() for path in (tmp_path / "schemes").glob("*.json")} == before
        _assert_quiet(watched)


def test_open_failure_is_said_right_at_the_open_button(tmp_path: Path, browser: Browser) -> None:
    # 存著的方案現在檢查不過時按「打開」：以前原因只寫在頁面最底下的訊息列，最上面看起來像沒反應。
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#plan-legend li").first.wait_for()
        scheme = page.request.get(f"{base}/api/example").json()["scheme"]
        opened = page.locator("#save-id").input_value()
        speaker = next(iter(scheme["speakers"]))
        scheme["speakers"][speaker]["x"] = scheme["scene"]["room_m"]["Lx"] + 3
        (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
        (tmp_path / "schemes" / "outside.json").write_text(json.dumps({**scheme, "scheme_id": "outside"}))
        page.reload(wait_until="networkidle")
        reveal(page, "#plan-legend li").first.wait_for()
        room = in_step(page, "#room-Lx").input_value()
        open_scheme(page, "outside")
        page.wait_for_function("() => document.getElementById('open-note').textContent !== ''")
        below = page.locator("#messages").inner_text()
        note = page.locator("#open-note")
        # 旁邊那句跟訊息列同一段白話，前面說清楚是哪一份沒打開；表單維持原來那一份。
        assert below and note.inner_text() == f"沒有打開「outside」：{below}"
        assert note.get_attribute("class") == "notice"
        assert page.locator("#save-id").input_value() == opened
        assert in_step(page, "#room-Lx").input_value() == room
        # 那句緊跟著「打開」：在按鈕旁邊或正下方，整句落在視窗裡（bounding_box 以目前視窗的左上角為原點）。
        button, hint, viewport = _box(page, "#scheme-menu-button"), _box(page, "#open-note"), page.viewport_size
        assert viewport is not None
        assert button["y"] <= hint["y"] + hint["height"] and hint["y"] < button["y"] + button["height"] + 24
        assert hint["y"] >= 0 and hint["y"] + hint["height"] <= viewport["height"]
        # 之後底下換了新的一句（按「儲存」；#1265 單元 6 起沒有「檢查」鈕，改定一格自動檢查不清按鈕旁邊的字），旁邊那句就過時了，一起清掉。
        page.locator("#save").click()
        page.wait_for_function("() => document.getElementById('open-note').textContent === ''")
        assert all("422" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_only_the_calculation_cell_carries_the_technical_tooltip(tmp_path: Path, browser: Browser) -> None:
    # 讀不出的結果檔那一列，四格都寫「讀不出」：滑鼠說明只能掛在「計算版本」那一格，不跟著字一樣的格子跑。
    (tmp_path / "results").mkdir(parents=True)
    (tmp_path / "results" / f"{'d' * 32}.json").write_text(json.dumps(
        {"scheme": {"scheme_id": "unreadable"}, "schema_version": "aosr.scheme_result.v4"}))
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        # #1265 單元 4：結果清單搬進結果抽屜，一列的算完時間、評分設定、物理收成小字裡的三段（全程時間不在抽屜，
        # 在結果頁）；滑鼠說明只准掛在「物理」那一段。
        open_results(page)
        row = page.locator("#results-list tr", has_text="unreadable")
        row.wait_for()
        cells = row.locator(".res-finished, .res-registry, .res-physics").evaluate_all(
            "cells => cells.map(cell => [cell.textContent, cell.title])")
        assert len(cells) == 3 and {text for text, _ in cells} == {"讀不出"}
        assert row.locator("[title]").evaluate_all("nodes => nodes.map(node => node.className)") == ["res-physics"]
        _assert_quiet(watched)


def _multiples(page: Page) -> dict[str, str]:
    return cast(dict[str, str], in_step(page, "#walls").evaluate(
        "node => Object.fromEntries([...node.querySelectorAll('span[id^=multiple-]')].map(s => [s.id, s.textContent]))"))


def test_impedance_multiple_never_sits_beside_a_changed_or_blank_box(tmp_path: Path, browser: Browser) -> None:
    # 清空一格阻抗時旁邊還寫「約 ρc 的 4.00 倍」：那是清空前的數字。表單有格子空著時伺服器一格倍數都不給，
    # 沒改過的牆仍是那個數字的倍數、照留；改過或清空的那一格清掉；表單補齊了就全部回來。
    with _serve(tmp_path) as base, _open(browser, f"{base}/", viewport_width=WIDTH) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#plan-legend li").first.wait_for()
        page.wait_for_function("() => document.getElementById('multiple-floor').textContent !== ''")
        before = _multiples(page)
        assert all(text.startswith("約 ρc 的") for text in before.values()), before
        floor = reveal(page, "#wall-floor").input_value()  # #1265 單元 3 起收在第 2 段「換原本的牆」裡
        in_step(page, "#wall-floor").fill("")
        page.wait_for_function("() => document.getElementById('multiple-floor').textContent === ''")
        assert {key: text for key, text in _multiples(page).items() if key != "multiple-floor"} == \
            {key: text for key, text in before.items() if key != "multiple-floor"}
        reveal(page, "#wall-ceiling").fill("1000")
        page.wait_for_function("() => document.getElementById('multiple-ceiling').textContent === ''")
        assert _multiples(page)["multiple-x0"] == before["multiple-x0"]
        reveal(page, "#wall-floor").fill(floor)
        page.wait_for_function("() => document.getElementById('multiple-ceiling').textContent !== ''")
        after = _multiples(page)
        assert after["multiple-floor"] == before["multiple-floor"]
        assert after["multiple-ceiling"].startswith("約 ρc 的") and after["multiple-ceiling"] != before["multiple-ceiling"]
        _assert_quiet_but_plan_refused(watched)


def test_calculation_output_stays_in_technical_details() -> None:
    """算的過程中計算程式自己印的英文輸出（建網格的訊息等）不上主畫面，收在可展開的技術細節裡。"""
    static = Path(__file__).resolve().parents[2] / "src" / "aosr" / "gui" / "static"
    script = (static / "app.js").read_text(encoding="utf-8")
    page = (static / "index.html").read_text(encoding="utf-8")
    assert '$("run-state").textContent = state.display_text;' in script
    assert not re.search(r'\$\("run-state"\)[^;]*stderr_tail', script)
    assert '$("run-log-text").textContent = state.stderr_tail.join' in script
    assert re.search(r'<details id="run-log" hidden><summary>看出錯紀錄</summary><pre id="run-log-text">', page)
