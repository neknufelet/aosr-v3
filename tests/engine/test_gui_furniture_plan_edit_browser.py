"""01 家具在平面圖上直接擺（老闆 12-01 畫布留言）真網頁：點一件選中、拖它移動、拖角改大小、天雲轉 90 度、對中，
一次 0.1 m、不拖出房間；右欄只露選中那一件的數字；3D 照存的家具畫出來（有沙發就不畫預設椅子）。

房間是「開一間新的」參考房（長 6、寬 4、高 3；喇叭靠 x 起點牆，左右中線 y＝2；主位 x 3.2、y 2），按「聆聽姿勢」放沙發與茶几。
人面向 −x：前方＝−x、左方＝−y。沙發（寬 1.8 沿 y、深 0.75 沿 x）底面中心 x 3.125、y 2；茶几（寬 1.2、深 0.6）中心 x 2.05、y 2。
答案照考卷自己換算的前方、左方。"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast
from urllib.parse import quote

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import add_furniture, open_example_scheme, pick_furniture, reveal, wait_settled
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser

SCREEN = """([u, v]) => {
  const svg = document.getElementById('plan-xy'), map = JSON.parse(svg.dataset.map);
  const point = new DOMPoint(map.left + (u - map.u0) * map.scale, map.base - (v - map.v0) * map.scale).matrixTransform(svg.getScreenCTM());
  return [point.x, point.y];
}"""


def _listening_room(page: Page, url: str, tmp_path: Path) -> None:
    open_example_scheme(page, url, tmp_path, "furnished", new_room=True)
    wait_settled(page)
    with page.expect_response(lambda response: response.url.endswith("/api/input-edit")) as edited:
        in_step(page, "#shortcut-listening").click()
    assert edited.value.ok
    wait_settled(page)


def _bare_room(page: Page, url: str, tmp_path: Path) -> None:
    """開新房間預設工作模式、帶一張書桌（老闆 12-03）：這幾題要從沒家具（畫預設椅子）的房間比起，先把書桌拿掉再存。"""
    reply = page.request.get(f"{url}/api/example?template=reference&new=1")
    assert reply.ok, reply.text()
    scheme = cast(dict[str, object], reply.json()["scheme"]) | {"scheme_id": "bare", "furniture": []}
    path = tmp_path / "schemes" / "bare.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scheme, ensure_ascii=False), encoding="utf-8")
    page.goto(f"{url}/?scheme={quote('bare')}", wait_until="networkidle")
    page.wait_for_function("document.body.dataset.inputReady === 'true' && !document.querySelector('main').inert && !inputBusy")
    wait_settled(page)


def _item(page: Page, furniture_id: str) -> dict[str, object]:
    return cast(dict[str, object], page.evaluate("id => scheme.furniture.find(item => item.furniture_id === id)", furniture_id))


def _drag(page: Page, start: tuple[float, float], end: tuple[float, float],
          held: Callable[[], None] | None = None) -> None:
    """照公尺換成畫面上的點拖；放開後等寫回那幾格、自動檢查重畫完。held：按住、拖到終點還沒放開時要查的事。"""
    x0, y0 = page.evaluate(SCREEN, list(start))
    x1, y1 = page.evaluate(SCREEN, list(end))
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move((x0 + x1) / 2, (y0 + y1) / 2, steps=4)
    page.mouse.move(x1, y1, steps=4)
    if held is not None:
        held()
    page.mouse.up()
    wait_settled(page)


# 平面圖上那一件畫出來的外框（公尺）：照伺服器排好的那一份（shownPlan），不是頁面自己算的。
BOX = """id => {
  const ring = shownPlan.furniture.find(item => item.id === id).polygon;
  const xs = ring.map(p => p[0]), ys = ring.map(p => p[1]);
  return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
}"""


def _handle(page: Page, name: str) -> tuple[float, float]:
    box = page.locator(f'#plan-xy [data-furniture-handle="{name}"]').bounding_box()
    assert box is not None
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def test_drag_moves_in_tenth_metre_steps_and_stops_at_the_wall(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "sofa")
        # 抓沙發靠角的一點（正中間是主位那一點），往 +x 0.33、往 −y 0.27：一次 0.1 m，變成 +0.3、−0.3。
        # 前方＝−x，所以前方 0.075 − 0.3；左方＝−y，所以左方 0 + 0.3。
        # 按住拖的時候只挪畫面，數字格要等放開才寫。
        _drag(page, (3.4, 2.8), (3.73, 2.53),
              held=lambda: expect(page.locator("#furniture-sofa-x")).to_have_value("3.125"))
        assert cast(dict[str, float], _item(page, "sofa")["placement"]) == {
            "forward_m": pytest.approx(-0.225), "left_m": pytest.approx(0.3), "bottom_height_m": 0, "yaw_deg": 0}
        # 再往後牆拖 5 m：沙發後緣停在後牆 x 6（現在 x 3.05～3.8，最多再走 2.2）。
        _drag(page, (3.7, 2.5), (8.7, 2.5))
        assert cast(dict[str, float], _item(page, "sofa")["placement"])["forward_m"] == pytest.approx(-2.425)
        # 數字格跟著寫好、寫的是房間座標（右欄只露沙發那一組）。
        expect(page.locator("#furniture-sofa-x")).to_have_value("5.625")
        expect(page.locator("#furniture-sofa-fields")).to_be_visible()
        expect(page.locator("#furniture-table-fields")).to_be_hidden()
        _assert_quiet(watched)


def test_releasing_outside_the_plan_ends_the_drag(tmp_path: Path, browser: Browser) -> None:
    """按住沙發一下就甩出平面圖外、在圖外放開（逐塊審主線第二步 agy 第二輪 B06）：放開那一下要收得到——
    照一般拖法寫回一次（拖過頭就停在後牆），之後滑鼠空手移回圖上，沙發不准黏著游標跑，在那裡點一下也不再挪。
    修前移動與放開只綁在圖上，圖外放開收不到，拖到一半的狀態一直留著。"""
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "sofa")
        box = page.locator("#plan-xy").bounding_box()
        assert box is not None
        x0, y0 = page.evaluate(SCREEN, [3.4, 2.8])
        page.mouse.move(x0, y0)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] + 40, y0)  # 一下就到圖外
        page.mouse.up()
        wait_settled(page)
        after = cast(dict[str, float], _item(page, "sofa")["placement"])
        assert after["forward_m"] == pytest.approx(-2.425)  # 往 +x 拖過頭：後緣停在後牆 x 6
        x1, y1 = page.evaluate(SCREEN, [1.0, 1.0])
        page.mouse.move(x1, y1, steps=4)  # 空手移回圖上
        expect(page.locator('#plan-xy g[data-furniture="sofa"]')).not_to_have_attribute("transform", re.compile("."))
        page.mouse.click(x1, y1)
        wait_settled(page)
        assert cast(dict[str, float], _item(page, "sofa")["placement"]) == after
        _assert_quiet(watched)


def test_corner_resize_then_centre_puts_the_table_back_on_the_speakers_line(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "table")
        # 茶几 x 1.75～2.35、y 1.4～2.6；右上角（x、y 都大的那一角）拉 +0.26、+0.14 → +0.3、+0.1。
        # 沿 x 0.9（深）、沿 y 1.3（寬）；中心挪 +0.15、+0.05 → 前方 1.15 − 0.15、左方 0 − 0.05。
        x, y = _handle(page, "ne")
        x1, y1 = page.evaluate(SCREEN, [2.35 + 0.26, 2.6 + 0.14])
        x0, y0 = page.evaluate(SCREEN, [2.35, 2.6])
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + (x1 - x0), y + (y1 - y0), steps=6)
        page.mouse.up()
        wait_settled(page)
        table = _item(page, "table")
        assert [table["width_m"], table["depth_m"]] == pytest.approx([1.3, 0.9])
        placement = cast(dict[str, float], table["placement"])
        assert [placement["forward_m"], placement["left_m"]] == pytest.approx([1.0, -0.05])
        # 對中：兩支喇叭的中線 y 2 → 左方回到 0，前後不動。圖還沒重畫就連按兩下，也只挪一次。
        page.evaluate("() => { const button = document.getElementById('furniture-centre'); button.click(); button.click(); }")
        wait_settled(page)
        placement = cast(dict[str, float], _item(page, "table")["placement"])
        assert [placement["forward_m"], placement["left_m"]] == pytest.approx([1.0, 0])
        _assert_quiet(watched)


def test_cloud_turns_a_quarter_and_clicking_empty_floor_drops_the_selection(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        add_furniture(page, "ceiling_cloud")  # 放下去就換到平面圖、選中它
        expect(page.locator("#furniture-cloud-fields")).to_be_visible()
        expect(page.locator('#furniture-list button[aria-pressed="true"]')).to_have_text("天雲")
        before = cast(dict[str, object], _item(page, "cloud")["placement"])
        assert before["yaw_deg"] == 90
        x0, x1, y0, y1 = cast(list[float], page.evaluate(BOX, "cloud"))
        # 轉是按著那一下寫回數字格，放開後才用 setTimeout 補發自動檢查：SETTLED 可能在那一次還沒發之前就成立，
        # 圖還是轉之前那一份。等頂條記的那一次檢查對上現在這一次改動（自動存檔那一次 /api/plan 不寫這個記號）再看。
        page.mouse.click(*_handle(page, "turn"))
        page.wait_for_function("planShownFor.scheme === scheme && planShownFor.revision === editRevision")
        wait_settled(page)
        after = cast(dict[str, object], _item(page, "cloud")["placement"])
        assert after == {**before, "yaw_deg": 180}  # 中心不動（轉完還在房間裡），寬深對調
        expect(page.locator("#furniture-cloud-yaw_deg")).to_have_value("180")
        # 圖上也真的轉了：沿 x、沿 y 的長度對調。
        u0, u1, v0, v1 = cast(list[float], page.evaluate(BOX, "cloud"))
        assert [u1 - u0, v1 - v0] == pytest.approx([y1 - y0, x1 - x0])
        # 點空白地板：取消選取，右欄不留數字，只剩一句怎麼改。
        x, y = page.evaluate(SCREEN, [5.5, 0.3])
        page.mouse.click(x, y)
        page.wait_for_function("window.furniturePicked() === null")
        for role in ("sofa", "table", "cloud"):
            expect(page.locator(f"#furniture-{role}-fields")).to_be_hidden()
        expect(page.locator("#furniture-picked")).to_be_hidden()
        expect(page.locator("#furniture-pick-hint")).to_be_visible()
        expect(page.locator('#furniture-list button[aria-pressed="true"]')).to_have_count(0)
        # 右欄上面那一排點回來（圖畫不出來時也靠它回到數字格）。
        page.locator("#furniture-list button", has_text="天雲").click()
        page.wait_for_function("window.furniturePicked() === 'cloud'")
        expect(page.locator("#furniture-cloud-fields")).to_be_visible()
        _assert_quiet(watched)


def test_unbuildable_plan_keeps_the_picked_fields_and_clears_the_3d_furniture(tmp_path: Path, browser: Browser) -> None:
    """清空沙發寬度：圖畫不出來，選取與那一格照樣留著能補；3D 不留舊的沙發、茶几（畫回預設椅子）。"""
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _bare_room(page, url, tmp_path)
        page.locator("#view-room-3d").click()
        bare = cast(int, page.evaluate(LINES))
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "sofa")
        width = page.locator("#furniture-sofa-width_m")
        width.fill("")
        width.press("Tab")
        wait_settled(page)
        page.wait_for_function("!document.querySelector('#plan-xy g[data-furniture]')")
        assert page.evaluate("window.furniturePicked()") == "sofa"
        expect(width).to_be_visible()
        page.locator("#view-room-3d").click()
        assert page.evaluate(LINES) == bare
        width.fill("1.8")
        width.press("Tab")
        wait_settled(page)
        page.wait_for_function("document.querySelectorAll('#plan-xy g[data-furniture]').length === 2")
        watched.console_errors.clear()
        _assert_quiet(watched)


def test_drag_stops_at_a_cut_corner(tmp_path: Path, browser: Browser) -> None:
    """切角的房間：天雲往切掉的那一角拖，停在斜牆裡面（四角都在房間輪廓裡），存得進去。"""
    from tests.engine.test_stage_two_plan_room import _plan

    cut = {"along_end_m": 1.5, "along_side_m": 1.5}
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        reply = page.request.get(f"{url}/api/example?new=1")
        assert reply.ok, reply.text()
        scheme = cast(dict[str, object], reply.json()["scheme"]) | {"scheme_id": "cut", "furniture": []}  # 新房間預設的書桌不擋路
        scene = cast(dict[str, object], scheme["scene"])
        scene["plan"] = _plan(back_left=cut, back_right=cut).model_dump(mode="json")
        path = tmp_path / "schemes" / "cut.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scheme, ensure_ascii=False), encoding="utf-8")
        page.goto(f"{url}/?scheme={quote('cut')}", wait_until="networkidle")
        page.wait_for_function("document.body.dataset.inputReady === 'true' && !document.querySelector('main').inert && !inputBusy")
        wait_settled(page)
        add_furniture(page, "ceiling_cloud")
        wait_settled(page)
        x0, x1, y0, y1 = cast(list[float], page.evaluate(BOX, "cloud"))
        # 從天雲中間往 (6, 0) 那一角拖過頭。
        _drag(page, ((x0 + x1) / 2, (y0 + y1) / 2), (7.0, -1.0))
        inside = page.evaluate("""() => {
          const ring = shownPlan.outline, box = shownPlan.furniture.find(item => item.id === 'cloud').polygon;
          return box.every(([x, y]) => ring.every((a, i) => { const b = ring[(i + 1) % ring.length];
            return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= -1e-9; }));
        }""")
        assert inside
        u0, u1, v0, v1 = cast(list[float], page.evaluate(BOX, "cloud"))
        assert (u0 + u1) / 2 > (x0 + x1) / 2 and (v0 + v1) / 2 < (y0 + y1) / 2  # 真的往那一角挪了
        expect(page.locator("#furniture-cloud-fields")).to_be_visible()
        _assert_quiet(watched)


# 3D 每畫一條線就是一次 lineTo：沙發 48 條（座、椅背、兩邊扶手各一個盒子）、茶几 16 條（桌板 12 加 4 支腳），
# 坐沙發時不畫預設椅子（11 條：座面 4 邊、4 支腳、椅背 3 條）。
LINES = """() => {
  let count = 0;
  const original = CanvasRenderingContext2D.prototype.lineTo;
  CanvasRenderingContext2D.prototype.lineTo = function (...args) { count += 1; return original.apply(this, args); };
  try { window.drawRoom3d(); } finally { CanvasRenderingContext2D.prototype.lineTo = original; }
  return count;
}"""
# 同一張圖畫出的每一點（取到 0.1 像素）：比線的位置，不只比條數。
POINTS = """() => {
  const points = [];
  const original = CanvasRenderingContext2D.prototype.lineTo;
  CanvasRenderingContext2D.prototype.lineTo = function (x, y) { points.push(`${x.toFixed(1)},${y.toFixed(1)}`); return original.call(this, x, y); };
  try { window.drawRoom3d(); } finally { CanvasRenderingContext2D.prototype.lineTo = original; }
  return points;
}"""


def test_room_3d_draws_the_stored_furniture_instead_of_the_default_chair(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _bare_room(page, url, tmp_path)
        page.locator("#view-room-3d").click()
        bare = cast(int, page.evaluate(LINES))
        with page.expect_response(lambda response: response.url.endswith("/api/input-edit")):
            in_step(page, "#shortcut-listening").click()
        wait_settled(page)
        page.wait_for_function("(document.getElementById('plan-xy').querySelectorAll('g[data-furniture]').length === 2)")
        page.locator("#view-room-3d").click()
        assert page.evaluate(LINES) == bare + 48 + 16 - 11
        page.locator("#plan-frame").screenshot(path=str(tmp_path / "room-3d-furniture.png"))
        # 茶几放寬：條數不變，線的位置跟著換（不是畫在同一點上湊條數）。
        before = cast(list[str], page.evaluate(POINTS))
        assert len(set(before)) > 60
        pick_furniture(page, "table")
        page.locator("#furniture-table-width_m").fill("1.6")
        page.locator("#furniture-table-width_m").press("Tab")
        wait_settled(page)
        page.locator("#view-room-3d").click()
        after = cast(list[str], page.evaluate(POINTS))
        assert len(after) == len(before) and after != before
        _assert_quiet(watched)


def _commit(page: Page, selector: str, value: str) -> None:
    field = reveal(page, selector)
    field.fill(value)
    field.press("Tab")
    wait_settled(page)


def test_seat_furniture_fields_are_room_xy_and_still_follow_the_seat(tmp_path: Path, browser: Browser) -> None:
    """老闆 12-02：沙發、茶几的格子跟天雲一樣只寫房間 x、y；存檔照舊是「主位前方、左方」，02 移主位時跟著人走。
    右欄捲到最下面，平面圖還留在畫面上（拉到茶几就看不到圖了）。"""
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "table")
        expect(page.locator("#furniture-table-x")).to_have_value("2.05")
        expect(page.locator("#furniture-table-y")).to_have_value("2")
        assert page.locator("#furniture-table-forward_m").count() == 0
        # 打房間座標 x 2.2、y 1.7（不碰沙發）：人在 x 3.2、y 2、面向 −x，所以前方 1、左方 0.3。
        _commit(page, "#furniture-table-x", "2.2")
        _commit(page, "#furniture-table-y", "1.7")
        placement = cast(dict[str, float], _item(page, "table")["placement"])
        assert [placement["forward_m"], placement["left_m"]] == pytest.approx([1.0, 0.3])
        # 主位往後牆挪 0.3：茶几跟著走，格子照新的房間座標寫，存的前方、左方不變。
        _commit(page, "#receiver-main-x", "3.5")
        expect(page.locator("#furniture-table-x")).to_have_value("2.5")
        expect(page.locator("#furniture-table-y")).to_have_value("1.7")
        placement = cast(dict[str, float], _item(page, "table")["placement"])
        assert [placement["forward_m"], placement["left_m"]] == pytest.approx([1.0, 0.3])
        # 畫面矮到右欄要捲：捲到底，平面圖還在頂列下面。
        page.set_viewport_size({"width": 1440, "height": 640})
        page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
        assert cast(int, page.evaluate("scrollY")) > 100
        box, bar = page.locator("#plan-xy").bounding_box(), page.locator(".app-top").bounding_box()
        assert box is not None and bar is not None and bar["y"] + bar["height"] - 1 <= box["y"] < 200
        _assert_quiet(watched)


def test_typed_room_xy_is_taken_once_and_only_on_the_typed_axis(tmp_path: Path, browser: Browser) -> None:
    """Astra 審 #1501：x 改了又改回原值要算數；主位剛挪、預覽還沒回來時只改 y，x 照存的前方在新主位算，不拿格子裡的舊 x。
    茶几在主位（x 3.2、y 2）前方 1.15（x 2.05），人面向 −x：前方＝3.2 − x、左方＝2 − y。"""
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "table")
        _commit(page, "#furniture-table-x", "2.25")
        assert cast(dict[str, float], _item(page, "table")["placement"])["forward_m"] == pytest.approx(0.95)
        _commit(page, "#furniture-table-x", "2.05")
        assert cast(dict[str, float], _item(page, "table")["placement"])["forward_m"] == pytest.approx(1.15)
        placement = cast(dict[str, float], page.evaluate("""() => {
          const typed = (id, value) => {
            const input = document.getElementById(id);
            input.value = value; input.dispatchEvent(new Event('input', {bubbles: true}));
          };
          typed('receiver-main-x', '3.5'); typed('furniture-table-y', '1.75');
          collect();
          return structuredClone(scheme.furniture.find(item => item.furniture_id === 'table').placement);
        }"""))
        assert [placement["forward_m"], placement["left_m"]] == pytest.approx([1.15, 0.25])
        wait_settled(page)
        expect(page.locator("#furniture-table-x")).to_have_value("2.35")
        expect(page.locator("#furniture-table-y")).to_have_value("1.75")
        _assert_quiet(watched)
