"""01 門窗在牆面圖上直接擺（老闆 12-01：門窗在 01 加，左邊就地換成那面牆的立面）真網頁：打開「門窗」那一列換到牆面圖，
加一個門就選中它，拖它搬、拖角改大小，一次 0.1 m、不拖出牆；右欄只露選中那一個的格子；點空白取消選取；牆名換面。

房間是考卷自編的那一間（長 7、寬 6、高 3.2；前牆是 x 起點牆，寬 6、高 3.2）。門預設離左 0.3、離地 0、寬 0.9、高 2.1。
位置照牆面圖的畫面座標（站在房間裡看那一面：離左、離地），答案手算。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Request, expect

from tests.engine._input_page_steps import wait_settled
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import DOOR, _open_openings, _row
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write

# 牆面圖上 (離左, 離地) 公尺換成畫面上的點：照 svg 上那一面牆的外框比例算，不讀頁面的換算。
SCREEN = """([a, b]) => {
  const svg = document.getElementById('opening-wall'), wall = svg.querySelector('rect[data-wall]');
  const [width, height] = window.elevationGeometry.wallSize(wall.dataset.wall);
  const x0 = Number(wall.getAttribute('x')), y0 = Number(wall.getAttribute('y'));
  const scale = Number(wall.getAttribute('width')) / width;
  const point = new DOMPoint(x0 + a * scale, y0 + (height - b) * scale).matrixTransform(svg.getScreenCTM());
  return [point.x, point.y];
}"""
PLACE = "() => { const picked = initialOpenings.picked(); return initialOpenings.items(picked.wall).find(item => item.id === picked.id).place; }"


def _door_on_front_wall(page: Page, wall: str = "前牆") -> None:
    _open_openings(page)
    expect(page.locator("#view-opening-wall")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#opening-wall")).to_be_visible()
    editor = page.locator(".initial-openings")
    editor.get_by_label("加在哪面牆").select_option(label=wall)
    editor.get_by_label("加哪一種").select_option(DOOR)
    editor.locator("#initial-opening-add").click()
    expect(_row(page)).to_contain_text("門 1")
    page.wait_for_function("initialOpenings.picked() !== null && !inputBusy")
    wait_settled(page)


def _drag(page: Page, start: tuple[float, float], end: tuple[float, float]) -> None:
    """按住拖到終點時還沒切牆、沒存檔（放開才切，Astra 審 #1498 第 12 條）。"""
    x0, y0 = page.evaluate(SCREEN, list(start))
    x1, y1 = page.evaluate(SCREEN, list(end))
    sent: list[str] = []

    def watch(request: Request) -> None:
        if request.method == "POST" and "/api/plan" not in request.url:
            sent.append(request.url)

    page.on("request", watch)
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move((x0 + x1) / 2, (y0 + y1) / 2, steps=4)
    page.mouse.move(x1, y1, steps=4)
    page.wait_for_timeout(100)
    page.remove_listener("request", watch)
    assert sent == []
    page.mouse.up()
    page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
    wait_settled(page)


def test_a_door_is_dragged_and_resized_on_the_wall_view(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page)
        assert page.locator("#opening-wall rect[data-wall]").get_attribute("data-wall") == "x0"
        # 前牆那一列還是牆本身的材質，不寫成門。
        expect(page.locator('#initial-materials .initial-row[data-group="x0"]')).not_to_contain_text("門")
        # 加好就選中：右欄只露它那一行、牆面圖上畫四角。
        expect(page.locator(".initial-opening")).to_have_count(1)
        expect(page.locator("#opening-wall [data-opening-handle]")).to_have_count(4)
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.3, "bottom": 0, "width": 0.9, "height": 2.1})
        # 往左 0.2、往上 0.4：門貼著地（離地不動）；離左 0.1 不到最小邊，整塊貼到牆邊、寬照舊 0.9（Astra 審 #1498 第 2、5 條）。
        _drag(page, (0.75, 1.0), (0.55, 1.4))
        assert page.evaluate(PLACE) == pytest.approx({"left": 0, "bottom": 0, "width": 0.9, "height": 2.1})
        # 抓門的中間往右 0.63、往上 0.04：一次 0.1 m → 離左 0.6，離地不動。
        _drag(page, (0.45, 1.0), (1.08, 1.04))
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.6, "bottom": 0, "width": 0.9, "height": 2.1})
        expect(page.locator(".initial-opening").get_by_label("離左")).to_have_value("0.6")
        # 右上角往右 0.26、往下 0.24 → 寬 1.2、高 1.9。
        _drag(page, (1.5, 2.1), (1.76, 1.86))
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.6, "bottom": 0, "width": 1.2, "height": 1.9})
        # 往左拖過頭：停在牆邊（離左 0）。
        _drag(page, (1.0, 1.0), (-3.0, 1.0))
        assert cast(dict[str, float], page.evaluate(PLACE))["left"] == pytest.approx(0)
        _assert_quiet(watched)


def test_empty_wall_drops_the_pick_and_the_wall_names_switch_faces(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page)
        x, y = page.evaluate(SCREEN, [4.5, 2.8])
        page.mouse.click(x, y)
        page.wait_for_function("initialOpenings.picked() === null")
        expect(page.locator(".initial-opening")).to_have_count(0)
        expect(page.locator("#initial-openings-hint")).to_be_visible()
        expect(page.locator("#opening-wall [data-opening-handle]")).to_have_count(0)
        # 點門：選回來、右欄露它那一行。
        x, y = page.evaluate(SCREEN, [0.75, 1.0])
        page.mouse.click(x, y)
        page.wait_for_function("initialOpenings.picked() !== null")
        expect(page.locator(".initial-opening")).to_have_count(1)
        # 換到後牆：牆面圖換那一面、選取放掉、「加在哪面牆」跟著換。
        page.locator("#opening-walls button", has_text="後牆").click()
        expect(page.locator("#opening-walls button", has_text="後牆")).to_have_attribute("aria-pressed", "true")
        assert page.locator("#opening-wall rect[data-wall]").get_attribute("data-wall") == "xL"
        expect(page.locator("#opening-wall g[data-opening]")).to_have_count(0)
        expect(page.locator(".initial-openings").get_by_label("加在哪面牆")).to_have_value("xL")
        assert page.evaluate("initialOpenings.picked()") is None
        _assert_quiet(watched)


def test_the_wall_picker_drops_the_pick_and_a_click_on_the_wall_view_opens_its_fields(tmp_path: Path, browser: Browser) -> None:
    """Astra 審 #1498 第 1 條：「加在哪面牆」換到後牆，前牆那一個的格子（含「刪掉」）不留著；
    第 9 條：右欄在別頁、從「牆面」直接進來點一個門窗，右欄跟著打開它的格子。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page)
        page.locator(".initial-openings").get_by_label("加在哪面牆").select_option(label="後牆")
        page.wait_for_function("initialOpenings.picked() === null")
        expect(page.locator(".initial-opening")).to_have_count(0)
        assert page.locator("#opening-wall rect[data-wall]").get_attribute("data-wall") == "xL"
        # 右欄換到別頁（12-05 分頁；以前是收起門窗那一列），從圖框上方的「牆面」進來，換回前牆點門：右欄跟著換回「門窗」那一頁。
        show_setup_tab(page, "materials")
        expect(page.locator(".initial-openings")).to_be_hidden()
        page.locator("#view-opening-wall").click()
        page.locator("#opening-walls button", has_text="前牆").click()
        x, y = page.evaluate(SCREEN, [0.75, 1.0])
        page.mouse.click(x, y)
        expect(page.locator("#setup-tab-openings")).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".initial-opening")).to_have_count(1)
        expect(page.locator(".initial-opening")).to_be_visible()
        # 再換走、點同一個（已經選著）：一樣換回「門窗」（審 #1681 第 2 條：選取沒變時不經過 select）。
        # 按「材質」左邊換成 3D（老闆 12-05），再從「牆面」進來。
        show_setup_tab(page, "materials")
        expect(page.locator("#view-room-3d")).to_have_attribute("aria-pressed", "true")
        page.locator("#view-opening-wall").click()
        page.mouse.click(x, y)
        expect(page.locator("#setup-tab-openings")).to_have_attribute("aria-pressed", "true")
        _assert_quiet(watched)


def test_a_door_on_the_back_wall_moves_the_way_it_is_seen(tmp_path: Path, browser: Browser) -> None:
    """Astra 審 #1498 第 12 條：後牆（x 終點牆）有門時也拖一次。站在房間裡看後牆，左手邊是 y 大的那一頭（寬 6）：
    門離左 0.3、寬 0.9 在 y 4.8～5.7；往右搬 0.6 → 離左 0.9，y 4.2～5.1。答案手算，不讀頁面的換算。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page, "後牆")
        assert page.locator("#opening-wall rect[data-wall]").get_attribute("data-wall") == "xL"
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.3, "bottom": 0, "width": 0.9, "height": 2.1})
        zone = "() => scheme.scene.surface_zones_by_wall.xL.find(zone => zone.id === initialOpenings.picked().id)"
        assert cast(dict[str, object], page.evaluate(zone))["u_m"] == pytest.approx([4.8, 5.7])
        _drag(page, (0.75, 1.0), (1.35, 1.0))
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.9, "bottom": 0, "width": 0.9, "height": 2.1})
        assert cast(dict[str, object], page.evaluate(zone))["u_m"] == pytest.approx([4.2, 5.1])
        _assert_quiet(watched)


DOOR_AT_START = {"left": 0.3, "bottom": 0, "width": 0.9, "height": 2.1}
FRONT_DOOR = "() => initialOpenings.items('x0')[0].place"


def test_a24_a_drag_held_across_a_scheme_switch_writes_nothing(tmp_path: Path, browser: Browser) -> None:
    """g2 A24：在 A 方案按住門拖到一半，另一個動作（這裡直接叫頁面自己的打開）換到 B 方案——同一面前牆、同樣有一個代號 z1 的門，
    才放開。修前拖曳只記牆，放開就把位置寫進 B 的門；換了方案這一次拖就作廢，B 的門不動。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page)
        other = cast(dict[str, object], page.evaluate("() => structuredClone(scheme)")) | {"scheme_id": "room-other"}
        assert page.request.put(f"{base}/api/schemes/room-other", data=other, headers={"If-None-Match": "*"}).ok
        x0, y0 = page.evaluate(SCREEN, [0.75, 1.0])
        x1, y1 = page.evaluate(SCREEN, [1.75, 1.0])
        page.mouse.move(x0, y0)
        page.mouse.down()
        page.mouse.move(x1, y1, steps=4)
        assert page.evaluate("name => openScheme(name)", "room-other") is True
        page.wait_for_function("name => document.getElementById('save-id').value === name", arg="room-other")
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        page.mouse.move(x1 + 4, y1, steps=2)
        page.mouse.up()
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        wait_settled(page)
        assert page.evaluate(FRONT_DOOR) == pytest.approx(DOOR_AT_START)
        assert watched.page_errors == []


def test_l2_a_buttonless_mouse_move_drops_a_drag_that_never_started(tmp_path: Path, browser: Browser) -> None:
    """agy 修補 L2（Fable 審）：按住門、還沒拖到 3 px 就在視窗外放開，頁面收不到放開；之後空手把滑鼠移回圖上，瀏覽器送的是
    buttons 0 的滑鼠移動。修前沒看 buttons，照樣當成拖，門跟著游標跑、下一次放開就寫回去；空手移動要當成手勢取消，不寫回。
    視窗外放開做不出來：按住之後直接送一個 buttons 0 的滑鼠移動（指標代號用按下那一下的），再放開。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page)
        x0, y0 = page.evaluate(SCREEN, [0.75, 1.0])
        x1, y1 = page.evaluate(SCREEN, [2.75, 1.0])
        page.evaluate("() => window.addEventListener('pointerdown', event => { window.heldPointer = event.pointerId; }, {once: true, capture: true})")
        page.mouse.move(x0, y0)
        page.mouse.down()
        page.mouse.move(x0 + 1, y0)
        page.evaluate("""([x, y]) => window.dispatchEvent(new PointerEvent('pointermove',
            {pointerId: window.heldPointer, pointerType: 'mouse', isPrimary: true, buttons: 0, clientX: x, clientY: y}))""", [x1, y1])
        page.mouse.up()
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        wait_settled(page)
        assert page.evaluate(PLACE) == pytest.approx(DOOR_AT_START)
        assert watched.page_errors == []


# 平面圖上那一個門：開口那一條與門扇的兩端換回公尺，連同它沿牆的方案座標。
# 換算不經過 planMap（產品畫門用的那一套，toScreen 與 toRoom 成對的錯會互相抵銷）：
# 照畫出來的房間框與已知的房間尺寸手算。這個房間的前牆是 x 起點牆（前牆朝上），畫面向下量房間 x、向右量房間 y，
# 所以房間框的高除以 Lx 就是每公尺幾個畫面點（同 test_gui_furniture_drawings_browser.py 的 _polygon_meters）。
PLAN_DOOR = """() => {
  const svg = document.getElementById('plan-xy'), room = svg.querySelector('rect');
  const left = Number(room.getAttribute('x')), top = Number(room.getAttribute('y'));
  const scale = Number(room.getAttribute('height')) / scheme.scene.room_m.Lx;
  const back = text => text.trim().split(/\\s+/).map(pair => pair.split(',').map(Number))
    .map(([x, y]) => [(y - top) / scale, (x - left) / scale]);
  const lines = svg.querySelectorAll('g[data-plan-opening] polyline');
  const picked = initialOpenings.picked();
  const item = initialOpenings.items(picked.wall).find(entry => entry.id === picked.id);
  return {opening: back(lines[1].getAttribute('points')), leaf: back(lines[2].getAttribute('points')), u_m: item.u_m};
}"""


def test_the_tabs_pick_the_view_and_a_door_shows_on_the_plan(tmp_path: Path, browser: Browser) -> None:
    """老闆 12-05：按右欄「家具」「門窗」左邊看平面、按「材質」看 3D；門窗在平面上也標出來（門扇與開門的弧線），
    點平面上那一個門就選中它、右欄換到「門窗」。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page)
        for tab, view in (("furniture", "plan-xy"), ("materials", "room-3d"), ("openings", "plan-xy")):
            show_setup_tab(page, tab)
            expect(page.locator(f"#view-{view}")).to_have_attribute("aria-pressed", "true")
        door = page.locator("#plan-xy g[data-plan-opening]")
        expect(door).to_have_count(1)
        expect(door.locator("polyline")).to_have_count(4)  # 點得到的那一條、開口、門扇、弧線
        # 畫在那一面牆上、照它沿牆的位置：開口那一條換回公尺，兩端都在牆線上、正是門的那一段；門扇從一端往房內開。
        wall = page.evaluate("initialOpenings.picked().wall")
        placed = page.evaluate(PLAN_DOOR)
        size = page.evaluate("[scheme.scene.room_m.Lx, scheme.scene.room_m.Ly]")
        across, along = (0, 1) if wall[0] == "x" else (1, 0)
        line = 0.0 if wall[1] == "0" else size[across]
        assert all(abs(point[across] - line) < 1e-6 for point in placed["opening"])
        assert sorted(round(point[along], 6) for point in placed["opening"]) == [round(u, 6) for u in placed["u_m"]]
        leaf_tip = placed["leaf"][1]
        assert abs(leaf_tip[across] - line) > 0.5 and 0 < leaf_tip[across] < size[across]
        # 墊在喇叭、座位、家具底下（那幾樣照樣點得到）：門窗那一層排在它們前面。
        assert page.evaluate("""() => { const svg = document.getElementById('plan-xy'), kids = [...svg.children];
          const layer = kids.indexOf(svg.querySelector('.plan-openings'));
          return kids.every((node, index) => !node.matches('g[data-keys], g[data-furniture]') || index > layer); }""")
        page.evaluate("wall => initialOpenings.select(wall, null)", wall)
        show_setup_tab(page, "materials")
        show_setup_tab(page, "furniture")
        expect(page.locator("#view-plan-xy")).to_have_attribute("aria-pressed", "true")
        # 真的點下去（經過命中判定與家具那一支的按下）：點門扇中間。
        box = door.locator("polyline").nth(2).bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_function("initialOpenings.picked() !== null")
        expect(page.locator("#setup-tab-openings")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#view-plan-xy")).to_have_attribute("aria-pressed", "true")
        _assert_quiet(watched)
