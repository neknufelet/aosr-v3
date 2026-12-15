"""平面圖前牆朝上；用畫面上的外框與記號核對方向，用方案數字核對拖曳。"""
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Locator, Page, Request, expect

from aosr.gui.plan_view import plan_for
from aosr.gui.wall_words import front_wall
from aosr.reporting.scheme import Scheme
from tests.engine import _furniture_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._gui_furniture_drawings import listening_document
from tests.engine._input_page_steps import pick_furniture, recheck, show_view, wait_settled
from tests.engine._input_step import in_step, show_setup_tab
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_furniture_plan_edit_browser import _item
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_opening_wall_browser import _door_on_front_wall
from tests.engine.test_gui_plan_room_outline import _with_plan

Box = dict[str, float]


def _box(locator: Locator) -> Box:
    # 先等它看得到（bounding_box 不等看不看得到，元素在、但正被重畫換掉或藏著時直接回 None）。
    expect(locator).to_be_visible()
    box = locator.bounding_box()
    assert box is not None, f"看不到 {locator}"
    return cast(Box, box)


def _opened_drawn(page: Page, name: str) -> None:
    """開方案，等這次開方案的平面圖檢查回來、畫上去才回來。_opened 在 /api/plan 送出後、回覆前就放行（實測：放行
    1185 ms、回覆 1213 ms、整張平面圖重畫 1215 ms），之後量的元素會被那一次重畫換掉（雲端 #1730 偶發紅）；
    wait_settled 等的就是「最新那一次平面圖檢查回來、畫上去」（_input_page_steps.SETTLED）。"""
    _opened(page, name)
    wait_settled(page)


def _middle(box: Box) -> tuple[float, float]:
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _inside(inner: Box, outer: Box) -> None:
    for axis, extent in (("x", "width"), ("y", "height")):
        assert outer[axis] <= inner[axis]
        assert inner[axis] + inner[extent] <= outer[axis] + outer[extent]


def _wall_label(plan: Locator, wall: str) -> Box:
    return _box(plan.locator(f'.plan-wall-name[data-wall="{wall}"]'))


def _drag(page: Page, handle: Locator, dy: float) -> None:
    handle.scroll_into_view_if_needed()
    x, y = _middle(_box(handle))
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y + dy, steps=5)
    page.mouse.up()


def _drag_off_centre(page: Page, polygon: Locator, dy: float) -> None:
    """按住那一件偏一邊的一點（正中間是主位那一點，按下去不算拖到家具）上下拖一段畫面上的距離，放開。"""
    box = _box(polygon)
    x, y = box["x"] + box["width"] * 0.25, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y + dy, steps=5)
    page.mouse.up()


def _ends(wall: Locator, left: str, right: str) -> None:
    expect(wall.locator('.wall-end[data-end="left"]')).to_have_text(f"← {left}")
    expect(wall.locator('.wall-end[data-end="right"]')).to_have_text(f"{right} →")


@pytest.mark.parametrize(("facing", "front", "back", "left", "right"), [
    ("west", "x0", "xL", "y0", "yL"),
    ("east", "xL", "x0", "yL", "y0"),
    ("south", "y0", "yL", "xL", "x0"),
    ("north", "yL", "y0", "x0", "xL"),
])
def test_each_front_wall_is_above_the_speakers_and_seat(
    browser: Browser, tmp_path: Path, facing: str, front: str, back: str, left: str, right: str,
) -> None:
    document = cases.document(facing=facing) | {"scheme_id": ROOM}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 6, "Ly": 6, "Lz": 3}
    _write(tmp_path, document)
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        show_view(page, "plan-xy")
        plan = page.locator("#plan-xy")
        room = _box(plan.locator(":scope > rect").first)
        lx, ly = _middle(_box(plan.locator('g[data-keys~="speaker:left"] circle')))
        rx, ry = _middle(_box(plan.locator('g[data-keys~="speaker:right"] circle')))
        _, seat_y = _middle(_box(plan.locator('g[data-keys~="receiver:main"] circle')))
        assert lx < rx and max(ly, ry) < seat_y
        assert _wall_label(plan, front)["y"] < room["y"]
        assert _wall_label(plan, back)["y"] > room["y"] + room["height"]
        left_label = _wall_label(plan, left)
        assert left_label["x"] + left_label["width"] < room["x"]
        assert _wall_label(plan, right)["x"] > room["x"] + room["width"]
        _assert_quiet(watched)


def test_left_wall_door_near_front_is_upper_left_in_plan_and_on_right_in_elevation(
    browser: Browser, tmp_path: Path,
) -> None:
    document = _room(ROOM)
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 5.22, "Ly": 4.35, "Lz": 2.88}
    document["speakers"] = {"left": {"x": 1, "y": 1.575, "z": 1.2}, "right": {"x": 1, "y": 2.775, "z": 1.2}}
    document["receiver_set"] = {"points": [
        {"receiver_id": "main", "role": "primary", "position_m": [3, 2.175, 1.2], "importance": 1},
        {"receiver_id": "near-left", "role": "surrounding", "position_m": [3, 2.075, 1.2],
         "importance": 1, "direction_relative_to_primary": "left"},
        {"receiver_id": "rear-seat", "role": "other_seat", "position_m": [3.6, 2.175, 1.2], "importance": 1},
    ]}
    _write(tmp_path, document)
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        page.evaluate(COUNT_FETCHES)
        _door_on_front_wall(page, "左牆")
        gap = page.locator(".initial-opening").get_by_label("離左")
        gap.fill("3.9")
        # 改「離左」之後頁面隔一下才搬門（/api/zone-cut），搬好再送平面圖檢查（/api/plan）與預覽（/api/input-preview），
        # 回來時整張平面圖、門窗平面與立面都重畫；wait_settled 在搬門送出之前就會放行（#1699 時間軸實測：放行 9 ms、
        # 請求 25 ms、重畫 66 ms）。只等「任一筆」回覆會被加門時晚到的那一筆騙過（唯讀審查兩輪），所以按下去前先記下
        # 預覽已送幾筆，搬門成功後等到預覽有新的一筆送出、而且送出去的全部回來，再 wait_settled 等平面圖檢查畫完，才量。
        # 預覽照流水號 previewAsked 丟掉過期的回覆，只套用最新那一次（app.js updateInputPreview）：等流水號往前跑過、
        # 套用的那一份換了、而且沒有還在路上的預覽，才是這次搬門的預覽套用好了（只看請求回來不夠：回來後還要讀內容、套用）。
        before = cast(int, page.evaluate("window.__previewBefore = inputPreview; previewAsked"))
        with page.expect_response(lambda response: "/api/zone-cut" in response.url and response.ok):
            gap.press("Tab")
        page.wait_for_function("""before => previewAsked > before && inputPreview !== window.__previewBefore
          && !window.__pending['/api/input-preview']""", arg=before)
        wait_settled(page)
        page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")

        show_view(page, "plan-xy")
        plan = page.locator("#plan-xy")
        expect(plan.locator("g[data-plan-opening]").first).to_be_visible()
        x, y = _middle(_box(plan.locator("g[data-plan-opening]")))
        mx, my = _middle(_box(plan.locator(":scope > rect").first))
        assert x < mx and y < my

        show_view(page, "opening-wall")
        page.locator("#opening-wall-y0").click()
        wall = page.locator("#opening-wall")
        _ends(wall, "後牆", "前牆")
        door_x, _ = _middle(_box(wall.locator("g[data-opening] rect")))
        wall_x, _ = _middle(_box(wall.locator("rect[data-wall]")))
        assert door_x > wall_x
        page.locator("#opening-wall-x0").click()
        _ends(wall, "左牆", "右牆")
        _assert_quiet(watched)


def _table_edges(page: Page) -> tuple[float, float, float]:
    item = _item(page, "table")
    position = cast(dict[str, float], item["placement"])
    centre = 3.2 - position["forward_m"]
    half = cast(float, item["depth_m"]) / 2
    return centre, centre - half, centre + half


def _drag_table_through_refresh(page: Page, table: Locator, scale: float) -> None:
    table.scroll_into_view_if_needed()
    x, y = _middle(_box(table))
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y - 0.2 * scale, steps=3)
    dragged = _box(table)["y"]
    page.evaluate("refreshPlan()")
    assert _box(table)["y"] == pytest.approx(dragged, abs=1)
    page.mouse.move(x, y - 0.5 * scale, steps=3)
    page.mouse.up()


def test_furniture_follows_screen_up_and_resizes_the_grabbed_edge(browser: Browser, tmp_path: Path) -> None:
    document = listening_document() | {"scheme_id": ROOM}
    _write(tmp_path, document)
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        wait_settled(page)
        pick_furniture(page, "table")
        plan = page.locator("#plan-xy")
        scale = _box(plan.locator(":scope > rect").first)["height"] / 6
        table = plan.locator('g[data-furniture="table"] polygon')
        before, _, _ = _table_edges(page)
        _drag_table_through_refresh(page, table, scale)
        wait_settled(page)
        assert _table_edges(page)[0] == pytest.approx(before - 0.5)
        plan.locator('g[data-furniture="table"]').press("ArrowUp")
        wait_settled(page)
        centre, front, back = _table_edges(page)
        assert centre == pytest.approx(before - 0.6)
        _drag(page, plan.locator('[data-furniture-handle="ne"]'), -0.2 * scale)
        wait_settled(page)
        _, moved_front, same_back = _table_edges(page)
        assert moved_front == pytest.approx(front - 0.2)
        assert same_back == pytest.approx(back)
        _assert_quiet(watched)


OWNER = """([x, y]) => {
  const hit = document.elementFromPoint(x, y);
  if (!hit) return 'nothing';
  const owner = hit.closest('.drawing');
  return owner ? owner.dataset.view : 'no drawing';
}"""
HIDDEN_HITS = """() => {
  const box = document.getElementById('plan-xy').getBoundingClientRect();
  const hits = [];
  for (let x = Math.ceil(box.left); x < box.right; x += 4) {
    for (let y = Math.ceil(box.top); y < box.bottom; y += 4) {
      const owner = document.elementFromPoint(x, y)?.closest('.drawing');
      if (owner && owner.dataset.view !== 'plan-xy') hits.push(`${owner.dataset.view}@${x},${y}`);
    }
  }
  return hits.slice(0, 5);
}"""


# 改視窗大小之前先裝這隻耳朵（同一頁只掛一次，重複呼叫只重設狀態，不疊加監聽器）：
# 頁面在 resize 之後 150 ms 才會照新寬度重畫（input_steps.js 的 setTimeout 呼叫 window.drawShownPlan）；
# input_steps.js 在 DOMContentLoaded 註冊 resize 監聽，早於這裡，所以這裡在 resize 裡排同樣 150 ms 的 sentinel，
# 必排在它的 debounce 回呼後面——只有縮窗那一次 debounce 真的跑完、且 #plan-xy 在 resize 之後有畫出實際平面圖，才算數；
# 開案或途中晚到的 /api/plan 回覆、其他三張圖或清空圖面（plan: null）都不會提早放行（#1706）。
RESIZED = """() => {
  const prev = window.__resizeWait;
  if (prev) clearTimeout(prev.sentinel);
  const state = prev || {installed: false, sentinel: 0};
  state.resizeSeen = 0;
  state.debounceDone = false;
  state.planXYDrawsAfterResize = 0;
  state.drawnWidth = null;
  state.sentinel = 0;
  window.__resizeWait = state;
  if (state.installed) return;
  state.installed = true;
  window.addEventListener('resize', () => {
    state.resizeSeen += 1;
    state.debounceDone = false;
    state.planXYDrawsAfterResize = 0;
    state.drawnWidth = null;
    clearTimeout(state.sentinel);
    state.sentinel = setTimeout(() => { state.debounceDone = true; }, 150);
  });
  document.addEventListener('plan-drawn', event => {
    if (event.target?.id !== 'plan-xy' || !event.detail?.plan) return;
    if (state.resizeSeen === 0) return;
    state.planXYDrawsAfterResize += 1;
    state.drawnWidth = event.target.getBoundingClientRect().width;
  });
}"""
# 等「縮窗後的 150 ms debounce 那一張」真的畫完、畫出來的寬度對上現在圖框寬度、而且連續三格動畫沒有再 resize 或重畫；
# 五秒內等不到就失敗，不會一直排下一格動畫。
RESIZED_DRAWN = """w => new Promise((done, fail) => {
  const deadline = performance.now() + 5000;
  let lastResize = -1, lastDraw = -1, quiet = 0;
  const tick = () => {
    const state = window.__resizeWait;
    const boxWidth = document.getElementById('plan-xy').getBoundingClientRect().width;
    const ready = Boolean(state && state.resizeSeen > 0 && state.debounceDone
      && state.planXYDrawsAfterResize > 0
      && state.drawnWidth !== null && state.drawnWidth !== w
      && state.drawnWidth === boxWidth);
    if (!ready || state.resizeSeen !== lastResize || state.planXYDrawsAfterResize !== lastDraw) {
      lastResize = state ? state.resizeSeen : -1;
      lastDraw = state ? state.planXYDrawsAfterResize : -1;
      quiet = 0;
    } else if (++quiet >= 3) {
      return done();
    }
    if (performance.now() > deadline) return fail(new Error('等不到縮窗後那一張重畫'));
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})"""
# 02 的圖是 input、change、resize 之後下一格動畫重畫的（search_plan.js 的 later），重畫會把整張圖的節點換新；
# 抓著舊節點去捲、去量就會「已經不在頁面上」。先記下輸入之前那一個節點，等「換成另一個節點、而且連續三格動畫都是同一個」才算數；
# 把手若因回歸而消失，五秒內等不到新節點就失敗，不會一直排下一格動畫。
BEFORE_NODE = """selector => { window.__beforeNode = document.querySelector(selector); }"""
# 頁面裡每支 /api/… 送出幾筆、還有幾筆沒回來（包 window.fetch，只數不改）：等「這一次」的回覆用，不會被先前晚到的那一筆騙過。
COUNT_FETCHES = """() => {
  if (window.__sent) return;
  window.__sent = {}; window.__pending = {};
  const orig = window.fetch;
  window.fetch = (...args) => {
    const key = new URL(String(args[0] instanceof Request ? args[0].url : args[0]), location.href).pathname;
    window.__sent[key] = (window.__sent[key] || 0) + 1;
    window.__pending[key] = (window.__pending[key] || 0) + 1;
    return orig(...args).finally(() => { window.__pending[key] -= 1; });
  };
}"""
SETTLED_NODE = """selector => new Promise((done, fail) => {
  const before = window.__beforeNode, deadline = performance.now() + 5000;
  let node = null, stable = 0;
  const tick = () => {
    const now = document.querySelector(selector);
    if (now && now !== before && now === node) { if (++stable >= 3) return done(); } else { node = now; stable = 0; }
    if (performance.now() > deadline) return fail(new Error('等不到重畫後的新節點：' + selector));
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})"""


def test_hidden_drawings_take_no_pointer_meant_for_the_shown_plan(browser: Browser, tmp_path: Path) -> None:
    """四張圖疊在同一格、一次只露一張：藏起來的那張（這裡是側面圖 #plan-xz）不准接走指著平面圖 #plan-xy 的按壓與拖曳。
    藏起來的圖只設了 visibility:hidden（看不到但還在），圖上 pointer-events="all" 的家具照樣算命中目標（#1699 第 6 輪）。"""
    _write(tmp_path, listening_document() | {"scheme_id": ROOM})
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        wait_settled(page)
        pick_furniture(page, "sofa")
        plan = page.locator("#plan-xy")
        sofa = plan.locator('g[data-furniture="sofa"] polygon')
        sofa.scroll_into_view_if_needed()
        scale = _box(plan.locator(":scope > rect").first)["height"] / 6
        box = _box(sofa)
        x, y = box["x"] + box["width"] * 0.25, box["y"] + box["height"] / 2  # 偏一邊：正中間是主位那一點
        assert page.evaluate(OWNER, [x, y]) == "plan-xy"
        assert page.evaluate(HIDDEN_HITS) == []
        before = cast(dict[str, float], _item(page, "sofa")["placement"])
        _drag_off_centre(page, sofa, 0.3 * scale)
        wait_settled(page)
        assert cast(dict[str, float], _item(page, "sofa")["placement"]) != before
        _assert_quiet(watched)


def test_custom_near_front_handle_grows_the_distance_when_dragged_down(browser: Browser, tmp_path: Path) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        show_view(page, "plan-xy")
        show_setup_tab(page, "mode")
        page.locator("#shortcut-custom").click()
        near = page.locator("#custom-front_distance_m-low")
        before = float(near.input_value())
        plan = page.locator("#plan-xy")
        scale = _box(plan.locator(":scope > rect").first)["height"] / 7
        _drag(page, plan.locator('.custom-handle[data-range="front_distance_m"][data-end="low"]'), 0.2 * scale)
        ranges = cast(dict[str, dict[str, float]], page.evaluate("window.customRanges()"))
        assert ranges["front_distance_m"]["low"] == pytest.approx(before + 0.2)
        _assert_quiet(watched)


def test_search_plan_drag_up_decreases_near_front_and_select_redraws(browser: Browser, tmp_path: Path) -> None:
    _write(tmp_path, cases.reference_document() | {"scheme_id": ROOM})
    with _serve(tmp_path) as url, _open(browser, f"{url}/search-start?scheme={ROOM}", viewport_width=1440) as watched:
        page = watched.page
        plan = page.locator("#ss-plan")
        room = plan.locator("rect.room")
        assert _wall_label(plan, "x0")["y"] < _box(room)["y"]
        near = on_tab(page, "#front-low")
        page.evaluate(BEFORE_NODE, '#ss-plan [data-drag="front-low"]')  # 改這一格之前先記下現在那一個節點
        near.fill("0.6")
        near.press("Tab")
        expect(near).to_have_value("0.6")
        # 剛改過那一格，圖下一格動畫才重畫：等拖曳點換成重畫後留下來的那一個，再量比例、再拖
        # （先量的話可能抓到正被清掉的舊房間框，高度讀成 0；唯讀審查）。
        page.evaluate(SETTLED_NODE, '#ss-plan [data-drag="front-low"]')
        scale = cast(float, room.evaluate("room => room.getBoundingClientRect().height")) / 6
        assert scale >= 125, scale
        handle = plan.locator('[data-drag="front-low"]').first
        expect(handle).to_be_visible()
        _drag(page, handle, -0.2 * scale)
        expect(near).to_have_value("0.4")
        page.locator("#more").evaluate("details => { details.open = true; }")
        page.evaluate(BEFORE_NODE, '#ss-plan .plan-wall-name[data-wall="yL"]')  # 換前牆之前先記下現在那一個節點
        on_tab(page, "#front-wall").select_option("yL")
        expect(plan.locator('.plan-wall-name[data-wall="yL"]')).to_have_text("前牆")
        page.evaluate(SETTLED_NODE, '#ss-plan .plan-wall-name[data-wall="yL"]')
        front_label = plan.locator('.plan-wall-name[data-wall="yL"]')
        expect(front_label).to_be_visible()
        assert _wall_label(plan, "yL")["y"] < _box(room)["y"]
        _assert_quiet(watched)


def test_design_elevation_shows_adjacent_walls_but_floor_has_no_ends(browser: Browser, tmp_path: Path) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        wait_settled(page)
        in_step(page, "#elevation-wall-y0").click()
        wall = page.locator("#elevation-svg")
        _ends(wall, "後牆", "前牆")
        in_step(page, "#elevation-wall-floor").click()
        expect(wall.locator(".wall-end")).to_have_count(0)
        _assert_quiet(watched)


def test_tabs_fit_their_buttons_and_wall_labels_fit_narrow_drawings(browser: Browser, tmp_path: Path) -> None:
    _write(tmp_path, _room(ROOM))
    # 假時鐘（_open 的 fake_clock）：時間照常走，run_for 可以把 resize 之後那 150 ms 的 debounce 直接快轉過去，
    # 不必碰運氣等它自己到點（審查第 7 輪第 6 條：任何一張 plan-drawn 都可能提早放行）。
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440, fake_clock=True) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        show_view(page, "opening-wall")
        tabs = page.locator("#opening-walls")
        total = cast(float, tabs.evaluate("""row => {
          const style = getComputedStyle(row);
          return [...row.children].reduce((width, button) => width + button.getBoundingClientRect().width, 0)
            + (row.children.length - 1) * parseFloat(style.columnGap)
            + parseFloat(style.borderLeftWidth) + parseFloat(style.borderRightWidth);
        }"""))
        assert _box(tabs)["width"] <= total + 4
        for width, height in ((390, 844), (900, 700)):
            page.evaluate(RESIZED)
            width_before = cast(float, page.evaluate("document.getElementById('plan-xy').getBoundingClientRect().width"))
            page.set_viewport_size({"width": width, "height": height})
            # 快轉過 resize 之後 150 ms 的 debounce（input_steps.js 的 setTimeout 呼叫 window.drawShownPlan）：那一張重畫就在這裡發生。
            page.clock.run_for(200)
            show_view(page, "plan-xy")
            # 等縮窗後 debounce 那一張真的畫完、而且連續三格動畫沒有再重畫才量（量到的就是最後那一張，不會量到一半被換掉）。
            page.evaluate(RESIZED_DRAWN, width_before)
            plan = page.locator("#plan-xy")
            labels = plan.locator(".plan-wall-name")
            expect(labels).to_have_count(4)
            for label in labels.all():
                expect(label).to_be_visible()
                _inside(_box(label), _box(plan))
            _inside(_box(plan.locator(":scope > rect").first), _box(plan))
            show_view(page, "opening-wall")
            wall = page.locator("#opening-wall")
            expect(wall.locator(".wall-end")).to_have_count(2)
            for label in wall.locator(".wall-end").all():
                expect(label).to_be_visible()
                _inside(_box(label), _box(wall))
            assert _box(tabs)["width"] <= _box(wall)["width"]
        _assert_quiet(watched)


# 重現題用：把 /api/plan 攔在頁面的 fetch 裡（app.js 呼叫時才查 window.fetch），攔下幾個記在頁面上，考卷等得到；
# release() 之後照常送出、之後的也不再攔。
HOLD_PLAN = """() => {
  const real = window.fetch;
  const hold = window.__holdPlan = {held: [], holding: true};
  window.fetch = (input, init) => {
    const path = new URL(typeof input === 'string' ? input : input.url, location.href).pathname;
    if (!hold.holding || path !== '/api/plan') return real(input, init);
    return new Promise((resolve, reject) => { hold.held.push(() => real(input, init).then(resolve, reject)); });
  };
  hold.release = () => { hold.holding = false; hold.held.splice(0).forEach(send => send()); };
}"""


def test_narrow_drawing_wait_ignores_earlier_plan_reply_before_resize_debounce(browser: Browser, tmp_path: Path) -> None:
    """#1706 重現與回歸：縮窗後的等待不准被比 resize debounce（input_steps.js 的 150 ms）早到的 /api/plan 回覆騙過而提早放行。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440, fake_clock=True) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        show_view(page, "plan-xy")
        page.evaluate(HOLD_PLAN)
        try:
            recheck(page)
            page.wait_for_function("() => window.__holdPlan.held.length > 0")
            assert page.evaluate("window.__holdPlan.held.length") == 1
            page.evaluate(RESIZED)
            width_before = cast(float, page.evaluate("document.getElementById('plan-xy').getBoundingClientRect().width"))
            page.evaluate("() => { window.__probeResizes = 0; window.addEventListener('resize', () => { window.__probeResizes += 1; }); }")
            # pause_at 的數字是秒（playwright 的 parse_time 會再乘 1000）、而且不准停在過去：停在頁面時鐘再過一秒，留時間給這一趟呼叫。
            page.clock.pause_at(cast(float, page.evaluate("Date.now()")) / 1000 + 1)
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_function("() => window.__probeResizes > 0")
            # 150 ms 的 resize debounce 還沒到點，先把攔下的 /api/plan 放出去（回覆到了 app.js 會叫 drawShownPlan）。
            page.evaluate("window.__holdPlan.release()")
            page.wait_for_function("() => document.getElementById('check-state').dataset.kind !== 'pending'")
            page.evaluate(f"""w => {{
              window.__waitSettled = false;
              window.__waitError = null;
              ({RESIZED_DRAWN})(w).then(() => {{ window.__waitSettled = true; }}, err => {{ window.__waitError = String(err); }});
            }}""", width_before)
            # 推進 60 ms（跨過 3 格動畫、仍早於 150 ms resize debounce）：此時不准放行。
            page.clock.run_for(60)
            assert not page.evaluate("window.__waitSettled"), "resize debounce 尚未到點，等待卻被 /api/plan 的重畫提早放行"
            # 再推過 150 ms debounce 與穩定動畫格：此時才放行，且之後不再被未跑完的 resize debounce 換掉節點。
            page.clock.run_for(200)
            assert page.evaluate("window.__waitError") is None
            assert page.evaluate("window.__waitSettled") is True
            page.evaluate("() => { window.__grabbed = [...document.querySelectorAll('#plan-xy .plan-wall-name')]; }")
            assert page.evaluate("window.__grabbed.length") == 4
            assert page.evaluate("window.__grabbed.every(node => node.isConnected)") is True
            page.clock.run_for(200)
            assert page.evaluate("window.__grabbed.every(node => node.isConnected)") is True
            plan = page.locator("#plan-xy")
            for label in plan.locator(".plan-wall-name").all():
                expect(label).to_be_visible()
                _inside(_box(label), _box(plan))
        finally:
            page.evaluate("window.__holdPlan.release()")
        _assert_quiet(watched)


def test_cut_corner_labels_are_outside_the_outline_and_front_is_up(browser: Browser, tmp_path: Path) -> None:
    _write(tmp_path, _with_plan(listening_document(), back_left={"along_end_m": 1.0, "along_side_m": 2.0}))
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        _opened_drawn(page, "listen")
        show_view(page, "plan-xy")
        plan = page.locator("#plan-xy")
        outline = _box(plan.locator("polygon.plan-outline"))
        _inside(outline, _box(plan))
        front, back, left, right = [_wall_label(plan, wall) for wall in ("x0", "xL", "y0", "yL")]
        assert front["y"] + front["height"] < outline["y"]
        assert back["y"] > outline["y"] + outline["height"]
        assert left["x"] + left["width"] < outline["x"]
        assert right["x"] > outline["x"] + outline["width"]
        _assert_quiet(watched)


def test_viewing_plan_and_wall_does_not_write_scheme(browser: Browser, tmp_path: Path) -> None:
    path = _write(tmp_path, _room(ROOM))
    before = path.read_bytes()
    saves: list[str] = []

    def capture(request: Request) -> None:
        if request.method == "PUT" or (request.method == "POST" and "/api/schemes" in request.url):
            saves.append(request.url)

    with _serve(tmp_path) as url, _open(browser, url, fake_clock=True) as watched:
        page = watched.page
        page.on("request", capture)
        _opened_drawn(page, ROOM)
        show_view(page, "plan-xy")
        show_view(page, "opening-wall")
        page.locator("#opening-wall-y0").click()
        show_view(page, "plan-xy")
        # 最後一次切圖之後把假時鐘推過一整個存檔週期（app.js 的 AUTOSAVE_MS = 1000）：切圖若誤把方案標成已修改，
        # 下一次存檔檢查就在這裡發生，這一題才看得到；沒推過去時 saves == [] 與檔案逐位元相同都會成立。
        page.clock.run_for(1500)
        wait_settled(page)
        _frames(page, 3)
        # 週期跨過之後可能有一次自動存檔正在路上（平面圖檢查還沒回來、PUT 還沒送出）：等它做完再斷言，
        # 不然「還沒送出」會被當成「沒存」。flushAutosave 會等正在存的那一次結束（app.js 的 autosaving），
        # 有改動就照離開前那一次存出去——那正是這一題要抓的（#1699 補丁 9 第 2 條）。
        page.evaluate("window.flushAutosave()")
        wait_settled(page)
        _frames(page, 3)
        assert saves == []
        assert path.read_bytes() == before
        _assert_quiet(watched)


def test_plan_payload_gives_front_and_wall_names_with_coordinate_fallback() -> None:
    usual = plan_for(Scheme.model_validate(_room(ROOM)), DIRECTIVITY)
    assert usual["front_wall"] == "x0"
    assert usual["wall_names"] == {"x0": "前牆", "xL": "後牆", "y0": "左牆", "yL": "右牆"}

    ambiguous = Scheme.model_validate(cases.document(facing="north"))
    assert front_wall(ambiguous) is None
    fallback = plan_for(ambiguous, DIRECTIVITY)
    assert fallback["front_wall"] == "yL"
    assert fallback["wall_names"] == {"x0": "x 起點牆", "xL": "x 終點牆", "y0": "y 起點牆", "yL": "y 終點牆"}


def test_plan_payload_follows_the_front_wall_declared_in_the_room_plan() -> None:
    """方案平面（切角房，#1701）記了前牆就照它轉、照它叫牆名，跟搜房型（room_search.py）同一個來源；
    喇叭與主位判不出前牆（猜的是 yL）也一樣（#1699 併 #1701 時兩套牆名合成一套）。"""
    declared = Scheme.model_validate(_with_plan(cases.document(facing="north")))
    assert declared.scene.plan is not None and declared.scene.plan.front_wall == "x0"
    assert front_wall(declared) is None
    payload = plan_for(declared, DIRECTIVITY)
    assert payload["front_wall"] == "x0"
    assert payload["wall_names"] == {"x0": "前牆", "xL": "後牆", "y0": "左牆", "yL": "右牆"}


def _frames(page: Page, count: int = 2) -> None:
    """等幾格動畫（02 的圖是下一格動畫重畫的；01 換圖框大小也是重畫一張）。"""
    page.evaluate("""count => new Promise(done => {
      const tick = () => (--count <= 0 ? done() : requestAnimationFrame(tick));
      requestAnimationFrame(tick);
    })""", count)


def test_a_narrow_search_plan_still_draws_the_room_and_its_handles(browser: Browser, tmp_path: Path) -> None:
    """02 平面圖在主線還畫得出來的窄欄（150 px、166 px）也要畫出房間與拖曳把手，而且每一個把手在自己的中心都點得到。
    修前左右各留 64 px 放牆名，寬度不夠就整張清空（主線在 112 px 以上都畫得出來）；
    上一輪把房間壓到 40 px 寬，「離前牆最近」的把手中心被「間距最寬」蓋住，拖了改到別格（#1699 補丁 9 第 1 條）。"""
    _write(tmp_path, cases.reference_document() | {"scheme_id": ROOM})
    with _serve(tmp_path) as url, _open(browser, f"{url}/search-start?scheme={ROOM}", viewport_width=1440) as watched:
        page = watched.page
        plan = page.locator("#ss-plan")
        # 離前牆 0.6～1.4 m、間距 0.7～1.5 m：把手彼此最近的那一組（astra 重播時「離前牆最近」被「間距最寬」蓋住）。
        for field, value in (("#front-low", "0.6"), ("#front-high", "1.4"), ("#spacing-low", "0.7"), ("#spacing-high", "1.5")):
            box = on_tab(page, field)
            box.fill(value)
            box.press("Tab")
        expect(plan.locator('[data-drag="front-low"]').first).to_be_visible()
        for width in (150, 166):
            # 把圖壓到那麼寬再重畫一次。
            page.evaluate("""width => { const svg = document.getElementById('ss-plan');
              svg.style.width = width + 'px'; window.drawSearchPlan(); }""", width)
            _frames(page, 3)
            assert plan.evaluate("svg => svg.clientWidth") == width
            expect(plan.locator("rect.room")).to_have_count(1)
            expect(plan.locator('[data-drag="front-low"]')).to_have_count(2)
            # 「離前牆」兩個把手在自己的中心必須是最上面那一個（上一輪「離前牆最近」被「間距最寬」蓋住，拖了改到別格）。
            # 只考這兩個：間距把手被喇叭方塊、或中心點不到，主線同樣寬度本來就有、而且更多（#1699 派工者實測對照），另開票。
            plan.scroll_into_view_if_needed()
            covered = cast(list[list[str]], plan.evaluate("""svg => {
              const bad = [];
              for (const node of svg.querySelectorAll('.handle[data-drag="front-low"], .handle[data-drag="front-high"]')) {
                const box = node.getBoundingClientRect();
                const hit = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
                const owner = hit?.closest?.('[data-drag]');
                if (owner?.dataset.drag !== node.dataset.drag) bad.push([node.dataset.drag, owner?.dataset.drag ?? 'nothing']);
              }
              return bad;
            }"""))
            assert covered == [], covered
        _assert_quiet(watched)


def test_swapped_room_axes_keep_the_same_scale(browser: Browser, tmp_path: Path) -> None:
    """同樣寬 4 m、深 6 m 的房間，座標軸對調（6 × 4 前牆 x0 與 4 × 6 前牆 y0）縮尺要一樣。
    修前高度上限除的是原始的 room.Ly，兩個房間差三分之一。"""
    def room(name: str, lx: float, ly: float) -> dict[str, object]:
        document = cases.reference_document() | {"scheme_id": name}
        cast(dict[str, object], document["scene"])["room_m"] = {"Lx": lx, "Ly": ly, "Lz": 3.0}
        return document

    _write(tmp_path, room("room-wide", 6.0, 4.0))
    _write(tmp_path, room("room-deep", 4.0, 6.0))
    scales: list[float] = []
    with _serve(tmp_path) as url:
        for name, wall in (("room-wide", "x0"), ("room-deep", "y0")):
            with _open(browser, f"{url}/search-start?scheme={name}", viewport_width=1440) as watched:
                page = watched.page
                page.locator("#more").evaluate("details => { details.open = true; }")
                on_tab(page, "#front-wall").select_option(wall)
                expect(page.locator("#front-wall")).to_have_value(wall)
                _frames(page, 3)
                box = _box(page.locator("#ss-plan rect.room"))
                # 兩個房間在畫面上都是寬 4 m、高 6 m：畫出來的房間框比例要對。
                assert box["width"] / 4 == pytest.approx(box["height"] / 6, rel=0.01)
                scales.append(box["width"] / 4)
                _assert_quiet(watched)
    assert scales[0] == pytest.approx(scales[1], rel=0.01), scales


def test_the_seat_caption_never_covers_a_wall_name(browser: Browser, tmp_path: Path) -> None:
    """共用平面圖上「主」那個字不准蓋到牆名（6 × 4 m、前牆 x0、主位 (3.16, 4.0)、560 × 400 的圖框）。"""
    document = cases.reference_document() | {"scheme_id": ROOM}
    for point in cast(list[dict[str, object]], cast(dict[str, object], document["receiver_set"])["points"]):
        if point["receiver_id"] == "main":
            point["position_m"] = [3.16, 4.0, 1.2]
    _write(tmp_path, document)
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _opened_drawn(page, ROOM)
        show_view(page, "plan-xy")
        plan = page.locator("#plan-xy")
        page.evaluate("""() => { const svg = document.getElementById('plan-xy');
          svg.style.width = '560px'; svg.style.height = '400px'; window.drawShownPlan(); }""")
        _frames(page, 3)
        expect(plan.locator(".plan-wall-name")).to_have_count(4)
        assert "主" in plan.locator("g[data-keys] text").all_text_contents()
        overlaps = cast(list[list[str]], plan.evaluate("""svg => {
          const walls = [...svg.querySelectorAll('.plan-wall-name')], hits = [];
          for (const caption of svg.querySelectorAll('g[data-keys] text')) {
            const a = caption.getBoundingClientRect();
            for (const wall of walls) {
              const b = wall.getBoundingClientRect();
              if (a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom) {
                hits.push([caption.textContent, wall.textContent]);
              }
            }
          }
          return hits;
        }"""))
        assert overlaps == [], overlaps
        _assert_quiet(watched)

