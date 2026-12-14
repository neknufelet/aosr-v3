"""#1830：01 平面圖上門可以沿所在的牆拖動，點一下輪流切換開門方向（內開／外開 × 左／右）。

拖門：跟右欄「離左」欄連動、一次 0.1 m、拖不出牆端、不能壓到別的門窗（照牆面圖同一條搬門窗的路）。
點門：四種輪流切換，門扇與門弧跟著換；存檔後重開還是同一個方向。舊方案沒有這一格時照原本畫法。
房間是考卷自編的那一間（長 7、寬 6、高 3.2；前牆是 x 起點牆，寬 6）。門預設離左 0.3、寬 0.9。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import wait_settled
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import DOOR, _material, _row
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write

Doc = dict[str, object]
WIDTH = 6.0  # 前牆（x 起點牆）的寬＝房間的 Ly

# 房間座標（公尺）換成畫面上的點：走產品畫門用的同一套 planMap。
PLAN_SCREEN = """([x, y]) => {
  const svg = document.getElementById('plan-xy');
  const [px, py] = window.planMap.toScreen(svg, [x, y]);
  const point = new DOMPoint(px, py).matrixTransform(svg.getScreenCTM());
  return [point.x, point.y];
}"""
PLACE = """() => { const picked = initialOpenings.picked();
  return initialOpenings.items(picked.wall).find(item => item.id === picked.id).place; }"""
# 平面圖上那一扇門：開門方向、門扇兩端與門弧兩端換回房間座標（照畫出來的房間框與已知房間尺寸手算，不經 planMap）。
DOOR_ON_PLAN = """() => {
  const svg = document.getElementById('plan-xy'), group = svg.querySelector('g[data-plan-opening]');
  const room = svg.querySelector('rect');
  const left = Number(room.getAttribute('x')), top = Number(room.getAttribute('y'));
  const scale = Number(room.getAttribute('height')) / scheme.scene.room_m.Lx;
  const back = text => text.trim().split(/\\s+/).map(pair => pair.split(',').map(Number))
    .map(([x, y]) => [(y - top) / scale, (x - left) / scale]);
  const leaf = back(group.querySelector('[data-part=leaf]').getAttribute('points'));
  const arc = back(group.querySelector('[data-part=arc]').getAttribute('points'));
  return {swing: group.dataset.swing, wall: group.dataset.wall, id: group.dataset.planOpening,
          hinge: leaf[0], tip: leaf[1], arcStart: arc[0], arcEnd: arc[arc.length - 1]};
}"""


def _door_on_plan(page: Page, wall: str = "前牆") -> None:
    """打開右欄「門窗」那一頁（左邊看平面），在指定那面牆加一個門。"""
    show_setup_tab(page, "openings")
    expect(page.locator("#view-plan-xy")).to_have_attribute("aria-pressed", "true")
    editor = page.locator(".initial-openings")
    editor.get_by_label("加在哪面牆").select_option(label=wall)
    editor.get_by_label("加哪一種").select_option(DOOR)
    editor.locator("#initial-opening-add").click()
    expect(_row(page)).to_contain_text("門 1")
    page.wait_for_function("initialOpenings.picked() !== null && !inputBusy")
    wait_settled(page)
    expect(page.locator("#plan-xy g[data-plan-opening]")).to_have_count(1)


def _drag_on_plan(page: Page, start: tuple[float, float], end: tuple[float, float]) -> None:
    x0, y0 = page.evaluate(PLAN_SCREEN, list(start))
    x1, y1 = page.evaluate(PLAN_SCREEN, list(end))
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move((x0 + x1) / 2, (y0 + y1) / 2, steps=4)
    page.mouse.move(x1, y1, steps=4)
    page.wait_for_timeout(50)
    page.mouse.up()
    page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
    wait_settled(page)


def _click_door(page: Page, along: float = 0.75) -> None:
    x, y = page.evaluate(PLAN_SCREEN, [0.0, along])
    page.mouse.click(x, y)
    wait_settled(page)


def _stored(tmp_path: Path) -> Doc:
    return cast(Doc, json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")))


def _side_car(tmp_path: Path) -> Doc:
    """門向存的側檔：與方案同名、放在方案旁邊的另一個資料夾（#1830 修一輪）。"""
    return cast(Doc, json.loads((tmp_path / "scheme-views" / f"{ROOM}.json").read_text(encoding="utf-8")))


def _doors(tmp_path: Path) -> list[Doc]:
    zones = cast(Doc, cast(Doc, _stored(tmp_path)["scene"]).get("surface_zones_by_wall", {}))
    return [zone for zone in cast(list[Doc], zones.get("x0", [])) if zone["material"] == _material(DOOR)]


def _room_with_a_door() -> Doc:
    """存檔裡就有一扇門、沒有開門方向那一格的舊方案（前牆左邊 0.3～1.2，其餘三塊補滿）。"""
    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    plain = {wall: {"kind": "constant_impedance", "impedance_pa_s_m": value} for wall, value in impedance.items()}
    zones: dict[str, list[Doc]] = {wall: [{"area": "whole_wall", "material": material}] for wall, material in plain.items()}
    height = cast(dict[str, float], scene["room_m"])["Lz"]
    zones["x0"] = [{"area": "rectangle", "id": "z1", "u_m": [0.3, 1.2], "v_m": [0.0, 2.1], "material": _material(DOOR)},
                   {"area": "rectangle", "id": "auto1", "u_m": [0.0, 0.3], "v_m": [0.0, height], "material": plain["x0"]},
                   {"area": "rectangle", "id": "auto2", "u_m": [1.2, WIDTH], "v_m": [0.0, height], "material": plain["x0"]},
                   {"area": "rectangle", "id": "auto3", "u_m": [0.3, 1.2], "v_m": [2.1, height], "material": plain["x0"]}]
    scene["surface_zones_by_wall"] = zones
    return document


def test_a_door_is_dragged_along_its_wall_on_the_plan_and_the_left_field_follows(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_plan(page)
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.3, "bottom": 0, "width": 0.9, "height": 2.1})
        # 抓門的中間沿牆往右 1.0 公尺：一次 0.1 m → 離左 1.3，寬不變。
        _drag_on_plan(page, (0.0, 0.75), (0.0, 1.75))
        assert page.evaluate(PLACE) == pytest.approx({"left": 1.3, "bottom": 0, "width": 0.9, "height": 2.1})
        expect(page.locator(".initial-opening").get_by_label("離左")).to_have_value("1.3")
        _save(page)
        door, = _doors(tmp_path)
        assert [round(value, 6) for value in cast(list[float], door["u_m"])] == [1.3, 2.2]
        assert "door_swings" not in _stored(tmp_path)  # 只是拖動：門向不在方案裡，也沒有側檔
        assert not (tmp_path / "scheme-views" / f"{ROOM}.json").exists()
        _assert_quiet(watched)


def test_a_drag_on_the_plan_cannot_leave_the_wall_or_cover_another_opening(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_plan(page)
        # 往左拖過頭：停在牆邊（離左 0）。
        _drag_on_plan(page, (0.0, 0.75), (0.0, -3.0))
        assert cast(dict[str, float], page.evaluate(PLACE))["left"] == pytest.approx(0)
        # 往右拖過頭：貼在另一頭（離左 6 − 0.9）。
        _drag_on_plan(page, (0.0, 0.45), (0.0, 9.0))
        assert cast(dict[str, float], page.evaluate(PLACE))["left"] == pytest.approx(WIDTH - 0.9)
        # 再加一扇門（放在 0.3），把第二扇拖到第一扇上面：擋下、講原因、門留在原位。
        editor = page.locator(".initial-openings")
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 2")
        page.wait_for_function("initialOpenings.picked() !== null && !inputBusy")
        wait_settled(page)
        assert cast(dict[str, float], page.evaluate(PLACE))["left"] == pytest.approx(0.3)
        _drag_on_plan(page, (0.0, 0.75), (0.0, 5.0))
        expect(page.locator("#initial-openings-note")).to_contain_text("會壓到")
        assert cast(dict[str, float], page.evaluate(PLACE))["left"] == pytest.approx(0.3)
        _assert_quiet(watched)


def test_a_click_cycles_the_four_swings_the_arc_follows_and_the_swing_is_saved(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_plan(page)
        group = page.locator("#plan-xy g[data-plan-opening]")
        # 沒點過：照原本畫法（內開、鉸鏈在沿牆座標小的那頭）。
        assert page.evaluate(DOOR_ON_PLAN)["swing"] == "in_left"
        # 四種輪流：內開左 → 內開右 → 外開右 → 外開左 → 回到內開左。門扇與門弧跟著換。
        for expected, hinge_y, tip_x in (("in_right", 1.2, 0.9), ("out_right", 1.2, -0.9),
                                         ("out_left", 0.3, -0.9), ("in_left", 0.3, 0.9)):
            _click_door(page)
            expect(group).to_have_attribute("data-swing", expected)
            drawn = page.evaluate(DOOR_ON_PLAN)
            assert drawn["hinge"][1] == pytest.approx(hinge_y)
            assert drawn["tip"][0] == pytest.approx(tip_x)
            assert drawn["arcEnd"] == pytest.approx(drawn["tip"])
            assert drawn["arcStart"][1] == pytest.approx(1.5 - hinge_y)  # 弧從開口另一頭起掃
        # 再點一下（內開右）→ 存檔 → 重開：還是同一個方向，方案裡也存著。
        _click_door(page)
        expect(group).to_have_attribute("data-swing", "in_right")
        page.wait_for_function("!window.doorSwings.busy()")
        _save(page)
        assert "door_swings" not in _stored(tmp_path)  # 門向不進方案檔
        assert _side_car(tmp_path) == {"door_swings": {"x0:z1": "in_right"}}
        page.reload()
        _opened(page, ROOM)
        show_setup_tab(page, "openings")
        expect(page.locator("#plan-xy g[data-plan-opening]")).to_have_attribute("data-swing", "in_right")
        _assert_quiet(watched)


def test_an_old_scheme_without_the_field_is_drawn_as_before(tmp_path: Path, browser: Browser) -> None:
    document = _room_with_a_door()
    assert "door_swings" not in document
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "openings")
        group = page.locator("#plan-xy g[data-plan-opening]")
        expect(group).to_have_count(1)
        expect(group.locator("polyline")).to_have_count(4)  # 點得到的那一條、開口、門扇、弧線
        drawn = page.evaluate(DOOR_ON_PLAN)
        assert drawn["swing"] == "in_left"
        assert drawn["hinge"] == pytest.approx([0.0, 0.3])  # 鉸鏈在沿牆座標小的那頭
        assert drawn["tip"] == pytest.approx([0.9, 0.3])  # 往房內開
        assert page.evaluate("initialOpenings.swing('x0', 'z1')") == "in_left"
        _assert_quiet(watched)
