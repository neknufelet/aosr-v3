"""02 平面圖上不對稱的兩支喇叭照各自的位置畫、拖「現在的喇叭」照指標移了多少搬（主線審查第一步第 44 條）。

方案是考卷自編的（``flow_project`` 的書架腳架方案，6 × 4 × 3 m、前牆 x0，拿掉書桌），兩支喇叭改成左 x = 0.8、右 x = 1.2
（離前牆平均 1 m）。修前兩支都畫在平均的 x = 1；只改畫法、拖曳照舊照「指標停在哪一點」算離前牆時，抓在左喇叭框上
按一下就把離前牆改成指標那一點（整組跳）、拖 +0.5 m 實際不是搬 +0.5 m（抓中心是 +0.3）——所以拖曳那兩題都抓在框裡偏離中心的一點。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Request, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_ia02_browser import _data, _default, _no_mode

_LX = 6.0
# 前牆 x0 朝上時向下量 x、向右量 y；換成 xL 時兩軸反向。
_CENTRES = """() => {
  const room = document.querySelector('#ss-plan rect.room'), size = window.searchFacts().room_m;
  const left = Number(room.getAttribute('x')), top = Number(room.getAttribute('y')), scale = Number(room.getAttribute('height')) / size.Lx;
  const reverse = document.getElementById('front-wall').value === 'xL';
  return [...document.querySelectorAll('#ss-plan polygon.now[data-drag="now-speaker"]')].map((shape) => {
    const corners = shape.getAttribute('points').split(' ').map((pair) => pair.split(',').map(Number));
    const [x, y] = [0, 1].map((axis) => corners.reduce((sum, corner) => sum + corner[axis], 0) / corners.length);
    const depth = (y - top) / scale, lateral = (x - left) / scale;
    return reverse ? [size.Lx - depth, size.Ly - lateral] : [depth, lateral];
  });
}"""


def _asymmetric(data_dir: Path) -> Path:
    path = data_dir / "schemes" / f"{NAME}.json"
    document = cast(Record, json.loads(path.read_text(encoding="utf-8")))
    speakers = cast(dict[str, Record], document["speakers"])
    speakers["left"]["x"], speakers["right"]["x"] = 0.8, 1.2
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _stored(path: Path) -> dict[str, Record]:
    return cast(dict[str, Record], json.loads(path.read_text(encoding="utf-8"))["speakers"])


def _grab_left(page: Page) -> tuple[float, float, float]:
    """左喇叭框裡、中心往後（離前牆遠的那一邊）0.08 m 的那一點（畫面座標），與每公尺幾個畫面點。箱深 0.28 m，這一點還在框裡。"""
    expect(page.locator('#ss-plan polygon.now[data-drag="now-speaker"]')).to_have_count(2)
    page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    room = page.locator("#ss-plan rect.room").bounding_box()
    assert room is not None
    scale = room["height"] / _LX
    box = page.locator('#ss-plan polygon.now[data-drag="now-speaker"]').first.bounding_box()
    assert box is not None
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 + 0.08 * scale, scale


def test_asymmetric_speakers_are_drawn_where_each_one_stands(browser: Browser, tmp_path: Path) -> None:
    """兩支喇叭離前牆不一樣（左 x = 0.8、右 x = 1.2），02 平面圖上兩支要各畫在自己的位置（修前都畫在平均的 x = 1）；
    「離前牆」那一格改成 1.5，兩支一起往裡平移 0.5（同右欄存回方案的搬法），不被拉成一樣深。"""
    data_dir = _no_mode(_data(tmp_path))
    _asymmetric(data_dir)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        expect(page.locator('#ss-plan polygon.now[data-drag="now-speaker"]')).to_have_count(2)
        assert page.evaluate(_CENTRES) == [pytest.approx([0.8, 1.4]), pytest.approx([1.2, 2.6])]
        before = on_tab(page, "#ss-plan polygon.now").first.get_attribute("points")
        on_tab(page, "#now-front").fill("1.5")
        page.wait_for_function("old => document.querySelector('#ss-plan polygon.now')?.getAttribute('points') !== old", arg=before)
        assert page.evaluate(_CENTRES) == [pytest.approx([1.3, 1.4]), pytest.approx([1.7, 2.6])]
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize(("wall", "swapped"), [("xL", False), ("x0", True)])
def test_asymmetric_speakers_are_drawn_on_the_side_each_one_stands(browser: Browser, tmp_path: Path, wall: str, swapped: bool) -> None:
    """包二複查 L1：每一支畫在中線哪一側要照它真的在哪一側，不照前牆的左手邊。兩種情況左手邊不是左聲道那一側：
    前牆選對面的 xL（面向 xL 的左手邊是 +y，左聲道在 y = 1.4）；或前牆 x0 但左右聲道對調（左聲道在 y = 2.6）。
    兩支深度不同（左 x = 0.8、右 x = 1.2），畫錯側就成了鏡像：左聲道的深度畫到右聲道的位置上（修前就是這樣）。"""
    data_dir = _no_mode(_data(tmp_path))
    path = _asymmetric(data_dir)
    if swapped:
        document = cast(Record, json.loads(path.read_text(encoding="utf-8")))
        speakers = cast(dict[str, Record], document["speakers"])
        speakers["left"]["y"], speakers["right"]["y"] = speakers["right"]["y"], speakers["left"]["y"]
        path.write_text(json.dumps(document), encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#front-wall").select_option(wall)
        expect(page.locator("#now-front")).to_have_value("5" if wall == "xL" else "1")
        expect(page.locator('#ss-plan polygon.now[data-drag="now-speaker"]')).to_have_count(2)
        page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
        stored = _stored(path)
        assert page.evaluate(_CENTRES) == [pytest.approx([stored[name]["x"], stored[name]["y"]]) for name in ("left", "right")]
        _clean(page, watched.page_errors + watched.console_errors)


def test_dragging_the_left_speaker_half_a_metre_moves_it_half_a_metre(browser: Browser, tmp_path: Path) -> None:
    """抓左喇叭（框裡偏後一點）往後拖 0.5 m：兩支一起搬 0.5 m，左 0.8 → 1.3、右 1.2 → 1.7，離前牆那一格 1 → 1.5
    （修前照指標停的那一點算離前牆：推算搬 0.6；只改畫法時推算搬 0.4，未驗）。"""
    data_dir = _no_mode(_data(tmp_path))
    path = _asymmetric(data_dir)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        x, y, scale = _grab_left(page)
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, y + 0.25 * scale)
        page.mouse.move(x, y + 0.5 * scale)
        page.mouse.up()
        page.wait_for_function("window.searchFacts()?.speakers_m?.[0]?.[0] > 0.8")
        speakers = _stored(path)
        assert (speakers["left"]["x"], speakers["right"]["x"]) == (pytest.approx(1.3), pytest.approx(1.7))
        assert (speakers["left"]["y"], speakers["right"]["y"]) == (1.4, 2.6)
        expect(page.locator("#now-front")).to_have_value("1.5")
        _clean(page, watched.page_errors + watched.console_errors)


def test_dragging_an_asymmetric_pair_into_the_front_wall_stops_the_shallower_one_inside(browser: Browser, tmp_path: Path) -> None:
    """包二複查 L2：抓左喇叭往前牆拖 1 m（平均離前牆 1 → 0）。離前牆要照每一支自己的深度夾：較淺的左喇叭停在最近距離
    （進階參數清單的 room_search.min_distance_m），兩支一起搬、間距不變；修前夾的是平均（停在最近距離），左喇叭自己被拖到
    最近距離再往外 0.2 m（−0.15，穿牆），存回方案被伺服器拒收。"""
    data_dir = _no_mode(_data(tmp_path))
    path = _asymmetric(data_dir)
    low = cast(float, _default("room_search.min_distance_m"))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        before = _stored(path)
        shallow, deep = cast(float, before["left"]["x"]), cast(float, before["right"]["x"])
        lift = (shallow + deep) / 2 - shallow  # 較淺那支比平均淺多少（0.2）
        x, y, scale = _grab_left(page)
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, y - 0.5 * scale)
        page.mouse.move(x, y - 1.0 * scale)
        page.mouse.up()
        page.wait_for_function("window.pendingSaves() === null")
        assert float(page.input_value("#now-front")) == pytest.approx(low + lift)
        speakers = _stored(path)
        assert (speakers["left"]["x"], speakers["right"]["x"]) == (pytest.approx(low), pytest.approx(low + 2 * lift))
        assert (speakers["left"]["y"], speakers["right"]["y"]) == (1.4, 2.6)
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_click_with_a_one_pixel_wobble_on_a_speaker_moves_and_saves_nothing(browser: Browser, tmp_path: Path) -> None:
    """在左喇叭框上（偏後一點）按一下、晃 1 個畫面點就放開：格子不動、方案不存（修前一按就把離前牆改成指標那一點、整組跳去存）。"""
    data_dir = _no_mode(_data(tmp_path))
    path = _asymmetric(data_dir)
    before = path.read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        saves: list[str] = []

        def record(request: Request) -> None:
            if request.method == "PUT" and "/api/schemes/" in request.url:
                saves.append(request.url)

        page.on("request", record)
        x, y, _ = _grab_left(page)
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, y + 1)
        page.mouse.up()
        page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
        # 放開那一下若排了存檔，是同步排進去的（pointerup → change → moveNow → moveSearchLayout）：等排著的存檔做完再判
        # 「沒存」，不靠固定等多久（包二複查 L3）。
        page.wait_for_function("window.pendingSaves() === null")
        assert saves == []
        expect(page.locator("#now-front")).to_have_value("1")
        expect(page.locator("#now-spacing")).to_have_value("1.2")
        assert path.read_bytes() == before
        _clean(page, watched.page_errors + watched.console_errors)
