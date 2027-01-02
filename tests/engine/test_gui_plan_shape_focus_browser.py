"""01 切角高亮畫法：範圍列畫淡色固定段＋橘色範圍段＋兩端數字標註，非法輸入退回單條。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.geometry.plan_walls import CornerCut, PlanWalls, SideWall
from aosr.geometry.report_plan import plan_limits

from tests.engine import _furniture_cases as cases
from tests.engine._input_page_steps import show_view
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_home_page_visual import LABELS_OUTSIDE_JS
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_plan_shape_browser import _open_range, _set_pair


def _focus_snapshot(page: Page) -> dict[str, object]:
    return cast(dict[str, object], page.evaluate("""() => {
      const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map);
      const toM = (x, y) => window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
      const lenOf = (line) => {
        const a = toM(Number(line.getAttribute('x1')), Number(line.getAttribute('y1')));
        const b = toM(Number(line.getAttribute('x2')), Number(line.getAttribute('y2')));
        return Math.hypot(b[0] - a[0], b[1] - a[1]);
      };
      const probe = document.createElement('span');
      probe.style.color = 'var(--acc)';
      document.body.append(probe);
      const accent = getComputedStyle(probe).color;
      probe.remove();
      const group = svg.querySelector('g.plan-shape-focus');
      const faint = [...group.querySelectorAll('line.faint')].map(lenOf);
      const solidNodes = [...group.querySelectorAll('line:not(.faint)')];
      const solid = solidNodes.map(lenOf);
      const solidStrokes = solidNodes.map(node => getComputedStyle(node).stroke);
      const texts = [...group.querySelectorAll('text')].map(node => ({
        text: node.textContent,
        size: Number(node.getAttribute('font-size')),
      }));
      const wallLabel = svg.querySelector('text.plan-wall-name');
      const wallSize = wallLabel ? Number(wallLabel.getAttribute('font-size')) : null;
      return {
        accent,
        faint,
        solid,
        solidStrokes,
        dots: group.querySelectorAll('circle').length,
        texts,
        wallSize,
      };
    }"""))


def _assert_range_visual(
    page: Page,
    expected_faint: list[float],
    expected_solid: list[float],
    expected_labels: list[str],
) -> None:
    snap = _focus_snapshot(page)
    assert cast(list[float], snap["faint"]) == pytest.approx(expected_faint, abs=1e-3)
    assert cast(list[float], snap["solid"]) == pytest.approx(expected_solid, abs=1e-3)
    assert all(stroke == snap["accent"] for stroke in cast(list[str], snap["solidStrokes"]))
    assert snap["dots"] == 4
    texts = cast(list[dict[str, object]], snap["texts"])
    assert sorted(cast(str, item["text"]) for item in texts) == sorted(expected_labels)
    wall_size = cast(float, snap["wallSize"])
    assert wall_size > 0
    assert all(cast(float, item["size"]) == pytest.approx(wall_size, abs=1e-3) for item in texts)
    assert page.locator("#plan-xy").evaluate(LABELS_OUTSIDE_JS) == []


def test_range_row_highlights_faint_base_accent_span_and_endpoint_labels(tmp_path: Path, browser: Browser) -> None:
    """範圍列 0.3～0.6 畫淡色 0.3＋橘色 0.3 與四個數字（同牆名字級）；換到 0～0.6 無淡色線、實線 0.6。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        _set_pair(page, "side-front", "0.4", "0.4")
        _set_pair(page, "front-end", "1.0", "1.0")
        _set_pair(page, "front-side", "1.0", "1.0")
        _open_range(page, "front-end", "0.3", "0.6")
        page.locator("#plan-front-end-max").blur()

        page.locator("#plan-front-end-min").focus()
        expect(page.locator('#plan-xy g.plan-shape-focus[data-key="front_end"]')).to_have_count(1)
        _assert_range_visual(page, [0.3, 0.3], [0.3, 0.3], ["0.3", "0.3", "0.6", "0.6"])

        page.locator("#plan-front-end-max").focus()
        expect(page.locator('#plan-xy g.plan-shape-focus[data-key="front_end"]')).to_have_count(1)
        _assert_range_visual(page, [0.3, 0.3], [0.3, 0.3], ["0.3", "0.3", "0.6", "0.6"])

        page.locator("#plan-front-end-min").fill("0")
        page.locator("#plan-front-end-min").focus()
        expect(page.locator('#plan-xy g.plan-shape-focus[data-key="front_end"]')).to_have_count(1)
        _assert_range_visual(page, [], [0.6, 0.6], ["0", "0", "0.6", "0.6"])

        page.locator("#plan-front-end-max").focus()
        _assert_range_visual(page, [], [0.6, 0.6], ["0", "0", "0.6", "0.6"])
        _assert_quiet(watched)


def test_focus_highlight_uses_typed_range_pair_not_stored_plan_value(tmp_path: Path, browser: Browser) -> None:
    """從 test_gui_plan_shape_browser 搬來改新期待：範圍列照兩格現打的 0.4～1.2 畫（不取方案存著的 0.6），游標換框畫法不變。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        _set_pair(page, "front-end", "0.6", "0.6")
        _set_pair(page, "front-side", "0.6", "0.6")
        _open_range(page, "front-end", "0.4", "1.2")
        page.locator("#plan-front-end-max").blur()
        assert page.evaluate("scheme.scene.plan.front_left.along_end_m") == 0.6

        page.locator("#plan-front-end-min").focus()
        expect(page.locator("#plan-xy g.plan-shape-focus")).to_have_count(1)
        _assert_range_visual(page, [0.4, 0.4], [0.8, 0.8], ["0.4", "0.4", "1.2", "1.2"])

        page.locator("#plan-front-end-max").focus()
        expect(page.locator("#plan-xy g.plan-shape-focus")).to_have_count(1)
        _assert_range_visual(page, [0.4, 0.4], [0.8, 0.8], ["0.4", "0.4", "1.2", "1.2"])
        _assert_quiet(watched)


def test_focus_highlight_falls_back_to_single_line_on_incomplete_or_inverted_input(
    tmp_path: Path, browser: Browser
) -> None:
    """打到一半空白或最小大於最大時，退回單一條橘色實線（用讀得到的那一格），不丟例外也不標範圍數字。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        _set_pair(page, "front-end", "0.6", "0.6")
        _set_pair(page, "front-side", "0.6", "0.6")
        _open_range(page, "front-end", "0.3", "0.8")

        low_box = page.locator("#plan-front-end-min")
        low_box.click()
        low_box.fill("")
        snap_blank = _focus_snapshot(page)
        assert snap_blank["faint"] == []
        assert cast(list[float], snap_blank["solid"]) == pytest.approx([0.8, 0.8], abs=1e-3)
        assert snap_blank["texts"] == []

        low_box.fill("0.9")
        snap_inverted = _focus_snapshot(page)
        assert snap_inverted["faint"] == []
        assert cast(list[float], snap_inverted["solid"]) == pytest.approx([0.9, 0.9], abs=1e-3)
        assert snap_inverted["texts"] == []
        _assert_quiet(watched)


def test_fixed_row_being_retyped_stays_a_single_line(tmp_path: Path, browser: Browser) -> None:
    """sol 複查：固定列 0.6／0.6 在最小那格改成 0.3（或 0）、還沒離格時，預覽照固定 0.3 算；高亮也要是固定的單一條，
    不准畫成 0.3～0.6 的範圍（沿用既有的固定／範圍判定）。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        _set_pair(page, "front-end", "0.6", "0.6")
        _set_pair(page, "front-side", "0.6", "0.6")
        for typed_value, length in (("0.3", 0.3), ("0", None)):
            page.locator("#plan-front-end-min").fill(typed_value)
            expect(page.locator('#plan-xy g.plan-shape-focus[data-key="front_end"]')).to_have_count(1)
            snap = _focus_snapshot(page)
            assert snap["faint"] == []
            assert snap["texts"] == []
            if length is not None:
                assert cast(list[float], snap["solid"]) == pytest.approx([length, length], abs=1e-3)
        _assert_quiet(watched)


LEGEND_KEYS = ("side_front", "front_end", "front_side", "side_back", "back_end", "back_side")


def _legend_strokes(page: Page) -> dict[str, object]:
    return cast(dict[str, object], page.evaluate("""() => {
      const probe = document.createElement('span');
      probe.style.color = 'var(--acc)';
      document.body.append(probe);
      const accent = getComputedStyle(probe).color;
      probe.remove();
      const svg = document.querySelector('#plan-shape svg');
      const segs = svg ? [...svg.querySelectorAll('[data-key]')] : [];
      const strokes = {};
      for (const seg of segs) {
        const line = seg.tagName.toLowerCase() === 'line' ? seg : seg.querySelector('line');
        if (line) strokes[seg.dataset.key] = getComputedStyle(line).stroke;
      }
      return {hasSvg: Boolean(svg), accent, strokes};
    }"""))


def test_plan_shape_legend_highlights_only_the_focused_segment(tmp_path: Path, browser: Browser) -> None:
    """多角形縮圖例住在 #plan-shape 裡、六段都有 data-key；游標進「側牆後端往內移」最少格時只有 side_back 亮橘，離格歸灰。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        expect(page.locator("#plan-shape svg")).to_be_visible()

        idle = _legend_strokes(page)
        assert idle["hasSvg"] is True
        idle_strokes = cast(dict[str, str], idle["strokes"])
        assert set(idle_strokes) == set(LEGEND_KEYS)
        assert all(color != idle["accent"] for color in idle_strokes.values())

        field = page.locator("#plan-side-back-min")
        field.focus()
        active = _legend_strokes(page)
        active_strokes = cast(dict[str, str], active["strokes"])
        assert [key for key, color in active_strokes.items() if color == active["accent"]] == ["side_back"]

        field.blur()
        cleared = _legend_strokes(page)
        cleared_strokes = cast(dict[str, str], cleared["strokes"])
        assert all(color != cleared["accent"] for color in cleared_strokes.values())
        _assert_quiet(watched)


def _range_dashed_snapshot(page: Page) -> dict[str, object]:
    return cast(dict[str, object], page.evaluate(r"""() => {
      const svg = document.getElementById('plan-xy');
      const toM = (x, y) => window.planMap.toRoom(svg, [x, y]);
      const probe = document.createElement('span');
      probe.style.color = 'var(--acc)';
      document.body.append(probe);
      const accent = getComputedStyle(probe).color;
      probe.remove();
      const outline = svg.querySelector('polygon.plan-outline');
      const outlineStroke = outline ? getComputedStyle(outline).stroke : null;
      const parseColor = (css) => css.match(/[\d.]+/g).map(Number);
      const composite = (bg, [r, g, b, alpha = 1]) => [r, g, b].map((v, i) => v * alpha + bg[i] * (1 - alpha));
      const lum = ([r, g, b]) => [r, g, b].map(v => {
        const s = v / 255;
        return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
      }).reduce((acc, c, i) => acc + c * [0.2126, 0.7152, 0.0722][i], 0);
      const layers = [];
      for (let node = svg; node; node = node.parentElement) {
        layers.unshift(parseColor(getComputedStyle(node).backgroundColor));
      }
      const bg = layers.reduce(composite, [255, 255, 255]);
      const bgLum = lum(bg);
      const paint = (node) => {
        const style = getComputedStyle(node);
        const [red, green, blue, alpha = 1] = parseColor(style.stroke);
        const fgLum = lum(composite(bg, [red, green, blue, alpha * Number(style.strokeOpacity)]));
        const contrast = (Math.max(fgLum, bgLum) + 0.05) / (Math.min(fgLum, bgLum) + 0.05);
        return {stroke: style.stroke, dash: style.strokeDasharray, contrast};
      };
      const lines = [...svg.querySelectorAll('g.plan-shape-range line')].map(line => {
        const a = toM(Number(line.getAttribute('x1')), Number(line.getAttribute('y1')));
        const b = toM(Number(line.getAttribute('x2')), Number(line.getAttribute('y2')));
        const pts = [a, b].sort((p, q) => (p[0] - q[0]) || (p[1] - q[1])).flat();
        return {pts, ...paint(line), bound: line.dataset.bound ?? null};
      });
      lines.sort((u, v) => (u.pts[0] - v.pts[0]) || (u.pts[1] - v.pts[1]) || (u.pts[3] - v.pts[3]));
      const maximum = svg.querySelector('g.plan-shape-range polygon.range-max');
      return {accent, outlineStroke, lines, maximum: maximum ? paint(maximum) : null};
    }"""))


def _assert_maximum_outline(page: Page, points_m: list[list[float]]) -> None:
    outline = page.locator("#plan-xy .plan-shape-range polygon.range-max")
    expect(outline).to_have_count(1)
    points = cast(list[list[float]], page.wait_for_function("""() => {
      const svg = document.querySelector('#plan-xy');
      const polygon = svg?.querySelector('.plan-shape-range polygon.range-max');
      return polygon && Array.from(polygon.points, point =>
        window.planMap.toRoom(svg, [point.x, point.y]));
    }""").json_value())
    assert len(points) == len(points_m)
    for point, expected in zip(points, points_m, strict=True):
        assert point == pytest.approx(expected, abs=1e-3)


def _open_corner_page(page: Page) -> None:
    _opened(page, ROOM)
    show_setup_tab(page, "room")
    show_view(page, "plan-xy")
    page.locator("#room-plan").click()


def _legend_segments(page: Page, selector: str = "line[data-corner]",
                     size: tuple[float, float] = (6, 7)) -> dict[str, list[float]]:
    return cast(dict[str, list[float]], page.locator("#plan-shape svg").evaluate("""(svg, [selector, [width, depth]]) => {
      const rect = svg.querySelector('.plan-legend-box');
      const value = (node, attr) => Number(node.getAttribute(attr));
      return Object.fromEntries([...svg.querySelectorAll(selector)].map(line => [
        line.dataset.corner ?? line.closest('.plan-legend-seg').dataset.key,
        [1, 2].flatMap(end => [width * (value(line, `x${end}`) - value(rect, 'x')) / value(rect, 'width'),
                             depth * (value(line, `y${end}`) - value(rect, 'y')) / value(rect, 'height')])
      ]));
    }""", [selector, size]))


def _legend_ratio(page: Page) -> float:
    return cast(float, page.locator("#plan-shape rect.plan-legend-box").evaluate(
        "rect => rect.width.baseVal.value / rect.height.baseVal.value",
    ))


@pytest.mark.parametrize(("min_width", "max_width"), [("4.5", "4.5"), ("4.2", "4.8")])
@pytest.mark.parametrize("facing", ["west", "south"])
def test_legend_grows_front_to_back_when_the_length_maximum_increases(
    tmp_path: Path, browser: Browser, min_width: str, max_width: str, facing: str,
) -> None:
    """#1862：前後長 5.4 → 7.5，寬不變，示意圖前後距離變長且長寬等比。"""
    document = cases.document(facing=facing) | {"scheme_id": ROOM}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 4.5, "Ly": 4.5, "Lz": 3.2}
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_corner_page(page)
        page.get_by_role("spinbutton", name=re.compile(r"^寬 .* 最少")).fill(min_width)
        page.get_by_role("spinbutton", name=re.compile(r"^寬 .* 最多")).fill(max_width)
        length = page.get_by_role("spinbutton", name=re.compile(r"^長 .* 最多"))
        outline = page.locator("#plan-shape rect.plan-legend-box")
        expect(outline).to_be_visible()
        # 量牆線中心的螢幕尺寸，排除外框筆畫本身的厚度。找外框跟量它在頁內同一段跑完：開頁送的 /api/plan 晚回來會發
        # plan-drawn、照格子重畫示意圖，把外框整個換掉；locator.evaluate 是先抓元素、再另一趟去量，中間被換掉就量到
        # 已拆下的舊外框（0 × 0，#2001 雲端那次除以零）。重畫照的是同一組格子，換前換後量到的一樣。
        dimensions = """() => {
          const rect = document.querySelector('#plan-shape rect.plan-legend-box');
          const {width, height} = rect.getBBox(), {a, d} = rect.getScreenCTM();
          return [width * a, height * d];
        }"""
        length.fill("5.4")
        short_width, short_depth = cast(list[float], page.evaluate(dimensions))
        length.fill("7.5")
        long_width, long_depth = cast(list[float], page.evaluate(dimensions))
        assert long_depth > short_depth, f"5.4 m: {short_depth:g} px, 7.5 m: {long_depth:g} px"
        assert short_width / short_depth == pytest.approx(float(max_width) / 5.4)
        assert long_width / long_depth == pytest.approx(float(max_width) / 7.5)
        _assert_quiet(watched)


def test_legend_room_ratio_tracks_maximum_inputs_before_blur(tmp_path: Path, browser: Browser) -> None:
    """照長寬最多值畫比例，最少值改動與不完整的尺寸不會把圖畫歪。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        page.locator("#room-min-Lx").fill("4.7")
        page.locator("#room-min-Ly").fill("5.4")
        width = page.locator("#room-max-Ly")
        width.fill("7")
        assert _legend_ratio(page) == pytest.approx(1)
        assert page.evaluate("scheme.scene.room_m.Ly") == 6

        page.locator("#room-max-Lx").fill("5")
        assert _legend_ratio(page) == pytest.approx(7 / 5)
        width.fill("9")
        assert _legend_ratio(page) == pytest.approx(9 / 5)
        width.fill("")
        assert _legend_ratio(page) == pytest.approx(9 / 5)
        width.fill("2")
        assert _legend_ratio(page) == pytest.approx(9 / 5)
        width.fill("8")
        assert _legend_ratio(page) == pytest.approx(8 / 5)
        _assert_quiet(watched)


def test_legend_room_ratio_uses_same_front_axis_as_plan(tmp_path: Path, browser: Browser) -> None:
    """前牆在 y0 時，Lx 是前牆寬、Ly 是側牆長，和左側平面圖同一方向。"""
    document = cases.document(facing="south") | {"scheme_id": ROOM}
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 7, "Ly": 6, "Lz": 3.2}
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        expect(page.locator('#plan-xy .plan-wall-name[data-wall="y0"]')).to_have_text("前牆")
        left = cast(float, page.locator("#plan-xy > rect").first.evaluate(
            "rect => rect.width.baseVal.value / rect.height.baseVal.value",
        ))
        assert _legend_ratio(page) == pytest.approx(left)
        page.locator("#room-max-Lx").fill("9")
        page.locator("#room-max-Ly").fill("8")
        assert _legend_ratio(page) == pytest.approx(9 / 8)
        _assert_quiet(watched)


def test_legend_room_maxima_share_scale_with_dashes_and_arrows(tmp_path: Path, browser: Browser) -> None:
    """切角腿和尺寸箭頭按圖上同一公尺比例，房間或腿長一改就重新定位。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        page.locator("#plan-front-end-max").fill("1.5")
        page.locator("#plan-front-side-max").fill("1")
        page.locator("#room-max-Lx").fill("9")
        page.locator("#room-max-Ly").fill("10")
        size = (10, 9)
        assert _legend_segments(page, size=size)["front_left"] == pytest.approx([1.5, 0, 0, 1])
        assert _legend_segments(page, ".plan-legend-dim", size)["front_end"][::2] == pytest.approx([0, 1.5])
        side = page.locator("#plan-front-side-max")
        side.fill("1.3")
        assert _legend_segments(page, size=size)["front_left"] == pytest.approx([1.5, 0, 0, 1.3])
        assert _legend_segments(page, ".plan-legend-dim", size)["front_side"][1::2] == pytest.approx([0, 1.3])
        side.fill("")
        assert _legend_segments(page, size=size) == {}
        assert _legend_ratio(page) == pytest.approx(10 / 9)
        _assert_quiet(watched)


@pytest.mark.parametrize(("depth", "width"), [(3, 12), (12, 3)])
def test_legend_room_aspect_extremes_keep_outline_and_numbering_in_bounds(
    tmp_path: Path, browser: Browser, depth: float, width: float,
) -> None:
    """極橫或極直仍完整放在畫布內，六個標號互相分開，也避開牆名。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        for end in ("front", "back"):
            page.locator(f"#plan-{end}-end-max").fill("0.8")
            page.locator(f"#plan-{end}-side-max").fill("1.1")
        page.locator("#room-min-Lx").fill("2.8")
        page.locator("#room-min-Ly").fill("2.8")
        for key, value in sorted({"Lx": depth, "Ly": width}.items(), key=lambda item: -item[1]):
            page.locator(f"#room-max-{key}").fill(str(value))
        assert _legend_ratio(page) == pytest.approx(width / depth)
        legend = page.locator("#plan-shape svg")
        assert legend.locator(".plan-legend-num").all_text_contents() == list("123456")
        assert legend.evaluate("""svg => {
          const drawing = svg.querySelector('.plan-legend-drawing').getBBox(), view = svg.viewBox.baseVal;
          return drawing.x > 0 && drawing.y > 0 && drawing.x + drawing.width < view.width
            && drawing.y + drawing.height < view.height;
        }""")
        assert legend.evaluate("""svg => {
          const labels = [...svg.querySelectorAll('.plan-legend-dot, .plan-legend-label, .plan-legend-slanted')]
            .map(item => item.getBoundingClientRect());
          return labels.every((a, i) => labels.slice(i + 1).every(b =>
            a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top));
        }""")
        _assert_quiet(watched)


def test_legend_shows_solid_rectangle_with_all_maximum_values_zero(tmp_path: Path, browser: Browser) -> None:
    """全零時只有實線長方形，六個可用的標號箭頭還在。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        legend = page.locator("#plan-shape svg")
        outline = legend.locator("rect.plan-legend-box")
        expect(outline).to_be_visible()
        expect(outline).to_have_css("stroke-dasharray", "none")
        expect(legend.locator("polygon, line.plan-legend-range, text.plan-legend-slanted")).to_have_count(0)
        assert legend.locator(".plan-legend-num").all_text_contents() == list("123456")
        assert legend.locator("line[marker-start][marker-end]").count() == len(LEGEND_KEYS)
        _assert_quiet(watched)


def test_legend_uses_current_maxima_for_front_and_back_cuts_independently(tmp_path: Path, browser: Browser) -> None:
    """圖例直接讀右欄，改前腿當下只畫前角，加後角後兩組各用自己的長度。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        page.locator("#plan-front-end-max").fill("1.2")
        assert _legend_segments(page) == {}
        front_side = page.locator("#plan-front-side-max")
        front_side.fill("0.8")
        front = _legend_segments(page)
        assert front == {"front_left": pytest.approx([1.2, 0, 0, 0.8]),
                         "front_right": pytest.approx([4.8, 0, 6, 0.8])}
        for stroke in page.locator("#plan-shape svg line[data-corner]").evaluate_all(
            "lines => lines.map(line => getComputedStyle(line).strokeDasharray)",
        ):
            assert stroke != "none"

        page.locator("#plan-front-end-min").fill("0.5")
        assert _legend_segments(page) == front
        page.locator("#plan-back-end-max").fill("0.8")
        back_side = page.locator("#plan-back-side-max")
        back_side.fill("1.3")
        assert _legend_segments(page) == {
            **front, "back_left": pytest.approx([0.8, 7, 0, 5.7]),
            "back_right": pytest.approx([5.2, 7, 6, 5.7]),
        }
        back_side.fill("0")
        assert _legend_segments(page) == front
        _assert_quiet(watched)


def test_legend_numbered_arrows_follow_maximum_wall_geometry(tmp_path: Path, browser: Browser) -> None:
    """側牆內移、端牆腿和斜側牆腿的箭頭投影到同一組幾何端點。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        page.locator("#plan-side-front-max").fill("0.6")
        assert _legend_segments(page) == {}
        page.locator("#plan-front-end-max").fill("1.2")
        page.locator("#plan-front-side-max").fill("1")
        dims = _legend_segments(page, ".plan-legend-dim")
        assert dims["side_front"][::2] == pytest.approx([0, 0.6])
        assert dims["front_end"][::2] == pytest.approx([0.6, 1.8])
        assert dims["front_side"][1::2] == pytest.approx([0, 7 / (7**2 + 0.6**2) ** 0.5])
        assert _legend_segments(page)["front_left"] == pytest.approx([1.8, 0, 0.514598853, 0.996346649])
        _assert_quiet(watched)


@pytest.mark.parametrize(("field", "invalid", "restored"), [
    ("front-side-max", "0.2", "1.2"),
    ("front-side-min", "", "0.4"),
    ("back-side-min", "", "0"),
])
def test_invalid_cut_range_clears_both_previews_until_fixed(
    tmp_path: Path, browser: Browser, field: str, invalid: str, restored: str,
) -> None:
    """任一列填錯時兩圖都清虛線，離格重畫後也一樣，補回合法範圍立即恢復。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        for key in ("front-end", "front-side"):
            _set_pair(page, key, "0.7", "0.7")
            _open_range(page, key, "0.4", "1.2")
        page.locator("#plan-front-side-max").blur()

        plan = page.locator("#plan-xy .plan-shape-range > *")
        legend = page.locator("#plan-shape .plan-legend-range")
        expect(plan).to_have_count(3)
        expect(legend).to_have_count(2)

        box = page.locator(f"#plan-{field}")
        box.fill(invalid)
        assert plan.count() == 0
        assert legend.count() == 0
        expect(page.locator("#plan-shape rect.plan-legend-box")).to_be_visible()
        expect(page.locator("#plan-range-state")).to_contain_text("兩格都要填")
        box.blur()
        page.evaluate("window.drawShownPlan()")
        assert plan.count() == 0
        assert legend.count() == 0

        box.fill(restored)
        assert plan.count() == 3
        assert legend.count() == 2
        expect(page.locator("#plan-range-state")).to_be_empty()
        _assert_quiet(watched)


def test_maximum_chamfer_outline_closes_along_inset_walls(tmp_path: Path, browser: Browser) -> None:
    """以回饋的六列最多值驗證左圖整圈（含內移側牆），右圖虛線比原先 2 細。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        for key, maximum in (("side-front", "0.4"), ("front-end", "0.6"), ("front-side", "1.4"),
                             ("back-end", "1.2"), ("back-side", "1.9")):
            _open_range(page, key, "0", maximum)
        page.locator("#plan-back-side-max").blur()

        outline = page.locator("#plan-xy .plan-shape-range polygon.range-max")
        expect(outline).to_have_count(1)
        expect(outline).to_have_css("fill", "none")
        assert outline.evaluate("node => getComputedStyle(node).strokeDasharray") != "none"
        assert page.locator("#plan-xy .plan-shape-range line.range-max").count() == 0
        points = cast(list[list[float]], outline.evaluate("""polygon => Array.from(polygon.points, point =>
            window.planMap.toRoom(polygon.ownerSVGElement, [point.x, point.y]))"""))
        walls = PlanWalls.symmetric(7, 6, side=SideWall(0.4, 0), front_corner=CornerCut(0.6, 1.4),
                                    back_corner=CornerCut(1.2, 1.9)).edges(plan_limits())
        assert len(points) == len(walls)
        for point, wall in zip(points, walls, strict=True):
            assert point == pytest.approx(wall.start, abs=1e-3)

        dashed = page.locator("#plan-shape .plan-legend-range")
        expect(dashed.first).to_be_visible()
        widths = cast(list[float], dashed.evaluate_all("nodes => nodes.map(node => parseFloat(getComputedStyle(node).strokeWidth))"))
        assert all(0 < width < 2 for width in widths)
        _assert_quiet(watched)


def test_corner_range_draws_dashed_diagonal_tail_and_head_on_plan_xy(tmp_path: Path, browser: Browser) -> None:
    """0~max 與 min~max 範圍在 #plan-xy 畫左右對稱虛線斜牆（頭／尾），與橘色焦點線、實線外框區分，重合時不畫多餘線。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        _open_range(page, "front-end", "0", "1.0")
        _open_range(page, "front-side", "0", "1.2")

        page.locator("#plan-front-end-min").focus()
        expect(page.locator("#plan-xy g.plan-shape-focus")).to_have_count(1)
        snap = _range_dashed_snapshot(page)
        assert snap["lines"] == []
        _assert_maximum_outline(page, [[0, 1], [1.2, 0], [7, 0], [7, 6], [1.2, 6], [0, 5]])
        maximum = cast(dict[str, object], snap["maximum"])
        assert maximum["dash"] not in ("", "none")
        assert maximum["stroke"] not in (snap["accent"], snap["outlineStroke"])

        page.locator("#plan-front-end-min").blur()
        expect(page.locator("#plan-xy g.plan-shape-focus")).to_have_count(0)
        expect(page.locator("#plan-xy g.plan-shape-range polygon.range-max")).to_have_count(1)

        _set_pair(page, "front-end", "0.7", "0.7")
        _set_pair(page, "front-side", "0.7", "0.7")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)

        _open_range(page, "front-end", "0.4", "1.2")
        _open_range(page, "front-side", "0.4", "1.2")
        page.locator("#plan-front-side-max").blur()
        minimum = cast(list[dict[str, object]], _range_dashed_snapshot(page)["lines"])
        assert len(minimum) == 2
        assert minimum[0]["pts"] == pytest.approx([0.0, 0.4, 0.4, 0.0], abs=1e-3)
        assert minimum[1]["pts"] == pytest.approx([0.0, 5.6, 0.4, 6.0], abs=1e-3)
        _assert_maximum_outline(page, [[0, 1.2], [1.2, 0], [7, 0], [7, 6], [1.2, 6], [0, 4.8]])

        _open_range(page, "front-end", "0.7", "1.2")
        _open_range(page, "front-side", "0.7", "1.2")
        page.locator("#plan-front-side-max").blur()
        expect(page.locator("#plan-xy g.plan-shape-range line")).to_have_count(0)
        _assert_maximum_outline(page, [[0, 1.2], [1.2, 0], [7, 0], [7, 6], [1.2, 6], [0, 4.8]])

        _open_range(page, "front-end", "0.4", "0.7")
        _open_range(page, "front-side", "0.4", "0.7")
        page.locator("#plan-front-side-max").blur()
        expect(page.locator("#plan-xy g.plan-shape-range polygon.range-max")).to_have_count(0)
        expect(page.locator("#plan-xy g.plan-shape-range line.range-min")).to_have_count(2)
        _assert_quiet(watched)


def test_maximum_outline_read_survives_range_redraw(tmp_path: Path, browser: Browser) -> None:
    """讀取多邊形座標時圖形被重畫，仍以固定的平面圖座標系核對。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        _open_range(page, "front-end", "0", "1.0")
        _open_range(page, "front-side", "0", "1.2")
        page.evaluate("""() => {
          const toRoom = window.planMap.toRoom;
          window.planMap.toRoom = (svg, point) => {
            window.planMap.toRoom = toRoom;
            document.querySelector('#plan-xy .plan-shape-range')?.remove();
            return toRoom(svg, point);
          };
        }""")
        _assert_maximum_outline(page, [[0, 1], [1.2, 0], [7, 0], [7, 6], [1.2, 6], [0, 5]])
        _assert_quiet(watched)


def test_corner_range_respects_inset_back_group_and_effective_length(tmp_path: Path, browser: Browser) -> None:
    """無效斜邊（單腿為 0 或斜長 < 0.5m）不畫線；後角與側牆內移對齊前後端座標系，切回長方形時清掉。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        _open_range(page, "front-end", "0", "1.0")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)

        _open_range(page, "front-end", "0", "0.3")
        _open_range(page, "front-side", "0", "0.3")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)

        _set_pair(page, "front-end", "0", "0")
        _set_pair(page, "front-side", "0", "0")
        _open_range(page, "back-end", "0", "1.0")
        _open_range(page, "back-side", "0", "1.0")
        _assert_maximum_outline(page, [[0, 0], [6, 0], [7, 1], [7, 5], [6, 6], [0, 6]])

        _set_pair(page, "back-end", "0", "0")
        _set_pair(page, "back-side", "0", "0")
        _set_pair(page, "side-front", "0.4", "0.4")
        _open_range(page, "front-end", "0", "1.0")
        _open_range(page, "front-side", "0", "1.0")
        side_len = (7.0**2 + 0.4**2) ** 0.5
        sx = 7.0 / side_len
        sy = 0.4 - 0.4 / side_len
        _assert_maximum_outline(page, [[0, 1.4], [sx, sy], [7, 0], [7, 6], [sx, 6 - sy], [0, 4.6]])

        page.locator("#room-box").click()
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)
        _assert_quiet(watched)


def test_corner_range_keeps_valid_min_when_other_inset_makes_max_too_short(tmp_path: Path, browser: Browser) -> None:
    """後端內移 2.15 m、前角 0.52 m 與 0.02～0.16 m：上限斜邊約 0.497 m 不足 0.5 m，下限約 0.5145 m 合法且必須畫出。"""
    low = PlanWalls.symmetric(7, 6, side=SideWall(0, 2.15), front_corner=CornerCut(0.52, 0.02))
    high = PlanWalls.symmetric(7, 6, side=SideWall(0, 2.15), front_corner=CornerCut(0.52, 0.16))
    assert {edge.wall for edge in low.edges(plan_limits())} - {edge.wall for edge in high.edges(plan_limits())} == {
        "front_left", "front_right",
    }
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        _set_pair(page, "side-back", "2.15", "2.15")
        _set_pair(page, "front-end", "0.52", "0.52")
        _set_pair(page, "front-side", "0.06", "0.06")
        _open_range(page, "front-side", "0.02", "0.16")
        page.locator("#plan-front-side-max").blur()

        lines = cast(list[dict[str, object]], _range_dashed_snapshot(page)["lines"])
        assert len(lines) == 2
        assert all(line["bound"] == "min" for line in lines)
        side_len = (7.0**2 + 2.15**2) ** 0.5
        sx = 0.02 * 7.0 / side_len
        sy = 0.02 * 2.15 / side_len
        assert lines[0]["pts"] == pytest.approx([0.0, 0.52, sx, sy], abs=1e-3)
        assert lines[1]["pts"] == pytest.approx([0.0, 5.48, sx, 6.0 - sy], abs=1e-3)
        _assert_maximum_outline(page, [[0, 0], [7, 2.15], [7, 3.85], [0, 6]])
        _assert_quiet(watched)


def test_corner_range_skips_overflow_and_colliding_geometry(tmp_path: Path, browser: Browser) -> None:
    """腿長越界或切完後的直牆太短，該端的預覽就不畫。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        _open_range(page, "front-end", "0", "7.0")
        _open_range(page, "front-side", "0", "1.0")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)

        _open_range(page, "front-end", "0", "3.0")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)

        _set_pair(page, "front-end", "0.7", "0.7")
        _set_pair(page, "front-side", "0.7", "0.7")
        _open_range(page, "front-end", "0.5", "7.0")
        _open_range(page, "front-side", "0.5", "1.0")
        page.locator("#plan-front-side-max").blur()
        min_only = cast(list[dict[str, object]], _range_dashed_snapshot(page)["lines"])
        assert len(min_only) == 2
        assert all(line["bound"] == "min" for line in min_only)
        assert min_only[0]["pts"] == pytest.approx([0.0, 0.5, 0.5, 0.0], abs=1e-3)
        assert min_only[1]["pts"] == pytest.approx([0.0, 5.5, 0.5, 6.0], abs=1e-3)
        expect(page.locator("#plan-xy g.plan-shape-range polygon.range-max")).to_have_count(0)

        _set_pair(page, "front-end", "0", "0")
        _set_pair(page, "front-side", "0", "0")
        _open_range(page, "front-end", "0", "1.0")
        _open_range(page, "front-side", "0", "6.8")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)

        _set_pair(page, "front-end", "0.8", "0.8")
        _set_pair(page, "front-side", "0.8", "0.8")
        _open_range(page, "side-front", "0", "2.8")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)

        _set_pair(page, "side-front", "0", "0")
        _open_range(page, "front-side", "0", "4.0")
        _set_pair(page, "back-end", "0.8", "0.8")
        _open_range(page, "back-side", "0", "4.0")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)
        _assert_quiet(watched)


def test_corner_range_dashes_have_contrast_over_plan_background(tmp_path: Path, browser: Browser) -> None:
    """上下限的虛線在平面圖底色上各至少有 3:1 對比。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        _set_pair(page, "front-end", "0.7", "0.7")
        _set_pair(page, "front-side", "0.7", "0.7")
        _open_range(page, "front-end", "0.4", "1.2")
        _open_range(page, "front-side", "0.4", "1.2")
        page.locator("#plan-front-side-max").blur()

        snap = _range_dashed_snapshot(page)
        lines = cast(list[dict[str, object]], snap["lines"])
        assert {line["bound"] for line in lines} == {"min"}
        maximum = cast(dict[str, object], snap["maximum"])
        for line in [*lines, maximum]:
            assert cast(float, line["contrast"]) >= 3.0, line
        _assert_quiet(watched)


def test_fixed_row_typing_never_flashes_dashed_range_lines(tmp_path: Path, browser: Browser) -> None:
    """固定列（兩格一樣＝固定）打字中還沒送出預覽前，沒有搜尋範圍時不得短暫畫出上限虛線。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_corner_page(page)
        _set_pair(page, "front-end", "0.6", "0.6")
        _set_pair(page, "front-side", "0.6", "0.6")
        expect(page.locator("#plan-xy g.plan-shape-range")).to_have_count(0)

        max_box = page.locator("#plan-front-end-max")
        max_box.focus()
        max_box.fill("0.9")
        assert page.locator("#plan-xy g.plan-shape-range").count() == 0
        max_box.fill("")
        assert page.locator("#plan-xy g.plan-shape-range").count() == 0

        max_box.fill("0.9")
        max_box.blur()
        expect(page.locator("#plan-xy g.plan-shape-range polygon.range-max")).to_have_count(1)
        max_box.fill("")
        assert page.locator("#plan-xy g.plan-shape-range").count() == 0
        _assert_quiet(watched)
