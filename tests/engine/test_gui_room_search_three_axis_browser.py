"""01 搜房型三項並排的正式介面（#1995）真瀏覽器：清單、真牆對照、頻響疊圖、早反射、附近擺位，四種寬度都不擠、不疊、不裁。

資料夾真的走完搜尋、細算、真牆重算與兩份提醒（能量是考卷的假計算，見 _three_axis_room_cases.py），答案由考卷自己讀存檔。"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict, cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.room_search import room_rows
from aosr.search.run import SearchStatus
from aosr.search.store import refine_result_name
from tests.engine._input_step import show_setup_tab
from tests.engine._stage_one_refine_cases import doored_project, legacy_refined, pool
from tests.engine._three_axis_room_cases import THREE_AXIS_JOB, install_job, three_axis_store
from tests.engine.test_gui_browser import Watched, _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_search_results_late_browser import _until

AXES = ("low", "mid", "seat")
STARTUP = "搜尋房型時六面與門窗先統一用 0.1 吸音空殼，決賽前 5 間自動換回真實原牆重算對照；進 02 會照真實原牆算"
LIST, DETAIL = "#room-search-list", "#room-search-detail"
PLAN, WALLS, CHART, EARLY, NEARBY = (f"#room-search-part-{name}" for name in ("plan", "walls", "chart", "early", "nearby"))
SHORT = 8000  # 毫秒：等畫面出來的上限；沒有這個畫面的舊版要快點紅，不是每一題卡半分鐘


class Axes(TypedDict):
    axis_low: float
    axis_mid: float
    axis_seat: float


class RealWalls(Axes):
    state: str


class Point(Axes):
    label: str
    offset_m: float
    state: str


class Nearby(TypedDict):
    baseline: dict[str, float] | None
    points: list[Point]


class Corners(TypedDict):
    extra_first_order: list[dict[str, object]]


class Early(TypedDict):
    record_file: str
    corners: Corners


class Seat(Axes):
    """細算摘要裡的一間，只寫這裡會看的欄位；決賽那幾間才有後兩份。"""

    trial_number: int
    refine_rank: int
    real_walls: RealWalls | None
    nearby_placements: Nearby
    early_reflections: Early


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    with pytest.MonkeyPatch.context() as patch:
        yield three_axis_store(tmp_path_factory.mktemp("three-axis"), patch).path


def _seats(folder: Path) -> list[Seat]:
    """決賽那幾間照名次排，後面接對照席；全部直接讀細算摘要。"""
    raw = json.loads((folder / "stage_one_refine.json").read_bytes())
    roles = {seat["trial_number"]: seat["roles"] for seat in raw["selection"]["candidates"]}
    results: list[Seat] = raw["results"]
    top = sorted((seat for seat in results if "top_n" in roles[seat["trial_number"]]), key=lambda seat: seat["refine_rank"])
    return [*top, *(seat for seat in results if "top_n" not in roles[seat["trial_number"]])]


def _three(row: Axes) -> list[float]:
    """照 AXES 的順序排出三項。"""
    return [row["axis_low"], row["axis_mid"], row["axis_seat"]]


def _real_state(seat: Seat) -> str | None:
    real = seat.get("real_walls")
    return real["state"] if real else None


def _shown_list(watched: Watched) -> Page:
    page = watched.page
    _opened(page, ROOM)
    expect(page.locator(DETAIL)).to_be_visible(timeout=SHORT)
    expect(page.locator(f"{CHART} polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
    page.evaluate("document.fonts.ready")
    return page


def _pick(page: Page, trial: int) -> None:
    page.locator(f"{LIST} tr[data-trial='{trial}'] .pick").click()
    expect(page.locator(f"{LIST} tr[data-trial='{trial}']")).to_have_attribute("aria-selected", "true")
    expect(page.locator(f"{CHART} polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)


def _printed(value: float) -> str:
    return f"{value:.1f}"


def _change(now: float, before: float) -> str:
    """畫面上兩個一位小數相減。"""
    gap = round(float(_printed(now)) - float(_printed(before)), 1)
    return "沒變" if gap == 0 else f"{'變差' if gap > 0 else '變好'} {abs(gap):.1f}"


def _cells(page: Page, where: str) -> list[list[str]]:
    return cast(list[list[str]], page.eval_on_selector_all(f"{where} tbody tr", "rows => rows.map(row => [...row.cells].map(cell => cell.innerText.trim()))"))


# 頁面上看得到的每一張線圖：字兩兩不重疊、不出自己的圖；回壞掉的清單（空的才對）。3D 是畫布、沒有字。
CLASHES = """() => [...document.querySelectorAll('svg')].filter(svg => svg.getBoundingClientRect().width > 60).flatMap(svg => {
  const frame = svg.getBoundingClientRect();
  const texts = [...svg.querySelectorAll('text')].map(node => ({say: node.textContent, box: node.getBoundingClientRect()})).filter(item => item.box.width);
  const bad = texts.filter(({box}) => box.left < frame.left - 1 || box.right > frame.right + 1 || box.top < frame.top - 1 || box.bottom > frame.bottom + 1)
    .map(item => `出框：${item.say}`);
  texts.forEach((a, i) => texts.slice(i + 1).forEach(b => {
    const wide = Math.min(a.box.right, b.box.right) - Math.max(a.box.left, b.box.left), tall = Math.min(a.box.bottom, b.box.bottom) - Math.max(a.box.top, b.box.top);
    if (wide > 1 && tall > 3) bad.push(`重疊：${a.say}｜${b.say}`);
  }));
  return bad.map(text => `${svg.id || svg.getAttribute('aria-label')} ${text}`);
})"""
# 表格、清單、每一張卡片裡的東西都不超出自己的框（被裁掉或伸到隔壁）。
CLIPPED = """() => [...document.querySelectorAll('#room-search-axes, #room-search-detail .card')].flatMap(box => {
  const edge = box.getBoundingClientRect();
  return [...box.querySelectorAll('table, th, td, .pick-top, .num, .only, svg, p, b, dd, h2')].filter(node => {
    const at = node.getBoundingClientRect();
    return at.width && (at.right > edge.right + 1 || at.left < edge.left - 1);
  }).map(node => `${box.id}：${node.className || node.tagName} ${node.textContent.trim().slice(0, 24)}`)
    .concat([...box.querySelectorAll('td, th')].filter(cell => cell.scrollWidth > cell.clientWidth + 1).map(cell => `${box.id} 格子塞不下：${cell.textContent.trim()}`));
})"""


@pytest.mark.parametrize(("width", "height"), [(1120, 760), (1280, 800), (1440, 900), (1920, 1080)])
def test_every_width_fits_without_overlap_or_sideways_scroll(folder: Path, tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    with _serve(data) as base, _open(browser, base, viewport_width=width) as watched:
        page = watched.page
        page.set_viewport_size({"width": width, "height": height})
        _shown_list(watched)
        for seat in (_seats(folder)[0], _seats(folder)[1], _seats(folder)[-1]):  # 有真牆、真牆沒算成、沒進決賽
            _pick(page, seat["trial_number"])
            if page.locator("#room-search-rays").count():
                page.locator("#room-search-rays").check()
            drawn = page.locator(f"{CHART} .chart > svg")
            page.wait_for_function("() => { const box = document.querySelector('#room-search-part-chart .chart');"
                                   " return Math.abs(box.clientWidth - box.querySelector('svg').getBoundingClientRect().width) < 3; }")
            size = drawn.bounding_box()
            assert size is not None and size["width"] >= 440, size
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth"), "整頁可以左右捲"
            assert page.evaluate(CLASHES) == []
            assert page.evaluate(CLIPPED) == []
            page.evaluate("scrollTo(0, 0)")
            if height >= 800:
                floor = page.locator("#step-next").bounding_box()
                assert floor is not None
                for part in (PLAN, WALLS, CHART):
                    box = page.locator(part).bounding_box()
                    assert box is not None and box["y"] >= 40 and box["y"] + box["height"] <= floor["y"], f"{part} 沒有整塊在第一個畫面：{box}"
        # 三欄硬擠不准有：平面圖與對照表並排、頻響自己一整排。
        plan, walls, chart = (page.locator(part).bounding_box() for part in (PLAN, WALLS, CHART))
        assert plan and walls and chart
        assert plan["y"] == pytest.approx(walls["y"], abs=2) and chart["y"] >= plan["y"] + plan["height"]
        assert chart["width"] == pytest.approx(walls["x"] + walls["width"] - plan["x"], abs=2)
        _assert_quiet(watched)


def test_list_shows_three_numbers_with_tiers_and_sorts_by_any_of_them(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        panel = page.locator("#room-search-axes")
        expect(panel).to_contain_text(STARTUP)
        expect(panel).to_contain_text("起點 48 題")
        expect(panel).to_contain_text("三項都是越低越好")
        head = panel.locator("thead").inner_text()
        for words in ("超低頻", "30–100 Hz", "中低頻", "100–250 Hz", "座位穩定度", "30–250 Hz"):
            assert words in head
        rows = _cells(page, "#room-search-axes")
        assert len(rows) == len(seats) >= 6
        for row, seat in zip(rows, seats, strict=True):
            assert row[1:] == [_printed(value) for value in _three(seat)]
        for index in range(5):
            assert f"決賽 {index + 1}" in rows[index][0] and "第一梯隊" in rows[index][0]
        assert all("對照" in row[0] and "沒進決賽" in row[0] and "梯隊" not in row[0] for row in rows[5:])
        text = page.locator("body").inner_text()
        assert "總分" not in text and "合分" not in text and "低頻起伏" not in text

        def order() -> list[int]:
            return [int(value) for value in page.eval_on_selector_all(f"{LIST} tr", "rows => rows.map(row => row.dataset.trial)")]

        natural = [seat["trial_number"] for seat in seats]
        assert order() == natural
        for place, key in enumerate(AXES):
            button = panel.locator(f"[data-sort={key}]")
            button.click()
            wanted = [seat["trial_number"] for seat in sorted(seats, key=lambda seat: _three(seat)[place])]
            assert order() == wanted
            expect(panel.locator(f"th:has([data-sort={key}])")).to_have_attribute("aria-sort", "ascending")
            button.click()
            assert order() == wanted[::-1]
        # 排序後點一列，「第幾間」還是決賽的先後，不是列的位置。
        _pick(page, natural[2])
        expect(page.locator(f"{DETAIL} .detail-title")).to_have_text("決賽第 3 間")
        expect(page.locator("#to-step-02")).to_have_text("用第 3 間，下一步")
        panel.locator("[data-sort=order]").click()
        assert order() == natural
        page.get_by_label("只看決賽前 5 間").check()
        assert order() == natural[:5]
        page.get_by_label("只看決賽前 5 間").uncheck()
        assert order() == natural
        _assert_quiet(watched)


def test_real_wall_table_says_the_truth_for_each_kind_of_room(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    assert {_real_state(seat) for seat in seats[:5]} == {"scored", "failed"} and not seats[-1].get("real_walls")
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        for seat in seats:
            _pick(page, seat["trial_number"])
            real, rows = seat.get("real_walls"), _cells(page, WALLS)
            shell = _three(seat)
            assert [row[1] for row in rows] == [_printed(value) for value in shell]
            lines = page.eval_on_selector_all(f"{CHART} polyline", "lines => lines.map(line => line.dataset.line)")
            if real and real["state"] == "scored":
                now = _three(real)
                assert [row[2:] for row in rows] == [[_printed(a), _change(a, b)] for a, b in zip(now, shell, strict=True)]
                assert lines == ["shell", "real"]
                styles = page.eval_on_selector_all(f"{CHART} polyline", "lines => lines.map(line => getComputedStyle(line).strokeDasharray)")
                assert styles[0] != "none" and styles[1] == "none"
            else:
                word = "沒算成" if real else "沒算"
                assert [row[2:] for row in rows] == [[word, ""]] * 3
                expect(page.locator(WALLS)).to_contain_text("照樣留在決賽" if real else "沒有換回真實原牆重算")
                assert lines == ["shell"]
                expect(page.locator(CHART)).to_contain_text("只畫 0.1 空殼")
        _assert_quiet(watched)


def _relative(path: Path) -> dict[int, float]:
    """兩支一起的主位聲級，減掉自己在 30–300 Hz 的平均；鍵是頻率。"""
    curves = json.loads(path.read_bytes())["curves"]
    energies = zip(curves[0]["primary"]["frequencies_hz"], *(curve["primary"]["fem_energy"] for curve in curves), strict=True)
    levels = {round(f): 10 * math.log10(sum(values)) for f, *values in energies if 30 <= f <= 300}
    mean = sum(levels.values()) / len(levels)
    return {f: level - mean for f, level in levels.items()}


def test_chart_reads_back_the_saved_shell_and_real_wall_levels(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    trial = next(seat["trial_number"] for seat in _seats(folder) if _real_state(seat) == "scored")
    saved = folder / refine_result_name(trial)
    shell, real = _relative(saved), _relative(saved.with_name(f"refined-real-walls-{saved.name}"))
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        _pick(page, trial)
        expect(page.locator(f"{CHART} polyline[data-line=real]")).to_have_count(1)
        counts = page.eval_on_selector_all(f"{CHART} polyline", "lines => lines.map(line => line.getAttribute('points').split(' ').length)")
        assert counts == [len(shell), len(real)] == [271, 271]
        box = page.locator(f"{CHART} .chart > svg").bounding_box()
        assert box is not None
        for part in (.2, .5, .8):
            page.mouse.move(box["x"] + box["width"] * part, box["y"] + box["height"] / 2)
            said = page.locator(f"{CHART} .read").inner_text()
            found = re.fullmatch(r"(\d+) Hz：空殼 ([−+]?[\d.]+)、真牆 ([−+]?[\d.]+) dB", said)
            assert found, said
            values = [float(text.replace("−", "-")) for text in found.groups()[1:]]
            assert values == pytest.approx([shell[int(found[1])], real[int(found[1])]], abs=.051)
        _assert_quiet(watched)


def test_reminders_and_plan_come_from_the_saved_attachments(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        assert seats[0]["early_reflections"]["corners"]["extra_first_order"], "第 1 間要有切角多送回的反射才考得到"
        for seat in seats[:5]:
            trial = seat["trial_number"]
            _pick(page, trial)
            kept = json.loads((folder / seat["early_reflections"]["record_file"]).read_bytes())["advisory"]
            early = page.locator(EARLY)
            hits = early.locator(".hit")
            expect(hits).to_have_count(2)
            for index, (label, opening) in enumerate((("左牆實心木門", "side_door"), ("右牆單層玻璃窗", "side_window"))):
                mine = [path for path in kept["paths"] if any(bounce["opening_id"] == opening for bounce in path["bounces"])]
                expect(hits.nth(index)).to_contain_text(label)
                said = hits.nth(index).inner_text()
                if not mine:
                    assert "沒有打到" in said
                for path in (path for path in mine if path["order"] == 1):
                    who = {"left": "左", "right": "右"}[path["speaker_role"]]
                    assert f"{who}喇叭晚 {_printed(path['delay_ms'])} ms" in said
                second = sum(path["order"] == 2 for path in mine)
                assert (f"2 階 {second} 條" in said) == bool(second)
            extra = kept["corners"]["extra_first_order"]
            expect(early).to_contain_text(f"多送回 {len(extra)} 條" if extra else "沒有多送回反射")
            expect(early).to_contain_text("後牆寬 0.8 × 高 1 m 那一塊看不出是不是門窗")
            expect(early).to_contain_text("2 × 2 m 一片")
            # 平面圖：勾了才畫，條數跟存檔一樣。
            page.locator("#room-search-rays").uncheck()
            expect(page.locator(f"{PLAN} polyline")).to_have_count(0)
            page.locator("#room-search-rays").check()
            firsts = [path for path in kept["paths"] if path["order"] == 1 and path["hits_opening"]]
            expect(page.locator(f"{PLAN} polyline:not(.corner)")).to_have_count(len(firsts))
            expect(page.locator(f"{PLAN} polyline.corner")).to_have_count(len(extra))
            expect(page.locator(f"{PLAN} [data-opening]")).to_have_count(2)
            scheme = json.loads((folder / refine_result_name(trial)).read_bytes())["scheme"]
            speakers, main = list(scheme["speakers"].values()), next(
                point["position_m"] for point in scheme["receiver_set"]["points"] if point["role"] == "primary")
            spread = math.dist((speakers[0]["x"], speakers[0]["y"]), (speakers[1]["x"], speakers[1]["y"]))
            expect(page.locator(WALLS)).to_contain_text(f"{speakers[0]['x']:.2f} m")
            expect(page.locator(WALLS)).to_contain_text(f"{spread:.2f} m")
            expect(page.locator(WALLS)).to_contain_text(f"{main[0] - speakers[0]['x']:.2f} m")
            expect(page.locator(f"{DETAIL} .detail-head")).to_contain_text("後牆兩角切掉，各 0.5 m")
        _assert_quiet(watched)


def test_nearby_placements_only_remind_and_no_code_names_leak(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        for seat in seats[:5]:
            _pick(page, seat["trial_number"])
            # 附近 3 組：算得出的照存檔，不可估的講不可估，不下判語。
            nearby, rows = seat["nearby_placements"], _cells(page, NEARBY)
            for row, point in zip(rows[1:4], nearby["points"], strict=True):
                assert row[0].split("\n") == [point["label"], f"{'+' if point['offset_m'] > 0 else '−'}{round(abs(point['offset_m']) * 100)} 公分"]
                if point["state"] != "scored":
                    assert row[1:] == ["不可估"]
                    continue
                wanted = [_printed(value) for value in _three(point)]
                origin = nearby["baseline"]
                if origin:
                    wanted = [f"{_printed(value)}\n{_change(value, origin[key])}" for key, value in zip(AXES, _three(point), strict=True)]
                assert row[1:] == wanted
            for part in (EARLY, NEARBY):
                expect(page.locator(part)).to_contain_text("只提醒，不淘汰")
            text = page.locator("#scheme-section").inner_text()
            assert not re.search(r"\b(x0|xL|y0|yL|back_left|back_right|non_positive_energy|side_door|show_board|None|undefined|NaN)\b", text), text
            assert "很穩" not in text and "不穩" not in text
        assert [point["state"] for point in seats[0]["nearby_placements"]["points"]].count("unassessed") == 1
        _assert_quiet(watched)


def test_contrast_room_can_be_seen_but_not_taken_to_step_two(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    other, second = seats[-1]["trial_number"], seats[1]["trial_number"]
    wanted = json.loads((folder / refine_result_name(second)).read_bytes())["scheme"]["scene"]["room_m"]
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        stored = data / "schemes" / f"{ROOM}.json"
        before = stored.read_bytes()
        # 鍵盤也選得到沒進決賽的那一間。
        page.locator(f"{LIST} tr[data-trial='{other}'] .pick").focus()
        page.keyboard.press("Enter")
        expect(page.locator(f"{DETAIL} .detail-title")).to_have_text("沒進決賽的一間")
        expect(page.locator(DETAIL)).to_contain_text("附近擺位和早反射提醒，只有決賽那幾間才有")
        link = page.locator("#to-step-02")
        expect(link).to_have_text("這間不能帶到 02")
        expect(link).to_have_attribute("aria-disabled", "true")
        link.click(force=True)  # 標成停用的 Playwright 不肯按；人還是按得下去，要看按了會怎樣
        expect(page.locator("#messages")).to_contain_text("這一間沒進決賽")
        assert "/search-start" not in page.url and stored.read_bytes() == before
        # 只看決賽：看著的那一間被收起來，回到第 1 間。
        page.get_by_label("只看決賽前 5 間").check()
        expect(page.locator(f"{DETAIL} .detail-title")).to_have_text("決賽第 1 間")
        _pick(page, second)
        expect(link).to_have_text("用第 2 間，下一步")
        expect(link).not_to_have_attribute("aria-disabled", "true")
        with page.expect_request(lambda request: "/search-start?" in request.url):
            link.click()
        after = json.loads(stored.read_text(encoding="utf-8"))["scene"]
        assert after["room_m"] == pytest.approx(wanted)
        assert after["plan"]["back_left"] == {"along_end_m": .5, "along_side_m": .5}


def test_editing_the_form_closes_the_detail_and_other_tabs_keep_the_old_views(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        for view in ("plan-xz", "room-3d", "plan-xy"):
            page.locator(f"#view-{view}").click()
            expect(page.locator(f"#{view}")).to_be_visible()
        show_setup_tab(page, "room")
        expect(page.locator(DETAIL)).to_be_hidden()
        expect(page.locator("#plan-xy")).to_be_visible()
        show_setup_tab(page, "search")
        expect(page.locator(DETAIL)).to_be_visible()
        show_setup_tab(page, "room")
        page.locator("#room-max-Lx").fill("7.6")
        page.locator("#room-min-Lx").fill("7.6")  # 兩格一樣＝固定成另一個長度：真的改了表單那一間
        page.locator("#room-min-Lx").press("Tab")
        show_setup_tab(page, "search")
        expect(page.locator(DETAIL)).to_be_hidden()
        expect(page.locator(f"{LIST} tr[aria-selected=true]")).to_have_count(0)
        expect(page.locator("#to-step-02")).to_have_text("下一步")
        page.locator(f"{LIST} button").first.click()
        expect(page.locator(DETAIL)).to_be_visible()
        assert watched.page_errors == []


def test_startup_words_sit_next_to_the_range_before_searching(tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        note = page.locator("#room-search-startup")
        expect(page.locator("#room-search")).to_have_text("確認，算這間房")
        expect(note).to_be_hidden()
        page.locator("#room-max-Lx").fill("8.5")
        expect(note).to_be_visible(timeout=SHORT)
        expect(note).to_contain_text("起點 48 題")
        expect(note).to_contain_text(STARTUP)
        _assert_quiet(watched)


def test_old_single_score_result_opens_as_it_was(tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    legacy = [(8, 1., 5., .5), (2, 2., 8., .6)]
    store = pool(tmp_path / "work", monkeypatch, legacy, legacy=True, project=doored_project())
    legacy_refined(store, monkeypatch, legacy)
    store.status_path.write_text(SearchStatus(state="budget_exhausted", best_trial=8, best_score=1.).model_dump_json())
    data = tmp_path / "data"
    install_job(store.path, data)
    with _serve(data) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        _opened(page, ROOM)
        buttons = page.locator(f"{LIST} button")
        expect(buttons).to_have_count(2, timeout=SHORT)
        expect(buttons.nth(0)).to_contain_text("dB")
        expect(page.locator("#room-search-single")).to_contain_text("改成三項並排以前搜的", timeout=SHORT)
        expect(page.locator("#room-search-axes")).to_be_hidden()
        expect(page.locator(DETAIL)).to_be_hidden()
        panel = page.locator("[data-setup-panel=search]").inner_text()
        for words in ("超低頻", "座位穩定度", "梯隊", "0.1 吸音空殼", "對照"):
            assert words not in panel
        buttons.nth(1).click()
        expect(page.locator("#to-step-02")).to_have_text("用第 2 間，下一步")
        expect(page.locator("#room-search-seats svg")).to_have_count(1)
        _assert_quiet(watched)


def test_finalists_finishing_one_by_one_keep_the_room_being_looked_at(folder: Path, tmp_path: Path, browser: Browser) -> None:
    """細算到一半：一間都還沒好時不露清單，好了幾間就列幾間；再多好一間時，看著的還是同一間，新好的那一間數字補上。"""
    data = tmp_path / "data"
    install_job(folder, data)
    stage = {"done": 0}
    real: dict[str, str] = {}  # 伺服器真的回的那兩份，開跑前先拿好；攔下來的請求不再往外問，關頁時才不會卡著

    def rooms(route: Route) -> None:
        listed = json.loads(real["rooms"])
        for index, row in enumerate([*listed["rooms"], *listed["others"]]):
            if index >= stage["done"]:
                for key in ("room_m", "placed", "principal_db", "seat_from_front_m"):
                    row.pop(key)
                row |= {"axes": None, "pareto": None, "real_walls": None, "nearby_placements": None, "early_reflections": None, "problem": "細算結果尚未完成"}
        route.fulfill(json=listed)

    def jobs(route: Route) -> None:
        listed = json.loads(real["jobs"])
        for job in listed["jobs"]:
            job |= {"state": "finishing" if stage["done"] < 6 else "done", "actions": {"stop": True}}
        route.fulfill(json=listed)

    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        real |= {"rooms": page.request.get(f"{base}/api/search-jobs/{THREE_AXIS_JOB}/rooms").text(),
                 "jobs": page.request.get(f"{base}/api/search-jobs").text()}
        page.route(f"{base}/api/search-jobs/{THREE_AXIS_JOB}/rooms", rooms)
        page.route(f"{base}/api/search-jobs", jobs)
        page.route(f"{base}/api/search-jobs/*/stop", lambda route: route.fulfill(json={}))
        page.goto(base)
        _opened(page, ROOM)
        expect(page.locator("#room-search-shown")).to_contain_text("目前第一名", timeout=SHORT)
        expect(page.locator("#setup-tab-search")).to_be_hidden()
        stage["done"] = 2
        page.locator("#room-search-stop").click()  # 按停止會馬上再追一次，不必等 5 秒
        trials = [seat["trial_number"] for seat in _seats(folder)]
        expect(page.locator(f"{LIST} tr")).to_have_count(len(trials), timeout=SHORT)
        expect(page.locator(f"{LIST} tr[data-trial='{trials[2]}']")).to_contain_text("還沒算好")
        _pick(page, trials[1])
        stage["done"] = 6
        page.locator("#room-search-stop").click()
        expect(page.locator(f"{LIST} tr[data-trial='{trials[2]}']")).to_contain_text("第一梯隊", timeout=SHORT)
        expect(page.locator(f"{LIST} tr[data-trial='{trials[1]}']")).to_have_attribute("aria-selected", "true")
        expect(page.locator(f"{DETAIL} .detail-title")).to_have_text("決賽第 2 間")
        assert watched.page_errors == []


# ---- 換到另一場（#1998 第 1 輪審查第 1 項）----

NEWER, NEWEST = "another-run", "third-run"


class Switch:
    """頁面跟著的那一場可以換成另一場：清單先扣住，考卷自己決定回讀不到還是回哪一份。真的那幾份開頁前先拿好。"""

    def __init__(self, page: Page, base: str, *, newer: dict[str, object] | None = None) -> None:
        self.page, self.others, self.broken = page, list[str](), False
        self.held: list[Route] = []
        self.adopted: list[str] = []
        self._jobs = page.request.get(f"{base}/api/search-jobs").json()
        self.rooms = page.request.get(f"{base}/api/search-jobs/{THREE_AXIS_JOB}/rooms").json()
        self.newer = newer or self.rooms
        self.curve = page.request.get(f"{base}/api/search-jobs/{THREE_AXIS_JOB}/rooms/{self.rooms['rooms'][0]['trial']}").json()
        page.route(f"{base}/api/search-jobs", self._listing)
        page.route(f"{base}/api/search-jobs/*/stop", lambda route: route.fulfill(json={}))
        page.route(f"{base}/api/search-jobs/*/rooms", self._rooms)
        page.route(f"{base}/api/search-jobs/*/rooms/*", lambda route: route.fulfill(json=self.curve))
        page.route(f"{base}/api/search-jobs/*/rooms/*/adopt", self._adopt)

    def _listing(self, route: Route) -> None:
        # 一直寫成「細算中」才有停止鈕：按它會馬上再追一次，不必等 5 秒。
        jobs = [job | {"state": "finishing", "actions": {"stop": True}} for job in self._jobs["jobs"]]
        jobs += [jobs[0] | {"job_id": name, "created_at": jobs[0]["created_at"] + later} for later, name in enumerate(self.others, 1)]
        route.fulfill(json=self._jobs | {"jobs": jobs})

    def _rooms(self, route: Route) -> None:
        if self.broken:
            route.fulfill(status=409, json={"error": "考卷：讀不到"})
        elif self.others:
            self.held.append(route)
        else:
            route.fulfill(json=self.rooms)

    def _adopt(self, route: Route) -> None:
        self.adopted.append(route.request.url)
        route.fulfill(status=409, json={"error": "考卷攔下"})

    def follow(self) -> None:
        self.page.locator("#room-search-stop").click()

    def wait(self) -> Route:
        """等頁面問到新那一場的清單，把它扣在手上。"""
        route = _until(self.page, self.held)
        self.held.clear()
        return route


def _third_finalist_with_filter(page: Page, trials: list[int]) -> None:
    """換場之前的樣子：照座位穩定度排、只看決賽、看著決賽第 3 間。"""
    page.locator("#room-search-axes [data-sort=seat]").click()
    page.get_by_label("只看決賽前 5 間").check()
    _pick(page, trials[2])
    expect(page.locator("#to-step-02")).to_have_text("用第 3 間，下一步")


def _nothing_left(page: Page) -> None:
    """上一場的列、細節、圖與「用第 N 間」都不在了；下一步停用、樣子也是停用。"""
    expect(page.locator(f"{LIST} :is(tr, li)")).to_have_count(0, timeout=SHORT)
    for gone in ("#room-search-axes", "#room-search-plain", DETAIL, "#room-search-result", "#room-search-shown"):
        expect(page.locator(gone)).to_be_hidden()
    link = page.locator("#to-step-02")
    expect(link).to_have_text("下一步")
    expect(link).to_have_attribute("aria-disabled", "true")


@pytest.mark.parametrize("kind", ["three_axis", "single_score"])
def test_switching_runs_drops_the_old_list_until_the_new_one_is_read(
        folder: Path, tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """換到另一場：新清單還在路上、讀不到，畫面上都沒有上一場可點可送的東西；讀到了照新那一場的樣子列（新制、舊制都要）。"""
    data = tmp_path / "data"
    install_job(folder, data)
    newer: dict[str, object] | None = None
    if kind == "single_score":
        legacy = [(8, 1., 5., .5), (2, 2., 8., .6)]
        store = pool(tmp_path / "work", monkeypatch, legacy, legacy=True, project=doored_project())
        legacy_refined(store, monkeypatch, legacy)
        store.status_path.write_text(SearchStatus(state="budget_exhausted", best_trial=8, best_score=1.).model_dump_json(), encoding="utf-8")
        newer = room_rows(store.path)
    trials = [seat["trial_number"] for seat in _seats(folder)]
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        runs = Switch(page, base, newer=newer)
        page.goto(base)
        _shown_list(watched)
        _third_finalist_with_filter(page, trials)
        runs.others.append(NEWER)
        runs.follow()
        waiting = runs.wait()
        _nothing_left(page)  # 清單還在路上
        link, stored = page.locator("#to-step-02"), (data / "schemes" / f"{ROOM}.json").read_bytes()
        link.click(force=True)  # 標成停用的還是按得下去：不帶走、不送上一場的採用
        expect(page.locator("#messages")).to_contain_text("清單還沒讀到")
        waiting.fulfill(status=409, json={"error": "考卷：讀不到"})
        expect(page.locator("#room-search-note")).to_contain_text("考卷：讀不到")
        _nothing_left(page)
        link.click(force=True)
        assert "/search-start" not in page.url and runs.adopted == []
        assert (data / "schemes" / f"{ROOM}.json").read_bytes() == stored
        runs.others.append(NEWEST)  # 還沒讀到又換了一場：照樣停用，不因為換了兩次就放行
        runs.follow()
        waiting = runs.wait()
        assert waiting.request.url.endswith(f"/{NEWEST}/rooms")
        _nothing_left(page)
        waiting.fulfill(json=runs.newer)
        expect(link).to_have_text("用第 1 間，下一步", timeout=SHORT)
        expect(link).not_to_have_attribute("aria-disabled", "true")
        expect(page.locator("#room-search-note")).to_have_text("")
        if kind == "three_axis":
            expect(page.locator(f"{LIST} tr")).to_have_count(5)  # 「只看決賽」還勾著
            expect(page.locator(f"{DETAIL} .detail-title")).to_have_text("決賽第 1 間")
            expect(page.locator("#room-search-plain")).to_be_hidden()
        else:
            expect(page.locator(f"{LIST} li")).to_have_count(2)
            expect(page.locator("#room-search-single")).to_be_visible()
            expect(page.locator(DETAIL)).to_be_hidden()
            expect(page.locator("#room-search-axes")).to_be_hidden()
        assert watched.page_errors == [] and runs.adopted == []


def test_old_controls_do_nothing_while_the_new_run_cannot_be_read(folder: Path, tmp_path: Path, browser: Browser) -> None:
    """審查的重現：新那一場讀不到時，篩選、排序、上一場的列就算還收到一下，也不准拋例外、不准把上一場選回來。"""
    data = tmp_path / "data"
    install_job(folder, data)
    trials = [seat["trial_number"] for seat in _seats(folder)]
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        runs = Switch(page, base)
        page.goto(base)
        _shown_list(watched)
        _third_finalist_with_filter(page, trials)
        page.evaluate("list => { window.oldRows = [...document.querySelectorAll(`${list} tr`)]; }", LIST)
        runs.others.append(NEWER)
        runs.broken = True
        runs.follow()
        expect(page.locator("#room-search-note")).to_contain_text("考卷：讀不到")
        page.evaluate("""() => {
          document.getElementById('room-search-only-final').click();
          for (const button of document.querySelectorAll('#room-search-axes [data-sort]')) button.click();
          for (const row of window.oldRows) row.click();
        }""")
        # 「什麼都不發生」沒有條件可等：留一小段讓晚一步才拋的例外浮出來。
        page.wait_for_timeout(300)
        assert watched.page_errors == []
        _nothing_left(page)
        assert runs.adopted == []


def test_a_hiccup_of_the_same_run_keeps_the_list_usable(folder: Path, tmp_path: Path, browser: Browser) -> None:
    """控制組：同一場一時讀不到，清單、排序、篩選、看著的那一間都還在，也還能換一間看。"""
    data = tmp_path / "data"
    install_job(folder, data)
    trials = [seat["trial_number"] for seat in _seats(folder)]
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        runs = Switch(page, base)
        page.goto(base)
        _shown_list(watched)
        _third_finalist_with_filter(page, trials)
        listed = page.eval_on_selector_all(f"{LIST} tr", "rows => rows.map(row => row.dataset.trial)")
        runs.broken = True
        runs.follow()
        expect(page.locator("#room-search-note")).to_contain_text("考卷：讀不到")
        assert page.eval_on_selector_all(f"{LIST} tr", "rows => rows.map(row => row.dataset.trial)") == listed and len(listed) == 5
        expect(page.locator(f"{LIST} tr[data-trial='{trials[2]}']")).to_have_attribute("aria-selected", "true")
        expect(page.locator("#to-step-02")).to_have_text("用第 3 間，下一步")
        expect(page.locator("#to-step-02")).not_to_have_attribute("aria-disabled", "true")
        page.get_by_label("只看決賽前 5 間").uncheck()
        expect(page.locator(f"{LIST} tr")).to_have_count(len(trials))
        _pick(page, trials[1])
        expect(page.locator("#to-step-02")).to_have_text("用第 2 間，下一步")
        assert watched.page_errors == []
