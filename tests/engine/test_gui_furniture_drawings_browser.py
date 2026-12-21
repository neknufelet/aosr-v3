"""四頁家具圖面與實際 SVG：位置、比例、點的層序、天雲及搜尋重讀。"""
import copy
import json
from math import sqrt
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.reporting.result import SchemeResult, save_result
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import open_scheme, recheck, reveal, wait_settled
from tests.engine._gui_best_cases import best_store
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._gui_furniture_drawings import listening_document, working_document
from tests.engine._furniture_cases import cloud_item, relative_item
from tests.engine._scheme_cache import bitwise_equal, shared_json
from tests.engine.test_scheme_furniture import _validation_document
from tests.engine.test_gui_browser import (
    _assert_quiet, _assert_text_is_formatted, _open, _serve, browser as browser,
)
from tests.engine.test_scheme_pipeline import _run_control


@pytest.fixture(scope="module")
def furnished_results(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[SchemeResult, SchemeResult]:
    def produce() -> str:
        first = listening_document()
        second = copy.deepcopy(first)
        second["scheme_id"] = "listen-moved"
        receivers = second["receiver_set"]
        assert isinstance(receivers, dict)
        for point in receivers["points"]:
            point["position_m"][0] += 0.15
        first_result = _run_control(Scheme.model_validate(first))
        second_result = _run_control(Scheme.model_validate(second))
        first_json = first_result.model_dump_json()
        second_json = second_result.model_dump_json()
        assert bitwise_equal(SchemeResult.model_validate_json(first_json), first_result)
        assert bitwise_equal(SchemeResult.model_validate_json(second_json), second_result)
        return json.dumps({"first": first_json, "second": second_json})

    payload = cast(dict[str, str], json.loads(shared_json(tmp_path_factory, worker_id, "furniture-drawings-results-v1", produce)))
    return SchemeResult.model_validate_json(payload["first"]), SchemeResult.model_validate_json(payload["second"])


def _assert_boxes(page: Page, xy: str, xz: str, furniture_ids: set[str]) -> None:
    for selector in (xy, xz):
        svg = page.locator(selector)
        assert set(svg.locator("[data-furniture]").evaluate_all("nodes => nodes.map(n => n.dataset.furniture)")) == furniture_ids
        assert set(svg.locator("[data-cabinet]").evaluate_all("nodes => nodes.map(n => n.dataset.cabinet)")) == {"left", "right"}
        assert svg.locator("[data-furniture] text, [data-cabinet] text").all() == []
        assert svg.locator("[data-furniture] rect, [data-cabinet] rect").all() == []
        assert svg.evaluate("svg => [...svg.querySelectorAll('[data-furniture], [data-cabinet]')].every(box => [...svg.querySelectorAll('g[data-keys]')].every(point => !!(box.compareDocumentPosition(point) & Node.DOCUMENT_POSITION_FOLLOWING)))")
        assert svg.evaluate("svg => [...svg.querySelectorAll('polygon')].every(p => [...p.points].every(point => point.x >= 0 && point.y >= 0 && point.x <= svg.viewBox.baseVal.width && point.y <= svg.viewBox.baseVal.height))")
        assert svg.locator("[data-furniture] title").all_text_contents()
    _assert_text_is_formatted(page)


def _polygon_meters(page: Page, selector: str, *, top: bool = False) -> list[list[float]]:
    # 查與量在同一次 evaluate 裡做：先抓定位再量，中間平面圖重畫一次，抓到的那一個已經拆下來（ownerSVGElement 是 null）。
    # 前牆 x0 朝上：俯視圖畫面向下量房間 x，向右量房間 y。
    expect(page.locator(selector)).to_have_count(1)
    return cast(list[list[float]], page.evaluate("""([selector, top]) => {
      const p = document.querySelector(selector);
      const room = p.ownerSVGElement.querySelector('rect');
      if (top) {
        const scale = Number(room.getAttribute('height')) / 6;
        return [...p.points].map(q => [(q.y - Number(room.getAttribute('y'))) / scale,
          (q.x - Number(room.getAttribute('x'))) / scale]);
      }
      const scale = Number(room.getAttribute('width')) / 6;
      return [...p.points].map(q => [(q.x - Number(room.getAttribute('x'))) / scale,
        (Number(room.getAttribute('y')) + Number(room.getAttribute('height')) - q.y) / scale]);
    }""", [selector, top]))


@pytest.mark.parametrize("work", [False, True])
def test_input_draws_boxes_before_points_and_leaves_zoom_clear(browser: Browser, tmp_path: Path, work: bool) -> None:
    content = working_document() if work else listening_document()
    scheme = Scheme.model_validate(content)
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / f"{scheme.scheme_id}.json").write_text(scheme.model_dump_json())
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        open_scheme(page, scheme.scheme_id)
        page.wait_for_selector("#plan-xy [data-cabinet]")
        # 開頁自動打開的那一次先畫出箱體，按「打開」那一次的平面圖檢查晚一點回來會整張重畫、清掉 #plan-detail：等它靜下來再按。
        wait_settled(page)
        names = {item.furniture_id for item in scheme.furniture or ()}
        _assert_boxes(page, "#plan-xy", "#plan-xz", names)
        assert page.locator("#zoom-xy polygon, #zoom-xz polygon").all() == []
        assert names <= set(page.locator("#plan-legend li").evaluate_all("nodes => nodes.map(n => n.dataset.id.replace('furniture:', ''))"))
        if not work:
            cloud = page.locator('#plan-xy [data-furniture="cloud"] polygon')
            assert cloud.get_attribute("fill") == "none"
            assert cloud.get_attribute("stroke-dasharray")
            assert page.locator('#plan-xy [data-furniture="sofa"] polygon').get_attribute("fill-opacity") == "0.22"
            assert page.locator('#plan-xy [data-furniture="table"] polygon').get_attribute("fill") == "none"
            # 用房間框的比例把畫出的沙發還原成公尺，答案手算，不取 /api/plan 當答案。
            points = _polygon_meters(page, '#plan-xy [data-furniture="sofa"] polygon', top=True)
            for actual, expected in zip(points, [(3.025, 1), (3.775, 1), (3.775, 2.8), (3.025, 2.8)], strict=True):
                assert actual == pytest.approx(expected)
            side = _polygon_meters(page, '#plan-xz [data-furniture="sofa"] polygon')
            for actual, expected in zip(side, [(3.025, 0), (3.775, 0), (3.775, 0.65), (3.025, 0.65)], strict=True):
                assert actual == pytest.approx(expected)
            # 左箱體朝主位 (11,3)/√130；側面只取 x 投影及腳架箱底 1.2−0.205。
            low, high = 1 - (0.28 * 11 + 0.105 * 3) / sqrt(130), 1 + 0.105 * 3 / sqrt(130)
            side = _polygon_meters(page, '#plan-xz [data-cabinet="left"] polygon')
            for actual, expected in zip(side, [(low, 0.995), (high, 0.995), (high, 1.35), (low, 1.35)], strict=True):
                assert actual == pytest.approx(expected)
        target = page.locator("#plan-xy [data-furniture]").last
        detail = target.locator("title").text_content()
        assert detail
        target.focus()
        target.press("Enter")
        # 逐字比 innerText（保留換行），不用 to_have_text：它會把空白與換行當成一樣。
        page.wait_for_function("text => document.getElementById('plan-detail').innerText === text", arg=detail)
        page.locator("#plan-detail").evaluate("node => node.textContent = ''")
        target.locator("polygon").click(force=True)
        page.wait_for_function("text => document.getElementById('plan-detail').innerText === text", arg=detail)
        assert "箱體只做碰撞檢查，反射暫不計" in reveal(page, "#plan-legend").inner_text()
        target.evaluate("node => node.blur()")
        page.locator("#plan-drawings").locator("xpath=..").screenshot(path=str(tmp_path / f"input-{'work' if work else 'listen'}.png"))
        _assert_quiet(watched)


def test_result_draws_saved_snapshot_even_when_scheme_file_has_changed(
    browser: Browser, tmp_path: Path, furnished_results: tuple[SchemeResult, SchemeResult],
) -> None:
    result, _ = furnished_results
    (tmp_path / "results").mkdir()
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "listen.json").write_text(Scheme.model_validate(working_document()).model_dump_json())
    run_id = "a" * 32
    save_result(result, tmp_path / "results" / f"{run_id}.json")
    with _serve(tmp_path) as url, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        with (
            page.expect_response(
                lambda reply: reply.request.method == "GET" and urlsplit(reply.url).path == f"/api/results/{run_id}/zones",
                timeout=90_000,
            ) as zones_event,
            page.expect_response(
                lambda reply: reply.request.method == "GET" and urlsplit(reply.url).path == f"/api/results/{run_id}/modal",
                timeout=90_000,
            ) as modal_event,
        ):
            page.goto(f"{url}/results/{run_id}", wait_until="networkidle", timeout=90_000)
        zones_event.value.finished()
        modal_event.value.finished()
        assert zones_event.value.status == 200, zones_event.value.status
        assert modal_event.value.status == 200, modal_event.value.status
        expect(page.locator("#result-plan-xy [data-furniture]").first).to_be_visible(timeout=60_000)
        expect(page.locator("#result-plan-xz [data-furniture]").first).to_be_visible(timeout=60_000)
        expect(page.locator("#baseline-box")).to_be_hidden(timeout=60_000)
        assert not page.evaluate("() => window.zoneBaselineProblem")
        expect(page.locator("#modal-state")).to_contain_text("未計算", timeout=60_000)
        _assert_boxes(page, "#result-plan-xy", "#result-plan-xz", {"sofa", "table", "cloud"})
        assert page.locator("#result-plan [data-reflection]").all() == []
        page.locator("#result-plan").screenshot(path=str(tmp_path / "result.png"))
        _assert_quiet(watched)


def test_compare_marks_absolute_furniture_move_without_changing_relative_fields(
    browser: Browser, tmp_path: Path, furnished_results: tuple[SchemeResult, SchemeResult],
) -> None:
    first, second = furnished_results
    assert first.scheme.furniture == second.scheme.furniture
    (tmp_path / "results").mkdir()
    for name, result in (("a", first), ("b", second)):
        save_result(result, tmp_path / "results" / f"{name * 32}.json")
    with _serve(tmp_path) as url, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.goto(f"{url}/compare/{'a' * 32}/{'b' * 32}", wait_until="networkidle", timeout=90_000)
        expect(page.locator("#plan-a-xy [data-furniture]").first).to_be_visible(timeout=60_000)
        expect(page.locator("#plan-b-xy [data-furniture]").first).to_be_visible(timeout=60_000)
        expect(page.locator('#plan-key [data-mark="changed-furniture"]')).to_be_visible(timeout=60_000)
        for side in ("a", "b"):
            _assert_boxes(page, f"#plan-{side}-xy", f"#plan-{side}-xz", {"sofa", "table", "cloud"})
            assert set(page.locator(f"#plan-{side}-xy .changed-furniture").evaluate_all("nodes => nodes.map(n => n.parentElement.dataset.furniture)")) == {"sofa", "table"}
        assert page.locator('#plan-key [data-mark="changed-furniture"]').is_visible()
        assert page.locator('#plan-key [data-mark="changed-furniture"]').inner_text() == (
            "紫紅加粗邊線是實際位置或大小有變的家具（座位一搬，跟著走的家具也算）")
        assert "外框" not in page.locator("#plan-key").inner_text()
        page.locator("#plan-key").locator("xpath=..").screenshot(path=str(tmp_path / "compare.png"))
        page.evaluate("() => {document.querySelectorAll('[data-furniture]').forEach(node => {if(node.dataset.furniture !== 'cloud') node.remove();}); drawPlanKey();}")
        assert page.locator('#plan-key [data-mark="furniture"]').is_hidden()
        assert page.locator('#plan-key [data-mark="cloud"]').is_visible()
        _assert_quiet(watched)


def test_input_undefined_cabinet_note_keeps_other_cabinet(browser: Browser, tmp_path: Path) -> None:
    content = listening_document()
    content.pop("furniture")
    content["speakers"] = {"left": {"x": 3.2, "y": 1.9, "z": 0.5},
                           "right": {"x": 1.0, "y": 2.5, "z": 1.2}}
    scheme = Scheme.model_validate(content)
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "listen.json").write_text(scheme.model_dump_json())
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        open_scheme(page, "listen")
        page.wait_for_selector('#plan-xy [data-cabinet="right"]')
        for selector in ("#plan-xy", "#plan-xz"):
            assert page.locator(f"{selector} [data-cabinet]").evaluate_all(
                "nodes => nodes.map(n => n.dataset.cabinet)") == ["right"]
        assert "左聲道喇叭箱體沒畫：喇叭跟主位在同一個水平位置，定不出朝向" in reveal(page, "#plan-legend").inner_text()
        page.locator("#plan-drawings").locator("xpath=..").screenshot(path=str(tmp_path / "undefined-cabinet.png"))
        _assert_quiet(watched)


def _blocked_line_meters(page: Page) -> dict[str, list[list[float]]]:
    return cast(dict[str, list[list[float]]], page.locator("#plan-xz").evaluate(r"""svg => {
      const room = svg.querySelector('rect'), scale = Number(room.getAttribute('width')) / 8;
      return Object.fromEntries([...svg.querySelectorAll('path.blocked-direct')].map(path => {
        const values = path.getAttribute('d').match(/[-+]?\d*\.?\d+(?:e[-+]?\d+)?/gi).map(Number);
        return [path.dataset.receiver, [[values[0], values[1]], [values[2], values[3]]].map(([x,z]) =>
          [(x - Number(room.getAttribute('x'))) / scale,
           (Number(room.getAttribute('y')) + Number(room.getAttribute('height')) - z) / scale])];
      }));
    }"""))


def test_input_outside_and_blocked_furniture_remains_visible(browser: Browser, tmp_path: Path) -> None:
    """出界家具與擋直達的家具都照畫；擋住的每一對喇叭→座位各一條紅線（#972 併入
    test_gui_furniture_input_browser 的直達路徑題：同一份方案再加一片天雲，天雲不擋、照原色）。"""
    content = _validation_document("both") | {"scheme_id": "mix"}
    # 一件在 x 負側完全出界，另一件擋直達；再加一片不擋路的天雲。
    content["furniture"] = [*cast(list[dict[str, object]], content["furniture"]),
        relative_item(placement={"forward_m": 1, "left_m": 4, "bottom_height_m": 0, "yaw_deg": 0}), cloud_item()]
    scheme = Scheme.model_validate(content)
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "mix.json").write_text(scheme.model_dump_json())
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        open_scheme(page, "mix")
        page.wait_for_selector('#plan-xy [data-furniture="seat"]')
        recheck(page)
        page.wait_for_function("document.getElementById('messages').textContent.includes('超出房間')")
        page.wait_for_function("document.getElementById('messages').textContent.includes('直達路徑被家具')")
        messages = page.locator("#messages").inner_text()
        # 網頁只重寫顯示：照送出去那份方案的家具順序點名第幾件，驗證原句仍留在技術明細。
        # 加了天雲之後沙發不再是方案檔裡的第 2 件（#972 合併時實測頁面寫第 3 件）；件序從頁面自己收集送出的那份算。
        sent = [item["furniture_id"] for item in page.evaluate("collect().furniture")]
        assert f"第 {sent.index('seat') + 1} 件家具（沙發，seat）：超出房間接觸界線" in messages
        # 直達問題逐對一行、照伺服器順序；不說成「沒有聲音」。
        assert [line for line in messages.splitlines() if "直達路徑" in line] == [
            "左聲道喇叭 → 主位：不符合擺位要求：直達路徑被家具 desk 擋住",
            "左聲道喇叭 → 座位 side：不符合擺位要求：直達路徑被家具 desk 擋住",
        ]
        assert "沒有聲音" not in messages
        for selector in ("#plan-xy", "#plan-xz"):
            svg = reveal(page, selector)
            assert svg.locator('[data-furniture="desk"] .blocked-furniture').is_visible()
            assert svg.locator('[data-furniture="desk"] .blocked-furniture').get_attribute("stroke") == "#c62828"
            assert svg.locator('[data-furniture="seat"] .blocked-furniture').all() == []
            assert {(node.get_attribute("data-speaker"), node.get_attribute("data-receiver"))
                    for node in svg.locator("path.blocked-direct").all()} == {("left", "main"), ("left", "side")}
            assert {node.get_attribute("stroke") for node in svg.locator("path.blocked-direct").all()} == {"#c62828"}
            assert svg.locator('[data-furniture="cloud"] .blocked-furniture').all() == []
            assert svg.locator('[data-furniture="cloud"] polygon').get_attribute("stroke") == "#697e6a"
            assert svg.evaluate("svg => [...svg.querySelectorAll('polygon')].every(p => [...p.points].every(q => q.x > 0 && q.y > 0 && q.x < svg.viewBox.baseVal.width && q.y < svg.viewBox.baseVal.height))")
            svg.locator('[data-furniture="seat"] polygon').click()
            assert "沙發（seat）" in page.locator("#plan-detail").inner_text()
        page.locator('#plan-xz [data-furniture="seat"]').evaluate("node => node.blur()")
        # 側面 x–z 的兩條線端點皆 z=1.2；y=5→3 不能當高度。
        lines = _blocked_line_meters(page)
        assert lines.keys() == {"main", "side"}
        expected_lines: dict[str, list[tuple[float, float]]] = {
            "main": [(2, 1.2), (3, 1.2)], "side": [(2, 1.2), (3.1, 1.2)]}
        for receiver, expected in expected_lines.items():
            for actual, point in zip(lines[receiver], expected, strict=True):
                assert actual == pytest.approx(point)
        # 平面圖驗證照設計拒收為 422；只准這一種網路錯，頁面程式不能拋例外。
        assert not watched.page_errors
        assert all("422" in error for error in watched.console_errors), watched.console_errors
        page.locator("#check-state").screenshot(path=str(tmp_path / "outside-blocked-messages.png"))  # 平面圖問題寫在底列那一行，訊息列不再顯示第二次（#1264 IA01c 第三刀）
        page.locator("#plan-drawings").locator("xpath=..").screenshot(path=str(tmp_path / "outside-blocked-plan.png"))


def test_search_best_draws_boxes_and_does_not_reload_unchanged_winner(
    browser: Browser, tmp_path: Path, furnished_results: tuple[SchemeResult, SchemeResult],
) -> None:
    result, _ = furnished_results
    store = best_store(tmp_path, result, "baseline")
    with _serve(tmp_path) as url, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.goto(f"{url}/searches/{store.search_id}", wait_until="networkidle", timeout=90_000)
        expect(page.locator("#best-plan-xy [data-furniture]").first).to_be_visible(timeout=60_000)
        expect(page.locator("#best-plan-xz [data-furniture]").first).to_be_visible(timeout=60_000)
        _assert_boxes(page, "#best-plan-xy", "#best-plan-xz", {"sofa", "table", "cloud"})
        requests: list[str] = []
        page.on("request", lambda request: requests.append(request.url) if "/best?" in request.url else None)
        page.wait_for_timeout(5500)
        assert requests == []
        page.locator("#best-plan").screenshot(path=str(tmp_path / "search.png"))
        _assert_quiet(watched)
