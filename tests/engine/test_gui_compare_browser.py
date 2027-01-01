"""比較頁畫面與伺服器資料的一致性。"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Locator, Page, Response, Route, expect

from aosr.gui.compare_view import CATEGORY_HEADINGS, CompareView, OverlayPair, OverlaySeries
from aosr.reporting.compare import comparison_problems
from aosr.scoring.contract import QualityCategory
from aosr.reporting.result import SchemeResult, save_result
from tests.engine._finish_page_case import wait_held
from tests.engine._gui_best_cases import renamed
from tests.engine._gui_cache import gui_load_result_memo, gui_startup_identity_memo
from tests.engine._input_page_steps import open_results
from tests.engine.test_gui_browser import (
    _assert_quiet, _assert_text_is_formatted, _open, _serve, browser)
from tests.engine.test_gui_compare_routes import _files
from tests.engine.test_gui_compare_view import moved_primary_result, shorter_room_result
from tests.engine.test_scheme_pipeline import shared_control_result

A_ID = "b" * 32
B_ID = "c" * 32


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[SchemeResult, SchemeResult]:
    return (shared_control_result(tmp_path_factory, worker_id, "wall-1"),
            shared_control_result(tmp_path_factory, worker_id, "wall-2"))


def _has_lines(page: Page, selector: str = "#chart") -> None:
    page.wait_for_function("""selector => {
      const canvas = document.querySelector(`${selector} canvas`);
      if (!canvas) return false;
      const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
      for (let i = 0; i < data.length; i += 4) {
        const high = Math.max(data[i], data[i + 1], data[i + 2]);
        const low = Math.min(data[i], data[i + 1], data[i + 2]);
        if (data[i + 3] > 0 && high - low > 60) return true;
      }
      return false;
    }""", arg=selector, timeout=10_000)


def _legend(page: Page) -> set[str]:
    # 圖例整列都讀、不跳第一格：比較頁的圖例只列兩條線，uPlot 預設的英文「Value」那格若又冒出來就紅。
    return {item.strip() for item in page.locator("#chart .u-legend .u-series").all_inner_texts()}


def _drawn_series(page: Page) -> list[list[object]]:
    # 名字、縱軸刻度、虛線三者綁在同一條線上：A 實線、B 虛線，兩條共用同一把 y 刻度（不准給 B 一把自己的尺）。
    return cast(list[list[object]], page.evaluate(
        "() => plot.series.slice(1).map((s) => [s.label, s.scale, (s.dash || []).length > 0])"))


def _pressed(page: Page, group: str) -> dict[str, str | None]:
    """聲道或位置那一組按鈕（group 是 channel 或 position）：按鈕字對到有沒有按下。"""
    return {button.inner_text(): button.get_attribute("aria-pressed")
            for button in page.locator(f"#{group}-buttons button").all()}


def _names(data: CompareView) -> tuple[dict[str, str], dict[str, str]]:
    return ({item.key: item.label for item in data.overlay.channels},
            {item.key: item.label for item in data.overlay.positions})


def _choose(page: Page, data: CompareView, chosen: OverlayPair) -> None:
    """用聲道切換與位置按鈕挑一對：先按聲道再按位置。按名字要 exact，不然「主位」會按到「主位前方」。"""
    channels, positions = _names(data)
    page.locator("#channel-buttons").get_by_role("button", name=channels[chosen.channel], exact=True).click()
    page.locator("#position-buttons").get_by_role("button", name=positions[chosen.position], exact=True).click()


def _assert_pressed(page: Page, data: CompareView, chosen: OverlayPair) -> None:
    """選到的那一對：它的聲道、位置按下，同組其他都沒按下。"""
    channels, positions = _names(data)
    assert _pressed(page, "channel") == {label: str(key == chosen.channel).lower()
                                         for key, label in channels.items()}
    assert _pressed(page, "position") == {label: str(key == chosen.position).lower()
                                          for key, label in positions.items()}


def _data(page: Page, base: str, response: Response | None = None) -> CompareView:
    # 一般題讀頁面實收資料；有 page.route 改寫的題不傳 response，仍獨立抓伺服器原資料。
    data_response = response if response is not None else page.request.get(f"{base}/api/compare/{A_ID}/{B_ID}")
    assert data_response.ok
    data = data_response.json()
    # 兩份平面圖與共用比例是網頁層另外附的兩格，不在比較資料模型裡；驗模型前先拿掉。
    data.pop("plans", None)
    data.pop("plan_scale_room", None)
    data.pop("outdated_schemes", None)
    # 資料端點省略可空的代價與評估器版本；測試讀回模型時補回空格，不改顯示欄位。
    for row in data["categories"]:
        for side in ("a", "b"):
            row[side].setdefault("cost", None)
            row[side].setdefault("evaluator_version", None)
    return CompareView.model_validate(data)


def test_compare_plans_side_by_side_on_one_scale(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult],
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    shorter = shorter_room_result(tmp_path_factory, worker_id)
    # 兩種順序都開：大房在 A 或在 B，只拿某一邊的房間當比例的寫法總有一種對不上。
    # 同一台伺服器存兩份，網址對調就是另一種順序（#972：不再為第二種順序另起一台伺服器）。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, shorter, B_ID)
        for a_result, b_result, first, second in ((pair[0], shorter, A_ID, B_ID), (shorter, pair[0], B_ID, A_ID)):
            with _open(browser, f"{base}/compare/{first}/{second}") as watched:
                page = watched.page
                page.locator("#plan-a-xy g[data-keys]").first.wait_for()
                for side in ("a", "b"):
                    for plane in ("xy", "xz"):
                        assert page.locator(f"#plan-{side}-{plane} g[data-keys]").count() > 0
                rooms = [result.scheme.scene.room_m for result in (a_result, b_result)]
                for plane, width_axis, height_axis in (("xy", "Ly", "Lx"), ("xz", "Lx", "Lz")):
                    # 兩張圖都核對房間的比例。前牆 x0 朝上時，平面寬是房間 y、深是房間 x。
                    width_texts = [page.locator(f"#plan-{side}-{plane} rect").first.get_attribute("width")
                                   for side in ("a", "b")]
                    assert all(value is not None for value in width_texts)
                    widths = [float(value) for value in width_texts if value is not None]
                    room_widths = [getattr(room, width_axis) for room in rooms]
                    assert math.isclose(widths[0] / widths[1], room_widths[0] / room_widths[1], rel_tol=1e-6)
                    largest = max(room_widths), max(getattr(room, height_axis) for room in rooms)
                    scale = min(520 / largest[0], 320 / largest[1])
                    assert math.isclose(max(widths), largest[0] * scale, rel_tol=1e-6)
                _assert_quiet(watched)


def test_opening_home_results_and_compare_pages_starts_no_calculation(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """網頁程式一載入就自己送請求：打開首頁、兩份結果頁、比較頁，以及會掛出重算按鈕的兩張頁
    （舊格式結果被拒收、兩份物理身分不同不能比），等網路靜下來，計算資料夾不准多一筆。"""
    old_id, other_id = "d" * 32, "e" * 32
    script = tmp_path / "must-not-run.py"
    script.write_text("raise SystemExit(9)\n")
    with _serve(tmp_path, (sys.executable, str(script))) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        # 拒收頁要帶得出有效方案，重算按鈕才真的起得了計算；只改格式版本讓它被當舊格式拒收。
        document = json.loads(pair[1].model_dump_json())
        document["schema_version"] = "aosr.scheme_result.v2"
        (tmp_path / "results" / f"{old_id}.json").write_text(json.dumps(document))
        other = pair[1].model_copy(update={"physics_identity": "phys-v1:" + "2" * 64})
        save_result(other, tmp_path / "results" / f"{other_id}.json")
        before = sorted(path.name for path in (tmp_path / "runs").iterdir())
        for url in ("/", f"/results/{A_ID}", f"/results/{B_ID}", f"/compare/{A_ID}/{B_ID}"):
            with _open(browser, base + url) as watched:
                # 首頁沒有拒收區塊；locator 找不到東西時 is_visible 回假，一起涵蓋。
                assert not watched.page.locator("#rejection").is_visible(), url
                _assert_quiet(watched)
        for url in (f"/results/{old_id}", f"/compare/{A_ID}/{other_id}"):
            with _open(browser, base + url) as watched:
                # 伺服器回 409，瀏覽器會記一條載入失敗；這兩頁本來就該顯示拒收，不查瀏覽器錯誤訊息。
                assert watched.page.locator("#rejection").is_visible(), url
                assert watched.page_errors == [], url
        assert sorted(path.name for path in (tmp_path / "runs").iterdir()) == before


def test_changed_points_are_ringed(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult],
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    moved = moved_primary_result(tmp_path_factory, worker_id)
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, moved, B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            page.locator("#plan-a-xy g[data-keys]").first.wait_for()
            data = page.request.get(f"{base}/api/compare/{A_ID}/{B_ID}").json()
            expected = set(data["changed_keys"])
            assert expected == {f"receiver:{pair[0].scheme.receiver_set.primary.receiver_id}"}
            for side in ("a", "b"):
                for plane in ("xy", "xz"):
                    groups = page.locator(f"#plan-{side}-{plane} g[data-keys]")
                    ringed = set(page.locator(f"#plan-{side}-{plane} circle.changed-ring").evaluate_all(
                        "nodes => nodes.flatMap(node => node.dataset.keys.split(' '))"))
                    assert ringed == expected
                    assert groups.count() > len(ringed)
            # 點清單各掛在自己那一欄：主位 z 兩邊不同，對調就對不上。
            for side in ("a", "b"):
                plan = data["plans"][side]
                assert page.locator(f"#plan-{side}-legend li").all_inner_texts() == [
                    f"{item['marker']}－{item['detail_text']}" for item in plan["speakers"] + plan["receivers"]]
            key = next(iter(expected))
            page.locator(f"#plan-a-xy g[data-keys~='{key}']").click()
            assert page.locator("#plan-a-detail").inner_text()
            _assert_quiet(watched)


def _selected(data: CompareView, keys: tuple[str, ...]) -> list[OverlaySeries]:
    return [next(item for item in data.overlay.series if item.key == key)
            for key in keys]


def _assert_summary_sentences(page: Page, data: CompareView) -> None:
    """摘要那幾句各在自己的位置：哪一份比較好、差多少、複核警戒與還不能定案；兩份都尚未評估的類收在「比較條件與計算紀錄」；
    三項設定核對都相同時只寫一句話，不畫三列「相同」的表。句子怎麼縮短在 test_gui_compare_view 逐句考。"""
    gap = re.fullmatch(r"([AB]) 比較好：總代價比 [AB] 低 (\S+)", data.table.verdict_text)
    assert gap is not None and gap[1].lower() == data.table.better
    assert page.locator("#table-verdict").inner_text() == f"{gap[1]} 的總代價低 {gap[2]}"
    assert "decided" in str(page.locator("#table-verdict").get_attribute("class"))
    review = page.locator("#table-review").inner_text()
    assert "不能當最終推薦" in data.table.review_text and review.startswith("兩份都待複核，暫不能定案。")
    alerted = {name for part in re.findall(r"[：在]([^：；）在]+)(?=[；）])", data.table.review_text) for name in part.split("、")}
    assert alerted and all(name in review for name in alerted)
    assert page.locator("#pending-text").inner_text() == data.pending_text
    # （考卷的兩份都是舊程式算的，下面另有幾句舊程式的說明；核對那一句是第一段。）
    assert data.fingerprints_text
    assert page.locator("#fingerprints p").first.inner_text() == data.fingerprints_text
    assert not page.locator("#fingerprints table").all()


def _assert_category_table(page: Page, data: CompareView) -> None:
    # 分項表跟摘要 CSV 同一套欄位；說明欄每一類都空著時不畫（CSV 照樣有）；「哪一份較好」照伺服器給的字。
    # #558 第二段 B：只有新類多詳情；其餘七類原格逐字不動，新增說明欄留空。
    assert {item.category for item in data.categories if item.note_text} == {QualityCategory.LOW_FREQUENCY_RESPONSE.value}
    assert page.locator("#categories th").all_inner_texts() == list(CATEGORY_HEADINGS)
    category_rows = [row.locator("td").all_inner_texts() for row in
                     page.locator("#categories tr").all()[1:]]
    assert category_rows == [[item.label, item.a.state_label, item.a.cost_text,
                              item.b.state_label, item.b.cost_text, item.better_text,
                              "低頻頻響詳情" if item.category == QualityCategory.LOW_FREQUENCY_RESPONSE.value else ""]
                             for item in data.categories]


def test_compare_page_draws_default_pair(tmp_path: Path, browser: Browser,
                                         pair: tuple[SchemeResult, SchemeResult]) -> None:
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            _has_lines(page)
            data = _data(page, base, watched.response)
            assert _legend(page) == {item.legend_text for item in
                                     _selected(data, data.overlay.default_keys)}
            a_line, b_line = _selected(data, data.overlay.default_keys)
            assert _drawn_series(page) == [[a_line.legend_text, "y", False], [b_line.legend_text, "y", True]]
            assert sorted(page.evaluate("() => Object.keys(plot.scales)")) == ["x", "y"]
            default = next(item for item in data.overlay.pairs
                           if (item.a_key, item.b_key) == data.overlay.default_keys)
            _assert_pressed(page, data, default)
            # 每一格字要掛在對的那一邊，不只是出現在頁面上。
            for side, identity, cost in (("a", data.a, data.table.a_cell), ("b", data.b, data.table.b_cell)):
                row = page.locator(f"#table-{side}")
                assert re.split(r"\s*\n\s*", row.inner_text()) == [side.upper(), identity.scheme_id, cost]
                assert cost in getattr(data.table, f"{side}_text")
                # 名字就是那一份的結果頁。
                expect(row.locator("a")).to_have_attribute("href", f"/results/{A_ID if side == 'a' else B_ID}")
            # 哪天算的、算多久，加一句「物理：兩份相同」（伺服器判）與物理身分、程式提交代號，都收在摺起來的
            # 「比較條件與計算紀錄」，打開才看得到；頁面上排不露出看不懂的碼。
            technical = page.locator("#conditions")
            assert technical.evaluate("el => el.open") is False and technical.locator(":scope > summary").inner_text() == "比較條件與計算紀錄"
            assert not re.search(r"[0-9a-f]{7,}", "\n".join(page.locator("#compare-top, #server-notice, #run-notices").all_inner_texts()))
            for side, identity in (("a", data.a), ("b", data.b)):
                assert (page.locator(f"#identity-{side}").text_content() or "").split() == [
                    side.upper(), f"{identity.scheme_id}，{identity.run_date}", "計算，耗時", *f"{identity.total_text}。".split()]
            assert page.locator("#version-text").text_content() == data.version_text == "兩份相同"
            codes = technical.text_content() or ""
            assert all(code in codes for code in (data.a.fingerprint_text, data.b.fingerprint_text,
                                                  data.a.engine_text, data.b.engine_text))
            # 碼的名字跟結果頁、方案輸入頁同一套：物理身分前 12 碼、程式提交代號。
            assert f"物理身分前 12 碼 {data.a.fingerprint_text}、程式提交代號 {data.a.engine_text}" in codes
            technical.locator(":scope > summary").click()
            assert data.a.fingerprint_text in page.locator("#compare-top").inner_text()
            # 回去的路只在頂列一處：舊書籤沒帶房間，照 A 那一份的方案認；「‹ 04 結果」帶著這兩份，右半寫現在在哪一頁。
            room, back = data.a.scheme_id, page.locator(".app-steps .app-back")
            expect(back).to_have_text("‹ 04 結果")
            expect(back).to_have_attribute("href", f"/?scheme={room}&step=04&a={A_ID}&b={B_ID}")
            expect(page.locator(".app-steps .app-under")).to_have_text("兩份方案比較")
            # 01～03 按下去的那一刻才帶上這一間（app_shell.js 的 withScheme）：攔住換頁，只看它改成哪一個網址。
            assert page.evaluate("""() => { const link = document.querySelectorAll(".app-steps a")[2];
                link.addEventListener("click", event => event.preventDefault(), {once: true}); link.click(); return link.getAttribute("href"); }""") == f"/?step=03&scheme={room}"
            expect(page.locator("main").get_by_role("link", name=re.compile("回 0"))).to_have_count(0)
            page.get_by_text("改動的原始參數（逐層）", exact=True).click()  # 完整那張表收在這裡（#2263）
            assert [row.locator("td").all_inner_texts() for row in page.locator("#changes tr").all()[1:]] == [
                [change.label, change.a_text, change.b_text] for change in data.changes]
            text = page.locator("body").inner_text()
            assert "只能比高低，不能判定合格" in text and "不代表合格或不合格" in data.table.calibration_text
            _assert_summary_sentences(page, data)
            assert all(value in text for change in data.changes
                       for value in (change.label, change.a_text, change.b_text))
            _assert_category_table(page, data)
            # 比較好的那一邊（伺服器判）加上標記：總代價框與分項表那一格代價。
            assert {side for side in ("a", "b")
                    if "better" in str(page.locator(f"#table-{side}").get_attribute("class"))} == (
                {data.table.better} & {"a", "b"})
            marked = [[index for index, cell in enumerate(row.locator("td").all())
                       if "better" in str(cell.get_attribute("class"))]
                      for row in page.locator("#categories tr").all()[1:]]
            assert marked == [[{"a": 2, "b": 4}[item.better]] if item.better in {"a", "b"} else []
                              for item in data.categories]
            _assert_text_is_formatted(page)
            _assert_quiet(watched)


def test_compare_plot_data_equals_server_levels(tmp_path: Path, browser: Browser,
                                                pair: tuple[SchemeResult, SchemeResult]) -> None:
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            _has_lines(page)
            data = _data(page, base, watched.response)
            drawn = page.evaluate("() => plot.data")
            expected = _selected(data, data.overlay.default_keys)
            assert drawn[0] == list(data.overlay.frequency_hz)
            assert drawn[1:] == [list(item.levels_db) for item in expected]
            _assert_quiet(watched)


# 匯出前掛在頁面上：只記「沒掛進頁面的那張 canvas」（匯出用的）畫了哪些字、哪些線、貼了哪張圖。
EXPORT_RECORDER_JS = """() => {
  window.exportTexts = [];
  window.exportStrokes = [];
  window.exportImages = [];
  const getContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(...args) {
    const context = getContext.apply(this, args);
    if (!this.isConnected) { context.exportCanvas = true; window.exportCanvas = this; }
    return context;
  };
  const original = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function(text, x, y, ...rest) {
    if (this.exportCanvas) window.exportTexts.push({text: String(text), x, y, font: this.font,
      width: this.measureText(String(text)).width});
    return original.call(this, text, x, y, ...rest);
  };
  const stroke = CanvasRenderingContext2D.prototype.stroke;
  CanvasRenderingContext2D.prototype.stroke = function(...args) {
    if (this.exportCanvas) window.exportStrokes.push({
      color: this.strokeStyle, dash: this.getLineDash(), width: this.lineWidth});
    return stroke.apply(this, args);
  };
  const drawImage = CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage = function(image, ...rest) {
    if (this.exportCanvas) window.exportImages.push({
      chart: image === document.querySelector('#chart canvas'), dx: rest[0], dy: rest[1],
      height: this.canvas.height});
    return drawImage.call(this, image, ...rest);
  };
}"""


def _assert_export_texts(texts: list[dict[str, object]], data: CompareView, selected_pair: OverlayPair,
                         *, top: float, bottom: float, width: int, height: int, scale: float) -> None:
    """匯出圖上的字：照畫的順序接起來等於標題、A 圖例、B 圖例、但書（換行不掉字，字跟線同一個順序）；
    每一筆都在畫布內、字級跟著倍率；標題在曲線上方，圖例與但書在曲線下方。"""
    a_line, b_line = _selected(data, (selected_pair.a_key, selected_pair.b_key))
    title = f"A：{data.a.scheme_id}　B：{data.b.scheme_id}　{selected_pair.label}"
    assert "".join(str(item["text"]) for item in texts) == (
        title + a_line.legend_text + b_line.legend_text + data.level_note)
    for item in texts:
        x, y, measured = (float(cast(float, item[key])) for key in ("x", "y", "width"))
        assert 0 <= x and x + measured <= width, item
        size = float(str(item["font"]).split("px")[0])
        assert size >= 9 * scale, item
        # 上下也要在畫布內：基線加字腳（約四分之一字級）不超過圖片底部；區塊高度是另一段算的，最容易對不上。
        assert y + size * 0.25 <= height, item
    title_count = 0
    joined = ""
    for item in texts:
        if joined == title:
            break
        joined += str(item["text"])
        title_count += 1
    assert all(float(cast(float, item["y"])) < top for item in texts[:title_count])
    assert all(float(cast(float, item["y"])) > bottom for item in texts[title_count:])


# 匯出圖上曲線那一段有沒有曲線顏色（照 LINES_DRAWN 的判法：紅綠藍最大減最小超過 60）。
EXPORT_HAS_CURVE_JS = """([top, bottom]) => {
  const canvas = window.exportCanvas;
  const data = canvas.getContext("2d").getImageData(0, top, canvas.width, bottom - top).data;
  for (let i = 0; i < data.length; i += 4) {
    if (Math.max(data[i], data[i + 1], data[i + 2]) - Math.min(data[i], data[i + 1], data[i + 2]) > 60) return true;
  }
  return false;
}"""


@pytest.mark.parametrize(("device_scale_factor", "viewport_width"), [(1, 1400), (2, 1400), (2, 390)])
def test_png_export_is_png_with_legend_strip(tmp_path: Path, browser: Browser,
                                             pair: tuple[SchemeResult, SchemeResult],
                                             device_scale_factor: float, viewport_width: int) -> None:
    # 一般螢幕、兩倍倍率、兩倍倍率的窄畫面各考一次：字與位置跟著倍率放大、放不下就換行不切掉，
    # 線寬跟圖上一樣，虛線照 uPlot 不乘倍率。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", device_scale_factor,
                   viewport_width, response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            data = _data(page, base, watched.response)
            selected_pair = data.overlay.pairs[-1]
            _choose(page, data, selected_pair)
            _has_lines(page)
            source_width, source_height = page.evaluate("""() => {
              const canvas = document.querySelector('#chart canvas');
              return [canvas.width, canvas.height];
            }""")
            page.evaluate(EXPORT_RECORDER_JS)
            with page.expect_download() as event:
                page.get_by_role("button", name="下載曲線圖片（PNG）").click()
            download = event.value
            which = "-".join(selected_pair.a_key.split(":")[1:])
            assert download.suggested_filename == f"compare-{A_ID[:8]}-{B_ID[:8]}-{which}.png"
            content = download.path().read_bytes()
            assert content[:8] == b"\x89PNG\r\n\x1a\n"
            width, height = struct.unpack(">II", content[16:24])
            assert width == source_width
            assert height > source_height
            # 曲線真的貼上去：來源就是圖上那張 canvas，貼在標題下方、圖例上方。
            images = page.evaluate("() => window.exportImages")
            assert [image["chart"] for image in images] == [True]
            assert images[0]["dx"] == 0
            assert 0 < images[0]["dy"] < height - source_height
            assert page.evaluate(EXPORT_HAS_CURVE_JS, [images[0]["dy"], images[0]["dy"] + source_height])
            _assert_export_texts(page.evaluate("() => window.exportTexts"), data, selected_pair,
                                 top=images[0]["dy"], bottom=images[0]["dy"] + source_height,
                                 width=width, height=height, scale=device_scale_factor)
            # 圖例顏色、線型、線寬跟圖上兩條線一樣（uPlot 畫完後 stroke 是函式，要呼叫；線寬乘倍率，虛線不乘）。
            assert page.evaluate("""() => window.exportStrokes.map((line) => [
              line.color, line.dash, line.width])""") == page.evaluate("""() =>
              plot.series.slice(1).map((line, index) => [line.stroke(plot, index + 1),
                                                          line.dash || [], line.width * devicePixelRatio])""")
            _assert_quiet(watched)


def test_export_links_point_to_both_csv(tmp_path: Path, browser: Browser,
                                        pair: tuple[SchemeResult, SchemeResult]) -> None:
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            page.get_by_role("link", name="下載頻響資料（CSV）").wait_for()
            # 連結字對網址逐條比：兩條互換也要抓得到。
            links = {link.inner_text(): link.get_attribute("href")
                     for link in page.locator("#compare-exports a").all()}
            assert links == {"下載頻響資料（CSV）": f"/api/compare/{A_ID}/{B_ID}/export/curves",
                             "下載摘要與分項（CSV）": f"/api/compare/{A_ID}/{B_ID}/export/summary"}
            assert page.locator("#level-note").inner_text() == _data(page, base, watched.response).level_note
            _assert_quiet(watched)


def test_switching_pair_changes_both_lines(tmp_path: Path, browser: Browser,
                                           pair: tuple[SchemeResult, SchemeResult]) -> None:
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            data = _data(page, base, watched.response)
            second = data.overlay.pairs[1]
            _choose(page, data, second)
            _has_lines(page)
            assert _legend(page) == {item.legend_text for item in
                                     _selected(data, (second.a_key, second.b_key))}
            a_line, b_line = _selected(data, (second.a_key, second.b_key))
            assert _drawn_series(page) == [[a_line.legend_text, "y", False], [b_line.legend_text, "y", True]]
            _assert_pressed(page, data, second)
            assert page.evaluate("() => plot.data")[1:] == [list(item.levels_db) for item in
                _selected(data, (second.a_key, second.b_key))]
            _assert_quiet(watched)


def test_every_pair_is_reachable_by_channel_and_position(tmp_path: Path, browser: Browser,
                                                         pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 聲道切換加位置按鈕取代一整排配對按鈕：每一對都挑得到，A、B 兩條線一起換，按鈕寫顯示名。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            _has_lines(page)
            data = _data(page, base, watched.response)
            channels, positions = _names(data)
            assert set(_pressed(page, "channel")) == set(channels.values())
            assert set(_pressed(page, "position")) == set(positions.values())
            assert not page.locator("#pair-buttons").all()
            for chosen in reversed(data.overlay.pairs):
                _choose(page, data, chosen)
                a_line, b_line = _selected(data, (chosen.a_key, chosen.b_key))
                assert _drawn_series(page) == [[a_line.legend_text, "y", False],
                                               [b_line.legend_text, "y", True]]
                assert page.evaluate("() => plot.data")[1:] == [list(a_line.levels_db),
                                                                list(b_line.levels_db)]
                _assert_pressed(page, data, chosen)
            _assert_quiet(watched)


def test_missing_combination_is_disabled_and_channel_switch_keeps_a_pair(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 某個聲道在某個位置沒有兩份都有的線：那個位置按鈕在那個聲道下不能按；換到那個聲道時退回它有的那一對。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            data = _data(page, base)
            dropped = next(item for item in data.overlay.pairs
                           if item.channel == "right" and item.position != "primary")

            def fewer_pairs(route: Route) -> None:
                body = route.fetch().json()
                body["overlay"]["pairs"] = [item for item in body["overlay"]["pairs"]
                                            if (item["channel"], item["position"]) !=
                                            (dropped.channel, dropped.position)]
                route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
            page.route(f"**/api/compare/{A_ID}/{B_ID}", fewer_pairs)
            page.reload(wait_until="networkidle")
            _has_lines(page)
            channels, positions = _names(data)
            left_there = next(item for item in data.overlay.pairs
                              if item.channel == "left" and item.position == dropped.position)
            _choose(page, data, left_there)
            page.locator("#channel-buttons").get_by_role(
                "button", name=channels["right"], exact=True).click()
            fallback = next(item for item in data.overlay.pairs
                            if item.channel == "right" and item != dropped)
            _assert_pressed(page, data, fallback)
            assert page.locator("#position-buttons").get_by_role(
                "button", name=positions[dropped.position], exact=True).is_disabled()
            assert _legend(page) == {item.legend_text for item in
                                     _selected(data, (fallback.a_key, fallback.b_key))}
            _assert_quiet(watched)


def test_channel_switch_keeps_the_position(tmp_path: Path, browser: Browser,
                                          pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 換聲道時位置不動：看著「左聲道・主位前方」按右聲道，要換成「右聲道・主位前方」，不是跳回那個聲道的第一對。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            _has_lines(page)
            data = _data(page, base, watched.response)
            channels, _ = _names(data)
            first = {channel: next(item for item in data.overlay.pairs if item.channel == channel)
                     for channel in channels}
            # 挑一個兩個聲道都有、而且不是任一聲道第一對的位置：退回第一對的寫法就分得出來。
            position = next(key for key in (item.position for item in data.overlay.pairs)
                            if all(any(item.channel == channel and item.position == key
                                       for item in data.overlay.pairs) for channel in channels)
                            and key not in {item.position for item in first.values()})
            by_channel = {channel: next(item for item in data.overlay.pairs
                                        if item.channel == channel and item.position == position)
                          for channel in channels}
            for start, target in (("left", "right"), ("right", "left")):
                _choose(page, data, by_channel[start])
                page.locator("#channel-buttons").get_by_role(
                    "button", name=channels[target], exact=True).click()
                chosen = by_channel[target]
                _assert_pressed(page, data, chosen)
                assert _legend(page) == {item.legend_text for item in
                                         _selected(data, (chosen.a_key, chosen.b_key))}
            _assert_quiet(watched)


def test_split_tables_show_same_status_and_mark_categories(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult],
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    # 只改主位高度 → 不同表：兩邊狀態一樣、分項表標出身分不同的那幾類，畫面不暗示哪一份壞了或比較好。
    moved = moved_primary_result(tmp_path_factory, worker_id)
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, moved, B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            _has_lines(page)
            data = _data(page, base, watched.response)
            assert not data.table.same_table
            assert data.table.a_cell == data.table.b_cell
            assert [page.locator(f"#table-{side} strong").inner_text() for side in "ab"] == [data.table.a_cell] * 2
            marked = [row.locator("td").all_inner_texts()[0] for row in page.locator("#categories tr").all()[1:]
                      if "評分條件不同，這一類代價不能直接比" in row.inner_text()]
            assert set(marked) == {item.label for item in data.categories if item.comparison_text}
            assert marked
            assert data.table.reason_text in page.locator("body").inner_text()
            # 不同表不判哪一份比較好：標題照實說不能比、用一般字；複核那句不出現，兩個總代價都不加標記。
            assert page.locator("#table-verdict").inner_text() == "這兩份不能直接比總代價"
            assert "decided" not in str(page.locator("#table-verdict").get_attribute("class"))
            assert page.locator("#table-review").is_hidden()
            assert not page.locator("#totals .better").all()
            # 有說明的類：分項表畫說明欄（跟 CSV 同一套欄位）。
            assert page.locator("#categories th").all_inner_texts() == list(CATEGORY_HEADINGS)
            # 設定核對有不同：畫表，每一格寫白話（不同時說哪一類改了），不印雜湊。收著的先打開再看。
            assert not re.search(r"[0-9a-f]{7}", page.locator("#compare-top").inner_text())
            page.locator("#conditions > summary").click()
            assert [row.locator("td").all_inner_texts() for row in page.locator("#fingerprints tr").all()[1:]] == [
                [item.label, item.text] for item in data.fingerprints]
            _assert_quiet(watched)


def test_problems_show_reasons_and_outdated_side_rerun(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult],
        monkeypatch: pytest.MonkeyPatch) -> None:
    """物理不同（A 舊）、方案代號重複、只有 B 物理舊三種拒收頁，同一台伺服器各存一組計算代號（#972 由三題合成；
    三種的斷言照原樣，只是不再各起一台伺服器）。"""
    monkeypatch.setattr("aosr.gui.app.calculation_fingerprint", lambda **kwargs:
                        pair[0].program_fingerprint)
    altered = pair[0].model_copy(update={"physics_identity": "phys-v1:" + "1" * 64})
    same_a, same_b, stale_b = "d" * 32, "e" * 32, "f" * 32
    with _serve(tmp_path) as base:
        _files(tmp_path, altered, A_ID)
        _files(tmp_path, pair[0], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            response = page.request.get(f"{base}/api/compare/{A_ID}/{B_ID}")
            assert response.status == 409
            assert any("物理身分" in reason for reason in response.json()["problems"])
            # 主畫面是 A、B 的白話；伺服器的原句（含雜湊）收在摺起來的技術細節裡。
            assert page.locator("#rejection-title").inner_text() == "這兩份不能直接比較"
            shown = page.locator("#reject-reason").inner_text()
            assert "A 和 B 的物理不同" in shown
            assert not re.search(r"[0-9a-f]{7,}|物理身分|第 1 份", shown)
            folded = page.locator("#reject-reason details.technical")
            assert folded.evaluate("el => el.open") is False
            assert all(reason in (folded.text_content() or "") for reason in response.json()["problems"])
            assert "A（wall-1）存下的物理結果跟現在不同，要再計算完整數據" in page.locator("#reject-reason").inner_text()
            assert "B（wall-1）存下的物理結果跟現在不同，要再計算完整數據" not in page.locator("#reject-reason").inner_text()
            assert not page.locator("#rerun-holder button").all()
            assert page.locator("#reject-reason").is_visible()
            assert watched.page_errors == []
            assert all("409" in error for error in watched.console_errors)
        # 方案代號重複：A、B 是同一份。
        _files(tmp_path, pair[0], same_a)
        _files(tmp_path, pair[0], same_b)
        with _open(browser, f"{base}/compare/{same_a}/{same_b}") as watched:
            page = watched.page
            page.locator("#rejection").wait_for(state="visible")
            assert "A 和 B 的方案代號相同" in page.locator("#reject-reason").inner_text()
            assert "候選代號重複" in (page.locator("#reject-reason details.technical").text_content() or "")
            assert not page.locator("#rerun-holder button").all()
        # 只有 B 物理舊：只給 B 的重算鈕。
        different = pair[1].model_copy(update={"physics_identity": "phys-v1:" + "1" * 64})
        _files(tmp_path, different, stale_b)
        with _open(browser, f"{base}/compare/{same_a}/{stale_b}") as watched:
            page = watched.page
            page.locator("#rejection").wait_for(state="visible")
            assert "B（wall-2）存下的物理結果跟現在不同，要再計算完整數據" in page.locator("#reject-reason").inner_text()
            assert page.get_by_role("button", name="用現在的程式計算 B 這一份的完整數據").is_visible()
            assert not page.get_by_role("button", name="用現在的程式計算 A 這一份的完整數據").all()


def test_successful_comparison_still_names_both_old_results(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult],
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aosr.gui.app.physics_identity", lambda **kwargs:
                        "phys-v1:" + "1" * 64)
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            page.locator("#content").wait_for(state="visible")
            # 要再算的那兩句不收進折疊，一開頁就看得到；兩份彼此能比的說明在「比較條件與計算紀錄」。
            notes = page.locator("#outdated-notes")
            expect(notes).to_be_visible()
            text = notes.inner_text()
            assert "A（wall-1）存下的物理結果跟現在不同，要再計算完整數據" in text
            assert "B（wall-2）存下的物理結果跟現在不同，要再計算完整數據" in text
            assert "兩份物理身分相同，彼此可以比較" in (page.locator("#compare-changes").text_content() or "")


def _rejected_side_offers_rerun(tmp_path: Path, browser: Browser, base: str,
                                pair: tuple[SchemeResult, SchemeResult]) -> None:
    """B 讀回被拒收：白話標題、技術細節摺起、重算鈕三次回覆各自的白話。"""
    _files(tmp_path, pair[0], A_ID)
    _files(tmp_path, pair[1], B_ID)
    path = next(path for path in (tmp_path / "results").iterdir() if path.stem == B_ID)
    document = json.loads(path.read_text())
    document["purpose_settings"]["fingerprint"] = "f" * 64
    path.write_text(json.dumps(document))
    with _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
        page = watched.page
        response = page.request.get(f"{base}/api/compare/{A_ID}/{B_ID}")
        assert response.status == 409
        # 主畫面一句白話說是哪一份、怎麼辦；伺服器的技術原因收在摺起來的技術細節。
        assert page.locator("#rejection-title").inner_text() == "B 那一份現在的程式讀不了"
        text = page.locator("#rejection").inner_text()
        assert "B 那份結果檔的內容跟現在的程式對不上" in text
        assert "讀回被拒收" not in text and response.json()["reason"] not in text
        assert response.json()["reason"] in (
            page.locator("#reject-reason details.technical").text_content() or "")
        requested: list[str] = []
        # 第一次按：結果檔在頁面開著時被移走（伺服器 404 只回計算代號）→ 印一句白話、不印代號，按鈕還能再按；
        # 第二次按：檔案讀不懂（伺服器回英文原因）→ 白話一句，英文收進摺起來的重算技術細節；第三次按：開始重算。
        english = "Expecting value: line 1 column 1 (char 0)"
        replies = [(404, json.dumps({"error": B_ID})), (400, json.dumps({"error": english})),
                   (200, '{"run_id":"started"}')]
        def capture(route: Route) -> None:
            requested.append(route.request.url)
            assert route.request.method == "POST"
            status, body = replies.pop(0)
            route.fulfill(status=status, content_type="application/json", body=body)
        page.route("**/api/results/*/rerun", capture)
        button = page.get_by_role("button", name="用現在的程式計算 B 這一份的完整數據")
        button.click()
        page.locator("#rerun-state").filter(has_text="計算沒有開始").wait_for()
        assert page.locator("#rerun-state").inner_text() == (
            "計算沒有開始：這份結果檔找不到（可能已被移走），請回方案輸入頁的結果清單重新選")
        assert button.is_enabled()
        button.click()
        page.locator("#rerun-state").filter(has_text="這份結果檔讀不了").wait_for()
        assert english not in page.locator("#rejection").inner_text()
        assert english in (page.locator("#rerun-detail details.technical").text_content() or "")
        assert button.is_enabled()
        button.click()
        page.locator("#rerun-state").filter(has_text="已開始計算完整數據").wait_for()
        assert not page.locator("#rerun-detail > *").all()
        rerun_url = f"{base}{response.json()['rerun_url']}"
        assert requested == [rerun_url, rerun_url, rerun_url]
        # 開始之後按鈕停用（不會重複開好幾份），不印計算代號，寫明算完去哪裡找。
        assert button.is_disabled()
        state = page.locator("#rerun-state").inner_text()
        assert "started" not in state and not re.search(r"[0-9a-f]{32}", state)
        assert "算完後回方案輸入頁，打開頂條「算過的結果與比較」" in state
        assert watched.page_errors == []
        assert all(any(code in error for code in ("409", "404", "400")) for error in watched.console_errors)


def _old_format_side_shows_plain_sentence_and_rerun(tmp_path: Path, browser: Browser, base: str,
                                                    pair: tuple[SchemeResult, SchemeResult], old_a: str,
                                                    old_b: str) -> None:
    """B 是舊格式：照伺服器白話、不貼欄位名、重算鈕寫明是 B。"""
    # 舊格式那一份：畫面寫伺服器給的白話（句首是哪一份），不貼欄位名 schema_version；重算按鈕寫明是哪一份。
    _files(tmp_path, pair[0], old_a)
    _files(tmp_path, pair[1], old_b)
    path = next(path for path in (tmp_path / "results").iterdir() if path.stem == old_b)
    document = json.loads(path.read_text())
    document["schema_version"] = "aosr.scheme_result.v2"
    path.write_text(json.dumps(document))
    with _open(browser, f"{base}/compare/{old_a}/{old_b}") as watched:
        page = watched.page
        response = page.request.get(f"{base}/api/compare/{old_a}/{old_b}")
        assert response.status == 409 and response.json()["reason_kind"] == "old_format"
        page.locator("#rejection").wait_for(state="visible")
        assert page.locator("#reject-reason").inner_text() == response.json()["reason_text"]
        assert page.locator("#rejection-title").inner_text() == "要先計算完整數據才能比較"
        assert "schema_version" not in page.locator("#rejection").inner_text()
        assert page.get_by_role("button", name="用現在的程式計算 B 這一份的完整數據").is_visible()
        assert watched.page_errors == []
        assert all("409" in error for error in watched.console_errors)


def _rejection_page_says_each_problem_in_plain_words(tmp_path: Path, browser: Browser, base: str,
                                                     pair: tuple[SchemeResult, SchemeResult], plain_a: str,
                                                     plain_b: str) -> None:
    """比較層的各種拒收理由：每種一句 A、B 的白話，原句摺進技術細節。"""
    # 不能直接比的原因拿比較層真的拒收理由餵頁面（同一個方案代號、用途不同、聲道設定不同、物理身分不同，
    # 再加一句頁面不認得的）：主畫面每種一句 A、B 的白話，不印英文欄名、雜湊、「第 1 份」與「物理身分」；
    # 原句收在摺起來的技術細節。
    scheme = pair[0].scheme
    altered = pair[0].model_copy(update={
        "scheme": scheme.model_copy(update={
            "purpose": "other_purpose",
            "channel_group": scheme.channel_group.model_copy(update={"feature_match_tolerance_hz": 99.0})}),
        "physics_identity": "phys-v1:" + "1" * 64})
    problems = [*comparison_problems((pair[0], altered)), "第 2 份 wall-1 的 some_field 不同：abcdef1／1234567"]
    rejection_body = {"problems": problems, "rerun_urls": {}, "outdated_sides": ["b"],
            "outdated_schemes": {"b": "wall-1"}}
    _files(tmp_path, pair[0], plain_a)
    _files(tmp_path, pair[1], plain_b)
    with _open(browser, f"{base}/compare/{plain_a}/{plain_b}", viewport_width=1440) as watched:
        page = watched.page
        page.route(f"**/api/compare/{plain_a}/{plain_b}", lambda route: route.fulfill(
            status=409, content_type="application/json", body=json.dumps(rejection_body)))
        page.reload(wait_until="networkidle")
        page.locator("#rejection").wait_for(state="visible")
        assert page.locator("#rejection-title").inner_text() == "這兩份不能直接比較"
        items = page.locator("#reject-reason > ul li").all_inner_texts()
        assert {item.split("；")[0].split("（")[0] for item in items} == {
            "A 和 B 的物理不同", "A 和 B 的方案代號相同", "A 和 B 的方案用途不同",
            "A 和 B 的聲道設定不同", "A 和 B 有一項固定設定對不上，不能直接比較"}
        shown = page.locator("#rejection").inner_text()
        assert "B（wall-1）存下的物理結果跟現在不同，要再計算完整數據" in shown
        assert not re.search(r"[0-9a-f]{7,}|[a-z]+_[a-z]+|物理身分|第 1 份|purpose|候選代號", shown)
        folded = page.locator("#reject-reason details.technical")
        assert folded.evaluate("el => el.open") is False
        assert all(problem in (folded.text_content() or "") for problem in problems)
        assert not page.locator("#rerun-holder button").all()
        assert watched.page_errors == []
        assert all("409" in error for error in watched.console_errors)


def test_rejected_side_offers_rerun_for_that_side(tmp_path: Path, browser: Browser,
                                                   pair: tuple[SchemeResult, SchemeResult]) -> None:
    """B 讀回被拒收、B 是舊格式、比較層的各種拒收理由三種拒收頁，同一台伺服器各存一組計算代號（#972 由三題合成；
    各段斷言照原樣，只是不再各起一台伺服器）。"""
    with _serve(tmp_path) as base:
        _rejected_side_offers_rerun(tmp_path, browser, base, pair)
        _old_format_side_shows_plain_sentence_and_rerun(tmp_path, browser, base, pair, "d" * 32, "e" * 32)
        _rejection_page_says_each_problem_in_plain_words(tmp_path, browser, base, pair, "1" * 32, "2" * 32)


def test_rerun_that_fails_the_check_prints_the_plain_problem_lines(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 重算被現在的檢查擋下（B 那份的方案裡地板阻抗是負的）：逐條印伺服器寫好的白話（表單上的中文欄名加說明），
    # 一條一行，不印英文路徑；開頭一句寫去哪裡改。按鈕不停用，改好之後還能再按。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        path = next(path for path in (tmp_path / "results").iterdir() if path.stem == B_ID)
        document = json.loads(path.read_text())
        document["scheme"]["scene"]["impedance_pa_s_per_m_by_wall"]["floor"] = -1.0
        path.write_text(json.dumps(document))
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440) as watched:
            page = watched.page
            button = page.get_by_role("button", name="用現在的程式計算 B 這一份的完整數據")
            with page.expect_response(f"**/api/results/{B_ID}/rerun") as answer:
                button.click()
            assert answer.value.status == 422
            problems = [item["text"] for item in answer.value.json()["problems"]]
            assert problems
            state = page.locator("#rerun-state")
            state.filter(has_text="過不了現在的檢查").wait_for()
            lines = state.inner_text().split("\n")
            assert lines == ["這份結果的方案過不了現在的檢查；請在方案輸入頁打開這個方案、"
                             "改好下面幾項，另存新名字再算：", *problems]
            assert any(line.startswith("地板阻抗：") for line in problems)
            assert not re.search(r"scene|impedance|[a-z]+_[a-z]+", state.inner_text())
            assert button.is_enabled()
            assert watched.page_errors == []
            assert all("409" in error or "422" in error for error in watched.console_errors)


# 平面圖上畫出來的記號長什麼樣（A 的平面圖）與說明裡的小圖長什麼樣：填色、線色、虛線、圓圈。
DRAWN_MARKS_JS = """() => {
  const svg = document.getElementById('plan-a-xy');
  const dot = (prefix) => svg.querySelector(`g[data-keys^="${prefix}"] circle:not(.changed-ring)`);
  const zone = [...svg.querySelectorAll('rect')].find((rect) => rect.getAttribute('stroke-dasharray'));
  const ring = svg.querySelector('.changed-ring');
  const line = svg.querySelector('line');
  return {speaker: dot('speaker:').getAttribute('fill'), seat: dot('receiver:').getAttribute('fill'),
          aim: line && line.getAttribute('stroke'), zone: zone && zone.getAttribute('stroke'),
          ring: ring && [ring.getAttribute('stroke'), ring.getAttribute('fill')]};
}"""
KEY_MARKS_JS = """() => {
  const mark = (name, selector, attribute) => document.querySelector(
    `#plan-key li[data-mark="${name}"] svg ${selector}`).getAttribute(attribute);
  return {speaker: mark('speaker', 'circle', 'fill'), seat: mark('seat', 'circle', 'fill'),
          aim: mark('aim', 'line', 'stroke'), zone: mark('zone', 'rect[stroke-dasharray]', 'stroke'),
          ring: [mark('ring', 'circle[fill="none"]', 'stroke'), 'none']};
}"""


def _shown_marks(page: Page) -> set[str]:
    return {str(item.get_attribute("data-mark")) for item in page.locator("#plan-key li").all()
            if item.is_visible()}


def test_plan_key_says_what_the_marks_on_the_plans_are(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult],
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    # 位置並排下面那段說明以前寫「有外框的那一格」：主位外面的虛線方框其實是聆聽區的範圍，改過的點是外面多一個圓圈。
    # 說明一個記號一行，前面的小圖跟圖上畫的同一個顏色、同一種線；圖上沒畫的記號（沒改動就沒有圓圈、
    # 全向聲源沒有指向線）不列。
    moved = moved_primary_result(tmp_path_factory, worker_id)
    with _serve(tmp_path / "moved") as base:
        _files(tmp_path / "moved", pair[0], A_ID)
        _files(tmp_path / "moved", moved, B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440) as watched:
            page = watched.page

            plans: dict[str, dict[str, list[dict[str, str]]]] = {}

            def aimed(route: Route) -> None:
                # 測試方案都是全向聲源（沒有指向線）；把兩份喇叭都改成對準主位，才畫得出指向線來比顏色。
                body = route.fetch().json()
                plans.update(body["plans"])
                for plan in body["plans"].values():
                    primary = next(item["point"] for item in plan["receivers"] if item["role"] == "primary")
                    for speaker in plan["speakers"]:
                        speaker["aim"] = primary
                route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
            page.route(f"**/api/compare/{A_ID}/{B_ID}", aimed)
            page.reload(wait_until="networkidle")
            page.locator("#plan-a-xy .changed-ring").first.wait_for()
            assert _data(page, base).changed_keys
            assert _shown_marks(page) == {"speaker", "aim", "seat", "zone", "ring"}
            assert page.evaluate(KEY_MARKS_JS) == page.evaluate(DRAWN_MARKS_JS)
            texts = {str(item.get_attribute("data-mark")): item.inner_text()
                     for item in page.locator("#plan-key li").all()}
            assert texts["zone"].startswith("虛線方框是聆聽區")
            assert texts["ring"].startswith("外面多套一個圓圈的點：兩份不一樣的喇叭或座位")
            section = page.locator("section").filter(has=page.locator("#plan-key")).inner_text()
            assert "外框" not in section
            # 沒有標字的藍點：說明寫是其他座位或有改到的周圍點；拿四張圖上真的畫出來、沒有字的點對伺服器給的座位角色。
            assert "沒有標字的是其他座位，或有改到的周圍點" in texts["seat"]
            roles = {item["key"]: item["role"] for plan in plans.values() for item in plan["receivers"]}
            changed = set(_data(page, base).changed_keys)
            unlabeled = cast(list[list[str]], page.evaluate(
                "() => [...document.querySelectorAll('.compare-drawings svg g[data-keys]')]"
                ".filter((g) => !g.querySelector('text')).map((g) => g.dataset.keys.split(' '))"))
            assert all(roles[key] == "other_seat" or (roles[key] == "surrounding" and key in changed)
                       for keys in unlabeled for key in keys)
            # 併成一點的例子寫條件，不寫成固定的事（L、R 的 x 座標和高度不一樣時側面圖不會併）。
            assert "L 和 R 的 x 座標和高度都一樣時，側面圖上會併成 L／R" in section
            _assert_quiet(watched)
    # 只改牆面材料：沒有改動的點就沒有圓圈；全向聲源沒有指向線。說明也不列這兩種。
    with _serve(tmp_path / "walls") as base:
        _files(tmp_path / "walls", pair[0], A_ID)
        _files(tmp_path / "walls", pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440) as watched:
            page = watched.page
            page.locator("#plan-a-xy g[data-keys]").first.wait_for()
            assert not page.locator(".compare-drawings svg .changed-ring, .compare-drawings svg line").all()
            assert _shown_marks(page) == {"speaker", "seat", "zone"}
            _assert_quiet(watched)


def test_page_that_cannot_load_prints_a_plain_sentence(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 讀不到（連不上伺服器、伺服器回的不是資料）：主畫面一句白話說怎麼辦，瀏覽器的英文錯誤收進技術細節。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440) as watched:
            page = watched.page
            for reply, sentence, raw in (
                    (lambda route: route.abort(), "連不上網頁伺服器；確認伺服器開著，再重新整理這一頁", "TypeError"),
                    (lambda route: route.fulfill(status=500, content_type="text/html", body="<html>內部錯誤</html>"),
                     "網頁伺服器的回應讀不懂（回應 500）；請重新整理這一頁", "SyntaxError")):
                page.unroute(f"**/api/compare/{A_ID}/{B_ID}")
                page.route(f"**/api/compare/{A_ID}/{B_ID}", reply)
                page.reload(wait_until="networkidle")
                page.locator("#rejection").wait_for(state="visible")
                assert page.locator("#rejection-title").inner_text() == "比較讀取失敗"
                assert page.locator("#reject-reason > p").all_inner_texts() == [sentence]
                assert raw not in page.locator("#rejection").inner_text()
                folded = page.locator("#reject-reason details.technical")
                assert folded.evaluate("el => el.open") is False
                assert raw in (folded.text_content() or "")
                assert page.locator("#loading").is_hidden()
            assert watched.page_errors == []


def test_home_page_picks_a_and_b_then_opens_compare(tmp_path: Path, browser: Browser,
                                                      pair: tuple[SchemeResult, SchemeResult]) -> None:
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/") as watched:
            page = watched.page
            open_results(page)
            rows = page.locator("#results-list tr")
            rows.filter(has_text="wall-1").get_by_role("checkbox").check()
            assert page.locator("#compare-go").get_attribute("aria-disabled") == "true"
            rows.filter(has_text="wall-2").get_by_role("checkbox").check()
            link = page.get_by_role("link", name="比較")
            assert link.get_attribute("href") == f"/compare/{A_ID}/{B_ID}?scheme={page.evaluate('openedId')}"
            link.click()
            _has_lines(page)
            _assert_quiet(watched)


def test_twice_optimized_rooms_read_as_names_and_keep_their_notes(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """清單、結果頁、比較頁都印看得懂的名字（#2263）：亂數代號只在技術細節；同名的兩份靠算完時間與自己寫的備註分。"""
    names = ("wall-1-search-0123abcd", "wall-1-search-89abcdef")
    with _serve(tmp_path) as base:
        for result, name, run_id, when in zip(pair, names, (A_ID, B_ID), (1_700_000_000, 1_700_100_000), strict=True):
            _files(tmp_path, renamed(result, name), run_id)
            os.utime(tmp_path / "results" / f"{run_id}.json", (when, when))
        with _open(browser, f"{base}/") as watched:
            page = watched.page
            open_results(page)
            rows = page.locator("#results-list tr")
            expect(rows.locator(".res-room")).to_have_text(["wall-1｜最佳化後"] * 2)
            assert not re.search(r"[0-9a-f]{8}", page.locator("#results-list").inner_text())
            # 結果頁：標題與房名那一行都是看得懂的名字；寫備註、改備註都在原地。
            page.goto(f"{base}/results/{A_ID}", wait_until="domcontentloaded")
            page.locator("#content").wait_for(state="visible")
            expect(page.locator("#run-title")).to_have_text("wall-1｜最佳化後")
            assert not re.search(r"[0-9a-f]{8}", page.locator(".rs-subhead").inner_text())
            expect(page.locator("#header-technical")).to_contain_text(names[0])
            page.get_by_role("button", name="寫備註", exact=True).click()
            field = page.get_by_role("textbox", name="這一次計算的備註")
            expect(field).to_be_focused()
            field.fill("<b>前牆加厚</b> & 換棉")
            field.press("Enter")
            title = page.locator("#run-title")  # 寫了備註，標題就是它；名字停在標題上看得到
            expect(title).to_have_text("<b>前牆加厚</b> & 換棉")
            expect(title).to_have_attribute("title", "wall-1｜最佳化後")
            # 手機寬度：備註自己一行，不擠成一字一行。
            wide = page.viewport_size
            assert wide
            page.set_viewport_size({"width": 390, "height": 844})
            assert title.evaluate("node => node.getBoundingClientRect().height < 2 * parseFloat(getComputedStyle(node).fontSize)")
            page.set_viewport_size(wide)
            page.get_by_role("button", name="改備註", exact=True).click()
            page.get_by_role("textbox", name="這一次計算的備註").press("Escape")
            expect(title).to_have_text("<b>前牆加厚</b> & 換棉")
            # 比較頁：左欄有備註寫備註、沒有寫名字；同名就附算完時間，代號收在技術細節。
            page.goto(f"{base}/compare/{A_ID}/{B_ID}", wait_until="domcontentloaded")
            page.locator("#content").wait_for(state="visible")
            for side, when in (("a", 1_700_000_000), ("b", 1_700_100_000)):
                shown = datetime.fromtimestamp(when).strftime("%Y-%m-%d %H:%M")
                named = f"wall-1｜最佳化後（{shown} 算完）"
                expect(page.locator(f"#identity-{side}")).to_contain_text(named)
                expect(page.locator(f"#table-{side} a")).to_have_attribute("title", named)
                expect(page.locator(f"#table-{side} a")).to_have_text("<b>前牆加厚</b> & 換棉" if side == "a" else named)
            assert not re.search(r"[0-9a-f]{8}", page.locator("#compare-top").inner_text())
            assert all(name in (page.locator("#identity-codes").text_content() or "") for name in names)
            page.goto(f"{base}/", wait_until="domcontentloaded")
            open_results(page)
            # 04 清單認備註：有備註的寫備註，沒有的寫「—」，兩列都按得進去。
            expect(page.locator("#results-list .res-open")).to_have_text(["—", "<b>前牆加厚</b> & 換棉"])
            _assert_quiet(watched)


def _note_answers(method: str, plan: list[str], held: list[Route]) -> Callable[[Route], None]:
    """備註那一條入口的 ``method`` 照 ``plan[0]`` 回，其餘放行：hold 先扣著、offline 連不上、lost 伺服器做了但回答掉了、
    三位數是那個狀態的錯誤、空的是照常。"""
    def answer(route: Route) -> None:
        how = plan[0] if route.request.method == method else ""
        if how == "hold":
            held.append(route)
        elif how.isdigit():
            route.fulfill(status=int(how), json={"error": "考卷說的原因"})
        elif how:
            if how == "lost":
                route.fetch()
            route.abort()
        else:
            route.continue_()
    return answer


def test_a_note_on_its_way_locks_the_editor_and_a_refused_one_keeps_the_words(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """一次只准一筆備註在路上：等回答時打不了字、取消不了、Escape 與再送一次都沒用，所以先送的不會蓋掉後改的。
    沒存成就留著草稿說原因、再按一次「存」；不知道有沒有存到而按取消，照伺服器現在那一句畫。"""
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        _files(tmp_path, pair[0], A_ID)
        page, api, held, plan = watched.page, f"{base}/api/results/{A_ID}/note", cast(list[Route], []), ["hold"]
        page.route(api, _note_answers("PUT", plan, held))
        page.goto(f"{base}/results/{A_ID}", wait_until="domcontentloaded")
        title, field = page.locator("#run-title"), page.get_by_role("textbox", name="這一次計算的備註")
        said, parts = page.locator("#run-note [role=status]"), page.locator("#run-note :is(input, button)")

        def write(text: str) -> None:
            page.locator("#run-note button").first.click()
            field.fill(text)
            field.press("Enter")

        def stored(text: str) -> None:
            expect(title).to_be_visible()
            expect(title).to_have_text(text)
            assert page.request.get(api).json()["note"] == text
        for answered_late, text in ((False, "第一稿"), (True, "第二稿")):  # 整筆晚到、只有回答晚到
            held.clear()
            write(text)
            wait_held(page, held)
            answer = held[0].fetch() if answered_late else None
            assert parts.evaluate_all("all => all.map(part => part.disabled)") == [True] * 3
            expect(said).to_have_text("正在存…")
            page.evaluate("""() => {
              const form = document.querySelector("#run-note form");
              form.querySelector("input").dispatchEvent(new KeyboardEvent("keydown", {key: "Escape", bubbles: true}));
              form.requestSubmit();
              form.querySelector("button[type=button]").click();
            }""")
            page.wait_for_timeout(100)
            assert len(held) == 1 and field.input_value() == text
            held[0].fulfill(response=answer) if answer else held[0].continue_()
            stored(text)
        plan[0] = "500"
        write("第三稿")
        expect(said).to_have_text("考卷說的原因")
        expect(field).to_be_focused()
        assert field.input_value() == "第三稿" and page.request.get(api).json()["note"] == "第二稿"
        plan[0] = ""
        field.press("Enter")
        stored("第三稿")
        plan[0] = "lost"
        write("第四稿")
        expect(said).to_have_text("不確定有沒有存到：網頁伺服器沒有回答；請再按一次「存」")
        assert field.input_value() == "第四稿"
        page.get_by_role("button", name="取消", exact=True).click()
        stored("第四稿")
        assert watched.page_errors == []


def test_a_note_that_cannot_be_read_is_not_an_empty_note(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """備註讀不到（伺服器說暫時不行、連不上）：結果頁與比較頁都說讀不到、給「重試」，不當成沒寫、也不給改；讀到了才照常。"""
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        for result, run_id in zip(pair, (A_ID, B_ID), strict=True):
            _files(tmp_path, result, run_id)
        page, api, plan = watched.page, f"{base}/api/results/{B_ID}/note", ["503"]
        assert page.request.put(api, data={"note": "換過棉"}).ok
        page.route(api, _note_answers("GET", plan, []))
        title, box, again = page.locator("#run-title"), page.locator("#run-note"), page.get_by_role("button", name="重試", exact=True)

        def unread_until_back(said: Locator, text: str) -> None:
            for how in ("503", "offline"):
                expect(said).to_have_text(text)
                plan[0] = how
                with page.expect_event("requestfinished" if how == "503" else "requestfailed", lambda sent: sent.url == api):
                    again.click()
                expect(again).to_be_focused()
            expect(said).to_have_text(text)
            plan[0] = ""
            again.click()
        page.goto(f"{base}/results/{B_ID}", wait_until="domcontentloaded")
        unread_until_back(box, "備註讀不到 重試")
        expect(title).to_have_text("換過棉")
        expect(box.locator("button")).to_have_text("改備註")
        page.goto(f"{base}/results/{A_ID}", wait_until="domcontentloaded")  # 真的沒寫：照舊是「寫備註」
        expect(box.locator("button")).to_have_text("寫備註")
        plan[0] = "503"
        page.goto(f"{base}/compare/{A_ID}/{B_ID}", wait_until="domcontentloaded")
        unread = page.locator("#notes-unread")
        unread_until_back(unread, "B 的備註讀不到，先顯示名稱 重試")
        expect(page.locator("#table-b a")).to_have_text("換過棉")
        expect(unread).to_have_count(0)
        expect(page.locator("#table-a a")).to_have_text("wall-1")
        assert watched.page_errors == []


def test_changes_open_brief_and_unfold_to_the_full_table(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """「改了哪裡」先看對照表（一種改法一列）；「逐區明細」「比較條件與計算紀錄」先收著，打開才看得到每一區與完整那張表；
    簡要版讀不到就直接攤開表。哪幾區併成一列在 test_gui_compare_view 考。"""
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            brief = page.request.get(f"{base}/api/compare/{A_ID}/{B_ID}/brief").json()["changes"]
            assert brief
            expect(page.locator("#changes-count")).to_have_text(f"共 {len(brief)} 處")
            expect(page.locator("#changes-brief th")).to_have_text(["位置", "A", "B"])
            expect(page.locator("#changes-brief tbody tr")).to_have_count(len(brief))
            expect(page.locator("#changes-brief tbody tr").first).to_have_text(re.compile(re.escape(brief[0]["place"])))
            folds = page.locator("#compare-changes > details")
            expect(folds.locator(":scope > summary")).to_have_text([f"逐區明細（{len(brief)}）", "比較條件與計算紀錄"])
            expect(page.locator("#zone-rows")).to_be_hidden()
            expect(page.locator("#changes")).to_be_hidden()
            folds.first.locator("summary").click()
            expect(page.locator("#zone-rows tbody tr")).to_have_count(len(brief))
            for row, item in zip(page.locator("#zone-rows tbody tr").all(), brief, strict=True):
                assert row.locator("td").first.inner_text() == item["label"]
                assert all(value in row.inner_text() for value in ((item["a"], item["b"]) if item["a"] else (item["text"],)))
            page.locator("#conditions > summary").click()
            page.get_by_text("改動的原始參數（逐層）", exact=True).click()
            expect(page.locator("#changes table")).to_be_visible()
            _assert_quiet(watched)
            page.route("**/brief", lambda route: route.fulfill(status=400, json={"error": "簡要說明整理不出來，看下面的技術細節"}))
            page.reload(wait_until="domcontentloaded")
            page.locator("#content").wait_for(state="visible")
            expect(page.locator("#changes-brief")).to_have_text("簡要說明整理不出來，看下面的技術細節")
            expect(page.locator("#changes table")).to_be_visible()


def _drawn_data(page: Page) -> list[list[float | None]]:
    """圖上真的畫的數字：頻率、A、B。"""
    return cast(list[list[float | None]], page.evaluate("() => plot.data.map((line) => Array.from(line))"))


def test_compare_curves_can_be_smoothed_for_reading_only(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """疊圖的「平滑」：預設原始；選了兩條線一起變、圖上方只寫一句計分用原始曲線；下載的圖片另寫寬度、CSV 照舊是原始數字。"""
    texts = """() => { window.said = []; const fill = CanvasRenderingContext2D.prototype.fillText;
      CanvasRenderingContext2D.prototype.fillText = function (text, ...rest) { window.said.push(text); return fill.call(this, text, ...rest); }; }"""
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            _has_lines(page)
            before, csv_url = _drawn_data(page), f"{base}/api/compare/{A_ID}/{B_ID}/export/curves"
            saved, note = page.request.get(csv_url).body(), page.locator("#compare-chart .smoothing-note")
            select = page.locator("#compare-chart").get_by_label("平滑")
            expect(select).to_have_value("")
            expect(note).to_have_count(0)
            select.select_option("1/6")
            expect(note).to_have_text("只改顯示，計分用原始曲線")
            after = _drawn_data(page)
            assert after[0] == before[0] and all(new != old for new, old in zip(after[1:], before[1:], strict=True))
            assert [[value is None for value in line] for line in after] == [[value is None for value in line] for line in before]
            page.evaluate(texts)
            with page.expect_download():
                page.locator("#download-png").click()
            assert "1/6 八度平滑，只改顯示，計分用原始曲線" in page.evaluate("window.said")
            assert page.request.get(csv_url).body() == saved
            select.select_option("")
            expect(note).to_have_count(0)
            assert _drawn_data(page) == before
            _assert_quiet(watched)


def test_all_empty_category_notes_still_hide_column(tmp_path: Path, browser: Browser,
                                                     pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 原本「全部說明為空就不畫說明欄」的分支保留；只把伺服器資料中的說明清空。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            def clear_notes(route: Route) -> None:
                response = route.fetch()
                data = response.json()
                for row in data["categories"]:
                    row["note_text"] = ""
                route.fulfill(response=response, json=data)
            page.route(f"**/api/compare/{A_ID}/{B_ID}", clear_notes)
            page.reload(wait_until="networkidle")
            page.locator("#content").wait_for(state="visible")
            assert page.locator("#categories th").all_inner_texts() == list(CATEGORY_HEADINGS[:-1])
            _assert_quiet(watched)


def test_measured_table_changes_render_on_both_sides(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """#972 施工二：實測表逐頻差異列原本只在實測真算那一題（兩份真算再開比較頁）考。差異內容由
    test_measured_web_view::test_compare_details_* 守（scheme_differences 逐頻對齊、捨入藏不住、底構造換了要點名）；
    這一題守比較頁把伺服器給的每一條差異細項，A、B 兩格各自原樣印出來（不重算、不只印第一條）。
    比較資料是真伺服器回的那一份，只在第一列差異加上兩條可辨識的細項。"""
    details = [["300 Hz", "未設定", "阻抗實部 500、阻抗虛部 -30 Pa·s/m"],
               ["1000 Hz", "阻抗實部 800、阻抗虛部 100 Pa·s/m", "阻抗實部 800、阻抗虛部 70 Pa·s/m"]]

    def with_details(route: Route) -> None:
        response = route.fetch()
        body = response.json()
        assert body["changes"], "這一對要有差異列，細項才有地方掛"
        body["changes"][0]["details"] = details
        route.fulfill(response=response, json=body)

    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/") as watched:
            page = watched.page
            page.route(f"{base}/api/compare/{A_ID}/{B_ID}", with_details)
            page.goto(f"{base}/compare/{A_ID}/{B_ID}", wait_until="networkidle")
            row = page.locator("#changes tr").nth(1)
            for side, cell in ((1, row.locator("td").nth(1)), (2, row.locator("td").nth(2))):
                assert cell.locator(".measured-changes p").all_text_contents() == [
                    f"{detail[0]}：{detail[side]}" for detail in details]
            # 細項只掛在那一列：別列、別處不准多印。
            assert page.locator(".measured-changes").count() == row.locator(".measured-changes").count()
            _assert_quiet(watched)
