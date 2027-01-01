"""04 先看當次貼法、原牆對照及可用的搜尋候選。"""
import os
import time
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui import result_choices
from aosr.gui.app import GuiHandlers
from aosr.gui.result_view import ResultView, build_result_view
from aosr.reporting.evaluation import LoadedResult, ResultStanding
from aosr.reporting.result import SchemeResult
from aosr.search.store import SearchStore
from tests.engine._input_page_steps import open_example_scheme, open_results
from tests.engine._stability_attach_cases import attach
from tests.engine._stability_report_cases import add_backfill_finalist, report_case
from tests.engine.test_gui_baseline_auto_browser import _routes, _zones
from tests.engine.test_gui_browser import RUN_ID, _open, _save, _serve, browser as browser, result as result


# 伺服器給的跟原牆比的結論（#2166），頁面照印；怎麼得出來在 test_zone_result 考。
LOSES = {"text": "總分比原牆差 0.63，推薦維持原牆", "recommend": "original", "waiting": False}
WINS = {"text": "總分比原牆好 0.22，推薦這次貼法", "recommend": "design", "waiting": False}
WAITS = {"text": "原牆還在算，先不推薦", "recommend": None, "waiting": True}


def _wall_choices(page: Page) -> list[list[str]]:
    return [[item.locator("b").inner_text(), item.locator(".rs-choice-badge").inner_text()]
            for item in page.locator("#result-choices .rs-choice").all()]


def _screenshot(page: Page, filename: str) -> None:
    if evidence := os.environ.get("AOSR_SHOTS"):
        page.screenshot(path=str(Path(evidence) / filename))


def _open_holding_zones(page: Page, base: str) -> Route:
    """打開結果頁、扣住它自己那一趟跟原牆比的回覆，由考卷決定回什麼；不扣的話那一趟晚到會蓋掉考卷給的。"""
    held: list[Route] = []
    page.route(f"**/api/results/{RUN_ID}/zones", lambda route: held.append(route))
    page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
    deadline = time.monotonic() + 60
    while not held:
        assert time.monotonic() < deadline, "頁面沒有去問跟原牆比的結果"
        page.wait_for_timeout(20)
    return held[0]


@pytest.mark.parametrize("ready", [True, False], ids=["原牆對貼後", "原牆還在算"])
def test_treatment_is_visible_before_opening_details(
        tmp_path: Path, browser: Browser, result: SchemeResult, ready: bool) -> None:
    """貼材輸給原牆照樣看得到全部數字：第一句講差多少，挑方案那一塊推薦維持原牆、這次貼法列備選；原牆還在算就不推薦（#2166）。"""
    _save(tmp_path, result)
    baseline = "b" * 32
    (tmp_path / "results" / f"{baseline}.json").write_text(result.model_dump_json(), encoding="utf-8")
    patch = {"wall": "x0", "u_m": [0, 1], "v_m": [0, 1]}
    build = {"lead_text": "貼 1.0 m² 以後", "rows": [
        {"depth_text": "5 公分", "method_text": "玻璃棉", "where_text": "前牆", "area_text": "1.0 m²",
         "patches": [patch]}]}
    changes = {"rows": [
        {"category": "低頻頻響", "baseline": "1.2", "design": "0.8", "change": "改善", "verdict": "better"},
        {"category": "殘響", "baseline": "0.2", "design": "0.3", "change": "變差", "verdict": "worse"}],
        "total": None, "total_note": "", "note": ""}
    zones = (_zones("done", baseline_run_id=baseline, build=build, improvement=changes, verdict=LOSES) if ready
             else _zones("running", baseline_run_id=baseline, running=True, build=build, verdict=WAITS))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        page.add_init_script("localStorage.setItem('aosr-result-more', 'closed')")
        _routes(page, [zones], [], [])
        page.route(f"**/api/runs/{baseline}", lambda route: route.fulfill(json={"status": "running"}))
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        notice = page.locator("#baseline-say")
        if ready:
            expect(page.locator("#result-figures .rs-arrow")).to_have_count(5, timeout=60_000)
        else:
            expect(page.locator('#baseline-box[data-state="running"]')).to_be_visible(timeout=60_000)
            expect(notice).to_have_text("原牆還在算")
            expect(page.locator("#result-figures .rs-before")).to_have_count(0)
        expect(page.get_by_role("heading", name="原牆 → 貼後", exact=True)).to_be_visible()
        expect(page.locator("#result-headline")).not_to_be_empty()
        if ready:
            expect(page.locator("#result-headline")).to_have_text("總分比原牆差 0.63，推薦維持原牆。低頻頻響改善，殘響變差。")
            assert _wall_choices(page) == [["維持原牆", "推薦"], ["這次貼法", "備選"]]
            expect(page.get_by_role("heading", name="挑方案")).to_be_visible()
        else:
            expect(page.locator("#result-headline")).to_contain_text("原牆還在算，先不推薦。")
            expect(page.locator("#result-choice-box")).to_be_hidden()
        expect(page.locator("#result-choices")).not_to_contain_text("這一跑")
        expect(page.locator("#result-figures .rs-number")).to_have_count(5)
        expect(page.get_by_role("heading", name="貼了 1 塊")).to_be_visible()
        expect(page.locator("#result-pieces li")).to_have_text(["前牆 · 玻璃棉"])
        expect(page.locator("#result-more")).to_be_hidden()
        _screenshot(page, "04-result.png" if ready else "04-result-pending.png")


def test_treatment_says_it_is_loading_until_the_zone_table_arrives(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    pending_routes: list[Route] = []

    def hold_zones(route: Route) -> None:
        pending_routes.append(route)

    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.route(f"**/api/results/{RUN_ID}/zones", hold_zones)
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.locator("#result-figures .rs-number")).to_have_count(5, timeout=60_000)
        expect(page.locator("#result-pieces-note")).to_have_text("貼材清單讀取中", timeout=1_500)
        expect(page.locator("#baseline-say")).to_have_text("原牆讀取中")
        expect(page.locator("#result-figures .rs-before")).to_have_count(0)
        patch = {"wall": "x0", "u_m": [0, 1], "v_m": [0, 1]}
        pending_routes[0].fulfill(json=_zones("running", running=True, build={
            "lead_text": "貼 1.0 m² 以後", "rows": [{"where_text": "前牆", "method_text": "玻璃棉", "patches": [patch]}]}))
        expect(page.locator("#result-pieces li")).to_have_text(["前牆 · 玻璃棉"])
        expect(page.locator("#baseline-say")).to_have_text("原牆還在算")
        # 原牆算好、貼材贏了：照常推薦這次貼法（#2166）。
        page.evaluate("(zones) => window.drawFirstLayerZones(zones)", _zones("done", verdict=WINS, build={
            "lead_text": "貼 1.0 m² 以後", "rows": [{"where_text": "前牆", "method_text": "玻璃棉", "patches": [patch]}]}))
        expect(page.locator("#result-headline")).to_contain_text("總分比原牆好 0.22，推薦這次貼法。")
        assert _wall_choices(page) == [["這次貼法", "推薦"], ["維持原牆", "備選"]]
        assert watched.page_errors == []


@pytest.mark.parametrize("surface", ["cards", "list"])
def test_recommendation_uses_saved_worst_case_and_keeps_the_score_winner(
        tmp_path: Path, browser: Browser, result: SchemeResult, monkeypatch: pytest.MonkeyPatch, surface: str) -> None:
    store, registry, status, _, compute = report_case(tmp_path, monkeypatch)
    add_backfill_finalist(store, status)
    attach(store, registry, status, compute)
    selected = SchemeResult.model_validate_json(store.refine_result_path(7).read_bytes())
    _save(tmp_path, selected)
    recommended_run = "a" * 32
    (tmp_path / "results" / f"{recommended_run}.json").write_bytes(store.refine_result_path(9).read_bytes())

    def load(_self: GuiHandlers, path: Path, _targets: Path) -> LoadedResult:
        saved = SchemeResult.model_validate_json(path.read_bytes())
        return LoadedResult(saved, ResultStanding.CURRENT, saved.candidate)

    def view(_saved: SchemeResult, *, quality_targets_path: Path) -> ResultView:
        return build_result_view(result, quality_targets_path=quality_targets_path)

    monkeypatch.setattr(GuiHandlers, "_load_result", load)
    monkeypatch.setattr("aosr.gui.app.build_result_view", view)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        if surface == "list":
            page.goto(f"{base}/?step=04", wait_until="domcontentloaded")
            for run_id, name in ((recommended_run, "A 組"), (RUN_ID, "B 組")):
                row = page.locator(f'#results-list tr[data-run-id="{run_id}"]')
                expect(row.locator(".res-selected")).to_have_text(name, timeout=10_000)
            expect(page.locator("#results-list")).not_to_contain_text("試算 ")
            return
        zones = _open_holding_zones(page, base)
        expect(page.locator("#result-first")).to_be_visible(timeout=60_000)
        choices = page.locator("#result-choices")
        expect(choices.get_by_role("radio")).to_have_count(3)
        expect(choices.locator(".rs-choice b")).to_have_text(["A 組", "B 組", "C 組"])
        expect(choices.locator("[data-recommended=true] b")).to_have_text("A 組")
        expect(choices.locator("[data-recommended=true] .rs-choice-badge")).to_have_text("推薦")
        expect(choices.locator("[data-recommended=false]").first.locator("b")).to_have_text("B 組")
        expect(choices.locator("[data-recommended=false]").first.locator(".rs-choice-badge")).to_have_text("分數最好")
        expect(choices.locator("[data-recommended=false] small")).to_have_count(2)
        for line in choices.locator("[data-recommended=false] small").all():
            expect(line).to_contain_text("優點")
            expect(line).to_contain_text("代價")
        expect(choices.get_by_role("radio", name="B 組")).to_be_checked()
        # 打開的這一組輸給原牆：只推薦維持原牆一個，A 組改列備選；沒有這個結論時照擺位搜尋的推薦（#2166）。
        zones.fulfill(json=_zones("done", build={"lead_text": "", "rows": []}, verdict=LOSES))
        expect(choices.locator("[data-recommended=true] b")).to_have_text("維持原牆")
        assert _wall_choices(page) == [["維持原牆", "推薦"], ["A 組", "備選"], ["B 組", "分數最好"], ["C 組", "備選"]]
        page.evaluate("(zones) => window.drawFirstLayerZones(zones)", _zones("same"))
        expect(choices.locator("[data-recommended=true] b")).to_have_text("A 組")
        choices.get_by_role("radio", name="A 組").check()
        expect(choices.get_by_role("radio", name="A 組")).to_be_checked()
        expect(page.get_by_text("擺位挪 2 公分的檢查", exact=True)).to_be_visible()
        expect(page.locator("#result-stability-note")).to_contain_text("擺位搜尋時 A 組 最穩")


@pytest.fixture
def saved_result_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result: SchemeResult) -> SearchStore:
    store, registry, status, _, compute = report_case(tmp_path, monkeypatch)
    add_backfill_finalist(store, status)
    attach(store, registry, status, compute)
    selected = SchemeResult.model_validate_json(store.refine_result_path(7).read_bytes())
    _save(tmp_path, selected)

    def load(_self: GuiHandlers, path: Path, _targets: Path) -> LoadedResult:
        saved = SchemeResult.model_validate_json(path.read_bytes())
        return LoadedResult(saved, ResultStanding.CURRENT, saved.candidate)

    def view(_saved: SchemeResult, *, quality_targets_path: Path) -> ResultView:
        # 搜尋帳替身只評了部分類別，當次的完整明細沿用瀏覽器考卷的控制組。
        return build_result_view(result, quality_targets_path=quality_targets_path)

    monkeypatch.setattr(GuiHandlers, "_load_result", load)
    monkeypatch.setattr("aosr.gui.app.build_result_view", view)
    return store


def test_incomplete_alternate_does_not_reject_the_opened_result(
        tmp_path: Path, browser: Browser, saved_result_search: SearchStore) -> None:
    bad_file = saved_result_search.refine_result_path(9)
    known = SchemeResult.model_validate_json(bad_file.read_bytes())
    pair, *other_pairs = known.pairs
    assert pair.report.points
    damaged = pair.model_copy(update={"report": pair.report.model_copy(update={"points": None})})
    bad_file.write_text(known.model_copy(update={"pairs": (damaged, *other_pairs)}).model_dump_json(), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        detail = page.request.get(f"{base}/api/results/{RUN_ID}")
        assert detail.ok, detail.text()
        assert detail.json()["frequency_responses"]
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        choices = page.locator("#result-choices")
        expect(choices.locator(".rs-choice b")).to_have_text(["B 組", "C 組"])
        expect(choices.get_by_role("radio", name="B 組")).to_be_checked()
        choices.get_by_role("radio", name="C 組").check()
        expect(page.locator("#result-choice-context")).to_have_text("正在看 C 組")
        page.get_by_role("radio", name="B 組").check()
        _screenshot(page, "01-壞備選不擋當次.png")


def test_missing_search_ledger_does_not_invent_a_recommendation(
        tmp_path: Path, browser: Browser, saved_result_search: SearchStore) -> None:
    saved_result_search.refine_ledger_path.write_text("損壞的細算帳\n", encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.locator("#result-first")).to_be_visible(timeout=60_000)
        box = page.locator("#result-choice-box")
        assert box.get_by_role("radio").count() == 0, box.inner_text()
        expect(box).to_contain_text("讀不到搜尋推薦")
        expect(box).not_to_contain_text("只存了這一組")
        _screenshot(page, "02-讀不到搜尋推薦.png")
        items = page.request.get(f"{base}/api/results").json()["results"]
        saved = next(item for item in items if item["run_id"] == RUN_ID)
        assert saved["selected_label"] == ""


def test_cards_ranked_by_an_old_ruler_are_shown_for_reading_only(
        tmp_path: Path, browser: Browser, saved_result_search: SearchStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """#2161 審查：名次是舊低頻尺排的，頁面上看得到「只供查閱」那一句，三組照樣能切換，沒有一組標推薦或分數最好。

    搜尋帳替身沒評低頻那一類，這裡直接指定「不是現在的尺」；真的舊存檔由 test_low_frequency_response_three_axis 考。"""
    monkeypatch.setattr(result_choices, "_on_present_ruler", lambda _saved, _registry: False)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        zones = _open_holding_zones(page, base)
        expect(page.locator("#result-first")).to_be_visible(timeout=60_000)
        expect(page.locator("#result-choice-notice")).to_be_visible()
        expect(page.locator("#result-choice-notice")).to_have_text("這幾組的低頻評分條件和現在不同，原搜尋名次只供查閱。")
        expect(page.locator("#result-choices small")).to_have_text(["原搜尋的候選，只供查閱。"] * 3)
        choices = page.locator("#result-choices")
        expect(choices.locator(".rs-choice-badge")).to_have_text(["備選"] * 3)
        expect(choices.get_by_role("radio", name="B 組")).to_be_checked()
        # 舊尺的名次照舊只供查閱：打開的這一組輸給原牆時，推薦的只有原牆，三組都還是備選，提示那一句也在（#2166）。
        zones.fulfill(json=_zones("done", build={"lead_text": "貼 1.0 m² 以後", "rows": []}, verdict=LOSES))
        expect(choices.locator("[data-recommended=true] b")).to_have_text("維持原牆")
        assert _wall_choices(page) == [["維持原牆", "推薦"], *([name, "備選"] for name in ("A 組", "B 組", "C 組"))]
        expect(page.locator("#result-choice-notice")).to_be_visible()
        expect(choices.get_by_role("radio")).to_have_count(3)
        page.evaluate("(zones) => window.drawFirstLayerZones(zones)", _zones("same"))
        for word in ("推薦", "分數最好", "最穩", "扣分"):
            expect(page.locator("#result-choice-box")).not_to_contain_text(word)
            expect(page.locator("#result-stability-note")).not_to_contain_text(word)
        page.get_by_text("擺位挪 2 公分的檢查", exact=True).click()
        expect(page.locator("#result-stability-note")).to_have_text("無法確認 2 公分擺位檢查和現在的評分條件相同，因此不列出。")
        choices.get_by_role("radio", name="A 組").check()
        expect(page.locator("#result-choice-context")).to_have_text("正在看 A 組")
        _screenshot(page, "05-舊尺的候選只供查閱.png")
        assert watched.page_errors == []


def test_open_details_identify_the_opened_result_when_an_alternate_is_selected(
        tmp_path: Path, browser: Browser, saved_result_search: SearchStore) -> None:
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.add_init_script("localStorage.setItem('aosr-result-more', 'closed')")
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        opened = page.get_by_role("radio", name="B 組")
        expect(opened).to_be_checked(timeout=60_000)
        page.locator("#result-more-open").click()
        page.get_by_role("menuitem", name="各類結果", exact=True).click()
        details = page.locator("#result-more")
        expect(details).to_be_visible()
        page.get_by_role("radio", name="A 組").check()
        expect(page.locator("#result-choice-context")).to_have_text("正在看 A 組")
        scope = details.get_by_text("全部明細只顯示這一跑（B 組）。", exact=True)
        expect(scope).to_be_visible(timeout=2_000)
        _screenshot(page, "03-備選與當次明細.png")
        page.locator("#result-more-close").click()
        page.locator("#result-more-open").click()
        page.get_by_role("menuitem", name="各類結果", exact=True).click()
        expect(scope).to_be_visible()
        expect(page.get_by_role("radio", name="A 組")).to_be_checked()
        opened.check()
        expect(scope).to_be_hidden()


def test_overview_uses_the_served_reverberation_target_with_treatment(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        figures = page.request.get(f"{base}/api/results/{RUN_ID}").json()["summary"]["figures"]
        target = next(figure["target_text"] for figure in figures if figure["key"] == "reverberation")
        assert target
        _routes(page, [_zones("same", build={"rows": [], "lead_text": "測試清單"})], [], [])
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.get_by_role("tab", name="施工", exact=True)).to_be_visible(timeout=60_000)
        note = page.locator('[data-key="reverberation"] .rs-note')
        expect(note).to_contain_text(target, timeout=2_000)


@pytest.mark.parametrize("check_text", [True, False], ids=["plain-list", "open-row"])
def test_clicking_a_row_opens_that_run_and_checks_only_choose_comparison(
        tmp_path: Path, browser: Browser, result: SchemeResult, check_text: bool) -> None:
    _save(tmp_path, result)
    other = "a" * 32
    (tmp_path / "results" / f"{other}.json").write_text(result.model_dump_json(), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_example_scheme(page, base, tmp_path)
        open_results(page)
        rows = page.locator("#results-list tr")
        expect(rows).to_have_count(2)
        before = page.url
        rows.first.get_by_role("checkbox").check()
        rows.last.get_by_role("checkbox").check()
        assert page.url.split("&a=")[0] == before  # 勾的 A、B 記進網址（#2262），還在同一頁
        expect(page.locator("#compare-go")).to_have_attribute(
            "href", f"/compare/{rows.first.get_attribute('data-run-id')}/{rows.last.get_attribute('data-run-id')}"
            f"?scheme={page.evaluate('openedId')}")
        if check_text:
            expect(rows.first).not_to_contain_text("跟現在相同")
            expect(rows.last).not_to_contain_text("物理改過")
            _screenshot(page, "04-list.png")
        else:
            page.locator(f'#results-list tr[data-run-id="{other}"] .res-main').click()
            expect(page).to_have_url(f"{base}/results/{other}")
