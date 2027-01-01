"""#1342 04 結果（設計稿 IA04），真瀏覽器：一開頁看到總覽、一句結論、3D、五格數字（每格標它那一類那幾條不確定的編號）、
「聲學數據」分頁（頻響／低頻／反射／衰減／聽位能量，「不確定 N」自己一頁，底下收著「計算假設（M）」）；全部明細收著，分頁裡的「▸」才打開、捲到那一節，
打開與否、看哪一頁這台瀏覽器記得；字與數字等於伺服器給的那一份。
（不是分區的結果：沒有施工表與匯出、沒有原牆那一格；分區的那一條由 test_gui_zone_result_browser 走真算。）"""
from __future__ import annotations

from pathlib import Path

import httpx
from playwright.sync_api import Browser, ConsoleMessage, Page, expect

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui.caveats import CaveatItem
from aosr.gui.result_summary import ResultSummary
from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan


def test_the_first_screen_is_the_result_and_the_details_open_on_demand(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
            data = client.get(f"/api/results/{RUN_ID}").json()
        summary = data["summary"]
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []

        def on_console(message: ConsoleMessage) -> None:
            if message.type == "error":
                errors.append(message.text)

        page.on("console", on_console)
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-first")).to_be_visible()
            expect(page.locator("#result-more")).to_be_hidden()
            # 不是分區的結果：結論就是伺服器那一句，沒有施工表與匯出、沒有原牆那一格。
            expect(page.locator("#result-headline")).to_have_text(summary["issues_text"])
            for hidden in ("#build-block", "#export-build", "#baseline-box"):
                expect(page.locator(hidden)).to_be_hidden()
            unsure = [item for item in data["caveats"] if item["kind"] == "uncertainty"]
            _figures(page, ResultSummary.model_validate(summary), [CaveatItem.model_validate(item) for item in unsure])
            # 3D：全向聲源（還沒選喇叭）喇叭與主位只畫點（選了喇叭畫箱子與頭：test_gui_result_stage_marks_browser），沒有要貼的地方。
            expect(page.locator("#result-room circle.rs-mark")).to_have_count(3)
            expect(page.locator("#result-room circle.rs-ear")).to_have_count(0)
            expect(page.locator("#result-room polygon")).to_have_count(0)
            expect(page.locator("#result-room line.rs-edge")).to_have_count(12)  # 長方形：外框 12 條邊
            # 頻響分頁先開：主位頻響一支喇叭一條，圖例同數。
            speakers = {item["role"] for item in data["frequency_responses"]}
            expect(page.locator("#summary-chart .rs-key .rs-swatch")).to_have_count(len(speakers))
            # 反射分頁：主位的早期反射一條一根，先選最強那一根；換頁這台瀏覽器記得。
            page.locator('#result-tabs [data-tab="reflect"]').click()
            expect(page.locator("#reflect-chart")).to_be_visible()
            expect(page.locator("#reflect-chart [data-selected=true]")).to_have_count(1)
            _open_one_caveat(page, [CaveatItem.model_validate(item) for item in unsure])
            page.locator('#result-tabs [data-tab="reflect"]').click()
            # 「逐條路徑 ▸」：打開明細與反射那一摺、捲到它；重新整理還是開著、還在反射分頁；「收起明細」收回去。
            page.locator('#rs-pane [data-more="reflections-fold"]').click()
            expect(page.locator("#result-more")).to_be_visible()
            assert page.locator("#reflections-fold").evaluate("node => node.open")
            expect(page.locator("#reflections-fold")).to_be_in_viewport()
            page.reload(wait_until="networkidle")
            expect(page.locator("#result-more")).to_be_visible()
            expect(page.locator('#result-tabs [data-tab="reflect"]')).to_have_attribute("aria-selected", "true")
            page.locator("#result-more-close").click()
            expect(page.locator("#result-more")).to_be_hidden()
            for tab, figure in (("decay", "#decay-chart"), ("low", "#low-chart"), ("seats", "#seats-chart")):
                page.locator(f'#result-tabs [data-tab="{tab}"]').click()
                expect(page.locator(figure)).to_be_visible()
            assert errors == []
        finally:
            page.close()


def _figures(page: Page, summary: ResultSummary, unsure: list[CaveatItem]) -> None:
    """五格數字照伺服器那一份；每一格標的是「不確定」裡寫了這一類的那幾條（整份結果都適用的不標在格子上）。"""
    cards = page.locator("#result-figures .rs-figure")
    expect(cards).to_have_count(5)
    assert cards.evaluate_all("nodes => nodes.map(node => [node.dataset.key, node.dataset.verdict])") == [
        [figure.key, figure.verdict] for figure in summary.figures]
    for card, figure in zip(cards.all(), summary.figures, strict=True):
        expect(card.locator(".rs-label")).to_have_text(figure.label)
        expect(card.locator(".rs-number")).to_have_text(figure.value_text)
        expect(card.locator(".rs-before")).to_have_count(0)  # 不是分區的結果：沒有原牆可比，格子裡不提原牆
        expect(card.locator(".rs-note")).not_to_contain_text("原牆")
        expect(card.locator(".rs-tag")).to_have_text([f"N{index + 1}" for index, item in enumerate(unsure)
                                                      if figure.category in item.categories])
    # 第一層只有一個數（分頁上的「不確定 N」），而且等於點開之後的條數（上線後看到「5 個數字」和「10 處」並存才改）；
    # 只數這一份自己觸發的，每次都適用的假設另外收成一組，兩組加起來一條不少（#2263）。
    assumed = [item for item in unsure if item.layer == "assumption"]
    here = [item for item in unsure if item not in assumed]
    assert here and assumed
    expect(page.locator('#result-tabs [data-tab="unsure"]')).to_have_text(f"不確定 {len(here)}")
    expect(page.locator("#unsure-none")).to_be_hidden()
    expect(page.locator("#unsure-assumptions > summary")).to_have_text(f"計算假設（{len(assumed)}）")
    for box, items in (("#unsure-list", here), ("#unsure-assumptions", assumed)):
        expect(page.locator(f"{box} li .rs-why > span")).to_have_text([item.short for item in items])
        expect(page.locator(f"{box} li .rs-why > small")).to_have_text([f"N{unsure.index(item) + 1}" for item in items])


def _open_one_caveat(page: Page, unsure: list[CaveatItem]) -> None:
    """點哪一條就只開那一條：看到它自己的原因、影響、做法，不跳到明細；計算假設預設收著（#2263）。"""
    page.locator('#result-tabs [data-tab="unsure"]').click()
    expect(page.locator("#unsure-assumptions")).not_to_have_attribute("open", "")
    expect(page.locator("#unsure-assumptions li").first).to_be_hidden()
    first = next(item for item in unsure if item.layer == "attention")
    page.locator("#unsure-list .rs-why").first.click()
    shown = page.locator(f'#unsure-section .rs-caveat[data-code="{first.code}"]')
    expect(shown.locator("p").first).to_be_visible()
    expect(shown.locator("p > b")).to_have_text(["影響", "做法"])
    for text in (*first.why, first.impact, first.advice):
        expect(shown).to_contain_text(text)
    expect(page.locator("#unsure-section .rs-caveat[open]")).to_have_count(1)
    expect(page.locator("#result-more")).to_be_hidden()
    page.locator("#unsure-assumptions > summary").click()
    ideal = page.locator('#unsure-assumptions .rs-caveat[data-code="ideal_source"]')
    ideal.locator("summary").click()
    expect(ideal.locator("p").first).to_be_visible()
    expect(ideal).to_contain_text(
        "未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同")


def test_a_cut_room_is_drawn_with_its_real_walls(tmp_path: Path, browser: Browser) -> None:
    """後兩角各切 0.8 m 的房間（#1450）：3D 照地板輪廓畫，六段牆各三條邊（地板、天花、直立），不是外框的 12 條。"""
    cut = _run(_with_plan(_scheme("wall-1"), _plan(back_left=BACK_CUT, back_right=BACK_CUT)),
               load_capabilities(config_path("capabilities.toml")))
    _save(tmp_path, cut)
    with _serve(tmp_path) as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
            outline = client.get(f"/api/results/{RUN_ID}").json()["plan"]["outline"]
        assert len(outline) == 6
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-room line.rs-edge")).to_have_count(18)
            expect(page.locator("#result-room circle.rs-mark")).to_have_count(3)  # 全向聲源：兩支喇叭與主位都是點
            assert errors == []
        finally:
            page.close()


def _intercept_result(page: Page, mutate: object) -> None:
    import json
    from collections.abc import Callable
    from typing import cast
    from playwright.sync_api import Route

    edit = cast(Callable[[dict[str, object]], None], mutate)

    def handle(route: Route) -> None:
        data = route.fetch().json()
        edit(data)
        route.fulfill(content_type="application/json", body=json.dumps(data, ensure_ascii=False))

    page.route(f"**/api/results/{RUN_ID}", handle)


def test_reflect_tab_picks_strongest_using_unrounded_level(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """4a 17（瀏覽器端）：資料從真的 build_result_view 來，兩條窗內反射都印 -10.0 dB（-10.04 與 -9.96），要挑後牆。"""
    from aosr.gui.result_view import build_result_view
    from aosr.scoring.contract import QualityCategory
    from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload

    evaluations = []
    for item in result.candidate.evaluations:
        payload = item.payload
        if item.category is QualityCategory.REFLECTIONS_AND_ECHO and isinstance(payload, ReflectionsAndEchoPayload):
            channels = []
            for channel in payload.channels:
                if channel.is_primary:
                    inside = sorted((path for path in channel.reflections if path.within_window),
                                    key=lambda path: path.relative_direct_delay_s)
                    assert len(inside) >= 2
                    first_id, second_id = id(inside[0]), id(inside[1])
                    updated = tuple(
                        path.model_copy(update={"broadband_level_db": -10.04, "wall_sequence": ("x0",)}) if id(path) == first_id
                        else path.model_copy(update={"broadband_level_db": -9.96, "wall_sequence": ("xL",)}) if id(path) == second_id
                        else path.model_copy(update={"broadband_level_db": -25.0}) if path.within_window
                        else path
                        for path in channel.reflections
                    )
                    channel = channel.model_copy(update={"reflections": updated})
                channels.append(channel)
            item = item.model_copy(update={"payload": payload.model_copy(update={"channels": tuple(channels)})})
        evaluations.append(item)
    changed = result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(evaluations)})})
    reflections_json = build_result_view(changed, quality_targets_path=config_path("quality_targets.toml")).model_dump(
        mode="json")["reflections"]
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            def mutate(data: dict[str, object]) -> None:
                data["reflections"] = reflections_json

            _intercept_result(page, mutate)
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="reflect"]').click()
            expect(page.locator("#reflect-chart")).to_be_visible()
            expect(page.locator(".rs-picked h3")).to_have_text("後牆")
        finally:
            page.close()


def test_reflect_tab_with_only_outside_window_path_does_not_say_none(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """4a 18：只有窗外反射時圖上畫了那一條，右邊寫「窗外」、不准寫「這一支沒有量到的反射」。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            def mutate(data: dict[str, object]) -> None:
                channels = data["reflections"]
                assert isinstance(channels, list)
                channels[0]["paths"] = [
                    {"surface_text": "", "delay_text": "25.00 毫秒", "level_text": "-12.0 dB", "level_db_raw": -12.0,
                     "azimuth_text": "180.0 度", "elevation_text": "0.0 度", "zone": "back",
                     "wall_sequence": ["後牆"], "within_window": False},
                ]
            _intercept_result(page, mutate)
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="reflect"]').click()
            page.locator('#result-response-controls [data-channel="right"]').click()
            expect(page.locator("#reflect-chart .rs-stem-group")).to_have_count(1)
            expect(page.locator(".rs-picked")).not_to_contain_text("沒有量到的反射")
            expect(page.locator(".rs-picked")).to_contain_text("窗外")
        finally:
            page.close()


def test_reflect_tab_with_only_outside_window_paths_picks_strongest(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """4a 18：只有兩條窗外反射時挑比較強的那一條，右欄寫著「窗外」。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            def mutate(data: dict[str, object]) -> None:
                channels = data["reflections"]
                assert isinstance(channels, list)
                channels[0]["paths"] = [
                    {"surface_text": "", "delay_text": "25.00 毫秒", "level_text": "-15.0 dB", "level_db_raw": -15.0,
                     "azimuth_text": "0.0 度", "elevation_text": "0.0 度", "zone": "front",
                     "wall_sequence": ["前牆"], "within_window": False},
                    {"surface_text": "", "delay_text": "30.00 毫秒", "level_text": "-11.0 dB", "level_db_raw": -11.0,
                     "azimuth_text": "180.0 度", "elevation_text": "0.0 度", "zone": "back",
                     "wall_sequence": ["後牆"], "within_window": False},
                ]
            _intercept_result(page, mutate)
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="reflect"]').click()
            page.locator('#result-response-controls [data-channel="right"]').click()
            expect(page.locator("#reflect-chart .rs-stem-group")).to_have_count(2)
            expect(page.locator(".rs-picked h3")).to_have_text("後牆")
            expect(page.locator(".rs-picked")).to_contain_text("窗外")
        finally:
            page.close()


def test_result_room_uses_speaker_setup_height_for_floorstanding_speakers(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """4a 22：落地喇叭（箱高 1.3 m、聲源高 0.9 m）的結果頁小 3D 標籤要在 1.3 m 箱頂之上，不退回書架 1.05 m。"""
    import math
    from aosr.reporting.scheme import Scheme

    doc = _scheme("wall-1").model_dump(mode="json")
    doc["source_model"] = "product_default"
    for speaker in doc["speakers"].values():
        speaker["z"] = 0.9
    doc["speaker_setup"] = {
        "kind": "floorstanding", "mount": "floor", "representative": False,
        "cabinet": {"width_m": 0.24, "depth_m": 0.32, "height_m": 1.3,
                    "acoustic_center_behind_front_m": 0.02, "acoustic_center_above_bottom_m": 0.9},
    }
    floor_result = _run(Scheme.model_validate(doc), load_capabilities(config_path("capabilities.toml")))
    _save(tmp_path, floor_result)
    with _serve(tmp_path) as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
            reply = client.get(f"/api/results/{RUN_ID}")
            assert reply.status_code == 200, reply.text
            api = reply.json()
        room = api["plan"]["room"]
        left = next(item["point"] for item in api["plan"]["speakers"] if item["role"] == "left")
        yaw, pitch = -2.35, 0.55

        def project_y(z_val: float) -> float:
            c = (room["Lx"] / 2, room["Ly"] / 2, room["Lz"] / 2)
            def turn(pt: tuple[float, float, float]) -> tuple[float, float]:
                dx, dy, dz = pt[0] - c[0], pt[1] - c[1], pt[2] - c[2]
                return (dx * math.cos(yaw) - dy * math.sin(yaw),
                        (dx * math.sin(yaw) + dy * math.cos(yaw)) * math.sin(pitch) + dz * math.cos(pitch))
            corners = [turn((room["Lx"] if i & 4 else 0.0, room["Ly"] if i & 2 else 0.0, room["Lz"] if i & 1 else 0.0))
                       for i in range(8)]
            us, vs = [p[0] for p in corners], [p[1] for p in corners]
            scale = 0.9 * min(560 / (max(us) - min(us)), 400 / (max(vs) - min(vs)))
            mv = (max(vs) + min(vs)) / 2
            return 200.0 - (turn((left["x"], left["y"], z_val))[1] - mv) * scale

        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-room text.rs-mark-word", has_text="左")).to_be_visible()
            label_y = float(page.locator("#result-room text.rs-mark-word", has_text="左").get_attribute("y") or "999")
            # SVG y 越往上越小：箱頂 1.3 m 的標籤要在 1.3 m 箱頂之上（修前照書架箱頂 1.05 m，落在更下方）。
            assert label_y < project_y(1.3 + 0.2), (label_y, project_y(1.3 + 0.25), project_y(1.05 + 0.25))
            assert api.get("speaker_setup") == doc["speaker_setup"]
        finally:
            page.close()


def test_hidden_detail_plan_separates_overlapping_labels_when_opened(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """4a agy 新-01：「全部明細」收著開頁，點開明細後 #result-plan-xy 兩個靠很近的標籤字框不重疊。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            def mutate(data: dict[str, object]) -> None:
                plan = data["plan"]
                assert isinstance(plan, dict)
                views = plan["views"]
                assert isinstance(views, dict)
                markers = views["plan"]
                assert isinstance(markers, list)
                captioned = [item for item in markers if item.get("caption")]
                assert len(captioned) >= 2
                captioned[1]["u"] = captioned[0]["u"] + 0.02
                captioned[1]["v"] = captioned[0]["v"] + 0.02
            _intercept_result(page, mutate)
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-more")).to_be_hidden()
            page.locator("#result-more-open").click()
            page.get_by_role("menuitem", name="各類結果", exact=True).click()
            expect(page.locator("#result-more")).to_be_visible()
            boxes = page.locator("#result-plan-xy g text").evaluate_all(
                "nodes => nodes.map(n => { const b = n.getBBox(); return {x: b.x, y: b.y, w: b.width, h: b.height}; })")
            assert len(boxes) >= 2
            a, b = boxes[0], boxes[1]
            overlaps = a["x"] < b["x"] + b["w"] and b["x"] < a["x"] + a["w"] and a["y"] < b["y"] + b["h"] and b["y"] < a["y"] + a["h"]
            assert not overlaps, (a, b)
        finally:
            page.close()
