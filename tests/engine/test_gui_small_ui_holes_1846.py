"""#1846 畫面小洞四條的回歸考卷（獨立新檔，Playwright 真瀏覽器與 API）。"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Route, expect

from aosr.geometry.shoebox import Room
from aosr.gui.room_search import RoomSearchRefused, adopt_room, stage_one_snapshot
from aosr.gui.zone_design import DesignSettings
from aosr.materials.library import builtin_entries
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import refit_walls
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave, open_zone_page
from tests.engine._input_step import show_setup_tab, show_step
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_plan_shape_browser import _open_range, _set_pair
from tests.engine.test_gui_room_search_adopt import _setup_real_adopt_app
from tests.engine.test_gui_room_search_adopt_corners import _front_cut_user_4000, _seed_finished_search
from tests.engine.test_gui_zone_overview_browser import SAMPLE, SAMPLE_DESIGN
from tests.engine.test_gui_zone_overview_tasks_browser import _prepare as _prepare_overview, _settled as _settled_overview

Doc = dict[str, object]


def test_1846_5_switching_back_to_rectangle_drops_corner_ranges_from_search(
    tmp_path: Path, browser: Browser,
) -> None:
    """#1846 第 5 條：多角形填完切角範圍再切回「長方形」後，planRanges() 必須清空，按搜尋送出的請求也不准再帶切角範圍。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")

        page.locator("#room-plan").click()
        _set_pair(page, "front-end", "0.6", "1.2")
        _set_pair(page, "front-side", "0.6", "1.2")
        assert page.evaluate("window.planRanges()") == {
            "front_corner_end_m": {"low": 0.6, "high": 1.2},
            "front_corner_side_m": {"low": 0.6, "high": 1.2},
        }
        expect(page.locator("#room-search")).to_have_text("確認，開始搜房型")

        page.locator("#room-box").click()
        expect(page.locator("#plan-shape")).to_be_hidden()
        expect(page.locator("#room-box")).to_have_attribute("aria-pressed", "true")
        assert page.evaluate("scheme.scene.plan ?? null") is None
        assert page.evaluate("window.planRanges()") == {}
        expect(page.locator("#room-search")).to_have_text("確認，算這間房")

        page.locator("#room-max-Lx").fill("8.5")
        page.locator("#room-max-Lx").blur()
        expect(page.locator("#room-search")).to_have_text("確認，開始搜房型")

        sent: list[object] = []

        def fake_search(route: Route) -> None:
            sent.append(json.loads(route.request.post_data or "null"))
            route.fulfill(status=409, content_type="application/json", body=json.dumps({"error": "考卷攔下：不真的開跑"}))

        page.route("**/room-search", fake_search)
        page.locator("#room-search").click()
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert sent == [{"room_range": {"Lx": {"low": 7, "high": 8.5}}, "budget": 150}]
        assert watched.page_errors == []
        assert all("409" in text for text in watched.console_errors), watched.console_errors


def test_1846_6_zone_overview_search_button_disabled_while_normal_run_active(
    tmp_path: Path, browser: Browser,
) -> None:
    """#1846 第 6 條：方案已有最佳化材料區、普通計算仍在跑時，分區總覽「開始挑材料」必須停用並顯示等這一次算完，共用入口也擋下；停算後立即恢復。"""
    script = tmp_path / "sleep-runner.py"
    script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    _prepare_overview(data, SAMPLE_DESIGN)
    headers = {"Content-Type": "application/json"}

    with _serve(data, (sys.executable, str(script))) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        try:
            _opened(page, SAMPLE)
            show_step(page, "03")
            expect(page.locator("#zone-to-search")).to_be_enabled()

            page.locator("#calculate").click()
            page.wait_for_function("Boolean(formRunning())")
            expect(page.locator("#zone-to-search")).to_be_disabled()
            expect(page.locator("#zone-to-search-note")).to_have_text("等這一次算完")

            open_zone_page(page)
            _settled_overview(page)
            search_btn = page.locator("#zone-page-search")
            expect(search_btn).to_be_visible()
            expect(search_btn).to_be_disabled()
            expect(page.locator("#zone-page-search-why")).to_have_text("等這一次算完")

            # 共用入口 sendToSearch() 直接被叫時也不准送出存檔或跳去搜尋頁。
            put_requests: list[str] = []
            page.on("request", lambda req: put_requests.append(req.url) if req.method == "PUT" else None)
            page.evaluate("sendToSearch()")
            page.wait_for_timeout(150)
            assert put_requests == []
            assert page.evaluate("location.pathname") == "/"
            expect(page.locator("#zone-page-note")).to_contain_text("正在算")

            # 在總覽開著時停止計算，按鈕必須跟著恢復可按。
            running = page.request.get(f"{base}/api/runs").json()["running"]
            assert running
            for state in running:
                page.request.post(f"{base}/api/runs/{state['run_id']}/stop", data="{}", headers=headers)
            page.wait_for_function("!formRunning()")
            expect(search_btn).to_be_enabled()
            expect(page.locator("#zone-page-search-why")).to_have_count(0)
            _assert_quiet(watched)
        finally:
            for state in page.request.get(f"{base}/api/runs").json()["running"]:
                page.request.post(f"{base}/api/runs/{state['run_id']}/stop", data="{}", headers=headers)


def test_1846_7_adopt_enlarged_room_compares_gap_scattering_on_frequency_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1846 第 7 條：原方案空白散射為單值 0.4、候選空白為各頻帶皆 0.4，房長放大需補新空白時必須採用成功；頻率軸真的不同（1000 Hz 為 0.9）仍要拒絕。"""
    base_user = _front_cut_user_4000("adopt-gap-scattering-equal")
    doc = copy.deepcopy(base_user.model_dump(mode="json"))
    scene = cast(Doc, doc["scene"])
    scene.pop("plan", None)
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    for zone in zones["y0"]:
        if str(zone.get("id", "")).startswith("auto"):
            zone["scattering"] = {"value": 0.4, "source": "考卷單值"}
    user = Scheme.model_validate(doc)

    # 候選房長由 7.0 m 增至 7.5 m（必須補新空白），把候選 y0 空白的散射改寫成頻帶格式（各帶皆 0.4）。
    snap = stage_one_snapshot(user, library=builtin_entries())
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(
        update={"room_m": Room(user.scene.room_m.Lx + 0.5, user.scene.room_m.Ly, user.scene.room_m.Lz)},
    )})
    moved, short = refit_walls(projected, snap, plan_searched=False)
    assert short == 0.0
    cand_doc = copy.deepcopy(moved.model_dump(mode="json"))
    cand_zones = cast(dict[str, list[Doc]], cast(Doc, cand_doc["scene"])["surface_zones_by_wall"])
    for zone in cand_zones["y0"]:
        if str(zone.get("id", "")).startswith("auto"):
            zone["scattering"] = {
                "bands": [{"frequency_hz": 125.0, "value": 0.4}, {"frequency_hz": 4000.0, "value": 0.4}],
                "source": "考卷頻帶等值",
            }
    candidate = Scheme.model_validate(cand_doc)

    adopted = adopt_room(user, candidate, library=builtin_entries())
    assert adopted.scene.room_m.Lx == pytest.approx(user.scene.room_m.Lx + 0.5)

    client, job_id, trial = _setup_real_adopt_app(tmp_path / "ok", monkeypatch, user, candidate)
    reply = client.post(
        f"/api/search-jobs/{job_id}/rooms/{trial}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_id, "scheme": user.model_dump(mode="json")},
    )
    assert reply.status_code == 200, reply.text

    # 反例：候選在頻帶鏡像法用的 1000 Hz 散射改為 0.9，必須在補新空白比較時被拒絕（409）。
    diff_doc = copy.deepcopy(cand_doc)
    diff_zones = cast(dict[str, list[Doc]], cast(Doc, diff_doc["scene"])["surface_zones_by_wall"])
    for zone in diff_zones["y0"]:
        if str(zone.get("id", "")).startswith("auto"):
            zone["scattering"] = {
                "bands": [
                    {"frequency_hz": 999.5, "value": 0.4},
                    {"frequency_hz": 1000.0, "value": 0.9},
                    {"frequency_hz": 1000.5, "value": 0.4},
                ],
                "source": "考卷頻帶不等",
            }
    diff_candidate = Scheme.model_validate(diff_doc)
    with pytest.raises(RoomSearchRefused, match="重新搜尋"):
        adopt_room(user, diff_candidate, library=builtin_entries())

    client_diff, job_diff, trial_diff = _setup_real_adopt_app(tmp_path / "diff", monkeypatch, user, diff_candidate)
    reply_diff = client_diff.post(
        f"/api/search-jobs/{job_diff}/rooms/{trial_diff}/adopt",
        json={"scheme_id": user.scheme_id, "job_id": job_diff, "scheme": user.model_dump(mode="json")},
    )
    assert reply_diff.status_code == 409, reply_diff.text
    assert "重新搜尋" in reply_diff.json()["error"]


def test_1846_8_adopt_uncut_candidate_saves_without_plan_and_reopens_as_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, browser: Browser,
) -> None:
    """#1846 第 8 條（補強 #1814）：原房切前角且未挑任何角（picked_corners=[]），在真瀏覽器採用沒切角的長方形候選後走真正存檔與重新開檔，
    磁碟與重開畫面都不准留有全零平面。"""
    user = _front_cut_user_4000("adopt-uncut-save-reopen")
    design = DesignSettings(scheme_id=user.scheme_id, picked_corners=())
    snap = stage_one_snapshot(user, library=builtin_entries(), settings=design)
    projected = snap.model_copy(update={"scene": snap.scene.model_copy(update={"plan": None})})
    moved, short = refit_walls(projected, snap, plan_searched=True)
    assert short == 0.0
    candidate = Scheme.model_validate(moved.model_dump(mode="json"))

    data_dir = tmp_path / "web"
    _seed_finished_search(data_dir, tmp_path / "work", monkeypatch, user, candidate, design=design)
    scheme_path = data_dir / "schemes" / f"{user.scheme_id}.json"

    with _serve(data_dir) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, user.scheme_id)
        no_autosave(page)
        expect(page.locator("#room-plan")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#to-step-02")).to_have_text("用第 1 間，下一步")

        with (
            page.expect_response(
                lambda res: res.request.method == "PUT" and res.url.endswith(f"/api/schemes/{user.scheme_id}")
            ) as put_reply,
            page.expect_request(lambda req: "/search-start?" in req.url),
        ):
            page.locator("#to-step-02").click()

        assert put_reply.value.status == 200, put_reply.value.text()
        saved_doc = cast(Doc, json.loads(scheme_path.read_text(encoding="utf-8")))
        assert "plan" not in cast(Doc, saved_doc["scene"])

        page.goto(f"{base}/?scheme={user.scheme_id}", wait_until="domcontentloaded")
        _opened(page, user.scheme_id)
        assert page.evaluate("scheme.scene.plan ?? null") is None
        expect(page.locator("#room-box")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#room-plan")).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#plan-shape")).to_be_hidden()
        assert watched.page_errors == []
