"""#1092 分區結果頁走正式網頁行程（貼棉那一區要雙精度讀回，pytest 本身不開雙精度，見 tests/engine/conftest.py）。

一題真瀏覽器走完整條路：查附表（GET）不開算；打開設計的結果頁先看到逐區表，原牆沒有可比的那一份，頁面自己開一次
（原牆自動算，KKT 12-01，沒有按鈕），正式網頁行程開正式計算（真算，不替身），第一層原牆那一行只寫「原牆還在算」；
算完這一節自己換成改善多少，數字等於拿兩份結果檔獨立算的那一份，第一層每一格寫「原牆 → 貼後」。
算好之後再改檔走過其餘狀態：較舊的紀錄不蓋掉最新的、基準方案對不上、基準或設計在正式讀回被拒收、舊版物理、讀不出、沒算完。
另一題只打入口：整面一區的結果沒有這一節、舊版物理的設計不給開、原方案切線劃過設計的一區照實拒收、原方案不在了、
設計設定讀壞了都照講。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import cast

import httpx
import pytest
from playwright.sync_api import Browser, Page, expect
from starlette.testclient import TestClient

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_result import derive_baseline, improvement
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._construction_gui_server import real_server
from tests.engine._zone_result_cases import lab_entry, mounted, original_x0, real_design, real_result, shared_gui_xdg_cache_home
from tests.engine._zoned_report_cases import small_scheme, split_x0, with_x0
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_scheme_pipeline import shared_control_result
from aosr.materials.construction_models import ConstantImpedance

DESIGN_RUN, OLD_RUN, WHOLE_RUN, SHARED_RUN = "d" * 32, "e" * 32, "f" * 32, "c" * 32


@pytest.fixture(scope="module")
def design_text(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> str:
    return real_design(tmp_path_factory, worker_id)


def _put(folder: Path, run_id: str, text: str) -> None:
    (folder / "results").mkdir(exist_ok=True)
    (folder / "results" / f"{run_id}.json").write_text(text, encoding="utf-8")


def _runs(folder: Path) -> list[Path]:
    return sorted((folder / "runs").glob("*.json"))


@pytest.mark.parametrize(("status", "words"), [
    ("failed", "原牆上一次沒算完。"),
    ("stopped", "原牆上一次的計算已停止。"),
])
def test_baseline_that_did_not_finish_uses_plain_words(
        tmp_path: Path, design_text: str, status: str, words: str) -> None:
    _put(tmp_path, DESIGN_RUN, design_text)
    design = SchemeResult.model_validate_json(design_text)
    baseline = derive_baseline(design.scheme).scheme
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        (tmp_path / "runs" / f"{OLD_RUN}.json").write_text(json.dumps({
            "run_id": OLD_RUN, "status": status, "scheme_id": baseline.scheme_id, "started_at": 1,
            "physics_identity": design.physics_identity, "attempt": 2, "stderr_path": str(tmp_path / "missing.stderr"),
        }), encoding="utf-8")
        reply = client.get(f"/api/results/{DESIGN_RUN}/zones")
    assert reply.status_code == 200, reply.text
    assert (reply.json()["state"], reply.json()["auto_start"]) == ("failed", False)
    assert reply.json()["state_text"] == words


@pytest.mark.parametrize(("fault", "reason"), [
    ("scattering", "原方案「before」讀不進來：前牆散射係數：要在 0 到 1 之間"),
    ("purpose", "原方案「before」讀不進來：方案用途：缺這一格"),
])
def test_result_rejects_an_invalid_original_with_the_same_reason_as_material_change(
        tmp_path: Path, design_text: str, fault: str, reason: str) -> None:
    original = small_scheme().model_dump(mode="json") | {"scheme_id": "before"}
    if fault == "scattering":
        scene = original["scene"]
        scene["scattering_by_wall"] = dict.fromkeys(scene["impedance_pa_s_per_m_by_wall"], 0.2) | {"x0": 1.2}
    else:
        del original["purpose"]
    design = SchemeResult.model_validate_json(design_text).scheme
    settings = DesignSettings(scheme_id=design.scheme_id, original_scheme_id="before")
    _put(tmp_path, DESIGN_RUN, design_text)

    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        (tmp_path / "schemes" / "before.json").write_text(json.dumps(original))
        (tmp_path / "designs" / f"{design.scheme_id}.json").write_text(settings.model_dump_json())
        change = client.post("/api/zone-material", json={"scheme": design.model_dump(mode="json"), "wall": "x0", "zone": "a",
                                                       "choice": "original", "original_scheme_id": "before"})
        result = client.get(f"/api/results/{DESIGN_RUN}/zones")

    assert (change.status_code, change.json()["error"]) == (400, reason)
    assert result.status_code == 200, result.text
    assert (result.json()["state"], result.json()["state_text"]) == ("refused", change.json()["error"])


def test_zone_page_lists_zones_then_computes_the_baseline_and_shows_the_improvement(
        tmp_path: Path, browser: Browser, design_text: str,
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    design = SchemeResult.model_validate_json(design_text)
    _put(tmp_path, DESIGN_RUN, design_text)
    with real_server(tmp_path, xdg_cache_home=shared_gui_xdg_cache_home(tmp_path_factory, worker_id)) as base, _open(browser, base) as watched:
        page = watched.page
        _nothing_started_by_looking(base, tmp_path)
        _open_and_wait_for_start(page, base)
        expect(page.locator("#zone-result")).to_be_visible(timeout=180_000)
        expect(page.locator("#zone-rows tr")).to_have_count(1 + 7)
        # 第一屏（#1134）：標題寫方案名、開頭一句房間摘要、計算時間收在技術細節裡；改善表排在逐區表前面。
        expect(page.locator("#page-title")).to_have_text(f"計算結果：「{design.scheme.scheme_id}」")
        expect(page.locator("#room-line")).to_contain_text("公尺；貼了吸音材料：")
        expect(page.locator("#timings")).to_be_hidden()
        assert page.locator("#zone-result h3").all_inner_texts()[0].startswith("改善多少")
        expect(page.locator('#zone-rows tr[data-changed="true"]')).to_have_count(1)
        expect(page.locator('#zone-rows tr[data-changed="true"]')).to_contain_text("拆掉這一區加貼的層")
        # 材料先寫名字、參數收在細節（#1119）：改過的那一列名字照實標依參數組名、基準寫原牆；參數沒展開時看不到。
        changed = page.locator('#zone-rows tr[data-changed="true"]')
        expect(changed.locator("td").nth(4)).to_contain_text("多孔層 50 mm（流阻 19,100 Pa·s/m²）（依參數組名），貼在原牆上")
        expect(changed.locator("td").nth(5)).to_contain_text("原牆（固定阻抗 ")
        expect(changed.locator("details")).to_have_count(2)
        expect(changed.locator("details").first.locator("div")).to_be_hidden()
        changed.locator("details summary").first.click()
        expect(changed.locator("details").first.locator("div")).to_contain_text("層厚度 0.05 m")
        _first_layer(page, baseline_done=False)
        with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
            running = client.get(f"/api/results/{DESIGN_RUN}/zones").json()
            assert (running["state"], running["running"], running["can_start"], running["auto_start"], running["verdict"]) == (
                "running", True, False, False, {"text": "原牆還在算，先不推薦", "recommend": None, "waiting": True})
            assert len(_runs(tmp_path)) == 1  # 頁面只開一次
            assert client.post(f"/api/results/{DESIGN_RUN}/zones/baseline", json={}).status_code == 409
        expect(page.locator("#zone-improvement tr.zone-total")).to_be_visible(timeout=600_000)
        _first_layer(page, baseline_done=True)
        (run,) = _runs(tmp_path)
        baseline = SchemeResult.model_validate_json((tmp_path / "results" / f"{run.stem}.json").read_bytes())
        assert baseline.scheme == derive_baseline(design.scheme).scheme
        expected = improvement(design, baseline, load_quality_targets(config_path("quality_targets.toml")))
        assert expected.total is not None
        shown = page.locator("#zone-improvement tr").all_inner_texts()[1:]
        assert [line.split("\t") for line in shown] == [
            [row.category, row.baseline, row.design, row.change] for row in (*expected.rows, expected.total)]
        verdicts = page.locator("#zone-improvement td[data-verdict]").evaluate_all(
            "cells => cells.map(cell => cell.dataset.verdict)")
        assert verdicts == [row.verdict for row in (*expected.rows, expected.total)]
        # 這一份兩邊都沒有「鋼板直接貼在棉上」的構造（#1208 第 3 支）：改善表沒有那一塊說明、沒有小標籤。
        assert expected.reference_only is None and page.locator("#zone-result .ref-note, #zone-result .ref-tag").count() == 0
        if os.environ.get("AOSR_SHOTS"):
            page.locator("#zone-result").screenshot(path=str(Path(os.environ["AOSR_SHOTS"]) / "vpr-stage3-plain-improvement.png"))
        expect(page.locator("#zone-baseline-link a")).to_have_attribute("href", f"/results/{run.stem}")
        with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
            assert _checked_verdict(page, client.get(f"/api/results/{DESIGN_RUN}/zones").json()) == expected.model_dump(mode="json")
            assert client.post(f"/api/results/{DESIGN_RUN}/zones/baseline", json={}).status_code == 409
            assert len(_runs(tmp_path)) == 1
            assert watched.page_errors == [] and watched.console_errors == []
            _shared_with_another_name(tmp_path, client, run, expected.model_dump(mode="json"))
            _later_states(tmp_path, client, run, expected.model_dump(mode="json"))


def _checked_verdict(page: Page, document: dict[str, object]) -> object:
    """第一句開頭就是伺服器那一句結論，挑方案那一塊的推薦跟它同一邊（#2166）；回這一份附表的改善表。"""
    verdict, changes = cast(dict[str, object], document["verdict"]), cast(dict[str, object], document["improvement"])
    words = {"original": "推薦維持原牆", "design": "推薦這次貼法"}[str(verdict["recommend"])]
    assert verdict["text"] == f"{changes['total_text']}，{words}" and verdict["waiting"] is False
    expect(page.locator("#result-headline")).to_contain_text(f"{verdict['text']}。")
    expect(page.locator("#result-choices [data-recommended=true] b")).to_have_text(words.removeprefix("推薦"))
    return changes


def _open_and_wait_for_start(page: Page, base: str, run_id: str = DESIGN_RUN) -> None:
    """打開結果頁，等頁面自己送的那一次開算（POST）回來，而且是 200。"""
    # 冷的網頁行程第一次讀回這一份要編譯重評（本機 16.7 秒、熱的 7.4 秒；雲端搶核時超過導覽等網路靜下來的 30 秒，
    # 11-11 shard-c 紅過）：導覽只等頁面本身，讀回交給下面有寬限的等待。頁面自己送的那一次開算要等它回來再查附表
    # （雲端搶核時查得比它早，看到的還是「還沒算」，12-01 shard-c 紅過）。
    # 收尾（#2052）：等 POST 回來才確定計算紀錄檔已經寫好，退出 real_server 時 _stop_calculations 才停得到這一筆自動基準計算。
    with page.expect_response(lambda reply: reply.url.endswith(f"/api/results/{run_id}/zones/baseline")
                              and reply.request.method == "POST", timeout=180_000) as posted:
        page.goto(f"{base}/results/{run_id}", wait_until="domcontentloaded")
    assert posted.value.status == 200, posted.value.text()


def _nothing_started_by_looking(base: str, folder: Path) -> None:
    """查附表（GET）不開算：回「還沒算、該自己開」，開算是頁面打開後自己送的那一次。"""
    with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
        before = client.get(f"/api/results/{DESIGN_RUN}/zones").json()
    assert (before["state"], before["can_start"], before["auto_start"]) == ("none", True, True), before
    assert _runs(folder) == []


def _first_layer(page: Page, *, baseline_done: bool) -> None:
    """第一層（#1342 設計稿 IA04）：總覽一行寫貼幾塊、多少面積；施工表改過的那一區一行、3D 塗一塊。整頁沒有開算原牆的按鈕。
    原牆在算：原牆那一行只寫「原牆還在算」，五格只有貼後的數字、不逐格講原牆；算好了那一行講一次怎麼讀，
    五格每一格「原牆 → 貼後」，原牆那個數字等於原牆那一份結果頁的同一格（主位頻響多疊原牆那幾條虛線）。"""
    expect(page.locator("#result-overview")).to_contain_text("貼 1 塊（1.0 m²）")
    expect(page.locator("#build-list tr")).to_have_count(1 + 1)
    expect(page.locator("#result-room polygon")).to_have_count(1)
    expect(page.get_by_role("button", name="算原牆")).to_have_count(0)
    expect(page.get_by_role("button", name="算原牆基準")).to_have_count(0)
    cards = page.locator("#result-figures .rs-figure")
    if not baseline_done:
        expect(page.locator("#baseline-say")).to_have_text("原牆還在算", timeout=60_000)
        expect(cards.locator(".rs-before")).to_have_count(0)
        assert all("原牆" not in text for text in cards.all_inner_texts())
        _shot(page, "baseline-auto-running.png")
        return
    expect(page.locator("#baseline-box")).to_have_attribute("data-state", "done")
    expect(page.locator("#baseline-say")).to_have_text("每一格：原牆 → 貼後 · 頻響虛線＝原牆", timeout=120_000)
    expect(cards.locator(".rs-before")).to_have_count(cards.count())
    expect(cards.locator(".rs-arrow")).to_have_text(["→"] * cards.count())
    baseline_id = page.evaluate("() => document.querySelector('#zone-baseline-link a').getAttribute('href').split('/').pop()")
    baseline_url = f"{page.url.split('/results/')[0]}/api/results/{baseline_id}"
    assert page.evaluate("(url) => performance.getEntriesByName(url).length", baseline_url) == 0
    reply = httpx.get(baseline_url, trust_env=False, timeout=120).json()
    before = {figure["key"]: figure["value_text"] for figure in reply["summary"]["figures"]}
    keys = cards.evaluate_all("nodes => nodes.map(node => node.dataset.key)")
    expect(cards.locator(".rs-before")).to_have_text([before[key] for key in keys])
    _shot(page, "baseline-auto-done.png")


def _shot(page: Page, name: str) -> None:
    """第一層那一塊（左圖右欄整塊）的截圖（有給 AOSR_SHOTS 才存）。"""
    if shots := os.environ.get("AOSR_SHOTS"):
        page.locator("#rs-cols").screenshot(path=str(Path(shots) / name))


def _tampered(document: dict[str, object]) -> str:
    """格式照樣讀得進來、正式讀回才拒收的一份：逐點表第一點的頻率跟宣告的低頻軸差 0.001 Hz。"""
    changed = json.loads(json.dumps(document))
    changed["pairs"][0]["report"]["points"][0]["frequency_hz"] += 0.001
    return json.dumps(changed)


def _renamed(value: object, old: str, new: str) -> object:
    """整份結果裡等於舊方案名的值都換成新名字（方案、候選包幾處都帶名字，要一致才讀得進來）。"""
    if isinstance(value, dict):
        return {key: _renamed(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [_renamed(item, old, new) for item in value]
    return new if value == old else value


def _shared_with_another_name(folder: Path, client: httpx.Client, run: Path, expected: object) -> None:
    """#1128：另一個名字、內容相同的設計（存成方案的那一份跟另存的那一份）推出逐欄一樣的原牆基準，直接共用算好的那一次：
    不再開算（2-6c 照樣重算多花 20.8 分）、改善數字一樣、講共用了哪一份；代號尾巴相同但內容不同的照樣拒收。"""
    original = json.loads((folder / "results" / f"{DESIGN_RUN}.json").read_text(encoding="utf-8"))
    document = _renamed(original, str(original["scheme"]["scheme_id"]), "renamed-copy")
    _put(folder, SHARED_RUN, json.dumps(document))
    renamed = SchemeResult.model_validate(document)
    assert derive_baseline(renamed.scheme).scheme.scheme_id != derive_baseline(
        SchemeResult.model_validate_json((folder / "results" / f"{DESIGN_RUN}.json").read_bytes()).scheme).scheme.scheme_id
    zones = f"/api/results/{SHARED_RUN}/zones"
    shared = client.get(zones).json()
    assert (shared["state"], shared["baseline_run_id"], shared["can_start"]) == ("done", run.stem, False), shared
    assert shared["improvement"] == expected
    record = json.loads(run.read_text(encoding="utf-8"))
    assert "共用它算好的那一次" in shared["state_text"] and str(record["scheme_id"]) in shared["state_text"]
    assert client.post(f"{zones}/baseline", json={}).status_code == 409
    assert len(_runs(folder)) == 1
    # 尾巴相同、內容不同（算好的那一份被換成設計自己那一份，讀得進來）：照樣拒收、要重算，不因為代號像就收。
    result_path = folder / "results" / f"{run.stem}.json"
    stored = result_path.read_text(encoding="utf-8")
    result_path.write_text(json.dumps(original), encoding="utf-8")
    refused = client.get(zones).json()
    assert (refused["state"], refused["can_start"], refused["improvement"]) == ("baseline_rejected", True, None), refused
    assert "跟這一次推出來的不一樣" in refused["state_text"], refused["state_text"]
    result_path.write_text(stored, encoding="utf-8")
    (folder / "results" / f"{SHARED_RUN}.json").unlink()


def _later_states(folder: Path, client: httpx.Client, run: Path, expected: object) -> None:
    """算好之後的幾格（改檔模擬，不再真算）。

    多一筆較舊的同方案紀錄不換掉最新那一筆；基準方案跟這一次推出來的不一樣、基準或設計格式讀得進來卻在正式讀回
    被拒收，都照講、不出數字；舊版物理、讀不出來、上一次沒算完，都要重算。
    """
    zones = f"/api/results/{DESIGN_RUN}/zones"
    record = json.loads(run.read_text(encoding="utf-8"))
    older = record | {"run_id": "0" * 32, "status": "failed", "exit_code": 1,
                      "started_at": float(record["started_at"]) - 60}
    (folder / "runs" / f"{'0' * 32}.json").write_text(json.dumps(older), encoding="utf-8")
    kept = client.get(zones).json()
    assert (kept["state"], kept["baseline_run_id"], kept["improvement"]) == ("done", run.stem, expected)
    result_path = folder / "results" / f"{run.stem}.json"
    stored = json.loads(result_path.read_text(encoding="utf-8"))
    design_path = folder / "results" / f"{DESIGN_RUN}.json"
    design_text = design_path.read_text(encoding="utf-8")
    # 基準位置放一份完整合格、同版物理、但方案不是這一次推出來的那一份的結果（設計自己那一份）。
    for text, words in ((design_text, "跟這一次推出來的不一樣"), (_tampered(stored), "讀回時被拒收")):
        result_path.write_text(text, encoding="utf-8")
        view = client.get(zones).json()
        assert (view["state"], view["can_start"], view["improvement"]) == ("baseline_rejected", True, None), view
        assert words in view["state_text"], view["state_text"]
    result_path.write_text(json.dumps(stored), encoding="utf-8")
    design_path.write_text(_tampered(json.loads(design_text)), encoding="utf-8")
    view = client.get(zones).json()
    assert (view["state"], view["can_start"], view["improvement"]) == ("cannot_compare", False, None), view
    assert "設計結果讀回時被拒收" in view["state_text"]
    design_path.write_text(design_text, encoding="utf-8")
    for text, state, words in ((json.dumps(stored | {"physics_identity": "phys-v1:" + "0" * 64}), "baseline_stale", "舊版物理"),
                               ("{}", "baseline_rejected", "讀不出來")):
        result_path.write_text(text, encoding="utf-8")
        view = client.get(f"/api/results/{DESIGN_RUN}/zones").json()
        assert (view["state"], view["can_start"], view["improvement"]) == (state, True, None) and words in view["state_text"]
        assert view["auto_start"] is True
    # 頁面跟著較舊那筆算好的（結果讀不出），較新一筆是第 2 次也沒算成：次數照全部紀錄的最大值，不再自己開（astra #1）。
    newer = folder / "runs" / f"{'1' * 32}.json"
    newer.write_text(json.dumps(record | {"run_id": "1" * 32, "status": "failed", "exit_code": 1, "attempt": 2,
                                          "started_at": float(record["started_at"]) + 60}), encoding="utf-8")
    capped = client.get(zones).json()
    assert (capped["state"], capped["baseline_run_id"], capped["auto_start"]) == ("baseline_rejected", run.stem, False), capped
    newer.unlink()
    run.write_text(json.dumps(record | {"status": "failed", "exit_code": 1}), encoding="utf-8")
    failed = client.get(zones).json()
    assert (failed["state"], failed["can_start"]) == ("failed", True) and "沒算完" in failed["state_text"]
    # 沒算成的那一份頁面自動再開一次（第 2 次）；過期的請求（帶來的那一筆跟現在不同，另一個分頁剛開過）不開（astra #2）。
    assert failed["auto_start"] is True
    count = len(_runs(folder))
    for seen in ("2" * 32, None):
        assert client.post(f"{zones}/baseline", json={"seen": seen}).status_code == 409
    assert len(_runs(folder)) == count
    # 第 2 次也沒算成、或使用者自己停掉的：不再自己開，照講原因。
    for extra in ({"status": "failed", "exit_code": 1, "attempt": 2}, {"status": "stopped", "exit_code": -15}):
        run.write_text(json.dumps(record | extra), encoding="utf-8")
        again = client.get(zones).json()
        assert (again["state"], again["can_start"], again["auto_start"]) == ("failed", True, False), again
        assert client.post(f"{zones}/baseline", json={"seen": run.stem}).status_code == 409
    assert len(_runs(folder)) == count


def test_zone_routes_refuse_whole_walls_old_physics_cut_originals_and_missing_originals(
        tmp_path: Path, design_text: str, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    design = SchemeResult.model_validate_json(design_text)
    old = json.loads(design_text) | {"physics_identity": "phys-v1:" + "0" * 64}
    _put(tmp_path, OLD_RUN, json.dumps(old))
    _put(tmp_path, WHOLE_RUN, shared_control_result(tmp_path_factory, worker_id, "wall-1").model_dump_json())
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / f"{design.scheme.scheme_id}.json").write_text(design.scheme.model_dump_json())
    other = ConstantImpedance(impedance_pa_s_m=2000.0)
    cut = with_x0((RectangleZone(area="rectangle", id="l", u_m=(0.0, 1.0), v_m=(0.0, 1.5), material=other),
                   RectangleZone(area="rectangle", id="r", u_m=(1.0, 2.0), v_m=(0.0, 1.5), material=original_x0())))
    (tmp_path / "schemes" / "orig.json").write_text(
        Scheme.model_validate(cut.model_dump(mode="json") | {"scheme_id": "orig"}).model_dump_json())
    zones, start = (f"/api/results/{OLD_RUN}/zones", f"/api/results/{OLD_RUN}/zones/baseline")
    with real_server(tmp_path, xdg_cache_home=shared_gui_xdg_cache_home(tmp_path_factory, worker_id)) as base, httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
        whole = client.get(f"/api/results/{WHOLE_RUN}/zones").json()
        assert whole["zoned"] is False and whole["rows"] == [] and whole["state"] is None
        assert client.post(f"/api/results/{WHOLE_RUN}/zones/baseline", json={}).status_code == 409
        assert client.get(f"/api/results/{'a' * 32}/zones").status_code == 404
        assert client.get("/api/results/not-a-run/zones").status_code == 400
        stale = client.get(zones).json()
        assert stale["state"] == "design_stale" and not stale["can_start"] and "舊版程式算的" in stale["state_text"]
        assert client.post(start, json={}).status_code == 409
        six = Scheme.model_validate(small_scheme().model_dump(mode="json") | {"scheme_id": "orig6"})
        (tmp_path / "schemes" / "orig6.json").write_text(six.model_dump_json())
        pointed = DesignSettings(scheme_id=design.scheme.scheme_id, original_scheme_id="orig6").model_dump(mode="json")
        assert client.put(f"/api/designs/{design.scheme.scheme_id}", json=pointed).status_code == 200
        laid = client.get(zones).json()  # 六個數字的原方案照它的牆鋪（不用表單外重建材料），逐區表照出
        assert laid["state"] == "design_stale" and any("照原方案「orig6」" in row["baseline_source"] for row in laid["rows"])
        settings = DesignSettings(scheme_id=design.scheme.scheme_id, original_scheme_id="orig")
        saved = client.put(f"/api/designs/{design.scheme.scheme_id}", json=settings.model_dump(mode="json"))
        assert saved.status_code == 200, saved.text
        refused = client.get(zones).json()
        assert refused["state"] == "refused" and "劃過設計的「b」" in refused["state_text"] and not refused["can_start"]
        assert {(row["baseline"], row["baseline_source"]) for row in refused["rows"]} == {("—", "—")}
        assert client.post(start, json={}).status_code == 409
        (tmp_path / "schemes" / "orig.json").unlink()
        gone = client.get(zones).json()
        assert gone["state"] == "refused" and "讀不到或不在了" in gone["state_text"]
        saved_path = tmp_path / "designs" / f"{design.scheme.scheme_id}.json"
        saved_path.write_text(json.dumps(settings.model_dump(mode="json") | {"zones": {"x0": {"a": {"mode": "bad"}}}}))
        broken = client.get(zones).json()  # 審查第 1 條：讀壞的設定拿不準有沒有指原方案，不准改用拆加貼層
        assert (broken["state"], broken["can_start"]) == ("refused", False) and "設計設定讀不出來" in broken["state_text"]
        assert client.post(start, json={}).status_code == 409
        for target, code, words in (("orig", 200, "設計設定已儲存"), (design.scheme.scheme_id, 400, "不能是這一份自己")):
            body = DesignSettings(scheme_id=design.scheme.scheme_id, original_scheme_id=target).model_dump(mode="json")
            response = client.put(f"/api/designs/{design.scheme.scheme_id}", json=body)
            assert response.status_code == code and words in response.text, response.text
    assert _runs(tmp_path) == []


# ---- 結果頁看得出實測還是模擬、出處在名字底下、實測表收起來（#1082 段 2-9）----

MEASURED_RUN = "c" * 32


@pytest.fixture(scope="module")
def measured_text(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> str:
    """x0 的 a 區固定成材料庫那一張實測表（物理那一份）、b 區貼一層棉（依參數組名的模擬構造）；真算。"""
    design = with_x0(split_x0(lab_entry().surface_material(), mounted(original_x0())))
    scheme = Scheme.model_validate(design.model_dump(mode="json") | {"scheme_id": "zone-measured"})
    return real_result(tmp_path_factory, worker_id, "zone-result-measured-design", scheme)


def test_zone_rows_say_measured_or_simulated_with_the_source_under_the_name(
        tmp_path: Path, browser: Browser, measured_text: str,
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """抓 109 示範的結果頁：選了材料庫實測表的那一列沒有「實測」標語、出處與網址在「參數」展開後逐列數字的最後面；
    搜尋或貼上去的層也看不出是模擬的。逐列數字要收在自己那一層、預設收起來。"""
    from aosr.gui.material_editor import user_library_path
    from aosr.materials.library import dump_user_library

    _put(tmp_path, MEASURED_RUN, measured_text)
    user_library_path(tmp_path).write_text(dump_user_library((lab_entry(),)), encoding="utf-8")
    with real_server(tmp_path, xdg_cache_home=shared_gui_xdg_cache_home(tmp_path_factory, worker_id)) as base, _open(browser, base) as watched:
        page = watched.page
        _open_and_wait_for_start(page, base, MEASURED_RUN)
        expect(page.locator("#zone-result")).to_be_visible(timeout=180_000)
        rows = page.locator("#zone-rows tr")
        table_row = rows.filter(has_text="實驗室實測板（考卷）")
        cell = table_row.locator("td").nth(4)
        expect(cell.locator(".badge")).to_have_text(["實測"])
        expect(cell.locator(".zone-material-source")).to_be_visible()
        expect(cell.locator(".zone-material-source")).to_contain_text("出處與條件：阻抗管實測（考卷），樣品 30 mm")
        expect(cell.locator(".zone-material-source a")).to_have_attribute("href", "https://example.org/lab-table")
        expect(cell).to_contain_text("量測出處與條件：阻抗管，垂直入射，樣品厚 30 mm")
        # 逐列數字收在自己那一層、預設收起來；摘要一句看得到。
        table = cell.locator("details.zone-measured-table")
        expect(table.locator("summary")).to_have_text("實測阻抗表 2 列，涵蓋 100–1000 Hz")
        expect(table.locator("li").first).to_be_hidden()
        table.locator("summary").click()
        expect(table.locator("li")).to_have_count(2)
        expect(table.locator("li").first).to_contain_text("100 Hz：")
        detail = cell.locator("details.zone-material-detail")
        detail.locator("summary").first.click()
        expect(detail.locator("div")).not_to_contain_text("1000 Hz：")
        # 搜尋或貼上去的層：照材料頁標「模擬」；原牆固定阻抗照材料頁標「近似」。
        laid = rows.filter(has_text="依參數組名")
        expect(laid.locator("td").nth(4).locator(".badge")).to_have_text(["模擬"])
        expect(laid.locator("td").nth(5).locator(".badge")).to_have_text(["近似"])
        if shots := os.environ.get("AOSR_SHOTS"):
            page.screenshot(path=str(Path(shots) / "2-9-1-result-measured-tagged.png"), full_page=True)
        assert watched.page_errors == [] and watched.console_errors == []


def test_first_layer_shows_reason_when_zones_table_fails_on_first_load(
        tmp_path: Path, browser: Browser, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """4a agy 新-02：分區附表第一次就讀不到（409 帶 server_notice）時，明細收著，第一層原牆那一格仍可見且顯示原因。"""
    from playwright.sync_api import Route
    from tests.engine.test_gui_browser import RUN_ID, _save, _serve

    notice = "網頁伺服器的程式更新了，重新開一次網頁伺服器"
    _save(tmp_path, shared_control_result(tmp_path_factory, worker_id, "wall-1"))
    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            def fail_zones(route: Route) -> None:
                route.fulfill(status=409, content_type="application/json",
                              body=json.dumps({"server_notice": notice, "error": notice}, ensure_ascii=False))

            page.route(f"**/api/results/{RUN_ID}/zones", fail_zones)
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-more")).to_be_hidden()
            expect(page.locator("#baseline-box")).to_be_visible()
            expect(page.locator("#baseline-say")).to_contain_text(notice)
            assert errors == []
        finally:
            page.close()
