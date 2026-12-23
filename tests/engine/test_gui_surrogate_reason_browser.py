"""開始鍵左邊「開始前要重建計算資料」那一行與「看原因」那張卡（#2010，接 #1628 的重建原因）。

後端判法照 ``surrogate_slots.rebuild_reason``；這裡把那幾支換成固定答案（伺服器跟考卷同一個行程），只考卡怎麼排、字從哪裡來、
畫面上不露內部代號（格子代號、檔名、資料夾、英文模型名）。已知原因的字一律是後端常數原句。"""
from __future__ import annotations

import asyncio
import re
import threading
from pathlib import Path
from typing import cast

import httpx
import pytest
from playwright.sync_api import Browser, Page, Route, expect
from starlette.testclient import TestClient

from aosr.config.paths import config_path
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gradient.surrogate_scoring_change import PROGRAM_CHANGED, PURPOSE_CHANGED, SETTINGS_CHANGED
from aosr.gui import surrogate_reason
from aosr.gui.surrogate_reason import FIRST_KNOWN, GATE_UNSURE, LINES, NEXT, SETTINGS_UNSURE, reason_card
from aosr.gui.surrogate_slots import OTHER_PURPOSE_TEXT
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import open_example_scheme, open_zone_page
from tests.engine._opening_cases import room
from tests.engine._six_category_plan_probe import plan_case
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_gradient_browser import _axis_scheme, _clean, _data
from tests.engine.test_gui_gradient_browser import _serve as _serve_gradient
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _place_surrogate

# 畫面上不准出現的：英文內部名、檔名、雜湊、路徑。
INTERNAL = re.compile(r"surrogate|manifest|npz|slot|receipt|[0-9a-f]{12,}|/|\\|aosr", re.IGNORECASE)


def _rebuild(monkeypatch: pytest.MonkeyPatch, problems: tuple[str, ...], *, missing: bool = False, elsewhere: str | None = None) -> None:
    monkeypatch.setattr(surrogate_reason, "missing_parts", lambda path: ["替身模型"] if missing else [])
    monkeypatch.setattr(surrogate_reason, "receipt_scoring_problems", lambda path, purpose: problems)
    reason = elsewhere if missing else ("這份切法的替身不能沿用：" + "；".join(problems) + "，要重建替身" if problems else None)
    monkeypatch.setattr(surrogate_reason, "rebuild_reason", lambda data_dir, scheme: reason)


def test_the_card_has_three_parts_in_the_backend_words(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    scheme = Scheme.model_validate(_axis_scheme().model_dump(mode="json"))
    _rebuild(monkeypatch, (), missing=True)
    assert reason_card(tmp_path, scheme) == {"state": "first", "line": LINES["first"], "known": [FIRST_KNOWN],
                                             "unsure": [GATE_UNSURE], "next": NEXT["first"]}
    _rebuild(monkeypatch, ())
    assert reason_card(tmp_path, scheme)["state"] == "reuse"
    _rebuild(monkeypatch, (SETTINGS_CHANGED, PROGRAM_CHANGED))
    assert reason_card(tmp_path, scheme) == {"state": "rebuild", "line": "開始前要重建計算資料", "known": [SETTINGS_CHANGED, PROGRAM_CHANGED],
                                             "unsure": [SETTINGS_UNSURE, GATE_UNSURE], "next": NEXT["rebuild"]}
    _rebuild(monkeypatch, (), missing=True, elsewhere=OTHER_PURPOSE_TEXT)
    assert reason_card(tmp_path, scheme)["known"] == [OTHER_PURPOSE_TEXT]



def test_a_draft_that_does_not_check_yet_is_not_a_failed_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """03 頁底在畫面改到一半時也會問：草稿還驗不過回 200「還不能判斷」，不回 400（瀏覽器會記成失敗的請求，
    頁面把它當錯；修前平面圖檢查紅著的那些考卷全被這一筆 400 弄紅）。不是 JSON 才是請求錯，照樣 400。"""
    _rebuild(monkeypatch, (), missing=True)

    async def go() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher()))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            broken = await client.post("/api/gradient/surrogate-reason", json={"scheme": {"scene": {}}})
            assert broken.status_code == 200 and broken.json() == {"state": None}, broken.text
            fine = await client.post("/api/gradient/surrogate-reason", json={"scheme": _axis_scheme().model_dump(mode="json")})
            assert fine.status_code == 200 and fine.json()["state"] == "first", fine.text
            junk = await client.post("/api/gradient/surrogate-reason", content=b"{", headers={"Content-Type": "application/json"})
            assert junk.status_code == 400
    asyncio.run(go())

def _card_text(page: Page, prefix: str) -> str:
    card = page.locator(f"#{prefix}-card")
    expect(card).to_be_visible()
    text = card.inner_text()
    assert not INTERNAL.search(text), text
    return text


def test_the_03_footer_line_opens_upwards_and_names_the_reasons(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    _rebuild(monkeypatch, (PURPOSE_CHANGED,))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1280, "height": 800})
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        line = page.locator("#zone-result #zone-surrogate")
        expect(line.locator("#zone-surrogate-text")).to_have_text("開始前要重建計算資料")
        why = line.locator("#zone-surrogate-why")
        expect(why).to_have_text("看原因")
        go, button = page.locator("#zone-page-search").bounding_box(), why.bounding_box()
        assert go and button and button["x"] + button["width"] <= go["x"], (button, go)  # 那一行在開始鍵左邊
        why.click()
        text = _card_text(page, "zone-surrogate")
        assert [part for part in ("已知原因", "還不確定", "開始後會做什麼") if part in text] == ["已知原因", "還不確定", "開始後會做什麼"], text
        assert PURPOSE_CHANGED in text and GATE_UNSURE in text and NEXT["rebuild"] in text
        card = page.locator("#zone-surrogate-card").bounding_box()
        assert card and card["y"] + card["height"] <= button["y"], (card, button)  # 往上展開
        assert card["x"] >= 0 and card["x"] + card["width"] <= 1280
        expect(why).to_have_attribute("aria-expanded", "true")
        page.keyboard.press("Escape")
        expect(page.locator("#zone-surrogate-card")).to_be_hidden()
        assert watched.page_errors == [] and watched.console_errors == []


def test_03_footer_says_a_short_line_when_the_data_can_be_reused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    _rebuild(monkeypatch, ())
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        expect(page.locator("#zone-surrogate-text")).to_have_text(LINES["reuse"])
        expect(page.locator("#zone-surrogate-why")).to_have_count(0)
        assert watched.page_errors == []


def test_the_gradient_page_gives_the_same_card_under_its_own_line(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    data_dir = _data(tmp_path, surrogate=False)
    with _serve_gradient(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}") as watched:
        page = watched.page
        expect(page.locator("#prepare-hint")).to_be_visible()
        why = page.locator("#start-reason #start-reason-line-why")
        expect(why).to_have_text("看原因")
        why.click()
        text = _card_text(page, "start-reason-line")
        assert FIRST_KNOWN in text and NEXT["first"].replace("接著挑材料", "接著最佳化材料") in text
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize("surrogate", [False, True])
def test_the_03_footer_and_the_gradient_page_agree_without_any_stand_in(tmp_path: Path, browser: Browser, surrogate: bool) -> None:
    """判法不換假的（顧問覆核 #2010）：同一份存好的方案，03 頁底送畫面上的草稿、挑材料頁照存好的那一份讀，兩邊講同一種狀態；
    沒有計算資料那一份一定是「第一次建」，不准說成可以沿用。"""
    from tests.engine._input_step import in_step
    from tests.engine.test_gui_zone_elevation_browser import _open_scheme

    data_dir = _data(tmp_path, surrogate=surrogate)
    with _serve_gradient(data_dir, FakeLauncher()) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        in_step(page, "#zone-page-open").click()
        footer = page.locator("#zone-result #zone-surrogate")
        expect(footer).to_have_attribute("data-state", re.compile(r"^(first|reuse|rebuild)$"))
        state = footer.get_attribute("data-state")
        if not surrogate:
            assert state == "first", state
        page.goto(f"{url}/gradient?scheme={NAME}")
        # 挑材料頁可以沿用時不畫那一行（照設計）：等開始前的預覽回來，照它判的比。
        page.wait_for_function("() => typeof lastPreview !== 'undefined' && lastPreview?.surrogate !== undefined")
        if page.evaluate("() => lastPreview.surrogate.found"):
            assert state == "reuse", f"挑材料頁判可以沿用，03 頁底卻說 {state}"
            expect(page.locator("#start-reason-line")).to_have_count(0)
        else:
            line = page.locator("#start-reason #start-reason-line")
            expect(line).to_have_attribute("data-state", re.compile(r"^(first|reuse|rebuild)$"))
            assert line.get_attribute("data-state") == state, "03 頁底跟挑材料頁講的不一樣"
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_03_footer_drops_the_old_line_as_soon_as_the_scheme_changes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    """決定是哪一份計算資料的那幾樣一變（這裡改用途），重畫當下就不再畫上一份的那一行，不等新的回覆
    （修前重畫照畫記著的那一張，新的回覆回來前開始鍵旁邊寫的是上一份的結論）。"""
    _rebuild(monkeypatch, (PURPOSE_CHANGED,))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        expect(page.locator("#zone-result #zone-surrogate-text")).to_have_text("開始前要重建計算資料")
        page.route("**/api/gradient/surrogate-reason", lambda route: None)  # 新的回覆扣著不回
        still = page.evaluate("""() => { scheme.purpose = scheme.purpose === 'listening' ? 'mixing' : 'listening';
            window.renderZoneOverview(); return Boolean(document.querySelector('#zone-result #zone-surrogate')); }""")
        assert still is False, "用途改了，重畫當下還畫著上一份的那一行"
        page.wait_for_timeout(400)
        expect(page.locator("#zone-result #zone-surrogate")).to_have_count(0)
        assert watched.page_errors == []


def test_the_03_footer_line_still_comes_while_the_page_keeps_redrawing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, browser: Browser) -> None:
    """頁面每 100 ms 重畫一次（連點、判決接連回來）：那幾樣變了之後照樣問得到、寫得出那一行
    （修前每次重畫都把 250 ms 的等待重新計時，重畫一直來就永遠不問，開始鍵旁邊一直空著）。"""
    _rebuild(monkeypatch, (PURPOSE_CHANGED,))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        expect(page.locator("#zone-result #zone-surrogate-text")).to_have_text("開始前要重建計算資料")
        page.evaluate("""() => { scheme.purpose = scheme.purpose === 'listening' ? 'mixing' : 'listening';
            window.renderZoneOverview(); window.__redraw = setInterval(() => window.renderZoneOverview(), 100); }""")
        expect(page.locator("#zone-result #zone-surrogate")).to_have_count(0)
        expect(page.locator("#zone-result #zone-surrogate")).to_have_count(1, timeout=5000)
        page.evaluate("() => clearInterval(window.__redraw)")
        assert watched.page_errors == []


# ---- 第 1 輪審查（PR #2016）F2、F6：草稿與存好的那一份同一套正規化；讀檔前擋連結 ----

def _reason_client(data_dir: Path) -> TestClient:
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=FakeLauncher())),
                      base_url="http://127.0.0.1")


def _saved(data_dir: Path, raw: Scheme) -> None:
    folder = data_dir / "schemes"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{raw.scheme_id}.json").write_text(raw.model_dump_json(), encoding="utf-8")


@pytest.mark.parametrize("plan", [False, True], ids=["box", "slanted"])
def test_a_draft_without_an_axis_gets_the_same_answer_as_its_saved_copy(tmp_path: Path, plan: bool) -> None:
    """抓第 1 輪 F2：沒填低頻軸（網頁新存的方案都沒有）的同一間房，存好的那一份照開跑補正式擺位搜尋軸（切了角的再照側牆補斜牆），
    草稿卻原樣拿去算格子代號：放了計算資料時草稿說「第一次建」、存好的說「可以沿用」。兩份要同一套補法、講同一種狀態；
    沒放計算資料時兩邊都是「第一次建」（控制組，修前就對）。"""
    raw = plan_case("whole", corners={}) if plan else Scheme.model_validate(room())
    raw = raw.model_copy(update={"scene": raw.scene.model_copy(update={"low_frequency_axis": None})})
    for placed, expected in ((True, "reuse"), (False, "first")):
        data_dir = tmp_path / expected
        _saved(data_dir, raw)
        if placed:
            jobs = GradientJobs(data_dir, launcher=FakeLauncher(), engine_commit="c" * 40,
                                capabilities=config_path("capabilities.toml"), scheme_lock=threading.RLock())
            _place_surrogate(data_dir, jobs.inputs(raw.scheme_id)[1])  # 開跑那一路補好的那一份
        with _reason_client(data_dir) as client:
            draft = client.post("/api/gradient/surrogate-reason", json={"scheme": raw.model_dump(mode="json")})
            stored = client.post("/api/gradient/surrogate-reason", json={"scheme_id": raw.scheme_id})
        assert draft.status_code == stored.status_code == 200, (draft.text, stored.text)
        assert (draft.json()["state"], stored.json()["state"]) == (expected, expected), (placed, draft.text, stored.text)


def test_a_draft_that_cannot_be_snapshotted_yet_is_not_a_failed_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """F2 修補的副作用要守：草稿多過一關補法（斜牆照側牆補）之後，補不了的（例如側牆改到一半分了區）照樣回 200「還不能判斷」，
    不回 400（瀏覽器會記成失敗的請求）。"""
    from aosr.gui import surrogate_builds

    def refuse(scheme: Scheme, capabilities: Path) -> Scheme:
        raise ValueError("back_left 那一側的側牆 x1 分了區，斜牆要自己給材質（corner_materials）")

    monkeypatch.setattr(surrogate_builds, "snapshot_scheme", refuse, raising=False)  # 修前沒有這一格：照常判，斷言照樣紅
    with _reason_client(tmp_path) as client:
        reply = client.post("/api/gradient/surrogate-reason", json={"scheme": Scheme.model_validate(room()).model_dump(mode="json")})
    assert reply.status_code == 200 and reply.json() == {"state": None}, reply.text

def test_the_reason_entry_refuses_linked_scheme_files_in_plain_words(tmp_path: Path) -> None:
    """抓第 1 輪 F6：讀存好的那一份之前要先核資料夾裡沒有往外連（方案檔是連結、方案資料夾是連結都拒收），回 400 白話、
    不露本機路徑與 Errno；不在的那一份照舊 404。"""
    raw = Scheme.model_validate(room())
    outside = tmp_path / "outside"
    _saved(outside, raw)
    linked_file = tmp_path / "file" / "schemes"
    linked_file.mkdir(parents=True)
    (linked_file / f"{raw.scheme_id}.json").symlink_to(outside / "schemes" / f"{raw.scheme_id}.json")
    linked_folder = tmp_path / "folder"
    linked_folder.mkdir()
    (linked_folder / "schemes").symlink_to(outside / "schemes", target_is_directory=True)
    for data_dir in (linked_file.parent, linked_folder):
        with _reason_client(data_dir) as client:
            reply = client.post("/api/gradient/surrogate-reason", json={"scheme_id": raw.scheme_id})
            assert reply.status_code == 400, (data_dir.name, reply.text)
            assert "連結" in reply.json()["error"] and str(tmp_path) not in reply.text and "Errno" not in reply.text, reply.text
    for data_dir in (linked_file.parent, outside):  # 控制組：資料夾本身沒連出去時，不在的照舊 404、不經連結的照常判
        with _reason_client(data_dir) as client:
            missing = client.post("/api/gradient/surrogate-reason", json={"scheme_id": "missing"})
            assert missing.status_code == 404, missing.text
    with _reason_client(outside) as client:
        assert client.post("/api/gradient/surrogate-reason", json={"scheme_id": raw.scheme_id}).status_code == 200


def _other_purpose(scheme: Scheme) -> str:
    """登記簿裡跟這份方案不同的那一個用途（缺件時會去找的那一格）。"""
    from aosr.config.quality_targets import load_quality_targets

    return next(item.name for item in load_quality_targets(config_path("quality_targets.toml")).purposes if item.name != scheme.purpose)


def _linked(path: Path, outside: Path) -> None:
    """把 ``path`` 那一件搬到資料夾外面，原位置換成指過去的連結（內容不變）。"""
    outside.parent.mkdir(parents=True, exist_ok=True)
    path.rename(outside)
    path.symlink_to(outside)


@pytest.mark.parametrize("part", ["manifest", "receipt", "elsewhere"])
def test_the_reason_entry_refuses_every_linked_part_of_the_data(tmp_path: Path, part: str) -> None:
    """抓第 2 輪 F6(a)：修前只核模型檔，說明檔（manifest）、驗證收據換成往資料夾外連的連結照讀，還能左右沿用或重建；
    這一格缺件時會去看別的用途那一格，那一格的連結也照讀。三種都要回 400 白話、不露本機路徑；不經連結的同一份照常判（控制組）。"""
    from aosr.gui.surrogate_slots import surrogate_path
    from aosr.physics.fem_reduced_receipt import receipt_path
    from aosr.physics.fem_reduced_store import manifest_path
    from aosr.gui.scheme_snapshot import snapshot_scheme

    draft = Scheme.model_validate(room())
    scheme = snapshot_scheme(draft, config_path("capabilities.toml"))
    other = _other_purpose(scheme)
    data_dir, outside = tmp_path / "data", tmp_path / "outside"
    placed = _place_surrogate(data_dir, scheme.model_copy(update={"purpose": other}) if part == "elsewhere" else scheme)
    with _reason_client(data_dir) as client:
        before = client.post("/api/gradient/surrogate-reason", json={"scheme": draft.model_dump(mode="json")})
    assert before.status_code == 200, before.text
    target = {"manifest": manifest_path(placed), "receipt": receipt_path(placed), "elsewhere": receipt_path(placed)}[part]
    _linked(target, outside / target.name)
    with _reason_client(data_dir) as client:
        reply = client.post("/api/gradient/surrogate-reason", json={"scheme": draft.model_dump(mode="json")})
    assert reply.status_code == 400, (part, reply.text)
    assert "連結" in reply.json()["error"] and str(tmp_path) not in reply.text and "Errno" not in reply.text, reply.text
    assert surrogate_path(data_dir, scheme).parent.exists() == (part != "elsewhere")


def test_truly_missing_parts_keep_their_old_answers(tmp_path: Path) -> None:
    """F6(a) 修補的控制組：真的缺件（不是連結）照原本那一條判——這一格缺說明檔、別的用途也沒有：第一次建；
    這一格全缺、別的用途那一格三件齊：照它的收據講要重建。"""
    from aosr.physics.fem_reduced_store import manifest_path
    from aosr.gui.scheme_snapshot import snapshot_scheme

    draft = Scheme.model_validate(room())
    scheme = snapshot_scheme(draft, config_path("capabilities.toml"))
    other = _other_purpose(scheme)
    alone, elsewhere = tmp_path / "alone", tmp_path / "elsewhere"
    manifest_path(_place_surrogate(alone, scheme)).unlink()
    _place_surrogate(elsewhere, scheme.model_copy(update={"purpose": other}))
    answers = {}
    for data_dir in (alone, elsewhere):
        with _reason_client(data_dir) as client:
            reply = client.post("/api/gradient/surrogate-reason", json={"scheme": draft.model_dump(mode="json")})
        assert reply.status_code == 200, reply.text
        answers[data_dir.name] = (reply.json()["state"], reply.json()["known"])
    assert answers == {"alone": ("first", [FIRST_KNOWN]), "elsewhere": ("rebuild", [OTHER_PURPOSE_TEXT])}, answers


# ---- 第 1 輪審查（PR #2016）F3：換方案不畫上一份的原因；空回答之後還會再問 ----

def _said(route: Route) -> dict[str, object]:
    """扣住的那一次照它問的是哪一份回一句（字裡帶方案代號，看得出畫上去的是誰的回答）。"""
    asked = cast(dict[str, dict[str, object]], route.request.post_data_json)["scheme"]["scheme_id"]
    return {"state": "first", "line": f"判的是 {asked}", "known": [], "unsure": [], "next": "測試"}


def test_switching_schemes_never_paints_the_old_schemes_reason(tmp_path: Path, browser: Browser) -> None:
    """抓第 1 輪 F3：兩間同尺寸、同切法、只差聲速（343／350）的房，從選單那一支換過去：換好當下不准還畫著上一份的那一行；
    新的那一份要自己問（修前鍵裡沒有聲速、密度、低頻軸與方案身分，當成同一份不再問，還把上一份晚到的回答畫上去）；
    上一份晚到的回答不准畫到現在這一份上。"""
    from tests.engine._input_step import in_step
    from tests.engine._opening_cases import GYPSUM, WINDOW
    from tests.engine._zone_symmetry_room import NAME as ROOM
    from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
    from tests.engine.test_gui_zone_opening_lock_browser import _room
    from tests.engine.test_gui_zone_overview_tasks_browser import _library, _settled

    _library(tmp_path)
    for name, material, speed in ((ROOM, WINDOW, 343.0), ("bbb", GYPSUM, 350.0)):
        document = _room(material)
        document["scheme_id"] = name
        cast(dict[str, object], document["scene"])["sound_speed_m_s"] = speed
        _write(tmp_path, document)
    held: list[Route] = []
    hold = {"on": False}

    def answer(route: Route) -> None:
        if hold["on"]:
            held.append(route)
        else:
            route.fulfill(json=_said(route))

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        page.route("**/api/gradient/surrogate-reason", answer)
        _open_scheme(page, ROOM)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        text = page.locator("#zone-result #zone-surrogate-text")
        expect(text).to_have_text(f"判的是 {ROOM}")
        hold["on"] = True
        drawn = page.evaluate("""async () => { await openScheme('bbb'); window.openZoneOverview();
            return document.querySelector('#zone-result #zone-surrogate-text')?.textContent ?? null; }""")
        assert drawn is None, f"換成 bbb 當下還畫著上一份的那一行：{drawn}"
        page.wait_for_timeout(650)
        asked = [cast(dict[str, dict[str, object]], route.request.post_data_json)["scheme"]["scheme_id"] for route in held]
        assert asked and set(asked) == {"bbb"}, f"換成 bbb 之後問的是 {asked}"
        page.evaluate(f"async () => {{ await openScheme({ROOM!r}); window.openZoneOverview(); }}")
        page.wait_for_timeout(650)
        assert len(held) > len(asked), "換回來之後沒有再問"
        for route in held[len(asked):]:  # 現在這一份的先回，bbb 那一次最後才到
            route.fulfill(json=_said(route))
        expect(text).to_have_text(f"判的是 {ROOM}")
        for route in held[:len(asked)]:
            route.fulfill(json=_said(route))
        page.wait_for_timeout(400)
        expect(text).to_have_text(f"判的是 {ROOM}")
        assert watched.page_errors == [], watched.page_errors


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0)], ids=["asked-order", "reversed"])
def test_going_a_b_a_keeps_the_last_answer_for_a(tmp_path: Path, browser: Browser, order: tuple[int, int, int]) -> None:
    """抓第 2 輪 F3：同尺寸、只差聲速的兩間房快速 A → B → A，三次回覆都扣著，照發問順序或反過來放：最後留著的要是
    最後那一次 A 的回答（修前前後兩次 A 同鍵，第一次 A 晚到時看方案物件換過，把最後那一次 A 的鍵清掉，真正的回答回來被丟，
    頁底空白）。B 與第一次 A 的回答怎樣都不准畫。"""
    from tests.engine._input_step import in_step
    from tests.engine._opening_cases import WINDOW
    from tests.engine._zone_symmetry_room import NAME as ROOM
    from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
    from tests.engine.test_gui_zone_opening_lock_browser import _room
    from tests.engine.test_gui_zone_overview_tasks_browser import _library, _settled

    _library(tmp_path)
    for name, speed in ((ROOM, 343.0), ("bbb", 350.0)):
        document = _room(WINDOW)
        document["scheme_id"] = name
        cast(dict[str, object], document["scene"])["sound_speed_m_s"] = speed
        _write(tmp_path, document)
    held: list[Route] = []
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1280) as watched:
        page = watched.page
        _open_scheme(page, ROOM)
        page.route("**/api/gradient/surrogate-reason", lambda route: held.append(route))
        in_step(page, "#zone-page-open").click()
        _settled(page)
        page.wait_for_timeout(500)
        for name in ("bbb", ROOM):
            page.evaluate("async name => { await openScheme(name); window.openZoneOverview(); }", name)
            _settled(page)
            page.wait_for_timeout(650)
        asked = [cast(dict[str, dict[str, object]], route.request.post_data_json)["scheme"]["scheme_id"] for route in held]
        assert asked == [ROOM, "bbb", ROOM], asked
        for index in order:
            held[index].fulfill(json={"state": "reuse", "line": f"第 {index} 次的回答"})
            page.wait_for_timeout(400)
        text = page.locator("#zone-result #zone-surrogate-text")
        expect(text).to_have_text("第 2 次的回答")
        page.wait_for_timeout(400)
        expect(text).to_have_text("第 2 次的回答")
        assert page.evaluate("() => scheme.scheme_id") == ROOM
        assert watched.page_errors == [], watched.page_errors


# 在頁面裡記每一次問「要不要重建」的時間（瀏覽器自己的鐘，不受考卷這一邊處理事件的快慢影響）。
_COUNT_ASKS = """() => { const plain = window.fetch; window.__asks = [];
    window.fetch = (url, options) => { if (String(url).includes('surrogate-reason')) window.__asks.push(performance.now());
        return plain(url, options); }; }"""


def test_a_blank_answer_is_asked_again_on_a_later_redraw_but_not_faster_than_the_throttle(tmp_path: Path, browser: Browser) -> None:
    """抓第 1 輪 F3：同一份、沒有再改，回「還不能判斷」（state null）之後重畫要再問（修前記住那一份就再也不問，
    開始鍵旁邊一直空著）；每 20 ms 重畫一次，相鄰兩次發問也至少隔 250 ms（留 20 ms 誤差），不連發。判得出來之後那一行寫出來。"""
    from tests.engine.test_gui_zone_opening_lock_browser import _page

    blank = {"on": True}

    def answer(route: Route) -> None:
        route.fulfill(json={"state": None} if blank["on"] else {"state": "first", "line": "再問一次就判得出來", "next": "測試"})

    with _page(tmp_path, browser) as watched:
        page = watched.page
        page.wait_for_timeout(600)
        page.route("**/api/gradient/surrogate-reason", answer)
        page.evaluate(_COUNT_ASKS)
        page.evaluate("() => { scheme.scene.surface_zones_by_wall.x0[0].id = 'renamed'; window.renderZoneOverview(); }")
        page.wait_for_function("() => window.__asks.length >= 1", timeout=5000)
        page.evaluate("() => { window.__redraw = setInterval(() => window.renderZoneOverview(), 20); }")
        page.wait_for_function("() => window.__asks.length >= 3", timeout=8000)  # 還不能判斷之後重畫照樣再問
        expect(page.locator("#zone-result #zone-surrogate")).to_have_count(0)
        blank["on"] = False
        expect(page.locator("#zone-result #zone-surrogate-text")).to_have_text("再問一次就判得出來", timeout=5000)
        page.evaluate("() => clearInterval(window.__redraw)")
        asks = cast(list[float], page.evaluate("() => window.__asks"))
        gaps = [round(later - earlier) for earlier, later in zip(asks, asks[1:])]
        assert gaps and min(gaps) >= 230, f"相鄰兩次發問隔太近（毫秒）：{gaps}"


def test_an_answer_for_a_draft_that_changed_meanwhile_does_not_stop_later_asks(tmp_path: Path, browser: Browser) -> None:
    """抓第 1 輪 F3 的同一類：問到一半畫面改了，回來那一次對不上照丟；之後又改回原樣，重畫還要再問、寫得出那一行
    （只丟不清，會把那一份當成還在路上，永遠不再問）。"""
    from tests.engine.test_gui_zone_opening_lock_browser import _page

    held: list[Route] = []

    def answer(route: Route) -> None:
        held.append(route)

    with _page(tmp_path, browser) as watched:
        page = watched.page
        page.wait_for_timeout(600)
        page.route("**/api/gradient/surrogate-reason", answer)
        page.evaluate(_COUNT_ASKS)
        page.evaluate("() => { window.__oldId = scheme.scene.surface_zones_by_wall.x0[0].id;"
                      " scheme.scene.surface_zones_by_wall.x0[0].id = 'renamed'; window.renderZoneOverview(); }")
        page.wait_for_function("() => window.__asks.length >= 1", timeout=5000)
        page.wait_for_timeout(300)
        assert len(held) == 1, len(held)
        # 回覆還沒回來就改掉（不重畫，計時器不會再問），這時才放那一次回來：對不上，照丟。
        page.evaluate("() => { scheme.scene.surface_zones_by_wall.x0[0].id = 'renamed-again'; }")
        held[0].fulfill(json={"state": "first", "line": "改之前那一份", "next": "測試"})
        page.wait_for_timeout(300)
        page.evaluate("() => { scheme.scene.surface_zones_by_wall.x0[0].id = 'renamed'; }")  # 改回問的那一份
        page.unroute("**/api/gradient/surrogate-reason")
        page.route("**/api/gradient/surrogate-reason", lambda route: route.fulfill(json={"state": "first", "line": "改回來也問得到", "next": "測試"}))
        page.evaluate("() => { window.__redraw = setInterval(() => window.renderZoneOverview(), 50); }")
        expect(page.locator("#zone-result #zone-surrogate-text")).to_have_text("改回來也問得到", timeout=5000)
        page.evaluate("() => clearInterval(window.__redraw)")
