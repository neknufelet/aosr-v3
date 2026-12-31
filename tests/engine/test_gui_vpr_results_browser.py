"""真瀏覽器考結果頁標「含 300 Hz 以下」（#1208 第 2 支）：說明塊與小標籤出現在哪、「為什麼」點得開；沒命中時兩樣都沒有。

結果是考卷自己真算的小房間（分區結果頁考卷那一間）：有命中的那一份後牆整面換成黏住鋼板的背襯（``_bonded_backing_cases``），
沒命中的就是分區結果頁那一份。讀回構造結果要雙精度，伺服器用正式網頁入口起在獨立行程（``real_server``）；
那個行程的資料夾裡沒有使用者材料庫——存的方案有命中、現在材料庫沒有那一筆，照樣標。
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, Response, Route, expect

from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine._construction_gui_server import real_server
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_result_cases import design_scheme, real_design, real_result, shared_gui_xdg_cache_home
from tests.engine.test_gui_browser import _open, browser as browser
from aosr.reporting.scheme import Scheme

HIT_RUN, PLAIN_RUN = "1" * 32, "2" * 32
READ_BACK_MS = 180_000  # 冷的網頁行程第一次讀回構造結果要編譯重評
SENTENCE = ("後牆有 VPR（鋼板共振吸音）這類「鋼板直接貼在棉上」的構造：300 Hz 以下的數字只能參考；"
            "下表標了「含 300 Hz 以下」的幾列，計分範圍涵蓋這段低頻。")
WHY = ("程式算這類構造用的是簡化算法（一維、鋼板當成整塊一起動）。跟 Fraunhofer 的實測比，算出來的共振偏高、頻寬偏窄。"
       "數字沒有改，照舊算。")
# 表上八列的類別名（照表的順序）與預期被標的五列（寫死）。
ROWS = ["音色平衡", "聆聽區穩定性", "低頻頻響", "低頻拖尾", "反射與回聲", "殘響", "聲道匹配", "空間感"]
MARKED = ["音色平衡", "聆聽區穩定性", "低頻頻響", "殘響", "聲道匹配"]
_SEEN = """() => {
  const rows = [...document.querySelectorAll('#categories table tr')].slice(1);
  const box = document.getElementById('categories'), note = document.getElementById('categories-reference');
  return {names: rows.map(row => row.cells[0].textContent),
          tags: rows.map(row => [...row.querySelectorAll('.ref-tag')].map(tag => tag.textContent)),
          elsewhere: [...rows].flatMap(row => [0, 1, 2, 4].map(index => row.cells[index].querySelectorAll('.ref-tag').length)),
          first: rows.map(row => row.cells[3].firstElementChild?.className ?? null),
          cells: rows.map(row => row.cells[3].textContent),
          children: [...box.children].map(child => child.id || child.tagName),
          note: note ? {say: note.querySelector('.ref-say').textContent, swatches: note.querySelectorAll('.ref-sw').length} : null};
}"""


@pytest.fixture(scope="module")
def hit_text(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> str:
    """有命中的那一份（真算，同一次 pytest 只算一次，本機約 58 秒）：分區結果頁那一份方案，後牆整面換成這類構造。"""
    document = design_scheme().model_dump(mode="json")
    zones = cast(dict[str, object], cast(dict[str, object], document["scene"])["surface_zones_by_wall"])
    zones["xL"] = [{"area": "whole_wall", "material": BONDED_VPR}]
    return real_result(tmp_path_factory, worker_id, "vpr-result-design", Scheme.model_validate(document | {"scheme_id": "vpr-design"}))


@pytest.fixture(scope="module")
def plain_text(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> str:
    return real_design(tmp_path_factory, worker_id)


def _put(folder: Path, run_id: str, text: str) -> None:
    (folder / "results").mkdir(exist_ok=True)
    (folder / "results" / f"{run_id}.json").write_text(text, encoding="utf-8")


def _skip_original_walls(page: Page, run_id: str) -> None:
    """頁面讀到分區附表就會自動開算一份原牆（真的計算行程），這幾題都不看它，算起來只會搶處理器（#2201）：當場代伺服器回一份
    「開了」，真伺服器收不到、不開算，也不留沒處理的請求。頁面自己會開原牆由 test_gui_zone_result_browser 真的走一遍守著。"""
    page.route(f"**/api/results/{run_id}/zones/baseline", lambda route: route.fulfill(status=200, json={}))


def _open_result(page: Page, base: str, run_id: str) -> dict[str, object]:
    """開結果頁，等表格畫出來、附表也讀完送出原牆那一筆；回傳頁面自己收到、照著畫的那一份回覆。

    不另外再跟伺服器要一次：重讀一份要重評構造，會跟頁面正在讀的附表搶同一個伺服器行程，雲端忙時超過 60 秒（#2201）。"""
    def answers(path: str) -> Callable[[Response], bool]:
        return lambda reply: urlsplit(reply.url).path == path

    result = f"/api/results/{run_id}"
    with page.expect_response(answers(f"{result}/zones/baseline"), timeout=READ_BACK_MS):
        with page.expect_response(answers(result), timeout=READ_BACK_MS) as event:
            page.goto(f"{base}/results/{run_id}", wait_until="domcontentloaded")
            expect(page.locator("#categories table")).to_be_visible(timeout=READ_BACK_MS)
        reply = cast(dict[str, object], event.value.json())
    return reply


def test_a_result_with_such_a_construction_shows_the_block_above_the_table_and_tags_five_rows(
        tmp_path: Path, browser: Browser, hit_text: str,
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """有命中的結果頁：「各類結果」表格前面一塊說明（那一句、沒有藍色小方塊、「為什麼」點開才有原因）；
    五列的「注意事項」最前面一個淡藍底小標籤、後面照舊接原本的字，另外三列沒有；別的欄沒有標籤。"""
    _put(tmp_path, HIT_RUN, hit_text)
    assert not (tmp_path / "materials").exists()
    with real_server(tmp_path, xdg_cache_home=shared_gui_xdg_cache_home(tmp_path_factory, worker_id)) as base, _open(browser, base) as watched:
        page = watched.page
        _skip_original_walls(page, HIT_RUN)
        reply = _open_result(page, base, HIT_RUN)
        served = cast(dict[str, object], reply["reference_only"])
        assert served == {"sentence": SENTENCE, "why_label": "為什麼", "why": WHY, "tag": "含 300 Hz 以下",
                          "categories": ["timbre_balance", "listening_area_stability", "low_frequency_response", "reverberation",
                                         "channel_matching"]}
        seen = cast(dict[str, object], page.evaluate(_SEEN))
        assert seen["names"] == ROWS
        assert seen["children"] == ["categories-reference", "TABLE"]  # 說明塊在表格前面、同一個框裡
        assert seen["note"] == {"say": SENTENCE, "swatches": 0}
        tags = cast(list[list[str]], seen["tags"])
        assert [name for name, row in zip(ROWS, tags, strict=True) if row] == MARKED
        assert [row for row in tags if row] == [["含 300 Hz 以下"]] * 5 and set(cast(list[int], seen["elsewhere"])) == {0}
        flags = {cast(str, row["category"]): cast(str, row["flags_text"]) for row in cast(list[dict[str, object]], reply["categories"])}
        codes = dict(zip(ROWS, flags, strict=True))
        for name, first, cell in zip(ROWS, cast(list["str | None"], seen["first"]), cast(list[str], seen["cells"]), strict=True):
            if name in MARKED:
                assert first == "ref-tag" and cell == f"含 300 Hz 以下 {flags[codes[name]]}", (name, cell)
            else:
                assert cell == flags[codes[name]], (name, cell)
        tag = page.locator("#categories .ref-tag").first
        style = cast(dict[str, str], tag.evaluate(
            "node => { const s = getComputedStyle(node); return {fill: s.backgroundColor, wrap: s.whiteSpace, radius: s.borderTopLeftRadius, edge: s.borderTopStyle}; }"))
        assert style == {"fill": "rgba(60, 120, 210, 0.16)", "wrap": "nowrap", "radius": "4px", "edge": "solid"}
        note = page.locator("#categories-reference")
        assert cast(str, note.evaluate("node => getComputedStyle(node).borderLeftStyle")) == "solid"
        summary = note.locator("summary")
        expect(summary).to_have_text("為什麼")
        assert summary.evaluate("node => getComputedStyle(node, '::after').content") == '" ▸"'
        expect(note.locator("details p")).to_be_hidden()
        summary.click()
        expect(note.locator("details p")).to_be_visible()
        expect(note.locator("details p")).to_have_text(WHY)
        assert summary.evaluate("node => getComputedStyle(node, '::after').content") == '" ▾"'
        assert list((tmp_path / "runs").glob("*.json")) == []  # 原牆真的沒有開算（攔截的路徑寫錯就會有一筆）
        assert (watched.console_errors, watched.page_errors) == ([], [])


def test_a_result_without_such_a_construction_has_neither(
        tmp_path: Path, browser: Browser, plain_text: str,
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """沒命中的結果頁（貼的是一般的棉）：介面回覆沒有那一格，頁面沒有說明塊、沒有小標籤，表格那個框裡只有表格。"""
    _put(tmp_path, PLAIN_RUN, plain_text)
    with real_server(tmp_path, xdg_cache_home=shared_gui_xdg_cache_home(tmp_path_factory, worker_id)) as base, _open(browser, base) as watched:
        page = watched.page
        _skip_original_walls(page, PLAIN_RUN)
        assert "reference_only" not in _open_result(page, base, PLAIN_RUN)
        seen = cast(dict[str, object], page.evaluate(_SEEN))
        assert seen["names"] == ROWS and seen["children"] == ["TABLE"] and seen["note"] is None
        assert seen["tags"] == [[]] * 8 and page.locator(".ref-tag, .ref-note").count() == 0
        # 表格後面的東西照常畫完（沒有那一格時不准在半路停下來）：技術細節那張表也在。
        expect(page.locator("#category-technical table tr")).to_have_count(1 + 8)
        assert list((tmp_path / "runs").glob("*.json")) == []  # 原牆真的沒有開算
        assert (watched.console_errors, watched.page_errors) == ([], [])


def test_a_result_with_unavailable_timbre_draws_only_the_four_tags_in_the_reply(
        tmp_path: Path, browser: Browser, hit_text: str,
        tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    """讓介面回覆音色不可估，直接核對瀏覽器的四列標籤。"""
    _put(tmp_path, HIT_RUN, hit_text)
    with real_server(tmp_path, xdg_cache_home=shared_gui_xdg_cache_home(tmp_path_factory, worker_id)) as base, _open(browser, base) as watched:
        page = watched.page

        def without_timbre(route: Route) -> None:
            response = route.fetch(timeout=READ_BACK_MS)
            reply = response.json()
            timbre = next(row for row in reply["categories"] if row["category"] == "timbre_balance")
            timbre.update(state="unavailable", state_label="不可估", cost_text="—", reason_codes=["insufficient_coverage"])
            reply["reference_only"]["categories"].remove("timbre_balance")
            route.fulfill(response=response, json=reply)

        _skip_original_walls(page, HIT_RUN)
        page.route(f"**/api/results/{HIT_RUN}", without_timbre)
        page.goto(f"{base}/results/{HIT_RUN}", wait_until="domcontentloaded")
        expect(page.locator("#categories table")).to_be_visible(timeout=READ_BACK_MS)
        seen = cast(dict[str, object], page.evaluate(_SEEN))
        assert seen["names"] == ROWS
        tags = cast(list[list[str]], seen["tags"])
        assert [(name, tag) for name, row in zip(ROWS, tags, strict=True) for tag in row] == [
            (name, "含 300 Hz 以下") for name in ("聆聽區穩定性", "低頻頻響", "殘響", "聲道匹配")]
        assert (watched.console_errors, watched.page_errors) == ([], [])
