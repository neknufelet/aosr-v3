"""#1257-d：材料頁「給程式調」的總深檢查，剛好等於上限（相加多出一格浮點尾數）不擋存檔，超過照擋。

前端 ``material-tuning.js`` 的 ``exceedsDepthCap`` 照後端 ``aosr.config.material_gradient.exceeds_depth_cap`` 同一條比法：
只放過上限往上的下一個浮點數，不另加容差數字。材料是自編的：棉 50 毫米不調，空腔 1.5 毫米，合計最深 51.5 毫米
（0.05＋0.0015 得 0.051500000000000004）。``minimum`` 是最薄排法也剛好等於上限，``initial`` 是只有初值剛好等於。
沒改任何東西就存，設計器把打開的那一筆原封送回、不跑總深檢查，所以這裡先改名字再存。
控制組：合計最深改成 51.4 毫米，畫面擋下、不送出；前後端對同幾格（含上限往下一個浮點數，總深多兩格）判得一樣。
"""
import json
import math
from pathlib import Path

import pytest
from playwright.sync_api import Browser, expect
from pydantic import TypeAdapter, ValidationError

from aosr.config.material_gradient import exceeds_depth_cap
from aosr.materials import library
from tests.engine.test_family_depth_cap import SUGGESTED_CASES, suggested_document
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_material_designer_browser import _designer, _list_row, _save, _stored

WOOL = "trial_wool_at_cap"
LABEL = "貼上限試棉（自編）"
CAP = 0.0515


def _entry(at_minimum: bool) -> dict[str, object]:
    return {"kind": "optimizable", "id": WOOL, "label": LABEL, "provenance": "model", "source": "考卷自編",
            "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"},
            "porous_thickness": {"adjustable": False, "range_m": [0.05, 0.05], "initial_m": 0.05},
            "cavity": {"adjustable": True, "range_m": [0.0015 if at_minimum else 0.0, 0.05], "initial_m": 0.0015},
            "max_total_depth_m": CAP}


@pytest.mark.parametrize("at_minimum", (True, False), ids=("minimum", "initial"))
def test_total_depth_equal_to_the_cap_saves_and_over_it_stops(tmp_path: Path, browser: Browser, at_minimum: bool) -> None:
    """剛好等於上限：打開、改個名字再存（照原樣存是整筆原封送回、不經畫面的總深檢查，咬不到這一條），送得出去、
    存回來的總深那幾格跟原本一樣；合計最深改 51.4 毫米，畫面擋下、一個 PUT 都不送。"""
    entry = _entry(at_minimum)
    renamed = "貼上限試棉乙（自編）"
    with _designer(tmp_path, browser) as (page, base):
        assert page.request.put(f"{base}/api/materials/{WOOL}", data=entry).ok
        before = dict(_stored(page, base)[WOOL])  # 伺服器整理過的那一份（補預設欄位）：存回來的要跟它比，不跟送出的原稿比
        _list_row(page, base, "optimizable", LABEL).locator(".open").click()
        expect(page.locator("#name")).to_have_value(LABEL)
        page.locator("#name").fill(renamed)
        with page.expect_request(lambda request: request.method == "PUT") as sent:
            _save(page, "最佳化材料")  # 修前（嚴格比）這裡紅：畫面擋下「合計最深要容得下最薄排法與初值總深」，不送出
        stored = dict(_stored(page, base)[WOOL])
        assert json.loads(sent.value.post_data or "") == stored and stored["label"] == renamed
        depths = ("porous", "porous_thickness", "cavity", "max_total_depth_m")
        assert {key: stored[key] for key in depths} == {key: before[key] for key in depths}
        # 第一次 PUT 伺服器整理過也不准動到總深那幾格：上限、棉（厚、流阻）、棉厚的範圍與初值、空腔的範圍與初值逐格等於原稿。
        assert stored["max_total_depth_m"] == entry["max_total_depth_m"]
        for key, cells in (("porous", ("thickness_m", "flow_resistivity_pa_s_m2")), ("porous_thickness", ("range_m", "initial_m")),
                           ("cavity", ("range_m", "initial_m"))):
            sent_part, stored_part = entry[key], stored[key]
            assert isinstance(sent_part, dict) and isinstance(stored_part, dict)
            assert {cell: stored_part[cell] for cell in cells} == {cell: sent_part[cell] for cell in cells}, key
        puts: list[str] = []
        page.on("request", lambda request: puts.append(request.url) if request.method == "PUT" else None)
        page.get_by_label("合計最深").fill("51.4")
        page.locator("#save").click()
        expect(page.locator("#save-message")).to_contain_text("合計最深")
        assert not puts


def test_front_end_depth_rule_matches_the_back_end(tmp_path: Path, browser: Browser) -> None:
    """前端 ``exceedsDepthCap`` 跟後端 ``exceeds_depth_cap`` 對同幾格判得一樣：剛好等於（含一格尾數、沒有尾數）收，
    上限往下一個浮點數（總深多兩格）與少 0.1 毫米擋。"""
    under = math.nextafter(CAP, 0.0)
    cells = [[0.05 + 0.0015, CAP], [0.05 + 0.0015, under], [0.05 + 0.0015, 0.0514], [0.05 + 0.05, 0.1], [CAP, CAP]]
    with _designer(tmp_path, browser) as (page, _):
        front = page.evaluate("cells => cells.map(([depth, cap]) => exceedsDepthCap(depth, cap))", cells)
    assert front == [exceeds_depth_cap(depth, cap) for depth, cap in cells] == [False, True, True, False, False]


def test_front_end_suggested_depth_ends_match_the_back_end(tmp_path: Path, browser: Browser) -> None:
    """#1468 家族深度第二段 ③：材料頁「給程式調」的建議總深兩端（``material-tuning.js`` 的 ``tuningProblem``）跟後端材料庫
    （``OptimizableEntry._depths``）同一條共用比法：最淺排法只比建議總深多一格浮點尾數、最深排法只比它少一格都收，
    真的排不出來的照擋（格子與期望在 ``test_family_depth_cap.SUGGESTED_CASES``，修前前端三格都擋「建議總深排不出來」）。"""
    documents = [suggested_document(case) for case in SUGGESTED_CASES]
    with _designer(tmp_path, browser) as (page, _):
        front = page.evaluate("entries => entries.map(entry => tuningProblem(entry))", documents)
    adapter: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
    back = []
    for document in documents:
        try:
            adapter.validate_python(document)
        except ValidationError:
            back.append(False)
        else:
            back.append(True)
    assert [problem == "" for problem in front] == back == [row[-1] for row in SUGGESTED_CASES.values()]
    assert all(problem == "" or "建議總深" in problem for problem in front), front
