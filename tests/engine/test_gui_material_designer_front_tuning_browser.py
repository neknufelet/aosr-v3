"""材料設計頁：棉前面疊的板也能給程式調（#1564 第 4 支）。

可最佳化材料可以在棉前面疊板（``front``），板厚、縫寬、縫距、孔徑、孔距可以列成給程式調的格子（``front_variables``）。
設計頁以前只認「一層棉＋可有可無的空氣」：前面疊了板就整疊不准調，打開這種材料時前面的板也不見。
這裡從材料庫進設計頁實際點：疊板、開這一層的給程式調、填範圍、存檔、重開、範圍不合法時擋住。
"""
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_material_designer_browser import _add, _designer, _fields, _list_row, _save, _stored

NAME = "孔板棉試作"


def test_a_perforated_board_in_front_of_the_wool_gets_its_own_ranges_and_reopens(tmp_path: Path, browser: Browser) -> None:
    """圓孔板（12.5 mm 板、8 mm 孔、18 mm 孔距）＋棉＋空氣：板開給程式調，板厚 9～15 mm（買得到 9／12.5／15）、
    孔徑 6～10 mm；孔距空著不調。存成可最佳化材料，前面那一層與兩格變數照填的寫；清單那一列寫出兩格範圍；
    重開時開關、範圍都回來，不改就存是同一份。"""
    with _designer(tmp_path, browser) as (page, base):
        page.get_by_label("名稱", exact=True).fill(NAME)
        _add(page, "perforated", "porous", "air")
        switches = page.get_by_role("switch")
        expect(switches).to_have_count(3)
        for switch in switches.all():
            expect(switch).to_be_enabled()
        switches.nth(0).click()
        _fields(page, 0)
        rows = page.locator("#stack .selected fieldset.geometry [data-field]")
        expect(rows).to_have_count(3)
        assert rows.evaluate_all("nodes => nodes.map(n => n.dataset.field)") == ["thickness_m", "hole_diameter_m", "hole_spacing_m"]
        page.get_by_label("板厚下限（mm）").fill("9")
        page.get_by_label("板厚上限（mm）").fill("15")
        page.get_by_label("板厚買得到的值（mm）").fill("9, 12.5, 15")
        page.get_by_label("孔徑下限（mm）").fill("6")
        page.get_by_label("孔徑上限（mm）").fill("10")
        page.locator("#stack .selected").screenshot(path=str(tmp_path / "front-tuning.png"))
        _save(page, "最佳化材料")
        only, = _stored(page, base).values()
        saved = cast(dict[str, object], only)
        specs = cast(dict[str, dict[str, object]], saved)
        assert saved["kind"] == "optimizable"
        front = saved["front"]
        assert isinstance(front, list) and [cast(dict[str, object], layer)["kind"] for layer in front] == ["perforated"]
        assert saved["front_variables"] == [
            {"layer": 0, "field": "thickness_m", "range": [.009, .015], "choices": [.009, .0125, .015], "initial": .0125},
            {"layer": 0, "field": "hole_diameter_m", "range": [.006, .01], "choices": None, "initial": .008},
        ]
        assert specs["porous_thickness"]["adjustable"] is False and specs["cavity"]["adjustable"] is False

        row = _list_row(page, base, "optimizable", NAME)
        expect(row.locator(".range")).to_have_text("一般圓孔板板厚 9／12.5／15 · 一般圓孔板孔徑 6–10")
        row.locator(".open").click()
        expect(page.locator("#name")).to_have_value(NAME)
        expect(page.locator("#stack article")).to_have_count(3)
        expect(switches.nth(0)).to_be_checked()
        expect(switches.nth(1)).not_to_be_checked()
        _fields(page, 0)
        expect(page.get_by_label("板厚下限（mm）")).to_have_value("9")
        expect(page.get_by_label("孔徑上限（mm）")).to_have_value("10")
        expect(page.get_by_label("孔距下限（mm）")).to_have_value("")
        with page.expect_request(lambda request: request.method == "PUT") as sent:
            _save(page, "最佳化材料")
        assert sent.value.post_data_json == saved
        assert _stored(page, base)[only["id"]] == only


def test_front_ranges_that_reach_zero_or_miss_the_value_or_an_unsized_board_stop_the_save(tmp_path: Path, browser: Browser) -> None:
    """下限不准到零、現在填的值要在範圍內、開了卻一格都沒填、前面的薄板沒填板厚（總深度要算它）：都擋在送出前。"""
    with _designer(tmp_path, browser) as (page, _):
        page.get_by_label("名稱", exact=True).fill(NAME)
        puts: list[str] = []
        page.on("request", lambda request: puts.append(request.url) if request.method == "PUT" else None)
        _add(page, "perforated", "porous")
        page.get_by_role("switch").nth(0).click()
        _fields(page, 0)
        message = page.locator("#save-message")
        page.locator("#save").click()
        expect(message).to_have_text("第 1 層開了給程式調：至少要填一格的上下限")
        low, high = page.get_by_label("孔徑下限（mm）"), page.get_by_label("孔徑上限（mm）")
        low.fill("6")
        page.locator("#save").click()
        expect(message).to_have_text("第 1 層孔徑上下限要一起填（上下限、買得到的值都空著就是不調）")
        low.fill("")
        page.get_by_label("孔距買得到的值（mm）").fill("16, 18")
        page.locator("#save").click()
        expect(message).to_have_text("第 1 層孔距上下限要一起填（上下限、買得到的值都空著就是不調）")
        page.get_by_label("孔距買得到的值（mm）").fill("")
        low.fill("0")
        high.fill("10")
        page.locator("#save").click()
        expect(message).to_have_text("第 1 層孔徑範圍要 0 < 下限 < 上限（不准到零）")
        low.fill("9")
        page.locator("#save").click()
        expect(message).to_have_text("第 1 層孔徑現在填的值要落在範圍內")
        page.locator("#stack .selected").get_by_role("button", name="拿掉").click()
        _add(page, "board")
        _fields(page, 1)
        page.locator('#stack .selected [name="thickness_m"]').fill("")  # 「＋薄板」照內建鋼板帶 1 mm 板厚（#1118），先清掉
        page.get_by_role("button", name="往房間側移").click()
        page.get_by_role("switch").nth(0).click()
        page.locator("#save").click()
        expect(message).to_have_text("第 1 層薄板要填板厚：總深度要算它")
        assert not puts


def test_a_layer_order_the_search_cannot_take_keeps_every_switch_off(tmp_path: Path, browser: Browser) -> None:
    """板疊在棉後面：搜尋接不起來，每一層的開關都關著、說要怎麼疊。布疊在棉前面：布沒有能調的格子，棉照舊能開。"""
    with _designer(tmp_path, browser) as (page, _):
        _add(page, "porous", "perforated")
        for switch in page.get_by_role("switch").all():
            expect(switch).to_be_disabled()
        expect(page.locator(".tune").first).to_contain_text("依序疊板或布、一層棉、一層空氣才能給程式調")
        _fields(page, 1)
        page.locator("#stack .selected").get_by_role("button", name="拿掉").click()
        _add(page, "fabric")
        _fields(page, 1)
        page.get_by_role("button", name="往房間側移").click()
        switches = page.get_by_role("switch")
        expect(switches.nth(0)).to_be_disabled()
        expect(page.locator(".tune").nth(0)).to_contain_text("這一層沒有能調的格子")
        expect(switches.nth(1)).to_be_enabled()


PERFORATED = {"kind": "perforated", "thickness_m": .0125, "hole_diameter_m": .008, "hole_spacing_m": .018, "hole_pattern": "square"}
WOOL_LAYER = {"kind": "porous", "thickness_m": .025, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}


def _front_entry(front: list[dict[str, object]], variables: list[dict[str, object]], **extra: object) -> dict[str, object]:
    return {"id": "front_sample", "label": NAME, "kind": "optimizable", "provenance": "literature", "source": "試片簿", "porous": WOOL_LAYER,
            "porous_thickness": {"adjustable": False, "range_m": [.025, .025], "initial_m": .025}, "front": front,
            "front_variables": variables, **extra}


def test_untuned_front_values_change_the_provenance_and_choices_on_any_field_show(tmp_path: Path, browser: Browser) -> None:
    """審查中 1、中 4：文獻來的一筆，圓孔板板厚與孔徑給程式調（孔徑有規格 6／8／10）。孔徑的規格看得到；改給程式調的板厚
    （那是起點）出處照舊是文獻，改沒調的孔距就不是原本那一筆了、出處變模型，改回來又是文獻。"""
    variables: list[dict[str, object]] = [
        {"layer": 0, "field": "thickness_m", "range": [.009, .015], "choices": [.009, .0125, .015], "initial": .0125},
        {"layer": 0, "field": "hole_diameter_m", "range": [.006, .01], "choices": [.006, .008, .01], "initial": .008}]
    with _designer(tmp_path, browser) as (page, base):
        assert page.request.put(f"{base}/api/materials/front_sample", data=_front_entry([PERFORATED], variables)).ok
        _list_row(page, base, "optimizable", NAME).locator(".open").click()
        _fields(page, 0)
        expect(page.get_by_label("孔徑買得到的值（mm）")).to_have_value("6, 8, 10")
        provenance = page.locator("#citation-provenance")
        expect(provenance).to_have_text("文獻")
        selected = page.locator("#stack .selected")
        selected.locator('[name="thickness_m"]').first.fill("9")
        expect(provenance).to_have_text("文獻")
        selected.locator('[name="hole_spacing_m"]').fill("20")
        expect(provenance).to_have_text("模型")
        selected.locator('[name="hole_spacing_m"]').fill("18")
        expect(provenance).to_have_text("文獻")


def test_adding_a_board_keeps_switches_that_were_on(tmp_path: Path, browser: Browser) -> None:
    """審查中 2：新加的板先落在最靠牆（那一刻疊法接不起來），往房間側移到棉前面後，原本開著的棉與空腔開關照舊開著，還是可最佳化材料。"""
    with _designer(tmp_path, browser) as (page, _):
        _add(page, "porous", "air")
        switches = page.get_by_role("switch")
        switches.nth(1).click()
        expect(switches.nth(1)).to_be_checked()
        _add(page, "perforated")
        expect(switches.nth(1)).not_to_be_checked()
        _fields(page, 2)
        page.get_by_role("button", name="往房間側移").click()
        page.get_by_role("button", name="往房間側移").click()
        expect(switches.nth(2)).to_be_checked()
        expect(switches.nth(0)).not_to_be_checked()
        assert page.evaluate("draftDocument().kind") == "optimizable"
        # 複審中 1：切成成品開關都暫時關著；切回來開關、背後（硬底）、合計最深那兩格一起回來。
        page.locator(".kind-seg button[data-product='true']").click()
        expect(switches.nth(2)).not_to_be_checked()
        expect(page.locator("#depth-limits")).to_be_hidden()
        page.locator(".kind-seg button[data-product='false']").click()
        expect(switches.nth(2)).to_be_checked()
        expect(page.locator("#depth-limits")).to_be_visible()
        expect(page.locator(".backs")).to_be_hidden()


def test_two_front_layers_that_exactly_fill_the_cap_pass_like_the_server(tmp_path: Path, browser: Browser) -> None:
    """審查低 5：前面兩片板（3 mm 板厚調 3～6 mm、2 mm 不調）＋2.5 cm 棉剛好塞滿 3 cm 上限：伺服器收，畫面也要照同一個加法順序判收。"""
    boards = [{"kind": "board", "surface_mass_kg_m2": 5.0, "resistance_pa_s_m": 500.0, "thickness_m": value} for value in (.003, .002)]
    variables: list[dict[str, object]] = [{"layer": 0, "field": "thickness_m", "range": [.003, .006], "choices": None, "initial": .003}]
    with _designer(tmp_path, browser) as (page, base):
        assert page.request.put(f"{base}/api/materials/front_sample", data=_front_entry(boards, variables, max_total_depth_m=.03)).ok
        _list_row(page, base, "optimizable", NAME).locator(".open").click()
        expect(page.locator("#stack article")).to_have_count(3)
        assert page.evaluate("tuningProblem(draftDocument())") == ""
