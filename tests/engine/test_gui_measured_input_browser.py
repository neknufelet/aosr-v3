"""實測草稿、貼表、逐列編輯與拒收；桌面與手機都走真網頁端點。"""
import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.config.paths import config_path
from aosr.config.porous_model_ranges import load_porous_model_ranges
from tests.engine._input_page_steps import autosave, open_example_scheme, reveal, scheme_open_button
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_setup_browser import _filled, _save_readback
from tests.engine.test_measured_cli_end_to_end import variants
from tests.engine.test_measured_web_input import floor
from tests.engine.test_measured_reporting import document
from tests.engine._input_step import in_step


def table_points() -> list[dict[str, float]]:
    zones = cast(dict[str, list[dict[str, object]]], variants()[0]['surface_zones_by_wall'])
    material = cast(dict[str, object], zones['x0'][0]['material'])
    return cast(list[dict[str, float]], material['points'])


def pasted(separator: str = '\t', header: bool = False) -> str:
    text = '\n'.join(separator.join(str(value) for value in point.values()) for point in table_points())
    return ('頻率 實部 虛部\n' if header else '') + text


def start_draft(page: Page) -> None:
    original = page.evaluate('collect()')
    # #1265 單元 3 起牆面表單只露選中那一面、收在第 2 段「換原本的牆」裡：先選地板、打開。
    reveal(page, '#material-kind-floor').select_option('measured_impedance')
    expect(page.locator('#measured-draft-floor')).to_be_visible()
    assert page.evaluate('collect()') == original
    page.locator('#measured-paste-floor').fill(pasted())
    page.locator('#measured-source-floor').fill('阻抗管，垂直入射，樣品厚度 50 mm')


def apply_draft(page: Page, status: int = 200) -> None:
    with page.expect_response('**/api/input-preview') as reply:
        page.locator('#measured-apply-floor').click()
    assert reply.value.status == status, reply.value.text()
    page.wait_for_function("!document.querySelector('main').inert")


@pytest.mark.parametrize('width', (1400, 390))
def test_draft_edit_roundtrip_switch_and_paste_formats(tmp_path: Path, browser: Browser, width: int) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=width) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        start_draft(page)
        expect(page.locator('#preset-floor')).to_have_value('')
        _filled_draft_preset(page, 'glass_wool_96k_50mm')
        for separator, header in [('\t', False), (',', False), (' ', True)]:
            page.locator('#measured-paste-floor').fill(pasted(separator, header))
            parsed = page.evaluate('text => parsePastedTable(text)', pasted(separator, header))
            assert parsed == table_points()
        apply_draft(page)
        expect(in_step(page, '#wall-editor-floor')).to_contain_text('e^{+jωt}；e^{−iωt} 的表須將虛部變號')
        assert floor(page.evaluate('collect()'))['points'] == table_points()
        page.locator('#point-floor-1-real_pa_s_m').fill('1100')
        page.locator('#measured-add-floor').click()
        added = page.locator('[data-measured-row]').last
        for name, value in [('frequency_hz', '2000'), ('real_pa_s_m', '900'), ('imag_pa_s_m', '10')]:
            added.locator(f'input[id$="-{name}"]').fill(value)
        added.get_by_role('button', name='刪除這列').click()
        _filled(page, '#preset-floor', 'glass_wool_48k_50mm_gap50')
        page.locator('#layer-floor-1-thickness_m').fill('0.075')
        expect(page.locator('#preset-state-floor')).to_contain_text('自訂構造')
        saved = _save_readback(page, 'measured-saved')
        material = floor(saved)
        points = cast(list[dict[str, object]], material['points'])
        assert points[1]['real_pa_s_m'] == 1100 and 'fill_rule' in material
        base_material = material['base_assembly']
        page.locator('#material-kind-floor').select_option('assembly')
        page.wait_for_function("!document.querySelector('main').inert")
        assert floor(page.evaluate('collect()')) == base_material
        start_draft(page)
        assert page.evaluate('measuredDrafts.floor.base_assembly') == base_material
        apply_draft(page)
        assert floor(page.evaluate('collect()'))['base_assembly'] == base_material
        for code in ('measured_impedance', 'base_assembly', 'fill_rule'):
            assert code not in in_step(page, '#walls').inner_text()
        page.screenshot(path=tmp_path / f'measured-input-{width}.png', full_page=True)
        assert watched.page_errors == []


def _filled_draft_preset(page: Page, preset: str) -> None:
    page.locator('#preset-floor').select_option(preset)
    expect(page.locator('#preset-state-floor')).to_contain_text('使用預設')


@pytest.mark.parametrize('case', ['paste', 'ascending', 'real', 'source', 'base', 'range'])
def test_refusal_keeps_draft_and_original_scheme(tmp_path: Path, browser: Browser, case: str) -> None:
    # #972：拒收邏輯跟寬度無關，只跑 1400；窄畫面上實測編輯器能操作由 test_draft_edit_roundtrip_switch_and_paste_formats[390] 守。
    width = 1400
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=width) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        start_draft(page)
        original = page.evaluate('collect()')
        if case != 'base':
            _filled_draft_preset(page, 'glass_wool_96k_50mm')
        if case == 'paste':
            page.locator('#measured-paste-floor').fill('頻率 實部 虛部\n75 400 -200\n300 壞了 -50')
        elif case == 'ascending':
            page.locator('#measured-paste-floor').fill('75 400 -200\n74 600 -50\n1500 800 100')
        elif case == 'real':
            page.locator('#measured-paste-floor').fill('75 0 -200\n300 600 -50\n1500 800 100')
        elif case == 'source':
            page.locator('#measured-source-floor').fill(' ')
        elif case == 'range':
            ranges = load_porous_model_ranges(config_path('porous_model_ranges.toml')).komatsu
            page.locator('#layer-floor-0-flow_resistivity_pa_s_m2').fill(str(ranges.sample_flow_resistivity_max_pa_s_m2 * 2))
        if case in ('paste', 'base'):
            page.locator('#measured-apply-floor').click()
        else:
            apply_draft(page, 400)
        reason = {'paste': '第 3 行', 'ascending': '實測表第 2 列', 'real': '阻抗實部',
                  'source': '量測出處與條件', 'base': '請選底構造', 'range': '流阻'}[case]
        expect(page.locator('#measured-error-floor')).to_contain_text(reason)
        assert page.evaluate('collect()') == original
        expect(page.locator('#measured-draft-floor')).to_be_visible()
        assert watched.page_errors == []


def test_existing_measured_base_range_save_is_plain_422(tmp_path: Path, browser: Browser) -> None:
    # #972：拒收邏輯跟寬度無關，只跑 1400；窄畫面上實測編輯器能操作由 test_draft_edit_roundtrip_switch_and_paste_formats[390] 守。
    width = 1400
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=width) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        start_draft(page)
        _filled_draft_preset(page, 'glass_wool_96k_50mm')
        apply_draft(page)
        # 套上的草稿先存好（每秒那一下）：不然機器忙時那一次 200 的存檔晚到，會被下面等「拒收那一次」的接走。
        autosave(page)
        ranges = load_porous_model_ranges(config_path('porous_model_ranges.toml')).komatsu
        with page.expect_response('**/api/input-preview') as preview:
            page.locator('#layer-floor-0-flow_resistivity_pa_s_m2').fill(str(ranges.sample_flow_resistivity_max_pa_s_m2 * 2))
        assert preview.value.status == 400
        page.locator('#layer-floor-0-flow_resistivity_pa_s_m2').press('Tab')  # 改定了才自動存
        # 自動存檔（11-30 拿掉「儲存」「另存新名字」）：伺服器拒收（422）照講在訊息列、頁底寫「還沒存」，
        # 同一份沒再改就不每秒重送（不然訊息列一直閃）。
        puts: list[str] = []
        page.on('request', lambda request: puts.append(request.url) if request.method == 'PUT' and '/api/schemes/' in request.url else None)
        with page.expect_response(lambda r: r.request.method == 'PUT' and '/api/schemes/' in r.url) as saved:
            pass
        assert saved.value.status == 422
        refused = '同一面牆的底構造 › 第 1 層 › 流阻'
        expect(page.locator('#save-state')).to_have_attribute('data-kind', 'stuck')
        expect(page.locator('#messages')).to_contain_text(refused)
        assert page.locator('#messages').inner_text().startswith('沒自動存成：')
        assert page.locator('#messages').get_attribute('class') == 'notice'
        page.wait_for_timeout(2500)
        assert len(puts) <= 1, puts
        assert watched.page_errors == []


def test_raw_point_and_base_values_survive_save_and_parser_errors_keep_line_numbers(
        tmp_path: Path, browser: Browser) -> None:
    # #972：拒收邏輯跟寬度無關，只跑 1400；窄畫面上實測編輯器能操作由 test_draft_edit_roundtrip_switch_and_paste_formats[390] 守。
    width = 1400
    from aosr.reporting.scheme import Scheme
    data = document() | {'scheme_id': 'precision'}
    points = cast(list[dict[str, float]], floor(data)['points'])
    points[0]['real_pa_s_m'] = 400.12345678901234
    assembly = cast(dict[str, object], floor(data)['base_assembly'])
    air = next(layer for layer in cast(list[dict[str, object]], assembly['layers']) if layer['kind'] == 'air')
    air['thickness_m'] = .05123456789012345
    (tmp_path / 'schemes').mkdir()
    (tmp_path / 'schemes' / 'precision.json').write_text(Scheme.model_validate(data).model_dump_json())
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=width) as watched:
        page = watched.page
        open_button = scheme_open_button(page, 'precision')
        with page.expect_response('**/api/input-preview'):
            open_button.click()
        page.wait_for_function("!document.querySelector('main').inert")
        # #1265 單元 3 起牆面表單只露選中那一面、收在第 2 段「換原本的牆」裡：先選地板、打開。
        reveal(page, '#measured-source-floor').fill('只改出處；原始數字必須原樣保存')
        saved = _save_readback(page, 'precision-saved')
        assert floor(saved)['points'] == floor(data)['points']
        assert floor(saved)['base_assembly'] == floor(data)['base_assembly']
        for bad in ('300 2', '300 2 3 4', '300 NaN 1', '300 Infinity 1', '', '300 0x10 1'):
            text = f'頻率 實部 虛部\n75 400 -200\n{bad}\n1500 800 100'
            error = page.evaluate('text => {try {parsePastedTable(text); return null;} catch (e) {return e.message;}}', text)
            assert error is not None and '第 3 行' in error
        assert watched.page_errors == []


def test_leaving_a_scheme_with_an_unapplied_measured_draft_asks_first(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第二步「構造與實測輸入」高 2-07（Astra）：實測表草稿貼好、還沒按套用就打開別份方案，修前不問、
    開好後把每一面的草稿清掉；修後先問，按取消就留在這一份、草稿還在。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1400) as watched:
        page = watched.page
        stored = open_example_scheme(page, base, tmp_path)
        other = dict(stored, scheme_id="other-room")
        (tmp_path / "schemes" / "other-room.json").write_text(json.dumps(other, ensure_ascii=False), encoding="utf-8")
        page.evaluate("loadSchemeList()")
        start_draft(page)
        scheme_open_button(page, "other-room").click()
        dialog = page.locator("#leave-edits")
        expect(dialog).to_be_visible()
        expect(page.locator("#leave-note")).to_contain_text("實測")
        dialog.get_by_role("button", name="取消", exact=True).click()
        expect(page.locator("#save-id")).to_have_value("example")
        expect(page.locator("#measured-paste-floor")).to_have_value(pasted())
        assert watched.page_errors == []


def _open_floor(page: Page, base: str, tmp_path: Path, floor_zone: dict[str, object]) -> None:
    stored = open_example_scheme(page, base, tmp_path)
    scene = cast(dict[str, object], stored["scene"])
    if "surface_zones_by_wall" not in scene:
        walls = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
        scene["surface_zones_by_wall"] = {name: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
                                          for name, value in walls.items()}
    cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])["floor"] = [{"area": "whole_wall", **floor_zone}]
    (tmp_path / "schemes" / "coated.json").write_text(json.dumps(dict(stored, scheme_id="coated"), ensure_ascii=False), encoding="utf-8")
    page.evaluate("loadSchemeList()")
    with page.expect_response("**/api/input-preview"):
        scheme_open_button(page, "coated").click()
    page.wait_for_function("!document.querySelector('main').inert")


def _saved_floor(page: Page, tmp_path: Path) -> dict[str, object]:
    autosave(page)
    scene = json.loads((tmp_path / "schemes" / "coated.json").read_text(encoding="utf-8"))["scene"]
    if "surface_zones_by_wall" not in scene:  # 六面都是整面固定阻抗時存成舊的一面一個數字
        return {"material": {"kind": "constant_impedance", "impedance_pa_s_m": scene["impedance_pa_s_per_m_by_wall"]["floor"]}}
    return cast(dict[str, object], scene["surface_zones_by_wall"]["floor"][0])


COAT = [{"kind": "porous", "material_class": "fibrous", "thickness_m": 0.03, "flow_resistivity_pa_s_m2": 12000.0}]
SCATTERING = {"value": 0.42, "source": "考卷自填，不是真材料的數字"}


def test_changing_the_original_wall_under_a_coat_keeps_the_coat(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第二步「構造與實測輸入」高 2-01（Astra）：地板貼了一層構造（原牆是多層構造），01 把原本的牆換成固定阻抗，
    修前整筆換掉、貼層與它的散射一起不見；修後只換貼層背後的牆。伺服器那半（換構造預設）由 test_wall_preset_keeps_coat 守。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1400) as watched:
        page = watched.page
        wall = page.request.get(f"{base}/api/input-defaults").json()["construction_presets"][0]["material"]
        _open_floor(page, base, tmp_path, {"material": {"kind": "mounted_on_wall", "layers": COAT, "wall": wall},
                                           "scattering": SCATTERING})
        reveal(page, "#material-kind-floor").select_option("constant_impedance")
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        floor = _saved_floor(page, tmp_path)
        material = cast(dict[str, object], floor["material"])
        layers = cast(list[dict[str, object]], material["layers"])
        assert material["kind"] == "mounted_on_wall" and [{key: layer[key] for key in COAT[0]} for layer in layers] == COAT, material
        assert cast(dict[str, object], material["wall"])["kind"] == "constant_impedance"
        assert floor["scattering"] == SCATTERING
        assert watched.page_errors == []


def test_replacing_a_whole_wall_kind_drops_the_old_scattering(tmp_path: Path, browser: Browser) -> None:
    """同上高 2-03：整面多層構造換成固定阻抗，上一種材料帶來的散射一起拿掉（修前留著，計算照舊用它）。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1400) as watched:
        page = watched.page
        preset = page.request.get(f"{base}/api/input-defaults").json()["construction_presets"][0]["material"]
        _open_floor(page, base, tmp_path, {"material": preset, "scattering": SCATTERING})
        reveal(page, "#material-kind-floor").select_option("constant_impedance")
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        floor = _saved_floor(page, tmp_path)
        assert cast(dict[str, object], floor["material"])["kind"] == "constant_impedance"
        assert "scattering" not in floor, floor
        assert watched.page_errors == []


def test_changing_the_wall_under_a_coat_to_a_preset_forgets_the_old_wall_scattering(tmp_path: Path, browser: Browser) -> None:
    """同上高 2-01 的審查補（Fable M2）：貼層背後的原牆換成多層構造預設，設計設定記的舊原牆散射也要拿掉（另兩條路本來就拿），
    不然之後在 03 拆掉貼層，新牆會拿到舊牆的散射。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1400) as watched:
        page = watched.page
        wall = {"kind": "constant_impedance", "impedance_pa_s_m": 2100.0}
        (tmp_path / "designs").mkdir(exist_ok=True)
        (tmp_path / "designs" / "coated.json").write_text(json.dumps({
            "schema_version": "aosr.zone_design.v1", "scheme_id": "coated",
            "zones": {"floor": {"whole_wall": {"mode": "fixed", "mounted_wall_scattering": SCATTERING}}}}), encoding="utf-8")
        _open_floor(page, base, tmp_path, {"material": {"kind": "mounted_on_wall", "layers": COAT, "wall": wall},
                                           "scattering": SCATTERING})
        reveal(page, "#material-kind-floor").select_option("assembly")
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        floor = _saved_floor(page, tmp_path)
        assert cast(dict[str, object], floor["material"])["kind"] == "mounted_on_wall"
        design = json.loads((tmp_path / "designs" / "coated.json").read_text(encoding="utf-8"))
        assert "mounted_wall_scattering" not in design["zones"].get("floor", {}).get("whole_wall", {}), design
        assert watched.page_errors == []


@pytest.mark.parametrize("case", ["kind", "preset", "coat"])
def test_changing_the_original_wall_forgets_the_pick_only_when_the_pick_was_that_wall(
        tmp_path: Path, browser: Browser, case: str) -> None:
    """逐塊審主線第二步 agy 第二輪 N-01：地板整面在 03 指定成材料庫一筆（設計設定記著選的是哪一筆）。「換原本的牆」換種類（kind）
    或換構造預設（preset）時整面那一塊換掉了，選的那一筆講的是舊那一塊，要拿掉；修前留著，伺服器拿新原牆去比舊那一筆，說對不上、
    有深度上限的就標紅擋開跑。貼層（coat）那一區換的只是貼層背後的牆，選的那一筆是貼層，照樣留著。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1400) as watched:
        page = watched.page
        presets = page.request.get(f"{base}/api/input-defaults").json()["construction_presets"]
        wall = presets[0]["material"]
        (tmp_path / "designs").mkdir(exist_ok=True)
        (tmp_path / "designs" / "coated.json").write_text(json.dumps({
            "schema_version": "aosr.zone_design.v1", "scheme_id": "coated",
            "zones": {"floor": {"whole_wall": {"mode": "fixed", "picked_entry": "my_floor"}}}}), encoding="utf-8")
        coat = {"kind": "mounted_on_wall", "layers": COAT, "wall": wall}
        _open_floor(page, base, tmp_path, {"material": coat if case == "coat" else wall})
        if case == "preset":
            reveal(page, "#preset-floor").select_option(presets[1]["id"])
        else:
            reveal(page, "#material-kind-floor").select_option("constant_impedance")
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        floor = _saved_floor(page, tmp_path)
        assert cast(dict[str, object], floor["material"])["kind"] == {"kind": "constant_impedance", "preset": "assembly",
                                                                      "coat": "mounted_on_wall"}[case]
        design = json.loads((tmp_path / "designs" / "coated.json").read_text(encoding="utf-8"))
        setting = design["zones"].get("floor", {}).get("whole_wall", {})
        assert ("picked_entry" in setting) == (case == "coat"), setting
        assert watched.page_errors == []
