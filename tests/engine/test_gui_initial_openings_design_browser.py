"""逐塊審主線第二步「材料庫與設計器」高 1、高 4（Astra）：01 加門窗、刪門窗時，牆上其他區的材料、散射與 03 的做法怎麼跟著走。

- 高 1：整面貼好一層構造（帶自己的散射）的前牆，01 加一扇窗再刪掉；修前伺服器把整面合回一區、照窗那一塊繼承，網頁把它換成
  裸牆，貼層與散射全不見。修後周圍一樣的那一份接回整面。
- 高 2（＋「構造與實測輸入」高 2-02）：背後固定放材料庫一筆的牆，01 換原牆換的是設計設定記的原牆，不是背後那一筆。
- 高 4：03 把整面前牆交給搜尋、只准 48K 棉；01 在這面加一扇門，修前切牆照位置把整份搜尋設定抄給門，門成了可換棉的搜尋區。
  修後新門不帶牆的做法，牆照舊交給搜尋。

方案是考卷自編的那一間（test_gui_input_room_section_browser 的房間），不是老闆的房間。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from aosr.materials.library import builtin_entries, fixed_surface
from tests.engine._construction_preset_answers import FITTED_VPR_IDS
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_initial_materials_browser import HARD, _filled, _material, _pick
from tests.engine.test_gui_initial_openings_browser import DOOR, WINDOW, _open_openings, _row
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write

Doc = dict[str, object]
COAT = [{"kind": "porous", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0}]
SCATTERING = {"value": 0.42, "source": "考卷自填，不是真材料的數字"}


def _room_with_front(front: Doc) -> Doc:
    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    if "surface_zones_by_wall" not in scene:
        walls = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
        scene["surface_zones_by_wall"] = {name: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
                                          for name, value in walls.items()}
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    zones["x0"] = [{"area": "whole_wall", **front}]
    return document


def _design(tmp_path: Path, zones: Doc) -> None:
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps(
        {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM, "zones": zones}), encoding="utf-8")


def _stored(tmp_path: Path, folder: str) -> Doc:
    return cast(Doc, json.loads((tmp_path / folder / f"{ROOM}.json").read_text(encoding="utf-8")))


def _stored_front(tmp_path: Path) -> list[Doc]:
    scene = cast(Doc, _stored(tmp_path, "schemes")["scene"])
    return cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])["x0"]


def _add(page: Page, kind: str) -> None:
    _open_openings(page)
    editor = page.locator(".initial-openings")
    editor.get_by_label("加在哪面牆").select_option(label="前牆")
    editor.get_by_label("加哪一種").select_option(kind)
    editor.locator("#initial-opening-add").click()


def test_deleting_the_last_window_keeps_the_coat_on_the_whole_wall(tmp_path: Path, browser: Browser) -> None:
    wall = {"kind": "constant_impedance", "impedance_pa_s_m": 7654.0}
    _write(tmp_path, _room_with_front({"material": {"kind": "mounted_on_wall", "layers": COAT, "wall": wall}, "scattering": SCATTERING}))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _add(page, WINDOW)
        expect(_row(page)).to_contain_text("窗 1")
        page.locator(".initial-openings .initial-opening").get_by_role("button", name="刪掉").click()
        expect(_row(page)).to_contain_text("沒有")
        _save(page)
        front, = _stored_front(tmp_path)
        material = cast(Doc, front["material"])
        assert front["area"] == "whole_wall" and material["kind"] == "mounted_on_wall", front
        assert material["wall"] == wall and front["scattering"] == SCATTERING
        assert [{key: layer[key] for key in COAT[0]} for layer in cast(list[Doc], material["layers"])] == COAT
        _assert_quiet(watched)


def test_a_new_door_does_not_take_the_wall_search_setting(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room_with_front({"material": {"kind": "constant_impedance", "impedance_pa_s_m": 7654.0}}))
    search = {"mode": "search", "allowed": ["glass_wool_48k"]}
    _design(tmp_path, {"x0": {"whole_wall": search}})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _add(page, DOOR)
        expect(_row(page)).to_contain_text("門 1")
        door = cast(str, page.evaluate("initialOpenings.items('x0')[0].id"))
        _save(page, design=True)
        zones = cast(dict[str, dict[str, Doc]], _stored(tmp_path, "designs")["zones"])["x0"]
        assert zones.get(door, {}).get("mode") != "search", zones
        assert [setting for key, setting in zones.items() if key != door] and all(
            setting == search for key, setting in zones.items() if key != door), zones
        _assert_quiet(watched)


def test_changing_the_original_wall_behind_a_backing_keeps_the_backing(tmp_path: Path, browser: Browser) -> None:
    """同一組高 2＋「構造與實測輸入」高 2-02（Astra）：03 把整面前牆交給搜尋、背後固定放 VPR（方案那一區放 VPR，換之前的原牆記在
    設計設定）。01 把前牆的初始材質換成「一般硬牆面」：修前把 VPR 當原牆換掉、設計設定還記著舊原牆；修後 VPR 照樣在，
    設計設定記的原牆換成新的。「換原本的牆」那張表單不改這種牆，只寫原本的牆是什麼、到哪裡改。"""
    vpr_id, = FITTED_VPR_IDS
    vpr_entry, = [item for item in builtin_entries() if item.id == vpr_id]
    material = fixed_surface(vpr_entry)
    assert material is not None
    vpr = cast(Doc, material.model_dump(mode="json"))
    old_wall = {"kind": "constant_impedance", "impedance_pa_s_m": 7654.0}
    _write(tmp_path, _room_with_front({"material": vpr}))
    _design(tmp_path, {"x0": {"whole_wall": {"mode": "search", "backing_entry": vpr_id, "backing_wall": old_wall,
                                            "replaced_entry": "glass_single_3mm"}}})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        page.wait_for_function("zoneLimitsFresh()")
        expect(page.locator("#backed-wall-x0")).to_contain_text("背後換成")
        assert "x0" not in cast(list[str], page.evaluate("formWalls()"))
        _pick(page, "x0", "一般硬牆面")
        _save(page, design=True)
        front, = _stored_front(tmp_path)
        assert front["material"] == vpr, "背後那一筆被當原牆換掉了"
        setting = cast(dict[str, dict[str, Doc]], _stored(tmp_path, "designs")["zones"])["x0"]["whole_wall"]
        assert setting["backing_entry"] == vpr_id and setting["backing_wall"] == _filled(_material(HARD)), setting
        assert "replaced_entry" not in setting, "原牆換了，講舊那一塊的紀錄要拿掉（Fable 審 M1）"
        _assert_quiet(watched)


def test_changing_a_whole_wall_picked_on_03_forgets_the_pick(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第二步 agy 第二輪 B04：03 把整面前牆指定成材料庫一筆（設計設定記著選的是哪一筆），01 把前牆的初始材質換成
    「一般硬牆面」。整面一區照樣換掉，選的那一筆講的是舊那一塊；修前只拿掉「取代牆面的那一筆」，選的那一筆留著，伺服器拿新原牆
    去比舊那一筆，說對不上、有深度上限的就標紅擋開跑。"""
    vpr_id, = FITTED_VPR_IDS
    vpr_entry, = [item for item in builtin_entries() if item.id == vpr_id]
    material = fixed_surface(vpr_entry)
    assert material is not None
    _write(tmp_path, _room_with_front({"material": cast(Doc, material.model_dump(mode="json"))}))
    _design(tmp_path, {"x0": {"whole_wall": {"mode": "fixed", "picked_entry": vpr_id}}})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        page.wait_for_function("zoneLimitsFresh()")
        _pick(page, "x0", "一般硬牆面")
        _save(page, design=True)
        front, = _stored_front(tmp_path)
        assert front["material"] == _filled(_material(HARD))
        setting = cast(dict[str, dict[str, Doc]], _stored(tmp_path, "designs")["zones"]).get("x0", {}).get("whole_wall", {})
        assert "picked_entry" not in setting, setting
        _assert_quiet(watched)
