"""01「初始材質」（#1342 設計稿 IA01）真網頁：一面一列（老闆 12-01 不要「牆 4 面」）加門窗照方案寫，▸ 打開換一筆材料庫裡本身就是一整面的材料，
存檔後方案那幾面逐欄等於材料庫那一筆；切了區的牆，沒圈的那一區與貼上去那幾層背後的牆一起換，貼上去的那幾層不動。

方案是這裡自編的（_furniture_cases 手定房間；前牆切兩區，一區貼玻璃棉在原牆上）；答案照考卷自己讀的材料庫那一筆。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Locator, Page, expect
from pydantic import TypeAdapter

from aosr.gui.material_editor import user_library_path
from aosr.materials.library import FixedEntry, LibraryEntry, builtin_entries, dump_user_library, fixed_surface
from tests.engine._input_step import in_step
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write

Doc = dict[str, object]
HARD = "hard_surface_average"
WOOL = "glass_wool_48k_50mm"


def _material(entry_id: str) -> Doc:
    entry, = [item for item in builtin_entries() if item.id == entry_id]
    material = fixed_surface(entry)
    assert material is not None
    return cast(Doc, material.model_dump(mode="json"))


def _filled(material: Doc) -> Doc:
    """實測表空白的虛部當 0（方案檔不收空白，進物理時本來就這樣補）。"""
    points = cast(list[Doc], material["points"])
    return material | {"points": [point | {"imag_pa_s_m": point.get("imag_pa_s_m") or 0.0} for point in points]}


def _row(page: Page, group: str) -> Locator:
    """右欄「材質」那一頁的那一列（12-05 右欄改分頁：in_step 先切到那一頁）。"""
    return in_step(page, f'#initial-materials .initial-row[data-group="{group}"]')


def _pick(page: Page, group: str, label: str) -> None:
    _row(page, group).click()
    page.locator("#initial-materials .initial-pick button").filter(has_text=label).click()
    expect(_row(page, group)).to_contain_text(label)


def _zoned_room() -> tuple[Doc, Doc]:
    """六面改成分區寫法；前牆（x0）切左右兩半，左半貼 48K 玻璃棉在原牆上，右半沒圈。回方案與原牆。"""
    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: dict[str, list[Doc]] = {wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
                                   for wall, value in impedance.items()}
    original: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": impedance["x0"]}
    wool = _material(WOOL)
    zones["x0"] = [{"area": "rectangle", "id": "a", "u_m": [0.0, 3.0], "v_m": [0.0, 3.2],
                    "material": {"kind": "mounted_on_wall", "layers": wool["layers"], "wall": original}},
                   {"area": "rectangle", "id": "b", "u_m": [3.0, 6.0], "v_m": [0.0, 3.2], "material": original}]
    scene["surface_zones_by_wall"] = zones
    return document, original


def test_rows_follow_the_scheme_and_a_new_wall_material_saves(tmp_path: Path, browser: Browser) -> None:
    document, original = _zoned_room()
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        rows = in_step(page, "#initial-materials .initial-row")
        expect(rows).to_have_count(6)  # 門窗不在這裡，自己一頁（12-05）
        front = _row(page, "x0")
        number = f"{cast(float, original['impedance_pa_s_m']):,.12g}"
        expect(front).to_contain_text(f"固定阻抗 {number}")
        expect(in_step(page, "#initial-openings-count")).to_contain_text("沒有")  # 貼玻璃棉那一區不是門窗
        front = _row(page, "x0")
        front.click()
        choices = page.locator("#initial-materials .initial-pick button")
        expect(choices.filter(has_text="固定阻抗")).to_have_attribute("aria-pressed", "true")
        expect(choices.filter(has_text="門")).to_have_count(0)  # 門窗不當初始材質
        expect(choices.filter(has_text="窗")).to_have_count(0)
        choices.filter(has_text="一般硬牆面").click()
        expect(front).to_contain_text("一般硬牆面")
        expect(_row(page, "xL")).to_contain_text("固定阻抗")  # 別面沒動
        expect(_row(page, "floor")).to_contain_text("固定阻抗")
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        walls = stored["scene"]["surface_zones_by_wall"]
        hard = _filled(_material(HARD))
        for wall in ("xL", "y0", "yL"):
            assert walls[wall][0]["material"] == {"kind": "constant_impedance", "impedance_pa_s_m": original["impedance_pa_s_m"]}
        mounted, plain = walls["x0"]
        assert plain["material"] == hard
        assert mounted["material"]["wall"] == hard
        assert mounted["material"]["layers"] == _material(WOOL)["layers"]  # 貼上去的那幾層不動
        assert walls["floor"][0]["material"] == {"kind": "constant_impedance", "impedance_pa_s_m": original["impedance_pa_s_m"]}
        _assert_quiet(watched)


def test_a_zone_assigned_its_own_material_stays_and_a_replaced_zone_drops_the_old_scattering(tmp_path: Path, browser: Browser) -> None:
    """審查（#1425 第 9、10 條）：後牆切兩區，右半在分區設計裡明寫指定材料（材料剛好跟原牆一樣），換後牆那一列時不准被換掉；
    右牆整面一區原本帶散射係數，換成沒帶散射的材料後那一格要拿掉，不留上一種材料的。"""
    document, original = _zoned_room()
    scene = cast(Doc, document["scene"])
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    zones["y0"] = [{"area": "rectangle", "id": "c", "u_m": [0.0, 3.5], "v_m": [0.0, 3.2], "material": original},
                   {"area": "rectangle", "id": "d", "u_m": [3.5, 7.0], "v_m": [0.0, 3.2], "material": original}]
    zones["xL"][0]["scattering"] = {"value": 0.4, "source": "考卷自編"}
    _write(tmp_path, document)
    (tmp_path / "designs").mkdir(exist_ok=True)
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM,
              "zones": {"y0": {"c": {"mode": "keep_original"}, "d": {"mode": "fixed"}}}}
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps(design), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _pick(page, "y0", "一般硬牆面")
        _pick(page, "xL", "一般硬牆面")
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        walls = stored["scene"]["surface_zones_by_wall"]
        hard = _filled(_material(HARD))
        plain, assigned = walls["y0"]
        assert plain["material"] == hard
        assert assigned["material"] == original  # 明寫指定的那一區不動
        assert walls["xL"][0]["material"] == hard and "scattering" not in walls["xL"][0]
        _assert_quiet(watched)


def test_walls_then_ceiling_save_when_the_original_scheme_was_archived(tmp_path: Path, browser: Browser) -> None:
    """老闆 12-01 那一次：設計設定的原方案已經封存。01 換前牆，再換天花；兩下都存得進去，左下不跳「每一區的做法沒存成」，
    天花真的換成石膏板吊頂（以前回「方案沒有變動」、天花還是 1,646.4）。"""
    document, _original = _zoned_room()
    _write(tmp_path, document)
    (tmp_path / "designs").mkdir(exist_ok=True)
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM, "original_scheme_id": "archived-before",
              "zones": {"ceiling": {"whole_wall": {"mode": "fixed", "max_depth_m": 0.2}}}}
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps(design), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        picks = page.locator("#initial-materials .initial-pick button")
        _pick(page, "x0", "石膏板牆")
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "saved")
        ceiling = _row(page, "ceiling")
        ceiling.click()
        picks.filter(has_text="石膏板吊頂").click()
        expect(ceiling).to_contain_text("石膏板吊頂")
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "saved")
        assert "沒存成" not in page.locator("#messages").inner_text()
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        ceiling_zones = stored["scene"]["surface_zones_by_wall"]["ceiling"]
        assert [zone["material"] for zone in ceiling_zones] == [_material("plasterboard_ceiling")]
        _assert_quiet(watched)


def test_a_wall_row_leaves_a_whole_wall_that_zone_design_assigned(tmp_path: Path, browser: Browser) -> None:
    """Astra 審介面包二第 1 條：03 給右牆（沒切區的整面一區）明寫指定材料，01 換別面牆時那一面不准被換掉；
    一面一列之後（老闆 12-01）換的是哪一面就只換那一面：後牆整面照換，右牆留著指定的那一筆。"""
    document, _original = _zoned_room()
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    assigned = zones["xL"][0]["material"]
    _write(tmp_path, document)
    (tmp_path / "designs").mkdir(exist_ok=True)
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM, "zones": {"xL": {"whole_wall": {"mode": "fixed"}}}}
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps(design), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _pick(page, "yL", "一般硬牆面")
        expect(_row(page, "xL")).to_contain_text("固定阻抗")  # 右牆留著指定的那一筆
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        walls = stored["scene"]["surface_zones_by_wall"]
        assert walls["xL"][0]["material"] == assigned  # 03 明寫指定的整面不動
        assert walls["yL"][0]["material"] == _filled(_material(HARD))
        _assert_quiet(watched)


def test_a_pick_waiting_for_the_lock_is_dropped_when_another_room_opens_meanwhile(tmp_path: Path, browser: Browser) -> None:
    """Astra 審介面包二第 2 條：在 A 按天花換材料時整頁正鎖著（自動存檔）；鎖一放開緊接著打開 B（打開又拿鎖），
    等完時表單上已經是 B——按給 A 的那一下不准套到 B 的天花。"""
    document, _original = _zoned_room()
    _write(tmp_path, document)
    other = f"{ROOM}-b"
    second = json.loads(json.dumps(document)) | {"scheme_id": other}
    _write(tmp_path, second)
    ceiling_before = cast(dict[str, list[Doc]], cast(Doc, second["scene"])["surface_zones_by_wall"])["ceiling"][0]["material"]
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        page.evaluate("inputBusy = true")  # 替自動存檔拿著鎖
        _row(page, "ceiling").click()
        page.locator("#initial-materials .initial-pick button").filter(has_text="石膏板吊頂").click()
        # 鎖放開的同一刻打開 B（openScheme 同步拿鎖），天花那一下還在等。
        assert page.evaluate("name => { inputBusy = false; return openScheme(name); }", other) is True
        page.wait_for_function("name => document.getElementById('save-id').value === name", arg=other)
        page.wait_for_timeout(300)  # 等的那一下每 50 ms 看一次鎖：給它時間醒來
        page.wait_for_function("!inputBusy")
        shown = page.evaluate("scheme.scene.surface_zones_by_wall.ceiling[0].material")
        assert shown == ceiling_before
        expect(page.locator('#initial-materials .initial-row[data-group="ceiling"]')).not_to_contain_text("石膏板吊頂")
        _assert_quiet(watched)


def test_each_face_lists_its_own_materials_by_full_name(tmp_path: Path, browser: Browser) -> None:
    """老闆 12-04：牆的選單有「石膏板吊頂」、天花的有磚牆；「木地板」看不出是哪一種；選了自己做的「木地板 貼混凝土」
    （固定阻抗）卻寫「固定阻抗 61,740」；自己做的天花選不到、自己做的玻璃窗跑進牆的選單。這裡用合成材料庫（考卷自編）：
    地板是自己那一筆固定阻抗，列上寫它的全名；牆的選單沒有吊頂、天花、玻璃窗；天花的選單有吊頂、混凝土、自己做的天花，
    沒有磚牆與石膏板牆；地板的選單寫全名。選自己做的天花，存進去的就是那一筆的構造。"""
    document, _original = _zoned_room()
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    entries = TypeAdapter(tuple[LibraryEntry, ...]).validate_python(SAMPLE_USER_ENTRIES)
    floor = next(entry for entry in entries if entry.id == "joist_floor_plank_fixed")
    ceiling = next(entry for entry in entries if entry.id == "ceiling_gypsum9mm_gap300")
    assert isinstance(floor, FixedEntry) and isinstance(ceiling, FixedEntry)
    zones["floor"][0]["material"] = floor.material.model_dump(mode="json")
    _write(tmp_path, document)
    user_library_path(tmp_path).write_text(dump_user_library(entries), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(_row(page, "floor")).to_contain_text(floor.label)
        choices = page.locator("#initial-materials .initial-pick button")
        _row(page, "x0").click()
        expect(choices.filter(has_text="磚牆（粉刷）")).to_have_count(1)
        for word in ("吊頂", "天花", "玻璃窗"):
            expect(choices.filter(has_text=word)).to_have_count(0)
        _row(page, "ceiling").click()
        expect(choices.filter(has_text="石膏板吊頂")).to_have_count(1)
        expect(choices.filter(has_text="平滑混凝土")).to_have_count(1)
        for word in ("磚牆", "石膏板牆", "玻璃窗"):
            expect(choices.filter(has_text=word)).to_have_count(0)
        shots = Path(os.environ.get("AOSR_SHOTS") or tmp_path)
        page.locator("#initial-materials").screenshot(path=str(shots / "initial-ceiling-menu.png"))
        _row(page, "floor").click()
        expect(choices.filter(has_text="木地板（墊木條鋪在混凝土上）")).to_have_count(1)
        expect(choices.filter(has_text=floor.label)).to_have_attribute("aria-pressed", "true")
        _pick(page, "ceiling", ceiling.label)
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert stored["scene"]["surface_zones_by_wall"]["ceiling"][0]["material"] == ceiling.material.model_dump(mode="json")
        _assert_quiet(watched)
