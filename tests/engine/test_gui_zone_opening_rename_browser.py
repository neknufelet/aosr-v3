"""「選整面」不准把門窗選進去（選進去，下一次套用就改掉門窗）。材料、房間都是考卷自己編的。
Astra 補審 #1203-1（12-01）：靠顯示名有沒有「門」「窗」認開口，窗改名成「Studio glazing」就不算窗；現在照材料庫的門窗分類認。
Astra 補審 #1272-2（12-01）：開著左右對稱，整面裡的板子跟對面的門互為鏡像，選整面時把門當夥伴加回來；現在夥伴是門窗就不加。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect
from pydantic import TypeAdapter

from aosr.materials.library import LibraryEntry, dump_user_library
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._zone_naming_room import ZONE_NAMING_LIBRARY
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import _shown
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME as SYMMETRY, symmetry_document
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_overview_tasks_browser import _SELECTED, _library, _open_overview, _prepare, _settled
from tests.engine._input_step import in_step
from tests.engine.test_gui_input_clear_undo_browser import _release


def test_a_renamed_window_is_still_left_out_of_the_whole_face(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    renamed = [dict(entry, label="Studio glazing") if entry["id"] == "sample_window_glass_5mm" else entry
               for entry in cast(list[dict[str, object]], json.loads(json.dumps(ZONE_NAMING_LIBRARY)))]
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    (tmp_path / "materials.json").write_text(dump_user_library(adapter.validate_python([*renamed, *SAMPLE_USER_ENTRIES])),
                                             encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        assert _shown(page, "opening") == {"xL/door", "xL/window"}
        page.locator("#zone-whole-xL").click()
        expect(page.locator("#zone-map [data-selected=true]").first).to_be_attached()
        picked = set(cast(list[str], page.evaluate(_SELECTED)))
        assert picked and all(zone.startswith("xL/") for zone in picked), picked
        assert not picked & {"xL/door", "xL/window"}, f"選整面把門窗選進去了：{picked}"
        assert watched.page_errors == []


def test_a_door_mirroring_a_panel_is_not_pulled_into_the_whole_face(tmp_path: Path, browser: Browser) -> None:
    document = symmetry_document({"x0": FRONT_PAIR})
    door = next(entry for entry in ZONE_NAMING_LIBRARY if entry["id"] == "sample_door_solid_26kg")["material"]
    scene = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])
    next(zone for zone in scene["surface_zones_by_wall"]["x0"] if zone.get("id") == "a")["material"] = door
    _write(tmp_path, document)
    _library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SYMMETRY)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        assert "x0/a" in _shown(page, "opening")
        page.locator("#zone-whole-x0").click()
        _settled(page)
        expect(page.locator("#zone-map [data-selected=true]").first).to_be_attached()
        picked = set(cast(list[str], page.evaluate(_SELECTED)))
        assert "x0/b" in picked and all(zone.startswith("x0/") for zone in picked), picked
        assert "x0/a" not in picked, f"選整面把鏡像那一扇門當夥伴加回來了：{picked}"
        assert watched.page_errors == []


def test_a_built_in_window_counted_as_a_surface_is_left_out_of_the_whole_face(tmp_path: Path, browser: Browser) -> None:
    """Astra 再審 #1473 r1-3：內建的單層玻璃窗是固定阻抗，材料庫把它歸在「牆面地面本身」那一組、不在門窗組；修前「選整面」
    照組別認門窗，就把它選進去、下一次套用把窗換掉。現在那一組裡名字帶門、窗的（同初始材質那一頁的認法）也算門窗。"""
    from aosr.materials.library import builtin_entries, fixed_surface

    window = next(entry for entry in builtin_entries() if entry.id == "glass_single_3mm")
    surface = fixed_surface(window)
    assert surface is not None
    document = symmetry_document({"x0": FRONT_PAIR})
    scene = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])
    next(zone for zone in scene["surface_zones_by_wall"]["x0"] if zone.get("id") == "a")["material"] = surface.model_dump(mode="json")
    _write(tmp_path, document)
    _library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SYMMETRY)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        assert "x0/a" in _shown(page, "opening")
        page.locator("#zone-whole-x0").click()
        _settled(page)
        expect(page.locator("#zone-map [data-selected=true]").first).to_be_attached()
        picked = set(cast(list[str], page.evaluate(_SELECTED)))
        assert picked and "x0/a" not in picked, f"選整面把內建的窗選進去了：{picked}"
        assert watched.page_errors == []


def test_the_whole_face_waits_for_the_verdict_before_leaving_out_a_designed_window(tmp_path: Path, browser: Browser) -> None:
    """Astra 再審 #1473 r1-4：設計器做的窗（門窗組的多層構造）要等限制檢查回來、認出「選上去的就是這一筆」才知道它是窗。
    修前判決還在路上時按「選整面」，那一刻還認不出窗，就把它選進去，套用時一起換掉。現在選整面先等判決回來再算整面。"""
    from playwright.sync_api import Route

    from aosr.gui.zone_design import DesignSettings, write_design
    from aosr.materials.library import fixed_surface
    from aosr.reporting.scheme import Scheme
    from tests.engine._construction_cases import construction

    window_doc = construction("air", "door_window", id="studio_window", label="自編隔音窗")
    window: LibraryEntry = TypeAdapter(LibraryEntry).validate_python(window_doc)
    surface = fixed_surface(window)
    assert surface is not None
    document = symmetry_document({"x0": FRONT_PAIR})
    scene = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])
    next(zone for zone in scene["surface_zones_by_wall"]["x0"] if zone.get("id") == "a")["material"] = surface.model_dump(mode="json")
    _write(tmp_path, document)
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    (tmp_path / "materials.json").write_text(dump_user_library(adapter.validate_python(
        [*ZONE_NAMING_LIBRARY, *SAMPLE_USER_ENTRIES, window_doc])), encoding="utf-8")
    (tmp_path / "designs").mkdir(exist_ok=True)
    write_design(tmp_path, DesignSettings.model_validate({
        "scheme_id": SYMMETRY, "schema_version": "aosr.zone_design.v1",
        "zones": {"x0": {"a": {"mode": "fixed", "picked_entry": "studio_window"}}}}), Scheme.model_validate(document))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        held: list[Route] = []
        page.route("**/api/zone-limits", lambda route: held.append(route))   # 打開之後的判決一直卡在路上
        _open_scheme(page, SYMMETRY, checks_held=True)
        in_step(page, "#zone-page-open").click()
        assert page.evaluate("zoneLimitsFresh()") is False
        page.locator("#zone-whole-x0").click()
        _release(held)   # 扣著的先放行，再拿掉攔截：攔截一直開著，拿掉不會順手放行（test_gui_browser._open）
        page.unroute("**/api/zone-limits")   # 之後的照常放行
        _settled(page)
        expect(page.locator("#zone-map [data-selected=true]").first).to_be_attached()
        picked = set(cast(list[str], page.evaluate(_SELECTED)))
        assert picked and "x0/a" not in picked, f"判決還沒回來時選整面，把設計器做的窗選進去了：{picked}"
        assert watched.page_errors == []
