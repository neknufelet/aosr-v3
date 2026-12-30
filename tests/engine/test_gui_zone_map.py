"""挑材料頁房間圖的原料（zone_map.py；老闆 11-29「auto1 auto2 誰知道是哪一面」）。

抓：區的框、做法、准用、起點、最深沒照開跑計畫排；「指定」或保留原牆的區沒畫成初始材質；
喇叭與主位沒帶給瀏覽器（號碼與位置名靠它們算）；牆名、切區容差、自動補格前綴沒跟「這間房貼什麼」同一份。
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.gui.zone_edit import EDGE_MERGE_TOL
from aosr.gui.zone_map import section_layers
from aosr.materials.construction_models import Assembly, ConstantImpedance
from aosr.physics.zone_fill import FILL_PREFIX
from tests.engine._plan_page import plan_page
from tests.engine._direct_gui_cases import _direct_data
from tests.engine._gradient_gui_cases import NAME, _jobs, _scheme
from tests.engine._fake_launcher import FakeLauncher

Record = dict[str, object]


def _zone_map(tmp_path: Path) -> Record:
    data_dir = _direct_data(tmp_path)
    design = DesignSettings(scheme_id=NAME, zones={
        "x0": {"r0_c0": ZoneDesign(mode="search", max_depth_m=0.15, allowed=("glass_wool_48k", "none")),
               "r1_c1": ZoneDesign(mode="search")},
        "ceiling": {"r0_c1": ZoneDesign(mode="keep_original")}})
    write_design(data_dir, design, _scheme())
    return cast(Record, plan_page(_jobs(data_dir, FakeLauncher()), NAME)["zone_map"])


def test_search_zones_carry_their_box_allowed_start_and_depth(tmp_path: Path) -> None:
    walls = cast(dict[str, list[Record]], _zone_map(tmp_path)["walls"])
    rows = {row["key"]: row for row in walls["x0"]}
    assert rows["r0_c0"] == {"key": "r0_c0", "mode": "search", "entry": None, "u_m": [0.0, 2.0], "v_m": [0.0, 1.5],
                             "allowed": ["48K 玻璃棉（可調厚度與空腔）", "不貼"],
                             "start": "48K 玻璃棉 50 mm＋50 mm 空腔", "front_m": 0.15}
    # 沒設深度、沒寫准用：不寫最深，准用是 None（全部可調材料都試）。
    assert rows["r1_c1"]["allowed"] is None and "front_m" not in rows["r1_c1"]
    # 沒交給搜尋的區都是初始材質（原本的牆沒貼東西），不帶准用、起點、最深。
    assert rows["r0_c1"] == {"key": "r0_c1", "mode": "keep", "entry": None, "u_m": [2.0, 4.0], "v_m": [0.0, 1.5]}
    assert {row["mode"] for row in walls["ceiling"]} == {"keep"}
    assert walls["floor"] == [{"key": "whole_wall", "mode": "keep", "entry": None}]


def test_the_map_carries_room_names_markers_and_the_zone_page_numbering_inputs(tmp_path: Path) -> None:
    data = _zone_map(tmp_path)
    assert data["room"] == {"Lx": 6.0, "Ly": 4.0, "Lz": 3.0}
    assert data["wall_names"] == wall_words(_scheme())
    assert data["tolerance_m"] == EDGE_MERGE_TOL and data["fill_prefix"] == FILL_PREFIX
    assert data["markers"] == [
        {"kind": "speaker", "name": "左聲道喇叭", "point": [1.0, 1.3, 1.2]},
        {"kind": "speaker", "name": "右聲道喇叭", "point": [1.0, 2.5, 1.2]},
        {"kind": "seat", "name": "主位", "point": [3.2, 1.9, 1.2]}]


def test_layered_materials_become_the_card_section_from_the_room_side() -> None:
    """右欄剖面圖那幾層（老闆 11-29「右邊看文字不直覺」）：房間側 → 牆體側、一兩個字的名字、厚度；板沒有厚度欄記 0；
    固定阻抗畫不出剖面，回 None。"""
    assembly = Assembly.model_validate({"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "board", "surface_mass_kg_m2": 5.0, "resistance_pa_s_m": 500.0},
        {"kind": "porous", "thickness_m": 0.1, "flow_resistivity_pa_s_m2": 8644.0, "material_class": "foam"},
        {"kind": "air", "thickness_m": 0.05}]})
    assert section_layers(assembly) == [{"kind": "sheet", "word": "板", "m": 0.0}, {"kind": "porous", "word": "泡棉", "m": 0.1},
                                 {"kind": "air", "word": "空腔", "m": 0.05}]
    assert section_layers(ConstantImpedance.model_validate({"kind": "constant_impedance", "impedance_pa_s_m": 5000.0})) is None


def test_a_six_wall_scheme_without_zone_lists_still_draws_every_wall_as_one_zone(tmp_path: Path) -> None:
    """審查 #1374 第 9 條：舊格式六面固定阻抗（沒有分區清單）圖上一區都沒有。每一面要是整面一區，做法照計畫。"""
    data_dir = _direct_data(tmp_path, "whole", {"x0": {"whole_wall": "search"}})
    walls = cast(dict[str, list[Record]], cast(Record, plan_page(_jobs(data_dir, FakeLauncher()), NAME)["zone_map"])["walls"])
    assert sorted(walls) == sorted(["x0", "xL", "y0", "yL", "floor", "ceiling"])
    assert walls["x0"] == [{"key": "whole_wall", "mode": "search", "entry": None, "allowed": None, "start": walls["x0"][0]["start"]}]
    assert {row["mode"] for wall in ("xL", "y0", "yL", "floor", "ceiling") for row in walls[wall]} == {"keep"}


def test_a_family_the_cap_blocks_is_not_listed_as_usable(tmp_path: Path) -> None:
    """審查 #1374 第 11 條：沒寫准用、這一塊上限 6 公分，使用者那一組最淺 8 公分放不下：卡上不能說「全部可調材料」，
    放得下的照列、加「不貼」，放不下的另列。"""
    from tests.engine.test_gui_zone_limits_browser import _deep_user_library

    data_dir = _direct_data(tmp_path)
    (data_dir / "materials.json").write_text(_deep_user_library(), encoding="utf-8")
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones={"x0": {"r1_c1": ZoneDesign(mode="search", max_depth_m=0.06)}}), _scheme())
    walls = cast(dict[str, list[Record]], cast(Record, plan_page(_jobs(data_dir, FakeLauncher()), NAME)["zone_map"])["walls"])
    row = next(row for row in walls["x0"] if row["key"] == "r1_c1")
    assert row["allowed"] == ["48K 玻璃棉（可調厚度與空腔）", "24K 玻璃棉（可調厚度與空腔）", "96K 玻璃棉（可調厚度與空腔）", "不貼"]
    assert row["blocked"] == ["深背岩棉（自填）"]


def test_setting_the_baseline_is_refused_while_a_halfway_record_is_left(tmp_path: Path) -> None:
    """新乙複查高：這一份方案還留著「換到一半」紀錄（還沒放回原本的）時，挑材料頁指「原本的房間」不准寫。
    這條路直接呼叫 write_design、不看紀錄：修前用同一個檔名把留著的紀錄蓋成現在混版的位元組、寫成功再刪掉，
    原本的位元組沒了、封鎖自動解除、混版變成永久。被擋時紀錄檔與做法檔的位元組都不准動。"""
    from aosr.gui.zone_design import UNFINISHED_WORDS, begin_swaps

    data_dir = _direct_data(tmp_path)
    other = _scheme().model_copy(update={"scheme_id": "other"})
    (data_dir / "schemes" / "other.json").write_text(other.model_dump_json(), encoding="utf-8")
    saved = DesignSettings(scheme_id=NAME, zones={"x0": {"r0_c0": ZoneDesign(mode="search", max_depth_m=0.12)}})
    write_design(data_dir, saved, _scheme())
    design_file = data_dir / "designs" / f"{NAME}.json"
    journal, _ = begin_swaps(data_dir, NAME, [design_file])  # 上一次存到一半、還沒放回原本的
    record = journal.read_bytes()
    # 兩次呼叫之間把做法檔改成別的內容：紀錄若被重蓋，位元組就會不一樣（把檢查挪到寫紀錄之後的「先蓋再丟」也抓得到）。
    design_file.write_text(saved.model_copy(update={"room_max_depth_m": 0.05}).model_dump_json(), encoding="utf-8")
    changed = design_file.read_bytes()
    jobs = _jobs(data_dir, FakeLauncher())
    with pytest.raises(ValueError) as refused:
        jobs.set_baseline(NAME, "other")
    assert UNFINISHED_WORDS in str(refused.value), str(refused.value)
    assert journal.read_bytes() == record, "留著的還原紀錄被蓋掉了"
    assert design_file.read_bytes() == changed, "做法檔被寫了"


def test_setting_the_baseline_changes_only_that_field_in_the_saved_design(tmp_path: Path) -> None:
    """審查 #1374：挑材料頁指「原本的房間」只改設計設定那一格（在存檔那一把鎖裡讀、改、寫），別的分頁剛存的深度、准用不被蓋掉；
    指自己、指不在的方案照拒。"""
    from aosr.gui.zone_design import read_design

    data_dir = _direct_data(tmp_path)
    other = _scheme().model_copy(update={"scheme_id": "other"})
    (data_dir / "schemes" / "other.json").write_text(other.model_dump_json(), encoding="utf-8")
    saved = DesignSettings(scheme_id=NAME, zones={"x0": {"r0_c0": ZoneDesign(mode="search", max_depth_m=0.12)}})
    write_design(data_dir, saved, _scheme())
    jobs = _jobs(data_dir, FakeLauncher())
    assert jobs.set_baseline(NAME, "other") == {"scheme_id": NAME, "original_scheme_id": "other"}
    assert read_design(data_dir, NAME) == saved.model_copy(update={"original_scheme_id": "other"})
    for bad in (NAME, "missing"):
        try:
            jobs.set_baseline(NAME, bad)
        except (ValueError, FileNotFoundError):
            continue
        raise AssertionError(f"指 {bad} 應該被拒")


def test_a_finished_product_the_family_already_covers_is_not_listed(tmp_path: Path) -> None:
    """逐塊審主線第五步 Astra 5b 5-18：同勾 48K 玻璃棉家族、它的 50 mm 成品與「不貼」，上限 0.2 公尺。開跑計畫的准用清單
    已經拿掉家族涵蓋的成品（只剩家族與不貼），修前圖上照逐組深度判決照列三種，列出了程式不會另外試的那一筆。"""
    data_dir = _direct_data(tmp_path)
    design = DesignSettings(scheme_id=NAME, zones={"x0": {"r0_c0": ZoneDesign(
        mode="search", max_depth_m=0.2, allowed=("glass_wool_48k", "glass_wool_48k_50mm_gap50", "none"))}})
    write_design(data_dir, design, _scheme())
    walls = cast(dict[str, list[Record]], cast(Record, plan_page(_jobs(data_dir, FakeLauncher()), NAME)["zone_map"])["walls"])
    row = next(row for row in walls["x0"] if row["key"] == "r0_c0")
    assert row["allowed"] == ["48K 玻璃棉（可調厚度與空腔）", "不貼"]


def test_a_fixed_zone_whose_library_entry_was_deleted_is_still_drawn_as_fixed(tmp_path: Path) -> None:
    """逐塊審主線第五步 Astra 5b 5-19：固定區的設計設定記著 replaced_entry（那一塊是材料庫哪一筆直接取代牆面的），方案存的是
    那一份實測板；材料庫刪掉那一筆之後，修前圖上認不出它、畫成保留原牆。"""
    from aosr.reporting.scheme import Scheme
    from tests.engine._surface_zone_cases import NEW
    from tests.engine._gradient_gui_cases import _scheme_document

    data_dir = _direct_data(tmp_path)
    document = _scheme_document("zoned")
    zones = cast(dict[str, list[Record]], cast(Record, document["scene"])[NEW])
    next(zone for zone in zones["x0"] if zone.get("id") == "r0_c0")["material"] = {
        "kind": "measured_impedance", "source_and_conditions": "考卷自編的兩列",
        "points": [{"frequency_hz": 125.0, "real_pa_s_m": 1097.5, "imag_pa_s_m": -2404.1},
                   {"frequency_hz": 2000.0, "real_pa_s_m": 1086.6, "imag_pa_s_m": -2292.1}],
        "base_assembly": {"kind": "assembly", "backing": "rigid", "layers": [
            {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 10000.0, "material_class": "fibrous"}]}}
    scheme = Scheme.model_validate(document)
    (data_dir / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    design = DesignSettings(scheme_id=NAME, zones={"x0": {"r0_c0": ZoneDesign(mode="fixed", replaced_entry="my_panel"),
                                                          "r1_c1": ZoneDesign(mode="search")}})
    write_design(data_dir, design, scheme)
    walls = cast(dict[str, list[Record]], cast(Record, plan_page(_jobs(data_dir, FakeLauncher()), NAME)["zone_map"])["walls"])
    row = next(row for row in walls["x0"] if row["key"] == "r0_c0")
    assert row["mode"] == "fixed", row
