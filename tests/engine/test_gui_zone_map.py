"""挑材料頁房間圖的原料（zone_map.py；老闆 11-29「auto1 auto2 誰知道是哪一面」）。

抓：區的框、做法、准用、起點、最深沒照開跑計畫排；「指定」或保留原牆的區沒畫成保留原樣；
喇叭與主位沒帶給瀏覽器（號碼與位置名靠它們算）；牆名、切區容差、自動補格前綴沒跟「這間房貼什麼」同一份。
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.gui.zone_edit import EDGE_MERGE_TOL
from aosr.physics.zone_fill import FILL_PREFIX
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _data, _jobs, _scheme

Record = dict[str, object]


def _zone_map(tmp_path: Path) -> Record:
    data_dir = _data(tmp_path)
    design = DesignSettings(scheme_id=NAME, zones={
        "x0": {"r0_c0": ZoneDesign(mode="search", max_depth_m=0.15, allowed=("glass_wool_48k", "none")),
               "r1_c1": ZoneDesign(mode="search")},
        "ceiling": {"r0_c1": ZoneDesign(mode="keep_original")}})
    write_design(data_dir, design, _scheme())
    return cast(Record, _jobs(data_dir, FakeLauncher()).preview(NAME, GradientRequest())["zone_map"])


def test_search_zones_carry_their_box_allowed_start_and_depth(tmp_path: Path) -> None:
    walls = cast(dict[str, list[Record]], _zone_map(tmp_path)["walls"])
    rows = {row["key"]: row for row in walls["x0"]}
    assert rows["r0_c0"] == {"key": "r0_c0", "mode": "search", "entry": None, "u_m": [0.0, 2.0], "v_m": [0.0, 1.5],
                             "allowed": ["48K 玻璃棉（可調厚度與空腔）", "不貼"],
                             "start": "48K 玻璃棉 50 mm＋50 mm 空腔", "front_m": 0.15}
    # 沒設深度、沒寫准用：不寫最深，准用是 None（全部可調材料都試）。
    assert rows["r1_c1"]["allowed"] is None and "front_m" not in rows["r1_c1"]
    # 沒交給搜尋的區都是保留原樣（原本的牆沒貼東西），不帶准用、起點、最深。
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
