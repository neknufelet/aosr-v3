"""02 右欄「用途門窗」的後端（#2009，search_openings.py）：方案讀回時多給用途清單與每一扇門窗能選的處置；存檔在方案旁邊、
照現在的方案核過才收；開跑時照選的處置換好門窗、交給搜尋的是換好的快照，那一場用的記在工作資料夾；舊的搜尋（沒記）照講全部原樣。

房間是考卷自編的 6 × 4 × 3 m 書架腳架房、左牆一扇玻璃窗、右牆與後牆各一扇實心木門（``_placement_ui_cases``），不是真的房間（#314）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.search_openings import (
    CHOICE_DIR, DOOR_FACE_HINT, LIBRARY_HINT, SEARCHED_FILE, OpeningChoiceRefused, opening_facts, save_choices, searched_choices,
)
from aosr.gui.material_editor import user_library_path
from aosr.materials.library import builtin_entries
from aosr.reporting.scheme import Scheme, scheme_from_document
from tests.engine._placement_ui_cases import opening_document, write_scheme
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, _body, _jobs

Record = dict[str, object]


def _scheme(tmp_path: Path) -> Scheme:
    write_scheme(tmp_path)
    return scheme_from_document(opening_document())


def _items(facts: Record) -> list[Record]:
    openings = cast(Record, facts["openings"])
    assert openings["state"] == "done", openings
    return cast(list[Record], openings["items"])


def _first_panel(item: Record, kind: str) -> str:
    return cast(str, cast(list[Record], cast(Record, item["materials"])[kind])[0]["id"])


def test_facts_list_both_purposes_and_every_opening_in_wall_order(tmp_path: Path) -> None:
    facts = opening_facts(tmp_path, _scheme(tmp_path))
    assert [(item["name"], item["label"]) for item in cast(list[Record], facts["purposes"])] == [
        ("dedicated_two_channel_listening_room", "家用聆聽室"), ("professional_control_room_rfz", "專業控制室（RFZ）")]
    assert all(isinstance(item.get("thresholds_db"), dict) for item in cast(list[Record], facts["purposes"]))
    items = _items(facts)
    assert [(item["wall_name"], item["kind_name"], item["key"]) for item in items] == [("左牆", "窗", "w1"), ("右牆", "門", "d1"), ("後牆", "門", "d2")]
    window, door, _ = items
    assert [choice["label"] for choice in cast(list[Record], window["choices"])] == ["原樣", "厚吸音窗簾", "軌道活動吸音板"]
    assert [choice["label"] for choice in cast(list[Record], door["choices"])] == ["原樣", "厚門簾", "門面貼板"]
    assert (window["hint"], door["hint"]) == ("", DOOR_FACE_HINT)
    assert cast(Record, facts["openings"])["library_hint"] == LIBRARY_HINT
    assert window["u_m"] == [2.0, 4.0] and door["u_m"] == [3.5, 4.4]
    assert all(item["chosen"] == {"kind": "original"} for item in items)
    # 能貼的構造一筆一行、全名（內建都列）；窗不能門面貼板。
    panels = cast(list[Record], cast(Record, window["materials"])["sliding_panel"])
    assert len(panels) >= 2 and all(isinstance(entry["label"], str) and entry["label"] for entry in panels)
    assert cast(Record, window["materials"])["door_face_absorber"] == []
    assert cast(list[Record], cast(Record, door["materials"])["door_face_absorber"])


def test_a_saved_choice_comes_back_and_stays_out_of_the_scheme_file(tmp_path: Path) -> None:
    scheme = _scheme(tmp_path)
    before = (tmp_path / "schemes" / f"{NAME}.json").read_bytes()
    window = _items(opening_facts(tmp_path, scheme))[0]
    panel = _first_panel(window, "sliding_panel")
    reply = save_choices(tmp_path, scheme, {"openings": [{"wall": "y0", "key": "w1", "kind": "sliding_panel", "panel_entry": panel},
                                                          {"wall": "yL", "key": "d1", "kind": "heavy_curtain"}]})
    chosen = [item["chosen"] for item in _items(reply)]
    assert chosen == [{"kind": "sliding_panel", "panel_entry": panel}, {"kind": "heavy_curtain"}, {"kind": "original"}]
    assert [item["chosen"] for item in _items(opening_facts(tmp_path, scheme))] == chosen
    assert (tmp_path / "schemes" / f"{NAME}.json").read_bytes() == before
    assert (tmp_path / CHOICE_DIR / f"{NAME}.json").is_file()


@pytest.mark.parametrize(("body", "words"), [
    ({"openings": "全部"}, "門窗處置要是一個清單"),
    ({"openings": [{"wall": "x0", "key": "w9", "kind": "heavy_curtain"}]}, "方案裡沒有「x0 w9」這一扇門窗"),
    ({"openings": [{"wall": "y0", "key": "w1", "kind": "heavy_curtain"}, {"wall": "y0", "key": "w1", "kind": "original"}]}, "送了兩次處置"),
    ({"openings": [{"wall": "y0", "key": "w1", "kind": "sliding_panel"}]}, "要指定材料庫裡的哪一筆吸音構造"),
    ({"openings": [{"wall": "y0", "key": "w1", "kind": "door_face_absorber", "panel_entry": "glass_wool_48k_50mm"}]}, ""),
])
def test_choices_that_do_not_fit_the_scheme_are_refused_in_plain_words(tmp_path: Path, body: Record, words: str) -> None:
    scheme = _scheme(tmp_path)
    with pytest.raises(OpeningChoiceRefused) as refused:
        save_choices(tmp_path, scheme, body)
    assert words in str(refused.value)
    assert str(tmp_path) not in str(refused.value)
    assert not (tmp_path / CHOICE_DIR).exists()


def test_a_choice_for_a_window_that_was_replaced_since_no_longer_counts(tmp_path: Path) -> None:
    scheme = _scheme(tmp_path)
    save_choices(tmp_path, scheme, {"openings": [{"wall": "yL", "key": "d1", "kind": "heavy_curtain"}]})
    document = opening_document()
    zones = cast(dict[str, list[Record]], cast(Record, document["scene"])["surface_zones_by_wall"])
    window = next(zone for zone in zones["y0"] if zone.get("id") == "w1")
    door = next(zone for zone in zones["yL"] if zone.get("id") == "d1")
    door["material"] = window["material"]  # 門那一區換成玻璃窗：之前替門選的厚門簾不算數
    items = _items(opening_facts(tmp_path, scheme_from_document(document)))
    assert [(item["key"], item["kind_name"], item["chosen"]) for item in items][1] == ("d1", "窗", {"kind": "original"})


def test_starting_with_choices_hands_the_treated_room_to_the_search_and_records_them(tmp_path: Path) -> None:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    write_scheme(tmp_path)
    original = (tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")
    scheme = scheme_from_document(opening_document())
    panel = _first_panel(_items(opening_facts(tmp_path, scheme))[0], "sliding_panel")
    asked = [{"wall": "y0", "key": "w1", "kind": "sliding_panel", "panel_entry": panel}, {"wall": "xL", "key": "d2", "kind": "original"}]
    job_id = cast(str, jobs.start(NAME, _body() | {"openings": asked})["job_id"])
    folder = tmp_path / "search-jobs" / job_id
    snapshot = json.loads((folder / "scheme.json").read_text(encoding="utf-8"))
    window_zones = cast(list[Record], snapshot["scene"]["surface_zones_by_wall"]["y0"])
    assert window_zones != cast(dict[str, list[Record]], json.loads(original)["scene"]["surface_zones_by_wall"])["y0"]
    assert (tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8") == original  # 方案檔一個字都不動
    assert "openings" not in json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    assert (folder / SEARCHED_FILE).is_file()
    assert searched_choices(tmp_path, folder, NAME) == {"state": "done", "reason": "", "openings": [
        {"wall": "y0", "key": "w1", "kind": "sliding_panel", "panel_entry": panel}]}


def test_starting_without_choices_copies_the_scheme_as_it_is_and_reads_as_all_original(tmp_path: Path) -> None:
    jobs = _jobs(tmp_path, FakeLauncher())
    write_scheme(tmp_path)
    original = (tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")
    job_id = cast(str, jobs.start(NAME, _body())["job_id"])
    folder = tmp_path / "search-jobs" / job_id
    assert (folder / "scheme.json").read_text(encoding="utf-8") == original
    assert not (folder / SEARCHED_FILE).exists()
    assert searched_choices(tmp_path, folder, NAME) == {"state": "done", "reason": "", "openings": []}


def test_a_record_outside_the_data_folder_or_for_another_scheme_is_not_read_as_original(tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    found = searched_choices(tmp_path / "data", outside, NAME)
    assert found["state"] == "failed" and found["openings"] == []
    assert str(tmp_path) not in cast(str, found["reason"])
    folder = tmp_path / "data" / "search-jobs" / "j1"
    folder.mkdir(parents=True)
    (folder / SEARCHED_FILE).write_text(json.dumps({"schema_version": "aosr.search_openings.v1", "scheme_id": "other", "openings": []}),
                                        encoding="utf-8")
    other = searched_choices(tmp_path / "data", folder, NAME)
    assert other == {"state": "failed", "reason": "門窗處置的存檔不是這一份方案的，請重選一次", "openings": []}


def test_a_construction_of_ones_own_library_is_listed_with_its_full_name(tmp_path: Path) -> None:
    """自訂的吸音構造（考卷自己編的一筆，照內建玻璃棉那一筆改名）也列進軌道板與門面貼板的下拉，全名照存的寫。"""
    entry = next(item for item in builtin_entries() if item.id == "glass_wool_48k_50mm").model_dump(mode="json")
    entry |= {"id": "my_panel", "label": "考卷自己的玻璃棉板 50 mm（自訂）"}
    path = user_library_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "aosr.material_library.v1", "materials": [entry]}), encoding="utf-8")
    window, door, _ = _items(opening_facts(tmp_path, _scheme(tmp_path)))
    mine = {"id": "my_panel", "label": "考卷自己的玻璃棉板 50 mm（自訂）"}
    assert mine in cast(list[Record], cast(Record, window["materials"])["sliding_panel"])
    assert mine in cast(list[Record], cast(Record, door["materials"])["door_face_absorber"])


# ---- 第 1 輪審查返工（PR #2011 F4、F8、F9、F10）：修前紅 ----

def test_r1_f4_the_search_record_lists_every_opening_and_says_when_it_is_absent_or_unreadable(tmp_path: Path) -> None:
    """F4：那一場記下開跑時每一扇門窗（含原樣的、帶那一片的指紋），網頁才能雙向比；沒記（舊搜尋）跟讀不回分開講。"""
    from aosr.gui.search_openings import searched_places
    jobs = _jobs(tmp_path, FakeLauncher())
    write_scheme(tmp_path)
    items = _items(opening_facts(tmp_path, scheme_from_document(opening_document())))
    job_id = cast(str, jobs.start(NAME, _body() | {"openings": [{"wall": "yL", "key": "d1", "kind": "heavy_curtain"}]})["job_id"])
    folder = tmp_path / "search-jobs" / job_id
    places = searched_places(tmp_path, folder, NAME)
    assert places["state"] == "done"
    assert {(p["wall"], p["key"], p["original_mark"]) for p in cast(list[Record], places["places"])} == {
        (item["wall"], item["key"], item["original_mark"]) for item in items}
    old = tmp_path / "search-jobs" / "old"
    old.mkdir()
    assert searched_places(tmp_path, old, NAME) == {"state": "absent", "reason": "", "places": []}
    (folder / SEARCHED_FILE).write_text("{", encoding="utf-8")
    broken = searched_places(tmp_path, folder, NAME)
    assert broken["state"] == "failed" and broken["places"] == [] and str(tmp_path) not in cast(str, broken["reason"])


def test_r1_f4_a_saved_construction_gone_from_the_library_is_flagged_not_swapped(tmp_path: Path) -> None:
    """F4（d）：存著的活動板從材料庫刪掉：那一扇照舊記著原本那一筆，另給一句白話原因，不換成別筆。"""
    entry = next(item for item in builtin_entries() if item.id == "glass_wool_48k_50mm").model_dump(mode="json")
    path = user_library_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "aosr.material_library.v1", "materials": [entry | {"id": "my_panel", "label": "考卷板"}]}),
                    encoding="utf-8")
    scheme = _scheme(tmp_path)
    save_choices(tmp_path, scheme, {"openings": [{"wall": "y0", "key": "w1", "kind": "sliding_panel", "panel_entry": "my_panel"}]})
    path.unlink()
    window = _items(opening_facts(tmp_path, scheme))[0]
    assert window["chosen"] == {"kind": "sliding_panel", "panel_entry": "my_panel"}
    assert "已不在材料庫" in cast(str, window["problem"])


def test_r1_f8_a_door_only_takes_the_door_choices_on_save_and_on_start(tmp_path: Path) -> None:
    """F8：實心木門只准原樣、厚門簾、門面貼板：軌道活動吸音板在存檔與開跑兩條路都拒收，開跑不建工作、不叫命令列。"""
    scheme = _scheme(tmp_path)
    panel = _first_panel(_items(opening_facts(tmp_path, scheme))[0], "sliding_panel")
    asked: Record = {"openings": [{"wall": "yL", "key": "d1", "kind": "sliding_panel", "panel_entry": panel}]}
    with pytest.raises(OpeningChoiceRefused) as refused:
        save_choices(tmp_path, scheme, asked)
    assert "右牆門" in str(refused.value) and "厚門簾" in str(refused.value) and "門面貼板" in str(refused.value)
    assert not (tmp_path / CHOICE_DIR).exists()
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    write_scheme(tmp_path)
    with pytest.raises(ValueError):
        jobs.start(NAME, _body() | asked)
    assert launcher.launched == [] and list((tmp_path / "search-jobs").iterdir()) == []


def test_r1_f9_a_folder_in_place_of_a_record_is_a_plain_refusal_not_a_crash(tmp_path: Path) -> None:
    """F9：側檔位置被同名資料夾佔了：讀不准當成沒有紀錄；存經網址那一層回 400 白話，不帶路徑、不帶系統原文。"""
    from starlette.responses import JSONResponse
    from aosr.gui.search_job_routes import _answer
    scheme = _scheme(tmp_path)
    (tmp_path / CHOICE_DIR / f"{NAME}.json").mkdir(parents=True)
    found = cast(Record, opening_facts(tmp_path, scheme)["openings"])
    assert found["state"] == "failed" and str(tmp_path) not in cast(str, found["reason"])
    answer = _answer(lambda: save_choices(tmp_path, scheme, {"openings": []}))
    assert isinstance(answer, JSONResponse) and answer.status_code == 400
    text = bytes(answer.body).decode("utf-8")
    assert str(tmp_path) not in text and "Is a directory" not in text and "Errno" not in text
    job = tmp_path / "search-jobs" / "j1"
    (job / SEARCHED_FILE).mkdir(parents=True)
    assert searched_choices(tmp_path, job, NAME)["state"] == "failed"


def test_r1_f10_a_linked_jobs_folder_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    """F10：``search-jobs`` 是連到別處的連結：開跑在建工作資料夾、寫快照與側檔之前就拒收，外面一個檔都不寫、不叫命令列。"""
    data, outside = tmp_path / "data", tmp_path / "outside"
    data.mkdir()
    outside.mkdir()
    (data / "search-jobs").symlink_to(outside, target_is_directory=True)
    launcher = FakeLauncher()
    jobs = _jobs(data, launcher)
    write_scheme(data)
    with pytest.raises(ValueError) as refused:
        jobs.start(NAME, _body() | {"openings": [{"wall": "y0", "key": "w1", "kind": "heavy_curtain"}]})
    assert str(tmp_path) not in str(refused.value)
    assert list(outside.iterdir()) == [] and launcher.launched == []


def test_r1_f4_a_search_started_without_choices_still_lists_its_openings_from_its_snapshot(tmp_path: Path) -> None:
    """F4（c）雙向：開跑沒帶門窗處置（方案當時一扇都沒選、或畫面還沒讀到），工作資料夾沒有處置記錄；那一場交給搜尋的方案快照
    還在，照快照列出開跑時有哪幾扇（全部原樣、帶指紋），之後多一扇門網頁才比得出來。連快照也沒有的舊搜尋才是 absent。"""
    from aosr.gui.search_openings import searched_places
    jobs = _jobs(tmp_path, FakeLauncher())
    write_scheme(tmp_path)
    items = _items(opening_facts(tmp_path, scheme_from_document(opening_document())))
    job_id = cast(str, jobs.start(NAME, _body())["job_id"])
    folder = tmp_path / "search-jobs" / job_id
    assert not (folder / SEARCHED_FILE).exists()
    places = searched_places(tmp_path, folder, NAME)
    assert places["state"] == "done"
    assert {(p["wall"], p["key"], p["original_mark"]) for p in cast(list[Record], places["places"])} == {
        (item["wall"], item["key"], item["original_mark"]) for item in items}
    assert searched_choices(tmp_path, folder, NAME) == {"state": "done", "reason": "", "openings": []}
