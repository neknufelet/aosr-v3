"""#1109 r1-1、r2-N4：材料庫一筆直接取代牆面（固定阻抗、實測表）之後，設計設定記著是選上去的（``replaced_entry``）。

修前只靠「現在的材料跟材料庫哪一筆一模一樣」認：那一筆從材料庫刪了、或只改了量測說明，現在的材料就被當成原牆，
按「放回原牆」照留實測阻抗、還說已經放回去（Astra 補審第十一批 #1109 r1-1）。"""
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import cast

from starlette.testclient import TestClient

from tests.engine.test_gui_zone_modes import PRESET, USER_LIBRARY, _cut_document, _post, _put, client as client

SOLID = {"kind": "fixed", "id": "solid_q", "label": "實心板 Q（考卷自編）", "provenance": "measured", "source": "考卷自編",
         "material": {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}}


def _library(tmp_path: Path, library: Mapping[str, object]) -> None:
    (tmp_path / "materials.json").write_text(json.dumps(library, ensure_ascii=False), encoding="utf-8")


def _picked(client: TestClient, tmp_path: Path) -> tuple[dict[str, object], dict[str, object]]:
    _library(tmp_path, USER_LIBRARY)
    document = _cut_document()
    status, data = _post(client, document, "z1", choice="fixed", material_id="panel_measured")
    assert status == 200 and data["replaced_entry"] == "panel_measured", data
    material = cast(dict[str, object], data["material"])
    _put(document, "z1", material)
    return document, material


def test_a_replacement_deleted_from_the_library_is_not_taken_for_the_original_wall(client: TestClient,
                                                                                   tmp_path: Path) -> None:
    document, material = _picked(client, tmp_path)
    _library(tmp_path, {"schema_version": "aosr.material_library.v1", "materials": []})
    # 沒有紀錄（舊設計設定）照舊：現在的材料就是原牆。
    status, plain = _post(client, document, "z1", choice="original")
    assert status == 200 and plain["origin"] == "current"
    status, data = _post(client, document, "z1", choice="original", replaced_entry="panel_measured")
    assert status == 200 and data["origin"] == "unknown" and data["material"] == material, data
    assert "看不出原牆" in str(data["note"]) and data["replaced_entry"] == "panel_measured"


def test_a_replacement_whose_notes_changed_is_not_taken_for_the_original_wall(client: TestClient, tmp_path: Path) -> None:
    document, material = _picked(client, tmp_path)
    edited = deepcopy(USER_LIBRARY)
    entry = cast(list[dict[str, dict[str, object]]], edited["materials"])[0]
    entry["material"]["source_and_conditions"] = "阻抗管內徑 40 mm、垂直入射、樣品 50 mm（改過說明）"
    _library(tmp_path, edited)
    status, data = _post(client, document, "z1", choice="original", replaced_entry="panel_measured")
    assert status == 200 and data["origin"] == "unknown" and data["material"] == material, data


def test_pasting_over_a_replacement_keeps_the_record_and_unwrapping_does_not_call_it_the_wall(client: TestClient,
                                                                                             tmp_path: Path) -> None:
    document, material = _picked(client, tmp_path)
    _library(tmp_path, {"schema_version": "aosr.material_library.v1", "materials": []})
    status, pasted = _post(client, document, "z1", choice="fixed", material_id=PRESET, replaced_entry="panel_measured")
    assert status == 200 and pasted["origin"] == "unknown" and pasted["replaced_entry"] == "panel_measured", pasted
    assert cast(dict[str, object], pasted["material"])["wall"] == material
    _put(document, "z1", pasted["material"])
    status, data = _post(client, document, "z1", choice="original", replaced_entry="panel_measured")
    assert status == 200 and data["origin"] == "unknown" and data["replaced_entry"] == "panel_measured", data


def test_picking_another_replacement_takes_over_the_record(client: TestClient, tmp_path: Path) -> None:
    """紀錄只講現在那一塊：在選上去的那一筆上再選另一筆整塊取代，紀錄換成新的那一筆。"""
    document, _ = _picked(client, tmp_path)
    library = deepcopy(USER_LIBRARY)
    cast(list[object], library["materials"]).append(SOLID)
    _library(tmp_path, library)
    status, data = _post(client, document, "z1", choice="fixed", material_id="solid_q", replaced_entry="panel_measured")
    assert status == 200 and data["replaced_entry"] == "solid_q" and data["material"] == SOLID["material"], data


def test_a_replacement_moved_behind_a_search_zone_is_not_restored_as_the_wall(client: TestClient, tmp_path: Path) -> None:
    """選上去的那一塊換到背後（#1330），紀錄跟著背後留著；材料庫那一筆刪了之後換回背後，也不准說成「放回原牆」（#1109 r1-1 審查）。"""
    document, material = _picked(client, tmp_path)
    status, backed = _post(client, document, "z1", choice="backing", material_id="panel_measured", replaced_entry="panel_measured")
    assert status == 200 and backed["backing_wall"] == material and backed["replaced_entry"] == "panel_measured", backed
    _put(document, "z1", backed["material"])
    _library(tmp_path, {"schema_version": "aosr.material_library.v1", "materials": []})
    status, data = _post(client, document, "z1", choice="original", backing_wall=material, replaced_entry="panel_measured")
    assert status == 200 and data["material"] == material and data["replaced_entry"] == "panel_measured", data
    assert "不是原牆" in str(data["note"]) and "放回原牆" not in str(data["note"])


def test_a_replacement_kept_behind_a_different_backing_comes_back_with_its_record(client: TestClient, tmp_path: Path) -> None:
    """背後換成另一筆（不是記著的那一筆）再按「保留原牆」：背後換之前那一塊是之前選上去的，看不出原牆，回 unknown、紀錄跟著回
    （逐塊審主線第五步 agy 5B-01：修前回 unwrapped，網頁把那一塊記成用初始材質，深度上限與原牆基準都繞過；直接選上去的那一條路
    本來就回 unknown）。網頁照 unknown 整區不動（方案與設計設定都不寫，所以兩份照樣對得上，#1109 r1-1 複查那一條不再發生）。"""
    document, material = _picked(client, tmp_path)
    library = deepcopy(USER_LIBRARY)
    cast(list[object], library["materials"]).append(SOLID)
    _library(tmp_path, library)
    status, backed = _post(client, document, "z1", choice="backing", material_id="solid_q", replaced_entry="panel_measured")
    assert status == 200 and backed["backing_wall"] == material and backed["replaced_entry"] == "panel_measured", backed
    _put(document, "z1", backed["material"])
    status, data = _post(client, document, "z1", choice="original", backing_wall=material, replaced_entry="panel_measured")
    assert status == 200 and data["origin"] == "unknown" and data["material"] == material, data
    assert data["replaced_entry"] == "panel_measured" and "不是原牆" in str(data["note"])
