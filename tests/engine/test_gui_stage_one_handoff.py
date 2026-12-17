"""01 採用某一間之後，02 讀方案的後端給兩份提醒（#1991）：現在這一份的早反射、與來源那一間附近擺位的摘要，改過就照實標。

走正式的採用、存檔與讀方案路由；搜尋資料夾是造數的。方案檔本身不准因為交接多一個位元組。
"""
from __future__ import annotations

import json
import shutil
from http import HTTPStatus
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.library import builtin_entries
from aosr.reporting.early_reflection_advisory import early_reflection_advisory, scheme_openings
from aosr.reporting.scheme import Scheme
from aosr.search.stage_one_refine_record import StageOneRefineStatus
from aosr.search.store import SearchStore
from tests.engine.test_gui_room_search import _zoned_user_scheme
from tests.engine.test_gui_room_search_adopt import _cut_candidate, _setup_real_adopt_app

Doc = dict[str, object]
NOTICE = "只提醒、不計分、不淘汰"


class Room:
    """一份使用者方案、一場細算完的搜房型，與正式的網頁後端。"""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.user = _zoned_user_scheme(with_plan=True)
        self.candidate = _cut_candidate(self.user, front_side=1.2)
        self.client, self.job, self.trial = _setup_real_adopt_app(tmp_path, monkeypatch, self.user, self.candidate)
        self.data = tmp_path / "data"
        self.store = SearchStore.open(next((self.data / "searches").iterdir()))

    @property
    def name(self) -> str:
        return self.user.scheme_id

    def facts(self, name: str | None = None) -> Doc:
        reply = self.client.get(f"/api/search-jobs/schemes/{name or self.name}")
        assert reply.status_code == HTTPStatus.OK, reply.text
        return cast(Doc, reply.json())

    def source(self, name: str | None = None) -> Doc:
        found = self.facts(name)["finalist_source"]
        assert isinstance(found, dict)
        return found

    def adopt(self) -> Doc:
        """照 01 那顆按鈕：送採用、把回來的房間與擺位寫回完整方案（還沒存）。"""
        reply = self.client.post(f"/api/search-jobs/{self.job}/rooms/{self.trial}/adopt",
                                 json={"scheme_id": self.name, "job_id": self.job, "scheme": self.user.model_dump(mode="json")})
        assert reply.status_code == HTTPStatus.OK, reply.text
        adopted = reply.json()
        document = self.user.model_dump(mode="json")
        for field in ("room_m", "plan", "surface_zones_by_wall"):
            document["scene"][field] = adopted[field]
        document["speakers"] = adopted["speakers"]
        for point in document["receiver_set"]["points"]:
            # 表單來回只留到小數第 9 位，跟網頁一樣。
            point["position_m"] = [round(value, 9) for value in adopted["receivers"][point["receiver_id"]]]
        return cast(Doc, document)

    def save(self, document: Doc, name: str | None = None, *, new: bool = False) -> None:
        wanted = name or self.name
        reply = self.client.put(f"/api/schemes/{wanted}", json=document | {"scheme_id": wanted},
                                headers={"If-None-Match": "*"} if new else {})
        assert reply.status_code == HTTPStatus.OK, reply.text

    def recorded(self) -> Doc:
        status = StageOneRefineStatus.model_validate_json((self.store.path / "stage_one_refine.json").read_bytes())
        found = next(seat for seat in status.results if seat.trial_number == self.trial).nearby_placements
        assert found is not None
        return found.model_dump(mode="json")


@pytest.fixture
def room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Room:
    return Room(tmp_path, monkeypatch)


def moved(document: Doc, **shift: float) -> Doc:
    """座位、房間（後面兩個切角）或地板材料改一點。"""
    changed = json.loads(json.dumps(document))
    for point in changed["receiver_set"]["points"]:
        point["position_m"][0] += shift.get("seat", 0.0)
    for corner in ("back_left", "back_right"):
        changed["scene"]["plan"][corner]["along_side_m"] += shift.get("cut", 0.0)
    if "wall" in shift:
        changed["scene"]["surface_zones_by_wall"]["floor"] = [
            {"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": shift["wall"]}}]
    return cast(Doc, changed)


def test_scheme_that_never_came_from_01_has_no_source_but_has_live_reflections(room: Room) -> None:
    facts = room.facts()
    assert facts["finalist_source"] is None
    live = facts["early_reflections"]
    assert isinstance(live, dict) and live["state"] == "done" and live["notice"] == NOTICE
    doors = tuple(item for item in scheme_openings(room.user) if item.opening_id == "door")
    assert len(scheme_openings(room.user)) == 3  # 門加兩塊貼上去的吸音板
    expected = early_reflection_advisory(room.user, openings=doors)
    for field in ("summary", "ceiling", "corners"):
        assert live[field] == getattr(expected, field).model_dump(mode="json")
    assert [(item["room_wall"], item["opening_id"]) for item in live["openings"]] == [("y0", "door")]


def test_adopted_then_saved_scheme_carries_the_neighbour_summary(room: Room) -> None:
    before = (room.data / "schemes" / f"{room.name}.json").read_bytes()
    document = room.adopt()
    assert (room.data / "schemes" / f"{room.name}.json").read_bytes() == before
    assert room.facts()["finalist_source"] is None  # 只按採用、還沒存，方案還是原本那一份
    room.save(document)
    source = room.source()
    assert (source["trial"], source["search_id"], source["job_id"]) == (room.trial, room.store.search_id, room.job)
    assert source["room_matches"] is source["placement_matches"] is source["walls_match"] is source["matches"] is True
    assert source["nearby_placements"] == room.recorded() and source["notice"] == NOTICE and source["reason"] == ""
    saved = (room.data / "schemes" / f"{room.name}.json").read_text(encoding="utf-8")
    assert saved == Scheme.model_validate_json(saved).model_dump_json() and "stage_one" not in saved and "handoff" not in saved


@pytest.mark.parametrize("shift,changed,words", [
    ({"seat": 0.3}, "placement_matches", "擺位"), ({"cut": 0.2}, "room_matches", "房間"), ({"wall": 7777.0}, "walls_match", "牆面材料")])
def test_change_after_adopting_is_marked_and_keeps_the_source(room: Room, shift: dict[str, float], changed: str, words: str) -> None:
    document = room.adopt()
    room.save(document)
    room.save(moved(document, **shift))
    source = room.source()
    flags = ("room_matches", "placement_matches", "walls_match")
    assert source["matches"] is False and {flag: source[flag] for flag in flags} == {flag: flag != changed for flag in flags}
    assert source["note"] == f"採用之後改過{words}，附近擺位的數字只供原決賽擺位參考"
    assert source["nearby_placements"] == room.recorded()
    room.save(document)  # 改回來就又吻合
    assert room.source()["matches"] is True


def test_saved_under_a_new_name_brings_the_source_along(room: Room) -> None:
    document = room.adopt()
    room.save(document, "after-01", new=True)
    assert room.source("after-01")["matches"] is True and room.facts()["finalist_source"] is None
    room.save(moved(document, seat=0.3), "after-01")
    assert room.source("after-01")["placement_matches"] is False
    # 牆改過才另存第二個名字：帶著採用時的牆面指紋過去，不會被說成還吻合。
    room.save(moved(document, wall=7777.0), "after-02", new=True)
    second = room.source("after-02")
    assert (second["placement_matches"], second["walls_match"]) == (True, False)


def test_reused_name_does_not_inherit_the_deleted_schemes_source(room: Room) -> None:
    document = room.adopt()
    room.save(document, "after-01", new=True)
    (room.data / "schemes" / "after-01.json").unlink()
    room.save(moved(document, seat=0.3), "after-01", new=True)
    assert room.facts("after-01")["finalist_source"] is None


def test_source_folder_gone_or_damaged_is_said_plainly(room: Room) -> None:
    room.save(room.adopt())
    (room.store.path / str(room.recorded()["record_file"])).write_text("{")
    damaged = room.source()["nearby_placements"]
    assert isinstance(damaged, dict) and damaged["state"] == "failed" and "讀不回" in str(damaged["reason"])
    shutil.rmtree(room.store.path)
    gone = room.source()
    assert gone["nearby_placements"] is None and "資料夾讀不到" in str(gone["reason"]) and gone["matches"] is True


def test_broken_handoff_file_never_blocks_opening_adopting_or_saving(room: Room) -> None:
    document = room.adopt()
    path = next((room.data / "stage-one-handoffs").glob("*.json"))
    path.write_text("{")
    assert room.source()["state"] == "failed" and "讀不回" in str(room.source()["reason"])
    room.save(room.adopt())
    assert path.read_text() == "{" and room.facts()["scheme_id"] == room.name
    assert document["scheme_id"] == room.name


def test_geometry_the_core_refuses_is_a_reason_not_a_crash(room: Room) -> None:
    document = room.user.model_dump(mode="json")
    document["speakers"]["left"]["y"] = 0.0
    (room.data / "schemes" / "on-the-wall.json").write_text(json.dumps(document | {"scheme_id": "on-the-wall"}))
    live = room.facts("on-the-wall")["early_reflections"]
    assert isinstance(live, dict) and live["state"] == "failed" and str(live["reason"]).startswith("早反射提醒沒算成：")
    assert live["summary"] is None


def test_unforeseen_error_in_one_reminder_never_blocks_opening_the_scheme(room: Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """沒料到的錯（不是這一支認得的那幾種）也只壞自己那一格：方案照樣開得起來，另一格照常。"""
    room.save(room.adopt())
    from aosr.gui import stage_one_handoff as module

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("沒料到的事")

    with monkeypatch.context() as patch:
        patch.setattr(module, "early_reflection_advisory", broken)
        facts = room.facts()
        live, source = cast(Doc, facts["early_reflections"]), cast(Doc, facts["finalist_source"])
        assert live["state"] == "failed" and "沒料到的事" in str(live["reason"]) and source["state"] == "found"
        assert live.keys() == cast(Doc, room.facts()["early_reflections"]).keys()
    with monkeypatch.context() as patch:
        patch.setattr(module, "_nearby_of", broken)
        facts = room.facts()
        live, source = cast(Doc, facts["early_reflections"]), cast(Doc, facts["finalist_source"])
        assert live["state"] == "done" and source["state"] == "failed" and "沒料到的事" in str(source["reason"])
    assert room.source()["state"] == "found"


def test_users_own_door_material_is_known_on_02(room: Room) -> None:
    """自己材料庫裡的門（背後是空氣的構造）02 認得；同一份方案裡自己填的阻抗認不出來，列出來不冒充。"""
    from aosr.gui.stage_one_handoff import live_reflections
    document = room.user.model_dump(mode="json")
    zones = document["scene"]["surface_zones_by_wall"]["y0"]
    door = next(zone for zone in zones if zone["id"] == "door")
    door["material"] = ConstantImpedance(impedance_pa_s_m=4321.0).model_dump(mode="json")
    scheme = Scheme.model_validate(document)
    unknown = live_reflections(room.data, scheme)
    assert unknown["openings"] == [] and unknown["unrecognized_zones"] == ["y0:door"]
    entry = next(item for item in builtin_entries() if item.id == "door_wood_solid").model_dump(mode="json")
    entry |= {"id": "my_door", "label": "自己的木門", "kind": "fixed", "material": door["material"]}
    from aosr.gui.material_editor import user_library_path
    path = user_library_path(room.data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": "aosr.material_library.v1", "materials": [entry]}), encoding="utf-8")
    known = live_reflections(room.data, scheme)
    assert known["unrecognized_zones"] == []
    assert [item["opening_id"] for item in cast(list[Doc], known["openings"])] == ["door"]
