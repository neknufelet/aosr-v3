"""01 採用某一間之後，02 讀方案的後端給兩份提醒（#1991）：現在這一份的早反射、與來源那一間附近擺位的摘要，改過就照實標。

走正式的採用、存檔與讀方案路由；搜尋資料夾是造數的。方案檔本身不准因為交接多一個位元組。
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.library import builtin_entries
from aosr.reporting.early_reflection_advisory import early_reflection_advisory, scheme_openings
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import own_walls_key
from aosr.search.stage_one_refine_record import StageOneRefineStatus
from aosr.search.stage_one_trial import real_walls_scheme
from aosr.search.store import SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine._stage_one_refine_cases import pool
from tests.engine.test_gui_room_search import _zoned_user_scheme
from tests.engine.test_gui_room_search_adopt import _cut_candidate, _setup_real_adopt_app, shared_adopt_search_template
from tests.engine.test_search_stage_one_refine import refine

Doc = dict[str, object]
NOTICE = "只提醒、不計分、不淘汰"
ROWS = [(3, 1., 5., .5), (4, 2., 5., .5), (6, 3., 5., .5)]


class Room:
    """一份使用者方案、一場細算完的搜房型，與正式的網頁後端。"""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
                 template: tuple[Path, int] | None = None) -> None:
        self.user = _zoned_user_scheme(with_plan=True)
        self.candidate = _cut_candidate(self.user, front_side=1.2)
        self.client, self.job, self.trial = _setup_real_adopt_app(
            tmp_path, monkeypatch, self.user, self.candidate, template=template)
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


@pytest.fixture(scope="module")
def adopt_template(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, int]:
    return shared_adopt_search_template(tmp_path_factory, worker_id)


@pytest.fixture
def room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adopt_template: tuple[Path, int]) -> Room:
    return Room(tmp_path, monkeypatch, template=adopt_template)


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


def door_scheme_and_library(room: Room) -> tuple[Scheme, Path, str, str]:
    """一塊只有使用者材料庫認得出來的門；回（方案、材料庫位置、認得出是門的內容、等長但認不出來的內容）。
    名字每次都不同：就算哪天又有人把讀好的材料庫記在行程裡，考卷之間也借不到彼此的。"""
    from aosr.gui.material_editor import user_library_path
    document = room.user.model_dump(mode="json")
    door = next(zone for zone in document["scene"]["surface_zones_by_wall"]["y0"] if zone["id"] == "door")
    door["material"] = ConstantImpedance(impedance_pa_s_m=4321.0).model_dump(mode="json")
    entry = next(item for item in builtin_entries() if item.id == "door_wood_solid").model_dump(mode="json")
    entry |= {"id": "my_door", "label": f"自己的木門 {uuid.uuid4().hex}", "kind": "fixed", "material": door["material"]}
    known = json.dumps({"schema_version": "aosr.material_library.v1", "materials": [entry]})
    other = known.replace("4321.0", "8765.0")
    assert other != known and len(other.encode()) == len(known.encode())
    return Scheme.model_validate(document), user_library_path(room.data), known, other


def unknown_zones(room: Room, scheme: Scheme) -> object:
    from aosr.gui.stage_one_handoff import live_reflections
    return live_reflections(room.data, scheme)["unrecognized_zones"]


def test_builtin_materials_are_built_once_without_a_user_library(room: Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1993：02 每存一次就重讀方案；沒有使用者材料庫時，不准每次重建內建材料與認門窗的表（修前每讀一次各建一次，多等約 30 毫秒）。"""
    from aosr.gui import plan_corners
    from aosr.materials import library
    scheme, path, _, _ = door_scheme_and_library(room)
    assert not path.exists()
    assert unknown_zones(room, scheme) == ["y0:door"]
    built: list[int] = []

    def counted() -> tuple[object, ...]:
        built.append(1)
        return builtin_entries()

    for module in (library, plan_corners):
        monkeypatch.setattr(module, "builtin_entries", counted)
    assert [unknown_zones(room, scheme) for _ in range(3)] == [["y0:door"]] * 3
    assert built == []


def test_rewritten_user_library_counts_at_once_even_with_the_same_size_and_time(room: Room) -> None:
    """材料庫改寫要立刻算數：長度一樣、修改時間也一樣，內容不同就是不同的一份；刪掉、放回來也一樣。"""
    scheme, path, known, other = door_scheme_and_library(room)
    for text, expected in ((known, []), (other, ["y0:door"]), (known, []), (None, ["y0:door"]), (known, [])):
        if text is None:
            path.unlink()
        else:
            path.write_text(text, encoding="utf-8")
            os.utime(path, ns=(1_700_000_000_000_000_000,) * 2)
        assert unknown_zones(room, scheme) == expected


def test_library_that_cannot_be_read_is_never_remembered(room: Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """讀不進來的那一次只退回內建，不准記成那一份的結果：同一份內容下一次讀得到就要認得；也不准拿上一份讀好的頂替壞掉的。"""
    scheme, path, known, _ = door_scheme_and_library(room)
    path.write_text(known, encoding="utf-8")
    real = Path.read_text
    with monkeypatch.context() as patch:
        def refuse(self: Path, *args: str | None, **kwargs: str | None) -> str:
            if self == path:
                raise PermissionError("考卷：暫時讀不到")
            return real(self, *args, **kwargs)

        patch.setattr(Path, "read_text", refuse)
        assert unknown_zones(room, scheme) == ["y0:door"]
    assert unknown_zones(room, scheme) == []
    path.write_text("{", encoding="utf-8")
    assert unknown_zones(room, scheme) == ["y0:door"]
    path.write_text(known, encoding="utf-8")
    assert unknown_zones(room, scheme) == []


def test_library_swapped_while_being_read_is_not_filed_under_the_old_contents(room: Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """正在讀的時候檔案被換掉：讀到的是新的一份，不准記在舊內容名下，舊內容放回來時才不會認錯。"""
    scheme, path, known, other = door_scheme_and_library(room)
    path.write_text(other, encoding="utf-8")
    real = Path.read_text
    with monkeypatch.context() as patch:
        def swap_first(self: Path, *args: str | None, **kwargs: str | None) -> str:
            if self == path:
                path.write_text(known, encoding="utf-8")
            return real(self, *args, **kwargs)

        patch.setattr(Path, "read_text", swap_first)
        assert unknown_zones(room, scheme) == []
    path.write_text(other, encoding="utf-8")
    assert unknown_zones(room, scheme) == ["y0:door"]


@pytest.mark.parametrize("broken", [False, True], ids=["good-library", "broken-json"])
def test_library_swapped_and_put_back_while_being_read_does_not_stick(
        room: Room, monkeypatch: pytest.MonkeyPatch, broken: bool) -> None:
    """#1993 第 4 輪：讀到一半檔案被換掉、讀完又還原成原樣（內容與修改時間都看不出來）。換上的那一份只准影響那一次，之後照檔案現在的內容：
    好的材料庫仍要認得自訂門；壞掉的 JSON 仍要退回內建，不准認得自訂門。"""
    scheme, path, known, other = door_scheme_and_library(room)
    (stays, steady), (passing, during) = (("{", ["y0:door"]), (known, [])) if broken else ((known, []), (other, ["y0:door"]))

    def write(text: str) -> None:
        path.write_text(text, encoding="utf-8")
        os.utime(path, ns=(1_700_000_000_000_000_000,) * 2)

    write(stays)
    real, swapped = Path.read_text, list[str]()
    with monkeypatch.context() as patch:
        def swap_and_restore(self: Path, *args: str | None, **kwargs: str | None) -> str:
            if self != path:
                return real(self, *args, **kwargs)
            write(passing)
            try:
                swapped.append(real(self, *args, **kwargs))
            finally:
                write(stays)
            return swapped[-1]

        patch.setattr(Path, "read_text", swap_and_restore)
        assert unknown_zones(room, scheme) == during
    assert swapped == [passing] and path.read_text(encoding="utf-8") == stays
    assert [unknown_zones(room, scheme) for _ in range(3)] == [steady] * 3


# ---- #1993 第 1 輪：交接側檔只准留在資料目錄裡，來源要真的是那一席 ----

MARK = "外面的內容-9137"


def side_file(room: Room, name: str | None = None) -> Path:
    return room.data / "stage-one-handoffs" / f"{name or room.name}.json"


def rewrite(path: Path, **changes: object) -> None:
    """把側檔裡最新那一筆採用改掉幾格，模擬側檔被改過。"""
    document = json.loads(path.read_bytes())
    document["adoptions"][0] |= changes
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def listing(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def refused_source(room: Room, *, outside: Path) -> Doc:
    """來源拒讀：沒有附近擺位、不說吻合、有白話原因，而且不帶外面的內容與這台機器的路徑。"""
    source = room.source()
    assert source.get("nearby_placements") is None and source.get("matches") is not True and source["reason"]
    text = json.dumps(source, ensure_ascii=False)
    assert MARK not in text and str(outside) not in text and str(room.data) not in text and str(room.data.parent) not in text
    return source


@pytest.mark.parametrize("way", ["absolute", "parent", "folder_link", "searches_link"])
def test_search_folder_outside_the_data_directory_is_never_read(room: Room, tmp_path: Path, way: str) -> None:
    room.save(room.adopt())
    assert cast(Doc, room.source()["nearby_placements"])["state"] == "done"
    outside = tmp_path / "outside"
    if way == "searches_link":
        shutil.move(str(room.data / "searches"), str(outside))
        (room.data / "searches").symlink_to(outside)
    else:
        outside.mkdir()
        shutil.move(str(room.store.path), str(outside / room.store.search_id))
        if way == "folder_link":
            room.store.path.symlink_to(outside / room.store.search_id)
        else:
            name = str(outside / room.store.search_id) if way == "absolute" else f"../../outside/{room.store.search_id}"
            rewrite(side_file(room), search_id=name)
            (room.data / "search-jobs" / room.job / "search.id").write_text(name + "\n")
    refused_source(room, outside=outside)


@pytest.mark.parametrize("name", [
    "project.json", "settings.json", "purpose.json", "identity.json", "ledger.jsonl", "stage_one_refine.json", "candidates",
    "verification", "verification/trial-{n}.json", "verification/refined-real-walls-trial-{n}.json",
    "verification/refined-nearby-trial-{n}.json", "verification/refined-nearby-trial-{n}-spacing.json"])
def test_any_linked_file_of_the_search_is_refused(room: Room, tmp_path: Path, name: str) -> None:
    """內容一個位元都沒換、只是改成連到外面的連結，也不讀。"""
    room.save(room.adopt())
    path, outside = room.store.path / name.format(n=f"{room.trial:06d}"), tmp_path / "outside"
    shutil.move(str(path), str(outside))
    path.symlink_to(outside)
    refused_source(room, outside=outside)


def test_linked_refine_folder_is_refused_before_it_is_listed(room: Room, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """細算資料夾連到外面：先拒收，外面那個資料夾連列檔名都不准（#1993 第 2 輪）。"""
    room.save(room.adopt())
    folder, outside = room.store.refine_dir, tmp_path / "outside"
    shutil.move(str(folder), str(outside))
    real, listed = os.scandir, list[str]()

    def watch(path: str | Path = ".") -> object:
        listed.append(str(Path(path).resolve()))
        return real(path)
    monkeypatch.setattr(os, "scandir", watch)
    folder.mkdir()
    room.source()
    assert str(folder.resolve()) in listed  # 記錄器看得到這一支列資料夾，下面的零次才算數
    folder.rmdir()
    folder.symlink_to(outside)
    listed.clear()
    refused_source(room, outside=outside)
    assert [path for path in listed if Path(path).is_relative_to(outside)] == []


def test_contents_of_a_linked_file_never_reach_the_reply(room: Room, tmp_path: Path) -> None:
    room.save(room.adopt())
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"secret": MARK}, ensure_ascii=False), encoding="utf-8")
    for path in (room.store.path / "stage_one_refine.json", side_file(room)):
        kept = path.read_bytes()
        path.unlink()
        path.symlink_to(outside)
        refused_source(room, outside=outside)
        path.unlink()
        path.write_bytes(kept)
    assert room.source()["matches"] is True


@pytest.mark.parametrize("field", ["search_id", "job_id", "scheme_id"])
@pytest.mark.parametrize("value", ["", "..", "a/b", "a\\b", "/etc/hostname"])
def test_side_file_codes_must_be_one_plain_name(room: Room, tmp_path: Path, field: str, value: str) -> None:
    room.save(room.adopt())
    path = side_file(room)
    if field == "scheme_id":
        path.write_text(json.dumps(json.loads(path.read_bytes()) | {"scheme_id": value}), encoding="utf-8")
    else:
        rewrite(path, **{field: value})
    refused_source(room, outside=tmp_path / "outside")


def test_job_that_ran_another_search_is_refused(room: Room, tmp_path: Path) -> None:
    room.save(room.adopt())
    (room.data / "search-jobs" / room.job / "search.id").write_text("b" * 32 + "\n")
    assert "工作" in str(refused_source(room, outside=tmp_path / "outside")["reason"])


def test_seat_rebuilt_with_other_walls_is_refused(room: Room, tmp_path: Path) -> None:
    """同一個房間與擺位、牆卻不是採用時那場搜尋算的那一套：不是同一席，不掛數字。"""
    room.save(room.adopt())
    rewrite(side_file(room), searched_walls_key="own-walls:" + "0" * 64)
    assert "牆面" in str(refused_source(room, outside=tmp_path / "outside")["reason"])


@pytest.mark.parametrize("dangling", [False, True])
def test_linked_side_folder_is_never_written_or_followed(room: Room, tmp_path: Path, dangling: bool) -> None:
    outside = tmp_path / "outside"
    if not dangling:
        outside.mkdir()
        (outside / "keep.json").write_text(MARK, encoding="utf-8")
    (room.data / "stage-one-handoffs").symlink_to(outside)
    before = listing(tmp_path / "outside")
    document = room.adopt()  # 採用、存檔、另存、刪掉、開方案全部照常
    room.save(document)
    room.save(document, "after-01", new=True)
    reply = room.client.post("/api/schemes/after-01/archive", json={})
    assert reply.status_code == HTTPStatus.OK and "stage-one" not in reply.text and str(tmp_path) not in reply.text
    assert outside.exists() is not dangling and listing(outside) == before
    refused_source(room, outside=outside)


def test_linked_side_file_is_never_written_or_followed(room: Room, tmp_path: Path) -> None:
    """側檔本身是連結：外面那一份是另一台資料的真紀錄，也不認、不改。"""
    room.save(room.adopt())
    outside = tmp_path / "outside.json"
    shutil.move(str(side_file(room)), str(outside))
    side_file(room).symlink_to(outside)
    before = outside.read_bytes()
    refused_source(room, outside=outside)
    room.save(room.adopt())
    room.save(room.adopt(), "after-01", new=True)
    assert outside.read_bytes() == before and side_file(room).is_symlink()


def test_side_file_pointing_at_another_finalist_is_not_applicable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """方案是第 3 席、側檔填第 4 席：要從原搜尋重建第 4 席來比，不掛第 4 席的數字。"""
    from aosr.gui.stage_one_handoff import FinalistGeometry, FinalistHandoff, HandoffFile, finalist_source, handoff_path
    store = pool(tmp_path, monkeypatch, ROWS, top_n=2)
    refine(store, search.FakeCompute(store, monkeypatch))
    job = tmp_path / "search-jobs" / ("c" * 32)
    job.mkdir(parents=True)
    (job / "search.id").write_text(store.search_id + "\n")
    scheme = real_walls_scheme(store, 3)
    path = handoff_path(tmp_path, scheme.scheme_id)
    path.parent.mkdir()

    def source(trial: int) -> dict[str, object]:
        record = FinalistHandoff(job_id=job.name, search_id=store.search_id, trial_number=trial, adopted_at="2026-12-17T00:00:00+00:00",
                                 geometry=FinalistGeometry.of_scheme(scheme), walls_key=own_walls_key(scheme))
        path.write_text(HandoffFile(scheme_id=scheme.scheme_id, adoptions=(record,)).model_dump_json())
        found = finalist_source(tmp_path, scheme)
        assert found is not None
        return found
    right = source(3)
    assert right["matches"] is True and cast(Doc, right["nearby_placements"])["trial_number"] == 3
    wrong = source(4)
    assert wrong["matches"] is False and wrong["nearby_placements"] is None and "試算 4" in str(wrong["reason"])
    missing = source(999)
    assert missing["matches"] is False and missing["nearby_placements"] is None and missing["reason"]


# ---- 採用當下就記牆 ----

def test_wall_changed_before_the_first_save_is_marked(room: Room) -> None:
    document = room.adopt()
    room.save(moved(document, wall=8321.0))
    source = room.source()
    assert source["walls_match"] is source["matches"] is False and "牆面材料" in str(source["note"])
    room.save(document)
    assert room.source()["walls_match"] is room.source()["matches"] is True


def test_wall_changed_before_the_first_save_under_a_new_name_is_marked(room: Room) -> None:
    document = room.adopt()
    room.save(moved(document, wall=8321.0), "after-01", new=True)
    assert room.source("after-01")["walls_match"] is False


def test_wall_already_different_from_the_searched_one_when_adopting_is_marked(room: Room) -> None:
    """搜完以後、按採用以前就換了地板：採用帶回來的是換過的地板，那場搜尋沒算過它。"""
    room.user = Scheme.model_validate(moved(cast(Doc, room.user.model_dump(mode="json")), wall=8321.0))
    room.save(room.adopt())
    source = room.source()
    assert source["walls_match"] is source["matches"] is False and source["room_matches"] is source["placement_matches"] is True


# ---- 採用、另存、刪掉重建是三件事 ----

def remove(room: Room, name: str, way: str) -> str:
    """兩種刪法：方案檔直接不見，或走網頁的刪掉（回封存包代號）。"""
    if way == "file":
        (room.data / "schemes" / f"{name}.json").unlink()
        return ""
    reply = room.client.post(f"/api/schemes/{name}/archive", json={})
    assert reply.status_code == HTTPStatus.OK, reply.text
    return str(reply.json()["package_id"])


@pytest.mark.parametrize("way", ["file", "page"])
@pytest.mark.parametrize("name", [None, "after-01"])
def test_recreated_scheme_never_inherits_the_deleted_source(room: Room, way: str, name: str | None) -> None:
    """同名同幾何重新新建、沒有再採用；換一個名字建同幾何的也一樣。"""
    document = room.adopt()
    room.save(document, name, new=name is not None)
    assert room.source(name)["matches"] is True
    remove(room, name or room.name, way)
    room.save(document, name, new=True)
    assert room.facts(name)["finalist_source"] is None
    room.save(document, "other-name", new=True)
    assert room.facts("other-name")["finalist_source"] is None
    room.save(document, name)  # 之後照常再存也不會長出來
    assert room.facts(name)["finalist_source"] is None


@pytest.mark.parametrize("way", ["file", "page"])
def test_recreated_name_does_not_borrow_the_source_of_a_copy(room: Room, way: str) -> None:
    """A 另存成 B、刪掉 A、重建 A：B 還在也不替 A 補來源；B 自己的照舊，B 另存成 C 照樣帶走。"""
    document = room.adopt()
    room.save(document)
    room.save(document, "copy-b", new=True)
    remove(room, room.name, way)
    room.save(document, new=True)
    assert room.facts()["finalist_source"] is None and room.source("copy-b")["matches"] is True
    room.save(document, "copy-c", new=True)
    assert room.source("copy-c")["matches"] is True


@pytest.mark.parametrize("way", ["file", "page"])
def test_adopting_again_after_deleting_counts(room: Room, way: str) -> None:
    room.save(room.adopt())
    original = room.user.model_dump(mode="json")
    remove(room, room.name, way)
    room.save(cast(Doc, original), new=True)
    assert room.facts()["finalist_source"] is None
    room.save(room.adopt())
    assert room.source()["matches"] is True


def test_one_adoption_is_used_once_even_if_pressed_twice(room: Room) -> None:
    room.adopt()
    document = room.adopt()
    room.save(document, "after-01", new=True)
    remove(room, "after-01", "file")
    room.save(document, "after-02", new=True)
    assert room.facts("after-02")["finalist_source"] is None


@pytest.mark.parametrize("way", ["file", "page"])
@pytest.mark.parametrize("copied", [False, True])
def test_unsaved_adoption_goes_away_with_the_deleted_scheme(room: Room, way: str, copied: bool) -> None:
    """採用了沒存、方案就刪掉：同名同幾何新建不沿用，之後普通再存也不會長回來；有同源的複本還在也一樣。"""
    document = room.adopt()
    if copied:
        room.save(document, "copy-b", new=True)
        room.adopt()
    remove(room, room.name, way)
    room.save(document, new=True)
    assert room.facts()["finalist_source"] is None
    room.save(document)
    assert room.facts()["finalist_source"] is None
    assert not copied or room.source("copy-b")["matches"] is True
    room.save(room.adopt())  # 重建以後再按一次採用，照常算數
    assert room.source()["matches"] is True


def test_recreating_twice_still_does_not_borrow_from_a_copy(room: Room) -> None:
    """名下的紀錄已經清空，也記得這個名字用過：第二次刪檔重建一樣不從複本補來源。"""
    document = room.adopt()
    room.save(document, "copy-b", new=True)
    for _ in range(2):
        remove(room, room.name, "file")
        room.save(document, new=True)
        assert room.facts()["finalist_source"] is None


def test_restored_scheme_gets_its_source_back(room: Room) -> None:
    """刪掉的那一份救回來，來源跟著回來；中間建過又刪掉的同名方案不會把它洗掉。"""
    document = room.adopt()
    room.save(document)
    package = remove(room, room.name, "page")
    room.save(document, new=True)
    remove(room, room.name, "page")
    reply = room.client.post(f"/api/archive/packages/{package}/restore", json={})
    assert reply.status_code == HTTPStatus.OK, reply.text
    assert room.source()["matches"] is True
