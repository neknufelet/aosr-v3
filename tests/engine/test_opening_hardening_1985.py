"""門窗後端補強（#1985，Florian 2026-12-16 第 3 波拍板、2026-12-17 18:34 定案）。

換材料不信送來的「背後換之前那一面」；門窗紀錄記得原本是門還是窗；拒收的句子講得出哪一格、為什麼；木門可以在門面貼吸音棉或
聚酯纖維板；鎖著的門窗選「最佳化材料」時，說好的可拆做法進得了候選、也真的開得了跑；01 加新門窗的清單不列厚窗簾。

房間與材料全是考卷自編。名字帶 ``control`` 的是對照組：修前修後都要過（守住固定封窗照拒、舊檔相容）。
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError
from starlette.testclient import TestClient

from aosr.config.construction_presets import ConstructionPreset, load_construction_presets
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui import app as gui_app
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, SearchPlan, library_depth_targets, plan_search
from aosr.gui.material_editor import user_library_path
from aosr.gui.opening_contract import OpeningTreatment, OpeningZone
from aosr.gui.opening_lock import OpeningScene
from aosr.gui.opening_treatments import OpeningTreatmentError, treat_openings
from aosr.gui.zone_construction import comparison_walls
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_limits import DepthTargets, zone_limits
from aosr.materials.library import ConstructionEntry, LibraryEntry, builtin_entries, dump_user_library
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._construction_preset_answers import FITTED_VPR_IDS
from tests.engine._opening_cases import (
    CURTAIN, DOOR, GLASS, GYPSUM, OTHER_PANEL, PANEL, PLAIN, WINDOW, WOOL, Doc, design, front_zones, mounted, room, surface,
)
from tests.engine._zone_symmetry_room import NAME
from tests.engine.test_gui_gradient_jobs import FakeLauncher

SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
LOCKED = "這一區是門窗，預設只准可拆的做法"
FACE_WORDS = "門面貼吸音棉或聚酯纖維板"
BEFORE = "sym-before"
VPR, = FITTED_VPR_IDS
LAYERS = [{"kind": "porous", "thickness_m": 0.025, "flow_resistivity_pa_s_m2": 9000.0, "material_class": "fibrous", "model": "miki"}]


def _own(code: str, label: str, backing: str = "rigid", placement: str = "wall") -> ConstructionEntry:
    return ConstructionEntry.model_validate(construction(backing, placement, id=code, label=label, layers=LAYERS))


# 使用者自己存的聚酯纖維板：一筆背後接這一區原本的面，一筆剛背（能當搜尋候選）。
BOARD = _own("exam_pet_board", "自編聚酯纖維板 25 mm", "zone_wall")
SOLID_BOARD = _own("exam_pet_solid", "自編聚酯纖維板 25 mm 剛背")
OWN_DOOR = _own("exam_own_door", "自編隔音門", "air", "door_window")
OWN_WINDOW = ConstructionEntry.model_validate(construction("air", "door_window", id="exam_own_window", label="自編隔音窗"))
OWN = (BOARD, SOLID_BOARD, OWN_DOOR, OWN_WINDOW)
LIBRARY: tuple[LibraryEntry, ...] = (*builtin_entries(), *OWN)


def _whole(entry: ConstructionEntry) -> Doc:
    return cast(Doc, entry.preview_assembly().model_dump(mode="json"))


def _targets(prior: Doc | None = None) -> DepthTargets:
    walls = None if prior is None else comparison_walls(Scheme.model_validate(room(prior, scheme_id=BEFORE)))
    return library_depth_targets(SETTINGS, OWN, read_original=None if walls is None else lambda name: walls)


def _refusals(document: Doc, settings: Doc, targets: DepthTargets | None = None) -> list[str]:
    return cast(list[str], zone_limits(document, settings, depth_targets=lambda: targets or _targets())["refusals"])


def _plan(document: Doc, settings: Doc, targets: DepthTargets | None = None) -> SearchPlan:
    found = targets or _targets()
    return plan_search(Scheme.model_validate(document), DesignSettings.model_validate(settings), GradientRequest(), SETTINGS,
                       frozenset(found.fixed), depth_targets=found, pair=False)


def _both_refuse(document: Doc, settings: Doc, *words: str, targets: DepthTargets | None = None) -> None:
    """分區檢查與開跑都不放行，分區檢查那幾句講得出 ``words``。"""
    text = "；".join(_refusals(document, settings, targets))
    assert text and all(word in text for word in words), text
    with pytest.raises((ValidationError, PlanRefused)):
        _plan(document, settings, targets)


def _opening(**fields: object) -> Doc:
    return {"mode": "fixed", "opening": fields}


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    for folder in ("schemes", "designs"):
        (tmp_path / folder).mkdir()
    user_library_path(tmp_path).write_text(dump_user_library(OWN), encoding="utf-8")
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())),
                      base_url="http://127.0.0.1")


def _save(tmp_path: Path, document: Doc, settings: str) -> None:
    (tmp_path / "schemes" / f"{NAME}.json").write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "designs" / f"{NAME}.json").write_text(settings, encoding="utf-8")


Send = Callable[..., tuple[int, Doc]]


def _pick(client: TestClient, document: Doc, choice: str, **fields: object) -> tuple[int, Doc]:
    response = client.post("/api/zone-material", json={"scheme": document, "wall": "x0", "zone": "a", "choice": choice, **fields})
    return response.status_code, cast(Doc, response.json())


def _pick_batch(client: TestClient, document: Doc, choice: str, **fields: object) -> tuple[int, Doc]:
    response = client.post("/api/zone-material/batch", json={"scheme": document, "changes": [
        {"wall": "x0", "zone": "a", "choice": choice, **fields}]})
    body = cast(Doc, response.json())
    return response.status_code, cast(list[Doc], body["changes"])[0] if response.status_code == 200 else body


both_ways = pytest.mark.parametrize("send", [_pick, _pick_batch])


# ---- 1. 換材料不信送來的原牆 ----

@both_ways
@pytest.mark.parametrize("wall", [surface(GYPSUM), PLAIN], ids=["builtin_wall", "unknown_wall"])
@pytest.mark.parametrize("now", [surface(GLASS), surface(CURTAIN), mounted(PANEL, surface(DOOR))], ids=["glass", "curtain", "panel"])
def test_putting_back_the_original_does_not_trust_a_wall_the_caller_claims(
        client: TestClient, send: Send, now: Doc, wall: Doc) -> None:
    status, body = send(client, room(now), "original", backing_wall=wall)
    assert status == 400 and "material" not in body, body
    assert "門窗" in cast(str, body["error"]) and "背後換之前" in cast(str, body["error"]), body


@both_ways
def test_a_record_cannot_vouch_for_the_claimed_wall_either(client: TestClient, send: Send) -> None:
    """現在明明是玻璃，紀錄與送來的原牆卻一起寫成同一面認不出的牆；紀錄說是門窗、材料已經看不出來的也一樣。"""
    status, body = send(client, room(surface(GLASS)), "original", backing_wall=PLAIN, opening={"original": PLAIN})
    assert status == 400 and "門窗" in cast(str, body["error"]), body
    status, body = send(client, room(surface(VPR)), "original", backing_wall=surface(GYPSUM), opening={})
    assert status == 400 and "背後換之前" in cast(str, body["error"]), body


@both_ways
@pytest.mark.parametrize("fields", [
    {"choice": "backing", "material_id": VPR, "keep_backing": True},
    {"choice": "fixed", "material_id": PANEL, "opening": {"panels": [PANEL]}}], ids=["keep_backing", "panel_on_it"])
def test_the_claimed_wall_does_not_get_in_through_the_other_choices(client: TestClient, send: Send, fields: Doc) -> None:
    given = dict(fields)
    status, body = send(client, room(surface(GLASS)), cast(str, given.pop("choice")), backing_wall=surface(GYPSUM), **given)
    assert status == 400 and "背後換之前" in cast(str, body["error"]), body


@both_ways
def test_control_a_real_opening_behind_and_plain_walls_still_go_back(client: TestClient, send: Send) -> None:
    for wall, record in ((surface(GLASS), {}), (_whole(OWN_WINDOW), {}), (PLAIN, {"original": PLAIN}),
                         (surface(GYPSUM), {"unlocked": True})):
        status, body = send(client, room(surface(VPR)), "original", backing_wall=wall, opening=record)
        assert status == 200 and body["material"] == wall, body
    status, body = send(client, room(surface(VPR)), "original", backing_wall=surface(GYPSUM))
    assert status == 200 and body["material"] == surface(GYPSUM), "不是門窗的區照舊放回"


# ---- 2. 記得原本是門還是窗 ----

@pytest.mark.parametrize(("code", "kind"), [(DOOR, "door"), (GLASS, "window"), (WINDOW, "window")])
def test_the_record_says_which_kind_the_opening_was_after_the_curtain_goes_up(code: str, kind: str) -> None:
    after, records = treat_openings(Scheme.model_validate(room(surface(code))), {"x0": {"a": OpeningTreatment(kind="heavy_curtain")}})
    record = records["x0"]["a"].model_dump(mode="json")
    assert record.get("kind") == kind and record["original"]["points"] == surface(code)["points"]
    settings = design({"mode": "fixed", "opening": record})
    stored = json.loads(DesignSettings.model_validate(settings).model_dump_json())
    assert stored["zones"]["x0"]["a"]["opening"]["kind"] == kind
    assert _refusals(after.model_dump(mode="json"), settings) == []


@pytest.mark.parametrize(("entry", "kind"), [(OWN_DOOR, "door"), (OWN_WINDOW, "window")])
def test_an_opening_the_user_made_gets_its_kind_from_the_library(entry: ConstructionEntry, kind: str) -> None:
    _, records = treat_openings(Scheme.model_validate(room(_whole(entry))),
                                {"x0": {"a": OpeningTreatment(kind="heavy_curtain")}}, LIBRARY)
    assert records["x0"]["a"].model_dump(mode="json").get("kind") == kind


def test_the_curtain_in_the_scheme_falls_back_on_the_original_scheme() -> None:
    """方案裡已經掛了窗簾、沒有紀錄，指的原方案同一個位置是木門：認得回那一片門，不把窗簾當成原本的窗。"""
    prior = comparison_walls(Scheme.model_validate(room(surface(DOOR))))
    after, records = treat_openings(Scheme.model_validate(room(surface(CURTAIN))),
                                    {"x0": {"a": OpeningTreatment(kind="original")}}, original=prior)
    assert front_zones(after.model_dump(mode="json"))["a"]["material"] == surface(DOOR)
    assert records["x0"]["a"].model_dump(mode="json").get("kind") == "door"


def test_the_stated_kind_survives_when_nobody_can_tell_what_it_was() -> None:
    """原方案當時已經掛著窗簾、那片門後來從材料庫刪了：只剩紀錄講得出它是門，換處置也不能弄丟。"""
    curtained = Scheme.model_validate(room(surface(CURTAIN)))
    record = OpeningZone.model_validate({"kind": "door", "original": PLAIN})
    _, records = treat_openings(curtained, {"x0": {"a": OpeningTreatment(kind="heavy_curtain")}},
                                records={"x0": {"a": record}}, original=comparison_walls(curtained))
    assert records["x0"]["a"].model_dump(mode="json")["kind"] == "door"
    settings = design(_opening(kind="door"), original_scheme_id=BEFORE)
    assert _refusals(room(surface(CURTAIN)), settings, _targets(surface(CURTAIN))) == []


@pytest.mark.parametrize(("now", "record", "prior"), [
    (surface(CURTAIN), {"kind": "window", "original": surface(DOOR)}, None),
    (surface(GLASS), {"kind": "door"}, None),
    (_whole(OWN_WINDOW), {"kind": "door", "original": _whole(OWN_WINDOW)}, None),
    (surface(CURTAIN), {"kind": "door"}, surface(GLASS))], ids=["builtin", "now", "own", "original_scheme"])
def test_a_kind_that_contradicts_the_opening_is_refused(now: Doc, record: Doc, prior: Doc | None) -> None:
    fields = {} if prior is None else {"original_scheme_id": BEFORE}
    _both_refuse(room(now), design({"mode": "fixed", "opening": record}, **fields), "門", "窗", "種類", targets=_targets(prior))


def test_control_records_saved_before_the_kind_existed_read_the_same() -> None:
    old = design({"mode": "fixed", "opening": {"treatment": {"kind": "heavy_curtain"}, "original": surface(DOOR), "panels": [PANEL]}})
    loaded = DesignSettings.model_validate_json(json.dumps(old, ensure_ascii=False))
    assert DesignSettings.model_validate_json(loaded.model_dump_json()) == loaded
    assert _refusals(room(surface(CURTAIN)), old) == []
    unknown = DesignSettings.model_validate(design(_opening(original=PLAIN)))
    assert unknown.model_dump(mode="json")["zones"]["x0"]["a"]["opening"] == {"treatment": {"kind": "original"}, "original": PLAIN}
    plain = design({"mode": "search", "allowed": [WOOL, "none"]})
    assert "opening" not in DesignSettings.model_validate(plain).model_dump_json()


# ---- 3. 拒收的句子講得出哪一格、為什麼 ----

def _wall_as_opening() -> Doc:
    return design(_opening(original=surface(GYPSUM)))


def test_the_zone_page_names_the_wall_instead_of_blaming_the_depth() -> None:
    refused, = _refusals(room(surface(GLASS)), _wall_as_opening())
    assert "石膏板牆" in refused and "不是門窗" in refused and "深度上限" not in refused, refused
    assert re.search(r"[A-Za-z]{4,}", refused) is None, refused


def test_every_wrong_field_gets_its_own_reason() -> None:
    refused, = _refusals(room(surface(GLASS)), {**_wall_as_opening(), "room_max_depth_m": -1})
    assert "2 處" in refused and "深度上限要填大於 0 的數字" in refused and "石膏板牆" in refused, refused


def test_the_start_preview_is_plain_words_only(client: TestClient, tmp_path: Path) -> None:
    for text, word in ((json.dumps(_wall_as_opening(), ensure_ascii=False), "石膏板牆"), ("{", "讀不出來"),
                       (json.dumps(design({"mode": "fixed", "extra_field": 1})), "不認識")):
        _save(tmp_path, room(surface(GLASS)), text)
        response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
        error = cast(str, response.json()["error"])
        assert response.status_code == 400 and word in error, error
        assert "validation error" not in error and "pydantic" not in error and "\n" not in error, error


def test_saving_a_design_alone_says_what_is_wrong(client: TestClient, tmp_path: Path) -> None:
    _save(tmp_path, room(surface(GLASS)), json.dumps(design(None)))
    response = client.put(f"/api/designs/{NAME}", json=_wall_as_opening())
    assert response.status_code == 400 and "石膏板牆" in response.json()["error"], response.text


@both_ways
def test_a_refused_request_names_the_field_and_the_reason(client: TestClient, send: Send) -> None:
    status, body = send(client, room(surface(GLASS)), "fixed", material_id=GYPSUM, keep_backing=True)
    error = cast(str, body["error"])
    assert status == 400 and "背後沒重選" in error and "指定材料" in error and "格式不完整" not in error, body
    status, body = send(client, room(surface(GLASS)), "original", opening={"original": surface(GYPSUM)})
    assert status == 400 and "石膏板牆" in cast(str, body["error"]) and "不是門窗" in cast(str, body["error"]), body
    status, body = send(client, room(surface(GLASS)), "nothing")
    assert status == 400 and "格式不完整" in cast(str, body["error"]) and "填錯的是「選了什麼」" in cast(str, body["error"]), body


def test_control_a_broken_batch_still_says_nothing_changed(client: TestClient) -> None:
    status, body = _pick_batch(client, room(surface(GLASS)), "fixed", material_id=GYPSUM, keep_backing=True)
    assert status == 400 and "一區都沒改" in cast(str, body["error"]), body


# ---- 4. 木門：門面貼吸音棉或聚酯纖維板 ----

def _face(code: str) -> OpeningTreatment:
    return OpeningTreatment.model_validate({"kind": "door_face_absorber", "panel_entry": code})


@pytest.mark.parametrize("code", [PANEL, BOARD.id])
def test_wool_or_board_on_the_door_face_is_allowed_and_the_zone_stays_locked(code: str) -> None:
    before = Scheme.model_validate(room())
    after, records = treat_openings(before, {"x0": {"a": _face(code)}}, LIBRARY)
    document, record = after.model_dump(mode="json"), records["x0"]["a"].model_dump(mode="json")
    material = cast(Doc, front_zones(document)["a"]["material"])
    assert material["kind"] == "mounted_on_wall" and material["wall"] == surface(DOOR), "貼在門扇上，門還在"
    assert record["kind"] == "door" and "unlocked" not in record
    settings = design({"mode": "fixed", "opening": record})
    assert _refusals(document, settings) == []
    _plan(document, settings)
    _both_refuse(room(mounted(OTHER_PANEL, surface(DOOR))), settings, LOCKED, FACE_WORDS)
    back, _ = treat_openings(after, {"x0": {"a": OpeningTreatment(kind="original")}}, LIBRARY, records=records)
    assert back.model_dump_json() == before.model_dump_json()


@both_ways
def test_the_zone_page_lets_a_declared_door_face_through(client: TestClient, send: Send) -> None:
    given = {"kind": "door", "original": surface(DOOR), "treatment": {"kind": "door_face_absorber", "panel_entry": BOARD.id}}
    for record in (given, {"door_faces": [BOARD.id]}):
        status, body = send(client, room(), "fixed", material_id=BOARD.id, opening=record)
        assert status == 200 and cast(Doc, body["material"])["wall"] == surface(DOOR), body
    status, body = send(client, room(), "fixed", material_id=PANEL, opening=given)
    assert status == 400 and LOCKED in cast(str, body["error"]) and FACE_WORDS in cast(str, body["error"]), body


@both_ways
@pytest.mark.parametrize("code", [GLASS, WINDOW])
@pytest.mark.parametrize(("claimed", "word"), [({}, "只給門"), ({"kind": "door"}, "種類")], ids=["unstated", "claims_door"])
def test_the_door_face_does_not_go_on_a_window(client: TestClient, send: Send, code: str, claimed: Doc, word: str) -> None:
    given = {"treatment": {"kind": "door_face_absorber", "panel_entry": PANEL}, **claimed}
    status, body = send(client, room(surface(code)), "fixed", material_id=PANEL, opening=given)
    assert status == 400 and word in cast(str, body["error"]), body
    _both_refuse(room(mounted(PANEL, surface(code))), design({"mode": "fixed", "opening": given}), word)


def test_treating_a_window_with_the_door_face_is_refused() -> None:
    for code in (GLASS, WINDOW):
        with pytest.raises(OpeningTreatmentError, match="只給門"):
            treat_openings(Scheme.model_validate(room(surface(code))), {"x0": {"a": _face(PANEL)}}, LIBRARY)
    with pytest.raises(ValidationError, match="只給門"):
        OpeningZone.model_validate({"kind": "window", "door_faces": [PANEL]})


@pytest.mark.parametrize(("code", "word"), [
    ("gone_board", "找不到"), (WOOL, "還要程式調"), (GYPSUM, "不能貼在門面"), (CURTAIN, "不能貼在門面")])
def test_the_door_face_takes_only_fixed_absorbers_and_says_so(code: str, word: str) -> None:
    with pytest.raises(OpeningTreatmentError, match=word):
        treat_openings(Scheme.model_validate(room()), {"x0": {"a": _face(code)}}, LIBRARY)
    _both_refuse(room(), design(_opening(door_faces=[code])), word)


def test_the_door_face_must_name_its_material() -> None:
    with pytest.raises(ValidationError, match=f"{FACE_WORDS}要指定"):
        OpeningTreatment.model_validate({"kind": "door_face_absorber"})


def test_the_lock_names_the_choices_that_fit_a_door_or_a_window() -> None:
    door, = _refusals(room(mounted(PANEL, surface(DOOR))), design({"mode": "fixed"}))
    window, = _refusals(room(mounted(PANEL, surface(GLASS))), design({"mode": "fixed"}))
    assert FACE_WORDS in door, door
    assert FACE_WORDS not in window and "軌道活動吸音板" in window, window


def test_control_a_fixed_wall_on_a_locked_opening_is_still_refused() -> None:
    for code in (DOOR, GLASS):
        _both_refuse(room(mounted(PANEL, surface(code))), design({"mode": "fixed"}), LOCKED)
        _both_refuse(room(surface(GYPSUM)), design(_opening(original=surface(code))), LOCKED)


# ---- 5. 鎖著的門窗選「最佳化材料」 ----

@pytest.mark.parametrize("code", [PANEL, SOLID_BOARD.id])
def test_the_declared_door_face_is_a_real_candidate(code: str) -> None:
    listed = design({"mode": "search", "allowed": [code, "none"], "opening": {"door_faces": [code]}})
    assert _refusals(room(), listed) == [] and _plan(room(), listed).allowed["x0@a"] == (f"fixed:{code}", "none")
    unlisted = design({"mode": "search", "opening": {"door_faces": [code]}})
    assert _refusals(room(), unlisted) == [] and _plan(room(), unlisted).allowed["x0@a"] == ("none", f"fixed:{code}")
    mixed = design({"mode": "search", "allowed": [code, OTHER_PANEL, "none"], "opening": {"door_faces": [code]}})
    _both_refuse(room(), mixed, LOCKED, "清單")


def test_a_board_that_needs_the_wall_behind_it_does_not_block_the_default_list() -> None:
    """背後接原本那一面的構造，引擎還不能整塊當候選：沒寫清單時不放進去、照樣開得了；自己寫進清單就照既有那一句講。"""
    record = {"door_faces": [BOARD.id, PANEL]}
    plan = _plan(room(), design({"mode": "search", "opening": record}))
    assert plan.allowed["x0@a"] == ("none", f"fixed:{PANEL}")
    _both_refuse(room(), design({"mode": "search", "allowed": [BOARD.id, "none"], "opening": record}), "不能整塊當候選")


def test_the_saved_design_starts_with_the_door_face_as_a_candidate(client: TestClient, tmp_path: Path) -> None:
    settings = design({"mode": "search", "allowed": ["none", SOLID_BOARD.id], "opening": {"kind": "door", "door_faces": [SOLID_BOARD.id]}})
    _save(tmp_path, room(), json.dumps(settings, ensure_ascii=False))
    response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    assert response.status_code == 200, response.text
    assert f"fixed:{SOLID_BOARD.id}" in json.dumps(response.json(), ensure_ascii=False), response.text


def test_control_the_lock_itself_takes_the_curtain_the_panel_and_bare_in_a_list() -> None:
    """厚窗簾過得了鎖；搜尋自己換不上它是另一道型錄檢查，指揮 2026-12-17 定另開票（#1985 派工問答 1A）。"""
    scheme = Scheme.model_validate(room())
    setting = DesignSettings.model_validate(design(
        {"mode": "search", "allowed": [CURTAIN, PANEL, "none"], "opening": {"panels": [PANEL]}})).zones["x0"]["a"]
    zone = next(item for item in (scheme.scene.surface_zones_by_wall or {})["x0"] if getattr(item, "id", "") == "a")
    judged = OpeningScene(scheme.scene.room_m, LIBRARY).judge("x0", "a", None, zone.material, setting)
    assert judged.opening and judged.refusals == () and judged.setting is setting
    assert _plan(room(), design({"mode": "search"})).allowed["x0@a"] == ("none",), "沒寫清單絕不放出固定封窗構造"


# ---- 6. 01 加新門窗的清單；掛簾的門還是門 ----

def _new_openings(client: TestClient) -> object:
    return client.get("/api/input-defaults").json().get("new_openings")


BUILTIN_NEW = [{"id": DOOR, "label": "實心木門", "kind": "door"},
               {"id": WINDOW, "label": "雙層玻璃窗（空氣層大於 30 mm）", "kind": "window"}]
OWN_NEW = [{"id": OWN_DOOR.id, "label": OWN_DOOR.label, "kind": "door"},
           {"id": OWN_WINDOW.id, "label": OWN_WINDOW.label, "kind": "window"}]


def test_the_new_opening_list_has_no_curtain_and_knows_door_from_window(client: TestClient) -> None:
    assert _new_openings(client) == [*BUILTIN_NEW, *OWN_NEW]
    script = (Path(gui_app.__file__).parent / "static" / "initial_materials.js").read_text(encoding="utf-8")
    retired = re.search(r"RETIRED_OPENINGS = new Set\(\[(.*?)\]\)", script)
    assert retired is not None and json.loads(f"[{retired.group(1)}]") == [GLASS], "01 收起來的那幾筆變了，後端清單要跟著改"


def test_the_new_opening_list_reads_the_users_own_openings(client: TestClient, tmp_path: Path) -> None:
    made = {"kind": "fixed", "id": "exam_fixed_window", "label": "自編玻璃窗", "source": "考卷自編", "provenance": "literature",
            "links": ["https://example.org/test"], "notes": ["自編條件"], "material": {"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}}
    stored = json.loads(user_library_path(tmp_path).read_text(encoding="utf-8"))
    stored["materials"].append(made)
    user_library_path(tmp_path).write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
    assert _new_openings(client) == [*BUILTIN_NEW, *OWN_NEW, {"id": "exam_fixed_window", "label": "自編玻璃窗", "kind": "window"}]
    user_library_path(tmp_path).write_text("{", encoding="utf-8")
    assert _new_openings(client) == BUILTIN_NEW, "材料庫讀不進來只列內建"


def test_the_new_opening_list_takes_what_the_designer_made_for_openings_only(client: TestClient, tmp_path: Path) -> None:
    """設計器存的門窗列得出來、種類對；牆面用的聚酯板、背後要接原牆（不能整片當門窗）的不列。"""
    needs_wall = _own("exam_door_skin", "自編門片貼層", "zone_wall", "door_window")
    user_library_path(tmp_path).write_text(dump_user_library((*OWN, needs_wall)), encoding="utf-8")
    assert _new_openings(client) == [*BUILTIN_NEW, *OWN_NEW]


@pytest.mark.parametrize(("entry", "word"), [(OWN_DOOR, "（門）"), (OWN_WINDOW, "（窗）")])
def test_control_an_opening_from_the_designer_can_be_written_into_the_scheme(
        client: TestClient, tmp_path: Path, entry: ConstructionEntry, word: str) -> None:
    """01 把設計器存的門窗放上去：方案收、分區頁認得是門是窗、上鎖、開得了跑。記著選了哪一筆時，判決才講得出是它
    （網頁靠這一格認自製門窗，沒記就認不出、再切牆會把它裁掉，#1631）。"""
    document = room(_whole(entry))
    for recorded, state in ((None, "unknown"), (entry.id, "picked")):
        a: Doc = {"mode": "fixed"} if recorded is None else {"mode": "fixed", "picked_entry": recorded}
        reply = client.post("/api/zone-limits", json={"scheme": document, "design": design(a)}).json()
        assert reply["refusals"] == [], reply
        assert reply["picked_constructions"]["x0"]["a"] == {"state": state, "id": entry.id, "label": entry.label}
    _save(tmp_path, document, json.dumps(design({"mode": "search"})))
    response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    assert response.status_code == 200, response.text
    assert _block_title(client, document, design(_opening(panels=["gone_panel"]))).endswith(word)


def _block_title(client: TestClient, document: Doc, settings: Doc) -> str:
    """分區頁點名這一區的叫法（例「A-2（門）」）：故意用一筆材料庫沒有的活動板惹出一條紅。"""
    reply = client.post("/api/zone-limits", json={"scheme": document, "design": settings}).json()
    refused, = (text for text in reply["refusals"] if "gone_panel" in text)
    return cast(str, refused.partition("：")[0])


@pytest.mark.parametrize(("code", "word"), [(DOOR, "（門）"), (GLASS, "（窗）")])
@pytest.mark.parametrize("stated", [True, False], ids=["kind", "original"])
@pytest.mark.parametrize("hung", [True, False], ids=["curtain", "panel"])
def test_a_treated_door_is_still_called_a_door(client: TestClient, code: str, word: str, stated: bool, hung: bool) -> None:
    now = surface(CURTAIN) if hung else mounted(PANEL, surface(code))
    record = {"kind": "door" if code == DOOR else "window"} if stated else {"original": surface(code)}
    title = _block_title(client, room(now), design(_opening(panels=["gone_panel"], **record)))
    assert title.endswith(word), title


def test_an_untraceable_curtain_is_not_called_a_window(client: TestClient) -> None:
    title = _block_title(client, room(surface(CURTAIN)), design(_opening(panels=["gone_panel"])))
    assert title.endswith("（門窗）"), title


# ---- 7. 現在看得到的那一片，先於送來的紀錄（PR #1997 第一輪審查 F1、F2） ----

PANELLED = OpeningTreatment(kind="sliding_panel", panel_entry=PANEL)
OWN_WALL = _whole(SOLID_BOARD)
DOOR_RECORDS: dict[str, Doc] = {
    "original": {"original": surface(DOOR)}, "kind_and_original": {"kind": "door", "original": surface(DOOR)},
    "kind_and_unknown": {"kind": "door", "original": PLAIN}, "unknown": {"original": PLAIN},
    "own_door": {"original": _whole(OWN_DOOR)}}


def _treat_refused(now: Doc, treatment: OpeningTreatment, record: Doc, word: str) -> None:
    with pytest.raises(OpeningTreatmentError, match=word):
        treat_openings(Scheme.model_validate(room(now)), {"x0": {"a": treatment}}, LIBRARY,
                       records={"x0": {"a": OpeningZone.model_validate(record)}})


@pytest.mark.parametrize("record", DOOR_RECORDS.values(), ids=DOOR_RECORDS)
@pytest.mark.parametrize("now", [surface(GLASS), mounted(PANEL, surface(GLASS))], ids=["glass", "panel_on_glass"])
@pytest.mark.parametrize("treatment", [_face(PANEL), PANELLED, OpeningTreatment(kind="original")], ids=lambda item: item.kind)
def test_changing_the_treatment_does_not_turn_the_glass_into_what_the_record_claims(
        treatment: OpeningTreatment, now: Doc, record: Doc) -> None:
    """方案裡明明是玻璃（貼了一層的拆得出背後是玻璃），紀錄卻說處置之前是別的：不准照它換掉玻璃。"""
    _treat_refused(now, treatment, record, "對不上")


@pytest.mark.parametrize("record", DOOR_RECORDS.values(), ids=DOOR_RECORDS)
@pytest.mark.parametrize("now", [surface(GLASS), mounted(PANEL, surface(GLASS))], ids=["glass", "panel_on_glass"])
@pytest.mark.parametrize("mode", ["fixed", "search"])
@pytest.mark.parametrize("field", ["door_faces", "panels"])
def test_the_start_does_not_take_the_glass_for_what_the_record_claims(field: str, mode: str, now: Doc, record: Doc) -> None:
    _both_refuse(room(now), design({"mode": mode, "opening": {**record, field: [PANEL]}}), "單層玻璃窗", "對不上")


@pytest.mark.parametrize("now", [surface(DOOR), mounted(PANEL, surface(DOOR)), _whole(OWN_DOOR)], ids=["door", "panel_on_door", "own"])
@pytest.mark.parametrize("claimed", [surface(GLASS), _whole(OWN_WINDOW)], ids=["glass", "own_window"])
def test_a_record_cannot_turn_the_door_into_a_window_either(now: Doc, claimed: Doc) -> None:
    _treat_refused(now, PANELLED, {"original": claimed}, "對不上")
    _both_refuse(room(now), design({"mode": "fixed", "opening": {"original": claimed, "panels": [PANEL]}}), "對不上")


@pytest.mark.parametrize("now", [surface(GLASS), mounted(PANEL, surface(GLASS))], ids=["glass", "panel_on_glass"])
def test_the_start_preview_does_not_take_wool_for_a_window_said_to_be_a_door(client: TestClient, tmp_path: Path, now: Doc) -> None:
    settings = design({"mode": "search", "opening": {"original": surface(DOOR), "door_faces": [PANEL]}})
    _save(tmp_path, room(now), json.dumps(settings, ensure_ascii=False))
    response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    assert response.status_code == 400 and "單層玻璃窗" in response.json()["error"], response.text


@pytest.mark.parametrize("record", [{"kind": "door"}, {}], ids=["kind", "empty"])
def test_control_the_glass_without_a_claimed_original_was_already_refused(record: Doc) -> None:
    for now in (surface(GLASS), mounted(PANEL, surface(GLASS))):
        _treat_refused(now, _face(PANEL), record, "種類|只給門")
        _both_refuse(room(now), design({"mode": "search", "opening": {**record, "door_faces": [PANEL]}}), "門", "窗")


def test_control_the_record_still_speaks_for_an_opening_nobody_can_see() -> None:
    """掛著窗簾、或材料庫認不出現在那一片（那一筆刪了）：只有紀錄講得出原本是什麼，照收。"""
    for now, record in ((surface(CURTAIN), {"original": surface(DOOR)}), (surface(CURTAIN), {"kind": "door", "original": PLAIN}),
                        (PLAIN, {"kind": "door", "original": PLAIN}), (mounted(PANEL, PLAIN), {"kind": "door", "original": PLAIN})):
        after, records = treat_openings(Scheme.model_validate(room(now)), {"x0": {"a": _face(PANEL)}}, LIBRARY,
                                        records={"x0": {"a": OpeningZone.model_validate(record)}})
        document = after.model_dump(mode="json")
        assert front_zones(document)["a"]["material"] == mounted(PANEL, cast(Doc, record["original"]))
        assert _refusals(document, design({"mode": "fixed", "opening": records["x0"]["a"].model_dump(mode="json")})) == []


def _pick_both(client: TestClient, now: Doc, choice: str, **fields: object) -> list[tuple[int, Doc]]:
    """同一個換料各走一次單筆與一批；一批裡前面先放一筆合法的（旁邊那塊牆貼棉）。"""
    change = {"wall": "x0", "zone": "a", "choice": choice, **fields}
    good = {"wall": "x0", "zone": "b", "choice": "fixed", "material_id": PANEL}
    single = client.post("/api/zone-material", json={"scheme": room(now), **change})
    batch = client.post("/api/zone-material/batch", json={"scheme": room(now), "changes": [good, change]})
    body = cast(Doc, batch.json())
    return [(single.status_code, cast(Doc, single.json())),
            (batch.status_code, cast(list[Doc], body["changes"])[1] if batch.status_code == 200 else body)]


def _picks_refused(client: TestClient, now: Doc, choice: str, word: str, **fields: object) -> None:
    for status, body in _pick_both(client, now, choice, **fields):
        assert status == 400 and "material" not in body and "changes" not in body, body
        assert word in cast(str, body["error"]), body


FACE_AND_PANEL: Doc = {"panels": [PANEL], "treatment": {"kind": "door_face_absorber", "panel_entry": PANEL}}


@pytest.mark.parametrize(("now", "code", "record", "word"), [
    (GLASS, PANEL, FACE_AND_PANEL, "只給門"),
    (GLASS, CURTAIN, {"kind": "door"}, "種類"),
    (GLASS, CURTAIN, {"door_faces": [CURTAIN]}, "只給門"),
    (GLASS, DOOR, {"door_faces": [DOOR]}, "只給門"),
    (GLASS, CURTAIN, {"original": surface(DOOR)}, "對不上"),
    (GLASS, CURTAIN, {"original": OWN_WALL}, "不是門窗"),
    (GLASS, CURTAIN, {"original": PLAIN}, "對不上"),
    (GLASS, PANEL, {"panels": [PANEL], "original": surface(DOOR)}, "對不上"),
    (GLASS, CURTAIN, {"panels": ["gone_panel"]}, "找不到"),
    (DOOR, CURTAIN, {"kind": "window"}, "種類"),
    (DOOR, CURTAIN, {"original": surface(GLASS)}, "對不上"),
    (DOOR, CURTAIN, {"door_faces": [CURTAIN]}, "不能貼在門面"),
    (DOOR, DOOR, {"door_faces": [DOOR]}, "不能貼在門面")], ids=[
    "face_and_panel", "curtain_kind", "curtain_as_face", "door_as_face", "curtain_claims_door", "curtain_claims_wall",
    "curtain_claims_unknown", "panel_claims_door", "missing_panel", "door_kind", "door_claims_glass", "door_curtain_as_face",
    "door_door_as_face"])
def test_the_whole_record_is_checked_before_any_removable_choice(
        client: TestClient, now: str, code: str, record: Doc, word: str) -> None:
    """門窗、窗簾、說好的活動板本來就放行，但紀錄裡別的格子填錯照樣拒收，不因為同時有一格是對的就跳過。"""
    _picks_refused(client, surface(now), "fixed", word, material_id=code, opening=record)


@pytest.mark.parametrize("record", [{"door_faces": [PANEL]}, {"kind": "door", "panels": [PANEL]}, FACE_AND_PANEL],
                         ids=["face", "kind", "face_and_panel"])
def test_putting_the_same_panel_on_again_does_not_skip_the_record(client: TestClient, record: Doc) -> None:
    _picks_refused(client, mounted(PANEL, surface(GLASS)), "fixed", "門", material_id=PANEL, opening=record)


@pytest.mark.parametrize(("record", "word"), [
    ({"door_faces": [PANEL]}, "只給門"), ({"kind": "door", "door_faces": [PANEL]}, "種類"),
    ({"original": surface(DOOR), "door_faces": [PANEL]}, "對不上")], ids=["unstated", "kind", "original"])
def test_the_door_face_does_not_land_on_the_window_of_the_original_scheme(
        client: TestClient, tmp_path: Path, record: Doc, word: str) -> None:
    """方案現在是木門、指的原方案同一個位置是玻璃窗：棉會貼在原方案那一片（窗）上，不放行。"""
    before = room(surface(GLASS), scheme_id=BEFORE)
    (tmp_path / "schemes" / f"{BEFORE}.json").write_text(json.dumps(before, ensure_ascii=False), encoding="utf-8")
    response = client.post("/api/zone-material", json={
        "scheme": room(), "original_scheme_id": BEFORE, "wall": "x0", "zone": "a", "choice": "fixed", "material_id": PANEL,
        "opening": record})
    assert response.status_code == 400 and word in response.json()["error"], response.text


@pytest.mark.parametrize(("now", "claimed"), [
    (surface(GLASS), surface(DOOR)), (surface(DOOR), surface(GLASS)), (surface(GLASS), _whole(OWN_DOOR)),
    (_whole(OWN_DOOR), surface(WINDOW)), (mounted(PANEL, surface(GLASS)), surface(DOOR))],
    ids=["window_door", "door_window", "window_own_door", "own_door_window", "panelled_window_door"])
def test_putting_back_a_door_where_a_window_is_is_refused(client: TestClient, now: Doc, claimed: Doc) -> None:
    """送來的「背後換之前那一面」是門窗沒錯，卻跟現在看得到的種類相反；配不配紀錄都一樣。"""
    for record in (None, {}, {"original": claimed}):
        fields = {} if record is None else {"opening": record}
        _picks_refused(client, now, "original", "背後換之前", backing_wall=claimed, **fields)
    _picks_refused(client, now, "fixed", "背後換之前", material_id=PANEL, opening={"panels": [PANEL]}, backing_wall=claimed)


@pytest.mark.parametrize("record", [{"kind": "door"}, {"original": surface(DOOR)}], ids=["kind", "original"])
def test_the_claimed_opening_must_match_the_kind_on_record(client: TestClient, record: Doc) -> None:
    """現在掛著窗簾、看不出是哪一種：紀錄說是門，就不准照送來的那一面換成窗。"""
    _picks_refused(client, surface(CURTAIN), "original", "背後換之前", backing_wall=surface(GLASS), opening=record)


def test_a_curtained_door_of_the_users_own_keeps_its_declared_door_face(client: TestClient) -> None:
    """掛著窗簾、紀錄只記了原本那一片（自製門）、沒寫種類：是門這件事從那一片認得出來，說好的門面貼棉不准說成「看不出」。"""
    record = {"original": _whole(OWN_DOOR), "door_faces": [PANEL]}
    for code in (CURTAIN, OWN_DOOR.id, PANEL):
        for status, body in _pick_both(client, surface(CURTAIN), "fixed", material_id=code, opening=record):
            assert status == 200, body
    assert _refusals(room(surface(CURTAIN)), design({"mode": "fixed", "opening": record})) == []


def test_control_true_records_and_matching_claims_still_go_through(client: TestClient) -> None:
    door, glass = surface(DOOR), surface(GLASS)
    picks: list[tuple[Doc, str, Doc | None]] = [
        (door, PANEL, FACE_AND_PANEL), (door, CURTAIN, {"kind": "door"}), (door, WINDOW, None),
        (glass, CURTAIN, {"kind": "window", "original": glass, "panels": [PANEL]}),
        (mounted(PANEL, door), PANEL, {"original": door, "door_faces": [PANEL]}), (mounted(PANEL, glass), PANEL, None)]
    for now, code, record in picks:
        fields = {} if record is None else {"opening": record}
        for status, body in _pick_both(client, now, "fixed", material_id=code, **fields):
            assert status == 200, body
    claims: list[tuple[Doc, Doc, Doc]] = [
        (glass, surface(WINDOW), {}), (_whole(OWN_DOOR), door, {}), (surface(CURTAIN), door, {"kind": "door"}),
        (glass, door, {"unlocked": True})]
    for now, claimed, record in claims:
        for status, body in _pick_both(client, now, "original", backing_wall=claimed, opening=record):
            assert status == 200 and body["material"] == claimed, body


# ---- 8. 原方案那一片是窗、現在是門，紀錄兩格都沒寫（PR #1997 第二輪審查） ----

NOW_DOORS = pytest.mark.parametrize("now", [surface(DOOR), mounted(PANEL, surface(DOOR)), _whole(OWN_DOOR)],
                                    ids=["door", "panel_on_door", "own_door"])
FACE_USES: dict[str, Doc] = {"listed": {"door_faces": [PANEL]},
                             "chosen": {"treatment": {"kind": "door_face_absorber", "panel_entry": PANEL}}}


def _save_before(tmp_path: Path, material: Doc) -> None:
    (tmp_path / "schemes" / f"{BEFORE}.json").write_text(
        json.dumps(room(material, scheme_id=BEFORE), ensure_ascii=False), encoding="utf-8")


def _three_ways(client: TestClient, tmp_path: Path, now: Doc, settings: Doc) -> tuple[list[str], tuple[int, str], tuple[int, str]]:
    """同一份設定走分區檢查、開跑預覽、換料（指定 ``PANEL``）：分區檢查的拒收清單，另外兩條路的狀態碼與整份回覆。"""
    _save(tmp_path, room(now), json.dumps(settings, ensure_ascii=False))
    limits = client.post("/api/zone-limits", json={"scheme": room(now), "design": settings}).json()
    plan = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    record = cast(dict[str, dict[str, dict[str, Doc]]], settings["zones"])["x0"]["a"]["opening"]
    pick = client.post("/api/zone-material", json={"scheme": room(now), "original_scheme_id": BEFORE, "wall": "x0", "zone": "a",
                                                   "choice": "fixed", "material_id": PANEL, "opening": record})
    return limits["refusals"], (plan.status_code, plan.text), (pick.status_code, pick.text)


@NOW_DOORS
@pytest.mark.parametrize("prior", [surface(GLASS), mounted(PANEL, surface(GLASS)), _whole(OWN_WINDOW)],
                         ids=["glass", "panel_on_glass", "own_window"])
@pytest.mark.parametrize("record", FACE_USES.values(), ids=FACE_USES)
@pytest.mark.parametrize("mode", ["fixed", "search"])
def test_the_door_face_is_refused_everywhere_when_the_original_scheme_has_a_window(
        client: TestClient, tmp_path: Path, mode: str, record: Doc, prior: Doc, now: Doc) -> None:
    """紀錄只說要貼門面、沒說原本是門還是窗：指的原方案同一個位置看得出是窗，分區檢查、開跑、換料都不放行。"""
    _save_before(tmp_path, prior)
    settings = design({"mode": mode, "opening": record}, original_scheme_id=BEFORE)
    refused, (plan_status, plan), (pick_status, pick) = _three_ways(client, tmp_path, now, settings)
    assert any("只給門" in text and "原方案" in text for text in refused), refused
    assert plan_status == 400 and "只給門" in plan and f"fixed:{PANEL}" not in plan, plan
    assert pick_status == 400 and "只給門" in pick, pick


@pytest.mark.parametrize(("now", "prior"), [(DOOR, GLASS), (GLASS, DOOR)], ids=["door_was_window", "window_was_door"])
def test_an_unstated_record_is_refused_when_the_original_scheme_has_the_other_kind(
        client: TestClient, tmp_path: Path, now: str, prior: str) -> None:
    """沒有門面貼棉也一樣：現在看得出是門、原方案看得出是窗（或反過來），紀錄又沒說哪一個對，就講出兩邊各是什麼。"""
    _save_before(tmp_path, surface(prior))
    settings = design({"mode": "search", "opening": {"panels": [PANEL]}}, original_scheme_id=BEFORE)
    refused, (plan_status, plan), (pick_status, pick) = _three_ways(client, tmp_path, surface(now), settings)
    assert any("原方案" in text and "實心木門" in text and "單層玻璃窗" in text for text in refused), refused
    assert plan_status == 400 and "原方案" in plan and f"fixed:{PANEL}" not in plan, plan
    assert pick_status == 400 and "原方案" in pick, pick


@pytest.mark.parametrize("prior", [None, PLAIN, surface(CURTAIN), surface(DOOR), _whole(OWN_DOOR)],
                         ids=["no_original", "unknown", "curtain", "door", "own_door"])
def test_control_the_door_face_still_starts_when_the_original_scheme_shows_no_window(
        client: TestClient, tmp_path: Path, prior: Doc | None) -> None:
    """沒指原方案、原方案那一片認不出或掛著窗簾、原方案也是門：照舊放行。"""
    if prior is not None:
        _save_before(tmp_path, prior)
    for record in FACE_USES.values():
        settings = design({"mode": "search", "opening": record}, **({} if prior is None else {"original_scheme_id": BEFORE}))
        refused, (plan_status, plan), _ = _three_ways(client, tmp_path, surface(DOOR), settings)
        assert refused == [] and plan_status == 200 and f"fixed:{PANEL}" in plan, (refused, plan)


def test_control_a_replaced_opening_without_a_record_or_unlocked_is_left_alone() -> None:
    """沒有門窗紀錄、或使用者解了鎖：現在是門、原方案是窗也照舊開得了。"""
    for a in ({"mode": "search"}, {"mode": "fixed", "opening": {"unlocked": True, "door_faces": [PANEL]}}):
        settings = design(cast(Doc, a), original_scheme_id=BEFORE)
        assert _refusals(room(), settings, _targets(surface(GLASS))) == []
        _plan(room(), settings, _targets(surface(GLASS)))


def test_the_lock_does_not_reread_the_builtin_library_for_every_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    """判幾區、有沒有門窗紀錄，內建材料庫的設定檔都只讀備好比對那一次（主線就是這樣）。多讀一次多十幾毫秒，分區判決晚回來，
    「這間房貼什麼」的面名還沒到，右欄第一列就先排成地板（test_gui_input_steps_browser 那一題因此變紅）。"""
    prior = comparison_walls(Scheme.model_validate(room(surface(GLASS), scheme_id=BEFORE)))
    scene = OpeningScene(Scheme.model_validate(room()).scene.room_m, LIBRARY, original=lambda: prior)
    records: tuple[Doc | None, ...] = (None, {}, {"kind": "door"}, {"original": surface(DOOR), "door_faces": [PANEL]})
    settings = [ZoneDesign.model_validate({"mode": "fixed"} if record is None else {"mode": "fixed", "opening": record}) for record in records]
    zones = [next(zone for zone in (Scheme.model_validate(room(now)).scene.surface_zones_by_wall or {})["x0"] if getattr(zone, "id", "") == "a")
             for now in (surface(GYPSUM), surface(CURTAIN), surface(DOOR), mounted(PANEL, surface(GLASS)), PLAIN)]
    reads: list[Path] = []

    def counted(path: Path) -> tuple[ConstructionPreset, ...]:
        reads.append(path)
        return load_construction_presets(path)

    monkeypatch.setattr("aosr.materials.library.load_construction_presets", counted)
    for zone in zones:
        for setting in settings:
            scene.judge("x0", "a", ((0.0, 1.0), (0.0, 1.0)), zone.material, setting)
    assert len(reads) == 1, len(reads)
