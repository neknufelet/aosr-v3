"""Phase 3 門窗分區預設只准可拆的做法（#1979 票面，Florian 2026-12-16 拍板）。

分區頁標紅（``zone_limits``）、開跑（``plan_search``）與分區頁換材料（``/api/zone-material``）三處：門窗放原樣、厚窗簾、說好的活動板
放行；貼死的固定構造拒收並講白話；明說解鎖才放行；不是門窗的區、沒有新欄位的舊設計設定一個字都不變。房間全是考卷自編。
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from threading import RLock
from typing import cast

import pytest
from pydantic import ValidationError
from starlette.testclient import TestClient

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, SearchPlan, library_depth_targets, plan_search
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_construction import comparison_walls
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import DepthTargets, zone_limits
from aosr.gui.zone_modes import ZoneChoice, ZoneMaterialError, ZoneMaterialHandlers
from aosr.materials.library import ConstructionEntry, LibraryEntry, dump_user_library
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._construction_preset_answers import FITTED_VPR_IDS
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._opening_cases import (
    CURTAIN, DOOR, GLASS, GYPSUM, OTHER_PANEL, PANEL, PLAIN, WINDOW, WOOL, Doc, design, front_zones, mounted, room, surface,
)
from tests.engine._zone_symmetry_room import NAME
from tests.engine._fake_launcher import FakeLauncher

SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
TARGETS = library_depth_targets(SETTINGS, ())
LOCKED = "這一區是門窗，預設只准可拆的做法"


def _plan(document: Doc, settings: Doc, targets: DepthTargets = TARGETS) -> SearchPlan:
    return plan_search(Scheme.model_validate(document), DesignSettings.model_validate(settings), GradientRequest(), SETTINGS,
                       frozenset(targets.fixed), depth_targets=targets, pair=False)


def _red(document: Doc, settings: Doc, zone: str = "a", targets: DepthTargets = TARGETS) -> list[str]:
    result = zone_limits(document, settings, depth_targets=lambda: targets)
    assert result["status"] == "checked" and result["design"] == [], result["design"]
    zones = cast(dict[str, dict[str, list[dict[str, str]]]], result["zones"])
    return [line["text"] for line in zones.get("x0", {}).get(zone, []) if line["level"] == "red"]


def _refused(document: Doc, settings: Doc, *words: str, targets: DepthTargets = TARGETS) -> None:
    """分區頁標紅、開跑拒收，同一句；那一句講得出是門窗、哪一筆、怎麼解。"""
    red = _red(document, settings, targets=targets)
    assert len(red) == 1 and LOCKED in red[0] and "解鎖" in red[0], red
    assert all(word in red[0] for word in words), red
    with pytest.raises(PlanRefused) as caught:
        _plan(document, settings, targets)
    assert red[0] in str(caught.value)


def _passes(document: Doc, settings: Doc, targets: DepthTargets = TARGETS) -> SearchPlan:
    assert _red(document, settings, targets=targets) == []
    return _plan(document, settings, targets)


# ---- 最佳化候選 ----

def test_a_search_list_with_wall_mounted_material_on_a_door_is_refused() -> None:
    _refused(room(), design({"mode": "search", "allowed": [WOOL, "none"]}), "48K 玻璃棉", "貼死", "只留「不貼」")


def test_a_fixed_product_in_the_list_is_refused_unless_it_is_a_declared_sliding_panel() -> None:
    _refused(room(), design({"mode": "search", "allowed": [PANEL, "none"]}), "48K 玻璃棉")
    declared: Doc = {"mode": "search", "allowed": [PANEL, "none"], "opening": {"panels": [PANEL]}}
    assert _passes(room(), design(declared)).allowed["x0@a"] == (f"fixed:{PANEL}", "none")
    _refused(room(), design({**declared, "allowed": [PANEL, OTHER_PANEL, "none"]}), "清單")


def test_without_a_list_the_door_only_keeps_itself_and_the_declared_panels() -> None:
    """舊設計設定常見的樣子：門窗那一區交給搜尋、沒寫清單。不拒收，只收窄；旁邊那一塊牆照舊全部候選。"""
    plan = _passes(room(), design({"mode": "search"}))
    assert plan.allowed == {"x0@a": ("none",)}
    assert dict(zip(plan.surfaces, plan.presets, strict=True))["x0@a"] is None
    with_panel = _passes(room(), design({"mode": "search", "opening": {"panels": [PANEL]}}))
    assert with_panel.allowed == {"x0@a": ("none", f"fixed:{PANEL}")}
    rows = zone_limits(room(), design({"mode": "search"}), depth_targets=lambda: TARGETS, include_candidate_rows=True)
    shown = cast(dict[str, dict[str, dict[str, object]]], rows["candidates"])["x0"]
    assert list(cast(tuple[str, ...], shown["a"]["allowed"])) == ["none"], "分區頁看到的候選要跟開跑一樣"
    assert WOOL in cast(tuple[str, ...], shown["b"]["allowed"])


@pytest.mark.parametrize("mirror, ties", [(None, ()), (DOOR, (("x0@b", "x0@a"),))])
def test_left_right_symmetry_does_not_carry_wall_material_onto_the_door(
        mirror: str | None, ties: tuple[tuple[str, str], ...]) -> None:
    """左右對稱開著（缺那一格就是開）：對面是牆就不綁成一對，對面也是門才綁；門那一區都只剩「不貼」。"""
    document, settings = room(), design({"mode": "search"})
    del settings["left_right_symmetry"]
    if mirror is not None:
        front_zones(document)["b"]["material"] = surface(mirror)
    plan = plan_search(Scheme.model_validate(document), DesignSettings.model_validate(settings), GradientRequest(), SETTINGS,
                       frozenset(TARGETS.fixed), depth_targets=TARGETS)
    assert plan.ties == ties and plan.allowed["x0@a"] == ("none",)
    assert ("x0@b" in plan.allowed) is (mirror is not None)


@pytest.mark.parametrize("setting", [{}, {"allowed": [PANEL, "none"], "opening": {"panels": [PANEL]}}], ids=["沒寫清單", "說好的活動板"])
def test_a_door_that_was_lined_is_searched_as_the_bare_door(setting: Doc) -> None:
    """木門前面已經貼著一層、交給搜尋（#2260）：從木門本身開始，排出來的跟沒貼的那扇同一份計畫；清單寫了貼死的照舊拒收。"""
    document = room()
    door = front_zones(document)["a"]
    door["material"] = mounted(PANEL, cast(Doc, door["material"]))
    assert _plan(document, design({"mode": "search", **setting})) == _plan(room(), design({"mode": "search", **setting}))
    with pytest.raises(PlanRefused, match="貼死"):
        _plan(document, design({"mode": "search", "allowed": [WOOL, "none"]}))


@pytest.mark.parametrize("code", [DOOR, WINDOW])
@pytest.mark.parametrize("setting", [{}, {"allowed": [PANEL, "none"], "opening": {"panels": [PANEL]}}, {"allowed": [WOOL, "none"]}],
                         ids=["沒寫清單", "說好的活動板", "清單寫了貼死的"])
def test_the_zone_page_judges_a_lined_opening_by_the_bare_one_when_it_is_searched(code: str, setting: Doc) -> None:
    """門、窗前面已經貼著一層固定貼死的、交給搜尋（#2260）：分區頁逐格跟沒貼的那扇一樣（紅字、候選、門窗記號），該拒收的照舊拒收；
    同一扇設成固定，就照現在貼著的判，照舊標紅。"""
    lined, bare = room(mounted(OTHER_PANEL, surface(code))), room(surface(code))
    found, same = (zone_limits(document, design({"mode": "search", **setting}), depth_targets=lambda: TARGETS, include_candidate_rows=True)
                   for document in (lined, bare))
    assert found == same and found["red"] == (1 if WOOL in cast(list[str], setting.get("allowed", [])) else 0), found["refusals"]
    if found["red"]:
        _refused(lined, design({"mode": "search", **setting}), "48K 玻璃棉", "貼死")
    else:
        assert _plan(lined, design({"mode": "search", **setting})) == _plan(bare, design({"mode": "search", **setting}))
    for mode in ("fixed", "keep_original"):
        kept = _red(lined, design({"mode": mode}))
        assert len(kept) == 1 and "現在放的" in kept[0] and LOCKED in kept[0], kept


def test_ranges_without_a_list_on_a_door_are_narrowed_away_and_with_a_list_refused() -> None:
    """可調範圍只給可調材料：沒寫清單的舊設計設定照收窄、範圍跟著用不到；清單寫了那一種就拒收。"""
    family = SETTINGS.family_by_id(WOOL)
    given = {WOOL: {"porous_m": [family.thicknesses_m[0], family.thicknesses_m[-1]], "cavity_m": list(family.cavity_range_m)}}
    plan = _passes(room(), design({"mode": "search", "ranges": given}))
    assert (plan.allowed, plan.ranges) == ({"x0@a": ("none",)}, {})
    _refused(room(), design({"mode": "search", "allowed": [WOOL, "none"], "ranges": given}), "48K 玻璃棉")


def test_the_heavy_curtain_in_a_search_list_is_told_where_to_go_instead() -> None:
    """厚窗簾是可拆的做法，但搜尋不會自己把整套掛法換上去：講去「指定材料」選，不說它是門窗這類原有表面、也不說貼死。"""
    settings = design({"mode": "search", "allowed": [CURTAIN, "none"]})
    red = _red(room(), settings)
    assert len(red) == 1 and "指定材料" in red[0] and LOCKED not in red[0] and "原有表面" not in red[0], red
    with pytest.raises(PlanRefused, match="指定材料"):
        _plan(room(), settings)


def test_a_resonator_fixed_behind_a_door_zone_is_refused() -> None:
    """背後換成貼死的共振板（程式只調前面那幾層）：門窗已經被封住了。"""
    vpr, = FITTED_VPR_IDS
    settings = design({"mode": "search", "allowed": ["none"], "backing_entry": vpr, "backing_wall": surface(DOOR)})
    _refused(room(surface(vpr)), settings, "現在放的")


# ---- 指定材料 ----

@pytest.mark.parametrize("code", [DOOR, WINDOW, CURTAIN])
def test_the_opening_itself_and_the_heavy_curtain_pass(code: str) -> None:
    for item in (None, {"mode": "fixed"}, {"mode": "keep_original"}, {"mode": "fixed", "replaced_entry": code}):
        _passes(room(surface(code)), design(cast("Doc | None", item)))


def test_a_declared_sliding_panel_passes_and_the_same_layers_undeclared_do_not() -> None:
    document = room(mounted(PANEL, surface(DOOR)))
    _refused(document, design({"mode": "fixed"}), "現在放的")
    _refused(document, design(None), "現在放的")
    treated: Doc = {"treatment": {"kind": "sliding_panel", "panel_entry": PANEL}, "original": surface(DOOR)}
    _passes(document, design({"mode": "fixed", "opening": treated}))
    other: Doc = {"treatment": {"kind": "sliding_panel", "panel_entry": OTHER_PANEL}, "original": surface(DOOR)}
    _refused(document, design({"mode": "fixed", "opening": other}), "現在放的")


def test_a_wall_put_where_the_door_was_is_refused_when_the_record_or_the_original_scheme_remembers_it() -> None:
    """整塊換成石膏板牆之後，材料本身看不出這裡是門：門窗紀錄或指的原方案記得。"""
    document = room(surface(GYPSUM))
    _refused(document, design({"mode": "fixed", "opening": {"original": surface(DOOR)}}), "石膏板牆")
    _refused(document, design({"mode": "fixed", "opening": {}}), "石膏板牆")
    original = Scheme.model_validate(room(scheme_id="sym-before"))
    targets = library_depth_targets(SETTINGS, (), read_original=lambda name: comparison_walls(original))
    _refused(document, design({"mode": "fixed"}, original_scheme_id="sym-before"), "石膏板牆", targets=targets)
    _passes(room(), design({"mode": "fixed"}, original_scheme_id="sym-before"), targets)


# ---- 門窗紀錄記的「處置之前」跟原方案對不上（PR #1983 第一輪審查必改 2） ----

BEFORE = "sym-before"


def _own_wall() -> ConstructionEntry:
    """使用者自己存的一筆牆面構造：整塊能當牆用，不是門窗。"""
    return ConstructionEntry.model_validate(construction(id="exam_own_wall", label="自編隔間牆"))


def _remembering(original: Doc, *entries: LibraryEntry) -> DepthTargets:
    """原方案讀得到：前牆 ``a`` 那個位置放的是 ``original``。"""
    prior = Scheme.model_validate(room(original, scheme_id=BEFORE))
    return library_depth_targets(SETTINGS, entries, read_original=lambda name: comparison_walls(prior))


def _both_refuse(document: Doc, settings: Doc, targets: DepthTargets) -> list[str]:
    """分區檢查與開跑兩關都不放行（格式就拒收、或限制檢查標紅都算）；回分區檢查講的每一句。"""
    refusals = cast(list[str], zone_limits(document, settings, depth_targets=lambda: targets)["refusals"])
    assert refusals, "分區檢查放行了假的門窗紀錄"
    with pytest.raises((ValidationError, PlanRefused)):
        _plan(document, settings, targets)
    return refusals


@pytest.mark.parametrize("mode", ["fixed", "search"])
@pytest.mark.parametrize("forged", ["builtin_wall", "unknown_wall", "own_wall"])
def test_a_wall_recorded_as_the_opening_does_not_hide_the_glass_of_the_original_scheme(forged: str, mode: str) -> None:
    """原方案同一個位置是玻璃、現在整塊換成牆，紀錄卻把那面牆寫成「處置之前的門窗」：兩關都不准當成原樣放行。"""
    own = _own_wall()
    wall = {"builtin_wall": surface(GYPSUM), "unknown_wall": PLAIN, "own_wall": own.preview_assembly().model_dump(mode="json")}[forged]
    settings = design({"mode": mode, "opening": {"original": wall}}, original_scheme_id=BEFORE)
    _both_refuse(room(wall), settings, _remembering(surface(GLASS), own))


def test_the_conflict_names_both_materials_and_how_to_fix_it() -> None:
    settings = design({"mode": "fixed", "opening": {"original": PLAIN}}, original_scheme_id=BEFORE)
    refused, = _both_refuse(room(PLAIN), settings, _remembering(surface(GLASS)))
    assert "單層玻璃窗 3 mm" in refused and "71,500" in refused and "原方案" in refused and "對不上" in refused, refused


def test_another_opening_than_the_one_in_the_original_scheme_is_a_conflict_too() -> None:
    """紀錄寫木門、原方案同一個位置是玻璃：兩份對不上，不猜哪一份對。"""
    settings = design({"mode": "fixed", "opening": {"original": surface(DOOR)}}, original_scheme_id=BEFORE)
    _both_refuse(room(), settings, _remembering(surface(GLASS)))


def test_a_library_wall_recorded_as_the_opening_is_refused_without_an_original_scheme() -> None:
    """沒指原方案也擋得住的兩種：內建的牆，和使用者材料庫裡自己存成牆面用的構造。"""
    own = _own_wall()
    for wall in (surface(GYPSUM), own.preview_assembly().model_dump(mode="json")):
        _both_refuse(room(wall), design({"mode": "fixed", "opening": {"original": wall}}), library_depth_targets(SETTINGS, (own,)))


def test_a_true_record_still_passes_next_to_the_original_scheme() -> None:
    """紀錄跟原方案同一片：原樣、換成窗簾、活動板照過；原方案當時已掛窗簾或貼著一層的，看得出的只有背後那一片。"""
    glass = surface(GLASS)
    for prior in (glass, mounted(PANEL, glass), surface(CURTAIN)):
        targets = _remembering(prior)
        for now, record in ((glass, {}), (surface(CURTAIN), {"treatment": {"kind": "heavy_curtain"}}),
                            (mounted(PANEL, glass), {"treatment": {"kind": "sliding_panel", "panel_entry": PANEL}})):
            settings = design({"mode": "fixed", "opening": {"original": glass, **record}}, original_scheme_id=BEFORE)
            _passes(room(now), settings, targets)


def test_an_opening_the_user_made_stays_a_valid_record() -> None:
    """自訂的門窗照收；那一筆後來從材料庫刪了、程式認不出來，也不當成假的。"""
    made = ConstructionEntry.model_validate(construction(backing="air", placement="door_window", id="exam_opening", label="自編隔音片"))
    own = made.preview_assembly().model_dump(mode="json")
    settings = design({"mode": "fixed", "opening": {"original": own}}, original_scheme_id=BEFORE)
    for targets in (_remembering(own, made), _remembering(own)):
        _passes(room(own), settings, targets)


def test_unlocking_still_lets_the_wall_stay_whatever_the_original_scheme_says() -> None:
    settings = design({"mode": "fixed", "opening": {"original": surface(GLASS), "unlocked": True}}, original_scheme_id=BEFORE)
    _passes(room(surface(GYPSUM)), settings, _remembering(surface(GLASS)))


def test_an_unusable_sliding_panel_is_named() -> None:
    for code, word in ((WOOL, "還要程式調"), ("perforated_gypsum_8_18r_backed_gw30_ceiling", "不能當活動板"),
                       (GYPSUM, "不能當活動板"), ("gone_panel", "找不到")):
        settings = design({"mode": "fixed", "opening": {"panels": [code]}})
        red = _red(room(), settings)
        assert len(red) == 1 and word in red[0], (code, red)
        with pytest.raises(PlanRefused, match=word):
            _plan(room(), settings)


def test_a_window_the_user_made_is_locked_too() -> None:
    made = ConstructionEntry.model_validate(construction(backing="air", placement="door_window", id="exam_opening", label="自編隔音片"))
    entries: tuple[LibraryEntry, ...] = (made,)
    targets = library_depth_targets(SETTINGS, entries)
    material = made.preview_assembly().model_dump(mode="json")
    _passes(room(material), design({"mode": "search"}), targets)
    _refused(room(material), design({"mode": "search", "allowed": [WOOL, "none"]}), "48K 玻璃棉", targets=targets)


# ---- 解鎖、舊設定、不是門窗 ----

def test_unlocking_lets_the_fixed_constructions_through() -> None:
    opened: Doc = {"unlocked": True}
    plan = _passes(room(), design({"mode": "search", "allowed": [WOOL, PANEL, "none"], "opening": opened}))
    assert plan.allowed["x0@a"] == (WOOL, "none"), "48K 5 公分那一款本來就由家族涵蓋"
    assert "x0@a" not in _passes(room(), design({"mode": "search", "opening": opened})).allowed
    _passes(room(mounted(PANEL, surface(DOOR))), design({"mode": "fixed", "opening": opened}))
    _passes(room(surface(GYPSUM)), design({"mode": "fixed", "opening": {**opened, "original": surface(DOOR)}}))
    _refused(room(), design({"mode": "search", "allowed": [WOOL, "none"], "opening": {"unlocked": False}}), "48K 玻璃棉")


def test_a_plain_wall_zone_is_judged_exactly_as_before() -> None:
    plain = cast(Doc, {"kind": "constant_impedance", "impedance_pa_s_m": 71500.0})
    plan = _passes(room(plain), design({"mode": "search", "allowed": [WOOL, "none"]}))
    assert plan.allowed == {"x0@a": (WOOL, "none")}
    assert _passes(room(plain), design({"mode": "search"})).allowed == {}
    _passes(room(mounted(PANEL, plain)), design({"mode": "fixed"}))
    _passes(room(surface(GYPSUM)), design({"mode": "fixed", "replaced_entry": GYPSUM}))


def test_an_old_design_reads_and_writes_back_byte_for_byte() -> None:
    old = json.dumps(design({"mode": "search", "allowed": [WOOL, "none"], "max_depth_m": 0.2}), ensure_ascii=False)
    loaded = DesignSettings.model_validate_json(old)
    written = loaded.model_dump_json()
    assert "opening" not in written and DesignSettings.model_validate_json(written).model_dump_json() == written


# ---- 分區頁換材料 ----

@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")


def _pick(client: TestClient, document: Doc, code: str, *, choice: str = "fixed", **fields: object) -> tuple[int, Doc]:
    response = client.post("/api/zone-material", json={"scheme": document, "wall": "x0", "zone": "a", "choice": choice,
                                                       "material_id": code, **fields})
    return response.status_code, cast(Doc, response.json())


def test_picking_a_fixed_construction_for_a_door_is_refused_until_unlocked(client: TestClient) -> None:
    for choice in ("fixed", "backing"):
        status, body = _pick(client, room(), PANEL, choice=choice)
        assert status == 400 and LOCKED in cast(str, body["error"]) and "48K 玻璃棉" in cast(str, body["error"]), body
    status, body = _pick(client, room(), GYPSUM)
    assert status == 400 and LOCKED in cast(str, body["error"]), body
    status, body = _pick(client, room(), PANEL, opening={"unlocked": True})
    assert status == 200 and cast(Doc, body["material"])["kind"] == "mounted_on_wall", body


def _pick_batch(client: TestClient, document: Doc, code: str, *, choice: str = "fixed", **fields: object) -> tuple[int, Doc]:
    response = client.post("/api/zone-material/batch", json={"scheme": document, "changes": [
        {"wall": "x0", "zone": "a", "choice": choice, "material_id": code, **fields}]})
    body = cast(Doc, response.json())
    return response.status_code, cast(list[Doc], body["changes"])[0] if response.status_code == 200 else body


@pytest.mark.parametrize("send", [_pick, _pick_batch])
@pytest.mark.parametrize("fields", [{}, {"opening": {}}, {"opening": {"unlocked": False}}, {"opening": {"unlocked": True}}])
@pytest.mark.parametrize("choice", ["fixed", "original"])
def test_only_a_kept_backing_may_claim_to_keep_the_material(
        client: TestClient, send: Callable[..., tuple[int, Doc]], fields: Doc, choice: str) -> None:
    """「背後沒重選、材料原樣留著」只有換背後那一種請求說得通（PR #1983 第一輪審查必改 1）：指定石膏板牆時多帶這一格，
    修前就跳過門窗鎖、把玻璃換成石膏板牆。"""
    status, body = send(client, room(surface(GLASS)), GYPSUM, choice=choice, keep_backing=True, **fields)
    assert status == 400 and "material" not in body, body


def test_the_lock_itself_does_not_trust_the_kept_backing_flag_on_a_fixed_pick(tmp_path: Path) -> None:
    """請求格式那一關之外，鎖自己也只在材料真的原樣留著時才放過。"""
    handlers = ZoneMaterialHandlers(tmp_path, RLock(), capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    good = ZoneChoice.model_validate({"wall": "x0", "zone": "a", "choice": "fixed", "material_id": GYPSUM})
    forged = good.model_copy(update={"keep_backing": True})
    scene = handlers._scene(room(surface(GLASS)), None)
    for choice in (good, forged):
        with pytest.raises(ZoneMaterialError, match=LOCKED):
            handlers._one(scene, choice)


@pytest.mark.parametrize("send", [_pick, _pick_batch])
def test_really_keeping_the_backing_of_a_door_is_still_allowed(client: TestClient, send: Callable[..., tuple[int, Doc]]) -> None:
    vpr, = FITTED_VPR_IDS
    status, body = send(client, room(surface(vpr)), vpr, choice="backing", keep_backing=True, backing_wall=surface(GLASS), opening={})
    assert status == 200 and body["material"] == surface(vpr) and body["backing_wall"] == surface(GLASS), body


def test_picking_a_removable_treatment_for_a_door_works(client: TestClient) -> None:
    for code in (CURTAIN, WINDOW):
        status, body = _pick(client, room(), code)
        assert status == 200 and cast(Doc, body["material"])["points"] == surface(code)["points"], body
    status, body = _pick(client, room(), PANEL, opening={"panels": [PANEL]})
    assert status == 200 and cast(Doc, body["material"])["wall"] == surface(DOOR), body
    status, body = _pick(client, room(), PANEL, opening={"panels": [OTHER_PANEL]})
    assert status == 400, body


def test_reapplying_what_is_already_there_and_plain_walls_are_not_blocked(client: TestClient) -> None:
    status, body = _pick(client, room(mounted(PANEL, surface(DOOR))), PANEL)
    assert status == 200, body
    plain = cast(Doc, {"kind": "constant_impedance", "impedance_pa_s_m": 71500.0})
    status, body = _pick(client, room(plain), PANEL)
    assert status == 200, body


def _saved_preview(tmp_path: Path, document: Doc, settings: Doc, *others: Doc) -> tuple[int, Doc]:
    """方案、做法與自己的材料庫都存成檔，再按網頁的開跑預覽（跟「開始挑材料」同一支計畫）。"""
    mine = ConstructionEntry.model_validate(construction(id="exam_wall_piece", label="自編牆板"))
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())),
                        base_url="http://127.0.0.1")
    for folder in ("schemes", "designs"):
        (tmp_path / folder).mkdir(exist_ok=True)
    user_library_path(tmp_path).write_text(dump_user_library((mine,)), encoding="utf-8")
    for scheme in (document, *others):
        (tmp_path / "schemes" / f"{scheme['scheme_id']}.json").write_text(json.dumps(scheme, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "designs" / f"{NAME}.json").write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
    response = client.post(f"/api/gradient/schemes/{NAME}/plan", json={})
    return response.status_code, cast(Doc, response.json())


def test_the_direct_preview_refuses_a_locked_opening_like_the_zone_page(client: TestClient, tmp_path: Path) -> None:
    """直接求解的開跑預覽（#2208）照樣守門窗鎖：跟分區頁標紅同一句。"""
    document, locked = room(), design({"mode": "search", "allowed": [WOOL, "none"]})
    status, body = _saved_preview(tmp_path, document, locked)
    said = cast(str, cast(Doc, body["error"])["message"])
    assert status == 400 and LOCKED in said, body
    red, = (text for text in client.post("/api/zone-limits", json={"scheme": document, "design": locked}).json()["refusals"] if LOCKED in text)
    assert red.partition("：")[2] in said
