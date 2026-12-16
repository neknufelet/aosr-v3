"""Phase 3 門窗分區預設只准可拆的做法（#1979 票面，Florian 2026-12-16 拍板）。

分區頁標紅（``zone_limits``）、開跑（``plan_search``）與分區頁換材料（``/api/zone-material``）三處：門窗放原樣、厚窗簾、說好的活動板
放行；貼死的固定構造拒收並講白話；明說解鎖才放行；不是門窗的區、沒有新欄位的舊設計設定一個字都不變。房間全是考卷自編。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, SearchPlan, library_depth_targets, plan_search
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_construction import comparison_walls
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import DepthTargets, zone_limits
from aosr.materials.library import ConstructionEntry, LibraryEntry, dump_user_library
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._construction_preset_answers import FITTED_VPR_IDS
from tests.engine._opening_cases import (
    CURTAIN, DOOR, GYPSUM, OTHER_PANEL, PANEL, WINDOW, WOOL, Doc, design, front_zones, mounted, room, surface,
)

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


def test_the_start_preview_refuses_a_saved_design_the_same_way(client: TestClient, tmp_path: Path) -> None:
    """從存檔走完整條網頁開跑預覽：使用者材料庫有一筆自己的材料，鎖照樣在。"""
    mine = ConstructionEntry.model_validate(construction(id="exam_wall_piece", label="自編牆板"))
    user_library_path(tmp_path).write_text(dump_user_library((mine,)), encoding="utf-8")
    document = room()
    for name, text in (("schemes", json.dumps(document, ensure_ascii=False)),
                       ("designs", json.dumps(design({"mode": "search", "allowed": [WOOL, "none"]}), ensure_ascii=False))):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / f"{document['scheme_id']}.json").write_text(text, encoding="utf-8")
    response = client.post("/api/zone-limits", json={"scheme": document, "design": design({"mode": "search", "allowed": [WOOL, "none"]})})
    assert response.status_code == 200 and any(LOCKED in text for text in response.json()["refusals"]), response.text
    assert front_zones(document)["a"]["material"] == surface(DOOR)
