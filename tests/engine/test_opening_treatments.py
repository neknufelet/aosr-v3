"""門窗三選一處置（#1979 票面，Florian 2026-12-16 拍板）解析成材料。

三種處置各給對的材料、開口的尺寸與位置一格不動、換來換去不會疊層、放回原樣逐位相同；空的、多餘的、不合法的指定都拒收並講白話。
"""
from __future__ import annotations

import json
from typing import cast

import pytest
from pydantic import ValidationError

from aosr.gui.opening_contract import ORIGINAL, TREATMENT_WORDS, OpeningTreatment, OpeningZone
from aosr.gui.opening_lock import OpeningScene
from aosr.gui.opening_treatments import OpeningTreatmentError, resolve_treatment, treat_openings
from aosr.gui.zone_construction import comparison_walls
from aosr.gui.zone_design import DesignSettings
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import ConstructionEntry, FixedEntry, builtin_entries, fixed_surface
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._opening_cases import (
    CURTAIN, DOOR, GLASS, GYPSUM, OTHER_PANEL, PANEL, PLAIN, WOOL, Doc, design, front_zones, mounted, room, surface,
)

LIBRARY = builtin_entries()
CURTAINED = OpeningTreatment(kind="heavy_curtain")
PANELLED = OpeningTreatment(kind="sliding_panel", panel_entry=PANEL)
SCATTER: Doc = {"value": 0.23, "source": "考卷自填"}


def _material(code: str) -> SurfaceMaterial:
    found = fixed_surface(next(entry for entry in LIBRARY if entry.id == code))
    assert found is not None
    return found


def _scheme(material: Doc | None = None, *, scattering: Doc | None = None) -> Scheme:
    document = room(material)
    if scattering is not None:
        front_zones(document)["a"]["scattering"] = scattering
    return Scheme.model_validate(document)


def _zone(scheme: Scheme, key: str = "a") -> RectangleZone:
    zones = (scheme.scene.surface_zones_by_wall or {})["x0"]
    return next(zone for zone in zones if isinstance(zone, RectangleZone) and zone.id == key)


def test_the_choice_is_one_of_three_and_survives_json() -> None:
    assert list(TREATMENT_WORDS) == ["original", "heavy_curtain", "sliding_panel"]
    for item, text in ((ORIGINAL, '{"kind":"original"}'), (CURTAINED, '{"kind":"heavy_curtain"}'),
                       (PANELLED, f'{{"kind":"sliding_panel","panel_entry":"{PANEL}"}}')):
        assert item.model_dump_json() == text and OpeningTreatment.model_validate_json(text) == item
    assert OpeningZone().model_dump(mode="json") == {"treatment": {"kind": "original"}} and OpeningZone().unlocked is False


@pytest.mark.parametrize("bad", [
    {}, {"kind": "blackout"}, {"kind": "sliding_panel"}, {"kind": "sliding_panel", "panel_entry": ""},
    {"kind": "original", "panel_entry": PANEL}, {"kind": "heavy_curtain", "panel_entry": PANEL}, {"kind": "original", "size_m": 2.0}])
def test_empty_extra_or_unknown_choices_are_refused(bad: Doc) -> None:
    with pytest.raises(ValidationError):
        OpeningTreatment.model_validate(bad)


@pytest.mark.parametrize("bad", [
    {"unlocked": "yes"}, {"unlocked": 1}, {"panels": [PANEL, PANEL]}, {"original_scattering": SCATTER},
    {"original": mounted(PANEL, surface(DOOR))}])
def test_a_malformed_opening_record_is_refused(bad: Doc) -> None:
    with pytest.raises(ValidationError):
        OpeningZone.model_validate(bad)


def test_the_record_takes_every_builtin_opening_and_no_other_builtin_material() -> None:
    """處置之前那一片只收門窗（PR #1983 第一輪審查必改 2）：內建每一筆逐筆核，收不收跟門窗鎖認門窗的判法一致。"""
    scene, taken = OpeningScene(_scheme().scene.room_m), []
    for entry in LIBRARY:
        material = fixed_surface(entry)
        if material is None:
            continue
        try:
            OpeningZone.model_validate({"original": material.model_dump(mode="json")})
        except ValidationError as refused:
            assert entry.label in str(refused) and not scene.is_opening_material(material), entry.id
        else:
            assert scene.is_opening_material(material), f"「{entry.label}」不是門窗，紀錄卻收了"
            taken.append(entry.id)
    assert {DOOR, GLASS} <= set(taken) and OpeningZone.model_validate({"original": PLAIN}).original is not None


def test_each_choice_gives_its_material() -> None:
    door = _material(DOOR)
    own = MaterialScattering.model_validate(SCATTER)
    kept = resolve_treatment(door, ORIGINAL, LIBRARY, wall="x0", scattering=own)
    assert (kept.material, kept.scattering) == (door, own)
    curtain = resolve_treatment(door, CURTAINED, LIBRARY, wall="x0", scattering=own)
    assert curtain.material == _material(CURTAIN) and curtain.scattering is None
    panel = resolve_treatment(door, PANELLED, LIBRARY, wall="x0")
    assert isinstance(panel.material, MountedOnWall) and panel.material.wall == door
    assert panel.material.layers == getattr(_material(PANEL), "layers")


@pytest.mark.parametrize(("code", "word"), [
    ("gone_panel", "找不到"), (WOOL, "還要程式調"), (GYPSUM, "不能當活動板"), (DOOR, "不能當活動板"), (CURTAIN, "不能當活動板"),
    ("perforated_gypsum_8_18r_backed_gw30_ceiling", "不能當活動板"), ("carpet_on_concrete", "不能當活動板")])
def test_only_a_fixed_size_wall_absorber_can_be_a_sliding_panel(code: str, word: str) -> None:
    with pytest.raises(OpeningTreatmentError, match=word):
        resolve_treatment(_material(DOOR), OpeningTreatment(kind="sliding_panel", panel_entry=code), LIBRARY, wall="x0")


def test_a_panel_without_any_absorbing_layer_is_refused() -> None:
    bare = ConstructionEntry.model_validate(construction(id="exam_bare", label="自編空板", backing="zone_wall", layers=[
        {"kind": "board", "surface_mass_kg_m2": 9.0, "resistance_pa_s_m": 0.0}, {"kind": "air", "thickness_m": 0.05}]))
    with pytest.raises(OpeningTreatmentError, match="沒有吸音層"):
        resolve_treatment(_material(DOOR), OpeningTreatment(kind="sliding_panel", panel_entry="exam_bare"), (*LIBRARY, bare), wall="x0")


def test_the_opening_keeps_its_size_and_place_and_nothing_else_moves() -> None:
    before = _scheme()
    for treatment in (CURTAINED, PANELLED, ORIGINAL):
        after, records = treat_openings(before, {"x0": {"a": treatment}}, LIBRARY)
        assert (_zone(after).u_m, _zone(after).v_m) == (_zone(before).u_m, _zone(before).v_m)
        old, new = before.model_dump(mode="json"), after.model_dump(mode="json")
        for document in (old, new):
            front_zones(cast(Doc, document))["a"].pop("material")
        assert old == new, "只准換那一個門窗的材料"
        assert records == {"x0": {"a": OpeningZone(treatment=treatment, original=_zone(before).material)}}


def test_switching_treatments_never_stacks_and_original_comes_back_bit_for_bit() -> None:
    before = _scheme(scattering=SCATTER)
    curtained, first = treat_openings(before, {"x0": {"a": CURTAINED}}, LIBRARY)
    assert _zone(curtained).scattering is None
    panelled, second = treat_openings(curtained, {"x0": {"a": PANELLED}}, LIBRARY, records=first)
    material = _zone(panelled).material
    assert isinstance(material, MountedOnWall) and material.wall == _material(DOOR), "活動板背後是門，不是窗簾"
    other = OpeningTreatment(kind="sliding_panel", panel_entry=OTHER_PANEL)
    swapped, third = treat_openings(panelled, {"x0": {"a": other}}, LIBRARY, records=second)
    assert getattr(_zone(swapped).material, "wall") == _material(DOOR)
    back, _ = treat_openings(swapped, {"x0": {"a": ORIGINAL}}, LIBRARY, records=third)
    assert back.model_dump_json() == before.model_dump_json()


def test_records_go_into_the_design_settings_and_keep_the_lock_settings() -> None:
    kept = OpeningZone.model_validate({"original": surface(DOOR), "panels": [OTHER_PANEL], "unlocked": True})
    _, records = treat_openings(_scheme(), {"x0": {"a": CURTAINED}}, LIBRARY, records={"x0": {"a": kept}})
    found = records["x0"]["a"]
    assert (found.panels, found.unlocked, found.treatment) == ((OTHER_PANEL,), True, CURTAINED)
    stored = DesignSettings.model_validate(design({"mode": "fixed", "opening": found.model_dump(mode="json")}))
    loaded = DesignSettings.model_validate_json(stored.model_dump_json())
    assert loaded == stored and loaded.zones["x0"]["a"].opening == found


def test_what_is_not_an_opening_or_cannot_be_traced_is_refused_whole() -> None:
    with pytest.raises(OpeningTreatmentError, match="不是門窗"):
        treat_openings(_scheme(), {"x0": {"a": CURTAINED, "b": CURTAINED}}, LIBRARY)
    with pytest.raises(OpeningTreatmentError, match="沒有"):
        treat_openings(_scheme(), {"x0": {"gone": CURTAINED}}, LIBRARY)
    with pytest.raises(OpeningTreatmentError, match="沒有記原本是哪一片"):
        treat_openings(_scheme(surface(CURTAIN)), {"x0": {"a": ORIGINAL}}, LIBRARY)
    with pytest.raises(OpeningTreatmentError, match="已經貼了一層"):
        resolve_treatment(MountedOnWall.model_validate(mounted(PANEL, surface(DOOR))), CURTAINED, LIBRARY)


@pytest.mark.parametrize("treatment", [ORIGINAL, CURTAINED, PANELLED])
@pytest.mark.parametrize("forged", ["builtin_wall", "own_wall"])
def test_a_forged_record_never_turns_the_glass_into_a_wall(forged: str, treatment: OpeningTreatment) -> None:
    """現在是玻璃、紀錄卻說處置之前是一面牆：不准照紀錄還原成牆，也不准把牆記下去。"""
    own = ConstructionEntry.model_validate(construction(id="exam_own_wall", label="自編隔間牆"))
    wall = surface(GYPSUM) if forged == "builtin_wall" else own.preview_assembly().model_dump(mode="json")
    with pytest.raises(ValueError, match="不是門窗"):
        record = OpeningZone.model_validate({"original": wall})
        treat_openings(_scheme(surface(GLASS)), {"x0": {"a": treatment}}, (*LIBRARY, own), records={"x0": {"a": record}})


def test_the_original_scheme_settles_what_the_opening_was() -> None:
    """給了原方案就照它核（跟第三階段的鎖同一支）：認不出的牆、別種門都不收；對得上的照還原；沒紀錄時照原方案找回那一片。"""
    prior = comparison_walls(_scheme(surface(GLASS)))
    treat = {"x0": {"a": ORIGINAL}}
    for wrong in (PLAIN, surface(DOOR)):
        records = {"x0": {"a": OpeningZone.model_validate({"original": wrong})}}
        with pytest.raises(OpeningTreatmentError, match="對不上"):
            treat_openings(_scheme(surface(CURTAIN)), treat, LIBRARY, records=records, original=prior)
    right = {"x0": {"a": OpeningZone.model_validate({"original": surface(GLASS)})}}
    for now, records in ((CURTAIN, right), (GYPSUM, right), (GYPSUM, {})):
        after, made = treat_openings(_scheme(surface(now)), treat, LIBRARY, records=records, original=prior)
        assert _zone(after).material == _material(GLASS) and made["x0"]["a"].original == _material(GLASS)


def test_wool_already_glued_to_the_door_does_not_hide_the_door() -> None:
    """舊方案把棉直接貼在門上、沒有紀錄：拆得出背後那一片門；那一區帶的散射是棉的，不當成門的。"""
    scheme = _scheme(mounted(PANEL, surface(DOOR)), scattering=SCATTER)
    after, records = treat_openings(scheme, {"x0": {"a": ORIGINAL}}, LIBRARY)
    assert _zone(after).material == _material(DOOR) and _zone(after).scattering is None
    assert records["x0"]["a"].original_scattering is None


def test_a_scheme_without_choices_is_returned_untouched() -> None:
    scheme = _scheme()
    assert treat_openings(scheme, {}, LIBRARY) == (scheme, {})
    assert json.loads(scheme.model_dump_json()) == json.loads(treat_openings(scheme, {"x0": {"a": ORIGINAL}}, LIBRARY)[0].model_dump_json())
    assert isinstance(next(entry for entry in LIBRARY if entry.id == CURTAIN), FixedEntry)
