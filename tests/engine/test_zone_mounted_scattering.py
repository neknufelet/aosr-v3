"""Astra 補審 #1109 r2-N2：一筆材料貼上去再拆掉，原區明寫的散射係數不能不見。

貼上去時朝房間的是貼的那幾層，方案那一區的散射照貼的那一筆（沒帶就拿掉）；原牆自己帶的散射只剩設計設定記得
（``mounted_wall_scattering``）。修前沒有地方記，拆掉貼層放回的原牆不帶散射，計算從使用者填的 0.4 掉回整面預設值。
數字是考卷自填的，不是哪一種真材料。"""
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from pydantic import TypeAdapter
from starlette.testclient import TestClient

from aosr.gui.zone_design import DesignSettings
from aosr.materials.construction_models import SurfaceMaterial
from aosr.gui.zone_result import derive_baseline
from aosr.reporting.scheme import Scheme
from tests.engine.test_gui_zone_modes import PRESET, OTHER, _cut_document, _library_with, _post, _zones, client as client

OWN = {"value": 0.4, "source": "考卷自填，不是真材料的數字"}
ROUGH = {"value": 0.83, "source": "考卷自填，不是真材料的數字"}
PANEL: dict[str, object] = {"kind": "fixed", "id": "rough_panel", "label": "粗面板（考卷自編）", "provenance": "measured",
                            "source": "考卷自填", "scattering": ROUGH, "material": {"kind": "assembly", "backing": "rigid", "layers": [
                                {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}]}}
BACK: dict[str, object] = {"kind": "fixed", "id": "back_plate", "label": "背板（考卷自編）", "provenance": "measured",
                           "source": "考卷自填", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}}


def _zone(document: dict[str, object]) -> dict[str, object]:
    return next(item for item in _zones(document)["x0"] if item.get("id") == "z1")


def _apply(document: dict[str, object], setting: dict[str, object], result: dict[str, object]) -> None:
    """照網頁（``zone_overview.js`` applyMethod／settingAfter）把回覆寫進方案那一區與設計設定。"""
    zone = _zone(document)
    zone["material"] = result["material"]
    if "scattering" in result:
        zone["scattering"] = result["scattering"]
    else:
        zone.pop("scattering", None)
    for key in ("mounted_wall_scattering", "kept_wall", "backing_entry", "backing_wall", "backing_scattering"):
        if key in result:
            setting[key] = result[key]
        else:
            setting.pop(key, None)


@pytest.mark.parametrize("pasted_scattering", [None, ROUGH], ids=["plain", "rough"])
def test_pasting_then_unwrapping_brings_back_the_zone_scattering(client: TestClient, tmp_path: Path,
                                                                 pasted_scattering: dict[str, object] | None) -> None:
    _library_with(tmp_path, PANEL)
    document = _cut_document()
    _zone(document)["scattering"] = OWN
    wall = deepcopy(_zone(document)["material"])
    setting: dict[str, object] = {}
    status, pasted = _post(client, document, "z1", choice="fixed", material_id=PRESET if pasted_scattering is None else "rough_panel")
    assert status == 200 and cast(dict[str, object], pasted["material"])["kind"] == "mounted_on_wall", pasted
    assert pasted.get("scattering") == pasted_scattering
    _apply(document, setting, pasted)
    status, unwrapped = _post(client, document, "z1", choice="original", **setting)
    assert status == 200 and unwrapped["origin"] == "unwrapped" and unwrapped["material"] == wall, unwrapped
    assert unwrapped.get("scattering") == OWN, "拆掉貼層放回的原牆，散射係數不見了"


def test_pasting_over_a_paste_and_saving_keeps_the_record(client: TestClient) -> None:
    """貼上之後再換一筆貼（原牆照舊是同一面），紀錄跟著傳下去；設計設定存檔讀回照樣在，結果頁的原牆基準也照它。"""
    document = _cut_document()
    _zone(document)["scattering"] = OWN
    setting: dict[str, object] = {}
    status, first = _post(client, document, "z1", choice="fixed", material_id=PRESET)
    assert status == 200, first
    _apply(document, setting, first)
    status, second = _post(client, document, "z1", choice="fixed", material_id=OTHER, **setting)
    assert status == 200 and second["origin"] == "unwrapped" and second["mounted_wall_scattering"] == OWN, second
    _apply(document, setting, second)
    design = DesignSettings.model_validate({"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", **setting}}}})
    saved = DesignSettings.model_validate_json(design.model_dump_json())
    record = saved.zones["x0"]["z1"].mounted_wall_scattering
    assert record is not None and record.model_dump(mode="json") == OWN
    baseline = derive_baseline(Scheme.model_validate(document), settings=saved)
    row = next(zone for zone in baseline.zones if zone.wall == "x0" and zone.zone_id == "z1")
    assert row.source == "unwrapped" and row.baseline_scattering == record
    # 沒有紀錄（舊設計設定）照舊：拆下來的原牆不帶散射。
    plain = derive_baseline(Scheme.model_validate(document))
    assert next(zone for zone in plain.zones if zone.wall == "x0" and zone.zone_id == "z1").baseline_scattering is None


@pytest.mark.parametrize("pasted", [PRESET, "rough_panel"], ids=["plain", "rough"])
def test_pasting_then_swapping_the_backing_and_back_keeps_the_zone_scattering(client: TestClient, tmp_path: Path,
                                                                              pasted: str) -> None:
    """複審：貼上之後改交給搜尋、背後換成材料庫一筆，再換回原牆。修前換背後時記的「換之前的散射」是貼上去那一筆的
    （沒帶就是空的），不是原牆自己的 0.4：原牆基準與換回來的原牆都拿錯（Astra 補審 #1109 r2-N2 複審）。"""
    _library_with(tmp_path, PANEL, BACK)
    document = _cut_document()
    _zone(document)["scattering"] = OWN
    wall = deepcopy(_zone(document)["material"])
    setting: dict[str, object] = {}
    status, result = _post(client, document, "z1", choice="fixed", material_id=pasted)
    assert status == 200 and cast(dict[str, object], result["material"])["kind"] == "mounted_on_wall", result
    _apply(document, setting, result)
    status, result = _post(client, document, "z1", choice="backing", material_id="back_plate", **setting)
    assert status == 200 and result["backing_wall"] == wall, result
    assert result.get("backing_scattering") == OWN, "背後換之前記的散射不是原牆自己的"
    _apply(document, setting, result)
    saved = DesignSettings.model_validate({"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "search", **setting}}}})
    row = next(zone for zone in derive_baseline(Scheme.model_validate(document), settings=saved).zones
               if zone.wall == "x0" and zone.zone_id == "z1")
    assert row.baseline_scattering is not None and row.baseline_scattering.model_dump(mode="json") == OWN
    sent = {key: value for key, value in setting.items() if key != "backing_entry"}  # 網頁送的是背後換之前那幾格，不送代號
    status, result = _post(client, document, "z1", choice="original", **sent)
    assert status == 200 and result["material"] == wall and result.get("scattering") == OWN, result


def test_a_paste_over_a_replacement_with_no_record_does_not_hand_the_layer_scattering_to_the_wall(client: TestClient,
                                                                                                  tmp_path: Path) -> None:
    """複審 N-1：這一區先被材料庫一筆沒帶散射的固定阻抗直接取代（看不出原牆），再貼上帶 0.83 的粗面板；背後那一塊沒帶散射，
    所以沒有紀錄。修前拆掉貼層、或換背後時記的「換之前的散射」都照抄貼上去那一筆的 0.83；應該都不帶（Astra 補審 #1109 r2-N2）。"""
    solid = {**BACK, "id": "solid_r", "label": "實心板 R（考卷自編）"}
    _library_with(tmp_path, PANEL, BACK, solid)
    document = _cut_document()
    setting: dict[str, object] = {}
    status, result = _post(client, document, "z1", choice="fixed", material_id="solid_r")
    assert status == 200 and result["replaced_entry"] == "solid_r" and "scattering" not in result, result
    _apply(document, setting, result)
    status, result = _post(client, document, "z1", choice="fixed", material_id="rough_panel", replaced_entry="solid_r")
    assert status == 200 and result["origin"] == "unknown" and result.get("scattering") == ROUGH, result
    assert "mounted_wall_scattering" not in result, result
    _apply(document, setting, result)
    status, backed = _post(client, document, "z1", choice="backing", material_id="back_plate", replaced_entry="solid_r", **setting)
    assert status == 200 and backed["backing_wall"] == BACK["material"], backed
    assert "backing_scattering" not in backed, "換背後時記的換之前散射是貼上去那一筆的"
    status, unwrapped = _post(client, document, "z1", choice="original", replaced_entry="solid_r", **setting)
    assert status == 200 and unwrapped["material"] == BACK["material"], unwrapped
    assert "scattering" not in unwrapped, "拆掉貼層，背後那一塊拿到貼上去那一筆的散射"


SAME_LAYERS: list[dict[str, object]] = [
    {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}]
BUILT: dict[str, object] = TypeAdapter(SurfaceMaterial).validate_python(
    {"kind": "assembly", "backing": "rigid", "layers": SAME_LAYERS}).model_dump(mode="json")
SAME_FIXED: dict[str, object] = {"kind": "fixed", "id": "same_rough", "label": "同層粗面成品（考卷自編）", "provenance": "measured",
                                 "source": "考卷自填", "scattering": ROUGH, "material": BUILT}
def test_a_same_layers_pick_then_back_to_the_wall_brings_back_the_wall_scattering(client: TestClient, tmp_path: Path) -> None:
    """逐塊審主線第五步 agy 5B-02：這一區是一套多層構造、散射 0.4；選一筆層一模一樣、散射 0.83 的成品（不再疊一層、散射換成
    0.83）。原牆自己的 0.4 要另回給設計設定記著，選料代號不記（那一塊就是原牆，不是選上去的）；改回原牆、原牆基準都放回 0.4
    （修前沒地方記，改回原牆永遠帶著 0.83）。"""
    entry = SAME_FIXED
    _library_with(tmp_path, entry)
    document = _cut_document()
    _zone(document)["material"] = deepcopy(BUILT)
    _zone(document)["scattering"] = OWN
    setting: dict[str, object] = {}
    status, picked = _post(client, document, "z1", choice="fixed", material_id=entry["id"])
    assert status == 200 and picked["material"] == BUILT and picked.get("scattering") == ROUGH, picked
    assert picked.get("mounted_wall_scattering") == OWN and picked.get("picked_entry") is None, picked
    _apply(document, setting, picked)
    saved = DesignSettings.model_validate({"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", **setting}}}})
    row = next(zone for zone in derive_baseline(Scheme.model_validate(document), settings=saved).zones
               if zone.wall == "x0" and zone.zone_id == "z1")
    assert row.baseline_scattering is not None and row.baseline_scattering.model_dump(mode="json") == OWN
    status, back = _post(client, document, "z1", choice="original", **setting)
    assert status == 200 and back["material"] == BUILT and back.get("scattering") == OWN, back
    assert "mounted_wall_scattering" not in back, back


def test_a_same_layers_pick_on_a_wall_without_its_own_scattering_goes_back_to_none(client: TestClient, tmp_path: Path) -> None:
    """第五步複審 H2：同上，但原牆自己沒帶散射（舊方案大多如此）。選的那一筆帶 0.83：改回原牆不帶散射、原牆基準也不帶、
    再選同一筆不是「一樣」（修前沒有紀錄，改回原牆帶著 0.83、重選回「當成不貼」、基準用 0.83）。"""
    entry = SAME_FIXED
    _library_with(tmp_path, entry)
    document = _cut_document()
    _zone(document)["material"] = deepcopy(BUILT)
    _zone(document).pop("scattering", None)
    setting: dict[str, object] = {}
    status, picked = _post(client, document, "z1", choice="fixed", material_id=entry["id"])
    assert status == 200 and picked.get("scattering") == ROUGH and picked.get("kept_wall") is True, picked
    _apply(document, setting, picked)
    saved = DesignSettings.model_validate({"scheme_id": "room109", "zones": {"x0": {"z1": {"mode": "fixed", **setting}}}})
    row = next(zone for zone in derive_baseline(Scheme.model_validate(document), settings=saved).zones
               if zone.wall == "x0" and zone.zone_id == "z1")
    assert row.baseline_scattering is None, row
    status, again = _post(client, document, "z1", choice="fixed", material_id=entry["id"], **setting)
    assert status == 200 and again["same_as_original"] is False and again.get("scattering") == ROUGH, again
    status, back = _post(client, document, "z1", choice="original", **setting)
    assert status == 200 and back["material"] == BUILT and "scattering" not in back, back
