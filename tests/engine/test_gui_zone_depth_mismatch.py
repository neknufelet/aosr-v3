"""固定區的選料紀錄失配時，照已存構造判深度；原牆、真選料與命令列各走原有入口。"""
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.gui.zone_limits import zone_limits
from aosr.materials import library
from tests.engine._construction_cases import construction
from tests.engine._surface_zone_cases import zone_document
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import _jobs
from tests.engine.test_gui_zone_limits import Doc, _ENTRY, _lines, _scheme, _zones


def _panel_trial() -> tuple[Doc, Doc]:
    document = zone_document() | {"scheme_id": "panel_trial"}
    cast(Doc, document["scene"]).update(room_m={"Lx": 6.1, "Ly": 4.4, "Lz": 2.9},
                                       low_frequency_axis=LowFrequencyAxis.SEARCH.value)
    entry = construction("rigid", id="reed_panel", label="蘆葦試片", layers=[
        {"kind": "fabric", "surface_mass_kg_m2": 0.23, "flow_resistance_pa_s_m": 175.0},
        {"kind": "air", "thickness_m": 0.081}])
    return document, entry


def _surface_trial(tmp_path: Path, material: Doc, *, prior: Doc | None, saved_numbers: bool = False,
                   prior_numbers: bool = False, registered: bool = False) -> tuple[Doc, Doc]:
    """同一固定區以分區或六個數字存檔，另一面留給搜尋。"""
    document, panel = _panel_trial()
    other_wall = {"kind": "assembly", "layers": panel["layers"], "backing": "air"}
    original = deepcopy(document) | {"scheme_id": "maple_source"}
    if prior is not None:
        _zones(original)["x0"][0]["material"] = prior
        if not prior_numbers:
            _zones(original)["ceiling"][0]["material"] = other_wall
        (tmp_path / "schemes").mkdir()
        source = _scheme(original)
        assert (source.scene.surface_zones_by_wall is None) == prior_numbers
        (tmp_path / "schemes" / "maple_source.json").write_text(source.model_dump_json())
    _zones(document)["x0"][0]["material"] = material
    if not saved_numbers:
        _zones(document)["ceiling"][0]["material"] = other_wall
    scheme = _scheme(document)
    assert (scheme.scene.surface_zones_by_wall is None) == saved_numbers
    if registered:
        item = _ENTRY.validate_python({"kind": "fixed", "id": "maple_face", "label": "楓面試片",
                                       "provenance": "model", "source": "本題自編", "material": material})
        (tmp_path / "materials.json").write_text(library.dump_user_library((item,)))
    design: Doc = {"scheme_id": scheme.scheme_id, "original_scheme_id": "maple_source" if prior is not None else None,
              "zones": {"x0": {"whole_wall": {"mode": "fixed", "max_depth_m": 0.05}},
                        "xL": {"whole_wall": {"mode": "search"}}}}
    return scheme.model_dump(mode="json"), design


def _with_record(design: Doc) -> Doc:
    result = deepcopy(design)
    zones = cast(dict[str, dict[str, Doc]], result["zones"])
    zones["x0"]["whole_wall"]["picked_entry"] = "old_maple"
    return result


def _limits(tmp_path: Path, document: Doc, design: Doc) -> Doc:
    return zone_limits(document, design, depth_targets=_jobs(tmp_path, FakeLauncher()).depth_targets)


def test_capped_bare_assembly_requires_readable_catalog(tmp_path: Path) -> None:
    face: Doc = {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.077}], "backing": "rigid"}
    document, design = _surface_trial(tmp_path, face, prior=None)
    (tmp_path / "materials.json").write_text("{")
    refusal, = cast(list[str], _limits(tmp_path, document, design)["refusals"])
    assert "材料" in refusal and "讀不進來" in refusal


def test_record_cannot_exempt_mounted_layers(tmp_path: Path) -> None:
    face: Doc = {"kind": "mounted_on_wall", "layers": [{"kind": "air", "thickness_m": 0.081}],
            "wall": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.117}], "backing": "rigid"}}
    document, design = _surface_trial(tmp_path, face, prior=face)
    old = _limits(tmp_path, document, design)
    recorded = _limits(tmp_path, document, _with_record(design))
    assert recorded["refusals"] == old["refusals"]
    refusal, = cast(list[str], old["refusals"])
    assert "貼上去總深 0.081 公尺，超過深度上限 0.05 公尺" in refusal


def test_record_cannot_exempt_registered_impedance(tmp_path: Path) -> None:
    face: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 2137.0}
    document, design = _surface_trial(tmp_path, face, prior=face, registered=True)
    old = _limits(tmp_path, document, design)
    recorded = _limits(tmp_path, document, _with_record(design))
    assert recorded["refusals"] == old["refusals"]
    refusal, = cast(list[str], old["refusals"])
    assert "楓面試片：不可用" in refusal and "有深度上限的區不能用" in refusal


@pytest.mark.parametrize("saved_numbers", [False, True], ids=["zoned", "six"])
@pytest.mark.parametrize("prior_numbers", [False, True], ids=["original_zoned", "original_six"])
def test_record_keeps_original_impedance(tmp_path: Path, saved_numbers: bool, prior_numbers: bool) -> None:
    face: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 2413.0}
    document, design = _surface_trial(tmp_path, face, prior=face, saved_numbers=saved_numbers, prior_numbers=prior_numbers)
    assert _limits(tmp_path, document, design)["refusals"] == []
    assert _limits(tmp_path, document, _with_record(design))["refusals"] == []


def test_changed_six_number_impedance_requires_reselection(tmp_path: Path) -> None:
    face: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 2413.0}
    prior = face | {"impedance_pa_s_m": 2413.0000001}
    document, design = _surface_trial(tmp_path, face, prior=prior, saved_numbers=True, prior_numbers=True)
    refusal, = cast(list[str], _limits(tmp_path, document, _with_record(design))["refusals"])
    assert "固定阻抗" in refusal and "重選一筆材料" in refusal


@pytest.mark.parametrize(("prior_same", "depth", "words", "level"), [
    (True, 0.081, "", None), (False, 0.081, "總深 0.081 公尺，超過", "red"),
    (False, 0.037, "總深 0.037 公尺，放得進", "note"),
], ids=["original", "deep", "fits"])
def test_recorded_measured_table_uses_backing_depth(tmp_path: Path, prior_same: bool, depth: float,
                                                   words: str, level: str | None) -> None:
    face: Doc = {"kind": "measured_impedance", "source_and_conditions": "自編正入射試片",
            "points": [{"frequency_hz": f, "real_pa_s_m": 1627.0 + f, "imag_pa_s_m": -173.0} for f in (71.0, 137.0)],
            "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": depth}], "backing": "air"}}
    document, design = _surface_trial(tmp_path, face, prior=face if prior_same else None)
    result = _limits(tmp_path, document, _with_record(design))
    assert result["red"] == int(level == "red")
    if level is not None:
        assert any(line["level"] == level and words in line["text"] for line in _lines(result, "x0", "whole_wall"))
