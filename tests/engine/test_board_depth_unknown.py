"""Astra 補審第十一批 #1118 r1-1：薄板沒填板厚（``BoardLayer.thickness_m`` 選填，#1174 r1-1）時總深照 0 算，
有深度上限的區就把放不下的構造放行：面密度 7.5 kg/m² 的板＋50 mm 空腔、上限 55 mm，判「放得進」，實際做出來 62 mm。
修：量不出多深就不放（限制是硬的，同固定阻抗那一條）——有上限時，沒填板厚的薄板讓搜尋的固定材料候選不可用、
分區頁固定區標紅並請人補板厚；沒上限的區照舊（總深照寫下來的算，只拿來印）。填了板厚照板厚比。"""
from __future__ import annotations

import math
from typing import cast

from aosr.gradient.depth_fit import fit_words, fixed_fit, unmeasured_boards
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import backing_problems, front_cap, zone_limits
from aosr.materials.construction_models import AirLayer, Assembly, BoardLayer
from tests.engine.test_gui_zone_limits import _cut, _design, _lines, _zones

CAP_M = 0.055  # Astra 重現的上限：55 mm


def _board_on_cavity(thickness_m: float | None) -> Assembly:
    """Astra 重現那一組：面密度 7.5 kg/m² 的薄板＋50 mm 空腔，剛背。"""
    return Assembly(backing="rigid", layers=(BoardLayer(surface_mass_kg_m2=7.5, resistance_pa_s_m=0.0, thickness_m=thickness_m),
                                             AirLayer(thickness_m=0.05)))


def test_a_board_without_thickness_is_not_usable_under_a_depth_cap() -> None:
    """抓沒填板厚當 0、50 mm 空腔放進 55 mm 上限：有上限就不可用、講是板厚沒填；填了照板厚比；沒上限照舊可用。"""
    unknown = fixed_fit("fixed:board", _board_on_cavity(None), CAP_M)
    assert (unknown.usable, unknown.reason) == (False, "fixed_board_thickness_unknown")
    assert unmeasured_boards(_board_on_cavity(None).layers) and not unmeasured_boards(_board_on_cavity(0.012).layers)
    thick = fixed_fit("fixed:board", _board_on_cavity(0.012), CAP_M)
    assert (thick.usable, thick.reason) == (False, "fixed_too_deep") and math.isclose(cast(float, thick.material_m), 0.062)
    assert fixed_fit("fixed:board", _board_on_cavity(0.004), CAP_M).usable
    free = fixed_fit("fixed:board", _board_on_cavity(None), math.inf)
    assert free.usable and free.material_m == 0.05


def test_the_zone_page_marks_a_mounted_board_without_thickness_red_under_a_cap() -> None:
    """抓分區頁固定區貼了沒填板厚的板照 0 算、說放得進：有上限標紅、請人補板厚；沒上限不管；填了板厚照板厚比。"""
    def page(thickness_m: float | None, **fields: object) -> list[dict[str, str]]:
        document = _cut(None)
        z1 = next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")
        layers = _board_on_cavity(thickness_m).model_dump(mode="json")["layers"]
        z1["material"] = {"kind": "mounted_on_wall", "layers": layers, "wall": z1["material"]}
        return _lines(zone_limits(document, _design(**fields).model_dump(mode="json")), "x0", "z1")

    unknown = page(None, wall_max_depth_m={"x0": CAP_M})
    assert [(line["code"], line["level"]) for line in unknown] == [("depth_unknown", "red")]
    assert "板厚" in unknown[0]["text"]
    assert page(None) == []
    assert page(0.004, wall_max_depth_m={"x0": CAP_M}) == []
    assert [line["code"] for line in page(0.012, wall_max_depth_m={"x0": CAP_M})] == ["depth_over"]


def test_the_run_and_report_sentence_names_the_missing_board_thickness() -> None:
    """審查補：命令列與報告那一句（``fit_words``）要講是板厚沒填，修前落到最後一支、印成「不貼：不加層」。"""
    words = fit_words(fixed_fit("fixed:board", _board_on_cavity(None), CAP_M), CAP_M)
    assert "板厚" in words and "不加層" not in words


def _backed_design(cap_m: float) -> DesignSettings:
    return DesignSettings.model_validate({"scheme_id": "room109", "wall_max_depth_m": {"x0": cap_m}, "zones": {"x0": {"z1": {
        "mode": "search", "backing_entry": "board_backing",
        "backing_wall": {"kind": "constant_impedance", "impedance_pa_s_m": 1646.4}}}}})


def test_a_backing_with_a_board_without_thickness_is_red_and_leaves_no_front_cap() -> None:
    """審查補（背後換過的區）：背後那一筆有薄板沒填板厚，修前照 0 扣，上限 100 mm、背後實際約 62 mm，前面還給 50 mm。
    現在前面的上限算不出來（不給搜尋一個多放的數字），標紅請人補板厚；填了板厚照板厚扣。"""
    design = _backed_design(0.1)
    unknown = _board_on_cavity(None)
    assert front_cap(design, "x0", "z1", unknown) is None
    lines = backing_problems(design, "x0", "z1", unknown, lambda code: code, lambda: [])
    assert [(line.code, line.level) for line in lines] == [("depth_unknown", "red")] and "板厚" in lines[0].text
    known = front_cap(design, "x0", "z1", _board_on_cavity(0.012))
    assert known is not None and math.isclose(known.value_m, 0.1 - 0.062)
    assert backing_problems(design, "x0", "z1", _board_on_cavity(0.012), lambda code: code, lambda: []) == []
