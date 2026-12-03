"""Astra 補審第十一批 #1118 r1-1：薄板沒填板厚（``BoardLayer.thickness_m`` 選填，#1174 r1-1）時總深照 0 算，
有深度上限的區就把放不下的構造放行：面密度 7.5 kg/m² 的板＋50 mm 空腔、上限 55 mm，判「放得進」，實際做出來 62 mm。
修：量不出多深就不放（限制是硬的，同固定阻抗那一條）——有上限時，沒填板厚的薄板讓搜尋的固定材料候選不可用、
分區頁固定區標紅並請人補板厚；沒上限的區照舊（總深照寫下來的算，只拿來印）。填了板厚照板厚比。"""
from __future__ import annotations

import math
from typing import cast

from aosr.gradient.depth_fit import fixed_fit, unmeasured_boards
from aosr.gui.zone_limits import zone_limits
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
