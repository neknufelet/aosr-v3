"""#1754：切角斜牆的散射係數三個缺口（只補考卷，不改產品）。

斜牆（切角）沒有人挑材質時，``plan_corners.fill_corner_materials`` 從它那一側的側牆推；側牆是整面一區時有兩條路：

- 背牆換過：拿設計設定記的換之前那一面（``backing_wall``）與它記的散射（``backing_scattering``）。
- 整面貼層：拆回貼層背後的原牆；原牆自己沒記散射、而貼上去那一筆帶散射時，明寫那一面牆填的數
  （``scattering_by_wall``），沒填才是產品預設值——避免沿用貼上去那一筆的散射。

這一檔守三件事：整面貼層那條路的牆面散射（缺口 5）、背牆換過而原牆本身有記散射那一型（缺口 6）、
四個角都要測而不是只測 front_left（缺口 7）。數字是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

from typing import cast

import pytest

from aosr.gui.plan_corners import effective_corner_scattering, fill_corner_materials
from aosr.gui.zone_design import DesignSettings
from aosr.materials.scattering import MaterialScattering
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.report_plan import CornerName, PlanCornerMaterial, RoomPlan
from aosr.reporting.scheme import Scene

# 房間座標下四個切角各自跟哪一面側牆走（front_wall＝x0）：左邊兩個角跟 y0、右邊兩個角跟 yL。
CORNERS: tuple[str, ...] = ("front_left", "front_right", "back_left", "back_right")
SIDE: dict[str, str] = {"front_left": "y0", "front_right": "yL", "back_left": "y0", "back_right": "yL"}
ROOM: dict[str, float] = {"Lx": 6.4, "Ly": 4.3, "Lz": 2.85}
# 兩面側牆各自的原牆與貼上去那一筆的散射，兩個角拿錯一面就看得出來。
WALL: dict[str, dict[str, object]] = {
    "y0": {"kind": "constant_impedance", "impedance_pa_s_m": 1700.0},
    "yL": {"kind": "constant_impedance", "impedance_pa_s_m": 2300.0},
}
PASTED_SCATTERING: dict[str, dict[str, object]] = {
    "y0": {"value": 0.83, "source": "考卷自填，不是真材料的數字"},
    "yL": {"value": 0.62, "source": "考卷自填，不是真材料的數字"},
}
WALL_SCATTERING: dict[str, float] = {"y0": 0.35, "yL": 0.42}
RECORDED_SCATTERING: dict[str, dict[str, object]] = {
    "y0": {"value": 0.37, "source": "考卷自填，不是真材料的數字"},
    "yL": {"value": 0.44, "source": "考卷自填，不是真材料的數字"},
}
# 換上去那一筆（新背牆）自己帶的散射：跟原牆記的那一份、跟牆面填的數都不一樣，兩個角拿錯一份就看得出來。
NEW_BACKING_SCATTERING: dict[str, dict[str, object]] = {
    "y0": {"value": 0.71, "source": "考卷自填，不是真材料的數字"},
    "yL": {"value": 0.58, "source": "考卷自填，不是真材料的數字"},
}
LAYERS: list[dict[str, object]] = [
    {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}]
SIDES: tuple[str, ...] = ("y0", "yL")
Doc = dict[str, object]


def _document(sides: dict[str, list[Doc]], wall_scattering: dict[str, float] | None = None) -> Doc:
    """四個角都切到的方案文件；``sides`` 是每一面側牆的分區清單（整面一區）。"""
    cut = {"along_end_m": 0.8, "along_side_m": 0.8}
    return {
        "scene": {
            "room_m": dict(ROOM),
            "sound_speed_m_s": 343.0,
            "density_kg_m3": 1.2,
            "plan": {
                "front_wall": "x0",
                "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                "front_left": dict(cut), "front_right": dict(cut),
                "back_left": dict(cut), "back_right": dict(cut),
            },
            "surface_zones_by_wall": {**{name: [_plain()] for name in ("x0", "xL", "floor", "ceiling")}, **sides},
            "scattering_by_wall": wall_scattering,
        }
    }


def _plain() -> Doc:
    """沒動過的整面一區（其餘四面牆補滿，方案才驗得起來）。"""
    return {"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 1700.0}}


def _pasted(side: str) -> Doc:
    """整面貼層那一區：貼上去那一筆帶自己的散射，原牆自己沒記。"""
    return {"area": "whole_wall",
            "material": {"kind": "mounted_on_wall", "layers": LAYERS, "wall": WALL[side]},
            "scattering": PASTED_SCATTERING[side]}


def _backed(side: str, new_scattering: dict[str, dict[str, object]] | None = None) -> Doc:
    """背牆換過那一區：現在放的是換上去的那一筆，原牆記在設計設定裡；``new_scattering`` 是換上去那一筆自己帶的散射。"""
    zone: Doc = {"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}}
    if new_scattering is not None:
        zone["scattering"] = new_scattering[side]
    return zone


def _settings(sides: dict[str, Doc]) -> DesignSettings:
    return DesignSettings.model_validate({"scheme_id": "room1754", "zones": sides})


def _filled(document: Doc, settings: DesignSettings | None) -> tuple[Doc, dict[str, PlanCornerMaterial]]:
    """補完斜牆材質後的文件，以及四個角各拿到的材質與散射。"""
    filled = cast(Doc, fill_corner_materials(document, settings=settings))
    plan = RoomPlan.model_validate(cast(Doc, cast(Doc, filled["scene"])["plan"]))
    return filled, {str(name): item for name, item in (plan.corner_materials or {}).items()}


def _engine_scattering(filled: Doc, corner: str) -> MaterialScattering | None:
    """引擎實際用到的那一面斜牆散射（``effective_corner_scattering``，同逐點報表與頻帶鏡像法）。"""
    scene = Scene.model_validate(cast(Doc, filled["scene"]))
    found = effective_corner_scattering(scene, cast(CornerName, corner), SIDE[corner])
    assert found is None or isinstance(found, MaterialScattering)
    return found


@pytest.mark.parametrize("corner", CORNERS)
def test_whole_wall_paste_takes_the_wall_scattering_not_the_pasted_one(corner: str) -> None:
    """缺口 5：整面貼層、原牆自己沒記散射而貼上去那一筆帶散射時，斜牆明寫那一面牆填的數，不是貼上去那一筆的。"""
    side = SIDE[corner]
    document = _document({name: [_pasted(name)] for name in SIDES}, WALL_SCATTERING)
    filled, corners = _filled(document, _settings({}))
    assert set(corners) == set(CORNERS), corners
    item = corners[corner]
    assert item.material.model_dump(mode="json") == WALL[side], item
    assert item.scattering is not None and item.scattering.value == WALL_SCATTERING[side], item
    assert item.scattering != MaterialScattering.model_validate(PASTED_SCATTERING[side])
    engine = _engine_scattering(filled, corner)
    assert engine is not None and engine.value == WALL_SCATTERING[side], engine


@pytest.mark.parametrize("corner", CORNERS)
def test_whole_wall_paste_without_a_wall_value_falls_back_to_the_default(corner: str) -> None:
    """缺口 5 的另一頭：那一面牆沒填散射時明寫產品預設值，同樣不是貼上去那一筆的。"""
    side = SIDE[corner]
    document = _document({name: [_pasted(name)] for name in SIDES})
    _, corners = _filled(document, _settings({}))
    item = corners[corner]
    assert item.material.model_dump(mode="json") == WALL[side], item
    assert item.scattering is not None and item.scattering.value == MATERIAL_SCATTERING_DEFAULT_S, item


@pytest.mark.parametrize("new_scattering", [None, NEW_BACKING_SCATTERING], ids=["新背牆不帶散射", "新背牆帶不同散射"])
@pytest.mark.parametrize("corner", CORNERS)
def test_backing_with_a_recorded_wall_scattering_keeps_it(
    corner: str, new_scattering: dict[str, dict[str, object]] | None,
) -> None:
    """缺口 6：背牆換過、設計設定記著原牆自己的散射時，斜牆拿記的那一份，不是換上去那一筆的、也不是牆面填的數。

    換上去那一筆（新背牆）自己帶散射也一樣：兩份散射同時存在時，原牆記錄優先。
    """
    side = SIDE[corner]
    document = _document({name: [_backed(name, new_scattering)] for name in SIDES}, WALL_SCATTERING)
    settings = _settings({
        name: {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k", "none"], "max_depth_m": 0.25,
                             "backing_entry": "back_plate", "backing_wall": WALL[name],
                             "backing_scattering": RECORDED_SCATTERING[name]}}
        for name in SIDES})
    filled, corners = _filled(document, settings)
    assert set(corners) == set(CORNERS), corners
    item = corners[corner]
    assert item.material.model_dump(mode="json") == WALL[side], item
    assert item.scattering is not None, item
    assert item.scattering.model_dump(mode="json") == RECORDED_SCATTERING[side], item
    engine = _engine_scattering(filled, corner)
    assert engine is not None and engine.model_dump(mode="json") == RECORDED_SCATTERING[side], engine
