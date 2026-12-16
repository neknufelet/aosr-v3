"""門窗處置與 Phase 3 鎖考卷共用的自編房間（#1979）：左右對稱考卷那間假房間，前牆 ``a`` 那一塊放內建實心木門。"""
from __future__ import annotations

from copy import deepcopy
from typing import cast

from aosr.materials.library import builtin_entries, fixed_surface
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME, symmetry_document

Doc = dict[str, object]
DOOR, WINDOW, GYPSUM = "door_wood_solid", "glass_double_gap30", "gypsum_double_13mm_stud"
CURTAIN = "curtain_heavy_cotton_draped"
GLASS = "glass_single_3mm"
PANEL, OTHER_PANEL = "glass_wool_48k_50mm", "perforated_0p8mm_d10_gw24k_50mm"
WOOL = "glass_wool_48k"
# 不是材料庫任何一筆的整面阻抗：程式單看它認不出是牆還是門窗。
PLAIN: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 71500.0}


def surface(code: str) -> Doc:
    """材料庫那一筆整面的表面（JSON）。"""
    found = fixed_surface(next(entry for entry in builtin_entries() if entry.id == code))
    assert found is not None
    return cast(Doc, found.model_dump(mode="json"))


def mounted(code: str, wall: Doc) -> Doc:
    """材料庫那一筆多層構造貼在 ``wall`` 前面。"""
    return {"kind": "mounted_on_wall", "layers": surface(code)["layers"], "wall": deepcopy(wall)}


def front_zones(document: Doc) -> dict[str, Doc]:
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])["x0"]
    return {cast(str, zone["id"]): zone for zone in zones}


def room(material: Doc | None = None, *, scheme_id: str = NAME) -> Doc:
    """前牆 ``a`` 放 ``material``（沒給是實心木門），其餘是固定阻抗的牆。"""
    document = symmetry_document({"x0": FRONT_PAIR}, scheme_id=scheme_id)
    front_zones(document)["a"]["material"] = surface(DOOR) if material is None else deepcopy(material)
    return document


def design(a: Doc | None, **fields: object) -> Doc:
    """前牆 ``b`` 那一塊牆交給搜尋（開跑至少要有一區），``a`` 那一塊照 ``a``；左右對稱關掉。"""
    zones: Doc = {"b": {"mode": "search"}}
    if a is not None:
        zones["a"] = a
    return {"schema_version": "aosr.zone_design.v1", "scheme_id": NAME, "left_right_symmetry": "off",
            "zones": {"x0": zones}, **fields}
