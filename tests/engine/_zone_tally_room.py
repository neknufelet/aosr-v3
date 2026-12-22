"""#2088 逐區分類考卷共用的合成房（尺寸、材料、做法都是考卷自編，不是任何真實房間）與手寫的正確答案。

主角是 8 面 34 區的切角房：5.6 × 4.0 × 2.8 公尺，前牆兩角各切 0.9 公尺；前牆兩側各一條 0.45 公尺寬的窄條（A-3、A-7），整條被
斜牆切掉、實際面積 0。其餘幾間從它變出來：六面鞋盒、四個斜牆、整面一區、門窗換料與地毯、看不出原牆。

答案是一區一行「標籤 牆/區代號 分類 門窗地毯」手寫的字，不呼叫產品那一支去算：兩頁都跟它比，兩區互換總數不變也會紅。
"""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter

from aosr.gui.plan_corners import fill_corner_materials
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.gui.zone_edit import CutBox, WallName, cut_wall
from aosr.materials.library import LibraryEntry, builtin_entries, dump_user_library, fixed_surface
from aosr.reporting.scheme import Scheme
from tests.engine import _corner_zoning_2026_room as corners
from tests.engine import _zone_03_polish_room as polish

Record = dict[str, object]
Tally = dict[str, dict[str, dict[str, str]]]
NAME = "tally-synthetic"
ORIGINAL = "tally-synthetic-bare"
NARROW_STRIPS = (("x0", "auto1"), ("x0", "auto3"))
BOXES: dict[str, list[CutBox]] = {
    "x0": [CutBox(id="z1", u_m=(0.45, 1.5), v_m=(0.0, 2.3)), CutBox(id="z2", u_m=(2.5, 3.55), v_m=(0.0, 2.3))],
    "xL": [CutBox(id="z1", u_m=(0.2, 1.2), v_m=(0.3, 1.1)), CutBox(id="z2", u_m=(1.4, 2.4), v_m=(0.3, 2.3)),
           CutBox(id="z3", u_m=(0.2, 1.2), v_m=(1.4, 2.2)), CutBox(id="door", u_m=(2.8, 3.7), v_m=(0.0, 2.1))],
    "y0": [CutBox(id="z1", u_m=(1.2, 2.8), v_m=(0.6, 2.2))],
    "yL": [CutBox(id="window", u_m=(1.2, 2.8), v_m=(0.6, 2.2))],
}
SEARCH: Record = {"mode": "search", "allowed": ["glass_wool_48k", "glass_wool_24k", "none"]}
KEEP: Record = {"mode": "keep_original"}
# 沒指原方案時看不出是原牆還是選上去的那一種裸構造（流阻自編），材料庫也收著同樣一筆。
BARE: Record = {"kind": "assembly", "backing": "rigid", "layers": [
    {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"}]}
BARE_ENTRY: Record = {"id": "tally_bare_wool", "label": "考卷自編的裸棉", "provenance": "model", "source": "考卷自己編的", "kind": "construction",
                      "layers": BARE["layers"], "backing": "rigid", "product": False, "placement": "wall"}

EIGHT_FACES = """
A-1 x0/z1 search
A-2 x0/z2 search
A-3 x0/auto1 keep
A-4 x0/auto4 search
A-5 x0/auto2 search
A-6 x0/auto5 search
A-7 x0/auto3 keep
B-1 front_right/auto1 search
C-1 yL/window opening 窗
C-2 yL/auto2 search
C-3 yL/auto4 keep
C-4 yL/auto3 keep
C-5 yL/auto1 keep
D-1 xL/z2 search
D-2 xL/z3 search
D-3 xL/door opening 門
D-4 xL/z1 search
D-5 xL/auto2 keep
D-6 xL/auto7 keep
D-7 xL/auto5 keep
D-8 xL/auto9 keep
D-9 xL/auto4 fixed
D-10 xL/auto8 keep
D-11 xL/auto3 keep
D-12 xL/auto6 keep
D-13 xL/auto1 keep
E-1 y0/z1 search
E-2 y0/auto3 search
E-3 y0/auto4 keep
E-4 y0/auto2 keep
E-5 y0/auto1 keep
F-1 front_left/auto1 search
G-1 floor/whole_wall keep
H-1 ceiling/whole_wall search
"""
# 同一間拿掉平面：沒有斜牆，字母往前遞補，其餘每一區照舊。
SHOEBOX = """
A-1 x0/z1 search
A-2 x0/z2 search
A-3 x0/auto1 keep
A-4 x0/auto4 search
A-5 x0/auto2 search
A-6 x0/auto5 search
A-7 x0/auto3 keep
B-1 yL/window opening 窗
B-2 yL/auto2 search
B-3 yL/auto4 keep
B-4 yL/auto3 keep
B-5 yL/auto1 keep
C-1 xL/z2 search
C-2 xL/z3 search
C-3 xL/door opening 門
C-4 xL/z1 search
C-5 xL/auto2 keep
C-6 xL/auto7 keep
C-7 xL/auto5 keep
C-8 xL/auto9 keep
C-9 xL/auto4 fixed
C-10 xL/auto8 keep
C-11 xL/auto3 keep
C-12 xL/auto6 keep
C-13 xL/auto1 keep
D-1 y0/z1 search
D-2 y0/auto3 search
D-3 y0/auto4 keep
D-4 y0/auto2 keep
D-5 y0/auto1 keep
E-1 floor/whole_wall keep
F-1 ceiling/whole_wall search
"""
# 每一面整面一區、四個斜牆：前面兩角切上下兩區（下面貼棉、上面交給程式），後面兩角沒切（右後照側牆那種硬牆，左後整面貼棉）。
FOUR_CORNERS = """
A-1 x0/whole_wall keep
B-1 front_right/z1 fixed
B-2 front_right/auto1 search
C-1 yL/whole_wall keep
D-1 back_right/whole_wall keep
E-1 xL/whole_wall search
F-1 back_left/whole_wall fixed
G-1 y0/whole_wall keep
H-1 front_left/z1 fixed
H-2 front_left/auto1 search
I-1 floor/whole_wall keep
J-1 ceiling/whole_wall keep
"""
WHOLE = """
A-1 x0/whole_wall search
B-1 yL/whole_wall fixed
C-1 xL/whole_wall keep
D-1 y0/whole_wall keep
E-1 floor/whole_wall keep
F-1 ceiling/whole_wall search
"""
# 門掛厚窗簾、窗改封實心木門（解鎖過）都是選上去的，算指定；天花那片沒動過的窗還是門窗；地毯算初始材質。
SWAPPED_OPENINGS = """
A-1 x0/z1 search
A-2 x0/auto1 keep
B-1 yL/window fixed 窗
B-2 yL/auto2 keep
B-3 yL/auto4 keep
B-4 yL/auto3 keep
B-5 yL/auto1 keep
C-1 xL/door fixed 門
C-2 xL/auto2 keep
C-3 xL/auto3 keep
C-4 xL/auto1 keep
D-1 y0/whole_wall fixed 
E-1 floor/whole_wall keep 地毯
F-1 ceiling/z1 opening 窗
F-2 ceiling/auto1 keep
F-3 ceiling/auto2 keep
F-4 ceiling/auto3 keep
F-5 ceiling/auto4 keep
"""
# 裸棉沒指原方案：看不出是原牆還是選上去的，標待確認；同一片交給程式或寫明不貼的，照寫的算。
UNKNOWN = """
A-1 x0/whole_wall search
B-1 yL/whole_wall unknown
C-1 xL/whole_wall unknown
D-1 y0/whole_wall keep
E-1 floor/whole_wall keep
F-1 ceiling/whole_wall keep
"""
# 指了一模一樣的原方案：那兩面看得出就是原牆。
KNOWN_ORIGINAL = UNKNOWN.replace("unknown", "keep")
FOLDED = """
A-1 x0/whole_wall keep
B-1 yL/whole_wall keep
C-1 xL/whole_wall keep
D-1 y0/whole_wall fixed
E-1 floor/whole_wall keep
F-1 ceiling/whole_wall search
"""
FOLDED_CHAMFERED = """
A-1 x0/whole_wall keep
B-1 front_right/whole_wall keep
C-1 yL/whole_wall keep
D-1 xL/whole_wall keep
E-1 y0/whole_wall fixed
F-1 front_left/whole_wall keep
G-1 floor/whole_wall keep
H-1 ceiling/whole_wall search
"""


def expected(text: str) -> Tally:
    """手寫的答案 → 產品那一格的形狀（牆 → 區 → 標籤、分類，門窗地毯才多一格）。"""
    found: Tally = {}
    for line in text.strip().splitlines():
        label, where, kind, *special = line.split()
        wall, key = where.split("/")
        found.setdefault(wall, {})[key] = {"label": label, "kind": kind} | ({"special": special[0]} if special else {})
    return found


def counts(tally: Tally) -> dict[str, int]:
    kinds = [item["kind"] for zones in tally.values() for item in zones.values()]
    return {kind: kinds.count(kind) for kind in ("search", "fixed", "keep", "opening", "unknown")}


@dataclass(frozen=True)
class Case:
    """一間考卷房：方案、設計設定、原本那一份（要指才有）、正確答案。"""

    document: Record
    zones: dict[str, dict[str, Record]]
    answer: str
    original: Record | None = None

    def named(self, name: str) -> Case:
        """同一間房換一個方案名字：好幾間要放進同一個資料夾時用。"""
        original = None if self.original is None else self.original | {"scheme_id": f"{name}-bare"}
        return Case(self.document | {"scheme_id": name}, self.zones, self.answer, original)

    @property
    def name(self) -> str:
        return cast(str, self.document["scheme_id"])

    @property
    def tally(self) -> Tally:
        return expected(self.answer)

    def design(self) -> Record:
        return {"scheme_id": self.name, "left_right_symmetry": "off", "zones": self.zones,
                **({} if self.original is None else {"original_scheme_id": self.original["scheme_id"]})}

    def write(self, folder: Path) -> None:
        """方案、設計設定、材料庫寫進資料夾；資料夾可以已經有別的東西。"""
        for part in ("schemes", "designs"):
            (folder / part).mkdir(parents=True, exist_ok=True)
        for document in (self.document, self.original):
            if document is not None:
                scheme = Scheme.model_validate(document)
                (folder / "schemes" / f"{scheme.scheme_id}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
        write_design(folder, DesignSettings.model_validate(self.design()), Scheme.model_validate(self.document))
        adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
        library = (*polish.library_entries(), *adapter.validate_python([BARE_ENTRY]))
        (folder / "materials.json").write_text(dump_user_library(library), encoding="utf-8")


@cache
def _surface(entry_id: str) -> str:
    entry, = [item for item in (*builtin_entries(), *polish.library_entries()) if item.id == entry_id]
    surface = fixed_surface(entry)
    assert surface is not None, entry_id
    return surface.model_dump_json()


def _walls(document: Record) -> dict[str, list[Record]]:
    return cast(dict[str, list[Record]], cast(Record, document["scene"])["surface_zones_by_wall"])


def _cut(document: Record, boxes: dict[str, list[CutBox]]) -> None:
    for wall, drawn in boxes.items():
        _walls(document)[wall] = cast(list[Record], cut_wall(document, cast(WallName, wall), drawn)["zones"])


def _put(document: Record, wall: str, key: str, entry_id: str) -> None:
    zone, = [item for item in _walls(document)[wall] if item.get("id", "whole_wall") == key]
    zone["material"] = json.loads(_surface(entry_id))


def _checked(document: Record) -> Record:
    return cast(Record, json.loads(Scheme.model_validate(document).model_dump_json()))


def _done(document: Record, name: str = NAME) -> Record:
    filled = cast(Record, fill_corner_materials(document)) if cast(Record, document["scene"]).get("plan") else document
    return _checked(filled | {"scheme_id": name})


def _without_plan(document: Record) -> Record:
    flat = deepcopy(document)
    cast(Record, flat["scene"]).pop("plan")
    return _done(flat)


def _eight_faces() -> Record:
    document = corners.document("x0", "front", NAME)
    plan = cast(Record, cast(Record, document["scene"])["plan"])
    # 斜牆交給程式挑：03 頁會把它存成蓋滿整面的一塊矩形（auto1）。
    zoned = cast(Record, cast(Record, corners.zoned_document()["scene"])["plan"])["corner_zones"]
    plan["corner_zones"] = {
        corner: [{"area": "rectangle", "id": "auto1", "u_m": [0.0, cast(list[float], cells[-1]["u_m"])[1]], "v_m": [0.0, polish.ROOM["Lz"]],
                  "material": cells[0]["material"]}]
        for corner, cells in cast(dict[str, list[Record]], zoned).items()}
    _cut(document, BOXES)
    _put(document, "xL", "door", "door_wood_solid")
    _put(document, "yL", "window", "glass_double_gap30")
    pasted, = [item for item in _walls(document)["xL"] if item["id"] == "auto4"]
    pasted["material"] = {"kind": "mounted_on_wall", "wall": pasted["material"], "layers": BARE["layers"]}
    return _done(document)


def _searched(keys: dict[str, tuple[str, ...]]) -> dict[str, dict[str, Record]]:
    return {wall: {key: SEARCH for key in names} for wall, names in keys.items()}


_BOXES_SEARCHED = {"x0": ("z1", "z2", "auto4", "auto2", "auto5"), "yL": ("auto2",), "xL": ("z2", "z3", "z1"), "y0": ("z1", "auto3"),
                   "ceiling": ("whole_wall",)}


def eight_faces() -> Case:
    zones = _searched(_BOXES_SEARCHED | {"front_right": ("auto1",), "front_left": ("auto1",)})
    # 「寫明不貼」與「沒寫」都要是初始材質：留一區寫明、其餘不寫。
    zones["xL"]["auto2"] = KEEP
    return Case(_eight_faces(), zones, EIGHT_FACES)


def shoebox() -> Case:
    zones = _searched(_BOXES_SEARCHED)
    document = deepcopy(_eight_faces())
    return Case(_without_plan(document), zones, SHOEBOX)


def four_corners() -> Case:
    document = corners.document("x0", "front", NAME)
    plan = cast(Record, cast(Record, document["scene"])["plan"])
    plan["back_left"] = plan["back_right"] = {"along_end_m": 0.6, "along_side_m": 0.6}
    plan["corner_zones"] = cast(Record, cast(Record, corners.treated_document()["scene"])["plan"])["corner_zones"]
    plan["corner_materials"] = {"back_left": {"material": corners.wool(document)}}
    return Case(_done(document), _searched({"front_right": ("auto1",), "front_left": ("auto1",), "xL": ("whole_wall",)}), FOUR_CORNERS)


def whole_walls() -> Case:
    document = _without_plan(corners.document("x0", "front", NAME))
    _walls(document)["yL"][0]["material"] = corners.wool(document)
    return Case(_done(document), _searched({"x0": ("whole_wall",), "ceiling": ("whole_wall",)}), WHOLE)


def swapped_openings() -> Case:
    document = _without_plan(corners.document("x0", "front", NAME))
    _cut(document, {"x0": [CutBox(id="z1", u_m=(0.0, 2.0), v_m=(0.0, 2.8))], "xL": [CutBox(id="door", u_m=(2.8, 3.7), v_m=(0.0, 2.1))],
                    "yL": BOXES["yL"], "ceiling": [CutBox(id="z1", u_m=(1.0, 2.0), v_m=(1.0, 2.0))]})
    for wall, key, entry_id in (("xL", "door", "curtain_heavy_cotton_draped"), ("yL", "window", "door_wood_solid"),
                                ("ceiling", "z1", "glass_single_3mm"), ("floor", "whole_wall", "carpet_on_concrete"),
                                ("y0", "whole_wall", polish.CATALOG_BACKING)):
        _put(document, wall, key, entry_id)
    glass, door = json.loads(_surface("glass_double_gap30")), json.loads(_surface("door_wood_solid"))
    zones: dict[str, dict[str, Record]] = {
        "x0": {"z1": SEARCH},
        "xL": {"door": {"mode": "fixed", "replaced_entry": "curtain_heavy_cotton_draped",
                        "opening": {"treatment": {"kind": "heavy_curtain"}, "kind": "door", "original": door}}},
        "yL": {"window": {"mode": "fixed", "replaced_entry": "door_wood_solid", "opening": {"kind": "window", "original": glass, "unlocked": True}}},
        "y0": {"whole_wall": {"mode": "fixed", "replaced_entry": polish.CATALOG_BACKING}},
    }
    return Case(_done(document), zones, SWAPPED_OPENINGS)


def unknown_original() -> Case:
    document = _without_plan(corners.document("x0", "front", NAME))
    for wall in ("x0", "yL", "xL", "y0"):
        _walls(document)[wall][0]["material"] = deepcopy(BARE)
    zones = _searched({"x0": ("whole_wall",)}) | {"y0": {"whole_wall": KEEP}}
    return Case(_done(document), zones, UNKNOWN)


def known_original() -> Case:
    case = unknown_original()
    return Case(case.document, case.zones, KNOWN_ORIGINAL, original=_done(case.document, ORIGINAL))


def folded_numbers(*, chamfered: bool) -> Case:
    """六面折成六個阻抗數字的舊方案（沒有分區清單、沒有材料），左牆跟指的原方案不同：看得出換過，算指定。"""
    document = corners.document("x0", "front", NAME)
    scene = cast(Record, document["scene"])
    del scene["surface_zones_by_wall"]
    if not chamfered:
        del scene["plan"]
    scene["impedance_pa_s_per_m_by_wall"] = {wall: 50000.0 for wall in ("floor", "ceiling", "x0", "xL", "y0", "yL")}
    before = deepcopy(document) | {"scheme_id": ORIGINAL}
    cast(Record, cast(Record, before["scene"])["impedance_pa_s_per_m_by_wall"])["y0"] = 9000.0
    return Case(_checked(document), _searched({"ceiling": ("whole_wall",)}), FOLDED_CHAMFERED if chamfered else FOLDED, original=_checked(before))


CASES = {"eight-faces": eight_faces, "shoebox": shoebox, "four-corners": four_corners, "whole-walls": whole_walls,
         "swapped-openings": swapped_openings, "unknown-original": unknown_original, "known-original": known_original}
