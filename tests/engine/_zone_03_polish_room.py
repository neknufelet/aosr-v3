"""03 貼什麼修整（#2025）的示範房：考卷與給老闆看的預覽共用同一份（房間、材料、做法都是自己編的，不是任何真實房間）。

8 面：前、右、後、左四面牆＋後面兩個切角＋地板、天花；六面都是開新房間的預設「一般硬牆面」（型錄表面，空房原牆）。
前牆有兩支代表書架喇叭放腳架（箱體照代表值）。前牆左右兩塊與後牆一塊最佳化材料、背後換成「平滑混凝土（未上漆）」又設了最深
（舊網頁准選、現在下拉不再列的那一種）：三區、兩面牆同一句紅字，看合併後只講一次。左右牆各一塊直接貼著自編的實測表
（沒有選料紀錄，按「不貼」看不出原牆：兩區同一句說明，看合併）；天花一塊最佳化材料（背後是預設的一般硬牆面）。

``python -m tests.engine._zone_03_polish_room <資料夾>`` 把方案、設計設定與材料庫寫進那個資料夾（預覽伺服器的 ``--data-dir``）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter

from aosr.gui.input_setup import NEW_ROOM_SURFACE, default_speaker_setup, on_hard_walls
from aosr.gui.plan_corners import fill_corner_materials
from aosr.gui.zone_edit import CutBox, WallName, cut_wall
from aosr.materials.library import LibraryEntry, builtin_entries, dump_user_library, fixed_surface
from aosr.reporting.scheme import Scheme
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._zone_naming_room import ZONE_NAMING_LIBRARY

NAME = "demo-03-eight-faces"
ROOM = {"Lx": 5.6, "Ly": 4.0, "Lz": 2.8}
CHAMFER_M = 0.8
SPEAKER_Z_M = 1.12
# 每一面畫的框（u、v 公尺，軸向同方案的矩形分區）；其餘由切牆那一支補滿。
BOXES: dict[str, list[CutBox]] = {
    "x0": [CutBox(id="z1", u_m=(0.2, 1.5), v_m=(0.3, 2.3)), CutBox(id="z2", u_m=(2.5, 3.8), v_m=(0.3, 2.3))],
    "y0": [CutBox(id="z1", u_m=(1.2, 2.8), v_m=(0.6, 2.2))],
    "yL": [CutBox(id="z1", u_m=(1.2, 2.8), v_m=(0.6, 2.2))],
    "xL": [CutBox(id="z1", u_m=(1.0, 3.0), v_m=(0.3, 2.3))],
    "ceiling": [CutBox(id="z1", u_m=(1.3, 3.1), v_m=(0.9, 3.1))],
}
WOOLS = ["glass_wool_48k", "glass_wool_24k", "none"]
SEARCH: dict[str, object] = {"mode": "search", "allowed": WOOLS}
# 舊網頁准選的背後：型錄表面，只有吸音數字、不知道施工多厚；又設了最深，開跑前會擋。
CATALOG_BACKING = "concrete_smooth"
BACKED = (("x0", "z1"), ("x0", "z2"), ("xL", "z1"))
# 直接貼在左右牆那兩塊的自編實測表（考卷材料庫那一筆；不是任何真實產品）。
PASTED_TABLE = "demo109_measured_pet35_synthetic_b7"
PASTED = (("y0", "z1"), ("yL", "z1"))


def _base() -> dict[str, object]:
    template = json.loads((Path(__file__).resolve().parents[2] / "blueprint" / "scheme_reference_room_centred.json")
                          .read_text(encoding="utf-8"))
    document = on_hard_walls(Scheme.model_validate(template)).model_dump(mode="json")
    document["scheme_id"] = NAME
    scene = cast(dict[str, object], document["scene"])
    scene["room_m"] = dict(ROOM)
    corner = {"along_end_m": CHAMFER_M, "along_side_m": CHAMFER_M}
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    scene["plan"] = {"front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                     "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                     "front_left": none, "front_right": none, "back_left": corner, "back_right": corner}
    document["speakers"] = {"left": {"x": 0.9, "y": 1.1, "z": SPEAKER_Z_M}, "right": {"x": 0.9, "y": 2.9, "z": SPEAKER_Z_M}}
    document["speaker_setup"] = default_speaker_setup()
    receivers = cast(dict[str, list[dict[str, object]]], document["receiver_set"])
    for point in receivers["points"]:
        x, y, z = cast(list[float], point["position_m"])
        point["position_m"] = [round(x + 0.1, 3), round(y, 3), round(z - 1.2 + SPEAKER_Z_M, 3)]
    return document


def library_entries() -> tuple[LibraryEntry, ...]:
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    return adapter.validate_python([*ZONE_NAMING_LIBRARY, *SAMPLE_USER_ENTRIES])


def _catalog_material(entry_id: str) -> dict[str, object]:
    entry, = [item for item in (*builtin_entries(), *library_entries()) if item.id == entry_id]
    surface = fixed_surface(entry)
    assert surface is not None
    return cast(dict[str, object], surface.model_dump(mode="json"))


def polish_document() -> dict[str, object]:
    """示範房的方案：照 BOXES 切好每一面（補滿的區跟原牆同材料）；背後換過的三塊把換上的那一筆整塊放進方案（#1330 的存法），
    左右牆那兩塊直接貼自編實測表。"""
    document = _base()
    zones = cast(dict[str, dict[str, object]], document["scene"])["surface_zones_by_wall"]
    assert isinstance(zones, dict)
    for wall, boxes in BOXES.items():
        zones[wall] = cast(list[object], cut_wall(document, cast(WallName, wall), boxes)["zones"])
    for wall, key, entry_id in [*((wall, key, CATALOG_BACKING) for wall, key in BACKED), *((wall, key, PASTED_TABLE) for wall, key in PASTED)]:
        zone, = [item for item in cast(list[dict[str, object]], zones[wall]) if item.get("id") == key]
        zone["material"] = _catalog_material(entry_id)
    filled = fill_corner_materials(document)
    return cast(dict[str, object], json.loads(Scheme.model_validate(filled).model_dump_json()))


def polish_design() -> dict[str, object]:
    """示範房的做法：背後換型錄表面又設最深的三塊（同一句紅字）、天花那一塊交給最佳化；左右牆那兩塊沒另外指定。"""
    backed = {**SEARCH, "backing_entry": CATALOG_BACKING, "backing_wall": _catalog_material(NEW_ROOM_SURFACE), "max_depth_m": 0.15}
    zones: dict[str, dict[str, object]] = {"ceiling": {"z1": SEARCH}}
    for wall, key in BACKED:
        zones.setdefault(wall, {})[key] = backed
    return {"schema_version": "aosr.zone_design.v1", "scheme_id": NAME, "zones": zones}


def write_polish_room(folder: Path, *, design: bool = True, document: dict[str, object] | None = None) -> None:
    """方案（``document``，沒給就是 :func:`polish_document`）、設計設定（``design``）與考卷自編的材料庫寫進 ``folder``。"""
    scheme = Scheme.model_validate(document if document is not None else polish_document())
    (folder / "schemes").mkdir(parents=True, exist_ok=True)
    (folder / "schemes" / f"{NAME}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    if design:
        (folder / "designs").mkdir(exist_ok=True)
        (folder / "designs" / f"{NAME}.json").write_text(json.dumps(polish_design(), ensure_ascii=False), encoding="utf-8")
    (folder / "materials.json").write_text(dump_user_library(library_entries()), encoding="utf-8")


if __name__ == "__main__":
    write_polish_room(Path(sys.argv[1]))
