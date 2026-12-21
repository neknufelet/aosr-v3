"""#2026 第三棒斜牆分區的示範房：考卷與給老闆看的預覽共用同一份（房間、材料、做法都是考卷自編，不是任何真實房間）。

前牆兩個角各切 0.9 公尺（畫面上 B 右前斜牆、F 左前斜牆），前牆兩支代表書架喇叭放腳架（同 #2025 示範房）；六面都是開新
房間的預設「一般硬牆面」。左右牆的散射各自不同、都不是產品預設 0.1：斜牆分區沒自帶散射時照那一側側牆，畫面要講側牆那個數。

``front`` 可換成四面裡任一面當前牆（喇叭、座位跟著轉），考四個朝向；``ends`` 選切前面兩角或後面兩角。
``python -m tests.engine._corner_zoning_2026_room <資料夾>`` 把示範方案、設計設定與材料庫寫進那個資料夾（預覽伺服器的 ``--data-dir``）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal, cast

from aosr.geometry.plan_walls import PlanFrame
from aosr.geometry.shoebox import Room
from aosr.gui.zone_edit import CutBox
from aosr.materials.library import dump_user_library
from aosr.physics.report_plan import RoomPlan, corner_widths
from aosr.reporting.scheme import Scheme
from tests.engine import _zone_03_polish_room as polish

ZONED = "demo-corner-zoned"
WHOLE = "demo-corner-whole"
TREATED = "demo-corner-treated"
CHAMFER_M = 0.9
# 左右牆、其他四面的散射（考卷自編）：左右兩面不同，也都不是產品預設 0.1。
LEFT_SCATTERING, RIGHT_SCATTERING, OTHER_SCATTERING = 0.35, 0.55, 0.2
Front = Literal["x0", "xL", "y0", "yL"]
Ends = Literal["front", "back"]
# 下面貼 VPR 那種、上面貼棉那種的水平切（u 是整面寬、v 從地面量起）；垂直切另給一個框。
LOW_BOX = CutBox(id="z1", u_m=(0.0, 1.2727922061357855), v_m=(0.0, 1.2))
SIDE_BOX = CutBox(id="z1", u_m=(0.0, 0.6), v_m=(0.0, 2.8))


def _turned(point: tuple[float, float], base: Room, front: Front, room: Room) -> tuple[float, float]:
    """示範房（前牆 x0）上的一點換到前牆是 ``front`` 的房間：同一個「離前牆多深、離左牆多寬」。"""
    depth, width = PlanFrame("x0", base).to_plan(point)
    x, y = PlanFrame(front, room).to_room((depth, width))
    return round(x, 6), round(y, 6)


def document(front: Front = "x0", ends: Ends = "front", scheme_id: str = WHOLE) -> dict[str, object]:
    """還沒在 03 動過的切角房：``ends`` 那兩角各切 :data:`CHAMFER_M`，斜牆跟著側牆（沒有 corner_materials）。"""
    doc = polish._base()
    doc["scheme_id"] = scheme_id
    scene = cast(dict[str, object], doc["scene"])
    base_room = Room(**cast(dict[str, float], scene["room_m"]))
    room = base_room if front[0] == "x" else Room(base_room.Ly, base_room.Lx, base_room.Lz)
    scene["room_m"] = {"Lx": room.Lx, "Ly": room.Ly, "Lz": room.Lz}
    cut = {"along_end_m": CHAMFER_M, "along_side_m": CHAMFER_M}
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan = cast(dict[str, object], scene["plan"])
    plan["front_wall"] = front
    for end in ("front", "back"):
        plan[f"{end}_left"] = cut if end == ends else none
        plan[f"{end}_right"] = cut if end == ends else none
    speakers = cast(dict[str, dict[str, float]], doc["speakers"])
    for point in speakers.values():
        point["x"], point["y"] = _turned((point["x"], point["y"]), base_room, front, room)
    receivers = cast(dict[str, list[dict[str, object]]], doc["receiver_set"])
    for item in receivers["points"]:
        x, y, z = cast(list[float], item["position_m"])
        item["position_m"] = [*_turned((x, y), base_room, front, room), z]
    frame = PlanFrame(front, room)
    left, right = frame.box_wall("left"), frame.box_wall("right")
    scene["scattering_by_wall"] = {wall: LEFT_SCATTERING if wall == left else RIGHT_SCATTERING if wall == right else OTHER_SCATTERING
                                   for wall in ("x0", "xL", "y0", "yL", "floor", "ceiling")}
    return cast(dict[str, object], json.loads(Scheme.model_validate(doc).model_dump_json()))


def _cells(box: CutBox, width: float, height: float) -> list[tuple[str, tuple[float, float], tuple[float, float]]]:
    """``box`` 貼著斜牆左下角時切出來的兩區（同 03 頁「切區」那一支的結果：畫的那一框加一塊自動補滿的 auto1）。"""
    (u0, u1), (v0, v1) = box.u_m, box.v_m
    assert u0 == 0.0 and v0 == 0.0, box
    rest = ((0.0, width), (v1, height)) if u1 >= width - 1e-9 else ((u1, width), (0.0, height))
    return [(box.id, (0.0, width if u1 >= width - 1e-9 else u1), (0.0, v1)), ("auto1", *rest)]


def zoned_document(front: Front = "x0", ends: Ends = "front", box: CutBox = LOW_BOX,
                   scheme_id: str = ZONED) -> dict[str, object]:
    """``ends`` 那兩角各切 ``box`` 加自動補滿那一區（兩角座標一樣：第一棒 ``mirrored_corner_zones`` 從前牆或後牆那一端量，
    左右鏡射後 u 不變），每一區照那一側側牆的材料（03 頁第一次切沒動過的斜牆就是這樣）。不經 03 頁的切法，
    舊程式也建得出同一份方案。"""
    doc = document(front, ends, scheme_id)
    scene = cast(dict[str, object], doc["scene"])
    room = Room(**cast(dict[str, float], scene["room_m"]))
    frame = PlanFrame(front, room)
    walls = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])
    plan = cast(dict[str, object], scene["plan"])
    widths = corner_widths(RoomPlan.model_validate(plan), room)  # 兩角寬差在最後一位，各用各的
    plan["corner_zones"] = {
        corner: [{"area": "rectangle", "id": zone, "u_m": list(u), "v_m": list(v),
                  "material": walls[frame.box_wall(corner)][0]["material"]} for zone, u, v in _cells(box, widths[corner], room.Lz)]
        for corner in (f"{ends}_right", f"{ends}_left")}
    return cast(dict[str, object], json.loads(Scheme.model_validate(doc).model_dump_json()))


def wool(doc: dict[str, object]) -> dict[str, object]:
    """貼在原牆上的 5 公分玻璃棉（流阻考卷自編）。"""
    walls = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], doc["scene"])["surface_zones_by_wall"])
    return {"kind": "mounted_on_wall", "wall": walls["y0"][0]["material"], "layers": [
        {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"}]}


def treated_document(front: Front = "x0", ends: Ends = "front", scheme_id: str = ZONED) -> dict[str, object]:
    """兩角都切成上下兩區、下面那一區（z1）貼棉（04 結果頁與施工清單用的那一份）。"""
    doc = zoned_document(front, ends, scheme_id=scheme_id)
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], cast(dict[str, object], doc["scene"])["plan"])["corner_zones"])
    for side in ("left", "right"):
        zones[f"{ends}_{side}"][0]["material"] = wool(doc)
    return cast(dict[str, object], json.loads(Scheme.model_validate(doc).model_dump_json()))


def corner_design(ends: Ends = "front", scheme_id: str = ZONED) -> dict[str, object]:
    """兩角下面那一區照方案固定、上面那一區（auto1）交給搜尋、深度上限 15 公分（設計設定的 JSON）。"""
    zones = {f"{ends}_{side}": {"z1": {"mode": "fixed"}, "auto1": {"mode": "search", "max_depth_m": 0.15}}
             for side in ("left", "right")}
    return {"scheme_id": scheme_id, "zones": zones}


def write_demo(folder: Path) -> None:
    """預覽資料：沒動過斜牆的一份、斜牆已切好兩區的一份，加考卷自編的材料庫（同 #2025 示範房）。"""
    (folder / "schemes").mkdir(parents=True, exist_ok=True)
    for document_ in (document(), zoned_document()):
        name = cast(str, document_["scheme_id"])
        (folder / "schemes" / f"{name}.json").write_text(Scheme.model_validate(document_).model_dump_json(), encoding="utf-8")
    (folder / "materials.json").write_text(dump_user_library(polish.library_entries()), encoding="utf-8")


def write_preview(folder: Path) -> None:
    """給老闆看的預覽資料：:func:`write_demo` 那兩份，加 04 結果頁用的貼棉那一份與它的設計設定。"""
    from aosr.gui.zone_design import DesignSettings, write_design

    write_demo(folder)
    treated = Scheme.model_validate(treated_document(scheme_id=TREATED))
    (folder / "schemes" / f"{TREATED}.json").write_text(treated.model_dump_json(), encoding="utf-8")
    (folder / "designs").mkdir(exist_ok=True)
    write_design(folder, DesignSettings.model_validate(corner_design(scheme_id=TREATED)), treated)


if __name__ == "__main__":
    write_preview(Path(sys.argv[1]))
