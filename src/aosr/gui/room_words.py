"""一間房給人看的一句（#1134）：尺寸、哪幾面貼了吸音材料。首頁與結果頁共用，只排字、不改存檔。

「貼了吸音材料」：貼在原牆上的構造、實測表、含板與空腔以外的層的多層構造（吸音棉、布、微穿孔板、開縫板…）；
固定阻抗與只有板＋空腔的多層構造（例如 109 的天花薄板＋空腔）當原本的面。
"""
from __future__ import annotations

from typing import Final

from aosr.geometry.plan_walls import CORNERS
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.gui.zone_areas import zone_areas, zone_has_area
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.materials.construction_models import AirLayer, Assembly, BoardLayer, MeasuredImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.library import catalog_stand_in
from aosr.physics.report_surfaces import RectangleZone
from aosr.geometry.zone_fill import wall_size_m
from aosr.reporting.scheme import Scheme

FOUR_WALLS: Final = ("x0", "xL", "y0", "yL")


def treated(material: SurfaceMaterial) -> bool:
    """這一塊是不是「貼了吸音材料」：貼在原牆上、實測表、含板與空腔以外的層的多層構造。
    型錄表面（混凝土地板、磚牆那類，實測表的樣子、底構造只是 1 mm 空氣層）是原本的面，不算（逐塊審主線第五步 Astra 5b 5-22）。"""
    if isinstance(material, MountedOnWall):
        return True
    if isinstance(material, MeasuredImpedance):
        return not catalog_stand_in(material)
    return isinstance(material, Assembly) and any(not isinstance(layer, BoardLayer | AirLayer)
                                                  for layer in material.layers)


def _metres(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def size_words(scheme: Scheme) -> str:
    room = scheme.scene.room_m
    return f"長 {_metres(room.Lx)}、寬 {_metres(room.Ly)}、高 {_metres(room.Lz)} 公尺"


def treated_zones(scheme: Scheme) -> dict[str, list[tuple[tuple[float, float], SurfaceMaterial]]]:
    """每一面有貼東西的區（沿牆的 u 範圍與材料）；整面的 u 是整面寬。整塊被非長方形房間的平面裁掉的區不算
    （Astra 補審第九批 #1140 r2-N1）。"""
    room = scheme.scene.room_m
    areas = zone_areas(scheme)
    found: dict[str, list[tuple[tuple[float, float], SurfaceMaterial]]] = {}
    for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items():
        width = wall_size_m(room, wall)[0]
        for zone in zones:
            key = zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY
            if treated(zone.material) and zone_has_area(areas, wall, key):
                span = zone.u_m if isinstance(zone, RectangleZone) else (0.0, width)
                found.setdefault(wall, []).append((span, zone.material))
    return found


def treated_words(scheme: Scheme) -> str:
    """一句話：哪幾面有貼東西（前牆 2 塊、後牆整面…）；都沒有就說原樣。"""
    names = wall_words(scheme)
    zones = treated_zones(scheme)
    every = scheme.scene.surface_zones_by_wall or {}
    parts = []
    for wall in (*FOUR_WALLS, "ceiling", "floor"):
        items = zones.get(wall, [])
        if items:
            whole = len(items) == 1 and len(every.get(wall, ())) == 1
            parts.append(f"{names[wall]}{'整面' if whole else f' {len(items)} 塊'}")
    # 非長方形房間斜牆自己給的材料也算，排在六面後面（同 reference_only.scheme_walls；逐塊審主線第五步 Astra 5b 5-22：
    # 修前只看六面，只在斜牆貼了材料時說「牆面都是原樣」）。
    plan = scheme.scene.plan
    own = {str(name): item for name, item in ((plan.corner_materials if plan is not None else None) or {}).items()}
    # 斜牆分區（#2026 第三棒）照六面的寫法：一區蓋滿整面說「整面」，否則說幾塊。
    zoned = {str(name): cells for name, cells in ((plan.corner_zones if plan is not None else None) or {}).items()}
    for corner in CORNERS:
        cells = zoned.get(corner, ())
        hits = [cell for cell in cells if treated(cell.material)]
        if hits:
            parts.append(f"{CORNER_WORDS[corner]}{'整面' if len(cells) == 1 else f' {len(hits)} 塊'}")
        elif corner in own and treated(own[corner].material):
            parts.append(f"{CORNER_WORDS[corner]}整面")
    words = "貼了吸音材料：" + "、".join(parts) if parts else "牆面都是原樣，沒貼吸音材料"
    return words if zone_areas(scheme).known else f"{words}（面積算不出來）"
