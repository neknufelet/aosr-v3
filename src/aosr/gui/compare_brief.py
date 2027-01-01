"""比較頁「改了哪裡」的簡要版（#2263，老闆「有沒有簡要訊息和精緻訊息」）：一面牆、一區、一個點各一句白話。

差在哪裡不另算：照 ``compare_view.scheme_differences`` 那一份，每一條改動的路徑都要落在某一句的 ``paths`` 裡（考卷守），
寫不成白話的照「項目：A → B」列出，不漏。完整物理參數在頁面的「展開技術細節」與匯出，這裡只收位成公分給人看。
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Final, TypeAlias

from aosr.gui.compare_plan import CORNER_PREFIX, CORNER_ZONE_PREFIX
from aosr.gui.compare_view import _MATERIAL_PATH_PREFIX, _ZONE_SCATTERING_PREFIX, SchemeChange, scheme_differences
from aosr.gui.labels import WALLS
from aosr.gui.material_names import _cm, _porous_name, impedance_words, material_name, registered_entry
from aosr.gui.problem_text import kind_word
from aosr.gui.result_view import ViewModel
from aosr.gui.wall_words import CORNER_WORDS, corner_zone_words, wall_words
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, ConstantImpedance, Layer, MountedOnWall, PorousLayer, SurfaceMaterial)
from aosr.materials.library import LibraryEntry
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme

FINE_PRINT: Final = "（只差細部參數，看技術細節）"
LONG_TEXT: Final = 60
ARROW: Final = " → "
_POROUS_CLASS: Final = {"fibrous": "纖維棉", "foam": "泡棉"}
_COORDINATE: Final = re.compile(r"(?P<name>.+) (?P<axis>[xyz]) 座標")
_NUMBER: Final = re.compile(r"(?P<value>-?[0-9]+(?:\.[0-9]+)?)(?P<unit> \S+?)?(?:（微小差異）)?")
_FACE_ORDER: Final = ("x0", "xL", "y0", "yL", "ceiling", "floor", *CORNER_WORDS)

Material: TypeAlias = SurfaceMaterial | float  # 舊方案六面只給一個固定阻抗數字
Cells: TypeAlias = dict[str, tuple[Material, RectangleZone | None]]  # 區代號（整面一區是空字串）→ 材料與那一塊


class BriefChange(ViewModel):
    """一句話與它蓋掉哪幾條改動（``SchemeChange.path``）。

    後面幾格給對照表用：``a``、``b`` 是同一句拆成的兩欄（拆不成兩欄是空的，頁面照 ``text`` 印）；``place``、``zone``
    是哪一面牆、哪一區，改法一樣的幾區併成一列時靠它寫「後牆 a、c」；``u_text``、``v_text`` 是那一區在牆上的水平與
    高低範圍（公尺，兩份不同就寫成「A 的 → B 的」）。"""

    label: str
    text: str
    paths: tuple[str, ...]
    a: str = ""
    b: str = ""
    place: str = ""
    zone: str = ""
    u_text: str = ""
    v_text: str = ""


def _layer(layer: Layer, library: Sequence[LibraryEntry]) -> str:
    if isinstance(layer, PorousLayer):
        return f"{_porous_name(layer, library) or _POROUS_CLASS[layer.material_class]} {_cm(layer.thickness_m)}"
    if isinstance(layer, AirLayer):
        return f"空腔 {_cm(layer.thickness_m)}"
    if isinstance(layer, BoardLayer) and layer.thickness_m is not None:
        return f"{kind_word(layer.kind)} {float(f'{layer.thickness_m * 1000:.1f}'):g} 公釐"
    return kind_word(layer.kind)


def _plain_wool(material: SurfaceMaterial, entry: LibraryEntry, library: Sequence[LibraryEntry]) -> bool:
    """內建那幾筆「幾號棉、幾 mm 貼牆」：名字就是棉名加厚度，照公分寫，同一句兩邊才不會一邊 mm、一邊公分。"""
    return (entry.kind == "fixed" and entry.provenance == "literature" and isinstance(material, MountedOnWall)
            and all(isinstance(layer, AirLayer) or (isinstance(layer, PorousLayer) and _porous_name(layer, library) is not None)
                    for layer in material.layers))


def material_words(material: Material, library: Sequence[LibraryEntry]) -> str:
    """一種材料的短句：材料庫有的用它的名字，沒有的寫種類與公分，最後講離牆多遠。"""
    if isinstance(material, float):
        return impedance_words(material)
    entry = registered_entry(material, library)
    if entry is not None and not _plain_wool(material, entry, library):
        return entry.label
    if not isinstance(material, MountedOnWall | Assembly):
        return material_name(material, library).text
    *front, last = material.layers
    gap = f"離牆 {_cm(last.thickness_m)}" if front and isinstance(last, AirLayer) else ""
    layers = front if gap else material.layers
    return f"{'＋'.join(_layer(layer, library) for layer in layers)}，{gap or '直接貼牆'}"


def _sides(text: str) -> dict[str, str]:
    """「原本 → 後來」拆成兩欄；一句裡不只一個箭頭（材料換了、大小也改）就不拆，照整句印。"""
    left, arrow, right = text.partition(ARROW)
    return {"a": left, "b": right} if arrow and ARROW not in right else {}


def _span(a: RectangleZone | None, b: RectangleZone | None, axis: str) -> str:
    """一區在牆上的範圍；兩份一樣只寫一次。"""
    texts = ["–".join(f"{value:.3f}".rstrip("0").rstrip(".") for value in (zone.u_m if axis == "u" else zone.v_m))
             for zone in (a, b) if zone is not None]
    return ARROW.join(dict.fromkeys(texts))


def _same(left: Material, right: Material) -> bool:
    """同一種材料；六面只給數字的跟固定阻抗材料比那個數字。"""
    values = [item.impedance_pa_s_m if isinstance(item, ConstantImpedance) else item for item in (left, right)]
    return values[0] == values[1]


def _is_original(material: Material, other: Material) -> bool:
    """這一邊沒貼東西、另一邊貼在同一面牆上：這一邊就是原牆。"""
    return not isinstance(material, MountedOnWall) and isinstance(other, MountedOnWall) and _same(material, other.wall)


def _swap_text(a: Material, b: Material, library: Sequence[LibraryEntry]) -> str:
    left, right = ("原牆" if _is_original(one, other) else material_words(one, library) for one, other in ((a, b), (b, a)))
    backing = "（背後的牆也換了）" if (isinstance(a, MountedOnWall) and isinstance(b, MountedOnWall)
                                    and not _same(a.wall, b.wall)) else ""
    return f"{left} → {right}{backing or (FINE_PRINT if left == right else '')}"


def _size(zone: RectangleZone) -> str:
    return " × ".join(f"{end - start:.2f}".rstrip("0").rstrip(".") for start, end in (zone.u_m, zone.v_m)) + " 公尺"


def _faces(scheme: Scheme) -> dict[str, Cells]:
    """每一面牆、每一面斜牆各有哪幾區；六面只給阻抗的舊方案一面一區。"""
    scene, plan = scheme.scene, scheme.scene.plan
    faces: dict[str, Cells] = {}
    for zoned in (scene.surface_zones_by_wall, plan.corner_zones if plan is not None else None):
        for face, zones in (zoned or {}).items():
            faces[str(face)] = {zone.id if isinstance(zone, RectangleZone) else "":
                                (zone.material, zone if isinstance(zone, RectangleZone) else None) for zone in zones}
    for corner, item in ((plan.corner_materials if plan is not None else None) or {}).items():
        faces[str(corner)] = {"": (item.material, None)}
    if scene.surface_zones_by_wall is None:
        faces |= {wall: {"": (value, None)} for wall, value in (scene.impedance_pa_s_per_m_by_wall or {}).items()}
    return faces


def _paths(face: str, zone: str) -> tuple[str, str]:
    """（材料那一條、散射那一條）在改動清單裡的路徑。"""
    if face not in CORNER_WORDS:
        key = f"{face}.{zone}" if zone else face
        return f"{_MATERIAL_PATH_PREFIX}{key}", f"{_ZONE_SCATTERING_PREFIX}{key}"
    if zone:
        return f"{CORNER_ZONE_PREFIX}{face}.{zone}", f"{CORNER_ZONE_PREFIX}{face}.{zone}.scattering"
    return f"{CORNER_PREFIX}{face}.material", f"{CORNER_PREFIX}{face}.scattering"


def _zone_text(a: tuple[Material, RectangleZone | None] | None, b: tuple[Material, RectangleZone | None] | None,
               absent: str, library: Sequence[LibraryEntry]) -> str:
    """同一區兩邊各貼什麼；只有一邊有這一區時，另一邊照 ``absent`` 說。"""
    if a is None or b is None:
        left, right = (absent if cell is None else material_words(cell[0], library) for cell in (a, b))
        return f"{left} → {right}"
    moved = a[1] is not None and b[1] is not None and (a[1].u_m, a[1].v_m) != (b[1].u_m, b[1].v_m)
    where = ""
    if moved and a[1] is not None and b[1] is not None:
        left, right = _size(a[1]), _size(b[1])
        where = "位置挪了" if left == right else f"大小 {left} → {right}"
    if _same(a[0], b[0]):
        return f"材料沒換，{where}" if where else "材料沒換"
    return _swap_text(a[0], b[0], library) + (f"；{where}" if where else "")


def _resplit(face: str, name: str, a: Cells, b: Cells, library: Sequence[LibraryEntry]) -> list[BriefChange]:
    """一邊整面一區、一邊切成幾區：先說切成幾區，再逐區說換了什麼；沒換材料的區併在第一句。"""
    whole, zones = (a, b) if "" in a else (b, a)
    base, quiet, lines = whole[""][0], [], []
    for zone, (material, _) in zones.items():
        if _same(material, base):
            quiet.append(zone)
            continue
        pair = (base, material) if whole is a else (material, base)
        text = _swap_text(*pair, library)
        lines.append(BriefChange(label=_name(face, name, zone), text=text, paths=_paths(face, zone), **_sides(text),
                                 **_where(face, name, zone), **_spans(None, zones[zone][1])))
    count = f"分成 {len(zones)} 區"
    text = f"整面一區 → {count}" if whole is a else f"{count} → 整面一區"
    kept = f"（{'、'.join(quiet)} 沒換材料）" if quiet else ""
    covered = tuple(path for zone in ("", *quiet) for path in _paths(face, zone))
    return [BriefChange(label=name, text=text + kept, paths=covered, place=name, **_sides(text + kept)), *lines]


def _name(face: str, name: str, zone: str) -> str:
    return name if not zone else corner_zone_words(face, zone) if face in CORNER_WORDS else f"{name} {zone}"


def _where(face: str, name: str, zone: str) -> dict[str, str]:
    """併列用的牆名與區代號；斜牆的區名自己是一句，不拆。"""
    return {"place": _name(face, name, zone)} if face in CORNER_WORDS else {"place": name, "zone": zone}


def _spans(a: RectangleZone | None, b: RectangleZone | None) -> dict[str, str]:
    return {"u_text": _span(a, b, "u"), "v_text": _span(a, b, "v")}


def _surface_lines(a: Scheme, b: Scheme, changed: Mapping[str, SchemeChange], walls: Mapping[str, str],
                   library: Sequence[LibraryEntry]) -> list[BriefChange]:
    left, right = _faces(a), _faces(b)
    found: list[BriefChange] = []
    for face in (*_FACE_ORDER, *sorted((left.keys() | right.keys()) - set(_FACE_ORDER))):
        cells_a, cells_b = left.get(face, {}), right.get(face, {})
        name = CORNER_WORDS.get(face) or walls.get(face, face)
        if cells_a and cells_b and ("" in cells_a) != ("" in cells_b):
            found.extend(_resplit(face, name, cells_a, cells_b, library))
            continue
        absent = "跟側牆一樣" if face in CORNER_WORDS and not (cells_a and cells_b) else "沒有這一區"
        for zone in dict.fromkeys((*cells_a, *cells_b)):
            paths = _paths(face, zone)
            text = _zone_text(cells_a.get(zone), cells_b.get(zone), absent, library)
            scattering = ("" if paths[1] not in changed else "，散射改了" if text == "材料沒換" else "；散射也改了")
            left_zone, right_zone = (cells.get(zone, (None, None))[1] for cells in (cells_a, cells_b))
            found.append(BriefChange(label=_name(face, name, zone), text=text + scattering, paths=paths,
                                     **_sides(text + scattering), **_where(face, name, zone),
                                     **_spans(left_zone, right_zone)))
    kept = (item.model_copy(update={"paths": tuple(path for path in item.paths if path in changed)}) for item in found)
    return [item for item in kept if item.paths]


def _pair_text(a_text: str, b_text: str) -> str:
    """兩個數收到看得懂的位數：公尺收到公分，差得更小就收到公釐；再小就直說，不印浮點尾巴。"""
    left, right = _NUMBER.fullmatch(a_text), _NUMBER.fullmatch(b_text)
    if left is None or right is None or left["unit"] != right["unit"]:
        return (f"{a_text} → {b_text}" if max(len(a_text), len(b_text)) <= LONG_TEXT else "內容有改，看技術細節")
    unit, metres = left["unit"] or "", (left["unit"] or "").strip() == "公尺"
    for digits in (2, 3) if metres else (4, 6):
        shown = [f"{float(item['value']):.{digits}{'f' if metres else 'g'}}" for item in (left, right)]
        plain = [f"{float(text):.10g}" for text in shown]
        if shown[0] != shown[1] and not any("e" in text for text in plain):
            return f"{plain[0]} → {plain[1]}{unit}"
    return "差不到 1 公釐" if metres else f"差異極小{FINE_PRINT}"


def _other_lines(changes: Sequence[SchemeChange]) -> list[BriefChange]:
    """喇叭、座位的座標一個點一句；其餘一條一句。"""
    found: dict[str, BriefChange] = {}
    for change in changes:
        point = _COORDINATE.fullmatch(change.label)
        text = "" if change.a_text == change.b_text else _pair_text(change.a_text, change.b_text)
        if point is None:
            found[change.path] = BriefChange(label=change.label, text=text, paths=(change.path,), place=change.label,
                                             **_sides(text))
            continue
        key, said = change.path.rpartition(".")[0], f"{point['axis']} {text}"
        before = found.get(key)
        found[key] = BriefChange(label=point["name"], place=point["name"], text=said if before is None else f"{before.text}、{said}",
                                 paths=(*(before.paths if before is not None else ()), change.path))
    return list(found.values())


def brief_changes(a: Scheme, b: Scheme, library: Sequence[LibraryEntry]) -> tuple[BriefChange, ...]:
    """牆面照前後左右、天花、地板、斜牆的順序先講，再講其餘；沒變的不列。"""
    changed = {item.path: item for item in scheme_differences(a, b)}
    walls = wall_words(a) if wall_words(a) == wall_words(b) else WALLS
    surfaces = _surface_lines(a, b, changed, walls, library)
    covered = {path for item in surfaces for path in item.paths}
    return (*surfaces, *_other_lines([item for path, item in changed.items() if path not in covered]))
