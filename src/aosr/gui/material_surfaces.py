"""材料的位置與分組，供分區頁的指定材料與最佳化清單共用。"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias, assert_never

from aosr.materials.construction_models import Assembly, ConstantImpedance, Layer
from aosr.materials.library import ConstructionEntry, FixedEntry, LibraryEntry, fixed_surface

SurfaceGroup: TypeAlias = Literal["demo109", "surface_itself", "door_window", "ceiling_build", "floor", "wall"]
Family: TypeAlias = Literal["porous", "resonant", "surface", "custom"]
OpeningKind: TypeAlias = Literal["door", "window"]
WALLS: Final = ("x0", "xL", "y0", "yL")
# 材料位置的說明與短名也供材料庫頁使用。
GROUP_WORDS: Final[dict[SurfaceGroup, str]] = {
    "wall": "牆面與天花用的（貼在牆上、或貼在吊頂下面）",
    "floor": "地板用的",
    "ceiling_build": "整片天花構造（描述的是整片天花本身，不是貼上去的處理）",
    "door_window": "門、窗",
    "surface_itself": "牆面、地面本身（整面換掉，不是貼上去的）",
    "demo109": "另一間示範房（109 號房）用的",
}
# 每一組的短名（網頁「還有 N 筆不列出來：…」那一句只列短名，不套括號）；鍵跟 ``GROUP_WORDS`` 同一組、同一個順序。
GROUP_SHORT_WORDS: Final[dict[SurfaceGroup, str]] = {
    "wall": "牆面與天花用的",
    "floor": "地板用的",
    "ceiling_build": "整片天花構造",
    "door_window": "門窗",
    "surface_itself": "牆面地面本身",
    "demo109": "示範房的",
}
_ALL_FACE_FINISHES: Final = frozenset({"hard_surface_average"})
# 內建文獻硬面各放哪幾面（老闆 12-04：牆的選單不該有吊頂、天花的不該有磚牆；天花用混凝土就在天花列一筆）。
# 混凝土那一筆牆與天花共用同一份手冊數字（平滑混凝土的表面不分朝向）。
_CATALOG_FACES: Final[dict[str, tuple[str, ...]]] = {
    "plasterboard_ceiling": ("ceiling",),
    "concrete_smooth": (*WALLS, "ceiling"),
    "gypsum_double_13mm_stud": WALLS, "brick_rendered": WALLS, "brick_painted": WALLS,
    "door_wood_solid": WALLS, "glass_double_gap30": WALLS, "glass_single_3mm": WALLS,
}
# 掛在門窗前面、可拆的內建處置材料（#1979）：厚吸音窗簾。跟門窗同一組、只在四面牆；它不是原有的牆面，也不是貼死的構造。
HEAVY_CURTAIN_ID: Final = "curtain_heavy_cotton_draped"
# 使用者自己輸入的整面表（實測表、固定阻抗）：名字講門或玻璃窗的是門窗（只在四面牆、當開口），名字以「天花」開頭的只在天花。
# 不拿單一個「窗」字認：「窗下磚牆」不是窗；「門廳」「門口」「門檻」「門框」也不是門（Fable 審 #1631 低）。
_OPENING_WORDS: Final = re.compile(r"玻璃窗|門(?![廳口檻框])")
_DEMO_PREFIX: Final = "demo109"
OPENING_KIND_WORDS: Final[dict[OpeningKind, str]] = {"door": "門", "window": "窗"}
# 01「加哪一種」收起來、不再給新開口選的內建門窗（同網頁 initial_materials.js 的 RETIRED_OPENINGS，考卷核兩邊一樣）；舊方案照認。
RETIRED_OPENING_IDS: Final = frozenset({"glass_single_3mm"})


@dataclass(frozen=True)
class Placement:
    """一筆材料列在哪幾面（空的就是哪一面都不列）、屬於哪一組、一句白話理由。"""

    group: SurfaceGroup
    surfaces: tuple[str, ...]
    reason: str
    family: Family

    def to_json(self) -> dict[str, object]:
        return {"group": self.group, "surfaces": list(self.surfaces), "reason": self.reason, "family": self.family}


def placement(entry: LibraryEntry, *, builtin: bool = False) -> Placement:
    """設計器存的構造歸個人組；內建構造與舊材料依位置、層種類分組。"""
    group, faces, reason = _location(entry)
    family: Family = "porous"
    if isinstance(entry, ConstructionEntry) and not builtin:
        family = "custom"
    elif group in ("door_window", "surface_itself", "floor", "ceiling_build"):
        family = "surface"
    else:
        layers: tuple[Layer, ...] = ()
        if isinstance(entry, ConstructionEntry):
            layers = entry.layers
        elif isinstance(entry, FixedEntry) and isinstance(entry.material, Assembly):
            layers = entry.material.layers
        if any(layer.kind in ("board", "perforated", "micro_perforated", "slotted") for layer in layers):
            family = "resonant"
    return Placement(group, faces, reason, family)


def is_opening_entry(entry: LibraryEntry, *, builtin: bool) -> bool:
    """這一筆是門窗組的嗎（含掛在門窗前面的厚窗簾）：內建照名字認，自己做的照位置分組，跟 ``plan_corners.opening_matcher`` 同一條。"""
    return re.search("[門窗]", entry.label) is not None if builtin else _location(entry)[0] == "door_window"


def entry_opening_kind(entry: LibraryEntry) -> OpeningKind | None:
    """門窗組的這一筆是門還是窗（#1985）：先看名字，名字看不出再看代號；厚窗簾不是門也不是窗。看不出來回 None，不猜。"""
    if entry.id == HEAVY_CURTAIN_ID:
        return None
    if "門" in entry.label:
        return "door"
    if "窗" in entry.label:
        return "window"
    return "door" if "door" in entry.id else "window" if "window" in entry.id else None


def new_opening_rows(entries: Sequence[LibraryEntry], builtin_ids: frozenset[str]) -> list[dict[str, str | None]]:
    """01「新增門窗」能選的（#1985）：本身就是門或窗、整片放得上去的，固定材料與使用者在材料設計器存的構造都列（背後要接原牆的
    構造不能整片當門窗，不列）。厚窗簾是掛上去的處置、不是開口，不列；收起來的內建門窗也不列。``kind`` 看不出是門還是窗時是 None。

    放上去的是設計器存的構造時，設計設定那一區要記 ``picked_entry``：沒記的話分區判決只說「看不出」，網頁認不出它是門窗，
    之後再切這面牆會把它裁掉（#1631）。"""
    return [{"id": entry.id, "label": entry.label, "kind": entry_opening_kind(entry)} for entry in entries
            if fixed_surface(entry) is not None and is_opening_entry(entry, builtin=entry.id in builtin_ids)
            and entry.id != HEAVY_CURTAIN_ID and entry.id not in RETIRED_OPENING_IDS]


def legacy_replacement(entry: LibraryEntry) -> bool:
    """舊固定多層構造裡整塊換掉分區的兩種。"""
    return (isinstance(entry, FixedEntry) and isinstance(entry.material, Assembly)
            and _location(entry)[0] in ("door_window", "ceiling_build"))


def _location(entry: LibraryEntry) -> tuple[SurfaceGroup, tuple[str, ...], str]:
    if isinstance(entry, ConstructionEntry):
        surfaces = {"wall": (*WALLS, "ceiling"), "floor": ("floor",), "ceiling_build": ("ceiling",), "door_window": WALLS}
        return (entry.placement, surfaces[entry.placement], GROUP_WORDS[entry.placement])
    material = fixed_surface(entry)
    if entry.id.startswith(_DEMO_PREFIX):
        return ("demo109", (), "代號是 demo109 開頭，是另一間示範房（109 號房）的材料，這間房平常用不到")
    if material is not None and not isinstance(material, Assembly):
        what = "固定阻抗" if isinstance(material, ConstantImpedance) else "實測表"
        if entry.id == HEAVY_CURTAIN_ID:
            return ("door_window", WALLS, "掛在門窗前面的厚窗簾，可以拉開或拆下來；數字量的是整套掛法，整塊取代那一區的表面阻抗")
        if entry.id in _CATALOG_FACES:
            return ("surface_itself", _CATALOG_FACES[entry.id], f"它本身就是一整面的表面阻抗（{what}），只能整面換掉，不是貼上去的")
        if _OPENING_WORDS.search(entry.label):
            return ("door_window", WALLS, f"名字講的是門或玻璃窗，本身是一整塊的表面阻抗（{what}），只在牆上當開口")
        floor = any(term in text.lower() for text in (entry.id, entry.label) for term in ("carpet", "floor", "地板", "地毯"))
        ceiling = "ceiling" in entry.id or entry.label.startswith("天花")
        faces = ((*WALLS, "ceiling", "floor") if entry.id in _ALL_FACE_FINISHES else ("floor",) if floor
                 else ("ceiling",) if ceiling else (*WALLS, "ceiling"))
        return ("surface_itself", faces, f"它本身就是一整面的表面阻抗（{what}），只能整面換掉，不是貼上去的")
    backing = material.backing if material is not None else None  # 可最佳化材料沒有背後這一格
    if backing == "air":
        return ("door_window", WALLS, "背後是空氣（兩邊都是空氣），是門、窗這類東西，不是貼在牆上的")
    if backing is not None and backing != "rigid":
        assert_never(backing)  # 多一種背後：先決定它歸哪一組
    if "ceiling" in entry.id or entry.label.startswith("天花"):
        return ("ceiling_build", ("ceiling",), "描述的是整片天花（板加吊頂空腔），貼上去會跟原本的天花疊成兩層")
    if "carpet" in entry.id or "floor" in entry.id:
        return ("floor", ("floor",), "地毯、地板類，只鋪在地板")
    if backing is None:
        return ("wall", (*WALLS, "ceiling"), "可調的吸音材：牆面四面都能貼，天花也能貼在吊頂下面")
    return ("wall", (*WALLS, "ceiling"), "固定成品：牆面四面都能貼，天花也能貼在吊頂下面")
