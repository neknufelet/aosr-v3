"""每一區算哪一類、叫什麼號碼：03 材料與最佳化材料頁共用這一份（#2088）。

四類加起來就是全房總區數：``search`` 程式挑、``fixed`` 指定、``keep`` 初始材質、``opening`` 門窗。沒指原方案、又跟材料庫某一筆裸構造
一模一樣的牆，看不出是原牆還是選上去的，另標 ``unknown`` 待確認，不默默歸進哪一類。照這個順序認：

1. 交給程式的就是程式挑；寫明不貼的，是門窗算門窗、不是就算初始材質。
2. 其餘（指定材料，沒寫也算）先看限制判決：看不出原牆的標待確認。
3. 真的貼了、換了東西才算指定：貼在原牆上、判決認到換過、或設計設定記著直接取代牆面的那一筆。放著的是門窗或地毯本身時，
   要是門窗開口而且記著選了哪一筆（例如換一片新的門）才算指定；都不是就照 1 的後半。

只排「算哪一類」，不判限制、不改存檔、不讀檔。換過沒有、是不是門窗聽限制判決（``zone_limits`` 的 ``picked_constructions`` 與
``openings``），這裡不另外猜；面的字母與號碼照 ``zone_block_names``。面積 0 的區（整塊在切角外面）照樣算一區。
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, NotRequired, TypeAlias, TypedDict, cast

from pydantic import TypeAdapter, ValidationError

from aosr.gui.corner_zone_edit import CornerCutError, corner_entries
from aosr.gui.material_surfaces import OPENING_KIND_WORDS, OpeningKind
from aosr.gui.opening_contract import OpeningZone
from aosr.gui.wall_words import CORNER_WORDS, draft_wall_words
from aosr.gui.zone_block_names import FaceLabel, block_numbers, special_block
from aosr.gui.zone_design import DEFAULT_MODE, WHOLE_WALL_KEY, DesignSettings, ZoneDesign
from aosr.gui.zone_edit import draft_room
from aosr.gui.zone_targets import DepthTargets
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries
from aosr.geometry.report_plan import RoomPlan, plan_limits

ZoneKind: TypeAlias = Literal["search", "fixed", "keep", "opening", "unknown"]
_MATERIAL: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)


class ZoneTag(TypedDict):
    """一區的號碼（``A-1``）與分類；門、窗、地毯多一格那是什麼。"""

    label: str
    kind: ZoneKind
    special: NotRequired[str]


Tally: TypeAlias = dict[str, dict[str, ZoneTag]]


class DraftTally(TypedDict, total=False):
    """草稿的分類：全房每一區都讀得出來才有 ``zone_tally``；讀不出來就改給一句原因，不給一部分。"""

    zone_tally: Tally
    zone_tally_problem: str


def zone_kind(setting: ZoneDesign | None, material: SurfaceMaterial | None, special: str | None,
              verdict: Mapping[str, object] | None, opening: bool) -> ZoneKind:
    """一區算哪一類。``special`` 是現在放的材料本身是不是門、窗、地毯；``verdict`` 是限制判決認到的裸構造；``opening`` 是不是門窗開口。"""
    mode = setting.mode if setting is not None else DEFAULT_MODE
    if mode == "search":
        return "search"
    state = verdict.get("state") if verdict is not None else None
    if mode == "fixed":
        if state == "unknown":
            return "unknown"
        replaced = setting is not None and setting.replaced_entry is not None
        # 多層構造換過沒有只聽判決；記著的那一筆只替固定阻抗、實測表講話（它們沒有判決時看不出換過）。
        changed = (isinstance(material, MountedOnWall) or state == "picked"
                   or (replaced and getattr(material, "kind", None) != "assembly"))
        recorded = replaced or (setting is not None and setting.picked_entry is not None)
        if changed and (special is None or (opening and recorded)):
            return "fixed"
    return "opening" if opening else "keep"


def _wall_name(document: Mapping[str, object], wall: str) -> str:
    return (draft_wall_words(document) | CORNER_WORDS)[wall]


def check_plan(document: Mapping[str, object]) -> None:
    """只問草稿（存好的方案驗過了）：平面讀不出來（切角填到一半、斜牆分區寫壞）就丟 ``ValueError``：這時 ``face_labels`` 退回六個矩形面給人繼續編，斜牆不在裡面，
    那六面不是全房。"""
    scene = document.get("scene")
    raw = scene.get("plan") if isinstance(scene, Mapping) else None
    if raw is None:
        return
    try:
        RoomPlan.model_validate(raw).plan_walls(draft_room(dict(document))).edges(plan_limits())
    except ValueError as exc:
        raise ValueError("斜牆的切角或分區讀不出來") from exc


def face_materials(document: Mapping[str, object], wall: str) -> dict[str, object]:
    """這一面現在每一區的材料（區代號 → 方案裡寫的那一份）。六面沒寫分區的是整面一區；沒切過的斜牆照它自己的材質或跟著側牆。
    六個數字的舊方案沒有材料，那一區是 None。草稿寫壞了（不是清單、代號不是字、兩區同一個代號）丟 ``ValueError``。"""
    if wall in CORNER_WORDS:
        try:
            entries: object = corner_entries(document, wall)
        except CornerCutError:
            entries = None
    else:
        scene = cast(Mapping[str, object], document["scene"])
        by_wall = scene.get("surface_zones_by_wall")
        entries = by_wall.get(wall) if isinstance(by_wall, Mapping) else None
    if entries and not isinstance(entries, list):
        raise ValueError(f"{_wall_name(document, wall)}的分區讀不出來")
    found: dict[str, object] = {}
    for entry in cast(Sequence[object], entries or [{"area": WHOLE_WALL_KEY}]):
        key = (entry.get("id") if entry.get("area") == "rectangle" else WHOLE_WALL_KEY) if isinstance(entry, Mapping) else None
        if not isinstance(key, str) or key in found:
            raise ValueError(f"{_wall_name(document, wall)}有一區的代號讀不出來")
        found[key] = cast(Mapping[str, object], entry).get("material")
    return found


class _Specials:
    """門、窗、地毯的認法；同一種材料只查一次材料庫（整面牆十幾區多半同一種）。"""

    def __init__(self, library: Sequence[LibraryEntry]) -> None:
        self.library = library
        self.found: dict[str, tuple[SurfaceMaterial | None, str | None]] = {}

    def of(self, value: object) -> tuple[SurfaceMaterial | None, str | None]:
        """讀出來的材料，與它本身是門、窗、地毯哪一種；六面折成數字的沒有材料，讀不懂的當沒有。"""
        name = json.dumps(value, sort_keys=True)
        if name not in self.found:
            try:
                material = None if value is None else _MATERIAL.validate_python(value)
            except ValidationError:
                material = None
            self.found[name] = material, special_block(material, self.library)
        return self.found[name]


def _shown_special(material: SurfaceMaterial | None, special: str | None, record: OpeningZone | None,
                   mark: Mapping[str, object] | None, library: Sequence[LibraryEntry]) -> str | None:
    """號碼旁邊寫的那個字：門窗開口照紀錄、再照判決認到的是門還是窗，都看不出寫「門窗」；其餘照現在放的材料。"""
    if record is not None and (named := special_block(None, library, record)) is not None:
        return named
    if mark is not None and mark.get("kind") is not None:
        return OPENING_KIND_WORDS[cast(OpeningKind, mark["kind"])]
    return special if record is None and mark is None else special or "門窗"


def zone_tally(document: Mapping[str, object], design: DesignSettings | None, limits: Mapping[str, object],
               library: Sequence[LibraryEntry], faces: Mapping[str, FaceLabel]) -> Tally:
    """每一面（照面字母）每一區（照號碼）的 :class:`ZoneTag`。``limits`` 是同一份方案與設計設定的限制判決，``library`` 是整份
    材料庫（內建加使用者），``faces`` 是 ``zone_block_names.face_labels``。讀不出哪一面、哪一區就丟 ``ValueError``，不少算一區。"""
    picked = cast(Mapping[str, Mapping[str, Mapping[str, object]]], limits.get("picked_constructions") or {})
    marks = cast(Mapping[str, Mapping[str, Mapping[str, object]]], limits.get("openings") or {})
    specials = _Specials(library)
    found: Tally = {}
    for wall, face in faces.items():
        materials = face_materials(document, wall)
        numbers = block_numbers(document, wall)
        if set(numbers) != set(materials):
            raise ValueError(f"{face['letter']} 面有讀不出號碼的區")
        zones = found[wall] = {}
        for key, number in numbers.items():
            setting = design.zones.get(wall, {}).get(key) if design is not None else None
            record = setting.opening if setting is not None else None
            material, special = specials.of(materials[key])
            mark = marks.get(wall, {}).get(key)
            tag = ZoneTag(label=f"{face['letter']}-{number}",
                          kind=zone_kind(setting, material, special, picked.get(wall, {}).get(key), record is not None or mark is not None))
            shown = _shown_special(material, special, record, mark, library)
            if shown is not None:
                tag["special"] = shown
            zones[key] = tag
    return found


def draft_tally(document: Mapping[str, object], design: object, limits: Mapping[str, object],
                provider: Callable[[], DepthTargets] | None, faces: Mapping[str, FaceLabel]) -> DraftTally:
    """草稿的 :func:`zone_tally`：設計設定、材料庫、哪一面或哪一區讀不懂就不給分類、只講原因，不猜（03 頁寫「無法確認」，不報全房幾區）。
    沒接材料庫的呼叫端什麼都不多給。"""
    if provider is None:
        return {}
    try:
        settings = None if design is None else DesignSettings.model_validate(design)
    except ValidationError:
        return {"zone_tally_problem": "這份方案存的做法讀不出來"}
    try:
        check_plan(document)
        return {"zone_tally": zone_tally(document, settings, limits, provider().entries or builtin_entries(), faces)}
    except ValueError as exc:
        return {"zone_tally_problem": str(exc)}
