"""每一區的做法換材料（#1105，#1082 第 1-3 段）：立面圖下的逐區表選了做法或材料，方案那一區該放什麼。

設計設定（``zone_design``）只記做法；計算與搜尋讀的是方案檔裡那一區的材料，所以選了之後方案那一區要跟著換：

- 「保留原牆」與「交給搜尋」：放原牆（搜尋區在方案裡先放原牆，見 1-6a ``gradient_plan``：固定與保留原牆都凍成
  ``scheme-material``）。
- 「固定這一組材料」選了材料庫的一筆：門窗與整片天花構造整塊取代分區；一般多層構造貼在原牆上（``MountedOnWall``，最後一層背後接原牆，1-5 的改善基準
  拆得回原牆）；固定阻抗與實測阻抗表本身就是整面的表面阻抗，直接換掉那一區，畫面點明「直接取代、不是貼上」。
  選的多層構造跟這一區原牆一模一樣（例如天花原牆本身就是那一套吊頂）：不貼上去疊兩層，放原牆、回
  ``same_as_original``，網頁把做法改成「沒圈，用初始材質」（#1175、#1176）。

給畫面的那一句照面叫（#1176 用語表）：牆面「原牆」、地板「原本的地板」、天花「原本的天花」（天花地板不叫原牆）；
下面說明與程式裡的「原牆」是通稱，六面都算。

原牆怎麼來（同 1-5 ``zone_result`` 那一條規則、同一個先後，只是這裡一區一區取）：設計設定指了原方案就照原方案蓋住
這一區的那一塊；沒指時，現在是貼在原牆上的構造就取它記的原牆；都沒有就當現在的材料是原牆，只有它正是材料庫裡
直接取代牆面的那幾種時才說看不出原牆、照現在的材料不動。內建的型錄表面（磚牆、混凝土、一般硬牆面…）不算那幾種：開新房間的
預設原牆、01 選的原牆就是它們（#2025）；在這一頁從材料庫選上去的照選料紀錄（``replaced_entry``）認，照舊看不出原牆。
使用者自建的表照舊算，底構造跟型錄表面同一個樣子也算；方案上只存材料值，材料庫裡有一筆跟內建型錄表面數值一樣的自建表時
分不出是哪一筆，照保護的一邊說看不出原牆。
這一支只組材料、不算物理；材料庫讀不進來照講原因，不當成空的。

一次換好幾區（#1176，``/api/zone-material/batch``）：方案、材料庫、原方案各讀一次，每一區照單筆同一套規則、都對送來的
那一份方案算；任何一區不成就整批不成（回哪一區、為什麼、「一區都沒改」），成了回每一區的結果，由網頁一口氣換進方案。
跟單筆一樣沒有副作用（不寫檔）。同一區在一批裡出現兩次不收（後面那一筆會蓋掉前面的，送的人多半弄錯了）。
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final, Literal, NamedTuple, Self, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.gui.material_editor import entry_version, plain_error, user_library_path
from aosr.gui.material_names import scattering_numbers
from aosr.gui.material_surfaces import GROUP_SHORT_WORDS, WALLS, legacy_replacement, placement
from aosr.gui.opening_contract import OpeningZone
from aosr.gui.opening_lock import OpeningScene, refuse_claimed_wall, refuse_fixed_pick
from aosr.gui.problem_text import checked_scheme
from aosr.gui.wall_words import CORNER_WORDS, draft_wall_words
from aosr.gui.zone_construction import (
    ConstructionPick, OriginalProblem, construction_pick, mismatch_words, read_original, resolve_original_walls, same_build,
)
from aosr.gui.zone_design import WHOLE_WALL_KEY, corner_zone_cells, own_reason
from aosr.gui.zone_limits import zone_words
from aosr.gui.zone_result import BaselineRefused, OriginalWalls, original_material, original_walls, original_zone
from aosr.materials.construction_models import Assembly, MeasuredImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.materials.library import (
    ConstructionEntry, LibraryEntry, TunableLayersEntry, builtin_entries, catalog_stand_in, fixed_surface, full_library,
)
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shoebox import Room
from aosr.physics.report_plan import CornerName
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone
from aosr.geometry.zone_fill import wall_size_m
from aosr.reporting.scheme import Scheme

_MATERIAL: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
WallName = Literal["floor", "ceiling", "x0", "xL", "y0", "yL"]
# 切了分區的斜牆（#2026 第三棒）一區也能換材料：面名是角名。
FaceName = WallName | CornerName
OriginSource = Literal["unwrapped", "original_scheme", "current", "unknown"]
# 這一區原本的面、這一面本身怎麼叫（同網頁 zone_modes.js 的 originalFace／faceWord）；沒給哪一面時照牆面叫。
ORIGINAL_FACE: Final = {"floor": "原本的地板", "ceiling": "原本的天花"}
FACE_ITSELF: Final = {"floor": "地板", "ceiling": "天花"}


def original_face(wall: str | None) -> str:
    return ORIGINAL_FACE.get(wall or "", "原牆")


def face_itself(wall: str | None) -> str:
    return FACE_ITSELF.get(wall or "", "牆面")


def unknown_origin(wall: str | None = None) -> str:
    face = original_face(wall)
    return (f"這一區現在的材料不是貼在{face}上的構造，看不出{face}是什麼；照現在的材料不動。"
            f"要換回{face}，請在上面「原方案」選切之前那一份方案")


def _zone_id_pattern() -> str:
    """換料沿用方案的區代號規則；物理身分閉包裡的模型不能為介面另改，從欄位綱要取唯一來源。"""
    pattern = RectangleZone.model_json_schema()["properties"]["id"]["pattern"]
    assert isinstance(pattern, str)
    return pattern


_CHOICE_WORDS: Final = {"original": "放回原牆", "fixed": "指定材料", "backing": "背後換材料"}
# 請求每一格給人看的名字；格式不對時點名是哪一格（#1985）。
_REQUEST_WORDS: Final = {
    "scheme": "方案", "original_scheme_id": "原方案", "changes": "要換的每一區", "wall": "哪一面", "zone": "哪一區", "choice": "選了什麼",
    "picked_entry": "選的構造", "material_id": "材料代號", "material_version": "材料版本", "backing_wall": "背後換之前那一面",
    "backing_scattering": "換之前的散射係數", "keep_backing": "背後沒重選", "replaced_entry": "取代牆面的那一筆",
    "mounted_wall_scattering": "原牆自己的散射係數", "opening": "門窗紀錄", "kept_wall": "只換了散射"}


def request_problem(exc: ValueError, general: str) -> str:
    """換材料的請求收不了那一句：格式檢查自己講了原因的照講，其餘講 ``general`` 再點名哪幾格填錯。"""
    errors = exc.errors(include_url=False) if isinstance(exc, ValidationError) else []
    reasons = list(dict.fromkeys(reason for error in errors if (reason := own_reason(error)) is not None))
    if reasons:
        return "換不了這一區的材料：" + "；".join(reasons)
    cells = dict.fromkeys(next((_REQUEST_WORDS.get(str(part), str(part)) for part in error["loc"]
                                if isinstance(part, str) and part != "changes"), "要換的每一區") for error in errors)
    return general + (f"（填錯的是{'、'.join(f'「{cell}」' for cell in cells)}）" if cells else "")


class ZoneChoice(BaseModel):
    """一區選了什麼：哪一面、哪一區、放原牆（``original``）、指定材料庫的哪一筆（``fixed``＋代號），或最佳化材料時
    背後換成材料庫的哪一筆（``backing``＋代號，#1330：整塊當牆放進方案，程式只調前面的層）。

    ``backing_wall``：這一區現在背後已換過時，設計設定記的換之前原牆（網頁照存的送）；原牆照它找
    （沒指原方案時，方案裡那一區已經是換上去的那一筆，只剩這一格記得原牆）。"""

    model_config = ConfigDict(extra="forbid")
    wall: FaceName
    zone: str = Field(pattern=_zone_id_pattern())
    choice: Literal["original", "fixed", "backing"]
    picked_entry: str | None = None
    material_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$")
    # 頁上預覽那一份使用者材料的版號；舊網頁與內建材料不帶，照舊收。背後沒重選時不查。
    material_version: str | None = None
    backing_wall: SurfaceMaterial | None = None
    # 換之前這一區自己帶的散射係數（設計設定記的，網頁照存的送；換回原牆時放回）。
    backing_scattering: MaterialScattering | None = None
    # 背後沒重選（#1330 審查第 9 條）：方案那一區現在的材料原樣留著（材料庫那一筆存檔後改過也不換成新版），只回原牆與代號。
    # 只跟著 ``backing``：別種選法會換材料，帶了就是自相矛盾，也不准拿它跳過門窗鎖（#1979，PR #1983 第一輪審查必改 1）。
    keep_backing: bool = False
    # 這一區（或貼層背後）現在那一塊，是之前從材料庫選上去直接取代牆面的哪一筆（設計設定記的，網頁照存的送；#1109 r1-1）。
    replaced_entry: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$")
    # 這一區現在是貼在原牆上的構造時，貼上去之前原牆自己帶的散射係數（設計設定記的，網頁照存的送；拆掉貼層時放回，
    # Astra 補審 #1109 r2-N2）。
    mounted_wall_scattering: MaterialScattering | None = None
    # 這一區的門窗紀錄（#1979，設計設定記的，照存的送）：門窗預設只准可拆的做法，說好的活動板與解鎖封窗看這一份。
    opening: OpeningZone | None = None
    # 這一區的層就是原牆、只換了散射（選的那一筆層跟原牆一樣）：原牆自己的散射照上一格（沒有就是原牆沒帶），
    # 不拿這一區現在帶的那一份（那是選的那一筆的；逐塊審主線第五步複審 H2）。
    kept_wall: bool = False

    @model_validator(mode="after")
    def _keep_backing_only_for_backing(self) -> Self:
        if self.keep_backing and self.choice != "backing":
            raise ValueError(f"「背後沒重選」（材料原樣留著）只能跟「背後換材料」一起送，這一次選的是「{_CHOICE_WORDS[self.choice]}」；"
                             "請拿掉「背後沒重選」再送一次")
        return self


class ZoneMaterialRequest(ZoneChoice):
    """換一區的材料：整份方案（網頁表單現在的樣子）、哪一面、哪一區、選了什麼、設計設定指的原方案。"""

    scheme: dict[str, object]
    original_scheme_id: str | None = None


class ZoneMaterialBatch(BaseModel):
    """一次換好幾區（#1176）：整份方案、設計設定指的原方案、每一區選了什麼（至少一區）；全有或全無。"""

    model_config = ConfigDict(extra="forbid")
    scheme: dict[str, object]
    original_scheme_id: str | None = None
    changes: list[ZoneChoice] = Field(min_length=1)


class ZoneMaterialError(ValueError):
    """換不了：白話一句、HTTP 狀態碼。"""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class ZoneBatchError(ZoneMaterialError):
    """整批不成：一句白話（哪一區、為什麼、一區都沒改）；是哪一區擋下的，``index``（第幾筆，從 0 數）、``wall``、``zone``、
    ``reason``（那一區自己的原因）回給網頁用它自己的號碼與位置名重寫；不是某一區的問題（方案沒填好、材料庫讀不進來）時是 None。"""

    def __init__(self, message: str, status: int, *, index: int | None = None, choice: ZoneChoice | None = None,
                 reason: str | None = None) -> None:
        super().__init__(message, status)
        self.index = index
        self.wall = choice.wall if choice is not None else None
        self.zone = choice.zone if choice is not None else None
        self.reason = reason

    def to_json(self) -> dict[str, object]:
        return {"error": str(self), "index": self.index, "wall": self.wall, "zone": self.zone, "reason": self.reason}


NOTHING_CHANGED = "一區都沒改"


@dataclass(frozen=True)
class Origin:
    material: SurfaceMaterial
    source: OriginSource


def _zone_index(zones: Mapping[str, tuple[SurfaceZone, ...]], room: Room, wall: str, zone: str,
                names: Mapping[str, str]) -> tuple[SurfaceZone, tuple[tuple[float, float], tuple[float, float]]]:
    """找這一區；找不到時牆照表單上的名字叫（``names``，同限制檢查那一套），不把座標代號丟給人看。
    斜牆分區（#2026 第三棒）每一區都是矩形，框照那一區自己的斜牆座標。"""
    for item in zones.get(wall, ()):
        key = item.id if isinstance(item, RectangleZone) else WHOLE_WALL_KEY
        if key == zone:
            if isinstance(item, RectangleZone):
                return item, (item.u_m, item.v_m)
            size = wall_size_m(room, wall)
            return item, ((0.0, size[0]), (0.0, size[1]))
    raise ZoneMaterialError(f"{names[wall]}沒有「{zone}」這一區；畫面跟方案對不上，請重新打開方案")


def _without_source_note(material: SurfaceMaterial) -> SurfaceMaterial:
    """認是不是材料庫取代牆面的那一筆時，實測表的量測說明（``source_and_conditions``）不算：使用者在材料庫補一句出處，點列、底構造、
    補值規則沒變，還是同一塊（PR #2029 第二輪審查：修前連說明一起比，比不到就當原牆，網頁把貼的那兩塊改記成用初始材質）。
    其餘欄位照原值逐位比；只拿來比，回去的照舊是方案存的那一份。"""
    return material.model_copy(update={"source_and_conditions": ""}) if isinstance(material, MeasuredImpedance) else material


def origin(current: SurfaceMaterial, original: OriginalWalls | None, wall: str, zone: str,
           box: tuple[tuple[float, float], tuple[float, float]], replacements: Sequence[SurfaceMaterial] = ()) -> Origin:
    """這一區的原牆，順序同 1-5 的改善基準（``derive_baseline``）：指了原方案就照原方案；沒指時貼在原牆上的取它記的原牆；
    都沒有就當現在的材料是原牆（``current``，
    剛切出來的區就是這樣）——除非現在的材料正是材料庫裡直接取代牆面的那幾種（``replacements``：固定阻抗、
    實測表；型錄表面不算，見 :meth:`ZoneMaterialHandlers._scene`），那就看不出原牆（``unknown``），照現在的材料不動、照實說。"""
    if original is not None:
        try:
            return Origin(original_material(original, wall, zone, box), "original_scheme")
        except BaselineRefused as exc:
            raise ZoneMaterialError(str(exc)) from exc
    if isinstance(current, MountedOnWall):
        return Origin(current.wall, "unwrapped")
    bare = _without_source_note(current)
    return Origin(current, "unknown" if any(bare == _without_source_note(item) for item in replacements) else "current")


class ZoneChange(NamedTuple):
    """這一區放什麼、一句給畫面的說明、選的是不是跟原牆一模一樣（是的話放的就是原牆，網頁改成保留原牆）。"""

    material: SurfaceMaterial
    note: str
    same_as_original: bool = False


def refuse_off_face(entry: LibraryEntry, wall: str | None) -> None:
    """與網頁共用 placement：位置清單非空才擋不適用的面，內建與使用者材料一樣；空清單照舊收。"""
    location = placement(entry)
    # 斜牆（#2026 第三棒）是直立的牆：能用在牆上的就能用在斜牆上（同 ``zone_targets.wrong_face``）。
    face = WALLS[0] if wall in CORNERS else wall
    if wall is None or not location.surfaces or face in location.surfaces:
        return
    kind = GROUP_SHORT_WORDS[location.group].removesuffix("構造")
    if isinstance(entry, ConstructionEntry):
        raise ZoneMaterialError(f"「{entry.label}」是{kind}構造，不能用在{face_itself(wall)}"
                                "；要用在這裡，請在材料設計器把貼法改成這一面能用的，再存一份")
    raise ZoneMaterialError(f"「{entry.label}」是{kind}材料，不能用在{face_itself(wall)}；請選這一面能用的材料")


def already_on(current: SurfaceMaterial, entry: LibraryEntry) -> bool:
    """這一區現在就是那一筆放上去的樣子（貼在原牆上的比貼上去的那幾層，其餘比整份材料）。"""
    if isinstance(current, MountedOnWall):
        # 由寫入端取形狀；用 unknown 排除「跟原牆相同就不貼」的判斷，辨認只看貼層，不看背後原牆。
        written = zone_material(current, Origin(current.wall, "unknown"), entry, already_here=True).material
        return isinstance(written, MountedOnWall) and same_build(current.layers, written.layers)
    return same_build(current, fixed_surface(entry))


def zone_material(current: SurfaceMaterial, base: Origin, entry: LibraryEntry | None, wall: str | None = None, *,
                  already_here: bool = False) -> ZoneChange:
    """選了之後這一區放什麼，和一句給畫面的說明（照 ``wall`` 那一面叫原本的面）。``entry`` 是 None 表示放原牆。

    ``already_here``：這一區本來就是這一筆（舊方案在擋法出現前貼上去的），重套不擋，不讓沒換的那一區把整批擋掉（第一包 L2）。"""
    face = original_face(wall)
    if entry is None:
        return ZoneChange(base.material, unknown_origin(wall) if base.source == "unknown" else f"這一區放回{face}")
    if not already_here:
        refuse_off_face(entry, wall)
    chosen = fixed_surface(entry)
    if isinstance(entry, ConstructionEntry) and entry.backing == "zone_wall":
        layers = entry.layers
        same = base.source != "unknown" and isinstance(base.material, Assembly) and same_build(base.material.layers, layers)
    elif isinstance(chosen, Assembly) and not isinstance(entry, ConstructionEntry) and not legacy_replacement(entry):
        layers = chosen.layers
        same = base.source != "unknown" and same_build(base.material, chosen)
    elif isinstance(chosen, Assembly):
        if same_build(chosen, base.material) and base.source != "unknown":
            return ZoneChange(base.material, f"選的「{entry.label}」跟這一區{face}一模一樣，當成不貼（初始材質）", True)
        note = f"記成選上去的「{entry.label}」，整塊構造直接取代這一區的{face_itself(wall)}。"
        if base.source != "original_scheme":
            note += "如果這一區本來就是它，改選「沒圈，用初始材質」或在上面指定原方案"
        return ZoneChange(chosen, note)
    elif chosen is not None:
        note = f"「{entry.label}」是整面的表面阻抗，直接取代這一區的{face_itself(wall)}（不是貼上去）"
        if base.source == "unknown" and isinstance(current, Assembly):
            note += f"；看不出{face}，要換回{face}請在上面「原方案」選切之前那一份方案"
        return ZoneChange(chosen, note)
    else:
        raise ZoneMaterialError(f"「{entry.label}」不能指定成固定材料")
    if same:
        return ZoneChange(base.material, f"選的「{entry.label}」跟這一區{face}一模一樣，當成不貼（初始材質），不再疊一層", True)
    if isinstance(base.material, MountedOnWall):
        raise ZoneMaterialError(f"原方案這一區本身就是貼在{face}上的構造，不能再貼一層；原方案請選貼之前的那一份")
    mounted = MountedOnWall(layers=layers, wall=base.material)
    note = f"「{entry.label}」貼在{face}上（最後一層背後接{face}）"
    if base.source == "unknown":
        note += (f"；這一區現在是直接取代{face_itself(wall)}的材料、看不出{face}，就把它當{face}；"
                 f"要換別的{face}，請在上面「原方案」選切之前那一份方案")
    return ZoneChange(mounted, note)


def _zone_scattering(scene: ZoneScene, choice: ZoneChoice, item: SurfaceZone,
                     box: tuple[tuple[float, float], tuple[float, float]], base: Origin,
                     entry: LibraryEntry | None) -> MaterialScattering | None:
    """這一區換完帶哪一份散射係數，跟著朝房間那一面走：放上材料庫的一筆（貼上或取代）帶那一筆的；放回原牆時，
    原方案那一區帶的照帶、現在的材料原樣留著就留它自己的、拆掉貼層露出的那一塊（原牆或看不出原牆時背後那一塊）照設計設定記的
    貼上去之前那一份（沒記就不帶）。
    選的一筆跟原牆一模一樣當成保留原樣（``entry`` 傳 None），散射也照原牆。"""
    if entry is not None:
        return entry.scattering
    if choice.backing_wall is not None and scene.original_walls is None:
        # 背後換過、沒指原方案：原牆照設計設定記的那一份，散射也照它記的（比對、回覆與換背後的紀錄都用這一份，
        # 逐塊審主線第五步 Astra 5-05：修前比對用沒有、回覆用記的，判成跟原牆一樣）。
        return choice.backing_scattering
    if base.source == "original_scheme" and scene.original_walls is not None:
        try:
            return original_zone(scene.original_walls, choice.wall, choice.zone, box).scattering
        except BaselineRefused as exc:
            raise ZoneMaterialError(str(exc)) from exc
    if isinstance(item.material, MountedOnWall):
        # 貼層背後那一面原牆自己帶的散射，貼上去時方案那一區已換成貼的那一筆的；修前拆掉貼層就不見（Astra 補審 #1109 r2-N2）。
        # 沒有紀錄就不帶，不拿這一區現在的（那是貼上去那一筆的，複審 N-1：看不出原牆時修前照抄它）。
        return choice.mounted_wall_scattering
    if choice.kept_wall and base.source == "current":
        # 層跟原牆一樣、只換了散射的區（逐塊審主線第五步 agy 5B-02）：方案那一區帶的是選的那一筆的，原牆自己的照設計設定記的；
        # 原牆沒帶就是沒有（複審 H2：修前只在原牆帶散射時才記，沒帶的改回原牆照留選的那一份、重選同一筆判成一樣）。
        return choice.mounted_wall_scattering
    return item.scattering if base.source in ("current", "unknown") else None


def _replaced_record(choice: ZoneChoice, entry: LibraryEntry | None, change: ZoneChange, base: Origin,
                     from_backing: bool = False) -> str | None:
    """換完之後這一區（或貼層背後）那一塊是不是材料庫選上去直接取代牆面的那一筆，是的話回它的代號給設計設定記著（#1109）：
    這一次選的就是取代牆面的那一筆；或這一塊照舊是紀錄裡那一筆（沒換材料、在它上面貼一層、或從背後換回它）。沒有就回 None，回覆不多這一格。"""
    if entry is not None and not change.same_as_original and not isinstance(change.material, (Assembly, MountedOnWall)):
        return entry.id
    if choice.replaced_entry is not None and (base.source == "unknown" or from_backing) and (
            entry is None or isinstance(change.material, MountedOnWall)):
        return choice.replaced_entry
    return None


def _same_scattering(first: MaterialScattering | None, second: MaterialScattering | None) -> bool:
    """兩份散射係數數字一樣嗎（出處文字不算；跟施工清單分行共用 :func:`scattering_numbers`）。"""
    return scattering_numbers(first) == scattering_numbers(second)


def _picked_entry(scene: ZoneScene, choice: ZoneChoice, entry: LibraryEntry | None, change: ZoneChange,
                  kept_wall: bool, record: str | None) -> dict[str, object]:
    """``_one`` 回覆最後那一格 ``picked_entry``（從 ``_one`` 拆出來，判斷與字不變）：要帶時回只有這一格的字典，不帶回空的。"""
    # 新頁面每次帶這一區記的代號（可為 null）。舊呼叫端只用舊材料庫時保留原回覆的每個位元組。
    if not ("picked_entry" in choice.model_fields_set or any(isinstance(item, ConstructionEntry) for item in scene.entries)):
        return {}
    picked = (entry.id if entry and (entry.id in scene.standalone or entry.id in scene.legacy)
              and not change.same_as_original and not kept_wall else None)
    if picked is None and record is not None and (entry is None or isinstance(change.material, MountedOnWall)):
        # 看不出原牆的那一塊（之前選上去的裸構造）還留在這一區（原樣或貼在它上面）：選料紀錄跟著留，下一次拆掉貼層
        # 才認得出它不是原牆（Astra 再審 #1472 r1-1：修前紀錄被清掉，拆層回「拆出原牆」，網頁記成用初始材質，
        # 63 mm 繞過 50 mm 上限）。
        picked = record
    return {"picked_entry": picked}


@dataclass(frozen=True)
class ZoneScene:
    """一次請求（單筆或一批）共用的：驗過的方案、每一面的分區、材料庫、材料庫裡直接取代牆面的那幾種、原方案的原牆、
    表單上的牆名。"""

    scheme: Scheme
    walls: Mapping[str, tuple[SurfaceZone, ...]]
    entries: tuple[LibraryEntry, ...]
    replacements: tuple[SurfaceMaterial, ...]
    standalone: Mapping[str, object]
    legacy: Mapping[str, object]
    original_walls: OriginalWalls | None
    names: Mapping[str, str]


class ZoneMaterialHandlers:
    """換一區材料的入口；方案與材料庫只讀，回新的材料由網頁原地換進方案。"""

    def __init__(self, data_dir: Path, lock: AbstractContextManager[object], *, capabilities: CapabilityTable,
                 directivity: DirectivityDefaults) -> None:
        self.data_dir = data_dir
        self.lock = lock
        self.capabilities = capabilities
        self.directivity = directivity

    def _library(self) -> tuple[LibraryEntry, ...]:
        try:
            return full_library(user_library_path(self.data_dir))
        except (OSError, ValueError, ValidationError) as exc:
            detail = plain_error(exc) if isinstance(exc, (ValidationError, json.JSONDecodeError)) else str(exc)
            raise ZoneMaterialError(f"使用者材料庫讀不進來，選不了材料：{detail}") from exc

    def _entry(self, entries: tuple[LibraryEntry, ...], material_id: str, version: str | None = None) -> LibraryEntry:
        found = next((entry for entry in entries if entry.id == material_id), None)
        if found is None:
            raise ZoneMaterialError(f"材料庫裡沒有「{material_id}」這一筆", 404)
        if version is not None and material_id not in {entry.id for entry in builtin_entries()} and entry_version(found) != version:
            raise ZoneMaterialError(f"材料「{found.label}」在別的地方改過，請重新確認再套用", 409)
        if isinstance(found, TunableLayersEntry):
            raise ZoneMaterialError(f"「{found.label}」是{found.structure_label()}：只能交給搜尋調，不能指定成固定材料；"
                                    "要整塊貼請另存成固定材料的多層構造")
        if not isinstance(found, ConstructionEntry) and fixed_surface(found) is None:
            raise ZoneMaterialError(f"「{found.label}」是可最佳化材料：只能放進「交給搜尋」的准用清單，不能指定成固定材料")
        return found

    def _walls(self, scheme: Scheme) -> Mapping[str, tuple[SurfaceZone, ...]]:
        """方案每一面的分區；六面都是整面固定阻抗的方案存成六個數字，走計算同一條驗證拿那六面材料
        （固定阻抗只在已驗輸入出生，見 ``zone_result.original_walls``），不在這裡自己建。"""
        if scheme.scene.surface_zones_by_wall is not None:
            return scheme.scene.surface_zones_by_wall
        try:
            return original_walls(scheme, scheme, capabilities=self.capabilities, directivity=self.directivity).zones
        except BaselineRefused as exc:
            raise ZoneMaterialError("方案表單還有格子沒填好或填錯，先改好再選這一區的材料（按「檢查」看是哪一格）") from exc

    def _scene(self, document: dict[str, object], original_scheme_id: str | None) -> ZoneScene:
        try:
            scheme = checked_scheme(document)
        except ValueError as exc:
            raise ZoneMaterialError("方案表單還有格子沒填好或填錯，先改好再選這一區的材料（按「檢查」看是哪一格）") from exc
        # 切了分區的斜牆（#2026 第三棒）接在六面後面，鍵是角名。
        walls = {**self._walls(scheme), **dict(corner_zone_cells(scheme))}
        entries = self._library()
        # 內建的型錄表面（catalog_stand_in，而且是內建那幾筆）不列：開新房間的預設原牆（一般硬牆面）與 01 選的原牆就是它們，
        # 當成看不出原牆的話，空房按「不貼」也說看不出原牆（#2025 第 3 項）；在這一頁選上去的有選料紀錄，_one 先照紀錄認。
        # 只看底構造的樣子不夠：使用者自建的實測表底構造也可以是 1 mm 空氣＋剛背，那一張照舊算取代牆面、看不出原牆
        # （PR #2029 第一輪審查擋項 1；修前把使用者貼的表當成空房原牆，網頁改記成用初始材質）。
        builtin = {item.id for item in builtin_entries()}
        replacements = tuple(material for item in entries if (material := fixed_surface(item)) is not None
                             if not isinstance(material, Assembly) and not (item.id in builtin and catalog_stand_in(material)))
        standalone = {item.id: fixed_surface(item) for item in entries if isinstance(item, ConstructionEntry) and item.backing != "zone_wall"}
        legacy = {item.id: fixed_surface(item) for item in entries if legacy_replacement(item)}
        prior = None
        if original_scheme_id is not None:
            resolve = partial(resolve_original_walls, design=scheme, capabilities=self.capabilities,
                              directivity=self.directivity, convert=original_walls)
            resolved = read_original(self.data_dir, original_scheme_id, self.lock, resolve)
            if isinstance(resolved, OriginalProblem):
                raise ZoneMaterialError(resolved.reason, resolved.status)
            prior = resolved
        return ZoneScene(scheme, walls, entries, replacements, standalone, legacy, prior, draft_wall_words(document) | CORNER_WORDS)

    def _one(self, scene: ZoneScene, choice: ZoneChoice) -> dict[str, object]:
        """一區選了之後放什麼（單筆與一批同一套）：原牆照 ``origin`` 的先後取，再照 ``zone_material`` 組。

        原牆的先後（#1330）：指了原方案照原方案；沒指時背後換過的照設計設定記的那一份（``backing_wall``）；
        再來才是拆貼在原牆上的、或當現在的材料是原牆。"""
        if choice.choice in ("fixed", "backing") and choice.material_id is None:
            raise ZoneMaterialError("選固定材料要給材料代號")
        item, box = _zone_index(scene.walls, scene.scheme.scene.room_m, choice.wall, choice.zone, scene.names)
        current = item.material
        record = None
        from_backing = choice.backing_wall is not None and scene.original_walls is None
        if from_backing:
            # 背後換之前那一塊是之前從材料庫選上去取代牆面的（記著代號）：看不出原牆，不准說成拆出原牆
            # （逐塊審主線第五步 agy 5B-01：修前一律 unwrapped，網頁把那一塊記成用初始材質，深度上限與基準都繞過）。
            claimed = cast(SurfaceMaterial, choice.backing_wall)
            openings = OpeningScene(scene.scheme.scene.room_m, scene.entries)
            if (refused := refuse_claimed_wall(openings, current, claimed, choice.opening)) is not None:
                raise ZoneMaterialError(refused)
            known = choice.replaced_entry is None and choice.picked_entry is None
            base = Origin(claimed, "unwrapped" if known else "unknown")
            pick = None
            record = choice.picked_entry
        else:
            base, pick, record = self._base(scene, choice, current, box)
        self._refuse_fixed_on_opening(scene, choice, current, base.material, box)
        if choice.choice == "backing":
            return self._backing(scene, choice, item, box, base, current if choice.keep_backing else None, record)
        entry = self._entry(scene.entries, choice.material_id, choice.material_version) if choice.choice == "fixed" and choice.material_id else None
        # 只看方案裡那一區是不是已經是它：貼在原牆上的構造網頁不記 picked_entry（不在 standalone），重套送來的是 null。
        already = entry is not None and already_on(current, entry)
        change = zone_material(current, base, entry, choice.wall, already_here=already)
        note = change.note
        kept_wall = False  # 層跟原牆一樣、只換散射：那一塊還是原牆，原牆自己的散射另記（下面）
        if pick and pick.mismatch:
            label = next((item.label for item in scene.entries if item.id == pick.mismatch), pick.mismatch)
            note += "；" + mismatch_words(label)
        if change.same_as_original and entry is not None and not _same_scattering(
                entry.scattering, _zone_scattering(scene, choice, item, box, base, None)):
            # 層跟原牆一樣、只有散射不同：不再疊一層，但這是使用者選的成品，散射照它、選料照記，不准當成「用初始材質」
            # （Astra 往前補審 #1179 r2-N1、#1192 r2-N2、#1185 r2-N3：修前計算仍用原牆的 0.15，不是選的 0.8）。
            note = (f"選的「{entry.label}」層跟這一區{original_face(choice.wall)}一樣、只有表面散射不同："
                    "不再疊一層，散射照選的這一筆")
            change = ZoneChange(change.material, note, False)
            kept_wall = True
        result = {"material": _MATERIAL.dump_python(change.material, mode="json"), "note": note, "origin": base.source,
                  "same_as_original": change.same_as_original}
        if pick and pick.mismatch:
            # 選料紀錄對不上（上面那一句接在說明後面）：多一格旗標，網頁照它講那一句，不靠「記著代號、回覆沒帶」推
            # （#1468 分區 P3 L1）；對得上的回覆沒有這一格，跟之前逐位相同。
            result["picked_mismatch"] = True
        replaced = _replaced_record(choice, entry, change, base, from_backing)
        if replaced is not None:
            result["replaced_entry"] = replaced
        if from_backing and entry is None and replaced is not None:
            # 背後換之前那一塊是之前從材料庫選上去取代牆面的（紀錄跟著背後留著）：放回來的是它，不說成原牆（#1109 r1-1 審查）。
            result["note"] = f"放回背後換之前那一塊：它是之前從材料庫選上去取代{original_face(choice.wall)}的那一筆，不是原牆"
        # 這一區最後帶的散射係數（#1400）不是空的才多這一格，網頁照它寫進這一區；沒有這一格就是這一區不帶（照牆或預設值），
        # 舊材料與舊方案都沒帶，所以回覆跟之前逐位相同。
        # 換回背後換之前的原牆：散射也放回換之前那一份（設計設定記的；舊設計設定沒記就不帶）。
        under = _zone_scattering(scene, choice, item, box, base, None)
        scattering = under if entry is None or change.same_as_original else entry.scattering
        if scattering is not None:
            result["scattering"] = scattering.model_dump(mode="json")
        if (isinstance(change.material, MountedOnWall) or kept_wall) and under is not None:
            # 貼上去之後朝房間的是貼的那一筆，原牆自己的散射另回給設計設定記著，拆掉貼層時放回（Astra 補審 #1109 r2-N2）。
            # 層跟原牆一樣只換散射的也一樣記（逐塊審主線第五步 agy 5B-02：修前沒地方記，改回原牆永遠帶著選的那一份）。
            result["mounted_wall_scattering"] = under.model_dump(mode="json")
        if kept_wall:
            result["kept_wall"] = True
        result.update(_picked_entry(scene, choice, entry, change, kept_wall, record))
        return result

    def _refuse_fixed_on_opening(self, scene: ZoneScene, choice: ZoneChoice, current: SurfaceMaterial,
                                 base: SurfaceMaterial, box: tuple[tuple[float, float], tuple[float, float]]) -> None:
        """門窗那一區沒解鎖時不准挑貼死的構造（#1979）。現在本來就是那一筆的重套不擋（同 ``refuse_off_face`` 的例外），
        讓沒換的那一區不會把整批擋掉；那一區本身由限制檢查標紅。但請求帶了門窗紀錄的，重套也先核紀錄（PR #1997 審查 F2）。
        背後沒重選的也不擋：只有 ``backing`` 那一種真的把材料原樣留著，別種選法帶了 ``keep_backing`` 照擋。"""
        kept = choice.choice == "backing" and choice.keep_backing
        if choice.choice == "original" or kept or choice.material_id is None:
            return
        entry = self._entry(scene.entries, choice.material_id, choice.material_version)
        openings = OpeningScene(scene.scheme.scene.room_m, scene.entries, scene.scheme.scene.plan, lambda: scene.original_walls)
        refused = refuse_fixed_pick(openings, (choice.wall, choice.zone, box), current, base, entry, choice.opening,
                                    already=already_on(current, entry))
        if refused is not None:
            raise ZoneMaterialError(refused)

    def _backing(self, scene: ZoneScene, choice: ZoneChoice, item: SurfaceZone,
                 box: tuple[tuple[float, float], tuple[float, float]], base: Origin,
                 kept: SurfaceMaterial | None, record: str | None) -> dict[str, object]:
        """背後換成材料庫的一筆（#1330）：那一筆整塊放進方案那一區（程式只調它前面的層），原牆另外回給網頁記進設計設定。
        ``kept`` 給了是背後沒重選：方案那一區現在的材料原樣留著。"""
        identifier = cast(str, choice.material_id)
        entry = self._entry(scene.entries, identifier, choice.material_version) if kept is None else None
        label = entry.label if entry is not None else next((row.label for row in scene.entries if row.id == identifier), identifier)
        if kept is None:
            assert entry is not None
            if not already_on(item.material, entry):
                refuse_off_face(entry, choice.wall)
        chosen = kept if kept is not None else fixed_surface(cast(LibraryEntry, entry))
        if chosen is None or isinstance(chosen, MountedOnWall) or (isinstance(entry, ConstructionEntry) and entry.backing == "zone_wall"):
            raise ZoneMaterialError(f"「{label}」要貼在牆上才成立，不能整塊當背後的牆")
        face = original_face(choice.wall)
        wall = base.material
        if isinstance(wall, MountedOnWall):
            raise ZoneMaterialError(f"原方案這一區本身就是貼在{face}上的構造，認不出{face}；原方案請選貼之前的那一份")
        result: dict[str, object] = {
            "material": _MATERIAL.dump_python(chosen, mode="json"), "origin": base.source, "same_as_original": False,
            "note": f"背後換成「{label}」（整塊當{face_itself(choice.wall)}，固定不調），程式只調前面的層；換回{face}會放回原來那一面",
            "backing_entry": identifier, "backing_wall": _MATERIAL.dump_python(wall, mode="json")}
        if choice.replaced_entry is not None and (base.source == "unknown" or (choice.backing_wall is not None and scene.original_walls is None)):
            # 換到背後的那一塊是之前選上去取代牆面的那一筆：紀錄跟著它留著，換回背後時才認得出它不是原牆（#1109 r1-1 審查）。
            result["replaced_entry"] = choice.replaced_entry
        if base.source == "unknown" and record is not None:
            # 換到背後的那一塊是之前選上去的裸構造（選料紀錄）：紀錄跟著它留著，換回背後時才不說成拆出原牆
            # （逐塊審主線第五步複審 H1：修前背後那一步不回紀錄，網頁就拿掉，換回來回「放回原牆」，深度上限與基準都繞過）。
            result["picked_entry"] = record
        # 換之前這一區自己帶的散射（已經換過一次就照設計設定記的那一份），換回時放回（Astra 往前補審 #1185 r2-N2）；
        # 新換上的那一筆整塊朝房間，帶它自己的散射（背後沒重選時方案那一區原樣留著，網頁不動散射）。
        # 沒換過時照原牆那一面的散射（同放回原牆那一條）：這一區貼著一層時方案那一區帶的是貼上去那一筆的，原牆自己的只剩
        # 設計設定記的那一份（Astra 補審 #1109 r2-N2 複審：修前照抄貼上去那一筆的，換回原牆就拿錯）。
        before = _zone_scattering(scene, choice, item, box, base, None)
        if before is not None:
            result["backing_scattering"] = before.model_dump(mode="json")
        if entry is not None and entry.scattering is not None:
            result["scattering"] = entry.scattering.model_dump(mode="json")
        return result

    def _base(self, scene: ZoneScene, choice: ZoneChoice, current: SurfaceMaterial,
              box: tuple[tuple[float, float], tuple[float, float]]) -> tuple[Origin, ConstructionPick | None, str | None]:
        """這一區的原牆、裸構造的身分，和看不出原牆時要留著的選料紀錄（沒有就是 None）。"""
        standalone = dict(scene.standalone)
        if choice.picked_entry in scene.legacy and choice.picked_entry is not None:
            standalone[choice.picked_entry] = scene.legacy[choice.picked_entry]
        pick = construction_pick(current, standalone, choice.picked_entry,
                                 lambda: scene.original_walls, scene.scheme.scene.room_m, choice.wall, choice.zone, box,
                                 scene.scheme.scene.plan)
        # 設計設定記著這一區選過哪一筆、那一筆卻已經不在材料庫：現在的裸構造是選上去的，不是原牆；沒指原方案就看不出原牆，
        # 不准當成原牆（Astra 補審 #1285 第 1 條：再選層序相同、貼在原牆上的那一筆，修前回「一模一樣」、超深的方案過關）。
        gone = (pick is not None and pick.identifier is None and choice.picked_entry is not None
                and isinstance(current, Assembly))
        if pick is not None and (pick.identifier is not None or gone):
            comparison = pick.comparison
            if scene.original_walls is not None and comparison.original is None:
                raise ZoneMaterialError(comparison.reason)
            # 無法證明裸構造是原牆時要明說，否則重選同一筆會把做法默默改成「初始材質」。
            # 選上去的是多層構造（凸進房間的那種，不是門窗）時，那一筆還在材料庫也把紀錄留著：貼上「貼在原牆上」那一筆，
            # 回覆的選料代號是空的，紀錄一丟，下一次拆貼層就回「拆出原牆」（Fable 複審第 4 包 H1：63 mm 一樣繞過 50 mm 上限）。
            # 舊的固定材料（門、窗）照舊不留：交給搜尋時那一塊就是背後的牆。
            if comparison.original is None:
                keep = gone or any(isinstance(entry, ConstructionEntry) and entry.id == choice.picked_entry
                                   and entry.placement != "door_window" for entry in scene.entries)
                return Origin(current, "unknown"), pick, choice.picked_entry if keep else None
            return Origin(comparison.original, "original_scheme"), pick, None
        if isinstance(current, MountedOnWall) and choice.picked_entry is not None and scene.original_walls is None:
            # 貼層背後那一塊是之前選上去的裸構造（選料紀錄還在），不是原牆：拆掉貼層也只拆得出它，照「看不出原牆」講。
            return Origin(current.wall, "unknown"), pick, choice.picked_entry
        under = current.wall if isinstance(current, MountedOnWall) else current
        if choice.replaced_entry is not None and scene.original_walls is None and not isinstance(under, Assembly):
            # 這一塊（或貼層背後那一塊）是之前選上去直接取代牆面的那一筆，不是原牆：不靠它還在不在材料庫、說明改沒改過
            # （Astra 補審第十一批 #1109 r1-1：修前那一筆刪了或改了量測說明，現在的實測阻抗就被當成原牆，「放回原牆」照留它）。
            return Origin(under, "unknown"), pick, None
        return origin(current, scene.original_walls, choice.wall, choice.zone, box, scene.replacements), pick, None

    def change(self, body: ZoneMaterialRequest) -> dict[str, object]:
        scene = self._scene(body.scheme, body.original_scheme_id)
        try:
            return self._one(scene, body)
        except ZoneMaterialError as exc:
            if exc.status != 409:
                raise
            raise ZoneMaterialError(f"{zone_words(body.wall, body.zone, scene.names)}：{exc}", exc.status) from exc

    def batch(self, body: ZoneMaterialBatch) -> dict[str, object]:
        """好幾區一起換：先查同一區有沒有出現兩次，再讀一次方案、材料庫、原方案，每一區照單筆同一套算；
        任何一區不成就整批不成。區名照限制檢查那一套（牆名照表單、區名寫代號），網頁另外用自己的號碼與位置名重寫。"""
        names = draft_wall_words(body.scheme) | CORNER_WORDS
        seen: set[tuple[str, str]] = set()
        for index, choice in enumerate(body.changes):
            if (choice.wall, choice.zone) in seen:
                reason = "同一區在這一批裡出現兩次"
                raise ZoneBatchError(f"{zone_words(choice.wall, choice.zone, names)}：{reason}；{NOTHING_CHANGED}", 400,
                                     index=index, choice=choice, reason=reason)
            seen.add((choice.wall, choice.zone))
        try:
            scene = self._scene(body.scheme, body.original_scheme_id)
        except ZoneMaterialError as exc:
            raise ZoneBatchError(f"{exc}；{NOTHING_CHANGED}", exc.status) from exc
        results = []
        for index, choice in enumerate(body.changes):
            try:
                results.append(self._one(scene, choice))
            except ZoneMaterialError as exc:
                raise ZoneBatchError(f"{zone_words(choice.wall, choice.zone, names)}：{exc}；{NOTHING_CHANGED}", exc.status,
                                     index=index, choice=choice, reason=str(exc)) from exc
        _refuse_unusable_result(body.scheme, body.changes, results, names)
        return {"changes": results}


def _with_results(document: Mapping[str, object], changes: Sequence[ZoneChoice],
                  results: Sequence[Mapping[str, object]]) -> dict[str, object] | None:
    """照網頁套回覆的同一套規則（``zone_overview.js`` applyMethod）把每一區換進方案副本：材料照回覆，回覆帶散射就寫、
    沒帶就拿掉（背後沒重選的區原樣留著）。方案沒有分區清單（六面折成數字）就回 None。"""
    copy = cast(dict[str, object], json.loads(json.dumps(document)))
    scene = cast(Mapping[str, object], copy.get("scene") or {})
    zones = scene.get("surface_zones_by_wall")
    if not isinstance(zones, dict):
        return None
    plan = scene.get("plan")
    corners = plan.get("corner_zones") if isinstance(plan, dict) else None
    for choice, result in zip(changes, results, strict=True):
        # 斜牆分區（#2026 第三棒）換進 ``scene.plan.corner_zones`` 那一角。
        cells = (corners.get(choice.wall) if isinstance(corners, dict) else None) if choice.wall in CORNERS else zones.get(choice.wall)
        cell = next((item for item in cells if isinstance(item, dict) and (item.get("id") or WHOLE_WALL_KEY) == choice.zone),
                    None) if isinstance(cells, list) else None
        if cell is None:
            return None
        cell["material"] = result["material"]
        if "scattering" in result:
            cell["scattering"] = result["scattering"]
        elif not choice.keep_backing:
            cell.pop("scattering", None)
    return copy


def _refuse_unusable_result(document: Mapping[str, object], changes: Sequence[ZoneChoice],
                            results: Sequence[Mapping[str, object]], names: Mapping[str, str]) -> None:
    """整批換完的方案要還是一份過得了檢查的方案，才回成功：換上去會讓整份方案過不了檢查的，批次卻回成功，
    網頁套上去整份方案就卡住、連換回也被拒（Astra 往前補審 #1185 r2-N5）。不過就整批不成，指出第一個換上去就
    不過的那一區。"""
    applied = _with_results(document, changes, results)
    if applied is None:
        return
    try:
        checked_scheme(applied)
    except ValueError:
        pass
    else:
        return
    for index, choice in enumerate(changes):
        alone = _with_results(document, changes[index:index + 1], results[index:index + 1])
        try:
            checked_scheme(alone)
        except ValueError as exc:
            problems = getattr(exc, "problems", ())
            reason = (problems[0].message if problems else str(exc).partition("\n")[0]).removeprefix("Value error, ")
            reason = f"換上去之後方案過不了檢查：{reason}"
            raise ZoneBatchError(f"{zone_words(choice.wall, choice.zone, names)}：{reason}；{NOTHING_CHANGED}", 400,
                                 index=index, choice=choice, reason=reason) from exc
    raise ZoneBatchError(f"這一批一起換上去之後方案過不了檢查；{NOTHING_CHANGED}", 400)


def zone_material_routes(data_dir: Path, lock: AbstractContextManager[object], *, capabilities: CapabilityTable,
                         directivity: DirectivityDefaults) -> list[Route]:
    handlers = ZoneMaterialHandlers(data_dir, lock, capabilities=capabilities, directivity=directivity)

    async def change(request: Request) -> Response:
        try:
            body = ZoneMaterialRequest.model_validate(await request.json())
        except ValueError as exc:  # 格式檢查的 ValidationError 也是 ValueError
            return JSONResponse({"error": request_problem(exc, "換分區材料的請求格式不完整：要有方案、哪一面、哪一區與選了什麼")}, status_code=400)
        try:
            return JSONResponse(await run_in_threadpool(handlers.change, body))
        except ZoneMaterialError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status)

    async def batch(request: Request) -> Response:
        try:
            body = ZoneMaterialBatch.model_validate(await request.json())
        except ValueError as exc:
            general = "一次換好幾區的請求格式不完整：要有方案、至少一區，每一區要有哪一面、哪一區與選了什麼"
            return JSONResponse({"error": f"{request_problem(exc, general)}；{NOTHING_CHANGED}"}, status_code=400)
        try:
            return JSONResponse(await run_in_threadpool(handlers.batch, body))
        except ZoneBatchError as exc:
            return JSONResponse(exc.to_json(), status_code=exc.status)

    return [Route("/api/zone-material", change, methods=["POST"]), Route("/api/zone-material/batch", batch, methods=["POST"])]
