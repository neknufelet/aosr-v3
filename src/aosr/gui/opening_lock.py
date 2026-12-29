"""Phase 3 門窗分區的鎖（#1979）：門窗那一區預設只准可拆的做法（原樣、厚吸音窗簾、軌道活動吸音板，
木門另有門面貼吸音棉或聚酯纖維板，#1985），貼死在門窗上的固定構造要使用者明說解鎖（``OpeningZone.unlocked``）才放行。

怎麼認門窗（看得出一樣就算，沿用 ``plan_corners.opening_matcher`` 照材料種類認，不看分區代號）：設計設定帶了門窗紀錄、
這一區（或貼層背後、換背後之前）的材料是門窗、設計設定記的選料是門窗、或指的原方案同一個位置是門窗。
活動板跟貼死的構造可以是材料庫同一筆，差別只在設計設定有沒有說它做成活動板（``OpeningZone.panel_entries``）。

沒寫准用清單的搜尋區，預設候選是全部可調材料，放在門窗上就是貼死：沒解鎖時收窄成「不貼」加說好的活動板與門面貼棉，舊設計設定照樣開得了；
自己在清單寫了貼死的構造才拒收、點名哪一筆。分區頁標紅與開跑拒收都用 :meth:`OpeningScene.judge` 這一支。

門窗紀錄記的「處置之前那一片」不照單全收（:meth:`OpeningScene.false_original`，第二階段套處置也用同一支）：材料庫認得出不是門窗、
跟這一區現在看得到的門窗（拆掉貼層）對不上、或跟原方案同一個位置看得出的門窗對不上，就拒收。現在掛著厚窗簾或材料庫認不出、
又沒有原方案可以對的照收（自訂的門窗可能已經從材料庫刪了）。
紀錄寫的門／窗種類也核（:meth:`OpeningScene.false_kind`）：跟看得到的那一片對不上就拒收，門面貼棉不准靠它貼到窗上。
紀錄沒寫種類的，現在跟原方案同一個位置看得出一門一窗、或要貼門面而原方案那裡是窗，也拒收。
分區頁換材料（:func:`refuse_fixed_pick`）先把整份紀錄照同一套核過，才看挑的是不是可拆的做法。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

from aosr.config.material_gradient import NONE_TARGET
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shoebox import Room
from aosr.gui.material_names import material_name, registered_entry, replaced_stale
from aosr.gui.material_surfaces import HEAVY_CURTAIN_ID, OPENING_KIND_WORDS, OpeningKind, entry_opening_kind, placement
from aosr.gui.opening_contract import DOOR_FACE_WORDS, OpeningZone, door_only_words, removable_words, wrong_kind_words
from aosr.gui.plan_corners import opening_matcher
from aosr.gui.zone_areas import zone_has_area
from aosr.gui.zone_construction import Bounds, ComparisonWalls, different_from_original, same_build
from aosr.gui.zone_design import WHOLE_WALL_KEY, DesignSettings, ZoneDesign
from aosr.gui.zone_targets import DepthTargets
from aosr.materials.construction_models import Assembly, MountedOnWall, SurfaceMaterial
from aosr.materials.library import (
    ConstructionEntry, LibraryEntry, OptimizableEntry, TunableLayersEntry, builtin_entries, fixed_surface,
)
from aosr.physics.report_plan import RoomPlan
from aosr.physics.report_surfaces import RectangleZone
from aosr.geometry.zone_fill import wall_size_m
from aosr.reporting.scheme import Scheme

_ABSORBING = ("porous", "perforated", "micro_perforated", "slotted")


def _unwrapped(material: SurfaceMaterial) -> SurfaceMaterial:
    return material.wall if isinstance(material, MountedOnWall) else material


def panel_problem(entry: LibraryEntry, wall: str | None = None, *, door_face: bool = False) -> str | None:
    """這一筆能不能做成軌道活動吸音板（``door_face``：貼在門面上）：能回 None，不能回一句白話。兩種同一條檢核：只收材料庫裡
    尺寸定死、貼在牆面用的吸音構造，內建與使用者自己存的都收。"""
    name, cannot = f"「{entry.label}」", "不能貼在門面" if door_face else "不能當活動板"
    if isinstance(entry, OptimizableEntry | TunableLayersEntry):
        return f"{name}的尺寸還要程式調，{cannot}；請先在材料設計器存成尺寸固定的構造"
    found = placement(entry)
    if found.group != "wall":
        return f"{name}不是掛在牆面用的吸音構造（{found.reason}），{cannot}"
    if wall is not None and wall not in found.surfaces:
        return f"{name}不能用在這一面，{cannot}"
    layers = entry.layers if isinstance(entry, ConstructionEntry) else getattr(fixed_surface(entry), "layers", ())
    if not any(layer.kind in _ABSORBING for layer in layers):
        return f"{name}裡面沒有吸音層（棉、孔板、縫板），{cannot}"
    return None


def library_opening_kind(material: SurfaceMaterial | None, library: Sequence[LibraryEntry]) -> OpeningKind | None:
    """這一塊照材料庫看是門還是窗；不是門窗、厚窗簾、或材料庫認不出來回 None。"""
    if material is None or isinstance(material, MountedOnWall) or not opening_matcher(library)(material, None):
        return None
    entry = registered_entry(material, library)
    return None if entry is None else entry_opening_kind(entry)


def _placed_as(material: SurfaceMaterial, entry: LibraryEntry) -> bool:
    """這一區現在放的就是材料庫那一筆（貼在門窗前面的比那幾層，整塊換掉的比整份）。"""
    chosen = fixed_surface(entry)
    if isinstance(material, MountedOnWall):
        layers = entry.layers if isinstance(entry, ConstructionEntry) else chosen.layers if isinstance(chosen, Assembly) else None
        return layers is not None and same_build(material.layers, layers)
    return chosen is not None and same_build(material, chosen)


@dataclass(frozen=True)
class OpeningJudgement:
    """一區判完：是不是門窗、開跑實際用的設定（沒寫清單的搜尋區已收窄）、拒收的每一句。"""

    opening: bool
    setting: ZoneDesign | None
    refusals: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpeningScene:
    """判一份方案的門窗要的：材料庫、房間與平面、指的原方案（要用到才讀）。"""

    room: Room
    entries: tuple[LibraryEntry, ...] = ()
    plan: RoomPlan | None = None
    original: Callable[[], ComparisonWalls | None] = field(default=lambda: None)

    @cached_property
    def library(self) -> tuple[LibraryEntry, ...]:
        return self.entries or builtin_entries()

    @cached_property
    def by_id(self) -> Mapping[str, LibraryEntry]:
        return {entry.id: entry for entry in self.library}

    @cached_property
    def curtain(self) -> LibraryEntry:
        """內建那一筆厚吸音窗簾。每一區都要比，從手上這份材料庫拿（使用者那幾筆不准跟內建同代號）；手上沒有才重讀設定檔，那一次十幾毫秒。"""
        found = self.by_id.get(HEAVY_CURTAIN_ID)
        return found if found is not None else next(entry for entry in builtin_entries() if entry.id == HEAVY_CURTAIN_ID)

    @cached_property
    def _matches(self) -> Callable[[SurfaceMaterial, ZoneDesign | None], bool]:
        return opening_matcher(self.library)

    def is_opening_material(self, material: SurfaceMaterial) -> bool:
        """這一份材料本身就是門、窗，或掛在門窗前面的厚窗簾（貼了一層的不算）。"""
        return not isinstance(material, MountedOnWall) and self._matches(material, None)

    def material_kind(self, material: SurfaceMaterial | None) -> OpeningKind | None:
        """同 :func:`library_opening_kind`，認門窗用這一份判定已經備好的那一支，不每問一次就重讀一次內建材料庫。"""
        if material is None or not self.is_opening_material(material):
            return None
        entry = registered_entry(material, self.library)
        return None if entry is None else entry_opening_kind(entry)

    def _is_curtain(self, material: SurfaceMaterial) -> bool:
        return material == fixed_surface(self.curtain)

    def _scheme_opening(self, wall: str, key: str, box: Bounds | None, material: SurfaceMaterial) -> SurfaceMaterial | None:
        """指的原方案同一個位置的那一片門窗（外面貼了一層的看背後那一塊）；沒指、比不出來、或那裡不是門窗回 None。"""
        compared = different_from_original(self.original(), self.room, wall, key, box, material, self.plan).original
        under = None if compared is None else _unwrapped(compared)
        return under if under is not None and self.is_opening_material(under) else None

    def false_original(self, wall: str, key: str, box: Bounds | None, material: SurfaceMaterial,
                       recorded: SurfaceMaterial) -> str | None:
        """``recorded`` 說是這一區處置之前的那一片門窗，信不信得過：信得過回 None，不行回一句白話。"""
        name = f"「{material_name(recorded, self.library).shown()}」"
        if registered_entry(recorded, self.library) is not None and not self.is_opening_material(recorded):
            return f"門窗紀錄把{name}記成處置之前的門窗，它在材料庫裡不是門窗；請先換回這個開口原本的門或窗，再重選一次門窗處置"
        now = _unwrapped(material)
        if self.is_opening_material(now) and not self._is_curtain(now) and not same_build(now, recorded):
            return (f"門窗紀錄記的處置之前是{name}，跟這一區現在看得到的「{material_name(now, self.library).shown()}」對不上；"
                    "請把紀錄改成現在這一片；門窗真的換過，就拿掉舊紀錄，再重選一次門窗處置")
        known = self._scheme_opening(wall, key, box, material)
        # 原方案當時已經掛了厚窗簾的，看不出窗簾後面是哪一片，不拿窗簾去核。
        if known is None or self._is_curtain(known) or same_build(known, recorded):
            return None
        return (f"門窗紀錄記的處置之前是{name}，跟原方案同一個位置的「{material_name(known, self.library).shown()}」對不上；"
                "請先換回原方案那一片，再重選一次門窗處置；真的改過門窗，就把「原方案」改指改過之後的那一份")

    def false_kind(self, seen: Sequence[SurfaceMaterial | None], record: OpeningZone | None) -> str | None:
        """紀錄寫的是門還是窗，跟看得到的那幾片（``seen``）對不對得上：對得上、沒寫、或都看不出來回 None，不行回一句白話。"""
        if record is None or record.kind is None:
            return None
        for material in seen:
            found = self.material_kind(material)
            if material is not None and found is not None and found != record.kind:
                return wrong_kind_words(record.kind, found, material_name(material, self.library).shown())
        return None

    def kind(self, before: SurfaceMaterial | None, record: OpeningZone | None) -> OpeningKind | None:
        """這一區原本是門還是窗：紀錄有寫照紀錄，沒寫看處置之前那一片；看不出來回 None。"""
        if record is not None and record.kind is not None:
            return record.kind
        return self.material_kind(before)

    def _record_problem(self, wall: str, key: str, box: Bounds | None, material: SurfaceMaterial, record: OpeningZone) -> str | None:
        """紀錄記的那一片與種類信不信得過（先核那一片，再核種類，一次只講一句）：跟現在看得到的、紀錄自己記的、原方案的都要對得上。"""
        if record.original is not None and (false := self.false_original(wall, key, box, material, record.original)) is not None:
            return false
        now, known = _unwrapped(material), self._scheme_opening(wall, key, box, material)
        if record.kind is not None:
            return self.false_kind((now, record.original, known), record)
        return self._unstated_problem(now, known, record)

    def _unstated_problem(self, now: SurfaceMaterial, known: SurfaceMaterial | None, record: OpeningZone) -> str | None:
        """紀錄沒寫是門還是窗（PR #1997 第二輪審查）：現在那一片（``now``）跟原方案那一片（``known``）都看得出、卻一門一窗，
        或要貼門面、原方案那一片卻是窗，回一句白話。沒指原方案、或有一邊認不出來的照收。"""
        was = self.material_kind(known)
        if known is None or was is None:
            return None
        faces = bool(record.door_face_entries()) and was == "window"
        found = self.material_kind(now)
        if found is None or found == was:
            return door_only_words(was) if faces else None
        return (f"這一區現在是{OPENING_KIND_WORDS[found]}（「{material_name(now, self.library).shown()}」），"
                f"原方案同一個位置卻是{OPENING_KIND_WORDS[was]}（「{material_name(known, self.library).shown()}」），"
                f"門窗紀錄沒寫哪一個才對{f'；「{DOOR_FACE_WORDS}」只給門，不能貼到窗上' if faces else ''}。"
                "請先換回原方案那一片，再重選一次門窗處置；真的改過門窗，就把「原方案」改指改過之後的那一份")

    def record_refusal(self, wall: str, key: str, box: Bounds | None, material: SurfaceMaterial, kind: OpeningKind | None,
                       record: OpeningZone) -> str | None:
        """整份紀錄（原本那一片、種類、每一筆活動板與門面貼棉）核一遍，跟 :meth:`judge` 同一套：都對回 None，不對回第一句。"""
        if (false := self._record_problem(wall, key, box, material, record)) is not None:
            return false
        return next(iter(self._declared(record, wall, kind)[1]), None)

    def before(self, wall: str, key: str, box: Bounds | None, material: SurfaceMaterial,
               setting: ZoneDesign | None) -> SurfaceMaterial | None:
        """這一區處置之前的那一片門窗；看不出這一區是門窗回 None。"""
        record = None if setting is None else setting.opening
        if record is not None and record.original is not None:
            return record.original
        under = _unwrapped(material)
        if self._is_curtain(under):
            # 現在掛著厚窗簾、紀錄沒記原本那一片：先看設計設定或原方案認不認得出，都沒有才只能回窗簾本身（#1985）。
            behind = None if setting is None else setting.backing_wall
            if behind is not None and self.is_opening_material(behind):
                return behind
            return self._scheme_opening(wall, key, box, material) or under
        if self.is_opening_material(under):
            return under
        if setting is not None:
            if setting.backing_wall is not None and self.is_opening_material(setting.backing_wall):
                return setting.backing_wall
            replaced = setting.replaced_entry
            if replaced is not None and replaced_stale(material, replaced, self.library):
                replaced = None
            # 記的那一筆是門窗、材料庫裡後來改過內容：現在放的（或貼層背後的）那一塊就是它。
            named = (fixed_surface(self.by_id[code]) for code in (setting.picked_entry, replaced)
                     if code is not None and code in self.by_id)
            if any(chosen is not None and self.is_opening_material(chosen) for chosen in named):
                return under
        return self._scheme_opening(wall, key, box, material)

    def _declared(self, record: OpeningZone | None, wall: str, kind: OpeningKind | None) -> tuple[dict[str, LibraryEntry], list[str]]:
        """說好當活動板、說好貼在門面的構造：能用的（代號 → 那一筆）與不能用的每一句。"""
        if record is None:
            return {}, []
        usable: dict[str, LibraryEntry] = {}
        faces = record.door_face_entries()
        problems: list[str] = [door_only_words(kind)] if faces and kind != "door" else []
        listed = [*((code, False) for code in record.panel_entries()), *((code, True) for code in (faces if kind == "door" else ()))]
        for code, door_face in listed:
            entry = self.by_id.get(code)
            problem = (f"{'門面貼棉' if door_face else '活動板'}指定的「{code}」材料庫裡找不到（可能刪了）" if entry is None
                       else panel_problem(entry, wall, door_face=door_face))
            if entry is None or problem is not None:
                problems.append(f"{problem}；請換一筆吸音構造")
            else:
                usable[code] = entry
        return usable, problems

    def _removable(self, material: SurfaceMaterial, before: SurfaceMaterial | None, panels: Mapping[str, LibraryEntry]) -> bool:
        """這一區現在放的是原樣、厚窗簾，或說好的活動板、門面貼棉嗎。"""
        if any(_placed_as(material, entry) for entry in panels.values()):
            return True
        if isinstance(material, MountedOnWall):
            return False
        if self.is_opening_material(material) or (before is not None and same_build(material, before)):
            return True
        # 只有紀錄說是門窗、沒記原本是哪一片：現在是材料庫認不出的整面阻抗（不是一層層的構造）就當它是原樣。
        return before is None and not isinstance(material, Assembly) and not any(_placed_as(material, entry) for entry in self.library)

    def judge(self, wall: str, key: str, box: Bounds | None, material: SurfaceMaterial | None,
              setting: ZoneDesign | None) -> OpeningJudgement:
        record = None if setting is None else setting.opening
        before = None if material is None else self.before(wall, key, box, material, setting)
        if record is None and before is None:
            return OpeningJudgement(False, setting)
        if record is not None and record.unlocked:
            return OpeningJudgement(True, setting)
        kind = self.kind(before, record)
        false = None if material is None or record is None else self._record_problem(wall, key, box, material, record)
        panels, problems = self._declared(record, wall, kind)
        found = list(problems) if false is None or false in problems else [*problems, false]
        if material is not None and not found and not self._removable(material, before, panels):
            found.append(locked_words(f"現在放的「{material_name(material, self.library).shown()}」", kind))
        if setting is None or setting.mode != "search":
            return OpeningJudgement(True, setting, tuple(found))
        if setting.allowed is None:
            # 可調範圍只跟著可調材料，收窄後用不到，一起拿掉（留著會變成「範圍的材料不在清單裡」的壞設定）。
            # 背後要接這一區原本那一面的構造，引擎還不能整塊當候選（``search_library.zone_wall_words``）：不放進預設清單，
            # 免得整場開不了；使用者自己寫進清單的，限制檢查照講那一句。
            listed = [code for code, entry in panels.items() if not (isinstance(entry, ConstructionEntry) and entry.backing == "zone_wall")]
            return OpeningJudgement(True, setting.model_copy(update={"allowed": (NONE_TARGET, *listed), "ranges": None}), tuple(found))
        # 厚窗簾不會被搜尋自己換上去，另有一句講怎麼放；材料庫裡找不到的、不能用的活動板、門面貼棉也各有自己的一句：都不在這裡說它貼死。
        told = {NONE_TARGET, HEAVY_CURTAIN_ID, *(() if record is None else (*record.panel_entries(), *record.door_face_entries()))}
        fixed = [code for code in dict.fromkeys(setting.allowed) if code not in told and code in self.by_id]
        if fixed:
            found.append(locked_words(f"准用清單裡的{'、'.join(f'「{self.by_id[code].label}」' for code in fixed)}", kind, listed=True))
        return OpeningJudgement(True, setting, tuple(found))


def narrowed_openings(scheme: Scheme, design: DesignSettings | None, targets: DepthTargets,
                      areas: Mapping[str, Mapping[str, float | None]]) -> DesignSettings | None:
    """開跑用的設計設定：沒解鎖、沒寫准用清單的門窗搜尋區補上收窄後的清單（「不貼」加說好的活動板），其餘逐位不動。
    拒收的句子不在這裡丟：開跑前的限制檢查（``zone_limits.saved_refusals``）判的是同一支 :meth:`OpeningScene.judge`。"""
    if design is None:
        return None
    room = scheme.scene.room_m
    read, original_id = targets.read_original, design.original_scheme_id
    scene = OpeningScene(room, targets.entries, scheme.scene.plan,
                         lambda: read(original_id) if read is not None and original_id is not None else None)
    found: dict[str, dict[str, ZoneDesign]] = {}
    for wall, settings in design.zones.items():
        placed = _placed(scheme, wall)
        for key, setting in settings.items():
            if setting.mode != "search" or setting.allowed is not None or not zone_has_area(areas, wall, key):
                continue
            box, material = placed.get(key, (None, None))
            judged = scene.judge(wall, key, box, material, setting).setting
            if judged is not None and judged is not setting:
                found.setdefault(wall, {})[key] = judged
    if not found:
        return design
    return design.model_copy(update={"zones": {wall: {**items, **found.get(wall, {})} for wall, items in design.zones.items()}})


def _placed(scheme: Scheme, wall: str) -> dict[str, tuple[Bounds, SurfaceMaterial]]:
    """一面每一區的框與材料。斜牆分區（#2026 第三棒）住在 ``scene.plan.corner_zones``、每一區都是矩形，照同一套門窗判法。"""
    plan = scheme.scene.plan
    corners = {str(name): cells for name, cells in ((plan.corner_zones if plan is not None else None) or {}).items()}
    if wall in corners:
        return {cell.id: ((cell.u_m, cell.v_m), cell.material) for cell in corners[wall]}
    if wall in CORNERS:
        return {}
    width, height = wall_size_m(scheme.scene.room_m, wall)
    return {zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY:
            ((zone.u_m, zone.v_m) if isinstance(zone, RectangleZone) else ((0.0, width), (0.0, height)), zone.material)
            for zone in (scheme.scene.surface_zones_by_wall or {}).get(wall, ())}


def locked_words(what: str, kind: OpeningKind | None = None, *, listed: bool = False) -> str:
    """貼死在門窗上的那一句：哪一筆、為什麼不行、可以改成什麼、真的要封窗怎麼辦。"""
    choices = removable_words(kind)
    fix = "請從清單拿掉（只留「不貼」就是原樣）" if listed else f"請改成{choices}"
    return (f"這一區是門窗，預設只准可拆的做法（{choices}）：{what}是固定貼死的做法，裝上去門窗就打不開了。{fix}；"
            "確定要把門窗封起來，才把這一區解鎖")


def refuse_fixed_pick(scene: OpeningScene, place: tuple[str, str, Bounds], current: SurfaceMaterial, base: SurfaceMaterial,
                      entry: LibraryEntry, record: OpeningZone | None, *, already: bool = False) -> str | None:
    """在分區頁替一區（``place``：哪一面、區代號、座標）挑材料（指定或當背後）：這一區是門窗、沒解鎖、挑的不是可拆的做法就回一句，
    否則 None。``current`` 是方案現在那一區，``base`` 是換上去之後背後的那一面。

    帶了門窗紀錄就先核整份紀錄：別的格子填錯的，不因為挑的是門窗、窗簾或說好的活動板就放行。``already``（現在本來就是那一筆，重套）
    只免掉「貼死」那一句，紀錄照核。"""
    if record is not None and record.unlocked:
        return None
    shown = [_unwrapped(material) for material in (current, base)]
    if record is None and not any(scene.is_opening_material(material) for material in shown):
        return None
    # 紀錄沒寫種類的，看紀錄記的那一片、現在那一片、背後那一面：只要有一片看得出是窗就不當門，門面貼棉會貼到窗上。
    seen = (*shown, None if record is None else record.original)
    kinds = {scene.kind(material, record) for material in seen}
    kind: OpeningKind | None = "window" if "window" in kinds else "door" if "door" in kinds else None
    if record is not None:
        wall, key, box = place
        if (refused := scene.record_refusal(wall, key, box, current, kind, record)) is not None:
            return refused
        if entry.id in (*record.panel_entries(), *record.door_face_entries()):
            return None
    chosen = fixed_surface(entry)
    if already or (chosen is not None and scene.is_opening_material(chosen)):
        return None
    return locked_words(f"「{entry.label}」", kind)


def refuse_claimed_wall(scene: OpeningScene, current: SurfaceMaterial, claimed: SurfaceMaterial,
                        record: OpeningZone | None) -> str | None:
    """換材料的請求自己帶來「背後換之前那一面」（``claimed``）、又沒有原方案可以對（#1985）：這一區是沒解鎖的門窗、
    那一面不是門窗，就回一句拒收，不然照它放回去等於把門窗換成牆；是門窗、種類卻跟看得到的（看不出才照紀錄）相反，也拒收。信得過回 None。

    材料庫認不出的那一面（自訂門窗可能已經刪了）只在兩種情形收：方案裡現在就是它；或紀錄記的正是它、而且現在看不到別的門窗。
    紀錄也是送來的，所以現在明明看得到一片門窗時，紀錄不能替它作保。"""
    if record is not None and record.unlocked:
        return None
    under = _unwrapped(current)
    seen = scene.is_opening_material(under)
    if record is None and not seen:
        return None
    if scene.is_opening_material(claimed):
        known = scene.material_kind(under) or scene.kind(None if record is None else record.original, record)
        found = scene.material_kind(claimed)
        return None if known is None or found is None or known == found else (
            f"這一區是{OPENING_KIND_WORDS[known]}，送來的「背後換之前那一面」卻是「{material_name(claimed, scene.library).shown()}」，"
            f"是{OPENING_KIND_WORDS[found]}；照它放回去就換成另一種了，所以沒有換。請在上面「原方案」選還看得到原本門窗的那一份，"
            "或直接指定原本的門窗")
    hidden = not seen or scene.material_kind(under) is None
    recorded = record is not None and record.original is not None and same_build(record.original, claimed)
    if registered_entry(claimed, scene.library) is None and (same_build(under, claimed) or (recorded and hidden)):
        return None
    return (f"這一區是門窗，送來的「背後換之前那一面」卻是「{material_name(claimed, scene.library).shown()}」，不是門窗；照它放回去門窗就變成牆了，"
            "所以沒有換。請在上面「原方案」選還看得到原本門窗的那一份，或直接指定原本的門窗；確定要把門窗封起來，才把這一區解鎖")
