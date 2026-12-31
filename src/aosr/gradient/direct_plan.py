"""直接求解一場搜尋的設定：方案、材料庫與每一片的做法 → 起跑設計與每一片換得到哪些材料（#2208 M2）。

命令列開跑、接續、終點與網頁預覽都走 :func:`search_setup` 這一支，所以四個地方看到的是同一組設定。起跑設計、准用清單、可調範圍、
深度上限與左右成對照 :func:`aosr.gradient.start_config.start_configuration`，這裡不另寫規則。

要搜的片牆上已經貼著一層時（採用過一次最佳化的方案），先拆回背後那面原牆再開始（:func:`bare_start`，#2260）：新材料取代舊的那一層，
不往上再疊。固定的片原樣留著；方案檔不改。

網頁行程在預覽時就叫這一支，所以**不准載入 JAX**，也不切網格、不求解。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple, Protocol

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.directivity_defaults import DirectivityDefaults, load_directivity_defaults
from aosr.config.material_gradient import (
    MOUNT_ON_WALL, NONE_TARGET, SCHEME_MATERIAL, MaterialGradientSettings, Mount, load_material_gradient_settings, with_max_steps,
)
from aosr.config.paths import config_path
from aosr.geometry.patch_keys import BoundaryKey, PatchKey, surface_id
from aosr.gradient.depth_fit import ZoneRange, family_fit, narrowed_family
from aosr.gradient.fixed_surfaces import (
    expanded_allowed_targets, expanded_fixed_surfaces, expanded_max_depths, expanded_ranges, fixed_targets_of,
)
from aosr.gradient.start_config import presets_table, start_configuration
from aosr.gradient.surface_design import SurfaceDesign, design_template_material
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import FixedEntry
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import (
    PresetMaterial, SearchMaterials, fixed_candidates, read_snapshot_entries, refuse_family_clash, with_user_materials,
)
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone
from aosr.reporting.scheme import Scheme, load_scheme
from aosr.reporting.scheme_coordinates import (
    PairInputs, scheme_absent_patches, scheme_narrow_patches, scheme_patch_keys, scheme_points, wall_materials_from_inputs,
)
from aosr.reporting.stage_three_plan import checked_corner_ties, pinned_corner_materials
from aosr.reporting.validation import checked_scheme_inputs

MOUNTED_TEXT: Final = "這裡已經貼著材料，不能再貼一層；要搜尋請用還沒貼東西的那一份方案"
NOTHING_IN_ROOM_TEXT: Final = ("這一區在房間裡沒有牆面（整塊在切角外，或窄到併進隔壁）；要搜尋的區都是這樣，沒有一區可以搜。"
                               "請把房間裡的區改成最佳化材料")


class UnsupportedDirectScheme(ValueError):
    """直接求解排不出來的方案或材料；訊息講是哪一樣。``surface`` 是出在哪一片（面片代號），畫面自己換成牆名。"""

    def __init__(self, text: str, surface: str | None = None) -> None:
        super().__init__(text if surface is None else f"{surface}：{text}")
        self.text, self.surface = text, surface


class SearchInputs(Protocol):
    """排一場搜尋要的全部輸入；開跑請求與 ``project.json`` 各自都有這幾格。"""

    @property
    def settings_path(self) -> str: ...
    @property
    def capabilities_path(self) -> str: ...
    @property
    def purpose(self) -> str: ...
    @property
    def presets(self) -> tuple[str | None, ...]: ...
    @property
    def mount(self) -> Mount: ...
    @property
    def fixed_surfaces(self) -> dict[str, str]: ...
    @property
    def max_depths(self) -> dict[str, float]: ...
    @property
    def max_steps(self) -> int | None: ...
    @property
    def materials_path(self) -> str | None: ...
    @property
    def materials_sha256(self) -> str | None: ...
    @property
    def allowed_targets(self) -> dict[str, tuple[str, ...]]: ...
    @property
    def ties(self) -> tuple[tuple[str, str], ...]: ...
    @property
    def ranges(self) -> dict[str, dict[str, ZoneRange]]: ...


class SearchRoom(NamedTuple):
    """照用途核過的方案：每一對喇叭座位的輸入（鍵是「喇叭、座位」）、每一片的代號與它原本的牆。``absent`` 是方案寫了、房間裡卻
    沒有牆面的那幾片（整塊落在切角外，或窄到併進隔壁）：不搜、不排切面（#2243）。``narrow`` 是房間裡看得到、卻窄到撐不起貼材的
    那幾片（併進隔壁的也在內，整塊在切角外的不算）：有厚度的材料放上去，正式 04 會拒收。"""

    scheme: Scheme
    scored: Scheme
    pairs: PairInputs
    names: dict[PatchKey, str]
    kept: dict[BoundaryKey, SurfaceMaterial]
    absent: frozenset[str]
    narrow: frozenset[str]


class SearchSetup(NamedTuple):
    """一場搜尋的設定。各表都展開到面片：``fixed`` 是不搜的片（連同交給搜尋、房間裡卻沒有牆面的）、``caps`` 是個案深度上限、
    ``allowed`` 是准用清單。"""

    room: SearchRoom
    settings: MaterialGradientSettings
    table: tuple[PresetMaterial, ...]
    designs: tuple[SurfaceDesign, ...]
    mount: Mount
    fixed: dict[str, str]
    caps: dict[str, float]
    allowed: dict[str, tuple[str, ...]]
    ties: tuple[tuple[str, str], ...]
    ranges: dict[str, dict[str, ZoneRange]]

    @property
    def materials(self) -> SearchMaterials:
        return SearchMaterials(self.settings, self.table, ())

    @property
    def starts(self) -> dict[str, str | None]:
        """要搜的片 → 起跑的構造；None 是從原本的牆開始。"""
        return {design.surface_id: design.preset_id for design in self.designs if design.surface_id not in self.fixed}

    @property
    def placed(self) -> dict[str, SurfaceMaterial]:
        """不搜的片放的是什麼材料。"""
        found = {design.surface_id: design_template_material(design) or design.kept_material
                 for design in self.designs if design.surface_id in self.fixed}
        return {name: material for name, material in found.items() if material is not None}


def product_tables(capabilities_path: Path) -> tuple[CapabilityTable, DirectivityDefaults]:
    return load_capabilities(capabilities_path), load_directivity_defaults(config_path("directivity_defaults.toml"))


def _zones_of(scheme: Scheme) -> dict[str, SurfaceZone]:
    """面片代號 → 方案那一區：六面外框（整面一區就是牆名），接著切了分區的斜牆。"""
    plan = scheme.scene.plan
    walls: list[tuple[str, Sequence[SurfaceZone]]] = [*(scheme.scene.surface_zones_by_wall or {}).items()]
    walls += [] if plan is None else [(str(corner), cells) for corner, cells in (plan.corner_zones or {}).items()]
    return {f"{wall}@{zone.id}" if isinstance(zone, RectangleZone) else wall: zone for wall, zones in walls for zone in zones}


def lined_surfaces(scheme: Scheme) -> tuple[str, ...]:
    """方案裡已經貼著一層（貼在原牆上）、房間裡也真的有牆面的那幾片。沒有牆面的（整塊在切角外、窄到併進隔壁）交給搜尋也不會搜，
    照固定的片辦（:func:`_tables_in_room`）：貼著的不拆，撐不起貼材的窄區照舊在開跑前點名。"""
    lined = [name for name, zone in _zones_of(scheme).items() if isinstance(zone.material, MountedOnWall)]
    if not lined:
        return ()
    try:
        absent = {surface_id(key) for key in scheme_absent_patches(scheme)}
    except ValueError:  # 房間殼排不出來：後面核方案那一步自己會講原因
        absent = set()
    return tuple(name for name in lined if name not in absent)


def without_linings(scheme: Scheme, walls: Mapping[str, MaterialScattering | None]) -> Scheme:
    """``walls`` 點名的片拆掉貼上去的那一層、換回背後那面原牆；值是原牆自己的散射係數（貼著的時候那一片帶的是貼層的），None 是沒帶。
    只拆一層，沒點名的片一格都不動；沒有可拆的就交回同一個物件。"""
    found = _zones_of(scheme)
    bare = {name: zone.model_copy(update={"material": zone.material.wall, "scattering": walls[name]})
            for name, zone in found.items() if name in walls and isinstance(zone.material, MountedOnWall)}
    if not bare:
        return scheme

    def laid(wall: str, zones: Sequence[SurfaceZone]) -> tuple[SurfaceZone, ...]:
        return tuple(bare.get(f"{wall}@{zone.id}" if isinstance(zone, RectangleZone) else wall, zone) for zone in zones)

    scene, plan = scheme.scene, scheme.scene.plan
    changes: dict[str, object] = {"surface_zones_by_wall": {
        wall: laid(wall, zones) for wall, zones in (scene.surface_zones_by_wall or {}).items()} or None}
    if plan is not None and plan.corner_zones:
        changes["plan"] = plan.model_copy(update={"corner_zones": {
            corner: laid(str(corner), cells) for corner, cells in plan.corner_zones.items()}})
    # 整份重新驗過：拆完六面都是固定阻抗時，方案格式自己折回六個數字，跟從沒貼過的那一份同一種寫法。
    return Scheme.model_validate(scheme.model_copy(update={"scene": scene.model_copy(update=changes)}).model_dump())


def bare_start(scheme: Scheme, inputs: SearchInputs) -> Scheme:
    """貼在原牆上的搜尋從哪一份方案開始：要搜的片已經貼著一層就拆回原牆，固定的片原樣。不用拆就是同一個物件。
    方案檔沒寫貼層背後那面牆自己的散射，拆回來的照那一面牆的；網頁另有紀錄，先照紀錄放回再叫這一支（``gradient_plan.wall_start``）。"""
    lined = lined_surfaces(scheme) if inputs.mount == MOUNT_ON_WALL else ()
    if not lined:
        return scheme
    fixed = expanded_fixed_surfaces(inputs.fixed_surfaces, tuple(surface_id(key) for key in scheme_patch_keys(scheme)))
    return without_linings(scheme, {name: None for name in lined if name not in fixed})


def checked_room(scheme: Scheme, *, capabilities: CapabilityTable, directivity: DirectivityDefaults, purpose: str) -> SearchRoom:
    """方案照正式評分的驗證核過，讀出每一片原本的牆。切了角卻沒給材料的斜牆照那一側側牆補上，跟網頁存方案那一支同一條。"""
    pinned = pinned_corner_materials(scheme, capabilities=capabilities, directivity=directivity)
    # 求解結果的聲源照方案喇叭的次序，評分要同一個次序。
    channels = {channel.speaker_id: channel for channel in pinned.channel_group.channels}
    group = pinned.channel_group.model_copy(update={"channels": tuple(channels[name] for name in scheme_points(pinned)[0])})
    scored = pinned.model_copy(update={"purpose": purpose, "channel_group": group})
    _, pairs = checked_scheme_inputs(scored, capabilities=capabilities, directivity=directivity)
    kept = wall_materials_from_inputs(scored, next(iter(pairs.values()))[1])
    return SearchRoom(pinned, scored, pairs, {key: surface_id(key) for key in scheme_patch_keys(pinned)}, kept,
                      frozenset(surface_id(key) for key in scheme_absent_patches(pinned)),
                      frozenset(surface_id(key) for key in scheme_narrow_patches(pinned)))


def scheme_surfaces(path: Path) -> list[str]:
    """方案檔裡每一片的代號，照面片的順序。"""
    return [surface_id(key) for key in scheme_patch_keys(load_scheme(path))]


def snapshot_materials(inputs: SearchInputs) -> SearchMaterials:
    """設定檔的家族＋材料快照的家族，步數上限與准用清單的固定材料也照這一場的輸入接好。"""
    base = load_material_gradient_settings(Path(inputs.settings_path))
    if (inputs.materials_path is None) != (inputs.materials_sha256 is None):
        raise ValueError("材料快照的位置與摘要要一起給")
    user_fixed: tuple[FixedEntry, ...] = ()
    if inputs.materials_path is None or inputs.materials_sha256 is None:
        found = SearchMaterials(base, presets_table(), ())
    else:
        snapshot = read_snapshot_entries(Path(inputs.materials_path), inputs.materials_sha256)
        refuse_family_clash(base, snapshot.materials)
        found, user_fixed = with_user_materials(base, presets_table(), snapshot.materials), snapshot.fixed
    return this_run(found, inputs, user_fixed)


def this_run(found: SearchMaterials, inputs: SearchInputs, user_fixed: Sequence[FixedEntry]) -> SearchMaterials:
    """這一場另外指定的：步數上限換掉；准用清單裡的固定材料接在構造清單後面。"""
    if inputs.max_steps is not None:
        found = found._replace(settings=with_max_steps(found.settings, inputs.max_steps))
    targets = fixed_targets_of(inputs.allowed_targets)
    if targets:
        found = found._replace(presets=(*found.presets, *fixed_candidates(targets, found.presets, user_fixed)))
    return found


class _Tables(NamedTuple):
    """固定、深度上限、准用清單與可調範圍四張表。"""

    fixed: dict[str, str]
    caps: dict[str, float]
    allowed: dict[str, tuple[str, ...]]
    ranges: dict[str, dict[str, ZoneRange]]


def _tables_in_room(absent: frozenset[str], inputs: SearchInputs, names: tuple[str, ...]) -> _Tables:
    """交給搜尋、房間裡卻沒有牆面的片改成固定在方案的材料：換它的材料分數一點都不變，留在名單裡只會擠掉真的候選。
    固定的片不准有上限、清單與範圍，所以那三張表也不帶它；沒有這種片就整份原樣。要搜的全是這種片就拒收。"""
    fixed = expanded_fixed_surfaces(inputs.fixed_surfaces, names)
    gone = [name for name in names if name in absent and name not in fixed]
    if not gone:
        return _Tables(inputs.fixed_surfaces, inputs.max_depths, inputs.allowed_targets, inputs.ranges)
    if len(fixed) + len(gone) == len(names):
        raise UnsupportedDirectScheme(NOTHING_IN_ROOM_TEXT, gone[0])

    def kept[V](table: dict[str, V]) -> dict[str, V]:
        return {name: value for name, value in table.items() if name not in gone}

    return _Tables(fixed | dict.fromkeys(gone, SCHEME_MATERIAL), kept(expanded_max_depths(inputs.max_depths, names)),
                   kept(expanded_allowed_targets(inputs.allowed_targets, names)), kept(expanded_ranges(inputs.ranges, names)))


def search_setup(room: SearchRoom, inputs: SearchInputs, materials: SearchMaterials) -> SearchSetup:
    """每一片怎麼開始、換得到什麼；任何一格對不上就拒收，訊息講是哪一片。``materials`` 是 :func:`this_run` 接好的那一份。
    交給搜尋、房間裡卻沒有牆面的片一律當固定（:func:`_tables_in_room`）；左右成對的點到它就照固定面拒收，不默默拆開。"""
    names = tuple(room.names.values())
    if len(inputs.presets) != len(names):
        raise ValueError(f"起跑清單要給 {len(names)} 片（{'、'.join(names)}），收到 {len(inputs.presets)} 個")
    given = _tables_in_room(room.absent, inputs, names)
    fixed = expanded_fixed_surfaces(given.fixed, names)
    if inputs.mount == MOUNT_ON_WALL:
        for key, wall in room.kept.items():
            if isinstance(wall, MountedOnWall) and surface_id(key) not in fixed:
                raise UnsupportedDirectScheme(MOUNTED_TEXT, surface_id(key))
    designs, allowed = start_configuration(
        room.kept, materials.settings, materials.presets, inputs.presets, mount=inputs.mount, fixed=given.fixed,
        caps=given.caps, allowed=given.allowed, ties=inputs.ties, ranges=given.ranges)
    scene = room.scheme.scene
    checked_corner_ties(scene.plan, scene.room_m, inputs.ties)  # 斜牆分區只准左右對稱成對
    return SearchSetup(room, materials.settings, materials.presets, designs, inputs.mount,
                       fixed, expanded_max_depths(given.caps, names), allowed,
                       inputs.ties, expanded_ranges(given.ranges, names))


def planned(scheme: Scheme, inputs: SearchInputs) -> SearchSetup:
    """方案＋輸入 → 設定，一次做完：要搜的片先拆回原牆（:func:`bare_start`），再核方案、排設定。"""
    capabilities, directivity = product_tables(Path(inputs.capabilities_path))
    return search_setup(checked_room(bare_start(scheme, inputs), capabilities=capabilities, directivity=directivity, purpose=inputs.purpose), inputs,
                        snapshot_materials(inputs))


def reachable_targets(setup: SearchSetup) -> dict[str, tuple[str, ...]]:
    """每一片真的換得到的目標。清單寫了就是清單；沒寫是全部家族與不貼，扣掉在深度上限之下放不下的（換樣板那一段也不會試它）。"""
    found = {}
    for name in setup.starts:
        cap, narrowed = setup.caps.get(name, math.inf), setup.ranges.get(name, {})
        fits = {family.id: family_fit(family if family.id not in narrowed else narrowed_family(family, narrowed[family.id]), cap).usable
                for family in setup.settings.family}
        listed: Sequence[str] = setup.allowed.get(name, (*fits, NONE_TARGET))
        found[name] = tuple(target for target in listed if fits.get(target, True))
    return found
