"""第三階段梯度搜尋吃材料庫（#1082 段 2-3a）：使用者的可最佳化材料接成搜尋家族；不載入 JAX。

內建材料就是產品設定檔本身（``builtin_entries`` 由 ``construction_presets.toml`` 與 ``material_gradient.toml`` 生成），
所以搜尋設定與構造預設清單照設定檔原樣讀，這裡只把**使用者**材料庫裡的可最佳化材料一筆一個家族**接在後面**：
沒有使用者可最佳化材料時，設定、清單、指紋與資料夾名一個位元都不動。

一筆使用者可最佳化材料 → 一個家族：
- 家族代號＝材料代號；它唯一的構造預設代號也是材料代號（材料庫已保證代號跟內建的都不撞），構造是
  :func:`~aosr.materials.library.template_assembly`（初值排法、剛背）——同一份當起跑樣板也當換樣板構造。
- 合法厚度：能調的是產品厚度；不能調的只有初值那一個。空腔範圍照材料；沒有空腔這一格是 (0, 0)。
  空腔下限要是 0 或至少這一場的最小空腔（設定檔 ``[export] min_cavity_m``，#1234）：比它薄的匯出時整層拿掉，
  交出去的構造會違反材料頁那一份範圍，所以接成家族之前就點名拒收（判法 ``ExportSettings.cavity_floor_problem``）。
- 總深度上限：材料自己寫了就用它；沒寫用層自己排得出的最深（多孔最厚＋空腔最深）。個案上限跟它取嚴是 2-4 的事。
- 空腔初值空白或 0：樣板沒有空氣層，這一場搜尋**不調它的空腔**（跟內建 24K、96K 同一條規則），:func:`cavity_notes` 照實寫出來。
- 使用者材料不准掛構造預設（``preset_members``／``template_preset`` 只給內建材料對應舊家族用）：填了就拒收、點名哪一格；
  填的代號不存在另外講明。

可調多層構造（#1200，現在只有可調 VPR）也一筆一個家族接在後面（#1564 第 3 支，:func:`vpr_search_family`）：背襯厚度是棉厚那一格
（合法厚度＝背襯產品規格，不調就只有初值），沒有空腔；鋼板的板重換成板厚（除以鋼板密度）當其他可調參數，樣板那一片鋼板
寫上板厚（板重跟著板厚等比例走）；固定前層與板重不調時的鋼板記成不調的層深度。材料庫沒有可調 VPR 時設定、清單、指紋、快照
一個位元都不動。

固定材料只能整塊選或不選，不能當搜尋家族微調：起跑或網頁選的家族填了固定材料的代號就拒收。
固定材料當換樣板候選、每區准用清單、實測固定材料進搜尋在 2-3b：准用清單點名的固定材料用 ``fixed:<代號>`` 這個目標
整塊換上（:func:`fixed_candidates`），使用者的那幾筆也進快照（v2）。

快照：搜尋資料夾存一份 ``materials.json``（只放接成家族的那幾筆，正規化 JSON），整份 SHA-256 進資料夾名與 ``project.json``；
接續、報告、終點一律讀資料夾裡那份，不讀網頁資料夾裡現在的材料庫。
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Annotated, Final, Literal, NamedTuple, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aosr.config.material_gradient import (
    DEPTH_FIELD, ExportSettings, ExtraVariableSettings, FamilySettings, MaterialGradientSettings,
)
from aosr.materials.construction_models import Assembly, BoardLayer, MeasuredImpedance, PorousLayer
from aosr.materials.library import (
    BASIS_LABELS, ConstructionEntry, FixedEntry, LibraryEntry, OptimizableEntry, TunableLayersEntry, fixed_surface, impedance_basis,
    load_user_library, template_assembly, untuned_depth_m,
)
from aosr.materials.scattering import MaterialScattering

SNAPSHOT_VERSION: Final = "aosr.material_gradient_materials.v1"
# v2（#1082 段 2-3b）：快照裡另有准用清單點名的使用者固定材料；只在有那種材料時寫，沒有照舊寫 v1（逐位不變）。
SNAPSHOT_VERSION_WITH_FIXED: Final = "aosr.material_gradient_materials.v2"
SNAPSHOT_FILE: Final = "materials.json"
_LOG = logging.getLogger(__name__)


class PresetMaterial(Protocol):
    """搜尋要的構造預設只讀兩格：代號與材料內文（:class:`~aosr.config.construction_presets.ConstructionPreset` 也合）。"""

    @property
    def id(self) -> str: ...

    @property
    def material(self) -> dict[str, object]: ...


class LibraryPreset(BaseModel):
    """使用者可最佳化材料生成的構造：代號＝材料代號、材料＝初值排法（剛背多層構造）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    material: dict[str, object]
    # 材料庫那一筆自己帶的散射係數：搜尋放上這一種的那一片評分與匯出都用它（同固定候選 FixedCandidate，#1400；
    # 逐塊審主線第二步「構造與實測輸入」高 2-04：修前只帶構造，評分照方案原牆那一區的散射）。沒帶是 None、不寫出來，
    # 沒帶散射的材料快照逐位不變。
    scattering: MaterialScattering | None = Field(default=None, exclude_if=lambda value: value is None)


SearchEntry: TypeAlias = OptimizableEntry | TunableLayersEntry
"""接成搜尋家族的使用者材料：可最佳化材料（可帶前面的層）與可調 VPR（#1564）。"""
_SnapshotEntry: TypeAlias = Annotated[SearchEntry, Field(discriminator="kind")]


class MaterialsRefused(ValueError):
    """材料庫接不進搜尋；訊息是給人看的白話，點名哪一筆、哪一格。"""


class SearchMaterials(NamedTuple):
    """這一場搜尋的材料：搜尋設定（設定檔的家族在前、使用者的接在後）、構造清單（同樣接在後）、接進來的使用者材料。"""

    settings: MaterialGradientSettings
    presets: tuple[PresetMaterial, ...]
    entries: tuple[SearchEntry, ...]


class MaterialsSnapshot(BaseModel):
    """搜尋資料夾裡的 ``materials.json``（v1：只有接成家族的可最佳化材料，2-3a 寫的舊資料夾照讀）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    format_version: Literal["aosr.material_gradient_materials.v1"]
    materials: tuple[_SnapshotEntry, ...]


class MaterialsSnapshotWithFixed(BaseModel):
    """v2：接成家族的可最佳化材料（在前、順序照材料庫）＋准用清單點名的使用者固定材料（在後、照代號排）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    format_version: Literal["aosr.material_gradient_materials.v2"]
    materials: tuple[_SnapshotEntry, ...]
    fixed: tuple[FixedEntry, ...] = Field(min_length=1)


class FixedCandidate(BaseModel):
    """准用清單裡一個固定材料目標的構造：代號是目標字串 ``fixed:<材料代號>``、材料是那份完整牆面材料（物理格式）。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    material: dict[str, object]
    # 材料庫那一筆自己帶的散射係數（#1400）：換上去的那一片評分與匯出都用它（Astra 補審 #1103 r2-N2＝#1121 r2-N4）；
    # 沒帶是 None、不寫出來，沒帶散射的材料快照與資料夾名逐位不變。
    scattering: MaterialScattering | None = Field(default=None, exclude_if=lambda value: value is None)


def _name(entry: LibraryEntry) -> str:
    return f"材料「{entry.label}」（{entry.id}）"


def preset_links_fix(label: str) -> str:
    """材料庫裡已經有一筆掛了構造預設的使用者可最佳化材料（#1468 N-03：修前網頁存檔收下）時，拒收句教的修法：只寫畫面上
    真的有的路、按鈕照畫面上的字，不提改檔——設計器打開直接存一次會丟掉這兩格；或複製（複本不帶這兩格）再刪舊的。
    開跑與材料頁存檔兩句共用。"""
    return (f"請在材料頁打開「{label}」直接儲存一次就會修好（或在清單上按「複製去改」、在設計器按「複製一份」存成新的，"
            "再刪掉舊的）")


def read_user_entries(path: Path) -> tuple[LibraryEntry, ...]:
    """使用者材料庫；檔案不在是空的，讀不進來照講原因拒收（不當成空的）。"""
    try:
        return load_user_library(path)
    except (OSError, ValueError, ValidationError) as error:
        raise MaterialsRefused(f"使用者材料庫 {path} 讀不進來，搜尋不開：{error}") from error


def _family(entry: OptimizableEntry, known_presets: frozenset[str],
            export: ExportSettings, *, all_required: bool) -> tuple[FamilySettings, LibraryPreset]:
    for field, ids in (("preset_members（屬於這組的構造預設）", entry.preset_members),
                       ("template_preset（換樣板構造）", () if entry.template_preset is None else (entry.template_preset,))):
        missing = [item for item in ids if item not in known_presets]
        if missing:
            raise MaterialsRefused(f"{_name(entry)}的 {field} 填了不存在的構造預設代號 {missing}，搜尋不開；"
                                   f"{preset_links_fix(entry.label)}，再開搜尋")
        if ids:
            scope = "材料庫裡有這一筆，不管這次方案有沒有選它，搜尋都開不了。" if all_required else ""
            raise MaterialsRefused(f"{_name(entry)}的 {field} 有填：使用者材料不能掛構造預設（這兩格只給內建材料對應舊家族用）；"
                                   f"{scope}{preset_links_fix(entry.label)}，再開搜尋")
    porous, cavity = entry.porous_thickness, entry.cavity
    if cavity is not None:
        floor = export.cavity_floor_problem(float(cavity.range_m[0]), adjustable=cavity.adjustable)
        if floor is not None:
            where = "空腔範圍" if cavity.adjustable else "空腔"
            raise MaterialsRefused(f"{_name(entry)}的{floor}；請到材料頁改那份材料的{where}，搜尋不開")
    thicknesses = porous.choices_m if porous.choices_m is not None else (float(entry.porous.thickness_m),)
    initial_cavity = None if cavity is None or not cavity.initial_m else float(cavity.initial_m)
    depth = entry.max_total_depth_m if entry.max_total_depth_m is not None else entry.depth_bounds()[1]
    preset = library_preset(entry)
    # 前面的層（#1564）：列了的格子接成家族的其他可調參數（樣板層號＝前面的層號＋1），不調的層的深度記成固定深度。
    extra = tuple(ExtraVariableSettings(layer=item.layer + 1, field=item.field, range_m=item.range, choices_m=item.choices,
                                        initial_m=item.initial) for item in entry.front_variables)
    fixed = untuned_depth_m(entry.front, {item.layer for item in extra if item.counts_depth})
    try:
        family = FamilySettings(id=entry.id, presets=(entry.id,), thicknesses_m=tuple(float(value) for value in thicknesses),
                                cavity_range_m=(0.0, 0.0) if cavity is None else (float(cavity.range_m[0]), float(cavity.range_m[1])),
                                max_total_depth_m=float(depth), template_preset=entry.id,
                                initial_thickness_m=float(entry.porous.thickness_m), initial_cavity_m=initial_cavity,
                                extra=extra, fixed_depth_m=fixed)
    except ValidationError as error:
        raise MaterialsRefused(f"{_name(entry)}接不成搜尋家族：{error}") from error
    return family, preset


def vpr_search_family(entry: TunableLayersEntry) -> tuple[FamilySettings, LibraryPreset]:
    """一筆可調 VPR → 搜尋家族與樣板（#1564 第 3 支）：背襯厚度是棉厚那一格（合法厚度＝背襯產品規格，不調只有初值），沒有空腔；
    鋼板的板重換成板厚（除以鋼板密度）當其他可調參數，下限不准到零（材料庫那一筆已驗過板重下限大於 0）；樣板是
    :meth:`~aosr.materials.library.TunableLayersEntry.search_layers`（鋼板寫上板厚，搜尋時板重跟著板厚等比例走）。
    不調的層深度跟材料庫算總深同一支量。總深度上限：材料自己寫了就用它，沒寫用排得出的最深。"""
    plate_index, backing_index = len(entry.layers) - 2, len(entry.layers) - 1
    backing = entry.layers[backing_index]
    if entry.plate_density_kg_m3 is None or not isinstance(entry.layers[plate_index], BoardLayer) or not isinstance(backing, PorousLayer):
        raise MaterialsRefused(f"{_name(entry)}不是可調 VPR，接不成搜尋家族")  # 材料庫那一筆驗過，走不到
    mass, thickness = entry.variable(plate_index, "surface_mass_kg_m2"), entry.variable(backing_index, DEPTH_FIELD)
    initial = float(backing.thickness_m)
    # 材料庫那一筆已驗過板厚、總深算得出來（``_searchable``）；萬一沒驗到，在這裡也拒收成白話，不讓材料頁 500。
    try:
        layers = entry.search_layers()
        extra = () if mass is None else (ExtraVariableSettings(
            layer=plate_index + 1, field=DEPTH_FIELD,
            range_m=(entry.plate_thickness_m(mass.range[0]), entry.plate_thickness_m(mass.range[1])),
            choices_m=None if mass.choices is None else tuple(entry.plate_thickness_m(value) for value in mass.choices),
            initial_m=entry.plate_thickness_m(mass.initial)),)
        depth = entry.max_total_depth_m if entry.max_total_depth_m is not None else entry.depth_bounds()[1]
        family = FamilySettings(
            id=entry.id, presets=(entry.id,),
            thicknesses_m=(initial,) if thickness is None or thickness.choices is None else thickness.choices,
            cavity_range_m=(0.0, 0.0), max_total_depth_m=float(depth), template_preset=entry.id,
            initial_thickness_m=initial, extra=extra,
            fixed_depth_m=untuned_depth_m(layers, () if mass is None else (plate_index + 1,)))
    except ValueError as error:  # pydantic 的 ValidationError 也是 ValueError
        raise MaterialsRefused(f"{_name(entry)}接不成搜尋家族：{error}") from error
    return family, LibraryPreset(id=entry.id, material=Assembly(layers=layers, backing="rigid").model_dump(mode="json"),
                                 scattering=entry.scattering)


def refuse_family_clash(settings: MaterialGradientSettings, entries: Sequence[LibraryEntry]) -> None:
    """材料庫有材料的代號跟搜尋設定的材料家族同名就拒收（#1202-2；#1506-r 起網頁與命令列共用這一支）。

    要在 :func:`with_user_materials` 之前叫：可最佳化材料撞名時才不會先丟出 pydantic（資料驗證套件）的原始錯誤。
    撞名的每一筆都點名（照代號排），一句話講完。"""
    family_ids = {family.id for family in settings.family}
    clash = sorted((entry for entry in entries if entry.id in family_ids), key=lambda entry: entry.id)
    if clash:
        raise MaterialsRefused("、".join(_name(entry) for entry in clash) + "的代號跟搜尋設定的材料家族同名，請到材料庫改代號")


def zone_wall_words(label: str) -> str:
    """背後要接這一區原牆的構造被放進准用清單時那一句（開跑拒收與分區頁標紅同一句，Astra 補審 #1247 第 3 條）。只寫材料庫裡
    給人看的名字，不露材料代號（#1468 分區線審查 L3）。"""
    return f"材料「{label}」的背後要接這一區的原牆，現在還不能整塊當候選，要用請在分區頁直接指定。"


def refuse_zone_wall(ids: Sequence[str], entries: Sequence[LibraryEntry]) -> None:
    """原牆由分區決定，無法寫成獨立的固定候選。"""
    wanted = set(ids)
    for entry in entries:
        if entry.id in wanted and isinstance(entry, ConstructionEntry) and entry.backing == "zone_wall":
            raise MaterialsRefused(zone_wall_words(entry.label))


def library_preset(entry: SearchEntry) -> LibraryPreset:
    """一筆接成家族的使用者材料的構造：代號＝材料代號、材料＝初值排法（剛背；可調 VPR 的鋼板寫上板厚）。"""
    if isinstance(entry, TunableLayersEntry):
        return vpr_search_family(entry)[1]
    return LibraryPreset(id=entry.id, material=template_assembly(entry).model_dump(mode="json"), scattering=entry.scattering)


def with_user_presets(presets: Sequence[PresetMaterial], entries: Sequence[SearchEntry]) -> tuple[PresetMaterial, ...]:
    """只要構造清單的讀者（例如重建目標時設定已另外核過）：產品構造預設在前、使用者材料的構造接在後，不讀搜尋設定。"""
    return (*presets, *(library_preset(entry) for entry in entries))


def with_user_materials(settings: MaterialGradientSettings, presets: Sequence[PresetMaterial],
                        entries: Sequence[LibraryEntry], *, required: Collection[str] | None = None) -> SearchMaterials:
    """設定檔的家族與構造清單原樣在前，使用者的可最佳化材料與可調 VPR 一筆一個家族接在後（照材料庫的順序）；
    固定材料不接（不能微調）。每片都有清單時只接這場確定會用到的家族，閒置且不合的那筆只記修法。"""
    chosen = tuple(entry for entry in entries if isinstance(entry, OptimizableEntry | TunableLayersEntry))
    known = frozenset(preset.id for preset in presets)
    used: list[SearchEntry] = []
    built: list[tuple[FamilySettings, LibraryPreset]] = []
    for entry in chosen:
        reachable = required is None or entry.id in required
        try:
            family = (vpr_search_family(entry) if isinstance(entry, TunableLayersEntry) else
                      _family(entry, known, settings.export, all_required=required is None))
        except MaterialsRefused as error:
            if reachable:
                raise
            _LOG.warning("這一跑用不到這筆材料，略過。%s", error)
        else:
            if reachable:
                used.append(entry)
                built.append(family)
    if not built:
        return SearchMaterials(settings, tuple(presets), ())
    merged = MaterialGradientSettings(descent=settings.descent, retune=settings.retune, candidates=settings.candidates,
                                      templates=settings.templates, export=settings.export,
                                      family=(*settings.family, *(family for family, _ in built)))
    return SearchMaterials(merged, (*presets, *(preset for _, preset in built)), tuple(used))


def cavity_notes(materials: SearchMaterials) -> tuple[str, ...]:
    """空腔標成能調、但初值空白或 0 的使用者材料：樣板沒有空氣層，這一場不調它的空腔，照實講。"""
    return tuple(f"{_name(entry)}的空腔初值是空的（或 0）：樣板沒有空氣層，這一場搜尋不調它的空腔"
                 "（跟內建 24K、96K 同一條規則）；要調空腔請給一個大於 0 的初值"
                 for entry in materials.entries
                 if isinstance(entry, OptimizableEntry) and entry.cavity is not None and entry.cavity.adjustable and not entry.cavity.initial_m)


def refuse_fixed_as_family(ids: Sequence[str | None], entries: Sequence[LibraryEntry]) -> None:
    """起跑配置或選的家族填了使用者固定材料的代號就拒收：固定材料只能整塊選或不選，不能微調。"""
    fixed = {entry.id: entry for entry in entries if isinstance(entry, (FixedEntry, ConstructionEntry))}
    for item in ids:
        if item is not None and item in fixed:
            raise MaterialsRefused(f"{_name(fixed[item])}是固定材料：搜尋只能整塊選或不選、不能微調，"
                                   "不能拿來當搜尋的家族或起跑樣板（要整塊用就把那一區設成固定）")


def snapshot_bytes(entries: Sequence[SearchEntry], fixed: Sequence[FixedEntry] = ()) -> bytes:
    """快照的正規化 JSON（鍵排序、兩格縮排、結尾換行）；材料順序照材料庫（家族順序也照它）。
    沒有固定材料寫 v1（跟 2-3a 逐位相同），有就寫 v2（固定材料照代號排）。"""
    document: BaseModel = (MaterialsSnapshot(format_version=SNAPSHOT_VERSION, materials=tuple(entries)) if not fixed else
                           MaterialsSnapshotWithFixed(format_version=SNAPSHOT_VERSION_WITH_FIXED, materials=tuple(entries),
                                                      fixed=tuple(sorted(fixed, key=lambda entry: entry.id))))
    return (json.dumps(document.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


class Snapshot(NamedTuple):
    """讀回的快照：接成家族的使用者材料（可最佳化材料與可調 VPR）、准用清單點名的使用者固定材料（v1 沒有，是空的）。"""

    materials: tuple[SearchEntry, ...]
    fixed: tuple[FixedEntry, ...]


def read_snapshot_entries(path: Path, sha256: str) -> Snapshot:
    """搜尋資料夾裡的材料快照：整份 SHA-256 要等於開跑時記的，不同就拒收（不接續、不報告）；v1、v2 都讀。"""
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ValueError(f"材料快照 {path} 讀不到（{type(error).__name__}），拒收") from error
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"材料快照 {path} 跟開跑時不同（SHA-256 變了），拒收")
    version = json.loads(content).get("format_version")
    if version == SNAPSHOT_VERSION_WITH_FIXED:
        document = MaterialsSnapshotWithFixed.model_validate_json(content)
        return Snapshot(document.materials, document.fixed)
    return Snapshot(MaterialsSnapshot.model_validate_json(content).materials, ())


def read_snapshot(path: Path, sha256: str) -> tuple[SearchEntry, ...]:
    """快照裡接成家族的使用者材料（:func:`read_snapshot_entries` 的前半）。"""
    return read_snapshot_entries(path, sha256).materials


def fixed_candidates(targets: Sequence[str], presets: Sequence[PresetMaterial],
                     user_fixed: Sequence[FixedEntry]) -> tuple[FixedCandidate, ...]:
    """准用清單裡的 ``fixed:<代號>`` → 那份固定材料的構造（照目標字串排、不重複）。

    代號先找使用者的固定材料（材料庫已保證跟內建不撞），再找產品構造預設（內建的固定材料就是它們，
    :func:`~aosr.materials.library.builtin_entries`）；都沒有、或指到使用者的可最佳化材料就拒收、點名哪一個。
    """
    from aosr.config.material_gradient import fixed_target_id

    users = {entry.id: entry for entry in user_fixed}
    builtin = {preset.id: preset for preset in presets}
    found: dict[str, FixedCandidate] = {}
    for target in sorted(set(targets)):
        material_id = fixed_target_id(target)
        scattering = None
        if material_id in users:
            material = fixed_surface(users[material_id]).model_dump(mode="json")
            scattering = users[material_id].scattering
        elif material_id in builtin and not isinstance(builtin[material_id], LibraryPreset):
            material = dict(builtin[material_id].material)
        else:
            raise MaterialsRefused(f"准用清單的固定材料 {material_id} 不在材料庫（內建構造預設或使用者的固定材料）裡，搜尋不開")
        found[target] = FixedCandidate(id=target, material=material, scattering=scattering)
    return tuple(found.values())


def approximate_notes(user_fixed: Sequence[FixedEntry]) -> tuple[str, ...]:
    """准用清單裡沒有虛部的實測表（老闆第二部分第 2 條）：照材料庫的規則虛部當 0、當純實數阻抗算，每一筆照實一行標「近似」。"""
    label = BASIS_LABELS["approximate"]
    return tuple(f"固定材料 {entry.id}（{entry.label}）的實測表沒有虛部：虛部當 0、當純實數阻抗算，結果是{label}"
                 for entry in user_fixed
                 if isinstance(fixed_surface(entry), MeasuredImpedance) and impedance_basis(entry) == "approximate")


def user_fixed_entries(ids: Sequence[str], entries: Sequence[LibraryEntry]) -> tuple[FixedEntry, ...]:
    """准用清單點名、而且是使用者固定材料的那幾筆（照代號排）；快照要存它們，網頁之後改材料庫不影響這一場。"""
    wanted = set(ids)
    refuse_zone_wall(ids, entries)
    fixed = []
    for entry in entries:
        if entry.id not in wanted:
            continue
        if isinstance(entry, FixedEntry):
            fixed.append(entry)
        elif isinstance(entry, ConstructionEntry):
            common = entry.model_dump(exclude={"kind", "layers", "backing", "placement", "product"})
            fixed.append(FixedEntry.model_validate({**common, "kind": "fixed", "material": fixed_surface(entry)}))
    return tuple(sorted(fixed, key=lambda entry: entry.id))
