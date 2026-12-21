"""替身訓練過哪些材料（#1082 段 2-3c）：建模把這一場的家族記進訓練說明，開跑前核這一場的家族都在裡面；不載入 JAX。

搜尋會走到的材料＝搜尋設定的家族：設定檔的在前、材料庫的可最佳化材料一筆一個接在後
（:func:`~aosr.materials.search_library.with_user_materials`），換樣板也會換到每一個。替身只在訓練與留出抽過的範圍驗過，
這一場的家族有一個沒訓練過、或範圍超出訓練過的，就拒收、要重建——不是只警告（限制一律是硬的）。

一個家族記：代號、換樣板構造的代號與內容摘要（流阻之類的內容換了、代號沒變也算不同）、厚度範圍、空腔範圍、總深度上限。
訓練只用換樣板抽（:mod:`aosr.gradient.surrogate_training`），所以記的空腔是「真的抽過的」：換樣板沒有空氣層就是 None。
開跑那一側要的是「搜尋可能走到的」：家族裡任一個構造（起跑可以選任一個成員）有空氣層就要空腔，而且每個成員的多孔層
（厚度除外）要跟換樣板相同——不同的成員訓練沒見過，點名拒收（審查 #1107 點出：換樣板沒空腔、成員有空腔會漏核）。
涵蓋＝這一場的每個家族都找得到同代號、同構造內容，而且厚度與空腔範圍都在訓練過的裡面、總深度上限不比訓練過的大。
個案的每面深度上限只會把範圍切小，不算進來（替身照家族範圍建）。

開跑核的家族只算這一場**走得到**的（#1082 段 2-7，:func:`reachable_families`）：每個交給搜尋的面片准用清單裡的家族取聯集，
沒寫清單的面片走得到全部家族（同換樣板 ``template_rounds.alternatives`` 那一條）；固定面不換樣板，但固定成某個家族的構造時
替身每一步都算那份構造，它的家族照樣要核（網頁的固定面一律是方案自己的材料，不中這一條）。起點一定在
它那一面的清單裡（開跑前 ``check_allowed_against_start`` 擋），不另加。材料庫多一組、清單都不准用它，舊替身照樣收。
網頁預覽、網頁開跑、命令列開跑三處同一支、同一份逐片清單。

訓練說明（``training.json``）沒有 ``coverage`` 這一節的是舊替身：#1098 那一版、或手建的替身旁邊根本沒有訓練說明，
都當成只用產品設定檔那幾個家族訓練過。這一場的家族就是產品設定檔那幾個時照舊放行；有別的家族就拒收、要重建。
舊替身沒記訓練時的樣板內容，產品構造表之後同代號換了內容也比不出來（照實記下）。3a 替-08 起建模一律寫這一節
（只有產品家族也寫），之後建的替身換了內容就拒收。

每區准用清單裡的固定材料候選（#1082 段 2-3b 的 ``fixed:<代號>``，整塊取代那一片的牆）也一樣（主對話 11-12 定）：
建模照設計設定的准用清單把每個候選放進訓練與留出，記下「哪一個、材料內容摘要、散射係數摘要、准用在哪幾片」；開跑時這一場的
每個候選都要同代號、同內容、同散射，准用的面片也要在訓練放過的裡面，不然拒收、要重建。散射不進替身的阻抗，卻進留出分數誤差
（#1841 起留出評分套用固定材料自帶的散射）：只改散射、阻抗逐位不變，驗收時算的分數誤差也已經不是這一份（#1934）。2-3b 開跑前每個候選的完整解留出驗證照做。

訓練說明不在替身 manifest 的雜湊裡：它跟替身同一個資料夾整份換名進格子，事後被手改閘門看不出來（照實記下，非阻塞）。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import (
    DEPTH_FIELD, NONE_TARGET, SCHEME_MATERIAL, FamilySettings, MaterialGradientSettings, centimeters, exceeds_depth_cap,
    is_fixed_target, load_material_gradient_settings, room_under_fixed,
)
from aosr.config.paths import config_path
from aosr.gradient.extra_depth import reachable_thickness
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import PresetMaterial, SearchMaterials, snapshot_bytes
from aosr.materials.construction_models import MountedOnWall
from aosr.materials.variable_names import LINKED_MASS_FIELD, linked_mass, mass_per_thickness, variable_name
from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated

if TYPE_CHECKING:
    from aosr.config.capabilities import CapabilityTable
    from aosr.config.directivity_defaults import DirectivityDefaults
    from aosr.materials.construction_models import SurfaceMaterial
    from aosr.reporting.scheme import Scheme

TRAINING_VERSION: Final = "aosr.gradient.surrogate_training.v1"
COVERAGE_VERSION: Final = "aosr.gradient.surrogate_training.v2"
NOT_TRAINED_TEXT: Final = "替身沒用這些材料訓練過，要重建"
# 訓練說明記它是哪一份模型的（旁邊那份 manifest 檔的 SHA-256；3a 替-10）：建模裝進格子前寫，開跑、網頁預覽比。
MODEL_KEY: Final = "model_manifest_sha256"


class SurrogateNotTrainedOn(ReducedModelNotValidated):
    """這一場的家族超出替身訓練過的：拒收、要重建（是替身核不過的一種，網頁照「替身核不過、要重建」那一條走）。"""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class FamilyCoverage(_Frozen):
    """一個家族的訓練範圍：換樣板構造（代號＋內容摘要）、厚度與空腔的上下界、總深度上限（公尺）。"""

    id: str = Field(min_length=1)
    template_preset: str = Field(min_length=1)
    template_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    thickness_m: tuple[float, float]
    cavity_m: tuple[float, float] | None
    max_total_depth_m: float
    # 有沒有「沒有空氣層」的構造（空腔小於匯出下限被拿掉、或成員本來就沒有空氣層）：替身得另外見過這一種（#1113 r1-2、r1-4）。
    # 舊紀錄沒有這一格（None）：照它記的空腔範圍推（沒空腔、或下界是 0，就當見過；agy 新-05）。新紀錄的 ``cavity_m`` 是
    # 匯出後真的留下空氣層的那一段，舊紀錄是設定上的範圍。
    bare: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    # 其他可調參數（#1564）訓練過的範圍：樣板變數名 → (下, 上)；沒有是 None、不寫出來，舊紀錄逐位照舊。
    extras: dict[str, tuple[float, float]] | None = Field(default=None, exclude_if=lambda value: value is None)


class FixedCoverage(_Frozen):
    """一個固定材料候選（``fixed:<代號>``）：材料內容摘要、散射係數摘要、訓練時放過它的面片（照名字排）。"""

    target: str = Field(pattern=r"^fixed:[a-z][a-z0-9_]*$")
    material_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    surfaces: tuple[str, ...] = Field(min_length=1)
    # 留出分數誤差用的那一份散射係數（#1934，:func:`scattering_sha256`）。沒帶散射（內建固定材料）是 None、不寫出來，
    # 那種紀錄逐位照舊；修前建的替身也沒有這一格，照「沒帶散射」比，現在帶了散射就拒收、要重建。
    scattering_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None)


class Coverage(_Frozen):
    """訓練說明裡的 ``coverage`` 一節：訓練過的每個家族、固定材料候選、那一份搜尋設定的指紋、材料庫（接成家族的那幾筆）的指紋。"""

    families: tuple[FamilyCoverage, ...] = Field(min_length=1)
    fixed: tuple[FixedCoverage, ...] = ()
    settings_fingerprint: str
    materials_sha256: str | None


class FixedTarget(NamedTuple):
    """這一場（或這一次建模）的一個固定材料候選：目標字串、那份完整牆面材料（物理格式）、准用它的面片與自帶散射。"""

    target: str
    material: Mapping[str, object]
    surfaces: tuple[str, ...]
    scattering: MaterialScattering | None = None

    def coverage(self) -> FixedCoverage:
        return FixedCoverage(target=self.target, material_sha256=template_sha256(self.material), surfaces=self.surfaces,
                             scattering_sha256=scattering_sha256(self.scattering))


def fixed_targets(allowed: Mapping[str, Sequence[str]], table: Sequence[PresetMaterial]) -> tuple[FixedTarget, ...]:
    """准用清單（面片 → 目標）裡每個 ``fixed:<代號>`` → 它的材料（構造清單裡同名那一筆，
    :func:`~aosr.materials.search_library.fixed_candidates` 生成的）與准用它的面片；照目標字串排。"""
    by_id = {preset.id: preset for preset in table}
    found = []
    for target in sorted({item for targets in allowed.values() for item in targets if is_fixed_target(item)}):
        preset = by_id.get(target)
        if preset is None:
            raise ValueError(f"准用清單的固定材料 {target} 不在構造清單裡")
        scattering = getattr(preset, "scattering", None)
        if scattering is not None and not isinstance(scattering, MaterialScattering):
            raise TypeError(f"固定材料 {target} 的散射係數型別不符：{type(scattering).__name__}")
        found.append(FixedTarget(
            target, preset.material,
            tuple(sorted(name for name, targets in allowed.items() if target in targets)),
            scattering,
        ))
    return tuple(found)


def scattering_sha256(scattering: MaterialScattering | None) -> str | None:
    """固定材料自帶散射係數的摘要：只取數值（``value`` 或 ``bands``）的正規化 JSON 做 SHA-256，出處（``source``）
    不影響分數、不算；零的正負號也不影響分數，一律寫成 0（審查 r1）。沒帶散射是 None。"""
    if scattering is None:
        return None
    content: dict[str, object] = {}
    if scattering.value is not None:
        content["value"] = scattering.value + 0.0
    if scattering.bands is not None:
        content["bands"] = [{"frequency_hz": band.frequency_hz, "value": band.value + 0.0} for band in scattering.bands]
    return template_sha256(content)


def template_sha256(material: Mapping[str, object]) -> str:
    """構造內容的摘要：正規化 JSON（鍵排序、緊湊分隔、不轉義非 ASCII）做 SHA-256。"""
    content = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _layers(material: Mapping[str, object]) -> list[Mapping[str, object]]:
    layers = material.get("layers")
    return [layer for layer in layers if isinstance(layer, Mapping)] if isinstance(layers, list) else []


def _wool_and_cavities(layers: Sequence[Mapping[str, object]]) -> tuple[int | None, list[int]]:
    """搜尋調厚度的棉（最後一層多孔層）與當空腔調的空氣層（棉後面的；沒有棉時每一層）的位置，從 0 起
    （同 :func:`aosr.materials.library.wool_layer`／``cavity_layers``，這裡讀的是 JSON 構造）。"""
    porous = [index for index, layer in enumerate(layers) if layer.get("kind") == "porous"]
    wool = porous[-1] if porous else None
    return wool, [index for index, layer in enumerate(layers) if layer.get("kind") == "air" and (wool is None or index > wool)]


def has_air_layer(material: Mapping[str, object]) -> bool:
    """構造有當空腔的空氣層（棉後面的 ``kind = "air"``）：搜尋設計照這一層開空腔變數（``surface_design._surface_design`` 同一條）。"""
    return bool(_wool_and_cavities(_layers(material))[1])


def porous_identity(material: Mapping[str, object]) -> list[dict[str, object]]:
    """多孔層去掉厚度（厚度是搜尋變數）之後的內容：同一個家族的成員要跟換樣板一樣，替身才算見過。"""
    return [{key: value for key, value in layer.items() if key != "thickness_m"}
            for layer in _layers(material) if layer.get("kind") == "porous"]


def _preset(table: Mapping[str, PresetMaterial], family: FamilySettings, preset_id: str) -> PresetMaterial:
    preset = table.get(preset_id)
    if preset is None:
        raise ValueError(f"家族 {family.id} 的構造 {preset_id} 不在構造清單裡")
    return preset


def family_coverage(settings: MaterialGradientSettings, presets: Sequence[PresetMaterial], *,
                    reachable: bool = False) -> tuple[FamilyCoverage, ...]:
    """搜尋設定的每個家族 → 它的範圍；構造照構造清單找（找不到就拒收，講是哪一個）。

    ``reachable`` 是 False：建模真的抽過的（空腔只看換樣板有沒有空氣層）；True：開跑可能走到的（家族任一成員有空氣層就算）。"""
    table = {preset.id: preset for preset in presets}
    rows = []
    for family in settings.family:
        template = _preset(table, family, family.template_preset)
        shapes = [template.material]
        if reachable:
            shapes += [_preset(table, family, member).material for member in family.presets]
        # 有沒有沒有空氣層的構造兩邊都記：訓練那一邊照建模當時的匯出下限算，開跑換了下限也核得出來（舊紀錄沒有這一格，
        # 由空腔範圍推，:func:`_seen_bare`）。
        cavity, bare = _cavities(family, shapes, settings.export.min_cavity_m)
        # 厚度範圍只記放得進總深度上限的部分（建模抽得到、搜尋走得到的；#1113 r1-7）。每一個構造都有空氣層才加空腔下界：
        # 沒有空氣層的成員可以更厚，開跑那一邊要記寬一點、核得嚴一點。
        low = family.cavity_range_m[0] if all(has_air_layer(shape) for shape in shapes) else 0.0
        # #1564：加最薄的板與不調的層；判法跟搜尋取規格、替身抽樣的盒界同一支（fits_with_extras：不調的層加回去對原上限判），
        # 不先把板厚下限從頂扣掉再判（#1468 審查 M2）。
        top = np.float64(room_under_fixed(family.max_total_depth_m, family.fixed_depth_m))
        plates = [np.float64(item.range_m[0]) for item in family.extra if item.counts_depth]
        # 上端是搜尋求得到值的最厚（連續下降走到的、取規格落到的取大；跟替身抽樣的盒界同一支，逐塊審主線第三步高 3b-01）。
        thinnest = min(family.thicknesses_m)
        thickest = reachable_thickness(top, thinnest, max(family.thicknesses_m), np.float64(low), plates, family.thicknesses_m,
                                       family.fixed_depth_m, family.max_total_depth_m)
        rows.append(FamilyCoverage(id=family.id, template_preset=family.template_preset,
                                   template_sha256=template_sha256(template.material),
                                   thickness_m=(thinnest, thickest),
                                   cavity_m=cavity, max_total_depth_m=family.max_total_depth_m, bare=bare,
                                   extras={variable_name(item.layer, item.field): item.range_m for item in family.extra}
                                   if family.extra else None))
    return tuple(rows)


def _cavities(family: FamilySettings, shapes: Sequence[Mapping[str, object]],
              min_cavity_m: float) -> tuple[tuple[float, float] | None, bool]:
    """空腔範圍（整段都比匯出下限淺就等於沒有空氣層，記 None；小於匯出下限的整層拿掉，
    :func:`aosr.gradient.endpoint.materials_from_surfaces`），與會不會出現沒有空氣層的構造（下界小於匯出下限、或有成員
    本來就沒有空氣層）。範圍裁到匯出下限（比下限淺的那一段拿掉了，替身沒在那一段見過空氣層；審查補：建模下限 0.1、
    開跑 0.001 時 0.001～0.1 的空腔要拒收），沒有空氣層的那一段另由第二格記。"""
    if not any(has_air_layer(shape) for shape in shapes):
        return None, True
    low, high = family.cavity_range_m
    kept = (max(low, min_cavity_m), high) if high >= min_cavity_m else None
    return kept, low < min_cavity_m or not all(has_air_layer(shape) for shape in shapes)


def _seen_bare(seen: FamilyCoverage, min_cavity_m: float) -> bool:
    """有沒有見過沒有空氣層的構造。舊紀錄（沒有 bare 這一格，記的是設定上的空腔範圍）只照它自己記的推：沒有空腔、或下界是 0
    （訓練抽過 0 那一角）才算見過。不拿這一場的匯出下限 ``min_cavity_m`` 推（agy 新-05：這一場把下限調大，舊紀錄的正下界
    就被誤當見過而放行）；這一格留著是呼叫端同一個寫法。"""
    if seen.bare is not None:
        return seen.bare
    return seen.cavity_m is None or seen.cavity_m[0] <= 0.0


def reachable_families(settings: MaterialGradientSettings, search_surfaces: Iterable[str],
                       allowed: Mapping[str, Sequence[str]], fixed_presets: Iterable[str] = ()) -> frozenset[str]:
    """這一場搜尋走得到的家族代號：交給搜尋的每一片（``search_surfaces``，固定面不列）有准用清單（``allowed``，面片代號 →
    目標，命令列 ``--allowed`` 展開到面片的寫法）就取清單裡的家族，沒寫清單的那一片走得到全部家族；全部取聯集。
    固定面的構造（``fixed_presets``，命令列 ``--fixed-surface`` 的值）屬於哪個家族也算進來（替身每一步都算它）。
    不貼與固定材料（``fixed:<代號>``）不是家族，固定材料另核（:func:`fixed_targets`）。"""
    every = tuple(family.id for family in settings.family)
    found: set[str] = {family.id for preset in fixed_presets if (family := settings.family_of(preset)) is not None}
    for surface in search_surfaces:
        listed = allowed.get(surface)
        if listed is None:
            return frozenset(every)
        found.update(target for target in listed if target in every)
    return frozenset(found)


def _member_problems(settings: MaterialGradientSettings, presets: Sequence[PresetMaterial],
                     reachable: Collection[str] | None = None) -> list[str]:
    """家族成員的多孔層（厚度除外）跟換樣板不同：替身只用換樣板訓練過，那個成員沒見過。``reachable`` 給了只看那幾個家族。"""
    table = {preset.id: preset for preset in presets}
    problems = []
    for family in settings.family:
        if reachable is not None and family.id not in reachable:
            continue
        template = _preset(table, family, family.template_preset).material
        porous, shape = porous_identity(template), _shape_identity(template, family)
        for member in family.presets:
            material = _preset(table, family, member).material
            if porous_identity(material) != porous:
                problems.append(f"家族 {family.id} 的構造 {member} 的多孔層跟換樣板 {family.template_preset} 不同"
                                "（替身只用換樣板訓練過）")
            elif _shape_identity(material, family) != shape:
                problems.append(f"家族 {family.id} 的構造 {member} 棉厚與空腔以外的層（面板、背板、不調的層）跟換樣板 "
                                f"{family.template_preset} 不同（替身只用換樣板訓練過）")
            elif not _linked_mass_ok(material, template, family):
                problems.append(f"家族 {family.id} 的構造 {member} 的板重跟換樣板 {family.template_preset} 的比例對不上"
                                "（同一種板，面密度照板厚等比例；替身只用換樣板訓練過）")
    return problems


def _shape_identity(material: Mapping[str, object], family: FamilySettings) -> list[dict[str, object]]:
    """構造去掉搜尋變數之後的層（3a 替-07）：搜尋調的那一層棉的厚度、棉後面當空腔的空氣層（有沒有、多厚都是搜尋變數）、
    家族另外列的可調參數（#1564；板厚可調時跟著走的面密度也算）不比，其他每一層的內容都要跟換樣板一樣——同一層棉前面
    多一片穿孔板，替身沒見過。"""
    layers = _layers(material)
    wool, gaps = _wool_and_cavities(layers)
    adjustable = {(item.layer - 1, item.field) for item in family.extra}
    adjustable |= {(index, LINKED_MASS_FIELD) for index, field in adjustable if field == DEPTH_FIELD}
    # 板厚可調那一層的板重不在這裡比：板重跟著板厚走，除回比例再逐位比會被匯出的捨入誤判（3a 替-07 補），
    # 改由 :func:`_linked_mass_ok` 照匯出公式正向重算後比。
    return [{key: value for key, value in layer.items()
             if not (index == wool and key == "thickness_m") and (index, key) not in adjustable}
            for index, layer in enumerate(layers) if index not in gaps]


def _linked_mass_ok(material: Mapping[str, object], template: Mapping[str, object], family: FamilySettings) -> bool:
    """板厚可調的那幾層：存的板重要等於照樣板比例與目前板厚正向重算的板重（匯出用的同一支
    :func:`~aosr.materials.variable_names.linked_mass` 與 :func:`~aosr.materials.variable_names.mass_per_thickness`）。
    同一層照原樣（兩邊寫法相同）不用比；寫不出數字的那幾層照原樣逐格比。"""
    layers, template_layers = _layers(material), _layers(template)
    for item in family.extra:
        if item.field != DEPTH_FIELD:
            continue
        index = item.layer - 1
        if not (0 <= index < len(layers) and 0 <= index < len(template_layers)):
            continue
        if layers[index] == template_layers[index]:
            continue
        mass, thickness = layers[index].get(LINKED_MASS_FIELD), layers[index].get(DEPTH_FIELD)
        wanted_mass, wanted_thickness = template_layers[index].get(LINKED_MASS_FIELD), template_layers[index].get(DEPTH_FIELD)
        if not (isinstance(mass, (int, float)) and isinstance(thickness, (int, float))
                and isinstance(wanted_mass, (int, float)) and isinstance(wanted_thickness, (int, float))):
            if mass != wanted_mass:
                return False
            continue
        if float(mass) != linked_mass(float(thickness), mass_per_thickness(float(wanted_mass), float(wanted_thickness))):
            return False
    return True


def product_families() -> tuple[FamilySettings, ...]:
    """產品設定檔（``material_gradient.toml``）的家族：舊替身就是用這幾個訓練的。"""
    return load_material_gradient_settings(config_path("material_gradient.toml")).family


def only_product_families(materials: SearchMaterials) -> bool:
    """這一場的家族就是產品設定檔那幾個（沒有接進使用者材料、家族設定也沒換），匯出規則也跟產品設定檔一樣
    （匯出下限換了，訓練真的留下的空氣層就不同，要寫涵蓋記下來；審查 #1113 r1-2 補）。"""
    product = load_material_gradient_settings(config_path("material_gradient.toml"))
    return not materials.entries and materials.settings.family == product.family and materials.settings.export == product.export


def coverage_for(materials: SearchMaterials, fixed: Sequence[FixedTarget] = ()) -> Coverage:
    """建模要寫進訓練說明的那一節。只有產品設定檔那幾個家族也寫（3a 替-08）：記下訓練時每個換樣板的內容摘要，產品構造表
    同代號換了內容（流阻之類），開跑拿現在的構造表比得出來；修前不寫，開跑走舊替身那一條、照現在的表當基準就比不出來。"""
    library = None if not materials.entries else hashlib.sha256(snapshot_bytes(materials.entries)).hexdigest()
    return Coverage(families=family_coverage(materials.settings, materials.presets),
                    fixed=tuple(target.coverage() for target in fixed),
                    settings_fingerprint=materials.settings.fingerprint, materials_sha256=library)


def read_coverage(training: Path, *, model: Path | None = None) -> Coverage | None:
    """替身旁的訓練說明裡記的涵蓋；檔不在或沒有這一節（舊替身）是 None，檔壞了拒收。
    model 是這一次實際載入的模型檔（命令列 --surrogate 可以是任何檔名）：綁定要核的是它那一份 manifest。"""
    if not training.is_file():
        _require_note_present(training, model)
        return None
    try:
        document = json.loads(training.read_text(encoding="utf-8"))
        section = document.get("coverage") if isinstance(document, dict) else None
        if section is None and isinstance(document, dict) and document.get("version") == COVERAGE_VERSION:
            # v2 一定帶涵蓋紀錄：缺這一節是壞掉的說明，不准當成舊替身照產品家族放行（Astra 補審第十批 #1123 r2-N1）。
            raise ValueError("訓練說明是 v2 卻沒有 coverage 那一節")
        coverage = None if section is None else Coverage.model_validate(section)
    except (OSError, ValueError, ValidationError) as error:
        raise SurrogateNotTrainedOn(f"{NOT_TRAINED_TEXT}：替身旁的訓練說明 {training} 讀不懂，"
                                    "看不出訓練過哪些材料") from error
    _require_bound(training, document.get(MODEL_KEY) if isinstance(document, dict) else None, model)
    return coverage


def _manifest_of(training: Path, model: Path | None) -> tuple[Path, bytes | None]:
    """這一次實際載入的模型那一份 manifest 的路徑與內容（跟模型閘門同一支 manifest_path；沒給 model 才照訓練說明旁邊的
    預設檔名）；讀不到時內容是 None。"""
    from aosr.gradient.surrogate_files import MODEL_FILE
    from aosr.physics.fem_reduced_store import manifest_path

    manifest = manifest_path(training.parent / MODEL_FILE if model is None else model)
    try:
        return manifest, manifest.read_bytes()
    except OSError:
        return manifest, None


def _require_note_present(training: Path, model: Path | None) -> None:
    """訓練說明整份不在時：實際載入的模型若是新格式（manifest 帶 training_note_binding）就拒收——新模型一定要有訓練說明，
    少了它看不出訓練過哪些材料，會被當成舊替身放行（第 6 條補）。真正的舊模型、沒給 model、manifest 讀不到，照舊放行。"""
    if model is None:
        return
    _, raw = _manifest_of(training, model)
    if raw is None or not _binding_required(raw):
        return
    raise SurrogateNotTrainedOn(f"{NOT_TRAINED_TEXT}：這份替身是新格式，卻少了訓練說明 {training}，看不出訓練過哪些材料，"
                                "要重建或把訓練說明放回去")


def _require_bound(training: Path, bound: object, model: Path | None = None) -> None:
    """訓練說明記的模型（manifest 檔的 SHA-256）要等於旁邊那一份（3a 替-10）：局部還原時模型三件來自 A、訓練說明來自 B，
    修前閘門照 B 的涵蓋放行。要不要綁定由模型那一側判（manifest 帶 training_note_binding 的是新模型，一定要核；
    沒有那一格的舊模型照舊收，比不出來、照實記下）。
    manifest 照這一次實際載入的模型檔推（model；沒給才照訓練說明旁邊的預設檔名），跟模型閘門同一支 manifest_path：
    命令列可以指定任何檔名（rom.npz），固定找 surrogate.manifest.json 會找不到就放行（第 6 條補）。"""
    manifest, raw = _manifest_of(training, model)
    if raw is None:
        if bound is not None:
            raise SurrogateNotTrainedOn(f"{NOT_TRAINED_TEXT}：替身旁的訓練說明 {training} 記了它是哪一份模型的（{MODEL_KEY}），"
                                        f"卻讀不到對應的 manifest {manifest}，看不出這份替身訓練過哪些材料") from None
        return  # 旁邊沒有模型檔：無從判斷這一份模型新舊，照舊收
    if bound is None:
        if not _binding_required(raw):
            return
        raise SurrogateNotTrainedOn(f"{NOT_TRAINED_TEXT}：替身旁的訓練說明 {training} 沒有記它是哪一份模型的（{MODEL_KEY}），"
                                    "旁邊這一份是新的模型、一定要核對；可能是從舊替身還原過來的，看不出這份替身訓練過哪些材料")
    if hashlib.sha256(raw).hexdigest() != bound:
        raise SurrogateNotTrainedOn(f"{NOT_TRAINED_TEXT}：替身旁的訓練說明不是這一份替身的（{training} 記的模型 manifest 跟旁邊"
                                    "那一份不同，可能是從別份替身還原過來的），看不出這份替身訓練過哪些材料")


def _binding_required(raw: bytes) -> bool:
    """旁邊那一份模型是不是新模型（manifest 帶 training_note_binding）；讀不懂的舊檔照舊相容。"""
    from aosr.physics.fem_reduced_store import TRAINING_BINDING_FIELD, TRAINING_BINDING_REQUIRED

    try:
        document = json.loads(raw)
    except ValueError:
        return False
    return isinstance(document, dict) and document.get(TRAINING_BINDING_FIELD) == TRAINING_BINDING_REQUIRED


def _inside(wanted: tuple[float, float], trained: tuple[float, float]) -> bool:
    return trained[0] <= wanted[0] and wanted[1] <= trained[1]


def _problems(wanted: Sequence[FamilyCoverage], trained: Sequence[FamilyCoverage], min_cavity_m: float) -> list[str]:
    by_id = {family.id: family for family in trained}
    problems = []
    for family in wanted:
        seen = by_id.get(family.id)
        if seen is None:
            problems.append(f"家族 {family.id} 沒訓練過")
        elif (seen.template_preset, seen.template_sha256) != (family.template_preset, family.template_sha256):
            problems.append(f"家族 {family.id} 的材料內容跟訓練時不同")
        else:
            if not _inside(family.thickness_m, seen.thickness_m):
                problems.append(f"家族 {family.id} 的厚度範圍 {list(family.thickness_m)} 超出訓練過的 {list(seen.thickness_m)}")
            if family.cavity_m is not None and seen.cavity_m is None:
                problems.append(f"家族 {family.id} 的空腔沒訓練過（訓練時沒有留下空氣層：換樣板沒有，或比匯出下限還淺被拿掉；"
                                "這一場會調空腔）")
            elif family.cavity_m is not None and seen.cavity_m is not None and not _inside(family.cavity_m, seen.cavity_m):
                problems.append(f"家族 {family.id} 的空腔範圍 {list(family.cavity_m)} 超出訓練過的 {list(seen.cavity_m)}")
            if _seen_bare(family, min_cavity_m) and not _seen_bare(seen, min_cavity_m):
                problems.append(f"家族 {family.id} 沒有空氣層的構造沒訓練過（訓練只抽到空腔 ≥ {seen.cavity_m[0] if seen.cavity_m else 0:g} m，"
                                "這一場會用到沒有空氣層的構造）")
            for name, asked in (family.extras or {}).items():
                done = (seen.extras or {}).get(name)
                if done is None:
                    problems.append(f"家族 {family.id} 的 {name} 沒訓練過（這一場會調它）")
                elif not _inside(asked, done):
                    problems.append(f"家族 {family.id} 的 {name} 範圍 {list(asked)} 超出訓練過的 {list(done)}")
            if family.max_total_depth_m > seen.max_total_depth_m:
                problems.append(f"家族 {family.id} 的總深度上限 {family.max_total_depth_m:g} m 比訓練過的 "
                                f"{seen.max_total_depth_m:g} m 大")
    return problems


def _fixed_problems(wanted: Sequence[FixedTarget], trained: Sequence[FixedCoverage]) -> list[str]:
    by_target = {item.target: item for item in trained}
    problems = []
    for item in wanted:
        seen = by_target.get(item.target)
        if seen is None:
            problems.append(f"固定材料 {item.target} 沒訓練過")
        elif seen.material_sha256 != template_sha256(item.material):
            problems.append(f"固定材料 {item.target} 的內容跟訓練時不同")
        elif seen.scattering_sha256 != scattering_sha256(item.scattering):
            problems.append(f"固定材料 {item.target} 的散射係數跟建替身時不同（留出驗收的分數誤差是照那時的散射算的，"
                            "現在的不算數，要照現在的散射重建替身）")
        elif not set(item.surfaces) <= set(seen.surfaces):
            problems.append(f"固定材料 {item.target} 准用在 {sorted(set(item.surfaces) - set(seen.surfaces))}，"
                            f"訓練只放過 {list(seen.surfaces)}")
    return problems


def _fixed_preset_problems(settings: MaterialGradientSettings, presets: Sequence[PresetMaterial],
                           fixed_presets: Iterable[str], trained: Sequence[FamilyCoverage]) -> list[str]:
    """固定面固定成某個家族的構造（命令列 ``--fixed-surface``）：替身每一步都算那一份構造本身，它的棉厚與空腔也要在
    訓練過的範圍裡（Astra 補審第十批 #1123 r1-2：修前只核家族設定的範圍，10 cm 空腔的成員照樣放行）。
    不屬於任何家族的構造（方案自己的材料等）不在這一條。家族沒訓練過由 :func:`_problems` 點名，這裡不重複。"""
    table = {preset.id: preset for preset in presets}
    by_id = {family.id: family for family in trained}
    problems = []
    for preset_id in dict.fromkeys(fixed_presets):
        family = settings.family_of(preset_id)
        seen = by_id.get(family.id) if family is not None else None
        if family is None or seen is None or preset_id not in table:
            continue
        problems += _preset_problems(preset_id, _layers(table[preset_id].material), seen, settings.export.min_cavity_m)
    return problems


def _fixed_surface_problems(settings: MaterialGradientSettings, fixed_surfaces: Mapping[str, str],
                            trained: Sequence[FixedCoverage]) -> list[str]:
    """固定面固定成不屬於任何家族的構造（命令列 ``--fixed-surface``，例如微孔板；Astra 補審第十一批 #1113 r2-A）：替身每一步都
    算那一片放它，訓練卻只放原牆、方案存檔、家族樣板與准用清單的固定材料候選。跟准用清單的固定材料同一條：訓練放過同內容
    （產品構造清單那一份，:func:`aosr.gradient.fixed_surfaces.fixed_materials` 同一份）的固定材料、而且放過這幾片才收。
    方案自己的材料（保留字，網頁的固定面一律是它）不在這一條；屬於家族的見 :func:`_fixed_preset_problems`。"""
    wanted: dict[str, list[str]] = {}
    for surface, preset_id in sorted(fixed_surfaces.items()):
        if preset_id != SCHEME_MATERIAL and settings.family_of(preset_id) is None:
            wanted.setdefault(preset_id, []).append(surface)
    if not wanted:
        return []
    table = {preset.id: preset for preset in load_construction_presets(config_path("construction_presets.toml"))}
    placed: dict[str, set[str]] = {}
    for item in trained:
        placed.setdefault(item.material_sha256, set()).update(item.surfaces)
    problems = []
    for preset_id, surfaces in wanted.items():
        seen = placed.get(template_sha256(table[preset_id].material), set()) if preset_id in table else set()
        if missing := [surface for surface in surfaces if surface not in seen]:
            problems.append(f"固定面 {missing} 放的 {preset_id} 不屬於任何家族，替身沒在這幾片訓練過它（建替身時把 "
                            f"fixed:{preset_id} 列進這幾片的准用清單，訓練才會放它）")
    return problems


def _preset_problems(preset_id: str, layers: Sequence[Mapping[str, object]], seen: FamilyCoverage,
                     min_cavity_m: float) -> list[str]:
    """一份固定構造對上它家族訓練過的盒子：每層棉厚、空腔，加上棉＋空腔的總深度不超過訓練時的上限
    （訓練照同一條「厚度＋空腔不超過上限」抽樣，盒子不是整塊長方形；Fable 審第二包 B1、B2）。
    固定面每一步放的是完整成品（:func:`aosr.gradient.fixed_surfaces.fixed_materials`），比匯出下限淺的空氣層也照樣在
    （3a 替-06：修前照匯出規則先拿掉、按裸棉放行）：一層空氣都沒有的才是沒有空氣層的構造（空腔 0），要訓練見過沒有空氣層的
    構造；每一層空氣都要在訓練真的留下的空腔範圍裡。"""
    wool, gaps = _wool_and_cavities(layers)

    def thick(places: Sequence[int]) -> list[float]:
        return [float(value) for index in places if isinstance(value := layers[index].get("thickness_m"), (int, float))]
    # 只看搜尋調的那一層棉與棉後面的空腔（#1564 第 3 支）：可調 VPR 前面不調的薄棉、空隙不是訓練的變數。
    problems = [f"固定面的構造 {preset_id} 的棉厚 {value:g} m 超出訓練過的 {list(seen.thickness_m)}"
                for value in thick(() if wool is None else (wool,)) if not seen.thickness_m[0] <= value <= seen.thickness_m[1]]
    cavities = thick(gaps)
    kept = cavities
    if not kept and not _seen_bare(seen, min_cavity_m):
        trained = f"訓練過的空腔 {list(seen.cavity_m)}" if seen.cavity_m is not None else "訓練沒留下空氣層"
        problems.append(f"固定面的構造 {preset_id} 的空腔 0 m（沒有空氣層），替身沒訓練過沒有空氣層的構造（{trained}）")
    if kept and seen.cavity_m is None:
        problems += [f"固定面的構造 {preset_id} 有 {value:g} m 空腔，替身沒訓練過空腔" for value in kept]
    elif seen.cavity_m is not None:
        problems += [f"固定面的構造 {preset_id} 的空腔 {value:g} m 超出訓練過的 {list(seen.cavity_m)}"
                     for value in kept if not seen.cavity_m[0] <= value <= seen.cavity_m[1]]
    problems += _extra_problems(preset_id, layers, seen)
    # 總深是每一層加起來（板、不調的層也佔深度；agy 新-04：修前只算棉加空腔）。跟家族設定、可行判準與建替身同一條比法
    # （#1202-1、#1468）：100 毫米棉＋200 毫米空腔對上限 0.3 相加多出的那一格浮點尾數照收。
    depth = sum(thick(range(len(layers))))
    if exceeds_depth_cap(depth, seen.max_total_depth_m):
        problems.append(f"固定面的構造 {preset_id} 的總深 {depth:g} m（每一層加起來）超出訓練過的上限 {seen.max_total_depth_m:g} m")
    return problems


def _extra_problems(preset_id: str, layers: Sequence[Mapping[str, object]], seen: FamilyCoverage) -> list[str]:
    """固定構造的其他可調參數（#1564 的板厚、縫寬、孔距…，``layer<層號>.<欄位>``，層號從房間側的一起算）要在訓練過的範圍裡
    （agy 新-04：修前不核，板厚 5 cm 對上訓練 1～1.5 mm 照收）。"""
    problems = []
    for name, (low, high) in (seen.extras or {}).items():
        number, _, field = name.removeprefix("layer").partition(".")
        place = int(number) - 1 if number.isdigit() else -1
        value = layers[place].get(field) if 0 <= place < len(layers) else None
        if isinstance(value, (int, float)) and not low <= value <= high:
            problems.append(f"固定面的構造 {preset_id} 的 {name} {value:g} 超出訓練過的 {[low, high]}")
    return problems


def untrainable_problems(materials: SearchMaterials) -> list[str]:
    """建模前先核：照這一份設定訓練出來的涵蓋，蓋不蓋得住同一份設定開跑會走到的（全部家族；建模進格子前那一次
    :func:`check_covers` 同一條）。蓋不住的重建也救不了——例如家族空腔下界是正的、成員卻有沒有空氣層的構造，訓練只抽
    換樣板、永遠抽不到——先講，不白跑訓練（審查 #1113 r1-4 補）。"""
    min_cavity_m = materials.settings.export.min_cavity_m
    trained = family_coverage(materials.settings, materials.presets)
    return (_problems(family_coverage(materials.settings, materials.presets, reachable=True), trained, min_cavity_m)
            + _member_problems(materials.settings, materials.presets))


def check_covers(training: Path, materials: SearchMaterials, fixed: Sequence[FixedTarget] = (), *,
                 reachable: Collection[str] | None = None, fixed_surfaces: Mapping[str, str] | None = None,
                 model: Path | None = None) -> None:
    """開跑前核這一場的家族與固定材料候選都在替身訓練過的範圍裡；不在就拋 :class:`SurrogateNotTrainedOn`（點名哪一個、哪一格）。

    ``training`` 是替身旁的訓練說明（``surrogate.npz`` 同資料夾的 ``training.json``）；``fixed`` 是這一場准用清單的固定材料候選；
    ``reachable`` 是這一場走得到的家族（:func:`reachable_families`），給了就只核那幾個，沒給核全部（建模進格子前那一次）；
    ``fixed_surfaces`` 是固定面（展開到面片）→ 固定成的構造代號（命令列 ``--fixed-surface``）：屬於家族的那幾份本身也要在
    訓練範圍裡，不屬於家族的要訓練真的在那幾片放過（:func:`_fixed_surface_problems`）。"""
    fixed_surfaces = dict(fixed_surfaces or {})
    fixed_presets = tuple(fixed_surfaces.values())
    trained = read_coverage(training, model=model)
    wanted = [row for row in family_coverage(materials.settings, materials.presets, reachable=True)
              if reachable is None or row.id in reachable]
    if trained is None:
        if only_product_families(materials) and not fixed and not fixed_presets:
            return
        # 舊替身照產品設定檔家族＋產品構造清單訓練（建模命令列用的就是 construction_presets.toml）：基準不跟這一場的構造清單走，
        # 不然同代號樣板換了內容（流阻、多了空氣層）兩邊一起變、比不出來。
        product = family_coverage(load_material_gradient_settings(config_path("material_gradient.toml")),
                                  load_construction_presets(config_path("construction_presets.toml")))
        extra = (_problems(wanted, product, materials.settings.export.min_cavity_m) + _member_problems(materials.settings, materials.presets, reachable)
                 + _fixed_problems(fixed, ())
                 + _fixed_preset_problems(materials.settings, materials.presets, fixed_presets, product)
                 + _fixed_surface_problems(materials.settings, fixed_surfaces, ()))
        if not extra:
            # 舊替身當作照產品設定檔家族訓練過：這一場只把產品家族收窄或拿掉幾個（照 v2 同一條「相同或更窄」），照舊收下。
            return
        raise SurrogateNotTrainedOn(f"{NOT_TRAINED_TEXT}：這份替身沒記訓練過哪些材料（材料庫接進搜尋之前建的，"
                                    f"只用產品設定檔的家族訓練過），這一場{'；'.join(extra)}")
    problems = (_problems(wanted, trained.families, materials.settings.export.min_cavity_m) + _member_problems(materials.settings, materials.presets, reachable)
                + _fixed_problems(fixed, trained.fixed)
                + _fixed_preset_problems(materials.settings, materials.presets, fixed_presets, trained.families)
                + _fixed_surface_problems(materials.settings, fixed_surfaces, trained.fixed))
    if problems:
        raise SurrogateNotTrainedOn(f"{NOT_TRAINED_TEXT}：{'；'.join(problems)}")


def scheme_saved_walls(scheme: Scheme, *, capabilities: CapabilityTable,
                       directivity: DirectivityDefaults) -> dict[str, SurfaceMaterial | MountedOnWall]:
    """這一份方案每一片現在存的材料（片名 → 材料，原樣；貼在原牆上的構造照存的整份），跟建模那一刻訓練說明記的
    「方案存檔」比（固定在方案材料的片開跑時每一步都放它）。只走方案驗證與求解輸入，不載入 JAX（網頁行程也叫）。"""
    from aosr.gradient.boundary import surface_id
    from aosr.gradient.start_config import scene_wall_materials

    saved = scene_wall_materials(scheme, capabilities=capabilities, directivity=directivity)
    return {surface_id(key): material for key, material in saved.items()}


def check_search_coverage(surrogate: Path, scheme: Scheme, materials: SearchMaterials,
                          allowed: Mapping[str, Sequence[str]], frozen: Mapping[str, str], search: Sequence[str],
                          reachable: Collection[str], *, capabilities: CapabilityTable,
                          directivity: DirectivityDefaults) -> None:
    """開跑與接續共用材料涵蓋及牆面核對，訓練說明跟著這次實際載入的替身。"""
    from aosr.gradient.surrogate_files import TRAINING_FILE

    training = surrogate.parent / TRAINING_FILE
    check_covers(training, materials, fixed_targets(allowed, materials.presets), reachable=reachable,
                 fixed_surfaces=frozen, model=surrogate)
    saved = scheme_saved_walls(scheme, capabilities=capabilities, directivity=directivity)
    check_original_walls(training, original_walls_of(saved), held_walls(saved, frozen),
                         kept_walls(saved, search, allowed), materials, model=surrogate)


def scheme_original_walls(scheme: Scheme, *, capabilities: CapabilityTable,
                          directivity: DirectivityDefaults) -> dict[str, SurfaceMaterial]:
    """這一份方案每一片的原牆（片名 → 材料；貼在原牆上的構造取它記的原牆，同 ``surrogate_training.original_walls``），
    跟建模那一刻訓練說明記的比（#1100）。"""
    return original_walls_of(scheme_saved_walls(scheme, capabilities=capabilities, directivity=directivity))


def original_walls_of(saved: Mapping[str, SurfaceMaterial | MountedOnWall]) -> dict[str, SurfaceMaterial]:
    """存的材料換成原牆：貼在原牆上的構造取它記的原牆，其他材料本身就是原牆。"""
    return {name: material.wall if isinstance(material, MountedOnWall) else material for name, material in saved.items()}


def held_walls(saved: Mapping[str, BaseModel | None], fixed_surfaces: Mapping[str, str]) -> dict[str, BaseModel | None]:
    """固定在方案材料的那幾片（展開到面片的固定面裡值是保留字 ``SCHEME_MATERIAL`` 的）現在存的材料：開跑每一步那幾片都放
    存的這一份，不交給搜尋（網頁的固定區一律是它）。"""
    return {name: saved[name] for name, preset in fixed_surfaces.items() if preset == SCHEME_MATERIAL and name in saved}


def kept_walls(saved: Mapping[str, BaseModel | None], search: Iterable[str],
               allowed: Mapping[str, Sequence[str]]) -> dict[str, BaseModel | None]:
    """交給搜尋、走得到「不貼」的片（准用清單有不貼，或沒寫清單：換樣板也換得到不貼）現在存的貼面構造：選到不貼時搜尋保留
    存的整份構造、替身每一步算它，要跟訓練說明記的存檔比（逐塊審主線第三步 3a 替-03）。存的就是原牆的片由原牆那一條核。"""
    return {name: saved[name] for name in search if isinstance(saved.get(name), MountedOnWall)
            and (allowed.get(name) is None or NONE_TARGET in allowed[name])}


def kept_problems(training: Path, kept: Mapping[str, BaseModel | None], materials: SearchMaterials,
                  names: Mapping[str, str] | None = None, labels: Mapping[str, str] | None = None,
                  *, model: Path | None = None) -> list[str]:
    """走得到不貼的搜尋片存的貼面構造（:func:`kept_walls`），跟訓練說明的存檔不同時，看替身在那一片訓練過它沒有（3a 替-03，
    協調方 12-04 定的判法）：認得出是這一場某個家族的構造（多孔層與棉厚、空腔以外的層都跟換樣板一樣，:func:`_shape_identity`）、
    那個家族訓練過、棉厚與空腔與總深在訓練盒內（邊界含等號，同 :func:`_preset_problems` 的判法），就收——訓練的角點與隨機組
    在每一片都放過那個家族貼在原牆上的構造；背後的原牆由原牆那一條核。採用第三階段結果存進去的就是這一種。認不出來（手填的
    別種板）、家族沒訓練過、或超出訓練盒，回白話原因：這幾句會上網頁，片名照 ``names``（面片代號 → 畫面上的牆名區名，網頁照
    分區頁那一支給）、材料照 ``labels``（家族代號 → 顯示名；不給照材料庫的顯示名），數字用公分，不露代號。訓練說明沒有涵蓋那一節
    的舊替身照產品家族的範圍判（同 :func:`check_covers`）。替身只算阻抗，散射不在替身與訓練裡（散射由搜尋帳本與方案檔雜湊守），
    這裡不比。"""
    from aosr.materials.library import builtin_entries

    changed = changed_held_walls(training, kept)
    if not changed:
        return []
    trained = read_coverage(training, model=model)
    seen_by_id = {family.id: family for family in (trained.families if trained is not None else family_coverage(
        load_material_gradient_settings(config_path("material_gradient.toml")),
        load_construction_presets(config_path("construction_presets.toml"))))}
    table = {preset.id: preset.material for preset in materials.presets}
    shown = labels if labels is not None else {entry.id: entry.label for entry in (*builtin_entries(), *materials.entries)}
    problems = []
    for name in changed:
        material = kept[name]
        zone = (names or {}).get(name, name)
        layers = [layer.model_dump(mode="json") for layer in material.layers] if isinstance(material, MountedOnWall) else []
        families = [item for item in materials.settings.family if item.template_preset in table
                    and _same_family({"layers": layers}, table[item.template_preset], item)]
        if not families:
            problems.append(f"{zone}現在貼的構造（選到不貼會保留它）認不出是材料庫哪一種可調材料（例如手填的別種板），"
                            "替身沒在這一區訓練過它")
            continue
        # 相符的家族都要試（3a 替-03）：任一個訓練過、內容相同、訓練盒裝得下就收；都不行才拒收。
        refused = [sentence for sentence in
                   (_kept_sentence(zone, family, seen_by_id.get(family.id), layers, table, shown,
                                   materials.settings.export.min_cavity_m) for family in families)
                   if sentence is not None]
        if len(refused) == len(families):
            problems += refused
    return problems


def _kept_sentence(zone: str, family: FamilySettings, seen: FamilyCoverage | None, layers: Sequence[Mapping[str, object]],
                   table: Mapping[str, Mapping[str, object]], shown: Mapping[str, str], min_cavity_m: float) -> str | None:
    """這一區存的構造對上 ``family`` 訓練過的盒子：裝得下回 None，裝不下回一句白話（公分、不露代號）。"""
    head = f"{zone}現在貼的 {shown.get(family.id, family.id)}構造（選到不貼會保留它）："
    if seen is None:
        return head + "替身沒訓練過這種材料"
    if (seen.template_preset, seen.template_sha256) != (family.template_preset, template_sha256(table[family.template_preset])):
        # 同一種材料換過內容（流阻之類）：認家族用的是現在的樣板，訓練盒是訓練時記的，兩邊的內容要一樣才算訓練過。
        return head + "材料內容跟替身訓練時不同（同一種材料換過內容），替身沒在這一區訓練過這個版本"
    parts = _kept_box_words(layers, seen, min_cavity_m)
    return head + "；".join(parts) if parts else None


def _kept_box_words(layers: Sequence[Mapping[str, object]], seen: FamilyCoverage, min_cavity_m: float) -> list[str]:
    """存的家族構造對上訓練盒，超出的每一樣一句白話（公分）；跟 :func:`_preset_problems` 同一套判法。"""
    def value(index: int) -> float | None:
        number = layers[index].get("thickness_m")
        return float(number) if isinstance(number, (int, float)) else None

    def span(pair: tuple[float, float]) -> str:
        return f"{centimeters(pair[0])}～{centimeters(pair[1])} 公分"

    wool, gaps = _wool_and_cavities(layers)
    parts = []
    thickness = None if wool is None else value(wool)
    if thickness is not None and not seen.thickness_m[0] <= thickness <= seen.thickness_m[1]:
        parts.append(f"棉厚 {centimeters(thickness)} 公分，超出替身訓練過的 {span(seen.thickness_m)}")
    cavities = [cavity for index in gaps if (cavity := value(index)) is not None]
    if not cavities and not _seen_bare(seen, min_cavity_m):
        parts.append("沒有空腔，替身沒訓練過沒有空腔的構造")
    for cavity in cavities:
        if seen.cavity_m is None:
            parts.append(f"空腔 {centimeters(cavity)} 公分，替身沒訓練過有空腔的構造")
        elif not seen.cavity_m[0] <= cavity <= seen.cavity_m[1]:
            parts.append(f"空腔 {centimeters(cavity)} 公分，超出替身訓練過的 {span(seen.cavity_m)}")
    if _extra_problems("", layers, seen):
        parts.append("板厚、縫寬這類其他可調參數超出替身訓練過的範圍")
    depth = sum(item for index in range(len(layers)) if (item := value(index)) is not None)
    if exceeds_depth_cap(depth, seen.max_total_depth_m):
        parts.append(f"總深 {centimeters(depth)} 公分，超過替身訓練過的上限 {centimeters(seen.max_total_depth_m)} 公分")
    return parts


def _same_family(material: Mapping[str, object], template: Mapping[str, object], family: FamilySettings) -> bool:
    return (porous_identity(material) == porous_identity(template)
            and _shape_identity(material, family) == _shape_identity(template, family)
            and _linked_mass_ok(material, template, family))


def changed_original_walls(training: Path, originals: Mapping[str, BaseModel | None]) -> tuple[str, ...]:
    """替身訓練時的原牆跟這一次方案的原牆逐片比，回換過的片名（照名字排；Astra 補審第十二批 #1100）。

    格子代號不算材料（同一份切法換材料共用一份替身），替身卻是照建模那一刻的原牆訓練的：每一組訓練材料裡沒貼的片都是
    那一份原牆，換了原牆，替身就沒見過（Astra 重現最大差 2.856 dB、尺 0.224 dB）。訓練說明的第一組「全部原牆」記了每一片
    匯出的材料，就是那一份原牆（``originals`` 是 :func:`scheme_original_walls`）。
    訓練說明沒有、讀不懂、或沒有全部原牆那一組：回空（不是這條路建的舊替身，不猜，之後的閘門照舊各自核）。"""
    sets = _trained_sets(training)
    trained = _recorded_originals(training) or sets.get("original")
    return () if trained is None else _changed(trained, originals, set(trained) | set(originals))


def _recorded_originals(training: Path) -> dict[str, object]:
    """訓練說明另外存的那一份原牆（建模寫的 originals 那一節，3a 替-04：剔留出那一組時原牆核對依據不跟著被刪掉）；
    沒有、讀不懂或不是字典就回空字典，呼叫端照舊走訓練組那一條。"""
    try:
        document = json.loads(training.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    originals = document.get("originals") if isinstance(document, dict) else None
    return dict(originals) if isinstance(originals, dict) else {}


def changed_held_walls(training: Path, held: Mapping[str, BaseModel | None]) -> tuple[str, ...]:
    """固定在方案材料的片（:func:`held_walls`）現在存的跟建模那一刻訓練說明記的「方案存檔」逐片比，回換過的片名。

    原牆沒換、只換了貼在原牆上的構造（例如固定區換成別的板或微孔板），替身每一步都算那一片放新的，訓練卻只見過舊的
    （審查 #1100 補）。存檔跟原牆一樣時訓練說明只記全部原牆那一組，那一份就是當時的存檔。都沒有：回空（同上，不猜）。"""
    sets = _trained_sets(training)
    trained = sets.get("saved", sets.get("original"))
    return () if trained is None else _changed(trained, held, set(held))


def _changed(trained: Mapping[str, object], now: Mapping[str, BaseModel | None], names: Collection[str]) -> tuple[str, ...]:
    dumped = {name: None if material is None else material.model_dump(mode="json") for name, material in now.items()}
    return tuple(sorted(name for name in names
                        if name not in trained or name not in dumped or trained[name] != dumped[name]))


def _trained_sets(training: Path) -> dict[str, dict[str, object]]:
    """訓練說明裡每一片都同一種（全部原牆 ``original``、方案存檔 ``saved``）的那幾組匯出的材料（種類 → 片名 → 材料文件）；
    讀不到、讀不懂或沒有就少那一種。"""
    try:
        document = json.loads(training.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    found: dict[str, dict[str, object]] = {}
    entries = document.get("training") if isinstance(document, dict) else None
    for entry in entries if isinstance(entries, list) else ():
        faces = entry.get("faces") if isinstance(entry, dict) else None
        materials = entry.get("materials") if isinstance(entry, dict) else None
        if not (isinstance(faces, dict) and faces and isinstance(materials, dict)):
            continue
        kinds = {face.get("kind") if isinstance(face, dict) else None for face in faces.values()}
        if len(kinds) == 1 and (kind := next(iter(kinds))) in ("original", "saved"):
            found.setdefault(str(kind), dict(materials))
    return found


def check_original_walls(training: Path, originals: Mapping[str, BaseModel | None],
                         held: Mapping[str, BaseModel | None] | None = None,
                         kept: Mapping[str, BaseModel | None] | None = None, materials: SearchMaterials | None = None,
                         names: Mapping[str, str] | None = None, labels: Mapping[str, str] | None = None,
                         *, model: Path | None = None) -> None:
    """原牆換過、或固定在方案材料的片存的換過、或走得到不貼的搜尋片存的構造替身沒訓練過就拒收、點名哪幾片（要重建替身，網頁照
    「替身核不過、要重建」那一條走）；見 :func:`changed_original_walls`、:func:`changed_held_walls`（``held`` 是
    :func:`held_walls`，跟訓練說明的存檔比）與 :func:`kept_problems`（``kept`` 是 :func:`kept_walls`，要給這一場的 ``materials``）。"""
    problems = []
    if changed := changed_original_walls(training, originals):
        problems.append(f"原牆換過（{'、'.join(changed)}），這份替身是照換之前的原牆訓練的")
    if held and (moved := changed_held_walls(training, held)):
        problems.append(f"固定的片存的材料換過（{'、'.join(moved)}），這份替身是照換之前的存檔訓練的")
    if kept and materials is None:
        raise ValueError("核走得到不貼的搜尋片要給這一場的材料（認家族、訓練盒）")
    if kept and materials is not None and (untrained := kept_problems(training, kept, materials, names, labels, model=model)):
        problems.append("；".join(untrained))
    if problems:
        raise SurrogateNotTrainedOn(f"{NOT_TRAINED_TEXT}：{'；'.join(problems)}")


def _checked_fixed_surfaces(given: Sequence[str], scheme: Scheme, materials: SearchMaterials,
                            fixed: Sequence[FixedTarget]) -> tuple[dict[str, str], dict[str, str]]:
    """命令列的固定面（原樣解好、展開到面片兩份）。建模前先核這一次訓練蓋不蓋得住它（3a 替-19：修前沒給固定材料候選就不存、
    不核，整場建完裝進格子、開跑才拒收）：不屬於任何家族的構造要准用清單的固定材料候選把它放在那幾片才訓練得到；
    屬於家族的那一份本身要在這一場家族設定訓練得出的範圍裡（開跑同兩條，``surrogate_coverage``）。蓋不住就不建。"""
    from aosr.gradient.boundary import scheme_patch_keys, surface_ids
    from aosr.gradient.fixed_surfaces import expanded_fixed_surfaces, parse_fixed_surfaces

    names = surface_ids(scheme_patch_keys(scheme))
    surfaces = parse_fixed_surfaces(given, surfaces=names)
    frozen = expanded_fixed_surfaces(surfaces, names) if surfaces else {}
    settings = materials.settings
    problems = (_fixed_surface_problems(settings, frozen, [item.coverage() for item in fixed])
                + _fixed_preset_problems(settings, materials.presets, frozen.values(),
                                         family_coverage(settings, materials.presets)))
    if problems:
        raise ValueError(f"這樣建出來的替身，搜尋開跑一定拒收（重建也一樣）：{'；'.join(problems)}。不建替身")
    return surfaces, frozen


def _bind_training(stage: Path, npz: Path) -> None:
    """訓練說明記下它是哪一份模型的（旁邊 manifest 檔的 SHA-256，3a 替-10）：模型三件都寫完之後、進格子前那一道閘門之前，
    同資料夾暫存檔換名整份換一份。開跑與網頁預覽的閘門（``check_covers``）比它，從別份替身還原來的訓練說明就拒收。"""
    import hashlib

    from aosr.gradient.surrogate_files import TRAINING_FILE
    from aosr.physics.fem_reduced_store import manifest_path

    path = stage / TRAINING_FILE
    document = json.loads(path.read_text(encoding="utf-8"))
    document[MODEL_KEY] = hashlib.sha256(manifest_path(npz).read_bytes()).hexdigest()
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
