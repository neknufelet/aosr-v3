"""設計設定 → 第三階段梯度搜尋（gradient search，用替身算梯度找材料）命令列參數（#1093）。純函式：不開行程、不寫檔。

每一區的做法照 ``zone_design.effective_modes``（沒寫的區一律固定）：
- 交給搜尋：起跑用選定家族的樣板（``template_preset``），之後換樣板也照搜尋設定；
- 固定這一組材料、保留原牆：兩種都是「用方案檔那一區自己寫的材料、不帶變數、不換樣板」，命令列寫成固定面
  ``面=scheme-material``（方案檔裡固定區放的是那一組材料、保留原牆的區放的是原牆，所以同一條路就對）。
面片的順序照命令列自己的取法（``scheme_patch_keys``），不在這裡另排。

每區准用清單（#1082 段 2-3b，設計設定的 ``allowed``，材料庫代號或 none）轉成命令列 ``--allowed 面=目標,…``：
可最佳化材料是家族代號、固定材料是 ``fixed:<代號>``、none 照寫。有清單的區起點照順序挑：選定家族在清單裡就用它、
不在就用清單裡第一個家族（設定檔順序）、都沒有家族就不貼（清單要有 none）；清單只放了固定成品就拒收（起點要是可調材料或不貼）。

深度上限（#1082 段 1-4）：設計設定的三層（房間預設／每面牆／每一區）取最小，只帶給搜尋區；開跑請求另填的只能更嚴
（兩邊取小），``depth_sources`` 記每片是哪一層擋的（``zone``／``wall``／``room``／``request``）。設計設定有一條紅的
（``zone_limits``：固定區貼太深、分區太小或出界）就不開。

個案上限跟材料組自己的限制取較嚴（#1082 段 2-4，判法在 ``aosr.gradient.depth_fit``，立面圖標紅同一把）：有上限的搜尋區，
准用的每一組（沒寫清單就是全部可調材料）照最後生效的上限（設計設定與這一跑另填取小）判，計畫記 ``depth_targets``
（每一組的生效上限與哪一條擋住）；不可用的組從 ``--allowed`` 拿掉、起點也跳過它（沒寫清單的區由命令列換樣板時自己濾），
一組都不可用就不開（「不貼」不算救）。個案上限比材料組自己的上限大不再拒收，命令列取較嚴的那一個。

左右對稱（#1206 第 2 支）：設計設定的開關開著（缺那一格就是開）時，最佳化材料、對著對稱軸互為鏡像的兩區配成一對
（``zone_symmetry.pair_zones``，分區頁看的也是這一支的結果），每一對在開跑參數多一個 ``--tie A=B``（A 是面序在前那一片）。
位置對上或只差一點的兩區先過引擎的開跑前檢查（:func:`_engine_check` 組出命令列開跑用的起跑配置，再逐對核對設定）。
位置對上的要過檢查才能進計畫，位置只差一點的要過檢查才會列切法。關掉或沒有這類候選時不叫引擎，
計畫與參數跟沒有這一格之前逐位相同。``--tie`` 只加在 :func:`start_arguments`，不進 :func:`configuration_arguments`
（建替身照那一份核固定材料）。

「鋼板直接貼在棉上」的構造不進程式最佳化（#1208 第 1 支，判斷在 ``reference_only``：界線頻率以下的數字只能參考）：
准用清單原文（設計設定存的那一份，還沒拿掉任何一組之前）裡有一筆固定材料是這種構造就拒收、點名哪一區哪一筆；
不默默拿掉、不改存檔。判在限制檢查與深度之前：太深放不下的那一筆照樣是這一句，不會先被別的理由蓋掉。
沒有這種構造時這一段一個字都不產生，計畫與參數跟之前逐位相同。命令列照舊收 ``--allowed fixed:<代號>``，這裡只管網頁。

每一區自己的可調範圍（#1199，設計設定的 ``ranges``，材料代號 → 棉厚與空腔的下上）：對材料庫核（只准收窄、棉厚是產品厚度、
收窄後放得下）跟立面圖標紅同一把（``zone_limits.zone_range_problems``，紅的就不開；命令列開跑照同一條再核一次），
第三階段頁另填的上限（分區頁看不到）收窄後放不下也拒收、同一句（:func:`_depth_targets`）。
起跑那一族有範圍時起跑值（樣板的初值）不在範圍裡不拒收：引擎照換樣板那一把把起點投影進範圍（``material_gradient.project_initial``）。
計畫記 ``ranges``（面片代號 → 家族 → 範圍），開跑參數每一族多一個 ``--range``（:func:`range_arguments`；範圍只收窄、家族代號
不變，訓練不用重建。建替身也帶：准用清單有固定材料時，建替身照投影後的起點核，起跑配置的寫法也記範圍——逐塊審主線第三步
agy 高 新-01）。沒有範圍時這一段一個字都不產生，計畫與參數跟之前逐位相同。

最佳化材料的區牆上已經貼著一層時（放進 04 過的方案，#2260），照背後那面原牆排計畫、配對與開跑（:func:`wall_start`）：
新材料取代舊的那一層。指定材料與保留原牆的區原樣；存著的方案與設計設定都不改。

這裡只擋網頁講得清楚的事（設計設定對不上方案、一區都沒交給搜尋、家族不認識、深度上限給在不是搜尋的區、准用清單的代號
不認識或排不出起點、有超過限制的區、准用的材料組一組都放不下）。
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, Self, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import (
    MOUNT_ON_WALL, NONE_TARGET, SCHEME_MATERIAL, FamilySettings, MaterialGradientSettings, Mount, fixed_target,
)
from aosr.config.paths import config_path
from aosr.gradient.boundary import scheme_patch_keys, surface_ids
from aosr.gradient.depth_fit import ZoneRange, fitting_family, material_boards_unmeasured, narrowed_family, ranged_misfits
from aosr.gradient.surface_design import absent_as_fixed, lined_surfaces, take_linings_off
from aosr.gui.depth_refusal import refused_words
from aosr.gui.material_surfaces import legacy_replacement
from aosr.gui.opening_lock import narrowed_openings
from aosr.gui.params_view import advanced_text
from aosr.gui.problem_text import SchemeProblemsError, checked_scheme
from aosr.gui.wall_words import CORNER_WORDS, wall_words
from aosr.gui.zone_areas import draft_zone_areas
from aosr.gui.zone_construction import OriginalReader
from aosr.gui.zone_design import WHOLE_WALL_KEY, DesignSettings, ZoneMode, corner_zone_cells, effective_modes, mismatches
from aosr.gui.zone_limit_context import effective_zones, expanded_zones, has_effective_area
from aosr.gui.zone_limits import (
    CandidateSelection, DepthCap, DepthLevel, DepthTargets, RangeCheck, backing_depth_m, backing_too_deep, effective_candidates, front_cap, minus_backing, no_group_words, reference_only_refusals, target_fits,
    ranged_misfit_words, target_line, zone_limits, zone_words,
)
from aosr.gui.zone_result import BaselineRefused, replaced_unseen
from aosr.gui.zone_targets import catalog_candidates, catalog_refusal, default_candidates, wrong_face
from aosr.gui.zone_symmetry import PAIR_WITHIN_M, Frame, SettingsCheck, Symmetry, Unchecked, drawn_frames, drawn_partners, pair_zones, symmetry_on
from aosr.gui.zone_symmetry_corners import corner_projections
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.library import ConstructionEntry, LibraryEntry, builtin_entries, catalog_stand_in, fixed_surface, full_library
from aosr.materials.search_library import PresetMaterial
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme
from aosr.reporting.scheme_coordinates import scheme_absent_patches

if TYPE_CHECKING:
    from aosr.gradient.surface_design import SurfaceDesign

Device = Literal["cpu", "gpu"]
# 網頁開跑一律貼在 01／03 的原牆上（2026-12-27 拿掉「背後」那一格，#2208）；舊紀錄寫的別種裝法照樣讀得到。
DEFAULT_MOUNT: Mount = MOUNT_ON_WALL
# 用哪個算的預設住進階參數清單（#1343）；清單寫了這裡不認得的值，開機就炸。
DEFAULT_DEVICE: Device = TypeAdapter(Device).validate_python(advanced_text("gradient.device"))
_LOG = logging.getLogger(__name__)
_MATERIAL: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)


class PlanRefused(ValueError):
    """這份設計設定開不了搜尋；訊息是給畫面的白話。"""


class DepthTooShallow(PlanRefused):
    """只因為深度上限太淺、有區一種材料都貼不上：回 03 放寬就好，沒有別的要改。"""


class GradientRequest(BaseModel):
    """網頁開跑時可以選的幾格；全部有預設，什麼都不給就照預設跑。

    ``max_steps`` 不給＝不帶 ``--max-steps``，照搜尋設定檔的預設（現在 60）；``max_depths`` 是牆 → 區代號 → 公尺；
    ``frequency_batch`` 是舊流程留下的格子（每批求解幾個頻點），只為讀得回舊紀錄；直解不收也不帶。
    ``gpu_index`` 是只用第幾張顯卡（#2080，``nvidia-smi -L`` 的編號；限顯卡）：兩跑各指定不同張才能同時跑。
    不給＝照舊看得見每一張卡、整台一次一跑；不給時不寫進存檔與回覆，舊的請求與計畫逐位不變。
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    family: str | None = Field(default=None, min_length=1)
    mount: Mount = DEFAULT_MOUNT
    device: Device = DEFAULT_DEVICE
    max_steps: int | None = Field(default=None, ge=1, strict=True)
    frequency_batch: int | None = Field(default=None, ge=1, strict=True)
    max_depths: dict[str, dict[str, float]] = Field(default_factory=dict)
    gpu_index: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _card_needs_gpu(self) -> Self:
        if self.gpu_index is not None and self.device != "gpu":
            raise ValueError("指定第幾張顯卡只有「用顯卡算」能選")
        return self

    @model_validator(mode="after")
    def _positive_depths(self) -> Self:
        for wall, zones in self.max_depths.items():
            for zone, depth in zones.items():
                if depth <= 0.0:
                    raise ValueError(f"{wall} 分區 {zone} 的深度上限要大於 0 公尺，收到 {depth}")
        return self


class SearchPlan(BaseModel):
    """轉好的搜尋參數：面片代號、每片做法與起跑 preset、固定面、深度上限、家族與實際步數上限。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    surfaces: tuple[str, ...]
    modes: tuple[ZoneMode, ...]
    presets: tuple[str | None, ...]
    fixed_surfaces: dict[str, str]
    max_depths: dict[str, float]
    family: str
    max_steps: int
    request: GradientRequest
    # 面片代號 → 准用目標（命令列 --allowed 的寫法）；沒有清單的面不列，舊的計畫逐位不變。
    allowed: dict[str, tuple[str, ...]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    # 面片代號 → 深度上限是哪一層擋的（zone／wall／room／request）；沒有上限的計畫不寫這一格（舊計畫逐位不變）。
    depth_sources: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    # 面片代號 → 每一組材料在那一片的判決（#1082 段 2-4）；只列有上限的搜尋區，沒有上限的計畫不寫這一格。
    depth_targets: dict[str, tuple[TargetLine, ...]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    # 成對的兩片（左右對稱，#1206）：每一對面序在前的那一片在前，對與對照前面那一片的面序；沒有就不寫這一格（舊計畫逐位不變）。
    ties: tuple[tuple[str, str], ...] = Field(default=(), exclude_if=lambda value: not value)
    # 面片代號 → 家族代號 → 這一區自己的可調範圍（#1199，命令列 --range 的寫法）；沒有就不寫這一格（舊計畫逐位不變）。
    ranges: dict[str, dict[str, ZoneRange]] = Field(default_factory=dict, exclude_if=lambda value: not value)


class DirectRequest(GradientRequest):
    """直解的開跑請求（#2208）：沒有替身那幾格。舊請求的鍵（每批頻點、完整解次數、停止殘差…）只要出現就拒收，不默默丟掉。"""

    frequency_batch: None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _no_surrogate_keys(cls, value: object) -> object:
        if isinstance(value, dict) and "frequency_batch" in value:
            raise ValueError("直解的請求沒有 frequency_batch（那是舊流程的格子）")
        return value


class DirectPlan(SearchPlan):
    """直解的搜尋參數：形狀同 :class:`SearchPlan`，請求只收 :class:`DirectRequest`。

    另外四格是開跑那一刻的來源（#2260），跟著工作紀錄存、算進分派指紋，之後改不了；值是空的就不寫，以前的工作都沒有：
    - ``source_was_peeled``：要搜的區有沒有貼著一層、拆掉才開始（:func:`wall_start`）；``peeled_surfaces`` 是拆了哪幾片，
      之後來源貼上或拆掉才認得出改過；
    - ``source_was_treated``：整份來源（固定區與斜牆也算）有沒有任何處理（:func:`source_treated`）；放進 04 時照它決定要不要
      自動指回來源，不再去讀可能已經改過的來源檔；
    - ``design_sha256``：寫進工作資料夾那份設計設定的雜湊（沒有設計設定就是空內容的雜湊，所以新開的一定有）；放進 04 之前
      要對得上。"""

    request: DirectRequest
    source_was_peeled: bool = Field(default=False, exclude_if=lambda value: not value)
    source_was_treated: bool = Field(default=False, exclude_if=lambda value: not value)
    peeled_surfaces: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    design_sha256: str = Field(default="", exclude_if=lambda value: not value)


class TargetLine(BaseModel):
    """一組材料在一片的判決：目標代號（命令列寫法）、名字、可不可用、生效上限（公尺；不可用是 None）、
    哪一條擋住（``case`` 個案上限／``material`` 材料組自己）與一句白話；放得下的可調材料另記 ``thickest_m``：
    棉最厚走到哪個規格（公尺，#2162，跟搜尋的厚度上界同一個數字），其餘與舊計畫沒有這一格。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    target: str
    label: str
    usable: bool
    effective_m: float | None
    blocker: Literal["case", "material"] | None
    text: str
    thickest_m: float | None = Field(default=None, exclude_if=lambda value: value is None)


def zone_of(surface: str) -> tuple[str, str]:
    wall, separator, zone = surface.partition("@")
    return wall, zone if separator else WHOLE_WALL_KEY


def _absent_surfaces(scheme: Scheme) -> frozenset[str]:
    """方案寫了、房間裡卻沒有牆面的那幾片（同引擎 ``direct_plan`` 認的那一份）；房間殼排不出來就當沒有，核方案那一步自己會講原因。"""
    try:
        return frozenset(surface_ids(tuple(scheme_absent_patches(scheme))))
    except ValueError:
        return frozenset()


def wall_start(scheme: Scheme, design: DesignSettings | None) -> tuple[Scheme, DesignSettings | None]:
    """搜尋從哪一份開始：最佳化材料的區已經貼著一層時，換回背後那面原牆與它自己的散射（設計設定記的那一份，沒記就不帶）。
    那一格紀錄跟著拿掉：牆露出來了，散射就在那一區上，採用時照那一區重記；結果是「不貼」也不留過期的紀錄。
    房間裡沒有牆面的區不會搜，貼著的不拆（同引擎 ``direct_plan.bare_start``）。沒有要拆的，兩份都是原本的物件。只算、不寫檔。"""
    if design is None:
        return scheme, None
    document = scheme.model_dump()
    lined = {surface: cell for surface in lined_surfaces(document) for wall, zone in (zone_of(surface),)
             if (cell := design.zones.get(wall, {}).get(zone)) is not None and cell.mode == "search"}
    if lined:
        absent = _absent_surfaces(scheme)
        lined = {surface: cell for surface, cell in lined.items() if surface not in absent}
    if not lined:
        return scheme, design
    zones = {wall: dict(cells) for wall, cells in design.zones.items()}
    for surface, cell in lined.items():
        wall, zone = zone_of(surface)
        zones[wall][zone] = cell.model_copy(update={"mounted_wall_scattering": None})
    take_linings_off(document, {surface: cell.mounted_wall_scattering for surface, cell in lined.items()})
    return Scheme.model_validate(document), design.model_copy(update={"zones": zones})


def finished_products(library: Sequence[LibraryEntry]) -> tuple[LibraryEntry, ...]:
    """材料庫裡換上去才有的那幾筆（#2260）：內建的型錄表面（磚牆、混凝土、一般硬牆面…）不算，同 ``zone_modes`` 認原牆那一條（#2025）：
    開新房間的預設牆、01 選的原牆就是它們，搜尋也選不到（``zone_targets.catalog_refusal``）；在 03 換上去的另有選料紀錄
    （``replaced_entry``），``replaced_unseen`` 照紀錄點名，不靠這一份。"""
    builtin = {entry.id for entry in builtin_entries()}
    return tuple(entry for entry in library if not (entry.id in builtin and catalog_stand_in(fixed_surface(entry))))


def source_treated(scheme: Scheme, design: DesignSettings | None, entries: Sequence[LibraryEntry]) -> bool:
    """這一份方案是不是已經動過牆（#2260）：任一區（六面、斜牆、不搜的都算）貼著一層、記著換上去之前的原牆、或整區是材料庫的
    成品（:func:`finished_products`；``entries`` 是使用者的材料庫）。房間裡沒有牆面的區貼著的不算。動過的不能整份當原牆。"""
    plan = scheme.scene.plan
    corners = (plan.corner_materials if plan is not None else None) or {}
    lined = set(lined_surfaces(scheme.model_dump()))
    return (bool(lined and lined - _absent_surfaces(scheme)) or any(isinstance(item.material, MountedOnWall) for item in corners.values())
            or (design is not None and any(cell.backing_wall is not None for cells in design.zones.values() for cell in cells.values()))
            or bool(replaced_unseen(scheme, design, finished_products((*builtin_entries(), *entries)))))


def _refuse_backing_mount(design: DesignSettings | None, request: GradientRequest) -> None:
    """背後換過的區（#1330）前層要貼在背後那一筆上：這一跑選「貼在硬底上」會把背後那一筆丟掉，開跑前就擋。"""
    if request.mount == "on_wall" or design is None:
        return
    if any(item.backing_entry is not None for zones in design.zones.values() for item in zones.values()):
        raise PlanRefused("有區背後換成材料庫的一筆，前面那幾層要貼在它上面：裝法請選「貼在原牆上」")


def _zone_materials(scheme: Scheme, design: DesignSettings | None) -> dict[tuple[str, str], object]:
    """方案每一區現在的材料（背後換過的區，扣深度要量它，#1330）；六面數字沿用原牆入口展開。
    切了分區的斜牆（#2026 第三棒）每一區照方案那一區的材料，鍵是（角名, 區代號）。"""
    corners: dict[tuple[str, str], object] = {(corner, cell.id): cell.material
                                              for corner, cells in corner_zone_cells(scheme) for cell in cells}
    if scheme.scene.surface_zones_by_wall is None and not any(
            item.mode == "search" and item.backing_entry is not None
            for zones in (design.zones if design is not None else {}).values() for item in zones.values()):
        return corners
    try:
        zones = expanded_zones(scheme)
    except BaselineRefused as exc:
        raise PlanRefused(f"這份方案的牆面材料還原不出來：{exc.__cause__ or exc}") from exc
    return {**{(wall, item.id if isinstance(item, RectangleZone) else WHOLE_WALL_KEY): item.material
               for wall, items in zones.items() for item in items}, **corners}


def _depths(request: GradientRequest, modes: Mapping[str, Mapping[str, ZoneMode]],
            design: DesignSettings | None, materials: Mapping[tuple[str, str], object],
            named: Mapping[tuple[str, str], str]) -> tuple[dict[str, float], dict[str, str]]:
    """搜尋每一區前面那幾層的上限：設計設定那三層取最小、背後換過的扣掉背後那一筆（``front_cap``，#1330）；
    這一跑另填的（``request.max_depths``）也照「從原牆往房間量」扣同一筆。``named`` 是（牆, 區）→ 方案實際的面片代號。"""
    found: dict[str, tuple[float, str]] = {}
    for wall, wall_modes in modes.items():
        for zone, mode in wall_modes.items():
            cap = front_cap(design, wall, zone, materials.get((wall, zone)))
            if mode == "search" and cap is not None:
                found[named[(wall, zone)]] = (cap.value_m, cap.level)
    designed = bool(found)
    for wall, given in request.max_depths.items():
        for zone, depth in given.items():
            found_mode = modes.get(wall, {}).get(zone)
            if found_mode is None:
                raise PlanRefused(f"深度上限給的 {wall} 分區 {zone} 方案裡沒有")
            if found_mode != "search":
                raise PlanRefused(f"{wall} 分區 {zone} 不是交給搜尋的區，不能給深度上限（固定與保留原牆的區不加層）")
            surface = named[(wall, zone)]
            behind = backing_depth_m(design, wall, zone, materials.get((wall, zone)))
            backing = behind or 0.0
            if behind is not None and material_boards_unmeasured(materials.get((wall, zone))):
                raise PlanRefused(f"{wall} 分區 {zone} 背後那一筆有薄板沒填板厚，看不出多深，算不出這一跑另填的最深前面還剩多少；"
                                  "請到材料設計補「板厚」")
            if behind is not None and catalog_stand_in(materials.get((wall, zone))):
                raise PlanRefused(f"{wall} 分區 {zone} 背後那一筆是型錄表面，不知道施工多厚，算不出這一跑另填的最深前面還剩多少；"
                                  "背後換成有分層的材料，或換回原牆")
            if behind is not None and isinstance(materials.get((wall, zone)), ConstantImpedance):
                raise PlanRefused(f"{wall} 分區 {zone} 背後那一筆只有阻抗、沒有厚度，算不出這一跑另填的最深前面還剩多少；"
                                  "背後換成有分層的材料，或換回原牆")
            if backing > 0 and backing_too_deep(depth, backing):
                raise PlanRefused(f"{wall} 分區 {zone} 這一跑另填的最深 {depth:g} 公尺沒有比背後那一筆 {backing:g} 公尺深，前面放不了東西")
            if backing > 0:
                depth = minus_backing(depth, backing)
            if surface not in found or depth < found[surface][0]:
                found[surface] = (depth, "request")
    ordered = dict(sorted(found.items()))
    sources = {surface: source for surface, (_, source) in ordered.items()}
    if not designed:
        sources = {}  # 設計設定沒有給任何一區上限：計畫照舊不寫這一格
    return {surface: depth for surface, (depth, _) in ordered.items()}, sources


def _targets(wall: str, zone: str, ids: tuple[str, ...], settings: MaterialGradientSettings,
             fixed_ids: frozenset[str]) -> tuple[str, ...]:
    """准用代號核對家族與固定材料，再換成命令列寫法；面積為零的清單已在 ``_allowed`` 清掉未知代號。"""
    families = {family.id for family in settings.family}
    unknown = [item for item in ids if item != NONE_TARGET and item not in families and item not in fixed_ids]
    if unknown:
        raise PlanRefused(f"{wall} 分區 {zone} 的准用清單有材料庫裡沒有的代號 {unknown}")
    return tuple(fixed_target(item) if item in fixed_ids and item not in families and item != NONE_TARGET else item for item in ids)


def _start_preset(wall: str, zone: str, targets: tuple[str, ...] | None, family: FamilySettings,
                  settings: MaterialGradientSettings, unusable: frozenset[str], names: Mapping[str, str]) -> str | None:
    """起點：選定家族（在清單裡、放得下）→ 清單裡（沒清單就是全部）第一個放得下的家族（設定檔順序）→ 不貼。
    都沒有就拒收，原文跟立面圖那一區的紅框同一套白話（#1176）；牆名照 ``names``（方案的前後左右）。"""
    if (targets is None or family.id in targets) and family.id not in unusable:
        return family.template_preset
    listed = [item for item in settings.family if (targets is None or item.id in targets) and item.id not in unusable]
    if listed:
        return listed[0].template_preset
    if targets is None or NONE_TARGET in targets:
        return None
    raise PlanRefused(f"{zone_words(wall, zone, names)}只放了固定成品，程式沒得選：程式要從一個能調的東西開始，請在立面圖這一區加上「不貼」"
                      "或一種可調材料（例如 48K 玻璃棉），或把做法改成「指定材料」")


def _allowed(design: DesignSettings | None, targets: DepthTargets, depths: Mapping[str, float],
             named: Mapping[tuple[str, str], str],
             areas: Mapping[str, Mapping[str, float | None]]) -> dict[tuple[str, str], tuple[str, ...]]:
    found = {}
    for wall, zones in (design.zones if design is not None else {}).items():
        for zone, item in zones.items():
            if item.allowed is not None:
                allowed = item.allowed
                active = has_effective_area(areas, wall, zone)
                if not active:
                    families = {family.id for family in targets.settings.family}
                    allowed = tuple(code for code in item.allowed if code == NONE_TARGET or code in families) or default_candidates(targets, wall)
                selection = CandidateSelection(allowed=allowed, ranges=item.ranges, cap=depths.get(named[(wall, zone)]) if active else None)
                found[(wall, zone)] = effective_candidates(selection, targets).allowed
            elif item.mode == "search" and (usable := default_candidates(targets, wall)) != default_candidates(targets):
                # 沒寫清單、預設候選裡有不能用在這一面被濾掉的：把濾過的清單寫進計畫，引擎才不會換過去（5-06 收窄）。
                # 沒濾掉的不寫，跟以前逐位相同（引擎沒給清單的面照舊換全部家族與不貼）。
                found[(wall, zone)] = usable
    return found


def _ranges(design: DesignSettings | None) -> dict[tuple[str, str], dict[str, ZoneRange]]:
    """每一區自己的可調範圍（區 → 材料代號 → 範圍）。對材料庫核（只准收窄、棉厚是產品厚度、收窄後放得下）在前面
    立面圖標紅那一把（``saved_refusals`` → ``zone_limits.zone_range_problems``，判法 ``depth_fit.range_problem``）已經擋過、
    紅的就不開；命令列開跑再照同一條核一次（``fixed_surfaces.check_ranges``）。"""
    return {(wall, zone): dict(sorted(item.ranges.items()))
            for wall, zones in (design.zones if design is not None else {}).items()
            for zone, item in zones.items() if item.ranges is not None}


def used_ranges(plan: SearchPlan, settings: MaterialGradientSettings) -> dict[str, dict[str, dict[str, object]]]:
    """開跑預覽給畫面的（#1199）：有範圍的每一片每一族實際用的範圍——棉厚下上、切過的產品厚度、空腔下上
    （材料搜尋不調空腔是 None）。棉厚切到那一片深度放得下的最厚規格（#2162，同搜尋的厚度上界）。只排給人看，不進計畫。"""
    found: dict[str, dict[str, dict[str, object]]] = {}
    for surface, families in plan.ranges.items():
        for code, given in families.items():
            family = settings.family_by_id(code)
            narrowed = narrowed_family(family, given)
            narrowed = fitting_family(narrowed, plan.max_depths.get(surface, narrowed.max_total_depth_m))
            found.setdefault(surface, {})[code] = {
                "porous_m": [narrowed.thicknesses_m[0], narrowed.thicknesses_m[-1]], "thicknesses_m": list(narrowed.thicknesses_m),
                "cavity_m": None if family.initial_cavity_m is None else list(narrowed.cavity_range_m)}
    return found


def _refuse_catalog_candidates(design: DesignSettings | None, targets: DepthTargets, names: Mapping[str, str]) -> None:
    """准用清單原文裡有型錄表面（門、窗、石膏板牆這類原有表面）就拒收（逐塊審主線第五步 Astra 5b 5-08）：不當最佳化候選，
    跟分區頁當場標紅同一份判法（``zone_targets.catalog_candidates``）。"""
    for wall, zones in (design.zones if design is not None else {}).items():
        for zone, item in zones.items():
            for code in catalog_candidates(item.allowed, targets):
                raise PlanRefused(f"{zone_words(wall, zone, names)}的准用清單裡的{catalog_refusal(code, targets)}")


def _refuse_wrong_face(design: DesignSettings | None, targets: DepthTargets, names: Mapping[str, str]) -> None:
    """材料庫的位置（哪一筆能用在哪幾面）：自己在准用清單寫了不能用在這一面的就拒收、點名哪一面哪一筆（逐塊審主線第五步
    Astra 5b 5-06：修前只核代號在不在、不核能用在哪一面）。沒寫清單的區不拒收：預設候選照面別濾掉不能用在那一面的
    （:func:`~aosr.gui.zone_targets.default_candidates`；5-06 收窄：修前連沒寫清單的區也整個拒收）。"""
    for wall, zones in (design.zones if design is not None else {}).items():
        for zone, item in zones.items():
            if item.mode != "search" or item.allowed is None:
                continue
            for code in item.allowed:
                if (found := wrong_face(targets, wall, code)) is not None:
                    raise PlanRefused(f"{zone_words(wall, zone, names)}的准用清單裡的「{targets.label(code)}」不能用在這一面"
                                      f"（{found.reason}）：請在清單裡選一種能用在{names.get(wall, wall)}的材料，"
                                      "或把做法改成指定材料")


def _refuse_reference_only(scheme: Mapping[str, object], design: DesignSettings | None, targets: DepthTargets,
                           names: Mapping[str, str]) -> None:
    """准用清單原文裡有「鋼板直接貼在棉上」的固定材料就拒收（#1208）：寫排第一的那一組的整句
    （分區頁列的是同一支 ``zone_limits.reference_only_refusals`` 的每一組，順序也是它排的）。"""
    refused = reference_only_refusals(scheme, design, targets, names)
    if refused:
        raise PlanRefused(str(refused[0]["text"]))


def builtin_depth_targets(settings: MaterialGradientSettings) -> DepthTargets:
    """沒有材料庫可讀時（考卷、命令列以外的呼叫）的材料組：這份設定的家族＋內建構造預設當固定材料，名字照代號。"""
    presets = load_construction_presets(config_path("construction_presets.toml"))
    labels = {entry.id: entry.label for entry in builtin_entries()}
    return DepthTargets(settings, {preset.id: _MATERIAL.validate_python(preset.material) for preset in presets}, labels)


def library_depth_targets(settings: MaterialGradientSettings, entries: Sequence[LibraryEntry], *,
                          read_original: OriginalReader | None = None) -> DepthTargets:
    """網頁那一份：``settings`` 已接上使用者可最佳化材料（``with_user_materials``）；固定材料是內建構造加使用者的固定材料，
    名字照材料庫。"""
    entries = (*full_library(None), *entries)
    return DepthTargets(settings, {entry.id: material for entry in entries if (material := fixed_surface(entry)) is not None},
                        {entry.id: entry.label for entry in entries},
                        frozenset(entry.id for entry in entries if isinstance(entry, ConstructionEntry) and entry.backing != "zone_wall"),
                        frozenset(entry.id for entry in entries if isinstance(entry, ConstructionEntry) and entry.backing == "zone_wall"), read_original,
                        frozenset(entry.id for entry in entries if legacy_replacement(entry)), whole_library=True,
                        entries=tuple(entries))


_LEVEL_WORDS = {"zone": "這一塊", "wall": "這面牆", "room": "房間預設", "request": "這一跑另填"}


def _depth_targets(design: DesignSettings | None, surfaces: Sequence[str], pairs: list[tuple[str, str]],
                   per_surface: tuple[ZoneMode, ...],
                   depths: Mapping[str, float], sources: Mapping[str, str], targets: DepthTargets,
                   names: Mapping[str, str]) -> dict[str, tuple[TargetLine, ...]]:
    """交給搜尋、有上限的每一區，准用的每一組在生效上限下的判決（開跑預覽那一格；准用清單照它拿掉放不下的組）。

    寫了可調範圍的組照收窄後的判（#1199，同分區頁 ``zone_limits._target_problems`` 與命令列 ``check_depth_targets``）：
    收窄後放不下的（``depth_fit.ranged_misfits``）拒收，句子同分區頁那一句（``ranged_misfit_words``）。分區頁看不到
    第三階段頁另填的上限（``GradientRequest.max_depths``），那一格只有這裡擋得到；這裡在左右對稱那一段之前，
    所以不會變成「建不出起跑配置、悄悄不綁」。准用的組一組都放不下照舊拒收。"""
    found: dict[str, tuple[TargetLine, ...]] = {}
    for surface, (wall, zone), mode in zip(surfaces, pairs, per_surface, strict=True):
        if mode != "search" or surface not in depths:
            continue
        item = design.zones.get(wall, {}).get(zone) if design is not None else None
        given = None if item is None else item.ranges
        # 沒寫清單的區照面別濾過的預設候選判（5-06 收窄）；寫了清單的照清單。
        allowed = item.allowed if item is not None and item.allowed is not None else default_candidates(targets, wall)
        fits = target_fits(allowed, depths[surface], targets, given)
        if not fits:
            continue
        source = sources.get(surface, "request")
        cap = DepthCap(depths[surface], cast(DepthLevel, source if source in ("zone", "wall", "room") else "zone"))
        lines = [target_line(fit, cap, targets, level_words=_LEVEL_WORDS.get(source, source)) for fit in fits]
        misfits = ranged_misfits(fits, given)
        if misfits:
            raise PlanRefused(f"{zone_words(wall, zone, names)}：" + "；".join(
                ranged_misfit_words(fit, cap, targets, level_words=_LEVEL_WORDS.get(source, source)) for fit in misfits))
        if not any(fit.usable for fit in fits):
            raise PlanRefused(f"{zone_words(wall, zone, names)}：{no_group_words(lines)}")
        found[surface] = tuple(TargetLine.model_validate(line) for line in lines)
    return dict(sorted(found.items()))


class TieInputs(NamedTuple):
    """引擎核綁定要的、計畫本身沒帶的那幾樣（命令列開跑時自己讀的）：構造清單（不給是產品構造預設）、使用者材料
    （准用清單點名的固定材料從這裡接進構造清單，同命令列）、能力表的路徑（不給是產品那一份）。"""

    presets: tuple[PresetMaterial, ...] | None = None
    entries: tuple[LibraryEntry, ...] = ()
    capabilities: Path | None = None


# 引擎拒收一對時說的是哪一項（``ties.TieRefused.what``）→ 給人看的一句。
_TIE_WORDS = {"准用清單": "兩區讓程式選的材料不一樣", "家族": "兩區讓程式選的材料不一樣（起點的材料不同）",
              "起跑樣板": "兩區讓程式選的材料不一樣（起點的材料不同）", "θ 上下界": "兩區可調的範圍不一樣",
              "深度上限": "兩區的最深不一樣", "可調範圍": "兩區可調的範圍不一樣", "裝法": "兩區的裝法不一樣", "fixed": "其中一區不是最佳化材料",
              "missing": "其中一區不在這一份方案的分區裡"}


_CODE_LEFT = re.compile(r"[A-Za-z]{2,}|[\\/_@\[\]{}]")  # 換過牆名之後還剩的英文字、路徑與代號


def _start_reason(error: Exception, scheme: Scheme, surfaces: Sequence[str]) -> str | None:
    """引擎拒收的那一句能不能給人看：面片代號換成畫面上的叫法之後，還有程式的話（英文、路徑、代號）就不給，回 None。"""
    names, text = wall_words(scheme) | CORNER_WORDS, str(error)
    for surface in sorted(surfaces, key=len, reverse=True):
        text = re.sub(rf"(?:面 )?(?<![\w@]){re.escape(surface)}(?![\w@-]) ?", zone_words(*zone_of(surface), names), text)
    said = text.strip().rstrip("。")
    return said if said and "\n" not in said and _CODE_LEFT.search(said) is None else None


def _engine_check(scheme: Scheme, plan: SearchPlan, settings: MaterialGradientSettings, inputs: TieInputs) -> SettingsCheck:
    """位置對上或只差一點的兩區設定是否相同，交給引擎的開跑前檢查 ``aosr.gradient.ties.check_ties_against_start``。

    起跑配置用命令列開跑同一支（``start_config.start_configuration``，構造清單照命令列的接法），第一次被問才建（要載入搜尋那一層，
    沒有位置對上或只差一點的兩區就不載入）；起跑配置本身引擎就不收時，每一對都算沒配成，回 :class:`Unchecked`
    （不是這一對設定不一樣；例外原文進伺服器記錄，講得成白話的那一句也接在後面，:func:`_start_reason`）。
    房間裡沒有牆面的片照開跑那一條當固定（``surface_design.absent_as_fixed``，#2260）：它貼著什麼都不擋別的區，自己也不配對。"""
    absent = _absent_surfaces(scheme)
    built: list[tuple[tuple[SurfaceDesign, ...], dict[str, tuple[str, ...]], dict[str, dict[str, ZoneRange]]] | Unchecked] = []

    def check(first: str, second: str) -> str | Unchecked | None:
        from aosr.config.capabilities import load_capabilities
        from aosr.config.directivity_defaults import load_directivity_defaults
        from aosr.config.material_gradient import fixed_target_id
        from aosr.gradient.fixed_surfaces import expanded_ranges, fixed_targets_of
        from aosr.gradient.start_config import presets_table, scene_wall_materials, start_configuration
        from aosr.gradient.ties import TieRefused, check_ties_against_start
        from aosr.materials.search_library import fixed_candidates, user_fixed_entries

        if first in absent or second in absent:
            return "其中一區整塊在房間外面，程式不會調它"
        if not built:
            try:
                table = presets_table() if inputs.presets is None else inputs.presets
                targets = fixed_targets_of(plan.allowed)
                if targets:
                    listed = user_fixed_entries([fixed_target_id(target) for target in targets], inputs.entries)
                    table = (*table, *fixed_candidates(targets, table, listed))
                original = scene_wall_materials(
                    scheme, capabilities=load_capabilities(inputs.capabilities or config_path("capabilities.toml")),
                    directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
                fixed, caps, allowed, ranges = absent_as_fixed(absent, plan.fixed_surfaces, plan.max_depths, plan.allowed, plan.ranges)
                designs, expanded = start_configuration(original, settings, table, plan.presets, mount=plan.request.mount,
                                                        fixed=fixed, caps=caps, allowed=allowed, ranges=ranges)
                built.append((designs, expanded, expanded_ranges(ranges, [design.surface_id for design in designs])))
            except (ValueError, OSError) as error:  # 引擎拒收，或檢查要的檔讀不到：都不讓分區頁的限制檢查整支倒掉
                # 原文是程式的話（代號、路徑），只進伺服器記錄，不上畫面。
                _LOG.warning("左右對稱：建不出開跑那一組起跑配置，核不了綁定：%s", error)
                said = _start_reason(error, scheme, plan.surfaces)
                because = "" if said is None else f"（{said}）"
                built.append(Unchecked("這份設定開跑前檢查沒過", f"這份設定開跑前檢查沒過{because}，先看不了兩區的設定一不一樣。"))
        start = built[0]
        if isinstance(start, Unchecked):
            return start
        try:
            # 起跑設計、准用清單、可調範圍（都展開到面片）；沒寫准用清單的區照換樣板實際用的那一份比（#1213 審查）。
            check_ties_against_start(((first, second),), *start, settings=settings)
        except TieRefused as error:
            return _TIE_WORDS.get(error.what, f"兩區的{error.what}不一樣")
        return None

    return check


def plan_symmetry(scheme: Scheme, design: DesignSettings | None, plan: SearchPlan, settings: MaterialGradientSettings,
                  inputs: TieInputs | None = None) -> Symmetry:
    """這一份計畫的配對結果（成對的、沒配成的與原因）：``zone_symmetry.pair_zones`` 配上引擎的開跑前檢查。
    ``plan`` 只拿起跑配置那幾格（起跑樣板、裝法、固定面、深度上限、准用清單），帶不帶 ``ties`` 都一樣。"""
    if plan.request.mount == MOUNT_ON_WALL:
        scheme, design = wall_start(scheme, design)
    return pair_zones(scheme, design, _engine_check(scheme, plan, settings, inputs or TieInputs()))


def draft_symmetry(document: object, design_value: object,
                   plan: Callable[[Scheme, DesignSettings | None], tuple[SearchPlan, MaterialGradientSettings, TieInputs]]
                   ) -> dict[str, object]:
    """分區頁要的配對（表單草稿＋還沒存的設計設定）：算得出來回 ``available: True`` 加 :class:`Symmetry` 的每一格；
    草稿還不是一份合法方案、或設計設定格式不對，回 ``available: False`` 與一句原因。``plan`` 回不帶綁定的計畫
    （:func:`plan_search` 的 ``pair=False``）、搜尋設定與 :class:`TieInputs`，只在有位置對上或只差一點的兩區時才叫；
    它說開不了（:class:`PlanRefused`）時那幾對照那個原因算沒配成。"""
    try:
        scheme = checked_scheme(document)
    except SchemeProblemsError as exc:
        return {"available": False, "partners": {}, "message": exc.first_fix()}
    try:
        design = None if design_value is None else DesignSettings.model_validate(design_value)
    except ValidationError:
        return {"available": False, "partners": {}, "message": "設計設定格式不對，先算不了哪幾區成對"}
    scheme, design = wall_start(scheme, design)  # 跟開跑同一份：貼著一層的最佳化材料區照原牆比
    checks: list[SettingsCheck] = []

    def check(first: str, second: str) -> str | Unchecked | None:
        if not checks:
            try:
                base, settings, inputs = plan(scheme, design)
                checks.append(_engine_check(scheme, base, settings, inputs))
            except PlanRefused as error:  # 原文是寫給畫面的白話，照寫
                refused = Unchecked("這份設定現在開不了搜尋", f"這份設定現在開不了搜尋：{str(error).rstrip('。')}。")
                checks.append(lambda first, second: refused)
        return checks[0](first, second)

    result = pair_zones(scheme, design, check)
    frame = Frame(scheme, result.axis) if result.axis else None
    return {"available": True, **result.model_dump(mode="json"), "partners": drawn_partners(scheme, frame) if frame else {},
            "projections": {**{wall: frame.projection(wall) for wall in frame.sizes}, **corner_projections(scheme)} if frame else {},
            "placement_refusals": {z.surface: refused[1] for z in drawn_frames(scheme)
                                   if (refused := frame.mirror_refusal(z))} if frame else {},
            "pair_within_m": PAIR_WITHIN_M, "ranges_differ": _TIE_WORDS["可調範圍"]}


def plan_search(scheme: Scheme, design: DesignSettings | None, request: GradientRequest,
                settings: MaterialGradientSettings, fixed_ids: frozenset[str] = frozenset(), *,
                range_check: RangeCheck | None = None, depth_targets: DepthTargets | None = None,
                tie_inputs: TieInputs | None = None, pair: bool = True) -> SearchPlan:
    """``fixed_ids`` 是材料庫裡固定材料的代號（內建構造預設＋使用者的固定材料），准用清單照它認固定材料；
    ``range_check`` 給了就連可信範圍一起擋（跟立面圖標紅同一把，網頁開跑與建替身傳材料頁那一支）；
    ``depth_targets`` 是判材料組放不放得進上限的那一份（網頁傳接了材料庫的，不給就用 :func:`builtin_depth_targets`）；
    ``tie_inputs`` 是引擎核綁定要的那幾樣（網頁傳接了材料庫的）；``pair=False`` 不配對（分區頁要自己拿整份配對結果時用）。"""
    if request.mount == MOUNT_ON_WALL:
        scheme, design = wall_start(scheme, design)
    plan = _plan_without_ties(scheme, design, request, settings, fixed_ids, range_check=range_check, depth_targets=depth_targets)
    if not pair or not symmetry_on(design):
        return plan
    check = _engine_check(scheme, plan, settings, tie_inputs or TieInputs())

    def strict(first: str, second: str) -> str | Unchecked | None:
        # 正式組計畫：開跑前檢查做不成就拒收，不准把對稱的區悄悄當成各自調、開出左右不對稱的搜尋
        # （逐塊審主線第五步 agy 5B-05；分區頁的預覽照舊回「沒配成」，那一條走 plan_symmetry）。
        refused = check(first, second)
        if isinstance(refused, Unchecked):
            raise PlanRefused(f"左右對稱開著，但{refused.because.rstrip('。')}；先改好再開")
        return refused

    pairs = pair_zones(scheme, design, strict).pairs
    return plan if not pairs else plan.model_copy(update={"ties": tuple((item.first, item.second) for item in pairs)})


def _plan_without_ties(scheme: Scheme, design: DesignSettings | None, request: GradientRequest,
                       settings: MaterialGradientSettings, fixed_ids: frozenset[str], *,
                       range_check: RangeCheck | None, depth_targets: DepthTargets | None) -> SearchPlan:
    problems = mismatches(design, scheme) if design is not None else []
    if problems:
        raise PlanRefused("設計設定跟方案對不上（" + "；".join(problems) + "），先在立面圖重存每一區的做法")
    targets_for_depth = depth_targets if depth_targets is not None else builtin_depth_targets(settings)
    names = wall_words(scheme) | CORNER_WORDS
    document = scheme.model_dump(mode="json")
    areas = draft_zone_areas(document)
    # 門窗那一區預設只准可拆的做法（#1979）：沒寫清單的收窄成「不貼」加說好的活動板；寫了貼死的由下面的限制檢查拒收。
    design = narrowed_openings(scheme, design, targets_for_depth, areas)
    checked_design = None if design is None else design.model_copy(update={"zones": effective_zones(design.zones, areas)})
    _refuse_reference_only(document, checked_design, targets_for_depth, names)
    _refuse_catalog_candidates(checked_design, targets_for_depth, names)
    _refuse_wrong_face(checked_design, targets_for_depth, names)
    refusals, shallow = refused_words(document, checked_design, range_check, targets_for_depth)
    if refusals:
        raise PlanRefused("有超過限制的區（立面圖上標紅的），先改好再開：" + "；".join([*refusals, *filter(None, [shallow])]))
    if shallow:
        raise DepthTooShallow(shallow)
    modes = effective_modes(design, scheme)
    surfaces = surface_ids(scheme_patch_keys(scheme))
    pairs = [zone_of(surface) for surface in surfaces]
    listed = {(wall, zone) for wall, zones in modes.items() for zone in zones}
    if set(pairs) != listed or len(pairs) != len(listed):
        raise RuntimeError(f"方案的面片 {list(surfaces)} 跟設計設定的區 {sorted(listed)} 不是同一組")
    per_surface = tuple(modes[wall][zone] for wall, zone in pairs)
    # (牆, 區) → 命令列的面片代號，照方案實際切出來的面片（``scheme_patch_keys``）對回去，不從區代號猜：
    # 矩形區叫 whole_wall 時猜出來的是整面的牆名，範圍、上限、准用清單到了命令列會套到整面牆（#1224 審查）。
    named = dict(zip(pairs, surfaces, strict=True))
    if "search" not in per_surface:
        raise PlanRefused("沒有任何一區交給搜尋：每一區都定了，就用一般計算直接算，不必開第三階段搜尋")
    try:
        family = settings.family_by_id(request.family) if request.family is not None else settings.family[0]
    except ValueError as error:
        raise PlanRefused(f"{error}；可選：{'、'.join(item.id for item in settings.family)}") from error
    _refuse_backing_mount(checked_design, request)
    ranges = _ranges(checked_design)
    depth_request = request.model_copy(update={"max_depths": effective_zones(request.max_depths, areas)})
    depths, sources = _depths(depth_request, effective_zones(modes, areas), checked_design,
                              _zone_materials(scheme, checked_design), named)
    choices = _allowed(design, targets_for_depth, depths, named, areas)
    allowed = {pair: _targets(*pair, ids, settings, fixed_ids) for pair, ids in choices.items()}
    lines = _depth_targets(design, surfaces, pairs, per_surface, depths, sources, targets_for_depth, names)
    unusable = {surface: frozenset(line.target for line in found if not line.usable) for surface, found in lines.items()}
    presets = tuple(_start_preset(*pair, allowed.get(pair), family, settings, unusable.get(named[pair], frozenset()), names)
                    if mode == "search" else None for pair, mode in zip(pairs, per_surface, strict=True))
    return SearchPlan(
        surfaces=surfaces, modes=per_surface,
        presets=presets,
        fixed_surfaces={surface: SCHEME_MATERIAL for surface, mode in zip(surfaces, per_surface, strict=True)
                        if mode != "search"},
        max_depths=depths, depth_sources=sources, depth_targets=lines, family=family.id,
        max_steps=request.max_steps if request.max_steps is not None else settings.descent.max_steps, request=request,
        allowed={named[pair]: targets for pair, targets in sorted(allowed.items())},
        ranges={named[pair]: given for pair, given in sorted(ranges.items())})


SearchPlan.model_rebuild()


def fixed_depths(plan: SearchPlan, scheme: Scheme, design: DesignSettings | None,
                 targets: DepthTargets) -> dict[str, dict[str, object]]:
    """開跑預覽「深度上限」那一格給固定區用的（#1082 段 2-9）：跟立面圖同一次限制檢查（``zone_limits``，選了材料庫的
    實測表照底構造算總深那一條也在裡面）的生效上限（``cap``：值與哪一層，沒給是 None）與深度那幾條原句（``lines``）。
    只排給人看，不進計畫（計畫存在工作記錄裡、舊的逐位不變）；保留原牆與交給搜尋的區不列。"""
    result = zone_limits(scheme.model_dump(mode="json"), None if design is None else design.model_dump(mode="json"),
                         depth_targets=lambda: targets)
    caps = cast(dict[str, dict[str, dict[str, object]]], result["caps"])
    zones = cast(dict[str, dict[str, list[dict[str, str]]]], result["zones"])
    found: dict[str, dict[str, object]] = {}
    for surface, mode in zip(plan.surfaces, plan.modes, strict=True):
        if mode != "fixed":
            continue
        wall, zone = zone_of(surface)
        cap = caps.get(wall, {}).get(zone)
        found[surface] = {"cap": None if cap is None else {"value_m": cap["value_m"], "level": cap["level"]},
                          "lines": [{"level": line["level"], "text": line["text"]}
                                    for line in zones.get(wall, {}).get(zone, []) if line["code"].startswith("depth_")]}
    return found


def configuration_arguments(plan: SearchPlan) -> list[str]:
    """開跑那一組起跑配置的命令列參數（起跑樣板、裝法、固定面、深度上限；准用清單另交）：建替身照它核固定材料
    （#1082 段 2-8），寫法跟 :func:`start_arguments` 同一份。"""
    arguments = ["--presets", ",".join("none" if preset is None else preset for preset in plan.presets),
                 "--mount", plan.request.mount]
    for surface, material in plan.fixed_surfaces.items():
        arguments.extend(("--fixed-surface", f"{surface}={material}"))
    for surface, depth in plan.max_depths.items():
        arguments.extend(("--max-depth", f"{surface}={depth!r}"))
    return arguments


def range_arguments(plan: SearchPlan) -> list[str]:
    """每一區的可調範圍（#1199）的命令列參數：開跑與建替身同一份（建替身照投影後的起點核固定材料，新-01）；
    寫法跟命令列讀回那一支同一份。沒有範圍是空的。"""
    from aosr.gradient.fixed_surfaces import range_argument

    return [item for surface, families in plan.ranges.items() for code, given in families.items()
            for item in ("--range", range_argument(surface, code, given))]


def endpoint_arguments(folder: Path, request: GradientRequest, store: Path) -> list[str]:
    """算終點的命令列：兩份正式 04 用跟搜尋同一種裝置、同一張卡，各自照規定表；``store`` 是幾份搜尋共用的那個夾。"""
    return ["endpoint", str(folder), "--device", request.device, *gpu_arguments(request.gpu_index), "--formal-store", str(store), "--compute-check"]


def cache_arguments(root: Path) -> list[str]:
    """固定模型的快取放哪；網頁資料夾是這個程式自己的，放不下時准它清掉沒人在用的。開始與接續共用。"""
    return ["--model-cache", str(root), "--clean-model-cache"]


def gpu_arguments(gpu_index: int | None) -> list[str]:
    """只用第幾張顯卡（#2080）的命令列參數；開始與接續共用（卡號不進搜尋身分，接續要再給一次）。沒指定是空的。"""
    return [] if gpu_index is None else ["--gpu-index", str(gpu_index)]


def start_arguments(plan: SearchPlan) -> list[str]:
    """``aosr.gradient.cli start`` 裡跟設計有關的那幾格（方案、根目錄等由呼叫端補）。"""
    configuration = configuration_arguments(plan)
    # 順序照舊：起跑樣板、裝法、裝置、固定面、深度上限……
    arguments = [*configuration[:4], "--device", plan.request.device, *gpu_arguments(plan.request.gpu_index),
                 *configuration[4:]]
    if plan.request.max_steps is not None:
        arguments.extend(("--max-steps", str(plan.request.max_steps)))
    for surface, targets in plan.allowed.items():
        arguments.extend(("--allowed", f"{surface}={','.join(targets)}"))
    arguments.extend(range_arguments(plan))
    # 成對的兩片（#1206）：只加在這裡、不進 configuration_arguments（建替身照那一份核固定材料，綁定不改起跑配置）。
    for first, second in plan.ties:
        arguments.extend(("--tie", f"{first}={second}"))
    return arguments
