"""固定面的共用設定：現有材料庫 id，沿用方案整面材料的解析入口；空設定不改舊格式。

材料除了構造預設 id，還收保留字 :data:`SCHEME_MATERIAL`：那一面（或那一區）用方案檔自己寫的材料、不帶變數、
不參與換樣板（網頁的「固定這一組材料」與「保留原牆」都走這條，#1093）。保留字含連字號，構造預設與使用者材料庫的
id 只收小寫英數與底線，永遠撞不到。
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Annotated

from pydantic import AfterValidator

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import (
    FIXED_TARGET_PREFIX, NONE_TARGET, SCHEME_MATERIAL as SCHEME_MATERIAL, FamilySettings, MaterialGradientSettings, Mount,
    is_fixed_target,
)
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.gradient.boundary import is_corner_surface, patch_key
from aosr.gradient.depth_fit import (
    ZoneRange, family_fit, fit_words, fitting_thicknesses, fixed_fit, narrowed_family, range_problem, range_thicknesses, ranged_misfits, target_fit,
)
from aosr.gradient.surface_design import SurfaceDesign, designs_from_presets
from aosr.materials.search_library import PresetMaterial
from aosr.materials.construction_models import SurfaceMaterial
from aosr.physics.report_surfaces import WholeWallZone


def _check_face_names(value: Mapping[str, str]) -> None:
    for name in value:
        patch_key(name)
        wall, separator, _ = name.partition("@")
        if separator and wall in value:
            raise ValueError(f"同一面不能同時給牆名與面片代號：{wall}")


def _check_material_ids(value: Mapping[str, str]) -> None:
    ids = {preset.id for preset in load_construction_presets(config_path("construction_presets.toml"))}
    for face, material in value.items():
        if material != SCHEME_MATERIAL and material not in ids:
            raise ValueError(f"固定面 {face} 的材料 id {material!r} 不在現有材料庫")


def check_surface_left(value: Mapping[str, str], surfaces: Sequence[str] | int | None) -> None:
    """至少要留一片可換。``surfaces`` 是這一場的面片代號，或只知道片數（命令列 ``--presets`` 的個數、
    ``project.json`` 的 presets）；不給是還不知道方案。

    沒有斜牆分區的方案（面片代號裡沒有斜牆分區、片數不超過六片、或還不知道）六面全列就是全部面片固定，照舊拒收。
    切了斜牆分區的方案（#2026 第二棒 R1）六面外框全固定還留得下斜牆分區可調，不照六面擋；但每一片都被固定清單蓋到
    （片名本身，或外框分區所在那面的牆名）就是全部面片固定，當場拒收（#2026 第二棒 R2）。只知道片數時看不出牆名
    展成幾片，至少固定的鍵數已經到總片數就拒收（每個合法的鍵至少蓋一片、彼此不重疊）。其餘由知道實際面片的
    :func:`expanded_fixed_surfaces` 再核一次。"""
    if isinstance(surfaces, int):
        corners = surfaces > len(Wall.all())
        everything = bool(value) and len(value) >= surfaces
    elif surfaces is None:
        corners = everything = False
    else:
        corners = any(is_corner_surface(name) for name in surfaces)
        everything = bool(value) and bool(surfaces) and all(
            name in value or name.partition("@")[0] in value for name in surfaces)
    if {wall.wall_name() for wall in Wall.all()} <= value.keys() and not corners:
        raise ValueError("不能全部六面固定：至少留一面可換")
    if everything:
        raise ValueError("不能全部面片固定：至少留一面可換")


def checked_fixed_surfaces(value: Mapping[str, str], *, surfaces: Sequence[str] | int | None = None) -> dict[str, str]:
    """面名與材料 id 都必須認得（或是保留字 :data:`SCHEME_MATERIAL`），至少留一面可換（:func:`check_surface_left`，
    ``surfaces`` 同它）；排序使保存與身分不受選項順序影響。"""
    _check_face_names(value)
    check_surface_left(value, surfaces)
    _check_material_ids(value)
    return dict(sorted(value.items()))


def saved_fixed_surfaces(value: Mapping[str, str]) -> dict[str, str]:
    """存檔那一格：面名與材料 id 都必須認得，照面名排序。「至少留一面可換」要看這一場的面片，由各存檔的模型層照
    文件自己記的面片代號（或片數）核（:func:`check_surface_left`，#2026 第二棒 R1）。"""
    _check_face_names(value)
    _check_material_ids(value)
    return dict(sorted(value.items()))


FixedSurfaces = Annotated[dict[str, str], AfterValidator(saved_fixed_surfaces)]


def parse_fixed_surfaces(values: Sequence[str], *, surfaces: Sequence[str] | int | None = None) -> dict[str, str]:
    """可重複的 ``--fixed-surface 面=材料``；字典化前先拒收同面重複。``surfaces`` 同 :func:`check_surface_left`。"""
    found: dict[str, str] = {}
    for item in values:
        face, separator, material = item.partition("=")
        if not separator or not face or not material:
            raise ValueError(f"--fixed-surface 要寫成 面=材料 id，收到 {item!r}")
        if face in found:
            raise ValueError(f"--fixed-surface 同一面 {face} 給了兩次")
        found[face] = material
    return checked_fixed_surfaces(found, surfaces=surfaces)


def fixed_materials(fixed: Mapping[str, str]) -> dict[str, SurfaceMaterial]:
    """材料庫僅提供填表資料，驗材料與方案原牆相同，交 ``WholeWallZone``；保留字那幾面不在這裡（用方案自己的材料）。
    收的是已照面片展開、核過至少留一片可換的表（:func:`expanded_fixed_surfaces`），這裡只核面名與材料。"""
    fixed = saved_fixed_surfaces(fixed)
    table = {preset.id: preset for preset in load_construction_presets(config_path("construction_presets.toml"))}
    return {face: WholeWallZone.model_validate({"area": "whole_wall", "material": table[material].material}).material
            for face, material in fixed.items() if material != SCHEME_MATERIAL}


def designs_with_fixed(surfaces: Sequence[tuple[str, str | None]], settings: MaterialGradientSettings,
                       presets: Sequence[PresetMaterial], *, kept: Mapping[str, SurfaceMaterial], mount: Mount,
                       fixed_surfaces: Mapping[str, str]) -> tuple[SurfaceDesign, ...]:
    """固定面強制用無樣板、無變數的常數材料（保留字那幾面就是 ``kept`` 那一面）；其他面的原牆與安裝方式照舊。"""
    fixed_surfaces = expanded_fixed_surfaces(fixed_surfaces, tuple(name for name, _ in surfaces))
    materials = fixed_materials(fixed_surfaces) if fixed_surfaces else {}
    selected = tuple((face, None if face in fixed_surfaces else preset) for face, preset in surfaces)
    designs = designs_from_presets(selected, settings, presets, kept={**kept, **materials}, mount=mount)
    return tuple(replace(design, fixed_material_id=fixed_surfaces.get(design.surface_id)) for design in designs)


def expanded_fixed_surfaces(value: Mapping[str, str], names: Sequence[str]) -> dict[str, str]:
    """牆名展成該牆所有面片；面片名只能命中一區，至少留一片可換（沒有斜牆分區的方案六面全列照舊先拒收）。"""
    checked_fixed_surfaces(value, surfaces=names)
    result: dict[str, str] = {}
    for face, material in value.items():
        matches = [name for name in names if name == face or ("@" not in face and name.partition("@")[0] == face)]
        if not matches:
            raise ValueError(f"固定面 {face} 不在搜尋面片清單")
        result.update((name, material) for name in matches)
    if len(result) == len(names):
        raise ValueError("不能全部面片固定：至少留一面可換")
    return dict(sorted(result.items()))


def checked_max_depths(value: Mapping[str, float]) -> dict[str, float]:
    """深度上限用公尺、有限且為正；同一牆不能混整面與面片，保存依面名排序。"""
    for name, depth in value.items():
        patch_key(name)
        wall, separator, _ = name.partition("@")
        if separator and wall in value:
            raise ValueError(f"同一面不能同時給牆名與面片代號：{wall}")
        if not math.isfinite(depth) or depth <= 0.0:
            raise ValueError(f"面 {name} 的深度上限必須是有限正數（公尺），收到 {depth}")
    return dict(sorted(value.items()))


MaxDepths = Annotated[dict[str, float], AfterValidator(checked_max_depths)]


def check_fixed_depth_conflicts(fixed: Mapping[str, str], caps: Mapping[str, float]) -> None:
    """固定整面與該面的任何上限、固定面片與涵蓋它的上限，都拒收。"""
    for face in caps:
        for frozen in fixed:
            if face == frozen or (face.partition("@")[0] == frozen.partition("@")[0]
                                  and ("@" not in face or "@" not in frozen)):
                raise ValueError(f"固定面 {frozen} 不准再給深度上限（{face}）")


def parse_max_depths(values: Sequence[str]) -> dict[str, float]:
    """可重複的 ``--max-depth 面=公尺``，字典化前拒收同面重複。"""
    found: dict[str, float] = {}
    for item in values:
        face, separator, text = item.partition("=")
        if not separator or not face or not text:
            raise ValueError(f"--max-depth 要寫成 面=公尺，收到 {item!r}")
        if face in found:
            raise ValueError(f"--max-depth 同一面 {face} 給了兩次")
        try:
            found[face] = float(text)
        except ValueError as error:
            raise ValueError(f"--max-depth 面 {face} 的公尺值不是數字：{text!r}") from error
    return checked_max_depths(found)


def expanded_max_depths(value: Mapping[str, float], names: Sequence[str]) -> dict[str, float]:
    """整面上限套到那面每一片；面片必須在本次搜尋清單中。"""
    result: dict[str, float] = {}
    for face, depth in checked_max_depths(value).items():
        matches = [name for name in names if name == face or ("@" not in face and name.partition("@")[0] == face)]
        if not matches:
            raise ValueError(f"深度上限面 {face} 不在搜尋面片清單")
        result.update((name, depth) for name in matches)
    return dict(sorted(result.items()))


# ---- 個案上限跟材料組自己的限制取較嚴（#1082 段 2-4；判法在 depth_fit，網頁行程也讀它、不載入 JAX） ----

def depth_fitted_design(design: SurfaceDesign) -> SurfaceDesign:
    """厚度上界對齊這一面深度放得下的最厚合法規格（#2162，Florian 2026-12-25 核准，找法第 3 條）：合法厚度跟上界一起切
    （``SurfaceDesign`` 要厚度界等於合法厚度最薄到最厚），空腔界、其他可調參數與總深度上限不動。例：上限 120 mm 時連續厚度
    停在 100 mm，不走到買不到的 120 mm。切掉之前的盒界另記在 ``family_box``，起跑樣板合不合這一族照它判。全部放得下（或沒有樣板）就原樣交回同一份；最薄也放不下時只留最薄那一格
    （個案上限造成的，呼叫端已經拒收；材料自己的上限造成的，下降投影那一步照舊說「沒有交集」）。"""
    if design.material is None or design.max_total_depth_m is None:
        return design
    first = len(design.variables) - len(design.extras)
    plates = [low for low, extra in zip(design.lower[first:], design.extras, strict=True) if extra.depth]
    legal = fitting_thicknesses(design.legal_thicknesses_m, design.max_total_depth_m,
                                design.lower[1] if design.cavity_variable is not None else 0.0, plates,
                                design.fixed_depth_m) or design.legal_thicknesses_m[:1]
    if legal == design.legal_thicknesses_m:
        return design
    return replace(design, upper=(legal[-1], *design.upper[1:]), legal_thicknesses_m=legal, family_box=design.original_box())


def designs_with_max_depths(designs: Sequence[SurfaceDesign], settings: MaterialGradientSettings,
                            value: Mapping[str, float],
                            ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None) -> tuple[SurfaceDesign, ...]:
    """套入每面生效上限：個案上限跟家族自己的上限取較嚴的那一個（個案比家族大不再拒收，#1082 段 2-4）；
    不貼的面也保留選項，後續換家族繼續套用。這一面現在的家族比個案上限還深排不下（最淺排法放不進）就拒收：
    那一組在這一面不可用，起跑要換一組或不貼（換樣板的候選也不會換過去，:func:`~aosr.gradient.template_rounds.alternatives`）。
    不貼的面不跟任何家族比；換成固定材料的面比它整塊的總深（:func:`fixed_fit`）。
    ``ranges``（#1199，同 :func:`designs_with_ranges` 那一份）給了時，那一面那一族照收窄後的判（設計要先收窄過）。
    每一面有樣板的設計最後都把厚度上界對齊放得下的最厚規格（:func:`depth_fitted_design`）；沒有個案上限的面照材料自己的上限。"""
    caps = expanded_max_depths(value, tuple(d.surface_id for d in designs))
    narrowed = expanded_ranges(ranges, tuple(d.surface_id for d in designs)) if ranges else {}
    result = []
    for design in designs:
        cap = caps.get(design.surface_id)
        if cap is None:
            result.append(depth_fitted_design(design))
            continue
        if design.fixed_material_id is not None:
            raise ValueError(f"固定面 {design.surface_id} 不准再給深度上限")
        if design.material is None:
            if is_fixed_target(design.preset_id) and design.kept_material is not None:
                fit = fixed_fit(str(design.preset_id), design.kept_material, cap)
                if not fit.usable:
                    raise ValueError(f"面 {design.surface_id}：{fit_words(fit, cap)}")
            result.append(replace(design, max_depth_m=cap))
            continue
        families = (settings.family_by_id(design.family_id),) if design.family_id else settings.family
        for family in families:
            given = narrowed.get(design.surface_id, {}).get(family.id)
            judged = family if given is None else narrowed_family(family, given)
            # 起跑這一面自己的構造有沒有空氣層照設計判，不照家族的換樣板構造（#1118 r1-2）。
            cavity = design.cavity_variable is not None
            fit = family_fit(judged, cap, cavity=cavity)
            if not fit.usable:
                raise ValueError(f"面 {design.surface_id} 的深度上限 {cap} m 放不下家族 {family.id} 最淺排法 "
                                 f"{fit.shallowest_m} m（最薄棉 {judged.thicknesses_m[0]} m 加空腔下界）："
                                 "這一組在這一面不可用，起跑換一組或不貼")
        effective = None if design.max_total_depth_m is None else min(design.max_total_depth_m, cap)
        result.append(depth_fitted_design(replace(design, max_depth_m=cap, max_total_depth_m=effective)))
    return tuple(result)


# ---- 每區自己的可調範圍（#1199；判法在 depth_fit，網頁行程也讀它、不載入 JAX） ----

_FAMILY = re.compile(r"^[a-z][a-z0-9_]*$")


def checked_ranges(value: Mapping[str, Mapping[str, ZoneRange]]) -> dict[str, dict[str, ZoneRange]]:
    """面 → 家族代號 → 這一面那一族的可調範圍。面名同深度上限的規則（同一牆不准混整面與面片）；每一面至少一族、
    代號是家族代號（不是 ``none``、不是固定材料）。存法固定：面與家族都照名字排（身分不會因順序變）。"""
    result: dict[str, dict[str, ZoneRange]] = {}
    for name, families in value.items():
        patch_key(name)
        wall, separator, _ = name.partition("@")
        if separator and wall in value:
            raise ValueError(f"可調範圍同一面不能同時給牆名與面片代號：{wall}")
        if not families:
            raise ValueError(f"面 {name} 的可調範圍是空的：至少要給一種材料")
        bad = [family for family in families if family == NONE_TARGET or not _FAMILY.match(family)]
        if bad:
            raise ValueError(f"面 {name} 的可調範圍只給可最佳化材料（家族代號），收到 {bad}")
        result[name] = {family: ZoneRange.model_validate(families[family]) for family in sorted(families)}
    return dict(sorted(result.items()))


ZoneRanges = Annotated[dict[str, dict[str, ZoneRange]], AfterValidator(checked_ranges)]


def range_argument(surface: str, family: str, given: ZoneRange) -> str:
    """命令列 ``--range`` 的一格：``面=家族:棉下,棉上`` 再接（有空腔範圍時）``:空腔下,空腔上``；數字照 ``repr``，讀回逐位相同。"""
    text = f"{surface}={family}:{given.porous_m[0]!r},{given.porous_m[1]!r}"
    return text if given.cavity_m is None else f"{text}:{given.cavity_m[0]!r},{given.cavity_m[1]!r}"


def _pair(text: str, item: str) -> tuple[float, float]:
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"--range 的範圍要寫成 下,上，收到 {item!r}")
    try:
        return float(parts[0]), float(parts[1])
    except ValueError as error:
        raise ValueError(f"--range 的範圍不是數字：{item!r}") from error


def parse_ranges(values: Sequence[str]) -> dict[str, dict[str, ZoneRange]]:
    """可重複的 ``--range 面=家族:棉下,棉上[:空腔下,空腔上]``（公尺）；同一面同一族給兩次拒收。"""
    found: dict[str, dict[str, ZoneRange]] = {}
    for item in values:
        face, separator, text = item.partition("=")
        parts = text.split(":")
        if not separator or not face or len(parts) not in (2, 3) or not parts[0]:
            raise ValueError(f"--range 要寫成 面=家族:棉下,棉上[:空腔下,空腔上]（公尺），收到 {item!r}")
        family = parts[0]
        if family in found.get(face, {}):
            raise ValueError(f"--range 同一面 {face} 的 {family} 給了兩次")
        porous = _pair(parts[1], item)
        cavity = _pair(parts[2], item) if len(parts) == 3 else None
        try:
            given = ZoneRange(porous_m=porous, cavity_m=cavity)
        except ValueError as error:
            raise ValueError(f"--range 面 {face} 的 {family}：{error}") from error
        found.setdefault(face, {})[family] = given
    return checked_ranges(found)


def expanded_ranges(value: Mapping[str, Mapping[str, ZoneRange]] | None,
                    names: Sequence[str]) -> dict[str, dict[str, ZoneRange]]:
    """整面的範圍套到那面每一片；面片必須在本次搜尋清單中。"""
    result: dict[str, dict[str, ZoneRange]] = {}
    for face, families in checked_ranges(value or {}).items():
        matches = [name for name in names if name == face or ("@" not in face and name.partition("@")[0] == face)]
        if not matches:
            raise ValueError(f"可調範圍的面 {face} 不在搜尋面片清單")
        result.update((name, families) for name in matches)
    return dict(sorted(result.items()))


def check_ranges(ranges: Mapping[str, Mapping[str, ZoneRange]], surfaces: Sequence[tuple[str, str | None]],
                 settings: MaterialGradientSettings, *, allowed: Mapping[str, Sequence[str]]) -> None:
    """開跑前把每一區的可調範圍對這一場的家族核一次，都點名是哪一面哪一族拒收（固定面給範圍在起跑設計收窄那一步（:func:`designs_with_ranges`）先擋）：家族要在這一場的家族裡；
    那一面有准用清單時要在清單裡；範圍本身照 :func:`~aosr.gradient.depth_fit.range_problem`（只准收窄、棉厚是產品厚度、
    空腔在範圍內、空腔下限是 0 或至少這一場的最小空腔、收窄後放得進材料自己的總深）。收窄後放不放得進個案上限由 :func:`check_depth_targets` 判。"""
    names = [name for name, _ in surfaces]
    expanded = expanded_ranges(ranges, names)
    lists = expanded_allowed_targets(allowed, names)
    families = {family.id for family in settings.family}
    for name, given_by_family in expanded.items():
        for family_id, given in given_by_family.items():
            if family_id not in families:
                raise ValueError(f"面 {name} 的可調範圍有不認識的家族 {family_id}；這一場的家族是 {sorted(families)}")
            listed = lists.get(name)
            if listed is not None and family_id not in listed:
                raise ValueError(f"面 {name} 的可調範圍給了 {family_id}，它不在這一面的准用清單 {list(listed)} 裡")
            problem = range_problem(settings.family_by_id(family_id), given, settings.export)
            if problem is not None:
                raise ValueError(f"面 {name} 的 {family_id}：{problem}")


def narrowed_design(design: SurfaceDesign, given: ZoneRange) -> SurfaceDesign:
    """一面設計照它這一族的範圍收窄：合法厚度切成範圍裡那幾個（``SurfaceDesign`` 要厚度界等於合法厚度最薄到最厚，兩邊一起切）、
    空腔界換成範圍給的（沒給照原樣）；樣板、家族代號、總深度上限、其他可調參數的界不動。收窄之前的盒界另記在 ``family_box``。"""
    legal = range_thicknesses(design.legal_thicknesses_m, given)
    lower, upper = [legal[0]], [legal[-1]]
    if design.cavity_variable is not None:
        cavity = given.cavity_m if given.cavity_m is not None else (design.lower[1], design.upper[1])
        lower.append(cavity[0])
        upper.append(cavity[1])
    first = len(design.variables) - len(design.extras)  # 其他可調參數（#1564）的盒界照原樣
    return replace(design, lower=(*lower, *design.lower[first:]), upper=(*upper, *design.upper[first:]), legal_thicknesses_m=legal,
                   family_box=design.original_box())


def designs_with_ranges(designs: Sequence[SurfaceDesign], settings: MaterialGradientSettings,
                        value: Mapping[str, Mapping[str, ZoneRange]] | None) -> tuple[SurfaceDesign, ...]:
    """每面現在那一族有範圍就收窄（:func:`narrowed_design`）；沒有範圍的面、不貼與固定面原樣交回（沒給範圍整份原樣）。
    範圍不合（:func:`~aosr.gradient.depth_fit.range_problem`）點名拒收；起跑樣板沒有空氣層、空腔下限卻大於 0 的面，
    有沒有給範圍都點名拒收（:func:`_refuse_cavity_floor_without_air_gap`）。起跑值（樣板的棉厚與空腔）不在收窄後的範圍裡
    不拒收：起點照換樣板那一把投影進範圍（:func:`ranged_starts` 點名那幾面，``material_gradient.baseline_theta``）；
    樣板本來就不合這一族（收窄之前的盒界）的照舊拒收。"""
    ranges = expanded_ranges(value, tuple(design.surface_id for design in designs)) if value else {}
    result = []
    for design in designs:
        given_by_family = ranges.get(design.surface_id, {})
        if given_by_family and design.fixed_material_id is not None:
            raise ValueError(f"面 {design.surface_id} 是固定面（不換樣板），不能再給可調範圍")
        given = None if design.material is None or design.family_id is None else given_by_family.get(design.family_id)
        if given is None or design.family_id is None:
            if design.material is not None and design.family_id is not None:
                _refuse_cavity_floor_without_air_gap(design, settings.family_by_id(design.family_id), None)
            result.append(design)
            continue
        family = settings.family_by_id(design.family_id)
        problem = range_problem(family, given, settings.export)
        if problem is not None:
            raise ValueError(f"面 {design.surface_id} 的 {family.id}：{problem}")
        _refuse_cavity_floor_without_air_gap(design, family, given)
        result.append(narrowed_design(design, given))
    return tuple(result)


def _refuse_cavity_floor_without_air_gap(design: SurfaceDesign, family: FamilySettings, given: ZoneRange | None) -> None:
    """家族調空腔、空腔下限大於 0，這一面的起跑樣板卻沒有空氣層：空腔界沒處放，終點會交出空腔 0，違反下限，點名拒收
    （#1237 審查；範圍沒寫空腔、下限從家族繼承來的也算，#1237 補審再審；那一面沒給範圍也算，#1489 再審）。
    下限是範圍寫的才叫人改範圍；是材料自己的（範圍沒寫空腔、或沒給範圍）就叫人改材料，範圍改不到它。"""
    if design.cavity_variable is not None:
        return
    if given is not None and given.cavity_m is not None:
        if given.cavity_m[0] > 0.0:
            raise ValueError(f"面 {design.surface_id} 的起跑樣板 {design.preset_id} 沒有空氣層，可調範圍卻要空腔至少 "
                             f"{given.cavity_m[0]:.6g} m；換一個有空氣層的樣板，或把空腔下限改成 0")
        return
    floor = family.cavity_range_m[0] if family.initial_cavity_m is not None else 0.0
    if floor > 0.0:
        asked = "可調範圍卻要空腔至少" if given is not None else "這種材料卻要空腔至少"
        raise ValueError(f"面 {design.surface_id} 的起跑樣板 {design.preset_id} 沒有空氣層，{asked} {floor:.6g} m"
                         "（這是材料自己的空腔下限）；換一個有空氣層的樣板，或把這種材料自己的空腔下限改成 0"
                         "（材料庫的材料到材料頁改）")


def ranged_starts(designs: Sequence[SurfaceDesign], value: Mapping[str, Mapping[str, ZoneRange]] | None) -> frozenset[str]:
    """這一組設計裡哪幾面現在那一族有可調範圍（#1199，同 :func:`designs_with_ranges` 收窄的那幾面）：起點要投影進範圍的面片
    （``material_gradient.baseline_theta`` 的 ``ranged``）。``value`` 整面或面片寫法都收（照 :func:`expanded_ranges` 展開）；
    沒給範圍是空集合，起點逐位照舊。不載入 JAX（只排面名）。"""
    if not value:
        return frozenset()
    ranges = expanded_ranges(value, tuple(design.surface_id for design in designs))
    return frozenset(design.surface_id for design in designs if design.material is not None and design.family_id is not None
                     and design.family_id in ranges.get(design.surface_id, {}))


# ---- 每區准用清單（#1082 段 2-3b） ----

_TARGET = re.compile(r"^(?:fixed:)?[a-z][a-z0-9_]*$")


def _target_rank(target: str) -> tuple[int, str]:
    return (2 if target == NONE_TARGET else 1 if is_fixed_target(target) else 0, target)


def checked_allowed_targets(value: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """面 → 准用的換樣板目標（家族代號、``fixed:<材料代號>``、``none``）。面名同固定面的規則（同一牆不准混整面與面片）；
    清單不准空、不准重複。存法固定：面照名字排、清單照「家族、固定材料、不貼」再照字串排，跟輸入順序無關（身分不會因順序變）。"""
    result: dict[str, tuple[str, ...]] = {}
    for name, targets in value.items():
        patch_key(name)
        wall, separator, _ = name.partition("@")
        if separator and wall in value:
            raise ValueError(f"准用清單同一面不能同時給牆名與面片代號：{wall}")
        items = tuple(targets)
        if not items:
            raise ValueError(f"面 {name} 的准用清單是空的：至少要列一種（家族、固定材料或 none）")
        if len(set(items)) != len(items):
            raise ValueError(f"面 {name} 的准用清單有重複：{list(items)}")
        bad = [item for item in items if not _TARGET.match(item)]
        if bad:
            raise ValueError(f"面 {name} 的准用清單認不得 {bad}：只收家族代號、{FIXED_TARGET_PREFIX}<材料代號> 或 {NONE_TARGET}")
        result[name] = tuple(sorted(items, key=_target_rank))
    return dict(sorted(result.items()))


AllowedTargets = Annotated[dict[str, tuple[str, ...]], AfterValidator(checked_allowed_targets)]


def parse_allowed_targets(values: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """可重複的 ``--allowed 面=目標,目標,...``；同面重複拒收。"""
    found: dict[str, tuple[str, ...]] = {}
    for item in values:
        face, separator, text = item.partition("=")
        if not separator or not face or not text:
            raise ValueError(f"--allowed 要寫成 面=目標,目標（家族代號、fixed:<材料代號>、none），收到 {item!r}")
        if face in found:
            raise ValueError(f"--allowed 同一面 {face} 給了兩次")
        found[face] = tuple(part.strip() for part in text.split(","))
    return checked_allowed_targets(found)


def expanded_allowed_targets(value: Mapping[str, Sequence[str]], names: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """整面的清單套到那面每一片；面片必須在本次搜尋清單中。"""
    result: dict[str, tuple[str, ...]] = {}
    for face, targets in checked_allowed_targets(value).items():
        matches = [name for name in names if name == face or ("@" not in face and name.partition("@")[0] == face)]
        if not matches:
            raise ValueError(f"准用清單的面 {face} 不在搜尋面片清單")
        result.update((name, targets) for name in matches)
    return dict(sorted(result.items()))


def fixed_targets_of(value: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """清單裡全部 ``fixed:<代號>`` 目標（排好、不重複）。"""
    return tuple(sorted({target for targets in value.values() for target in targets if is_fixed_target(target)}))


def listed_material_ids(names: Sequence[str], allowed: Mapping[str, Sequence[str]], fixed: Mapping[str, str],
                        presets: Sequence[str | None] = ()) -> frozenset[str] | None:
    """有片未限准用清單就照原材料庫；否則保留准用的家族、起跑樣板與固定面構造。"""
    lists = expanded_allowed_targets(allowed, names)
    frozen = expanded_fixed_surfaces(fixed, names)
    if any(name not in lists and name not in frozen for name in names):
        return None
    return frozenset((*frozen.values(), *(preset for preset in presets if preset is not None),
                      *(target for targets in lists.values() for target in targets)))


def check_allowed_against_start(allowed: Mapping[str, Sequence[str]], surfaces: Sequence[tuple[str, str | None]],
                                settings: MaterialGradientSettings, *, fixed_surfaces: Mapping[str, str],
                                max_depths: Mapping[str, float]) -> None:
    """開跑前把准用清單跟起跑配置對一次，四條都點名拒收：
    固定面不准給清單（它不換樣板）；家族代號要在這一場的家族裡；起跑那一面現在的目標（家族或 none）一定要在它的清單裡
    （限制是硬的：搜尋只會換到清單裡的目標，起點也要守）。有深度上限的面列固定材料放不放得下由
    :func:`check_depth_targets` 判（#1082 段 2-4）。"""
    names = [name for name, _ in surfaces]
    lists = expanded_allowed_targets(allowed, names)
    frozen = expanded_fixed_surfaces(fixed_surfaces, names) if fixed_surfaces else {}
    expanded_max_depths(max_depths, names)
    families = {family.id for family in settings.family}
    for name, preset in surfaces:
        targets = lists.get(name)
        if targets is None:
            continue
        if name in frozen:
            raise ValueError(f"面 {name} 是固定面（不換樣板），不能再給准用清單")
        unknown = [target for target in targets if target != NONE_TARGET and not is_fixed_target(target) and target not in families]
        if unknown:
            raise ValueError(f"面 {name} 的准用清單有不認識的家族 {unknown}；這一場的家族是 {sorted(families)}")
        if is_fixed_target(preset):
            raise ValueError(f"面 {name} 的起跑配置不能直接寫固定材料 {preset}：起點要是家族樣板或 none")
        family = settings.family_of(preset) if preset is not None else None
        if preset is not None and family is None:
            raise ValueError(f"preset {preset} 不在家族清單裡（設定檔 [[family]]）")
        current = NONE_TARGET if family is None else family.id
        if current not in targets:
            raise ValueError(f"面 {name} 起跑是 {current}，不在它的准用清單 {list(targets)} 裡；起點也要守准用清單")


def check_depth_targets(surfaces: Sequence[tuple[str, str | None]], settings: MaterialGradientSettings, *,
                        fixed_surfaces: Mapping[str, str], max_depths: Mapping[str, float],
                        allowed: Mapping[str, Sequence[str]], fixed_materials: Mapping[str, SurfaceMaterial],
                        ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None) -> None:
    """開跑前把個案上限跟每一面可選的材料組對一次（#1082 段 2-4），兩條都點名拒收：
    准用清單裡的固定材料放不下（總深超過、或直接取代牆面看不出多深）——固定材料整塊不變，放不下就是清單寫錯，請拿掉；
    一面可選的材料組（清單列的家族與固定材料；沒有清單就是全部家族）一組都放不下——「不貼」不算救（交給搜尋卻什麼都貼不上）。
    清單裡本來就沒有材料組（只有不貼）的面不判。放不下的家族不拒收：換樣板不換過去（:func:`~aosr.gradient.template_rounds.alternatives`）。
    ``ranges``（#1199）給了時，有範圍的家族照收窄後的判，收窄後放不下就點名拒收（:func:`~aosr.gradient.depth_fit.ranged_misfits`，
    分區頁標紅同一把）。"""
    names = [name for name, _ in surfaces]
    caps = expanded_max_depths(max_depths, names)
    if not caps:
        return
    lists = expanded_allowed_targets(allowed, names)
    frozen = expanded_fixed_surfaces(fixed_surfaces, names) if fixed_surfaces else {}
    narrowed = expanded_ranges(ranges, names) if ranges else {}
    for name, _ in surfaces:
        cap = caps.get(name)
        if cap is None or name in frozen:
            continue
        targets = lists.get(name, tuple(family.id for family in settings.family))
        groups = [target for target in targets if target != NONE_TARGET]
        given = narrowed.get(name)
        fits = [target_fit(target, cap, settings, fixed_materials, given) for target in groups]
        bad = [fit for fit in fits if is_fixed_target(fit.target) and not fit.usable]
        if bad:
            raise ValueError(f"面 {name} 的准用清單：" + "；".join(fit_words(fit, cap) for fit in bad) + "。請拿掉它或放寬上限")
        misfits = ranged_misfits(fits, given)
        if misfits:
            raise ValueError(f"面 {name} 照這一面的可調範圍收窄後：" + "；".join(fit_words(fit, cap) for fit in misfits)
                             + "。請調小範圍的下限或放寬上限")
        if groups and not any(fit.usable for fit in fits):
            raise ValueError(f"面 {name} 可選的材料組一組都放不進深度上限：" + "；".join(fit_words(fit, cap) for fit in fits))


def check_mount_targets(surfaces: Sequence[tuple[str, str | None]], allowed: Mapping[str, Sequence[str]],
                        kept: Mapping[str, SurfaceMaterial], *, mount: str,
                        fixed_surfaces: Mapping[str, str]) -> None:
    """貼牆模式（on_wall）開跑前逐片核准用目標（3a 替-17）：原牆已是貼牆構造（MountedOnWall）的搜尋片，
    不能在換樣板時再貼材料家族（會疊兩層貼牆失敗）；只准不貼或固定材料。"""
    from aosr.config.material_gradient import MOUNT_ON_WALL
    from aosr.materials.construction_models import MountedOnWall

    if mount != MOUNT_ON_WALL:
        return
    names = [name for name, _ in surfaces]
    frozen = expanded_fixed_surfaces(fixed_surfaces, names) if fixed_surfaces else {}
    lists = expanded_allowed_targets(allowed, names)
    for name in names:
        if name in frozen or not isinstance(kept.get(name), MountedOnWall):
            continue
        targets = lists.get(name)
        if targets is None or any(target != NONE_TARGET and not is_fixed_target(target) for target in targets):
            raise ValueError(f"面 {name} 方案原本的牆已經是貼在原牆上的構造，不能在貼牆模式（on_wall）再貼一層材料家族；"
                             "請把該片設為固定面，或准用清單只留 none／固定材料")
