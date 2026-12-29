"""開跑那一組起跑配置的原料：方案原本每一面的材料、產品構造預設清單、每一面的起跑設計。

從 ``run`` 原樣搬出來（#1206 第 2 支修補；``run`` 照原名接出去）：命令列開跑、建替身與網頁行程核左右對稱的綁定
（:func:`start_configuration`）建的是同一組起跑配置，而網頁行程不准載入 JAX。所以這一檔**不准載入 JAX**，
也不准載入會載入 JAX 的模組。只讀設定與材料資料，不算數；從方案讀每一片的材料在 ``reporting.scheme_coordinates``（#2208 M1）。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, cast

from pydantic import TypeAdapter

from aosr.config.construction_presets import ConstructionPreset, load_construction_presets
from aosr.config.material_gradient import MOUNT_RIGID, MaterialGradientSettings, Mount, is_fixed_target
from aosr.config.paths import config_path
from aosr.geometry.patch_keys import BoundaryKey, boundary_patches, material_keys, named_materials, surface_ids
from aosr.geometry.shoebox import Wall
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.fixed_surfaces import (
    check_allowed_against_start, check_depth_targets, check_mount_targets, check_ranges, designs_with_fixed, designs_with_max_depths,
    designs_with_ranges, expanded_allowed_targets, expanded_ranges,
)
from aosr.gradient.surface_design import SurfaceDesign, wall_designs_from_presets
from aosr.gradient.ties import check_ties_against_start
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.search_library import PresetMaterial
from aosr.reporting.scheme_coordinates import scene_wall_materials as scene_wall_materials


SETTINGS_CHANGED_TEXT: Final = "搜尋設定檔剛改過，這次沒有開跑；重新看過再按一次"


def refuse_changed_settings(settings: MaterialGradientSettings, expected: str | None) -> None:
    """按下開始那一刻的搜尋設定指紋（``full_fingerprint``）跟剛讀到的這一份不同就拒收（#2102）；沒給就不比。"""
    if expected not in (None, settings.full_fingerprint):
        raise ValueError(SETTINGS_CHANGED_TEXT)


def presets_table() -> tuple[ConstructionPreset, ...]:
    """產品的構造預設清單（``construction_presets.toml``）。"""
    return load_construction_presets(config_path("construction_presets.toml"))


def _uncapped_designs_for[K: BoundaryKey](presets: Sequence[str | None], settings: MaterialGradientSettings, *,
                kept: Mapping[K, SurfaceMaterial], mount: Mount = MOUNT_RIGID,
                fixed_surfaces: Mapping[str, str] | None = None,
                table: Sequence[PresetMaterial] | None = None) -> tuple[SurfaceDesign, ...]:
    """有分區照共用面片序、整面照 ``Wall.all()`` 的設計；preset 不認識或不在家族清單裡就拒收。preset 是 None 的面一律帶 ``kept``
    那一面的材料（方案原本的牆，``scene_wall_materials``），是「不貼、保留原牆」，不是剛性；``mount`` 是貼在原牆上時，
    貼樣板的面背後接 ``kept`` 那一面。``table`` 是構造清單（不給是產品構造預設；有材料快照的搜尋給 :func:`project_presets`）。"""
    table = presets_table() if table is None else tuple(table)
    keys = material_keys(kept)
    if keys != boundary_patches():
        names = surface_ids(keys)
        if len(presets) != len(names):
            raise ValueError(f"面片清單要給 {len(names)} 個 preset id")
        return designs_with_fixed(tuple(zip(names, presets, strict=True)), settings, table,
                                  kept=named_materials(kept), mount=mount, fixed_surfaces=fixed_surfaces or {})
    whole_kept = cast(Mapping[Wall, SurfaceMaterial], kept)
    if fixed_surfaces:
        if len(presets) != len(Wall.all()):
            raise ValueError("六面牆要給六個 preset id")
        return designs_with_fixed(tuple(zip((wall.wall_name() for wall in Wall.all()), presets, strict=True)),
                                  settings, table, kept={w.wall_name(): m for w, m in whole_kept.items()},
                                  mount=mount, fixed_surfaces=fixed_surfaces)
    return wall_designs_from_presets(presets, settings, table,
                                     kept={wall.wall_name(): material for wall, material in whole_kept.items()}, mount=mount)


def designs_for[K: BoundaryKey](presets: Sequence[str | None], settings: MaterialGradientSettings, *,
                kept: Mapping[K, SurfaceMaterial], mount: Mount = MOUNT_RIGID,
                fixed_surfaces: Mapping[str, str] | None = None,
                max_depths: Mapping[str, float] | None = None,
                table: Sequence[PresetMaterial] | None = None,
                ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None) -> tuple[SurfaceDesign, ...]:
    """建立起跑設計，套入每面上限（跟起跑家族自己的上限取較嚴；起跑家族最淺排法放不進就拒收，#1082 段 2-4）；
    空設定沿用舊設計。``table`` 同 :func:`_uncapped_designs_for`。``ranges``（#1199，面 → 家族 → 範圍）給了時，
    起跑那一族有範圍的面先收窄（``fixed_surfaces.designs_with_ranges``），再套上限；樣板的起跑值不在範圍裡不拒收，
    起點在算 θ 時才投影進範圍（``material_gradient.baseline_theta`` 的 ``ranged``，這裡不載入 JAX）。"""
    designs = _uncapped_designs_for(presets, settings, kept=kept, mount=mount, fixed_surfaces=fixed_surfaces, table=table)
    designs = designs_with_ranges(designs, settings, ranges)
    return designs_with_max_depths(designs, settings, max_depths or {}, ranges)


def reachable_families(settings: MaterialGradientSettings, search_surfaces: Iterable[str],
                       allowed: Mapping[str, Sequence[str]], fixed_presets: Iterable[str] = ()) -> frozenset[str]:
    """這一場搜尋走得到的家族代號：交給搜尋的每一片（``search_surfaces``，固定面不列）有准用清單（``allowed``，面片代號 →
    目標，命令列 ``--allowed`` 展開到面片的寫法）就取清單裡的家族，沒寫清單的那一片走得到全部家族；全部取聯集。
    固定面的構造（``fixed_presets``，命令列 ``--fixed-surface`` 的值）屬於哪個家族也算進來（替身每一步都算它）。
    不貼與固定材料（``fixed:<代號>``）不是家族，固定材料另核（:func:`~aosr.gradient.surrogate_coverage.fixed_targets`）。"""
    every = tuple(family.id for family in settings.family)
    found: set[str] = {family.id for preset in fixed_presets if (family := settings.family_of(preset)) is not None}
    for surface in search_surfaces:
        listed = allowed.get(surface)
        if listed is None:
            return frozenset(every)
        found.update(target for target in listed if target in every)
    return frozenset(found)


def start_configuration(kept: Mapping[BoundaryKey, SurfaceMaterial], settings: MaterialGradientSettings,
                        table: tuple[PresetMaterial, ...], presets: Sequence[str | None], *, mount: Mount, fixed: dict[str, str],
                        caps: dict[str, float], allowed: dict[str, tuple[str, ...]], ties: Sequence[tuple[str, str]] = (),
                        ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None,
                        ) -> tuple[tuple[SurfaceDesign, ...], dict[str, tuple[str, ...]]]:
    """開跑那一組起跑配置：每一片原本的材料 ``kept`` 由呼叫端照 :func:`scene_wall_materials` 讀好、起跑設計照 :func:`designs_for`、
    准用清單對起跑配置核過（:func:`_checked_allowed`）並展開到面片。綁定表（#1206，``ties``）也在這裡對起跑配置核，
    成對兩片不一樣就點名拒收；有斜牆分區成對的，呼叫端另外核 ``stage_three_plan.checked_corner_ties``（要方案的平面）。
    每一區的可調範圍（#1199，``ranges``）：起跑設計照它收窄，再跟准用清單一起對這一場的家族核（``fixed_surfaces.check_ranges``）；
    建替身也給（範圍只收窄、家族代號不變，替身照舊涵蓋；准用清單有固定材料時照投影後的起點核，逐塊審主線第三步 agy 高 新-01）。"""
    designs = designs_for(presets, settings, kept=kept, mount=mount, fixed_surfaces=fixed, max_depths=caps, table=table, ranges=ranges)
    expanded = _checked_allowed(allowed, designs, settings, fixed, caps, table, ranges)
    check_mount_targets(tuple((d.surface_id, d.preset_id) for d in designs), expanded, named_materials(kept),
                        mount=mount, fixed_surfaces=fixed)
    check_ties_against_start(ties, designs, expanded, expanded_ranges(ranges, [design.surface_id for design in designs]),
                             settings=settings)
    return designs, expanded


def _checked_allowed(allowed: dict[str, tuple[str, ...]], designs: tuple[SurfaceDesign, ...],
                     settings: MaterialGradientSettings, fixed: dict[str, str],
                     caps: dict[str, float], table: tuple[PresetMaterial, ...],
                     ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None) -> dict[str, tuple[str, ...]]:
    """准用清單對起跑配置核一次（:func:`~aosr.gradient.fixed_surfaces.check_allowed_against_start`），回展開到面片的清單。
    起跑配置任何一面直接寫固定材料都拒收（起點要是家族樣板或 none）。實測阻抗表照收（#1082 段 2-3d：六類評分照產品入口
    表內／表外分流）。"""
    surfaces = tuple((design.surface_id, design.preset_id) for design in designs)
    if any(is_fixed_target(preset) for _, preset in surfaces):
        raise ValueError("--presets 不能直接寫固定材料（fixed:…）：起點要是家族樣板或 none，固定材料從 --allowed 進來")
    check_allowed_against_start(allowed, surfaces, settings, fixed_surfaces=fixed, max_depths=caps)
    if ranges:
        check_ranges(ranges, surfaces, settings, allowed=allowed)
    expanded = expanded_allowed_targets(allowed, [name for name, _ in surfaces])
    check_depth_targets(surfaces, settings, fixed_surfaces=fixed, max_depths=caps, allowed=allowed,
                        fixed_materials=_listed_fixed_materials(expanded, table), ranges=ranges)
    return expanded


def _listed_fixed_materials(allowed: dict[str, tuple[str, ...]], table: tuple[PresetMaterial, ...]) -> dict[str, SurfaceMaterial]:
    """准用清單列到的固定材料（``fixed:<代號>`` → 材料）；清單外的不讀。查法跟換樣板建設計那一把同一份
    （:func:`~aosr.gradient.material_gradient.fixed_candidate_design`：構造清單裡代號就是 ``fixed:<代號>`` 的那一筆，
    ``_start_materials`` 已把清單點名的固定材料接進來）；查不到的留給後面那一步照講拒收。"""
    listed = {target for targets in allowed.values() for target in targets if is_fixed_target(target)}
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    return {preset.id: adapter.validate_python(preset.material) for preset in table if preset.id in listed}
