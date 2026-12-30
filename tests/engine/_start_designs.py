"""由方案直接組出「開跑那一組起跑配置」的考卷小工具（舊命令列的 ``cli.start_designs`` 退場後，考分區與構造的題目改用這一支）。

三步都叫產品現在那一份：原牆照 ``scene_wall_materials``、起跑設計與准用清單照 ``start_config.start_configuration``、斜牆分區
成對照 ``stage_three_plan.checked_corner_ties``。這裡只負責接線，不自己算任何一格。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.material_gradient import MaterialGradientSettings, Mount
from aosr.gradient import descent, start_config
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.surface_design import SurfaceDesign
from aosr.materials.search_library import PresetMaterial
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_three_plan import checked_corner_ties


def start_designs(scheme: Scheme, settings: MaterialGradientSettings, table: tuple[PresetMaterial, ...],
                  presets: Sequence[str | None], *, mount: Mount, fixed: dict[str, str], caps: dict[str, float],
                  allowed: dict[str, tuple[str, ...]], capabilities: CapabilityTable, directivity: DirectivityDefaults,
                  ties: Sequence[tuple[str, str]] = (), ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None,
                  ) -> tuple[tuple[SurfaceDesign, ...], dict[str, tuple[str, ...]]]:
    kept = start_config.scene_wall_materials(scheme, capabilities=capabilities, directivity=directivity)
    built = start_config.start_configuration(kept, settings, table, presets, mount=mount, fixed=fixed, caps=caps, allowed=allowed, ties=ties,
                                             ranges=ranges)
    checked_corner_ties(scheme.scene.plan, scheme.scene.room_m, ties)
    return built


def box_points(designs: Sequence[SurfaceDesign]) -> list[NDArray[np.float64]]:
    """搜尋走得到的幾個極端點：樣板初值、全在下界、全在上界，加固定種子抽的八點；都用產品的投影投回總深度上限以內。"""
    lower, upper = descent.design_bounds(designs)
    rng = np.random.default_rng(2216)
    raw = [descent.baseline_theta(designs), lower, upper, *(lower + (upper - lower) * rng.random(lower.size) for _ in range(8))]
    return [np.asarray(descent.project_to_limits(point, lower, upper, descent.depth_limits(designs)), dtype=np.float64) for point in raw]
