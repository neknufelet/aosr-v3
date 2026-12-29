"""由方案直接組出「開跑那一組起跑配置」的考卷小工具（舊命令列的 ``cli.start_designs`` 退場後，考分區與構造的題目改用這一支）。

三步都叫產品現在那一份：原牆照 ``scene_wall_materials``、起跑設計與准用清單照 ``start_config.start_configuration``、斜牆分區
成對照 ``stage_three_plan.checked_corner_ties``。這裡只負責接線，不自己算任何一格。
整支模組用屬性拿：跑在舊程式樹上的考卷也會載入這一檔，那邊還沒有這個名字。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.material_gradient import MaterialGradientSettings, Mount
from aosr.gradient import start_config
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
