"""舊匯入路徑（#561）：面片鍵的正本在 :mod:`aosr.geometry.patch_keys`，面片阻抗在 :mod:`aosr.physics.patch_impedance`（#2208 K1）。

這裡只把同一批物件照原名交出去，給還沒換路徑的舊替身那一側與舊考卷用；不准在這裡加邏輯，替身拆掉時整檔退。
"""
from __future__ import annotations

from aosr.geometry.patch_keys import (
    CORNER_WALLS as CORNER_WALLS, CornerWall as CornerWall, PatchKey as PatchKey, PatchKeys as PatchKeys,
    PatchSurface as PatchSurface, WallPatchKey as WallPatchKey, boundary_patches as boundary_patches,
    checked_patch_keys as checked_patch_keys, surface_of as surface_of, wall_patch_keys as wall_patch_keys,
)
from aosr.physics.patch_impedance import (
    BoundaryImpedances as BoundaryImpedances, FrequencyBoundaryImpedances as FrequencyBoundaryImpedances,
    FrequencyPatchImpedances as FrequencyPatchImpedances, ImpedanceRows as ImpedanceRows,
    checked_patch_rows as checked_patch_rows, patch_values as patch_values,
)
