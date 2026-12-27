"""搜尋面片的代號、鍵與方案的面片清單：正本在 ``geometry.patch_keys``（代號與鍵）與 ``reporting.scheme_coordinates``
（從方案讀），舊讀者照舊從這裡拿得到（#2208 M1）。這一支自己沒有定義。
"""
from __future__ import annotations

from aosr.geometry.patch_keys import (
    BoundaryKey as BoundaryKey, WallBoundaryKey as WallBoundaryKey, boundary_patches as boundary_patches, design_patch_keys as design_patch_keys,
    is_corner_surface as is_corner_surface, material_keys as material_keys, named_materials as named_materials,
    partition_identity as partition_identity, patch_key as patch_key, surface_id as surface_id, surface_ids as surface_ids,
)
from aosr.reporting.scheme_coordinates import (
    CornerScattering as CornerScattering, scheme_corner_scattering as scheme_corner_scattering,
    scheme_corner_walls as scheme_corner_walls, scheme_patch_keys as scheme_patch_keys,
)
