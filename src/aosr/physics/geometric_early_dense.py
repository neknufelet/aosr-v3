"""0.5 Hz 密軸早期路的陣列版：一間房所有聲源×座位一次建常數、一次求值（老闆 12-04：高頻改整批算）。

舊路 :func:`aosr.physics.geometric_lane.solve_geometric_early_lane` 逐組、逐路徑、逐頻用純 Python 算（算這間房 14 組約 17 s）。
這一支沿用第三階段的陣列核心（:mod:`aosr.physics.geometric_early_jax`）：幾何、指向性、家具與每面每個入射角的阻抗
在處理器雙精度先算好（構造牆只對全部組實際打到的角求一次），反射連乘、逐階相干和與散射縮放交給陣列一次求完。
雙精度時跟舊路只差捨入（同一組算式、不同的加總順序）。

材料反射分母為零、非有限、散射越界：舊路丟 ``ValueError``，這裡照樣丟（陣列核心回旗標，在這一層變成錯誤）。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr import runtime
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.physics.furniture_scene import FurnitureLaneInputs
from aosr.physics.geometric_early_jax import (
    GeometricEarlyJaxResult, GeometricEarlyTable, build_geometric_early_table, solve_geometric_early,
)
from aosr.physics.geometric_lane import GeometricEarlyResult, WallScattering, _scattering_rows
from aosr.geometry.report_source import SourceModelSpec
from aosr.physics.wall_reflections import WallReflectionSources
from aosr.physics.wall_surfaces import wall_path_impedances

Pair = tuple[str, str]


def _patch_material(sources: WallReflectionSources, patch_id: str) -> tuple[str, SurfaceMaterial]:
    wall, _, zone_id = patch_id.partition("@")
    if not zone_id:
        return wall, sources.materials_by_wall[Wall.from_name(wall)]
    for zone in (sources.rectangle_zones_by_wall or {})[Wall.from_name(wall)]:
        if zone.id == zone_id:
            return wall, zone.material
    raise ValueError(f"{patch_id}：反射來源裡沒有這一區")


def _angle_impedances(sources: WallReflectionSources, table: GeometricEarlyTable) -> list[NDArray[np.complex128]]:
    """每一片 (F, 該片角數)：固定阻抗整片同一個值；構造照全部組實際打到的 cos 求（同舊路的求值函式）。

    同一個構造材料用在好幾片（分區常這樣）時，把那幾片的 cos 併起來求一次再分回去：構造核心逐角獨立，
    值跟一片一片求逐位相同，只是少叫幾十次、少編譯幾百次（#1384，老闆房間 25 區時這一段比計算本身還久）。
    """
    axis = sources.fixed_materials.frequencies_hz
    materials = [_patch_material(sources, patch_id) for patch_id in table.patch_ids]
    groups: dict[str, tuple[SurfaceMaterial, list[str], dict[float, None]]] = {}
    for (wall, material), cosines in zip(materials, table.incidence_cosines, strict=True):
        if isinstance(material, ConstantImpedance) or not len(cosines):
            continue
        _, walls, union = groups.setdefault(material.model_dump_json(), (material, [], {}))
        if wall not in walls:
            walls.append(wall)
        union.update(dict.fromkeys(float(c) for c in cosines))
    solved = {}
    for key, (material, walls, union) in groups.items():
        try:
            solved[key] = wall_path_impedances(
                material, axis, tuple(union), wall_name=walls[0], note_walls=tuple(walls),
                density_kg_m3=sources.density_kg_m3, sound_speed_m_s=sources.sound_speed_m_s,
                notes_by_wall=sources.notes_by_wall)
        except ValueError as exc:
            if len(walls) == 1:
                raise
            raise ValueError(f"{exc}（同一個構造也用在 {'、'.join(walls[1:])}，一起求）") from exc
    rows = []
    for (_, material), cosines in zip(materials, table.incidence_cosines, strict=True):
        if isinstance(material, ConstantImpedance) or not len(cosines):
            value = (complex(material.impedance_pa_s_m) if isinstance(material, ConstantImpedance) else 0j)
            rows.append(np.full((len(axis), len(cosines)), value, dtype=np.complex128))
            continue
        by_cos = solved[material.model_dump_json()]
        rows.append(np.stack([by_cos[float(c)] for c in cosines], axis=1))
    return rows


def _normal_rows(sources: WallReflectionSources, patch_ids: tuple[str, ...]) -> NDArray[np.complex128]:
    """房間散射權重用的垂直入射阻抗 (N, F)，跟舊路同一個來源（整面 normal_rows、分區 partition_normal_rows）。"""
    count = len(sources.fixed_materials.frequencies_hz)

    def row(value: float | tuple[complex, ...] | None, patch_id: str) -> NDArray[np.complex128]:
        if value is None:
            raise ValueError(f"{patch_id}：沒有垂直入射阻抗，房間散射算不了")
        return np.full(count, complex(value)) if isinstance(value, float) else np.asarray(value, dtype=np.complex128)

    if not sources.has_rectangle_zones:
        whole = sources.normal_rows()
        return np.stack([np.asarray(whole[p], dtype=np.complex128) for p in patch_ids])
    walls, zones = sources.partition_normal_rows()
    out = []
    for patch_id in patch_ids:
        wall, _, zone_id = patch_id.partition("@")
        key = Wall.from_name(wall)
        out.append(row(zones[key][zone_id] if zone_id else walls[key], patch_id))
    return np.stack(out)


def _scattering(sources: WallReflectionSources, patch_ids: tuple[str, ...],
                scattering_by_wall: Mapping[str, WallScattering] | None) -> NDArray[np.float64]:
    """每片散射 (N, F)：整面照那面牆的列；矩形分區的材料自己帶了散射就用它（#1400，同舊路）。"""
    axis = sources.fixed_materials.frequencies_hz
    walls = _scattering_rows(scattering_by_wall or {}, axis)
    out = []
    for patch_id in patch_ids:
        wall, _, zone_id = patch_id.partition("@")
        zone = next((z for z in (sources.rectangle_zones_by_wall or {}).get(Wall.from_name(wall), ())
                     if z.id == zone_id), None) if zone_id else None
        values = walls[wall] if zone is None or zone.scattering is None else zone.scattering.on_axis(axis)
        out.append(np.asarray(values, dtype=np.float64))
    return np.stack(out)


def _solve(table: GeometricEarlyTable, impedances: list[jax.Array], normal: jax.Array,
           scattering: jax.Array) -> GeometricEarlyJaxResult:
    """編譯一次求全部組。逐路徑逐頻的大陣列（相位、指向性、家具聲壓）當引數傳進去，不烘成編譯常數：
    烘進去時 14 組密軸的常數有上百 MB，光雜湊與編譯就要兩秒。路徑數與遮罩跟著房間與位置變，每次呼叫照樣重編一次
    （約一秒；一份報表只呼叫一次）。"""
    def run(phases: tuple[jax.Array, ...], directivity: tuple[jax.Array, ...], furniture: tuple[jax.Array, ...],
            z: list[jax.Array], n: jax.Array, s: jax.Array) -> GeometricEarlyJaxResult:
        # 編譯時這三格是追蹤中的陣列，不是 numpy；陣列核心對它們只做 jnp.asarray 與相乘，所以照原欄位型別交進去。
        pairs = tuple(replace(pair, paths=replace(pair.paths, phase=cast(NDArray[np.complex128], phase)),
                              directivity=cast(NDArray[np.float64], d),
                              furniture_pressure=cast(NDArray[np.complex128], f))
                      for pair, phase, d, f in zip(table.pairs, phases, directivity, furniture, strict=True))
        return solve_geometric_early(replace(table, pairs=pairs), z, n, s)

    return cast(GeometricEarlyJaxResult, jax.jit(run)(tuple(jnp.asarray(p.paths.phase) for p in table.pairs),
                        tuple(jnp.asarray(p.directivity) for p in table.pairs),
                        tuple(jnp.asarray(p.furniture_pressure) for p in table.pairs), impedances, normal, scattering))


def solve_dense_early_lanes(
    *,
    source_model: SourceModelSpec,
    room: Room,
    sources: Mapping[str, Point],
    receivers: Mapping[str, Point],
    sound_speed_m_s: float,
    rho_c_pa_s_per_m: float,
    reflection_sources: WallReflectionSources,
    scattering_by_wall: Mapping[str, WallScattering] | None,
    reflection_order_k: int,
    furniture: FurnitureLaneInputs | None = None,
) -> dict[Pair, GeometricEarlyResult]:
    """全部聲源×座位的早期三欄與房間散射；頻率軸就是反射來源那一條。

    一律雙精度算（行程沒開雙精度時也一樣，例如同程式的考卷）：這一條要跟舊的逐位純量路只差捨入。
    """
    axis = reflection_sources.fixed_materials.frequencies_hz
    if reflection_sources.fixed_materials.rho_c != rho_c_pa_s_per_m:
        raise ValueError("反射來源的 rho_c 與幾何路不同：反射與房間散射會用到兩組空氣")
    if reflection_sources.has_rectangle_zones and reflection_sources.room != room:
        raise ValueError("分區反射來源的房間與幾何路不同")
    source_names, receiver_names = tuple(sources), tuple(receivers)
    with runtime.double_precision():
        table = build_geometric_early_table(
            room=room, sources=[sources[n] for n in source_names], receivers=[receivers[n] for n in receiver_names],
            source_models=[source_model] * len(source_names), sound_speed_m_s=sound_speed_m_s,
            rho_c_pa_s_per_m=rho_c_pa_s_per_m, frequencies_hz=axis, reflection_order_k=reflection_order_k,
            rectangle_zones_by_wall=reflection_sources.rectangle_zones_by_wall, furniture=furniture)
        impedances = [jnp.asarray(row) for row in _angle_impedances(reflection_sources, table)]
        normal = jnp.asarray(_normal_rows(reflection_sources, table.patch_ids))
        scattering = jnp.asarray(_scattering(reflection_sources, table.patch_ids, scattering_by_wall))
        solved = _solve(table, impedances, normal, scattering)
        if not bool(jnp.all(solved.reflection_valid)):
            raise ValueError("鏡像法的反射係數不是有限數（阻抗大到溢位或分母為零），不讓它流進能量結果")
        if not bool(jnp.all(solved.scattering_valid)):
            raise ValueError("房間散射不是有限數或散射係數不在 0 到 1 之間")
        direct, reflected, interference, room_s = (np.asarray(item, dtype=np.float64) for item in (
            solved.direct_energy, solved.reflected_energy, solved.interference_energy, solved.scattering))
        absolute = None if furniture is None else furniture.absolute_furniture
        return {(source, receiver): GeometricEarlyResult(
            frequencies_hz=axis, direct_energy=tuple(direct[i, j].tolist()), reflected_energy=tuple(reflected[i, j].tolist()),
            interference_energy=tuple(interference[i, j].tolist()), scattering=tuple(room_s[i, j].tolist()),
            reflection_order_k=reflection_order_k, source_model=source_model, furniture=absolute)
            for i, source in enumerate(source_names) for j, receiver in enumerate(receiver_names)}
