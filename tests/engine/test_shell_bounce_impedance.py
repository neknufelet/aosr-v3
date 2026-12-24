"""房間殼鏡像法每一次反彈的阻抗（#2077）：跟角度無關的材料逐位不變、構造照自己的角、漏交材料要被擋下。

房間沿用 :mod:`tests.engine.test_shell_lane` 那個切碎的長方體，不開子行程；整條產品路徑由 ``test_six_category_plan.py`` 守。
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from aosr import runtime
from aosr.config.room_shell_import import RoomShellImportSettings
from aosr.materials.construction_models import Assembly, ConstantImpedance, MeasuredImpedance, SurfaceMaterial
from aosr.physics.layer_impedance import normal_impedance
from aosr.physics.shell_bounce_impedance import BounceSurfaces
from aosr.physics.shell_geometric_lane import prepare_shell_acoustics, solve_shell_geometric_lane
from aosr.physics.shell_paths import BounceImpedance, ShellPathTable, path_pressures, shell_path_table
from tests.engine._bonded_backing_cases import MELAMINE_100
from tests.engine.test_shell_lane import C, FREQUENCIES, IMPEDANCE, OMNI, RECEIVER, RHO_C, SOURCE, TOL, _faces, _shoebox_shell
from tests.engine.test_shell_lane import settings as settings

# 多孔材 100 mm、剛背：阻抗隨入射角變。
WOOL = Assembly.model_validate({"kind": "assembly", "backing": "rigid", "layers": [MELAMINE_100]})


def _bounce_room(settings: RoomShellImportSettings) -> tuple[ShellPathTable, tuple[str, ...]]:
    table = shell_path_table(_faces(_shoebox_shell(), settings), SOURCE, RECEIVER, max_order=3, tol_m=TOL)
    return table, table.layers


def _normal(material: SurfaceMaterial) -> np.ndarray[tuple[int, ...], np.dtype[np.complex128]]:
    values, _ = normal_impedance(material, FREQUENCIES, density_kg_m3=RHO_C / C, sound_speed_m_s=C)
    return np.asarray(np.broadcast_to(np.asarray(values, dtype=np.complex128), (len(FREQUENCIES),)))


def _along(table: ShellPathTable, materials: dict[str, SurfaceMaterial]) -> tuple[BounceImpedance, BounceImpedance]:
    """（照材料逐反彈求的, 每個圖層只用垂直入射那一列的）。"""
    rows = np.stack([_normal(materials[layer]) for layer in table.layers])
    surfaces = BounceSurfaces(table.layers, tuple(materials[layer] for layer in table.layers), table.layers, RHO_C / C, C)
    return surfaces.along(table, rows, FREQUENCIES), BounceImpedance.by_layer(table, rows)


def test_angle_free_materials_keep_their_row_at_every_bounce(settings: RoomShellImportSettings) -> None:
    """抓：固定阻抗、或整條軸都在表內的實測表被照入射角改寫（決策紙第 5 條：表內值不隨角度變）；逐位相同。"""
    with runtime.double_precision():
        table, layers = _bounce_room(settings)
        inside = MeasuredImpedance.model_validate({"points": [
            {"frequency_hz": 0.5 * FREQUENCIES[0], "real_pa_s_m": 900.0, "imag_pa_s_m": -700.0},
            {"frequency_hz": 2.0 * FREQUENCIES[-1], "real_pa_s_m": 500.0, "imag_pa_s_m": 90.0}],
            "base_assembly": WOOL.model_dump(), "source_and_conditions": "考卷自編"})
        flat: dict[str, SurfaceMaterial] = {layer: ConstantImpedance(impedance_pa_s_m=IMPEDANCE[layer].real) for layer in layers}
        each, normal = _along(table, flat | {"xL": inside})
    axis = np.array(FREQUENCIES)
    assert np.array_equal(path_pressures(table, each, RHO_C, C, axis), path_pressures(table, normal, RHO_C, C, axis))


def test_each_bounce_reads_its_own_angle_even_twice_on_one_wall(settings: RoomShellImportSettings) -> None:
    """抓：同一個圖層整條路徑只取一個角、或兩個圖層同一種材料時角度錯位；表只蓋一半的實測表，表內照表值、表外照角度。"""
    with runtime.double_precision():
        import jax.numpy as jnp
        from aosr.config.construction_environment import construction_environment
        from aosr.materials.construction import surface_impedance_at_angles

        table, layers = _bounce_room(settings)
        middle = FREQUENCIES[len(FREQUENCIES) // 2]
        half = MeasuredImpedance.model_validate({"points": [
            {"frequency_hz": 0.5 * FREQUENCIES[0], "real_pa_s_m": 900.0, "imag_pa_s_m": -700.0},
            {"frequency_hz": middle, "real_pa_s_m": 500.0, "imag_pa_s_m": 90.0}],
            "base_assembly": WOOL.model_dump(), "source_and_conditions": "考卷自編"})
        materials: dict[str, SurfaceMaterial] = {layer: half if layer == "floor" else WOOL for layer in layers}
        each, normal = _along(table, materials)
        air, ranges = construction_environment(density_kg_m3=RHO_C / C, sound_speed_m_s=C)
        for path in range(table.path_count):
            for bounce in range(int(table.order[path])):
                layer = table.layers[int(table.bounce_layer[path, bounce])]
                angle = math.degrees(math.acos(min(float(table.bounce_cos[path, bounce]), 1.0)))
                expected = np.asarray(surface_impedance_at_angles(materials[layer], jnp.asarray(FREQUENCIES), jnp.asarray([angle]),
                                                                  air=air, ranges=ranges)[0])[:, 0]
                assert np.allclose(each.values[each.row[path, bounce]], expected, rtol=1e-12, atol=0), (layer, angle)
    inside = np.array(FREQUENCIES) <= middle
    floor = each.row[table.bounce_layer == layers.index("floor")]
    assert np.array_equal(each.values[floor][:, inside], np.broadcast_to(normal.values[layers.index("floor")][inside], (len(floor), int(inside.sum()))))
    assert not np.allclose(each.values[floor][:, ~inside], normal.values[layers.index("floor")][~inside], rtol=1e-3, atol=0)


def test_frequency_dependent_impedance_without_the_material_is_refused(settings: RoomShellImportSettings) -> None:
    """抓：呼叫端漏交材料時，靜靜拿垂直入射的阻抗算斜著打的反射（#2077 之前的算法）。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings)
    with pytest.raises(ValueError, match="連材料一起交.*xL"):
        solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                   frequencies_hz=FREQUENCIES, impedance_by_layer=IMPEDANCE | {"xL": (900 - 500j,) * len(FREQUENCIES)})
