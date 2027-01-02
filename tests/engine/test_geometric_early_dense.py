"""密軸早期路陣列版對舊的逐路徑逐頻路：同一題、多組聲源×座位，雙精度只差捨入（老闆 12-04：高頻改整批算）。

同程式考卷的 JAX 雙精度是關的；陣列版自己在 ``runtime.double_precision`` 裡算，所以在這裡直接比也是雙精度——
這正好同時守住「行程沒開雙精度時它照樣算雙精度」。尺沿用 ``geometric_early_jax_vs_python``（同一個陣列核心對同一個舊路）。
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import pytest

from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstructionNote, SurfaceMaterial
from aosr.physics import geometric_early_dense as dense
from aosr.physics import wall_reflections
from tests.engine._geometric_early_dense_probe import AXIS, C, CASES, OMNI, RECEIVERS, RHO, ROOM, SOURCES, differences
from aosr.runtime import double_precision
from tests.engine._precision_contracts import contract_value
from tests.engine._zone_reflections_probe import materials


@pytest.mark.parametrize(("kind", "aimed"), CASES)
def test_array_lane_matches_the_scalar_lane_for_every_pair(kind: str, aimed: bool) -> None:
    """抓陣列版接錯面片材料、構造角、分區、指向性或散射縮放，或在單精度行程裡掉成單精度：每一組每一欄都在尺內。"""
    limit = contract_value("geometric_early_jax_vs_python")
    for field, value in differences(kind, aimed).items():
        assert value <= limit, (field, value)


def test_mutant_reflected_energy_beyond_the_ruler_is_red() -> None:
    """尺要咬得到：陣列版反射欄放大一個超過尺的比例，差距就超出。"""
    assert differences("fixed", False, scale=1.0 + 1e-3)["reflected_energy"] > contract_value("geometric_early_jax_vs_python")


@pytest.mark.parametrize("broken", ["impedance", "scattering"])
def test_invalid_flags_from_the_array_core_are_refused(monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    """抓陣列核心回的無效旗標被吞掉：阻抗非有限或散射越界時照舊路丟錯，不讓 NaN 流進能量。

    雙精度下合法材料（正有限阻抗）打不出分母為零，所以直接把交給核心的那一列弄壞。
    """
    if broken == "impedance":
        real = dense._angle_impedances
        monkeypatch.setattr(dense, "_angle_impedances",
                            lambda *a: [np.full_like(row, np.nan) for row in real(*a)])
    else:
        real_s = dense._scattering
        monkeypatch.setattr(dense, "_scattering", lambda *a: real_s(*a) + 2.0)
    sources = wall_reflections.wall_reflection_sources(materials(False), AXIS, density_kg_m3=RHO, sound_speed_m_s=C)
    with pytest.raises(ValueError):
        dense.solve_dense_early_lanes(source_model=OMNI, room=ROOM, sources=SOURCES, receivers=RECEIVERS,
                                      sound_speed_m_s=C, rho_c_pa_s_per_m=RHO * C, reflection_sources=sources,
                                      scattering_by_wall={}, reflection_order_k=3)


@pytest.mark.parametrize("construction", ["board", "porous"])
def test_one_construction_on_many_patches_is_solved_once_with_the_same_bits(monkeypatch: pytest.MonkeyPatch,
                                                                            construction: str) -> None:
    """抓同材料併起來求之後值走樣、或註記只掛一面（#1384）：整面 x0 和地板四區都用同一個構造（板＋空氣、多孔＋空氣），
    只叫一次求值、註記掛到兩面；每一片的逐角阻抗跟改前那樣一片一片求（補到 8 的倍數）逐位相同。"""
    from aosr.geometry.shoebox import Wall
    from aosr.physics import geometric_early_jax, wall_surfaces
    from aosr.geometry.report_surfaces import WholeWallZone, ZonesByWall
    from tests.engine._geometric_early_dense_probe import _grid
    from tests.engine._geometric_early_jax_cases import CONSTRUCTION

    shared = materials(True)[Wall.X0] if construction == "board" else CONSTRUCTION
    walls = materials(False) | {Wall.X0: shared}
    zones: ZonesByWall = {w.wall_name(): (WholeWallZone(area="whole_wall", material=m),) for w, m in walls.items()}
    zones["floor"] = tuple(zone.model_copy(update={"material": shared}) for zone in _grid())
    sources = wall_reflections.zoned_reflection_sources(ROOM, zones, AXIS, density_kg_m3=RHO, sound_speed_m_s=C)
    table = geometric_early_jax.build_geometric_early_table(
        room=ROOM, sources=list(SOURCES.values()), receivers=list(RECEIVERS.values()), source_models=[OMNI] * 2,
        sound_speed_m_s=C, rho_c_pa_s_per_m=RHO * C, frequencies_hz=AXIS, reflection_order_k=3,
        rectangle_zones_by_wall=sources.rectangle_zones_by_wall)
    calls: list[tuple[str, tuple[str, ...]]] = []
    real = wall_surfaces.wall_path_impedances

    def counted(material: SurfaceMaterial, axis: tuple[float, ...], cosines: tuple[float, ...], *, wall_name: str,
                density_kg_m3: float, sound_speed_m_s: float,
                notes_by_wall: dict[Wall, tuple[ConstructionNote, ...]] | None = None,
                note_walls: tuple[str, ...] = ()) -> dict[float, NDArray[np.complex128]]:
        calls.append((wall_name, note_walls))
        return real(material, axis, cosines, wall_name=wall_name, density_kg_m3=density_kg_m3,
                    sound_speed_m_s=sound_speed_m_s, notes_by_wall=notes_by_wall, note_walls=note_walls)

    monkeypatch.setattr(dense, "wall_path_impedances", counted)
    with double_precision():  # 構造核心要雙精度；正式那一路整段在這個區段裡叫它
        grouped = dense._angle_impedances(sources, table)
        assert calls == [("floor", ("floor", "x0"))]  # 照面片順序第一個用到它的那面掛名，註記掛兩面
        monkeypatch.setattr(wall_surfaces, "_bucket", lambda count: count + (-count % 8))  # 改前的補法
        checked = 0
        for patch_id, cosines, row in zip(table.patch_ids, table.incidence_cosines, grouped, strict=True):
            wall, material = dense._patch_material(sources, patch_id)
            if material == shared and len(cosines):
                alone = real(material, AXIS, tuple(float(c) for c in cosines), wall_name=wall, density_kg_m3=RHO,
                             sound_speed_m_s=C)
                expected = np.stack([alone[float(c)] for c in cosines], axis=1)
                assert row.tobytes() == expected.tobytes(), patch_id
                checked += 1
        assert checked >= 3


def test_shared_solve_puts_the_construction_notes_on_every_wall_that_uses_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """抓併起來求的那一次只把構造註記掛在掛名那一面：同材料的另一面牆在報表上會少了註記。"""
    from aosr.geometry.shoebox import Wall
    from aosr.materials import construction
    from aosr.materials.construction_models import ConstructionNote
    from aosr.physics import wall_surfaces
    from tests.engine.test_construction_report_notes import note

    shared = materials(True)[Wall.X0]
    marker = note((40.,))
    monkeypatch.setattr(construction, "surface_impedance_at_angles",
                        lambda *args, **kwargs: (np.full((1, 8), 1000. + 2.j), (marker,)))
    notes: dict[Wall, tuple[ConstructionNote, ...]] = {}
    wall_surfaces.wall_path_impedances(shared, (40.,), (.5,), wall_name="floor", note_walls=("floor", "x0"),
                                       density_kg_m3=RHO, sound_speed_m_s=C, notes_by_wall=notes)
    assert notes[Wall.FLOOR] == notes[Wall.X0] == (marker,)


def test_report_wrapper_matches_the_old_per_pair_report_lane() -> None:
    """抓報表那一層包裝（反射來源、散射換牆鍵、空氣）接錯：整批包裝對舊的逐組報表包裝，每組每欄都在尺內。"""
    from aosr.geometry.shoebox import Wall
    from aosr.physics import three_lane_report_geometry as geometry

    walls = materials(True)
    scattering = {w: .05 + .03 * i for i, w in enumerate(Wall.all())}
    batched = geometry.solve_dense_report_lanes(
        source_model=OMNI, room=ROOM, sources=SOURCES, receivers=RECEIVERS, scattering_by_wall=scattering,
        rho_c_pa_s_per_m=RHO * C, sound_speed_m_s=C, reflection_order_k=3, furniture_inputs=None,
        materials_by_wall=walls, density_kg_m3=RHO, notes_by_wall={})
    limit = contract_value("geometric_early_jax_vs_python")
    for (s, r), lane in batched.items():
        with double_precision():
            old = geometry._solve_dense_geometric_report_lane(
                source_model=OMNI, room=ROOM, source=SOURCES[s], receiver=RECEIVERS[r], scattering_by_wall=scattering,
                rho_c_pa_s_per_m=RHO * C, sound_speed_m_s=C, reflection_order_k=3, furniture_inputs=None,
                materials_by_wall=walls, density_kg_m3=RHO, notes_by_wall={})
        for field in ("direct_energy", "reflected_energy", "interference_energy", "scattering"):
            worst = float(np.max(np.abs(np.subtract(getattr(lane, field), getattr(old, field)))))
            assert worst <= limit, (s, r, field, worst)


def test_a_refused_shared_construction_names_every_wall_that_uses_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """抓併起來求被拒收時只講掛名那一面：壞角可能是別面牆打到的，訊息要把共用的那幾面都講出來。"""
    from aosr.geometry.shoebox import Wall
    from aosr.materials import construction
    from aosr.physics import geometric_early_jax
    from aosr.geometry.report_surfaces import WholeWallZone, ZonesByWall
    from tests.engine._geometric_early_dense_probe import _grid

    shared = materials(True)[Wall.X0]
    zones: ZonesByWall = {w.wall_name(): (WholeWallZone(area="whole_wall", material=m),)
                          for w, m in materials(True).items()}
    zones["floor"] = tuple(zone.model_copy(update={"material": shared}) for zone in _grid())
    sources = wall_reflections.zoned_reflection_sources(ROOM, zones, AXIS, density_kg_m3=RHO, sound_speed_m_s=C)
    table = geometric_early_jax.build_geometric_early_table(
        room=ROOM, sources=list(SOURCES.values()), receivers=list(RECEIVERS.values()), source_models=[OMNI] * 2,
        sound_speed_m_s=C, rho_c_pa_s_per_m=RHO * C, frequencies_hz=AXIS, reflection_order_k=3,
        rectangle_zones_by_wall=sources.rectangle_zones_by_wall)

    def refused(*args: object, **kwargs: object) -> None:
        raise ValueError("最終表面阻抗非有限")

    monkeypatch.setattr(construction, "surface_impedance_at_angles", refused)
    with pytest.raises(ValueError, match="^floor：最終表面阻抗非有限（同一個構造也用在 x0，一起求）$"):
        dense._angle_impedances(sources, table)
