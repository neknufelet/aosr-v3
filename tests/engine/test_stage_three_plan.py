"""非長方形房間的第三階段（#1403 第四刀 e3）：斜牆照開跑那一刻的初始材質寫進方案、替身從方案建、替身配不配方案另比斜牆。

房間是長方體六類考卷那間小房、後兩角各切 0.8 m（``_six_category_plan_probe.plan_case``）；全在這個行程裡算 numpy，
不開 JAX 的雙精度子行程（六類可微版本跟正式管線的對照在 ``test_six_category_plan``）。
"""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.gradient import run
from aosr.gradient.boundary import scheme_patch_keys
from aosr.gradient.material_gradient_ledger import objective_fingerprint
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.surrogate_slots import slot_document, slot_key
from aosr.materials.construction_models import ConstantImpedance
from aosr.physics.fem_reduced import ReducedModel, fixed_fields
from aosr.physics.wall_surfaces import wall_normal_impedances
from aosr.reporting import fem_slices
from aosr.reporting.fem_reduced_scheme import export_operators, scheme_corner_rows, scheme_fixed_fields
from aosr.reporting.scheme import Scheme
from aosr.scoring.six_category_jax import SixCategoryConstants
from aosr.reporting.stage_three_plan import SIDE_WALL_SCATTERING_SOURCE, STAGE_THREE_CORNERS_TEXT, pinned_corner_materials
from tests.engine import _six_category_jax_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._six_category_plan_probe import plan_case
from tests.engine.test_gui_gradient_jobs import FakeLauncher

@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _raw(name: str = "whole") -> Scheme:
    """後兩角切了、斜牆都沒自己給材質（照側牆）。"""
    return plan_case(name, corners={})


def _pin(scheme: Scheme) -> Scheme:
    return pinned_corner_materials(scheme, capabilities=load_capabilities(config_path("capabilities.toml")),
                                   directivity=DIRECTIVITY)


def _axis(scheme: Scheme) -> tuple[float, ...]:
    assert scheme.scene.low_frequency_axis is not None
    return tuple(low_frequency_axis_frequencies(scheme.scene.low_frequency_axis)[0])


def test_pinning_writes_each_cut_corner_from_its_side_wall() -> None:
    """抓：漏寫一面斜牆、寫了沒切的角、取錯那一側的側牆，或側牆填的散射數沒跟過去。"""
    raw = _raw()
    pinned = _pin(raw)
    assert pinned.scene.plan is not None and raw.scene.plan is not None
    corners = pinned.scene.plan.corner_materials or {}
    assert sorted(corners) == ["back_left", "back_right"]
    frame = raw.scene.plan.frame(raw.scene.room_m)
    scattering = raw.scene.scattering_by_wall or {}
    zones = raw.scene.surface_zones_by_wall or {}
    fixed = raw.scene.impedance_pa_s_per_m_by_wall or {}
    for corner, item in corners.items():
        wall = frame.box_wall(corner)
        expected = zones[wall][0].material if wall in zones else None
        if expected is None:
            assert item.material.model_dump() == {"kind": "constant_impedance", "impedance_pa_s_m": fixed[wall]}
        else:
            assert item.material == expected
        # #1468 六乙 6e L5：斜牆散射不再寫死，照外框那一面的設計面片繼承（老闆 2026-12-10 核准改；
        # 第三階段樣本分數 1.6091486258359542 → 1.6094157183266877）。
        assert item.scattering is None, (corner, scattering.get(wall), SIDE_WALL_SCATTERING_SOURCE)
    # 兩面側牆不同：兩面斜牆各跟自己那一側。
    assert corners["back_left"] != corners["back_right"]
    assert _pin(pinned) is pinned


def test_pinning_leaves_given_corners_and_box_rooms_alone() -> None:
    """抓：蓋掉使用者自己給的斜牆材質，或長方體也被改（方案檔雜湊與替身格子代號會跟著變）。"""
    given = plan_case("whole")
    assert _pin(given) is given
    box = cases.scheme_case("whole")
    assert _pin(box) is box
    one = plan_case("whole", corners={"back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}}})
    pinned = _pin(one)
    assert pinned.scene.plan is not None and one.scene.plan is not None
    corners = pinned.scene.plan.corner_materials or {}
    assert corners["back_left"] == (one.scene.plan.corner_materials or {})["back_left"]
    assert sorted(corners) == ["back_left", "back_right"]


def test_pinning_keeps_every_number() -> None:
    """抓：寫進去的材質或散射跟「照側牆」那一路算出來的不一樣（阻抗換了算法、散射變成預設值……）。

    早期、晚期、殘響、反射照正式管線整條比（有限元素注入同一份聲壓）；有限元素那一路比斜牆阻抗列跟側牆的逐位相同。"""
    raw = _raw()
    pinned = _pin(raw)
    pressure = np.ones((2, len(raw.receiver_set.points), len(_axis(raw))))
    before, total_before = cases.numpy_costs(cases.numpy_result(raw, pressure))
    after, total_after = cases.numpy_costs(cases.numpy_result(pinned, pressure))
    assert np.array_equal(before, after) and total_before == total_after, (before, after)
    assert raw.scene.plan is not None
    frame, axis = raw.scene.plan.frame(raw.scene.room_m), _axis(raw)
    fixed = raw.scene.impedance_pa_s_per_m_by_wall
    assert fixed is not None
    walls = wall_normal_impedances({wall: ConstantImpedance(impedance_pa_s_m=fixed[wall.wall_name()]) for wall in Wall.all()},
                                   axis, density_kg_m3=raw.scene.density_kg_m3, sound_speed_m_s=raw.scene.sound_speed_m_s)
    for corner, row in scheme_corner_rows(pinned).items():
        side = walls[Wall.from_name(frame.box_wall(corner))]
        expected = side if isinstance(side, tuple) else (side,)*len(axis)
        assert tuple(row[f] for f in axis) == tuple(complex(z) if z is not None else None for z in expected), corner


def test_plan_operators_carry_the_slanted_walls_on_the_scheme_axis(capabilities: CapabilityTable) -> None:
    """抓：替身的完整模型還照外框建、斜牆沒疊進去、斜牆阻抗不是方案低頻軸上的，或面片清單跟搜尋的不同。"""
    scheme = plan_case("zoned")
    operators = export_operators(scheme, capabilities=capabilities, directivity=DIRECTIVITY)
    assert operators.shell is not None and operators.shell.fixed_layers() == ("back_left", "back_right")
    assert operators.patch_keys == scheme_patch_keys(scheme)
    axis = _axis(scheme)
    subset = axis[::9]
    assert fixed_fields(operators, subset) == scheme_fixed_fields(scheme, subset)
    assert {name: dict(row) for name, row in operators.shell.fixed_impedances.items()} == scheme_corner_rows(scheme)
    # 跟第二階段有限元素那一路（分片鑰匙的斜牆阻抗）同一支求值，逐位相同。
    assert scheme.scene.plan is not None
    stage_two = fem_slices._corner_impedances(scheme.scene.room_m, scheme.scene.plan, axis,
        density_kg_m3=scheme.scene.density_kg_m3, sound_speed_m_s=scheme.scene.sound_speed_m_s)
    assert {name: dict(zip(axis, row, strict=True)) for name, row in stage_two.items()} == scheme_corner_rows(scheme)


def test_cut_corner_without_material_is_refused_before_the_mesh(capabilities: CapabilityTable) -> None:
    """抓：命令列的方案切了角卻沒給斜牆材質，替身照建、斜牆偷偷跟著側牆（第三階段會換側牆）。"""
    with pytest.raises(ValueError, match=STAGE_THREE_CORNERS_TEXT) as caught:
        export_operators(_raw(), capabilities=capabilities, directivity=DIRECTIVITY)
    assert "back_left" in str(caught.value) and "back_right" in str(caught.value)


def _model(scheme: Scheme, fixed: Scheme | None) -> ReducedModel:
    """只帶配對會讀的那幾格的替身；斜牆照 ``fixed`` 那一份方案記（None＝長方體替身，沒有固定圖層）。"""
    keys = scheme_patch_keys(scheme)
    frequencies = _axis(scheme)[::9]
    layers, impedances = ((), ()) if fixed is None else scheme_fixed_fields(fixed, frequencies)
    return cast(ReducedModel, SimpleNamespace(
        patch_keys=keys, matrices=SimpleNamespace(boundary=(None,)*len(keys)),
        receiver_names=tuple(point.receiver_id for point in scheme.receiver_set.points), source_names=tuple(scheme.speakers),
        density_kg_m3=scheme.scene.density_kg_m3, sound_speed_m_s=scheme.scene.sound_speed_m_s,
        frequencies_hz=frequencies, fixed_layers=layers, fixed_impedances=impedances))


def test_surrogate_with_other_slanted_walls_is_refused() -> None:
    """抓：斜牆換了材質（網格雜湊不變）還拿舊替身開跑，或長方體的替身頂替非長方形房間的。"""
    scheme = plan_case("whole")
    points = run.scheme_points_hex(scheme)
    run.check_surrogate_matches_scheme(_model(scheme, scheme), scheme, points)
    other = plan_case("whole", corners={
        "back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}},
        "back_right": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 2200.0}}})
    with pytest.raises(ValueError, match="斜牆"):
        run.check_surrogate_matches_scheme(_model(scheme, other), scheme, points)
    with pytest.raises(ValueError, match="斜牆"):
        run.check_surrogate_matches_scheme(_model(scheme, None), scheme, points)
    box = cases.scheme_case("whole")
    run.check_surrogate_matches_scheme(_model(box, None), box, run.scheme_points_hex(box))


def test_surrogate_slot_follows_the_plan_and_box_slots_stay() -> None:
    """抓：同一個外框的長方體與非長方形房間（或換了斜牆材質）共用一格替身，或長方體的格子代號被加欄改掉。"""
    box = cases.scheme_case("whole")
    assert "plan" not in slot_document(box)
    whole, corner = plan_case("whole"), plan_case("whole", corners={})
    assert len({slot_key(box), slot_key(whole), slot_key(corner)}) == 3
    # 斜牆只換散射：有限元素不看散射，同一份替身。
    assert whole.scene.plan is not None
    scattered: dict[str, object] = {str(name): {"material": item.material.model_dump(mode="json")}
                 for name, item in (whole.scene.plan.corner_materials or {}).items()}
    assert slot_key(plan_case("whole", corners=scattered)) == slot_key(whole)


def test_slanted_wall_values_stay_out_of_the_ledger_fingerprint_bytes() -> None:
    """抓：顯卡工人算的斜牆阻抗（最後一位跟 CPU 不同）進了帳本指紋，CPU 的終點核帳本標頭就對不上；名字與形狀還是要進。"""
    values = {name: np.asarray(0.) for name in SixCategoryConstants._fields}
    plan = SixCategoryConstants(**values)._replace(
        fixed_patch_ids=np.asarray(["back_left"]), fixed_normal=np.full((1, 3), 1300.+0j), fixed_late_alpha=np.full((1, 4), .2),
        fixed_early=np.full((3, 2), 1300.+0j))
    nudged = plan._replace(fixed_normal=np.nextafter(plan.fixed_normal.real, 2e3)+0j,
                           fixed_early=np.nextafter(plan.fixed_early.real, 2e3)+0j,
                           fixed_late_alpha=np.nextafter(plan.fixed_late_alpha, 1.))
    assert objective_fingerprint(nudged) == objective_fingerprint(plan)
    assert objective_fingerprint(plan._replace(fixed_normal=np.full((1, 4), 1300.+0j))) != objective_fingerprint(plan)
    assert objective_fingerprint(plan._replace(fixed_patch_ids=np.asarray(["back_right"]))) != objective_fingerprint(plan)


def test_web_stage_three_snapshot_pins_the_slanted_walls(tmp_path: Path) -> None:
    """抓：網頁開跑與建替身拿到的快照還沒寫斜牆材質（命令列會拒收），或方案檔本身被改寫。"""
    raw = _raw()
    folder = tmp_path / "schemes"
    folder.mkdir()
    path = folder / f"{raw.scheme_id}.json"
    path.write_text(raw.model_dump_json(), encoding="utf-8")
    jobs = GradientJobs(tmp_path, launcher=FakeLauncher(), engine_commit="c"*40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock())
    text, scheme, _ = jobs.inputs(raw.scheme_id)
    assert scheme.scene.plan is not None and sorted(scheme.scene.plan.corner_materials or {}) == ["back_left", "back_right"]
    assert Scheme.model_validate_json(text) == scheme
    assert Scheme.model_validate_json(path.read_text(encoding="utf-8")) == raw


def test_r6b_l5_pinned_material_keeps_scattering_inherited() -> None:
    raw = _raw()
    pinned = _pin(raw)
    assert pinned.scene.plan is not None
    corners = pinned.scene.plan.corner_materials or {}
    assert corners and all(item.scattering is None for item in corners.values())


def test_r6b_l5_scattering_change_records_score_effect(tmp_path: Path) -> None:
    import json
    import jax
    import jax.numpy as jnp
    from aosr.materials.scattering import MaterialScattering
    from aosr.scoring.six_category_jax import six_category_costs
    from tests.engine._six_category_plan_probe import constants as plan_constants
    from tests.engine.test_six_category_jax import _tolerances

    pinned = _pin(_raw())
    assert pinned.scene.plan is not None
    frame = pinned.scene.plan.frame(pinned.scene.room_m)
    original = pinned.scene.scattering_by_wall or {}
    corners = pinned.scene.plan.corner_materials or {}
    legacy_corners = {name: item.model_copy(update={"scattering": MaterialScattering(
        value=original[frame.box_wall(name)], source="修前開跑時固定散射")}) for name, item in corners.items()}
    changed = {wall: 1.0 - value for wall, value in original.items()}
    scene = pinned.scene.model_copy(update={"scattering_by_wall": changed})
    following = pinned.model_copy(update={"scene": scene})
    fixed_plan = pinned.scene.plan.model_copy(update={"corner_materials": legacy_corners})
    fixed = pinned.model_copy(update={"scene": scene.model_copy(update={"plan": fixed_plan})})
    pressure = np.ones((2, len(pinned.receiver_set.points), len(_axis(pinned))))
    old_values, old_total = cases.numpy_costs(cases.numpy_result(fixed, pressure))
    new_values, new_total = cases.numpy_costs(cases.numpy_result(following, pressure))
    assert old_total != new_total
    evidence = {"category_names": cases.NAMES, "legacy_fixed": old_values.tolist(),
                "following_design": new_values.tolist(), "legacy_total": old_total, "following_total": new_total,
                "initial_wall_scattering": original, "design_wall_scattering": changed}
    with jax.enable_x64():
        for label, candidate, expected, expected_total in (
                ("jax_legacy_fixed", fixed, old_values, old_total),
                ("jax_following_design", following, new_values, new_total)):
            constants = plan_constants(candidate)
            inputs = list(cases.array_inputs(candidate, constants))
            inputs[4] = jnp.asarray(pressure, dtype=jnp.complex128)
            result = six_category_costs(constants, *inputs)
            assert abs(float(result.product_total) - expected_total) <= np.dot(constants.category_weights, _tolerances(expected))
            evidence[label] = {"category_costs": [float(value) for value in result[:6]],
                               "product_total": float(result.product_total)}
    (tmp_path / "l5-score-effect.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
