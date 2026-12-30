"""每面深度限制：只核盒界、規格、輸入與存檔，不求解。"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


from aosr.config.material_gradient import (
    DescentSettings, FamilySettings, MaterialGradientSettings, load_material_gradient_settings,
)
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.gradient import cli
from aosr.gradient import start_config
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import fixed_surfaces as faces
from aosr.gradient import template_rounds as rounds
from aosr.gradient.export_materials import materials_from_surfaces
from aosr.materials.construction_models import Assembly, ConstantImpedance, PorousLayer, SurfaceMaterial
import argparse
from typing import cast
from pydantic import ValidationError
from aosr.config.material_gradient import with_max_steps


PRESET = "glass_wool_48k_50mm_gap50"


def _settings() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def _kept() -> dict[Wall, SurfaceMaterial]:
    return {wall: ConstantImpedance(impedance_pa_s_m=12348.0) for wall in Wall.all()}


def _unequal_family_settings() -> MaterialGradientSettings:
    document = _settings().model_dump()
    document["family"][1]["max_total_depth_m"] = 0.15
    document["templates"].update(max_per_round=1, max_rounds=1)
    return MaterialGradientSettings.model_validate(document)


def test_start_takes_the_family_limit_when_the_cap_is_deeper() -> None:
    """#1082 段 2-4：個案上限比起跑家族上限大不再拒收，生效上限取兩邊較嚴的那一個（原本這一題釘的是拒收）。"""
    settings = _unequal_family_settings()
    presets = list((PRESET,) * 6)
    presets[2] = settings.family_by_id("glass_wool_24k").template_preset
    designs = start_config.designs_for(presets, settings, kept=_kept(), max_depths={"x0": 0.20})
    assert designs[2].max_depth_m == 0.20 and designs[2].max_total_depth_m == 0.15


@pytest.mark.parametrize("family", ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k"])
def test_new_family_continuous_box_and_legal_export(family: str) -> None:
    settings = _settings()
    preset = settings.family_by_id(family).template_preset
    designs = start_config.designs_for((preset,) * 6, settings, kept=_kept())
    design = designs[0]
    assert design.lower[0] == 0.05 and design.upper[0] == 0.20
    assert design.legal_thicknesses_m == (0.05, 0.10, 0.15, 0.20)
    assert all(limit.max_total_m == 0.30 for limit in descent.depth_limits(designs))
    theta = descent.baseline_theta(designs)
    theta[0] = 0.18
    snapped = descent.snap_to_specs(theta, designs)
    assert snapped.surfaces[0].thickness_m == 0.20
    material = materials_from_surfaces(designs, snapped.theta, settings)[Wall.FLOOR]
    assert isinstance(material, Assembly)
    assert isinstance(material.layers[0], PorousLayer) and material.layers[0].thickness_m == 0.20


def test_new_cavity_and_total_depth_edges() -> None:
    designs = start_config.designs_for((PRESET,) * 6, _settings(), kept=_kept())
    assert designs[0].lower == (0.05, 0.0) and designs[0].upper == (0.20, 0.25)
    theta = descent.baseline_theta(designs)
    theta[:2] = (0.05, 0.25)
    assert descent.is_feasible(theta, designs)
    theta[:2] = (0.10, 0.25)
    assert not descent.is_feasible(theta, designs)
    theta[1] = np.nextafter(0.25, np.inf)
    with pytest.raises(ValueError, match="盒界"):
        descent.checked_theta(theta, designs)
    theta[:2] = (np.nextafter(0.20, np.inf), 0.0)
    with pytest.raises(ValueError, match="盒界"):
        descent.checked_theta(theta, designs)


@pytest.mark.parametrize(("values", "message"), [
    (["roof=0.1"], "roof"), (["x0=-0.1"], "正"), (["x0=0"], "正"),
    (["x0=nan"], "有限"), (["x0=inf"], "有限"), (["x0=no"], "公尺"),
    (["x0"], "面=公尺"), (["x0="], "面=公尺"),
    (["x0=0.1", "x0=0.2"], "兩次"),
    (["x0=0.1", "x0@u0v0=0.1"], "同一面"),
])
def test_parse_rejects_invalid_depths(values: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        faces.parse_max_depths(values)


def test_wall_depth_expands_and_patch_depth_matches_only_one() -> None:
    kept = {(Wall.FLOOR, ""): ConstantImpedance(impedance_pa_s_m=12348.0),
            (Wall.CEILING, ""): ConstantImpedance(impedance_pa_s_m=12348.0),
            (Wall.X0, "u0v0"): ConstantImpedance(impedance_pa_s_m=12348.0),
            (Wall.X0, "u1v0"): ConstantImpedance(impedance_pa_s_m=12348.0),
            (Wall.XL, ""): ConstantImpedance(impedance_pa_s_m=12348.0),
            (Wall.Y0, ""): ConstantImpedance(impedance_pa_s_m=12348.0),
            (Wall.YL, ""): ConstantImpedance(impedance_pa_s_m=12348.0)}
    for caps, expected in [({"x0": 0.08}, [0.30, 0.30, 0.08, 0.08, 0.30, 0.30, 0.30]),
                           ({"x0@u0v0": 0.08}, [0.30, 0.30, 0.08, 0.30, 0.30, 0.30, 0.30])]:
        designs = start_config.designs_for((PRESET,) * 7, _settings(), kept=kept, max_depths=caps)
        assert [limit.max_total_m for limit in descent.depth_limits(designs)] == expected
    with pytest.raises(ValueError, match="清單"):
        start_config.designs_for((PRESET,) * 7, _settings(), kept=kept, max_depths={"x0@absent": 0.1})


@pytest.mark.parametrize(("caps", "fixed", "message"), [
    ({"x0": 0.049}, {}, "最薄"),
    ({"x0@u0v0": 0.1}, {}, "清單"),
    ({"x0": 0.1}, {"x0": "glass_wool_24k_50mm"}, "固定"),
])
def test_design_rejects_depth_outside_family_or_fixed(caps: dict[str, float], fixed: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        start_config.designs_for((PRESET,) * 6, _settings(), kept=_kept(), max_depths=caps, fixed_surfaces=fixed)


def test_cap_controls_projection_snap_retune_export_and_template_swap() -> None:
    settings = _settings()
    designs = start_config.designs_for((PRESET,) * 6, settings, kept=_kept(), max_depths={"x0": 0.05})
    theta = descent.baseline_theta(designs)
    projected = descent.project_to_limits(theta, *descent.design_bounds(designs), descent.depth_limits(designs))
    assert tuple(projected[4:6]) == (0.05, 0.0)
    snapped = descent.snap_to_specs(theta, designs)
    assert tuple(snapped.theta[4:6]) == (0.05, 0.0)
    assert descent.retune_bounds(snapped.theta, designs)[1][5] == 0.0
    material = materials_from_surfaces(designs, snapped.theta, settings)[Wall.X0]
    assert isinstance(material, Assembly) and len(material.layers) == 1
    with pytest.raises(ValueError, match="深度|可行"):
        materials_from_surfaces(designs, theta, settings)
    context = rounds.TemplateContext(settings, start_config.presets_table(), {w.wall_name(): m for w, m in _kept().items()},
                                     lambda designs: pytest.fail("不應求值"), max_depths={"x0": 0.05})
    swapped, values = rounds.swap(designs, snapped.theta, "x0", "glass_wool_24k", context)
    assert swapped[2].max_total_depth_m == 0.05 and descent.is_feasible(values, swapped)
    restored, values = rounds.swap(swapped, values, "x0", "glass_wool_48k", context)
    assert restored[2].max_total_depth_m == 0.05 and tuple(values[4:6]) == (0.05, 0.0)
    plain, values = rounds.swap(restored, values, "x0", "none", context)
    assert plain[2].max_depth_m == 0.05 and plain[2].max_total_depth_m is None
    restored, values = rounds.swap(plain, values, "x0", "glass_wool_48k", context)
    assert restored[2].max_total_depth_m == 0.05 and tuple(values[4:6]) == (0.05, 0.0)


def test_cli_accepts_repeated_max_depth() -> None:
    args = cli._parser().parse_args(["start", "--scheme", "/absent", "--input-version", "v", "--presets",
                                    ",".join([PRESET] * 6), "--purpose", "music", "--root", "/absent",
                                    "--max-depth", "x0=0.08", "--max-depth", "floor=0.2"])
    assert faces.parse_max_depths(args.max_depth) == {"floor": 0.2, "x0": 0.08}


def test_depth_caps_block_thicker_search_candidates() -> None:
    settings = _settings()
    caps = {wall.wall_name(): 0.05 for wall in Wall.all()}
    designs = start_config.designs_for((PRESET,) * 6, settings, kept=_kept(), max_depths=caps)
    theta = descent.snap_to_specs(descent.baseline_theta(designs), designs).theta
    assert loop.candidates_from_gradient(theta, -np.ones(theta.shape), designs, settings) == ()
    unlimited = start_config.designs_for((PRESET,) * 6, settings, kept=_kept())
    assert loop.candidates_from_gradient(theta, -np.ones(theta.shape), unlimited, settings)


def test_settings_file_loads_and_guards(tmp_path: Path) -> None:
    """抓設定檔缺節、步長下限不小於起始、最薄厚度超過總深度、一個 preset 屬兩個家族、數字型別寬鬆轉型照樣收。"""
    settings = _settings()
    assert settings.descent.gradient_norm_stop == 0.17
    assert settings.descent.initial_step == 0.01
    assert settings.candidates.improvement_threshold == 0.05
    assert settings.fingerprint == load_material_gradient_settings(config_path("material_gradient.toml")).fingerprint
    missing = tmp_path / "missing.toml"
    missing.write_text("[descent]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_material_gradient_settings(missing)
    with pytest.raises(ValueError):
        DescentSettings.model_validate({**settings.descent.model_dump(), "min_step": settings.descent.initial_step})
    with pytest.raises(ValueError):
        FamilySettings.model_validate({**settings.family[0].model_dump(), "max_total_depth_m": 0.01})
    family = settings.family[0].model_dump()
    with pytest.raises(ValueError, match="浮點"):
        FamilySettings.model_validate({**family, "thicknesses_m": ["0.05", 0.1]})
    with pytest.raises(ValueError, match="浮點"):
        FamilySettings.model_validate({**family, "max_total_depth_m": 1})
    with pytest.raises(ValueError, match="浮點"):
        DescentSettings.model_validate({**settings.descent.model_dump(), "initial_step": 1})
    with pytest.raises(ValueError):
        DescentSettings.model_validate({**settings.descent.model_dump(), "max_steps": 30.0})
    with pytest.raises(ValueError):
        MaterialGradientSettings.model_validate({**settings.model_dump(), "family": [
            settings.family[0].model_dump(), {**settings.family[1].model_dump(), "presets": list(settings.family[0].presets)}]})


@pytest.mark.parametrize('with_extra', (False, True))
def test_infinite_trial_depths_project_to_a_finite_feasible_point(with_extra: bool) -> None:
    values = np.array([np.inf, np.inf, 0.002] if with_extra else [np.inf, np.inf])
    low = np.array([0.025, 0.0, 0.001] if with_extra else [0.025, 0.0])
    high = np.array([0.10, 0.20, 0.003] if with_extra else [0.10, 0.20])
    limit = descent.DepthLimit(0, 1, 0.15, (2,) if with_extra else ())
    projected = descent.project_to_limits(values, low, high, (limit,))
    assert np.isfinite(projected).all(), projected
    assert np.all(projected >= low) and np.all(projected <= high)
    assert descent.limit_total(projected, limit) <= 0.15


@pytest.mark.parametrize('gradient', ((-1e308, -1.0), (-1e308, -2e307)))
def test_overflow_projection_cannot_reverse_descent(gradient: tuple[float, float]) -> None:
    theta, raw = np.array([0.08, 0.07]), np.array(gradient)
    with np.errstate(over='ignore', invalid='ignore'):
        moved = theta - 10.0 * raw
        point = descent.project_to_limits(moved, np.array([0.025, 0.0]), np.array([0.10, 0.20]),
                                         (descent.DepthLimit(0, 1, 0.15),))
    assert float(raw @ (point - theta)) < 0.0, point
    if gradient == (-1e308, -1.0):
        assert point.tobytes() == np.array([0.10, 0.04999999999999999]).tobytes()


def _overflow_step_probe(gradient: tuple[float, float], extra: bool) -> None:
    import jax
    import jax.numpy as jnp
    from tests.engine.test_material_gradient import _aux

    raw = jnp.asarray([*gradient, 0.0] if extra else gradient)
    seen: list[np.ndarray] = []

    def evaluate(theta: jax.Array) -> tuple[tuple[jax.Array, descent.ObjectiveAux], jax.Array]:
        seen.append(np.asarray(theta))
        value = jnp.asarray(0.0 if len(seen) == 1 else 1.0)
        return (value, _aux(value)), raw

    base = _settings().descent
    settings = base.model_copy(update={'initial_step': 10.0, 'min_step': base.backtracked(10.0)})
    low, high = np.array([0.025, 0.0]), np.array([0.10, 0.20])
    theta = np.array([0.08, 0.07])
    if extra:
        low, high, theta = np.append(low, 0.001), np.append(high, 0.003), np.append(theta, 0.002)
    limit = descent.DepthLimit(0, 1, 0.15, (2,) if extra else ())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(descent, 'compiled_evaluator', lambda objective: evaluate)
        result = descent._descend(lambda point: (jnp.asarray(0.0), _aux(jnp.asarray(0.0))), theta,
                                 (low, high), settings, max_steps=1, stop_on_gradient=False, limits=(limit,))
    assert all(float(np.asarray(raw) @ (point - seen[0])) < 0.0 for point in seen[1:]), seen
    assert len(result.steps) == 1 and result.unestimable_trials == 0
    assert result.stop_reason == descent.STOP_STEP


@pytest.mark.parametrize('extra', (False, True))
@pytest.mark.parametrize('gradient', ((-1e308, -1.0), (-1e308, -2e307), (-2e307, -1e308)))
def test_overflow_uphill_trial_is_backtracked_before_evaluation(tmp_path: Path, gradient: tuple[float, float], extra: bool) -> None:
    import subprocess
    import sys
    from aosr.runtime import child_process_env, configure_jax
    from tests.engine._cpu_pins import forward_cpu_pins

    source = ('from tests.engine.test_material_gradient_max_depth import _overflow_step_probe; '
              f'_overflow_step_probe({gradient!r}, {extra!r})')
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms='cpu', enable_x64=True, env=env)
    env['TMPDIR'], env['PYTHONDONTWRITEBYTECODE'] = str(tmp_path), '1'
    env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(Path(__file__).resolve().parents[2])))
    done = subprocess.run([sys.executable, '-c', source], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


# ---- 搜尋厚度上界對齊深度放得下的最厚合法規格、150 mm 規格（#2162，Florian 2026-12-25） ----

POROUS_FAMILIES = ("glass_wool_48k", "glass_wool_24k", "glass_wool_96k")


def _capped_design(family: str, cap: float | None, settings: MaterialGradientSettings | None = None,
                   ) -> tuple[surface_design.SurfaceDesign, ...]:
    settings = _settings() if settings is None else settings
    preset = settings.family_by_id(family).template_preset
    return start_config.designs_for((preset,) * 6, settings, kept=_kept(), max_depths={} if cap is None else {"x0": cap})


def _reach(design: surface_design.SurfaceDesign) -> float:
    """連續下降實際走得到的最厚：把厚度推到盒外很遠、其他格放在下界，用產品的投影投回來。"""
    lower, upper = descent.design_bounds((design,))
    far = np.asarray([1.0, *lower[1:]], dtype=np.float64)
    return float(descent.project_to_limits(far, lower, upper, descent.depth_limits((design,)))[0])


@pytest.mark.parametrize("family", POROUS_FAMILIES)
@pytest.mark.parametrize(("cap", "thickest"), [(0.05, 0.05), (0.09, 0.05), (0.12, 0.10), (0.149, 0.10), (0.15, 0.15),
                                                (0.19, 0.15), (0.20, 0.20), (0.50, 0.20)])
def test_search_thickness_stops_at_the_thickest_spec_that_fits(family: str, cap: float, thickest: float) -> None:
    """抓搜尋走到買不到的厚度：上限 120 mm 時連續厚度停在 100 mm（不是 120），150 mm 時走得到 150 mm；三族一致。
    最厚那一格取規格後就是它自己、可行；總深上限照舊是個案那一個（空腔還用得到剩下的深度）。"""
    designs = _capped_design(family, cap)
    design = designs[2]
    assert design.upper[0] == thickest and _reach(design) == thickest
    assert design.legal_thicknesses_m == tuple(value for value in (0.05, 0.10, 0.15, 0.20) if value <= thickest)
    assert design.max_depth_m == cap and design.max_total_depth_m == min(cap, 0.30)
    snapped = descent.snap_to_specs(np.asarray([thickest, *design.lower[1:]], dtype=np.float64), (design,))
    assert snapped.theta[0] == thickest and descent.is_feasible(snapped.theta, (design,))
    assert designs[0].upper[0] == 0.20  # 沒有上限的面照舊走到最厚規格


@pytest.mark.parametrize("family", POROUS_FAMILIES)
def test_a_cap_below_every_spec_is_still_refused(family: str) -> None:
    """控制組：一個規格都放不下照舊點名拒收，不是把上界縮成空的。"""
    with pytest.raises(ValueError, match="x0 的深度上限 0.049 m 放不下家族"):
        _capped_design(family, 0.049)


def test_a_family_whose_own_cap_falls_between_specs_stops_at_a_spec_too() -> None:
    """抓只有個案上限對齊、材料自己的總深上限落在兩格規格之間時照樣走到買不到的厚度（上限 0.17 m 停在 0.15 m）。"""
    document = _settings().model_dump()
    document["family"][1]["max_total_depth_m"] = 0.17
    design = _capped_design("glass_wool_24k", None, MaterialGradientSettings.model_validate(document))[2]
    assert design.upper[0] == 0.15 and _reach(design) == 0.15


def test_a_start_thicker_than_the_thickest_fitting_spec_is_moved_to_that_spec() -> None:
    """抓上界縮了、起跑樣板（100 mm）落在盒外就開不了跑：上限 80 mm 以前收得下、現在也要收，起點投影到放得下的 50 mm。"""
    designs = start_config.designs_for(("glass_wool_48k_100mm",) * 6, _settings(), kept=_kept(), max_depths={"x0": 0.08})
    theta = descent.baseline_theta(designs)
    start = np.asarray(descent.descent_start(theta, descent.design_bounds(designs), descent.depth_limits(designs)))
    named = dict(zip(descent.design_names(designs), start.tolist(), strict=True))
    assert named["x0.layer1.thickness_m"] == pytest.approx(0.05) and named["floor.layer1.thickness_m"] == pytest.approx(0.10)


@pytest.mark.parametrize("cap", [None, 0.12, 0.08])
@pytest.mark.parametrize(("changes", "words"), [({"thicknesses_m": (0.05,)}, "layer1.thickness_m"),
                                               ({"cavity_range_m": (0.0, 0.05)}, "layer2.thickness_m")])
def test_a_start_the_family_never_allowed_is_refused_at_every_depth(cap: float | None, changes: dict[str, object], words: str) -> None:
    """抓深度變嚴反而放行：起跑樣板本來就超出這一族的規格（棉 100 mm、家族只賣 50；或空腔 100 mm、家族只到 50），
    沒有上限、上限 120、上限 80 都要拒收，不准上限一變嚴就悄悄投影成合法的。只有深度造成的才投影（上一題）。"""
    base = _settings()
    settings = base.model_copy(update={"family": (base.family[0].model_copy(update=changes), *base.family[1:])})
    preset = "glass_wool_48k_100mm" if "thicknesses_m" in changes else "glass_wool_48k_50mm_gap100"
    designs = start_config.designs_for((preset,) * 6, settings, kept=_kept(), max_depths={} if cap is None else {wall.wall_name(): cap for wall in Wall.all()})
    with pytest.raises(ValueError, match=words):
        descent.baseline_theta(designs)


def test_a_depth_cut_does_not_hide_a_cavity_the_family_never_allowed() -> None:
    """抓棉厚因深度投影時，把本來就超出家族的空腔也一起悄悄改掉：棉 100 mm 放不進 80 是深度的事，空腔 100 超出家族的 50 不是。"""
    base = _settings()
    settings = base.model_copy(update={"family": (base.family[0].model_copy(update={"cavity_range_m": (0.0, 0.05)}), *base.family[1:])})
    design = start_config.designs_for(("glass_wool_48k_50mm_gap100",) * 6, settings, kept=_kept(), max_depths={"x0": 0.08})[2]
    assert design.material is not None
    wool, air = design.material.layers
    thick = design.material.model_copy(update={"layers": (wool.model_copy(update={"thickness_m": 0.1}), air)})
    with pytest.raises(ValueError, match="layer2.thickness_m|layer1.thickness_m"):
        descent.baseline_theta((replace(design, material=thick),))


@pytest.mark.parametrize("target", ["glass_wool_24k", "glass_wool_96k"])
def test_a_swapped_in_family_stops_at_the_same_spec(target: str) -> None:
    """抓換樣板換進來的那一面沒對齊：上限 120 mm 時換成別的家族，上界一樣停在 100 mm。"""
    settings = _settings()
    designs = start_config.designs_for((PRESET,) * 6, settings, kept=_kept(), max_depths={"x0": 0.12})
    context = rounds.TemplateContext(settings, start_config.presets_table(), {w.wall_name(): m for w, m in _kept().items()},
                                     lambda designs: pytest.fail("不應求值"), max_depths={"x0": 0.12})
    swapped, _ = rounds.swap(designs, descent.baseline_theta(designs), "x0", target, context)
    assert swapped[2].family_id == target and swapped[2].upper[0] == 0.10 and _reach(swapped[2]) == 0.10


# ---- 另外指定往下走步數上限（#1073；原 test_material_gradient_max_steps） ----


START_WORDS = ("start", "--scheme", "s.json", "--input-version", "v", "--presets", ",".join(["none"] * len(Wall.all())),
            "--purpose", "p", "--root", "r")


def _shipped_settings() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def test_with_max_steps_changes_only_the_step_cap() -> None:
    """抓：套步數時順手動到別格、指紋沒跟著變，或套回原值也換了指紋。"""
    base = _shipped_settings()
    wanted = base.descent.max_steps + 7
    changed = with_max_steps(base, wanted)
    assert changed.model_dump() == base.model_dump() | {"descent": base.descent.model_dump() | {"max_steps": wanted}}
    assert changed.fingerprint != base.fingerprint and changed.full_fingerprint != base.full_fingerprint
    assert with_max_steps(base, base.descent.max_steps).fingerprint == base.fingerprint


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_with_max_steps_keeps_the_descent_checks(value: object) -> None:
    """抓：另外指定的步數繞過設定檔那一格的檢查（整數、至少 1）。"""
    with pytest.raises(ValidationError):
        with_max_steps(_shipped_settings(), cast(int, value))


def test_start_flag_takes_only_positive_integers() -> None:
    """抓：旗標沒接上 ``start``、預設不是「照設定檔」、或收了零、負數、小數。"""
    parser = cli._parser()
    assert parser.parse_args(START_WORDS).max_steps is None
    assert parser.parse_args([*START_WORDS, "--max-steps", "5"]).max_steps == 5
    for text in ("0", "-3", "1.5", "abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._max_steps(text)
