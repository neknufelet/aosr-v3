"""六乙 6-25：聲道匹配硬底線經六類組裝仍要淘汰。"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import material_gradient as search
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import report, run
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient.material_gradient import ChainObjective, DescentResult
from aosr.gradient.six_category_chain import SixCategoryChainAux
from aosr.gui.gradient_follow import template_tries
from aosr.gui.gradient_progress import live_progress
from aosr.physics.crossover_jax import CheckedBands
from aosr.scoring import six_category_jax as six
from aosr.scoring.timbre_cost_jax import cost_arrays
from tests.engine import _material_gradient_loop_probe as loop_probe
from tests.engine import _material_gradient_templates_probe as templates_probe
from tests.engine import _six_category_jax_cases as cases
from tests.engine.test_material_gradient_mount import _project
from tests.engine.test_material_gradient_templates import KEPT, START


def test_r6b_25_matching_floor_flags_six_category_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    # 只替換三路接合的輸出，給一個周圍座位左聲道 +6 dB；量測、代價、六類合分都走真入口。
    # 超線另立旗標、CPU 排名淘汰；代價與合分照算，起點超線的搜尋才開得了跑、有梯度往外走。
    with jax.enable_x64():
        scheme = cases.scheme_case("whole")
        constants = cases.constants(scheme)
        energies = jnp.ones((*constants.direct_distances_m.shape, len(constants.frequencies_hz)))
        energies = energies.at[0, 1, :].set(10.0 ** (6.0 / 10.0))
        measured = cost_arrays(constants.timbre(), energies, jnp.asarray(constants.direct_distances_m))
        assert np.any(np.asarray(measured.matching_components)[1] > 0.0)
        def stitched(weights: object, fem: jax.Array, geometric: jax.Array) -> CheckedBands:
            return CheckedBands(energies, jnp.zeros_like(energies, dtype=jnp.bool_))
        monkeypatch.setattr(six, "stitched_energy_arrays", stitched)
        result = six.six_category_costs(constants, *cases.array_inputs(scheme, constants))
        assert bool(result.matching_floor_breached)
        assert bool(result.matching_valid), (result.matching_cost, result.product_total)
        assert np.isfinite(float(result.product_total)) and np.isfinite(float(result.objective_total))


def test_r6b_25_scene_within_matching_floor_has_no_flag() -> None:
    with jax.enable_x64():
        scheme = cases.scheme_case("whole")
        constants = cases.constants(scheme)
        result = six.six_category_costs(constants, *cases.array_inputs(scheme, constants))
        assert not bool(result.matching_floor_breached)
        assert np.isfinite(float(result.product_total))


def test_r6b_matching_switch_changes_objective_fingerprint(tmp_path: Path) -> None:
    import hashlib
    from aosr.gradient.material_gradient_ledger import (
        DEVICE_DEPENDENT_FIELDS, FINGERPRINT_SKIPPED_FIELDS, objective_fingerprint,
    )
    from aosr.scoring._six_category_constants import PLAN_ONLY_FIELDS

    with jax.enable_x64():
        constants = cases.constants(cases.scheme_case("whole"))
    digest = hashlib.sha256()
    for name, value in zip(constants._fields, constants, strict=True):
        if name == "matching_enabled" or name in FINGERPRINT_SKIPPED_FIELDS:
            continue
        array = np.asarray(value)
        if name in PLAN_ONLY_FIELDS and array.size == 0:
            continue
        values = b"" if name in DEVICE_DEPENDENT_FIELDS else np.ascontiguousarray(array).tobytes()
        for part in (name.encode("utf-8"), str(array.dtype).encode("ascii"),
                     ",".join(str(size) for size in array.shape).encode("ascii"), values):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    legacy = digest.hexdigest()
    current = objective_fingerprint(constants)
    enabled = constants.matching_enabled.copy()
    enabled[-1] = ~enabled[-1]
    switched = objective_fingerprint(constants._replace(matching_enabled=enabled))
    assert legacy != current and current != switched
    evidence = {"legacy_without_switch": legacy, "current_with_switch": current,
                "direct_time_switch_toggled": switched, "matching_enabled": constants.matching_enabled.tolist()}
    (tmp_path / "objective-fingerprint-effect.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


def test_r6b_enabled_time_measurement_survives_zero_weight() -> None:
    from aosr.scoring.timbre_cost_jax import cost_constants
    from tests.engine._timbre_cost_jax_cases import PURPOSE, TARGETS, curves

    with jax.enable_x64():
        data = curves()
        constants = cost_constants(data.frequencies, data.receivers, data.group,
            quality_targets_path=TARGETS, purpose=PURPOSE, sound_speed_m_s=data.sound_speed)
        energies = jnp.ones_like(jnp.asarray(data.energies))
        distances = jnp.ones_like(jnp.asarray(data.distances)).at[0].add(data.sound_speed)
        disabled = cost_arrays(constants, energies, distances)
        enabled = constants.matching_enabled.copy()
        enabled[-1] = True
        weights = constants.matching_weights.copy()
        weights[-1] = 0.0
        measured = cost_arrays(constants._replace(matching_enabled=enabled, matching_weights=weights), energies, distances)
        assert np.all(np.asarray(disabled.matching_components)[:, -1] == 0.0)
        assert np.all(np.asarray(measured.matching_components)[:, -1] > 0.0)
        assert float(measured.category_costs[2]) == 0.0


def _floor_objective(edge: float) -> ChainObjective:
    """(θ−3)² 的合成目標：θ 超過 edge 就帶聲道匹配超線旗標；分數本身越靠近 3 越好。"""
    from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
    from tests.engine._six_search_helpers import six_aux

    def objective(theta: jax.Array) -> tuple[jax.Array, SixCategoryChainAux]:
        value = jnp.sum((theta - 3.0) ** 2)
        low = GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)
        aux = six_aux(value, low)
        flagged = aux.categories._replace(matching_floor_breached=jnp.any(theta > edge))
        return value, aux._replace(categories=flagged)
    return objective


def _descend_floor(start: float, edge: float) -> DescentResult:
    from aosr.config.material_gradient import DescentSettings
    from aosr.gradient import material_gradient as search

    settings = DescentSettings(max_steps=40, initial_step=0.25, backtrack_ratio=0.5, armijo_constant=1e-4,
                               gradient_norm_stop=1e-9, min_step=1e-6, warm_start=False)
    bounds = (np.asarray([-10.0]), np.asarray([10.0]))
    return search.projected_descent(_floor_objective(edge), np.asarray([start]), bounds, settings, limits=())


def test_r6b_25_descent_never_moves_into_matching_floor_breach() -> None:
    # 沒超線的起點：分數最好的 θ=3 在超線那一側，終點不能是超線方案（改前會走到 3＝紅）。
    with jax.enable_x64():
        result = _descend_floor(0.0, 1.0)
    assert 0.5 < float(result.theta[0]) <= 1.0  # 有往好的方向走，只是停在線內


def test_r6b_25_breached_start_still_descends() -> None:
    # 起點本來就超線：照舊只比分數，搜尋開得了跑、往好的方向走（不因超線卡死在起點）。
    with jax.enable_x64():
        result = _descend_floor(6.0, 1.0)
    assert len(result.steps) > 1
    assert abs(float(result.theta[0]) - 3.0) < abs(6.0 - 3.0)


# ---- #1795：取規格、換厚度、換樣板三處都不准從沒超線換進超線 ----

_FLAG, _BASE_FLAG = "matching_floor_breached", "baseline_floor_breached"
_FACES = tuple((face, "glass_wool_24k_50mm" if face == "d" else "glass_wool_48k_50mm_gap50") for face in "abcd")
_Breach = Callable[[jax.Array], jax.Array]


def _flagged(objective: ChainObjective, breach: _Breach) -> ChainObjective:
    """合成目標的分數一格不動，只照 θ 決定超線旗標。"""
    def wrapped(theta: jax.Array) -> tuple[jax.Array, SixCategoryChainAux]:
        value, aux = cast(Callable[[jax.Array], tuple[jax.Array, SixCategoryChainAux]], objective)(theta)
        return value, aux._replace(categories=aux.categories._replace(matching_floor_breached=breach(theta)))
    return wrapped


def _always(theta: jax.Array) -> jax.Array:
    return jnp.asarray(True)


def _never(theta: jax.Array) -> jax.Array:
    return jnp.asarray(False)


def _d_thick(theta: jax.Array) -> jax.Array:
    """分數最好的那個候選（d 加厚，改善 1.0）會超線；次好的 c 加厚（改善 0.75）不會。"""
    return theta[6] > 0.075


def _wide_cavity_or_d_thick(theta: jax.Array) -> jax.Array:
    """起點空腔 5 公分本來就超線、重調第一步（到 4.6 公分）就走出來；d 加厚那一個重調完仍超線。

    線從 4.5 改放 4.8 公分：#2176 起那一步的改善不到 0.005 分，重調就停在 4.6，走不到 4.5。"""
    return (theta[1] > 0.048) | (theta[6] > 0.075)


def _thickness_run(path: Path, breach: _Breach, **limits: float) -> tuple[ledger.MaterialGradientHeader, tuple[ledger.MaterialGradientRow, ...]]:
    """四面合成房跑換厚度整場，回帳本；接續（截在第一輪的半途）要重算出同一本。"""
    settings = loop_probe._settings(load_material_gradient_settings(config_path("material_gradient.toml")), limits)
    designs = search.designs_from_presets(_FACES, settings, load_construction_presets(config_path("construction_presets.toml")))
    header = loop_probe.synthetic_header(designs, settings)
    objective = _flagged(loop_probe.synthetic_objective(designs, [0]), breach)
    start = loop_probe._start_ledger(path, header, designs, objective, search.baseline_theta(designs))
    loop.run_rounds(objective, start, designs, settings, path, header)
    rows = ledger.read_ledger(path)[1]
    keep = next(index for index, row in enumerate(rows) if row.phase == "candidate_retune") + 1
    cut = loop_probe._cut_copy(path, path.with_suffix(".cut.jsonl"), keep)
    loop.resume_rounds(objective, designs, settings, cut, header)
    assert _without_seconds(cut) == _without_seconds(path)
    return header, rows


def _without_seconds(path: Path) -> list[dict[str, object]]:
    return [{key: value for key, value in json.loads(line).items() if key != "seconds"}
            for line in path.read_text(encoding="utf-8").splitlines()]


def _first_decision(rows: Sequence[ledger.MaterialGradientRow]) -> ledger.RoundDecision:
    return next(row.decision for row in rows if row.decision is not None)


def test_1795_thickness_round_takes_the_next_best_clean_candidate(tmp_path: Path) -> None:
    # 改前每一輪都收分數最好的 d 加厚＝終點超線（紅）；改後用次好、沒超線的，一路到停都不超線，帳本看得出為什麼。
    with jax.enable_x64():
        _, rows = _thickness_run(tmp_path / "ledger.jsonl", _d_thick)
    first = _first_decision(rows)
    assert first.accepted == "c:thicker"
    assert {item.candidate: getattr(item, _FLAG) for item in first.outcomes} == {
        "d:thicker": True, "c:thicker": False, "b:thicker": False}
    assert getattr(first, _BASE_FLAG) is False
    assert rows[-1].theta()[6] == 0.05 and getattr(rows[-1], _FLAG) is False
    text = "\n".join(report._round_lines(rows, True))
    refused = [line for line in text.splitlines() if "候選 d:thicker" in line]
    assert refused and all("左右聲道差超過硬底線，不接受" in line for line in refused)
    assert "左右聲道差" not in next(line for line in text.splitlines() if "候選 c:thicker" in line)


@pytest.mark.parametrize("breach,threshold,accepted", [
    (_d_thick, 0.8, None), (_always, 0.05, "d:thicker"), (_never, 0.05, "d:thicker"),
    (_wide_cavity_or_d_thick, 0.05, "c:thicker")],
    ids=["next_best_below_threshold", "already_breached", "never_breached", "retuned_out_of_breach"])
def test_1795_thickness_round_reads_the_retuned_position(
        breach: _Breach, threshold: float, accepted: str | None, tmp_path: Path) -> None:
    with jax.enable_x64():
        _, rows = _thickness_run(tmp_path / "ledger.jsonl", breach, max_rounds=1, improvement_threshold=threshold)
    decision = _first_decision(rows)
    assert decision.accepted == accepted
    assert [item.improvement for item in decision.outcomes] == pytest.approx([1.0, 0.75, 0.5])
    assert decision.threshold == threshold  # 門檻沒有為了挑次好的而放寬


def test_1795_old_ledger_reads_back_and_says_the_flag_is_missing(tmp_path: Path) -> None:
    # 舊帳本沒有旗標：照舊規則讀得回，報告明講沒記、不冒充沒超線；有記又缺、或記的跟列對不上就拒收。
    path = tmp_path / "ledger.jsonl"
    with jax.enable_x64():
        header, rows = _thickness_run(path, _d_thick, max_rounds=1)
        old = tmp_path / "old.jsonl"
        _thickness_run(old, _never, max_rounds=1)
    documents = [json.loads(line) for line in old.read_text(encoding="utf-8").splitlines()]
    _strip_flags(documents)
    _dump(old, documents)
    old_rows = ledger.read_ledger(old)[1]
    assert all(getattr(row, _FLAG) is None for row in old_rows) and _first_decision(old_rows).accepted == "d:thicker"
    assert "沒有記左右聲道差" in "\n".join(report.matching_floor_lines(old_rows[-1]))
    for damage in ("flag", "drop"):
        broken = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if damage == "flag":
            broken[-1]["decision"]["outcomes"][0][_FLAG] = False
        else:
            broken[-2].pop(_FLAG)
        _dump(tmp_path / f"{damage}.jsonl", broken)
        with pytest.raises(ValueError):
            ledger.read_ledger(tmp_path / f"{damage}.jsonl")
    assert header.ledger_version == ledger.LEDGER_VERSION


def _strip_flags(documents: list[dict[str, object]]) -> None:
    for row in documents[1:]:
        row.pop(_FLAG, None)
        decision = cast(dict[str, object], row.get("decision") or {})
        decision.pop(_BASE_FLAG, None)
        for outcome in cast(list[dict[str, object]], decision.get("outcomes", [])):
            outcome.pop(_FLAG, None)


def _dump(path: Path, documents: Sequence[object]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in documents), encoding="utf-8")


def _snapping_problem() -> run.GradientProblem:
    """連續下降停在線內、取到合法厚度 10 公分就超線的四面合成房。"""
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    designs = search.designs_from_presets(_FACES, settings, load_construction_presets(config_path("construction_presets.toml")))
    objective = _flagged(loop_probe.synthetic_objective(designs, [0]), lambda theta: theta[6] > 0.0995)
    return cast(run.GradientProblem, SimpleNamespace(designs=designs, settings=settings, objective=objective,
                                                     header=loop_probe.synthetic_header(designs, settings)))


def test_1795_snapping_into_a_breach_is_recorded_and_said(tmp_path: Path) -> None:
    # 連續下降停在線內（厚度不到 9.95 公分），取到合法厚度 10 公分就超線：帳本與報告都要看得出來。
    path = tmp_path / "ledger.jsonl"
    with jax.enable_x64():
        problem = _snapping_problem()
        ledger.write_ledger(path, problem.header, ())
        run._pre_loop(problem, path, None)
    rows = ledger.read_ledger(path)[1]
    descent = [row for row in rows if row.phase == "descent"]
    snapped = next(row for row in rows if row.phase == "snap")
    assert 0.075 < descent[-1].theta()[6] <= 0.0995 and snapped.theta()[6] == 0.1
    assert getattr(descent[-1], _FLAG) is False and getattr(snapped, _FLAG) is True
    said = "\n".join(report._pre_loop_lines(rows))
    assert "取規格之後左右聲道差超過硬底線" in said


_SWAPS = {"floor": ("none",), "ceiling": ("glass_wool_48k", "none"), "x0": ("glass_wool_48k", "glass_wool_24k"),
          **{face: ("glass_wool_48k",) for face in ("xL", "y0", "yL")}}


def _template_case(breached: Callable[[rounds.Surfaces, jax.Array], jax.Array], threshold: float,
                   x0: tuple[str, ...] = _SWAPS["x0"]) -> templates_probe._Case:
    """六面合成房只准 x0 換 24K（改善 1.0）與天花板不貼（改善 0.6）；旗標照配置與 θ 給。``x0`` 是那一面另外准用的家族。"""
    case = templates_probe._Case(
        load_material_gradient_settings(config_path("material_gradient.toml")),
        load_construction_presets(config_path("construction_presets.toml")),
        {"kept": KEPT, "offsets": {"x0->glass_wool_24k": -1.0, "ceiling->none": -0.6}, "surfaces": START},
        {"candidates": {"improvement_threshold": threshold}})
    plain, made = case.context.objective_for, dict[rounds.Surfaces, ChainObjective]()

    def factory(designs: tuple[search.SurfaceDesign, ...]) -> ChainObjective:
        surfaces = rounds.surfaces_of(designs)
        if surfaces not in made:
            made[surfaces] = _flagged(plain(designs), lambda theta: breached(surfaces, theta))
        return made[surfaces]

    case.header = templates.TemplateHeader.model_validate({**case.header.model_dump(), "allowed_targets": {**_SWAPS, "x0": x0}})
    case.context = case.context._replace(objective_for=factory, allowed=case.header.allowed_targets)
    case.start = templates_probe.start_point(case.context, case.surfaces)
    return case


def _x0_swapped(surfaces: rounds.Surfaces, theta: jax.Array) -> jax.Array:
    return jnp.asarray(dict(surfaces)["x0"] == "glass_wool_24k_50mm")


def _x0_swapped_or_wide_cavity(surfaces: rounds.Surfaces, theta: jax.Array) -> jax.Array:
    """起點（天花板那一面的空腔 5 公分）本來就超線，重調後走出來；x0 換 24K 的重調完仍超線。"""
    return _x0_swapped(surfaces, theta) | ((dict(surfaces)["ceiling"] is not None) & (theta[1] > 0.045))


def test_1795_template_round_takes_the_next_best_clean_candidate(tmp_path: Path) -> None:
    # 改前收分數最好的 x0 換 24K＝超線（紅）；改後先收天花板不貼，下一輪 x0 仍不收、停下，接續重算同一個決定。
    with jax.enable_x64():
        case = _template_case(_x0_swapped, 0.05)
        path = tmp_path / "templates.jsonl"
        case.run(path)
        rows = templates.read_template_ledger(path)[1]
        keep = next(index for index, row in enumerate(rows) if row.phase == "candidate_retune") + 1
        cut = templates_probe._cut_copy(path, tmp_path / "cut.jsonl", keep)
        case.resume(cut)
    assert _without_seconds(cut) == _without_seconds(path)
    decisions = [row.decision for row in rows if row.decision is not None]
    assert [item.accepted for item in decisions] == ["ceiling->none", None]
    assert {item.candidate: getattr(item, _FLAG) for item in decisions[0].outcomes} == {
        "x0->glass_wool_24k": True, "ceiling->none": False}
    assert dict(rows[-1].surfaces)["x0"] == "glass_wool_48k_50mm_gap50" and getattr(rows[-1], _FLAG) is False
    lines = report._template_round_lines(rows, True)
    assert all("左右聲道差超過硬底線，不接受" in line for line in lines if line.startswith("  x0->glass_wool_24k"))
    documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    documents[-1]["decision"]["outcomes"][0][_FLAG] = False
    _dump(cut, documents)
    with pytest.raises(ValueError):
        templates.read_template_ledger(cut)


@pytest.mark.parametrize("breached,threshold,accepted", [
    (_x0_swapped, 0.8, None), (lambda surfaces, theta: jnp.asarray(True), 0.05, "x0->glass_wool_24k"),
    (lambda surfaces, theta: jnp.asarray(False), 0.05, "x0->glass_wool_24k"),
    (_x0_swapped_or_wide_cavity, 0.05, "ceiling->none")],
    ids=["next_best_below_threshold", "already_breached", "never_breached", "retuned_out_of_breach"])
def test_1795_template_round_reads_the_retuned_position(
        breached: Callable[[rounds.Surfaces, jax.Array], jax.Array], threshold: float, accepted: str | None) -> None:
    with jax.enable_x64():
        case = _template_case(breached, threshold)
        designs = rounds.designs_for_surfaces(case.surfaces, case.context)
        theta = np.asarray([float.fromhex(value) for value in case.start.theta_hex])
        point = rounds.TemplatePoint(designs, theta, case.start.value, case.start.screening_total, case.start.components)
        result = rounds.template_round(case.context.objective_for(designs), point, case.context, budget_left=10**6)
    assert (result.accepted.quick.candidate_id if result.accepted is not None else None) == accepted
    assert [item.quick.candidate_id for item in result.retuned][:2] == ["x0->glass_wool_24k", "ceiling->none"]


# ---- #2146：同一點記了兩列的，讀回時分數與超線旗標要一樣 ----

_SCORES = ("value", "screening_total", "components")
type _Documents = list[dict[str, object]]


def _reads(kind: str, path: Path) -> Sequence[ledger.MaterialGradientRow | templates.TemplateRow]:
    return ledger.read_ledger(path)[1] if kind == "thickness" else templates.read_template_ledger(path)[1]


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """程式自己寫的兩本帳：換厚度的前段（下降、取規格、重調）與換樣板整段（x0 的 24K、96K 都進快速評分，θ 一樣、配置不同）。"""
    folder = tmp_path_factory.mktemp("same-point")
    paths = {"thickness": folder / "ledger.jsonl", "template": folder / "templates.jsonl"}
    with jax.enable_x64():
        problem = _snapping_problem()
        ledger.write_ledger(paths["thickness"], problem.header, ())
        run._pre_loop(problem, paths["thickness"], None)
        _template_case(_unless_x0_96k, 0.05, x0=("glass_wool_48k", "glass_wool_24k", "glass_wool_96k")).run(paths["template"])
    return paths


def _unless_x0_96k(surfaces: rounds.Surfaces, theta: jax.Array) -> jax.Array:
    """只有 x0 換 96K 沒超線：起點本來就超線，只比分數，拿掉旗標之後接受的候選不變（舊帳本讀得回）。"""
    return jnp.asarray(dict(surfaces)["x0"] != "glass_wool_96k_50mm")


def _last_bits_off(objective: ChainObjective) -> ChainObjective:
    """分數每一格都差最後幾位（比例 2⁻⁴⁰）：顯卡換一個行程重算同一點就是這樣，同一個行程裡才逐位相同。"""
    def wrapped(theta: jax.Array) -> tuple[jax.Array, SixCategoryChainAux]:
        output = cast(Callable[[jax.Array], tuple[jax.Array, SixCategoryChainAux]], objective)(theta)
        return cast(tuple[jax.Array, SixCategoryChainAux], jax.tree.map(
            lambda leaf: leaf * (1.0 + 2.0 ** -40) if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf, output))
    return wrapped


def _documents(path: Path) -> _Documents:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _twice(kind: str, documents: _Documents) -> tuple[int, int]:
    """同一點記的兩列（全帳本第幾列）：取規格列與重調首列；換樣板帳本沒有取規格，是快速評分列與那個候選的重調首列。"""
    rows = documents[1:]
    later = next(index for index, row in enumerate(rows) if row["phase"] == ("retune" if kind == "thickness" else "candidate_retune"))
    first = later - 1 if kind == "thickness" else next(
        index for index, row in enumerate(rows) if row["phase"] == "quick_score" and row["candidate"] == rows[later]["candidate"])
    assert rows[first]["phase"] in ("snap", "quick_score")
    assert all(rows[first].get(key) == rows[later].get(key) for key in ("theta_hex", "surfaces", "variable_names", _FLAG, *_SCORES))
    return first, later


@pytest.mark.parametrize("damage", ["flag", "score", "old_ledger_score"])
@pytest.mark.parametrize("kind", ["thickness", "template"])
def test_2146_two_rows_of_the_same_point_must_agree(kind: str, damage: str, written: dict[str, Path], tmp_path: Path) -> None:
    """只改其中一列：旗標翻面，或三格分數換成下一步那一列的（自己算得通，單看一列看不出來）。都要拒收、講是哪兩列。
    沒有旗標的舊帳本只核分數。"""
    documents = _documents(written[kind])
    first, later = _twice(kind, documents)
    if damage == "old_ledger_score":
        _strip_flags(documents)
    if damage == "flag":
        documents[first + 1][_FLAG] = not documents[first + 1][_FLAG]
    else:
        changed, following = documents[later + 1], documents[later + 2]
        assert following["phase"] == changed["phase"] and following["value"] != changed["value"]
        changed.update({key: following[key] for key in _SCORES})
    _dump(tmp_path / "changed.jsonl", documents)
    with pytest.raises(ValueError, match=f"第 {first} 列與第 {later} 列是同一點"):
        _reads(kind, tmp_path / "changed.jsonl")


@pytest.mark.parametrize("kind", ["thickness", "template"])
def test_2146_neighbours_at_another_point_or_setup_may_differ(kind: str, written: dict[str, Path], tmp_path: Path) -> None:
    """對照：相鄰兩列的點不同（取規格換了厚度）、或 θ 一樣但配置不同（x0 換 24K 與換 96K），分數與旗標本來就可以不同；
    有旗標、拿掉旗標都讀得回，檔案一個位元組都不動。"""
    path = written[kind]
    before = path.read_bytes()
    rows = _reads(kind, path)
    neighbours = [(one, two) for one, two in zip(rows, rows[1:]) if one.value != two.value and getattr(one, _FLAG) != getattr(two, _FLAG)]
    if kind == "thickness":
        assert any((one.phase, two.phase) == ("descent", "snap") and one.theta_hex != two.theta_hex for one, two in neighbours)
    else:
        assert any(one.theta_hex == two.theta_hex and (one.candidate, two.candidate) == ("x0->glass_wool_24k", "x0->glass_wool_96k")
                   for one, two in neighbours)
    assert path.read_bytes() == before
    documents = _documents(path)
    _strip_flags(documents)
    _dump(tmp_path / "old.jsonl", documents)
    assert [row.model_copy(update={_FLAG: None, "decision": None}) for row in rows] == [
        row.model_copy(update={"decision": None}) for row in _reads(kind, tmp_path / "old.jsonl")]


def test_2146_a_search_resumed_with_other_last_bits_still_reads_back(tmp_path: Path) -> None:
    """對照：停在一輪的決定之後、換一個行程接續，下一輪基準重調首列跟上一輪決定列是同一點，分數卻差最後幾位。
    這是程式自己寫的帳本，接續要跑得完、讀得回；兩本都是。"""
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    designs = search.designs_from_presets(_FACES, settings, load_construction_presets(config_path("construction_presets.toml")))
    header, path, second = loop_probe.synthetic_header(designs, settings), tmp_path / "ledger.jsonl", tmp_path / "templates.jsonl"
    with jax.enable_x64():
        objective = loop_probe.synthetic_objective(designs, [0])
        start = loop_probe._start_ledger(path, header, designs, objective, search.baseline_theta(designs))
        loop.run_rounds(objective, start, designs, settings, path, header)
        cut = loop_probe._cut_copy(path, tmp_path / "cut.jsonl", _first_decided(ledger.read_ledger(path)[1]))
        loop.resume_rounds(_last_bits_off(objective), designs, settings, cut, header)
        case = _template_case(_x0_swapped, 0.05)
        case.run(second)
        other = templates_probe._cut_copy(second, tmp_path / "cut-templates.jsonl",
                                          _first_decided(templates.read_template_ledger(second)[1]))
        plain = case.context.objective_for
        case.context = case.context._replace(objective_for=lambda designs: _last_bits_off(plain(designs)))
        case.resume(other)
    for rows in (ledger.read_ledger(cut)[1], templates.read_template_ledger(other)[1]):
        decided = rows[_first_decided(rows) - 1]
        again = next(row for row in rows if row.phase == "baseline_retune" and row.round == 1)
        assert again.theta_hex == decided.theta_hex and again.value != decided.value
        assert again.value == pytest.approx(decided.value, rel=1e-11)


def _first_decided(rows: Sequence[ledger.MaterialGradientRow | templates.TemplateRow]) -> int:
    """第一輪決定列（含）為止有幾列。"""
    return next(index for index, row in enumerate(rows) if row.decision is not None) + 1


# ---- #1795 審查：過了門檻、只因超線被擋下時，停止原因照原句，後面多接一句講有幾個 ----

_BLOCKED = "（另有 1 個改善夠、但左右聲道會超線，沒接受）"
_STOPS = [(_d_thick, 0.8, True), (_never, 5.0, False), (_d_thick, 5.0, False)]
_STOP_IDS = ["next_best_below_threshold", "clean_none_over_threshold", "breaching_none_over_threshold"]


def _finished_status(rows: Sequence[ledger.MaterialGradientRow]) -> run.GradientStatus:
    """跑完那一刻的狀態檔：進度照工作行程那一支從帳本算（停止原因存的是封閉集合裡的原字）。"""
    evaluations, done, value, reason = run.ledger_progress(rows)
    return run.GradientStatus(state="finished", started_at="2026-12-24T00:00:00+00:00", updated_at="2026-12-24T00:01:00+00:00",
                              evaluations=evaluations, rounds_done=done, last_value=value, stop_reason=reason, pid=1)


@pytest.mark.parametrize("breach,threshold,blocked", _STOPS, ids=_STOP_IDS)
def test_1795_thickness_stop_says_the_same_thing_in_the_report_and_on_the_page(
        breach: _Breach, threshold: float, blocked: bool, tmp_path: Path) -> None:
    """換厚度：報告的每輪決定、全場停止原因與網頁進度講同一句；都是原句；沒有候選過門檻時不接（舊帳本沒有旗標也是）。
    帳本與狀態檔存的字不變。全被擋下的那種帳沒有舊版：沒有旗標時舊規則一定會收，拿掉旗標讀帳本就拒收。"""
    path = tmp_path / run.LEDGER_FILE
    with jax.enable_x64():
        _, rows = _thickness_run(path, breach, improvement_threshold=threshold)
    assert rows[-1].stop_reason == search.LOOP_STOP_NO_IMPROVEMENT and rows[-1].decision is not None
    status = _finished_status(rows)
    run.write_json_atomic(tmp_path / run.PROJECT_FILE, _project())
    run.write_json_atomic(tmp_path / run.STATUS_FILE, status)

    def said() -> tuple[str, object]:
        return report.render_report(tmp_path), live_progress(tmp_path, status.model_dump(mode="json"))["stop_reason"]

    note = _BLOCKED if blocked else ""
    text, shown = said()
    assert shown == search.LOOP_STOP_NO_IMPROVEMENT + note
    said_lines = [line for line in text.splitlines() if search.LOOP_STOP_NO_IMPROVEMENT in line]
    assert said_lines == [f"  決定：沒有接受；停止原因「{search.LOOP_STOP_NO_IMPROVEMENT}」{note}", f"停止原因：{shown}"]
    # #2176：有單步改善早停的那一場，整份報告講明門檻與「不是異常」，只講一次。
    assert text.splitlines().count("單步改善早停：重調某一步的改善不超過 0.005 分就停在那一步，不是異常") == 1
    documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    _strip_flags(documents)
    _dump(path, documents)
    if blocked:
        with pytest.raises(ValueError, match="接受的候選必須是"):
            ledger.read_ledger(path)
        return
    text, shown = said()
    assert shown == search.LOOP_STOP_NO_IMPROVEMENT and f"\n停止原因：{shown}\n" in text and _BLOCKED not in text


@pytest.mark.parametrize("breached,threshold,blocked", [
    (_x0_swapped, 0.8, True), (_x0_swapped, 5.0, False)], ids=["next_best_below_threshold", "none_over_threshold"])
def test_1795_template_stop_says_the_same_thing_in_the_report_and_on_the_page(
        breached: Callable[[rounds.Surfaces, jax.Array], jax.Array], threshold: float, blocked: bool, tmp_path: Path) -> None:
    """換樣板：報告的決定那一行與網頁「換樣板試過什麼」講同一句；原句照舊；沒有候選過門檻時不接（舊帳本沒有旗標也是）。
    帳本存的字不變；全被擋下的那種帳拿掉旗標就拒收，同換厚度。"""
    path = tmp_path / run.TEMPLATES_FILE
    case = _template_case(breached, threshold)
    with jax.enable_x64():
        case.run(path)
    # 報告核兩本帳是不是同一次搜尋的（#2142）：這一場只跑換樣板，補一份主帳本的檔、標頭記它的摘要。
    main = loop_probe.synthetic_header(rounds.designs_for_surfaces(case.surfaces, case.context), case.settings)
    (tmp_path / run.LEDGER_FILE).write_text("{}\n", encoding="utf-8")
    head, *body = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    _dump(path, [{**head, "base_ledger_sha256": run.file_sha256(tmp_path / run.LEDGER_FILE)}, *body])
    rows = templates.read_template_ledger(path)[1]
    assert rows[-1].stop_reason == rounds.TEMPLATE_STOP_NO_IMPROVEMENT
    note = _BLOCKED if blocked else ""
    assert template_tries(tmp_path, {})[-1]["stop_reason"] == rounds.TEMPLATE_STOP_NO_IMPROVEMENT + note
    # 換樣板整節印出來的字：每輪決定與最後一行總結，凡是講停止原因的都要接同一句。
    decided, closing = [line for line in report._template_lines(tmp_path, main)[0] if rounds.TEMPLATE_STOP_NO_IMPROVEMENT in line]
    assert decided.endswith(f"；停止原因「{rounds.TEMPLATE_STOP_NO_IMPROVEMENT}」{note}")
    assert closing == f"  換樣板停止原因：{rounds.TEMPLATE_STOP_NO_IMPROVEMENT}{note}"
    documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    _strip_flags(documents)
    _dump(path, documents)
    if blocked:
        with pytest.raises(ValueError, match="接受的候選必須是"):
            templates.read_template_ledger(path)
        return
    assert template_tries(tmp_path, {})[-1]["stop_reason"] == rounds.TEMPLATE_STOP_NO_IMPROVEMENT
    text = "\n".join(report._template_lines(tmp_path, main)[0])
    assert f"換樣板停止原因：{rounds.TEMPLATE_STOP_NO_IMPROVEMENT}" in text and "改善夠" not in text


def test_1795_breached_end_point_is_said_as_the_surrogates_verdict() -> None:
    """最後那一點超線：搜尋的旗標是替身判的，終點還要用完整模型再判一次；不准先講正式評分會淘汰。"""
    row = cast(ledger.MaterialGradientRow, SimpleNamespace(matching_floor_breached=True))
    clean = cast(ledger.MaterialGradientRow, SimpleNamespace(matching_floor_breached=False))
    (over,), (under,) = report.matching_floor_lines(row), report.matching_floor_lines(clean)
    assert "正式評分會淘汰" not in over and "搜尋用的替身判的，終點還要用完整模型再判一次" in over
    assert over == under.replace("沒有超過", "超過")
