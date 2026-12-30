"""牆面材料梯度搜尋後半段（#561 庚二）：候選產生、連續段的總深度投影、拒收、單精度的邊角。

候選產生、總深度投影與拒收不必求值，父行程直接跑；審查 B1 的那個角在雙精度子行程（只叫公開入口）算，比對與判決在父行程。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.material_gradient import CandidateSettings, FamilySettings, MaterialGradientSettings
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.runtime import child_process_env, configure_jax
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
from aosr.gradient import descent as descent_rules
from aosr.gradient import surface_design
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._material_gradient_loop_probe import single_thickness_settings
from tests.engine.test_material_gradient import (
    DESCENT_CASE, _designs, _presets, _settings,
)


PROBE = Path(__file__).with_name("_material_gradient_loop_probe.py")
Record = dict[str, object]
SINGLE_THICKNESS: list[list[str | None]] = [["floor", "glass_wool_24k_50mm"], ["x0", "glass_wool_96k_50mm"],
                                            ["xL", "glass_wool_24k_50mm"], ["y0", "glass_wool_96k_50mm"],
                                            ["yL", None], ["ceiling", "glass_wool_24k_50mm"]]
# 審查 B1 的重現參數：一個厚度＋空腔，上界都是總深 D、空腔下界比厚度下界高，投 [1, −1] 會走到「空腔切到下界」那個角。
EDGE_TOP = 0.10300852633199976
EDGE_LOWER = (0.001, 0.037896731460315546)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Record:
    """雙精度子行程只算 B1 那個角一次。"""
    directory = tmp_path_factory.mktemp("material-gradient-loop")
    (directory / "problem.json").write_text(json.dumps(
        {"edge": {"top": EDGE_TOP.hex(), "lower": [value.hex() for value in EDGE_LOWER]}}), encoding="utf-8")
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["TMPDIR"], env["PYTHONDONTWRITEBYTECODE"] = str(directory), "1"
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    process = subprocess.run([sys.executable, str(PROBE), str(directory)], cwd=directory, env=env,
                             capture_output=True, text=True, timeout=300)
    assert process.returncode == 0, process.stdout + process.stderr
    return cast(Record, json.loads((directory / "output.json").read_text(encoding="utf-8")))


# ---- 候選的產生（不求值，父行程） ----

def _theta(designs: Sequence[surface_design.SurfaceDesign], values: dict[str, float]) -> NDArray[np.float64]:
    names = descent_rules.design_names(designs)
    assert sorted(values) == sorted(names)
    return np.asarray([values[name] for name in names], dtype=np.float64)


def _largest_cavity(top: float, thickness: float) -> float:
    """考卷自己找的「厚度＋空腔 ≤ 上限」最大空腔：從 top − thickness 往下一個一個浮點數退到放得下。"""
    room = np.float64(top) - np.float64(thickness)
    while np.float64(thickness) + room > np.float64(top):
        room = np.nextafter(room, -np.inf)
    return float(room)


def test_candidates_match_hand_calculation() -> None:
    """抓候選位移只算厚度不算空腔、預測變化漏了空腔分量、貼牆面不給候選、排序錯。

    two_rigid：地板 0.05＋0.08、x0 0.1＋上限內最大空腔、xL 0.05 貼牆、yL 24K；新三族皆可到 0.2。
    """
    designs = _designs(DESCENT_CASE)
    top = _settings().family[0].max_total_depth_m
    theta = _theta(designs, {"floor.layer1.thickness_m": 0.05, "floor.layer2.thickness_m": 0.08,
                             "x0.layer1.thickness_m": 0.1, "x0.layer2.thickness_m": _largest_cavity(top, 0.1),
                             "xL.layer1.thickness_m": 0.05, "yL.layer1.thickness_m": 0.05})
    gradient = np.asarray([-4.0, 2.0, 3.0, -1.0, -2.0, 7.0])
    floor_cavity = 0.08
    expected = [  # (代號, 新厚度, 新空腔, Δθ)
        ("floor:thicker", 0.1, floor_cavity, (0.1 - 0.05, floor_cavity - 0.08, 0.0, 0.0, 0.0, 0.0)),
        ("x0:thinner", 0.05, theta[3], (0.0, 0.0, 0.05 - 0.1, 0.0, 0.0, 0.0)),
        ("xL:thicker", 0.1, None, (0.0, 0.0, 0.0, 0.0, 0.1 - 0.05, 0.0)),
    ]
    predicted = {name: float(gradient @ np.asarray(delta)) for name, _, _, delta in expected}
    assert predicted["floor:thicker"] < predicted["x0:thinner"] < predicted["xL:thicker"]
    found = loop.candidates_from_gradient(theta, gradient, designs, _settings())
    assert [item.candidate_id for item in found] == ["floor:thicker", "x0:thinner", "xL:thicker"]
    for item, (name, thickness, cavity, delta) in zip(found, expected, strict=True):
        assert (item.thickness_m, item.cavity_m, item.delta) == (thickness, cavity, delta), name
        assert item.predicted_change == pytest.approx(predicted[name], rel=1e-15, abs=1e-15)
    jumped = loop.apply_candidate(theta, found[0], designs)
    assert jumped[0] == 0.1 and jumped[1] == floor_cavity and descent_rules.is_feasible(jumped, designs)
    two = loop.candidates_from_gradient(theta, gradient, designs, _with_candidates(max_per_round=2))
    assert [item.candidate_id for item in two] == ["floor:thicker", "x0:thinner"]


def _with_candidates(**changes: object) -> MaterialGradientSettings:
    base = _settings()
    return base.model_copy(update={"candidates": CandidateSettings.model_validate(
        {**base.candidates.model_dump(), **changes})})


def _three_thickness_settings(**family_changes: object) -> MaterialGradientSettings:
    """考卷自己組的 48K 家族：三個合法厚度 0.05／0.075／0.1。"""
    base = _settings()
    family = FamilySettings.model_validate({**base.family[0].model_dump(), "thicknesses_m": (0.05, 0.075, 0.1),
                                            **family_changes})
    return MaterialGradientSettings.model_validate({**base.model_dump(), "family": [
        family.model_dump(), *(item.model_dump() for item in base.family[1:])]})


def test_more_candidates_than_n_keeps_first_n_in_order() -> None:
    """抓沒有截到前 N 個、同分時排序不照「面序、再薄先厚後」：兩面都在中間厚度、各有往薄往厚，共四個候選；
    梯度為零時四個同分、取前三是 a 往薄、a 往厚、b 往薄；梯度不為零時照預測變化由小到大。"""
    settings = _three_thickness_settings()
    designs = surface_design.designs_from_presets(
        (("a", "glass_wool_48k_50mm_gap50"), ("b", "glass_wool_48k_50mm_gap50"), ("c", None)), settings, _presets())
    theta = _theta(designs, {"a.layer1.thickness_m": 0.075, "a.layer2.thickness_m": 0.02,
                             "b.layer1.thickness_m": 0.075, "b.layer2.thickness_m": 0.03})
    tied = loop.candidates_from_gradient(theta, np.zeros(4), designs, settings)
    assert [item.candidate_id for item in tied] == ["a:thinner", "a:thicker", "b:thinner"]
    every = loop.candidates_from_gradient(theta, np.asarray([1.0, 0.0, -3.0, 0.0]), designs,
                                          _three_thickness_settings().model_copy(update={"candidates": CandidateSettings(
                                              max_per_round=10, improvement_threshold=0.05, max_rounds=1,
                                              max_evaluations=10)}))
    hand = sorted(((float(np.asarray([1.0, 0.0, -3.0, 0.0]) @ np.asarray(item.delta)), item.candidate_id)
                   for item in every))
    assert [name for _, name in hand] == [item.candidate_id for item in every] == [
        "b:thicker", "a:thinner", "a:thicker", "b:thinner"]
    top_three = loop.candidates_from_gradient(theta, np.asarray([1.0, 0.0, -3.0, 0.0]), designs, settings)
    assert [item.candidate_id for item in top_three] == ["b:thicker", "a:thinner", "a:thicker"]


def test_jump_that_cannot_fit_total_depth_is_not_a_candidate() -> None:
    """抓空腔切到下界以下仍當候選：空腔下界 0.06、總深度 0.15，厚度 0.05 → 0.1 時空腔最多 0.05，放不下，不是候選；
    往薄那一邊（0.05 是最薄）也沒有，所以這一面一個候選都沒有。"""
    settings = _settings()
    family = FamilySettings.model_validate({**settings.family[0].model_dump(), "cavity_range_m": (0.06, 0.15),
                                           "initial_cavity_m": 0.06, "max_total_depth_m": 0.15})
    settings = MaterialGradientSettings.model_validate({**settings.model_dump(), "family": [
        family.model_dump(), *(item.model_dump() for item in settings.family[1:])]})
    designs = surface_design.designs_from_presets((("a", "glass_wool_48k_50mm_gap50"),), settings, _presets())
    theta = _theta(designs, {"a.layer1.thickness_m": 0.05, "a.layer2.thickness_m": 0.07})
    assert descent_rules.is_feasible(theta, designs)
    assert loop.candidates_from_gradient(theta, np.asarray([-100.0, -100.0]), designs, settings) == ()


def test_single_thickness_families_have_no_candidates() -> None:
    """抓單一厚度的面給候選：合成設定明給單厚度（正式三族現在皆可加厚），回空 tuple。"""
    settings = single_thickness_settings(_settings())
    designs = surface_design.designs_from_presets(tuple((str(a), b) for a, b in SINGLE_THICKNESS), settings,
                                                   _presets())
    theta = descent_rules.baseline_theta(designs)
    assert loop.candidates_from_gradient(theta, np.ones(theta.shape), designs, settings) == ()


# ---- 帳本 v2 ----


# ---- 接續 ----


def _never_called(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
    raise AssertionError("這裡不該求值")


# ---- 連續段的總深度投影（不求值，父行程） ----

def _brute_nearest(point: NDArray[np.float64], low: NDArray[np.float64], high: NDArray[np.float64],
                   top: float) -> float:
    """細格點暴力找多邊形（盒 ∩ t＋c ≤ top）裡離 point 最近的距離：盒內 801×801 格點加斜邊上 20001 點。"""
    t, c = np.meshgrid(np.linspace(low[0], high[0], 801), np.linspace(low[1], high[1], 801))
    inside = t + c <= top
    distances = np.hypot(t[inside] - point[0], c[inside] - point[1])
    edge_t = np.linspace(max(low[0], top - high[1]), min(high[0], top - low[1]), 20001)
    edge = np.hypot(edge_t - point[0], top - edge_t - point[1])
    return float(min(distances.min(), edge.min()))


@pytest.mark.parametrize("box", ("cavity_floor_zero", "cavity_floor_reachable"))
def test_total_depth_projection_is_exact_nearest_point(box: str) -> None:
    """抓投影只切空腔、只投斜邊不夾端點、或投到斜邊外：隨機點（盒內外、斜邊兩側、靠端點）投完要可行，
    距離不大於細格點暴力找的最近距離（相對差 1e-12 內），也不比它小超過格距（不是投到更近的不可行點）；
    盒投影違反總深度的點，投完要被產品貼邊判法認成貼斜邊（投影與判法同一份契約，#561 審查 B1）。
    第二個盒是審查者的參數：空腔下界夠高、斜邊端點落在空腔下界上，「空腔切到下界再回算厚度」那條路一定走到
    （[1, −1] 投到那個角：空腔恰等於下界）；第一個盒的空腔下界 0 到不了那條路（審查第 1 條）。"""
    if box == "cavity_floor_zero":
        low, high, top = np.asarray([0.05, 0.0]), np.asarray([0.1, 0.15]), 0.15
        extra = [np.asarray([0.2, 0.0]), np.asarray([0.12, 0.2]), np.asarray([0.0, 0.2]), np.asarray([0.09, 0.08])]
    else:
        low, high, top = np.asarray(EDGE_LOWER), np.asarray([EDGE_TOP, EDGE_TOP]), EDGE_TOP
        extra = [np.asarray([1.0, -1.0]), np.asarray([0.2, -0.05]), np.asarray([0.09, 0.03]), np.asarray([0.2, 0.2])]
    limit = descent_rules.DepthLimit(0, 1, top)
    rng = np.random.default_rng(561)
    points = [*rng.uniform([-0.05, -0.1], [0.25, 0.3], size=(60, 2)), *extra]
    spacing = float(np.hypot(*(high - low))) / 800
    corner_hits = 0
    for point in points:
        projected = descent_rules.project_to_limits(np.asarray(point), low, high, (limit,))
        assert np.all(low <= projected) and np.all(projected <= high) and projected[0] + projected[1] <= top
        ours = float(np.hypot(*(projected - point)))
        brute = _brute_nearest(np.asarray(point), low, high, top)
        assert ours <= brute * (1.0 + 1e-12) + 1e-15, (point, projected)
        assert brute - ours <= spacing, (point, projected)
        clipped = np.clip(point, low, high)
        if clipped[0] + clipped[1] > top:
            assert descent_rules.on_depth_edge(projected, limit), (point, projected)
            corner_hits += int(projected[1] == low[1])
    if box == "cavity_floor_reachable":
        corner = descent_rules.project_to_limits(np.asarray([1.0, -1.0]), low, high, (limit,))
        assert corner[1] == low[1] and descent_rules.on_depth_edge(corner, limit)
        assert corner_hits


def test_projected_corner_is_on_edge_and_linear_descent_stops(runs: Record) -> None:
    """抓投影端點跟貼邊判法不同一份契約（#561 審查 B1，用審查者的參數，雙精度子行程）：[1, −1] 投到「空腔切到
    下界」那個角，在那裡負梯度 [1, 1]／[2, 1] 都被斜邊與空腔下界擋住，投影梯度範數是 0；線性目標 −t−c 與 −2t−c
    從那裡下降，第一步就停在「梯度夠小」、0 步，不是原地不動記「步數到上限」。"""
    edge = cast(Record, runs["edge"])
    theta = np.asarray([float.fromhex(value) for value in cast(list[str], edge["theta"])])
    limit = descent_rules.DepthLimit(0, 1, EDGE_TOP)
    assert theta[1] == EDGE_LOWER[1] and theta[0] + theta[1] <= EDGE_TOP
    assert descent_rules.on_depth_edge(theta, limit)
    for name in ("flat", "linear"):
        result = cast(Record, edge[name])
        assert result["stop_reason"] == descent_rules.STOP_GRADIENT and result["steps"] == 0, (name, result)
        assert [float.fromhex(value) for value in cast(list[str], result["norms"])] == [0.0], name


def test_projection_leaves_feasible_points_and_single_variable_faces() -> None:
    """抓投影動到已可行的點或沒有空腔層的面不守上限：可行點逐位不動；沒有空腔層的面厚度夾到上限。"""
    low, high = np.asarray([0.05, 0.0, 0.05]), np.asarray([0.1, 0.15, 0.2])
    limits = (descent_rules.DepthLimit(0, 1, 0.15), descent_rules.DepthLimit(2, None, 0.15))
    feasible = np.asarray([0.07, 0.06, 0.12])
    assert descent_rules.project_to_limits(feasible, low, high, limits).tobytes() == feasible.tobytes()
    assert descent_rules.project_to_limits(np.asarray([0.07, 0.06, 0.18]), low, high, limits)[2] == 0.15


# ---- 拒收 ----

def test_rejections(tmp_path: Path) -> None:
    """抓不可行 θ 照樣產候選或開一輪、剩下預算是負的照收、起點跟帳本對不上照跑、設定缺候選節。"""
    settings, designs = _settings(), _designs(DESCENT_CASE)
    infeasible = _theta(designs, {"floor.layer1.thickness_m": 0.071, "floor.layer2.thickness_m": 0.05,
                                  "x0.layer1.thickness_m": 0.05, "x0.layer2.thickness_m": 0.05,
                                  "xL.layer1.thickness_m": 0.05, "yL.layer1.thickness_m": 0.05})
    with pytest.raises(ValueError, match="可行"):
        loop.candidates_from_gradient(infeasible, np.zeros(6), designs, settings)
    with pytest.raises(ValueError, match="可行"):
        loop.confirmation_round(_never_called, infeasible, designs, settings, budget_left=100)
    feasible = descent_rules.snap_to_specs(infeasible, designs).theta
    with pytest.raises(ValueError, match="非負"):
        loop.confirmation_round(_never_called, feasible, designs, settings, budget_left=-1)
    with pytest.raises(ValueError, match="梯度"):
        loop.candidates_from_gradient(feasible, np.zeros(5), designs, settings)
    missing = tmp_path / "missing.toml"
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    missing.write_text(text.replace("[candidates]", "[unused]"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_material_gradient_settings(missing)


@pytest.mark.parametrize("field, bad", (
    ("max_per_round", 0), ("max_per_round", 1.5), ("max_per_round", True), ("max_rounds", -1), ("max_rounds", "3"),
    ("max_evaluations", 0), ("improvement_threshold", 0.0), ("improvement_threshold", -0.1),
    ("improvement_threshold", 1),
))
def test_candidate_settings_reject_bad_values(field: str, bad: object) -> None:
    """抓候選數／輪數／求值上限收非正整數、門檻收非正或整數。"""
    with pytest.raises(ValueError):
        CandidateSettings.model_validate({**_settings().candidates.model_dump(), field: bad})


def test_settings_have_candidates_section() -> None:
    """抓 [candidates] 沒載進來或指紋沒跟著變：四個欄位都在、改一個值指紋就不同。"""
    settings = _settings()
    assert set(settings.candidates.model_dump()) == {"max_per_round", "improvement_threshold", "max_rounds",
                                                     "max_evaluations"}
    assert _with_candidates(max_rounds=settings.candidates.max_rounds + 1).fingerprint != settings.fingerprint


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_projection_accepts_a_corner_that_sits_exactly_on_the_depth_limit(dtype: type[np.floating]) -> None:
    """抓 5 cm 棉＋20 cm 空腔、總深上限 25 cm 這種剛好貼上限的角：開跑的可行判準（加法）收，投影卻用減法
    0.25 − 0.20 ＝ 0.04999999999999999 判成「跟盒界沒有交集」拋錯（#1224 審查）。投完要落在那個角、而且可行。"""
    low, high = np.asarray([0.05, 0.20], dtype=dtype), np.asarray([0.1, 0.25], dtype=dtype)
    limit = descent_rules.DepthLimit(0, 1, 0.25)
    top = dtype(0.25)
    assert low[0] + low[1] <= top  # 這個角本身可行（跟 is_feasible 同一條加法）
    projected = descent_rules.project_to_limits(np.asarray([0.1, 0.25], dtype=dtype), low, high, (limit,))
    assert projected.dtype == dtype and projected[0] == low[0] and projected[1] == low[1]
    assert projected[0] + projected[1] <= top


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_projection_keeps_the_thickness_floor_when_the_cavity_lands_on_its_floor(dtype: type[np.floating]) -> None:
    """抓棉厚下界 2.5 cm、空腔 22.5～25 cm、總深上限 25 cm，從 (3 cm, 23 cm) 投：空腔切到下界後厚度用減法回算
    0.25 − 0.225 ＝ 0.024999999999999994，掉出棉厚下界，起跑拋「θ 超出盒界」（#1224 補審再審）。投完要在盒界內而且可行。"""
    low, high = np.asarray([0.025, 0.225], dtype=dtype), np.asarray([0.1, 0.25], dtype=dtype)
    top = dtype(0.25)
    assert low[0] + low[1] <= top  # 這一組可行（跟 is_feasible 同一條加法）
    projected = descent_rules.project_to_limits(np.asarray([0.03, 0.23], dtype=dtype), low, high,
                                                  (descent_rules.DepthLimit(0, 1, 0.25),))
    assert projected.dtype == dtype and bool(np.all(projected >= low)) and bool(np.all(projected <= high))
    assert projected[0] + projected[1] <= top and projected[1] == low[1]


def _bounded_float_steps(monkeypatch: pytest.MonkeyPatch, dtype: type[np.floating]) -> None:
    """投影每一次求「加上另一格不超過上限的最大值」（``_largest_part``）時，逐格走浮點的步數（``np.nextafter``、
    ``np.spacing`` 每叫一次算一步）超過上限就拋 AssertionError：拿掉修補時這題是卡住不是紅，又沒設考卷逾時（#1489 再審）。
    上限不是新門檻，是從精度推出來的：往上補的步子是 2 的冪次、只減半不放大，種類不超過這個精度裡 2 的冪次的總數
    （指數範圍加尾數位數，``np.finfo``，精度資訊）；每種步長最多補一次、減半一次，所以取它的兩倍。
    逐格 nextafter（取下一個浮點數）從 0 往上走要天文數字那麼多步，一定先撞到上限。"""
    info = np.finfo(dtype)
    budget = 2 * (info.maxexp - info.minexp + info.nmant)
    steps = [0]

    def counted(function: Callable[..., np.floating]) -> Callable[..., np.floating]:
        def step(*args: object, **kwargs: object) -> np.floating:
            steps[0] += 1
            if steps[0] > budget:
                raise AssertionError(f"求最大值走了超過 {budget} 步還沒停")
            return function(*args, **kwargs)
        return step

    largest = descent_rules._largest_part

    def fresh(max_total: np.floating, other: np.floating) -> np.floating:
        steps[0] = 0
        return largest(max_total, other)

    monkeypatch.setattr(np, "nextafter", counted(np.nextafter))
    monkeypatch.setattr(np, "spacing", counted(np.spacing))
    monkeypatch.setattr(descent_rules, "_largest_part", fresh)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_projection_with_a_cavity_floor_equal_to_the_depth_limit_answers_at_once(dtype: type[np.floating],
                                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """抓空腔下界等於總深上限：求厚度上端時從 0 逐格往上走 nextafter，走不完（#1224 補審再審）。棉厚下界大於 0
    是真的沒有交集，要立刻拒收；棉厚下界是 0 時角就在 (0, 上限)，要立刻交出可行點。步數直接斷言有上限（#1489 再審）。"""
    _bounded_float_steps(monkeypatch, dtype)
    high = np.asarray([0.1, 0.25], dtype=dtype)
    limit = descent_rules.DepthLimit(0, 1, 0.25)
    with pytest.raises(ValueError, match="沒有交集"):
        descent_rules.project_to_limits(np.asarray([0.05, 0.25], dtype=dtype), np.asarray([0.025, 0.25], dtype=dtype),
                                          high, (limit,))
    low = np.asarray([0.0, 0.25], dtype=dtype)
    projected = descent_rules.project_to_limits(np.asarray([0.05, 0.25], dtype=dtype), low, high, (limit,))
    assert bool(np.all(projected >= low)) and projected[0] + projected[1] <= dtype(0.25)


def test_projection_accepts_a_pinned_cavity_whose_subtraction_rounds_up() -> None:
    """抓空腔上下界都是 7.5 cm（範圍把空腔定死）、總深上限 22.5 cm、棉厚 5～30 cm：厚度下端用減法 0.225 − 0.075
    ＝ 0.15000000000000002，比上端 0.15 多一格，把可行的 (0.15, 0.075) 判成沒有交集（#1224 補審再審）。"""
    low, high = np.asarray([0.05, 0.075]), np.asarray([0.3, 0.075])
    projected = descent_rules.project_to_limits(np.asarray([0.3, 0.2]), low, high, (descent_rules.DepthLimit(0, 1, 0.225),))
    assert bool(np.all(projected >= low)) and bool(np.all(projected <= high)) and projected[0] + projected[1] <= 0.225


def _sqrt_aux(value: jax.Array) -> GradientObjectiveArrays:
    return GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)


def test_line_search_does_not_accept_a_trial_with_an_infinite_gradient() -> None:
    """抓 #1468 第三步 3b 11：試探點的分數有限、也比起點好，但那一點的導數是非有限值（sqrt(|x|) 在 0），線搜尋只看分數就收下，
    把非有限的梯度帶進帳本，寫列時整場才失敗。修後那種試探當不可估、照樣回溯：每一列的投影梯度範數都有限，帳本列寫得出來。"""
    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        value = jnp.sqrt(jnp.abs(theta[0]))
        return value, _sqrt_aux(value)

    settings = _settings().descent.model_copy(update={"initial_step": 2.0, "max_steps": 1})
    result = descent_rules.projected_descent(objective, np.asarray([1.0]), (np.asarray([-1.0]), np.asarray([2.0])),
                                               settings, limits=())
    norms = [step.gradient_norm for step in result.steps]
    assert all(np.isfinite(norm) for norm in norms), norms
    assert len(ledger.descent_rows(result, "descent", 0)) == len(result.steps)


def test_confirmation_start_with_a_non_finite_gradient_stops_as_unestimable() -> None:
    """抓 #1468 第三步 3b agy N4：候選確認起點的分數有限、梯度非有限，只查分數就把梯度交給候選產生、拋一般的 ValueError，
    工人把整場判成失敗。修後比照下降起點，拋 Unestimable（停在不可估、保留已寫的列）。"""
    designs = _designs(DESCENT_CASE)
    top = _settings().family[0].max_total_depth_m
    theta = _theta(designs, {"floor.layer1.thickness_m": 0.05, "floor.layer2.thickness_m": 0.08,
                             "x0.layer1.thickness_m": 0.1, "x0.layer2.thickness_m": _largest_cavity(top, 0.1),
                             "xL.layer1.thickness_m": 0.05, "yL.layer1.thickness_m": 0.05})

    def objective(values: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        value = jnp.sqrt(jnp.abs(values[0] - values[0]))  # 值恆為 0（有限），導數是 0 × 無限大＝NaN
        return value, _sqrt_aux(value)

    with pytest.raises(ValueError) as caught:
        loop.confirmation_round(objective, theta, designs, _settings(), budget_left=1_000_000)
    assert type(caught.value) is descent_rules.Unestimable, repr(caught.value)
