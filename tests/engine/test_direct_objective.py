"""直解外部聲壓 → 六類總分與梯度的唯一轉接點（B2）：純合成輸入、CPU 雙精度，不跑求解器、不碰替身。

聲壓由固定係數 ``c[F,K]`` 的手寫非線性式產生（含虛部、逐頻逐點都不同），導數另寫解析式；評分用公開小房的正式常數。
總梯度的答案一律是「從 θ 重新產生聲壓與四路阻抗、只求值」的獨立中央差分，不從被測的反傳倒推。
顯卡單精度對 CPU 雙精度的 0.001、換家族同形狀在真顯卡上的編譯次數，待本機 RTX 3060 補驗；這裡只驗 CPU 的編譯次數。
"""
from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.reporting.scheme import Scheme
from aosr.scoring import _six_category_build
from aosr.scoring.six_category_jax import SixCategoryArrays, SixCategoryConstants, six_category_costs
from tests.engine import _six_category_jax_cases as cases

if TYPE_CHECKING:
    from aosr.gradient import direct_objective as direct

SOURCE = Path(__file__).resolve().parents[2] / "src"
RECEIVERS = ("main", "front", "back", "left", "right", "up", "down")
COEFFICIENTS = ("wool/a", "wool/b", "cloth/a")
PARAMETERS = ("thickness", "cavity", "flow", "mass")
THETA = np.asarray([.11, -.07, .05, .13])
STEP = 1e-5
GRADIENT_RELATIVE = 1e-5  # 派工單與 design.md 5.2 的六類梯度差分尺；只在這支考卷用，不是新登記的門檻。
IMPEDANCE_REL, IMPEDANCE_ABS = 5e-12, 2e-10  # 換寫阻抗的既有尺（同 test_transfer_matrix_reference），不是新登記的門檻。


@dataclass(frozen=True)
class Sweep:
    """合成的求解結果：欄位照 ``SweepResult`` 契約那幾格。"""

    frequencies_hz: tuple[float, ...]
    sources: tuple[str, ...]
    receivers: tuple[str, ...]
    coefficient_keys: tuple[str, ...]
    pressure: NDArray[np.complex128]
    dp_dc: NDArray[np.complex128] | None
    model_id: str = "room-1"
    model_digest: str = "digest-1"
    version: str = "SweepResult.v1"


class ValueOnlySweep(NamedTuple):
    """只求值的求解結果；真的去讀導數就炸。"""

    frequencies_hz: tuple[float, ...]
    sources: tuple[str, ...]
    receivers: tuple[str, ...]
    coefficient_keys: tuple[str, ...]
    pressure: NDArray[np.complex128]
    model_id: str = "room-1"
    model_digest: str = "digest-1"
    version: str = "SweepResult.v1"

    @property
    def dp_dc(self) -> NDArray[np.complex128] | None:
        raise AssertionError("只求值不准讀導數")


class Case(NamedTuple):
    constants: SixCategoryConstants
    base: tuple[NDArray[np.complex128], ...]
    mask: NDArray[np.bool_]
    objective: direct.DirectObjective
    reference: Callable[..., SixCategoryArrays]  # (散射, 四路阻抗…, 聲壓[聲源,座位,頻率], 逐頻遮罩)：直接呼叫既有六類組裝


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


@pytest.fixture(scope="module")
def case() -> Case:
    from aosr.gradient import direct_objective

    # 評分公式與輸入都是正式的；只把頻軸換成較疏的那一條、晚期聲場每面切 2×2（正式 6×6），單次評分才是毫秒級。
    # 這間房的交接頻率封頂，晚期權重不隨阻抗變（那一段的偏導是評分刻意不給的），總分的差分才是反傳的正確答案。
    with jax.enable_x64(), patch.object(_six_category_build, "ART_N_PER_WALL_DEFAULT", 2):
        whole = cases.scheme_case("whole")
        scheme = Scheme.model_validate(whole.model_copy(
            update={"scene": whole.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})}).model_dump())
        assert tuple(point.receiver_id for point in scheme.receiver_set.points) == RECEIVERS
        constants = cases.constants(scheme)
        *arrays, mask = cases.array_inputs(scheme, constants)
        objective = direct_objective.DirectObjective(constants, receivers=RECEIVERS)
        # 答案那一份只跑幾次：編譯器少最佳化，省的是考卷時間，算式與雙精度不變。
        reference = jax.jit(lambda rows, *inputs: six_category_costs(constants._replace(scattering_by_patch=rows), *inputs)).lower(
            constants.scattering_by_patch, *arrays, np.repeat(np.asarray(mask)[:, None], constants.union_frequencies_hz.size, axis=1),
        ).compile(compiler_options={"xla_llvm_disable_expensive_passes": True})
        return Case(constants, tuple(np.asarray(x) for x in arrays), np.asarray(mask), objective, reference)


# ---- 合成鏈：θ → 係數 → 聲壓；θ → 四路阻抗 ----

def coefficient_map(frequencies: int) -> NDArray[np.complex128]:
    """``∂c/∂θ``：（頻率、係數、參數）四個軸長都不同，每格都含虛部。"""
    f, k, p = np.meshgrid(np.arange(frequencies), np.arange(len(COEFFICIENTS)), np.arange(len(PARAMETERS)), indexing="ij")
    return np.asarray(.3*np.cos(.17*f+1.1*k+.7*p) + 1j*.2*np.sin(.11*f-.6*k+1.3*p), dtype=np.complex128)


def coefficients(theta: NDArray[np.float64], frequencies: int) -> NDArray[np.complex128]:
    k = np.arange(len(COEFFICIENTS))
    return (.4+.1*k) - 1j*(.2+.05*k) + coefficient_map(frequencies)@theta


def pressure_and_derivative(c: NDArray[np.complex128], base: NDArray[np.complex128]) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """``p[F,S,R] = p0·(1 + Σ_k w·c_k + v·c_k²)``：對 c 複可微，導數用手寫解析式。"""
    frequencies, speakers, receivers = base.shape
    f, s, r, k = np.meshgrid(np.arange(frequencies), np.arange(speakers), np.arange(receivers), np.arange(c.shape[1]), indexing="ij")
    w = .06*np.cos(.23*f+.9*s-.4*r+k) + 1j*.05*np.sin(.19*f-.5*s+.8*r+.6*k)
    v = .03*np.sin(.07*f+s+.3*r-k) - 1j*.02*np.cos(.13*f+.2*s-r+k)
    values = base*(1.+np.sum(w*c[:, None, None, :]+v*c[:, None, None, :]**2, axis=-1))
    return values, base[..., None]*(w+2.*v*c[:, None, None, :])


def route_directions(base: Sequence[NDArray[np.complex128]]) -> tuple[NDArray[np.complex128], ...]:
    """``∂Z/∂θ``：四路各自的方向，最後一軸是參數。"""
    result = []
    for index, z in enumerate(base):
        phase = np.arange(z.size).reshape(z.shape)
        result.append(np.stack([z*(.5*np.cos(.013*phase+index+p)+1j*.4*np.sin(.017*phase-p)) for p in range(len(PARAMETERS))], axis=-1))
    return tuple(result)


def by_frequency(case: Case) -> NDArray[np.bool_]:
    """每片一個的遮罩攤成「片 × 聯集頻率」。"""
    return np.repeat(case.mask[:, None], case.constants.union_frequencies_hz.size, axis=1)


def fem_axes(pressure: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """考卷自己的反向換軸（聲源、座位、頻率 → 頻率、聲源、座位），不借產品那一支。"""
    return np.asarray(np.einsum("srf->fsr", pressure), dtype=np.complex128)


def sweep_at(case: Case, theta: NDArray[np.float64] = THETA, *, derivative: bool = True) -> Sweep:
    axis = tuple(case.constants.fem_frequencies_hz.tolist())
    values, slope = pressure_and_derivative(coefficients(theta, len(axis)), fem_axes(case.base[4]))
    return Sweep(axis, tuple(str(x) for x in case.constants.source_ids), RECEIVERS, COEFFICIENTS, values, slope if derivative else None)


def material_at(case: Case, theta: NDArray[np.float64] = THETA) -> direct.MaterialState:
    from aosr.gradient.direct_objective import FourRoutes, MaterialState

    routes = FourRoutes(*(z+d@theta for z, d in zip(case.base[:4], route_directions(case.base[:4]), strict=True)))
    return MaterialState(tuple(str(x) for x in case.constants.patch_ids), routes, case.constants.scattering_by_patch, case.mask)


def mapping_at(case: Case) -> direct.ParameterMap:
    from aosr.gradient.direct_objective import FourRoutes, ParameterMap, dense_pullback

    axis = tuple(case.constants.fem_frequencies_hz.tolist())
    return ParameterMap(axis, COEFFICIENTS, PARAMETERS, coefficient_map(len(axis)),
                        dense_pullback(FourRoutes(*route_directions(case.base[:4]))))


def total_at(case: Case, pressure_theta: NDArray[np.float64], material_theta: NDArray[np.float64]) -> float:
    score = case.objective.evaluate(sweep_at(case, pressure_theta, derivative=False), material_at(case, material_theta), need_derivative=False)
    return score.objective_total


def chunk(sweep: Sweep, rows: slice) -> Sweep:
    return replace(sweep, frequencies_hz=sweep.frequencies_hz[rows], pressure=sweep.pressure[rows],
                   dp_dc=None if sweep.dp_dc is None else sweep.dp_dc[rows])


# ---- 分層：靜態語法樹，不載入產品 ----

def _file(module: str) -> Path | None:
    path = SOURCE.joinpath(*module.split("."))
    return next((p for p in (path/"__init__.py", path.with_suffix(".py")) if p.is_file()), None)


@cache
def _imports(module: str) -> frozenset[str]:
    """這支檔（含函式內、只給型別用的）拿到的本專案模組，連同父套件。"""
    path = _file(module)
    assert path is not None, f"缺少 {module}"
    found = {module.rpartition(".")[0]} if "." in module else set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
            stem = ".".join([*package[:len(package)-node.level+1], *([node.module] if node.module else [])]) if node.level else str(node.module)
            found |= {stem, *(f"{stem}.{alias.name}" for alias in node.names)}
    return frozenset(name for name in found if name.split(".")[0] == "aosr" and _file(name) is not None)


def _closure(module: str, *, stop: frozenset[str] = frozenset()) -> set[str]:
    seen, waiting = {module}, [module]
    while waiting:
        fresh = _imports(waiting.pop()) - seen - stop
        seen |= fresh
        waiting.extend(fresh)
    return seen


def test_scoring_no_longer_reaches_back_into_the_search() -> None:
    """抓：3.1 評分回頭拿 3.2 找法（``material_gradient``），直接或隔一層都算。

    舊鏈還綁著整檔要退役的面片合併 ``patch_merge``，那支自己拿找法；它跟替身一起退，這裡只准剩那一條，直解不走舊鏈。"""
    search = "aosr.gradient.material_gradient"
    for name in ("six_category_chain", "six_category_gpu", "impedance_angles"):
        assert search not in _imports(f"aosr.gradient.{name}"), name
        assert search not in _closure(f"aosr.gradient.{name}", stop=frozenset({"aosr.gradient.patch_merge"})), name
    for name in ("six_category_gpu", "impedance_angles"):
        assert search not in _closure(f"aosr.gradient.{name}"), name


def test_single_precision_wrapper_and_impedances_do_not_know_the_reduced_model() -> None:
    """抓：顯卡包裝與四路阻抗又要求降階常數、裝置檔或報表。"""
    for name in ("six_category_gpu", "impedance_angles"):
        reached = _closure(f"aosr.gradient.{name}")
        assert not {m for m in reached if m.startswith("aosr.reporting") or "surrogate" in m}, name
        assert {m for m in reached if ".fem_reduced" in m} <= {"aosr.physics.fem_reduced_boundary"}, name
        assert "aosr.gradient.gpu" not in reached and "aosr.gradient.six_category_chain" not in reached, name


def test_direct_objective_closure_is_pure_scoring() -> None:
    """抓：轉接點通到舊替身、報表、找法、工作或求解器。

    ``fem_reduced_boundary`` 是共用面片鍵的混合檔，由既有 ``src/aosr/scoring/_six_category_build.py`` 帶進來（K1 改接 ``geometry.patch_keys``
    之後就沒有）；只准經那一支，不准這條線自己接。"""
    reached = _closure("aosr.gradient.direct_objective")
    assert {m for m in reached if m.startswith("aosr.gradient.")} <= {"aosr.gradient.direct_objective", "aosr.gradient.six_category_gpu"}
    assert not {m for m in reached if m.startswith(("aosr.reporting", "aosr.search", "aosr.gui")) or "surrogate" in m}
    assert not reached & {"aosr.physics.direct_api", "aosr.physics.fem_slabs", "aosr.physics.fem_adjoint", "aosr.physics.gpu_factor"}
    old = {m for m in reached if ".fem_reduced" in m}
    assert old <= {"aosr.physics.fem_reduced_boundary"}
    assert {m for m in reached if old & _imports(m)} <= {"aosr.scoring._six_category_build"}


def test_wrapper_runs_without_any_solver_constants(case: Case) -> None:
    """抓：六類單精度包裝離開降階常數就建不起來。只考接線，核心用一支小算式，不重編整份六類。"""
    from aosr.gradient.six_category_gpu import SixCategoryChainAux, SixCategorySinglePrecisionObjective

    def kernel(theta: jax.Array, solver: tuple[()], scoring: SixCategoryConstants) -> tuple[jax.Array, SixCategoryChainAux]:
        assert solver == () and theta.dtype == jnp.float32
        total = jnp.sum(jnp.asarray(scoring.category_weights))*theta[0].astype(jnp.float64)**2
        return total, SixCategoryChainAux(SixCategoryArrays(*(total,)*len(SixCategoryArrays._fields)), total, total)
    single = SixCategorySinglePrecisionObjective(kernel, (), case.constants)
    (value, aux), gradient = single.evaluate(jnp.full(1, .5))
    weight = float(np.sum(case.constants.category_weights))
    assert single.constants == () and value.dtype == gradient.dtype == jnp.float64
    assert float(value) == float(aux.product_total) == pytest.approx(.25*weight, rel=1e-15)
    assert float(gradient[0]) == pytest.approx(weight, rel=1e-6)


# ---- 值 ----

def test_value_is_the_existing_six_category_score_on_the_turned_axes(case: Case) -> None:
    """抓：聲壓換錯軸、降精度、分項或總分漏接。答案直接呼叫既有六類組裝。"""
    sweep, material = sweep_at(case), material_at(case)
    assert len({*sweep.pressure.shape, len(COEFFICIENTS), len(PARAMETERS)}) == 5
    assert np.abs(sweep.pressure.imag).max() > 0
    expected = case.reference(case.constants.scattering_by_patch, *material.routes, np.einsum("fsr->srf", sweep.pressure), by_frequency(case))
    score = case.objective.evaluate(sweep, material, need_derivative=False)
    assert score.estimable and score.partials is None
    np.testing.assert_allclose(np.asarray(score.aux.categories[:6]), np.asarray(expected[:6]), rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(score.aux.categories.low_frequency_axes), np.asarray(expected.low_frequency_axes), rtol=1e-12, atol=0)
    assert score.objective_total == pytest.approx(float(expected.objective_total), rel=1e-12)
    assert score.product_total == float(score.aux.product_total) and score.objective_total == float(score.aux.objective_total)
    assert bool(score.aux.categories.matching_floor_breached) == bool(expected.matching_floor_breached)


def test_value_only_neither_reads_nor_runs_derivatives(case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓：只求值還去讀 ``dp_dc``、或照跑反傳那一份再丟掉。"""
    def refuse(*args: object) -> None:
        raise AssertionError("只求值不准跑反傳")
    monkeypatch.setattr(case.objective, "_gradient", refuse)
    full, before = sweep_at(case), case.objective.trace_counts["gradient"]
    lean = ValueOnlySweep(full.frequencies_hz, full.sources, full.receivers, full.coefficient_keys, full.pressure)
    score = case.objective.evaluate(lean, material_at(case), need_derivative=False)
    assert score.estimable and score.partials is None
    assert case.objective.trace_counts["gradient"] == before
    with pytest.raises(ValueError, match="沒有導數"):
        case.objective.evaluate(replace(full, dp_dc=None), material_at(case), need_derivative=True)


def test_changing_family_with_the_same_shapes_does_not_retrace(case: Case) -> None:
    """抓：阻抗、散射或實測遮罩被關進編譯閉包，換材料家族就重編。"""
    first = case.objective.evaluate(sweep_at(case), material_at(case), need_derivative=True)
    before = case.objective.trace_counts
    other = material_at(case, -THETA)
    split = by_frequency(case)
    split[0, : split.shape[1]//2] = False
    rows = np.repeat(np.linspace(.1, .5, len(case.constants.scattering_by_patch))[:, None], len(case.constants.frequencies_hz), axis=1)
    second = case.objective.evaluate(sweep_at(case), replace(other, scattering=rows, constant_material=split), need_derivative=True)
    assert case.objective.trace_counts == before
    assert second.objective_total != first.objective_total


def test_measured_mask_and_scattering_reach_the_score(case: Case) -> None:
    """抓：遮罩或散射收了卻沒用（照常數裡的舊值評分）。答案直接呼叫既有六類組裝。"""
    material = material_at(case)
    split = by_frequency(case)
    split[1, ::2] = False
    scattering = np.linspace(.05, .6, len(case.constants.scattering_by_patch))
    baseline = case.objective.evaluate(sweep_at(case), material, need_derivative=False).objective_total
    for changed in (replace(material, constant_material=split), replace(material, scattering=scattering)):
        expected = case.reference(changed.scattering, *material.routes, np.einsum("fsr->srf", sweep_at(case).pressure),
                                  split if changed.constant_material is split else by_frequency(case))
        found = case.objective.evaluate(sweep_at(case), changed, need_derivative=False).objective_total
        assert found == pytest.approx(float(expected.objective_total), rel=1e-12)
        assert found != baseline


# ---- 梯度 ----

def test_synthetic_pressure_derivative_matches_its_own_difference(case: Case) -> None:
    """先驗考卷自己的導數答案，免得錯的題目替錯的程式背書。"""
    base = fem_axes(case.base[4])
    c = coefficients(THETA, base.shape[0])
    _, slope = pressure_and_derivative(c, base)
    for k in range(c.shape[1]):
        shift = np.zeros_like(c)
        shift[:, k] = 1e-6*(1+1j)
        central = (pressure_and_derivative(c+shift, base)[0]-pressure_and_derivative(c-shift, base)[0])/(2e-6*(1+1j))
        np.testing.assert_allclose(central, slope[..., k], rtol=1e-7)


def test_total_gradient_is_direct_impedance_plus_pressure_chain(case: Case) -> None:
    """抓：漏直達阻抗項、漏聲壓連鎖項、錯共軛、導數換錯軸。兩項各沿一個方向、合計逐參數，都對自己的獨立中央差分。"""
    score = case.objective.evaluate(sweep_at(case), material_at(case), need_derivative=True)
    assert score.partials is not None
    found = score.partials.gradient(mapping_at(case))
    direction = np.asarray([1., -.6, .8, .5])
    for name, actual, plus, minus in (
            ("直達阻抗", found.direct_impedance, (THETA, THETA+STEP*direction), (THETA, THETA-STEP*direction)),
            ("聲壓連鎖", found.pressure_chain, (THETA+STEP*direction, THETA), (THETA-STEP*direction, THETA))):
        expected = (total_at(case, *plus)-total_at(case, *minus))/(2*STEP)
        assert abs(expected) > 1e-3, name
        assert abs(float(actual@direction)-expected) <= GRADIENT_RELATIVE*abs(expected), (name, actual@direction, expected)
    central = np.asarray([(total_at(case, THETA+step, THETA+step)-total_at(case, THETA-step, THETA-step))/(2*STEP)
                          for step in STEP*np.eye(len(PARAMETERS))])
    assert np.max(np.abs(found.total-central)/np.abs(central)) <= GRADIENT_RELATIVE, (found.total, central)
    np.testing.assert_array_equal(found.total, found.direct_impedance+found.pressure_chain)
    assert found.names == PARAMETERS


def test_wrong_conjugate_or_dropped_term_would_be_caught(case: Case) -> None:
    """反例：導數取了共軛、少一項或係數位置錯開，跟正確梯度的差遠大於差分尺，上一題一定紅。"""
    sweep, mapping = sweep_at(case), mapping_at(case)
    right = case.objective.evaluate(sweep, material_at(case), need_derivative=True)
    assert sweep.dp_dc is not None and right.partials is not None
    good = right.partials.gradient(mapping)
    conjugated = case.objective.evaluate(replace(sweep, dp_dc=sweep.dp_dc.conj()), material_at(case), need_derivative=True)
    assert conjugated.partials is not None
    for wrong in (conjugated.partials.gradient(mapping).total, good.pressure_chain, good.direct_impedance,
                  right.partials.gradient(replace(mapping, dc_dtheta=mapping.dc_dtheta[:, ::-1])).total):
        assert np.linalg.norm(wrong-good.total) > 100*GRADIENT_RELATIVE*np.linalg.norm(good.total)


def test_left_and_right_slopes_come_from_two_maps_of_one_evaluation(case: Case) -> None:
    """折點左右兩側只換位置映射，不重新評分；聲壓那一項照映射線性變。"""
    score = case.objective.evaluate(sweep_at(case), material_at(case), need_derivative=True)
    assert score.partials is not None
    before = case.objective.trace_counts
    right = mapping_at(case)
    left = replace(right, dc_dtheta=2.*right.dc_dtheta)
    a, b = score.partials.gradient(left), score.partials.gradient(right)
    np.testing.assert_allclose(a.pressure_chain, 2.*b.pressure_chain, rtol=1e-13)
    np.testing.assert_array_equal(a.direct_impedance, b.direct_impedance)
    assert case.objective.trace_counts == before


def test_chunks_reassemble_bit_for_bit(case: Case) -> None:
    """抓：拿分塊分數平均、照到達順序接頻率。分塊亂序到，值與梯度仍逐位相同。"""
    sweep, material, mapping = sweep_at(case), material_at(case), mapping_at(case)
    whole = case.objective.evaluate(sweep, material, need_derivative=True)
    parts = [chunk(sweep, rows) for rows in (slice(20, None), slice(0, 7), slice(7, 20))]
    split = case.objective.evaluate(parts, material, need_derivative=True)
    assert whole.partials is not None and split.partials is not None
    for a, b in zip(jax.tree.leaves(whole.aux), jax.tree.leaves(split.aux), strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert whole.partials.d_coefficient.tobytes() == split.partials.d_coefficient.tobytes()
    assert whole.partials.gradient(mapping).total.tobytes() == split.partials.gradient(mapping).total.tobytes()


def test_interleaved_chunks_keep_their_keys(case: Case) -> None:
    sweep, material = sweep_at(case), material_at(case)
    whole = case.objective.evaluate(sweep, material, need_derivative=True)
    split = case.objective.evaluate([chunk(sweep, slice(1, None, 2)), chunk(sweep, slice(0, None, 2))], material, need_derivative=True)
    assert whole.partials is not None and split.partials is not None
    assert whole.objective_total == split.objective_total
    assert whole.partials.d_coefficient.tobytes() == split.partials.d_coefficient.tobytes()


def test_state_without_coefficients_or_parameters_still_scores(case: Case) -> None:
    """整間保留原牆：沒有係數、沒有參數，照樣有分數與空的梯度。"""
    sweep = sweep_at(case)
    bare = replace(sweep, coefficient_keys=(), dp_dc=np.empty((*sweep.pressure.shape, 0), dtype=np.complex128))
    score = case.objective.evaluate(bare, material_at(case), need_derivative=True)
    assert score.partials is not None and score.partials.d_coefficient.shape == (len(sweep.frequencies_hz), 0)
    axis = sweep.frequencies_hz
    only_walls = replace(mapping_at(case), coefficient_keys=(), dc_dtheta=np.empty((len(axis), 0, len(PARAMETERS)), dtype=np.complex128))
    found = score.partials.gradient(only_walls)
    np.testing.assert_array_equal(found.pressure_chain, np.zeros(len(PARAMETERS)))
    np.testing.assert_array_equal(found.total, found.direct_impedance)
    nothing = replace(only_walls, names=(), dc_dtheta=np.empty((len(axis), 0, 0), dtype=np.complex128), impedance_pullback=lambda routes: np.zeros(0))
    assert score.partials.gradient(nothing).total.shape == (0,)


# ---- 拒收 ----

def _swapped(names: tuple[str, ...]) -> tuple[str, ...]:
    return (names[1], names[0], *names[2:])


def _broken_sweeps(sweep: Sweep) -> dict[str, tuple[Sweep | list[Sweep], str]]:
    assert sweep.dp_dc is not None
    hole = sweep.pressure.copy()
    hole[3, 1, 2] = complex(0., np.nan)
    infinite = sweep.dp_dc.copy()
    infinite[3, 1, 2, 0] = np.inf
    return {
        "頻率反序": (replace(sweep, frequencies_hz=sweep.frequencies_hz[::-1]), "順序"),
        "頻率對調": (replace(sweep, frequencies_hz=(sweep.frequencies_hz[1], sweep.frequencies_hz[0], *sweep.frequencies_hz[2:])), "順序"),
        "聲源錯序": (replace(sweep, sources=_swapped(sweep.sources)), "聲源"),
        "座位錯序": (replace(sweep, receivers=_swapped(sweep.receivers)), "座位"),
        "座位重鍵": (replace(sweep, receivers=(RECEIVERS[0], RECEIVERS[0], *RECEIVERS[2:])), "重複"),
        "係數重鍵": (replace(sweep, coefficient_keys=("wool/a", "wool/a", "cloth/a")), "重複"),
        "漏一頻": (chunk(sweep, slice(0, -1)), "漏"),
        "分塊漏頻": ([chunk(sweep, slice(0, 7)), chunk(sweep, slice(8, None))], "漏"),
        "分塊重頻": ([chunk(sweep, slice(0, 8)), chunk(sweep, slice(7, None))], "重複"),
        "多一頻": (replace(sweep, frequencies_hz=(*sweep.frequencies_hz[:-1], sweep.frequencies_hz[-1]+1.)), "不在"),
        "分塊係數不同": ([chunk(sweep, slice(0, 7)), replace(chunk(sweep, slice(7, None)), coefficient_keys=_swapped(COEFFICIENTS))], "係數"),
        "分塊不同模型": ([chunk(sweep, slice(0, 7)), replace(chunk(sweep, slice(7, None)), model_id="room-2")], "固定模型"),
        "分塊不同摘要": ([chunk(sweep, slice(0, 7)), replace(chunk(sweep, slice(7, None)), model_digest="digest-2")], "固定模型"),
        "版本不合": (replace(sweep, version="SweepResult.v0"), "版本"),
        "沒有分塊": ([], "沒有"),
        "聲壓換過軸": (replace(sweep, pressure=np.einsum("fsr->srf", sweep.pressure)), "形狀"),
        "聲源座位對調": (replace(sweep, pressure=np.swapaxes(sweep.pressure, 1, 2)), "形狀"),
        "導數少一係數": (replace(sweep, dp_dc=sweep.dp_dc[..., :-1]), "形狀"),
        "導數換過軸": (replace(sweep, dp_dc=np.einsum("fsrk->srfk", sweep.dp_dc)), "形狀"),
        "聲壓單精度": (replace(sweep, pressure=np.asarray(sweep.pressure, dtype=np.complex64)), "complex128"),
        "聲壓只有實部": (replace(sweep, pressure=np.asarray(sweep.pressure.real)), "complex128"),
        "導數單精度": (replace(sweep, dp_dc=np.asarray(sweep.dp_dc, dtype=np.complex64)), "complex128"),
        "聲壓非有限": (replace(sweep, pressure=hole), "有限"),
        "導數非有限": (replace(sweep, dp_dc=infinite), "有限"),
    }


def test_bad_sweeps_are_refused_by_name(case: Case) -> None:
    from aosr.gradient.direct_objective import DirectInputError

    for name, (sweep, words) in _broken_sweeps(sweep_at(case)).items():
        with pytest.raises(DirectInputError) as caught:
            case.objective.evaluate(sweep, material_at(case), need_derivative=True)
        assert words in str(caught.value), (name, str(caught.value))


def test_bad_materials_are_refused_by_name(case: Case) -> None:
    from aosr.gradient.direct_objective import DirectInputError

    good = material_at(case)
    patches = len(good.patch_ids)
    broken_normal = np.asarray(good.routes.normal).copy()
    broken_normal[0, 0] = np.inf
    assert good.scattering is not None
    changes: dict[str, tuple[direct.MaterialState, str]] = {
        "漏散射": (replace(good, scattering=None), "散射"),
        "散射少一片": (replace(good, scattering=np.asarray(good.scattering)[:-1]), "散射"),
        "散射超過一": (replace(good, scattering=np.full(len(good.scattering), 1.5)), "散射"),
        "散射非有限": (replace(good, scattering=np.full(len(good.scattering), np.nan)), "散射"),
        "漏遮罩": (replace(good, constant_material=None), "遮罩"),
        "遮罩不是布林": (replace(good, constant_material=np.ones(patches)), "遮罩"),
        "遮罩軸長": (replace(good, constant_material=np.ones((patches, 3), dtype=bool)), "遮罩"),
        "面片錯序": (replace(good, patch_ids=_swapped(good.patch_ids)), "面片"),
        "阻抗軸長": (replace(good, routes=good.routes._replace(paris=np.asarray(good.routes.paris)[:, :-1])), "無規入射"),
        "阻抗兩路對調": (replace(good, routes=good.routes._replace(fem=good.routes.normal, normal=good.routes.fem)), "形狀"),
        "阻抗非有限": (replace(good, routes=good.routes._replace(normal=broken_normal)), "正入射"),
    }
    for name, (material, words) in changes.items():
        with pytest.raises(DirectInputError) as caught:
            case.objective.evaluate(sweep_at(case), material, need_derivative=False)
        assert words in str(caught.value), (name, str(caught.value))


def test_bad_parameter_maps_are_refused(case: Case) -> None:
    from aosr.gradient.direct_objective import DirectInputError

    score = case.objective.evaluate(sweep_at(case), material_at(case), need_derivative=True)
    assert score.partials is not None
    good = mapping_at(case)
    holed = good.dc_dtheta.copy()
    holed[0, 0, 0] = np.nan
    for changed in (replace(good, coefficient_keys=_swapped(COEFFICIENTS)), replace(good, frequencies_hz=good.frequencies_hz[::-1]),
                    replace(good, dc_dtheta=np.swapaxes(good.dc_dtheta, 1, 2)), replace(good, dc_dtheta=holed),
                    replace(good, names=("thickness", "thickness", "flow", "mass")),
                    replace(good, impedance_pullback=lambda routes: np.zeros(1))):
        with pytest.raises(DirectInputError):
            score.partials.gradient(changed)


def test_factory_refuses_the_wrong_seats(case: Case) -> None:
    from aosr.gradient.direct_objective import DirectInputError, DirectObjective

    for seats in (RECEIVERS[:-1], (*RECEIVERS[:-1], RECEIVERS[0])):
        with pytest.raises(DirectInputError, match="座位"):
            DirectObjective(case.constants, receivers=seats)


def test_inputs_are_not_kept_as_aliases(case: Case) -> None:
    """抓：呼叫端事後改原陣列會改到已交出的偏導。"""
    sweep = sweep_at(case)
    score = case.objective.evaluate(sweep, material_at(case), need_derivative=True)
    assert sweep.dp_dc is not None and score.partials is not None
    before = score.partials.gradient(mapping_at(case)).total.copy()
    sweep.dp_dc[:] = 0
    sweep.pressure[:] = 0
    np.testing.assert_array_equal(score.partials.gradient(mapping_at(case)).total, before)


# ---- 不可估 ----

def test_invalid_category_stays_visible(case: Case) -> None:
    """抓：一類不可估卻回有限總分，或把其他類的值與旗標一起丟掉。無規入射那一路給負的實部（有限、但會放能量），殘響判不可估。"""
    material = material_at(case)
    broken = np.asarray(material.routes.paris).copy()
    broken[0] = -np.abs(broken[0])
    split = by_frequency(case)
    split[0] = False
    score = case.objective.evaluate(sweep_at(case), replace(material, routes=material.routes._replace(paris=broken), constant_material=split),
                                    need_derivative=False)
    found = score.aux.categories
    assert not bool(found.reverberation_valid) and np.isnan(float(found.reverberation_cost))
    assert bool(found.reflections_valid) and np.isfinite(float(found.reflections_cost))
    assert bool(found.low_frequency_valid) and np.isfinite(float(found.low_frequency_cost))
    assert not score.estimable and np.isnan(score.objective_total) and np.isnan(score.product_total)


def test_silent_point_is_unestimable_and_gives_no_direction(case: Case) -> None:
    """有限但恰為零的聲壓：低頻那一類不可估，不是最好的分數，也不給看起來有限的假梯度。"""
    sweep = sweep_at(case)
    sweep.pressure[4, 1, 3] = 0
    score = case.objective.evaluate(sweep, material_at(case), need_derivative=True)
    assert not score.estimable and not bool(score.aux.categories.low_frequency_valid) and score.partials is None


# ---- 真材料的四路阻抗：抽出來的那一支 ----

def test_shared_impedances_match_the_chain_and_pull_back(case: Case) -> None:
    """抓：四路阻抗跟材料正式入口（同一組尺寸匯出的材料）不是同一份答案，或反傳把複數共軛弄反。"""
    from aosr.config.construction_environment import construction_environment
    from aosr.gradient import direct_objective, impedance_angles
    from aosr.gradient.export_materials import materials_from_surfaces
    from aosr.gradient.surface_design import designs_from_presets
    from aosr.materials.construction import surface_impedance, surface_impedance_at_angles
    from aosr.materials.construction_models import ConstantImpedance
    from tests.engine._material_gradient_cases import _presets, _settings

    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.)
    names = tuple(str(x) for x in case.constants.patch_ids)
    # 只考四路怎麼排、怎麼反傳：每條軸抽幾格、每片三個角，不必跑整條報表軸。
    c = case.constants._replace(fem_frequencies_hz=case.constants.fem_frequencies_hz[::12], frequencies_hz=case.constants.frequencies_hz[::20],
        union_frequencies_hz=case.constants.union_frequencies_hz[::18], angle_offsets=np.arange(len(names)+1)*3,
        angles_deg=np.tile([5., 40., 75.], len(names)), paris_angles_deg=np.asarray([0., 20., 45., 60., 78.]))
    preset = next(p.id for p in _presets() if _settings().family_of(p.id) is not None)
    kept = {name: ConstantImpedance(impedance_pa_s_m=9000.+100*i) for i, name in enumerate(names)}
    designs = designs_from_presets(tuple((name, preset if i == 0 else None) for i, name in enumerate(names)), _settings(), _presets(), kept=kept)
    theta = jnp.asarray([(low+high)/2 for low, high in zip(designs[0].lower, designs[0].upper, strict=True)])
    evaluate = impedance_angles.route_evaluator(impedance_angles.four_route_impedances(designs, c, air=air, ranges=ranges), c)
    routes, pullback = evaluate(theta)
    materials = [m for m in materials_from_surfaces(designs, theta, _settings()).values() if m is not None]
    def normal(axis: NDArray[np.float64]) -> NDArray[np.complex128]:
        return np.stack([np.asarray(surface_impedance(m, jnp.asarray(axis), air=air, ranges=ranges)[0]) for m in materials])
    def slanted(axis: NDArray[np.float64], angles: NDArray[np.float64]) -> list[NDArray[np.complex128]]:
        return [np.asarray(surface_impedance_at_angles(m, jnp.asarray(axis), jnp.asarray(angles), air=air, ranges=ranges)[0]) for m in materials]
    answers = (normal(c.fem_frequencies_hz), normal(c.frequencies_hz),
               np.concatenate(slanted(c.frequencies_hz, np.asarray([5., 40., 75.])), axis=1),
               np.stack(slanted(c.union_frequencies_hz, c.paris_angles_deg)))
    for name, a, b in zip(direct_objective.FourRoutes._fields, routes, answers, strict=True):
        assert np.asarray(a).shape == b.shape, name
        for part in (np.real, np.imag):
            np.testing.assert_allclose(part(np.asarray(a)), part(b), rtol=IMPEDANCE_REL, atol=IMPEDANCE_ABS, err_msg=name)
    weights = tuple(np.exp(1j*np.arange(z.size)).reshape(z.shape)/np.abs(np.asarray(z)).max() for z in routes)
    def reading(point: jax.Array) -> float:
        return float(sum(np.real(np.sum(w*np.asarray(z))) for w, z in zip(weights, evaluate(point)[0], strict=True)))
    steps = 1e-5*np.asarray(theta)
    central = [(reading(theta.at[i].add(h))-reading(theta.at[i].add(-h)))/(2*h) for i, h in enumerate(steps)]
    np.testing.assert_allclose(pullback(weights), central, rtol=1e-6)
    single, pull_single = evaluate(theta.astype(jnp.float32))
    assert {z.dtype for z in single} == {jnp.dtype(jnp.complex64)} and pull_single(weights).dtype == np.float64
    np.testing.assert_allclose(pull_single(weights), central, rtol=1e-3)
