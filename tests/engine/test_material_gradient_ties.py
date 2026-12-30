"""綁定表（#1206 第 1 支，左右對稱的計算那半邊）考卷：成對兩片從開跑到結果檔逐位相等、成對算一個單位、空表逐位不變。

場景全部自編（``_material_gradient_ties_probe``）：八片，交給搜尋的是 y0@a、y0@b、yL@a 三片，y0@a 與 yL@a 成對。
θ 六格照面序：y0@a 厚度、空腔（0、1），y0@b（2、3），yL@a（4、5）；成對的格是 (0, 4) 與 (1, 5)。

- 父行程（單精度、合成目標，不開子行程）：對稱目標綁與不綁逐位相同、不對稱目標綁了每步相等而且單調、平均不是相加、
  開跑前每一種拒收、候選與換樣板成對動、預算照單位算、不變量在每一個檢查點都會擋。
- 雙精度子行程（探針，整條產品路徑）：綁的那一場兩本帳每一列成對相等、換樣板一對一起換、帳本重播與接續、
  竄改一個最小浮點單位後接續會拋錯；不綁的那一場三個檔的位元組等於釘住的那一份。

新名字一律在各題裡面才匯入：改產品程式之前每一題各自紅，不是整檔收不進來。
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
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

from aosr.config.material_gradient import MOUNT_ON_WALL, MaterialGradientSettings
from aosr.gradient import descent as descent_rules
from aosr.gradient import surface_design
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import folder_files
from aosr.gradient import start_config
from aosr.gradient import template_rounds as rounds
from aosr.gradient.fixed_surfaces import designs_with_max_depths, expanded_fixed_surfaces
from aosr.materials.construction_models import ConstantImpedance
from aosr.runtime import child_process_env, configure_jax
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
from tests.engine import _material_gradient_ties_probe as probe
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._scheme_cache import shared_json

Record = dict[str, object]
Ties = tuple[tuple[str, str], ...]
TIES: Ties = probe.TIES
CELLS = ((0, 4), (1, 5))
GAP50 = probe.GAP50
# 不給綁定表那一場（零目標、假時鐘）三個檔，在舊命令列還在時釘的，退役（#2216）後沒有重錄。重錄過的原因有三：零目標走不動，
# 八段重調各拿掉三步假步（#995）；每一列、每個候選多記超線旗標，這一場全是「沒超線」（#1795）；換低頻分數（#2142）只換版本號、
# 分數常數與低頻三格的欄名、連帶的檔案摘要，另有換樣板帳本幾格由 0.0 變 -0.0。
# 零目標的每一格都是精確的浮點數，不含求解，位元組跟處理器無關。
MAIN_PLAIN_DIGESTS = {
    "ledger.jsonl": "ef75fd64093992aa0c26147a2945586a40b9a9cd3f96207e83648db808f07299",
    "templates.jsonl": "f64bf12e97accd59613a68207aa0194fef6d0b3a2de35abcad6e3a56f6ca902c",
    "result.json": "8fede4bcb6fad08d3c74aaf5c199b292a6bfca75410424883b47e47f923537a4"}


# ---- 共用小工具 ----

def _aux(value: jax.Array) -> GradientObjectiveArrays:
    return GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)


def _quadratic(weights: Sequence[float], targets: Sequence[float], cross: float) -> descent_rules.ChainObjective:
    """Σ w·(θ − 目標)² ＋ cross·Σ θ·θ[對調]：對調是把成對兩片的格互換。權重與目標成對相同時，目標對「兩片互換」完全對稱。"""
    swap = np.asarray([4, 5, 2, 3, 0, 1])

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        shift = theta - jnp.asarray(targets, dtype=theta.dtype)
        value = jnp.sum(jnp.asarray(weights, dtype=theta.dtype) * shift * shift) + cross * jnp.sum(theta * theta[swap])
        return value, _aux(value)

    return cast(descent_rules.ChainObjective, objective)


SYMMETRIC = ((3.0, 10.0, 5.0, 10.0, 3.0, 10.0), (0.2, 0.08, 0.2, 0.07, 0.2, 0.08))
LOPSIDED = ((3.0, 10.0, 5.0, 10.0, 7.0, 10.0), (0.2, 0.06, 0.2, 0.07, 0.12, 0.09))


def _settings() -> MaterialGradientSettings:
    """探針那份自編設定，下降多走幾步（這裡考的是每一步，不是停在哪）。"""
    document = cast(dict[str, dict[str, object]], dict(probe.SETTINGS))
    return MaterialGradientSettings.model_validate({**document, "descent": {**document["descent"], "max_steps": 8}})


def _start() -> NDArray[np.float32]:
    return descent_rules.baseline_theta(probe.designs()).astype(np.float32)


def _descend(objective: descent_rules.ChainObjective, cells: Sequence[tuple[int, int]]) -> descent_rules.DescentResult:
    designs = probe.designs()
    return descent_rules.projected_descent(objective, _start(), descent_rules.design_bounds(designs), _settings().descent,
                                    limits=descent_rules.depth_limits(designs), tied_cells=tuple(cells))


def _snap_and_retune(objective: descent_rules.ChainObjective, theta: NDArray[np.float32],
                     ties: Ties) -> tuple[descent_rules.SnapResult, descent_rules.DescentResult]:
    designs = probe.designs()
    snapped = descent_rules.snap_to_specs(theta, designs, ties)
    return snapped, descent_rules.retune_cavities(objective, snapped.theta, designs, _settings(), ties=ties)


def _paired(theta: Sequence[float] | NDArray[np.floating]) -> bool:
    """成對的格逐位相等（比 float.hex，+0 與 −0 也分得出來）。"""
    return all(float(theta[first]).hex() == float(theta[second]).hex() for first, second in CELLS)


def _one_ulp_off(theta: NDArray[np.floating], cell: int = 5) -> NDArray[np.floating]:
    broken = np.asarray(theta).copy()
    broken[cell] = np.nextafter(broken[cell], broken.dtype.type(1.0))
    return broken


def _snapped() -> NDArray[np.float64]:
    designs = probe.designs()
    return np.asarray(descent_rules.snap_to_specs(descent_rules.baseline_theta(designs), designs).theta, dtype=np.float64)


def _trials(settings: MaterialGradientSettings) -> int:
    descent = settings.descent
    return sum(1 for power in range(200) if descent.initial_step * descent.backtrack_ratio ** power >= descent.min_step)


# ---- 1 對稱目標：綁與不綁逐位相同 ----

def test_symmetric_objective_tied_descent_is_bitwise_the_untied_one() -> None:
    """抓平均寫錯（兩個相同的值平均不等於自己）、綁定改到了別的格：對稱目標、對稱起點，綁與不綁每一步 θ 逐位相同，
    取規格與空腔重調之後也相同。"""
    objective = _quadratic(*SYMMETRIC, cross=2.0)
    free, tied = _descend(objective, ()), _descend(objective, CELLS)
    assert len(free.steps) > 2 and all(_paired(step.theta) for step in free.steps)
    assert [step.theta for step in tied.steps] == [step.theta for step in free.steps]
    assert tied.theta.tobytes() == free.theta.tobytes() and tied.stop_reason == free.stop_reason
    free_snap, free_retune = _snap_and_retune(objective, free.theta, ())
    tied_snap, tied_retune = _snap_and_retune(objective, tied.theta, TIES)
    assert tied_snap.theta.tobytes() == free_snap.theta.tobytes()
    assert len(free_retune.steps) > 1 and free_retune.steps[-1].theta != free_retune.steps[0].theta
    assert [step.theta for step in tied_retune.steps] == [step.theta for step in free_retune.steps]


# ---- 2 不對稱目標：不綁會分開，綁了每一步相等、值單調不增 ----

def test_lopsided_objective_splits_untied_and_stays_paired_and_monotone_tied() -> None:
    """抓綁定沒作用（或只綁了厚度沒綁空腔）、綁了之後線搜尋用錯梯度讓值上升。先確認這一題不綁真的會分開。"""
    objective = _quadratic(*LOPSIDED, cross=0.0)
    free, tied = _descend(objective, ()), _descend(objective, CELLS)
    assert free.theta[0] != free.theta[4] and free.theta[1] != free.theta[5]
    assert len(tied.steps) > 2 and tied.steps[-1].theta != tied.steps[0].theta
    assert all(_paired(step.theta) for step in tied.steps)
    values = [step.value for step in tied.steps]
    assert all(later <= earlier for earlier, later in zip(values, values[1:], strict=False))
    snapped, retune = _snap_and_retune(objective, tied.theta, TIES)
    assert _paired(snapped.theta) and all(_paired(step.theta) for step in retune.steps)
    assert len(retune.steps) > 1 and retune.steps[-1].theta[1] != retune.steps[0].theta[1]
    retuned = [step.value for step in retune.steps]
    assert all(later <= earlier for earlier, later in zip(retuned, retuned[1:], strict=False))
    free_snap, free_retune = _snap_and_retune(objective, free.theta, ())
    assert free_retune.theta[1] != free_retune.theta[5] and free_snap.theta[0] == free_snap.theta[4]


# ---- 3 平均不是相加 ----

def test_tied_step_uses_the_average_gradient_not_the_sum() -> None:
    """抓把平均寫成相加（步長變兩倍）：線性目標 3·θ₀＋1·θ₄，成對兩格的梯度是 3 與 1、平均 2。
    盒界放寬、不設總深度，第一個試步一定過（線性目標恰在 Armijo 線下），位移就是 起始步長×2，手算逐位相等；
    同一步的投影梯度範數是 √(2²＋2²)（不綁是 √(3²＋1²)）。"""
    slope = jnp.asarray([3.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=jnp.float32)

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        value = jnp.sum(slope * theta)
        return value, _aux(value)

    settings = _settings().descent.model_copy(update={"max_steps": 1})
    start = np.full(6, 0.5, dtype=np.float32)
    bounds = (np.full(6, -10.0), np.full(6, 10.0))
    result = descent_rules.projected_descent(objective, start, bounds, settings, limits=(), tied_cells=((0, 4),))
    moved = np.float32(0.5) - np.float32(settings.initial_step) * np.float32(2.0)
    assert result.steps[1].step_size == settings.initial_step
    assert result.theta[0].tobytes() == moved.tobytes() == result.theta[4].tobytes()
    assert result.theta[[1, 2, 3, 5]].tobytes() == start[[1, 2, 3, 5]].tobytes()
    assert result.steps[0].gradient_norm == pytest.approx(math.sqrt(8.0), rel=1e-6)
    untied = descent_rules.projected_descent(objective, start, bounds, settings, limits=())
    assert untied.steps[0].gradient_norm == pytest.approx(math.sqrt(10.0), rel=1e-6)
    assert untied.theta[0] != untied.theta[4]


# ---- 4 開跑前拒收 ----

def _refused(ties: Ties, designs: Sequence[surface_design.SurfaceDesign],
             allowed: dict[str, tuple[str, ...]] | None = None) -> str:
    from aosr.gradient.ties import check_ties_against_start

    with pytest.raises(ValueError) as caught:
        check_ties_against_start(ties, designs, allowed or {})
    return str(caught.value)


def _changed(name: str, **changes: object) -> tuple[surface_design.SurfaceDesign, ...]:
    replace = cast(Callable[..., surface_design.SurfaceDesign], dataclasses.replace)
    return tuple(replace(design, **changes) if design.surface_id == name else design for design in probe.designs())


def test_matching_pair_is_accepted_and_stored_in_one_order() -> None:
    """抓 A=B 與 B=A 存成兩種（同一張表兩個資料夾）；成對兩片完全相同時不拒收。"""
    from aosr.gradient.ties import check_ties_against_start, checked_ties, parse_ties

    assert parse_ties(["yL@a=y0@a"]) == parse_ties(["y0@a=yL@a"]) == TIES
    assert checked_ties([("yL", "y0"), ("xL", "x0")]) == (("x0", "xL"), ("y0", "yL"))
    assert parse_ties([]) == ()
    check_ties_against_start(TIES, probe.designs(), {})
    check_ties_against_start((), probe.designs(), {})


@pytest.mark.parametrize(("values", "words"), [
    (["y0@a"], "要寫成"), (["=yL@a"], "要寫成"), (["y0@a=yL@a=y0@b"], "要寫成"),
    (["y0@a=y0@a"], "兩片相同"), (["y0@a=yL@a", "yL@a=y0@a"], "給了兩次"),
    (["y0@a=yL@a", "y0@a=y0@b"], "y0@a 同時在兩對"), (["y0@a=wall9"], "面片代號不認識")])
def test_tie_flag_refuses_bad_shape_self_pair_repeat_and_shared_surface(values: list[str], words: str) -> None:
    """抓旗標格式錯、自己配自己、同一對給兩次、同一片在兩對裡還照收。"""
    from aosr.gradient.ties import parse_ties

    with pytest.raises(ValueError, match=words):
        parse_ties(values)


def test_tie_refuses_surface_that_is_not_in_this_search() -> None:
    assert "片 yL@c 不在這一場的面片清單" in _refused((("y0@a", "yL@c"),), probe.designs())


def test_tie_refuses_surface_not_handed_to_the_search() -> None:
    """交給搜尋的片＝不是固定面的片；yL@b 在這個場景是固定面。"""
    message = _refused((("y0@b", "yL@b"),), probe.designs())
    assert "綁定 y0@b=yL@b" in message and "yL@b 是固定面，不是交給搜尋的片" in message


def test_tie_refuses_different_family_and_start_template() -> None:
    family = _refused(TIES, start_config.designs_for((None, None, None, None, GAP50, GAP50, "glass_wool_24k_50mm", None),
                                            probe.settings(), kept=probe.kept_patches(), fixed_surfaces=probe.FIXED))
    assert "綁定 y0@a=yL@a" in family and "家族不同" in family and "glass_wool_24k" in family
    template = _refused(TIES, start_config.designs_for((None, None, None, None, GAP50, GAP50, "glass_wool_48k_50mm", None),
                                              probe.settings(), kept=probe.kept_patches(), fixed_surfaces=probe.FIXED))
    assert "綁定 y0@a=yL@a" in template and "起跑樣板不同" in template and "glass_wool_48k_50mm" in template


def test_tie_refuses_different_bounds_depth_cap_mount_and_allowed_list() -> None:
    """裝法與 θ 上下界從命令列做不出不同（一場一種裝法、界只跟家族走），所以直接改設計物件考這兩條。"""
    bounds = _refused(TIES, _changed("yL@a", lower=(0.05, 0.01)))
    assert "綁定 y0@a=yL@a" in bounds and "θ 上下界不同" in bounds
    capped = designs_with_max_depths(probe.designs(), probe.settings(), {"yL@a": 0.2})
    assert "深度上限不同" in _refused(TIES, capped)
    wall = ConstantImpedance(impedance_pa_s_m=31000.0)
    assert "裝法不同" in _refused(TIES, _changed("yL@a", mount=MOUNT_ON_WALL, backing_material=wall))
    listed = _refused(TIES, probe.designs(), {"yL@a": ("glass_wool_48k", "none")})
    assert "准用清單不同" in listed and "綁定 y0@a=yL@a" in listed
    same = {"y0@a": ("glass_wool_48k", "none"), "yL@a": ("glass_wool_48k", "none")}
    from aosr.gradient.ties import check_ties_against_start

    check_ties_against_start(TIES, probe.designs(), same)


def test_start_designs_refuses_a_mismatched_tie() -> None:
    """抓開跑那一條路沒叫拒收：用自編分區方案走 ``start_designs``（考卷幫手，三步都叫產品現行那一份）。"""
    from aosr.reporting.scheme import Scheme
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine._furniture_cases import CAPABILITIES
    from tests.engine._start_designs import start_designs
    from tests.engine._surface_zone_cases import rectangle_document

    scheme = Scheme.model_validate(rectangle_document())
    names = [search_name for search_name in (design.surface_id for design in start_config.designs_for(
        (None,) * 21, probe.settings(), kept=start_config.scene_wall_materials(scheme, capabilities=CAPABILITIES,
                                                                      directivity=DIRECTIVITY)))]
    first, second = names[1], names[2]
    presets = tuple(GAP50 if name == first else "glass_wool_24k_50mm" if name == second else None for name in names)
    start = functools.partial(start_designs, scheme, probe.settings(), start_config.presets_table(), mount="rigid", fixed={},
                              caps={}, allowed={}, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    with pytest.raises(ValueError, match=f"綁定 {first}={second}：家族不同"):
        start(presets, ties=((first, second),))
    same = tuple(GAP50 if name in (first, second) else None for name in names)
    start(same, ties=((first, second),))


# ---- 5 成對算一個單位：候選、跳點、換樣板、預算 ----

def test_pair_gives_one_set_of_candidates_and_jumps_together() -> None:
    """抓各片各出候選、跳點只跳一片：三片裡兩片成對，候選是兩個單位（代號用面序在前的 y0@a），不是三片。"""
    designs, settings, theta = probe.designs(), probe.settings(), _snapped()
    slope = np.asarray([-3.0, 0.0, -1.0, 0.0, -5.0, 0.0])
    free = loop.candidates_from_gradient(theta, slope, designs, settings)
    assert [item.candidate_id for item in free] == ["yL@a:thicker", "y0@a:thicker", "y0@b:thicker"]
    tied = loop.candidates_from_gradient(theta, slope, designs, settings, ties=TIES)
    assert [item.candidate_id for item in tied] == ["y0@a:thicker", "y0@b:thicker"]
    pair = tied[0]
    assert pair.delta[0] == pair.delta[4] == 0.1 - 0.05 and pair.delta[2] == 0.0
    assert pair.predicted_change == float(np.dot(slope, np.asarray(pair.delta)))
    jumped = loop.apply_candidate(theta, pair, designs, ties=TIES)
    assert _paired(jumped) and jumped[0] == 0.1 and jumped[2] == 0.05
    alone = loop.apply_candidate(theta, tied[1], designs, ties=TIES)
    assert _paired(alone) and alone[2] == 0.1 and alone[0] == 0.05
    # 跳厚一格會擠到空腔的起點（厚 0.1、空腔 0.15、總深度上限 0.3）：空腔的位移也是兩片都填，預測變化兩片都算。
    deep = np.asarray([0.1, 0.15] * 3)
    steep = np.asarray([-3.0, 1.0, -1.0, 0.0, -5.0, 2.0])
    squeezed = loop.candidates_from_gradient(deep, steep, designs, settings, ties=TIES)[0]
    assert squeezed.candidate_id == "y0@a:thicker" and squeezed.delta[1] == squeezed.delta[5] < 0.0
    assert squeezed.predicted_change == float(np.dot(steep, np.asarray(squeezed.delta)))
    assert _paired(loop.apply_candidate(deep, squeezed, designs, ties=TIES))


def test_round_budget_counts_units_not_surfaces() -> None:
    """抓預算照片數算：不開輪（剩 0 次）不求值，只看開輪前算的最壞求值數。兩個單位是 1＋3×(1＋K×試探數)，三片是 1＋4×(…)。"""
    def never(_: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        raise AssertionError("這一題不該求值")

    designs, settings, theta = probe.designs(), probe.settings(), _snapped()
    segment = 1 + settings.retune.steps * _trials(settings)
    free = loop.confirmation_round(never, theta, designs, settings, budget_left=0)
    tied = loop.confirmation_round(never, theta, designs, settings, budget_left=0, ties=TIES)
    assert (free.bound, tied.bound) == (1 + 4 * segment, 1 + 3 * segment)
    assert not tied.opened and tied.evaluations == 0


def _context(ties: Ties) -> rounds.TemplateContext:
    return probe.problem("zero", ties).templates


def test_tied_cells_keeps_pairs_from_a_one_shot_iterator() -> None:
    """#1207-f：同一份綁定表用一次性迭代器交進去，厚度與空腔的配對都要保留。"""
    from aosr.gradient.ties import tied_cells

    designs = probe.designs()
    assert tied_cells(designs, iter(TIES)) == tied_cells(designs, TIES) == CELLS


def test_pair_is_one_template_unit_and_swaps_together() -> None:
    """抓換樣板各片各列、只換一片、預算照片數：成對只列面序在前那一片的目標；換過去兩片同一個樣板、θ 相等；
    下一輪最壞求值數照單位（6 個快速評分）不是照片（9 個）。"""
    designs, settings, theta = probe.designs(), probe.settings(), _snapped()
    surfaces, fixed = rounds.surfaces_of(designs), expanded_fixed_surfaces(probe.FIXED, probe.NAMES)
    free = rounds.alternatives(surfaces, settings, fixed)
    tied = rounds.alternatives(surfaces, settings, fixed, ties=TIES)
    assert len(free) == 9 and tied == tuple(item for item in free if item[0] != "yL@a")
    segment = 1 + settings.retune.steps * _trials(settings)
    assert rounds.next_round_bound(surfaces, settings, fixed) == 9 + 3 * segment
    assert rounds.next_round_bound(surfaces, settings, fixed, ties=TIES) == 6 + 3 * segment
    context = _context(TIES)
    swapped, moved = rounds.swap(designs, theta, "y0@a", "glass_wool_96k", context)
    assert [design.preset_id for design in swapped if design.surface_id in ("y0@a", "yL@a")] == ["glass_wool_96k_50mm"] * 2
    assert descent_rules.design_names(swapped) == ("y0@a.layer1.thickness_m", "y0@b.layer1.thickness_m",
                                            "y0@b.layer2.thickness_m", "yL@a.layer1.thickness_m")
    assert moved[0] == moved[3] == 0.05 and moved[1:3].tobytes() == theta[2:4].tobytes()
    bare, kept = rounds.swap(designs, theta, "y0@a", "none", context)
    assert [design.preset_id for design in bare if design.surface_id in ("y0@a", "yL@a")] == [None, None]
    assert kept.tobytes() == theta[2:4].tobytes()
    with pytest.raises(ValueError, match="yL@a 跟 y0@a 成對"):
        rounds.swap(designs, theta, "yL@a", "glass_wool_96k", context)


# ---- 8 不變量在產品程式裡擋 ----

def test_invariant_stops_descent_and_retune_that_start_one_ulp_apart() -> None:
    """抓不變量只寫在考卷裡：成對一格差一個最小浮點單位，下降與空腔重調一進來就拋錯。"""
    from aosr.gradient.ties import TieBroken

    designs, objective = probe.designs(), _quadratic(*LOPSIDED, cross=0.0)
    assert not issubclass(TieBroken, ValueError)
    with pytest.raises(TieBroken, match="下降起點：成對的 θ 第 1 格與第 5 格不相等"):
        descent_rules.projected_descent(objective, _one_ulp_off(_start()), descent_rules.design_bounds(designs), _settings().descent,
                                 limits=descent_rules.depth_limits(designs), tied_cells=CELLS)
    feasible = descent_rules.snap_to_specs(_start(), designs).theta
    with pytest.raises(TieBroken, match="空腔重調起點：成對的 y0@a.layer2.thickness_m 與 yL@a.layer2.thickness_m"):
        descent_rules.retune_cavities(objective, _one_ulp_off(feasible), designs, _settings(), ties=TIES)
    descent_rules.retune_cavities(objective, _one_ulp_off(feasible), designs, _settings())
    # 起點相等、上界不同的兩格硬綁在一起：走到被各自的界夾成不相等的那一步要擋下來（不是只查起點）。
    lower, upper = np.zeros(6), np.asarray([1.0, 1.0, 1.0, 1.0, 0.06, 1.0])
    climb = _quadratic((1.0,) * 6, (0.5,) * 6, cross=0.0)
    with pytest.raises(TieBroken, match="下降第 [0-9]+ 步：成對的 θ 第 0 格與第 4 格不相等"):
        descent_rules.projected_descent(climb, np.full(6, 0.05, dtype=np.float32), (lower, upper), _settings().descent,
                                 limits=(), tied_cells=((0, 4),))


def test_invariant_stops_snap_jump_and_swap() -> None:
    """抓取規格、候選跳點、換樣板之後沒檢查：這三步各自交出成對不相等的 θ 就拋錯（跳點與換樣板動的是沒成對的那一片，
    成對那一對原本就差一個最小浮點單位）。"""
    from aosr.gradient.ties import TieBroken

    designs, settings = probe.designs(), probe.settings()
    broken = _one_ulp_off(_snapped())
    assert descent_rules.snap_to_specs(broken, designs).theta.tobytes() == broken.tobytes()
    with pytest.raises(TieBroken, match="取規格"):
        descent_rules.snap_to_specs(broken, designs, ties=TIES)
    candidate = next(item for item in loop.candidates_from_gradient(_snapped(), np.zeros(6), designs, settings)
                     if item.surface_id == "y0@b")
    with pytest.raises(TieBroken, match="候選跳點"):
        loop.apply_candidate(broken, candidate, designs, ties=TIES)
    with pytest.raises(TieBroken, match="換樣板"):
        rounds.swap(designs, broken, "y0@b", "glass_wool_96k", _context(TIES))
    rounds.swap(designs, broken, "y0@b", "glass_wool_96k", _context(()))


def test_template_round_counts_units_and_checks_its_start() -> None:
    """抓換樣板那一輪自己的數目照片數算、進來時沒檢查：不給預算（不求值）時，最壞求值數照單位；起點成對差一個
    最小浮點單位就在算數目之前拋錯。"""
    from aosr.gradient.ties import TieBroken

    def never(_: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        raise AssertionError("這一題不該求值")

    designs, settings = probe.designs(), probe.settings()
    segment = 1 + settings.retune.steps * _trials(settings)
    zeros = (0.0,) * len(descent_rules.COMPONENT_NAMES)
    point = rounds.TemplatePoint(designs, _snapped(), 0.0, 0.0, zeros)
    assert rounds.template_round(never, point, _context(TIES), budget_left=0).bound == 6 + 3 * segment
    assert rounds.template_round(never, point, _context(()), budget_left=0).bound == 9 + 3 * segment
    with pytest.raises(TieBroken, match="換樣板這一輪的起點"):
        rounds.template_round(never, point._replace(theta=_one_ulp_off(_snapped())), _context(TIES), budget_left=0)


def test_invariant_stops_a_round_that_starts_one_ulp_apart() -> None:
    """抓接續時從帳本讀回的 θ 沒檢查：候選確認一輪一進來就拋錯，還沒求值。"""
    from aosr.gradient.ties import TieBroken

    def never(_: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        raise AssertionError("這一題不該求值")

    with pytest.raises(TieBroken, match="候選確認"):
        loop.confirmation_round(never, _one_ulp_off(_snapped()), probe.designs(), probe.settings(), budget_left=10**6,
                                ties=TIES)


# ---- 雙精度子行程：整條產品路徑 ----

def _probe(directory: Path, part: str) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = ":".join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    result = subprocess.run([sys.executable, str(Path(probe.__file__)), str(directory), part], env=env,
                            cwd=directory, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    return (directory / "output.json").read_text(encoding="utf-8")


def _shared(factory: pytest.TempPathFactory, worker_id: str, part: str) -> tuple[Path, Record]:
    """探針每一段整場只跑一次，平行工人之間用檔案鎖共用。"""
    directory = (factory.mktemp(f"gradient-ties-{part}") if worker_id == "master"
                 else factory.getbasetemp().parent / f"gradient-ties-{part}-shared")
    text = shared_json(factory, worker_id, f"gradient-ties-v1-{part}", lambda: _probe(directory / "runs", part))
    return directory / "runs", cast(Record, json.loads(text))


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, Record]:
    """不給綁定表的那一場（零目標）；主線上原樣跑得動，是控制組。"""
    return _shared(tmp_path_factory, worker_id, "plain")


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, Record]:
    """y0@a 與 yL@a 成對的那一場（不對稱二次式），含接續與竄改。"""
    return _shared(tmp_path_factory, worker_id, "tied")


def _rows(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_bytes().splitlines()[1:]]


def test_empty_table_writes_the_same_bytes_as_before(plain: tuple[Path, Record]) -> None:
    """抓空表時也寫鍵、或加這一格改到了不綁的位元組：不給綁定表，三個檔拿掉直解才有的格子（``probe.before_direct``）
    就跟釘住的逐位相同（兩本帳與結果檔含 #995 拿掉假步、#1795 多記超線旗標的重錄）。"""
    folder = plain[0] / "plain"
    assert {name: hashlib.sha256(found).hexdigest() for name, found in probe.before_direct(folder).items()} == MAIN_PLAIN_DIGESTS
    for name in (folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE):
        assert "ties" not in json.loads((folder / name).read_bytes().splitlines()[0])


def test_tied_search_keeps_the_pair_equal_in_every_ledger_row(runs: tuple[Path, Record]) -> None:
    """抓某一段漏綁：庚二帳本每一列（下降、取規格、重調、跳點、候選重調、決定）成對的格逐位相等；下降段的值單調不增；
    候選代號只用面序在前那一片，而且那一對真的被接受跳過一次（兩片一起到 0.2）。"""
    rows = _rows(runs[0] / "tied" / folder_files.LEDGER_FILE)
    assert {str(row["phase"]) for row in rows} == {"descent", "snap", "retune", "baseline_retune", "candidate_jump",
                                                    "candidate_retune", "round_decision"}
    assert all(_paired([float.fromhex(value) for value in cast(list[str], row["theta_hex"])]) for row in rows)
    descent = [cast(float, row["value"]) for row in rows if row["phase"] == "descent"]
    assert len(descent) > 1 and all(later <= earlier for earlier, later in zip(descent, descent[1:], strict=False))
    candidates = {str(row["candidate"]) for row in rows if row["candidate"] is not None}
    assert candidates and not any(name.startswith("yL@a") for name in candidates)
    accepted = [cast(Record, row["decision"])["accepted"] for row in rows if row["phase"] == "round_decision"]
    assert "y0@a:thicker" in accepted
    final = [float.fromhex(value) for value in cast(list[str], rows[-1]["theta_hex"])]
    assert final[0] == final[4] == 0.2


def test_tampered_ledger_stops_the_resume_with_a_non_zero_exit_error(runs: tuple[Path, Record]) -> None:
    """抓不變量只在開跑那一條路：帳本裡成對一格被改一個最小浮點單位，接續拋的是 ``TieBroken``（不是 ``ValueError``，
    子行程入口照一般錯誤回非零離開碼），帳本不動、不寫結果檔。"""
    broken = cast(Record, runs[1]["broken"])
    assert broken["error"] == "TieBroken" and broken["is_value_error"] is False
    assert "yL@a" in str(broken["message"]) and "成對" in str(broken["message"])
    assert str(broken["message"]).startswith("帳本前段最後一列（重播與接續都從這一點開始）")
    assert broken["ledger_unchanged"] is True and broken["result_written"] is False


@pytest.mark.parametrize("file", (folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE))
def test_valid_resume_reproduces_search_files_byte_for_byte(file: str, runs: tuple[Path, Record]) -> None:
    directory = runs[0]
    label = "rounds" if file == folder_files.LEDGER_FILE else "templates"
    assert all((directory / "tied" / name).read_bytes() == (directory / f"tied-resume-{label}" / name).read_bytes()
               for name in probe.FILES)
