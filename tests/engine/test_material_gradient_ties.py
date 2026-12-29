"""綁定表（#1206 第 1 支，左右對稱的計算那半邊）考卷：成對兩片從開跑到結果檔逐位相等、成對算一個單位、空表逐位不變。

場景全部自編（``_material_gradient_ties_probe``）：八片，交給搜尋的是 y0@a、y0@b、yL@a 三片，y0@a 與 yL@a 成對。
θ 六格照面序：y0@a 厚度、空腔（0、1），y0@b（2、3），yL@a（4、5）；成對的格是 (0, 4) 與 (1, 5)。

- 父行程（單精度、合成目標，不開子行程）：對稱目標綁與不綁逐位相同、不對稱目標綁了每步相等而且單調、平均不是相加、
  開跑前每一種拒收、候選與換樣板成對動、預算照單位算、不變量在每一個檢查點都會擋。
- 雙精度子行程（探針，整條產品路徑）：綁的那一場兩本帳每一列成對相等、換樣板一對一起換、帳本重播與接續、
  竄改一個最小浮點單位後接續會拋錯；不綁的那一場四個檔的位元組等於加綁定表之前的主線。

新名字一律在各題裡面才匯入：改產品程式之前每一題各自紅，不是整檔收不進來。
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import inspect
import json
import math
import shutil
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
from aosr.gradient import material_gradient as search
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import run
from aosr.gradient.folder_files import ENDPOINT_PHASE_FILE
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient.fixed_surfaces import designs_with_max_depths, expanded_fixed_surfaces
from aosr.materials.construction_models import ConstantImpedance
from aosr.physics.fem_reduced import ReducedModel
from aosr.runtime import child_process_env, configure_jax
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
from tests.engine import _material_gradient_ties_probe as probe
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._scheme_cache import shared_json
from tests.engine._six_search_cli_case import model as model, operators as operators

Record = dict[str, object]
Ties = tuple[tuple[str, str], ...]
TIES: Ties = probe.TIES
CELLS = ((0, 4), (1, 5))
GAP50 = probe.GAP50
# 不給綁定表那一場（零目標、假時鐘）四個檔與資料夾名。資料夾名與 project.json 是在主線 7d73a450 用同一支探針量的；
# 兩本帳與 result.json 重錄過，原因有三：零目標走不動，八段重調各拿掉三步假步（#995）；每一列、每個候選多記超線旗標，這一場全是
# 「沒超線」（#1795）；換低頻分數（#2142）只換版本號、分數常數與低頻三格的欄名、連帶的檔案摘要，另有換樣板帳本幾格由 0.0 變 -0.0。
# #995、#1795 之前那三個摘要與「差別只有這兩件」的證明在 test_material_gradient_ties_guards 的 OLD_PLAIN_DIGESTS 那一題。
# 零目標的每一格都是精確的浮點數，不含求解，位元組跟處理器無關。
MAIN_PLAIN_ID = "2cd514b43a544bba9f235517b56485a2"
MAIN_PLAIN_DIGESTS = {
    "project.json": "bf188a0935359f21186e7d496231f3818ae5206390d63b27683d301fa5a5cd7a",
    "ledger.jsonl": "ef75fd64093992aa0c26147a2945586a40b9a9cd3f96207e83648db808f07299",
    "templates.jsonl": "f64bf12e97accd59613a68207aa0194fef6d0b3a2de35abcad6e3a56f6ca902c",
    "result.json": "8fede4bcb6fad08d3c74aaf5c199b292a6bfca75410424883b47e47f923537a4"}


# ---- 共用小工具 ----

def _aux(value: jax.Array) -> GradientObjectiveArrays:
    return GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)


def _quadratic(weights: Sequence[float], targets: Sequence[float], cross: float) -> search.ChainObjective:
    """Σ w·(θ − 目標)² ＋ cross·Σ θ·θ[對調]：對調是把成對兩片的格互換。權重與目標成對相同時，目標對「兩片互換」完全對稱。"""
    swap = np.asarray([4, 5, 2, 3, 0, 1])

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        shift = theta - jnp.asarray(targets, dtype=theta.dtype)
        value = jnp.sum(jnp.asarray(weights, dtype=theta.dtype) * shift * shift) + cross * jnp.sum(theta * theta[swap])
        return value, _aux(value)

    return cast(search.ChainObjective, objective)


SYMMETRIC = ((3.0, 10.0, 5.0, 10.0, 3.0, 10.0), (0.2, 0.08, 0.2, 0.07, 0.2, 0.08))
LOPSIDED = ((3.0, 10.0, 5.0, 10.0, 7.0, 10.0), (0.2, 0.06, 0.2, 0.07, 0.12, 0.09))


def _settings() -> MaterialGradientSettings:
    """探針那份自編設定，下降多走幾步（這裡考的是每一步，不是停在哪）。"""
    document = cast(dict[str, dict[str, object]], dict(probe.SETTINGS))
    return MaterialGradientSettings.model_validate({**document, "descent": {**document["descent"], "max_steps": 8}})


def _start() -> NDArray[np.float32]:
    return search.baseline_theta(probe.designs()).astype(np.float32)


def _descend(objective: search.ChainObjective, cells: Sequence[tuple[int, int]]) -> search.DescentResult:
    designs = probe.designs()
    return search.projected_descent(objective, _start(), search.design_bounds(designs), _settings().descent,
                                    limits=search.depth_limits(designs), tied_cells=tuple(cells))


def _snap_and_retune(objective: search.ChainObjective, theta: NDArray[np.float32],
                     ties: Ties) -> tuple[search.SnapResult, search.DescentResult]:
    designs = probe.designs()
    snapped = search.snap_to_specs(theta, designs, ties)
    return snapped, search.retune_cavities(objective, snapped.theta, designs, _settings(), ties=ties)


def _paired(theta: Sequence[float] | NDArray[np.floating]) -> bool:
    """成對的格逐位相等（比 float.hex，+0 與 −0 也分得出來）。"""
    return all(float(theta[first]).hex() == float(theta[second]).hex() for first, second in CELLS)


def _one_ulp_off(theta: NDArray[np.floating], cell: int = 5) -> NDArray[np.floating]:
    broken = np.asarray(theta).copy()
    broken[cell] = np.nextafter(broken[cell], broken.dtype.type(1.0))
    return broken


def _snapped() -> NDArray[np.float64]:
    designs = probe.designs()
    return np.asarray(search.snap_to_specs(search.baseline_theta(designs), designs).theta, dtype=np.float64)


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
    result = search.projected_descent(objective, start, bounds, settings, limits=(), tied_cells=((0, 4),))
    moved = np.float32(0.5) - np.float32(settings.initial_step) * np.float32(2.0)
    assert result.steps[1].step_size == settings.initial_step
    assert result.theta[0].tobytes() == moved.tobytes() == result.theta[4].tobytes()
    assert result.theta[[1, 2, 3, 5]].tobytes() == start[[1, 2, 3, 5]].tobytes()
    assert result.steps[0].gradient_norm == pytest.approx(math.sqrt(8.0), rel=1e-6)
    untied = search.projected_descent(objective, start, bounds, settings, limits=())
    assert untied.steps[0].gradient_norm == pytest.approx(math.sqrt(10.0), rel=1e-6)
    assert untied.theta[0] != untied.theta[4]


# ---- 4 開跑前拒收 ----

def _refused(ties: Ties, designs: Sequence[search.SurfaceDesign],
             allowed: dict[str, tuple[str, ...]] | None = None) -> str:
    from aosr.gradient.ties import check_ties_against_start

    with pytest.raises(ValueError) as caught:
        check_ties_against_start(ties, designs, allowed or {})
    return str(caught.value)


def _changed(name: str, **changes: object) -> tuple[search.SurfaceDesign, ...]:
    replace = cast(Callable[..., search.SurfaceDesign], dataclasses.replace)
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
    family = _refused(TIES, run.designs_for((None, None, None, None, GAP50, GAP50, "glass_wool_24k_50mm", None),
                                            probe.settings(), kept=probe.kept_patches(), fixed_surfaces=probe.FIXED))
    assert "綁定 y0@a=yL@a" in family and "家族不同" in family and "glass_wool_24k" in family
    template = _refused(TIES, run.designs_for((None, None, None, None, GAP50, GAP50, "glass_wool_48k_50mm", None),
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


def test_command_line_takes_the_tie_flag_and_refuses_before_loading_anything(tmp_path: Path) -> None:
    """抓旗標沒進說明、沒接到開跑：格式錯在讀方案之前就拒收（方案與替身的路徑根本不存在）。"""
    from aosr.gradient import cli

    parser = cli._parser()
    arguments = ["start", "--scheme", str(tmp_path / "none.json"), "--surrogate", str(tmp_path / "none.npz"),
                 "--presets", ",".join(["none"] * 6), "--purpose", "music", "--root", str(tmp_path / "root")]
    start = next(cast(dict[str, argparse.ArgumentParser], action.choices)["start"] for action in parser._actions
                 if isinstance(action.choices, dict))
    assert "--tie" in start.format_help() and "成對" in start.format_help()
    assert parser.parse_args(arguments).tie == []
    args = parser.parse_args([*arguments, "--tie", "y0@a=yL@a", "--tie", "y0@a=y0@b"])
    with pytest.raises(ValueError, match="y0@a 同時在兩對"):
        cli._start(args)
    assert not (tmp_path / "root").exists()


def test_start_designs_refuses_a_mismatched_tie() -> None:
    """抓開跑那一條路沒叫拒收：用自編分區方案走 ``start_designs``（開跑與建替身共用的那一支）。"""
    from aosr.gradient import cli
    from aosr.reporting.scheme import Scheme
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine._furniture_cases import CAPABILITIES
    from tests.engine._surface_zone_cases import rectangle_document

    scheme = Scheme.model_validate(rectangle_document())
    names = [search_name for search_name in (design.surface_id for design in run.designs_for(
        (None,) * 21, probe.settings(), kept=run.scene_wall_materials(scheme, capabilities=CAPABILITIES,
                                                                      directivity=DIRECTIVITY)))]
    first, second = names[1], names[2]
    presets = tuple(GAP50 if name == first else "glass_wool_24k_50mm" if name == second else None for name in names)
    start = functools.partial(cli.start_designs, scheme, probe.settings(), run.presets_table(), mount="rigid", fixed={},  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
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
    assert search.design_names(swapped) == ("y0@a.layer1.thickness_m", "y0@b.layer1.thickness_m",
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
        search.projected_descent(objective, _one_ulp_off(_start()), search.design_bounds(designs), _settings().descent,
                                 limits=search.depth_limits(designs), tied_cells=CELLS)
    feasible = search.snap_to_specs(_start(), designs).theta
    with pytest.raises(TieBroken, match="空腔重調起點：成對的 y0@a.layer2.thickness_m 與 yL@a.layer2.thickness_m"):
        search.retune_cavities(objective, _one_ulp_off(feasible), designs, _settings(), ties=TIES)
    search.retune_cavities(objective, _one_ulp_off(feasible), designs, _settings())
    # 起點相等、上界不同的兩格硬綁在一起：走到被各自的界夾成不相等的那一步要擋下來（不是只查起點）。
    lower, upper = np.zeros(6), np.asarray([1.0, 1.0, 1.0, 1.0, 0.06, 1.0])
    climb = _quadratic((1.0,) * 6, (0.5,) * 6, cross=0.0)
    with pytest.raises(TieBroken, match="下降第 [0-9]+ 步：成對的 θ 第 0 格與第 4 格不相等"):
        search.projected_descent(climb, np.full(6, 0.05, dtype=np.float32), (lower, upper), _settings().descent,
                                 limits=(), tied_cells=((0, 4),))


def test_invariant_stops_snap_jump_and_swap() -> None:
    """抓取規格、候選跳點、換樣板之後沒檢查：這三步各自交出成對不相等的 θ 就拋錯（跳點與換樣板動的是沒成對的那一片，
    成對那一對原本就差一個最小浮點單位）。"""
    from aosr.gradient.ties import TieBroken

    designs, settings = probe.designs(), probe.settings()
    broken = _one_ulp_off(_snapped())
    assert search.snap_to_specs(broken, designs).theta.tobytes() == broken.tobytes()
    with pytest.raises(TieBroken, match="取規格"):
        search.snap_to_specs(broken, designs, ties=TIES)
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
    zeros = (0.0,) * len(search.COMPONENT_NAMES)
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


# ---- 身分與標頭 ----

def test_ties_enter_identity_and_both_headers_only_when_given() -> None:
    """抓綁定表沒進身分（綁與不綁撞同一個資料夾）、空表也寫鍵。"""
    assert probe.identity() == probe.identity(()) == MAIN_PLAIN_ID
    assert probe.identity(TIES) != MAIN_PLAIN_ID
    plain, tied = probe.header(), probe.header(TIES)
    assert "ties" not in plain.model_dump(mode="json") and tied.model_dump(mode="json")["ties"] == [["y0@a", "yL@a"]]
    assert "ties" not in probe.project().model_dump(mode="json")
    assert probe.project(TIES).model_dump(mode="json")["ties"] == [["y0@a", "yL@a"]]
    template = run.template_header_for(tied, probe.settings(), probe.kept_patches(), base_ledger_sha256="e" * 64)
    assert template.model_dump(mode="json")["ties"] == [["y0@a", "yL@a"]]
    bare = run.template_header_for(plain, probe.settings(), probe.kept_patches(), base_ledger_sha256="e" * 64)
    assert "ties" not in bare.model_dump(mode="json")
    with pytest.raises(ValueError, match="綁定"):
        ledger.MaterialGradientHeader.model_validate({**plain.model_dump(), "ties": (("y0@a", "yL@c"),)})


def test_real_header_writer_takes_ties() -> None:
    """抓正式的標頭寫入端（``header_for``）沒收綁定表：六面整面的小替身，y0 與 yL 成對。"""
    from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
    from aosr.scoring.gradient_objective_jax import gradient_objective_constants
    from tests.engine._six_search_helpers import ledger_constants
    from tests.engine.test_material_gradient import _gradient_settings, _receivers
    from tests.engine.test_material_gradient_mount import _designs, _stand_in

    constants = ledger_constants(gradient_objective_constants(np.asarray(FEM_LANE_FREQUENCIES_HZ), _gradient_settings(),
                                                              _receivers(), 2))
    designs = _designs("rigid")
    plain = ledger.header_for(_stand_in(), designs, probe.settings(), objective_constants=constants)
    tied = ledger.header_for(_stand_in(), designs, probe.settings(), objective_constants=constants,
                             ties=(("x0", "xL"),))
    assert tied.ties == (("x0", "xL"),) and plain.ties == ()
    assert tied.model_copy(update={"ties": ()}) == plain


# ---- 真的命令列開跑（截在建搜尋之前） ----

def _command_line_start(folder: Path, model: ReducedModel, request: pytest.FixtureRequest,
                        *ties: str) -> subprocess.CompletedProcess[str]:
    """照替身沿用考卷的寫法走真的 ``cli.main(["start", …])``：自編小房間的替身與收據，寫完 ``project.json`` 就停。
    六面起跑樣板是 地板、x0 兩面同一個（帶空腔的 48K），xL 是不帶空腔的 48K。"""
    from aosr.physics import fem_reduced_store as store
    from aosr.physics.fem_reduced_receipt import save_validation_receipt
    from tests.engine.test_material_gradient import _chain_model
    from tests.engine.test_material_gradient_cli import _env, _good_report, _schemes

    chain = _chain_model(model)
    folder.mkdir()
    (folder / "scheme.json").write_text(_schemes()["scheme.json"].model_dump_json(), encoding="utf-8")
    store.save_reduced(chain, folder / "rom.npz", bind_training_note=False)
    save_validation_receipt(folder / "rom.npz", _good_report(request, chain), rulers=run.holdout_rulers(), seconds=1.0)
    arguments = [item for tie in ties for item in ("--tie", tie)]
    return subprocess.run([sys.executable, "-m", "tests.engine._material_gradient_carryover_probe", "same", str(folder),
                           *arguments], env=forward_cpu_pins(_env(folder)), capture_output=True, text=True, timeout=120)


def _rebuilt(folder: Path) -> Record:
    """在雙精度子行程照 ``project.json`` 重建問題（工人開跑與接續都走的 ``run.load_problem``），回它記下的綁定表或拒收字句。"""
    from tests.engine.test_material_gradient_cli import _env

    done = subprocess.run([sys.executable, "-m", "tests.engine._material_gradient_carryover_probe", "problem", str(folder)],
                          env=forward_cpu_pins(_env(folder)), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return cast(Record, json.loads((folder / "problem.json").read_text(encoding="utf-8")))


def test_command_line_start_carries_the_tie_into_project_and_folder_name(
        model: ReducedModel, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """抓旗標收了卻沒接到開跑：真的開跑一次，綁定表要進 ``project.json``、資料夾名要跟不綁的不同；照 ``project.json`` 重建問題
    （工人走的那一支）時帳本標頭與換樣板那一側都拿得到同一張表，``project.json`` 被改成樣板不同的一對就點名拒收；
    成對兩片起跑樣板不同時，真的命令列非零離開、點名、不留 ``project.json``。"""
    plain = _command_line_start(tmp_path / "plain", model, request)
    tied = _command_line_start(tmp_path / "tied", model, request, "x0=floor")
    assert plain.returncode == 0 and tied.returncode == 0, plain.stderr + tied.stderr
    before, after = run.read_project(tmp_path / "plain"), run.read_project(tmp_path / "tied")
    assert before.ties == () and "ties" not in json.loads((tmp_path / "plain" / run.PROJECT_FILE).read_bytes())
    assert after.ties == (("floor", "x0"),) and after.gradient_id != before.gradient_id
    assert json.loads((tmp_path / "tied" / run.PROJECT_FILE).read_bytes())["ties"] == [["floor", "x0"]]
    assert _rebuilt(tmp_path / "tied") == {"header": [["floor", "x0"]], "templates": [["floor", "x0"]]}
    assert _rebuilt(tmp_path / "plain") == {"header": [], "templates": []}
    document = json.loads((tmp_path / "tied" / run.PROJECT_FILE).read_bytes())
    (tmp_path / "tied" / run.PROJECT_FILE).write_text(json.dumps({**document, "ties": [["x0", "xL"]]}), encoding="utf-8")
    assert "綁定 x0=xL：起跑樣板不同" in str(_rebuilt(tmp_path / "tied")["error"])
    refused = _command_line_start(tmp_path / "refused", model, request, "x0=xL")
    assert refused.returncode != 0 and "綁定 x0=xL：起跑樣板不同" in refused.stderr
    assert not (tmp_path / "refused" / run.PROJECT_FILE).exists()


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


def _pair_values(row: Record, surface: str) -> list[str]:
    names, theta = cast(list[str], row["variable_names"]), cast(list[str], row["theta_hex"])
    return [value for name, value in zip(names, theta, strict=True) if name.split(".", 1)[0] == surface]


def test_empty_table_writes_the_same_bytes_as_before(plain: tuple[Path, Record]) -> None:
    """抓空表時也寫鍵、或加這一格改到了不綁的位元組：不給綁定表，資料夾名與四個檔跟釘住的逐位相同
    （兩本帳與結果檔含 #995 拿掉假步、#1795 多記超線旗標的重錄）。"""
    folder, output = plain[0] / "plain", cast(Record, plain[1]["plain"])
    assert output["gradient_id"] == MAIN_PLAIN_ID
    assert {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in MAIN_PLAIN_DIGESTS} == (
        MAIN_PLAIN_DIGESTS)
    for name in (run.PROJECT_FILE, run.LEDGER_FILE, run.TEMPLATES_FILE):
        assert "ties" not in json.loads((folder / name).read_bytes().splitlines()[0])


def test_saves_without_the_field_read_as_untied_and_resume(plain: tuple[Path, Record]) -> None:
    """抓缺欄位讀成「綁」：沒有這一格的 ``project.json`` 與兩本帳的標頭讀回都是不綁；截掉半輪接續不被拒、結果逐位相同。"""
    folder = plain[0] / "plain"
    assert run.read_project(folder).ties == ()
    assert ledger.read_ledger(folder / run.LEDGER_FILE)[0].ties == ()
    assert templates.read_template_ledger(folder / run.TEMPLATES_FILE)[0].ties == ()
    assert cast(Record, plain[1]["plain"])["resumed"] == {"rounds": True, "templates": True}


def test_tied_search_keeps_the_pair_equal_in_every_ledger_row(runs: tuple[Path, Record]) -> None:
    """抓某一段漏綁：庚二帳本每一列（下降、取規格、重調、跳點、候選重調、決定）成對的格逐位相等；下降段的值單調不增；
    候選代號只用面序在前那一片，而且那一對真的被接受跳過一次（兩片一起到 0.2）。"""
    rows = _rows(runs[0] / "tied" / run.LEDGER_FILE)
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


def test_tied_search_swaps_the_pair_together_and_replays(runs: tuple[Path, Record]) -> None:
    """抓換樣板只換一片、重播照片算：換樣板帳本每一列成對兩片同一個樣板、θ 相等；快速評分一輪 6 個（不綁是 9 個）、
    沒有 yL@a 自己的候選；那一對一起換成 96K 被接受；帶設定與起點重播得回來；結果檔成對兩筆數字相同。"""
    folder = runs[0] / "tied"
    rows = _rows(folder / run.TEMPLATES_FILE)
    for row in rows:
        presets = dict(cast(list[tuple[str, str | None]], [tuple(item) for item in cast(list[list[str]], row["surfaces"])]))
        assert presets["y0@a"] == presets["yL@a"]
        assert _pair_values(row, "y0@a") == _pair_values(row, "yL@a")
    first = [str(row["candidate"]) for row in rows if row["phase"] == "quick_score" and row["round"] == 0]
    assert len(first) == 6 and not any(name.startswith("yL@a") for name in first)
    decisions = [row for row in rows if row["phase"] == "template_decision"]
    assert cast(Record, decisions[0]["decision"])["accepted"] == "y0@a->glass_wool_96k"
    assert dict(cast(list[tuple[str, str]], [tuple(item) for item in cast(list[list[str]], decisions[0]["surfaces"])]))[
        "yL@a"] == "glass_wool_96k_50mm"
    header, base = ledger.read_ledger(folder / run.LEDGER_FILE)
    template_header, replayed = templates.read_template_ledger(
        folder / run.TEMPLATES_FILE, settings=probe.settings(), start=run.template_start(header, base))
    assert template_header.ties == TIES and len(replayed) == len(rows)
    assert run.read_project(folder).ties == TIES
    assert cast(Record, runs[1]["tied"])["resumed"] == {"rounds": True, "templates": True}
    result = run.parse_result((folder / run.RESULT_FILE).read_bytes())
    specs = {spec.surface_id: spec for spec in result.surfaces}
    assert len(specs) == len(probe.NAMES)
    left, right = specs["y0@a"], specs["yL@a"]
    assert (left.preset_id, left.thickness_m, left.cavity_m, left.material_digest) == (
        right.preset_id, right.thickness_m, right.cavity_m, right.material_digest)
    assert left.preset_id == "glass_wool_96k_50mm"


def test_template_replay_refuses_a_row_that_swaps_half_a_pair(runs: tuple[Path, Record], tmp_path: Path) -> None:
    """抓重播的「只換一個單位」退回「只換一片」：把一列快速評分改成只換 y0@a、yL@a 留在原樣板，重播要點名拒收。"""
    source = (runs[0] / "tied" / run.TEMPLATES_FILE).read_bytes().splitlines(keepends=True)
    index, row = next((index, json.loads(line)) for index, line in enumerate(source)
                      if index and json.loads(line)["candidate"] == "y0@a->glass_wool_96k")
    position = [item[0] for item in row["surfaces"]].index("yL@a")
    row["surfaces"][position][1] = GAP50
    row["variable_names"].append("yL@a.layer2.thickness_m")
    row["theta_hex"].append(0.05.hex())
    target = tmp_path / run.TEMPLATES_FILE
    target.write_bytes(b"".join(source[:index]) + (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="不是起點配置只換那一個單位"):
        templates.read_template_ledger(target)
    # 兩片都換了、但換成不同的樣板，也不是「一個單位一起換」。
    other = json.loads(source[index])
    other["surfaces"][position][1] = "glass_wool_24k_50mm"
    target.write_bytes(b"".join(source[:index]) + (json.dumps(other, ensure_ascii=False) + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="不是起點配置只換那一個單位"):
        templates.read_template_ledger(target)


def test_tampered_ledger_stops_the_resume_with_a_non_zero_exit_error(runs: tuple[Path, Record]) -> None:
    """抓不變量只在開跑那一條路：帳本裡成對一格被改一個最小浮點單位，接續拋的是 ``TieBroken``（不是 ``ValueError``，
    子行程入口照一般錯誤回非零離開碼），帳本不動、不寫結果檔。"""
    broken = cast(Record, runs[1]["broken"])
    assert broken["error"] == "TieBroken" and broken["is_value_error"] is False
    assert "yL@a" in str(broken["message"]) and "成對" in str(broken["message"])
    assert str(broken["message"]).startswith("帳本前段最後一列（重播與接續都從這一點開始）")
    assert broken["ledger_unchanged"] is True and broken["result_written"] is False


def test_replay_names_the_last_pre_loop_row(runs: tuple[Path, Record]) -> None:
    from aosr.gradient.ties import TieBroken

    with pytest.raises(TieBroken, match="帳本前段最後一列（重播與接續都從這一點開始）"):
        ledger.read_ledger(runs[0] / "tied-broken" / run.LEDGER_FILE)


class _PastTheGate(Exception):
    """終點那一題自己的記號：走過「結果檔要由帳本重建」那一道關、到了第一個要重算的地方。"""


def test_endpoint_accepts_the_tied_ledgers_at_the_result_gate(runs: tuple[Path, Record],
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """抓終點那一側重建標頭時沒帶綁定表（綁過的搜尋跑終點會在 ``checked_result`` 被拒）：拿探針跑完的有綁那一場，
    真的叫 ``endpoint_run.run_endpoint``，要走過 ``checked_result``、停在緊接著的 ``final_designs``（換成拋記號）。
    真的照跑的：讀 ``project.json`` 與結果檔、起跑設計（``designs_for``）、``checked_result`` 整支（兩本帳重播、重建結果）。"""
    from types import SimpleNamespace

    from aosr.gradient import endpoint_run

    folder = runs[0] / "tied"
    before = {path.name: path.read_bytes() for path in folder.iterdir() if path.name != ENDPOINT_PHASE_FILE}
    scheme = SimpleNamespace(scene=SimpleNamespace(low_frequency_axis="search"))
    operators = SimpleNamespace(mesh_hash="synthetic", physics_identity="synthetic")
    given: list[Ties] = []
    programs: list[object] = []

    def header(model: object, designs: object, settings: object, *, objective_constants: object,
               ties: Ties = (), ranges: object = None, table: object = (),
               program_fingerprint: object = None) -> ledger.MaterialGradientHeader:
        assert not ranges  # 這一場沒寫可調範圍（#1199）：終點照展開過的那一份傳，空的
        given.append(tuple(ties))
        programs.append(program_fingerprint)
        return probe.header(tuple(ties))

    def reached(*args: object, **kwargs: object) -> None:
        raise _PastTheGate

    # 探針的搜尋是合成目標，沒有真的方案檔與替身檔：輸入檢查換成交回假方案（只帶終點要看的低頻軸）、假替身與探針的設定。
    monkeypatch.setattr(endpoint_run, "check_inputs", lambda project, **_: (scheme, object(), probe.settings()))
    # project.json 記的能力表路徑是假的；這兩份只會被交給下面換掉的那幾支。
    monkeypatch.setattr(endpoint_run, "load_capabilities", lambda path: None)
    monkeypatch.setattr(endpoint_run, "load_directivity_defaults", lambda path: None)
    # 原牆本來從方案讀；這裡交探針自編的八片原牆（帳本標頭的原牆摘要就是用它算的）。
    monkeypatch.setattr(endpoint_run, "scene_wall_materials", lambda scheme, **_: probe.kept_patches())
    # 匯出完整模型是重計算；交一個只帶兩格身分的假貨，身分照 project.json 記的。
    monkeypatch.setattr(endpoint_run, "export_operators", lambda scheme, **_: operators)
    # 下面兩支核的是完整模型算子的摘要與座位順序，假算子沒有內容可核。
    monkeypatch.setattr(endpoint_run, "check_operators_digest", lambda project, operators: None)
    monkeypatch.setattr(endpoint_run, "_ordered_operators", lambda operators, model: operators)
    # 評分常數要真的方案與替身才建得出來；這一題只需要它有 constants 這一格。
    monkeypatch.setattr(endpoint_run, "scoring_context", lambda *args, **kwargs: SimpleNamespace(constants=None))
    # 正式的標頭寫入端要真替身的身分三格；換成探針的標頭寫法，**綁定表照終點傳進來的那一份**——這一題考的就是這一格。
    monkeypatch.setattr(endpoint_run, "header_for", header)
    # checked_result 之後第一個呼叫；再往下就是終點的完整解。
    monkeypatch.setattr(endpoint_run, "final_designs", reached)
    with pytest.raises(_PastTheGate):
        endpoint_run.run_endpoint(folder)
    assert given == [TIES]
    # #1468 G乙：重建標頭要照 project.json 記的評分程式指紋傳進來（這一場探針沒記，讀成 None）。
    assert programs == [run.read_project(folder).program_fingerprint]
    # 終點一進第一段就寫段落檔（#1384，網頁顯示跑到哪一段）；這裡守的是結果檔與帳本沒被改寫，段落檔不算。
    assert {path.name: path.read_bytes() for path in folder.iterdir() if path.name != ENDPOINT_PHASE_FILE} == before


def test_resume_rejects_missing_ties_before_creating_the_first_ledger(
        model: ReducedModel, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    from tests.engine.test_material_gradient_cli import _env

    folder = tmp_path / "missing-ties"
    started = _command_line_start(folder, model, request, "floor=x0")
    assert started.returncode == 0, started.stderr
    project = folder / run.PROJECT_FILE
    document = json.loads(project.read_bytes())
    assert document.pop("ties") == [["floor", "x0"]]
    project.write_text(json.dumps(document), encoding="utf-8")
    before = {item.name: item.read_bytes() for item in folder.iterdir() if item.is_file()}
    done = subprocess.run([sys.executable, "-m", "tests.engine._material_gradient_carryover_probe", "resume", str(folder)],
                          env=forward_cpu_pins(_env(folder)), capture_output=True, text=True, timeout=120)
    assert done.returncode != 0, f"接續回 {done.returncode}，帳本已建立：{(folder / run.LEDGER_FILE).exists()}"
    assert "搜尋身分" in done.stderr and "綁定" in done.stderr
    assert {item.name: item.read_bytes() for item in folder.iterdir() if item.is_file()} == before


def test_resume_requires_rebuilt_identity_and_rejects_a_mismatch(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = probe.project(TIES)
    run.write_json_atomic(tmp_path / run.PROJECT_FILE, project)
    case = probe.problem("zero", TIES)
    rebuilt = run.GradientProblem(case.designs, case.settings, case.objective, case.header, case.kept,
                                  case.templates, rebuilt_id=probe.identity())
    assert rebuilt.rebuilt_id != project.gradient_id
    monkeypatch.setattr(run, "load_problem", lambda _: rebuilt)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="搜尋身分不符"):
        run.resume_search(tmp_path, should_stop=None)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
    assert inspect.signature(run.GradientProblem).parameters["rebuilt_id"].default is inspect.Parameter.empty


def _set_cell(row: Record, names: Sequence[str], name: str, value: float) -> None:
    cast(list[str], row["theta_hex"])[names.index(name)] = value.hex()


def _write_rows(path: Path, header: ledger.MaterialGradientHeader | templates.TemplateHeader, rows: Sequence[Record]) -> None:
    content = [header.model_dump_json(), *(json.dumps(row, ensure_ascii=False) for row in rows)]
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def _resume_templates(folder: Path, case: run.GradientProblem) -> None:
    from aosr.gradient.template_segment import resume_template_rounds

    base = folder / run.LEDGER_FILE
    header, rows = ledger.read_ledger(base, expected_header=case.header)
    expected = run.template_header_for(header, case.settings, case.kept, base_ledger_sha256=run.file_sha256(base))
    resume_template_rounds(case.templates, folder / run.TEMPLATES_FILE, expected, run.template_start(header, rows))


def _chosen_rows(rows: list[Record], decision: Record) -> tuple[Record, Record]:
    accepted = cast(Record, decision["decision"])["accepted"]
    phase = "baseline_retune" if accepted is None else "candidate_retune"
    end = next(row for row in reversed(rows) if row["round"] == decision["round"] and row["phase"] == phase
               and row["candidate"] == accepted)
    return end, decision


def test_template_resume_preserves_partial_round_when_start_breaks_ties(runs: tuple[Path, Record], tmp_path: Path) -> None:
    from aosr.gradient.ties import TieBroken

    folder = tmp_path / "partial"
    probe._cut(runs[0] / "tied", folder, probe._after_first_decision("template_decision"), run.TEMPLATES_FILE)
    path = folder / run.TEMPLATES_FILE
    header, _ = templates.read_template_ledger(path)
    rows = _rows(path)
    decision = next(row for row in rows if row["phase"] == "template_decision")
    assert rows[-1]["phase"] == "quick_score" and rows[-1]["round"] != decision["round"]
    setting = probe.settings()
    for row in _chosen_rows(rows, decision):
        _set_cell(row, cast(list[str], row["variable_names"]), "yL@a.layer1.thickness_m",
                  setting.family_by_id("glass_wool_96k").thicknesses_m[1])
    _write_rows(path, header, rows)
    before = path.read_bytes()
    with pytest.raises(TieBroken, match="成對.*y0@a.*yL@a"):
        _resume_templates(folder, probe.problem("bowl", TIES))
    assert path.read_bytes() == before, "拒收前截掉了下一輪的快速評分列"


def test_template_resume_checks_decision_feasibility_before_truncating(
        runs: tuple[Path, Record], tmp_path: Path) -> None:
    folder = tmp_path / "partial-infeasible"
    probe._cut(runs[0] / "tied", folder, probe._after_first_decision("template_decision"), run.TEMPLATES_FILE)
    path = folder / run.TEMPLATES_FILE
    header, _ = templates.read_template_ledger(path)
    rows = _rows(path)
    decision = next(row for row in rows if row["phase"] == "template_decision")
    assert decision["stop_reason"] is None
    assert rows[-1]["phase"] == "quick_score" and rows[-1]["round"] != decision["round"]
    case = probe.problem("bowl", TIES)
    surfaces = tuple((face, preset) for face, preset in cast(list[tuple[str, str | None]], decision["surfaces"]))
    designs = rounds.designs_for_surfaces(surfaces, case.templates)
    names = search.design_names(designs)
    left, right = (f"{face}.layer1.thickness_m" for face in TIES[0])
    _, upper = search.design_bounds(designs)
    assert upper[names.index(left)] == upper[names.index(right)]
    outside = math.nextafter(upper[names.index(left)], math.inf)
    for row in _chosen_rows(rows, decision):
        _set_cell(row, names, left, outside)
        _set_cell(row, names, right, outside)
    _write_rows(path, header, rows)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="θ 超出盒界"):
        _resume_templates(folder, case)
    assert path.read_bytes() == before, "拒收前截掉了下一輪的快速評分列"


def _replay(folder: Path, header: ledger.MaterialGradientHeader, template: templates.TemplateHeader) -> run.GradientResult:
    return run.result_from_ledger(folder, probe.settings(), probe.kept_patches(), expected_header=header,
                                  expected_template_header=template)


@pytest.mark.parametrize("file", (run.LEDGER_FILE, run.TEMPLATES_FILE))
def test_result_replay_rejects_an_interior_row_that_breaks_ties(file: str, runs: tuple[Path, Record], tmp_path: Path) -> None:
    from aosr.gradient.ties import TieBroken

    folder = tmp_path / "replay"
    shutil.copytree(runs[0] / "tied", folder)
    base, template = folder / run.LEDGER_FILE, folder / run.TEMPLATES_FILE
    header, _ = ledger.read_ledger(base)
    template_header, _ = templates.read_template_ledger(template)
    path = folder / file
    rows = _rows(path)
    phase = "descent" if path == base else "baseline_retune"
    segment = [row for row in rows if row["phase"] == phase]
    row = segment[1]
    position = header.variable_names if path == base else cast(list[str], row["variable_names"])
    name = "yL@a.layer2.thickness_m"
    value = float.fromhex(cast(list[str], row["theta_hex"])[position.index(name)])
    _set_cell(row, position, name, math.nextafter(value, math.inf))
    _write_rows(path, header if path == base else template_header, rows)
    if path == base:
        template_header = template_header.model_copy(update={"base_ledger_sha256": run.file_sha256(base)})
        _write_rows(template, template_header, _rows(template))
    with pytest.raises(TieBroken, match=rf"第 {row['step']} 列.*y0@a.*yL@a"):
        _replay(folder, header, template_header)


def test_broken_tie_reaches_worker_process_exit(runs: tuple[Path, Record], tmp_path: Path) -> None:
    from aosr.gradient.worker import EXIT_FAILED
    from tests.engine.test_material_gradient_cli import _env

    folder = tmp_path / "worker"
    shutil.copytree(runs[0] / "tied-broken", folder)
    path = folder / run.LEDGER_FILE
    before = path.read_bytes()
    done = subprocess.run([sys.executable, "-m", "tests.engine._material_gradient_ties_probe", str(folder), "broken-worker"],
                          env=forward_cpu_pins(_env(folder)), capture_output=True, text=True, timeout=120)
    assert done.returncode == EXIT_FAILED, f"工作行程離開碼 {done.returncode}\n{done.stderr}"
    assert "TieBroken" in done.stderr and "yL@a" in done.stderr
    assert json.loads((folder / run.STATUS_FILE).read_bytes())["state"] == "failed"
    assert path.read_bytes() == before and not (folder / run.RESULT_FILE).exists()


@pytest.mark.parametrize("entry", ("resume", "replay"))
def test_closed_template_rejects_cavity_outside_zone_range(entry: str, runs: tuple[Path, Record], tmp_path: Path) -> None:
    from aosr.gradient.depth_fit import ZoneRange

    folder = tmp_path / "ranged"
    shutil.copytree(runs[0] / "tied", folder)
    base, template = folder / run.LEDGER_FILE, folder / run.TEMPLATES_FILE
    header, _ = ledger.read_ledger(base)
    template_header, _ = templates.read_template_ledger(template)
    case = probe.problem("bowl", TIES)
    family = case.settings.family_by_id("glass_wool_48k")
    face = "y0@b"
    zone = ZoneRange(porous_m=(family.thicknesses_m[0], family.thicknesses_m[-1]), cavity_m=(0.0, 0.08))
    ranges = {face: {family.id: zone}}
    header = header.model_copy(update={"ranges": ranges})
    _write_rows(base, header, _rows(base))
    template_header = template_header.model_copy(update={"ranges": ranges, "base_ledger_sha256": run.file_sha256(base)})
    case = case._replace(header=header, templates=case.templates._replace(ranges=ranges))
    rows = _rows(template)
    assert rows[-1]["stop_reason"] is not None and zone.cavity_m is not None
    for row in _chosen_rows(rows, rows[-1]):
        _set_cell(row, cast(list[str], row["variable_names"]), f"{face}.layer2.thickness_m",
                  math.nextafter(zone.cavity_m[-1], math.inf))
    _write_rows(template, template_header, rows)
    before = template.read_bytes()
    with pytest.raises(ValueError, match=rf"θ 超出盒界.*{face}"):
        if entry == "resume":
            _resume_templates(folder, case)
        else:
            _replay(folder, header, template_header)
    assert template.read_bytes() == before


@pytest.mark.parametrize("file", (run.LEDGER_FILE, run.TEMPLATES_FILE))
def test_valid_resume_reproduces_search_files_byte_for_byte(file: str, runs: tuple[Path, Record]) -> None:
    directory = runs[0]
    label = "rounds" if file == run.LEDGER_FILE else "templates"
    assert all((directory / "tied" / name).read_bytes() == (directory / f"tied-resume-{label}" / name).read_bytes()
               for name in probe.FILES)
