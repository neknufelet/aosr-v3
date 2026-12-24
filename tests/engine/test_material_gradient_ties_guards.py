"""綁定表（#1206 第 1 支）修補第一輪的考卷：每一道守衛各一題直接打到它、新程式沒被釘住的四處、重播出結果時的檢查。

場景同 ``test_material_gradient_ties``（探針自編八片，y0@a 與 yL@a 成對；θ 六格，成對的格 (0, 4)、(1, 5)）。
代號（G1～G4、S4、S10、B7、B9、B10、G6）是兩位審查植錯清單裡的刀名：每一題的說明寫它守哪一刀。
第五節是空腔重調走不動時不記假步（#995），借同一個場景：有總深度上限、有綁定，零目標那一場當舊帳本。
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.gradient import material_gradient as search
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import report, run
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient import template_segment
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.fixed_surfaces import designs_with_ranges
from aosr.gradient.material_gradient_ledger import RoundDecision
from aosr.gradient.ties import TieBroken, TieRefused, check_ties_against_start, parse_ties, tied_cells
from aosr.gui.gradient_follow import template_tries
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
from tests.engine import _material_gradient_ties_probe as probe
from tests.engine.test_material_gradient_ties import (
    TIES, Record, _aux, _context, _one_ulp_off, _rows, _shared, _snapped, plain as plain, runs as runs,
)

MIDDLE = probe.MIDDLE_TIES
# 改綁 y0@a＝y0@b 那一場兩本帳的列數（庚二、換樣板）；本機量的，候選從錯的格算就會變。
# 換樣板那本 #995 從 57 改成 42：五段沒有可調參數的重調各拿掉三步假步，其餘每一列不變。
MIDDLE_ROWS = (63, 42)


# ---- 一、守衛 ----

def test_pair_with_different_cell_counts_is_refused() -> None:
    """G1：成對兩片的 θ 格數不同（一片有空腔、一片沒有）時 ``tied_cells`` 要拋錯，不能配出不存在的格號。"""
    lean = rounds.designs_for_surfaces(tuple((name, "glass_wool_24k_50mm" if name == "yL@a" else preset)
                                             for name, preset in rounds.surfaces_of(probe.designs())), _context(TIES))
    with pytest.raises(TieBroken, match="成對的 y0@a 與 yL@a 的 θ 格數不同（2 對 1）"):
        tied_cells(lean, TIES)


def test_jump_refuses_a_candidate_of_the_following_surface() -> None:
    """G2：跳點收到「跟著走那一片」自己的候選要點名拒收（``ValueError``，不是等跳完才被不變量擋）。"""
    designs = probe.designs()
    follower = next(item for item in loop.candidates_from_gradient(_snapped(), np.zeros(6), designs, probe.settings())
                    if item.surface_id == "yL@a")
    with pytest.raises(ValueError, match="候選的面 yL@a 不在設計清單裡，或不是它那一對裡出候選的那一片"):
        loop.apply_candidate(_snapped(), follower, designs, ties=TIES)


def test_replay_refuses_a_candidate_named_after_the_following_surface() -> None:
    """G3：換樣板帳本不帶設定重播時，代號用跟著走那一片、只換它自己的那一列要拒收。"""
    start = rounds.surfaces_of(probe.designs())
    half = cast(templates.TemplateRow, SimpleNamespace(candidate="yL@a->glass_wool_96k", surfaces=tuple(
        (name, "glass_wool_96k_50mm" if name == "yL@a" else preset) for name, preset in start)))
    with pytest.raises(ValueError, match="候選 yL@a->glass_wool_96k 的配置不是起點配置只換那一個單位"):
        templates._swapped_surface(start, half, "第 0 輪", None, TIES)


def test_template_header_refuses_a_tie_onto_a_fixed_surface() -> None:
    """G4：換樣板帳本標頭的綁定片要在起點配置可換的面裡；綁到固定面 yL@b 的表拒收，原樣那一份照收。"""
    header = run.template_header_for(probe.header(TIES), probe.settings(), probe.kept_patches(),
                                     base_ledger_sha256="e" * 64)
    document = header.model_dump()
    assert templates.TemplateHeader.model_validate(document) == header
    with pytest.raises(ValueError, match="綁定表的片 .*yL@b.* 不在起點配置可換的面裡"):
        templates.TemplateHeader.model_validate({**document, "ties": (("y0@a", "yL@b"),)})


def test_resume_check_stops_a_decision_row_that_is_one_ulp_apart() -> None:
    """S4：接續時「該不該繼續」那一支自己就要擋成對不相等的起點（帳本最後一列決定），不等下一輪才擋。"""
    zeros = (0.0,) * len(search.COMPONENT_NAMES)
    start = loop._LoopStart(_one_ulp_off(_snapped()), 0.0, 0.0, zeros, 1, 0, 0)
    decision = cast(RoundDecision, SimpleNamespace(next_round_bound=1))
    with pytest.raises(TieBroken, match="接續起點（帳本最後一列決定）：成對的 y0@a.layer2.thickness_m 與 yL@a.layer2"):
        loop._check_should_continue(decision, start, probe.designs(), probe.settings(), TIES)


def test_pre_loop_never_writes_a_snap_row_with_a_split_pair(runs: tuple[Path, Record]) -> None:
    """S10：開跑前段取規格那一步就要查——取規格那一列是在重調之前寫進帳本的，等重調才擋的話壞的那一列已經落地。
    探針把下降交出來的 θ 換成成對空腔差一個最小浮點單位的（取規格不動空腔）：前段要在取規格拋錯，帳本裡只有下降的列。"""
    presnap = cast(Record, runs[1]["presnap"])
    assert presnap["error"] == "TieBroken" and str(presnap["message"]).startswith("取規格之後：成對的 y0@a.layer2")
    phases = cast(list[str], presnap["phases"])
    assert phases and set(phases) == {"descent"}


# ---- 二、新程式沒被釘住的四處 ----

def test_swap_under_a_depth_cap_projects_both_surfaces_of_the_pair() -> None:
    """B7：換樣板有個案上限時，成對兩片各投一次（只投面序在前那一片，另一片的初值超過上限、整個換法不可行）。
    兩片從沒有空腔的 24K 起跑、上限 0.08，一起換到有空腔的 48K：兩片的厚度與空腔逐位相等、真的被投過。"""
    settings, caps = probe.settings(), {"y0@a": 0.08, "yL@a": 0.08}
    presets = tuple("glass_wool_24k_50mm" if name in ("y0@a", "yL@a") else preset
                    for name, preset in zip(probe.NAMES, probe.PRESETS, strict=True))
    designs = run.designs_for(presets, settings, kept=probe.kept_patches(), fixed_surfaces=probe.FIXED, max_depths=caps,
                              table=run.presets_table())
    check_ties_against_start(TIES, designs, {})
    theta = np.asarray(search.snap_to_specs(search.baseline_theta(designs), designs, TIES).theta, dtype=np.float64)
    context = _context(TIES)._replace(max_depths=caps)
    swapped, moved = rounds.swap(designs, theta, "y0@a", "glass_wool_48k", context)
    names = search.design_names(swapped)
    left = [moved[names.index(f"y0@a.layer{layer}.thickness_m")] for layer in (1, 2)]
    right = [moved[names.index(f"yL@a.layer{layer}.thickness_m")] for layer in (1, 2)]
    assert [value.tobytes() for value in left] == [value.tobytes() for value in right]
    assert left[0] + left[1] <= 0.08 and left[1] < 0.05


@pytest.fixture(scope="module")
def wide(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, Record]:
    """有綁、每輪候選上限 10 的那一場（含截帳本接續）。"""
    return _shared(tmp_path_factory, worker_id, "wide")


@pytest.fixture(scope="module")
def middle(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, Record]:
    """改綁 y0@a 與 y0@b 的那一場：跟著走的 y0@b 後面還有 yL@a。"""
    return _shared(tmp_path_factory, worker_id, "middle")


def test_loop_budget_counts_units_when_the_cap_does_not_hide_it(wide: tuple[Path, Record]) -> None:
    """B9、B10：庚二一輪做完判停、接續時重算的下一輪最壞值都要照單位。每輪候選上限 3 時照單位與照片數截完一樣；
    這一場上限 10：記的下一輪最壞值是照單位的數（成對那一對還能往厚跳時比照片數少一段重調），截一輪接續要收、四個檔逐位相同。"""
    settings = probe.settings().model_copy(update={"candidates": probe.settings().candidates.model_copy(
        update={"max_per_round": 10})})
    designs, segment = probe.designs(), loop.retune_evaluation_bound(settings)
    rows = _rows(wide[0] / "wide" / run.LEDGER_FILE)
    decisions = [row for row in rows if row["phase"] == "round_decision"]
    assert len(decisions) >= 2
    seen = []
    for row in decisions:
        bound = cast(Record, row["decision"])["next_round_bound"]
        if bound is None:
            continue
        theta = np.asarray([float.fromhex(value) for value in cast(list[str], row["theta_hex"])])
        units = len(loop.candidates_from_gradient(theta, np.zeros(6), designs, settings, TIES))
        pieces = len(loop.candidates_from_gradient(theta, np.zeros(6), designs, settings))
        assert bound == 1 + (units + 1) * segment
        seen.append(pieces - units)
    assert seen and max(seen) > 0
    assert cast(Record, wide[1]["wide"])["resumed"] == {"rounds": True, "templates": True}


def test_surface_after_the_following_one_gets_candidates_from_its_own_cells(middle: tuple[Path, Record]) -> None:
    """G6：候選迴圈跳過跟著走那一片時 θ 格號要照樣推進。y0@a=y0@b、後面還有 yL@a：yL@a 往薄一格的位移寫在它自己的格、
    從它自己的厚度算；整條產品路徑兩本帳每一列成對相等、沒有 y0@b 自己的候選、yL@a 照常有候選，帳本列數固定。"""
    designs, settings = probe.designs(), probe.settings()
    theta = np.asarray([0.05, 0.05, 0.05, 0.05, 0.1, 0.05])
    found = loop.candidates_from_gradient(theta, np.asarray([-1.0, 0.0, -1.0, 0.0, 1.0, 0.0]), designs, settings, MIDDLE)
    thinner = next(item for item in found if item.candidate_id == "yL@a:thinner")
    assert thinner.delta[4] == 0.05 - 0.1 and thinner.delta[0] == thinner.delta[2] == 0.0
    assert [item.candidate_id for item in found if item.surface_id != "yL@a"] == ["y0@a:thicker"]
    rows = _rows(middle[0] / "middle" / run.LEDGER_FILE)
    assert all(cast(list[str], row["theta_hex"])[0:2] == cast(list[str], row["theta_hex"])[2:4] for row in rows)
    candidates = {str(row["candidate"]) for row in rows if row["candidate"] is not None}
    assert any(name.startswith("yL@a") for name in candidates) and not any(name.startswith("y0@b") for name in candidates)
    quick = {str(row["candidate"]) for row in _rows(middle[0] / "middle" / run.TEMPLATES_FILE) if row["phase"] == "quick_score"}
    assert any(name.startswith("yL@a") for name in quick) and not any(name.startswith("y0@b") for name in quick)
    assert (len(rows), len(_rows(middle[0] / "middle" / run.TEMPLATES_FILE))) == MIDDLE_ROWS
    assert cast(Record, middle[1]["middle"])["resumed"] == {"rounds": True, "templates": True}


# ---- 三、重播出結果時也檢查 ----

def test_result_rebuild_refuses_a_closed_ledger_whose_pair_differs(runs: tuple[Path, Record], tmp_path: Path) -> None:
    """已收尾、有綁的換樣板帳本，把最後交出去那一點裡 yL@a 的厚度改成另一個合法值（交出它的那幾列與決定列一起改、
    前後一致）：從帳本重播出結果（寫結果檔與終點核結果檔共用的 ``result_from_ledger``）要拋 ``TieBroken``，不寫結果檔。"""
    target = tmp_path / "tampered"
    shutil.copytree(runs[0] / "tied", target)
    path = target / run.TEMPLATES_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines[1:]]
    last = rows[-1]
    cell = last["variable_names"].index("yL@a.layer1.thickness_m")
    handed = [index for index, row in enumerate(rows[:-1])
              if row["theta_hex"] == last["theta_hex"] and row["surfaces"] == last["surfaces"]]
    assert last["theta_hex"][cell] != (0.1).hex()
    for index in (*handed, len(rows) - 1):
        rows[index]["theta_hex"][cell] = (0.1).hex()
    path.write_text("\n".join([lines[0], *(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows)]) + "\n",
                    encoding="utf-8")
    (target / run.RESULT_FILE).unlink()
    with pytest.raises(TieBroken, match=r"換樣板帳本第 \d+ 列：成對的 y0@a.layer1.thickness_m 與 yL@a.layer1"):
        run.write_result(target, probe.problem("bowl", TIES))
    assert not (target / run.RESULT_FILE).exists()


# ---- 四、拒收字句 ----

def test_unknown_surface_code_names_the_pair() -> None:
    """``--tie x0=zz``：代號不認識時要點名是哪一對（照打的順序），不只說哪一片不認識。"""
    with pytest.raises(ValueError, match="綁定 x0=zz：.*面片代號不認識"):
        parse_ties(["x0=zz"])


def test_tied_template_stop_names_the_swap_and_replays_old_wording(tmp_path: Path) -> None:
    """#1207-d：只讓成對兩片換樣板，零目標跑到停止，舊帳本的停止字樣也要能原樣讀回。"""
    case = probe.problem("zero", TIES)
    first, second = TIES[0]
    allowed = {"y0@b": ("glass_wool_48k",)}
    context = case.templates._replace(allowed=allowed)
    header = run.template_header_for(case.header, case.settings, case.kept,
                                     base_ledger_sha256="e" * 64, allowed=allowed)
    origin = templates.TemplateStart(header.initial_surfaces, tuple(float(value).hex() for value in _snapped()),
                                     0.0, 0.0, (0.0,) * len(search.COMPONENT_NAMES))
    path = tmp_path / run.TEMPLATES_FILE
    with jax.enable_x64():
        result = template_segment.run_template_rounds(context, path, header, origin)
    _, rows = templates.read_template_ledger(path, expected_header=header, settings=case.settings, start=origin)
    quick = [row for row in rows if row.phase == "quick_score"]
    retuned = [row for row in rows if row.phase == "candidate_retune"]
    assert result.rounds == 1 and len(quick) == 3
    assert len({row.candidate for row in retuned}) == case.settings.templates.max_per_round
    initial = dict(origin.surfaces)
    assert all({name for name, preset in row.surfaces if preset != initial[name]} == {first, second}
               for row in (*quick, *retuned))

    old_reason = "在本輪已確認的單牆候選與計算預算內，未找到超過改善門檻的方案"
    lines = path.read_bytes().splitlines(keepends=True)
    last = json.loads(lines[-1])
    last["stop_reason"] = old_reason
    lines[-1] = json.dumps(last, ensure_ascii=False).encode("utf-8") + b"\n"
    old_bytes = b"".join(lines)
    path.write_bytes(old_bytes)
    replayed = template_segment.resume_template_rounds(context, path, header, origin)
    assert replayed.stop_reason == old_reason
    assert path.read_bytes() == old_bytes
    assert result.stop_reason == rows[-1].stop_reason == "在本輪已確認的換樣板候選與計算預算內，未找到超過改善門檻的方案"


def test_untied_template_ledger_refuses_tied_stop_without_settings(plain: tuple[Path, Record], tmp_path: Path) -> None:
    header, rows = templates.read_template_ledger(plain[0] / "plain" / run.TEMPLATES_FILE)
    assert not header.ties and rows[-1].stop_reason == rounds.TEMPLATE_STOP_NO_IMPROVEMENT
    last = rows[-1].model_copy(update={"stop_reason": rounds.TEMPLATE_STOP_NO_IMPROVEMENT_TIED})
    path = tmp_path / run.TEMPLATES_FILE
    lines = [header.model_dump_json(), *(row.model_dump_json() for row in (*rows[:-1], last))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="不可記停止原因.*換樣板候選"):
        templates.read_template_ledger(path)


def test_template_resume_checks_ties_at_the_origin_of_an_empty_ledger(tmp_path: Path) -> None:
    case = probe.problem("zero", TIES)
    header = run.template_header_for(case.header, case.settings, case.kept, base_ledger_sha256="e" * 64)
    theta = tuple(float(value).hex() for value in _one_ulp_off(_snapped()))
    origin = templates.TemplateStart(header.initial_surfaces, theta, 0.0, 0.0, (0.0,) * len(search.COMPONENT_NAMES))
    path = tmp_path / run.TEMPLATES_FILE
    templates.create_template_ledger(path, header)
    before = path.read_bytes()
    with pytest.raises(TieBroken, match="^換樣板接續或開跑的起點：成對"):
        template_segment.resume_template_rounds(case.templates, path, header, origin)
    assert path.read_bytes() == before


def test_tied_large_finite_gradients_stop_at_the_lower_bound() -> None:
    """#1207-e：線性目標的兩格單精度梯度都是 3e38，成對平均仍是原值，投影後在下界停住。"""
    slope = jnp.full(2, 3e38, dtype=jnp.float32)

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        value = jnp.sum(slope * theta)
        return value, _aux(value)

    start = jnp.zeros_like(slope)
    bounds = (np.zeros(2), np.ones(2))
    settings = probe.settings().descent
    untied = search.projected_descent(objective, start, bounds, settings, limits=())
    assert untied.stop_reason == search.STOP_GRADIENT
    cells = ((0, 1),)
    result = search.projected_descent(objective, start, bounds, settings, limits=(), tied_cells=cells)
    assert result.stop_reason == search.STOP_GRADIENT
    assert len(result.steps) == 1 and result.steps[0].gradient_norm == 0.0
    _, averaged = search.tied_evaluator(search.compiled_evaluator(objective), cells)(start)
    assert np.asarray(averaged).tobytes() == np.asarray(slope).tobytes()


def test_tied_gradient_mean_preserves_ordinary_float_bits() -> None:
    """#1207-e 控制組：一般數值維持原本先加後除的位元，相等兩格與沒有配對的格也保持原樣。"""
    raw = np.asarray([0.1, 0.7, -3.25, -3.25, -0.0, -0.0, 11.0], dtype=np.float32)
    cells = ((0, 1), (2, 3), (4, 5))

    def evaluate(theta: jax.Array) -> tuple[tuple[jax.Array, GradientObjectiveArrays], jax.Array]:
        return (theta[0], _aux(theta[0])), jnp.asarray(raw)

    _, got = search.tied_evaluator(evaluate, cells)(jnp.zeros_like(jnp.asarray(raw)))
    expected = raw.copy()
    expected[:2] = (raw[0] + raw[1]) / 2
    assert np.asarray(got).tobytes() == expected.tobytes()


@pytest.mark.parametrize("omitted", ("cavity", "family"))
def test_tie_accepts_matching_effective_zone_ranges(omitted: str) -> None:
    """#1224-b：空腔或整族沒寫時繼承材料頁，另一區明寫同值仍可綁，非起跑家族確實收窄仍拒收。"""
    settings = probe.settings()
    first, second = TIES[0]
    family = settings.family_by_id("glass_wool_48k")
    other = settings.family_by_id("glass_wool_96k")
    low, middle = family.thicknesses_m[:2]
    narrow = ZoneRange(porous_m=(low, middle))
    explicit = ZoneRange(porous_m=narrow.porous_m, cavity_m=family.cavity_range_m)
    left = {family.id: narrow}
    same = {first: left, second: left.copy()}
    designs = designs_with_ranges(probe.designs(), settings, same)
    check_ties_against_start(TIES, designs, {}, same, settings=settings)

    other_low, other_middle, other_high = other.thicknesses_m
    different = {**left, other.id: ZoneRange(porous_m=(other_low, other_middle))}
    with pytest.raises(TieRefused, match="可調範圍不同"):
        check_ties_against_start(TIES, designs, {}, {first: left, second: different}, settings=settings)

    right = ({family.id: explicit} if omitted == "cavity"
             else {**left, other.id: ZoneRange(porous_m=(other_low, other_high))})
    equivalent = {first: left, second: right}
    designs = designs_with_ranges(probe.designs(), settings, equivalent)
    check_ties_against_start(TIES, designs, {}, equivalent, settings=settings)


# ---- 五、重調走不動就停，不記假步（#995） ----
# 走不動＝投影後每一格都跟原來相同。自編設定的重調上限是 3 步、起始步長 0.01、步長下限 1e-6。

RETUNE = probe.settings()
CAVITIES = [1, 3, 5]
Slopes = tuple[float, float, float, float, float, float]
DOWN: Slopes = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
UP: Slopes = (0.0, -1.0, 0.0, -1.0, 0.0, -1.0)


def _retune(objective: search.ChainObjective, start: NDArray[np.float32], ties: probe.Ties) -> search.DescentResult:
    result = search.retune_cavities(objective, start, probe.designs(), RETUNE, ties=ties)
    assert search.is_feasible(result.theta, probe.designs())
    assert result.theta.tobytes() == np.asarray(result.steps[-1].theta, dtype=np.float32).tobytes()
    return result


def _linear(slopes: Slopes) -> search.ChainObjective:
    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        value = 1.0 + jnp.sum(jnp.asarray(slopes, dtype=theta.dtype) * theta)
        return value, _aux(value)

    return cast(search.ChainObjective, objective)


def _wall(side: str) -> NDArray[np.float32]:
    """三片厚度 0.1、空腔貼在重調盒界的一邊：``low`` 是 0；``cap`` 是總深度上限 0.3 收出來的 0.2，不是家族的 0.25。"""
    start = np.asarray([0.1, 0.05] * 3, dtype=np.float32)
    lower, upper = search.retune_bounds(start, probe.designs())
    start[CAVITIES] = (lower if side == "low" else upper)[CAVITIES]
    if side == "cap":
        assert np.all(start[CAVITIES] < 0.21)
    return start


@pytest.mark.parametrize("ties", ((), TIES), ids=("untied", "tied"))
@pytest.mark.parametrize("side, slopes", (("low", DOWN), ("cap", UP), ("cap", (0.0,) * 6)), ids=("low", "depth_cap", "flat"))
def test_retune_that_cannot_move_from_the_start_takes_no_step(side: str, slopes: Slopes, ties: probe.Ties) -> None:
    """#995 起點就走不動（貼下界、貼總深度上限、整片平的）：0 步、只求起點那一次、位置與數值原樣、停在「步長到下限」。"""
    start, objective = _wall(side), _linear(slopes)
    result = _retune(objective, start, ties)
    assert (len(result.steps) - 1, result.evaluations, result.stop_reason) == (0, 1, search.STOP_STEP)
    assert result.final_trial_step < RETUNE.descent.min_step
    assert result.theta.tobytes() == start.tobytes()
    assert result.steps[0].value == float(objective(jnp.asarray(start))[0])


@pytest.mark.parametrize("ties", ((), TIES), ids=("untied", "tied"))
@pytest.mark.parametrize("side, slopes, inward", (("low", DOWN, 1.0), ("cap", UP, -1.0)), ids=("low", "depth_cap"))
def test_retune_keeps_real_steps_and_drops_the_ones_that_stay_put(
        side: str, slopes: Slopes, inward: float, ties: probe.Ties) -> None:
    """#995 離界一步半：真的走兩步到界，第三步走不動。兩步都留著、每一列都有動、求值剛好 3 次、停在「步長到下限」。"""
    edge = _wall(side)
    start = edge.copy()
    start[CAVITIES] += np.float32(inward * 1.5 * RETUNE.descent.initial_step)
    result = _retune(_linear(slopes), start, ties)
    assert (len(result.steps) - 1, result.evaluations, result.stop_reason) == (2, 3, search.STOP_STEP)
    assert result.final_trial_step < RETUNE.descent.min_step
    assert result.theta.tobytes() == edge.tobytes()
    assert all(after.theta != before.theta and after.value < before.value
               for before, after in zip(result.steps, result.steps[1:], strict=False))


def test_retune_whose_paired_gradients_cancel_takes_no_step() -> None:
    """#995 綁定的兩片斜率一正一負、平均是零，第三片不受力：空腔在盒子中間也走不動，要當成 0 步。"""
    start = np.asarray([0.1, 0.05] * 3, dtype=np.float32)
    result = _retune(_linear((0.0, 1.0, 0.0, 0.0, 0.0, -1.0)), start, TIES)
    assert (len(result.steps) - 1, result.evaluations, result.stop_reason) == (0, 1, search.STOP_STEP)
    assert result.theta.tobytes() == start.tobytes()


def test_retune_rejecting_real_trials_never_accepts_the_one_that_rounds_to_nothing() -> None:
    """#995 真的有動的試探全部變差、都不收；步長縮到位移小於一個單精度間距時位置沒變，不能反而被收成一步。
    有動的那幾次照樣算求值次數（這裡數得出來）。"""
    start = np.asarray([0.1, 0.05] * 3, dtype=np.float32)
    slope, anchor = np.float32(1.0e-4), jnp.asarray(start)

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        shift = (theta - anchor)[jnp.asarray(CAVITIES)]
        value = jnp.sum(slope * shift) + 1.0e6 * jnp.sum(shift * shift)
        return value, _aux(value)

    moving, trial = 0, RETUNE.descent.initial_step
    while trial >= RETUNE.descent.min_step:
        moving += bool(start[1] - np.float32(trial) * slope != start[1])
        trial *= RETUNE.descent.backtrack_ratio
    assert 0 < moving < loop.line_search_trials(RETUNE.descent)
    result = _retune(cast(search.ChainObjective, objective), start, TIES)
    assert (len(result.steps) - 1, result.evaluations, result.stop_reason) == (0, 1 + moving, search.STOP_STEP)
    assert result.theta.tobytes() == start.tobytes()


@pytest.mark.parametrize("ties, moving", (((), 3), ((), 5), (TIES, 3)), ids=("untied_second", "untied_third", "tied_second"))
def test_retune_moves_the_later_cavity_while_the_first_one_is_stuck(ties: probe.Ties, moving: int) -> None:
    """#995 第一個空腔貼在下界走不動、後面的空腔離界一步半：要看全部空腔有沒有動，不能只看第一個。後面那個真的走兩步到界
    （第一步剛好一個起始步長、第二步被界截短），其餘每一格原樣；第三步全部走不動，求值剛好 3 次、停在「步長到下限」。"""
    edge = _wall("low")
    start = edge.copy()
    start[moving] = np.float32(1.5 * RETUNE.descent.initial_step)
    result = _retune(_linear(DOWN), start, ties)
    first = start.copy()
    first[moving] = start[moving] - np.float32(RETUNE.descent.initial_step)
    assert first[moving] > 0.0
    assert [np.asarray(step.theta, dtype=np.float32).tobytes() for step in result.steps] == [
        start.tobytes(), first.tobytes(), edge.tobytes()]
    assert (result.evaluations, result.stop_reason) == (3, search.STOP_STEP)
    assert result.theta.tobytes() == edge.tobytes()


def test_ordinary_descent_still_evaluates_and_counts_a_trial_that_rounds_to_nothing() -> None:
    """#995 只改重調段：一般下降（取規格之前那一段）有動的試探都變差、步長縮到位移小於半個單精度間距時，照主線的老樣子
    求值、收成一步，走到步數上限。用的是「不綁、沒有總深度上限」的合成一格，梯度 0.02 大於停止門檻 0.01，不會先停。"""
    settings = RETUNE.descent
    start, slope = np.asarray([1.0], dtype=np.float32), np.float32(0.02)
    assert settings.gradient_norm_stop < slope

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        shift = theta - jnp.asarray(start)
        value = jnp.sum(slope * shift) + 1.0e7 * jnp.sum(shift * shift)
        return value, _aux(value)

    tried, trial = 0, settings.initial_step
    while start[0] - np.float32(trial) * slope != start[0]:
        tried += 1
        trial *= settings.backtrack_ratio
    assert tried > 0 and trial >= settings.min_step
    bounds = (np.asarray([0.0], dtype=np.float32), np.asarray([2.0], dtype=np.float32))
    result = search.projected_descent(cast(search.ChainObjective, objective), start, bounds, settings, limits=())
    assert (len(result.steps) - 1, result.stop_reason) == (settings.max_steps, search.STOP_MAX_STEPS)
    assert result.evaluations == 1 + settings.max_steps * (tried + 1)
    assert [step.step_size for step in result.steps] == [0.0] + [trial] * settings.max_steps
    assert result.theta.tobytes() == start.tobytes()


# 零目標那一場在併進 #995、#1795 之前的摘要（每段重調都含三步假步、沒有超線旗標），只當「舊帳本」用。#2142 換低頻分數時從主線
# 7d73a450 那組重釘過（提交 f7815161a），差別只有版本號、分數常數、低頻三格的欄名與正負號的零。
OLD_PLAIN_DIGESTS = {
    "project.json": "bf188a0935359f21186e7d496231f3818ae5206390d63b27683d301fa5a5cd7a",
    "ledger.jsonl": "919858fb6951e1ac55793894b197882ffb4f949eae98b23c540fc60d260144c2",
    "templates.jsonl": "34448be4c274195afe255cde65e18b835fb2dc1bdcc11531d8fea872a2064ece",
    "result.json": "f84a48b3b3d9de5e3e4542fb59c78881b68c36a164cd1dc248e58fe74b86ac92"}


def _drop_floor_flags(row: Record) -> None:
    """拿掉 #1795 多記的超線旗標（每一列、決定的基準、每個可估的候選）；這一場恆為零、從沒超線，記的都要是「沒超線」。"""
    assert row.pop("matching_floor_breached") is False
    decision = cast(Record | None, row["decision"])
    if decision is None:
        return
    outcomes = cast(list[Record], decision["outcomes"])
    if outcomes:
        assert decision.pop("baseline_floor_breached") is False
    for outcome in outcomes:
        assert outcome.pop("matching_floor_breached") is False


def _back_to_old(path: Path, base_sha256: str | None = None) -> None:
    """把一本帳還原成 #995、#1795 之前的樣子，只做兩件事：拿掉超線旗標；0 步停掉的重調段補回走滿上限的假步
    （同一點、起始步長、每步求值一次）。跟著變的只有列號、停止原因與最後試的步長、求值次數與累計，換樣板帳本另記
    它依據的那本帳的摘要。"""
    first, *lines = path.read_text(encoding="utf-8").splitlines()
    header, rows, spent, total = json.loads(first), [], 0, 0
    if base_sha256 is not None:
        header["base_ledger_sha256"] = base_sha256
    initial, limit = RETUNE.descent.initial_step, RETUNE.retune.steps
    for row in map(json.loads, lines):
        _drop_floor_flags(row)
        if row["phase"].endswith("retune") and row["step_size"] == 0.0 and row["stop_reason"] == search.STOP_STEP:
            open_row = {**row, "stop_reason": None, "final_trial_step": None, "evaluations": None}
            rows += [open_row, *({**open_row, "step_size": initial} for _ in range(limit - 1))]
            row = {**row, "step_size": initial, "stop_reason": search.STOP_MAX_STEPS, "final_trial_step": initial,
                   "evaluations": 1 + limit}
            spent += limit if row["round"] is not None else 0
        if row["decision"] is not None:
            total += row["decision"]["round_evaluations"] + spent
            row["decision"].update(round_evaluations=row["decision"]["round_evaluations"] + spent, total_evaluations=total)
            spent = 0
        rows.append(row)
    documents = [header, *({**row, "step": index} for index, row in enumerate(rows))]
    path.write_text("".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in documents),
                    encoding="utf-8")


def test_ledgers_with_fake_steps_differ_only_by_them_and_still_open(plain: tuple[Path, Record], tmp_path: Path) -> None:
    """#995、#1795 舊帳本照樣能用：拿掉超線旗標、把假步補回去，兩本帳要逐位等於以前釘的摘要（差別只有這兩件）；拿這份舊帳本重播結果、接續、
    給結果頁列換樣板試過什麼，都讀得開、結果檔逐位同舊、帳本一個位元組都不改。"""
    old = tmp_path / "old"
    shutil.copytree(plain[0] / "plain", old)
    _back_to_old(old / run.LEDGER_FILE)
    _back_to_old(old / run.TEMPLATES_FILE, run.file_sha256(old / run.LEDGER_FILE))
    (old / run.RESULT_FILE).unlink()
    run.write_result(old, probe.problem("zero"))

    def digests() -> dict[str, str]:
        return {name: hashlib.sha256((old / name).read_bytes()).hexdigest() for name in OLD_PLAIN_DIGESTS}

    assert digests() == OLD_PLAIN_DIGESTS
    probe._resume(old, probe.problem("zero"))
    assert digests() == OLD_PLAIN_DIGESTS
    assert template_tries(old, {}) == template_tries(plain[0] / "plain", {}) != []


def test_report_does_not_say_a_stuck_retune_repeats_the_same_point(plain: tuple[Path, Record]) -> None:
    """#995 之後走不動就停：換過去那面沒有可重調的變數時，報告不准再說「同一點重複求值」，也不准說只調空腔
    （槽寬、槽距這類不佔深度的連續參數也會調）；「無可重調變數」照留。"""
    rows = templates.read_template_ledger(plain[0] / "plain" / run.TEMPLATES_FILE)[1]
    lines = [line for line in report._template_round_lines(rows, True) if report.RETUNED in line and report.NOT_RETUNABLE in line]
    assert lines
    assert all("重複求值" not in line and "重調只調整其他面的可調參數，走不動就停" in line for line in lines)
