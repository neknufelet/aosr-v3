"""直解換樣板一輪一輪怎麼走（#2216）：超過門檻才換、交出重調過的那一點、停在哪、帳本逐格讀得回、斷在哪一列都接得上。

輪與帳本是產品那一套（換樣板帳本 v5），只有分數是手算得出的二次式：``x0`` 換 24K 一定好 1、天花板不貼一定好 0.6，
其餘換法只差遠小於門檻的零頭。改列、改標頭那幾題都先核過原本讀得回。
"""
from __future__ import annotations

import gc
import hashlib
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NoReturn, cast

import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import TypeAdapter

from aosr.config.material_gradient import MaterialGradientSettings
from aosr.geometry.shoebox import Wall
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient import template_rules as rules
from aosr.gradient import template_segment as segment
from aosr.gradient.descent import STOP_MAX_STEPS, STOP_SMALL_GAIN, STOP_STEP, KinkedObjective, SearchStopped
from aosr.gradient.start_config import presets_table
from aosr.gradient.surface_design import SurfaceDesign
from aosr.materials.library import LibraryEntry
from aosr.materials.search_library import LibraryPreset, with_user_materials
from tests.engine import _direct_engine_cases as case
from tests.engine._material_gradient_cases import GAP50, _presets

NOT_FOUND = "在本輪已確認的單牆候選與計算預算內，未找到超過改善門檻的方案"
FACES = tuple(wall.wall_name() for wall in Wall.all())
BARE = [(face, None) for face in FACES]
# 每面只留一兩個去處：每一個列界各接續一次也只要幾秒。
SWAPS = {"floor": ("none",), "ceiling": ("glass_wool_48k", "none"), "x0": ("glass_wool_48k", "glass_wool_24k"),
         **{face: ("glass_wool_48k",) for face in ("xL", "y0", "yL")}}


@pytest.fixture(autouse=True)
def _double_precision() -> object:
    with case.doubles():
        yield


def _hand_bound(settings: MaterialGradientSettings, quick: int) -> int:
    """考卷自己數的一輪最壞求值次數：快速評分每個一次；基準與前 min(N, 快速評分數) 個候選各一段重調，
    每段起點 1 次＋步數 × 每步最多試探數。"""
    descent = settings.descent
    trials = sum(1 for power in range(200) if descent.initial_step * descent.backtrack_ratio**power >= descent.min_step)
    return quick + (min(settings.templates.max_per_round, quick) + 1) * (1 + settings.retune.steps * trials)


def _counting_stop(checks: list[int], stop_at: int | None = None) -> Callable[[], bool]:
    """數查了幾次停止；第 ``stop_at`` 次查時叫停。"""
    def should_stop() -> bool:
        checks[0] += 1
        return stop_at is not None and checks[0] == stop_at
    return should_stop


def _listed(allowed: Mapping[str, tuple[str, ...]], **more: object) -> case.TemplateCase:
    """只准換 ``allowed`` 那幾個目標的一題；標頭記同一份清單。"""
    return case.TemplateCase(context={"allowed": allowed}, header={"allowed_targets": allowed}, **more)  # type: ignore[arg-type]  # expires=2027-12-31 reason=其餘關鍵字原樣轉交夾具


class Run:
    """跑完的一場：題目、帳本路徑、交回的結果、求值次數與查停止的次數。"""

    def __init__(self, made: case.TemplateCase, path: Path) -> None:
        self.made, self.path, checks = made, path, [0]
        before = made.counter[0]
        self.result = made.run(path, should_stop=_counting_stop(checks))
        self.calls, self.checks = made.counter[0] - before, checks[0]
        self.rows = made.read(path)

    def blocks(self) -> list[list[templates.TemplateRow]]:
        found: dict[int, list[templates.TemplateRow]] = {}
        for row in self.rows:
            found.setdefault(row.round, []).append(row)
        return [found[key] for key in sorted(found)]


BUDGET = _hand_bound(case.settings_with(), 18)
CASES: Mapping[str, Callable[[], case.TemplateCase]] = {
    "main": case.TemplateCase,
    "listed": lambda: _listed(SWAPS),
    "max_rounds": lambda: case.TemplateCase({"templates": {"max_rounds": 1}}),
    "budget_fit": lambda: case.TemplateCase({"templates": {"max_evaluations": BUDGET}}),
    "budget_closed": lambda: case.TemplateCase({"templates": {"max_evaluations": BUDGET - 1}}),
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Run]:
    """五種收尾各跑一場；考卷只讀，要改先抄走。"""
    folder = tmp_path_factory.mktemp("templates")
    with case.doubles():
        return {name: Run(build(), folder / f"{name}.jsonl") for name, build in CASES.items()}


def _phase(rows: Sequence[templates.TemplateRow], phase: str) -> list[templates.TemplateRow]:
    return [row for row in rows if row.phase == phase]


def _decision(row: templates.TemplateRow) -> templates.TemplateDecision:
    assert row.decision is not None
    return row.decision


# ---- 誰被接受、交出去的是哪一點 ----

def test_only_the_best_above_the_threshold_is_accepted_and_the_retuned_point_is_handed_over(runs: dict[str, Run]) -> None:
    """接受的是改善最大而且超過門檻的那一個，交出去的是它重調完的末點（不是快速評分那一點）；沒人過門檻就交出重調過的
    基準。下一輪從交出去的點開始。"""
    run = runs["main"]
    threshold, blocks, accepted, moved = run.made.settings.candidates.improvement_threshold, run.blocks(), [], []
    for index, block in enumerate(blocks):
        closing, decision = block[-1], _decision(block[-1])
        baseline = _phase(block, "baseline_retune")
        assert decision.baseline_value == baseline[-1].value
        for outcome in decision.outcomes:
            assert outcome.value is not None and outcome.improvement == decision.baseline_value - outcome.value
        best = max(decision.outcomes, key=lambda item: float(item.improvement or 0.0))
        expected = best.candidate if float(best.improvement or 0.0) > threshold else None
        assert decision.accepted == expected
        chosen = baseline if expected is None else [row for row in _phase(block, "candidate_retune") if row.candidate == expected]
        assert (closing.surfaces, closing.theta_hex, closing.value) == (chosen[-1].surfaces, chosen[-1].theta_hex, chosen[-1].value)
        moved.append(chosen[-1].theta_hex != chosen[0].theta_hex)
        if index + 1 < len(blocks):
            following = _phase(blocks[index + 1], "baseline_retune")[0]
            assert (following.surfaces, following.theta_hex) == (closing.surfaces, closing.theta_hex)
        accepted.append(decision.accepted)
    assert accepted == ["x0->glass_wool_24k", "ceiling->none", None] and moved[0]


def test_an_improvement_equal_to_the_threshold_is_not_accepted() -> None:
    """同一輪最好的改善是 X：門檻設 X 不接受，設成比 X 小一個浮點數就接受。"""
    found = _listed(SWAPS).one_round()
    best = max(float(item.improvement or 0.0) for item in found.retuned)

    def with_threshold(threshold: float) -> rounds.TemplateRoundResult:
        made = _listed(SWAPS, override={"candidates": {"improvement_threshold": threshold}})
        again = made.one_round()
        assert max(float(item.improvement or 0.0) for item in again.retuned) == best
        return again

    equal, below = with_threshold(best), with_threshold(float(np.nextafter(best, 0.0)))
    assert (equal.accepted, equal.stop_reason) == (None, NOT_FOUND)
    assert below.accepted is not None and (below.accepted.quick.candidate_id, below.stop_reason) == ("x0->glass_wool_24k", None)


def test_evaluations_equal_the_calls_made_and_stay_within_the_bound(runs: dict[str, Run]) -> None:
    """帳本記的次數＝目標真的被叫的次數＝求值前查停止的次數；一輪不超過手算的最壞值。"""
    run = runs["main"]
    assert run.calls == run.checks == run.result.evaluations == sum(_decision(row).round_evaluations for row in _phase(run.rows, "template_decision"))
    made = case.TemplateCase()
    before = made.counter[0]
    single = made.one_round()
    assert (len(single.quick), len(single.retuned), single.bound) == (18, 3, BUDGET)
    assert made.counter[0] - before == single.evaluations <= BUDGET


@pytest.mark.parametrize("better", (True, False), ids=("accept", "reject"))
def test_a_round_lets_go_of_the_discarded_objectives(better: bool) -> None:
    """一輪結束後，落選候選的目標（求解資源掛在它身上）沒有人再抓著；交出來的那一份還叫得動。"""
    made = _listed(SWAPS, offsets={"x0->glass_wool_24k": -1.0 if better else 1.0})
    alive: list[weakref.ReferenceType[KinkedObjective]] = []

    def factory(designs: tuple[SurfaceDesign, ...]) -> KinkedObjective:
        built = case.bowl_for(designs, wool=0.05, template=True,
                              offset=made.offsets["x0->glass_wool_24k"] * (dict(rounds.surfaces_of(designs))["x0"] == "glass_wool_24k_50mm")).objective()
        alive.append(weakref.ref(built))
        return built

    point = made.point()
    first = factory(point.designs)
    result = rounds.template_round(first, point, made.context._replace(objective_for=factory), budget_left=10**6)
    gc.collect()
    left = [found for found in (ref() for ref in alive) if found is not None]
    assert (result.accepted is not None) is better and (result.objective is first) is not better
    assert len(alive) == 1 + len(result.quick) and len(result.quick) == len(result.retuned) == 2  # 進重調的用快速評分那一份，不重建
    assert {id(found) for found in left} == {id(first), id(result.objective)}
    assert np.isfinite(float(result.objective(jnp.asarray(result.point.theta))[0]))


def test_only_the_front_runners_of_the_quick_look_are_kept() -> None:
    """快速評分只留目前排前幾名的那幾份目標：後來被擠掉的當場放掉，不等整輪評完；進重調的就是留著的那幾份（#2286）。"""
    made = case.TemplateCase()
    alive, most = list[weakref.ReferenceType[KinkedObjective]](), list[int]()

    def factory(designs: tuple[SurfaceDesign, ...]) -> KinkedObjective:
        gc.collect()
        most.append(sum(ref() is not None for ref in alive))
        built = made.factory(designs)
        made.made.clear()  # 夾具自己那一份記錄不算
        alive.append(weakref.ref(built))
        return built

    point = made.point()
    result = rounds.template_round(factory(point.designs), point, made.context._replace(objective_for=factory), budget_left=10**6)
    top = made.settings.templates.max_per_round
    assert len(result.quick) > 2 * top and len(result.retuned) == top
    assert len(alive) == 1 + len(result.quick) and max(most) == 1 + top  # 目前配置那一份，加前幾名
    assert [item.quick for item in result.retuned] == list(rounds.ranked(result.quick, top))


# ---- 停在哪 ----

def test_without_an_alternative_no_round_is_opened(tmp_path: Path) -> None:
    """六面不貼而且沒有任何家族：不開輪、不求值，帳本一列決定寫明「沒有可換的樣板」、不記下一輪最壞值。"""
    made = _bare(offsets={"floor->none": 4.25})
    before = made.counter[0]
    result = made.run(tmp_path / "templates.jsonl")
    assert (result.stop_reason, result.rounds, result.evaluations, made.counter[0]) == ("沒有可換的樣板", 1, 0, before)
    rows = made.read(tmp_path / "templates.jsonl")
    assert len(rows) == 1 and (_decision(rows[0]).quick_count, _decision(rows[0]).next_round_bound, rows[0].value) == (0, None, 4.25)


def _bare(offsets: Mapping[str, float]) -> case.TemplateCase:
    """六面不貼、設定檔沒有家族（載入器不收空的家族清單，所以跳過驗證）：沒有任何可換的目標。"""
    made = case.TemplateCase(surfaces=BARE, offsets=offsets)
    settings = made.settings.model_copy(update={"family": ()})
    made.settings, made.context = settings, made.context._replace(settings=settings)
    made.header = case.template_header(settings, made.surfaces, made.kept)
    return made


def test_the_round_limit_stops_after_an_accepted_round(runs: dict[str, Run]) -> None:
    """上限 1 輪：第 0 輪接受之後就停、寫「輪數到上限」，不記下一輪最壞值。"""
    rows = runs["max_rounds"].rows
    decisions = _phase(rows, "template_decision")
    assert len(decisions) == 1 and rows[-1].stop_reason == "換樣板輪數到上限"
    assert (_decision(rows[-1]).accepted, _decision(rows[-1]).next_round_bound) == ("x0->glass_wool_24k", None)


def test_the_budget_stops_after_a_round_when_the_next_does_not_fit(runs: dict[str, Run]) -> None:
    """預算恰等於一輪最壞值：第 0 輪開得了，做完再加一輪就超過，停在求值上限，記的數字對得上。"""
    last = runs["budget_fit"].rows[-1]
    decision = _decision(last)
    assert (last.stop_reason, last.round, decision.next_round_bound) == ("換樣板求值到上限", 0, BUDGET)
    assert decision.accepted is not None and decision.total_evaluations <= BUDGET < decision.total_evaluations + BUDGET


def test_the_budget_stops_before_the_first_round_when_it_does_not_fit(runs: dict[str, Run]) -> None:
    """預算比一輪最壞值少 1：第 0 輪不開、不求值，交出原樣的起點。"""
    run = runs["budget_closed"]
    start, row = run.made.start, run.rows[0]
    assert len(run.rows) == 1 and run.calls == 0
    assert (row.stop_reason, _decision(row).quick_count, _decision(row).total_evaluations) == ("換樣板求值到上限", 0, 0)
    assert (row.surfaces, row.theta_hex, row.value) == (start.surfaces, start.theta_hex, start.value)


def test_without_an_improvement_the_retuned_baseline_is_handed_back(runs: dict[str, Run]) -> None:
    """最後一輪沒人過門檻：交回重調過的原配置，停止原因照老闆的話，不說排除了換樣板。"""
    last = runs["main"].rows[-1]
    baseline = _phase(runs["main"].blocks()[-1], "baseline_retune")[-1]
    assert _decision(last).accepted is None and (last.surfaces, last.theta_hex, last.value) == (baseline.surfaces, baseline.theta_hex, baseline.value)
    assert last.stop_reason == NOT_FOUND and "排除" not in NOT_FOUND


def _two_families() -> MaterialGradientSettings:
    """兩族都只有一種厚度、沒有空腔：10 公分的與 5 公分的。"""
    document = case.settings_with().model_dump()
    document["family"] = [
        {"id": name, "presets": [preset], "thicknesses_m": [thickness], "cavity_range_m": [0.0, 0.0], "max_total_depth_m": 0.2,
         "template_preset": preset, "initial_thickness_m": thickness, "initial_cavity_m": None}
        for name, preset, thickness in (("fam_a", "glass_wool_48k_100mm", 0.1), ("fam_b", "glass_wool_24k_50mm", 0.05))]
    return MaterialGradientSettings.model_validate(document)


def test_accepting_into_a_point_with_nothing_left_to_swap_ends_the_segment(tmp_path: Path) -> None:
    """只有 ``x0`` 能換、上限 6 公分：從 10 公分那一族換到 5 公分那一族之後放不回去。剛接受了更好的也要正常收尾，寫「沒有可換的
    樣板」、不記下一輪最壞值；帳本讀得回，記成還要再開或停在輪數上限都拒收。"""
    allowed, caps = {"x0": ("fam_a", "fam_b"), **dict.fromkeys((face for face in FACES if face != "x0"), ("none",))}, {"x0": 0.06}
    surfaces = [(face, "glass_wool_48k_100mm" if face == "x0" else None) for face in FACES]
    made = _listed(allowed, settings=_two_families(), surfaces=surfaces, offsets={"x0->fam_b": -3.0})
    result = made.one_round()
    assert result.accepted is not None and result.accepted.quick.candidate_id == "x0->fam_b"
    assert segment._stop(result, 0, result.evaluations, 1.0, made.context)[0] is None
    capped = made.context._replace(max_depths=caps)
    assert segment._stop(result, 0, result.evaluations, 1.0, capped) == ("沒有可換的樣板", None)

    path = tmp_path / "templates.jsonl"
    made.run(path)
    items = case.documents(path)
    items = items[:next(index for index, item in enumerate(items) if item.get("phase") == "template_decision") + 1]
    header = made.header.model_copy(update={"max_depths": caps})
    decision = cast(case.Record, items[-1]["decision"])
    items[0], items[-1]["stop_reason"], decision["next_round_bound"] = header.model_dump(mode="json"), "沒有可換的樣板", None

    def read() -> tuple[templates.TemplateRow, ...]:
        case.write_documents(path, items)
        return templates.read_template_ledger(path, expected_header=header, settings=made.settings, start=made.start)[1]

    finished = segment.finished_result(read())
    assert finished is not None and (finished.stop_reason, finished.rounds, finished.evaluations) == ("沒有可換的樣板", 1, result.evaluations)
    for reason, match in ((None, "要記下一輪最壞值"), (rules.TEMPLATE_STOP_MAX_ROUNDS, "該記「沒有可換的樣板」")):
        items[-1]["stop_reason"] = reason
        with pytest.raises(ValueError, match=match):
            read()


# ---- 帳本逐格 ----

def test_the_ledger_reads_back_value_for_value_and_gives_the_same_result(runs: dict[str, Run]) -> None:
    """檔案每一格跟讀回來的列相同；從列重組的結果就是當場交回的結果。"""
    run = runs["main"]
    header, rows = templates.read_template_ledger(run.path, settings=run.made.settings, start=run.made.start)
    lines = case.documents(run.path)
    assert header == run.made.header and lines[0] == header.model_dump(mode="json")
    assert lines[1:] == [row.model_dump(mode="json") for row in rows]
    assert all(row.solve_note() == case.NOTE for row in rows)
    finished = segment.finished_result(rows)
    assert finished is not None
    assert case.hexes(finished.theta) == case.hexes(run.result.theta)
    assert finished._replace(theta=run.result.theta) == run.result


def test_a_swapped_face_without_a_variable_to_retune_is_marked(runs: dict[str, Run]) -> None:
    """快速評分列記換過去那一面有沒有可重調的變數：48K（有空腔）是真，24K、96K、不貼是假；別的列不記。"""
    rows, seen = runs["main"].rows, set()
    for row in rows:
        if row.phase != "quick_score":
            assert row.swapped_retunable is None
            continue
        seen.add(target := str(row.candidate).split("->")[1])
        assert row.swapped_retunable is (target == "glass_wool_48k"), row.candidate
    assert seen == {"glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"}


WOOL = {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0}
GAP = {"kind": "air", "thickness_m": 0.05}
PLATE = {"kind": "board", "surface_mass_kg_m2": 7.85, "resistance_pa_s_m": 0.0, "thickness_m": 0.001}
SLOTTED = {"kind": "slotted", "thickness_m": 0.012, "slot_width_m": 0.005, "slot_spacing_m": 0.03}
PLATE_EXTRA = {"layer": 1, "field": "thickness_m", "range_m": [0.0005, 0.003], "choices_m": [0.0005, 0.001, 0.002, 0.003], "initial_m": 0.001}
SLOT_EXTRAS = [
    {"layer": 1, "field": "thickness_m", "range_m": [0.009, 0.018], "choices_m": [0.009, 0.012, 0.018], "initial_m": 0.012},
    {"layer": 1, "field": "slot_width_m", "range_m": [0.003, 0.01], "initial_m": 0.005},
    {"layer": 1, "field": "slot_spacing_m", "range_m": [0.02, 0.05], "initial_m": 0.03}]
WIDTH_EXTRA = {"layer": 1, "field": "slot_width_m", "range_m": [0.003, 0.01], "choices_m": [0.003, 0.005, 0.01], "initial_m": 0.005}


def _assembly(layers: Sequence[object], extras: Sequence[object], *, fixed_depth: float = 0.0) -> case.TemplateCase:
    """六面不貼、只有地板准換成 ``layers`` 這一種（換了好 1）；疊層是編的。"""
    document = case.settings_with({"templates": {"max_rounds": 1}}).model_dump()
    document["family"] = [*document["family"], {
        "id": "made_up", "presets": ["made_up_50mm"], "thicknesses_m": [0.05, 0.1], "fixed_depth_m": fixed_depth, "cavity_range_m": [0.0, 0.15],
        "max_total_depth_m": 0.2, "template_preset": "made_up_50mm", "initial_thickness_m": 0.05,
        "initial_cavity_m": 0.05 if GAP in layers else None, "extra": list(extras)}]
    allowed = {"floor": ("made_up", "none"), **dict.fromkeys(FACES[1:], ("none",))}
    preset = LibraryPreset(id="made_up_50mm", material={"kind": "assembly", "backing": "rigid", "layers": list(layers)})
    return _listed(allowed, settings=MaterialGradientSettings.model_validate(document), surfaces=BARE, offsets={"floor->made_up": -1.0, "floor->none": 4.0},
                   presets=(*_presets(), preset))


def test_a_five_variable_slotted_face_is_written_and_read_back(tmp_path: Path) -> None:
    """開縫板一面五個變數（棉厚、空腔、板厚、縫寬、縫距）：快速評分、重調與決定都寫得進、讀得回。"""
    made = _assembly([SLOTTED, WOOL, GAP], SLOT_EXTRAS)
    made.run(tmp_path / "templates.jsonl")
    rows = made.read(tmp_path / "templates.jsonl")
    names = tuple(f"floor.{name}" for name in ("layer2.thickness_m", "layer3.thickness_m", "layer1.thickness_m", "layer1.slot_width_m",
                                                 "layer1.slot_spacing_m"))
    quick, retuned = _phase(rows, "quick_score")[0], _phase(rows, "candidate_retune")
    assert (quick.variable_names, quick.theta(), quick.swapped_retunable) == (names, (0.05, 0.05, 0.012, 0.005, 0.03), True)
    assert len(retuned) > 1 and {row.variable_names for row in retuned} == {names}
    assert _decision(rows[-1]).accepted == "floor->made_up" and rows[-1].theta_hex == retuned[-1].theta_hex


def test_a_plate_and_wool_without_a_cavity_is_not_retunable(tmp_path: Path) -> None:
    """板＋棉、沒空腔（兩個變數，重調時都釘住）：帳本記不可重調；有人把它改成可重調，接續前讀回就拒收、說要從頭重跑。"""
    made, path = _assembly([PLATE, WOOL], [PLATE_EXTRA]), tmp_path / "templates.jsonl"
    made.run(path)
    quick = _phase(made.read(path), "quick_score")[0]
    assert (quick.variable_names, quick.swapped_retunable) == (("floor.layer2.thickness_m", "floor.layer1.thickness_m"), False)
    items = case.documents(path)
    items[1]["swapped_retunable"] = True
    with pytest.raises(ValueError, match="舊版算的.*從頭重跑"):
        made.read(case.write_documents(tmp_path / "edited.jsonl", items))


def test_a_discrete_slot_width_is_readable_without_the_settings_file(tmp_path: Path) -> None:
    """縫寬只有固定幾種、沒有空腔：帳本記不可重調，不給設定檔也讀得回同樣的列。"""
    made, path = _assembly([SLOTTED, WOOL], [WIDTH_EXTRA], fixed_depth=0.012), tmp_path / "templates.jsonl"
    made.run(path)
    rows = made.read(path)
    quick = _phase(rows, "quick_score")[0]
    assert (quick.variable_names, quick.swapped_retunable) == (("floor.layer2.thickness_m", "floor.layer1.slot_width_m"), False)
    assert templates.read_template_ledger(path)[1] == rows


def _user_wool() -> LibraryEntry:
    """使用者自填的可調材料：最薄 5 公分、空腔至少 3 公分，最淺也要 8 公分。"""
    return TypeAdapter[LibraryEntry](LibraryEntry).validate_python({
        "kind": "optimizable", "id": "deep_rock_wool", "label": "深背岩棉（自填）", "provenance": "model", "source": "自填",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.03, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15})


def test_the_ledger_replays_the_same_candidates_after_dropping_those_too_deep(tmp_path: Path) -> None:
    """``x0`` 只有 6 公分深：放不下的自填材料不列候選，讀回照標頭的深度上限重算出同一份名單；標頭沒記上限就對不上。"""
    chosen = with_user_materials(case.settings_with({"templates": {"max_per_round": 1, "max_rounds": 1}}), presets_table(), (_user_wool(),))
    caps = {"x0": 0.06}
    made = case.TemplateCase(settings=chosen.settings, presets=chosen.presets, surfaces=[(face, GAP50) for face in FACES],
                             context={"max_depths": caps}, header={"max_depths": caps})
    everything = rounds.alternatives(made.surfaces, made.settings)
    fitting = rounds.alternatives(made.surfaces, made.settings, max_depths=caps)
    assert set(everything) - set(fitting) == {("x0", "deep_rock_wool")}
    path = tmp_path / "templates.jsonl"
    made.run(path)
    rows = made.read(path)
    assert [row.candidate for row in _phase(rows, "quick_score")] == [rounds.candidate_id(*item) for item in fitting]
    assert (_decision(rows[-1]).accepted, rows[-1].stop_reason) == ("x0->glass_wool_24k", rules.TEMPLATE_STOP_MAX_ROUNDS)
    items = case.documents(path)
    del items[0]["max_depths"]
    with pytest.raises(ValueError, match="快速評分的候選與順序"):
        templates.read_template_ledger(case.write_documents(tmp_path / "uncapped.jsonl", items), settings=made.settings, start=made.start)


# ---- 改過的帳本 ----

def _tamper(edit: str, items: list[case.Record]) -> None:
    phases = [item.get("phase") for item in items]
    if edit == "surfaces":
        cast(list[list[object]], items[phases.index("baseline_retune")]["surfaces"])[0][1] = GAP50
    elif edit == "decision":
        del items[phases.index("template_decision")]
        for step, item in enumerate(items[1:]):
            item["step"] = step
    else:
        first = items[phases.index("quick_score")]
        first["swapped_retunable"] = not first["swapped_retunable"]


@pytest.mark.parametrize(("edit", "match"), (("surfaces", "變數"), ("decision", "決定|輪"), ("retunable", "有沒有可重調變數")))
def test_a_tampered_ledger_is_rejected(runs: dict[str, Run], tmp_path: Path, edit: str, match: str) -> None:
    """改一列的配置、刪掉第 0 輪的決定（後面重新連號）、改「可重調」標記，讀回都要抓到。"""
    run, items = runs["main"], case.documents(runs["main"].path)
    _tamper(edit, items)
    with pytest.raises(ValueError, match=match):
        run.made.read(case.write_documents(tmp_path / "edited.jsonl", items))


@pytest.mark.parametrize("field", ("input_hash", "base_ledger_sha256"))
def test_a_ledger_of_another_search_is_rejected(runs: dict[str, Run], tmp_path: Path, field: str) -> None:
    """只差輸入雜湊、或只差主帳本摘要的別場搜尋：讀回與接續都拒收並點名那一格，檔案不動。"""
    run = runs["listed"]
    path = case.cut_copy(run.path, tmp_path / "templates.jsonl", len(run.rows))
    clean, other = path.read_bytes(), _listed(SWAPS)
    if field == "input_hash":
        fields = case.direct_fields(model_digest="5" * 64)
        other.header = other.header.model_copy(update={key: fields[key] for key in ("input_hash", "direct_model_digest")})
    else:
        other.header = other.header.model_copy(update={field: hashlib.sha256(field.encode()).hexdigest()})
    with pytest.raises(ValueError, match=field):
        other.read(path)
    with pytest.raises(ValueError, match=field):
        other.resume(path)
    assert path.read_bytes() == clean


def test_an_early_stop_the_header_does_not_have_is_refused(runs: dict[str, Run], tmp_path: Path) -> None:
    """標頭抄著單步改善門檻、帳本有早停的段；標頭拿掉規則、或早停那一列改記別的原因，讀回都拒收。"""
    items = case.documents(runs["main"].path)
    assert items[0]["retune_improvement_stop"] == runs["main"].made.settings.retune.improvement_stop
    early = next(index for index, row in enumerate(items) if row.get("stop_reason") == STOP_SMALL_GAIN)
    without = {key: value for key, value in items[0].items() if not key.startswith("retune_")}
    changes = [(0, without), *((early, {**items[early], "stop_reason": reason}) for reason in (STOP_STEP, STOP_MAX_STEPS))]
    for index, line in changes:
        changed = [line if at == index else row for at, row in enumerate(items)]
        with pytest.raises(ValueError, match="早停"):
            templates.read_template_ledger(case.write_documents(tmp_path / "changed.jsonl", changed))


# ---- 斷了再接 ----

def test_resuming_at_every_row_boundary_matches_one_run(runs: dict[str, Run], tmp_path: Path) -> None:
    """帳本留 0～全部列各切一份接續：扣掉秒數，每一份都跟一次跑完的逐格相同，累計次數也接得上。"""
    run = runs["listed"]
    expected = case.without_seconds(run.path)
    assert len(run.blocks()) == 3 and len(expected) == len(run.rows) + 1
    for keep in range(len(run.rows) + 1):
        path = case.cut_copy(run.path, tmp_path / f"{keep}.jsonl", keep)
        result = run.made.resume(path)
        assert case.without_seconds(path) == expected, keep
        assert result.evaluations == run.result.evaluations, keep


def test_a_stop_leaves_whole_rounds_and_resuming_matches_one_run(runs: dict[str, Run], tmp_path: Path) -> None:
    """第 1 次、中間一次、最後一次求值前叫停：帳本只留標頭與做完的輪，接續後跟一次跑完相同。"""
    run = runs["listed"]
    expected = case.without_seconds(run.path)
    for at in (1, run.checks // 2, run.checks):
        path = tmp_path / f"stop-{at}.jsonl"
        with pytest.raises(SearchStopped):
            run.made.run(path, should_stop=_counting_stop([0], at))
        stopped = case.without_seconds(path)
        assert stopped == expected[:len(stopped)] and len(stopped) < len(expected), at
        assert len(stopped) == 1 if at == 1 else stopped[-1]["phase"] == "template_decision", at
        run.made.resume(path)
        assert case.without_seconds(path) == expected, at


def test_a_torn_tail_of_a_finished_ledger_is_repaired_only_after_the_checks(tmp_path: Path) -> None:
    """已收尾的帳本尾巴多了半列：寫前檢查不過就一個位元都不動；過了才截掉、留一份證據，交回原來的結果。"""
    made, path = _bare(offsets={"floor->none": 4.25}), tmp_path / "templates.jsonl"
    expected = made.run(path)
    clean, evidence = path.read_bytes(), path.with_suffix(".jsonl.partial-tail")
    path.write_bytes(clean + b"{")

    def refuse() -> NoReturn:
        raise ValueError("寫前檢查拒收")

    with pytest.raises(ValueError, match="寫前檢查拒收"):
        made.resume(path, before_write=refuse)
    assert path.read_bytes() == clean + b"{" and not evidence.exists()
    again = made.resume(path)
    assert case.hexes(again.theta) == case.hexes(expected.theta) and again._replace(theta=expected.theta) == expected
    assert path.read_bytes() == clean and evidence.read_bytes() == b"{\n"


def test_only_an_unfinished_tail_is_cut_away(runs: dict[str, Run], tmp_path: Path) -> None:
    """沒寫完的半列截掉並留證據、前面完整的列不動；有換行的壞列不是破尾，拒收而且檔案不動。"""
    run = runs["listed"]
    path = case.cut_copy(run.path, tmp_path / "templates.jsonl", len(run.rows))
    clean = path.read_bytes()
    path.write_bytes(clean + b"{")
    templates.truncate_template_rows(path, run.made.header, len(run.rows))
    assert path.read_bytes() == clean and run.made.read(path) == run.rows
    assert (tmp_path / "templates.jsonl.partial-tail").read_bytes().startswith(b"{")
    path.write_bytes(clean + b"{\n")
    with pytest.raises(ValueError):
        templates.truncate_template_rows(path, run.made.header, len(run.rows))
    assert path.read_bytes() == clean + b"{\n"
