"""直解兩本帳的完整性（#2216）：標頭、列、決定、同一點、早停規則改過哪一格都要在讀回時拒收，接續不准先截檔。

帳本都是產品自己寫的（主帳本 v8、換樣板帳本 v5），只有分數是手算得出的二次式；竄改之前先核過原本讀得回，
所以每一題的拒收都是那一格引起的。舊版帳本的唯讀路不在這裡。
"""
from __future__ import annotations

import dataclasses
import json
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from aosr.config.material_gradient import MaterialGradientSettings
from aosr.geometry.patch_keys import boundary_patches
from aosr.geometry.shoebox import Wall
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import search_steps
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient.descent import (
    LOOP_STOP_MAX_EVALUATIONS, LOOP_STOP_NO_CANDIDATES, LOOP_STOP_NO_IMPROVEMENT, STOP_MAX_STEPS, STOP_STEP, KinkedObjective, SolvedAux, objective_reading,
)
from aosr.gradient.export_materials import material_digest
from aosr.gradient.folder_files import LEDGER_FILE, RESULT_FILE, TEMPLATES_FILE
from aosr.gradient.result_documents import file_sha256
from aosr.gradient.start_config import designs_for, presets_table
from aosr.gradient.template_segment import resume_template_rounds
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.materials.library import LibraryEntry
from aosr.materials.search_library import with_user_materials
from tests.engine import _direct_engine_cases as case
from tests.engine import _six_category_jax_cases as six_cases
from tests.engine._material_gradient_cases import KEPT

FLAG, BASE_FLAG, SCORES = "matching_floor_breached", "baseline_floor_breached", ("value", "screening_total", "components")
EARLY_STOP, STEP_CAP = "單步改善早停", "步數到上限"
BOTH_BOOKS = (LEDGER_FILE, TEMPLATES_FILE)
BOOKS = (*BOTH_BOOKS, RESULT_FILE)
# 換樣板每一面只列一兩個去處：快速評分少，整場一秒內跑完。
FEW = {"floor": ("glass_wool_48k",), "ceiling": ("glass_wool_24k", "none"), "x0": ("glass_wool_48k", "glass_wool_24k"),
       "xL": ("glass_wool_48k",), "y0": ("none",), "yL": ("glass_wool_24k",)}
SWAPS = {"floor": ("none",), "ceiling": ("glass_wool_48k", "none"), "x0": ("glass_wool_48k", "glass_wool_24k"),
         **{face: ("glass_wool_48k",) for face in ("xL", "y0", "yL")}}
USER, BUILTIN = "rock_wool_60k", "glass_wool_48k_50mm_gap50"
READERS: Mapping[str, Callable[[Path], tuple[object, object]]] = {LEDGER_FILE: ledger.read_ledger, TEMPLATES_FILE: templates.read_template_ledger}


@pytest.fixture(autouse=True)
def _double_precision() -> object:
    with case.doubles():
        yield


def _bound(settings: MaterialGradientSettings, candidates: int = 3) -> int:
    """考卷自己數的一輪最壞求值次數：梯度 1 次；基準與每個候選各一段重調，起點 1 次＋步數 × 每步最多試探數。"""
    descent = settings.descent
    trials = sum(1 for power in range(200) if descent.initial_step * descent.backtrack_ratio**power >= descent.min_step)
    return 1 + (candidates + 1) * (1 + settings.retune.steps * trials)


LOOP_CASES: Mapping[str, Callable[[], case.LoopCase]] = {
    "multi": case.LoopCase,
    "max_rounds": lambda: case.LoopCase({"candidates": {"max_rounds": 1}}),
    "max_evaluations": lambda: case.LoopCase({"candidates": {"max_evaluations": _bound(case.settings_with())}}),
    "budget_too_small": lambda: case.LoopCase({"candidates": {"max_evaluations": _bound(case.settings_with()) - 1}}),
    "no_candidates": lambda: case.LoopCase(only_one_thickness=True),
}


@pytest.fixture(scope="module")
def loops(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[case.LoopCase, Path]]:
    """主帳本五種收尾各跑一場；考卷只讀，要改先抄走。"""
    folder, found = tmp_path_factory.mktemp("loops"), {}
    with case.doubles():
        for name, build in LOOP_CASES.items():
            made, path = build(), folder / f"{name}.jsonl"
            made.run(path)
            found[name] = made, path
    return found


def _edited(source: Path, target: Path, edit: Callable[[list[case.Record]], object]) -> Path:
    """抄一份、交給 ``edit`` 改（``items[0]`` 是標頭），寫到 ``target``。"""
    items = case.documents(source)
    edit(items)
    return case.write_documents(target, items)


def _renumber(items: list[case.Record]) -> None:
    for index, item in enumerate(items[1:]):
        item["step"] = index


def _edit_rows(name: str, items: list[case.Record]) -> None:
    phases = [item.get("phase") for item in items]
    if name == "theta_length":
        items[2]["theta_hex"] = cast(list[str], items[2]["theta_hex"])[:-1]
    elif name == "swap":
        items[1], items[2] = items[2], items[1]
    elif name == "stop_reason_moved":
        items[1] |= {"stop_reason": STOP_MAX_STEPS, "final_trial_step": 0.0, "evaluations": 1}
    elif name == "round":
        next(item for item in items[1:] if item["phase"] == "candidate_retune" and item["round"] == 1)["round"] = 2
    elif name == "drop_decision":
        del items[phases.index("round_decision")]
        _renumber(items)
    elif name == "swap_candidates":
        starts = [index for index, item in enumerate(items) if item.get("phase") == "candidate_jump" and item["round"] == 0]
        first, second, third = starts[:3]
        items[first:third] = items[second:third] + items[first:second]
        _renumber(items)


@pytest.mark.parametrize("edit", ("theta_length", "swap", "stop_reason_moved", "round", "drop_decision", "swap_candidates"))
def test_main_ledger_rejects_tampered_rows(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path, edit: str) -> None:
    """列被改過（參數少一格、兩列對調、停止原因搬到中間、改輪號、刪一列決定、兩個候選對調；後三種列號都重排過）讀回要拒收。"""
    made, path = loops["multi"]
    assert len({row.round for row in made.read(path)}) > 2
    with pytest.raises(ValueError):
        ledger.read_ledger(_edited(path, tmp_path / "tampered.jsonl", lambda items: _edit_rows(edit, items)))


def test_nothing_may_follow_the_decision_that_stopped_the_search(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path) -> None:
    """已經記了停止原因的決定列，後面還有列：每一格單獨看都合理，也要拒收。"""
    _, path = loops["multi"]

    def stopped_earlier(items: list[case.Record]) -> None:
        first = next(item for item in items if item.get("phase") == "round_decision")
        assert first is not items[-1] and first["stop_reason"] is None
        first["stop_reason"] = LOOP_STOP_MAX_EVALUATIONS
    with pytest.raises(ValueError, match="必須是整本帳的最後一列"):
        ledger.read_ledger(_edited(path, tmp_path / "tampered.jsonl", stopped_earlier))


def _contradict(name: str, items: list[case.Record]) -> None:
    row = items[-1]
    decision = cast(case.Record, row["decision"])
    if name == "wrong_stop_reason":
        row["stop_reason"] = LOOP_STOP_NO_CANDIDATES
    elif name in ("accepted_but_no_improvement", "unopened_but_no_improvement"):
        row["stop_reason"] = LOOP_STOP_NO_IMPROVEMENT
    elif name == "unopened_without_bound":
        decision["next_round_bound"] = None
    elif name == "no_candidates_zero_evaluations":
        decision["round_evaluations"] = decision["total_evaluations"] = 0
    elif name == "empty_outcomes_two_evaluations":
        decision["round_evaluations"] = decision["total_evaluations"] = 2
    elif name == "empty_outcomes_fabricated":
        decision["round_evaluations"] = decision["total_evaluations"] = 700
        row["value"] = 999.0
    elif name.endswith("wrong_components"):
        row["components"] = [999.0] * len(cast(list[float], row["components"]))
    elif name == "no_candidates_wrong_value":
        row["value"] = 999.0


def _never(theta: case.Vector) -> object:
    raise AssertionError("還沒核完帳本就去求值")


NEVER = KinkedObjective(_never, _never)  # type: ignore[arg-type]  # expires=2027-12-31 reason=叫到就失敗，沒有要符合回傳型別


@pytest.mark.parametrize(("source", "edit", "match"), (
    ("multi", "wrong_stop_reason", "沒有候選"),
    ("max_rounds", "accepted_but_no_improvement", "已確認候選內沒有超過門檻"),
    ("budget_too_small", "unopened_but_no_improvement", "沒開的輪"),
    ("budget_too_small", "unopened_without_bound", "沒開的輪"),
    ("no_candidates", "no_candidates_zero_evaluations", "沒有候選"),
    ("no_candidates", "empty_outcomes_two_evaluations", "0 次"),
    ("no_candidates", "empty_outcomes_fabricated", "0 次"),
    ("multi", "wrong_components", "分項"),
    ("no_candidates", "no_candidates_wrong_components", "原樣"),
    ("no_candidates", "no_candidates_wrong_value", "原樣"),
))
def test_main_ledger_rejects_decisions_its_own_numbers_deny(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path, source: str,
                                                            edit: str, match: str) -> None:
    """決定列說的跟同一輪的數字矛盾，讀回與接續都拒收、不求值、檔案不動；沒改過的那本讀得回。"""
    made, path = loops[source]
    made.read(path)
    tampered = _edited(path, tmp_path / "contradicted.jsonl", lambda items: _contradict(edit, items))
    before = tampered.read_bytes()
    with pytest.raises(ValueError, match=match):
        ledger.read_ledger(tampered)
    with pytest.raises(ValueError, match=match):
        loop.resume_rounds(NEVER, made.designs, made.settings, tampered, made.header)
    assert tampered.read_bytes() == before


@pytest.mark.parametrize(("source", "fill_bound", "match"), (
    ("max_rounds", False, "下一輪最壞值"), ("max_rounds", True, "輪數上限"), ("max_evaluations", False, "求值上限")))
def test_resume_rejects_a_ledger_that_should_have_stopped(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path, source: str,
                                                          fill_bound: bool, match: str) -> None:
    """輪數或求值已經到上限、停止原因卻被清掉：接續不准開下一輪，要講是哪一條，檔案不動。"""
    made, path = loops[source]

    def clear(items: list[case.Record]) -> None:
        items[-1]["stop_reason"] = None
        if fill_bound:
            cast(case.Record, items[-1]["decision"])["next_round_bound"] = _bound(made.settings)

    tampered = _edited(path, tmp_path / "unstopped.jsonl", clear)
    before = tampered.read_bytes()
    with pytest.raises(ValueError, match=match):
        loop.resume_rounds(NEVER, made.designs, made.settings, tampered, made.header)
    assert tampered.read_bytes() == before


# ---- 分數恆等式 ----

@pytest.fixture(scope="module")
def swapped(tmp_path_factory: pytest.TempPathFactory) -> tuple[case.TemplateCase, Path]:
    """一本跑完的換樣板帳本。"""
    path = tmp_path_factory.mktemp("swapped") / "templates.jsonl"
    with case.doubles():
        made = case.TemplateCase(context={"allowed": SWAPS}, header={"allowed_targets": SWAPS})
        made.run(path)
    return made, path


@pytest.fixture(scope="module")
def quiet(tmp_path_factory: pytest.TempPathFactory) -> tuple[case.TemplateCase, Path]:
    """沒有東西可換、只有一列決定的換樣板帳本：改分數時沒有別的列會先對不上。"""
    path, faces = tmp_path_factory.mktemp("quiet") / "templates.jsonl", [wall.wall_name() for wall in Wall.all()]
    allowed = dict.fromkeys(faces, ("none",))
    with case.doubles():
        made = case.TemplateCase(surfaces=[(face, None) for face in faces], offsets={"floor->none": 4.25}, context={"allowed": allowed},
                                 header={"allowed_targets": allowed})
        made.run(path)
    return made, path


def _score_damage(row: ledger.ScoredRow) -> dict[str, tuple[dict[str, object], str]]:
    value, screening, components = row.scores()
    return {"value": ({"value": value + 1.0}, "value"), "screening_total": ({"screening_total": screening + 1.0}, "screening_total"),
            "axis": ({"components": (*components[:2], 999.0, *components[3:])}, "screening_total"),
            "category": ({"components": (*components[:8], 999.0, *components[9:])}, "同一把低頻尺"),
            "length": ({"components": components[:2]}, "第 0 列")}


@pytest.mark.parametrize("damage", ("value", "screening_total", "axis", "category", "length"))
@pytest.mark.parametrize("book", BOTH_BOOKS)
def test_both_ledgers_reject_scores_that_do_not_add_up(loops: dict[str, tuple[case.LoopCase, Path]], quiet: tuple[case.TemplateCase, Path],
                                                       book: str, damage: str) -> None:
    """總分、低頻那一格、座位軸、低頻那一類、分項格數改一格就算不出來，拒收並點名第幾列哪一格；原列照收。"""
    made, template = loops["multi"], quiet
    rows: Sequence[ledger.MaterialGradientRow | templates.TemplateRow] = (
        made[0].read(made[1]) if book == LEDGER_FILE else template[0].read(template[1]))

    def check(items: list[object]) -> None:
        if book == LEDGER_FILE:
            ledger.check_rows(made[0].header, cast(list[ledger.MaterialGradientRow], items))
        else:
            templates.check_template_rows(template[0].header, cast(list[templates.TemplateRow], items))

    check(list(rows))
    update, named = _score_damage(rows[0])[damage]
    with pytest.raises(ValueError, match=named):
        check([rows[0].model_copy(update=update), *rows[1:]])


def _hand_row() -> ledger.MaterialGradientRow:
    """低頻三軸 1、2、4 → 低頻那一類 7；五類和 15、低頻權重 0.25，搜尋與產品總分都是 16.75。"""
    return ledger.MaterialGradientRow.model_validate({
        "step": 0, "phase": "snap", "round": None, "candidate": None, "theta_hex": (), "value": 16.75, "screening_total": 7.0,
        "components": (1.0, 2.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 16.75, 16.75), "gradient_norm": None, "step_size": None, "seconds": 0.0,
        "stop_reason": None, "final_trial_step": None, "evaluations": None, "snap": (), "jump": None, "decision": None,
        "max_residual": 1e-13, "refinement_steps": 1})


HAND_SCORES = ledger.ScoreConstants(low_frequency_axis_weights=(1.0, 1.0, 1.0), category_weights=(1.0, 1.0, 1.0, 1.0, 1.0, 0.25))


def test_a_row_must_add_up_with_the_six_category_weights() -> None:
    """手算的一列照收；總分少一塊、產品總分錯、音色歸零、低頻權重改成 1，各自拒收。"""
    row = _hand_row()
    ledger.check_scores(HAND_SCORES, [row])
    for changes in ({"value": 15.25}, {"components": (*row.components[:10], 16.25)}, {"components": (*row.components[:3], 0.0, *row.components[4:])}):
        with pytest.raises(ValueError):
            ledger.check_scores(HAND_SCORES, [row.model_copy(update=changes)])
    with pytest.raises(ValueError):
        ledger.check_scores(HAND_SCORES.model_copy(update={"category_weights": (1.0,) * 6}), [row])


@pytest.mark.parametrize("damage", ("value", "missing_total", "missing_axis"))
def test_rows_without_a_number_are_never_written(damage: str) -> None:
    """總分是非數字、搜尋總分或低頻軸缺值的列建不起來。"""
    row = _hand_row().model_dump()
    assert ledger.MaterialGradientRow.model_validate(row) == _hand_row()
    components = cast(tuple[float, ...], row["components"])
    changes: Mapping[str, case.Record] = {"value": {"value": math.nan}, "missing_total": {"components": (*components[:9], None, 16.75)},
                                           "missing_axis": {"components": (None, *components[1:])}}
    with pytest.raises((ValidationError, ValueError)):
        ledger.check_scores(HAND_SCORES, [ledger.MaterialGradientRow.model_validate(row | changes[damage])])


# ---- 同一點記兩次 ----

def _strip_flags(items: list[case.Record]) -> None:
    """整本拿掉左右聲道超線那幾格。"""
    for row in items[1:]:
        row.pop(FLAG, None)
        decision = cast(case.Record, row.get("decision") or {})
        decision.pop(BASE_FLAG, None)
        for outcome in cast(list[case.Record], decision.get("outcomes", [])):
            outcome.pop(FLAG, None)


def _snapping_case() -> case.LoopCase:
    """連續下降停在線內、取到合法厚度 10 公分就超線的四面合成房。"""
    return case.LoopCase(breached=lambda theta: bool(theta[6] > 0.0995))


def _not_96k(surfaces: case.Surfaces, theta: case.Vector) -> bool:
    """只有 x0 換 96K 沒超線；起點本來就超線，所以接受的候選不變。"""
    return dict(surfaces)["x0"] != "glass_wool_96k_50mm"


def _breaching_template() -> case.TemplateCase:
    allowed = {**SWAPS, "x0": ("glass_wool_48k", "glass_wool_24k", "glass_wool_96k")}
    return case.TemplateCase(context={"allowed": allowed}, header={"allowed_targets": allowed}, breached=_not_96k)


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """帶超線旗標的兩本帳：主帳本的前段（下降、取規格、重調），與換樣板整段（x0 的 24K、96K 都快速評分）。"""
    folder = tmp_path_factory.mktemp("same-point")
    paths = {name: folder / name for name in BOTH_BOOKS}
    with case.doubles():
        made = _snapping_case()
        case.direct_folder(folder)
        ledger.write_ledger(paths[LEDGER_FILE], made.header, ())
        search_steps._pre_loop(made.problem(), paths[LEDGER_FILE], None)
        _breaching_template().run(paths[TEMPLATES_FILE])
    return paths


def _twice(book: str, items: list[case.Record]) -> tuple[int, int]:
    """同一點記的兩列：主帳本是取規格列與重調首列；換樣板帳本是快速評分列與那個候選的重調首列。"""
    rows = items[1:]
    later = next(index for index, row in enumerate(rows) if row["phase"] == ("retune" if book == LEDGER_FILE else "candidate_retune"))
    first = later - 1 if book == LEDGER_FILE else next(
        index for index, row in enumerate(rows) if row["phase"] == "quick_score" and row["candidate"] == rows[later]["candidate"])
    assert all(rows[first].get(key) == rows[later].get(key) for key in ("theta_hex", "surfaces", "variable_names", FLAG, *SCORES))
    return first, later


@pytest.mark.parametrize("damage", ("flag", "score", "score_without_flags"))
@pytest.mark.parametrize("book", BOTH_BOOKS)
def test_two_rows_of_the_same_point_must_agree(written: dict[str, Path], tmp_path: Path, book: str, damage: str) -> None:
    """只改其中一列：旗標翻面，或三格分數換成下一步的（自己算得通）；整本沒有旗標時照樣核分數。都要講是哪兩列。"""
    items = case.documents(written[book])
    first, later = _twice(book, items)
    if damage == "score_without_flags":
        _strip_flags(items)
    if damage == "flag":
        items[first + 1][FLAG] = not items[first + 1][FLAG]
    else:
        changed, following = items[later + 1], items[later + 2]
        assert following["phase"] == changed["phase"] and following["value"] != changed["value"]
        changed |= {key: following[key] for key in SCORES}
    with pytest.raises(ValueError, match=f"第 {first} 列與第 {later} 列是同一點"):
        READERS[book](case.write_documents(tmp_path / "changed.jsonl", items))


@pytest.mark.parametrize("book", BOTH_BOOKS)
def test_neighbours_at_another_point_or_setup_may_differ(written: dict[str, Path], tmp_path: Path, book: str) -> None:
    """對照：相鄰兩列點不同（取規格換了厚度）、或點一樣但配置不同（x0 換 24K 與 96K），分數與旗標本來就可以不同；
    有沒有旗標都讀得回，讀過檔案不動。"""
    path = written[book]
    before = path.read_bytes()
    rows = cast(Sequence[ledger.MaterialGradientRow | templates.TemplateRow], READERS[book](path)[1])
    apart = [(one, two) for one, two in pairwise(rows) if one.value != two.value and one.matching_floor_breached != two.matching_floor_breached]
    if book == LEDGER_FILE:
        assert any((one.phase, two.phase) == ("descent", "snap") and one.theta_hex != two.theta_hex for one, two in apart)
    else:
        assert any(one.theta_hex == two.theta_hex and (one.candidate, two.candidate) == ("x0->glass_wool_24k", "x0->glass_wool_96k")
                   for one, two in apart)
    assert path.read_bytes() == before
    plain = cast(Sequence[ledger.MaterialGradientRow | templates.TemplateRow], READERS[book](_edited(path, tmp_path / "plain.jsonl", _strip_flags))[1])
    blank = {FLAG: None, "decision": None}
    assert [row.model_copy(update=blank) for row in rows] == [row.model_copy(update=blank) for row in plain]


def _last_bits_off(objective: KinkedObjective) -> KinkedObjective:
    """分數每一格都差最後幾位（比例 2⁻⁴⁰）：換一台機器重算同一點就是這樣。"""
    def nudged(theta: case.Vector) -> tuple[object, SolvedAux]:
        value, aux = objective.evaluate(theta)[0]
        assert isinstance(aux, SolvedAux)
        near = float(value) * (1.0 + 2.0**-40)
        axes = [float(item) * (1.0 + 2.0**-40) for item in aux.categories.low_frequency_axes]
        moved = case.solved(near, axes)
        return moved.objective_total, moved
    return KinkedObjective(lambda theta: (nudged(theta), objective.evaluate(theta)[1]), nudged)  # type: ignore[arg-type,return-value]  # expires=2027-12-31 reason=考卷的目標只交搜尋會讀的格


def test_a_search_resumed_with_other_last_bits_still_reads_back(loops: dict[str, tuple[case.LoopCase, Path]], swapped: tuple[case.TemplateCase, Path],
                                                                tmp_path: Path) -> None:
    """停在一輪的決定之後、換一台接續：下一輪基準首列跟上一輪決定列同一點、分數差最後幾位。兩本都要跑得完、讀得回。"""
    made, path = loops["multi"]
    decided = next(index for index, row in enumerate(made.read(path)) if row.decision is not None)
    cut = case.cut_copy(path, tmp_path / "cut.jsonl", decided + 1)
    loop.resume_rounds(_last_bits_off(made.objective), made.designs, made.settings, cut, made.header)
    template, second = swapped
    swapped_at = next(index for index, row in enumerate(template.read(second)) if row.decision is not None)
    other = case.cut_copy(second, tmp_path / "cut-templates.jsonl", swapped_at + 1)
    context = template.context._replace(objective_for=lambda designs: _last_bits_off(template.factory(designs)))
    resume_template_rounds(context, other, template.header, template.start)
    for rows, at in ((made.read(cut), decided), (template.read(other), swapped_at)):
        again = next(row for row in rows if row.phase == "baseline_retune" and row.round == 1)
        assert again.theta_hex == rows[at].theta_hex and again.value != rows[at].value
        assert again.value == pytest.approx(rows[at].value, rel=1e-11)


# ---- 左右聲道硬底線 ----

def test_a_missing_or_changed_breach_flag_is_rejected(tmp_path: Path) -> None:
    """每一列都記了左右聲道有沒有超線：決定裡的旗標改掉、或某一列拿掉，都拒收。分數最好的 d 加厚會超線，所以選的是次好的 c。"""
    made, path = case.LoopCase({"candidates": {"max_rounds": 1}}, breached=lambda theta: bool(theta[6] > 0.075)), tmp_path / "ledger.jsonl"
    made.run(path)
    decision = made.read(path)[-1].decision
    assert decision is not None and decision.accepted == "c:thicker"
    assert {item.candidate: item.matching_floor_breached for item in decision.outcomes}["d:thicker"] is True

    def flip(items: list[case.Record]) -> None:
        outcome = cast(list[case.Record], cast(case.Record, items[-1]["decision"])["outcomes"])[0]
        outcome[FLAG] = not outcome[FLAG]

    for name, edit in (("flag", flip), ("drop", lambda items: items[-2].pop(FLAG))):
        with pytest.raises(ValueError):
            ledger.read_ledger(_edited(path, tmp_path / f"{name}.jsonl", edit))


def test_snapping_into_a_breach_is_recorded(tmp_path: Path) -> None:
    """連續下降停在線內（不到 9.95 公分），取到合法厚度 10 公分就超線：帳本兩列的旗標要看得出來。"""
    made, path = _snapping_case(), case.direct_folder(tmp_path) / "ledger.jsonl"
    ledger.write_ledger(path, made.header, ())
    search_steps._pre_loop(made.problem(), path, None)
    rows = made.read(path)
    last, snapped = [row for row in rows if row.phase == "descent"][-1], next(row for row in rows if row.phase == "snap")
    assert 0.075 < last.theta()[6] <= 0.0995 and snapped.theta()[6] == 0.1
    assert last.matching_floor_breached is False and snapped.matching_floor_breached is True


# ---- 標頭對不上 ----

@pytest.mark.parametrize("field", ("direct_model_digest", "objective_fingerprint", "score_constants"))
def test_a_header_from_another_model_or_scoring_is_refused(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path, field: str) -> None:
    """模型摘要或評分常數換過：讀回點名哪一格；沒收尾的帳本接續在求值前拒收、檔案不動；已有的帳本不覆寫。"""
    made, path = loops["multi"]
    constants = made.header.score_constants
    assert constants is not None
    changes: Mapping[str, dict[str, object]] = {
        "direct_model_digest": case.direct_fields(model_digest="9" * 64), "objective_fingerprint": {field: "8" * 64},
        "score_constants": {field: constants.model_copy(update={"low_frequency_axis_weights": (1.0, 1.0, 2.0)})}}
    other = ledger.MaterialGradientHeader.model_validate({**dict(made.header), **changes[field]})
    with pytest.raises(ValueError, match=field):
        ledger.read_ledger(path, expected_header=other)
    first = next(index for index, row in enumerate(made.read(path)) if row.decision is not None)
    cut = case.cut_copy(path, tmp_path / "unfinished.jsonl", first + 1)
    before = cut.read_bytes()
    with pytest.raises(ValueError, match=field):
        loop.resume_rounds(NEVER, made.designs, made.settings, cut, other)
    assert cut.read_bytes() == before
    with pytest.raises(FileExistsError):
        ledger.write_ledger(cut, made.header, made.read(path))
    assert cut.read_bytes() == before


@pytest.mark.parametrize("fingerprint", ("synthetic", "", "0" * 63, "F" * 64))
def test_the_scoring_fingerprint_is_exactly_64_lowercase_hex(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path, fingerprint: str) -> None:
    path = loops["multi"][1]
    ledger.read_ledger(path)
    with pytest.raises(ValueError, match="objective_fingerprint"):
        ledger.read_ledger(_edited(path, tmp_path / "bad.jsonl", lambda items: items[0].update(objective_fingerprint=fingerprint)))


@pytest.fixture(scope="module")
def six_constants() -> object:
    """正式方案算出來的六類評分常數（合成小房）。"""
    with case.doubles():
        return six_cases.constants(six_cases.scheme_case("default_scattering"))


def _whole_kept(ohms: float = 12348.0) -> dict[Wall, SurfaceMaterial]:
    return {wall: ConstantImpedance(impedance_pa_s_m=ohms) for wall in Wall.all()}


def _product_header(constants: object, start: str | None = BUILTIN, *, scattering: dict[str, object] | None = None, table: bool = True,
                    kept: dict[Wall, SurfaceMaterial] | None = None, program: str = "calc-a") -> ledger.MaterialGradientHeader:
    """產品的 ``header_for``：六面都放 ``start``；材料庫多一種使用者棉，``scattering`` 是它自己帶的散射。"""
    entry: LibraryEntry = TypeAdapter[LibraryEntry](LibraryEntry).validate_python({
        "kind": "optimizable", "id": USER, "label": "60K 岩棉（自填）", "provenance": "model", "source": "使用者自填流阻",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15,
        **({"scattering": scattering} if scattering else {})})
    materials = with_user_materials(case.settings_with(), presets_table(), (entry,))
    walls = _whole_kept() if kept is None else kept
    designs = designs_for((start,) * 6, materials.settings, kept=walls, table=materials.presets)
    model = ledger.DirectModel(case.MODEL_DIGEST, case.INPUT_VERSION, case.RESIDUAL_LIMIT, "mesh", "physics", boundary_patches())
    return ledger.header_for(model, designs, materials.settings, objective_constants=constants, table=materials.presets if table else (),  # type: ignore[arg-type]  # expires=2027-12-31 reason=夾具用 object 傳，實際就是六類常數
                             program_fingerprint=program)


def _swap_header(header: ledger.MaterialGradientHeader, base_sha: str = "e" * 64) -> templates.TemplateHeader:
    return search_steps.template_header_for(header, case.settings_with(), _whole_kept(), base_ledger_sha256=base_sha)


def _both_refuse(folder: Path, old: ledger.MaterialGradientHeader, new: ledger.MaterialGradientHeader, match: str, second: str | None = None) -> None:
    """兩本帳都用 ``old`` 開、拿 ``new`` 來接：各自拒收（換樣板那本的訊息是 ``second``，沒給就同一句）；拿 ``old`` 接照收。"""
    folder.mkdir()
    case.direct_folder(folder)
    ledger.write_ledger(folder / LEDGER_FILE, old, ())
    templates.create_template_ledger(folder / TEMPLATES_FILE, _swap_header(old))
    assert ledger.read_ledger(folder / LEDGER_FILE, expected_header=old)[0] == old
    assert templates.read_template_ledger(folder / TEMPLATES_FILE, expected_header=_swap_header(old))[0] == _swap_header(old)
    with pytest.raises(ValueError, match=match):
        ledger.read_ledger(folder / LEDGER_FILE, expected_header=new)
    with pytest.raises(ValueError, match=second or match):
        templates.read_template_ledger(folder / TEMPLATES_FILE, expected_header=_swap_header(new))


SOME_SCATTERING, OTHER_SCATTERING = ({"value": value, "source": "考卷自填"} for value in (0.9, 0.5))


def test_the_header_records_scoring_constants_program_and_walls(six_constants: object, tmp_path: Path) -> None:
    """標頭的分數常數從目標那一份抄；原牆換一面只差原牆摘要、等於新牆的摘要；常數空著建不起標頭；
    評分程式換過，兩本帳都要從頭重跑。"""
    header = _product_header(six_constants, None)
    constants = header.score_constants
    assert constants is not None and constants == ledger.score_constants(six_constants)  # type: ignore[arg-type]  # expires=2027-12-31 reason=同上
    weights = getattr(six_constants, "category_weights", None)
    assert constants.category_weights == case.weights() and (weights is None or tuple(np.asarray(weights).tolist()) == case.weights())
    for bad in (header.model_dump() | {"score_constants": None}, header.model_dump() | {"ledger_version": ledger.PRE_PROXY_LEDGER_VERSION}):
        with pytest.raises(ValueError):
            ledger.MaterialGradientHeader.model_validate(bad)
    with pytest.raises(ValueError):
        templates.TemplateHeader.model_validate(_swap_header(header).model_dump() | {"score_constants": None})
    walls = _whole_kept()
    face = Wall.all()[0]
    walls[face] = ConstantImpedance(impedance_pa_s_m=2.0 * 12348.0)
    other = _product_header(six_constants, None, kept=walls)
    assert set(header.kept_digests) == {wall.wall_name() for wall in Wall.all()}
    assert {name for name, value in other.model_dump().items() if value != header.model_dump()[name]} == {"kept_digests"}
    assert other.kept_digests[face.wall_name()] == material_digest(walls[face])
    _both_refuse(tmp_path / "program", header, _product_header(six_constants, None, program="calc-b"), "評分程式.*從頭重跑")


def test_material_scattering_is_part_of_the_header(six_constants: object, tmp_path: Path) -> None:
    """起跑材料或換得到的材料自己帶散射，都要記進標頭；沒記的帳本不可接；換了散射要點名是哪個材料；都沒有就不多寫那一格。"""
    plain = _product_header(six_constants)
    assert plain == _product_header(six_constants, table=False)
    for header in (plain, _swap_header(plain)):
        assert "scattering_digests" not in header.model_dump()
    for table in (False, True):  # 起跑那一族沒有、只有換得到的那一族有：構造清單交給標頭才看得到
        carried = _product_header(six_constants, scattering=SOME_SCATTERING, table=table)
        assert (carried != plain) == table and _swap_header(carried).scattering_digests == carried.scattering_digests
    started = _product_header(six_constants, USER, scattering=SOME_SCATTERING)
    assert set(started.scattering_digests) == {USER} and started != _product_header(six_constants, USER)
    _both_refuse(tmp_path / "unrecorded", started.model_copy(update={"scattering_digests": {}}), started, "標頭.*對不上")
    _both_refuse(tmp_path / "changed", _product_header(six_constants, scattering=SOME_SCATTERING),
                 _product_header(six_constants, scattering=OTHER_SCATTERING), f"散射換過.*{USER}", "scattering_digests")


# ---- 斷電留下的半列 ----

def test_only_an_unfinished_tail_is_cut_away(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path) -> None:
    """沒換行的半列切掉、另存成證據，前面完整的列留著；有換行的壞列拒收、檔案不動。"""
    made, source = loops["multi"]
    path = case.cut_copy(source, tmp_path / "ledger.jsonl", 1)
    clean = path.read_bytes()
    path.write_bytes(clean + b"{")
    ledger.truncate_rows(path, made.header, 1)
    assert path.read_bytes() == clean and len(made.read(path)) == 1
    assert (tmp_path / "ledger.jsonl.partial-tail").read_bytes().startswith(b"{")
    path.write_bytes(clean + b"{\n")
    with pytest.raises(ValueError):
        ledger.truncate_rows(path, made.header, 1)
    assert path.read_bytes() == clean + b"{\n"


# ---- 換樣板帳本的候選名單 ----

def test_an_unestimable_candidate_cannot_be_renamed_to_a_ghost(tmp_path: Path) -> None:
    """快速評分算得出、重調起點卻算不出來的候選會被淘汰；帳本把它改成不存在的名字，讀回要抓。"""
    made = case.TemplateCase(context={"allowed": SWAPS}, header={"allowed_targets": SWAPS})

    def factory(designs: tuple[object, ...]) -> KinkedObjective:
        plain = made.factory(designs)  # type: ignore[arg-type]  # expires=2027-12-31 reason=原樣轉交給夾具的工廠
        if dict(rounds.surfaces_of(designs))["x0"] != "glass_wool_24k_50mm":  # type: ignore[arg-type]  # expires=2027-12-31 reason=同上
            return plain
        lost = case.solved(math.nan, (math.nan,) * 3)
        return dataclasses.replace(plain, evaluate=lambda theta: ((lost.objective_total, lost), plain.evaluate(theta)[1]))

    made.context = made.context._replace(objective_for=factory)
    path = tmp_path / "templates.jsonl"
    made.run(path)
    made.read(path)
    dropped = made.read(path)[0].rejected_candidates
    assert dropped == ("x0->glass_wool_24k",)

    def rename(items: list[case.Record]) -> None:
        items[1]["rejected_candidates"] = ["ghost->none"]
        for row in items[1:]:
            for outcome in cast(list[case.Record], cast(case.Record, row.get("decision") or {}).get("outcomes", [])):
                if row["round"] == 0 and outcome["candidate"] == dropped[0]:
                    outcome["candidate"] = "ghost->none"

    with pytest.raises(ValueError, match="前幾名"):
        templates.read_template_ledger(_edited(path, tmp_path / "ghost.jsonl", rename))


# ---- 單步改善早停 ----

def _segments(rows: Sequence[ledger.MaterialGradientRow]) -> list[list[ledger.MaterialGradientRow]]:
    found: dict[tuple[str, int | None, str | None], list[ledger.MaterialGradientRow]] = {}
    for row in rows:
        if row.phase in ("baseline_retune", "candidate_retune"):
            found.setdefault((row.phase, row.round, row.candidate), []).append(row)
    return list(found.values())


def test_early_stop_is_written_read_back_and_resumed(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path) -> None:
    """每一段重調記的停止原因跟讀回的數字對得上，基準與候選都有早停的；從決定列之後截斷再接，逐列相同。"""
    made, path = loops["multi"]
    rows, early = made.read(path), set()
    for segment in _segments(rows):
        gains = [before.value - after.value for before, after in pairwise(segment)]
        assert all(gain > 0.005 for gain in gains[:-1])
        if segment[-1].stop_reason == EARLY_STOP:
            assert gains[-1] <= 0.005 and len(gains) < made.settings.retune.steps
            early.add(segment[0].phase)
    assert early == {"baseline_retune", "candidate_retune"}
    first = next(index for index, row in enumerate(rows) if row.decision is not None)
    for keep in (first + 1, first + 2):
        cut = case.cut_copy(path, tmp_path / f"cut{keep}.jsonl", keep)
        made.resume(cut)
        assert case.without_seconds(cut) == case.without_seconds(path)


def test_a_stop_reason_its_own_numbers_deny_is_refused(tmp_path: Path) -> None:
    """早停那一段改記別的原因、標頭沒有門檻卻有早停、門檻改小或改大跟數字不合、連續下降記早停，都拒收。"""
    made, path = case.LoopCase({"retune": {"improvement_stop": 0.001}}, surfaces=case.FOUR_SURFACES[:2]), tmp_path / "ledger.jsonl"
    made.run(path)
    assert max(len(segment) for segment in _segments(made.read(path))) >= 3
    items = case.documents(path)
    early = next(index for index, item in enumerate(items) if item.get("stop_reason") == EARLY_STOP)
    assert items[0]["retune_improvement_stop"] == 0.001
    for match, index, changes in (("停止原因", early, {"stop_reason": STOP_STEP}), ("停止原因", 0, {"retune_improvement_stop": 1.0e-12}),
                                  ("停止原因", 0, {"retune_improvement_stop": 1.0e6})):
        changed = [{**item, **changes} if at == index else item for at, item in enumerate(items)]
        with pytest.raises(ValueError, match=match):
            ledger.read_ledger(case.write_documents(tmp_path / "changed.jsonl", changed))
    bare = {key: value for key, value in items[0].items() if not key.startswith("retune_")}
    with pytest.raises(ValueError, match="早停"):
        ledger.read_ledger(case.write_documents(tmp_path / "changed.jsonl", [bare, *items[1:]]))
    with pytest.raises(ValueError, match="連續下降"):
        ledger.MaterialGradientRow.model_validate({**items[early], "phase": "descent", "round": None, "candidate": None})


def _swap_reason(items: list[case.Record], written_reason: str) -> list[case.Record]:
    """找一段最後一步改善不超過門檻的重調，把停止原因換成另一個：只看改善看不出來，要數步數。"""
    limit = cast(float, items[0]["retune_improvement_stop"])
    for index, row in enumerate(items[1:], start=1):
        if "retune" not in str(row["phase"]) or row["stop_reason"] not in (EARLY_STOP, STEP_CAP) or row["stop_reason"] == written_reason:
            continue
        if cast(float, items[index - 1]["value"]) - cast(float, row["value"]) <= limit:
            return [{**item, "stop_reason": written_reason} if at == index else item for at, item in enumerate(items)]
    raise AssertionError(f"這本帳沒有能改記成「{written_reason}」的那一段")


@pytest.mark.parametrize(("limit", "written_reason"), ((0.005, STEP_CAP), (0.0005, EARLY_STOP)), ids=("假上限", "假早停"))
def test_early_stop_and_step_cap_cannot_be_swapped(tmp_path: Path, limit: float, written_reason: str) -> None:
    """沒走滿的早停改記步數到上限、或走滿的改記早停：讀回與接續都講該記什麼，檔案不動。沒改過的照收。"""
    made, path = case.LoopCase({"retune": {"improvement_stop": limit}}, surfaces=case.FOUR_SURFACES[:2]), tmp_path / "ledger.jsonl"
    made.run(path)
    made.read(path)
    case.write_documents(path, _swap_reason(case.documents(path), written_reason))
    before = path.read_bytes()
    match = f"停止原因該是「{EARLY_STOP if written_reason == STEP_CAP else STEP_CAP}」，記的是「{written_reason}」"
    with pytest.raises(ValueError, match=match):
        ledger.read_ledger(path)
    with pytest.raises(ValueError, match=match):
        made.resume(path)
    assert path.read_bytes() == before


# 每一格挑一個門檻，讓那本帳剛好有「最後一步改善不超過門檻」的早停段或走滿段（重調上限 3 步）。
SWAP_LIMITS = {(LEDGER_FILE, STEP_CAP): 3.0e-5, (LEDGER_FILE, EARLY_STOP): 1.5e-5, (TEMPLATES_FILE, STEP_CAP): 5.0e-6, (TEMPLATES_FILE, EARLY_STOP): 5.0e-6}


@pytest.fixture(scope="module")
def houses(tmp_path_factory: pytest.TempPathFactory) -> dict[float, tuple[case.FolderCase, Path]]:
    """三種門檻各跑一整場；考卷各自抄一份再改。"""
    found = {}
    with case.doubles():
        for limit in sorted(set(SWAP_LIMITS.values())):
            made, folder = case.FolderCase({"retune": {"steps": 3, "improvement_stop": limit}}, allowed=FEW), tmp_path_factory.mktemp("house")
            made.start(folder)
            found[limit] = made, folder
    return found


def _bytes(folder: Path) -> dict[str, bytes]:
    return {name: (folder / name).read_bytes() for name in BOOKS}


@pytest.mark.parametrize("written_reason", (STEP_CAP, EARLY_STOP), ids=("假上限", "假早停"))
@pytest.mark.parametrize("book", BOTH_BOOKS)
def test_continuing_a_search_refuses_a_swapped_stop_reason_and_keeps_the_result(houses: dict[float, tuple[case.FolderCase, Path]], tmp_path: Path,
                                                                                book: str, written_reason: str) -> None:
    """整個資料夾接續：改過一格停止原因（兩本之間的摘要也補好）要拒收、講該記什麼，兩本帳與結果檔都不動；沒改過的接續不變。"""
    made, source = houses[SWAP_LIMITS[book, written_reason]]
    folder = tmp_path / "search"
    shutil.copytree(source, folder)
    untouched = _bytes(folder)
    made.resume(folder)
    assert _bytes(folder) == untouched
    case.write_documents(folder / book, _swap_reason(case.documents(folder / book), written_reason))
    _rebind(folder)
    before = _bytes(folder)
    match = f"停止原因該是「{EARLY_STOP if written_reason == STEP_CAP else STEP_CAP}」，記的是「{written_reason}」"
    with pytest.raises(ValueError, match=match):
        made.resume(folder)
    assert _bytes(folder) == before


def _head_only(houses: dict[float, tuple[case.FolderCase, Path]], folder: Path, book: str, **changes: object) -> object:
    """只留標頭、換幾格（None 是拿掉），走正式讀檔：沒有列，擋的只可能是標頭自己。"""
    head = case.documents(houses[3.0e-5][1] / book)[0] | changes
    kept = {key: value for key, value in head.items() if value is not None or key not in changes}
    return READERS[book](case.write_documents(folder / book, [kept]))[0]


@pytest.mark.parametrize("bad", ("0.005", True, 0.0, -0.005, math.nan, math.inf, -math.inf), ids=repr)
@pytest.mark.parametrize("book", BOTH_BOOKS)
def test_the_early_stop_limit_is_a_positive_finite_number(houses: dict[float, tuple[case.FolderCase, Path]], tmp_path: Path, book: str, bad: object) -> None:
    for good in (0.005, 1):
        assert getattr(_head_only(houses, tmp_path, book, retune_improvement_stop=good), "retune_improvement_stop") == good
    with pytest.raises(ValueError, match="retune_improvement_stop"):
        _head_only(houses, tmp_path, book, retune_improvement_stop=bad)


@pytest.mark.parametrize("bad", ("5", True, 0, -5, 5.0, 5.5, math.nan, math.inf), ids=repr)
@pytest.mark.parametrize("book", BOTH_BOOKS)
def test_the_step_cap_is_a_positive_integer(houses: dict[float, tuple[case.FolderCase, Path]], tmp_path: Path, book: str, bad: object) -> None:
    """步數上限不收字串、布林、小數、零與負數；兩格只記一格也不收。"""
    assert getattr(_head_only(houses, tmp_path, book, retune_max_steps=5), "retune_max_steps") == 5
    with pytest.raises(ValueError, match="retune_max_steps"):
        _head_only(houses, tmp_path, book, retune_max_steps=bad)
    for missing in ("retune_max_steps", "retune_improvement_stop"):
        with pytest.raises(ValueError, match="標頭只記了一格"):
            _head_only(houses, tmp_path, book, **{missing: None})


@pytest.mark.parametrize("nulls", (("retune_improvement_stop", "retune_max_steps"), ("retune_improvement_stop",), ("retune_max_steps",)),
                         ids=("兩格都是", "只寫門檻", "只寫步數上限"))
@pytest.mark.parametrize("book", BOTH_BOOKS)
def test_a_header_that_writes_null_is_not_one_without_the_rule(houses: dict[float, tuple[case.FolderCase, Path]], tmp_path: Path, book: str,
                                                               nulls: tuple[str, ...]) -> None:
    """標頭明寫 null 不可當成沒有這條規則放行；兩個鍵都沒有才是真的沒有。"""
    none = _head_only(houses, tmp_path, book, retune_improvement_stop=None, retune_max_steps=None)
    assert (getattr(none, "retune_improvement_stop"), getattr(none, "retune_max_steps")) == (None, None)
    head = {key: value for key, value in case.documents(houses[3.0e-5][1] / book)[0].items() if not key.startswith("retune_")}
    with pytest.raises(ValueError, match=f"{nulls[0]}.*明寫 null"):
        READERS[book](case.write_documents(tmp_path / book, [head | dict.fromkeys(nulls)]))


@pytest.mark.parametrize("changes", ({"steps": 4}, {"improvement_stop": 0.004}, {"improvement_stop": None}), ids=("步數上限", "門檻", "沒有這條規則"))
@pytest.mark.parametrize("cut", (False, True), ids=("已收尾", "半輪"))
def test_the_settings_are_checked_before_a_ledger_is_returned_or_cut(loops: dict[str, tuple[case.LoopCase, Path]], tmp_path: Path, cut: bool,
                                                                     changes: dict[str, object]) -> None:
    """設定的重調規則跟帳本記的不同：已收尾的不准照樣交回、半輪的不准先截檔，要原地拒收；設定相同的照舊接得下去。"""
    made, source = loops["multi"]
    rows = made.read(source)
    keep = next(index for index, row in enumerate(rows) if row.round is not None) + 1 if cut else len(rows)
    path = case.cut_copy(source, tmp_path / "ledger.jsonl", keep)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="重調停止規則.*設定是"):
        loop.resume_rounds(NEVER, made.designs, case.settings_with({"retune": changes}), path, made.header)
    assert path.read_bytes() == before
    assert made.resume(path).stop_reason == LOOP_STOP_NO_IMPROVEMENT
    assert case.without_seconds(path) == case.without_seconds(source)


# ---- 兩本帳要是同一條規則 ----

def _rebind(folder: Path) -> None:
    """帳本改過之後，把換樣板標頭綁的主帳本摘要補好：剩下的不一致只有被改的那一格。"""
    head, *rows = case.documents(folder / TEMPLATES_FILE)
    case.write_documents(folder / TEMPLATES_FILE, [head | {"base_ledger_sha256": file_sha256(folder / LEDGER_FILE)}, *rows])


def _rule_change(change: str, head: case.Record) -> case.Record:
    if change == "一本沒有這條規則":
        return {key: value for key, value in head.items() if not key.startswith("retune_")}
    if change == "步數上限不同":
        return head | {"retune_max_steps": cast(int, head["retune_max_steps"]) + 1}
    return head | {"retune_improvement_stop": float(np.nextafter(cast(float, head["retune_improvement_stop"]), 1.0))}


@pytest.fixture(scope="module")
def idle(tmp_path_factory: pytest.TempPathFactory) -> tuple[case.FolderCase, Path]:
    """一場沒有任何重調列的搜尋（主帳本前段拿掉、沒有東西可換）：列上沒有停止原因，核得到的只有標頭的規則。"""
    folder = tmp_path_factory.mktemp("idle")
    with case.doubles():
        made = case.FolderCase(presets=(None,) * 6, allowed={wall.wall_name(): ("none",) for wall in Wall.all()})
        case.direct_folder(folder)
        theta: tuple[float, ...] = ()
        value = case.solved(0.0, (0.0, 0.0, 0.0))
        decision = ledger.RoundDecision(baseline_value=None, outcomes=(), threshold=made.settings.candidates.improvement_threshold, accepted=None,
                                        round_evaluations=1, total_evaluations=1, next_round_bound=None)
        reading = objective_reading(value)
        ledger.write_ledger(folder / LEDGER_FILE, made.header, (ledger.decision_row(
            0, 0, theta, 0.0, reading.screening_total, reading.components, 0.0, decision, LOOP_STOP_NO_CANDIDATES,
            breached=False, solve=case.NOTE),))
        search_steps._template_segment(made.problem(), folder, None)
    return made, folder


@pytest.mark.parametrize("book", BOTH_BOOKS)
@pytest.mark.parametrize("change", ("相鄰的浮點門檻", "一本沒有這條規則", "步數上限不同"))
def test_the_two_ledgers_of_one_search_record_the_same_rule(idle: tuple[case.FolderCase, Path], tmp_path: Path, book: str, change: str) -> None:
    """兩本各自讀得回，但記的早停門檻或步數上限不同：不准重建成同一份結果。沒改過的重建得出來。"""
    made, source = idle
    folder = tmp_path / "search"
    shutil.copytree(source, folder)

    def rebuilt() -> object:
        return search_steps.result_from_ledger(folder, made.settings, made.kept, gradient_id="5" * 32)

    rebuilt()
    head, *rows = case.documents(folder / book)
    case.write_documents(folder / book, [_rule_change(change, head), *rows])
    _rebind(folder)
    for name in BOTH_BOOKS:
        READERS[name](folder / name)
    with pytest.raises(ValueError, match="重調停止規則"):
        rebuilt()


@pytest.mark.parametrize("changes", ({"retune_improvement_stop": 0.004}, {"retune_max_steps": 4}), ids=("門檻", "步數上限"))
def test_the_template_ledger_rule_matches_the_settings_it_is_read_with(idle: tuple[case.FolderCase, Path], tmp_path: Path, changes: dict[str, object]) -> None:
    """給了設定就要照設定核，不能照標頭自己寫的；主帳本同一件事由標頭逐格比對擋。"""
    made, source = idle
    for name in BOTH_BOOKS:
        head, *rows = case.documents(source / name)
        case.write_documents(tmp_path / name, [head | changes, *rows])
    templates.read_template_ledger(source / TEMPLATES_FILE, settings=made.settings)
    with pytest.raises(ValueError, match="重調停止規則.*設定是"):
        templates.read_template_ledger(tmp_path / TEMPLATES_FILE, settings=made.settings)
    with pytest.raises(ValueError, match=next(iter(changes))):
        ledger.read_ledger(tmp_path / LEDGER_FILE, expected_header=made.header)


@pytest.mark.parametrize("cut", (False, True), ids=("已收尾", "半輪"))
def test_another_kept_wall_is_refused_when_continuing(houses: dict[float, tuple[case.FolderCase, Path]], tmp_path: Path, cut: bool) -> None:
    """原牆換過一面，舊資料夾不准接：點名原牆摘要那一格，兩本帳都不動。"""
    made, source = houses[3.0e-5]
    folder = case.direct_folder(tmp_path)
    keep = 8 if cut else len(case.documents(source / LEDGER_FILE))
    case.cut_copy(source / LEDGER_FILE, folder / LEDGER_FILE, keep)
    kept = {wall: material for wall, material in zip(Wall.all(), case.kept_walls().values(), strict=True)}
    kept[Wall.all()[1]] = ConstantImpedance(impedance_pa_s_m=2.0 * KEPT[1])
    other = case.FolderCase({"retune": {"steps": 3, "improvement_stop": 3.0e-5}}, allowed=FEW, kept=kept)
    before = (folder / LEDGER_FILE).read_bytes()
    with pytest.raises(ValueError, match=r"帳本標頭跟這一次對不上：\['kept_digests'\]"):
        other.resume(folder)
    assert (folder / LEDGER_FILE).read_bytes() == before and not (folder / TEMPLATES_FILE).exists()
