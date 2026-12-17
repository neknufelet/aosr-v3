"""第一階段一題的方案怎麼擺出來（#1966）：先用使用者自己的牆擺，再由搜尋換成統一空殼送算。

搜尋準備、決賽換回真牆、01 採用第 N 間都走 :func:`prepare_trial` 這一支，同一份帳本參數永遠擺出同一間真牆房；
候選存檔只有空殼那一份（門窗已經清掉），真牆那一份不存，要用時從專案快照加帳本參數重建。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import load_stage_one_result
from aosr.reporting.stage_one_walls import refit_walls, uniform_absorption_shell_scheme
from aosr.search import constraints, layout, ledger
from aosr.search.layout_settings import LayoutSettings
from aosr.search.sampler import Illegal
from aosr.search.store import SearchStore

SINGLE_SCORE_FOLDER = "這是改成三項並排以前的第一階段資料夾（帳本只有單一合分），只能讀、不能接著算；請新開搜尋"
UNMARKED_FOLDER = "這個第一階段資料夾的帳本第一行沒有完整標明三項並排（版號與項數要同時對上），認不出是哪一制，不能接著算；沒有改動任何檔案"


@dataclass(frozen=True)
class PreparedTrial:
    """一題擺好的樣子：帳本要記的公尺數，加上不合法原因或真牆方案，兩者剛好一個。"""

    meters: dict[str, float]
    illegal: Illegal | None
    real_walls: Scheme | None


@dataclass(frozen=True)
class TrialRoom:
    """一題還沒擺喇叭與座位的樣子：換好尺寸與門窗的房間、三個距離、帳本要記的公尺數，以及門窗還差幾公尺才放得下。

    決賽附近擺位（#1991）拿同一間房只換距離，所以房間這一段單獨拿得到。"""

    project: Scheme
    params: layout.LayoutParams
    meters: dict[str, float]
    openings_short_m: float


def trial_room(store: SearchStore, unit: Mapping[str, float]) -> TrialRoom:
    """照抽到的參數換好這一題的房間；門窗放不放得進新尺寸用使用者原本的牆判。"""
    chosen = store.settings.layout
    params = layout.params_from_unit(unit, chosen, project=store.project)
    if chosen.room_range is None:
        return TrialRoom(store.project, params, layout.params_to_meters(params), 0.0)
    room = layout.room_from_unit(unit, chosen, store.project)
    plan = layout.plan_from_unit(unit, chosen, store.project)
    # 房間尺寸換了，門窗跟著挪、空出來的地方補回那一面的初始材質；
    # 門窗照原大小放不進去就是這一題不合法，跟其他硬限制一起記。
    plan_searched = chosen.room_range.plan is not None
    project, short = refit_walls(layout.project_in(store.project, room, plan, replace_plan=True), store.project,
                                 plan_searched=plan_searched)
    return TrialRoom(project, params, layout.params_to_meters(params, room, plan=plan, plan_recorded=plan_searched), short)


def place_in(trial: TrialRoom, chosen: LayoutSettings, params: layout.LayoutParams, scheme_id: str) -> Scheme | Illegal:
    """在這一題的房間裡照三個距離擺好；過不了硬限制就回原因代碼，不建方案。"""
    placement = layout.place(trial.project, chosen, params)
    violations = constraints.check(trial.project, chosen, placement, shell_clearance=False)
    if trial.openings_short_m > 0:
        violations = (*violations, constraints.Violation(constraints.Reason.OPENINGS_DO_NOT_FIT, trial.openings_short_m))
    if violations:
        return constraints.to_illegal(violations)
    return layout.to_scheme(trial.project, placement, scheme_id)


def prepare_trial(store: SearchStore, number: int, unit: Mapping[str, float]) -> PreparedTrial:
    """照抽到的參數擺出這一題；放不下門窗或過不了硬限制就是不合法。"""
    trial = trial_room(store, unit)
    placed = place_in(trial, store.settings.layout, trial.params, f"{store.search_id}-trial-{number:06d}")
    if isinstance(placed, Illegal):
        return PreparedTrial(trial.meters, placed, None)
    return PreparedTrial(trial.meters, None, placed)


def single_score_folder(book: ledger.LedgerRead) -> bool:
    """帳本是不是 #1966 以前的單一合分：只看表頭，一列分數都沒有也分得出；計分列跟表頭不是同一制就是壞帳本，直接報錯。"""
    old = ledger.single_objective(book.header)
    if any((row.scores is None) != old for row in book.rows if row.outcome == "scored"):
        raise ValueError("第一階段帳本的計分列跟表頭不是同一制（單一合分與三項分數混在一起），不能排在同一張表")
    return old


def reject_single_score(store: SearchStore) -> None:
    """接著搜、接著細算、外圈下結論之前、寫任何檔之前先擋：舊資料夾的合分跟三項不是同一把尺，沒標明是三項的也不猜。

    帳本不在就沒有表頭可核，照舊交給後面的流程處理。
    """
    found = ledger.first_line_objectives(store.ledger_path)
    if found == "single":
        raise ValueError(SINGLE_SCORE_FOLDER)
    if found == "unmarked":
        raise ValueError(UNMARKED_FOLDER)


def recorded_unit(store: SearchStore, number: int) -> dict[str, float]:
    """帳本記的這一題抽到的參數（逐位元還原）。"""
    row = next((row for row in ledger.read_for(store).rows if row.trial_number == number), None)
    if row is None:
        raise ValueError(f"帳本沒有試算 {number}")
    return {name: float.fromhex(value) for name, value in row.unit_params_hex.items()}


def real_walls_scheme(store: SearchStore, number: int) -> Scheme:
    """從專案快照加帳本參數重建這一題的真牆方案，並核對它換成空殼就是存著的候選。"""
    from aosr.search.stage_one_nearby import own_path  # 那一支的擺位要用這裡的，只能用到時才取

    prepared = prepare_trial(store, number, recorded_unit(store, number))
    if prepared.real_walls is None:
        raise ValueError(f"試算 {number} 用帳本參數重建出來不合法，沒有真牆方案")
    saved = Scheme.model_validate_json(own_path(store.path, store.scheme_path_for(store.candidate_path(number))).read_bytes())
    if uniform_absorption_shell_scheme(prepared.real_walls) != saved:
        raise ValueError(f"試算 {number} 用帳本參數重建的房間跟存著的候選方案不同，不拿它對照")
    return prepared.real_walls


def adoption_scheme(store: SearchStore, number: int) -> Scheme:
    """01 採用與 3D 要看的那一間：使用者自己的牆與門窗。舊資料夾本來就用真牆算，照舊讀細算結果裡的方案。"""
    from aosr.search.stage_one_nearby import own_path  # 同上

    if single_score_folder(ledger.read_for(store)):
        return load_stage_one_result(own_path(store.path, store.refine_result_path(number))).scheme
    return real_walls_scheme(store, number)
