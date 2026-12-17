"""第一階段細算的唯讀文字投影；不呼叫選席或計算。"""
from __future__ import annotations

from aosr.reporting.stage_one_result import StageOneResult, identity_differences, stage_one_comparison_identity
from aosr.search.labels import plan_cells_text
from aosr.search.run import ComputeFailed, IdentityChanged
from aosr.search.stage_one_nearby import nearby_text, shown_nearby
from aosr.search.stage_one_pareto import AXES_TEXT, axes_text, layer_text, stage_one_axes
from aosr.search.stage_one_real_walls import real_walls_text, shown_real_walls
from aosr.search.stage_one_refine_record import (RefinedSeat, StageOneRefineStatus, read_stage_one_refined_result)
from aosr.search.stage_one_reflections import reflections_text, shown_reflections
from aosr.search.stage_one_selection_contract import CONTROLS, Role, SelectionSeat, StageOneSelection, big_peak, percent, role_text
from aosr.search.store import SearchStore


def _number(value: float | None) -> str:
    return "量不到" if value is None else f"{value:.6f}"


def _channels(result: StageOneResult) -> str:
    items = []
    for speaker in result.evaluation.speakers:
        p = speaker.payload
        items.append(f"{speaker.speaker_id} " + ("不可估" if p is None else
            f"{p.own_line_ripple_rms_db:.6f}／{p.seat_robustness_rms_db:.6f}"))
    return "；".join(items)


def _mismatch(result: StageOneResult, refined: RefinedSeat, status: StageOneRefineStatus) -> str | None:
    """重新讀到的檔要跟摘要記的一致；細算後被換掉的檔不准拿新數字配舊名次與舊的同表判定。"""
    if big_peak(result) != refined.big_peak_db:
        return "大峰"
    single, identity = status.selection.single_score, stage_one_comparison_identity(result)
    if refined.state == "scored" and (result.score.screening_total != refined.score if single
                                      else stage_one_axes(result) != refined.axes):
        return "合分" if single else "三項"
    usable = result.score.state == "scored" if single else stage_one_axes(result) is not None
    if refined.state in ("scored", "unassessed") and usable != (refined.state == "scored"):
        return "可估狀態"
    if status.comparison_identity is not None:
        # 舊摘要沒記三項尺的設定，只比當時就有的那幾欄。
        same = identity == status.comparison_identity if single else not identity_differences(identity, status.comparison_identity)
        if same != (refined.state != "incomparable"):
            return "比較身分"
    return None


def _row(store: SearchStore, status: StageOneRefineStatus, seat: SelectionSeat, refined: RefinedSeat | None) -> str:
    meters = seat.params_m
    roles = "、".join(role_text(role, seat.search_rank) for role in seat.roles)
    rank = str(refined.refine_rank) if refined is not None and refined.refine_rank is not None else "—"
    detail, score, peak = "尚未完成", "—", "量不到"
    if seat.error is not None:
        detail = f"讀不回：{seat.error}"
    elif refined is not None and refined.state != "pending":
        try:
            result = read_stage_one_refined_result(store, seat.trial_number)
        except (OSError, ValueError, ComputeFailed, IdentityChanged) as error:
            rank, detail = "—", f"細算結果讀不回：{error}"
        else:
            changed = _mismatch(result, refined, status)
            if changed is not None:
                rank, detail = "—", f"細算結果跟摘要記的{changed}不同（細算後結果檔被換過），要重跑細算"
            else:
                detail = _channels(result)
                score = (_number(result.score.screening_total) if status.selection.single_score else axes_text(stage_one_axes(result)))
                peak = _number(refined.big_peak_db)
                if refined.reason:
                    detail += f"；{refined.reason}"
    if seat.peak_reason is not None:
        detail += f"；搜尋軸大峰量不到：{seat.peak_reason}"
    room = (f"{meters['room_Lx']:.6f}×{meters['room_Ly']:.6f}×{meters['room_Lz']:.6f}{plan_cells_text(meters, store.settings.layout.front_wall)}｜"
            if store.settings.layout.room_range is not None else "")
    if status.selection.single_score:
        shown = f"{_number(seat.search_score)}｜{score}"
    else:
        layer, real = (None, None) if refined is None else (refined.pareto_layer if rank != "—" else None, refined.real_walls)
        shown = (f"{axes_text(seat.axes)}｜{score}｜{layer_text(layer)}｜"
                 f"{real_walls_text(shown_real_walls(store, seat.trial_number, real))}")
    return (f"{rank}｜試算 {seat.trial_number}｜{seat.search_rank}｜{roles}｜"
        f"{meters['front_distance']:.6f}／{meters['spacing']:.6f}／{meters['listening_distance']:.6f}｜"
        f"{room}{shown}｜{detail}｜{_number(seat.big_peak_db)}／{peak}")


def stage_one_refine_lines(store: SearchStore) -> tuple[str, ...]:
    """摘要缺席只印還沒細算；摘要壞掉只影響這一段。"""
    path = store.path / "stage_one_refine.json"
    if not path.exists():
        return ("還沒細算",)
    lines = ["細算（每 1 Hz 一點，只算有限元素）",
        "大峰＝最強峰高出這支喇叭自己那條直線多少，左右兩支取較差",
        "入選後檢查見下一段"]
    try:
        status = StageOneRefineStatus.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as error:
        return tuple([*lines, f"細算摘要讀不回：{error}"])
    try:
        return tuple([*lines, *_status_lines(store, status)])
    except (KeyError, ValueError) as error:  # 摘要通過模型、內容卻缺格：只讓這一段報錯，不拖垮整份報告。
        return tuple([*lines, f"細算摘要內容不完整：{error!r}"])


def _status_lines(store: SearchStore, status: StageOneRefineStatus) -> list[str]:
    selected = status.selection
    lines: list[str] = []
    lines.extend([f"細算狀態：{status.state}；{status.message}",
        f"前 N 設定 {selected.top_n}；本次實際 {selected.actual_top_n} 個",
        "細算名次｜試算｜搜尋名次｜角色｜離前牆／喇叭間距／聆聽距離（公尺）｜"
        + ("房間 長×寬×高（公尺）｜" if store.settings.layout.room_range is not None else "")
        + ("搜尋軸合分｜1 Hz 合分｜" if selected.single_score else
           f"搜尋軸 {AXES_TEXT}｜1 Hz {AXES_TEXT}｜帕累托｜換回真牆 1 Hz {AXES_TEXT}（只對照）｜") +
        "每支喇叭主項／穩健性｜大峰（搜尋軸／1 Hz）"])
    results = {seat.trial_number: seat for seat in status.results}
    top = [seat for seat in selected.candidates if "top_n" in seat.roles]
    top.sort(key=lambda seat: ((results[seat.trial_number].refine_rank or float("inf"))
        if seat.trial_number in results else float("inf"), seat.search_rank))
    lines.extend(_row(store, status, seat, results.get(seat.trial_number)) for seat in top)
    lines.extend(_attachment_lines(store, [results[seat.trial_number] for seat in top if seat.trial_number in results]))
    lines.append("對照（不算入選名額、不給細算名次；角色重複時共用上表結果）")
    lines.extend(_row(store, status, seat, results.get(seat.trial_number))
                 for seat in selected.candidates if "top_n" not in seat.roles)
    lines.extend(_control_lines(status))
    lines.extend(_area_lines(selected, room_varies=store.settings.layout.room_range is not None))
    timed = [seat.seconds for seat in status.results if seat.seconds is not None]
    # 結果檔存好、摘要還沒記到秒數就被砍：接續沿用那份結果，秒數查不回來，照實列出、不當成 0。
    untimed = sum(seat.seconds is None and seat.state in ("scored", "unassessed", "incomparable") for seat in status.results)
    lines.append(f"總秒數：{sum(timed):.6f} 秒（各候選第二波牆鐘加總）" + (
        f"；另有 {untimed} 份沒有計時紀錄（上次被砍時結果已存、秒數還沒記），不在總數裡" if untimed else ""))
    real = [seat.real_walls.seconds for seat in status.results if seat.real_walls is not None and seat.real_walls.seconds is not None]
    if real:
        lines.append(f"真牆對照另外花 {sum(real):.6f} 秒（{len(real)} 間，逐間重算）")
    nearby = [seat.nearby_placements.seconds for seat in status.results
              if seat.nearby_placements is not None and seat.nearby_placements.seconds is not None]
    if nearby:
        lines.append(f"附近擺位另外花 {sum(nearby):.6f} 秒（{len(nearby)} 間；各組第二波加總，不含一間一次的共用房間求解）")
    return lines


def _attachment_lines(store: SearchStore, finalists: list[RefinedSeat]) -> list[str]:
    """前 N 席各自的兩份提醒（#1991），印以前重新核對存檔；沒有附件的舊資料夾一行都不多。"""
    lines = []
    for seat in finalists:
        if seat.nearby_placements is not None:
            real = shown_real_walls(store, seat.trial_number, seat.real_walls)
            lines.append(f"試算 {seat.trial_number}：{nearby_text(shown_nearby(store, seat.trial_number, seat.nearby_placements, real))}")
        if seat.early_reflections is not None:
            lines.append(f"試算 {seat.trial_number}：{reflections_text(shown_reflections(store, seat.trial_number, seat.early_reflections))}")
    return lines


def _best_text(selected: StageOneSelection) -> str:
    return "搜尋軸合分最好" if selected.single_score else "搜尋順序最前面"


def _control_lines(status: StageOneRefineStatus) -> list[str]:
    selected = status.selection
    threshold = selected.big_peak_threshold_db
    shown = "無" if threshold is None else f"{threshold:.6f} dB"
    lines = [f"大峰對照門檻：{shown}；前 N 裡最低的大峰減差距 {selected.big_peak_control_margin_db:g} dB"]
    # 標籤只掛在真的取到的那一席；沒取到時只印原因，不留一行沒有候選的標籤。
    control = next((seat for seat in selected.candidates if "big_peak_control" in seat.roles), None)
    if control is None:
        lines.append(missing_control_text(selected, "big_peak_control"))
    else:
        lines.append(f"大峰對照＝試算 {control.trial_number}：前 N 名以外、大峰低過門檻的候選中{_best_text(selected)}")
    x = selected.far_control_min_front_distance_m
    far = next((seat for seat in selected.candidates if "far_control" in seat.roles), None)
    if far is None:
        lines.append(missing_control_text(selected, "far_control"))
    else:
        lines.append(f"較遠對照＝試算 {far.trial_number}：主搜尋已採到的較遠候選中最佳"
                     f"（離前牆至少 {x:g} m；{x:g} 是工程暫定的選席分界）")
    return lines


def missing_control_text(selected: StageOneSelection, role: Role) -> str:
    """沒取到的對照一句原因；細算報告與網頁的入選清單共用同一句（老闆只看網頁）。"""
    if role == "big_peak_control":
        return f"本次未取得大峰對照：{selected.missing[role]}"
    if role == "far_control":
        x = selected.far_control_min_front_distance_m
        return f"本次未取得較遠對照，不因此判定較遠區不好（選席分界：離前牆至少 {x:g} m，工程暫定）"
    return selected.missing[role]


def missing_control_lines(selected: StageOneSelection) -> tuple[str, ...]:
    return tuple(missing_control_text(selected, role) for role in CONTROLS if role in selected.missing)


def _area_lines(selected: StageOneSelection, *, room_varies: bool) -> list[str]:
    limit, difference = selected.area_control_max_spread, selected.area_control_min_difference
    if not room_varies:
        return ["房間固定，面積對照不適用"]
    if limit is None or difference is None:
        return ["這次搜尋設定沒有面積對照的兩個門檻（設定早於面積對照），不開這一席"]
    spread = "無" if selected.top_n_area_spread is None else f"{selected.top_n_area_spread * 100:.2f}%"
    lines = [f"面積對照門檻：前 N 面積跨度（最大減最小，再除以最小）{spread}，不超過 {percent(limit)} 才開；"
             f"{percent(limit)}、{percent(difference)} 是工程暫定"]
    area = next((seat for seat in selected.candidates if "area_control" in seat.roles), None)
    if area is None:
        lines.append(missing_control_text(selected, "area_control"))
    else:
        lines.append(f"面積對照＝試算 {area.trial_number}：前 N 以外、面積比前 N 最小再小至少 {percent(difference)}"
                     f"、或比最大再大至少 {percent(difference)} 的候選中{_best_text(selected)}；"
                     "只用來比較空間代價，不宣稱已證明哪種大小或比例最好；"
                     + ("跟細算第一名的面積差、分數差與分項見入選清單" if selected.single_score else "面積與三項見入選清單"))
    return lines
