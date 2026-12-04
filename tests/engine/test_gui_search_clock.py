"""頁底「已算幾題 · 約剩多久」（src/aosr/gui/search_clock.py）：照這一場自己的速度估，估不出來就不估。"""
from __future__ import annotations

from aosr.gui.search_clock import finished_trials, remaining_seconds, search_clock
from aosr.search.run import SearchStatus


def test_finished_counts_scored_illegal_and_timed_out_but_not_the_batch_in_flight() -> None:
    status = SearchStatus(asked=18, computed=9, illegal=2, timed_out=(7,))
    assert finished_trials(status) == 12


def test_remaining_uses_this_runs_own_seconds_per_finished_trial() -> None:
    # 10 題花了 1800 秒（每題 180 秒），上限 150 題：還有 140 題 × 180 秒。
    status = SearchStatus(asked=12, computed=10, search_seconds={1: 1200.0, 2: 600.0}, timed_from_start=True)
    assert remaining_seconds(status, 150) == 140 * 180
    assert search_clock(status, 150) == {"finished": 10, "remaining_s": 140 * 180}


def test_no_estimate_before_the_first_trial_or_without_recorded_seconds() -> None:
    assert remaining_seconds(SearchStatus(asked=6), 150) is None
    assert remaining_seconds(SearchStatus(asked=6, computed=6), 150) is None  # 加計時之前的舊資料夾沒記秒數


def test_nothing_left_once_the_budget_is_used() -> None:
    status = SearchStatus(asked=150, computed=150, search_seconds={1: 9000.0}, timed_from_start=True)
    assert remaining_seconds(status, 150) == 0


def test_no_estimate_when_only_the_part_after_a_resume_was_timed() -> None:
    # 加計時之前開的資料夾後來才接續：秒數只有接續之後那段、題數卻是全部，估出來會太短，不估。
    status = SearchStatus(asked=60, computed=60, search_seconds={1: 600.0}, timed_from_start=False)
    assert remaining_seconds(status, 150) is None
