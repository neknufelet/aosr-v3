"""不規則房的面積對照與入選表照平面真的圍出來的面積（逐塊審主線第六步 Astra 高 6b-03）。

修前挑面積對照、列面積、列體積都用外框長乘寬：外框同為 6 × 4 m，兩側各內縮 0.8 m 那一間實際只有 14.4 m²，
門檻 15% 該入選卻被排除；入選表也把 43.2 m³ 列成 72 m³。
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

from aosr.reporting.scheme import load_scheme
from aosr.search.layout import PLAN_QUANTITIES
from aosr.search.stage_one_selection import _area_control, trial_floor_area
from aosr.search.stage_one_selection_contract import SelectionSeat
from aosr.search.settings import StageOneRefineSettings

RECTANGLE = dict.fromkeys(PLAN_QUANTITIES, 0.0)
INSET = RECTANGLE | {"plan_side_front_inset": 0.8, "plan_side_back_inset": 0.8}


def _seat(number: int, cells: dict[str, float]) -> SelectionSeat:
    return SelectionSeat(trial_number=number, roles=(), search_rank=number + 1, search_score=float(number), big_peak_db=None,
                         peak_reason="x", params_m={"room_Lx": 6.0, "room_Ly": 4.0, "front_distance": 1.0} | cells, error=None)


def test_a_cut_plan_counts_its_real_floor_area_for_the_area_control() -> None:
    project = load_scheme(Path(__file__).resolve().parents[2] / "blueprint" / "scheme_reference_room_centred.json")
    rectangle, inset = _seat(0, RECTANGLE), _seat(1, INSET)
    assert trial_floor_area(rectangle.params_m, project, "x0") == 24.0
    assert abs(trial_floor_area(inset.params_m, project, "x0") - 14.4) < 1e-9
    settings = cast(StageOneRefineSettings, SimpleNamespace(area_control_max_spread=0.1, area_control_min_difference=0.15))
    chosen, reason, spread = _area_control([rectangle, inset], [rectangle], settings, True,
                                           lambda seat: trial_floor_area(seat.params_m, project, "x0"))
    assert chosen == inset and reason is None and spread == 0.0, reason
