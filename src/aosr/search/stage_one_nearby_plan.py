"""決賽那一間附近的 3 組擺位怎麼挑（#1991，老闆 2026-12-16 第 2 波第 3 題）：純幾何、每次都一樣，不求解。

同一間房、同一套牆與門窗，只動三個距離：

- 座位沒鎖：整組離前牆（座位跟著移）、喇叭間距、座位離喇叭，各動一個。
- 座位鎖住：只動喇叭——離前牆、間距、兩個一起動；座位的座標一個位元都不變，離喇叭多遠由新位置推出來。

每個方向照 :data:`STEPS_M` 依序試，第一個過得了硬限制的就用；先試落在搜尋範圍裡的步，都不行才試範圍外的（註明在範圍外）。
四步都過不了就誠實記成擺不了、每一步各是什麼原因，不硬塞。步長是工程擺位誤差的量級，不是評分門檻。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.reporting.scheme import Scheme
from aosr.search import layout
from aosr.search.labels import COUNT_REASONS
from aosr.search.layout_settings import LayoutSettings, Span
from aosr.search.sampler import Illegal
from aosr.search.stage_one_nearby_record import NearbyDirection
from aosr.search.stage_one_trial import TrialRoom, place_in, real_walls_scheme, recorded_unit, trial_room
from aosr.search.store import SearchStore, refine_scheme_id

STEPS_M: tuple[float, ...] = (0.20, -0.20, 0.15, -0.15)
# 座標差不到這麼多就是同一個擺位（浮點尾數）；真正的步長差好幾個數量級。
SAME_PLACE_M = 1e-6
NOT_POSITIVE = "distance_not_positive"
INVALID_SCHEME = "scheme_invalid"
DUPLICATE = "same_as_another_placement"
_REASON_TEXT: Mapping[str, str] = COUNT_REASONS | {NOT_POSITIVE: "距離會變成零或負的", INVALID_SCHEME: "方案檢查不過",
                                                  DUPLICATE: "跟原擺位或另一組附近擺位同一個地方"}


@dataclass(frozen=True)
class NearbyAttempt:
    """試過、擺不了的一步。"""

    step_m: float
    codes: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class NearbyPlacement:
    """一個方向的結果：擺得了有方案與實際位移，擺不了就只有每一步的原因。"""

    name: NearbyDirection
    label: str
    step_m: float | None
    outside_search: bool
    scheme: Scheme | None
    attempts: tuple[NearbyAttempt, ...]

    @property
    def offset_text(self) -> str:
        return "擺不了" if self.step_m is None else f"{self.label} {self.step_m:+.2f} m"

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(sorted({code for attempt in self.attempts for code in attempt.codes}))

    @property
    def reason(self) -> str:
        return "；".join(f"{attempt.step_m:+.2f} m：{attempt.text}" for attempt in self.attempts)


@dataclass(frozen=True)
class NearbyPlan:
    """一間決賽房的 3 組附近擺位；``base`` 是驗證軸上的原擺位（真牆）。"""

    base: Scheme
    seat_locked: bool
    placements: tuple[NearbyPlacement, ...]


@dataclass(frozen=True)
class _Direction:
    name: NearbyDirection
    label: str
    moved: Callable[[layout.LayoutParams, float], layout.LayoutParams]
    quantities: tuple[str, ...]


def _front(params: layout.LayoutParams, step: float) -> layout.LayoutParams:
    return replace(params, front_distance_m=params.front_distance_m + step)


def _spacing(params: layout.LayoutParams, step: float) -> layout.LayoutParams:
    return replace(params, spacing_m=params.spacing_m + step)


def _listening(params: layout.LayoutParams, step: float) -> layout.LayoutParams:
    return replace(params, listening_distance_m=params.listening_distance_m + step)


def _front_and_spacing(params: layout.LayoutParams, step: float) -> layout.LayoutParams:
    return _spacing(_front(params, step), step)


_OPEN = (_Direction("front_distance", "喇叭與座位一起離前牆", _front, ("front_distance_m",)),
         _Direction("spacing", "喇叭間距", _spacing, ("spacing_m",)),
         _Direction("listening_distance", "座位離喇叭", _listening, ("listening_distance_m",)))
_LOCKED = (_Direction("front_distance", "喇叭離前牆（座位不動）", _front, ("front_distance_m",)),
           _Direction("spacing", "喇叭間距", _spacing, ("spacing_m",)),
           _Direction("front_and_spacing", "喇叭離前牆與間距一起（座位不動）", _front_and_spacing,
                      ("front_distance_m", "spacing_m")))


def _moved(trial: TrialRoom, chosen: LayoutSettings, direction: _Direction, step: float) -> layout.LayoutParams:
    """動一步之後的三個距離；座位鎖住時聆聽距離由新的喇叭位置推出來，不然座位會跟著跑。"""
    params = direction.moved(trial.params, step)
    if chosen.seat_locked:
        params = replace(params, listening_distance_m=layout.derived_listening_distance(
            trial.project, chosen, params.front_distance_m))
    return params


def _outside(trial: TrialRoom, chosen: LayoutSettings, direction: _Direction, step: float) -> bool:
    """這一步有沒有跑出這次搜尋的距離範圍：只影響先試誰、要不要註明，不當硬限制。"""
    for name in direction.quantities:
        span: Span = getattr(chosen, name)
        if not span.low <= getattr(trial.params, name) + step <= span.high:
            return True
    return False


def _try(trial: TrialRoom, chosen: LayoutSettings, direction: _Direction, step: float, scheme_id: str) -> Scheme | NearbyAttempt:
    try:
        params = _moved(trial, chosen, direction, step)
    except ValueError:
        return NearbyAttempt(step, (NOT_POSITIVE,), _REASON_TEXT[NOT_POSITIVE])
    try:
        placed = place_in(trial, chosen, params, scheme_id)
        if isinstance(placed, Illegal):
            codes = tuple(placed.reason.split("+"))
            return NearbyAttempt(step, codes, "、".join(_REASON_TEXT.get(code, code) for code in codes))
        return verification(placed)
    except ValueError as error:
        return NearbyAttempt(step, (INVALID_SCHEME,), f"{_REASON_TEXT[INVALID_SCHEME]}（{'；'.join(str(error).splitlines())}）")


def verification(scheme: Scheme) -> Scheme:
    """換成驗證軸（每 1 Hz 一點），跟決賽真牆那一份同一個軸。"""
    return Scheme.model_validate(scheme.model_copy(update={
        "scene": scheme.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.VERIFICATION})}).model_dump())


def same_place(one: Scheme, other: Scheme) -> bool:
    """兩份方案的喇叭與每一個座位點是不是都在同一個地方。"""
    points = [{**{name: point.as_tuple() for name, point in item.speakers.items()},
               **{f"seat:{seat.receiver_id}": seat.position_m for seat in item.receiver_set.points}} for item in (one, other)]
    return points[0].keys() == points[1].keys() and all(
        abs(a - b) <= SAME_PLACE_M for name, place in points[0].items() for a, b in zip(place, points[1][name], strict=True))


def _placement(trial: TrialRoom, chosen: LayoutSettings, direction: _Direction, scheme_id: str,
               taken: list[Scheme]) -> NearbyPlacement:
    outside = {step: _outside(trial, chosen, direction, step) for step in STEPS_M}
    attempts: list[NearbyAttempt] = []
    for step in sorted(STEPS_M, key=lambda value: outside[value]):  # 排序穩定：範圍內先、同一邊照原順序
        found = _try(trial, chosen, direction, step, scheme_id)
        if isinstance(found, NearbyAttempt):
            attempts.append(found)
        elif any(same_place(found, other) for other in taken):
            attempts.append(NearbyAttempt(step, (DUPLICATE,), _REASON_TEXT[DUPLICATE]))
        else:
            taken.append(found)
            return NearbyPlacement(direction.name, direction.label, step, outside[step], found, tuple(attempts))
    return NearbyPlacement(direction.name, direction.label, None, False, None, tuple(attempts))


def nearby_plan(store: SearchStore, number: int) -> NearbyPlan:
    """剛好 3 組、各自具名、彼此與原擺位都不同；房間與牆跟決賽真牆那一份完全相同。"""
    chosen = store.settings.layout
    base = verification(real_walls_scheme(store, number))
    trial = trial_room(store, recorded_unit(store, number))
    taken = [base]
    directions = _LOCKED if chosen.seat_locked else _OPEN
    prefix = f"{refine_scheme_id(store.search_id, number)}-nearby"
    placements = tuple(_placement(trial, chosen, item, f"{prefix}-{item.name}", taken) for item in directions)
    if any(item.scheme is not None and item.scheme.scene != base.scene for item in placements):
        raise ValueError(f"試算 {number} 的附近擺位跟真牆方案不是同一間房")
    return NearbyPlan(base, chosen.seat_locked, placements)
