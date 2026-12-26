"""一段下降停在哪裡：停止原因的封閉集合、再走一步之前的判斷，與帳本讀回時照數字重算的核對。

下降（``material_gradient``）與兩本帳（``material_gradient_ledger``、``template_ledger``）共用這一支，所以單步改善早停
（#2176，門檻住 ``material_gradient.toml`` 的 ``[retune].improvement_stop``）走的時候跟重播的時候得出同一個答案。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, Protocol

STOP_UNESTIMABLE: Final = "起點不可估"
STOP_GRADIENT: Final = "梯度夠小"
STOP_STEP: Final = "步長到下限"
STOP_MAX_STEPS: Final = "步數到上限"
# 只有空腔重調會記（#2176）：剛走完的那一步，目標改善不超過 ``[retune].improvement_stop``。
STOP_SMALL_GAIN: Final = "單步改善早停"
StopReason = Literal["梯度夠小", "步長到下限", "步數到上限", "起點不可估", "單步改善早停"]
STOP_REASONS: Final[tuple[StopReason, ...]] = (STOP_GRADIENT, STOP_STEP, STOP_MAX_STEPS, STOP_UNESTIMABLE, STOP_SMALL_GAIN)
# 空腔重調的三種段（兩本帳共用這幾個名字）：單步改善早停只管它們，不管前半的連續下降。
RETUNE_PHASES: Final = frozenset(("retune", "baseline_retune", "candidate_retune"))


def gains_too_little(before: float, after: float, improvement_stop: float | None) -> bool:
    """一步重調的改善（走之前的值減走之後的值）是不是不超過早停門檻（#2176）；剛好等於、沒改善、變差都算。

    None 是沒有這條規則。下降與兩本帳本讀回時的核對共用這一把，吃的都是帳本記的那個值，所以重播得出同一個答案。"""
    return improvement_stop is not None and before - after <= improvement_stop


class SteppedValue(Protocol):
    """下降走過的一步：判斷要不要停只看這兩格。"""

    @property
    def value(self) -> float: ...
    @property
    def gradient_norm(self) -> float: ...


def descent_ended(steps: Sequence[SteppedValue], max_steps: int, gradient_norm_stop: float | None,
                  improvement_stop: float | None) -> StopReason | None:
    """再走一步之前，這一段是不是該停了、停在哪一個原因；兩個門檻給 None 就是這一段不看那一條。只有起點那一列沒有改善可看。"""
    if gradient_norm_stop is not None and steps[-1].gradient_norm < gradient_norm_stop:
        return STOP_GRADIENT
    if len(steps) - 1 >= max_steps:
        return STOP_MAX_STEPS
    if len(steps) > 1 and gains_too_little(steps[-2].value, steps[-1].value, improvement_stop):
        return STOP_SMALL_GAIN
    return None


class RetuneRow(Protocol):
    """帳本列（兩本都是）：核單步改善早停要看的那幾格。"""

    @property
    def step(self) -> int: ...
    @property
    def phase(self) -> str: ...
    @property
    def round(self) -> int | None: ...
    @property
    def candidate(self) -> str | None: ...
    @property
    def value(self) -> float: ...
    @property
    def stop_reason(self) -> str | None: ...


def check_small_gains(rows: Sequence[RetuneRow], improvement_stop: float | None, where: str) -> None:
    """重調段逐步照標頭記的門檻重算單步改善早停（兩本帳本共用，#2176）：記了早停的那一步，改善真的不超過門檻；改善不超過
    門檻的那一步就是那一段的最後一步，記早停或「步數到上限」（同一步也走滿了）。沒有這條規則（None）的帳本不准出現早停。"""
    previous: RetuneRow | None = None
    for row in rows:
        same = previous is not None and (previous.phase, previous.round, previous.candidate) == (
            row.phase, row.round, row.candidate)
        small = (row.phase in RETUNE_PHASES and same and previous is not None
                 and gains_too_little(previous.value, row.value, improvement_stop))
        if row.stop_reason == STOP_SMALL_GAIN and not small:
            raise ValueError(f"{where}第 {row.step} 列記「{STOP_SMALL_GAIN}」，但標頭沒記早停門檻，或那一步的改善超過門檻 {improvement_stop}")
        if small and row.stop_reason not in (STOP_SMALL_GAIN, STOP_MAX_STEPS):
            raise ValueError(f"{where}第 {row.step} 列那一步的改善不超過門檻 {improvement_stop}，這一段該停在這裡並記"
                             f"「{STOP_SMALL_GAIN}」，記的是「{row.stop_reason}」")
        previous = row
