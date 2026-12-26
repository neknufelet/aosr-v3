"""一段下降停在哪裡：停止原因的封閉集合、再走一步之前的判斷，與帳本讀回時照數字重算的核對。

下降（``material_gradient``）與兩本帳（``material_gradient_ledger``、``template_ledger``）共用這一支，所以單步改善早停
（#2176，門檻住 ``material_gradient.toml`` 的 ``[retune].improvement_stop``）走的時候跟重播的時候得出同一個答案。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Final, Literal, Protocol

from pydantic import Field

from aosr.config.material_gradient import MaterialGradientSettings

STOP_UNESTIMABLE: Final = "起點不可估"
STOP_GRADIENT: Final = "梯度夠小"
STOP_STEP: Final = "步長到下限"
STOP_MAX_STEPS: Final = "步數到上限"
# 只有空腔重調會記（#2176）：剛走完的那一步，目標改善不超過 ``[retune].improvement_stop``。
STOP_SMALL_GAIN: Final = "單步改善早停"
StopReason = Literal["梯度夠小", "步長到下限", "步數到上限", "起點不可估", "單步改善早停"]
STOP_REASONS: Final[tuple[StopReason, ...]] = (STOP_GRADIENT, STOP_STEP, STOP_MAX_STEPS, STOP_UNESTIMABLE, STOP_SMALL_GAIN)
# 兩本帳標頭記的那兩格：只收真正的 JSON 數值，字串與布林不轉型（"0.005"、true 都拒收）。
RuleStop = Annotated[float, Field(strict=True, gt=0.0, allow_inf_nan=False)]
RuleSteps = Annotated[int, Field(strict=True, ge=1)]
# 空腔重調的三種段（兩本帳共用這幾個名字）：單步改善早停只管它們，不管前半的連續下降。
RETUNE_PHASES: Final = frozenset(("retune", "baseline_retune", "candidate_retune"))


def gains_too_little(before: float, after: float, improvement_stop: float | None) -> bool:
    """一步重調的改善（走之前的值減走之後的值）是不是不超過早停門檻（#2176）；剛好等於、沒改善、變差都算。

    None 是沒有這條規則。下降與兩本帳本讀回時的核對共用這一把，吃的都是帳本記的那個值，所以重播得出同一個答案。"""
    return improvement_stop is not None and before - after <= improvement_stop


def retune_ended(taken: int, before: float | None, after: float, max_steps: int, improvement_stop: float | None) -> StopReason | None:
    """走了 ``taken`` 步、最後一步從 ``before`` 走到 ``after``，該停在哪一個原因（實跑與帳本重算共用的順序）：先看步數上限、
    再看單步改善早停，所以同時成立記「步數到上限」；還沒走過步（``before`` 是 None）沒有改善可看。"""
    if taken >= max_steps:
        return STOP_MAX_STEPS
    if before is not None and gains_too_little(before, after, improvement_stop):
        return STOP_SMALL_GAIN
    return None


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
    return retune_ended(len(steps) - 1, steps[-2].value if len(steps) > 1 else None, steps[-1].value, max_steps, improvement_stop)


class RetuneRule(Protocol):
    """記著重調停止規則的東西：兩本帳的標頭。兩格都是 None 就是沒有單步改善早停（加這條規則之前的帳本）。"""

    @property
    def retune_improvement_stop(self) -> float | None: ...
    @property
    def retune_max_steps(self) -> int | None: ...


def retune_rule(settings: MaterialGradientSettings) -> tuple[float | None, int | None]:
    """這一份設定的重調停止規則：（早停門檻、步數上限），標頭照它寫；沒有早停就兩格都沒有，標頭逐位等於加這條規則之前。"""
    stop = settings.retune.improvement_stop
    return stop, None if stop is None else settings.retune.steps


def check_rule_pair(rule: RetuneRule) -> None:
    """門檻與步數上限要成對：只記一格就分不出「單步改善早停」與「步數到上限」，拒收。"""
    if (rule.retune_improvement_stop is None) != (rule.retune_max_steps is None):
        raise ValueError(f"單步改善早停的門檻（{rule.retune_improvement_stop}）與重調步數上限（{rule.retune_max_steps}）要一起記，標頭只記了一格")


def refuse_null_rule(document: object, where: str) -> None:
    """帳本標頭的 JSON 明寫 null 就拒收：這兩格沒有就整個鍵不寫，寫出來的 null 不是舊檔（解析後兩者都是 None，分不出來）。"""
    if isinstance(document, dict):
        for name in ("retune_improvement_stop", "retune_max_steps"):
            if name in document and document[name] is None:
                raise ValueError(f"{where}標頭的 {name} 明寫 null：沒有這條規則的舊帳本不會有這個鍵，拒收")


def check_rule_settings(rule: RetuneRule, settings: MaterialGradientSettings, where: str) -> None:
    """標頭記的重調停止規則要跟這一份設定相同；設定沒有早停時標頭也要兩格都沒有。"""
    recorded = (rule.retune_improvement_stop, rule.retune_max_steps)
    if recorded != retune_rule(settings):
        raise ValueError(f"{where}標頭記的重調停止規則（早停門檻、步數上限）是 {recorded}，設定是 {retune_rule(settings)}")


def rule_conflict(one: RetuneRule, other: RetuneRule) -> str | None:
    """同一場搜尋的兩本帳記的重調停止規則要逐格相同；不同就回講明差在哪的一句，相同（含兩邊都沒有的舊帳本）回 None。"""
    first, second = ((rule.retune_improvement_stop, rule.retune_max_steps) for rule in (one, other))
    if first == second:
        return None
    return f"兩本帳記的重調停止規則不同（早停門檻、步數上限）：主帳本 {first}，換樣板帳本 {second}"


class RetuneRow(Protocol):
    """帳本列（兩本都是）：核重調停在哪裡要看的那幾格。"""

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


def check_retune_stops(rows: Sequence[RetuneRow], rule: RetuneRule, where: str, *,
                       settings: MaterialGradientSettings | None = None, legacy: bool = False) -> None:
    """重調段逐步照標頭記的規則重算該不該停（兩本帳本共用，#2176），跟實跑同一個順序（:func:`retune_ended`）：走滿步數上限的那一步
    必記「步數到上限」；沒走滿而改善不超過門檻的那一步必記「單步改善早停」；其他步要嘛還沒停，要嘛是「步長到下限」。
    步數從每一段的起點列之後數起。沒有這條規則的帳本不准出現早停，其餘照舊（當時的上限沒記，核不了）。

    給了 ``settings``，標頭記的規則要跟它相同；``legacy`` 唯讀時，沒有這條規則的舊帳本照收。"""
    if settings is not None and not (legacy and rule.retune_improvement_stop is None and rule.retune_max_steps is None):
        check_rule_settings(rule, settings, where)
    previous: RetuneRow | None = None
    taken = 0
    for row in rows:
        same = previous is not None and (previous.phase, previous.round, previous.candidate) == (
            row.phase, row.round, row.candidate)
        taken = taken + 1 if same else 0
        limit, stop = rule.retune_max_steps, rule.retune_improvement_stop
        if limit is None or stop is None:
            if row.stop_reason == STOP_SMALL_GAIN:
                raise ValueError(f"{where}第 {row.step} 列記「{STOP_SMALL_GAIN}」，但標頭沒記早停門檻")
        elif row.phase in RETUNE_PHASES:
            before = previous.value if same and previous is not None else None
            ended = retune_ended(taken, before, row.value, limit, stop)
            if taken > limit or (row.stop_reason != ended if ended is not None else row.stop_reason not in (None, STOP_STEP)):
                gain = "還沒走" if before is None else f"改善 {before - row.value}"
                raise ValueError(f"{where}第 {row.step} 列是那一段重調的第 {taken} 步（{gain}；步數上限 {limit}、早停門檻 {stop}），"
                                 f"停止原因該是「{ended or '還沒停'}」，記的是「{row.stop_reason or '還沒停'}」")
        previous = row
