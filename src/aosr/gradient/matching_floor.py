"""#1468 六乙 6-25：聲道匹配硬底線旗標在第三階段下降與候選挑選時的用法。

六類評分對「最差聲道差超過硬底線」另立旗標 ``matching_floor_breached``（CPU 排名會淘汰這種方案），
代價與合分照算，所以起點超線的搜尋仍開得了跑、有梯度往外走；這裡只守一件事：
目前位置沒超線時，不接受走進超線的點——超線方案不能取代可排名的方案成為搜尋終點。
下降的試探點、換厚度與換樣板的候選（#1795）都照這一條；原本就超線的位置照舊只比分數。
"""
from __future__ import annotations

from collections.abc import Sequence


def floor_state(aux: object) -> bool | None:
    """六類 aux 帶的超線旗標；低頻控制鏈（沒有六類）沒有這一格，回 None＝不知道，不冒充沒超線。"""
    flag = getattr(getattr(aux, "categories", None), "matching_floor_breached", None)
    return None if flag is None else bool(flag)


def floor_breached(aux: object) -> bool:
    """六類 aux 帶旗標且為真才算超線；低頻控制鏈（沒有六類）一律不算。"""
    return floor_state(aux) is True


def crosses_matching_floor(current: object, candidate: object) -> bool:
    """從未超線走進超線為真；原本就超線的位置照舊只比分數。"""
    return floor_breached(candidate) and not floor_breached(current)


def enters_breach(baseline: bool | None, candidate: bool | None) -> bool:
    """帳本記的兩格旗標：基準確定沒超線、候選確定超線才為真；舊帳本沒記（None）不下判斷。"""
    return baseline is False and candidate is True


def accepted_index(baseline: bool | None, candidates: Sequence[tuple[float | None, bool | None]],
                   threshold: float) -> int | None:
    """換厚度與換樣板共用的挑選（搜尋挑、帳本讀回驗，同一支）：``candidates`` 是每個候選的（改善, 超線旗標）。

    不可估的、會從沒超線換進超線的先拿掉，剩下的取改善最大那一個（同值取排在前面的），改善「超過」門檻才接受。
    回它的序號；沒有就 None。基準指重調後的基準，不是這一輪的起點。
    """
    allowed = [(improvement, -index) for index, (improvement, breached) in enumerate(candidates)
               if improvement is not None and not enters_breach(baseline, breached)]
    if not allowed or max(allowed)[0] <= threshold:
        return None
    return -max(allowed)[1]


def check_flags_recorded(flags: Sequence[bool | None], where: str) -> None:
    """一本帳裡有一列記了旗標，之後每一列都要有：缺了就不知道有沒有超線，不當成沒超線收下。"""
    recorded = False
    for index, flag in enumerate(flags):
        if flag is None and recorded:
            raise ValueError(f"{where}第 {index} 列沒有記左右聲道差有沒有超過硬底線，前面的列有記：帳本缺格，不收")
        recorded = recorded or flag is not None


def check_decision_flags(baseline: bool | None, outcomes: Sequence[tuple[bool, bool | None]]) -> None:
    """一輪決定的旗標同進同出：基準記了，每個可估的候選都要記；基準沒記（舊帳本）就都不准記；不可估的候選一律沒有。"""
    if any((flag is not None) != (baseline is not None and estimable) for estimable, flag in outcomes):
        raise ValueError("左右聲道差的超線旗標要基準與每個可估的候選都記，或整輪都沒記（舊帳本）；不可估的候選不記")
