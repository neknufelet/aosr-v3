"""網頁開第三階段搜尋時，兩張顯卡各跑一份的規則（#2080）。

整台機器原本同時只准一跑；例外只有一種：兩個搜尋步驟（開始或接續）都指定了卡、而且是不同張，才准同時跑。
卡號記在服務名尾巴（``-gpu<N>``，:func:`unit_card`），別的網頁資料夾開的也看得出來。沒指定卡的、用處理器的、終點、
建替身、第一二階段搜尋、命令列拿著的資料夾、看不出卡號的服務，一律當成佔了每一張卡（:func:`blocker`），照舊整台一次一件。
"""
from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Final

from aosr.gradient.gpu_cards import card_problem
from aosr.gui.systemd_launcher import UNIT_PREFIX, LaunchFailed

if TYPE_CHECKING:
    from aosr.gui.gradient_plan import GradientRequest

# 指定了卡的搜尋步驟，服務名是「工作代號-第幾步-gpu卡號」；建替身（aosr-gradient-surrogate-…）對不上這一條。
CARD_UNIT: Final = re.compile(rf"{re.escape(UNIT_PREFIX)}[0-9a-f]{{32}}-[0-9]+-gpu([0-9]+)\Z")
UNKNOWN_CARDS_TEXT: Final = "不知道這台有幾張顯卡（網頁沒查），不能指定用第幾張"
GpuCards = Callable[[], int | None]
# 還在算的每一件（工作代號或服務名）與它用哪張卡（None＝沒指定或看不出來，當成佔了每一張）。
Running = Sequence[tuple[str, int | None]]


def unit_card(unit: str) -> int | None:
    """服務用哪張卡：指定了卡的搜尋步驟服務名尾巴是 ``-gpu<N>``；其餘回 None。"""
    found = CARD_UNIT.fullmatch(unit)
    return None if found is None else int(found.group(1))


def step_unit(job_id: str, index: int, card: int | None) -> str:
    """一步的服務名；沒指定卡跟以前一樣是「工作代號-第幾步」。"""
    return f"{UNIT_PREFIX}{job_id}-{index}" + ("" if card is None else f"-gpu{card}")


def running_cards(steps: Iterable[tuple[str, str]], units: Iterable[str], held: str | None) -> Running:
    """把整台在算的三處（這個資料夾在跑的步驟〔工作代號, 服務名〕、整台的重計算服務、命令列拿著的搜尋資料夾）
    排成「誰、哪張卡」；順序同 ``GradientJobs.active_job``。"""
    found = [(job_id, unit_card(unit)) for job_id, unit in steps]
    found.extend((unit, unit_card(unit)) for unit in sorted(units))
    return found if held is None else [*found, (held, None)]


def blocker(running: Running, card: int) -> str | None:
    """要在第 ``card`` 號卡上開搜尋步驟時擋住它的那一件：沒指定卡或同一張卡的都擋，別張卡上的不擋。"""
    return next((who for who, used in running if used is None or used == card), None)


def refusal(card: int | None, count: int | None, *, known: bool) -> str | None:
    """指定的卡用不用得了：沒指定回 None；網頁沒交數卡的方法（``known`` 假）或卡不存在回白話原因。"""
    if card is None:
        return None
    return UNKNOWN_CARDS_TEXT if not known else card_problem(card, count)


def cards_view(count: int | None, running: Running) -> dict[str, object]:
    """兩張卡以上才有 ``gpu_cards``：每張卡要開搜尋會被哪一件擋，給畫面照選的卡停用「開始」；一張卡或不知道幾張是空的。"""
    if count is None or count < 2:
        return {}
    return {"gpu_cards": {"count": count, "busy": [blocker(running, card) for card in range(count)]}}


class CardRules:
    """一個網頁資料夾的選卡規則：``count`` 數這台有幾張卡（正式入口交 :func:`aosr.gradient.gpu_cards.card_count`；第一次用到
    才數、之後沿用，卡不會在網頁開著時換；不給就不數：不能指定卡、回覆不多那一格）；``running`` 現算 :data:`Running`；
    ``whole`` 是整台一次一件那一支（沒指定卡時照它，跟以前一樣）。"""

    def __init__(self, count: GpuCards | None, running: Callable[[], Running], whole: Callable[[], str | None]) -> None:
        self._count = None if count is None else functools.cache(count)
        self._running, self._whole = running, whole

    def count(self) -> int | None:
        return None if self._count is None else self._count()

    def conflicting(self, card: int | None) -> str | None:
        """要在第 ``card`` 號卡上開搜尋步驟時擋住它的那一件；沒指定卡照整台一次一件。"""
        return self._whole() if card is None else blocker(self._running(), card)

    def problem(self, request: GradientRequest) -> str | None:
        """請求指定的卡用不用得了；沒指定不數卡、回 None。"""
        card = request.gpu_index
        return refusal(card, None if card is None else self.count(), known=self._count is not None)

    def view(self) -> dict[str, object]:
        """兩張卡以上才多 ``gpu_cards`` 一格（:func:`cards_view`）；查不到服務清單時不多（清單那一格已經照講原因、不准開）。"""
        count = self.count()
        try:
            return cards_view(count, self._running() if count is not None and count >= 2 else ())
        except LaunchFailed:
            return {}
