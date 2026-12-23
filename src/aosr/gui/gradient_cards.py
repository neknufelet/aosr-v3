"""網頁開第三階段搜尋時，兩張顯卡各跑一份的規則（#2080）。

整台機器原本同時只准一跑；例外只有一種：兩個搜尋步驟（開始或接續）都指定了卡、而且是不同張，才准同時跑。
卡號記在服務名尾巴（``-gpu<N>``，:func:`unit_card`），別的網頁資料夾開的也看得出來。沒指定卡的、用處理器的、終點、
建替身、第一二階段搜尋、看不出卡號的服務，一律當成佔了每一張卡（:func:`blocker`），照舊整台一次一件。

命令列直接開的只看得到一種：第一、二階段搜尋正拿著網頁 ``searches/`` 裡的資料夾（也當成佔了每一張卡）。
**命令列直接開的第三階段搜尋網頁看不到**，指定了哪張卡都一樣，不會擋（#2085）。

指定了卡的動作（開始、要建替身的準備、接續）真正做之前都重新數一次卡（:meth:`CardRules.check`）；畫面輪詢沿用
:data:`CARD_VIEW_S` 秒內數過的那一份。
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Final, TypeGuard

from aosr.gradient.gpu_cards import card_problem
from aosr.gui.systemd_launcher import UNIT_PREFIX, LaunchFailed

if TYPE_CHECKING:
    from aosr.gui.gradient_plan import GradientRequest


class ActionRefused(ValueError):
    """這一跑現在的狀態不能做這件事。"""


class CardRefused(ActionRefused):
    """指定的那張卡現在用不了（不在，或數不出這台有幾張）。"""


# 指定了卡的搜尋步驟，服務名是「工作代號-第幾步-gpu卡號」；建替身（aosr-gradient-surrogate-…）對不上這一條。
CARD_UNIT: Final = re.compile(rf"{re.escape(UNIT_PREFIX)}[0-9a-f]{{32}}-[0-9]+-gpu([0-9]+)\Z")
UNKNOWN_CARDS_TEXT: Final = "不知道這台有幾張顯卡（網頁沒查），不能指定用第幾張"
UNCOUNTED_TEXT: Final = "這一刻數不出這台有幾張顯卡，沒辦法自動分卡，這次沒有開跑；等一下再按一次"
# 畫面上「有哪幾張卡」最多沿用幾秒（清單 5 秒輪詢一次，不必每次都叫 nvidia-smi；問不到也只記這麼久）。
CARD_VIEW_S: Final = 30.0
# 現在有哪幾號卡；只回張數（整數 n）就是 0 到 n-1 號；None＝數不出來。
GpuCards = Callable[[], tuple[int, ...] | int | None]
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
    """把整台在算的三處（這個資料夾在跑的步驟〔工作代號, 服務名〕、整台的重計算服務、命令列拿著的第一二階段搜尋資料夾）
    排成「誰、哪張卡」；順序同 ``GradientJobs.active_job``。"""
    found = [(job_id, unit_card(unit)) for job_id, unit in steps]
    found.extend((unit, unit_card(unit)) for unit in sorted(units))
    return found if held is None else [*found, (held, None)]


def blocker(running: Running, card: int) -> str | None:
    """要在第 ``card`` 號卡上開搜尋步驟時擋住它的那一件：沒指定卡或同一張卡的都擋，別張卡上的不擋。"""
    return next((who for who, used in running if used is None or used == card), None)


def refusal(card: int | None, cards: tuple[int, ...] | None, *, known: bool) -> str | None:
    """指定的卡用不用得了：沒指定回 None；網頁沒交數卡的方法（``known`` 假）或卡不存在回白話原因。"""
    if card is None:
        return None
    return UNKNOWN_CARDS_TEXT if not known else card_problem(card, cards)


def selectable(cards: tuple[int, ...] | None) -> TypeGuard[tuple[int, ...]]:
    """畫面要不要出現選卡那一格：兩張以上、從 0 號起連號。"""
    return cards is not None and len(cards) >= 2 and cards == tuple(range(len(cards)))


def cards_view(cards: tuple[int, ...] | None, running: Running) -> dict[str, object]:
    """兩張卡以上才有 ``gpu_cards``：每張卡要開搜尋會被哪一件擋，給畫面照選的卡停用「開始」；一張卡、不知道幾張或中間缺號
    （有卡不見了，畫面的選項是照張數排的）是空的。"""
    if not selectable(cards):
        return {}
    return {"gpu_cards": {"count": len(cards), "busy": [blocker(running, card) for card in cards]}}


class CardRules:
    """一個網頁資料夾的選卡規則：``numbers`` 問這台現在有哪幾號卡（正式入口交 :func:`aosr.gradient.gpu_cards.card_numbers`；
    不給就不數：不能指定卡、回覆不多那一格）；``running`` 現算 :data:`Running`；``whole`` 是整台一次一件那一支
    （沒指定卡時照它，跟以前一樣）。"""

    def __init__(self, numbers: GpuCards | None, running: Callable[[], Running], whole: Callable[[], str | None]) -> None:
        self._numbers, self._running, self._whole = numbers, running, whole
        self._seen: tuple[float, tuple[int, ...] | None] | None = None  # 上次什麼時候問的、答案

    def now(self) -> tuple[int, ...] | None:
        """現在就問一次有哪幾號卡（不沿用），順手留給畫面用。"""
        found = None if self._numbers is None else self._numbers()
        cards = tuple(range(found)) if isinstance(found, int) else found
        self._seen = (time.monotonic(), cards)
        return cards

    def refresh(self) -> tuple[int, ...] | None:
        """畫面用的那一份：:data:`CARD_VIEW_S` 秒內問過就沿用（問不到也一樣，到期就再問），否則現問。
        nvidia-smi 卡住時最久等十秒，所以在工作鎖外先叫這一支，:meth:`view` 才在鎖裡用。"""
        seen = self._seen
        return seen[1] if seen is not None and time.monotonic() - seen[0] < CARD_VIEW_S else self.now()

    def conflicting(self, card: int | None) -> str | None:
        """要在第 ``card`` 號卡上開搜尋步驟時擋住它的那一件；沒指定卡照整台一次一件。"""
        return self._whole() if card is None else blocker(self._running(), card)

    def blocked_on(self, card: int | None) -> int | None:
        """擋住第 ``card`` 號卡的那一件就在那張卡上時回那張卡；它佔整台（或沒人擋、沒指定卡）回 None。"""
        return next((used for _who, used in self._running() if used is None or used == card), None) if card is not None else None

    def check(self, request: GradientRequest) -> None:
        """動作前核請求指定的卡，一律現問；用不了丟 :class:`CardRefused`。沒指定不數卡。"""
        card = request.gpu_index
        if card is None:
            return
        problem = refusal(card, self.now(), known=self._numbers is not None)
        if problem is not None:
            raise CardRefused(problem)

    def view(self) -> dict[str, object]:
        """兩張卡以上才多 ``gpu_cards`` 一格（:func:`cards_view`）；查不到服務清單時不多（清單那一格已經照講原因、不准開）。"""
        cards = self.refresh()
        try:
            return cards_view(cards, self._running() if selectable(cards) else ())
        except LaunchFailed:
            return {}
