"""比較兩份第三階段搜尋的那一支（``_gradient_outcomes``）自己的考卷：用造錯的帳證明每一種錯都會紅（#2080 返工）。

真的比是在本機重考卷裡（要跑搜尋、要顯卡）；這裡用手寫的小帳，雲端每次都考。以前的比較器只讀主帳、把數值跟空值當成
同一種、也沒跑「1 號卡單獨」，換樣板帳整本不見還是說「決定相同」。
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient.search_documents import RESULT_VERSION
from tests.engine._gradient_outcomes import LEDGER, RESULT, TEMPLATES, TWO_CARD_RUNS, Record, assert_same, assert_two_cards, outcome

NOISE = 1e-6  # 顯卡兩次跑的末位差（造出來的）；比例，不是門檻


def _books(scale: float = 1.0) -> dict[str, list[Record]]:
    """一份跑完的搜尋：主帳、換樣板帳、結果檔。欄名照產品，數字是編的；``scale`` 把每個浮點數乘上去（顯卡末位差）。"""
    return {
        LEDGER: [{"ledger_version": "v", "mesh_hash": "m"},
                 {"step": 0, "phase": "round_decision", "theta_hex": [(0.05 * scale).hex()], "value": 2.0 * scale, "gradient_norm": None,
                  "seconds": 3.0, "stop_reason": "沒有改善", "decision": {"accepted": None, "total_evaluations": 9}}],
        TEMPLATES: [{"ledger_version": "t", "base_ledger_sha256": ""},
                    {"step": 0, "phase": "quick_score", "candidate": "x0->fam_b", "value": 1.9 * scale, "seconds": 1.0, "stop_reason": None,
                     "decision": None},
                    {"step": 1, "phase": "template_decision", "candidate": None, "value": 1.5 * scale, "seconds": 2.0,
                     "stop_reason": "換樣板輪數到上限", "decision": {"accepted": "x0->fam_b", "quick_count": 1, "baseline_value": 2.0 * scale}}],
        # 結果檔要過得了產品的正式讀檔（``parse_result``）
        RESULT: [{"format_version": RESULT_VERSION, "gradient_id": "abc", "surfaces": [], "variable_names": ["x0.layer1.thickness_m"],
                  "theta_hex": [(0.05 * scale).hex()], "value": 1.5 * scale, "screening_total": 1.2 * scale,
                  "components": {"low_frequency_axis_low": 0.5, "low_frequency_axis_mid": 0.4, "low_frequency_axis_seat": 0.3,
                                 **{name: 0.25 for name in ("timbre_cost", "listening_cost", "reflections_cost", "reverberation_cost",
                                                            "matching_cost", "low_frequency_cost", "product_total")},
                                 "objective_total": 1.5 * scale},
                  "round_stop_reason": "沒有改善", "stop_reason": "換樣板輪數到上限", "evaluations": 9, "rounds": 1,
                  "template_rounds": 1, "template_evaluations": 5, "ledger_sha256": "", "template_ledger_sha256": ""}],
    }


def _write(root: Path, books: dict[str, list[Record]]) -> Path:
    """寫成一個搜尋資料夾，三處雜湊照實際的檔重記（造錯帳時也重記：剩下的只有內容不同）。"""
    folder = root / "gradient-abc"
    folder.mkdir(parents=True)

    def lines(name: str) -> str:
        path = folder / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in books[name]), encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()
    base = lines(LEDGER)
    books[TEMPLATES][0]["base_ledger_sha256"] = base
    books[RESULT][0].update(ledger_sha256=base, template_ledger_sha256=lines(TEMPLATES))
    lines(RESULT)
    return root


def _outcome(root: Path, change: Callable[[dict[str, list[Record]]], object] = lambda books: None, scale: float = 1.0) -> Record:
    books = _books(scale)
    change(books)
    return outcome(_write(root, books))


def _set(book: str, row: int, key: str, value: object) -> Callable[[dict[str, list[Record]]], object]:
    return lambda books: books[book][row].update({key: value})


FORGERIES: dict[str, Callable[[dict[str, list[Record]]], object]] = {
    "換樣板帳的停止原因": _set(TEMPLATES, -1, "stop_reason", "沒有可換的樣板"),
    "換樣板帳接受了別的": _set(TEMPLATES, -1, "decision", {"accepted": None, "quick_count": 1, "baseline_value": 2.0}),
    "換樣板帳試了別的": _set(TEMPLATES, 1, "candidate", "xL->fam_b"),
    "換樣板帳少一列": lambda books: books[TEMPLATES].pop(1),
    "換樣板帳標頭": _set(TEMPLATES, 0, "ledger_version", "別版"),
    "換樣板帳數值變空": _set(TEMPLATES, 1, "value", None),
    "換樣板帳數值不見": lambda books: books[TEMPLATES][1].pop("value"),
    "換樣板帳數值無限大": _set(TEMPLATES, 1, "value", float("inf")),
    "主帳停止原因": _set(LEDGER, -1, "stop_reason", "輪數到上限"),
    "主帳數值變空": _set(LEDGER, -1, "value", None),
    "主帳位置變空": _set(LEDGER, -1, "theta_hex", [None]),
    "主帳空值變數值": _set(LEDGER, -1, "gradient_norm", 0.5),
    "結果檔停止原因": _set(RESULT, 0, "stop_reason", "沒有可換的樣板"),
    "結果檔數值變空": _set(RESULT, 0, "value", None),
    "結果檔數值不見": lambda books: books[RESULT][0].pop("value"),
    "結果檔輪數是布林": _set(RESULT, 0, "template_rounds", True),
    "換樣板帳整數變布林": _set(TEMPLATES, -1, "decision", {"accepted": "x0->fam_b", "quick_count": True, "baseline_value": 2.0}),
    "換樣板帳數值變成記號那串字": _set(TEMPLATES, 1, "value", "<數值>"),
    "主帳位置變成記號那串字": _set(LEDGER, -1, "theta_hex", ["<十六進位數值>"]),
}


@pytest.mark.parametrize("noisy", [False, True], ids=["對照組數值相等", "對照組差末位"])
@pytest.mark.parametrize("forgery", FORGERIES)
def test_a_wrong_book_is_red(tmp_path: Path, forgery: str, noisy: bool) -> None:
    """抓錯帳被當成「決定相同」：顯卡對照組自己差末位的時候也要紅。"""
    alone = _outcome(tmp_path / "alone")
    again = _outcome(tmp_path / "again", scale=1.0 + NOISE if noisy else 1.0)
    with pytest.raises(AssertionError):
        assert_same(_outcome(tmp_path / "subject", FORGERIES[forgery]), alone, (alone, again), forgery)


@pytest.mark.parametrize("forgery", ["結果檔數值變空", "結果檔數值不見", "結果檔輪數是布林"])
def test_every_result_wrong_the_same_way_is_red(tmp_path: Path, forgery: str) -> None:
    """抓大家一起錯：每一份結果檔都缺分數（或都是空值、輪數都是布林）時互相比一定相同，要靠正式讀檔擋。"""
    with pytest.raises(AssertionError, match="正式讀檔"):
        assert_two_cards({name: _outcome(tmp_path / name, FORGERIES[forgery]) for batch in TWO_CARD_RUNS for name in batch})


@pytest.mark.parametrize("name", [LEDGER, TEMPLATES, RESULT])
def test_a_missing_file_is_red(tmp_path: Path, name: str) -> None:
    """抓缺檔：以前換樣板帳整本不見，兩邊照樣「相同」。"""
    root = _write(tmp_path, _books())
    (root / "gradient-abc" / name).unlink()
    with pytest.raises(AssertionError, match=f"少了 {name}"):
        outcome(root)


@pytest.mark.parametrize("name", [LEDGER, TEMPLATES])
def test_a_book_changed_after_the_result_was_written_is_red(tmp_path: Path, name: str) -> None:
    """抓結果檔寫完之後帳本又被動過（結果檔、換樣板帳各記了雜湊）。"""
    root = _write(tmp_path, _books())
    with (root / "gradient-abc" / name).open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    with pytest.raises(AssertionError, match="雜湊"):
        outcome(root)


def test_numbers_only_have_to_match_when_the_control_does(tmp_path: Path) -> None:
    """對照：數值略有不同，對照組自己也差末位時收（只印差多少），對照組數值相等時要紅；完全一樣一定收。"""
    alone, again, shifted = (_outcome(tmp_path / name, scale=scale)
                             for name, scale in (("alone", 1.0), ("again", 1.0 + NOISE), ("shifted", 1.0 - 3 * NOISE)))
    assert_same(shifted, alone, (alone, again), "差末位")
    assert_same(copy.deepcopy(alone), alone, (alone, copy.deepcopy(alone)), "一樣")
    with pytest.raises(AssertionError, match="數值相等"):
        assert_same(shifted, alone, (alone, copy.deepcopy(alone)), "差末位")


def _two_card_outcomes(root: Path, wrong: Callable[[int | None, bool], bool]) -> dict[str, Record]:
    """照 ``TWO_CARD_RUNS`` 排的每一批造一份結果；``wrong(卡號, 是不是單獨跑)`` 說哪一份的換樣板決定不同。"""
    runs = [(name, card, len(batch) == 1) for batch in TWO_CARD_RUNS for name, card in batch.items()]
    return {name: _outcome(root / name, FORGERIES["換樣板帳接受了別的"] if wrong(card, alone) else lambda books: None,
                           scale=1.0 + place * NOISE)
            for place, (name, card, alone) in enumerate(runs)}


def test_two_card_runs_that_agree_are_green(tmp_path: Path) -> None:
    assert_two_cards(_two_card_outcomes(tmp_path, lambda card, alone: False))


@pytest.mark.parametrize(("bad_card", "bad_alone"), [(0, False), (1, False), (0, True), (1, True)],
                         ids=["0號卡同時跑錯", "1號卡同時跑錯", "0號卡單獨跑錯", "1號卡單獨跑錯"])
def test_either_card_going_wrong_is_red(tmp_path: Path, bad_card: int, bad_alone: bool) -> None:
    """抓沒排到或沒比到的那一跑：以前沒有「1 號卡單獨跑」，它跟別人不同也看不出來。"""
    outcomes = _two_card_outcomes(tmp_path, lambda card, alone: (card, alone) == (bad_card, bad_alone))
    with pytest.raises(AssertionError):
        assert_two_cards(outcomes)


def test_both_cards_wrong_only_when_together_is_red(tmp_path: Path) -> None:
    """抓只拿兩張卡互相比：同時跑時兩份錯得一樣，要跟單獨跑的比才看得到。"""
    outcomes = _two_card_outcomes(tmp_path, lambda card, alone: not alone)
    assert cast(object, outcomes["card0"]) != outcomes["card0_alone"]
    with pytest.raises(AssertionError):
        assert_two_cards(outcomes)
