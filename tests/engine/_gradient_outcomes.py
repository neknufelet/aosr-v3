"""兩份第三階段搜尋的結果一不一樣（#2080 的兩支本機重考卷共用；比較器自己的考卷是 ``test_gradient_outcomes.py``）。

一份結果是三個檔：主帳 ``ledger.jsonl``、換樣板帳 ``templates.jsonl``、``result.json``。三個都要在，結果檔與換樣板帳
記的雜湊要對得上現在的檔，結果檔還要先過產品的正式讀檔（:func:`outcome`）；少一個或讀不過就報錯，不當成「都一樣壞所以
相同」。比的時候只拿掉秒數與含秒數的雜湊。

比兩層（:func:`assert_same`）：
1. 決定：每一個不是浮點數的格子逐格相同，布林跟整數算不同；浮點數（含十六進位浮點字串）換成記號，只留「這裡有一個
   數」。所以數值略有不同不算，數值變成空值、變成無限大或整格不見一定不同。
2. 數值相等（Python 的等號：不設容差，只有 0.0 與 -0.0 算同一個）：對照組（同一個輸入、同一個跑法連跑兩次）每一格數值
   都相等時，被比的也要都相等；對照組自己就差末位（顯卡每跑不保證相同）時只比決定，差多少印出來。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from aosr.gradient.material_gradient_ledger import read_ledger
from aosr.gradient.search_documents import parse_result
from aosr.gradient.template_ledger import read_template_ledger

Record = dict[str, object]
LEDGER, TEMPLATES, RESULT = "ledger.jsonl", "templates.jsonl", "result.json"
# 帳本把位置向量寫成十六進位浮點字串（``theta_hex``，``float.hex()``）：那也是數值、不是決定。
HEX_FLOAT: Final = re.compile(r"-?0x[0-9a-f]+(\.[0-9a-f]*)?p[-+][0-9]+\Z")


@dataclass(frozen=True)
class Mark:
    """比決定時換上去的記號：自成一型，帳本裡寫著同樣字的字串不會跟它相等。"""

    kind: str


NUMBER, HEX_NUMBER, NOT_FINITE = Mark("數值"), Mark("十六進位數值"), Mark("不是有限的數")
TRUE, FALSE = Mark("是"), Mark("否")  # Python 的 True == 1：布林也換成記號，才跟整數分得開
# 兩張卡那一題要跑哪幾批（名字 → 卡號；同一批同時跑）：各自單獨、0 號卡再單獨一次當對照組、最後兩張卡同時。
# 單獨的排前面：編譯快取由第一份寫好，之後每一份讀的都是同一份編譯結果，差別只剩用哪張卡、有沒有同時跑。
TWO_CARD_RUNS: Final[tuple[dict[str, int | None], ...]] = (
    {"card0_alone": 0}, {"card1_alone": 1}, {"card0_alone_again": 0}, {"card0": 0, "card1": 1})


def digest(folder: Path) -> dict[str, str]:
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def only_folder(root: Path) -> Path:
    (folder,) = [path for path in root.iterdir() if not path.name.startswith(".")]
    return folder


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcome(root: Path) -> Record:
    """``root`` 底下那一份搜尋的三個檔，照原文讀（空值與缺格原樣留著）；檔不齊、結果檔過不了產品的正式讀檔
    （``parse_result``：分數必填、輪數要是整數…）或雜湊對不上就報錯。"""
    folder = only_folder(root)
    missing = [name for name in (LEDGER, TEMPLATES, RESULT) if not (folder / name).is_file()]
    if missing:
        raise AssertionError(f"{folder} 少了 {'、'.join(missing)}")
    books = {name: [cast(Record, json.loads(line)) for line in (folder / name).read_text(encoding="utf-8").splitlines()]
             for name in (LEDGER, TEMPLATES)}
    try:
        parse_result((folder / RESULT).read_bytes())
    except ValueError as error:
        raise AssertionError(f"{folder} 的 {RESULT} 過不了產品的正式讀檔：{error}") from error
    result = cast(Record, json.loads((folder / RESULT).read_text(encoding="utf-8")))
    recorded = (result["ledger_sha256"], result["template_ledger_sha256"], books[TEMPLATES][0]["base_ledger_sha256"])
    if recorded != (_sha256(folder / LEDGER), _sha256(folder / TEMPLATES), _sha256(folder / LEDGER)):
        raise AssertionError(f"{folder} 結果檔或換樣板帳記的雜湊跟現在的帳本對不上")
    timed = ("seconds", "ledger_sha256", "template_ledger_sha256", "base_ledger_sha256")

    def bare(row: Record) -> Record:
        return {key: value for key, value in row.items() if key not in timed}
    return {"folder": folder.name, "ledger": [bare(row) for row in books[LEDGER]],
            "templates": [bare(row) for row in books[TEMPLATES]], "result": bare(result)}


def checked_outcome(root: Path) -> Record:
    """真的跑出來的那一份：兩本帳先過產品自己的讀帳核對，換樣板段要真的求過值、做過決定（不然比了也沒考到）。"""
    folder = only_folder(root)
    found = outcome(root)
    read_ledger(folder / LEDGER)
    _, rows = read_template_ledger(folder / TEMPLATES)
    decisions = [row.decision for row in rows if row.decision is not None]
    assert decisions and decisions[0].quick_count > 0 and decisions[0].outcomes, "換樣板段沒有求值就停了，考卷的設定要換"
    assert decisions[-1].total_evaluations == cast(Record, found["result"])["template_evaluations"]
    return found


def decisions_only(value: object) -> object:
    """只留決定：浮點數與布林換成記號（整數、其餘字串、空值、清單長度與鍵照留）。"""
    if isinstance(value, bool):
        return TRUE if value else FALSE
    if isinstance(value, float):
        return NUMBER if math.isfinite(value) else NOT_FINITE
    if isinstance(value, str) and HEX_FLOAT.fullmatch(value):
        return HEX_NUMBER
    if isinstance(value, dict):
        return {key: decisions_only(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decisions_only(item) for item in value]
    return value


def largest_relative_gap(first: object, second: object) -> float:
    """兩份決定相同的紀錄裡，浮點數最大的相對差（只給人看，不當門檻）。"""
    if isinstance(first, str) and isinstance(second, str) and HEX_FLOAT.fullmatch(first) and HEX_FLOAT.fullmatch(second):
        first, second = float.fromhex(first), float.fromhex(second)
    if isinstance(first, float) and isinstance(second, float):
        return abs(first - second) / max(abs(first), abs(second), 1e-300)
    if isinstance(first, dict) and isinstance(second, dict):
        return max((largest_relative_gap(first[key], second[key]) for key in first.keys() & second.keys()), default=0.0)
    if isinstance(first, list) and isinstance(second, list):
        return max((largest_relative_gap(x, y) for x, y in zip(first, second, strict=False)), default=0.0)
    return 0.0


def assert_same(subject: Record, alone: Record, control: tuple[Record, Record], label: str) -> None:
    """``subject`` 跟 ``alone`` 決定逐格相同；``control`` 兩次數值相等時，數值也要相等（見檔頭）。"""
    assert decisions_only(control[0]) == decisions_only(control[1]), "對照組兩次的決定就不同"
    assert decisions_only(subject) == decisions_only(alone), label
    if control[0] == control[1]:
        assert subject == alone, f"{label}：對照組兩次數值相等，這一跑卻不同"
    sys.stderr.write(f"{label}：決定相同；浮點最大相對差 {largest_relative_gap(subject, alone):.3g}"
                     f"（對照組兩次 {largest_relative_gap(*control):.3g}）\n")


def assert_two_cards(outcomes: Mapping[str, Record]) -> None:
    """:data:`TWO_CARD_RUNS` 跑完的那幾份：同時跑的每一份跟自己那張卡單獨跑的比，兩張卡單獨跑的互相比。"""
    control = (outcomes["card0_alone"], outcomes["card0_alone_again"])
    assert_same(outcomes["card0"], outcomes["card0_alone"], control, "0 號卡同時跑對單獨跑")
    assert_same(outcomes["card1"], outcomes["card1_alone"], control, "1 號卡同時跑對單獨跑")
    assert_same(outcomes["card1_alone"], outcomes["card0_alone"], control, "1 號卡對 0 號卡（都單獨跑）")
