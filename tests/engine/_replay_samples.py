"""每一道交接的固定樣本（#2208 §5）：讀 ``replay_contracts/`` 底下的 JSON，核過欄位齊全才交給考卷。

一道一個檔，換掉任一側的實作都能單獨重播。每一份寫明版本、誰做的、對照的是哪一類基準、輸入、預期輸出、怎麼比、
哪些改法必須被拒收、用哪一行指令重播。預期輸出只有三類來源：手算、沒注入搜尋聲壓的正式 04、另一端事先存好的固定資料；
由實作自己算出來的東西（摘要）只當「換版本會被發現」的釘子，不當對錯的依據。資料全部是自編的公開小房。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Final, cast

Record = dict[str, object]
FOLDER: Final = Path(__file__).parent / "replay_contracts"
FIELDS: Final = {"contract", "version", "producer", "basis", "command", "compare", "input", "expected", "rejects"}
BASES: Final = {"手算", "未注入 04", "另一端固定資料"}


def sample(name: str) -> Record:
    """``replay_contracts/<name>.json``。"""
    document = cast(Record, json.loads((FOLDER / f"{name}.json").read_bytes()))
    assert set(document) == FIELDS, f"{name} 的欄位不齊：{set(document) ^ FIELDS}"
    assert document["basis"] in BASES and document["rejects"], name
    return document


def changed(document: object, path: list[str | int], value: object) -> object:
    """抄一份、只換 ``path`` 那一格。"""
    found = copy.deepcopy(document)
    place = found
    for step in path[:-1]:
        place = cast(dict[str | int, object], place)[step]
    cast(dict[str | int, object], place)[path[-1]] = value
    return found


def rejects(name: str) -> list[tuple[str, Record]]:
    """每一種必拒的改法：（名字, 內容）。要比訊息的那一格不准是空字串——空的跟什麼都比得中，等於沒考。"""
    items = cast(list[Record], sample(name)["rejects"])
    assert all(item.get("says", name) for item in items), f"{name} 有反例沒寫要講哪一句"
    return [(str(item["name"]), item) for item in items]
