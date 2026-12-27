"""#2208 M2：兩道新交接的固定樣本重播——計算行程的開跑前檢查交給網頁、兩份規格的正式 04 交給「哪一份比較好」。

答案都是手寫在 ``replay_contracts/`` 的檔裡，不拿實作自己的輸出。開跑前檢查兩側各考一次：計算行程寫出來的檔、網頁讀出來的那幾格與那兩句。
「哪一份比較好」的 04 走完整正式管線，只有低頻聲壓是公式（:mod:`_formal_case`）；搜尋分數一律寫反，照它判就會錯。
"""
from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import pytest

from tests.engine._replay_samples import Record, changed, rejects, sample

if TYPE_CHECKING:
    from aosr.gradient.formal_verdict import FormalCandidate
    from aosr.reporting.result import SchemeResult


# ---- 計算行程 → 網頁：start-check.json ----

@pytest.mark.parametrize("name", cast(Record, sample("start_check")["input"]))
def test_start_check_file_reads_as_written(tmp_path: Path, name: str) -> None:
    """計算行程那一側寫出來的檔逐格等於樣本；網頁那一側讀同一份檔，區與那兩句也逐字等於樣本。"""
    from aosr.gradient.direct_checks import CHECK_NAMES
    from aosr.gradient.folder_files import START_CHECK_FILE, StartCheckFailure, StartCheckProgress
    from aosr.gradient.result_documents import write_json_atomic
    from aosr.gui.gradient_progress import check_progress, trouble_of

    given = cast(Record, cast(Record, sample("start_check")["input"])[name])
    wanted = cast(Record, cast(Record, sample("start_check")["expected"])[name])
    failures = tuple(StartCheckFailure(kind=cast(Literal["too_deep", "material", "other"], kind), surfaces=tuple(surfaces))
                     for kind, surfaces in cast("list[tuple[str, list[str]]]", given["failures"]))
    (tmp_path / "root").mkdir()
    write_json_atomic(tmp_path / "root" / START_CHECK_FILE, StartCheckProgress(done=cast(int, given["done"]), total=len(CHECK_NAMES), failures=failures))
    assert json.loads((tmp_path / "root" / START_CHECK_FILE).read_bytes()) == wanted["file"]
    (tmp_path / "root" / START_CHECK_FILE).write_text(json.dumps(wanted["file"]), encoding="utf-8")
    seen = check_progress(tmp_path)
    assert seen is not None and seen.model_dump(mode="json") == wanted["file"]
    assert [[list(item.surfaces), item.said, item.todo] for item in trouble_of("failed", seen, (), {})] == wanted["said"]


@pytest.mark.parametrize(("name", "item"), rejects("start_check"), ids=lambda value: value if isinstance(value, str) else "")
def test_start_check_page_refuses_every_written_counterexample(tmp_path: Path, name: str, item: Record) -> None:
    """版本不認得、數字不合理、檔寫一半：當成沒有進度，不猜第幾項。"""
    from aosr.gui.gradient_progress import CHECK_FILE, check_progress

    good = cast(Record, cast(Record, sample("start_check")["expected"])["六項都過"])["file"]
    text = json.dumps(good) if "at" not in item else json.dumps(changed(good, cast("list[str | int]", item["at"]), item["value"]))
    (tmp_path / "root").mkdir()
    place = tmp_path / "root" / CHECK_FILE
    place.write_text(json.dumps(good), encoding="utf-8")
    assert check_progress(tmp_path) is not None
    place.write_text(text[:-9] if item.get("truncate") else text, encoding="utf-8")
    assert check_progress(tmp_path) is None


# ---- 兩份正式 04 → 哪一份比較好 ----

@functools.cache
def _sound(ripple: float, left: float) -> Callable[[str, float], float]:
    return lambda speaker, frequency_hz: (left if speaker == "left" else 1.0) * (1.0 + ripple * math.cos(frequency_hz / 3.0))


def _formal(given: Record) -> SchemeResult:
    from tests.engine._formal_case import as_scheme, room, wall_result

    thickness, cavity = cast("list[float]", given["spec"])
    base = wall_result(_sound(cast(float, given["ripple"]), cast(float, given["left"])))
    return as_scheme(base, room(f"規格-{thickness}-{cavity}", spec=(thickness, cavity)))


def _candidate(name: str, given: Record) -> FormalCandidate:
    from aosr.gradient.formal_verdict import FormalCandidate
    from tests.engine._formal_case import wall_result

    fate, search = given.get("fate"), cast(float, given["search"])
    if fate is not None:
        return FormalCandidate(name, search_total=search, error="網格切不出來" if fate == "failed" else None, stopped=fate == "stopped")
    return FormalCandidate(name, _formal(given), wall_result(_sound(0.0, 1.0)), search_total=search)


def _pair(name: str) -> tuple[FormalCandidate, FormalCandidate]:
    first, second = cast("dict[str, list[Record]]", cast(Record, sample("formal_verdict")["input"])["cases"])[name]
    return _candidate("甲", first), _candidate("乙", second)


def test_formal_verdict_follows_the_formal_totals_only() -> None:
    """九種情形的狀態與勝者照樣本；兩份對調，結論不變。勝者的正式總分真的比較低，搜尋分數卻比較差。"""
    from aosr.gradient.formal_verdict import formal_verdict

    for name, wanted in cast("dict[str, list[str | None]]", sample("formal_verdict")["expected"]).items():
        pair = _pair(name)
        for given in (pair, pair[::-1]):
            verdict = formal_verdict(given)
            assert [verdict.state, verdict.winner] == wanted, (name, verdict.reason)
        totals = {row.name: row.scores.total for row in verdict.rows if row.scores is not None and row.scores.total is not None}
        if verdict.winner is not None:
            searched = {item.name: cast(float, item.search_total) for item in pair}
            assert totals[verdict.winner] == min(totals.values()) and searched[verdict.winner] == max(searched.values())


@pytest.mark.parametrize(("name", "item"), rejects("formal_verdict"), ids=lambda value: value if isinstance(value, str) else "")
def test_formal_verdict_refuses_every_written_counterexample(name: str, item: Record) -> None:
    """不是同一版、不是同一份原牆的不比；低頻是別處塞進來的整個拒收；沒分出高下的不准帶勝者。"""
    from aosr.gradient.formal_04 import InjectedFem
    from aosr.gradient.formal_verdict import FormalVerdict, formal_verdict
    from tests.engine._formal_case import as_scheme, changed_pressure, room

    first, second = _pair("甲的起伏小")
    assert second.chosen is not None and second.original is not None
    if item["change"] == "winner":
        with pytest.raises(ValueError, match=str(item["says"])):
            FormalVerdict(state="tied", reason="一樣", winner="甲", rows=())
        return
    if item["change"] == "injected":
        doubled = changed_pressure(second.chosen, lambda frequency, value: (2.0 * value.real, value.imag))
        with pytest.raises(InjectedFem, match=str(item["says"])):
            formal_verdict((first, second._replace(chosen=doubled)))
        return
    chosen, original = second.chosen, second.original
    if item["change"] == "program":
        chosen, original = (given.model_copy(update={"program_fingerprint": "calc-v1:" + "0" * 64}) for given in (chosen, original))
    else:
        original = as_scheme(original, room("另一份原牆", back=70.0))
    verdict = formal_verdict((first, second._replace(chosen=chosen, original=original)))
    assert (verdict.state, verdict.winner) == ("not_comparable", None) and str(item["says"]) in verdict.reason
