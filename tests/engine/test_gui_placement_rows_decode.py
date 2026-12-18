"""#2017 02 擺位結果讀得快、讀法不變：細算結果檔（一份約 12 MB）先用 pydantic 帶的解析器讀，它不收的一律退回標準庫重讀；
登記簿一次讀結果只讀一次。考的是「讀出來的每一格、讀不到的每一句都跟原本那一套逐位相同」，外加兩支計數（大檔不走標準庫、登記簿只讀一次）。

原本那一套＝主線 a931e8944 的寫法：每一份結果檔 ``json.loads``、每一組各讀一次登記簿；這裡把新的兩個零件換回原本的做法
（``_decode`` 換回 ``json.loads``、``_once`` 換成每叫一次就讀一次）當對照，同一個資料夾各讀一次比。
結果是控制組低頻方案（考卷共用一份），房間是考卷自編的，不是真的房間（#314）。"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import pytest

from aosr.config.quality_targets import load_quality_targets
from aosr.gui import placement_rows as rows_module
from aosr.gui.placement_rows import placement_for_trial, placement_rows
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory
from aosr.search.store import SearchStore
from tests.engine._placement_ui_cases import finished_search
from tests.engine._scheme_cache import bitwise_equal
from tests.engine.test_low_frequency_response_reload import saved as saved
from tests.engine.test_low_frequency_response_three_axis import _v1

Record = dict[str, object]
TRIAL = 1  # 換掉的是第 2 組（試算 1）那一份；其餘三組照原樣
REGISTRY_READER = "aosr.gui.placement_figures.load_quality_targets"  # 02 讀登記簿走的那一個名字
BIG = 1_000_000  # 標準庫解析超過這麼大的字串就算「大檔走了慢路」：結果檔一份約 12 MB，帳與狀態檔都不到 1 MB


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory, saved: SchemeResult) -> Path:
    """四組細算都是真的結果格式的搜尋資料夾（跟 02 瀏覽器考卷同一份）。"""
    _, _, store = finished_search(tmp_path_factory.mktemp("decode") / "data", saved)
    return store.path


@pytest.fixture
def original(folder: Path) -> Iterator[bytes]:
    """試算 1 那一份的原檔；考完寫回去，下一題照樣是四份好的。"""
    path = _result(folder)
    raw = path.read_bytes()
    try:
        yield raw
    finally:
        path.write_bytes(raw)


def _result(folder: Path, trial: int = TRIAL) -> Path:
    return SearchStore.open(folder).refine_result_path(trial)


def _edited(raw: bytes, change: Callable[[Record], None]) -> bytes:
    document = cast(Record, json.loads(raw))
    change(document)
    return json.dumps(document).encode()


def _evaluations(document: Record) -> list[Record]:
    return cast(list[Record], cast(Record, document["candidate"])["evaluations"])


def _without(category: QualityCategory) -> Callable[[Record], None]:
    def change(document: Record) -> None:
        cast(Record, document["candidate"])["evaluations"] = [item for item in _evaluations(document) if item["category"] != category.value]
    return change


def _legacy(saved: SchemeResult) -> Callable[[Record], None]:
    def change(document: Record) -> None:
        document["candidate"] = json.loads(_v1(saved).candidate.model_dump_json())
    return change


def _set(*keys: str | int, value: object) -> Callable[[Record], None]:
    def change(document: Record) -> None:
        node: object = document
        for key in keys[:-1]:
            node = cast(Record, node)[key] if isinstance(key, str) else cast(list[object], node)[key]
        if isinstance(keys[-1], str):
            cast(Record, node)[keys[-1]] = value
        else:
            cast(list[object], node)[keys[-1]] = value
    return change


def _nested(depth: int) -> object:
    node: object = []
    for _ in range(depth):
        node = [node]
    return node


def _drop(key: str) -> Callable[[Record], None]:
    def change(document: Record) -> None:
        del document[key]
    return change


# 名字 → （怎麼從原檔做出這一份, 原本那一套讀得出這一組嗎）。後五個是 pydantic 解析器不收、標準庫收的（要退回標準庫才對得上）。
CASES: dict[str, tuple[Callable[[bytes, SchemeResult], bytes], bool]] = {
    "valid": (lambda raw, _: raw, True),
    "legacy_low_frequency": (lambda raw, saved: _edited(raw, _legacy(saved)), True),
    "no_low_frequency": (lambda raw, _: _edited(raw, _without(QualityCategory.LOW_FREQUENCY_RESPONSE)), True),
    "no_reflections": (lambda raw, _: _edited(raw, _without(QualityCategory.REFLECTIONS_AND_ECHO)), True),
    "no_channel_matching": (lambda raw, _: _edited(raw, _without(QualityCategory.CHANNEL_MATCHING)), True),
    "truncated": (lambda raw, _: raw[: len(raw) // 2], False),
    "empty": (lambda raw, _: b"", False),
    "not_an_object": (lambda raw, _: b"[1, 2, 3]", False),
    "no_scheme": (lambda raw, _: _edited(raw, _drop("scheme")), False),
    "no_candidate": (lambda raw, _: _edited(raw, _drop("candidate")), False),
    "scheme_wrong_type": (lambda raw, _: _edited(raw, _set("scheme", "receiver_set", value=3)), False),
    "raw_quantities_wrong_type": (lambda raw, _: _edited(raw, _set("candidate", "evaluations", 0, "raw_quantities", value="不是清單")), False),
    "nan_in_candidate": (lambda raw, _: _edited(raw, _set("candidate", "evaluations", 0, "raw_quantities", 0, "value", value=float("nan"))), False),
    "payload_not_an_object": (lambda raw, _: _edited(raw, _set("candidate", "evaluations", 0, "payload", value=[1])), False),
    "not_utf8": (lambda raw, _: b'{"scheme": "\xff"}', False),
    "duplicate_key": (lambda raw, _: b'{"candidate": 0, ' + raw[1:], True),
    "byte_order_mark": (lambda raw, _: b"\xef\xbb\xbf" + raw, True),
    "utf16": (lambda raw, _: raw.decode("utf-8").encode("utf-16"), True),
    "lone_surrogate": (lambda raw, _: _edited(raw, _set("note", value="\ud800")), True),
    "deep_nesting": (lambda raw, _: _edited(raw, _set("note", value=_nested(400))), True),
}


def _outcome(read: Callable[[], dict[str, object]]) -> object:
    """讀的結果；讀到一半整個丟錯的，比錯的種類與那一句。"""
    try:
        return read()
    except Exception as error:  # noqa: BLE001 — 對照組：兩套丟同一種錯、同一句就算相同
        return ("raised", type(error).__name__, str(error))


def _as_before(monkeypatch: pytest.MonkeyPatch, read: Callable[[], dict[str, object]]) -> object:
    """原本那一套：大檔照樣用標準庫解析、登記簿每一組各讀一次。"""
    with monkeypatch.context() as patch:
        patch.setattr(rows_module, "_decode", json.loads)
        patch.setattr(rows_module, "_once", lambda read_registry: read_registry)
        return _outcome(read)


@pytest.mark.parametrize("case", list(CASES))
def test_rows_and_read_errors_are_bitwise_what_the_old_reading_gave(
    case: str, folder: Path, original: bytes, saved: SchemeResult, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓：換了解析器以後哪一種檔讀出來的數字、順序、進不進讀不到、讀不到那一句跟原本不一樣；壞檔被默默收下或好檔被誤判成壞。"""
    make, readable = CASES[case]
    _result(folder).write_bytes(make(original, saved))
    now = _outcome(lambda: placement_rows(folder))
    before = _as_before(monkeypatch, lambda: placement_rows(folder))
    assert bitwise_equal(now, before), (now, before) if case != "valid" else "valid 讀出來不同"
    found = cast(dict[str, object], now)
    listed = [row["trial"] for row in cast(list[Record], found["rows"])]
    errors = cast(list[Record], found["read_errors"])
    # 不准兩套一起壞成同一個樣子就算過：這一份讀得出來就在列裡、讀不出來就在讀不到裡，其餘三份照樣讀得出來。
    assert (TRIAL in listed) is readable and listed == [trial for trial in (0, 1, 2, 3) if trial != TRIAL or readable]
    assert [error["trial"] for error in errors] == ([] if readable else [TRIAL])
    if not readable:
        assert cast(str, errors[0]["problem"]).startswith("細算結果讀不到：")


@pytest.mark.parametrize("case", ["valid", "legacy_low_frequency", "no_reflections", "truncated", "not_an_object", "byte_order_mark", "utf16"])
@pytest.mark.parametrize("trial", [str(TRIAL), f"search-{TRIAL}"])
def test_the_chosen_group_detail_is_bitwise_what_the_old_reading_gave(
    case: str, trial: str, folder: Path, original: bytes, saved: SchemeResult, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """選中那一組的圖（細算那一份與搜尋中那一份）也走同一支解析：曲線、反射、座標與丟的錯都跟原本一樣。"""
    make, _ = CASES[case]
    target = SearchStore.open(folder).candidate_path(TRIAL) if trial.startswith("search-") else _result(folder)
    kept = target.read_bytes()
    try:
        target.write_bytes(make(original, saved))
        now = _outcome(lambda: placement_for_trial(folder, trial))
        before = _as_before(monkeypatch, lambda: placement_for_trial(folder, trial))
    finally:
        target.write_bytes(kept)
    assert bitwise_equal(now, before), (now, before) if case != "valid" else "valid 讀出來不同"


def test_healthy_result_files_skip_the_standard_library_parser(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#2017 根因之一：四份 12 MB 的結果檔每份都用標準庫解析（本機一份 150 ms，雲端慢機乘好幾倍）。好檔不准再走那一條。"""
    sizes: list[int] = []
    loads = json.loads

    def spy(text: str | bytes, *args: object, **kwargs: object) -> object:
        sizes.append(len(text))
        return loads(text, *args, **kwargs)  # type: ignore[arg-type]
    monkeypatch.setattr(json, "loads", spy)
    found = placement_rows(folder)
    assert len(cast(list[Record], found["rows"])) == 4
    assert [size for size in sizes if size > BIG] == []


def test_the_registry_is_read_once_per_listing(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#2017 根因之一：四組各讀一次登記簿（每次重剖整份 TOML）。一次讀結果只讀一次，四組拿到的三項照舊。"""
    calls: list[Path] = []

    def counted(path: Path) -> object:
        calls.append(path)
        return load_quality_targets(path)
    monkeypatch.setattr(REGISTRY_READER, counted)
    found = placement_rows(folder)
    assert [cast(Record, row["axes"])["state"] for row in cast(list[Record], found["rows"])] == ["scored"] * 4
    assert len(calls) == 1


def test_a_broken_registry_still_sends_every_group_to_read_errors_with_the_same_words(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """登記簿讀不到：原本每一組各讀一次、各進讀不到；只讀一次以後照樣每一組都進讀不到、那一句一樣，不准只報第一組、也不准整頁丟錯。"""
    calls: list[Path] = []

    def broken(path: Path) -> object:
        calls.append(path)
        raise ValueError("登記簿壞了（考卷自編）")
    monkeypatch.setattr(REGISTRY_READER, broken)
    now = placement_rows(folder)
    once = len(calls)
    before = _as_before(monkeypatch, lambda: placement_rows(folder))
    assert bitwise_equal(now, before), (now, before)
    assert now["rows"] == [] and [error["problem"] for error in cast(list[Record], now["read_errors"])] == [
        "細算結果讀不到：登記簿壞了（考卷自編）"] * 4
    assert once == 1 and len(calls) == 1 + 4


# 解析器本身：pydantic 那一支收下的，標準庫一定也收、而且逐位相同（鍵的順序、整數與浮點、+0.0／−0.0、NaN、無限大、重複鍵取後者）。
EDGES = [b'{"a":1,"a":2,"b":3}', b'{"b":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity,"b":-Infinity}', b'1e400', b'-0.0', b'[0.0,-0.0,0]',
         b'[1.7976931348623157e308,5e-324,0.1,2.2250738585072014e-308,1e-400]', b'[123456789012345678901234567890,-1,1.0]',
         b'{"a":"\\u00e9\xc3\xa9\\n\\/"}', b'{"a":1}\n', b' [true,false,null] ', b'{"a":"x\x01y"}', b'{"a":1,}', b'[01]',
         b'{"a":1} {"b":2}', b'\xef\xbb\xbf{"a":1}', '{"a":1}'.encode("utf-16"), b'{"a":"\\ud800"}', b"[" * 400 + b"]" * 400,
         b"[" + b"9" * 5000 + b"]", b"", b"nan", b"[1.]", b"[.5]", b"[+1]", b'"\xff"']


@pytest.mark.parametrize("raw", EDGES, ids=range(len(EDGES)))
def test_the_fast_parser_never_accepts_what_the_standard_library_refuses(raw: bytes) -> None:
    try:
        expected: object = ("ok", json.loads(raw))
    except ValueError as error:
        expected = ("raised", type(error).__name__, str(error))
    try:
        got: object = ("ok", rows_module._decode(raw))
    except ValueError as error:
        got = ("raised", type(error).__name__, str(error))
    assert bitwise_equal(got, expected), (got, expected)


def test_a_real_result_file_decodes_bitwise_like_the_standard_library(folder: Path) -> None:
    raw = _result(folder, 0).read_bytes()
    assert len(raw) > BIG
    assert bitwise_equal(rows_module._decode(raw), json.loads(raw))
