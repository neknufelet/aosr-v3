"""#2017 02 擺位結果讀得快、讀法不變：細算結果檔（一份約 12 MB）先用 pydantic 帶的解析器讀，它不收的一律退回標準庫重讀；
登記簿一次讀結果只讀一次。考的是「讀出來的每一格、讀不到的每一句都跟原本那一套逐位相同」，外加兩支計數（大檔不走標準庫、登記簿只讀一次）。

原本那一套＝主線 a931e8944 的寫法：每一份結果檔 ``json.loads``、每一組各讀一次登記簿；這裡把新的兩個零件換回原本的做法
（``_decode`` 換回 ``json.loads``、``_once`` 換成每叫一次就讀一次）當對照，同一個資料夾各讀一次比。
結果是控制組低頻方案（考卷共用一份），房間是考卷自編的，不是真的房間（#314）。"""
from __future__ import annotations

import json
import sys
import tomllib
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pydantic_core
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
    except Exception as error:  # 對照組：兩套丟同一種錯、同一句就算相同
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


# 選中那一組各案該是什麼樣子：畫得出曲線與反射（ok）、畫得出曲線但沒存反射（no_reflections）、整個讀不到（raised）。
DETAIL_OUTCOMES = {"valid": "ok", "legacy_low_frequency": "ok", "no_reflections": "no_reflections", "truncated": "raised",
                   "not_an_object": "raised", "byte_order_mark": "ok", "utf16": "ok"}


@pytest.mark.parametrize("case", list(DETAIL_OUTCOMES))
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
    # 不准兩邊一起丟錯就算過（第 1 輪審查）：讀得出來的真的畫得出曲線與反射，壞檔才丟、丟的是讀不到那一種。
    expected = DETAIL_OUTCOMES[case]
    if expected == "raised":
        assert isinstance(now, tuple) and now[0] == "raised", now
        return
    assert isinstance(now, dict), now
    detail = cast(Record, now)
    curves = cast(list[Record], detail["curves"])
    assert curves and all(curve["points"] for curve in curves) and curves[0]["primary"] is True
    reflections = cast(Record, detail["reflections"])
    if expected == "ok":
        assert reflections["error"] == "" and reflections["paths"], reflections.get("error")
    else:
        assert reflections["error"] == "這一組沒有存反射資料" and "paths" not in reflections


def test_healthy_result_files_skip_the_standard_library_parser(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#2017 根因之一：四份 12 MB 的結果檔每份都用標準庫解析（本機一份 150 ms，雲端慢機乘好幾倍）。好檔不准再走那一條。"""
    sizes: list[int] = []
    loads = json.loads

    def spy(text: str | bytes | bytearray) -> object:  # 這一路上叫 json.loads 的都只給一個參數；多給就是 TypeError，這題直接紅
        sizes.append(len(text))
        return loads(text)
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


def _toml_error() -> Exception:
    """真的 TOML 剖析錯（不自己拼建構參數：3.14 起這個錯的建構法變了）。"""
    try:
        tomllib.loads("a = ")
    except tomllib.TOMLDecodeError as error:
        return error
    raise AssertionError("這一句 TOML 應該剖不出來")


# 登記簿讀不到的幾種錯：讀檔失敗、內容不合（pydantic 驗證錯也是這一種）、TOML 剖不出來、少一個鍵；前四種 02 逐組收進讀不到，最後一種照舊往外丟。
REGISTRY_ERRORS: dict[str, Callable[[], Exception]] = {
    "os_error": lambda: FileNotFoundError(2, "沒有這個檔（考卷自編）", "quality_targets.toml"),
    "value_error": lambda: ValueError("登記簿壞了（考卷自編）"),
    "toml_error": _toml_error,
    "key_error": lambda: KeyError("少了這一項（考卷自編）"),
    "runtime_error": lambda: RuntimeError("不是讀不到的錯（考卷自編）"),
}
LISTED_REGISTRY_ERRORS = [name for name in REGISTRY_ERRORS if name != "runtime_error"]


@pytest.mark.parametrize("kind", LISTED_REGISTRY_ERRORS)
def test_a_broken_registry_still_sends_every_group_to_read_errors_with_the_same_words(
    kind: str, folder: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """登記簿讀不到：原本每一組各讀一次、各進讀不到；只讀一次以後照樣每一組都進讀不到、那一句一樣，不准只報第一組、也不准整頁丟錯。"""
    calls: list[Path] = []

    def broken(path: Path) -> object:
        calls.append(path)
        raise REGISTRY_ERRORS[kind]()
    monkeypatch.setattr(REGISTRY_READER, broken)
    now = placement_rows(folder)
    once = len(calls)
    before = _as_before(monkeypatch, lambda: placement_rows(folder))
    assert bitwise_equal(now, before), (now, before)
    assert now["rows"] == [] and [error["problem"] for error in cast(list[Record], now["read_errors"])] == [
        f"細算結果讀不到：{REGISTRY_ERRORS[kind]()}"] * 4
    assert once == 1 and len(calls) == 1 + 4


@pytest.mark.parametrize("kind", list(REGISTRY_ERRORS))
def test_a_remembered_registry_error_does_not_grow_or_change_between_calls(kind: str) -> None:
    """第 1 輪審查：記住的錯每重丟一次，堆疊就疊上一層（第 1／4／100 次深 3、9、201），呼叫端改了它的 args 下一次也看得到。
    連叫 25 次：只真的讀一次、每次同一種錯同一句、堆疊一樣深；第一次被改掉的 args 不准帶到第二次。"""
    reads: list[int] = []
    expected = REGISTRY_ERRORS[kind]()

    def read() -> object:
        reads.append(1)
        raise REGISTRY_ERRORS[kind]()
    cached = rows_module._once(read)
    seen: list[tuple[type[BaseException], str, int]] = []
    for call in range(25):
        try:
            cached()
        except Exception as error:  # 考的就是丟出來的是哪一種
            seen.append((type(error), str(error), len(list(traceback.walk_tb(error.__traceback__)))))
            if call == 0:
                error.args = ("呼叫端改掉的（考卷自編）",)
        else:
            raise AssertionError("登記簿讀不到卻沒丟錯")
    assert len(reads) == 1
    assert {(kind_, words) for kind_, words, _ in seen} == {(type(expected), str(expected))}
    assert len({depth for _, _, depth in seen}) == 1, [depth for _, _, depth in seen]


def test_a_registry_error_that_is_not_a_read_error_still_stops_the_listing(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """不是讀不到的錯（例如 RuntimeError）照原本往外丟、不收進讀不到；只讀一次。"""
    calls: list[Path] = []

    def broken(path: Path) -> object:
        calls.append(path)
        raise REGISTRY_ERRORS["runtime_error"]()
    monkeypatch.setattr(REGISTRY_READER, broken)
    with pytest.raises(RuntimeError, match="不是讀不到的錯"):
        placement_rows(folder)
    assert len(calls) == 1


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


# Python 整數十進位位數上限（``sys.set_int_max_str_digits``）比 pydantic 解析器自己寫死的上限還嚴時（第 1 輪審查）：
# 標準庫拒收的長整數 pydantic 照收，壞檔會被默默列出來。整數上限只能在 640 以上或 0（不限）。
FAST_DIGITS = 4300  # pydantic_core 2.46.5 實測：數字字面最多 4300 個字（含負號），4301 個起丟「number out of range」，不跟 Python 的上限走


@contextmanager
def _int_digits(limit: int) -> Iterator[None]:
    """暫時改 Python 的整數位數上限，一定還原；這一段裡不准把長整數轉字串（印出來、組錯誤訊息都會自己丟錯）。"""
    old = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(old)


def test_the_fast_parser_cap_is_still_what_decode_assumes() -> None:
    """pydantic_core 升版改了上限，這一題先紅：``_decode`` 判斷要不要直接走標準庫就是靠這個數。"""
    with _int_digits(0):
        accepted = pydantic_core.from_json(b"9" * FAST_DIGITS) == 10**FAST_DIGITS - 1
        with pytest.raises(ValueError, match="number out of range"):
            pydantic_core.from_json(b"9" * (FAST_DIGITS + 1))
    assert accepted


def _summary(outcome: tuple[str, object]) -> tuple[str, object]:
    """長整數轉不了字串，只比型別與位元長度（讀到的值另外在上限裡面直接比）。"""
    kind, value = outcome
    if kind == "ok":
        note = cast(Record, value)["note"]
        return kind, (type(note).__name__, cast(int, note).bit_length())
    return kind, value


# （整數上限, 長整數有幾位, 要不要帶負號）：正好卡在兩邊上限的差一位都要跟標準庫一樣。
LIMITS = [(640, 641, False), (640, 640, False), (640, 641, True), (4299, 4300, False), (4300, 4300, False), (4300, 4300, True),
          (4300, 4301, False), (0, 4301, False), (0, 9000, True), (10_000, 4301, False), (10_000, 10_001, False)]


@pytest.mark.parametrize(("limit", "digits", "negative"), LIMITS, ids=[f"{lim}-{n}{'-neg' if neg else ''}" for lim, n, neg in LIMITS])
def test_decode_follows_the_standard_library_under_any_integer_digit_limit(limit: int, digits: int, negative: bool) -> None:
    raw = b'{"note":' + (b"-" if negative else b"") + b"9" * digits + b"}"
    outcomes: list[tuple[str, object]] = []
    with _int_digits(limit):
        for decode in (json.loads, rows_module._decode):
            try:
                outcomes.append(("ok", decode(raw)))
            except ValueError as error:
                outcomes.append(("raised", f"{type(error).__name__}: {error}"))
        same = outcomes[0] == outcomes[1]
    expected, got = (_summary(outcome) for outcome in outcomes)
    assert same and got == expected, (got, expected)


@pytest.mark.parametrize(("limit", "readable"), [(640, False), (4300, True), (0, True)])
def test_a_result_file_with_a_too_long_integer_lands_in_read_errors_like_before(
    limit: int, readable: bool, folder: Path, original: bytes, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """端到端：第 2 組（試算 1）的細算檔多一個 641 位的整數。上限 640 時標準庫讀不到，02 要把它放進讀不到（名次、那一句都跟原本一樣），
    其餘三組照列；上限 4300 或不限時讀得到，四組照列。"""
    raw = b'{"note":' + b"9" * 641 + b"," + original[1:]  # 直接拼位元組：上限 640 時 json.dumps 自己就寫不出這個數
    _result(folder).write_bytes(raw)
    with _int_digits(limit):
        now = placement_rows(folder)
        before = _as_before(monkeypatch, lambda: placement_rows(folder))
        same = bitwise_equal(now, before)
        try:
            json.loads(raw)
            words = ""
        except ValueError as error:
            words = str(error)
    listed = [row["trial"] for row in cast(list[Record], now["rows"])]
    assert same, (listed, now["read_errors"], before["read_errors"] if isinstance(before, dict) else before)
    if readable:
        assert listed == [0, 1, 2, 3] and now["read_errors"] == [] and words == ""
    else:
        assert listed == [0, 2, 3]
        assert now["read_errors"] == [{"rank": 2, "trial": TRIAL, "problem": f"細算結果讀不到：{words}"}]
        assert words.startswith("Exceeds the limit (640 digits)")
