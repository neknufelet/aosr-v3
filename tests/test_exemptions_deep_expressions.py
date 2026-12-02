"""exemptions-need-expiry 很深的屬性運算式（#1239-3）。

``_dotted`` 與 ``_skip_marks`` 本來用遞迴攤 ``pytest.mark.skipif`` 這種點連起來的名字：很深的
``build.attr.attr.…``（一千多層）會把整支檢查撐爆成 ``RecursionError``，正式入口因此以離開碼 1
（等於「抓到違規」）結束——那是不是真的有違規，是一支說謊的離開碼。改成迴圈之後，深運算式照樣
攤得出來、``_skip_marks`` 不拋例外；行為跟現在完全一樣（淺的、認不出的都照舊）。
"""
from __future__ import annotations

import ast

import pytest

from governance.checks import exemptions_need_expiry as subject
from governance.exit_codes import ToolBroken


def test_dotted_iterates_flattening_deep_attributes() -> None:
    # 很深的一條 ``build.attr.attr.…`` 也要攤回整個點連起來的字串，不再遞迴到爆。
    node = ast.parse("build" + ".attr" * 1100, mode="eval").body
    assert subject._dotted(node) == "build" + ".attr" * 1100


def test_skip_marks_walks_deep_expression_without_recursing() -> None:
    # ``_skip_marks`` 對每個 Attribute 節點都叫 ``_dotted``；很深的運算式不准拋例外，回空 list。
    text = "def probe(build):\n    return build" + ".attr" * 1100 + "\n"
    assert subject._skip_marks(text, "deep.py", ["pytest.skip"]) == []


def test_dotted_keeps_short_dotted_names() -> None:
    # 淺的點連名字行為不變：``pytest.mark.skipif`` 攤回原字串。
    node = ast.parse("pytest.mark.skipif", mode="eval").body
    assert subject._dotted(node) == "pytest.mark.skipif"


def test_dotted_yields_empty_for_unrecognised_calls() -> None:
    # 認不出的形狀（呼叫的結果再接屬性）照舊回空字串。
    node = ast.parse("f().x", mode="eval").body
    assert subject._dotted(node) == ""


def test_skip_marks_reports_parser_recursion_as_tool_broken() -> None:
    """深到語法解析就超出遞迴上限時，略過標記掃描要回工具故障。"""
    source = "def probe(build):\n    return build" + ".attr" * 10_000 + "\n"
    with pytest.raises(ToolBroken, match="deep.py"):
        subject._skip_marks(source, "deep.py", ["pytest.skip"])


def test_scopes_reports_parser_recursion_as_tool_broken() -> None:
    """深到語法解析就超出遞迴上限時，函式範圍掃描也要回工具故障。"""
    source = "def probe(build):\n    return build" + ".attr" * 10_000 + "\n"
    with pytest.raises(ToolBroken, match="deep.py"):
        subject._scopes(source, "deep.py")


def test_parenthesized_decorator_marker_belongs_to_nested_scope() -> None:
    """跨行裝飾器的標記放在開頭，仍屬於被裝飾的巢狀函式。"""
    source = ("def outer():\n"
              "    prior = 0\n"
              "    @(  # type: ignore[misc]\n"
              "        wrap\n"
              "    )\n"
              "    def inner():\n"
              "        pass\n")
    scopes, _ = subject._scopes(source, "decorator.py")
    assert scopes[2] == "outer"
    assert scopes[3] == "outer.inner"


def test_form_feed_in_a_comment_does_not_shift_scope_lines() -> None:
    # 註解裡的換頁字元（form feed，\x0c）不是換行：outer 自己那一行的標記要算給 outer，不准被巢狀函式的尾端延伸吃掉（#1468 P5-1）。
    text = ("def outer(build):\n"
            "    def inner():\n"
            "        return 1  # a\x0c        # b\x0c        # c\n"
            "    return build(frequency=1)  # type: ignore[arg-type]\n")
    scopes, _ = subject._scopes(text, "probe.py")
    assert scopes == {1: "outer", 2: "outer.inner", 3: "outer.inner", 4: "outer"}
