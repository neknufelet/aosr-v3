"""句尾英文句點與檔名中間的點有不同作用。"""

from pathlib import Path

import pytest

from governance.checks.refs_and_links_resolve import KIND_TOKEN, _refs, check

REPO = Path(__file__).resolve().parents[1]


def test_dead_path_before_period_is_reported() -> None:
    root = REPO / "governance" / "fixtures" / "refs-and-links-resolve" / "case-dead-token-before-period"
    violations = check(root, sorted(path for path in root.rglob("*") if path.is_file()))
    assert len(violations) == 1
    assert "never-was.md" in violations[0]


@pytest.mark.parametrize("after_period", ["", " Next sentence", ")", "。"])
def test_period_delimits_registered_path(after_period: str) -> None:
    receipt = "governance/receipts/" + "pytest.junit.xml"
    assert _refs(f"Reads {receipt}.{after_period}", links=False) == [(KIND_TOKEN, receipt)]


@pytest.mark.parametrize("ending", ["", "."])
def test_compound_extension_stays_whole(ending: str) -> None:
    archive = "a/" + "b.tar.gz"
    assert _refs(f"See {archive}{ending}", links=True) == [(KIND_TOKEN, archive)]
