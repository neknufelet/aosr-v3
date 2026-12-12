"""驗證等價匯入與瀏覽器夾具的收集結果。"""
from pathlib import Path

import pytest

from tests.test_browser_flake_collection import assert_nightly_plan


def test_plan_includes_playwright_alias_imported_in_try_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import_line = 'from playwright.sync_api import sync_playwright as start\n'
    test_real = '\ndef test_real():\n    with start() as runner:\n        assert runner.chromium\n'
    assert_nightly_plan(tmp_path, monkeypatch, {
        'test_probe.py': f'try:\n    {import_line}except ImportError:\n    raise\n{test_real}',
        'test_control.py': import_line + test_real,
    }, ('test_probe.py::test_real', 'test_control.py::test_real'))


def test_plan_distinguishes_direct_parameters_from_browser_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_nightly_plan(tmp_path, monkeypatch, {
        'test_parameters.py': """import pytest

@pytest.fixture
def browser(request):
    return getattr(request, 'param', 'browser')

@pytest.mark.parametrize("browser", ["plain"])
def test_text(browser):
    assert browser == "plain"

@pytest.mark.parametrize("browser", ["real"], indirect=True)
def test_indirect(browser):
    assert browser == "real"

def test_transitive(page):
    pass
""",
    }, ('test_parameters.py::test_indirect[real]', 'test_parameters.py::test_transitive'))
