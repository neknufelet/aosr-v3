"""六丙：精度契約變動讓網頁伺服器判為過期，不啟動網頁測試客戶端。"""
from pathlib import Path

import pytest

from aosr.config.paths import config_path


def test_r6c_precision_contract_change_marks_server_stale(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.config.precision_contracts import default_precision_contracts_path
    from aosr.gui.app import GuiHandlers
    from aosr.reporting.calculation_fingerprint import calculation_fingerprint
    contracts = default_precision_contracts_path().resolve()
    read = Path.read_bytes
    changed = [False]
    def bytes_for(path: Path) -> bytes:
        raw = read(path)
        return raw.replace(b'value = 9.094947017729282e-13\ndisplay = "2^-40"',
                           b'value = 4.547473508864641e-13\ndisplay = "2^-41"') if changed[0] and path.resolve() == contracts else raw
    monkeypatch.setattr(Path, "read_bytes", bytes_for)
    handlers = GuiHandlers.__new__(GuiHandlers)
    handlers.capabilities_path = config_path("capabilities.toml")
    handlers.startup_fingerprint = calculation_fingerprint(capabilities_path=handlers.capabilities_path)
    assert not handlers._server_stale()
    changed[0] = True
    assert handlers._server_stale()
