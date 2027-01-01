"""六丙：精度契約變動讓網頁伺服器判為過期，不啟動網頁測試客戶端；網頁那一支省算的雜湊不准漏掉任何一種改動（#2261）。"""
import os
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


def _package(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "package"
    for folder, name, text in ((root, "a.py", "A = 1\n"), (root / "sub", "b.py", "B = 1\n"),
                               (root / "gui", "page.py", "P = 1\n"), (root / "sub" / "gui", "c.py", "C = 1\n")):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    capabilities = tmp_path / "capabilities.toml"
    capabilities.write_text("x = 1\n", encoding="utf-8")
    return root, capabilities


def _measured(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from aosr.reporting import calculation_fingerprint as program

    counted: list[str] = []
    real = program.calculation_fingerprint

    def measure(*, capabilities_path: Path, package_root: Path | None = None) -> str:
        counted.append(real(capabilities_path=capabilities_path, package_root=package_root))
        return counted[-1]

    monkeypatch.setattr(program, "calculation_fingerprint", measure)
    return counted


def test_2261_the_server_hashes_an_unchanged_program_once_and_sees_every_change(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import metadata

    from aosr.gui import result_cache
    from aosr.reporting.calculation_fingerprint import calculation_fingerprint as exact

    root, capabilities = _package(tmp_path)
    monkeypatch.setattr(result_cache, "SETTLE_NS", 0)  # 考卷的檔都是剛寫的；「剛改過不沿用」下一題另外考
    counted = _measured(monkeypatch)

    def same_as_exact(changed: bool) -> None:
        before = len(counted)
        for _again in range(3):
            assert result_cache.calculation_fingerprint(capabilities_path=capabilities, package_root=root) == exact(
                capabilities_path=capabilities, package_root=root)
        assert len(counted) - before == (1 if changed else 0)

    same_as_exact(True)
    same_as_exact(False)
    target = root / "a.py"
    stat = target.stat()
    target.write_text("A = 2\n", encoding="utf-8")
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # 同大小、修改時間搬回原樣
    same_as_exact(True)
    (root / "new.toml").write_text("n = 1\n", encoding="utf-8")
    same_as_exact(True)
    (root / "sub" / "b.py").rename(root / "sub" / "renamed.py")
    same_as_exact(True)
    (root / "sub" / "gui" / "c.py").write_text("C = 2\n", encoding="utf-8")  # 只有最上層的 gui 不算
    same_as_exact(True)
    capabilities.write_text("x = 2\n", encoding="utf-8")
    same_as_exact(True)
    (root / "gui" / "page.py").write_text("P = 2\n", encoding="utf-8")
    same_as_exact(False)
    version = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "0.0.0" if name.lower() == "numpy" else version(name))
    same_as_exact(True)


def test_2261_a_program_edited_a_moment_ago_is_hashed_every_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一格時間刻度裡改兩次、大小又一樣，檔案狀態分不出來；所以剛改過的那一會兒每次都真的重算。"""
    from aosr.gui import result_cache

    root, capabilities = _package(tmp_path)
    monkeypatch.setattr(result_cache, "SETTLE_NS", 3600 * 1_000_000_000)
    counted = _measured(monkeypatch)
    for _again in range(3):
        result_cache.calculation_fingerprint(capabilities_path=capabilities, package_root=root)
    assert len(counted) == 3
