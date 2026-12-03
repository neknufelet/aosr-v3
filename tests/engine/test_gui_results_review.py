"""#1468 結果頁與原牆基準那一線的審查留下（函式層考卷）：第三階段預覽、原方案比對、改善表的提醒標記。

資料全是考卷自己編的：方案用現有工作考卷那份小房間與 109 號房的示範方案，材料用考卷自己的構造；服務是替身、不開真搜尋。
"""
from __future__ import annotations

import threading
from pathlib import Path

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui import gradient_jobs, zone_construction
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.zone_construction import ImpedanceWalls
from tests.engine.test_gui_gradient_jobs import FakeLauncher, _scheme


def test_original_walls_are_checked_with_the_capability_table_the_jobs_were_given(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1532-L4：第三階段的深度檢查比原方案時，六面阻抗的驗證要用網頁交給 ``GradientJobs`` 的那一張能力表
    （``capabilities``，能力與驗證範圍表），不是每次自己去磁碟讀預設那一張。修前 ``comparison_walls``（取原牆來比）
    不帶表，``validate_original_walls`` 就讀 ``config_path("capabilities.toml")``。"""
    table = tmp_path / "given-capabilities.toml"
    table.write_bytes(config_path("capabilities.toml").read_bytes())
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    original = _scheme("whole").model_copy(update={"scheme_id": "original"})
    assert original.scene.impedance_pa_s_per_m_by_wall is not None
    (data_dir / "schemes" / "original.json").write_text(original.model_dump_json(), encoding="utf-8")
    jobs = GradientJobs(data_dir, launcher=FakeLauncher(), engine_commit="c" * 40, capabilities=table,
                        scheme_lock=threading.RLock())
    loaded: list[Path] = []

    def spy(path: Path) -> object:
        loaded.append(Path(path).resolve())
        return load_capabilities(path)

    monkeypatch.setattr(zone_construction, "load_capabilities", spy)
    monkeypatch.setattr(gradient_jobs, "load_capabilities", spy)
    walls = jobs._read_original("original")
    assert isinstance(walls, ImpedanceWalls) and dict(walls.by_wall) == original.scene.impedance_pa_s_per_m_by_wall
    assert loaded and set(loaded) == {table.resolve()}, loaded
