"""逐塊審主線第三步「第三階段引擎」Astra 替-02：命令列對著可編輯的原方案檔開跑，之後把天花原牆從 4000 改成 9000 Pa·s/m，
再對舊搜尋資料夾印報告。修前報告直接重讀方案檔，「不貼（保留原牆）」與「貼在原牆上」那兩句印改過的 9000，配的卻是舊搜尋的分數；
修後方案檔的雜湊跟 project.json 記的不同，就照實說原牆無法還原，分數照印。方案沒改過照舊印原牆的數字。"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from aosr.config.material_gradient import MOUNT_ON_WALL
from aosr.config.paths import config_path
from aosr.gradient import report
from tests.engine._material_gradient_zones_case import scheme
from tests.engine.test_surrogate_original_walls import _with_wall


@pytest.mark.parametrize("edited", [False, True])
def test_a_report_only_shows_the_original_walls_the_search_used(tmp_path: Path, edited: bool) -> None:
    path = tmp_path / "scheme.json"
    started = _with_wall(scheme(), "ceiling", 4000.).model_dump_json()
    path.write_text(started, encoding="utf-8")
    project = SimpleNamespace(scheme_path=str(path), scheme_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              fixed_surfaces={}, mount=MOUNT_ON_WALL, capabilities_path=config_path("capabilities.toml"))
    if edited:
        path.write_text(_with_wall(scheme(), "ceiling", 9000.).model_dump_json(), encoding="utf-8")
    kept = report._kept_texts(project)["ceiling"]  # type: ignore[arg-type]
    mounted = report._mounted_texts(project)["ceiling"]  # type: ignore[arg-type]
    # 分區的面片（審查 L4）：方案改過也照實說，不落到「方案沒有這一面」。
    zoned = (report.face_text(report._kept_texts(project), "x0@r0_c0", "沒有這一面"),  # type: ignore[arg-type]
             report.face_text(report._mounted_texts(project), "x0@r0_c0", ""))  # type: ignore[arg-type]
    assert all(("無法還原" in text) == edited for text in zoned), zoned
    for text in (kept, mounted):
        assert "9000" not in text, text
        assert ("無法還原" in text) == edited, text
        assert ("4000" in text) != edited, text
