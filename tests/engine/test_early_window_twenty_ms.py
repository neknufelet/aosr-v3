"""票 #1468：早期反射時間窗從 15 ms 改 20 ms（老闆 2026-12-05「改20」）。

三件事各一題：

1. 評分真的讀到的那一把窗（品質登記簿 ``reflections_and_echo.window_upper_ms``，經正式入口
   ``read_registry_settings`` 換成秒）是 20 ms。
2. 補算（``build_reflection_window``）拿那一把窗，真的蓋滿 15～20 ms：小房間主報表只到第 3 階，
   相對直達 15～20 ms 之間的第 4、5 階反射要被收進補算列。窗還是 15 ms 時這一段一條都不會有。
3. 還在跟評分講同一件事的其他落點要跟登記簿同值：結果頁反射圖的窗（``run_views``）、
   探針用的 scoring_v2 那兩格（兩格本來就是 20，這裡把它們綁到登記簿上）。

4. 產品每一個讀這一格的入口都讀到 20 ms：評估器（``reflections._settings``）、代價層
   （``reflections_cost._setting``）、可微與六類常數那一路（``reflections_jax.reflection_setting``）、
   畫面讀搜尋快照那一路（``search_best._setting``）；考卷情境用的 15 ms（``_reflection_fixtures`` 的
   ``TEST_SCENARIO_WINDOW_S``、``scenario_registry``）只准住在 tests，src 一個字都不准提。

刻意不綁的：``perceptual.toml`` 的三格 15 與 ``phase2_report_bands.PHASE2_RFZ_WINDOW_S``。那幾格是
上一代搬來、逐位跟上一代答案檔比的凍結值，產品程式沒有任何一支讀它們（第 4 題守這件事：
設定層以外誰去 import 它們就紅，那時它們就不再是死的、必須跟登記簿一起改）。
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.config.quality_targets import SettingEntry, load_quality_targets
from aosr.config.scoring_v2 import load_scoring_v2
from aosr.physics import report_io
from aosr.physics.reflection_window import build_reflection_window
from aosr.physics.report_io import solver_inputs
from aosr.reporting import run_views
from aosr.gui import search_best
from aosr.reporting.evaluation import read_registry_settings
from aosr.scoring import reflections, reflections_cost
from aosr.scoring.reflections import WINDOW_KEY
from aosr.scoring.reflections_jax import reflection_setting
from tests.engine import _directivity

PURPOSE = "dedicated_two_channel_listening_room"
TARGETS = config_path("quality_targets.toml")
# 老闆 2026-12-05 定的值（毫秒）；舊值 15 ms 是票 #351 的拍板。
BOSS_WINDOW_MS = 20.0
OLD_WINDOW_S = 15.0 / 1000.0
# 小房間（跟 test_reflection_window 的 _SMALL 同一間）：主報表第 3 階蓋不滿 20 ms。
_SMALL_ROOM = {
    "room_m": {"Lx": 4.5, "Ly": 3.5, "Lz": 2.6},
    "source_model": {"kind": "omnidirectional"},
    "source_m": {"x": 1.0, "y": 2.2, "z": 1.2},
    "receiver_m": {"x": 3.2, "y": 1.9, "z": 1.2},
    "sound_speed_m_s": 343.0,
    "density_kg_m3": 1.2,
    "impedance_pa_s_per_m_by_wall": {
        "floor": 900.0, "ceiling": 1300.0, "x0": 1646.4, "xL": 2500.0, "y0": 4000.0, "yL": 6000.0,
    },
    "reflection_order_k": 3,
}
# 上一代搬來、凍結在上一代答案的模組：產品程式（設定層以外）不准讀。
_DONOR_FROZEN = ("aosr.config.perceptual", "aosr.config.early_reflection", "aosr.config.phase2_report_bands")
_SRC = Path(__file__).resolve().parents[2] / "src" / "aosr"


def _registry_window_ms() -> float:
    entry = load_quality_targets(TARGETS).purpose(PURPOSE).entry(WINDOW_KEY)
    assert isinstance(entry, SettingEntry) and entry.unit == "ms"
    assert isinstance(entry.value, float)
    return entry.value


def test_scoring_window_is_twenty_ms() -> None:
    """登記簿那一格與評分正式入口換出來的秒數都是 20 ms。"""
    assert _registry_window_ms() == BOSS_WINDOW_MS
    assert read_registry_settings(TARGETS, PURPOSE).window_s == BOSS_WINDOW_MS / 1000.0


def test_supplement_fills_the_window_from_fifteen_to_twenty_ms() -> None:
    """小房間只算到第 3 階：補算要補到 15～20 ms 之間的反射都收進來，而且證明窗外完整。"""
    inputs = report_io.load_input_document(
        _SMALL_ROOM, load_capabilities(config_path("capabilities.toml")), _directivity.DIRECTIVITY)
    window_s = read_registry_settings(TARGETS, PURPOSE).window_s
    window = build_reflection_window(
        inputs, frequencies_hz=(125.0, 250.0), scattering_coefficient=(0.2, 0.3),
        window_s=window_s, materials_by_wall=solver_inputs(inputs).materials_by_wall)
    relative = [row.delay_s - window.direct_delay_s for row in window.rows]
    assert window.coverage == "complete"
    assert window.computed_order_k > inputs.reflection_order_k
    assert all(delay <= window_s for delay in relative)
    # 修前（窗 15 ms）紅在這一行：15～20 ms 那一段一條都沒收。
    assert any(OLD_WINDOW_S < delay <= window_s for delay in relative)


def test_other_live_windows_agree_with_the_registry() -> None:
    """結果頁反射圖的窗、scoring_v2 那兩格（鎖定、要相等）都跟評分那一把同值。"""
    window_ms = _registry_window_ms()
    assert run_views.REFLECTION_WINDOW_MS == window_ms
    probe = load_scoring_v2()
    assert (probe.rfz_v2.window_ms, probe.ism.max_delay_ms) == (window_ms, window_ms)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def test_donor_frozen_fifteen_ms_configs_stay_unread_by_the_product() -> None:
    """凍結在上一代 15 ms 的那幾支，設定層以外沒有任何一支產品程式 import。"""
    scanned = [path for path in sorted(_SRC.rglob("*.py")) if path.relative_to(_SRC).parts[0] != "config"]
    assert scanned
    readers = {path.relative_to(_SRC).as_posix() for path in scanned
               if _imported_modules(path) & set(_DONOR_FROZEN)}
    assert readers == set()


def test_every_product_reader_sees_twenty_ms() -> None:
    """產品讀這一格的每一個入口都讀到老闆定的 20 ms（第 1 題只蓋到 read_registry_settings）。"""
    purpose = load_quality_targets(TARGETS).purpose(PURPOSE)
    assert reflections._settings(TARGETS, PURPOSE).window_ms == BOSS_WINDOW_MS
    assert reflections_cost._setting(purpose, WINDOW_KEY, "ms").value == BOSS_WINDOW_MS
    assert reflection_setting(purpose, "window_upper_ms").value == BOSS_WINDOW_MS
    assert search_best._setting(purpose, "window_upper_ms", "ms") == BOSS_WINDOW_MS


def test_test_scenario_window_stays_out_of_the_product() -> None:
    """考卷情境用的 15 ms 窗與情境登記簿只住在 tests；src 任何一支提到那幾個名字就紅。"""
    names = re.compile(r"TEST_SCENARIO_WINDOW|scenario_registry|_reflection_fixtures")
    scanned = sorted(_SRC.rglob("*.py"))
    assert scanned
    hits = [path.relative_to(_SRC).as_posix() for path in scanned if names.search(path.read_text(encoding="utf-8"))]
    assert hits == []
