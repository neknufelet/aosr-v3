"""兩支本機重考卷（``slow_gradient_two_cards``、``slow_gradient_shared_surrogate``）的合成輸入：換樣板段真的求值、做決定。

``test_material_gradient_cli`` 那份設定把換樣板的求值上限縮成 1，第 0 輪不求值就停，比不到換樣板的決定。這裡只換考卷
自己的設定檔（正式設定檔一個字不改）：求值上限放到開得了一輪、家族只留第一族（六面各一個替換，省編譯），起點也只用那一族。
"""
from __future__ import annotations

from pathlib import Path

from aosr.config.material_gradient import load_material_gradient_settings
from tests.engine.test_material_gradient_cli import NARROWED_STEPS, _inputs, _settings_text

SETTINGS = "settings-templates.toml"
STEPS = {**NARROWED_STEPS, "descent.max_steps": 1, "retune.steps": 1, "templates.max_evaluations": 100, "templates.max_rounds": 1,
         "templates.max_per_round": 1}
FLAT, GAP_50, GAP_100 = "glass_wool_48k_50mm", "glass_wool_48k_50mm_gap50", "glass_wool_48k_50mm_gap100"
STARTS = {"two_rigid": ",".join((GAP_50, "none", GAP_50, FLAT, "none", FLAT)),
          "all_lined": ",".join((GAP_50, FLAT, GAP_100, FLAT, GAP_50, FLAT))}


def write_inputs(directory: Path) -> None:
    _inputs(directory)
    preamble, first, *_ = _settings_text(STEPS).split("\n[[family]]")
    path = directory / SETTINGS
    path.write_text(f"{preamble}\n[[family]]{first}", encoding="utf-8")
    settings = load_material_gradient_settings(path)
    assert [family.id for family in settings.family] == ["glass_wool_48k"]
    assert (settings.templates.max_evaluations, settings.templates.max_rounds, settings.templates.max_per_round) == (100, 1, 1)
