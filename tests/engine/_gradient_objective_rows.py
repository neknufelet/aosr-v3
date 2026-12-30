"""梯度帳本列的分數恆等式核對（#561 壬一、#2142）：兩本帳本（庚二、換樣板）的考卷共用。"""
from __future__ import annotations

from functools import cache


from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.scoring.gradient_objective_settings import GradientObjectiveSettings, gradient_objective_settings

PURPOSE = "dedicated_two_channel_listening_room"


@cache
def registry_objective() -> GradientObjectiveSettings:
    return gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), PURPOSE)
