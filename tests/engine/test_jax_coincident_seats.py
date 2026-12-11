"""#1842：JAX 搜尋入口要跟 CPU 一樣，座位座標重合就在開跑前拒收。"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.runtime import child_process_env, configure_jax
from aosr.scoring.gradient_objective_jax import gradient_objective_constants
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from aosr.scoring.receiver_set import ReceiverSet, primary_cross
from aosr.scoring.stage_one_objective_jax import objective_constants
from aosr.scoring.stage_one_score import stage_one_score_settings
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._stage_one_low_frequency_curves import AXIS_HZ

_PURPOSE = "dedicated_two_channel_listening_room"
_POSITION = (3.0, 2.0, 1.2)


def _coincident_receivers() -> ReceiverSet:
    """主位加六方向代號都正確，但七點座標完全相同的座位組。"""
    base = primary_cross(primary_position_m=_POSITION, offset_m=0.1)
    return ReceiverSet(points=tuple(point.model_copy(update={"position_m": _POSITION}) for point in base.points))


def test_stage_one_jax_entry_rejects_coincident_seats() -> None:
    """第一階段的 JAX 常數入口要跟 CPU 一樣拒收，不再把同位置算成座位差異 0 dB。"""
    settings = stage_one_score_settings(load_quality_targets(config_path("quality_targets.toml")), _PURPOSE)
    with pytest.raises(ValueError, match="座位座標不可重合"):
        objective_constants(AXIS_HZ, settings, _coincident_receivers(), speaker_count=2)


def test_gradient_search_entry_rejects_coincident_seats() -> None:
    """JAX 搜尋入口（梯度目標常數）也要在開跑前拒收，不是到終點才由 CPU 報錯。"""
    settings = gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), _PURPOSE)
    with pytest.raises(ValueError, match="座位座標不可重合"):
        gradient_objective_constants(AXIS_HZ, settings, _coincident_receivers(), speaker_count=2)


def test_six_category_build_rejects_coincident_seats() -> None:
    """六類常數建構是搜尋實際走的那條路；它也要在評分前拒收，不能先建完再算。"""
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    run = subprocess.run([sys.executable, "-m", "tests.engine._jax_coincident_seats_probe"],
                         env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout+run.stderr
