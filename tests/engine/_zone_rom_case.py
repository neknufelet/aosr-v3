"""#561 分區面片考卷的小房間固定輸入；不使用正式示範房。"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from aosr.geometry.shoebox import Point, Wall
from aosr.physics.fem_helmholtz import FrequencyWallImpedances
from aosr.physics.fem_reduced import FullOperators, export_room_operators
from tests.engine._small_room_cases import PARTITIONS as PARTITIONS, ROOM as ROOM

AXIS = (40.0, 50.0, 63.0, 80.0)


class RecordedBuildSettings(BaseModel):
    """釘值題的輸入雜湊錄的時候，舊替身建模設定那一節的九格（#2216 隨舊替身退場）；只當雜湊的輸入，逐格照錄的當時。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    initial_impedance_count: int = 8
    initial_frequency_count: int = 4
    candidates_per_round: int = 96
    batch: int = 32
    stop_residual: float = 1.0e-3
    max_full_solves: int = 32
    full_solve_max_relative_residual: float = 1.0e-9
    svd_relative_cutoff: float = 1.0e-12
    greedy_seed: int = 61020261012


SETTINGS = RecordedBuildSettings()


def operators() -> FullOperators:
    return export_room_operators(ROOM, {"source": Point(0.3, 0.3, 0.4)}, {"seat": Point(1.2, 0.7, 0.6)},
        density_kg_m3=1.2, sound_speed_m_s=343.0, physics_identity="phys-v1:" + "0" * 64,
        max_frequency_hz=80.0)


def materials(seed: int, count: int) -> list[FrequencyWallImpedances]:
    rng = np.random.default_rng(seed)
    return [{wall: tuple(complex(z) for z in 411.6 * (rng.uniform(2, 12) - 1j * rng.uniform(0.5, 2) * 100 / np.asarray(AXIS)))
             for wall in Wall.all()} for _ in range(count)]
