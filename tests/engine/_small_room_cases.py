"""有限元素考卷共用的 1.6×1.2×1.0 m 小房間：兩支喇叭、三個座位、空氣、頻率軸、一批合成牆面阻抗、x0 牆兩區的切法。

從 ``test_fem_reduced.py`` 與 ``_zone_rom_case.py`` 搬出來（#2216 B1）；那兩支會跟舊替身一起退，現在改從這裡拿同一份。
只有幾何、空氣與阻抗，不含替身的建模設定。
"""
from __future__ import annotations

import math

import numpy as np

from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.geometry.shoebox_mesh import WallPartitions
from aosr.physics.fem_helmholtz import FrequencyWallImpedances

DENSITY = 1.2
SOUND_SPEED = 343.0
ROOM = Room(1.6, 1.2, 1.0)
SOURCES = {"left": Point(0.3, 0.3, 0.4), "right": Point(0.4, 0.8, 0.5)}
SEATS = {"front": Point(1.2, 0.7, 0.6), "back": Point(1.0, 0.4, 0.3), "side": Point(1.3, 0.9, 0.5)}
AXIS = FEM_LANE_FREQUENCIES_HZ[::2]
PARTITIONS: WallPartitions = {Wall.X0: (("right", (0.6, 1.2), (0.0, 1.0)),
                                        ("left", (0.0, 0.6), (0.0, 1.0)))}


def _materials(seed: int, count: int) -> list[FrequencyWallImpedances]:
    rng = np.random.default_rng(seed)
    frequencies = np.asarray(AXIS)
    rho_c = DENSITY * SOUND_SPEED
    sets: list[FrequencyWallImpedances] = []
    for _ in range(count):
        walls: dict[Wall, tuple[complex, ...]] = {}
        for wall in Wall.all():
            resistance = math.exp(rng.uniform(math.log(1.5), math.log(60.0)))
            reactance = rng.uniform(0.0, 5.0)
            walls[wall] = tuple(complex(z) for z in rho_c * (resistance - 1j * reactance * 100.0 / frequencies))
        sets.append(walls)
    return sets


TRAINING = _materials(1, 12)
