"""小房間完整算子的考卷共用：匯出一份完整模型算子，與三組手寫的六面阻抗（#2216 B1）。

``WALLS``、``_operators`` 從 ``_parallel_full_solves_probe.py`` 搬出來，``operators`` 從 ``test_fem_reduced.py`` 搬出來；
那幾支會跟舊替身一起退或改寫，現在都改從這裡拿同一份。
匯出算子的 ``export_room_operators`` 今天還住在 ``aosr.physics.fem_reduced``：那一檔退役時只抽掉降階段、這支函式留著，
所以單獨開這一檔，不讓只要幾何與阻抗的考卷（``_small_room_cases``）跟著載入它。
"""
from __future__ import annotations

import pytest

from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics.fem_reduced import export_room_operators
from aosr.physics.full_operators import FullOperators
from tests.engine._small_room_cases import DENSITY, ROOM, SEATS, SOUND_SPEED, SOURCES

WALLS = [{wall: complex(1400 + i * 300 + j * 20, -100 - i * 60) for j, wall in enumerate(Wall.all())}
         for i in range(3)]


def _operators() -> FullOperators:
    return export_room_operators(Room(1.6, 1.2, 1.0),
        {"left": Point(0.3, 0.3, 0.4), "right": Point(0.4, 0.8, 0.5)},
        {"front": Point(1.2, 0.7, 0.6), "back": Point(1.0, 0.4, 0.3)},
        density_kg_m3=1.2, sound_speed_m_s=343.0, physics_identity="phys-v1:" + "0" * 64,
        max_frequency_hz=80.0)


@pytest.fixture(scope="module")
def operators() -> FullOperators:
    return export_room_operators(ROOM, SOURCES, SEATS, density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED,
                                 physics_identity="phys-v1:" + "0" * 64,
                                 max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ)
