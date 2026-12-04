"""跟舊答案比對時，算出 NaN 要判超界，不准當成一樣（逐塊審主線第六步 g6c 高 6c-01）。

修前 ``差 > 界線`` 對 NaN 永遠是假、最大比例用 ``max`` 也把 NaN 吃掉：反射全變 NaN 的那一份照樣回「0 條有差、總量全在界內」。
"""
from __future__ import annotations

import dataclasses
import math

from aosr.geometry.shoebox import Point, Room
from aosr.physics import totals
from aosr.physics.amplitude import Materials
from aosr.physics.room_path_output import _json_payload
from aosr.physics.room_paths import compare_paths, image_source_paths

FREQUENCIES = (125.0, 1000.0)


def test_nan_reflections_are_reported_as_differences() -> None:
    materials = Materials(411.6, FREQUENCIES, {wall: (complex(8000.0),) * 2
                                                for wall in ("floor", "ceiling", "x0", "xL", "y0", "yL")})
    paths = image_source_paths(Room(6.0, 4.0, 3.0), Point(1.2, 1.3, 1.1), Point(4.7, 2.8, 1.4), 343.0, 3, materials)
    answer = _json_payload(paths, True)
    assert all(not result.diffs for result in compare_paths(paths, answer["paths"], 4e-16, FREQUENCIES))
    nan = complex(math.nan, math.nan)
    broken = [dataclasses.replace(path, reflection_product=(nan, nan), path_pressure=(nan, nan)) if path.order > 0
              else path for path in paths]
    results = compare_paths(broken, answer["paths"], 4e-16, FREQUENCIES)
    assert sum(bool(result.diffs) for result in results) == sum(path.order > 0 for path in paths)
    compared = totals.compare_totals(broken, answer["totals"], FREQUENCIES, 4e-16, 1e-12, 1e-9)
    assert compared.diffs and math.isinf(compared.max_reflected_frac), compared
