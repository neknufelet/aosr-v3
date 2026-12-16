"""早期反射時間加權考卷的合成反射（#1984）：幾條自己編的反射，同一份資料餵給既有評估器與可微版。

房間用考卷共用的 6×4×3 m 參考房；原有的反射全部改成零能量，只留這裡加進去的幾條，所以每一格超標都能手算。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityPurpose, load_quality_targets
from aosr.physics.amplitude_jax import PathTable
from aosr.physics.report_io import PathDirectionAngles
from aosr.scoring.contract import CategoryEvaluation
from aosr.scoring.direction_zones import DirectionZone, listening_axis
from aosr.scoring.reflections import ReflectionInput, evaluate_reflections
from aosr.scoring.reflections_cost import cost_reflections_evaluation
from aosr.scoring.reflections_jax import ReflectionCostArrays, reflection_cost_arrays, reflection_geometry
from tests.engine import _reflection_fixtures as fixtures

TARGETS = config_path("quality_targets.toml")
HOME = "dedicated_two_channel_listening_room"
RFZ = "professional_control_room_rfz"
AXIS_HZ = fixtures._AXIS
WINDOW_S = 0.02
# 參考房的聆聽軸朝 −x：從這四個方向來的反射各落一區，遠離分區界線。
DIRECTIONS: dict[DirectionZone, tuple[float, float, float]] = {
    DirectionZone.FRONT: (-1.0, 0.0, 0.0), DirectionZone.LATERAL: (0.0, 1.0, 0.0),
    DirectionZone.REAR: (1.0, 0.0, 0.0), DirectionZone.VERTICAL: (0.0, 0.0, 1.0),
}


@dataclass(frozen=True)
class Echo:
    """一條合成反射：方向區、相對直達延遲（毫秒）、相對直達聲級（dB；一個數＝每個頻率同值）。"""

    zone: DirectionZone
    delay_ms: float
    level_db: float | tuple[float, ...]

    def energy(self) -> tuple[float, ...]:
        levels = self.level_db if isinstance(self.level_db, tuple) else (self.level_db,) * len(AXIS_HZ)
        return tuple(10.0 ** (level / 10.0) for level in levels)


def purpose(name: str) -> QualityPurpose:
    return load_quality_targets(TARGETS).purpose(name)


def _silenced(record: ReflectionInput, echoes: tuple[Echo, ...]) -> ReflectionInput:
    table, window = record.report.path_table, record.window
    assert table is not None and window is not None
    silent = tuple(0.0 for _ in AXIS_HZ)
    direct = next(row for row in table.rows if row.order == 0)
    template = next(row for row in table.rows if row.order == 1)
    added = tuple(template.model_copy(update={
        "delay_s": direct.delay_s + echo.delay_ms / 1000.0, "direction_vector": DIRECTIONS[echo.zone],
        "direction_angles": PathDirectionAngles(azimuth_deg=0.0, elevation_deg=0.0),
        "relative_direct_energy": echo.energy(),
    }) for echo in echoes)
    rows = tuple(row if row.order == 0 else row.model_copy(update={"relative_direct_energy": silent})
                 for row in table.rows)
    return replace(
        record, report=record.report.model_copy(update={"path_table": table.model_copy(update={"rows": (*rows, *added)})}),
        window=window.model_copy(update={"rows": tuple(
            row.model_copy(update={"relative_direct_energy": silent}) for row in window.rows)}))


def records(left: tuple[Echo, ...], right: tuple[Echo, ...] = ()) -> tuple[ReflectionInput, ReflectionInput]:
    """兩支主位；沒指名的那一支只有零能量反射。"""
    return (_silenced(fixtures._record("left", 1.3, window_s=WINDOW_S), left),
            _silenced(fixtures._record("right", 2.5, window_s=WINDOW_S), right))


def evaluate(left: tuple[Echo, ...], right: tuple[Echo, ...] = (), *, name: str = HOME) -> CategoryEvaluation:
    return evaluate_reflections(
        fixtures._group(), records(left, right), primary_receiver_id="main", candidate_id="candidate-a",
        purpose=name, quality_targets_path=TARGETS)


def cost(left: tuple[Echo, ...], right: tuple[Echo, ...] = (), *, name: str = HOME) -> CategoryEvaluation:
    return cost_reflections_evaluation(evaluate(left, right, name=name), purpose(name), "test")


def components(evaluation: CategoryEvaluation) -> dict[str, float]:
    assert evaluation.category_cost is not None
    return dict(evaluation.category_cost.components)


def jax_cost(record: ReflectionInput, settings: QualityPurpose, energy: NDArray[np.float64] | jax.Array | None = None,
             ) -> tuple[ReflectionCostArrays, PathTable, NDArray[np.float64] | jax.Array]:
    """同一支喇叭的路徑表（直達、主表、補算）直接餵可微版；呼叫端要先開雙精度。"""
    table, window = record.report.path_table, record.window
    assert table is not None and window is not None
    rows = (*table.rows, *window.rows)
    count = len(rows)
    blank = np.zeros((count, 1))
    paths = PathTable(
        frequencies_hz=np.asarray(AXIS_HZ), order=np.asarray([row.order for row in rows]),
        dist_m=np.ones(count), delay_s=np.asarray([row.delay_s for row in rows]),
        bounce_wall=blank.astype(np.int64), bounce_cos=np.ones((count, 1)), bounce_mask=blank.astype(np.bool_),
        inverse_distance=np.ones(count), phase=np.ones((count, len(AXIS_HZ)), dtype=np.complex128), patch_ids=(),
        bounce_patch=blank.astype(np.int64), bounce_angle=blank.astype(np.int64), incidence_cosines=(),
        incidence_angles_deg=())
    axis = listening_axis(((1.0, 1.3, 1.2), (1.0, 2.5, 1.2)), (3.2, 1.9, 1.2))
    geometry = reflection_geometry(paths, np.asarray([row.direction_vector for row in rows]), axis, settings)
    values = np.asarray([row.relative_direct_energy for row in rows]) if energy is None else energy
    return reflection_cost_arrays(geometry, jnp.asarray(values), jnp.asarray(True)), paths, values
