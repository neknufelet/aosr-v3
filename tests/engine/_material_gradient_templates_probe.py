"""換樣板（#561 庚三）考卷共用的合成目標：每面一個加權二次式，再加一張「哪一面換成哪個目標」的固定偏移表，求值便宜。

合成目標包一層 ``jax.debug.callback`` 數真的被執行了幾次（編譯後每叫一次跑一次，追蹤不算）；同一個配置的目標函式重用同一份
（編譯一次），換配置才重建。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from tests.engine._material_gradient_legacy import with_retune_rule
from tests.engine._six_search_helpers import six_objective, weights

from aosr.config.construction_presets import ConstructionPreset
from aosr.config.material_gradient import MaterialGradientSettings
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.gradient.descent import objective_reading
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient import template_segment as segment
from aosr.gradient.export_materials import material_digest


Record = dict[str, object]


def _hex(values: object) -> list[str]:
    return [float(value).hex() for value in np.asarray(values).ravel()]


def settings_with(base: MaterialGradientSettings, override: object) -> MaterialGradientSettings:
    """``{"表名": {"鍵": 值}}`` 換掉那幾格、重新驗證（指紋跟著變）。"""
    document = base.model_dump()
    for section, changes in cast(dict[str, dict[str, object]], override).items():
        document[section] = {**document[section], **changes}
    return MaterialGradientSettings.model_validate(document)


def kept_walls(values: list[float]) -> dict[str, SurfaceMaterial]:
    """方案原本六面的牆：照 ``Wall.all()`` 的順序給固定阻抗（Pa·s/m）。"""
    return {wall.wall_name(): ConstantImpedance(impedance_pa_s_m=value) for wall, value in zip(Wall.all(), values,
                                                                                              strict=True)}


def synthetic_factory(settings: MaterialGradientSettings, offsets: dict[str, float],
                      counter: list[int]) -> rounds.ObjectiveFactory:
    """合成目標：Σ w·(θ − 目標)² ＋ 偏移。棉板目標 0.05（48K 起點與 24K、96K 的唯一合法厚度）、權重照面序 100、200…；
    空腔目標 0.03、權重 10；偏移是 ``offsets`` 裡「面->目標」每一個現在成立的加總。同一個配置回同一份函式。"""
    made: dict[rounds.Surfaces, descent.ChainObjective] = {}

    def factory(designs: tuple[surface_design.SurfaceDesign, ...]) -> descent.ChainObjective:
        surfaces = rounds.surfaces_of(designs)
        if surfaces in made:
            return made[surfaces]
        weights, targets, offset = [], [], 0.0
        for index, design in enumerate(designs):
            offset += offsets.get(rounds.candidate_id(design.surface_id, rounds.target_of(design.preset_id, settings)),
                                  0.0)
            for name in design.variables:
                cavity = name == design.cavity_variable
                weights.append(10.0 if cavity else 100.0 * (index + 1))
                targets.append(0.03 if cavity else 0.05)
        weight, target = np.asarray(weights), np.asarray(targets)

        def tick(_: jax.Array) -> None:
            counter[0] += 1

        def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
            jax.debug.callback(tick, theta)
            shift = theta - jnp.asarray(target, dtype=theta.dtype)
            value = jnp.sum(jnp.asarray(weight, dtype=theta.dtype) * shift * shift) + offset
            return value, GradientObjectiveArrays(value[None], value[None], value, value * 0.5, value * 0.25,
                                          value * 0.125, value, value * 0.125)

        made[surfaces] = six_objective(objective)
        return made[surfaces]

    return factory


# 合成目標的分數常數：三個分項 v、v／2、v／8，0.125·v＋0.25·(v／2)＋6·(v／8)＝v。
SYNTHETIC_SCORES = ledger.ScoreConstants(low_frequency_axis_weights=(0.125, 0.25, 6.0), category_weights=weights())


def synthetic_header(settings: MaterialGradientSettings, surfaces: rounds.Surfaces,
                     kept: dict[str, SurfaceMaterial]) -> templates.TemplateHeader:
    """合成目標沒有模型身分、評分常數與第一段帳本：那幾格填固定字樣（摘要格填固定字樣的 SHA-256）；其他照正式算。
    分數常數配合成目標（三個分項 v、v／2、v／8，加權起來是 v）：見 :data:`SYNTHETIC_SCORES`。"""
    return with_retune_rule(templates.TemplateHeader(
        ledger_version=templates.TEMPLATE_LEDGER_VERSION, input_hash="synthetic", mesh_hash="synthetic",
        physics_identity="synthetic", settings_fingerprint=settings.full_fingerprint,
        objective_fingerprint=hashlib.sha256(b"synthetic").hexdigest(),
        base_ledger_sha256=hashlib.sha256(b"synthetic-base").hexdigest(), initial_surfaces=surfaces,
        kept_digests={name: material_digest(material) for name, material in kept.items()},
        score_constants=SYNTHETIC_SCORES), settings)


def start_point(context: rounds.TemplateContext, surfaces: rounds.Surfaces) -> templates.TemplateStart:
    """起點：配置的樣板起點取規格那一點與那裡的值（第一段收尾那一列在考卷裡用這一點代替）。"""
    designs = rounds.designs_for_surfaces(surfaces, context)
    theta = descent.snap_to_specs(descent.baseline_theta(designs), designs).theta
    value, aux = context.objective_for(designs)(jnp.asarray(theta))
    reading = objective_reading(aux)
    return templates.TemplateStart(surfaces, tuple(_hex(theta)), float(value), reading.screening_total,
                                   reading.components)


class _Case:
    """一題合成：設定、計數、工廠、起點、標頭。"""

    def __init__(self, base: MaterialGradientSettings, presets: tuple[ConstructionPreset, ...], problem: Record,
                 override: object) -> None:
        self.settings = settings_with(base, override)
        self.counter = [0]
        kept = kept_walls(cast(list[float], problem["kept"]))
        offsets = cast(dict[str, float], problem["offsets"])
        self.context = rounds.TemplateContext(self.settings, presets, kept,
                                              synthetic_factory(self.settings, offsets, self.counter))
        self.surfaces = tuple((str(item[0]), item[1]) for item in cast(list[list[str | None]], problem["surfaces"]))
        self.start = start_point(self.context, self.surfaces)
        self.header = synthetic_header(self.settings, self.surfaces, kept)

    def run(self, path: Path, should_stop: Callable[[], bool] | None = None) -> segment.TemplateResult:
        return segment.run_template_rounds(self.context, path, self.header, self.start, should_stop=should_stop)

    def resume(self, path: Path, should_stop: Callable[[], bool] | None = None) -> segment.TemplateResult:
        return segment.resume_template_rounds(self.context, path, self.header, self.start, should_stop=should_stop)


def _with_seconds(path: Path, target: Path, keep: int, round_index: int, seconds: float) -> Path:
    """帳本留前 ``keep`` 列，第 ``round_index`` 輪決定列的秒數改成 ``seconds``（其他一字不動）。"""
    lines = path.read_bytes().splitlines(keepends=True)[:keep + 1]
    for index, line in enumerate(lines[1:], start=1):
        row = json.loads(line)
        if row["phase"] == "template_decision" and row["round"] == round_index:
            row["seconds"] = seconds
            lines[index] = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    target.write_bytes(b"".join(lines))
    return target
