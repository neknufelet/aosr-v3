"""管線控制組共用的底座：控制方案、替身跑一趟、整次 pytest 只算一次的控制組結果（從 test_scheme_pipeline 搬出來，#2234）。

新考卷從這裡拿，不從 ``test_scheme_pipeline`` 拿：考卷檔不准再多借別支考卷檔（tests/test_no_new_test_imports.py 守）。
這一支不匯入任何考卷檔。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import three_lane_report
from aosr.reporting import physics_stage, pipeline
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme, scheme_from_document
from tests.engine import _scoring_source_model_control as control
from tests.engine import _source_model_control as source_control
from tests.engine._directivity import DIRECTIVITY
from tests.engine._scheme_cache import shared_json

type ManyFem = Callable[..., dict[tuple[str, str], tuple[float, ...]]]


def _many_fem(
    *, room: Room, sources: Mapping[str, Point], receivers: Mapping[str, Point],
    wall_impedances: Mapping[Wall, float], frequencies_hz: tuple[float, ...],
    density_kg_m3: float, sound_speed_m_s: float,
) -> dict[tuple[str, str], tuple[float, ...]]:
    return {(speaker, receiver): source_control.fake_fem_energy(
        room=room, source=source_point, receiver=receiver_point,
        wall_impedances=wall_impedances, frequencies_hz=frequencies_hz,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
    ) for speaker, source_point in sources.items()
        for receiver, receiver_point in receivers.items()}


def _scheme(candidate: str) -> Scheme:
    scene = {key: value for key, value in source_control.SCENE_WITHOUT_SOURCE_MODEL.items()
             if key not in {"source_m", "receiver_m"}}
    walls = scene["impedance_pa_s_per_m_by_wall"]
    assert isinstance(walls, dict)
    scene["impedance_pa_s_per_m_by_wall"] = {
        wall: control.IMPEDANCE_MULTIPLES[candidate] * value
        for wall, value in walls.items()}
    return scheme_from_document({
        "schema_version": "aosr.scheme.v1", "scheme_id": candidate,
        "purpose": control.PURPOSE, "scene": scene,
        "source_model": "omnidirectional", "speakers": control.SPEAKERS,
        "channel_group": control.group().model_dump(mode="json"),
        "receiver_set": control.receivers().model_dump(mode="json"),
    })


def _control_result(candidate: str) -> SchemeResult:
    return _run_control(_scheme(candidate))


def _run_control(scheme: Scheme, *, program_fingerprint: str = "calc-v1:" + "0" * 64,
                 many_fem: ManyFem = _many_fem) -> SchemeResult:
    """替身跑一份方案。``many_fem``：多對多 FEM 的替身，``test_scheme_pipeline._run_control`` 用它把自己那個名字轉進來。"""
    def _forbidden(**kwargs: object) -> tuple[float, ...]:
        raise AssertionError("管線走了單對 FEM")

    with pytest.MonkeyPatch.context() as patch:
        for module, name, fake in control.STAND_INS:
            patch.setattr(module, name, fake)
        patch.setattr(three_lane_report, "_solve_fem_energy", _forbidden)
        patch.setattr(three_lane_report, "_solve_fem_energies", many_fem)
        patch.setattr(physics_stage, "report_capability",
                      lambda table, materials_by_wall: three_lane_report._unchecked_capability())
        return pipeline.run_scheme(scheme,
            capabilities=load_capabilities(config_path("capabilities.toml")),
            directivity=DIRECTIVITY, quality_targets_path=control.TARGETS,
            engine_commit="control", program_fingerprint=program_fingerprint, physics_identity=physics_identity(
                capabilities=load_capabilities(config_path("capabilities.toml")), directivity=DIRECTIVITY),
            run_date=date(2026, 9, 27))


def shared_control_result(tmp_path_factory: pytest.TempPathFactory, worker_id: str, candidate: str, *,
                          control_result: Callable[[str], SchemeResult] = _control_result) -> SchemeResult:
    """管線跑控制組那一個候選（禁走單對入口）；同一次 pytest 只跑一次。
    ``control_result``：算那一個候選的函式，``test_scheme_pipeline.shared_control_result`` 用它把自己那一支轉進來。"""
    def produce() -> str:
        # 共用的是存成 JSON 的那一份；先確認剛算出來的物件跟它讀回來的逐欄相同，
        # 存讀一致這件事才不會因為共用而沒人考（掉任何一格這裡就紅）。
        calculated = control_result(candidate)
        text = calculated.model_dump_json()
        assert SchemeResult.model_validate_json(text) == calculated
        return text

    return SchemeResult.model_validate_json(shared_json(tmp_path_factory, worker_id,
                                                        f"scheme-{candidate}", produce))
