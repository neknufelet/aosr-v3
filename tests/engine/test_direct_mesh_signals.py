"""直接呼叫求解入口，真網格回傳後由作業系統送訊號。"""
from __future__ import annotations

import signal
import subprocess
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.room_shell_mesh import ShellMesh
from aosr.geometry.shoebox import Wall
from aosr.geometry.shoebox_mesh import ShoeboxMesh
from aosr.physics import fem_batch, fem_reduced, report_io, three_lane_report
from aosr.physics.three_lane_report_plan import PlanRoom, solve_plan_reports
from aosr.reporting import fem_slices, modal_diagnosis, physics_stage, pipeline
from aosr.reporting.fem_reduced_scheme import export_operators
from aosr.reporting.modal_diagnosis_model import ModalKey
from aosr.reporting.validation import checked_scheme_inputs
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._directivity import DIRECTIVITY
from tests.engine._modal_cases import scheme
from aosr.reporting.validation import furniture_gate


def _call_entry(entry: str) -> None:
    if entry == "solve_plan_reports":
        from tests.engine._six_category_plan_probe import plan_case

        raw = plan_case("whole")
    else:
        raw = scheme()
    table = load_capabilities(config_path("capabilities.toml"))
    if entry == "run_scheme":
        pipeline.run_scheme(raw, capabilities=table, directivity=DIRECTIVITY,
                            quality_targets_path=config_path("quality_targets.toml"),
                            engine_commit="test", program_fingerprint="calc-v1:" + "0" * 64,
                            physics_identity="phys-v1:" + "0" * 64, run_date=date(2026, 12, 12))
    elif entry == "solve_scheme_physics":
        physics_stage.solve_scheme_physics(raw, capabilities=table, directivity=DIRECTIVITY)
    elif entry == "export_operators":
        export_operators(raw, capabilities=table, directivity=DIRECTIVITY)
    elif entry == "solve_slice":
        fem_slices.solve_slice([raw], capabilities=table, furniture_gate=furniture_gate, directivity=DIRECTIVITY, slices=1,
                               slice_index=0, physics_identity="phys-v1:" + "0" * 64)
    elif entry in ("mesh_from_key", "diagnose_modes"):
        _call_modal(entry)
    else:
        checked, documents = checked_scheme_inputs(raw, capabilities=table, directivity=DIRECTIVITY)
        if entry == "solve_checked_physics":
            physics_stage.solve_checked_physics(checked, documents, capabilities=table, directivity=DIRECTIVITY)
        else:
            inputs = next(iter(documents.values()))[1]
            _call_report(entry, inputs)


def _call_modal(entry: str) -> None:
    raw = scheme()
    scene = raw.scene
    impedance = scene.impedance_pa_s_per_m_by_wall
    assert impedance is not None
    walls = {Wall.from_name(name): value for name, value in impedance.items()}
    if entry == "mesh_from_key":
        modal_diagnosis.mesh_from_key(ModalKey.from_inputs(
            room=scene.room_m, wall_impedances=walls, density_kg_m3=scene.density_kg_m3,
            sound_speed_m_s=scene.sound_speed_m_s))
    else:
        modal_diagnosis.diagnose_modes(
            room=scene.room_m, wall_impedances=walls, density_kg_m3=scene.density_kg_m3,
            sound_speed_m_s=scene.sound_speed_m_s, sources=raw.speakers, receivers={},
            cache_dir=Path("cache"))


def _call_report(entry: str, inputs: report_io.ReportInput) -> None:
    solved = report_io.solver_inputs(inputs)
    if entry == "solve_three_lane_report":
        three_lane_report.solve_three_lane_report(**solved._asdict())
    elif entry == "solve_three_lane_reports":
        three_lane_report.solve_three_lane_reports(
            source_model=solved.source_model, room=solved.room, sources={"source": solved.source},
            receivers={"receiver": solved.receiver}, sound_speed_m_s=solved.sound_speed_m_s,
            density_kg_m3=solved.density_kg_m3, impedance_by_wall=solved.impedance_by_wall,
            materials_by_wall=solved.materials_by_wall)
    elif entry == "solve_plan_reports":
        assert inputs.plan is not None
        solve_plan_reports(
            room=PlanRoom.of(inputs.plan, solved.room, solved.surface_zones_by_wall),
            source_model=solved.source_model, sources={"source": solved.source},
            receivers={"receiver": solved.receiver}, sound_speed_m_s=solved.sound_speed_m_s,
            density_kg_m3=solved.density_kg_m3, materials_by_wall=solved.materials_by_wall,
            scattering_by_wall=solved.scattering_by_wall, capability=None,
            reflection_order_k=solved.reflection_order_k, low_frequency_axis=solved.low_frequency_axis)
    else:
        raise AssertionError(entry)


def _probe(entry: str, termination: signal.Signals) -> None:
    def handle(signum: int, _frame: object) -> None:
        sys.stdout.write(f"{signal.Signals(signum).name}\n")
        sys.stdout.flush()
        raise SystemExit(42)

    module, name = {
        "export_operators": (fem_reduced, "generate_shoebox_mesh"),
        "mesh_from_key": (modal_diagnosis, "generate_shoebox_mesh"),
        "diagnose_modes": (modal_diagnosis, "generate_shoebox_mesh"),
        "solve_three_lane_report": (three_lane_report, "generate_shoebox_mesh"),
        "solve_plan_reports": (fem_batch, "generate_room_shell_mesh"),
    }.get(entry, (fem_batch, "generate_shoebox_mesh"))
    generate = cast(Callable[..., ShoeboxMesh | ShellMesh], getattr(module, name))

    def send_after_mesh(*args: object, **kwargs: object) -> object:
        mesh = generate(*args, **kwargs)
        assert len(mesh.tetrahedra) > 0
        sys.stdout.write("mesh complete\n")
        sys.stdout.flush()
        signal.raise_signal(termination)
        raise AssertionError("訊號沒有進原處理器")

    signal.signal(termination, handle)
    with patch.object(module, name, send_after_mesh):
        _call_entry(entry)
    raise AssertionError("入口沒有切網格")


@pytest.mark.parametrize("entry", (
    "run_scheme", "solve_scheme_physics", "solve_checked_physics", "export_operators", "solve_slice",
    "diagnose_modes", "mesh_from_key", "solve_three_lane_report", "solve_three_lane_reports", "solve_plan_reports",
))
@pytest.mark.parametrize("termination", (signal.SIGTERM, signal.SIGINT))
def test_direct_solver_keeps_original_handler(tmp_path: Path, entry: str, termination: signal.Signals) -> None:
    env = forward_cpu_pins(child_process_env(threads=1))
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    process = subprocess.run(
        [sys.executable, "-m", "tests.engine.test_direct_mesh_signals", entry, termination.name],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    assert process.stdout.splitlines()[:1] == ["mesh complete"], (process.stdout, process.stderr)
    assert process.returncode == 42, (process.stdout, process.stderr, process.returncode)
    assert process.stdout.splitlines() == ["mesh complete", termination.name]


if __name__ == "__main__":
    _probe(sys.argv[1], signal.Signals[sys.argv[2]])
