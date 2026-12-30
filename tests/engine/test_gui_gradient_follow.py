"""#1106（#1082 段 1-6b）第三階段搜尋頁的伺服器補件：進度細節、終點方案存成新方案並開一般計算、頁面與靜態檔。

開服務那一層與一般計算都換成假的（假的開服務層記下被叫了什麼；一般計算的執行程式是「什麼都不做」的 Python）。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from aosr.gui.zone_result_routes import ZoneResultDeps

import pytest

from aosr.gradient import folder_files
from aosr.config.paths import config_path
from aosr.gui.gradient_follow import ADOPTED_FILE, GradientFollow, descent_steps
from aosr.gui.jobs import JobManager
from aosr.gui.zone_design import read_design
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_gui_cases import _direct_data
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, _jobs

DESCENT = folder_files.LEDGER_FILE


def _ledger(folder: Path, descent_rows: int, *, extra: tuple[str, ...] = ()) -> None:
    """假帳本：標頭一列、descent 若干列（起點那一列也是 descent）、再接幾列別的階段。"""
    lines = [json.dumps({"ledger_version": "v6"})]
    lines.extend(json.dumps({"step": index, "phase": "descent"}) for index in range(descent_rows))
    lines.extend(json.dumps({"step": descent_rows + index, "phase": phase}) for index, phase in enumerate(extra))
    (folder / DESCENT).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_descent_steps_count_rows_after_the_starting_row(tmp_path: Path) -> None:
    """抓把起點那一列算成一步（60 步走滿會印 61／60）、把別的階段算進往下走、或讀不懂的列讓整頁壞掉。"""
    assert descent_steps(tmp_path) is None
    _ledger(tmp_path, 61, extra=("snap", "retune", "candidate_jump", "round_decision"))
    assert descent_steps(tmp_path) == 60
    with (tmp_path / DESCENT).open("a", encoding="utf-8") as stream:
        stream.write("不是 JSON\n")
    assert descent_steps(tmp_path) == 60
    _ledger(tmp_path, 1)
    assert descent_steps(tmp_path) == 0
    (tmp_path / DESCENT).write_text(json.dumps({"ledger_version": "v6"}) + "\n", encoding="utf-8")
    assert descent_steps(tmp_path) == 0


def test_web_process_with_this_page_never_imports_jax(tmp_path: Path) -> None:
    """抓這一支為了數帳本把物理（JAX）拉進網頁行程。"""
    code = ("import sys; import aosr.gui.app, aosr.gui.gradient_follow; "
            "raise SystemExit(1 if 'jax' in sys.modules else 0)")
    env = forward_cpu_pins(child_process_env())
    env["TMPDIR"] = str(tmp_path)
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def _follow(data_dir: Path, launcher: FakeLauncher) -> GradientFollow:
    jobs = _jobs(data_dir, launcher)
    manager = JobManager(data_dir, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    return GradientFollow(jobs, manager, lambda document: [])


def test_job_ids_are_checked_before_any_path_is_built(tmp_path: Path) -> None:
    """抓代號沒先驗格式就拿去組路徑：「..」會讀到工作資料夾外面那一份 adopted.json。網址裡的「..」可能在送出前就被
    併掉，所以直接叫函式考。"""
    data_dir = _direct_data(tmp_path)
    follow = _follow(data_dir, FakeLauncher())
    planted = {"job_id": "0" * 32, "scheme_id": "planted", "run_id": "1" * 32, "created_at": 0.0}
    for folder in (data_dir, data_dir / "gradient"):
        (folder / ADOPTED_FILE).write_text(json.dumps(planted), encoding="utf-8")
    for job_id in ("..", ".", "../gradient", "0" * 31):
        # 訊息是這一支格式檢查的那一句（後端深處也會丟 FileNotFoundError，但訊息只有代號）：證明是先擋下、沒去讀檔。
        with pytest.raises(FileNotFoundError, match="沒有這一跑"):
            follow.adopt(job_id)
        with pytest.raises(FileNotFoundError):
            follow.detail(job_id)


# ---- #1188 第 4 條：舊那一場的材料名照開跑時的材料庫快照，不照現在的材料庫 ----


def _write_fake_result(data_dir: Path, run_id: str, scheme: Scheme, physics_id: str) -> None:
    from datetime import date
    from aosr.scoring.contract import CONTRACT_SCHEMA_VERSION, CandidateEvaluation
    from aosr.reporting.result import PurposeSettings, RESULT_SCHEMA_VERSION, ResultOrigin, SchemeResult, Timings
    from aosr.reporting.scheme import expected_pairs
    from tests.engine.test_search_report import _pair

    empty_sha = hashlib.sha256(b"{}").hexdigest()
    omni = scheme.model_copy(update={"source_model": "omnidirectional"})
    result = SchemeResult(
        schema_version=RESULT_SCHEMA_VERSION, scheme=omni, engine_commit="a" * 40,
        program_fingerprint="calc-v1:" + "b" * 64, physics_identity=physics_id,
        purpose_settings=PurposeSettings(purpose=omni.purpose, fingerprint=empty_sha, content={}),
        origin=ResultOrigin(kind="run"),
        scope="stage_two_subset", run_date=date(2026, 12, 7), quality_targets_fingerprint="d" * 64,
        timings=Timings(solve_s=0.0, output_s=0.0, evaluate_s=0.0, total_s=1.0),
        pairs=tuple(_pair(omni, speaker, receiver, role) for speaker, receiver, role in expected_pairs(omni)),
        candidate=CandidateEvaluation(schema_version=CONTRACT_SCHEMA_VERSION,
                                      candidate_id=omni.scheme_id, scene_fingerprint="a" * 64, evaluations=()),
    )
    (data_dir / "results" / f"{run_id}.json").write_text(result.model_dump_json(), encoding="utf-8")


def _zone_result_deps(data_dir: Path, manager: JobManager, caps: object, directivity: object,
                      physics_id: str) -> ZoneResultDeps:
    from starlette.responses import JSONResponse
    from aosr.config.capabilities import CapabilityTable
    from aosr.config.directivity_defaults import DirectivityDefaults
    from aosr.gui.zone_result_routes import ZoneResultDeps
    from aosr.reporting.evaluation import LoadedResult

    def unused_load(design_path: Path, baseline_path: Path) -> LoadedResult:
        raise AssertionError("基準沒算過，不該拿來比")

    return ZoneResultDeps(
        data_dir, manager, cast(CapabilityTable, caps), cast(DirectivityDefaults, directivity),
        physics_id, server_stale=lambda: False, stale_response=lambda: JSONResponse({}), load_result=unused_load,
    )


def _broken_cut_original_snapshot(tmp_path: Path) -> tuple[Path, str, object, object]:
    """建一組有合法切角原牆快照、但現行原方案檔被外部改壞（喇叭移到切角外）的測試資料。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gui.zone_result_routes import DESIGN_SNAPSHOT, ORIGINAL_SNAPSHOT
    from aosr.materials.construction_models import ConstantImpedance
    from aosr.reporting.stage_three_plan import pinned_corner_materials
    from tests.engine.test_zone_result_corner_baseline import _planned

    data_dir = _direct_data(tmp_path)
    caps = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    base_doc = json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    base_doc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "whole_wall", "material": ConstantImpedance(impedance_pa_s_m=2100.0).model_dump(mode="json")},
    ]
    cut_original = _planned(NAME, None, base=Scheme.model_validate(base_doc))
    pinned_snapshot = pinned_corner_materials(cut_original, capabilities=caps, directivity=directivity)

    broken_doc = cut_original.model_dump(mode="json")
    first_speaker = next(iter(broken_doc["speakers"]))
    broken_doc["speakers"][first_speaker] = {"x": broken_doc["scene"]["room_m"]["Lx"] - 0.1, "y": 0.1, "z": 1.2}
    Scheme.model_validate(broken_doc)  # 確認現行檔解析得過，只在完整檢查才失敗
    (data_dir / "schemes" / f"{NAME}.json").write_text(json.dumps(broken_doc, indent=2), encoding="utf-8")

    run_id, adopted_name_id = "b" * 32, f"{NAME}-adopted"
    adopted_doc = pinned_snapshot.model_dump(mode="json") | {"scheme_id": adopted_name_id}
    adopted_doc["scene"]["surface_zones_by_wall"]["x0"][0]["material"] = ConstantImpedance(
        impedance_pa_s_m=600.0,
    ).model_dump(mode="json")
    adopted_scheme = Scheme.model_validate(adopted_doc)
    design = read_design(data_dir, NAME)
    assert design is not None
    adopted_design = design.model_copy(update={"scheme_id": adopted_name_id, "original_scheme_id": NAME})
    (data_dir / "schemes" / f"{adopted_name_id}.json").write_text(adopted_scheme.model_dump_json(), encoding="utf-8")
    run_dir = data_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / DESIGN_SNAPSHOT).write_text(adopted_design.model_dump_json(), encoding="utf-8")
    (run_dir / ORIGINAL_SNAPSHOT).write_text(pinned_snapshot.model_dump_json(), encoding="utf-8")
    (data_dir / "results").mkdir(parents=True, exist_ok=True)
    _write_fake_result(data_dir, run_id, adopted_scheme, "phys-v1:" + "a" * 64)
    return data_dir, run_id, caps, directivity


def test_zone_table_returns_200_from_snapshot_when_current_original_fails_full_check(tmp_path: Path) -> None:
    """複查 N3：原牆快照沒問題、現行原方案檔被外部改壞過不了完整檢查時，04 分區附表照快照回 200，不整張 400。"""
    import asyncio
    import httpx
    from starlette.applications import Starlette
    from aosr.gui.zone_result_routes import zone_result_routes

    data_dir, run_id, caps, directivity = _broken_cut_original_snapshot(tmp_path)
    manager = JobManager(data_dir, (sys.executable, "-c", "pass"), "a" * 40, config_path("capabilities.toml"))
    zdeps = _zone_result_deps(data_dir, manager, caps, directivity, "phys-v1:" + "a" * 64)

    async def scenario() -> None:
        app = Starlette(routes=zone_result_routes(zdeps))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            reply = await client.get(f"/api/results/{run_id}/zones")
            assert reply.status_code == 200, reply.text
            body = reply.json()
            assert body["zoned"] is True and body["state"] != "refused" and body["rows"]

    asyncio.run(scenario())
