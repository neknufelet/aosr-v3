"""算好的分區設計日後重開，照開算當時那一份原方案比（逐塊審主線第一步 #2；KKT 12-03 選「跟算的當時那份比」）。

修前結果頁每次重開都照名字重讀原方案：設計算完之後原方案改存了牆，舊結果就換成跟新的那一份比，已經算好的原牆基準
也不再被接受、要重算。修後開算時把設計設定與原方案各存一份到那一跑的資料夾，重開照那一份推基準；原方案現在的檔
不一樣了只多一句提醒。設計那一份結果是真算的（同一次 pytest 只算一次）。"""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from starlette.responses import JSONResponse

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui.jobs import JobManager
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_result import BaselineRefused, derive_baseline, original_walls
from aosr.gui.zone_result_routes import (ORIGINAL_SNAPSHOT, BaselineDeps, ZoneResultDeps, ZoneResultHandlers,
                                         _original as original_walls_for, _settings, snapshot_inputs, start_baseline_alongside)
from aosr.materials.construction_models import ConstantImpedance
from aosr.physics.report_surfaces import WholeWallZone
from aosr.reporting.evaluation import LoadedResult
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._zone_result_cases import design_scheme, real_design
from tests.engine._zoned_report_cases import small_scheme

CAPABILITIES = load_capabilities(config_path("capabilities.toml"))
RUN = "d" * 32
ORIGINAL = "zone-original"


def _original(impedance: float) -> Scheme:
    base = small_scheme(zoned=True)
    zones = dict(base.scene.surface_zones_by_wall or {})
    zones["x0"] = (WholeWallZone(area="whole_wall", material=ConstantImpedance(impedance_pa_s_m=impedance)),)
    scene = base.scene.model_copy(update={"surface_zones_by_wall": zones})
    return base.model_copy(update={"scene": scene, "scheme_id": ORIGINAL})


def _jobs(data_dir: Path) -> JobManager:
    """推基準與找基準計算只用到這幾樣；開算記下來就好（考卷不真的算基準）。"""
    def start_snapshot(text: str, label: str, **_: object) -> dict[str, object]:
        return {"run_id": "b" * 32}

    return cast(JobManager, SimpleNamespace(data_dir=data_dir, _lock=threading.Lock(), start_snapshot=start_snapshot,
                                            read_state=lambda run_id: {}, get=lambda run_id: {}))


def test_a_finished_design_keeps_comparing_with_the_original_as_it_was_when_computed(
        tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    text = real_design(tmp_path_factory, worker_id)
    design = SchemeResult.model_validate_json(text)
    for name in ("runs", "results", "schemes", "designs"):
        (tmp_path / name).mkdir()
    then, now = _original(2000.0), _original(4000.0)
    (tmp_path / "schemes" / f"{ORIGINAL}.json").write_text(then.model_dump_json(), encoding="utf-8")
    (tmp_path / "designs" / f"{design.scheme.scheme_id}.json").write_text(
        DesignSettings(scheme_id=design.scheme.scheme_id, original_scheme_id=ORIGINAL).model_dump_json(), encoding="utf-8")
    (tmp_path / "results" / f"{RUN}.json").write_text(text, encoding="utf-8")
    jobs = _jobs(tmp_path)
    start_baseline_alongside(BaselineDeps(tmp_path, jobs, CAPABILITIES, DIRECTIVITY, design.physics_identity),
                             design.scheme, RUN)  # 設計那一跑開算時（網頁三個入口都走這一支）
    (tmp_path / "schemes" / f"{ORIGINAL}.json").write_text(now.model_dump_json(), encoding="utf-8")  # 算完之後原方案改存

    def load_result(design_path: Path, baseline_path: Path) -> LoadedResult:
        raise AssertionError("基準沒算過，不該拿來比")

    deps = ZoneResultDeps(tmp_path, jobs, CAPABILITIES, DIRECTIVITY, design.physics_identity, server_stale=lambda: False,
                          stale_response=lambda: JSONResponse({}), load_result=load_result)
    view, baseline = ZoneResultHandlers(deps)._view(RUN)

    def expected(original: Scheme) -> Scheme:
        walls = original_walls(original, design_scheme(), capabilities=CAPABILITIES, directivity=DIRECTIVITY)
        settings = DesignSettings(scheme_id=design.scheme.scheme_id, original_scheme_id=ORIGINAL)
        return derive_baseline(design.scheme, walls, settings=settings).scheme

    assert baseline is not None
    assert expected(then) != expected(now)  # 兩份原方案推得出不同的基準，考卷才分得出來
    assert baseline.scheme == expected(then)
    assert any("開算之後改過" in note for note in view.notes), view.notes


def _paths(tmp_path: Path, scheme: Scheme, original: Scheme | None) -> BaselineDeps:
    for name in ("runs", "schemes", "designs"):
        (tmp_path / name).mkdir()
    if original is not None:
        (tmp_path / "schemes" / f"{ORIGINAL}.json").write_text(original.model_dump_json(), encoding="utf-8")
    (tmp_path / "designs" / f"{scheme.scheme_id}.json").write_text(
        DesignSettings(scheme_id=scheme.scheme_id, original_scheme_id=ORIGINAL).model_dump_json(), encoding="utf-8")
    return BaselineDeps(tmp_path, _jobs(tmp_path), CAPABILITIES, DIRECTIVITY, "identity")


def test_a_second_start_of_the_same_run_keeps_the_first_copy(tmp_path: Path) -> None:
    """同一跑再存一次（採用中斷後重按）不拿今天的原方案蓋掉開算當時那一份。"""
    scheme = design_scheme()
    deps = _paths(tmp_path, scheme, _original(2000.0))
    snapshot_inputs(deps, scheme, RUN)
    first = (tmp_path / "runs" / RUN / ORIGINAL_SNAPSHOT).read_bytes()
    (tmp_path / "schemes" / f"{ORIGINAL}.json").write_text(_original(4000.0).model_dump_json(), encoding="utf-8")
    snapshot_inputs(deps, scheme, RUN)
    assert (tmp_path / "runs" / RUN / ORIGINAL_SNAPSHOT).read_bytes() == first
    assert not list((tmp_path / "runs" / RUN).glob(".*.tmp"))


def test_an_original_missing_when_computed_stays_missing_after_it_appears(tmp_path: Path) -> None:
    """開算時原方案不在：記下「不在」，之後才出現的原方案不拿來比，照講原因拒收。"""
    scheme = design_scheme()
    deps = _paths(tmp_path, scheme, None)
    snapshot_inputs(deps, scheme, RUN)
    assert (tmp_path / "runs" / RUN / ORIGINAL_SNAPSHOT).read_bytes() == b""
    (tmp_path / "schemes" / f"{ORIGINAL}.json").write_text(_original(2000.0).model_dump_json(), encoding="utf-8")
    settings = _settings(deps, scheme, RUN)
    with pytest.raises(BaselineRefused, match="開算時"):
        original_walls_for(deps, settings, scheme, RUN)
