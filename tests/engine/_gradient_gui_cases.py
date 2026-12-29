"""第三階段網頁考卷共用的假房間、設計設定與假工作（不碰瀏覽器、不載入 JAX、不碰舊替身）。

本體原樣來自 ``test_gui_gradient_jobs.py`` 與 ``test_gui_gradient_browser.py``（#2216 B1）：那兩支跑在考卷專用的舊程式樹、
會跟舊替身一起退，所以現行考卷改從這裡拿；它們自己照舊留著原來那一份，退役時一起走。
會放假替身檔的 ``_data`` 不在這裡：它要用到擬退的替身格子與收據。假的開服務那一層在 ``_fake_launcher``。
"""
from __future__ import annotations

import json
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import cast

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gui import gradient_exec
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.reporting.scheme import Scheme
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._furniture_cases import reference_document
from tests.engine._surface_zone_cases import NEW, rectangle_document

NAME = "zoned"
SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
Record = dict[str, object]
SEARCH = {"x0": {"r0_c0": "search", "r1_c1": "search"}, "ceiling": {"r0_c1": "keep_original"}}
STATUS: Record = {"state": "running", "started_at": "2026-11-11T00:00:00+00:00", "updated_at": "2026-11-11T00:01:00+00:00",
                  "evaluations": 7, "rounds_done": 1, "last_value": 3.25, "stop_reason": None, "pid": 4242}


def _scheme_document(kind: str) -> dict[str, object]:
    """whole：舊格式六面固定阻抗；zoned：五面 2×2、地板整面；single：x0 一塊矩形蓋滿整面、其餘整面。"""
    # whole 也要往下走到補軸那一段：提早回傳的話替身放進空軸那格，預覽查的卻是 48 點那格。
    document = (reference_document() if kind == "whole" else rectangle_document()) | {"scheme_id": NAME}
    if kind == "single":
        scene = cast(dict[str, object], deepcopy(document["scene"]))
        zones = cast(dict[str, list[dict[str, object]]], scene[NEW])
        for wall in ("ceiling", "xL", "y0", "yL"):
            zones[wall] = [{"area": "whole_wall", "material": deepcopy(zones[wall][0]["material"])}]
        zones["x0"] = [{"area": "rectangle", "id": "all", "u_m": [0.0, 4.0], "v_m": [0.0, 3.0],
                        "material": deepcopy(zones["x0"][0]["material"])}]
        document = document | {"scene": scene}
    # 網頁的搜尋讀方案時，沒有低頻軸就補正式擺位搜尋軸（#1348）；夾具直接寫上，格子跟網頁算的同一格。
    scene = cast(dict[str, object], deepcopy(document["scene"]))
    scene.setdefault("low_frequency_axis", LowFrequencyAxis.SEARCH_48.value)
    if scene["low_frequency_axis"] is None:
        scene["low_frequency_axis"] = LowFrequencyAxis.SEARCH_48.value
    return document | {"scene": scene}


def _scheme(kind: str = "zoned") -> Scheme:
    return Scheme.model_validate(_scheme_document(kind))


def _axis_scheme() -> Scheme:
    """建替身要低頻軸（沒有的方案網頁照實拒建）；格子代號吃低頻軸，替身也照這一份放。"""
    base = _scheme()
    return base.model_copy(update={"scene": base.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})})


def _design(zones: dict[str, dict[str, str]]) -> DesignSettings:
    return DesignSettings(scheme_id=NAME, zones={wall: {zone: ZoneDesign.model_validate({"mode": mode})
                                                        for zone, mode in by_zone.items()}
                                                 for wall, by_zone in zones.items()})


def _jobs(data_dir: Path, launcher: FakeLauncher) -> GradientJobs:
    return GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock())


def _folder(data_dir: Path, view: Record, status: Record | None = None) -> Path:
    """假裝搜尋命令列開好了自己的資料夾（還可以順便寫一份狀態檔）。"""
    folder = data_dir / "gradient" / str(view["job_id"]) / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    if status is not None:
        (folder / folder_files.STATUS_FILE).write_text(json.dumps(status), encoding="utf-8")
    return folder


def _finish(data_dir: Path, launcher: FakeLauncher, view: Record, code: int | None, *, error: str | None = None) -> None:
    steps = cast(list[Record], view["steps"])
    index = len(steps) - 1
    launcher.active.discard(str(steps[index]["unit"]))
    path = data_dir / "gradient" / str(view["job_id"]) / "steps" / f"{index}.exit.json"
    gradient_exec.write_exit(path, gradient_exec.StepExit(exit_code=code, error=error, finished_at=time.time()))
