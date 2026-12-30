"""04 結果與房間選單考卷共用（#2089）：自編的房、停在各步的最佳化材料工作、假的清單回覆。名字與數字全是編的，不是哪一間真的房間。"""
from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable
from pathlib import Path

from playwright.sync_api import Page, Route

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.result import SchemeResult, save_result
from tests.engine._gradient_gui_cases import _axis_scheme, NAME, Record

ROOM = NAME          # 有最佳化材料紀錄的那一間
OTHER = "demo-other"  # 別間：沒最佳化過
OLD_PHYSICS = "phys-v1:" + "0" * 64  # 舊程式的物理身分（自編）


@functools.cache
def current_program() -> tuple[str, str]:
    """現在這一份程式的物理身分與計算程式指紋（整輪考卷不會變，算一次）。"""
    table = config_path("capabilities.toml")
    return (physics_identity(capabilities=load_capabilities(table),
                             directivity=load_directivity_defaults(config_path("directivity_defaults.toml"))),
            calculation_fingerprint(capabilities_path=table))


def add_rooms(data_dir: Path, names: list[str]) -> None:
    """再放幾間，照順序一間比一間新。"""
    for index, name in enumerate(names):
        path = data_dir / "schemes" / f"{name}.json"
        path.write_text(json.dumps(json.loads(_axis_scheme().model_dump_json()) | {"scheme_id": name}), encoding="utf-8")
        os.utime(path, (1700000000 + index, 1700000000 + index))


def named_result(result: SchemeResult, name: str) -> SchemeResult:
    return result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": name})})


def save_named_result(data_dir: Path, result: SchemeResult, name: str, run: str) -> None:
    """替 name 這一間存一份「照牆上貼的算一次」的結果（內容是合成的）。"""
    (data_dir / "results").mkdir(exist_ok=True)
    save_result(named_result(result, name), data_dir / "results" / f"{run * 32}.json")


def mark_baseline(data_dir: Path, run: str, design: str) -> None:
    """run 那一跑是替 design 那一跑另算的原牆基準：執行紀錄照 zone_result_routes.py 開算時寫的那樣記，標籤由伺服器自己給。"""
    (data_dir / "runs").mkdir(exist_ok=True)
    (data_dir / "runs" / f"{run * 32}.json").write_text(json.dumps(
        {"run_id": run * 32, "status": "done", "started_at": 1.0, "finished_at": 2.0, "exit_code": 0,
         "zone_baseline_for": design * 32, "stderr_path": str(data_dir / "runs" / f"{run * 32}.stderr")}), encoding="utf-8")


def row(run: str, scheme: str = ROOM, *, label: str = "照牆上貼的算一次", when: str = "2026-12-20 10:00", **more: object) -> Record:
    return {"run_id": run * 32, "scheme_id": scheme, "finished_text": when, "calculation_label": label, "selected_label": "—",
            "run_status": "done", "status_text": "完成", "scheme_text": "", "registry_text": "同一套", "calculation_text": "",
            "calculation_detail": "", "result_url": f"/results/{run * 32}"} | more


def answer_results(page: Page, base: str, rows: Callable[[], list[Record]]) -> None:
    """結果清單照 rows 回（只考頁面怎麼排，不真的算一筆結果出來）。"""
    page.route(f"{base}/api/results", lambda route: route.fulfill(json={"results": rows(), "server_notice": ""}))


def hold(page: Page, pattern: str) -> list[Route]:
    """之後打到 pattern 的請求都扣著，考卷自己決定什麼時候放。"""
    held: list[Route] = []
    page.route(pattern, lambda route: held.append(route))
    return held


def wait_held(page: Page, held: list[Route]) -> None:
    for _ in range(100):
        if held:
            return
        page.wait_for_timeout(50)
    raise AssertionError("沒攔到那一次請求")
