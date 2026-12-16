"""共用房間預備（#1974）的雙精度子行程探針；不在父行程改 JAX 全域設定（構造求值只收雙精度，#309）。

``<房間種類> <資料夾>``：兩組擺位各自從頭算，再用存檔讀回的同一份預備算，完整結果（去秒數）逐位相同；
``refuse``：拿別間房的預備來用照實拒收。對不上就是非零離開碼，原因在標準錯誤。
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import cast

from aosr.runtime import configure_calculation_jax
configure_calculation_jax()

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.physics import plan_report_paths, shell_geometric_lane, three_lane_report_batch, three_lane_report_plan
from aosr.physics.report_io import ReportInput
from aosr.reporting.physics_stage import prepare_checked_room
from aosr.reporting.pipeline import run_scheme
from aosr.reporting.result import SchemeResult
from aosr.reporting.room_prep_store import load_room_preparation, save_room_preparation
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from tests.engine import _room_prep_cases as cases

CAPABILITIES = load_capabilities(config_path("capabilities.toml"))
DIRECTIVITY = load_directivity_defaults(config_path("directivity_defaults.toml"))
PHYSICS = "phys-v1:" + "1" * 64


def documents(item: Scheme) -> dict[tuple[str, str], tuple[dict[str, object], ReportInput]]:
    return checked_scheme_inputs(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)[1]


def solve(item: Scheme, **shared: object) -> bytes:
    """完整結果去掉秒數的 JSON 位元組，鍵順序照原樣；浮點是最短可還原寫法，位元不同文字就不同。比位元組不比字典：
    字典相等分不出正負零、整數與浮點、鍵的先後。``shared`` 只在共用那一路給。"""
    result: SchemeResult = cast(Callable[..., SchemeResult], run_scheme)(
        item, capabilities=CAPABILITIES, directivity=DIRECTIVITY, quality_targets_path=config_path("quality_targets.toml"),
        engine_commit="0" * 40, program_fingerprint="calc-v1:" + "0" * 64, physics_identity=PHYSICS,
        run_date=date(2026, 12, 16), fem_energies=cases.injected_energies(item), **shared)
    return result.model_dump_json(exclude={"timings"}).encode()


def _counted(patch: pytest.MonkeyPatch, module: object, name: str) -> list[int]:
    real = getattr(module, name)
    calls: list[int] = []

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return real(*args, **kwargs)

    patch.setattr(module, name, counting)
    return calls


def _forbidden(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("給了共用的房間預備還重算")


def same_bits(kind: str, folder: Path) -> None:
    placements = tuple(cases.scheme(kind, index) for index in (0, 1))
    alone = []
    for item in placements:
        three_lane_report_plan._solve_room.cache_clear()
        alone.append(solve(item))
    first, second = (json.loads(item)["pairs"] for item in alone)
    assert first != second, "兩組擺位的結果應該不同，不然考不出誤用"
    prepared = prepare_checked_room(documents(placements[0]))
    path = folder / "room.roomprep"
    save_room_preparation(prepared, path, physics_identity=PHYSICS)
    loaded = load_room_preparation(path, physics_identity=PHYSICS)
    assert loaded.key == prepared.key
    cases.assert_same(loaded.solved, prepared.solved)
    three_lane_report_plan._solve_room.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(three_lane_report_plan, "_solve_room", _forbidden)
        patch.setattr(three_lane_report_batch, "_solve_room", _forbidden)
        impedance = _counted(patch, plan_report_paths, "_impedance_table")
        scattering = _counted(patch, shell_geometric_lane, "_scattering_table")
        for item, expected in zip(placements, alone, strict=True):
            assert solve(item, preparation=loaded) == expected, f"{item.scheme_id} 共用後結果不同"
    # 兩份方案各四對：阻抗表每份方案兩次（組零件、評估各一），散射表兩次（細軸、密軸），不跟對數成長。
    calls = (len(impedance), len(scattering))
    assert calls == ((4, 4) if kind.startswith("plan") else (0, 0)), calls


def refuses_other_rooms() -> None:
    """長方形與非長方形互換、整面與分區互換、斜牆有沒有自己的材質：都不是同一間房。"""
    for kind, other in (("box-whole", "plan-whole"), ("plan-whole", "box-whole"), ("box-whole", "box-zoned"),
                        ("plan-corner", "plan-whole")):
        with pytest.MonkeyPatch.context() as patch:
            for module in (three_lane_report_plan, three_lane_report_batch):
                patch.setattr(module, "_solve_room", lambda *_args, **_kwargs: None)
            wrong = prepare_checked_room(documents(cases.scheme(other, 0)))
        with pytest.raises(ValueError, match="共用的房間預備不是這一間房"):
            solve(cases.scheme(kind, 0), preparation=wrong)


if __name__ == "__main__":
    if sys.argv[1] == "refuse":
        refuses_other_rooms()
    else:
        same_bits(sys.argv[1], Path(sys.argv[2]))
