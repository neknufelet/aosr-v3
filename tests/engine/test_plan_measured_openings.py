"""H1 切角房（非長方形房間）的分區收實測表門窗：方案收得下、三路逐頻算對、整套真的算。

實測表求值要雙精度（#309）：主行程是單精度，其餘走雙精度子行程探針，寫法照
``test_zoned_measured_seams.py`` 45–56 行；第 1 題只驗方案收不收，主行程即可。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.materials import library
from aosr.materials.construction_models import MeasuredImpedance
from aosr.geometry.report_surfaces import RectangleZone
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._surface_zone_cases import NEW
from tests.engine.test_plan_zones import _zoned_document
from tests.engine.test_plan_zones_fem import _cut_zoned


def _measured_door_document() -> dict[str, object]:
    """y0 第一區放內建實測木門；fixed_surface 把材料庫的實測表轉成物理用的 MeasuredImpedance。"""
    door_wood_solid = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    door = library.fixed_surface(door_wood_solid)
    assert door is not None
    document = _zoned_document()
    cells = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    cells["y0"][0]["material"] = door.model_dump(mode="json")
    return document


def _probe(case: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    env = forward_cpu_pins(child_process_env(threads=1))
    env["TMPDIR"] = str(tmp_path)
    # 360 秒：pipeline 雲端平常 93～220 秒，抽到慢機器撞過 240（#2189，Florian 2026-12-26 同意調到 360）。
    return subprocess.run([sys.executable, "-B", "-m", "tests.engine._plan_measured_openings_probe", case],
        cwd=Path(__file__).resolve().parents[2], env=env, capture_output=True, text=True, timeout=360)


def test_plan_room_accepts_a_measured_door_zone() -> None:
    """切角房的 y0 第一區放內建實測木門：修前 plan_zone_text 擋「分區還不收實測表」，修後方案建得起來。"""
    item = _cut_zoned(_measured_door_document())
    zones = item.scene.surface_zones_by_wall
    assert zones is not None
    assert isinstance(cast(RectangleZone, zones["y0"][0]).material, MeasuredImpedance)


def test_measured_door_zone_carries_per_frequency_impedances_in_fem_shard(tmp_path: Path) -> None:
    """雙精度子行程：分片收到的 y0 實測那一區逐位等於長方體逐區函式那一列，而且逐頻不同。"""
    child = _probe("shard", tmp_path)
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize("case", ("lanes", "pipeline", "box"))
def test_plan_measured_zone_computes_in_precision_process(case: str, tmp_path: Path) -> None:
    """雙精度子行程：三路逐圖層列對上長方體逐區函式、表外補底構造（lanes）；整套真的算、接縫與結果頁實測段有那一區
    （pipeline）；零切角平面對長方體逐帶對得上（box）。細節在探針各段說明。"""
    child = _probe(case, tmp_path)
    assert child.returncode == 0, child.stdout + child.stderr
