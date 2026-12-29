"""真的跑一場直解搜尋的冷行程：開始、停下、從快取接續、跑完（``test_direct_start_run`` 用）。

放在子行程裡：慢機上這一場會超過 pytest 印堆疊的 300 秒，而 CPython 印堆疊時若同一個行程正在跑 Python，會讀到半路的執行緒而當掉
（``_Py_DumpTracebackThreads``，2026-12-28 在 32 核代跑抓到）。父行程只是在等，就踩不到。
"""
from __future__ import annotations

import functools
import json
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.paths import config_path
from aosr.geometry.patch_keys import SlabMeshSettings
from tests.engine import _direct_case as case
from tests.engine._old_job_case import Record

START: Final = "glass_wool_48k_50mm_gap50"
# 開跑請求帶來的那一把 04 物理身分：故意不是現在這一把，搜尋行程自己另外量就會露餡。
HANDED: Final = "phys-v1:" + "a" * 64
# 產品設定只把輪數改少：往下走一步、重調一步、各一輪、每輪一個候選；尺寸、門檻與步長都沒動。
SHORTER: Final = (("steps = 5", "steps = 1"), ("max_rounds = 10", "max_rounds = 1"), ("max_rounds = 6", "max_rounds = 1"),
                  ("max_per_round = 3", "max_per_round = 1"))


@contextmanager
def coarse_rooms() -> Iterator[None]:
    """網格換粗（每個波長一格，約三百個節點），雙精度開著；其餘照正式搜尋。"""
    from aosr.gradient import direct_start
    from aosr.reporting.scheme_coordinates import scheme_slab_room

    with pytest.MonkeyPatch.context() as patch, jax.enable_x64():
        patch.setattr(direct_start, "scheme_slab_room", functools.partial(scheme_slab_room, mesh=SlabMeshSettings(300.0, 1, 343.0, 1, 1e-4)))
        yield


def staged(root: Path, document: Record, **changes: object) -> Path:
    """命令列父行程交過來的樣子：點開頭的資料夾裡一份開跑請求。"""
    from aosr.gradient.depth_fit import ZoneRange
    from aosr.gradient.result_documents import StartRequest, write_json_atomic

    root.mkdir(parents=True, exist_ok=True)
    document["scene"] = cast(Record, document["scene"]) | {"low_frequency_axis": "search_octave_24", "reflection_order_k": 1}
    (root / "scheme.json").write_text(json.dumps(document), encoding="utf-8")
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    for old, new in SHORTER:
        assert old in text
        text = text.replace(old, new)
    (root / "settings.toml").write_text(text, encoding="utf-8")
    staging = root / ".start-考卷"
    staging.mkdir()
    fields: Record = {
        "input_version": "v-a", "scheme_path": str(root / "scheme.json"), "purpose": document["purpose"], "settings_path": str(root / "settings.toml"),
        "capabilities_path": str(config_path("capabilities.toml")), "presets": tuple(START if name == "x0@a" else None for name in case.NAMES),
        "mount": "on_wall", "fixed_surfaces": {name: "scheme-material" for name in case.NAMES if name != "x0@a"}, "max_steps": 1, "physics_identity": HANDED,
        "allowed_targets": {"x0@a": ("glass_wool_48k", "none")}, "ranges": {"x0@a": {"glass_wool_48k": ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.08))}}}
    write_json_atomic(staging / "start-request.json", StartRequest.model_validate(fields | changes))
    return staging


def real_run(base: Path) -> str:
    """真的跑一場，檔案都留在 ``base``：回傳各次求解的參數與兩次的離開碼。

    第三次求解之後放停止記號，計算行程在下一次求值之前停；接著從快取把模型拿回來跑完。接續那一段不准重切網格。
    """
    from aosr.gradient import cli, direct_start, worker
    from aosr.gradient.direct_cache import ManagedRoot

    root, cache = base / "root", base / "cache"
    cache.mkdir(parents=True)
    staging = staged(root, case.scheme_document(bare=True), model_cache=str(cache), may_clean_cache=True)
    points: list[tuple[bool, list[float]]] = []
    solve = direct_start.DirectChainObjective._solve

    def counted(self: direct_start.DirectChainObjective, theta: NDArray[np.float64], *, need: bool) -> object:
        points.append((need, theta.tolist()))
        if len(points) == 3:
            (folder,) = (path for path in root.iterdir() if path.is_dir())
            cli._write_stop_marker(folder / "stop")
        return solve(self, theta, need=need)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_start.DirectChainObjective, "_solve", counted)
        first = worker.run_worker(staging, "start")
        (folder,) = (path for path in root.iterdir() if path.is_dir())
        shutil.copytree(folder, base / "stopped")
        (folder / "stop").unlink()
        patch.setattr(direct_start, "_build", lambda plan: pytest.fail("接續時快取裡明明有，卻重切了網格"))
        second = worker.run_worker(folder, "resume", cache=ManagedRoot(cache, may_clean=True))
    return json.dumps({"base": str(base), "points": points, "codes": (first, second)})


if __name__ == "__main__":
    with coarse_rooms():
        text = real_run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(text, encoding="utf-8")
