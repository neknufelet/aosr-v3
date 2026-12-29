"""顯卡搜尋開始前，以同一個起點比 CPU 雙精度並保存原始值。

這支只給還走替身的舊搜尋用；直解的六項前檢在 :mod:`aosr.gradient.direct_start`。專案、問題、設定指紋與寫檔那一支都由
總控交進來，這裡只宣告要用到的欄位，不回頭拿總控（#2208 B3）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol, Self

import jax
import jax.numpy as jnp

from aosr import runtime
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.folder_files import PROJECT_FILE
from aosr.gradient.gpu import (
    LegacyPrecisionComparison, PrecisionComparison, PrecisionReading, precision_comparison, require_precision, six_category_precision_comparison,
)
from aosr.gradient.material_gradient import StopCheck, baseline_theta, check_stop, depth_limits, descent_start, design_bounds
from aosr.gradient.surface_design import SurfaceDesign
from aosr.scoring.gradient_objective_settings import gradient_objective_settings


class StartHeader(Protocol):
    """帳本標頭裡起點要用的那一格：每一片每一種材料的可調範圍。"""

    @property
    def ranges(self) -> Mapping[str, Mapping[str, ZoneRange]]: ...


class StartProblem(Protocol):
    """重建好的一次搜尋裡，前檢要用到的那幾格。"""

    @property
    def designs(self) -> tuple[SurfaceDesign, ...]: ...
    @property
    def objective(self) -> Callable[[jax.Array], tuple[jax.Array, object]]: ...
    @property
    def header(self) -> StartHeader: ...


class StartProject(Protocol):
    """``project.json`` 裡前檢要用到的那幾格，與它自己的存讀方法。"""

    @property
    def device(self) -> str: ...
    @property
    def purpose(self) -> str: ...
    @property
    def objective_settings_fingerprint(self) -> str | None: ...
    @property
    def precision_check(self) -> PrecisionComparison | LegacyPrecisionComparison | None: ...
    def model_copy(self, *, update: Mapping[str, object]) -> Self: ...
    def model_dump(self, *, mode: Literal["json", "python"]) -> dict[str, object]: ...
    def model_dump_json(self) -> str: ...


type ProjectWriter[P: StartProject] = Callable[[Path, P], None]


def _write_project(path: Path, project: StartProject) -> None:
    """沒交寫檔那一支時用的：同資料夾暫存寫完、落盤後換名，位元組跟總控那一支相同。"""
    descriptor, name = tempfile.mkstemp(prefix=f".{path.stem}-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(project.model_dump(mode="json"), ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def six_settings_fingerprint(purpose: str) -> str:
    """這個用途現在的六類搜尋目標設定指紋；總控沒交時才自己從登記簿讀。"""
    return gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), purpose).fingerprint


def _start_theta(problem: StartProblem) -> tuple[float, ...]:
    """下降真正的起點（同 ``run._pre_loop``：有可調範圍的面照標頭記的範圍投影，#1199）。"""
    from aosr.gradient.fixed_surfaces import ranged_starts

    designs = problem.designs
    start = descent_start(baseline_theta(designs, ranged_starts(designs, problem.header.ranges)), design_bounds(designs),
                          depth_limits(designs))
    return tuple(float(x) for x in start)


def _uses_six_single(project: StartProject, problem: StartProblem, settings_fingerprint: str | None = None) -> bool:
    """依正式包裝辨識新鏈；六類指紋即使有把關記錄，也不能拿雙精度函式冒充顯卡鏈。"""
    from aosr.gradient.six_category_gpu import SixCategorySinglePrecisionObjective

    if isinstance(getattr(problem,'objective',None),SixCategorySinglePrecisionObjective):
        return True
    if project.objective_settings_fingerprint == (settings_fingerprint or six_settings_fingerprint(project.purpose)):
        raise ValueError('六類顯卡搜尋必須使用單精度包裝，不能靜默走雙精度')
    return False


def measure_start(project: StartProject, problem: StartProblem, *,
                  should_stop: StopCheck | None = None,
                  settings_fingerprint: str | None = None) -> PrecisionComparison | LegacyPrecisionComparison:
    """同 θ 比 J，另記 product 與六類；CPU 建樣板與求值都在獨立 CPU 行程。"""
    from aosr.gradient.six_category_chain import SixCategoryChainAux

    check_stop(should_stop)
    six_single = _uses_six_single(project, problem, settings_fingerprint)
    theta = _start_theta(problem)
    gpu_value, aux = problem.objective(jnp.asarray(theta, dtype=jnp.float64))
    check_stop(should_stop)
    if not six_single:
        cpu_value = cpu_reference(project, theta)
        check_stop(should_stop)
        return precision_comparison(cpu_double=cpu_value, gpu_single=float(gpu_value), theta=theta)
    if not isinstance(aux, SixCategoryChainAux):
        raise ValueError('六類單精度包裝必須回傳六類 aux')
    cpu = cpu_six_category_reference(project, theta)
    check_stop(should_stop)
    return six_category_precision_comparison(cpu_double=cpu.objective_total, gpu_single=float(gpu_value), theta=theta,
        cpu_product=cpu.product_total, gpu_product=float(aux.product_total), cpu_categories=cpu.categories,
        gpu_categories=tuple(float(x) for x in aux.categories[:6]))


def cpu_reference(project: StartProject, theta: Sequence[float]) -> float:
    """獨立 CPU 子行程：連建樣板與保留牆的預算都在 CPU，無須動裝置全域設定。"""
    return float.fromhex(_cpu_reference_output(project, theta))


def cpu_six_category_reference(project: StartProject, theta: Sequence[float]) -> PrecisionReading:
    """同次 CPU 雙精度求值取得 J、產品總分、六類原值。"""
    return PrecisionReading.model_validate_json(_cpu_reference_output(project, theta, six_category=True))


def _cpu_reference_output(project: StartProject, theta: Sequence[float], *, six_category: bool = False) -> str:
    env = runtime.child_process_env(threads=1)
    runtime.configure_jax(platforms="cpu", enable_x64=True, env=env)
    payload = project.model_dump_json() + "\n" + json.dumps([float(x).hex() for x in theta])
    if six_category:
        payload += '\nsix_category'
    result = subprocess.run([sys.executable, "-m", "aosr.gradient.gpu_reference"], input=payload,
                            capture_output=True, text=True, env=env, check=True)
    return result.stdout.strip()


def require_search_contract(project: StartProject) -> None:
    """舊 project.json 仍讀得出；舊 dB 契約不可拿來接續六類搜尋。"""
    if project.device == 'gpu' and isinstance(project.precision_check, LegacyPrecisionComparison):
        raise ValueError('舊顯卡精度契約是低頻 dB，六類搜尋只讀舊資料、不能接續；請重跑')


def ensure_start_precision[P: StartProject](folder: Path, project: P, problem: StartProblem, *,
                                            should_stop: StopCheck | None = None, settings_fingerprint: str | None = None,
                                            write: ProjectWriter[P] = _write_project) -> None:
    """在任何帳本寫入／搜尋前檢查；缺記錄或記錄的起點不同就重測，已有失敗記錄仍拒跑。

    ``settings_fingerprint`` 是這一場六類搜尋目標設定的指紋，``write`` 是把 ``project.json`` 寫回去的那一支。"""
    if project.device != "gpu":
        return
    check_stop(should_stop)
    if _uses_six_single(project, problem, settings_fingerprint):
        require_search_contract(project)
    comparison = project.precision_check
    if comparison is not None:
        require_precision(comparison)
    if comparison is None or comparison.theta_hex != tuple(value.hex() for value in _start_theta(problem)):
        if settings_fingerprint is not None:
            comparison = measure_start(project, problem, should_stop=should_stop, settings_fingerprint=settings_fingerprint)
        else:
            comparison = measure_start(project, problem) if should_stop is None else measure_start(project, problem, should_stop=should_stop)
        write(folder / PROJECT_FILE, project.model_copy(update={"precision_check": comparison}))
    require_precision(comparison)
