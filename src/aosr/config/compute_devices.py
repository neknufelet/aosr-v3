"""各段計算用什麼跑的規定（``compute_devices.toml``）與開跑時的比對（老闆 12-04）。

**為什麼要有這一支。** 好幾次事後才發現某一段其實在處理器上跑、甚至只用一核（建替身默默退回處理器、
算這間房整條頻率軸一核一個一個算）。老闆定的規矩：先寫下每一段**應該**用什麼跑，開跑時量**實際**用什麼，
不一樣就丟錯停下——不是退回、不是提醒；改用什麼跑就是改規定，改這一份表。

**怎麼用。** 掌管那一段的程式在後端真的建好之後（顯卡分解器建好、處理器的工人與緒數設好），把它**實際是什麼**
交給 :func:`checked_compute`；它回一行給進度與紀錄的白話（「實際：顯卡 1 張」），不合就丟
:class:`ComputeSpecMismatch`。開好幾支子行程的那一段由開子行程的父行程報一次合計，子行程不報。

路徑可交（考卷用）；不交就是正式檔 ``config_path("compute_devices.toml")``。
"""
from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.paths import config_path
from aosr.runtime import thread_count

Device = Literal["cpu", "gpu"]
DEVICE_WORDS: dict[str, str] = {"gpu": "顯卡", "cpu": "處理器"}
# 顯卡預設一張卡一次一個工作；規定表某一段寫了 gpu_processes 才准同時那麼多支（改它＝改規定，老闆 12-05 准第一階段兩支）。
GPU_PROCESSES = 1
# 處理器一般至少要兩核；老闆 12-10 准反射段照實登記單緒。
MIN_CPU_CORES = 2


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Machine(_Frozen):
    max_cpu_cores: int = Field(strict=True, ge=MIN_CPU_CORES)
    default_cpu_cores: int = Field(strict=True, ge=MIN_CPU_CORES)

    @model_validator(mode="after")
    def _default_within_max(self) -> Machine:
        if self.default_cpu_cores > self.max_cpu_cores:
            raise ValueError("default_cpu_cores 不能比 max_cpu_cores 多")
        return self


class StageSpec(_Frozen):
    key: str = Field(min_length=1)
    name: str = Field(min_length=1)
    device: Device
    cpu_cores: int | None = Field(default=None, strict=True)
    downgrade_cpu_cores: int | None = Field(default=None, strict=True)
    gpu_processes: int | None = Field(default=None, strict=True, ge=1)
    single_core_reason: str | None = None
    cpu_processes_from: Literal["search.max_workers"] | None = None

    @model_validator(mode="after")
    def _cores_match_device(self) -> StageSpec:
        if self.device == "cpu" and (self.cpu_cores is None or self.downgrade_cpu_cores is not None):
            raise ValueError(f"{self.key}：用處理器的段要寫 cpu_cores、不寫 downgrade_cpu_cores")
        if self.device == "gpu" and self.cpu_cores is not None:
            raise ValueError(f"{self.key}：用顯卡的段不寫 cpu_cores（退回處理器的核數寫 downgrade_cpu_cores）")
        if self.device == "cpu" and self.gpu_processes is not None:
            raise ValueError(f"{self.key}：用處理器的段不寫 gpu_processes")
        if self.single_core_reason is not None:
            if not self.single_core_reason.strip():
                raise ValueError(f"{self.key}：單核理由不得空白")
            if self.device != "cpu" or self.cpu_cores != 1:
                raise ValueError(f"{self.key}：寫了單核理由，device 必須是 cpu，cpu_cores 必須是 1")
        if self.cpu_processes_from is not None and self.single_core_reason is None:
            raise ValueError(f"{self.key}：由搜尋設定決定行程數，每支須登記單核理由")
        return self

    @property
    def card_processes(self) -> int:
        """同時准幾支行程上卡：寫了 gpu_processes 就是它，沒寫是 :data:`GPU_PROCESSES`。"""
        return GPU_PROCESSES if self.gpu_processes is None else self.gpu_processes


class ComputeDevices(_Frozen):
    machine: Machine
    stage: tuple[StageSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _checked(self) -> ComputeDevices:
        keys = [item.key for item in self.stage]
        if len(set(keys)) != len(keys):
            raise ValueError("同一段寫了兩次")
        for item in self.stage:
            if item.single_core_reason is not None:
                continue
            for cores in (item.cpu_cores, item.downgrade_cpu_cores):
                if cores is not None and not MIN_CPU_CORES <= cores <= self.machine.max_cpu_cores:
                    raise ValueError(f"{item.key}：處理器核數 {cores} 要在 {MIN_CPU_CORES} 到 "
                                     f"{self.machine.max_cpu_cores} 之間（不准單核）")
        return self

    def spec(self, key: str) -> StageSpec:
        for item in self.stage:
            if item.key == key:
                return item
        raise ComputeSpecMismatch(f"規定表裡沒有「{key}」這一段：先在 compute_devices.toml 寫下它該用什麼跑")


class ComputeSpecMismatch(RuntimeError):
    """實際用的跟規定不一樣；訊息是給人看的白話，照實寫規定是什麼、量到的是什麼。"""


@dataclass(frozen=True)
class ActualCompute:
    """這一段實際是什麼：量到的，不是要求的。

    ``processes``：同時在跑的行程數（顯卡那一側是同時在卡上的行程數）；``threads_per_process``：每支行程處理器
    那一側用幾緒；``chosen_cpu``：人明確選了退回處理器（進階設定或命令列指定），不是程式自己換的。
    """

    device: Device
    processes: int
    threads_per_process: int
    chosen_cpu: bool = False

    def __post_init__(self) -> None:
        for name in ("processes", "threads_per_process"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} 必須是正整數")

    @property
    def cpu_cores(self) -> int:
        return self.processes * self.threads_per_process


def load_compute_devices(path: str | Path | None = None) -> ComputeDevices:
    """讀整份；缺欄或寫壞就報錯。"""
    with Path(config_path("compute_devices.toml") if path is None else path).open("rb") as handle:
        return ComputeDevices.model_validate(tomllib.load(handle))


def actual_line(actual: ActualCompute) -> str:
    """給進度列與結果紀錄的一行白話。"""
    if actual.device == "gpu":
        return f"實際：顯卡 {actual.processes} 張" if actual.processes == 1 else \
            f"實際：顯卡，同時 {actual.processes} 個工作"
    chosen = "；人選了退回處理器" if actual.chosen_cpu else ""
    return f"實際：處理器 {actual.cpu_cores} 核（{actual.processes} 行程 × {actual.threads_per_process} 緒{chosen}）"


def checked_compute(stage: str, actual: ActualCompute, *, path: str | Path | None = None,
                    max_workers: int | None = None) -> str:
    """拿實際跟規定比；合就回 :func:`actual_line` 那一行，不合丟 :class:`ComputeSpecMismatch`。

    規則：規定顯卡 → 實際顯卡、同時不超過那一段的 gpu_processes（沒寫是 1）；或人明確選了退回處理器、規定表准退（寫了 downgrade_cpu_cores），
    而且處理器核數在 2 到上限之間。規定處理器 → 實際處理器、核數在 2 到上限之間。
    寫了單核理由的段須為單緒；搜尋登記了行程數來源時，同時行程數須在搜尋設定、規定表與機器可用核數的上限內。
    """
    table = load_compute_devices(path)
    spec = table.spec(stage)
    limit = table.machine.max_cpu_cores
    head = f"「{spec.name}」規定用{DEVICE_WORDS[spec.device]}"
    if actual.device == "gpu":
        if spec.device != "gpu":
            raise ComputeSpecMismatch(f"{head}，實際卻在顯卡上跑；要改用顯卡得先改規定表")
        if actual.processes > spec.card_processes:
            allowed = "一張卡一次只准一個工作" if spec.card_processes == 1 else f"一張卡同時最多 {spec.card_processes} 個工作"
            raise ComputeSpecMismatch(f"{head}，{allowed}，實際同時開了 {actual.processes} 個")
        return actual_line(actual)
    if spec.device == "gpu":
        if not actual.chosen_cpu:
            raise ComputeSpecMismatch(f"{head}，實際卻在處理器上跑（沒有人選退回處理器）；顯卡用不了就停下，不自己換")
        if spec.downgrade_cpu_cores is None:
            raise ComputeSpecMismatch(f"{head}，規定表沒准這一段退回處理器；要退得先改規定表")
    if spec.single_core_reason is not None:
        if spec.cpu_processes_from == "search.max_workers":
            if max_workers is None or max_workers < 1:
                raise ComputeSpecMismatch(f"{head}，核對搜尋排版要給正數的 search.max_workers")
            max_processes = min(max_workers, limit, allowed_cpu_cores())
            if actual.processes > max_processes or actual.threads_per_process != 1:
                raise ComputeSpecMismatch(f"{head}，最多 {max_processes} 行程 × 1 緒，"
                                          f"實際是 {actual.processes} 行程 × {actual.threads_per_process} 緒")
        elif actual.processes != 1 or actual.threads_per_process != 1:
            raise ComputeSpecMismatch(f"{head} 1 行程 × 1 緒，"
                                      f"實際是 {actual.processes} 行程 × {actual.threads_per_process} 緒")
        return actual_line(actual)
    cores = actual.cpu_cores
    if not MIN_CPU_CORES <= cores <= limit:
        raise ComputeSpecMismatch(f"{head}，處理器要用 {MIN_CPU_CORES} 到 {limit} 核，實際是 {cores} 核"
                                  f"（{actual.processes} 行程 × {actual.threads_per_process} 緒）；不准單核")
    return actual_line(actual)


def checked_reflections(entry: Literal["room_run", "search"], *, env: Mapping[str, str] | None = None,
                        processes: int = 1, max_workers: int | None = None) -> tuple[str, ...]:
    """核對鏡像法與 ART。手動算房且環境未設緒數時略過；子行程環境必須明寫。"""
    try:
        threads = thread_count(env=env)
    except ValueError as exc:
        raise ComputeSpecMismatch(f"反射計算：{exc}") from exc
    if threads is None:
        if entry == "room_run" and env is None:
            return ()
        raise ComputeSpecMismatch("反射計算：子行程沒有緒數設定")
    actual = ActualCompute("cpu", processes, threads)
    stages = (f"ism_{entry}", f"art_{entry}")
    return tuple(f"{stage} {checked_compute(stage, actual, max_workers=max_workers)}" for stage in stages)


def allowed_cpu_cores() -> int:
    """這個行程准用的邏輯核數（Linux 的處理器親和性；查不到就用整台的邏輯核數，再不行回 1）：開的核不准比准用的多。

    住這裡、不住 ``aosr.runtime``：runtime 在物理身分與模態身分的程式範圍裡，多一個函式身分雜湊就變、舊結果全被當成不同物理。
    """
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0)) or 1
        except OSError:
            pass
    return os.cpu_count() or 1


def stage_gpu_processes(stage: str, *, path: str | Path | None = None) -> int:
    """這一段用顯卡時同時准幾支行程上卡（規定表的 gpu_processes，沒寫是 1）；規定用處理器的段丟錯。"""
    spec = load_compute_devices(path).spec(stage)
    if spec.device != "gpu":
        raise ComputeSpecMismatch(f"「{spec.name}」規定用處理器，沒有顯卡同時幾支這一格")
    return spec.card_processes


def stage_cpu_cores(stage: str, *, path: str | Path | None = None) -> int:
    """這一段用處理器時該開幾核（規定處理器的 cpu_cores，或准退回的 downgrade_cpu_cores）；不准退回就丟錯。"""
    spec = load_compute_devices(path).spec(stage)
    cores = spec.cpu_cores if spec.device == "cpu" else spec.downgrade_cpu_cores
    if cores is None:
        raise ComputeSpecMismatch(f"「{spec.name}」規定用顯卡，規定表沒准它退回處理器")
    return cores
