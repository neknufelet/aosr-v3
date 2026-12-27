"""梯度搜尋資料夾的文字報告：直接求解的，與舊流程留下的（#2208 M1）。只讀，不求值、不寫檔。

骨架，待波 2 C2 補上兩份正式 04 的六類對照。舊流程的只印它自己紀錄裡寫的選擇與分數；完整的舊報告（:mod:`aosr.gradient.report`）
要載入舊替身那一套，新的命令列不接。
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Final

from aosr.gradient.folder_files import ENDPOINT_FILE, LEDGER_FILE, PROJECT_FILE, RESULT_FILE, TEMPLATES_FILE, ReadOnlyFolder, folder_standing
from aosr.gradient.legacy_documents import read_legacy_endpoint, read_legacy_project, read_legacy_result
from aosr.gradient.result_documents import (
    Components, GradientResult, file_sha256, read_direct_endpoint, read_direct_project, read_result,
)

_CATEGORIES: Final = (
    ("音色平衡", "timbre_cost"), ("聆聽區穩定性", "listening_cost"), ("反射與回聲", "reflections_cost"), ("殘響", "reverberation_cost"),
    ("聲道匹配", "matching_cost"), ("低頻響應", "low_frequency_cost"))
NOT_FINISHED: Final = "還沒有選定結果（搜尋沒跑完）"
NO_ENDPOINT: Final = "終點還沒做"


def report_text(folder: Path) -> str:
    """人看的一頁；認不出、混在一起的資料夾照講原因，不猜。"""
    standing = folder_standing(folder)
    if standing == "legacy":
        return _lines(_legacy(folder))
    if standing == "missing":
        raise FileNotFoundError(f"找不到這一次的紀錄：{folder / PROJECT_FILE}")
    if standing != "direct":
        raise ReadOnlyFolder(standing)
    return _lines(_direct(folder))


def _lines(found: Iterable[str]) -> str:
    return "\n".join(found) + "\n"


def _number(value: float | None) -> str:
    return "沒有" if value is None else f"{value:.12g}"


def _surface(name: str, preset: str | None, thickness_m: float | None, cavity_m: float | None, extras: dict[str, float] | None) -> str:
    if preset is None:
        return f"  {name}：保留原牆"
    size = "" if thickness_m is None else f"，厚 {thickness_m * 1000:g} mm"
    gap = "" if cavity_m is None else f"，空腔 {cavity_m * 1000:g} mm"
    more = "" if not extras else "，" + "、".join(f"{key} {value:g}" for key, value in extras.items())
    return f"  {name}：{preset}{size}{gap}{more}"


def _direct(folder: Path) -> list[str]:
    project = read_direct_project(folder)
    lines = [f"搜尋 {project.gradient_id}（直接求解）", f"開始 {project.started_at}，用途 {project.purpose}"]
    if not (folder / RESULT_FILE).is_file():
        return [*lines, NOT_FINISHED]
    result = read_result(folder)
    if stale := _stale(folder, result):
        return [*lines, stale]
    lines += [f"搜尋總分 {_number(result.value)}，停在：{result.stop_reason}", *_scores(result.components),
              f"最大殘差 {_number(result.max_residual)}，最多修正 {result.max_refinement_steps} 步", "選定的配置："]
    lines += [_surface(item.surface_id, item.fixed_material_id or item.preset_id, item.thickness_m, item.cavity_m, item.extras)
              for item in result.surfaces]
    if not (folder / ENDPOINT_FILE).is_file():
        return [*lines, NO_ENDPOINT]
    record = read_direct_endpoint(folder)
    if record.result_sha256 != file_sha256(folder / RESULT_FILE):
        return [*lines, "終點算的是另一份結果，已經過期"]
    return [*lines, f"終點 {record.finished_at}：選定規格的正式 04 在 {record.chosen.report_file}，原牆的在 {record.original.report_file}"]


def _stale(folder: Path, result: GradientResult) -> str | None:
    """結果檔跟兩本帳對不上就不印分數。"""
    books = ((LEDGER_FILE, result.ledger_sha256), (TEMPLATES_FILE, result.template_ledger_sha256))
    changed = [name for name, digest in books if file_sha256(folder / name) != digest]
    return f"選定結果跟帳本對不上（{'、'.join(changed)} 改過），不印分數" if changed else None


def _scores(components: Components) -> list[str]:
    return [f"  {label} {_number(getattr(components, name))}" for label, name in _CATEGORIES]


def _legacy(folder: Path) -> list[str]:
    project = read_legacy_project(folder)
    lines = [f"搜尋 {project.gradient_id}（舊流程，只能看）", f"開始 {project.started_at}，用途 {project.purpose}"]
    if not (folder / RESULT_FILE).is_file():
        return [*lines, NOT_FINISHED]
    result = read_legacy_result(folder)
    lines += [f"搜尋總分 {_number(result.value)}，停在：{result.stop_reason}", "選定的配置："]
    lines += [_surface(item.surface_id, item.preset_id, item.thickness_m, item.cavity_m, None) for item in result.surfaces]
    if not (folder / ENDPOINT_FILE).is_file():
        return [*lines, NO_ENDPOINT]
    return [*lines, f"終點 {read_legacy_endpoint(folder).finished_at}：當時匯出的方案還在，可以另外算 04"]
