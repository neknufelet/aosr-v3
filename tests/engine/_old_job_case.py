"""K3 考卷共用（#2208）：手寫的舊替身流程工作、整個資料夾的前後快照、寫檔攔截。

資料全部自己編，直接寫檔，不經產品的寫入端（產品不再寫舊版）。快照記遞迴名冊、每個檔的位元組、空目錄、修改時間與權限；
攔截另外抓「建了又刪」：同一個行程裡任何對保護範圍的寫、建、刪、改名、改時間都記下來。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final

Record = dict[str, object]
OLD_TEXT: Final = "舊流程停下，請重新開始"
GRADIENT_ID: Final = "f" * 32
TAIL: Final = '{"step": 3, "phase": "desc'  # 斷電留下、沒寫完的一列


def compact(document: object) -> str:
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"))


def old_project(scheme_path: Path, surrogate: Path, **changes: object) -> Record:
    """``project.json`` v1（2026-12 前舊流程寫的那幾格）。"""
    return {"format_version": "aosr.material_gradient_project.v1", "gradient_id": GRADIENT_ID, "scheme_path": str(scheme_path),
            "scheme_sha256": hashlib.sha256(scheme_path.read_bytes()).hexdigest() if scheme_path.is_file() else "a" * 64,
            "surrogate_path": str(surrogate), "surrogate_manifest_sha256": "b" * 64, "receipt_path": str(surrogate) + ".receipt",
            "receipt_sha256": "c" * 64, "presets": ["glass_wool_48k_50mm_gap50"] * 6, "purpose": "dedicated_two_channel_listening_room",
            "settings_path": "settings.toml", "settings_fingerprint": "7" * 64, "template_settings_fingerprint": "8" * 64,
            "capabilities_path": "capabilities.toml", "physics_identity": "physics-x", "mesh_hash": "mesh-x", "source_points": {"L": ["0x0.0p+0"] * 3},
            "receiver_points": {"main": ["0x1.0p+0"] * 3}, "engine_commit": "test", "started_at": "2026-01-01T00:00:00+00:00",
            "objective_settings_fingerprint": "d" * 64} | changes


def old_header(version: str, **changes: object) -> Record:
    return {"ledger_version": version, "input_hash": "input-x", "mesh_hash": "mesh-x", "physics_identity": "physics-x",
            "settings_fingerprint": "7" * 64, "objective_fingerprint": "d" * 64} | changes


def old_row(step: int, value: float, **changes: object) -> Record:
    return {"step": step, "phase": "descent", "theta_hex": ["0x1.0p-1"], "value": value, "gradient_norm": 0.5, "stop_reason": None} | changes


def book(header: Record, *rows: Record, tail: str = "") -> bytes:
    return ("".join(compact(line) + "\n" for line in (header, *rows)) + tail).encode("utf-8")


def old_result(ledger: bytes, templates: bytes, version: str = "aosr.material_gradient_result.v9", **changes: object) -> Record:
    return {"format_version": version, "gradient_id": GRADIENT_ID,
            "surfaces": [{"surface_id": "floor", "preset_id": "glass_wool_48k_50mm_gap50", "thickness_m": 0.05, "cavity_m": 0.05,
                          "material_digest": "e" * 64}],
            "variable_names": ["floor.thickness"], "theta_hex": ["0x1.0p-1"], "value": 12.5, "stop_reason": "走滿步數",
            "ledger_sha256": hashlib.sha256(ledger).hexdigest(), "template_ledger_sha256": hashlib.sha256(templates).hexdigest()} | changes


def old_endpoint(exported: bytes, result: bytes, version: str = "aosr.material_gradient_endpoint.v6", **changes: object) -> Record:
    return {"format_version": version, "gradient_id": GRADIENT_ID, "result_sha256": hashlib.sha256(result).hexdigest(),
            "exported_scheme": "scheme-endpoint.json", "exported_scheme_sha256": hashlib.sha256(exported).hexdigest(),
            "finished_at": "2026-01-01T01:00:00+00:00"} | changes


def old_plan(**changes: object) -> Record:
    return {"surfaces": ["floor", "ceiling"], "modes": ["search", "fixed"], "presets": ["glass_wool_48k_50mm_gap50", None],
            "fixed_surfaces": {"ceiling": "scheme-material"}, "max_depths": {}, "family": "glass_wool_48k", "max_steps": 5,
            "request": {"family": None, "mount": "on_wall", "device": "cpu", "max_steps": 5, "frequency_batch": None, "max_depths": {}}} | changes


def old_job(job_id: str, scheme_id: str, surrogate: Path, *, created_at: float = 1_790_000_000.0, kinds: tuple[str, ...] = ("start",),
            **changes: object) -> Record:
    """``job.json`` v1；``kinds`` 是走過的每一步。"""
    steps = [{"kind": kind, "unit": f"aosr-gradient-{job_id}-{index}", "launched_at": created_at + index, "argv": ["old"],
              "stop_requested": False} for index, kind in enumerate(kinds)]
    return {"schema_version": "aosr.gui.gradient_job.v1", "job_id": job_id, "scheme_id": scheme_id, "created_at": created_at,
            "plan": old_plan(), "surrogate": str(surrogate), "steps": steps} | changes


def direct_job(job_id: str, scheme_id: str, *, kinds: tuple[str, ...] = ("start",), **changes: object) -> Record:
    """``job.json`` v2：直解的工作，分派指紋照產品的算法綁好。"""
    from aosr.gui.gradient_plan import DirectPlan
    from aosr.gui.gradient_records import DIRECT_JOB_VERSION, dispatch_fingerprint

    request: Record = {"family": None, "mount": "on_wall", "device": "cpu", "max_steps": 5, "max_depths": {}}
    plan = DirectPlan.model_validate_json(compact(old_plan(request=request)))
    dispatch = dispatch_fingerprint(input_version="v-a", scheme_id=scheme_id, plan=plan, batch=None, start_from=None)
    old = {name: value for name, value in old_job(job_id, scheme_id, Path("gone"), kinds=kinds).items() if name != "surrogate"}
    return old | {"schema_version": DIRECT_JOB_VERSION, "plan": plan.model_dump(mode="json"), "input_version": "v-a", "dispatch": dispatch} | changes


def write_direct_job(data_dir: Path, job_id: str, scheme_id: str, *, kinds: tuple[str, ...] = ("start",),
                     codes: tuple[int | None, ...] = (0,)) -> Path:
    """一份直解工作：外殼同 :func:`write_job`，搜尋資料夾只有認得出是直解的專案檔；回搜尋資料夾。"""
    directory = write_job(data_dir, job_id, scheme_id, kinds=kinds, codes=codes)
    (directory / "root" / "empty").rmdir()
    (directory / "job.json").write_text(compact(direct_job(job_id, scheme_id, kinds=kinds)), encoding="utf-8")
    folder = directory / "root" / GRADIENT_ID
    folder.mkdir()
    (folder / "project.json").write_text(compact({"format_version": "aosr.material_gradient_project.v2", "solver": "direct"}), encoding="utf-8")
    return folder


def turn_old(folder: Path) -> None:
    """別的行程把這個搜尋資料夾換成舊流程的（考「拿到鎖之後要再判一次」）。"""
    (folder / "project.json").write_text(compact({"format_version": "aosr.material_gradient_project.v1"}), encoding="utf-8")


def write_job(data_dir: Path, job_id: str, scheme_id: str, *, surrogate: Path | None = None, kinds: tuple[str, ...] = ("start",),
              codes: tuple[int | None, ...] = (0,), job: Mapping[str, object] | None = None) -> Path:
    """一份舊工作的外殼：``job.json``、開跑快照、每一步的輸出與離開碼；回工作資料夾。替身預設已經不在。"""
    directory = data_dir / "gradient" / job_id
    (directory / "root").mkdir(parents=True)
    (directory / "steps").mkdir()
    (directory / "root" / "empty").mkdir()  # 空目錄也要原樣留著
    for name, source in (("scheme.json", "schemes"), ("design.json", "designs")):
        (directory / name).write_bytes((data_dir / source / f"{scheme_id}.json").read_bytes())
    record = old_job(job_id, scheme_id, surrogate or data_dir / "surrogates" / "gone.npz", kinds=kinds) | dict(job or {})
    (directory / "job.json").write_text(compact(record), encoding="utf-8")
    for index, code in enumerate(codes):
        (directory / "steps" / f"{index}.log").write_text("舊的輸出\n", encoding="utf-8")
        if code is not None:
            (directory / "steps" / f"{index}.exit.json").write_text(
                compact({"exit_code": code, "error": None, "finished_at": 1_790_000_100.0}), encoding="utf-8")
    return directory


def write_search(directory: Path, *, project: bool = True, result: bool = True, exported: bytes | None = None, tail: str = "") -> Path:
    """工作底下的搜尋資料夾：專案、兩本帳、選定結果，給了 ``exported`` 再加終點；回搜尋資料夾。"""
    folder = directory / "root" / GRADIENT_ID
    folder.mkdir()
    ledger = book(old_header("aosr.material_gradient_ledger.v7"), old_row(0, 15.0), old_row(1, 13.0), old_row(2, 12.5), tail=tail)
    templates = book(old_header("aosr.material_gradient_templates.v4", base_ledger_sha256=hashlib.sha256(ledger).hexdigest()))
    if project:
        surrogate = Path(json.loads((directory / "job.json").read_bytes())["surrogate"])
        (folder / "project.json").write_text(compact(old_project(directory / "scheme.json", surrogate)), encoding="utf-8")
    (folder / "ledger.jsonl").write_bytes(ledger)
    (folder / "templates.jsonl").write_bytes(templates)
    if result:
        (folder / "result.json").write_text(compact(old_result(ledger, templates)), encoding="utf-8")
    if exported is not None:
        (folder / "scheme-endpoint.json").write_bytes(exported)
        (folder / "endpoint.json").write_text(compact(old_endpoint(exported, (folder / "result.json").read_bytes())), encoding="utf-8")
    return folder


Snapshot = dict[str, tuple[str, int, int, bytes]]


def snapshot(root: Path) -> Snapshot:
    """遞迴名冊：每一個檔與目錄（含空的、含它自己）的種類、權限、修改時間（奈秒）、內容。"""
    found: Snapshot = {}
    for path in (root, *sorted(root.rglob("*"))):
        stat = path.lstat()
        kind = "dir" if path.is_dir() else "file"
        found[str(path.relative_to(root))] = (kind, stat.st_mode, stat.st_mtime_ns, b"" if kind == "dir" else path.read_bytes())
    return found


_guarded: list[tuple[Path, list[str]]] = []
_installed = False
_PATH_EVENTS: Final[Mapping[str, tuple[int, ...]]] = {
    "os.mkdir": (0,), "os.rmdir": (0,), "os.remove": (0,), "os.rename": (0, 1), "os.link": (1,), "os.symlink": (1,), "os.truncate": (0,),
    "os.chmod": (0,), "os.utime": (0,), "shutil.rmtree": (0,), "shutil.move": (0, 1), "shutil.copyfile": (1,)}
_WRITING: Final = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _watch(event: str, args: tuple[object, ...]) -> None:
    if not _guarded:
        return
    if event == "open":
        path, mode, flags = args
        written = (isinstance(flags, int) and bool(flags & _WRITING)) or (isinstance(mode, str) and any(sign in mode for sign in "wax+"))
        touched: tuple[object, ...] = (path,) if written else ()
    elif event == "os.mkdir" and isinstance(args[0], (str, os.PathLike)) and Path(args[0]).is_dir():
        touched = ()  # 對已經在的目錄叫 mkdir（exist_ok）什麼都不會建
    else:
        touched = tuple(args[index] for index in _PATH_EVENTS.get(event, ()))
    for item in touched:
        if not isinstance(item, (str, bytes, os.PathLike)):
            continue
        where = str(Path(os.fsdecode(item)).resolve())
        for root, seen in _guarded:
            if where == str(root) or where.startswith(str(root) + os.sep):
                seen.append(f"{event} {where}")


@contextmanager
def nothing_written(*roots: Path) -> Iterator[None]:
    """這一段裡 ``roots`` 一個位元都不准動：前後快照要一樣，中間也不准有任何寫入動作（建了又刪照樣抓得到）。"""
    global _installed
    if not _installed:
        sys.addaudithook(_watch)
        _installed = True
    seen: list[str] = []
    before = [snapshot(root) for root in roots]
    entries = [(root.resolve(), seen) for root in roots]
    _guarded.extend(entries)
    try:
        yield
    finally:
        for entry in entries:
            _guarded.remove(entry)
    assert seen == [], seen
    assert [snapshot(root) for root in roots] == before


@contextmanager
def read_only(root: Path) -> Iterator[None]:
    """把整個資料夾的寫入權限拿掉（給子行程考卷：真的去寫就會失敗），離開時照原樣還回去。"""
    paths = [root, *root.rglob("*")]
    modes = {path: path.stat().st_mode for path in paths}
    for path in reversed(paths):
        path.chmod(modes[path] & ~0o222)
    try:
        yield
    finally:
        for path in paths:
            path.chmod(modes[path])
