"""方案整包封存；每包有自己的清單，不改動舊的單筆封存。"""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from aosr.gui.jobs import JobManager, ResultMoveConflict
from aosr.gui.zone_design import UnfinishedSwapRefused, design_relative, own_records, places_relative, record_relatives, unfinished_words


NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,199}\Z")
IDENTITY = re.compile(r"[0-9a-f]{32}\Z")


def result_relatives(run_id: str) -> list[Path]:
    return [Path("results") / f"{run_id}.json", Path("runs") / f"{run_id}.json",
            Path("runs") / f"{run_id}.stderr", Path("runs") / run_id, Path("views") / f"{run_id}.json"]


def scheme_relatives(scheme_id: str) -> list[Path]:
    """方案自己的檔（計算結果之外）：方案、設計設定、分區位置、原方案是誰指的兩份紀錄。"""
    return [Path("schemes") / f"{scheme_id}.json", design_relative(scheme_id), places_relative(scheme_id), *record_relatives(scheme_id)]


class ArchivePackage(BaseModel):
    """持久清單；路徑只准是此方案與這些計算的原位置。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["aosr.gui_scheme_archive.v1"] = "aosr.gui_scheme_archive.v1"
    package_id: str
    scheme_id: str
    archived_at: datetime
    result_ids: list[str]
    artifact_ids: list[str]
    paths: list[str]
    # 舊包沒有這一格，視為已搬完；新包在第一個成員搬動前就記為未完成。
    # restoring：完整的包救回前先記這一格，救到一半被砍時，再按救回照沒搬完的包把剩下的搬回（第 1 組 2-12）。
    status: Literal["incomplete", "complete", "restoring"] = "complete"

    @model_validator(mode="after")
    def valid_members(self) -> ArchivePackage:
        if not NAME.fullmatch(self.scheme_id) or not IDENTITY.fullmatch(self.package_id):
            raise ValueError("刪掉方案的清單代號無效")
        if any(not IDENTITY.fullmatch(item) for item in self.artifact_ids + self.result_ids):
            raise ValueError("刪掉方案的清單結果代號無效")
        allowed = {str(path) for path in self.reserved_paths()}
        if not self.paths or not set(self.paths) <= allowed or len(self.paths) != len(set(self.paths)):
            raise ValueError("刪掉方案的清單檔案路徑無效")
        if not set(self.result_ids) <= set(self.artifact_ids):
            raise ValueError("刪掉方案的清單缺少結果成員")
        if self.archived_at.tzinfo is None:
            raise ValueError("刪掉方案的清單缺少時區")
        return self

    def reserved_paths(self) -> list[Path]:
        # 設計設定（#1083）、原方案是誰指的（#2260）跟著方案搬；舊包沒有這幾格，清單照樣是這一份的子集合、照驗得過。
        return [*scheme_relatives(self.scheme_id), *(path for run_id in self.artifact_ids for path in result_relatives(run_id))]

    def summary(self) -> dict[str, object]:
        return {**self.model_dump(mode="json"),
                "archived_text": self.archived_at.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                "result_count": len(self.result_ids), "restore_available": True,
                "status_text": {"incomplete": "刪掉沒做完，請助理檢查",
                                "restoring": "救回沒做完：再按一次「救回」會把剩下的救回來"}.get(self.status, "")}


class ArchivePlan(BaseModel):
    """唯讀成員計畫；預覽回覆與封存清單取同一份欄位。"""

    scheme_id: str
    result_ids: list[str]
    artifact_ids: list[str]
    paths: list[str]

    def summary(self) -> dict[str, object]:
        return {**self.model_dump(), "result_count": len(self.result_ids)}


def _scheme_id(path: Path, *, result: bool = False) -> str | None:
    """只讀成員身分；壞結果仍可由計算紀錄或重算快照認領。"""
    try:
        document: object = json.loads(path.read_text(encoding="utf-8"))
        if result and isinstance(document, dict):
            document = document.get("scheme")
        found = document.get("scheme_id") if isinstance(document, dict) else None
        return found if isinstance(found, str) else None
    except (ValueError, OSError):
        return None


def _present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


# 永久刪除刪到一半（刪除標記還在）：快照資料夾可能還在、裡面的檔已刪，清單與搬回都不准當完整包（主線審查第一步第 12 條）。
PACKAGE_DELETING_TEXT = "這一包永久刪除刪到一半，不能救回；可以再按永久刪除把它刪完，或請助理檢查"


def _package_files(folder: Path) -> list[Path]:
    """清單以外的實際檔案，包含快照底下的全部檔案與符號連結。"""
    return [path.relative_to(folder) for path in folder.rglob("*")
            if (path.is_file() or path.is_symlink()) and path != folder / "manifest.json"]


class SchemeArchive:
    def __init__(self, jobs: JobManager, searching: Callable[[str], bool] = lambda name: False) -> None:
        self.jobs = jobs
        self.searching = searching  # 這個名字底下有沒有還在算的擺位／房型搜尋（逐塊審主線第一步 #5 複查）
        self.data_dir = jobs.data_dir
        self.packages_dir = self.data_dir / "archive" / "packages"

    def _load(self, package_id: str) -> ArchivePackage:
        if not IDENTITY.fullmatch(package_id):
            raise FileNotFoundError("刪掉的方案找不到")
        manifest = self.packages_dir / package_id / "manifest.json"
        try:
            package = ArchivePackage.model_validate_json(manifest.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError("刪掉的方案找不到") from exc
        except OSError as exc:
            raise OSError("「救回刪掉的」清單讀不出，請助理檢查資料夾") from exc
        except ValueError as exc:
            raise ValueError("「救回刪掉的」清單讀不出，請助理檢查資料夾") from exc
        if package.package_id != package_id:
            raise ValueError("刪掉方案的清單與資料夾的代號不同，請助理檢查資料夾")
        return package

    def list_packages(self) -> list[dict[str, object]]:
        with self.jobs._lock:
            packages: list[ArchivePackage] = []
            damaged: list[dict[str, object]] = []
            for folder in self.packages_dir.glob("*"):
                if not folder.is_dir() or not (folder / "manifest.json").is_file():
                    continue
                try:
                    packages.append(self._load(folder.name))
                except (ValueError, OSError):
                    damaged.append({"package_id": folder.name, "scheme_id": "（方案名字讀不出）",
                                    "archived_text": "讀不出", "result_count": None,
                                    "status_text": "這一包清單讀不出，請助理檢查", "restore_available": False})
            return [item.summary() for item in sorted(packages, key=lambda item: item.archived_at, reverse=True)] + damaged

    def _members(self, name: str, result_ids: list[str]) -> set[str]:
        members = set(result_ids)
        for path in (self.data_dir / "results").glob("*.json"):
            if IDENTITY.fullmatch(path.stem) and _scheme_id(path, result=True) == name:
                members.add(path.stem)
        for path in (self.data_dir / "runs").glob("*.json"):
            try:
                state = self.jobs.read_state(path.stem)
            except (ValueError, OSError) as exc:
                raise ResultMoveConflict("計算紀錄讀不出，可能正在計算，不能刪掉；沒有搬動任何檔案") from exc
            if IDENTITY.fullmatch(path.stem) and state.get("scheme_id") == name:
                if state.get("status") == "running":
                    # 紀錄還寫著在算：先照查狀態的寫法結算一次（jobs.py::JobManager.get，整組都退出才收、
                    # 不碰別人的）；正常算完只是還沒結算的就此收好，結算完還在算才擋（#757 複查二）。
                    try:
                        state = self.jobs.get(path.stem)
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        raise ResultMoveConflict("計算紀錄讀不出，可能正在計算，不能刪掉；沒有搬動任何檔案") from exc
                    if state.get("status") == "running":
                        raise ResultMoveConflict(f"「{name}」正在計算，不能刪掉；沒有搬動任何檔案")
                members.add(path.stem)
        for folder in (self.data_dir / "runs").glob("*"):
            run_id = folder.name
            if (IDENTITY.fullmatch(run_id) and folder.is_dir()
                    and _scheme_id(self.data_dir / "results" / f"{run_id}.json", result=True) is None
                    and _scheme_id(folder / "scheme.json") == name):
                members.add(run_id)
        # 先比對是不是這個方案，再看收了沒；不呼叫 poll()：會順手收掉領頭（連別的方案的），
        # 領頭已退、子行程還在算的那一組就認不出來（jobs.py::JobManager._group_alive 靠沒收的領頭認組）。
        # 還沒收掉一律當可能在算；紀錄寫著在算的，上面已經結算過一次。
        for run_id, process in tuple(self.jobs.processes.items()):
            if (self.jobs.process_schemes.get(run_id) == name or run_id in members) and process.returncode is None:
                raise ResultMoveConflict(f"「{name}」正在計算，不能刪掉；沒有搬動任何檔案")
        if self.searching(name):
            raise ResultMoveConflict(f"「{name}」正在搜尋擺位或房型，不能刪掉；先停掉或等它跑完，沒有搬動任何檔案")
        return members

    def preview(self, name: str, result_ids: list[str]) -> ArchivePlan:
        """預覽與實際封存共用成員計畫，筆數只算真的存在的結果檔。呼叫端持鎖。"""
        if not NAME.fullmatch(name):
            raise ValueError("方案代號只收英數字、底線與連字號")
        members = self._members(name, result_ids)
        own_records(self.data_dir, name)  # 紀錄的位置是連結：不從外面搬進來，也不把方案單獨搬走
        relatives = [*scheme_relatives(name), *(path for run_id in sorted(members) for path in result_relatives(run_id))]
        present = [str(path) for path in relatives if _present(self.data_dir / path)]
        if not present:
            raise FileNotFoundError("方案設定檔與結果都找不到")
        results = sorted(run_id for run_id in members if (self.data_dir / "results" / f"{run_id}.json").is_file())
        return ArchivePlan(scheme_id=name, result_ids=results, artifact_ids=sorted(members), paths=present)

    def archive(self, name: str, result_ids: list[str]) -> ArchivePackage:
        with self.jobs._lock:
            # 還留著「換到一半」紀錄的方案不准封存：封存只搬三份檔、紀錄留著，重開時會照紀錄把被刪的方案寫回原位
            # （新乙第四輪第 2 條）。一個檔都不搬，回白話一句。
            words = unfinished_words(self.data_dir, name)
            if words is not None:
                raise UnfinishedSwapRefused(words)
            plan = self.preview(name, result_ids)
            package = ArchivePackage(package_id=uuid.uuid4().hex, scheme_id=name,
                                     archived_at=datetime.now(timezone.utc), status="incomplete",
                                     result_ids=plan.result_ids, artifact_ids=plan.artifact_ids, paths=plan.paths)
            return self._archive_files(package)

    def _write_manifest(self, folder: Path, package: ArchivePackage) -> None:
        """完整寫出再換清單，更新中斷仍保留前一份；暫存檔不放在成員包內。"""
        handle, name = tempfile.mkstemp(dir=self.packages_dir, suffix=".tmp")
        temporary = Path(name)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(package.model_dump_json())
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(folder / "manifest.json")
        finally:
            temporary.unlink(missing_ok=True)

    def _archive_files(self, package: ArchivePackage) -> ArchivePackage:
        folder = self.packages_dir / package.package_id
        self.packages_dir.mkdir(parents=True, exist_ok=True)
        try:
            folder.mkdir()
        except FileExistsError as exc:
            raise ResultMoveConflict("刪掉的方案代號已存在，沒有搬動任何檔案；請再試一次") from exc
        manifest = folder / "manifest.json"
        complete = package.model_copy(update={"status": "complete"})
        try:
            self._write_manifest(folder, package)
            self.jobs._move_files([(self.data_dir / path, folder / path) for path in package.paths],
                                  lambda: self._write_manifest(folder, complete))
        except OSError as exc:
            if not _package_files(folder) and not any(_present(folder / path) for path in package.paths):
                manifest.unlink(missing_ok=True)
            if not manifest.exists():
                raise OSError("刪掉失敗，檔案沒有搬動或已放回原處；請助理檢查資料夾") from exc
            raise
        return complete

    def _validate_contents(self, folder: Path, package: ArchivePackage, *, follow_links: bool = True) -> None:
        listed = [Path(path) for path in package.paths]
        snapshots = {Path("runs") / run_id for run_id in package.artifact_ids}
        for path in _package_files(folder):
            if not any(path == item or (item in snapshots and item in path.parents) for item in listed):
                raise ResultMoveConflict("包裡的檔案與刪掉方案的清單對不上，沒有搬動任何檔案；請助理檢查")
        for path in (folder / "results").glob("*.json"):
            if not follow_links and path.is_symlink():
                continue
            found = _scheme_id(path, result=True)
            if found is not None and found != package.scheme_id:
                raise ResultMoveConflict("結果的方案代號與刪掉方案的清單對不上，沒有搬動任何檔案；請助理檢查")

    def _finish_restore(self, folder: Path, package: ArchivePackage) -> None:
        if _package_files(folder) or any(_present(folder / path) for path in package.paths):
            raise ResultMoveConflict("包裡仍有成員檔與清單對不上，請助理檢查")
        (folder / "manifest.json").unlink()

    def deleting_marker(self, package_id: str) -> Path:
        """永久刪除這一包的刪除標記（刪第一個成員前建、刪完才清）：在就是刪到一半，只准再刪完。"""
        return self.data_dir / "archive" / "deleting" / package_id

    def restore(self, package_id: str) -> ArchivePackage:
        with self.jobs._lock:
            package = self._load(package_id)
            # 救回也不看紀錄：救回的方案重開時會被紀錄的位元組蓋掉，會丟資料（新乙第四輪第 2 條）。封存包與原位都不動。
            words = unfinished_words(self.data_dir, package.scheme_id)
            if words is not None:
                raise UnfinishedSwapRefused(words)
            folder = self.packages_dir / package.package_id
            own_records(self.data_dir, package.scheme_id)  # 不把紀錄搬到連出去的地方
            self._validate_contents(folder, package)
            present = [Path(path) for path in package.paths if _present(folder / path)]
            conflicts = package.reserved_paths() if package.status == "complete" else present
            if any(_present(self.data_dir / path) for path in conflicts):
                if package.status != "complete":
                    raise ResultMoveConflict("原位和包裡都有同一個檔，與刪掉方案的清單對不上，沒有搬動任何檔案；請助理檢查")
                if not any(_present(self.data_dir / path) for path in conflicts if path not in record_relatives(package.scheme_id)):
                    raise ResultMoveConflict(f"「{package.scheme_id}」已經不在，原位置卻還留著它「原本的房間」的紀錄，"
                                             "救回來會接錯；沒有搬動任何檔案，請助理檢查")
                raise ResultMoveConflict("原位置已有同名方案或同代號結果；請先把現在那份刪掉或改名，沒有搬動任何檔案")
            if package.status == "complete" and any(not _present(folder / path) for path in package.paths):
                raise FileNotFoundError("刪掉的方案缺少檔案，沒有搬動任何檔案；請助理檢查資料夾")
            if package.status == "complete" and _present(self.deleting_marker(package.package_id)):
                raise ResultMoveConflict(PACKAGE_DELETING_TEXT)
            # 沒搬完的包：每個成員至少要在一邊；兩邊都找不到就一個都不動、清單留著，不准當成功刪清單。
            if package.status != "complete" and any(not _present(folder / path) and not _present(self.data_dir / path)
                                                    for path in package.paths):
                raise FileNotFoundError("刪掉的方案有成員在原位和包裡都找不到，沒有搬動任何檔案；請助理檢查資料夾")
            if package.status == "complete":
                try:
                    self._write_manifest(folder, package.model_copy(update={"status": "restoring"}))
                except OSError as exc:
                    raise OSError("救回失敗：刪掉方案的清單寫不進去，沒有搬動任何檔案；請助理檢查資料夾") from exc
            try:
                self.jobs._move_files([(folder / path, self.data_dir / path) for path in present],
                                      lambda: self._finish_restore(folder, package))
            except OSError:
                # 搬失敗、全部已搬回包裡：清單照原樣記成完整，不留「救回中」。
                if package.status == "complete" and all(_present(folder / path) for path in package.paths):
                    self._write_manifest(folder, package)
                raise
            return package
