"""網頁「自訂房間」那一頁（票 #1315）：上傳 Rhino 檔 → 檢查、圖層 → 每層選吸音 → 背景算低頻。

伺服器這一層只讀檔、跑匯入檢查、畫模型圖（都在一秒內）；切網格與求解交給
:mod:`aosr.reporting.room_shell_run` 子行程，用跟模態診斷同一個工作管理員起、查、停。

上傳走 JSON（整站 POST 只收 JSON）：檔案內容放 base64。同一份檔用內容雜湊當代號，重傳不重存。
每個圖層從材料庫（內建＋使用者）選一筆，或選硬牆；起算時把選到的那一筆材料原樣封進快照，
子行程照同一份材料算垂直入射阻抗（:func:`aosr.physics.layer_impedance.normal_impedance`）。
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from aosr.config.paths import config_path
from aosr.config.product_air import product_air_environment
from aosr.config.room_shell_import import RoomShellImportSettings, load_room_shell_import_settings
from aosr.geometry.room_files import looks_like_dae, read_room_file
from aosr.geometry.room_shell import RoomShell, Solid, check_room_shell
from aosr.gui.jobs import JobManager
from aosr.gui.material_editor import entry_version, user_library_path
from aosr.gui.material_surfaces import GROUP_SHORT_WORDS, placement
from aosr.materials.library import ConstructionEntry, LibraryEntry, builtin_entries, full_library
from aosr.reporting.room_shell_picture import PLAN_VIEW, SIDE_VIEW, cutaway_svg, layer_color
from aosr.runtime import FemCompute

# 「硬牆」的選項代號：材料代號一定是小寫英文字母開頭，這個代號不會跟任何一筆材料撞到。
HARD_KEY = "-"
# 參考時間：florian-coder 上量的測試房（300 Hz 網格、94 點、單緒 PARDISO 333 秒＋模態 70 秒），只供畫面提示。
REFERENCE_SECONDS = 420
REFERENCE_LABEL = "測試房 70 m³ 在 florian-coder 上"
_MODEL_ID = re.compile(r"[0-9a-f]{64}")
_RUN_ID = re.compile(r"[0-9a-f]{32}")
_BODY_ALLOWANCE = 64 * 1024


class MaterialVersionConflict(ValueError):
    """選材時看到的版本已過期；前端需重拿選單，請使用者確認。"""


def _layer_areas(room: RoomShell) -> dict[str, float]:
    """每個圖層的面積，直接從三角形算：檢查沒過（例如座位朝向不對）時也有，畫面才看得到圖。"""
    areas: dict[str, float] = {}
    for t in (*room.shell, *(t for solid in room.solids for t in solid.triangles)):
        cross = np.cross(np.subtract(t.b, t.a), np.subtract(t.c, t.a))
        areas[t.layer] = areas.get(t.layer, 0.0) + float(np.linalg.norm(cross)) / 2.0
    return areas


_FACE_WORDS = {"floor": "地板", "ceiling": "天花", "wall": "牆面"}
# 一層裡某一種面佔外殼面積至少這麼多、或至少這麼大（平方公尺），才算那一層有這種面：貼在牆上的吸音板上下兩小條邊不算
# 地板、天花；地板天花畫在同一層、整間房畫在一層這種混的每一種都算，材料要每一種面都能用（第五步複審 M5：修前只照最大那一種）。
_FACE_SHARE = 0.25
_FACE_AREA_M2 = 1.0


def _layer_faces(room: RoomShell) -> dict[str, list[str]]:
    """外殼每一層有哪幾種面（地板、天花、牆面）：外殼三角形的法線朝房內，朝上是地板、朝下是天花、其餘是牆面，
    佔那一層面積 ``_FACE_SHARE`` 以上、或大過 ``_FACE_AREA_M2`` 的才算。只有造型（雲板之類）的層不在裡面、不限材料
    （逐塊審主線第五步 Astra 5-04：修前每一層同一份選單、伺服器只核代號，只鋪地板的材料套得到天花）。"""
    totals: dict[str, dict[str, float]] = {}
    for t in room.shell:
        normal = np.cross(np.subtract(t.b, t.a), np.subtract(t.c, t.a))
        across = float(normal[0] ** 2 + normal[1] ** 2)
        kind = ("floor" if normal[2] > 0 else "ceiling") if float(normal[2] ** 2) > across else "wall"
        layer = totals.setdefault(t.layer, {})
        layer[kind] = layer.get(kind, 0.0) + float(np.linalg.norm(normal)) / 2.0
    return {name: [kind for kind in _FACE_WORDS
                   if found.get(kind, 0.0) >= min(_FACE_SHARE * sum(found.values()), _FACE_AREA_M2)]
            for name, found in totals.items()}


def _entry_faces(entry: LibraryEntry) -> list[str]:
    """這一筆能用在哪幾種面（材料庫「能用在哪」，四面牆併成牆面）。"""
    surfaces = placement(entry).surfaces
    return [kind for kind in _FACE_WORDS if (kind == "wall" and any(face not in ("floor", "ceiling") for face in surfaces))
            or kind in surfaces]


def _choice(entry: LibraryEntry) -> dict[str, object]:
    """選單上的一筆材料：代號、名稱、分組、能用在哪種面，以及現在這一筆的版本（材料庫存檔用的同一支版本）。
    頁面開算時把版本帶回來核：別的分頁改過同一筆就擋下來，不把沒看過的那一版封進快照（逐塊審主線第五步 Astra 5-05）。"""
    return {"key": entry.id, "label": entry.label, "group": GROUP_SHORT_WORDS[placement(entry).group],
            "faces": _entry_faces(entry), "version": entry_version(entry)}


def _preview(room: RoomShell, names: list[str], view: tuple[float, float, float] | None = None) -> str:
    """原模型的剖視圖：外殼面朝房內、造型面朝外，三角形自己的法線就朝空氣。``view`` 見 :func:`cutaway_svg`。"""
    triangles = [*room.shell, *(t for solid in room.solids for t in solid.triangles)]
    if not triangles:
        return ""
    corners = np.array([(t.a, t.b, t.c) for t in triangles], dtype=np.float64)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return cutaway_svg(corners, normals, [names.index(t.layer) for t in triangles], view=view)


# 檔案宣告的長度單位換算成公尺的倍率（Rhino 的單位名）；認不出來就留空，單位不對由匯入檢查去講。
_UNIT_TO_M = {"m": 1.0, "Meters": 1.0, "Millimeters": 0.001, "Centimeters": 0.01, "Decimeters": 0.1, "Kilometers": 1000.0,
              "Microns": 1e-6, "Inches": 0.0254, "Feet": 0.3048, "Yards": 0.9144, "Miles": 1609.344}


def _shown_area(area_m2: float) -> float | None:
    """面積欄給頁面的數字：算不出來（頂點有 NaN）就留空。修前照樣把 nan 放進回覆，整頁轉不成 JSON、只回一句英文，
    匯入檢查原本點名圖層的那句話也跟著丟掉（逐塊審主線第五步 Astra 5-15）。"""
    return round(area_m2, 2) if bool(np.isfinite(area_m2)) else None


def _size_m(room: RoomShell, scale: float) -> list[float] | None:
    """外殼的外框長寬高（公尺，兩位）：01 圖底下那一行照它寫（老闆 12-05：長寬高照模型）。scale 是檔案單位換算成公尺的倍率。"""
    if not room.shell:
        return None
    corners = np.array([(t.a, t.b, t.c) for t in room.shell], dtype=np.float64).reshape(-1, 3)
    spans = (corners.max(axis=0) - corners.min(axis=0)) * scale
    if not bool(np.isfinite(spans).all()):  # 頂點有 NaN：外框算不出來，留空（逐塊審主線第五步 Astra 5-15）
        return None
    return [round(float(span), 2) for span in spans]


def _point_in_triangle(point: NDArray[np.float64], face: NDArray[np.float64], weld_m: float) -> bool:
    """點到三條邊的有向距離：三角形邊界沿用匯入的焊點距離（公尺）。"""
    normal = np.cross(face[1] - face[0], face[2] - face[0])
    size = float(np.linalg.norm(normal))
    if size == 0.0:
        return False
    edges = np.roll(face, -1, axis=0) - face
    signed = np.cross(edges, point - face) @ normal
    return bool(np.all(signed >= -weld_m * size * np.linalg.norm(edges, axis=1)))


def _touches_the_shell(room: RoomShell, settings: RoomShellImportSettings) -> list[Solid]:
    """貼齊外殼的造型：造型的某個三角形跟外殼的某個三角形在同一個平面上（三個角離那個平面都在匯入的焊點距離內），
    而且重心落在那一面三角形裡。切網格把造型與外殼當成各自封閉的邊界，這兩面重合就會失敗（PLC Error），
    所以有這種造型時低頻算不了（逐塊審主線第五步 Astra 5-11；偵測寫在這一層，不動切網格那一支）。"""
    shell = [np.array([t.a, t.b, t.c], dtype=np.float64) for t in room.shell]
    normals = [np.cross(face[1] - face[0], face[2] - face[0]) for face in shell]
    parallel = float(np.cos(np.deg2rad(settings.coplanar_angle_deg)))
    touching: list[Solid] = []
    for solid in room.solids:
        for triangle in solid.triangles:
            corners = np.array([triangle.a, triangle.b, triangle.c], dtype=np.float64)
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            size = float(np.linalg.norm(normal))
            if not bool(np.isfinite(corners).all()) or size == 0.0:
                continue
            for face, face_normal in zip(shell, normals, strict=True):
                face_size = float(np.linalg.norm(face_normal))
                if face_size == 0.0 or abs(float(normal @ face_normal)) < parallel * size * face_size:
                    continue  # 兩面不平行
                if float(np.abs((corners - face[0]) @ face_normal).max()) > settings.weld_m * face_size:
                    continue  # 造型的三個角不在外殼那一面的平面上
                if _point_in_triangle(corners.mean(axis=0), face, settings.weld_m):
                    touching.append(solid)
                    break
            else:
                continue
            break
    return touching


def _low_frequency_problem(room: RoomShell, settings: RoomShellImportSettings) -> str | None:
    """低頻算不了的原因（貼齊外殼的造型）；沒有就回 None。高音照算：它不切網格。"""
    touching = _touches_the_shell(room, settings)
    if not touching:
        return None
    named: list[str] = []
    for solid in touching:
        layers = "、".join(sorted({t.layer for t in solid.triangles}))
        named.append(f"造型「{solid.name}」（圖層 {layers}）")
    joined = "、".join(named)
    return f"低頻算不了：{joined}貼齊房間外殼，切網格會失敗；請把它移離外殼一點，或只算高音"


def _replace_file(path: Path, data: bytes) -> None:
    """先寫同資料夾的暫存檔再換名：中途斷掉（磁碟滿、行程被殺）不會留下半個正式檔
    （逐塊審主線第五步 Astra 5-06、5-07：修前直接寫正式路徑，寫到一半就留下一個救不回來的殘檔）。"""
    with NamedTemporaryFile("wb", dir=path.parent, delete=False, suffix=".tmp") as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
        except OSError:
            temp.unlink(missing_ok=True)  # 沒寫成的暫存檔不留著
            raise
    temp.replace(path)


def _settings_fingerprint() -> str:
    """子行程每一次都會從磁碟重讀的計算設定（產品空氣、匯入設定）現在的樣子；換了設定就不能沿用舊工作
    （逐塊審主線第五步 Astra 5-14：修前重用鍵只有模型路徑與每層材料，服務不重開時換了設定仍回舊數字）。
    產品空氣用的是定義它的那一支（低頻、高音子行程各自匯入的也是這一支），不是另寫一份。"""
    air, ranges = product_air_environment()
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    # 從物性定義列欄位：序列化排除的物性也參與材料計算，不能沿用 model_dump 的四欄相容契約。
    fingerprint = {"air": {name: getattr(air, name) for name in type(air).model_fields},
                   "ranges": ranges.model_dump(mode="json"), "import": settings.model_dump(mode="json")}
    return hashlib.sha256(json.dumps(fingerprint, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class RoomModels:
    def __init__(self, data_dir: Path, runner: tuple[str, ...], engine_commit: str, capabilities: Path,
                 *, fem: Callable[[], FemCompute] | None = None) -> None:
        self.models = data_dir / "room-models"
        self.library_path = user_library_path(data_dir)
        self.models.mkdir(parents=True, exist_ok=True)
        self.settings: RoomShellImportSettings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
        # 上傳那包 JSON 的上限：檔案上限換成 base64 的長度，再留一點給檔名與括號。超過就不往下讀。
        self.body_limit = (self.settings.max_file_bytes + 2) // 3 * 4 + _BODY_ALLOWANCE
        # 同一份模型、同一組吸音只算一次：還在算或算好了就回同一個工作，重按不重算。
        self.started: dict[str, dict[str, object]] = {}
        self.manager = JobManager(data_dir / "room-model-jobs", runner, engine_commit, capabilities,
                                  reference_seconds=REFERENCE_SECONDS, reference_label=REFERENCE_LABEL,
                                  result_url_template="/api/room-model-jobs/{run_id}", fem=fem)

    def library(self) -> tuple[LibraryEntry, ...]:
        """內建＋使用者材料；使用者檔讀不進來就只列內建（材料庫那一頁會講原因）。"""
        try:
            return full_library(self.library_path)
        except (ValueError, ValidationError, OSError):
            return builtin_entries()

    def choices(self) -> list[dict[str, object]]:
        """下拉選單：硬牆在最前，材料照「能用在哪」分組（組的順序同材料庫那一頁），組內照材料庫順序。
        要貼在原牆上的構造不列：一個圖層只有一個材料欄，指定不了被貼的那面牆。"""
        order = list(GROUP_SHORT_WORDS)
        entries = sorted((entry for entry in self.library() if not _needs_wall(entry)), key=lambda entry: order.index(placement(entry).group))
        return [{"key": HARD_KEY, "label": "硬牆", "group": "", "faces": list(_FACE_WORDS)},
                *(_choice(entry) for entry in entries)]

    def upload(self, document: object) -> dict[str, object]:
        if not isinstance(document, dict) or not isinstance(document.get("data_base64"), str):
            raise ValueError("要帶 data_base64（檔案內容）")
        try:
            content = base64.b64decode(document["data_base64"], validate=True)
        except binascii.Error as exc:
            raise ValueError("data_base64 不是有效的 base64") from exc
        if len(content) > self.settings.max_file_bytes:
            raise ValueError(f"檔案 {len(content) / 1e6:.1f} MB，超過上限 {self.settings.max_file_bytes / 1e6:.0f} MB")
        model_id = hashlib.sha256(content).hexdigest()
        folder = self.models / model_id
        new_folder = not folder.exists()
        folder.mkdir(exist_ok=True)
        # SketchUp 匯出的 .dae 也收（老闆 12-05）：照內容認，存成 model.dae，讀的時候照副檔名分。
        path = folder / ("model.dae" if looks_like_dae(content) else "model.3dm")
        existing = path.read_bytes() if path.is_file() else None
        # 資料夾名就是內容的雜湊：正式檔的雜湊對不上就是首次寫到一半留下的殘檔，用這次完整的內容換掉
        # （逐塊審主線第五步 Astra 5-06：修前正式檔在就不寫，重傳完整原檔永遠命中殘檔）。
        wrote = existing is None or hashlib.sha256(existing).hexdigest() != model_id
        if wrote:
            _replace_file(path, content)
        try:
            room = read_room_file(path, self.settings.max_file_bytes, self.settings.coplanar_angle_deg, self.settings.weld_m)
        except ValueError:
            if wrote:  # 讀不了的檔不留在磁碟上；資料夾只在這次新建的才拿掉
                path.unlink()
                if new_folder:
                    folder.rmdir()
            raise
        report = check_room_shell(room, self.settings)
        # 面積照三角形座標算、不看單位：毫米檔會把平方毫米標成平方公尺（94000000.00 m²）。認得出單位就換算，認不出就留空
        # （逐塊審主線第五步 Astra 5-12；這份模型本來就被匯入檢查擋住，不會進聲學計算）。
        scale = _UNIT_TO_M.get(room.units)
        area = _layer_areas(room)
        names = sorted(area)
        faces = _layer_faces(room)
        low_problem = _low_frequency_problem(room, self.settings)
        summary = {"id": model_id, "ok": report.ok, "layers": names, "faces": faces, "low_problem": low_problem}
        summary_path = folder / "summary.json"
        summary_bytes = json.dumps(summary, ensure_ascii=False).encode("utf-8")
        # 摘要先寫暫存檔再換名，內容一樣就不重寫：修前每次上傳都直接覆寫正式檔，寫到一半就讓先前已可用的分頁也不能開算
        # （逐塊審主線第五步 Astra 5-07）。
        if not (summary_path.is_file() and summary_path.read_bytes() == summary_bytes):
            _replace_file(summary_path, summary_bytes)
        return {"id": model_id, "ok": report.ok,
                "problems": [{"text": p.text, "blocking": p.blocking} for p in report.problems],
                "layers": [{"name": name, "area_m2": None if scale is None else _shown_area(area[name] * scale ** 2),
                            "color": layer_color(i), "faces": faces.get(name)}
                           for i, name in enumerate(names)],
                "speakers": len(room.speakers), "choices": self.choices(), "low_problem": low_problem,
                "preview_svg": _preview(room, names), "plan_svg": _preview(room, names, PLAN_VIEW),
                "side_svg": _preview(room, names, SIDE_VIEW), "size_m": None if scale is None else _size_m(room, scale)}

    def snapshot_text(self, model_id: str, document: object, *, low_frequency: bool = False) -> str:
        """驗過的計算快照（模型檔路徑、每個圖層凍結下來的材料，硬牆是 None）；低頻與高音兩種計算共用同一份。"""
        if _MODEL_ID.fullmatch(model_id) is None:
            raise ValueError("模型代號無效")
        summary_path = self.models / model_id / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError("沒有這份模型，請重新上傳")
        summary: object = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict) or summary.get("ok") is not True:
            raise ValueError("這份模型沒過匯入檢查，不能算")
        problem = summary.get("low_problem")
        if low_frequency and isinstance(problem, str) and problem:
            raise ValueError(problem)  # 貼齊外殼的造型：低頻切不了網格，高音照算（5c 5-11）
        layers = summary["layers"]
        chosen = document.get("materials") if isinstance(document, dict) else None
        if not isinstance(chosen, dict) or not isinstance(layers, list) or set(chosen) != set(layers):
            raise ValueError("每個圖層都要選一種材料")
        entries = {entry.id: entry for entry in self.library()}
        if any(not isinstance(value, str) or (value != HARD_KEY and value not in entries) for value in chosen.values()):
            raise ValueError("材料選項無效：每個圖層給一個材料代號（字串），或硬牆")
        versions = document.get("versions") if isinstance(document, dict) else None
        if isinstance(versions, dict):  # 頁面帶回它當初看到的版本；對不上就是別的分頁改過同一筆（逐塊審主線第五步 Astra 5-05）
            stale = [(name, value) for name, value in chosen.items() if value != HARD_KEY
                     and isinstance(versions.get(name), str) and versions[name] != entry_version(entries[value])]
            if stale:
                name, value = stale[0]
                raise MaterialVersionConflict(f"圖層「{name}」選的「{entries[value].label}」（{value}）在另一個分頁改過了，"
                                              "頁面看到的不是現在這一筆；請重新選一次再算")
        mounted = sorted({entries[value].label for value in chosen.values() if value != HARD_KEY and _needs_wall(entries[value])})
        if mounted:
            raise ValueError(f"「{'」「'.join(mounted)}」要貼在原牆上才成立；自訂房間的圖層還指定不了被貼的那面牆，"
                             "請改選別的材料（修前這一種照剛背默默算）")
        faces = summary.get("faces")
        if isinstance(faces, dict):  # 舊的上傳紀錄沒有這一格：照舊不核，重新上傳就有
            def off(name: str, entry: LibraryEntry) -> list[str]:
                found = faces.get(name)
                kinds = [found] if isinstance(found, str) else found if isinstance(found, list) else []
                return [kind for kind in kinds if kind not in _entry_faces(entry)]
            wrong = [(name, entries[value], missing) for name, value in chosen.items()
                     if value != HARD_KEY and (missing := off(name, entries[value]))]
            if wrong:
                name, entry, missing = wrong[0]
                where = "、".join(_FACE_WORDS.get(str(kind), str(kind)) for kind in missing)
                raise ValueError(f"「{entry.label}」不能用在{where}（圖層「{name}」）；材料庫寫它只能用在"
                                 f"{'、'.join(_FACE_WORDS[kind] for kind in _entry_faces(entry)) or '別的地方'}，請改選別的材料")
        model = next((path for path in (self.models / model_id / name for name in ("model.3dm", "model.dae")) if path.is_file()),
                     self.models / model_id / "model.3dm")
        snapshot = {"model_path": str(model),
                    "material_by_layer": {name: None if chosen[name] == HARD_KEY
                                          else entries[chosen[name]].model_dump(mode="json") for name in layers}}
        return json.dumps(snapshot, ensure_ascii=False, sort_keys=True)

    def start(self, model_id: str, document: object) -> dict[str, object]:
        text = self.snapshot_text(model_id, document, low_frequency=True)
        key = f"{_settings_fingerprint()}\n{text}"  # 換了計算設定就不沿用舊工作（5c 5-14）
        earlier = self.started.get(key)
        if earlier is not None:
            try:
                state = self.manager.get(str(earlier["run_id"]))
                # 完成的工作要結果檔還在才算數：檔不在（被清掉、搬走）就淘汰這筆紀錄、這次重算
                # （逐塊審主線第五步 Astra 5-13：修前只查紀錄寫沒寫完成，永遠拿回同一筆壞工作）。
                done = state["status"] == "done" and Path(str(state["result_path"])).is_file()
                if state["status"] == "running" or done:
                    return earlier
            except (ValueError, FileNotFoundError, KeyError):
                pass
        job = self.manager.start_snapshot(text, model_id[:12], job_fields={"running_label": "計算低頻中"})
        self.started[key] = job
        return job

    def job(self, run_id: str) -> dict[str, object]:
        if _RUN_ID.fullmatch(run_id) is None:
            raise ValueError("工作代號無效")
        state = self.manager.get(run_id)
        response: dict[str, object] = {"status": state["status"], "text": state["display_text"]}
        if state["status"] == "done":
            result_path = Path(str(state["result_path"]))
            response["result"] = json.loads(result_path.read_text(encoding="utf-8"))
        elif state["status"] != "running":
            tail = state.get("stderr_tail")
            response["error"] = "\n".join(str(line) for line in tail) if isinstance(tail, list) else ""
        return response


def room_model_routes(models: RoomModels, static: Path) -> list[Route]:
    async def page(request: Request) -> Response:
        return FileResponse(static / "room_model.html", media_type="text/html")

    async def choices(request: Request) -> Response:
        return JSONResponse({"choices": models.choices()})

    async def bounded_json(request: Request) -> object:
        """邊讀邊數：宣告的或實際讀到的超過上限就停，不把一整包讀進記憶體再判。"""
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > models.body_limit:
            raise ValueError(f"上傳太大，檔案上限 {models.settings.max_file_bytes / 1e6:.0f} MB")
        chunks: list[bytes] = []
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > models.body_limit:
                raise ValueError(f"上傳太大，檔案上限 {models.settings.max_file_bytes / 1e6:.0f} MB")
            chunks.append(chunk)
        try:
            document: object = json.loads(b"".join(chunks))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("上傳內容不是 JSON") from exc
        return document

    async def upload(request: Request) -> Response:
        try:
            return JSONResponse(models.upload(await bounded_json(request)))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def start(request: Request) -> Response:
        try:
            return JSONResponse(models.start(request.path_params["model_id"], await request.json()))
        except MaterialVersionConflict as exc:
            return JSONResponse({"error": str(exc), "materials_changed": True}, status_code=400)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def job(request: Request) -> Response:
        try:
            return JSONResponse(models.job(request.path_params["run_id"]))
        except (ValueError, FileNotFoundError, KeyError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

    return [Route("/room-model", page), Route("/api/room-model-materials", choices),
            Route("/api/room-models", upload, methods=["POST"]),
            Route("/api/room-models/{model_id}/runs", start, methods=["POST"]),
            Route("/api/room-model-jobs/{run_id}", job)]


def _needs_wall(entry: LibraryEntry) -> bool:
    """要貼在原牆上的構造（背後接那一區的原牆）：自訂房間一個圖層只有一個材料欄，給不了原牆，實算只能照剛背——
    不列、不收（逐塊審主線第二步「構造與實測輸入」高 2-06）。"""
    return isinstance(entry, ConstructionEntry) and entry.backing == "zone_wall"
