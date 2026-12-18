"""02 喇叭和座位的房間用途與門窗處置（#2009，Florian 2026-12-16 第 2／3 波拍板；指揮 12-18 核准做法 A）。

門窗處置的格式與套法（原樣、厚吸音窗簾、軌道活動吸音板，木門另有門面貼板）早就在 ``opening_contract``／``opening_treatments``，
這一支只把它接到 02：

- 列出方案裡看得到的每一扇門窗（照 ``opening_lock.OpeningScene`` 認，跟 03 同一套），與材料庫裡可以當活動板、門面貼板的構造
  （``panel_problem`` 判，內建與使用者自訂的都列）。
- 目前選的處置存在方案旁邊的側檔（``search-openings/<方案>.json``），記的是哪一面牆、哪一區、套在哪一片門窗上；門窗換過或拿掉，
  那一筆就不算數，不會套到別的東西上。
- 開跑時本文多一格 ``openings``：用 ``treat_openings`` 套在交給搜尋的方案快照上，使用者的方案檔一個字不動；這一場套了什麼
  記在搜尋工作資料夾的 ``openings.json``。舊搜尋沒有這一份，當成全部原樣。
- 第 1 輪審查返工（PR #2011）：存檔一律記下方案裡每一扇門窗（沒選的記原樣，帶那一片的指紋），網頁才能雙向比對「搜尋時那幾扇」
  與「現在這幾扇」（F4）；「沒記」「讀不回」「材料庫已沒有那一筆」分開講。每一扇只收它那一種的處置（木門不收軌道板，F8）。
  檔案系統的錯（同名資料夾、讀寫不了）一律換成白話，不傳系統原文與路徑（F9）；工作資料夾寫側檔前再核一次整條路（F10）。

評分、排序、門檻與物理一行不動：用途的兩套門檻照登記簿讀，這裡只拿來給畫面看。側檔讀寫一律走 ``own_path``（拒連結、拒跳出資料夾），
錯誤訊息不帶本機路徑。
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.gradient_jobs import write_text_atomic
from aosr.gui.material_editor import user_library_path
from aosr.gui.material_names import material_name
from aosr.gui.material_surfaces import OPENING_KIND_WORDS, OpeningKind
from aosr.gui.opening_contract import DOOR_FACE, OpeningTreatment, TreatmentKind
from aosr.gui.opening_lock import OpeningScene, panel_problem
from aosr.gui.opening_treatments import OpeningTreatmentError, treat_openings
from aosr.gui.scheme_view import view_path
from aosr.gui.search_best import _setting
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.library import LibraryEntry, fixed_surface, full_library
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.search.stage_one_nearby import OutsideFolder, own_path, without_paths

CHOICE_DIR: Final = "search-openings"
SEARCHED_FILE: Final = "openings.json"
ZONES: Final = ("front", "lateral", "rear", "vertical")
# 登記簿裡兩套用途的白話名字；登記簿多了沒列在這裡的用途，畫面寫「其他用途」，不露代號。
PURPOSE_LABELS: Final = {"dedicated_two_channel_listening_room": "家用聆聽室",
                         "professional_control_room_rfz": "專業控制室（RFZ）"}
OTHER_PURPOSE: Final = "其他用途"
# 每一種處置的按鈕字與一句說明（窗與木門分開，Florian 12-16 第 2 波：窗是窗簾或軌道板，木門是門簾或門面貼板）。
_WINDOW: Final[tuple[tuple[TreatmentKind, str, str], ...]] = (
    ("original", "原樣", "保留原本的玻璃"), ("heavy_curtain", "厚吸音窗簾", "掛厚窗簾，可拉開"),
    ("sliding_panel", "軌道活動吸音板", "軌道板，可推開"))
_DOOR: Final[tuple[tuple[TreatmentKind, str, str], ...]] = (
    ("original", "原樣", "保留原本的門"), ("heavy_curtain", "厚門簾", "掛門簾，可拉開"),
    (DOOR_FACE, "門面貼板", "貼在門扇上，不影響開門"))
DOOR_FACE_HINT: Final = "門面貼板可用吸音棉或聚酯纖維板"
LIBRARY_HINT: Final = "要用的構造不在清單裡，先到右上「材料庫」新增"
_LABELS: Final = {code: label for code, label, _ in (*_DOOR, *_WINDOW)}
_NAMED: Final = ("sliding_panel", DOOR_FACE)
UNREADABLE: Final = "門窗處置的存檔讀不回，請重選一次"
_FROZEN = ConfigDict(frozen=True, extra="forbid")


class OpeningChoiceRefused(ValueError):
    """門窗處置收不下的原因（白話，直接給人看）。"""


class SavedOpening(BaseModel):
    """一扇門窗選的處置：哪一面牆、哪一區，套在哪一片門窗上（門窗換過就不算數）。"""

    model_config = _FROZEN
    wall: str = Field(min_length=1)
    key: str = Field(min_length=1)
    original: SurfaceMaterial
    treatment: OpeningTreatment


class OpeningChoices(BaseModel):
    """一份方案（或一場搜尋）選的門窗處置；沒列到的門窗就是原樣。"""

    model_config = _FROZEN
    schema_version: Literal["aosr.search_openings.v1"] = "aosr.search_openings.v1"
    scheme_id: str = Field(min_length=1)
    openings: tuple[SavedOpening, ...] = ()


class _Asked(BaseModel):
    model_config = _FROZEN
    wall: str = Field(min_length=1)
    key: str = Field(min_length=1)
    kind: TreatmentKind
    panel_entry: str | None = None


# ---- 用途 ----

@cache
def _purposes(stamp: tuple[int, int]) -> tuple[dict[str, object], ...]:
    del stamp  # 只用來在登記簿改過時換一份
    registry = load_quality_targets(config_path("quality_targets.toml"))
    found = []
    for name, label in PURPOSE_LABELS.items():
        try:
            purpose = registry.purpose(name)
        except (KeyError, ValueError):
            continue
        found.append({"name": name, "label": label, "window_ms": _setting(purpose, "window_upper_ms", "ms"),
                      "thresholds_db": {zone: _setting(purpose, f"zone_threshold_db.{zone}", "dB") for zone in ZONES}})
    return tuple(found)


def purpose_choices() -> list[dict[str, object]]:
    """登記簿裡兩套用途的名字、早反射時間窗與四區門檻（dB）；登記簿改過就重讀。"""
    stat = config_path("quality_targets.toml").stat()
    return [dict(item) for item in _purposes((stat.st_mtime_ns, stat.st_size))]


def purpose_label(name: str) -> str:
    return PURPOSE_LABELS.get(name, OTHER_PURPOSE)


# ---- 門窗 ----

def _library(data_dir: Path) -> tuple[LibraryEntry, ...]:
    try:
        return tuple(full_library(user_library_path(data_dir)))
    except (OSError, ValueError) as error:
        raise OpeningChoiceRefused(f"材料庫讀不進來，認不出門窗與可用的吸音構造：{without_paths(str(error))}") from error


def _zone_key(zone: object) -> str:
    return zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY


def _openings(scheme: Scheme, library: Sequence[LibraryEntry]) -> list[tuple[str, str, SurfaceMaterial, OpeningKind | None]]:
    """方案裡看得到的每一扇門窗（牆、區、那一片、門或窗）。已經貼了一層或掛著窗簾的不列：看不出原本是哪一片。"""
    scene = OpeningScene(scheme.scene.room_m, tuple(library), scheme.scene.plan)
    curtain = fixed_surface(scene.curtain)
    found = []
    for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items():
        for zone in zones:
            if scene.is_opening_material(zone.material) and zone.material != curtain:
                found.append((wall, _zone_key(zone), zone.material, scene.material_kind(zone.material)))
    return found


def _choice_path(data_dir: Path, scheme_id: str) -> Path:
    try:
        return own_path(data_dir, data_dir / CHOICE_DIR / view_path(data_dir, scheme_id).name)
    except OutsideFolder as error:
        raise OpeningChoiceRefused(str(error)) from error


def _load(path: Path, scheme_id: str) -> OpeningChoices | None:
    """存檔讀回來；真的沒有這個檔才回 ``None``（F9：同名資料夾、讀寫不了都是讀不回，不當成沒有紀錄）。"""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise OpeningChoiceRefused(UNREADABLE) from error
    try:
        found = OpeningChoices.model_validate_json(raw)
    except ValidationError as error:
        raise OpeningChoiceRefused(UNREADABLE) from error
    if found.scheme_id != scheme_id:
        raise OpeningChoiceRefused("門窗處置的存檔不是這一份方案的，請重選一次")
    return found


def _read(path: Path, scheme_id: str) -> OpeningChoices:
    found = _load(path, scheme_id)
    return OpeningChoices(scheme_id=scheme_id) if found is None else found


def _mark(material: SurfaceMaterial) -> str:
    """那一片門窗的指紋：同一面牆、同一區換了別的門窗，指紋就不一樣（網頁拿來比搜尋時跟現在是不是同一片）。"""
    return hashlib.sha256(material.model_dump_json().encode("utf-8")).hexdigest()[:16]


def _still_there(choices: OpeningChoices, openings: Sequence[tuple[str, str, SurfaceMaterial, OpeningKind | None]]) -> dict[tuple[str, str], OpeningTreatment]:
    """存檔裡還對得上現在那一片門窗的那幾筆（同一面牆、同一區、同一片）。"""
    here = {(wall, key): material for wall, key, material, _ in openings}
    return {(item.wall, item.key): item.treatment for item in choices.openings if here.get((item.wall, item.key)) == item.original}


def _entries(library: Sequence[LibraryEntry], wall: str, *, door_face: bool) -> list[dict[str, str]]:
    return [{"id": entry.id, "label": entry.label} for entry in library if panel_problem(entry, wall, door_face=door_face) is None]


def _treatment(item: OpeningTreatment | None) -> dict[str, object]:
    return {"kind": "original"} if item is None else item.model_dump(mode="json")


def _problem(item: OpeningTreatment | None, rows: Sequence[tuple[TreatmentKind, str, str]],
             materials: Mapping[str, list[dict[str, str]]]) -> str:
    """存著的處置現在還用不用得了（F4（d）、F8）：這一種門窗不收這個處置、或那一筆構造材料庫裡已經沒有（不能用）就照講。"""
    if item is None or item.kind == "original":
        return ""
    if item.kind not in {code for code, _, _ in rows}:
        return f"存著的「{_LABELS.get(item.kind, item.kind)}」這一扇不能用，請重選"
    if item.kind in _NAMED and item.panel_entry not in {entry["id"] for entry in materials.get(item.kind, [])}:
        return f"存著的構造「{item.panel_entry}」已不在材料庫（或不能用在這裡），請重選一筆"
    return ""


def opening_items(scheme: Scheme, library: Sequence[LibraryEntry], chosen: Mapping[tuple[str, str], OpeningTreatment],
                  searched: Mapping[tuple[str, str], OpeningTreatment] | None = None) -> list[dict[str, object]]:
    """畫面要的每一扇門窗：名字、能選的處置與說明、可用的構造、現在選的（與那一場搜尋用的）。"""
    names = wall_words(scheme)
    # 沿牆起迄（公尺）：02 小平面圖照這個畫門窗那一段；滿牆的就是整面。
    spans = {(wall, _zone_key(zone)): list(zone.u_m) for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items()
             for zone in zones if isinstance(zone, RectangleZone)}
    items = []
    order = {"前牆": 0, "左牆": 1, "右牆": 2, "後牆": 3}
    for wall, key, material, kind in sorted(_openings(scheme, library),
                                            key=lambda item: (order.get(names.get(item[0], ""), 9), item[0], item[1])):
        rows = _DOOR if kind == "door" else _WINDOW
        shown = material_name(material, library).shown()
        materials = {"sliding_panel": _entries(library, wall, door_face=False),
                     DOOR_FACE: _entries(library, wall, door_face=True) if kind == "door" else []}
        item: dict[str, object] = {
            "wall": wall, "key": key, "wall_name": names.get(wall, wall), "material": shown, "kind": kind, "u_m": spans.get((wall, key)),
            "kind_name": OPENING_KIND_WORDS[kind] if kind is not None else "門窗", "original_mark": _mark(material),
            "choices": [{"kind": code, "label": label, "say": say} for code, label, say in rows], "materials": materials,
            "hint": DOOR_FACE_HINT if kind == "door" else "", "chosen": _treatment(chosen.get((wall, key))),
            "problem": _problem(chosen.get((wall, key)), rows, materials)}
        if searched is not None:
            item["searched"] = _treatment(searched.get((wall, key)))
        items.append(item)
    return items


def opening_facts(data_dir: Path, scheme: Scheme) -> dict[str, object]:
    """02 讀方案時多給的兩格（用途清單、門窗處置）；出意外只影響門窗那一格，方案照樣開得起來。"""
    reply: dict[str, object] = {"purposes": purpose_choices(), "purpose_label": purpose_label(scheme.purpose)}
    try:
        library = _library(data_dir)
        openings = _openings(scheme, library)
        chosen = _still_there(_read(_choice_path(data_dir, scheme.scheme_id), scheme.scheme_id), openings)
        reply["openings"] = {"state": "done", "reason": "", "library_hint": LIBRARY_HINT,
                             "items": opening_items(scheme, library, chosen), "wall_names": wall_words(scheme)}
    except (OpeningChoiceRefused, OSError, ValueError) as error:
        reply["openings"] = {"state": "failed", "reason": without_paths(str(error)), "items": []}
    return reply


def _asked(raw: object) -> list[_Asked]:
    if not isinstance(raw, list):
        raise OpeningChoiceRefused("門窗處置要是一個清單")
    try:
        return [_Asked.model_validate(item) for item in raw]
    except ValidationError as error:
        raise OpeningChoiceRefused(f"門窗處置格式不對：{error.error_count()} 處") from error


def _choices(scheme: Scheme, library: Sequence[LibraryEntry], raw: object) -> OpeningChoices:
    """網頁送來的處置核一遍：每一筆都要是方案裡現在那一扇門窗、同一扇只准一筆、只收那一種門窗能選的處置（窗與木門分開，存檔與
    開跑共用這一份白名單，F8），處置本身照 ``treat_openings`` 試套一次。沒送到的門窗記成原樣：記下的是方案裡每一扇（F4 雙向比對）。"""
    openings = {(wall, key): (material, kind) for wall, key, material, kind in _openings(scheme, library)}
    names = wall_words(scheme)
    saved: dict[tuple[str, str], SavedOpening] = {}
    for item in _asked(raw):
        place = (item.wall, item.key)
        if place not in openings:
            raise OpeningChoiceRefused(f"方案裡沒有「{item.wall} {item.key}」這一扇門窗；請重新整理後再選")
        if place in saved:
            raise OpeningChoiceRefused(f"「{item.wall} {item.key}」送了兩次處置")
        material, kind = openings[place]
        rows = _DOOR if kind == "door" else _WINDOW
        if item.kind not in {code for code, _, _ in rows}:
            name = f"{names.get(item.wall, item.wall)}{OPENING_KIND_WORDS[kind] if kind is not None else '門窗'}"
            raise OpeningChoiceRefused(f"「{name}」不能選「{_LABELS.get(item.kind, item.kind)}」；可選{'、'.join(label for _, label, _ in rows)}")
        try:
            treatment = OpeningTreatment(kind=item.kind, panel_entry=item.panel_entry)
        except ValidationError as error:
            raise OpeningChoiceRefused("；".join(str(part["msg"]).removeprefix("Value error, ") for part in error.errors())) from error
        saved[place] = SavedOpening(wall=item.wall, key=item.key, original=material, treatment=treatment)
    for (wall, key), (material, _) in openings.items():
        if (wall, key) not in saved:
            saved[(wall, key)] = SavedOpening(wall=wall, key=key, original=material, treatment=OpeningTreatment(kind="original"))
    choices = OpeningChoices(scheme_id=scheme.scheme_id, openings=tuple(saved.values()))
    treated(scheme, choices, library)
    return choices


def treated(scheme: Scheme, choices: OpeningChoices, library: Sequence[LibraryEntry]) -> Scheme:
    """照選的處置換好門窗那幾區的方案；全部原樣就是原本那一份。套不上丟 :class:`OpeningChoiceRefused`。"""
    plan: dict[str, dict[str, OpeningTreatment]] = {}
    for item in choices.openings:
        if item.treatment.kind != "original":
            plan.setdefault(item.wall, {})[item.key] = item.treatment
    if not plan:
        return scheme
    try:
        return treat_openings(scheme, plan, library)[0]
    except OpeningTreatmentError as error:
        raise OpeningChoiceRefused(f"門窗處置套不上：{error}") from error


def save_choices(data_dir: Path, scheme: Scheme, body: object) -> dict[str, object]:
    """存目前選的處置（``{"openings": [...]}``）；回存好之後的門窗那一格。"""
    raw = body.get("openings") if isinstance(body, dict) else None
    library = _library(data_dir)
    choices = _choices(scheme, library, raw)
    path = _choice_path(data_dir, scheme.scheme_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(_choice_path(data_dir, scheme.scheme_id), choices.model_dump_json())
    except OSError as error:  # 同名資料夾佔了位置、磁碟寫不進去（F9）：白話講，不傳系統原文與路徑
        raise OpeningChoiceRefused("門窗處置存不進去（檔案讀寫不了），這次沒有存；請再試一次") from error
    return opening_facts(data_dir, scheme)


def search_snapshot(data_dir: Path, scheme: Scheme, text: str, body: object) -> tuple[str, OpeningChoices | None]:
    """開跑那一刻交給搜尋的方案：本文沒有 ``openings`` 就是原文一字不動；有就照它換好門窗，回換好的方案與這一場的處置。"""
    if not isinstance(body, dict) or "openings" not in body:
        return text, None
    library = _library(data_dir)
    choices = _choices(scheme, library, body["openings"])
    changed = treated(scheme, choices, library)
    return (text if changed is scheme else json.dumps(changed.model_dump(mode="json"), ensure_ascii=False, indent=1)), choices


def write_searched(data_dir: Path, job_dir: Path, choices: OpeningChoices | None) -> None:
    """這一場用的處置記在搜尋工作資料夾；本文沒帶處置的不寫（舊搜尋同一個樣子）。寫之前從 ``data_dir`` 起再核一次整條路（F10）。"""
    if choices is None:
        return
    try:
        path = own_path(data_dir, job_dir / SEARCHED_FILE)
    except OutsideFolder as error:
        raise OpeningChoiceRefused(str(error)) from error
    try:
        write_text_atomic(path, choices.model_dump_json())
    except OSError as error:
        raise OpeningChoiceRefused("這一場用的門窗處置記不下來（檔案讀寫不了）") from error


def searched_choices(data_dir: Path, job_dir: Path, scheme_id: str) -> dict[str, object]:
    """那一場搜尋用的處置（牆、區 → 處置）；沒有記（舊搜尋、或本文沒帶）就是全部原樣。讀不回照講，不當成原樣。"""
    try:
        path = own_path(data_dir, job_dir / SEARCHED_FILE)
        found = _read(path, scheme_id)
    except (OutsideFolder, OpeningChoiceRefused) as error:
        return {"state": "failed", "reason": without_paths(str(error)), "openings": []}
    return {"state": "done", "reason": "", "openings": [
        {"wall": item.wall, "key": item.key, **_treatment(item.treatment)} for item in found.openings
        if item.treatment.kind != "original"]}


def _snapshot_places(data_dir: Path, job_dir: Path) -> list[dict[str, object]] | None:
    """沒有處置記錄的那一場：開跑沒帶處置，交給搜尋的方案快照就是當時的原文，照它列出開跑時有哪幾扇。快照不在或讀不了回 None。"""
    try:
        text = own_path(data_dir, job_dir / "scheme.json").read_text(encoding="utf-8")
        scheme = scheme_from_document(json.loads(text))
        found = _openings(scheme, _library(data_dir))
    except (OutsideFolder, OpeningChoiceRefused, OSError, ValueError, ValidationError):
        return None
    return [{"wall": wall, "key": key, "original_mark": _mark(material)} for wall, key, material, _ in found]


def searched_places(data_dir: Path, job_dir: Path, scheme_id: str) -> dict[str, object]:
    """那一場開跑時方案裡有哪幾扇門窗（牆、區、那一片的指紋；F4 雙向比對用）。沒有處置記錄就照那一場的方案快照列（全部原樣）；
    ``absent``：連快照也讀不到的舊搜尋（只能當全部原樣、比不了門窗有沒有增減）；``failed``：記了卻讀不回，網頁要判成不能採用。"""
    try:
        found = _load(own_path(data_dir, job_dir / SEARCHED_FILE), scheme_id)
    except (OutsideFolder, OpeningChoiceRefused) as error:
        return {"state": "failed", "reason": without_paths(str(error)), "places": []}
    if found is None:
        places = _snapshot_places(data_dir, job_dir)
        return {"state": "absent", "reason": "", "places": []} if places is None else {"state": "done", "reason": "", "places": places}
    return {"state": "done", "reason": "", "places": [
        {"wall": item.wall, "key": item.key, "original_mark": _mark(item.original)} for item in found.openings]}
