"""材料編輯頁（#1082 段 2-2a）：列內建與使用者材料、存與刪使用者材料；格式與檢查全交給材料庫（#1086）。

使用者材料庫是網頁資料夾裡的一份 JSON（:func:`user_library_path`，之後 1-3 的材料選單、2-3a 的搜尋也讀這一份）。
每次讀寫都走材料庫自己的 ``load_user_library``／``dump_user_library``：內建唯讀、代號與顯示名不准撞。
存可最佳化材料時另核空腔下限（#1234）：要是 0 或至少這一場搜尋設定的最小空腔（``ExportSettings.cavity_floor_problem``，
比它薄的匯出時整層拿掉）；讀檔不核，舊檔照樣打得開、在這一頁改好再存（搜尋開跑接成家族那一步也會點名擋）。
使用者可最佳化材料不准帶內建才有的構造預設對應（#1468 N-03，:func:`preset_links_words`）：只查送進來的那一筆，讀檔不核；
檔裡修前存進去的舊筆，設計器打開直接存一次就修好（設計器存回前丟掉這兩格）。
檔案讀不進來（壞掉、或後來新增的內建跟它撞名）時照實講原因、拒絕寫入——不當成空的，否則下一次存檔會把檔洗掉。
寫入先寫同資料夾暫存檔再換名；檢查不過就不動原檔，一個位元組都不變。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, cast

from pydantic import BaseModel, TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.material_elements import material_elements
from aosr.gui.problem_text import MATERIAL_MODELS, _plain_material_message, material_form_spec
from aosr.gui.material_surfaces import GROUP_SHORT_WORDS, GROUP_WORDS, placement
from aosr.gui.reference_only import listing_block
from aosr.gui.zone_search_view import search_view
from aosr.materials.library import (
    PROVENANCE_LABELS,
    ConstructionEntry,
    FixedEntry,
    LibraryEntry,
    MeasuredPoint,
    MeasuredTable,
    OptimizableEntry,
    ThicknessSpec,
    TunableLayersEntry,
    TunableVariable,
    basis_label,
    builtin_entries,
    dump_user_library,
    load_user_library,
)
from aosr.materials.search_library import preset_links_fix

USER_LIBRARY_NAME: Final = "materials.json"
PAGE: Final = Path(__file__).resolve().parent / "static" / "materials.html"
LAYER_KINDS: Final = ("porous", "air", "board", "fabric", "micro_perforated", "perforated", "slotted")
FIXED_KINDS: Final = ("assembly", "constant_impedance", "measured_impedance")
ENTRY_KIND_LABELS: Final = {"optimizable": "可最佳化材料", "fixed": "固定材料", "tunable_layers": "可調多層構造", "construction": "構造"}
_ENTRY: Final[TypeAdapter[LibraryEntry]] = TypeAdapter(LibraryEntry)
_LIBRARY_MODELS: Final[tuple[type[BaseModel], ...]] = (OptimizableEntry, FixedEntry, ThicknessSpec, MeasuredTable, MeasuredPoint,
                                                            TunableLayersEntry, TunableVariable, ConstructionEntry)
_INDEX_WORDS: Final = {"layers": "第 {n} 層", "points": "第 {n} 列", "choices_m": "第 {n} 個產品厚度",
                       "links": "第 {n} 行", "notes": "第 {n} 行", "preset_members": "第 {n} 個"}
_LIST_NAMES: Final = frozenset({"layers", "points"})
_SHORT_LABELS: Final = {"range_m": "範圍", "base_assembly": "底構造", "porous": "多孔層", "layers": "層",
                        "points": "表格列", "id": "代號", "label": "顯示名", "source": "出處與條件", "material": "材料",
                        "provenance": "數字從哪來", "links": "出處網址", "notes": "註記"}
_TYPE_WORDS: Final = {
    "missing": "必填", "float_type": "要填數字", "float_parsing": "要填數字", "finite_number": "要填有限的數字",
    "bool_type": "要選是或否", "string_type": "要填文字", "string_too_short": "不可空白",
    "string_pattern_mismatch": "格式不對：小寫英文字母開頭，只能用小寫英數與底線",
    "extra_forbidden": "多了不認得的欄位", "union_tag_invalid": "種類不認得", "union_tag_not_found": "缺種類",
    "tuple_type": "要是一串值", "list_type": "要是一串值", "dict_type": "格式不對", "model_type": "格式不對",
}


class MaterialEditError(ValueError):
    """存或刪不成的原因（中文）；``status`` 是要回的狀態碼。"""

    def __init__(self, message: str, status: int = 400, *, conflict: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.conflict = conflict


def entry_version(entry: LibraryEntry) -> str:
    """一筆使用者材料現在的樣子（雜湊）。設計器打開時記下、改回同一筆時帶回來核對（If-Match）：兩個分頁改同一筆，
    後存的那頁不准拿舊草稿蓋掉先存的（Astra 補審 #1286 第 1 條，同 #1443 第 1 條）。"""
    return hashlib.sha256(entry.model_dump_json().encode("utf-8")).hexdigest()[:24]


def user_library_path(data_dir: Path) -> Path:
    """使用者材料庫在網頁資料夾裡的位置；編輯頁、1-3 材料選單、2-3a 搜尋共用這一個。"""
    return data_dir / USER_LIBRARY_NAME


def has_preset_links(entry: LibraryEntry | None) -> bool:
    """使用者可最佳化材料帶著內建才有的構造預設對應（#1468 N-03）：構造預設清單或換樣板構造有填。"""
    return isinstance(entry, OptimizableEntry) and (bool(entry.preset_members) or entry.template_preset is not None)


def preset_links_words(entry: OptimizableEntry, stored: LibraryEntry | None) -> str:
    """存檔拒收那一句（#1468 N-03）：點名哪一筆、為什麼、怎麼改，只講畫面上真的有的路、不提改檔。``stored`` 是檔裡同代號
    那一筆：它自己也帶這兩格（修前存進去的舊筆），就教設計器打開直接存一次（設計器存回前會丟掉這兩格）；不然是新做的，
    教從材料頁做（新做與複製都不會帶這兩格）。"""
    head = (f"材料「{entry.label}」（{entry.id}）帶著內建材料才有的構造預設對應（preset_members 屬於這組的構造預設、"
            "template_preset 換樣板構造），使用者材料不能掛，這次沒有存：存進去的話所有方案的第三階段搜尋都會開不了。")
    if stored is not None and has_preset_links(stored):
        return head + preset_links_fix(stored.label)
    return head + "請在材料頁用「＋ 自己做一個」或「複製去改」做這一筆，做出來的不會帶這兩格"


def _description_label(description: str) -> str:
    inner = description.split("（", 1)[-1]
    for mark in ("，", "；", "）"):
        inner = inner.split(mark, 1)[0]
    return inner


def _field_label(name: str, kind: str | None) -> str:
    spec = material_form_spec().get(kind or "")
    if spec is not None:
        for table in ("fields", "point_fields"):
            fields = cast(dict[str, dict[str, object]], spec.get(table, {}))
            if name in fields:
                return str(fields[name]["label"])
    for model in _LIBRARY_MODELS:
        field = model.model_fields.get(name)
        if field is not None and field.description:
            return _description_label(field.description)
    return {"kind": "種類"}.get(name, name)


def _location(loc: Sequence[int | str]) -> str:
    words: list[str] = []
    labels = {str(kind): str(spec["label"]) for kind, spec in material_form_spec().items()}
    kind: str | None = None
    for index, part in enumerate(loc):
        previous = loc[index - 1] if index else None
        following = loc[index + 1] if index + 1 < len(loc) else None
        if isinstance(part, int):
            if previous == "range_m":
                words.append(("下限", "上限")[part] if part in (0, 1) else f"第 {part + 1} 個")
            else:
                words.append(_INDEX_WORDS.get(str(previous), "第 {n} 項").format(n=part + 1))
        elif part in ENTRY_KIND_LABELS or (part == "material" and following is not None) or (
                part in _LIST_NAMES and isinstance(following, int)):
            pass  # 材料種類那一層、「材料」那一層、清單名本身不寫：畫面上已經在那一格，後面接第幾層／第幾列
        elif part in labels and (previous == "material" or isinstance(previous, int)):
            kind = part
            words.append(labels[part])
        else:
            words.append(_SHORT_LABELS.get(part) or _field_label(part, kind))
            kind = {"porous": "porous", "base_assembly": "assembly"}.get(part, kind)
    return "›".join(words)


def _number(value: object) -> object:
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _message(error: dict[str, object]) -> str:
    kind = str(error["type"])
    context = {key: _number(value) for key, value in cast(dict[str, object], error.get("ctx") or {}).items()}
    if kind == "value_error":
        # 物理模型自己的檢查訊息會帶模型與欄位代號；跟方案輸入頁同一支換成表單上的中文
        return _plain_material_message(str(context.get("error", error["msg"])))
    if "input" in error and error["input"] is None:
        return "必填"  # 表單空白送的是 null：講「必填」，不印檢查器的英文代碼
    bounds = {"greater_than": "要大於 {gt}", "greater_than_equal": "要大於或等於 {ge}", "less_than": "要小於 {lt}",
              "less_than_equal": "要小於或等於 {le}", "too_short": "至少要 {min_length} 筆", "too_long": "最多 {max_length} 筆"}
    if kind in bounds:
        return bounds[kind].format(**context)
    if kind == "literal_error":
        return f"只能是 {context.get('expected', '')}"
    return _TYPE_WORDS.get(kind, f"格式不對（{kind}）")


def _shadowed(error: dict[str, object], errors: Sequence[dict[str, object]]) -> bool:
    """清單裡有一筆壞掉時，檢查器另外把整串當成少於下限再報一次；底下已有更細的錯就不重複講。"""
    if error["type"] != "too_short":
        return False
    loc = tuple(cast(Sequence[int | str], error["loc"]))
    return any(tuple(cast(Sequence[int | str], other["loc"]))[:len(loc)] == loc and other is not error for other in errors)


def plain_error(exc: Exception) -> str:
    """把材料庫的檢查錯誤寫成中文：哪一格、為什麼；多條用分號接。"""
    if isinstance(exc, ValidationError):
        parts = []
        errors = cast(list[dict[str, object]], exc.errors(include_url=False))
        for error in errors:
            if _shadowed(error, errors):
                continue
            where = _location(cast(Sequence[int | str], error["loc"]))
            parts.append(f"{where}：{_message(error)}" if where else _message(error))
        return "；".join(dict.fromkeys(parts))
    if isinstance(exc, json.JSONDecodeError):
        return "使用者材料庫不是有效的 JSON"
    return str(exc)


def _required_fields() -> dict[str, list[str]]:
    return {kind: [name for name, field in MATERIAL_MODELS[kind].model_fields.items() if field.is_required()]
            for kind in (*LAYER_KINDS, *FIXED_KINDS)}


def _product_search_settings() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


# 設定檔某一格型別寫錯、多了不認得的欄位等：檢查器那一句會帶設定檔的鍵名與收到的型別，畫面上只講這一句。
_SETTINGS_FIELD_WORDS: Final = "設定檔裡有一格的寫法不對，或多了不認得的欄位；照產品設定檔的寫法改回來"


def unreadable_settings(exc: Exception, then: str) -> str:
    """搜尋設定檔讀不進來時給人看的那一句（``then``：修好之後要做什麼）。只有整份設定的檢查（檢查器報的值錯誤 value_error、而且沒有位置，
    例如哪個家族的空腔下限太薄）本來就是白話句子，接在後面；某一格型別錯、多了欄位會帶鍵名與型別，只接一句通用白話；
    檔不見、TOML 寫壞時系統與解析器的原文是英文，不接（#1237-b、#1468 材料線審查 M1）。"""
    if not isinstance(exc, ValidationError):
        return f"第三階段搜尋設定檔讀不進來，先修好它{then}"
    errors = cast(list[dict[str, object]], exc.errors(include_url=False))
    whole = [error for error in errors if error["type"] == "value_error" and not error["loc"]]
    sentences = [_message(error) for error in whole] + ([_SETTINGS_FIELD_WORDS] if len(whole) < len(errors) else [])
    return f"第三階段搜尋設定檔讀不進來，先修好它{then}：{'；'.join(dict.fromkeys(sentences))}"


class MaterialStore:
    """一個網頁資料夾的使用者材料庫；同一時間只准一個寫入。``search_settings`` 是這個網頁開的第三階段搜尋用的那一份設定
    （``GradientJobs.search_settings``；不給是產品設定檔），存檔核空腔下限照它的最小空腔。"""

    def __init__(self, data_dir: Path, search_settings: Callable[[], MaterialGradientSettings] | None = None) -> None:
        self.path = user_library_path(data_dir)
        self._lock = threading.Lock()
        self._search_settings = search_settings or _product_search_settings

    def _user_entries(self) -> tuple[LibraryEntry, ...]:
        try:
            return load_user_library(self.path)
        except (ValueError, ValidationError, OSError) as exc:
            raise MaterialEditError(f"使用者材料庫（{self.path.name}）讀不進來，先修好檔案再存：{plain_error(exc)}", 409) from exc

    def listing(self) -> dict[str, object]:
        """內建在前、使用者在後；使用者檔讀不進來時照講原因，清單只列內建。

        每一筆多帶 ``placement``（#1176，``material_surfaces.placement`` 現算）：能用在哪幾面、哪一組、一句白話理由；
        ``surface_groups`` 是每一組的標題、``surface_group_short`` 是短名（材料庫清單那一欄用）。「這間房貼什麼」那一頁的小框照 ``placement`` 過濾
        （以前是立面圖底下的舊做法表，#1265 單元 3 之二第二趟拆了），材料庫格式不動。"""
        problem = None
        try:
            user = self._user_entries()
        except MaterialEditError as exc:
            user, problem = (), str(exc)
        # 棉前面疊了板的可最佳化材料、可調 VPR 多一格 ``search``（分區頁「交給搜尋」那一份，#1564 第 4 支，``zone_search_view``）；
        # 其他材料沒有這一格，那一列跟之前逐位相同。
        rows = [{"entry": entry.model_dump(mode="json"), "builtin": builtin, "basis": basis_label(entry),
                 "placement": placement(entry, builtin=builtin).to_json(),
                 "version": None if builtin else entry_version(entry),
                 **({"search": view} if (view := search_view(entry)) is not None else {})}
                for entries, builtin in ((builtin_entries(), True), (user, False)) for entry in entries]
        # 「鋼板直接貼在棉上」的固定材料（#1208）：命中的代號與畫面要的字另放一格、不塞進每一筆材料裡（分區頁會把材料那一筆
        # 原樣送回曲線介面，這一頁會把它存回材料庫檔）；一筆都沒有就不多這一格，回覆跟之前逐位相同。
        reference = listing_block((*builtin_entries(), *user))
        return {"materials": rows, "user_file_problem": problem, "material_form": material_form_spec(),
                "required_fields": _required_fields(), "layer_kinds": list(LAYER_KINDS), "fixed_kinds": list(FIXED_KINDS),
                "provenance_labels": PROVENANCE_LABELS, "entry_kind_labels": ENTRY_KIND_LABELS,
                "surface_groups": GROUP_WORDS, "surface_group_short": GROUP_SHORT_WORDS,
                **({"reference_only": reference} if reference is not None else {})}

    def _write(self, entries: tuple[LibraryEntry, ...]) -> None:
        text = dump_user_library(entries)
        descriptor, name = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.", suffix=".tmp")
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(text)
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def save(self, material_id: str, document: object, *, create: bool = False, wanted: str | None = None) -> LibraryEntry:
        """新增（``create``：代號已在就拒收，不默默蓋掉）或改一筆使用者材料；內建代號、網址代號跟內文對不上、檢查不過一律不寫。
        ``wanted``：設計器打開這一筆時的版本（If-Match）；檔裡那一筆已經不是那個樣子（別的分頁改過、刪掉了）就 409、
        conflict 是 changed，不蓋過去。沒帶版本照舊不核。"""
        if material_id in {entry.id for entry in builtin_entries()}:
            raise MaterialEditError("內建材料唯讀，要改請先複製成新材料", 403)
        try:
            entry = _ENTRY.validate_python(document)
        except ValidationError as exc:
            raise MaterialEditError(plain_error(exc)) from exc
        if entry.id != material_id:
            raise MaterialEditError(f"網址的代號 {material_id} 跟材料內文的代號 {entry.id} 不一樣")
        with self._lock:
            current = self._user_entries()
            existing = next((item for item in current if item.id == material_id), None)
            if isinstance(entry, OptimizableEntry) and has_preset_links(entry):
                # 只查送進來的這一筆（#1468 N-03）：存進去之後開跑會整份材料庫拒收。擋在「原樣重存」提早回傳之前，
                # 舊檔裡那一筆原樣送回也不回「已儲存」；檔裡其他筆照存照刪。
                raise MaterialEditError(preset_links_words(entry, existing))
            if wanted is not None and not create and (existing is None or entry_version(existing) != wanted):
                raise MaterialEditError("這一筆在別的分頁改過或刪掉了，這一頁的草稿沒有蓋過去；重新打開這一筆再改", 409,
                                        conflict="changed")
            taken = next((item for item in (*builtin_entries(), *current)
                          if item.id != material_id and item.label == entry.label), None)
            if existing and existing.kind != entry.kind and not create:
                old, new = ENTRY_KIND_LABELS[existing.kind], ENTRY_KIND_LABELS[entry.kind]
                raise MaterialEditError(f"這一筆已經存成{old}，不能直接改成{new}；要換就複製一份", 409)
            if taken is not None:
                raise MaterialEditError(f"已有材料使用名稱「{taken.label}」，請換一個名稱", 409)
            if create and existing:
                if existing.label == entry.label:
                    raise MaterialEditError(f"已有材料使用名稱「{existing.label}」，請重新打開或複製一份", 409)
                raise MaterialEditError(f"已經有代號 {material_id} 的材料；換一個代號，或打開那一筆再改", 409, conflict="id")
            if isinstance(entry, OptimizableEntry) and entry.cavity is not None:
                # 搜尋設定檔讀不進來（例如舊版家族的空腔下限現在不收、檔不見了）：照講要修哪一份，回 409，
                # 不讓驗證錯誤一路變成 500；材料庫檔沒動（#1237-b）。句子照 unreadable_settings，不接英文原文與鍵名。
                try:
                    search_settings = self._search_settings()
                except (OSError, ValueError) as exc:
                    raise MaterialEditError(unreadable_settings(exc, "再存"), 409) from exc
                floor = search_settings.export.cavity_floor_problem(entry.cavity.range_m[0], adjustable=entry.cavity.adjustable)
                if floor is not None:
                    raise MaterialEditError(floor)
            # 設計器原樣存回時，保留舊檔本身的空白、鍵順序與省略的選填欄位。
            if isinstance(entry, OptimizableEntry) and existing == entry:
                return entry
            entries = (tuple(entry if item.id == material_id else item for item in current) if existing
                       else (*current, entry))
            try:
                self._write(entries)
            except (ValueError, ValidationError) as exc:
                raise MaterialEditError(plain_error(exc)) from exc
        return entry

    def delete(self, material_id: str, *, wanted: str | None = None) -> None:
        """刪一筆使用者材料；內建不准刪。``wanted``：清單上按刪除的那一列的版本（If-Match）；檔裡那一筆已經不是那個樣子
        （別的分頁刪了又用同一個代號建了另一筆、或改過）就 409，不刪（Astra 補審 #1472 r1-4）。沒帶版本照舊不核。"""
        if material_id in {entry.id for entry in builtin_entries()}:
            raise MaterialEditError("內建材料唯讀，不能刪", 403)
        with self._lock:
            current = self._user_entries()
            existing = next((item for item in current if item.id == material_id), None)
            if existing is None:
                raise MaterialEditError(f"沒有這筆使用者材料：{material_id}", 404)
            if wanted is not None and entry_version(existing) != wanted:
                raise MaterialEditError("這一筆在別的分頁改過或換成了另一筆，沒有刪；清單重讀後再決定要不要刪", 409,
                                        conflict="changed")
            self._write(tuple(item for item in current if item.id != material_id))


def material_routes(data_dir: Path, search_settings: Callable[[], MaterialGradientSettings] | None = None) -> list[Route]:
    """材料編輯頁與它的三個介面：清單、存（PUT；``If-None-Match: *`` 表示新增）、刪（POST）。``search_settings`` 同 :class:`MaterialStore`。"""
    store = MaterialStore(data_dir, search_settings)

    def failed(exc: MaterialEditError) -> JSONResponse:
        body = {"error": str(exc)}
        if exc.conflict:
            body["conflict"] = exc.conflict
        return JSONResponse(body, status_code=exc.status)

    async def page(request: Request) -> Response:
        return FileResponse(PAGE, media_type="text/html")

    async def designer(request: Request) -> Response:
        return FileResponse(PAGE.with_name("material-designer.html"), media_type="text/html")

    async def listing(request: Request) -> Response:
        return JSONResponse(await run_in_threadpool(store.listing))

    async def elements(request: Request) -> Response:
        # 搜尋設定檔不見、是資料夾、寫壞或檢查不過：跟存檔同一句白話回 409，不讓英文原文一路變成 500、設計器打不開
        # （#1468 材料線審查 M2）。
        try:
            settings = await run_in_threadpool(search_settings or _product_search_settings)
        except (OSError, ValueError) as exc:
            return JSONResponse({"error": unreadable_settings(exc, "再重新整理這一頁")}, status_code=409)
        return JSONResponse(await run_in_threadpool(lambda: material_elements(settings)))

    async def item(request: Request) -> Response:
        material_id = request.path_params["material_id"]
        document = cast(object, await request.json())
        create = request.headers.get("if-none-match") == "*"
        wanted = request.headers.get("if-match")
        try:
            entry = await run_in_threadpool(lambda: store.save(material_id, document, create=create, wanted=wanted))
        except MaterialEditError as exc:
            return failed(exc)
        return JSONResponse({"material_id": entry.id, "message": "材料已儲存", "version": entry_version(entry)})

    async def delete(request: Request) -> Response:
        try:
            wanted = request.headers.get("if-match")
            await run_in_threadpool(lambda: store.delete(request.path_params["material_id"], wanted=wanted))
        except MaterialEditError as exc:
            return failed(exc)
        return JSONResponse({"material_id": request.path_params["material_id"], "message": "材料已刪除"})

    return [Route("/materials", page), Route("/materials/designer", designer), Route("/api/materials", listing), Route("/api/material-elements", elements),
            Route("/api/materials/{material_id}", item, methods=["PUT"]),
            Route("/api/materials/{material_id}/delete", delete, methods=["POST"])]
