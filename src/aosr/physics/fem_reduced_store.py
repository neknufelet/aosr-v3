"""替身存讀：小矩陣進 npz，出身與建模帳進同名 manifest（#561）。

``<名>.npz`` 存五個陣列；``<名>.manifest.json`` 存格式版本、喇叭與座位順序、面片序、頻率軸與空氣的 hex、
網格雜湊、物理身分、輸入雜湊、建模帳、每個陣列的 dtype／形狀／SHA-256、整份 npz 的 SHA-256，
最後一格是 manifest 其餘內容的 SHA-256。存之前與讀回時都核每個陣列的 dtype 與形狀（K、M、B 是 float64，
f_r 是 complex128，c_r 是 float64；r 取建模帳），不符就拒收、不轉型。讀回時雜湊三層都核：manifest 自己、整份 npz、逐陣列；
任何一位不同就拒收（這是防損壞與誤配，不是防有心竄改）。寫入前先確認兩個檔都不在，不覆寫既有檔。
正式檔一律經 :func:`publish_exclusive` 寫：寫到一半中斷不留半份正式檔占住檔名，同一路徑可以重試（3c 6）。
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import uuid
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from aosr.config.fem_reduced import ReducedModelSettings
from aosr.geometry.shoebox import Wall
from aosr.physics.fem_reduced import (
    BuildLedger, FullOperators, GreedyRound, PointHex, ReducedMatrices, ReducedModel, fixed_fields, operators_digest,
)

from aosr.physics.fem_reduced_boundary import CornerWall, PatchKeys, boundary_patches, checked_patch_keys, surface_of

if TYPE_CHECKING:
    from aosr.physics.fem_reduced_receipt import HoldoutRulers

_LOG = logging.getLogger(__name__)

FORMAT_VERSION = 2
# 帶固定圖層（非長方形房間的斜牆）的存檔另用一個版本號：版本 2 的讀檔程式不認得斜牆，讀得進就會漏算（#1462 回頭審）。
# 長方體照舊寫版本 2，原檔逐位不變。
FIXED_LAYERS_FORMAT_VERSION = 3
# 帶斜牆分區設計面片（面片鍵第一格是角名，#2026 第二棒）的存檔再用一個版本號：版本 3 以前的讀檔程式只認六面牆名，
# 讀到角名就拒收；版本 2、3 的檔帶角名面片也拒收。沒有斜牆面片的照舊寫版本 2 或 3，原檔逐位不變。
CORNER_PATCHES_FORMAT_VERSION = 4
OPERATORS_FORMAT_VERSION = 1
# 訓練說明要不要記它是哪一份模型的（3a 替-10）：新寫的 manifest 帶這一格，開跑閘門就一定要核訓練說明的綁定；
# 沒有這一格的是這一條之前存的舊模型，照舊相容。
TRAINING_BINDING_FIELD = "training_note_binding"
TRAINING_BINDING_REQUIRED = "required"
_ARRAYS = ("stiffness", "mass", "boundary", "sources", "receivers")
_DIGEST_FIELD = "manifest_sha256"
_FLOAT = np.dtype(np.float64)
_COMPLEX = np.dtype(np.complex128)


def _required(sources: int, receivers: int, rank: int, patches: int) -> dict[str, tuple[np.dtype[np.generic], tuple[int, ...]]]:
    """每個陣列必須的 dtype 與形狀：S＝喇叭名數、R＝座位名數、r＝建模帳的基底大小、P＝面片數。"""
    return {"stiffness": (_FLOAT, (rank, rank)), "mass": (_FLOAT, (rank, rank)),
            "boundary": (_FLOAT, (patches, rank, rank)), "sources": (_COMPLEX, (sources, rank)),
            "receivers": (_FLOAT, (receivers, rank))}


def _check_arrays(arrays: Mapping[str, NDArray[np.generic]], sources: int, receivers: int, rank: int, patches: int) -> None:
    """dtype 與形狀逐格比，不符就 ValueError；這裡不轉型。"""
    for name, (dtype, shape) in _required(sources, receivers, rank, patches).items():
        array = arrays[name]
        if array.dtype != dtype or array.shape != shape:
            raise ValueError(f"替身陣列 {name} 必須是 {dtype} {shape}，收到 {array.dtype} {array.shape}")


def publish_exclusive(target: Path, data: bytes) -> None:
    """寫一份正式檔、不覆寫既有的：先在同一個資料夾把整份寫進暫存檔並落盤，再用硬連結一步發布成正式檔名
    （已存在就 :class:`FileExistsError`），成敗都刪暫存檔，發布後資料夾也落盤。寫到一半中斷（磁碟滿、行程被砍）
    不會留下半份正式檔。檔案系統不給硬連結時改走 :func:`_publish_by_rename`（3c 6 補）。

    成敗只有兩種（G戊 Fable M1）：回傳時正式檔已整份發布；拋例外時這一次沒有留下正式檔——發布之後才出事
    （替資料夾落盤時 Ctrl-C 之類的 BaseException），就把這一次剛發布的那一份收回，不碰本來就在的別人的檔。
    發布之後收暫存檔失敗不算沒寫成，只記警告（留下的是隱藏的暫存檔名，不占正式檔名）。"""
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    published = False
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            target.hardlink_to(temporary)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError):
            _publish_by_rename(temporary, target)
        published = True
        _fsync_directory(target.parent)
    except BaseException:
        if published:
            target.unlink(missing_ok=True)
        raise
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError as error:
            _LOG.warning("替身暫存檔收不掉（正式檔不受影響）：%s：%s", temporary, error)


def _publish_by_rename(temporary: Path, target: Path) -> None:
    """沒有硬連結的退路：先獨占建一個空的正式檔名佔住（已存在就 :class:`FileExistsError`、不覆寫），再把寫好的暫存檔
    整份換名蓋上去。換名失敗就收掉自己佔的空檔；只有行程恰好在佔名與換名之間被砍，才會留下一個空的正式檔。"""
    os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
    try:
        temporary.replace(target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def _fsync_directory(directory: Path) -> None:
    """發布後把資料夾落盤，斷電後新檔名才確定在；沒有資料夾開檔旗標的系統（Windows）跳過。
    盡力而為：這時正式檔已經整份發布好，資料夾落盤失敗（有的檔案系統不給）只記警告、不報錯——報錯會讓呼叫端把剛發布的檔
    當成沒寫成，save_reduced 收掉 npz 留下只有 manifest、之後每次重試都撞「已存在」（3c 6 補）。"""
    flag = getattr(os, "O_DIRECTORY", None)
    if flag is None:
        return
    try:
        descriptor = os.open(directory, os.O_RDONLY | flag)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        _LOG.warning("替身資料夾落盤失敗（正式檔已發布，斷電時新檔名可能不在）：%s：%s", directory, error)


def manifest_path(npz_path: Path) -> Path:
    return npz_path.with_name(npz_path.stem + ".manifest.json")


def operators_path(npz_path: Path) -> Path:
    return npz_path.with_name(npz_path.stem + ".operators.json")


def load_operators_stamp(npz_path: Path) -> dict[str, object]:
    """讀指紋小檔，核版本、必填格及 manifest／實際 npz／原身分的綁定；不憑小檔自行宣稱可沿用。"""
    document = json.loads(operators_path(npz_path).read_text(encoding="utf-8"))
    if (not isinstance(document, dict) or type(document.get("format_version")) is not int
            or document.get("format_version") != OPERATORS_FORMAT_VERSION):
        raise ValueError("指紋小檔格式版本不符")
    fields = ("manifest_sha256", "npz_sha256", "physics_identity", "stamped_physics_identity", "operators_digest")
    if any(not isinstance(document.get(field), str) or not document[field] for field in fields):
        raise ValueError("指紋小檔必填欄位缺或格式不符")
    if "fixed_sha256" in document and not _is_sha(document["fixed_sha256"]):
        raise ValueError("指紋小檔斜牆材質摘要格式不符")
    fingerprint = str(document["operators_digest"])
    if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
        raise ValueError("指紋小檔完整模型指紋格式不符")
    manifest = _checked_manifest(npz_path)
    bindings = {"manifest_sha256": _sha(_canonical(manifest)), "npz_sha256": _sha(npz_path.read_bytes()),
                "physics_identity": manifest["physics_identity"], "stamped_physics_identity": manifest["physics_identity"]}
    if manifest["npz_sha256"] != bindings["npz_sha256"]:
        raise ValueError("指紋小檔對應的 npz 與 manifest 綁定不同")
    for field, value in bindings.items():
        if document[field] != value:
            raise ValueError(f"指紋小檔綁定不同：{field}")
    return document


def save_operators_stamp(npz_path: Path, operators: FullOperators, *, rulers: HoldoutRulers) -> Path:
    """補指紋的 Python 入口：原身分、網格、座標、面片、空氣、完整驗證收據全過才獨佔寫檔。

    建模腳本建完並存好合格收據後可直接呼叫；已存在的相同內容原樣回傳，不同內容拒絕覆寫。
    """
    from aosr.physics.fem_reduced_check import points_hex
    from aosr.physics.fem_reduced_receipt import load_validated_reduced

    model = load_validated_reduced(
        npz_path, rulers=rulers, expected_mesh_hash=operators.mesh_hash,
        expected_physics_identity=operators.physics_identity,
        expected_source_points=points_hex(operators.source_points),
        expected_receiver_points=points_hex(operators.receiver_points))
    if model.physics_identity != operators.physics_identity or model.patch_keys != operators.patch_keys:
        raise ValueError("補指紋時替身的物理身分或面片與完整模型不同")
    # 空氣換了網格雜湊不變：錯的空氣寫成正式指紋，之後正確的方案反而補不了、沿用不了（3c 5）。
    if model.density_kg_m3 != operators.density_kg_m3 or model.sound_speed_m_s != operators.sound_speed_m_s:
        raise ValueError("補指紋時替身的空氣條件（密度或聲速）跟完整模型不同")
    # 斜牆換材質網格雜湊不變：替身記的斜牆阻抗要逐層逐頻等於這份完整模型的，不然指紋會綁到別的斜牆。
    if (model.fixed_layers, model.fixed_impedances) != fixed_fields(operators, model.frequencies_hz):
        raise ValueError("補指紋時替身的斜牆（固定圖層）材質跟完整模型的不同")
    manifest = _checked_manifest(npz_path)
    if manifest["physics_identity"] != operators.physics_identity:
        raise ValueError("補指紋時 manifest 的物理身分與完整模型不同")
    document: dict[str, object] = {
        "format_version": OPERATORS_FORMAT_VERSION, "manifest_sha256": _sha(_canonical(manifest)),
        "npz_sha256": manifest["npz_sha256"], "physics_identity": model.physics_identity,
        "stamped_physics_identity": operators.physics_identity, "operators_digest": operators_digest(operators)}
    if model.fixed_layers:  # 長方體的指紋小檔不多這一格，逐位照舊
        document["fixed_sha256"] = fixed_digest(model)
    target = operators_path(npz_path)
    try:
        publish_exclusive(target, (json.dumps(document, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False)
                                   + "\n").encode("utf-8"))
    except FileExistsError:
        if load_operators_stamp(npz_path) != document:
            raise ValueError("指紋小檔內容不同，不覆寫") from None
    return target


def fixed_digest(model: ReducedModel) -> str:
    """替身記的斜牆（固定圖層）名字與逐頻阻抗的摘要；指紋小檔記它，靠指紋沿用時拿來跟替身本身比。"""
    return _sha(_canonical(_fixed_document(model)))


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(document: dict[str, object]) -> bytes:
    return json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def matrices_digest(matrices: ReducedMatrices) -> str:
    """模型內容摘要：五個小矩陣照固定順序，各取 C 順序位元組的 SHA-256（同 manifest 逐陣列那一格的算法），
    再把五個十六進位串接起來 SHA-256 一次。驗證報告與驗證收據靠它綁到被驗的那一份替身。"""
    digest = hashlib.sha256()
    for name in _ARRAYS:
        digest.update(_sha(np.ascontiguousarray(getattr(matrices, name)).tobytes()).encode())
    if matrices.fixed_boundary is not None:  # 非長方形房間的斜牆；沒有斜牆時摘要逐位照舊
        digest.update(_sha(np.ascontiguousarray(matrices.fixed_boundary).tobytes()).encode())
    return digest.hexdigest()


def computation_digest(model: ReducedModel) -> str:
    """計算條件指紋：小矩陣摘要、頻率軸逐點 ``float.hex()``（照順序）、密度與聲速的 ``float.hex()``、喇叭與座位名照順序、
    網格雜湊、物理身分、輸入雜湊，正規 JSON 做 SHA-256（#983，顧問 #967）。

    驗證報告在驗證當下用被驗的模型算這一格，寫收據時對載入的模型重算比對：矩陣相同、頻率軸或空氣或喇叭座位序不同的
    替身寫不成同一份報告的收據。綁住的是實際欄位本身；``input_hash`` 只是出身之一，它是從 manifest 抄進來的字串，
    不能拿它代替頻率軸與空氣。"""
    document: dict[str, object] = {
        "matrices_digest": matrices_digest(model.matrices),
        "frequencies_hex": [float(value).hex() for value in model.frequencies_hz],
        "density_hex": float(model.density_kg_m3).hex(), "speed_hex": float(model.sound_speed_m_s).hex(),
        "source_names": list(model.source_names), "receiver_names": list(model.receiver_names),
        "mesh_hash": model.mesh_hash, "physics_identity": model.physics_identity, "input_hash": model.input_hash}
    if model.patch_keys != boundary_patches():
        document["patches"] = _patch_document(model.patch_keys)
    if model.fixed_layers:
        document["fixed"] = _fixed_document(model)
    return _sha(_canonical(document))


def _fixed_document(model: ReducedModel) -> dict[str, object]:
    """固定圖層（斜牆）的名字與逐頻阻抗（實虛部 hex，硬牆為 None）。"""
    return {"layers": list(model.fixed_layers),
            "impedances_hex": [[None if value is None else [complex(value).real.hex(), complex(value).imag.hex()]
                                for value in row] for row in model.fixed_impedances]}


def _fixed_from(document: dict[str, object], axis: int) -> tuple[tuple[str, ...], tuple[tuple[complex | None, ...], ...]]:
    raw = document.get("fixed")
    if raw is None:
        return (), ()
    if (not isinstance(raw, dict) or not isinstance(raw.get("layers"), list) or not raw["layers"]
            or not isinstance(raw.get("impedances_hex"), list) or len(raw["impedances_hex"]) != len(raw["layers"])):
        raise ValueError("替身 manifest 固定圖層格式不符")
    rows = []
    for row in raw["impedances_hex"]:
        if not isinstance(row, list) or len(row) != axis:
            raise ValueError("替身 manifest 固定圖層阻抗列長度與頻率軸不同")
        rows.append(tuple(None if cell is None else complex(float.fromhex(str(cell[0])), float.fromhex(str(cell[1])))
                          for cell in row))
    return tuple(str(name) for name in raw["layers"]), tuple(rows)


def _round_document(item: GreedyRound) -> dict[str, object]:
    """一輪的建模帳；``singular`` 只在為真時寫（3c 8 補）：沒遇到奇異候選的跟舊版逐位同形，舊檔沒有這一格讀回當成 False。"""
    document: dict[str, object] = dict(vars(item))
    if not item.singular:
        del document["singular"]
    return document


def _ledger_document(ledger: BuildLedger) -> dict[str, object]:
    return {"full_solves": ledger.full_solves, "snapshots": ledger.snapshots, "rank": ledger.rank,
            "rounds": [_round_document(item) for item in ledger.rounds], "stop_reason": ledger.stop_reason,
            "seconds": dict(ledger.seconds), "settings": ledger.settings.model_dump(mode="json")}


def save_reduced(model: ReducedModel, npz_path: Path, *, bind_training_note: bool = True) -> Path:
    """寫 npz 與 manifest，回 manifest 路徑。

    預設標記必須綁定訓練說明；考卷準備沒有訓練說明的替身時，才明確關閉這個標記。
    陣列 dtype 或形狀不合（見 :func:`_required`）、或兩個檔有任何一個已經在，就在寫任何東西之前報錯，不覆寫；
    只有 npz、沒有 manifest 是上一次沒做完，先清掉那份 npz 再寫（3c 6 補）。

    保護範圍（G戊 Fable M2）：一個 stage（一份替身的存放資料夾）只有一個寫者。兩個行程同時存同一路徑不在保護範圍——
    其中一個可能把另一個剛發布、manifest 還沒發布的 npz 當成沒做完清掉；不加鎖，靠呼叫端一次建模一個專屬資料夾。
    """
    target = manifest_path(npz_path)
    arrays: dict[str, NDArray[np.generic]] = {
        name: np.ascontiguousarray(getattr(model.matrices, name)) for name in _ARRAYS}
    checked_patch_keys(model.patch_keys)
    _check_arrays(arrays, len(model.source_names), len(model.receiver_names), model.ledger.rank, len(model.patch_keys))
    fixed = model.matrices.fixed_boundary
    if (fixed is None) != (not model.fixed_layers):
        raise ValueError("替身的固定圖層名與固定圖層矩陣要一起有或一起沒有")
    if (len(model.fixed_impedances) != len(model.fixed_layers)
            or any(len(row) != len(model.frequencies_hz) for row in model.fixed_impedances)):
        raise ValueError(f"替身的固定圖層阻抗要每一面斜牆一列、每列跟頻率軸一樣長（{len(model.fixed_layers)} 面、"
                         f"{len(model.frequencies_hz)} 個頻點）")
    if fixed is not None:
        rank = model.ledger.rank
        if fixed.dtype != _FLOAT or fixed.shape != (len(model.fixed_layers), rank, rank):
            raise ValueError(f"替身陣列 fixed_boundary 必須是 {_FLOAT} {(len(model.fixed_layers), rank, rank)}")
        arrays["fixed_boundary"] = np.ascontiguousarray(fixed)
    if npz_path.exists() and not target.exists():
        # npz 已發布、manifest 還沒發布之間行程被砍（3c 6 補）：沒有 manifest 的 npz 讀不進來、沒有收據指得到，是沒做完，清掉重做。
        # 這裡假設同一個 stage 只有一個寫者（見上面說明），別的行程正在寫的 npz 也會被清掉。
        npz_path.unlink()
    for path in (npz_path, target):
        if path.exists():
            raise FileExistsError(f"替身檔已存在，不覆寫：{path}")
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **arrays)
    payload = buffer.getvalue()
    document: dict[str, object] = {
        "format_version": _format_version(model),
        "patches": _patch_document(model.patch_keys),
        "mesh_patches_sha256": _mesh_patches_digest(model.mesh_hash, model.patch_keys),
        "source_names": list(model.source_names), "receiver_names": list(model.receiver_names),
        "frequencies_hex": [value.hex() for value in model.frequencies_hz],
        "density_hex": float(model.density_kg_m3).hex(), "speed_hex": float(model.sound_speed_m_s).hex(),
        "mesh_hash": model.mesh_hash, "physics_identity": model.physics_identity,
        "input_hash": model.input_hash, "ledger": _ledger_document(model.ledger),
        **({"fixed": _fixed_document(model)} if model.fixed_layers else {}),
        **({"build_points": _points_document(model)} if model.build_points() is not None else {}),
        **({"training_groups_sha256": list(model.training_group_digests)}
           if model.training_group_digests is not None else {}),
        "arrays": {name: {"dtype": str(array.dtype), "shape": list(array.shape), "sha256": _sha(array.tobytes())}
                   for name, array in arrays.items()},
        "npz_sha256": _sha(payload),
    }
    if bind_training_note:
        document[TRAINING_BINDING_FIELD] = TRAINING_BINDING_REQUIRED
    document[_DIGEST_FIELD] = _sha(_canonical(document))
    text = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"
    publish_exclusive(npz_path, payload)
    try:
        publish_exclusive(target, text.encode("utf-8"))
    except BaseException:
        npz_path.unlink()  # 這一次剛發布的 npz；manifest 沒寫成就一起收掉，同一路徑可以重試
        raise
    return target


def _has_corner_patches(keys: PatchKeys) -> bool:
    return any(isinstance(surface, CornerWall) for surface, _ in keys)


def _format_version(model: ReducedModel) -> int:
    """帶斜牆面片寫版本 4；只帶固定圖層（斜牆）寫版本 3；其餘照舊版本 2。"""
    if _has_corner_patches(model.patch_keys):
        return CORNER_PATCHES_FORMAT_VERSION
    return FIXED_LAYERS_FORMAT_VERSION if model.fixed_layers else FORMAT_VERSION


def _training_groups_from(document: dict[str, object]) -> tuple[str, ...] | None:
    """舊 manifest 缺單組身分就維持 None；有記就核格式，整格已由 manifest 摘要綁定。"""
    if "training_groups_sha256" not in document:
        return None
    raw = document["training_groups_sha256"]
    if not isinstance(raw, list) or not raw or not all(_is_sha(value) for value in raw):
        raise ValueError("替身 manifest 的訓練組身分格式不符")
    return tuple(str(value) for value in raw)


def _points_document(model: ReducedModel) -> dict[str, dict[str, list[str]]]:
    """建模那份的喇叭與座位座標（3c 2）；沒記的替身不寫這一格，原檔逐位照舊。"""
    points = model.build_points()
    assert points is not None
    return {"sources": {name: list(points[0][name]) for name in model.source_names},
            "receivers": {name: list(points[1][name]) for name in model.receiver_names}}


def _points_from(document: dict[str, object], kind: str, names: tuple[str, ...]) -> dict[str, PointHex] | None:
    """manifest 記的建模座標，照名字順序；沒記是 None，記了就要每個名字三個正規化的有限 ``float.hex()``。"""
    raw = document.get("build_points")
    if raw is None:
        return None
    points = raw.get(kind) if isinstance(raw, dict) else None
    if not isinstance(points, dict) or set(points) != set(names):
        raise ValueError("替身 manifest 的建模座標格式不符或名字跟喇叭、座位不同")
    found: dict[str, PointHex] = {}
    for name in names:
        value = points[name]
        if (not isinstance(value, list) or len(value) != len(("x", "y", "z"))
                or not all(isinstance(item, str) and _is_finite_hex(item) for item in value)):
            raise ValueError(f"替身 manifest 的建模座標 {name} 不是三個有限的 float.hex")
        found[name] = (str(value[0]), str(value[1]), str(value[2]))
    return found


def _is_finite_hex(text: str) -> bool:
    try:
        number = float.fromhex(text)
    except (ValueError, OverflowError):
        return False
    return math.isfinite(number) and number.hex() == text


def _checked_manifest(npz_path: Path) -> dict[str, object]:
    document = json.loads(manifest_path(npz_path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("format_version") not in (
            1, FORMAT_VERSION, FIXED_LAYERS_FORMAT_VERSION, CORNER_PATCHES_FORMAT_VERSION):
        raise ValueError("替身 manifest 格式版本不符")
    recorded = document.pop(_DIGEST_FIELD, None)
    if recorded != _sha(_canonical(document)):
        raise ValueError("替身 manifest 內容雜湊不符")
    version = document["format_version"]
    if version != CORNER_PATCHES_FORMAT_VERSION and ("fixed" in document) != (version == FIXED_LAYERS_FORMAT_VERSION):
        raise ValueError(f"替身 manifest 格式版本不符：帶斜牆（固定圖層）的檔是版本 {FIXED_LAYERS_FORMAT_VERSION}，"
                         "其餘的不准帶")
    if document["format_version"] == 1:
        if document.get("walls") != [wall.wall_name() for wall in Wall.all()]:
            raise ValueError("替身 manifest 牆序不符")
    else:
        keys = _manifest_patches(document)
        if document.get("mesh_patches_sha256") != _mesh_patches_digest(str(document["mesh_hash"]), keys):
            raise ValueError("替身 manifest 面片清單與網格綁定不符")
    return document


def _arrays(npz_path: Path, document: dict[str, object]) -> dict[str, NDArray[np.generic]]:
    payload = npz_path.read_bytes()
    if document.get("npz_sha256") != _sha(payload):
        raise ValueError("替身 npz 整份雜湊不符")
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            names = (*_ARRAYS, "fixed_boundary") if "fixed" in document else _ARRAYS
            arrays = {name: np.ascontiguousarray(archive[name]) for name in names}
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise ValueError("替身 npz 讀不開") from exc
    recorded = document.get("arrays")
    for name, array in arrays.items():
        entry = recorded.get(name) if isinstance(recorded, dict) else None
        if entry != {"dtype": str(array.dtype), "shape": list(array.shape), "sha256": _sha(array.tobytes())}:
            raise ValueError(f"替身陣列 {name} 雜湊、型別或形狀不符")
    return arrays


def _ledger(document: dict[str, object]) -> BuildLedger:
    data = document["ledger"]
    if not isinstance(data, dict):
        raise ValueError("替身 manifest 建模帳格式不符")
    return BuildLedger(
        full_solves=int(data["full_solves"]), snapshots=int(data["snapshots"]), rank=int(data["rank"]),
        rounds=tuple(GreedyRound(**item) for item in data["rounds"]), stop_reason=str(data["stop_reason"]),
        seconds={str(key): float(value) for key, value in data["seconds"].items()},
        settings=ReducedModelSettings.model_validate(data["settings"]))


def load_reduced(npz_path: Path, *, expected_mesh_hash: str | None = None,
                 expected_physics_identity: str | None = None,
                 expected_patch_keys: PatchKeys | None = None) -> ReducedModel:
    """核 manifest、整份 npz、逐陣列雜湊；v1 補回六個整面鍵，v2 核面片與網格綁定；呼叫端可另核網格、物理身分與面片序，不符拒收。"""
    document = _checked_manifest(npz_path)
    keys = _manifest_patches(document)
    if expected_patch_keys is not None and keys != expected_patch_keys:
        raise ValueError("替身的面片清單跟這次的網格不同")
    arrays = _arrays(npz_path, document)
    if expected_mesh_hash is not None and document["mesh_hash"] != expected_mesh_hash:
        raise ValueError("替身的網格雜湊跟這次的網格不同")
    if expected_physics_identity is not None and document["physics_identity"] != expected_physics_identity:
        raise ValueError("替身的物理身分跟這次的不同")
    frequencies = document["frequencies_hex"]
    if not isinstance(frequencies, list):
        raise ValueError("替身 manifest 頻率軸格式不符")
    source_names = tuple(str(name) for name in _list(document, "source_names"))
    receiver_names = tuple(str(name) for name in _list(document, "receiver_names"))
    ledger = _ledger(document)
    # 逐陣列雜湊已核過 manifest 記的 dtype／形狀等於實際陣列；這裡再比必須的那一套，不符就拒收、不轉型。
    _check_arrays(arrays, len(source_names), len(receiver_names), ledger.rank, len(keys))
    fixed_layers, fixed_impedances = _fixed_from(document, len(frequencies))
    fixed = arrays.get("fixed_boundary")
    if fixed is not None and (fixed.dtype != _FLOAT or fixed.shape != (len(fixed_layers), ledger.rank, ledger.rank)):
        raise ValueError("替身陣列 fixed_boundary 型別或形狀不符")
    return ReducedModel(
        matrices=ReducedMatrices(
            stiffness=_floats(arrays["stiffness"]), mass=_floats(arrays["mass"]),
            boundary=_floats(arrays["boundary"]), sources=_complexes(arrays["sources"]),
            receivers=_floats(arrays["receivers"]),
            fixed_boundary=None if fixed is None else _floats(fixed)),
        source_names=source_names, receiver_names=receiver_names,
        frequencies_hz=tuple(float.fromhex(str(value)) for value in frequencies),
        density_kg_m3=float.fromhex(str(document["density_hex"])),
        sound_speed_m_s=float.fromhex(str(document["speed_hex"])),
        mesh_hash=str(document["mesh_hash"]), physics_identity=str(document["physics_identity"]),
        input_hash=str(document["input_hash"]), ledger=ledger, patch_keys=keys,
        fixed_layers=fixed_layers, fixed_impedances=fixed_impedances,
        source_points=_points_from(document, "sources", source_names),
        receiver_points=_points_from(document, "receivers", receiver_names),
        training_group_digests=_training_groups_from(document))


def _floats(array: NDArray[np.generic]) -> NDArray[np.float64]:
    """型別已由 :func:`_check_arrays` 核過；這裡只給型別檢查器看，不是轉型。"""
    if array.dtype != _FLOAT:
        raise ValueError(f"替身陣列必須是 float64，收到 {array.dtype}")
    return np.asarray(array, dtype=np.float64)


def _complexes(array: NDArray[np.generic]) -> NDArray[np.complex128]:
    if array.dtype != _COMPLEX:
        raise ValueError(f"替身陣列必須是 complex128，收到 {array.dtype}")
    return np.asarray(array, dtype=np.complex128)


def _list(document: dict[str, object], key: str) -> list[object]:
    value = document[key]
    if not isinstance(value, list):
        raise ValueError(f"替身 manifest 的 {key} 格式不符")
    return value


def _patch_document(keys: PatchKeys) -> list[list[str]]:
    return [[wall.wall_name(), zone] for wall, zone in keys]


def _mesh_patches_digest(mesh_hash: str, keys: PatchKeys) -> str:
    return _sha(_canonical({"mesh_hash": mesh_hash, "patches": _patch_document(keys)}))


def _manifest_patches(document: dict[str, object]) -> PatchKeys:
    """manifest 的面片清單；角名（斜牆分區面片）只有版本 4 收，版本 4 一定要有斜牆面片。"""
    if document["format_version"] == 1:
        return boundary_patches()
    raw = document.get("patches")
    if not isinstance(raw, list):
        raise ValueError("替身 manifest 面片清單格式不符")
    corners_allowed = document["format_version"] == CORNER_PATCHES_FORMAT_VERSION
    keys = []
    for item in raw:
        surface = surface_of(item[0]) if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str) else None
        if (surface is None or not isinstance(item[1], str)
                or (isinstance(surface, CornerWall) and not corners_allowed)):
            raise ValueError("替身 manifest 面片清單格式不符")
        keys.append((surface, item[1]))
    checked = checked_patch_keys(tuple(keys))
    if corners_allowed and not _has_corner_patches(checked):
        raise ValueError(f"替身 manifest 格式版本不符：版本 {CORNER_PATCHES_FORMAT_VERSION} 是帶斜牆面片的檔，這一份沒有")
    return checked
