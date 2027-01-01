"""每一次計算自己的一句短備註（#2263）：給人認是哪一份用的，不進方案、不進結果檔、不進任何指紋。

放在資料目錄的 ``run-notes/<計算代號>.json``。鍵是計算代號（每次計算一個、不重複），不是方案名：同名方案刪掉重算，
不會接到上一份的備註。封存與救回不動這個資料夾，救回來備註還在。
備註只住在這個資料夾裡：資料夾或側檔被換成連到別處的連結時，不跟過去讀、也不寫到那裡。
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Final

NOTE_DIR: Final = "run-notes"
NOTE_LIMIT: Final = 60
_RUN_ID: Final = re.compile(r"[0-9a-f]{32}")
_JOINER: Final = "\u200d"  # 表情符號靠它接成一個，留著


def _path(data_dir: Path, run_id: str) -> Path:
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("計算代號無效")
    return data_dir / NOTE_DIR / f"{run_id}.json"


def clean_note(value: object) -> str:
    """收成一行字：換行、定位與其他控制字元換成空白，看不見的格式字元（會把整列字序倒過來的那種）與壞掉的半個字拿掉。"""
    if not isinstance(value, str):
        raise ValueError("備註要是文字")
    kept = []
    for char in value:
        kind = unicodedata.category(char)
        if kind in {"Cc", "Zl", "Zp"}:
            kept.append(" ")
        elif kind != "Cs" and (kind != "Cf" or char == _JOINER):
            kept.append(char)
    text = " ".join("".join(kept).split())
    if len(text) > NOTE_LIMIT:
        raise ValueError(f"備註最多 {NOTE_LIMIT} 個字，現在 {len(text)} 個字")
    return text


def read_note(data_dir: Path, run_id: str) -> str:
    """沒寫過、代號不是計算代號、側檔壞掉或是連結，都當成沒有備註：清單不因為一句備註打不開，重寫一次就蓋掉壞的。"""
    try:
        path = _path(data_dir, run_id)
        if path.parent.is_symlink() or path.is_symlink():
            return ""
        document: object = json.loads(path.read_text(encoding="utf-8"))
        return clean_note(document.get("note")) if isinstance(document, dict) else ""
    except (OSError, ValueError):
        return ""


def write_note(data_dir: Path, run_id: str, value: object) -> str:
    """寫暫存檔再換上；收乾淨之後是空的就把側檔拿掉。側檔是連結時換掉的是連結本身，連到的那個檔不動。"""
    text, path = clean_note(value), _path(data_dir, run_id)
    if path.parent.is_symlink():
        raise OSError("備註資料夾是連結，不寫到別處")
    if not text:
        path.unlink(missing_ok=True)
        return ""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"note": text}, ensure_ascii=False))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return text
