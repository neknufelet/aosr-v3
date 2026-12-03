"""算固定材料核對那一道的程式身分（#1142），住在核對閉包外面（Astra 補審第九批 #1146 r1-1）。

建替身的行程要在載入核對那幾支程式「之前」先量一次身分：數字是這個行程載入的那一份程式算的，量的卻是磁碟；
放在 ``fixed_candidates`` 裡，一 import 它就先載入了閉包，量到的可能已經是之後換上去的那一份。這一檔只引入掃原始碼的工具
（``aosr.reporting.import_closure`` 照路徑掃，不載入）。量的時候閉包裡已經載入的只剩幾個套件入口檔、``aosr.runtime``、
``aosr.config.material_gradient``（建替身那一檔開頭就引入）與掃描工具自己，核對的判決、完整解、替身求值、比對、阻抗鏈都還沒載入；
清單由 ``test_fixed_check_identity_first.py`` 釘住。"""
from __future__ import annotations

from pathlib import Path
from typing import Final

CHECK_ENTRY_MODULE: Final = "aosr.gradient.fixed_candidates"


def check_code_identity(*, package_root: Path | None = None) -> str:
    """算這一道核對的程式與環境的身分（#1142）：核對那一支（``fixed_candidates``）的靜態引入閉包（判決、完整解、替身求值、比對、阻抗鏈都在裡面）
    的程式、閉包經 ``config_path`` 讀的資料檔、執行環境；收法照有限元素分片的身分（:func:`aosr.reporting.fem_identity.
    fem_identity`）。建替身寫進核對紀錄、開跑比：不同就重核（物理身分不收替身求值與比對那幾支）。"""
    import hashlib

    from aosr.reporting.import_closure import environment_digest, feed_segment, import_code_digest, scan_import_closure

    root = package_root if package_root is not None else Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    feed_segment(digest, b"code", import_code_digest(root, CHECK_ENTRY_MODULE).encode())
    for name in scan_import_closure(root, CHECK_ENTRY_MODULE)[0].data_files:
        feed_segment(digest, b"data:" + name.encode(), (root / "config" / "data" / name).read_bytes())
    feed_segment(digest, b"environment", environment_digest().encode())
    return "fixcheck-v1:" + digest.hexdigest()
