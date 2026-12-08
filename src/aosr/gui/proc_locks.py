"""讀核心公布的 /proc/locks 並比對檔案或資料夾的 inode 有沒有行程拿著 FLOCK（從不呼叫 flock）。

``search_view``（查搜尋資料夾有沒有計算行程）與 ``zone_design``（查「換到一半」紀錄的寫入行程還活著沒）
共用這一套解析，不另寫第二套。前提：網頁伺服器與被查的行程在同一台機器、同一個行程命名空間，且檔案在
本機檔案系統上。
"""
from __future__ import annotations

import os
from pathlib import Path


def read_proc_locks() -> str:
    """讀核心公布的鎖清單（/proc/locks）；從不呼叫 flock。"""
    return Path("/proc/locks").read_text(encoding="ascii")


def has_flock(stat: os.stat_result, locks: str) -> bool:
    """這份 /proc/locks 清單裡有沒有行程已拿到 ``stat`` 對應 inode（st_dev、st_ino）的 FLOCK。"""
    target = (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino)
    for line in locks.splitlines():
        fields = line.split()
        # 等待鎖的列多一個 ->；那不是已拿到的鎖。
        if len(fields) < 6 or fields[1] != "FLOCK":
            continue
        major, minor, inode = fields[5].split(":")
        if (int(major, 16), int(minor, 16), int(inode)) == target:
            return True
    return False
