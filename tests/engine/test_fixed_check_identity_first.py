"""建替身量「算固定材料核對的程式身分」要在載入核對那幾支程式之前（Astra 往前補審第九批 #1146 r1-1，2026-12-02）。

修前身分在 ``_open`` 裡量，那時建模行程已經載入了驗證程式：載入後、量之前主線換了程式，數字是舊版算的、紀錄記的卻是
新版的身分，開跑就沿用舊版的判決（Astra 重現：舊版 0.000 dB、新版 0.040 dB，門檻 0.011 dB）。
這裡開一個乾淨的子行程，第一次量身分時記下核對閉包裡的模組有沒有已經載入。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins

# 量的那一刻閉包裡准已經載入的：套件入口檔、``runtime``、建替身那一檔開頭引入的 ``config.material_gradient`` 與掃描工具自己。
# 核對本身（判決、完整解、替身求值、比對、阻抗鏈）一支都不准在裡面；這份清單多了一支就紅，要先想清楚它為什麼得先載入。
ALREADY_LOADED = ("aosr", "aosr.config", "aosr.config.material_gradient", "aosr.gradient", "aosr.reporting",
                  "aosr.reporting.import_closure", "aosr.runtime")

PROBE = """
import argparse, json, sys
from pathlib import Path
from aosr.gradient import check_identity, surrogate_build
from aosr.reporting.import_closure import scan_import_closure

seen = []
real = check_identity.check_code_identity

def measured(**kwargs):
    closure = scan_import_closure(Path(check_identity.__file__).resolve().parents[1], check_identity.CHECK_ENTRY_MODULE)[0]
    seen.append(sorted(name for name in closure.modules if name in sys.modules))
    return real(**kwargs)

class Stop(Exception):
    pass

def stop(args, code_identity=None):
    seen.append({"handed": code_identity is not None})
    raise Stop

check_identity.check_code_identity = measured
surrogate_build._open = stop
try:
    surrogate_build.build(argparse.Namespace())
except Stop:
    pass
print(json.dumps(seen))
"""


def test_the_build_measures_the_check_code_before_loading_it(tmp_path: Path) -> None:
    env = forward_cpu_pins(child_process_env(threads=1))
    env["TMPDIR"] = str(tmp_path)
    done = subprocess.run([sys.executable, "-c", PROBE], env=env, cwd=Path(__file__).resolve().parents[2],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen == [sorted(ALREADY_LOADED), {"handed": True}], seen
