"""畫面考卷用來抄結果的假計算行程。"""
from __future__ import annotations

import sys
from pathlib import Path

from aosr.reporting.result import SchemeResult, save_result


def _copy_runner(tmp_path: Path, result: SchemeResult, *, wait: bool = False) -> tuple[str, ...]:
    """假計算：需要等待時由考卷放行，再把考卷結果抄到 --out。"""
    source = tmp_path / "fixture-result.json"
    save_result(result, source)
    script = tmp_path / "copy-result.py"
    release = tmp_path / "release"
    script.write_text("import shutil,sys,time\nfrom pathlib import Path\n"
                      f"while {wait!r} and not Path({str(release)!r}).is_file():\n    time.sleep(0.02)\n"
                      f"shutil.copyfile({str(source)!r}, sys.argv[sys.argv.index('--out') + 1])\n")
    return (sys.executable, str(script))
