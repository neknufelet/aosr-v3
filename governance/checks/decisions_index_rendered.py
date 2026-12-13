"""決策紙總目錄必須等於重生結果。"""
from __future__ import annotations

import sys

from governance.exit_codes import run
from governance.render_decisions import problems, targets

if __name__ == "__main__":
    sys.exit(run(problems, description="決策紙總目錄必須等於重生結果", targets=targets))
