"""#2080 驗收第 4 條（本機重考卷，雲端不收）：兩份第三階段搜尋同時跑、共用同一份替身——不重建、不互相寫壞。

兩張卡各跑一份時，兩份讀的是同一個替身格子（同房間、同切法）。這一支用真的命令列（``python -m aosr.gradient.cli start``，
處理器雙精度、小房間替身，夾具同 ``test_material_gradient_cli``）同時開兩份起點不同的搜尋，核：
1. 兩份都跑完（離開碼 0），各寫在自己的資料夾；
2. 替身格子裡每一個檔逐位不變（搜尋只讀替身）；
3. 每一份的資料夾名、帳本（扣掉每列秒數）與結果檔（扣掉含秒數的兩本帳雜湊）跟「自己單獨跑一次」逐位相同。

卡號只在顯卡上才有；這一支不碰顯卡，考的是「同一份替身給兩支行程同時讀」這一層。兩張卡上的同一個輸入
換卡逐位相同（驗收第 5 條）要等第二張卡裝上：``slow_gradient_two_cards.py``。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient import material_gradient_ledger as ledger
from tests.engine._six_search_cli_case import model as model, operators as operators
from tests.engine.test_material_gradient import CASES
from tests.engine.test_material_gradient_cli import PRESET_TEXT, WAIT_S, _env, _inputs, _run, _start_args, _surrogates
from tests.engine.test_material_gradient_loop import _without_seconds

Record = dict[str, object]
STARTS = {"two_rigid": PRESET_TEXT,
          "all_lined": ",".join("none" if preset is None else preset for preset in CASES["all_lined"])}


def _digest(folder: Path) -> dict[str, str]:
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def _only_folder(root: Path) -> Path:
    (folder,) = [path for path in root.iterdir() if not path.name.startswith(".")]
    return folder


def _outcome(root: Path) -> Record:
    folder = _only_folder(root)
    result = cast(Record, json.loads((folder / "result.json").read_text(encoding="utf-8")))
    return {"folder": folder.name,
            "ledger": _without_seconds(ledger.read_ledger(folder / "ledger.jsonl")[1]),
            "result": {key: value for key, value in result.items() if key not in ("ledger_sha256", "template_ledger_sha256")}}


def test_two_searches_share_one_surrogate_side_by_side(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """抓同時跑的兩份搜尋去寫替身格子、寫進對方的資料夾、或同時跑的帳本跟單獨跑的不同。"""
    _inputs(tmp_path)
    _surrogates(tmp_path, request, "base")
    slot = tmp_path / "good"
    before = _digest(slot)
    processes = {name: subprocess.Popen(_start_args(tmp_path, tmp_path / f"together-{name}", presets=presets), cwd=tmp_path,
                                        env=_env(tmp_path), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                 for name, presets in STARTS.items()}
    finished = {name: (process.communicate(timeout=WAIT_S), process.returncode) for name, process in processes.items()}
    for name, ((_, stderr), code) in finished.items():
        assert code == 0, f"{name}：{stderr}"
    assert _digest(slot) == before
    for name, presets in STARTS.items():
        alone = _run(tmp_path, _start_args(tmp_path, tmp_path / f"alone-{name}", presets=presets))
        assert alone["code"] == 0, alone["stderr"]
    together = {name: _outcome(tmp_path / f"together-{name}") for name in STARTS}
    assert together["two_rigid"]["folder"] != together["all_lined"]["folder"]
    for name in STARTS:
        assert together[name] == _outcome(tmp_path / f"alone-{name}"), name
    assert _digest(slot) == before
