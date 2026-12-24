"""#2080 驗收第 4 條（本機重考卷，雲端不收）：兩份第三階段搜尋同時跑、共用同一份替身——不重建、不互相寫壞。

兩張卡各跑一份時，兩份讀的是同一個替身格子（同房間、同切法）。這一支用真的命令列（``python -m aosr.gradient.cli start``，
處理器雙精度、小房間替身，夾具同 ``test_material_gradient_cli``，換樣板段開一輪見 ``_gradient_template_case``）同時開兩份
起點不同的搜尋，核：
1. 兩份都跑完（離開碼 0），各寫在自己的資料夾；
2. 替身格子裡每一個檔逐位不變（搜尋只讀替身）；
3. 每一份的資料夾名、主帳、換樣板帳與結果檔（只扣掉秒數與含秒數的雜湊）跟「自己單獨跑一次」決定相同、
   數值相等（``_gradient_outcomes`` 的比法）；
4. 拿這一次真的跑出來的帳造錯（缺檔、改停止原因、改數值、數值變空），比較器每一種都抓得到。

共讀替身是 #2080 之前就有的能力：這一支在改動前的主線上也綠，是控制組，不是這一票的先紅後綠。
卡號只在顯卡上才有；這一支不碰顯卡，考的是「同一份替身給兩支行程同時讀」這一層。同一個輸入換卡決定相同
（驗收第 5 條）要等第二張卡裝上：``slow_gradient_two_cards.py``。
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient.search_documents import file_sha256
from tests.engine._gradient_outcomes import (
    LEDGER, RESULT, TEMPLATES, Record, assert_same, checked_outcome, digest, only_folder, outcome,
)
from tests.engine._gradient_template_case import SETTINGS, STARTS, write_inputs
from tests.engine._probe_jax_cache import slow_jax_cache as slow_jax_cache
from tests.engine._six_search_cli_case import model as model, operators as operators
from tests.engine.test_material_gradient_cli import WAIT_S, _env, _run, _start_args, _surrogates


def _forge(source: Path, target: Path, name: str, change: Record) -> Path:
    """抄一份真的帳，把 ``name`` 最後一列（結果檔就是整份）換掉那幾格，雜湊跟著重記——只剩內容不同。"""
    shutil.copytree(source, target)
    folder = only_folder(target)
    lines = (folder / name).read_text(encoding="utf-8").splitlines()
    lines[-1] = json.dumps({**cast(Record, json.loads(lines[-1])), **change}, ensure_ascii=False)
    (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = cast(Record, json.loads((folder / RESULT).read_text(encoding="utf-8")))
    result["template_ledger_sha256"] = file_sha256(folder / TEMPLATES)
    (folder / RESULT).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return target


def _assert_forgeries_are_caught(directory: Path, source: Path) -> None:
    """不管對照組的數值有沒有相等，錯帳都要紅（數值改掉那一種只在對照組相等時才認得出來）。"""
    real = outcome(source)
    noisy = cast(Record, {**real, "result": {**cast(Record, real["result"]), "value": 1.0}})
    for index, (name, change) in enumerate(((TEMPLATES, {"stop_reason": "換樣板輪數到上限（假的）"}), (TEMPLATES, {"value": None}),
                                            (TEMPLATES, {"candidate": "x0->none"}),
                                            (RESULT, {"stop_reason": "假的"}))):
        forged = outcome(_forge(source, directory / f"forged-{index}", name, cast(Record, change)))
        for control in ((real, real), (real, noisy)):
            with pytest.raises(AssertionError):
                assert_same(forged, real, control, name)
    for index, change in enumerate(({"value": None}, {"template_rounds": True})):  # 每一份都這樣錯，互相比也看不出來
        with pytest.raises(AssertionError, match="正式讀檔"):
            outcome(_forge(source, directory / f"unreadable-{index}", RESULT, cast(Record, change)))
    changed = outcome(_forge(source, directory / "forged-number", TEMPLATES, {"value": 123.0}))
    with pytest.raises(AssertionError, match="數值相等"):
        assert_same(changed, real, (real, real), "數值")
    for name in (LEDGER, TEMPLATES, RESULT):
        shutil.copytree(source, directory / f"without-{name}")
        (only_folder(directory / f"without-{name}") / name).unlink()
        with pytest.raises(AssertionError, match=f"少了 {name}"):
            outcome(directory / f"without-{name}")


def test_two_searches_share_one_surrogate_side_by_side(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """抓同時跑的兩份搜尋去寫替身格子、寫進對方的資料夾、或同時跑的帳本跟單獨跑的不同。"""
    write_inputs(tmp_path)
    _surrogates(tmp_path, request, "base")
    slot = tmp_path / "good"
    before = digest(slot)
    processes = {name: subprocess.Popen(_start_args(tmp_path, tmp_path / f"together-{name}", presets=presets, settings=SETTINGS),
                                        cwd=tmp_path, env=_env(tmp_path), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                 for name, presets in STARTS.items()}
    finished = {name: (process.communicate(timeout=WAIT_S), process.returncode) for name, process in processes.items()}
    for name, ((_, stderr), code) in finished.items():
        assert code == 0, f"{name}：{stderr}"
    assert digest(slot) == before
    for name, presets in STARTS.items():
        done = _run(tmp_path, _start_args(tmp_path, tmp_path / f"alone-{name}", presets=presets, settings=SETTINGS))
        assert done["code"] == 0, done["stderr"]
    together = {name: checked_outcome(tmp_path / f"together-{name}") for name in STARTS}
    assert together["two_rigid"]["folder"] != together["all_lined"]["folder"]
    for name in STARTS:
        alone = checked_outcome(tmp_path / f"alone-{name}")
        assert_same(together[name], alone, (alone, alone), f"{name} 同時跑對單獨跑")
    assert digest(slot) == before
    _assert_forgeries_are_caught(tmp_path, tmp_path / "together-two_rigid")
