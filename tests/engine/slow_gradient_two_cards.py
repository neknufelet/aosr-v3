"""#2080 驗收第 5 條（本機重考卷，雲端不收，要真顯卡）：同一個輸入指定 0 號或 1 號卡，帳本決定相同。

用真的命令列（``python -m aosr.gradient.cli start --device gpu``）跑小房間替身（夾具同 ``test_material_gradient_cli``），
每一跑只用幾秒顯卡。比兩層：
1. 決定：資料夾名（卡號不進搜尋身分）、帳本與結果檔裡每一個不是浮點數的格子（階段、步數、選了哪個樣板、接不接受、
   停在哪）——一律逐格相同。
2. 數值：帳本與結果檔裡的浮點數。對照組是「同一個輸入、不指定卡，連跑兩次」：對照組兩次逐位相同，換卡（或遮罩）那一跑
   也要逐位相同；對照組自己就差末位（顯卡每跑不保證逐位），換卡那一跑只比決定，數值差多少印出來，不設容差。

- ``test_card_zero_matches_no_card``：一張卡就能跑。指定 0 號卡跟不指定比（遮罩不改算法）。
- ``test_either_card_gives_the_same_ledger``：**待裝卡實測**，``nvidia-smi -L`` 列得出兩張才跑，不然跳過。
  0 號、1 號卡同時各跑一份同一個輸入；兩張卡的 JAX 記憶體池上限也要相同（自動分批照它算，上限不同批量就可能不同）。

本機跑請給 ``--basetemp``（例如 ``/tmp/2080-two-cards``）：一跑幾分鐘，別的 pytest 同時開場會把預設暫存根輪掉。
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient import gpu_cards
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient.gpu_cards import select_gpu
from aosr.runtime import configure_gpu_probe
from tests.engine._six_search_cli_case import model as model, operators as operators
from tests.engine.test_material_gradient_cli import WAIT_S, _env, _inputs, _start_args, _surrogates
from tests.engine.test_material_gradient_loop import _without_seconds

Record = dict[str, object]
CARDS = gpu_cards.card_count() or 0
LIMIT_PROBE = "import jax; print(jax.devices()[0].memory_stats()['bytes_limit'])"
# 帳本把位置向量寫成十六進位浮點字串（``theta_hex``，``float.hex()``）：那也是數值、不是決定。
HEX_FLOAT = re.compile(r"-?0x[0-9a-f]+(\.[0-9a-f]*)?p[-+][0-9]+\Z")


def _digest(folder: Path) -> dict[str, str]:
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def _without_floats(value: object) -> object:
    """只留決定：浮點數（含十六進位浮點字串）換成 None（整數、其餘字串、布林、清單長度與鍵照留）。"""
    if isinstance(value, float) or (isinstance(value, str) and HEX_FLOAT.fullmatch(value)):
        return None
    if isinstance(value, dict):
        return {key: _without_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_floats(item) for item in value]
    return value


def _largest_relative_gap(first: object, second: object) -> float:
    """兩份同形狀的紀錄裡，浮點數最大的相對差（只給人看，不當門檻）。"""
    if isinstance(first, str) and isinstance(second, str) and HEX_FLOAT.fullmatch(first) and HEX_FLOAT.fullmatch(second):
        first, second = float.fromhex(first), float.fromhex(second)
    if isinstance(first, float) and isinstance(second, float):
        return abs(first - second) / max(abs(first), abs(second), 1e-300)
    if isinstance(first, dict) and isinstance(second, dict):
        return max((_largest_relative_gap(first[key], second[key]) for key in first.keys() & second.keys()), default=0.0)
    if isinstance(first, list) and isinstance(second, list):
        return max((_largest_relative_gap(x, y) for x, y in zip(first, second, strict=False)), default=0.0)
    return 0.0


def _same_as(subject: Record, control: Record, control_again: Record, label: str) -> None:
    """決定逐格相同；對照組兩次逐位相同時數值也要逐位相同（見檔頭）。"""
    assert _without_floats(subject) == _without_floats(control), label
    assert _without_floats(control_again) == _without_floats(control), "對照組兩次的決定就不同"
    if control_again == control:
        assert subject == control, f"{label}：對照組兩次逐位相同，這一跑卻不同"
    sys.stderr.write(f"{label}：決定相同；浮點最大相對差 {_largest_relative_gap(subject, control):.3g}"
                     f"（對照組兩次 {_largest_relative_gap(control_again, control):.3g}）\n")


def _outcome(root: Path) -> Record:
    (folder,) = [path for path in root.iterdir() if not path.name.startswith(".")]
    result = cast(Record, json.loads((folder / "result.json").read_text(encoding="utf-8")))
    return {"folder": folder.name,
            "ledger": _without_seconds(ledger.read_ledger(folder / "ledger.jsonl")[1]),
            "result": {key: value for key, value in result.items() if key not in ("ledger_sha256", "template_ledger_sha256")}}


def _starts(directory: Path, cards: dict[str, int | None]) -> dict[str, Record]:
    """同時開幾份顯卡搜尋（名字 → 卡號，None＝不指定），等全部跑完，回各自的離開碼與輸出。"""
    processes = {}
    for name, card in cards.items():
        extra = ["--device", "gpu", *([] if card is None else ["--gpu-index", str(card)])]
        processes[name] = subprocess.Popen([*_start_args(directory, directory / name), *extra], cwd=directory, env=_env(directory),
                                           text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    done: dict[str, Record] = {}
    for name, process in processes.items():
        _, stderr = process.communicate(timeout=WAIT_S)
        done[name] = {"code": process.returncode, "stderr": stderr}
    return done


def _card_limit(card: int) -> int:
    """那一張卡的 JAX 記憶體池上限（自動分批照它算）：開子行程、只看得見那張卡。"""
    env = _env(Path.cwd())
    configure_gpu_probe(env)
    select_gpu(card, env=env)
    done = subprocess.run([sys.executable, "-c", LIMIT_PROBE], env=env, capture_output=True, text=True, timeout=120, check=True)
    return int(done.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(CARDS < 1, reason="要真顯卡（nvidia-smi -L 列不出卡）")  # expires=2027-03-22 reason=沒顯卡的機器（含雲端）算不了顯卡搜尋
def test_card_zero_matches_no_card(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """抓遮成只看得見 0 號卡之後算出來的不一樣（例如換了裝置順序、批量跟著變）。"""
    _inputs(tmp_path)
    _surrogates(tmp_path, request, "base")
    before = _digest(tmp_path / "good")
    done: dict[str, Record] = {}
    for name, card in (("pinned", 0), ("unpinned", None), ("unpinned_again", None)):  # 一張卡：先後跑
        done.update(_starts(tmp_path, {name: card}))
    assert all(record["code"] == 0 for record in done.values()), done
    assert "只用第 0 號顯卡" in str(done["pinned"]["stderr"]) and "只用第" not in str(done["unpinned"]["stderr"])
    outcomes = {name: _outcome(tmp_path / name) for name in done}
    _same_as(outcomes["pinned"], outcomes["unpinned"], outcomes["unpinned_again"], "0 號卡對不指定")
    assert _digest(tmp_path / "good") == before


@pytest.mark.skipif(CARDS < 2, reason="待裝卡實測：要兩張顯卡（nvidia-smi -L 列兩行）")  # expires=2027-03-22 reason=這台現在只有一張卡，等第二張卡裝上（#2080）
def test_either_card_gives_the_same_ledger(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """抓 0 號、1 號卡同時跑同一個輸入時帳本不同、互相擋住或寫壞對方，或兩張卡的記憶體池上限不同（批量會跟著不同）。"""
    limits = [_card_limit(card) for card in (0, 1)]
    sys.stderr.write(f"兩張卡的 JAX 記憶體池上限：{limits}\n")
    assert limits[0] == limits[1], limits
    _inputs(tmp_path)
    _surrogates(tmp_path, request, "base")
    before = _digest(tmp_path / "good")
    done = _starts(tmp_path, {"card0": 0, "card1": 1})  # 兩張卡同時
    done.update(_starts(tmp_path, {"card0_again": 0}))
    assert all(record["code"] == 0 for record in done.values()), done
    for card in (0, 1):
        assert f"只用第 {card} 號顯卡" in str(done[f"card{card}"]["stderr"])
    outcomes = {name: _outcome(tmp_path / name) for name in done}
    _same_as(outcomes["card1"], outcomes["card0"], outcomes["card0_again"], "1 號卡對 0 號卡")
    assert _digest(tmp_path / "good") == before
