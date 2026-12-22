"""#2080 驗收第 5 條（本機重考卷，雲端不收，要真顯卡）：同一個輸入指定 0 號或 1 號卡，帳本決定相同。

用真的命令列（``python -m aosr.gradient.cli start --device gpu``）跑小房間替身（夾具同 ``test_material_gradient_cli``，
換樣板段開一輪見 ``_gradient_template_case``）。主帳、換樣板帳、結果檔三個都比（``_gradient_outcomes``）：
1. 決定：資料夾名（卡號不進搜尋身分）與每一個不是浮點數的格子（階段、步數、選了哪個樣板、接不接受、停在哪）逐格相同；
   數值變成空值或不見也算決定不同。
2. 數值：對照組「同一個輸入、同一種指定法，連跑兩次」每一格數值都相等時，被比的也要都相等；對照組自己就差末位（顯卡
   每跑不保證相同），就只比決定，數值差多少印出來，不設容差。

- ``test_card_zero_matches_no_card``：一張卡就能跑。指定 0 號卡跟不指定比（遮罩不改算法）。
- ``test_either_card_gives_the_same_ledger``：**待裝卡實測**，``nvidia-smi -L`` 列得出 0、1 號才跑，不然跳過。
  0 號、1 號卡先各自單獨跑，再同時各跑一份同一個輸入：每一份都跟自己那張卡單獨跑的比，兩張卡單獨跑的也互相比
  （要跑哪幾批、比哪幾對：``TWO_CARD_RUNS``、``assert_two_cards``，雲端考卷 ``test_gradient_outcomes.py`` 用造錯的帳考它們）。
  兩張卡的 JAX 記憶體池上限也要相同（自動分批照它算，上限不同批量就可能不同）。

本機跑請給 ``--basetemp``（例如 ``/tmp/2080-two-cards``）：一跑幾分鐘，別的 pytest 同時開場會把預設暫存根輪掉。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from aosr.gradient import gpu_cards
from aosr.runtime import child_process_env, configure_gpu_probe, select_gpu
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._gradient_outcomes import TWO_CARD_RUNS, Record, assert_same, assert_two_cards, checked_outcome, digest
from tests.engine._gradient_template_case import SETTINGS, STARTS, write_inputs
from tests.engine._six_search_cli_case import model as model, operators as operators
from tests.engine.test_material_gradient_cli import WAIT_S, _env, _start_args, _surrogates

CARDS = gpu_cards.card_numbers() or ()
# 用這一組起點，顯卡末位差才翻不了決定。處理器上量過換樣板快評第一名領先第二名多少：這一支現在的兩面版（天花、y0，
# 見 ``ALLOWED``）0.80；六面全試那一版是 0.18；兩版換上去都改善 0.63（門檻 0.05）。另一組（two_rigid，六面版）前兩名只差
# 0.0005，不適合拿來比顯卡。
START = "all_lined"
# 顯卡每編一種配置約一分多鐘，六面全試一份就超過 ``WAIT_S``：只准天花和 y0 換掉，其餘四面維持原來的家族。
ALLOWED = tuple(f"--allowed={face}=glass_wool_48k" + (",none" if face in ("ceiling", "y0") else "")
                for face in ("floor", "ceiling", "x0", "xL", "y0", "yL"))
LIMIT_PROBE = "import jax; print(jax.devices()[0].memory_stats()['bytes_limit'])"


def _starts(directory: Path, cards: dict[str, int | None]) -> dict[str, Record]:
    """同時開幾份顯卡搜尋（名字 → 卡號，None＝不指定），等全部跑完，回各自的離開碼與輸出。"""
    processes = {}
    cached = forward_cpu_pins(child_process_env(jax_cache_dir=directory / "jax-compile"))  # 編譯快取跟網頁開的搜尋一樣開著
    env = {**_env(directory), **{name: value for name, value in cached.items() if name.startswith("JAX_")}}
    for name, card in cards.items():
        extra = ["--device", "gpu", *([] if card is None else ["--gpu-index", str(card)])]
        argv = _start_args(directory, directory / name, presets=STARTS[START], settings=SETTINGS)
        processes[name] = subprocess.Popen([*argv, *ALLOWED, *extra], cwd=directory, env=env,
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


def _all_runs(directory: Path, request: pytest.FixtureRequest, runs: tuple[dict[str, int | None], ...]) -> dict[str, Record]:
    """一批一批跑完（同一批同時），每一份都要成功、講對用哪張卡、替身格子逐位不變；回每一份的結果。"""
    write_inputs(directory)
    _surrogates(directory, request, "base")
    before = digest(directory / "good")
    for batch in runs:
        done = _starts(directory, batch)
        assert all(record["code"] == 0 for record in done.values()), done
        for name, card in batch.items():
            stderr = str(done[name]["stderr"])
            assert ("只用第" not in stderr) if card is None else (f"只用第 {card} 號顯卡" in stderr), stderr
    assert digest(directory / "good") == before
    return {name: checked_outcome(directory / name) for batch in runs for name in batch}


@pytest.mark.skipif(0 not in CARDS, reason="要真顯卡（nvidia-smi -L 列不出卡）")  # expires=2027-03-22 reason=沒顯卡的機器（含雲端）算不了顯卡搜尋
def test_card_zero_matches_no_card(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """抓遮成只看得見 0 號卡之後算出來的不一樣（例如換了裝置順序、批量跟著變）。"""
    outcomes = _all_runs(tmp_path, request, ({"pinned": 0}, {"unpinned": None}, {"unpinned_again": None}))  # 一張卡：先後跑
    assert_same(outcomes["pinned"], outcomes["unpinned"], (outcomes["unpinned"], outcomes["unpinned_again"]), "0 號卡對不指定")


@pytest.mark.skipif(not {0, 1} <= set(CARDS), reason="待裝卡實測：要兩張顯卡（nvidia-smi -L 列兩行）")  # expires=2027-03-22 reason=這台現在只有一張卡，等第二張卡裝上（#2080）
def test_either_card_gives_the_same_ledger(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """抓 0 號、1 號卡同時跑同一個輸入時帳本不同、互相擋住或寫壞對方，或兩張卡的記憶體池上限不同（批量會跟著不同）。"""
    limits = [_card_limit(card) for card in (0, 1)]
    sys.stderr.write(f"兩張卡的 JAX 記憶體池上限：{limits}\n")
    assert limits[0] == limits[1], limits
    assert_two_cards(_all_runs(tmp_path, request, TWO_CARD_RUNS))
