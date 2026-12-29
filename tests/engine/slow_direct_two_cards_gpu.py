"""直解指定第幾張顯卡（本機重考卷，雲端不收，要真顯卡）：同一個輸入指定 0 號、1 號或不指定，帳本都一樣（#2216）。

真的命令列（``python -m aosr.gradient.cli start --device gpu``）跑公開合成的 3.6 × 2.7 × 1.8 m 小房，換樣板段開一輪。兩本帳與結果檔去掉秒數（與含秒數的帳本摘要）後逐格比：
決定（階段、候選、選了誰、接不接受、停在哪）一律逐格相同；數值要不要逐位元相同看對照組——同一種指定法連跑兩次自己就差末位
（顯卡每跑不保證相同），就只比決定並印出差多少，不設容差。已經收斂時線搜尋多試一步或少試一步由末位決定，所以試步數也看對照組：
對照組兩跑的試步數全都相同，被比的就要全都相同；對照組自己就差，才只印出來。

pytest 自己不碰顯卡（請帶 ``JAX_PLATFORMS=cpu``）。一張卡就能跑第一題；第二題要兩張卡，只有一張時照實寫沒跑。
"""
from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, NamedTuple

import pytest

from aosr.config.material_gradient import SCHEME_MATERIAL
from aosr.geometry.shoebox import Wall
from aosr.gradient import folder_files, gpu_cards
from aosr.gradient.result_documents import read_direct_project
from aosr.runtime import child_process_env, configure_gpu_probe, select_gpu
from tests.engine import _direct_engine_cases as case
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._formal_case import PURPOSE

DEVICE: Final = "gpu"
TUNED: Final = ("x0", "xL")
START, FAMILY = "glass_wool_48k_50mm_gap50", "glass_wool_48k"
BOOKS: Final = (folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE, folder_files.RESULT_FILE)
# 帳本檔的摘要：帳本裡有秒數，每跑都不同。
TIMED: Final = ("/base_ledger_sha256", "/ledger_sha256", "/template_ledger_sha256")
LIMIT_PROBE: Final = "import jax; print(jax.devices()[0].memory_stats()['bytes_limit'])"


class Outcome(NamedTuple):
    """一份跑完：搜尋代號、兩本帳與結果檔去掉秒數的每一格（位置 → 值）、命令列說的話。"""

    folder: str
    cells: Mapping[str, object]
    said: str


def flat(value: object, place: str = "") -> Iterator[tuple[str, object]]:
    if isinstance(value, dict | list):
        for key, item in value.items() if isinstance(value, dict) else enumerate(value):
            yield from flat(item, f"{place}/{key}")
    else:
        yield place, value


def is_number(value: object) -> bool:
    """顯卡算出來的數值：浮點數，或帳本裡寫成十六進位浮點的字。"""
    return isinstance(value, float) or (isinstance(value, str) and value.lstrip("-").startswith("0x"))


def is_trial_count(place: str) -> bool:
    return place.endswith("evaluations")


def assert_same(name: str, left: Outcome, right: Outcome, control: tuple[Outcome, Outcome]) -> None:
    """代號與決定逐格相同；對照組兩跑試步數相同時，試步數也要相同；逐位元相同時，數值也要逐位元相同。"""
    assert left.folder == right.folder and left.cells.keys() == right.cells.keys(), name
    decided = {place for outcome in (left, right) for place, value in outcome.cells.items() if not is_number(value)}
    trials = {place for place in decided if is_trial_count(place)}
    assert trials, name
    if any(control[0].cells[place] != control[1].cells[place] for place in trials):
        decided -= trials
    assert decided and {place: left.cells[place] for place in decided} == {place: right.cells[place] for place in decided}, name
    if control[0].cells == control[1].cells:
        assert left.cells == right.cells, name
        return
    moved = [place for place in left.cells if left.cells[place] != right.cells[place]]
    sys.stderr.write(f"{name}：對照組自己就差末位，只比決定；數值與試步數不同的有 {len(moved)} 格，前幾格 {moved[:5]}\n")


def searched(directory: Path, name: str, card: int | None) -> Outcome:
    """在自己的資料夾跑一次完整搜尋；指定了卡就要講得出用哪一張，沒指定就不提。"""
    own = directory / name
    own.mkdir()
    command = case.CommandLine(own)
    kept = (item for wall in Wall.wall_names() if wall not in TUNED for item in ("--fixed-surface", f"{wall}={SCHEME_MATERIAL}"))
    done = command.run(
        "start", "start", "--scheme", str(directory / "scheme.json"), "--purpose", PURPOSE, "--root", str(own / "root"), "--input-version", "v-cards",
        "--presets", ",".join(START if wall in TUNED else "none" for wall in Wall.wall_names()), "--mount", "on_wall", "--device", DEVICE,
        "--settings", str(directory / "settings.toml"), "--max-steps", "2", *(() if card is None else ("--gpu-index", str(card))),
        *(item for wall in TUNED for item in ("--allowed", f"{wall}={FAMILY},none")), *kept)
    assert done.code == 0, done.said
    assert ("只用第" not in done.said) if card is None else (f"只用第 {card} 號顯卡" in done.said), done.said
    (folder,) = case.search_folders(own / "root")
    assert read_direct_project(folder).device == DEVICE
    cells = {place: value for book in BOOKS for place, value in flat(case.without_seconds(folder / book), book)
             if not place.endswith(TIMED)}
    return Outcome(folder.name, cells, done.said)


@pytest.fixture
def search(tmp_path: Path) -> Callable[[str, int | None], Outcome]:
    (tmp_path / "scheme.json").write_text(case.scored_room("direct-cards").model_dump_json(), encoding="utf-8")
    case.small_settings(tmp_path / "settings.toml")
    return lambda name, card: searched(tmp_path, name, card)


def pool_limit(card: int) -> int:
    """那一張卡的記憶體池上限（自動分批照它算）：開子行程、只看得見那張卡。"""
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_gpu_probe(env)
    select_gpu(card, env=env)
    done = subprocess.run([sys.executable, "-c", LIMIT_PROBE], env=env, capture_output=True, text=True, timeout=120, check=True)
    return int(done.stdout.split()[-1])


def test_card_zero_matches_no_card(search: Callable[[str, int | None], Outcome]) -> None:
    """指定 0 號卡只是遮住別張，不改算法：跟沒指定的帳本一樣；沒指定的連跑兩次當對照組。"""
    plain, again, pinned = search("plain", None), search("again", None), search("pinned", 0)
    assert_same("沒指定連跑兩次", plain, again, (plain, again))
    assert_same("0 號卡對沒指定", pinned, plain, (plain, again))


@pytest.mark.skipif(not {0, 1} <= set(gpu_cards.card_numbers() or ()), reason="要兩張顯卡，這台只有一張，沒有跑")  # expires=2027-03-22 reason=等第二張卡裝上（#2080）
def test_either_card_gives_the_same_ledger(search: Callable[[str, int | None], Outcome]) -> None:
    """0 號、1 號卡先各自單獨跑，再同時各跑一份：每一份都跟自己那張單獨跑的一樣，兩張之間也一樣；記憶體池上限要相同，批量才會相同。"""
    assert pool_limit(0) == pool_limit(1)
    alone = {card: search(f"alone-{card}", card) for card in (0, 1)}
    control = (alone[0], search("alone-0-again", 0))
    with ThreadPoolExecutor(2) as pool:
        together = dict(zip((0, 1), pool.map(lambda card: search(f"together-{card}", card), (0, 1)), strict=True))
    assert_same("1 號卡對 0 號卡", alone[1], alone[0], control)
    for card in (0, 1):
        assert_same(f"{card} 號卡同時跑對單獨跑", together[card], alone[card], control)
