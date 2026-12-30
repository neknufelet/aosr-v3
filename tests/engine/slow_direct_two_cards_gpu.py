"""直解指定第幾張顯卡（本機重考卷，雲端不收，要真顯卡）：同一個輸入指定 0 號、1 號或不指定，帳本都一樣（#2216）。

真的命令列（``python -m aosr.gradient.cli start --device gpu``）跑公開合成的 3.6 × 2.7 × 1.8 m 小房，換樣板段開一輪。兩本帳與結果檔去掉秒數（與含秒數的帳本摘要）後逐格比：
1. 決定：每一個不是浮點數的格子（階段、試步數、候選、選了誰、接不接受、停在哪）一律逐格相同，對照組自己的兩跑也是；
   數值變成空值、變成無限大或整格不見，也算決定不同。
2. 數值：對照組（同一種指定法連跑兩次）每一格都相等時，被比的也要都相等；對照組自己就差末位（顯卡每跑不保證相同），
   就只比決定並印出差多少，不設容差。

pytest 自己不碰顯卡（請帶 ``JAX_PLATFORMS=cpu``）。一張卡就能跑第一題；第二題要兩張卡，只有一張時照實寫沒跑。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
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
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import template_ledger as templates
from aosr.gradient.result_documents import read_direct_project, read_result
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
# 帳本把位置向量寫成十六進位浮點字串：那也是數值、不是決定。
HEX_FLOAT: Final = re.compile(r"-?0x[0-9a-f]+(\.[0-9a-f]*)?p[-+][0-9]+")
LIMIT_PROBE: Final = "import jax; print(jax.devices()[0].memory_stats()['bytes_limit'])"


class Outcome(NamedTuple):
    """一份跑完：搜尋代號、兩本帳與結果檔去掉秒數的每一格（位置 → 值）、命令列說的話。"""

    folder: str
    cells: Mapping[str, object]
    said: str


def flat(value: object, place: str = "") -> Iterator[tuple[str, object]]:
    """每一格的位置與值；空的清單與空的表自己算一格。"""
    if isinstance(value, dict | list) and value:
        for key, item in value.items() if isinstance(value, dict) else enumerate(value):
            yield from flat(item, f"{place}/{key}")
    else:
        yield place, value


def decision(value: object) -> tuple[str, object]:
    """比決定時的樣子：有限的浮點數（含帳本寫成十六進位浮點的字）只留「這裡有一個數」，其餘連型別帶值照留。"""
    if isinstance(value, float):
        return ("數值", math.isfinite(value))
    if isinstance(value, str) and HEX_FLOAT.fullmatch(value):
        return ("十六進位數值", True)
    return (type(value).__name__, value)


def decisions(outcome: Outcome) -> dict[str, tuple[str, object]]:
    return {place: decision(value) for place, value in outcome.cells.items()} | {"資料夾名": ("str", outcome.folder)}


def assert_same(name: str, left: Outcome, right: Outcome, control: tuple[Outcome, Outcome]) -> None:
    """決定逐格相同（見檔頭）；``control`` 兩跑逐格相等時，數值也要逐格相等。"""
    for label, one, other in (("對照組兩跑", *control), (name, left, right)):
        mine, theirs = decisions(one), decisions(other)
        assert mine == theirs, (label, {place: (mine.get(place), theirs.get(place)) for place in mine | theirs if mine.get(place) != theirs.get(place)})
    if control[0].cells == control[1].cells:
        assert left.cells == right.cells, name
        return
    moved = [place for place in left.cells if left.cells[place] != right.cells[place]]
    sys.stderr.write(f"{name}：對照組自己就差末位，只比決定；數值不同的有 {len(moved)} 格，前幾格 {moved[:5]}\n")


def assert_digests_match_disk(folder: Path) -> None:
    """三格帳本摘要每跑不同、不進比較，所以各自對磁碟上那兩本帳現在的 SHA-256。"""
    main, template = (hashlib.sha256((folder / book).read_bytes()).hexdigest() for book in BOOKS[:2])
    result = json.loads((folder / folder_files.RESULT_FILE).read_bytes())
    head = json.loads((folder / folder_files.TEMPLATES_FILE).read_bytes().splitlines()[0])
    assert (result["ledger_sha256"], result["template_ledger_sha256"], head["base_ledger_sha256"]) == (main, template, main)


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
    ledger.read_ledger(folder / folder_files.LEDGER_FILE)
    assert_digests_match_disk(folder)
    decided = [row.decision for row in templates.read_template_ledger(folder / folder_files.TEMPLATES_FILE)[1] if row.decision is not None]
    assert decided and decided[0].quick_count > 0 and decided[0].outcomes, "換樣板段沒有求值就停了，考卷的設定要換"
    assert decided[-1].total_evaluations == read_result(folder).template_evaluations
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
