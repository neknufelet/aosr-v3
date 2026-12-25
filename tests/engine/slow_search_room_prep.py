"""真的開搜尋子行程（#1974）：共用房間預備跑兩批，跟各算各的逐位相同；低頻有限元素與反射、晚期全部真算。

雲端不收（``slow_``），改到搜尋子行程、房間預備或求解入口時由驗收者在本機跑；房間是考卷自己編的。
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.reporting.physics_identity import physics_identity
from aosr.runtime import COMPILATION_CACHE_DIR_VAR
from aosr.search.run import CandidateJob
from aosr.search.worker import SubprocessCompute
from tests.engine import _room_prep_cases as cases
from tests.engine._probe_jax_cache import slow_jax_cache as slow_jax_cache


class _Recording(SubprocessCompute):
    """照產品跑，只多記下每一支子行程的命令。"""

    commands: list[tuple[str, ...]]

    def _spawn(self, command: Sequence[str], stderr_path: Path) -> subprocess.Popen[bytes]:
        self.commands.append(tuple(command))
        return super()._spawn(command, stderr_path)


def _results(folder: Path, kind: str, identity: str, *, shared: bool) -> tuple[list[bytes], list[tuple[str, ...]]]:
    """兩批：第一批是原方案那一組擺位，第二批兩題（換擺位的與換回來的），同時開兩支。

    交回各題去掉秒數的 JSON 位元組，鍵順序照結果檔；字典相等分不出正負零、整數與浮點、鍵的先後，所以不比字典。
    """
    folder.mkdir()
    worker = _Recording(capabilities_path=config_path("capabilities.toml"), engine_commit="0" * 40, search_id="search",
                        fem_root=folder / "fem", room_prep_root=folder / "room-prep" if shared else None,
                        physics_identity=identity)
    worker.commands = []
    jobs = [CandidateJob(number, cases.scheme(kind, placement), folder / f"result-{number}.json")
            for number, placement in ((None, 0), (1, 1), (2, 0))]
    assert [item.job for item in worker(jobs[:1], 2)] == jobs[:1]
    assert {item.job.trial_number for item in worker(jobs[1:], 2)} == {1, 2}
    documents = []
    for job in jobs:
        document = json.loads(job.result_path.read_text(encoding="utf-8"))
        del document["timings"]
        documents.append(json.dumps(document, ensure_ascii=False).encode())
    return documents, worker.commands


@pytest.mark.parametrize("kind", ["box-zoned", "plan-zoned"])
def test_two_batches_share_one_preparation_and_keep_every_bit(
        kind: str, tmp_path: Path, slow_jax_cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 產品的搜尋子行程只轉交上游開的編譯快取（inherited_jax_cache_dir）；網頁平常就開著，這裡指到本輪暫存。
    monkeypatch.setenv(COMPILATION_CACHE_DIR_VAR, str(slow_jax_cache))
    identity = physics_identity(capabilities=load_capabilities(config_path("capabilities.toml")),
                                directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    alone, plain_commands = _results(tmp_path / "alone", kind, identity, shared=False)
    together, commands = _results(tmp_path / "together", kind, identity, shared=True)
    # 先各自比完再斷言：一份好幾百萬字，不讓失敗訊息去排兩份的差異。
    same = [shared == plain for shared, plain in zip(together, alone, strict=True)]
    assert same == [True, True, True]
    assert not [command for command in plain_commands if "room-prep" in command or "--room-prep" in command]
    assert len([command for command in commands if "room-prep" in command]) == 1
    assert len([command for command in commands if "--room-prep" in command]) == 3
    kept = [path for path in (tmp_path / "together" / "room-prep").iterdir() if path.suffix != ".stderr"]
    assert len(kept) == 1 and kept[0].is_file()
