"""建替身收尾那幾步不准把建好的弄丟、也不准把建不好的拖到最後才講（逐塊審主線第三步 3a 替-15、替-25、agy 新-06）。

- 替-15：新的已經換名進格子、寫 installed 判決時磁碟滿了，修前整件報錯（離開碼 1、網頁顯示建模失敗），格子裡卻已經是新的。
- 替-25：補訓練完固定材料候選沒過、某個座位的差算不出有限數（inf／nan），修前判決檔的欄位只收有限數，寫不出拒用判決、
  整件變一般失敗。
- 新-06：``--replace`` 給了已經有東西的資料夾，修前開頭不擋，整場建完到換名進格子那一步才失敗。
不建替身、不跑完整解；資料夾與數字都是考卷自填。
"""
from __future__ import annotations

import errno
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aosr.gradient import surrogate_build as build
from aosr.gradient.fixed_candidates import CandidateVerdict
from aosr.gradient.surrogate_files import EXIT_INSTALLED, RESULT_FILE
from aosr.gui.surrogate_builds import SurrogateBuild, SurrogateBuilds
from aosr.physics.fem_reduced import ReducedModel


def _folder(path: Path, name: str) -> Path:
    path.mkdir(parents=True)
    (path / name).write_text(name, encoding="utf-8")
    return path


def test_an_installed_model_stays_installed_when_its_verdict_cannot_be_written(tmp_path: Path) -> None:
    """3a 替-15 第二半：換名進格子成功、寫判決撞到磁碟滿，修前 ``_commit`` 往外丟、整件當失敗；新的已在格子裡，
    這一次建模就是建好了：不往外丟，網頁看到離開碼 0、判決檔沒寫成，也要說已放進格子。"""
    stage, slot = _folder(tmp_path / "work" / "stage", "new"), _folder(tmp_path / "slot", "old")

    def record(_: str | None) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    build._commit(build._StopGate(), stage, slot, tmp_path / "retired", record)
    assert (slot / "new").is_file() and (tmp_path / "retired" / "old").is_file()
    builds = cast(SurrogateBuilds, SimpleNamespace(_status=lambda _: ("finished", SimpleNamespace(exit_code=EXIT_INSTALLED))))
    one = cast(SurrogateBuild, SimpleNamespace(step=SimpleNamespace(stop_requested=False)))
    assert SurrogateBuilds._state(builds, one, None, None) == "installed"


def test_a_fixed_check_without_a_finite_number_still_writes_its_refusal(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """3a 替-25：最差那個候選有一個座位的差是 inf、另一格是 nan；拒用判決照樣寫出來（not_validated），算不出來的那一格不准
    寫成數字。"""
    monkeypatch.setattr(build, "_extension_failure", lambda *_: "開跑前那一道固定材料核對沒過（考卷）")
    report = SimpleNamespace(frequency_db_by_seat={"main": math.inf, "left": 0.5},
                             band_db_by_seat={"main": math.nan, "left": 0.1})
    verdict = SimpleNamespace(passed=False, frequency_db=math.inf, report=report)
    ledger = SimpleNamespace(stop_reason="考卷", full_solves=3, rank=2, seconds={"total": 1.0})
    extension = build._Extension(cast(ReducedModel, SimpleNamespace(ledger=ledger)),
                                 cast(dict[str, CandidateVerdict], {"fixed:panel": verdict}), [], 1, True)
    job = cast(build._Run, SimpleNamespace(work=tmp_path, device="cpu", device_reason="考卷"))
    build._refuse_fixed(job, extension)
    written = json.loads((tmp_path / RESULT_FILE).read_text(encoding="utf-8"))
    assert written["verdict"] == "not_validated"
    assert written["frequency_db_by_seat"]["left"] == 0.5 and written["band_db_by_seat"]["left"] == 0.1
    assert written["frequency_db_by_seat"].get("main") is None and written["band_db_by_seat"].get("main") is None


def test_a_replace_folder_that_is_already_taken_is_refused_before_building(tmp_path: Path) -> None:
    """3a agy 新-06（第二輪未驗）：格子有舊的、``--replace`` 指到已經有東西的資料夾，開頭就要拒收（換名一定失敗）；
    指到還不存在的資料夾（網頁產生的就是這種）照舊開得了。"""
    from tests.engine._material_gradient_zones_case import scheme

    path = tmp_path / "scheme.json"
    path.write_text(scheme().model_dump_json(), encoding="utf-8")
    _folder(tmp_path / "slot", "old")
    _folder(tmp_path / "taken", "older")

    def opened(work: str, replace: Path) -> build._Run:
        return build._open(build._parser().parse_args([
            "--scheme", str(path), "--work", str(tmp_path / work), "--slot", str(tmp_path / "slot"),
            "--capabilities", str(tmp_path / "capabilities.toml"), "--device", "cpu", "--replace", str(replace)]), "x")

    with pytest.raises(FileExistsError, match="--replace"):
        opened("first", tmp_path / "taken")
    assert opened("second", tmp_path / "fresh").replace == (tmp_path / "fresh").resolve()
