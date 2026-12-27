"""第三階段開跑只認開頭讀到的方案檔與替身格子（Astra 往前補審第十一批 #1103 r2-N1、第九批 #1146 r1-2，2026-12-02）。

修前開跑讀方案、核固定材料沿用、寫專案摘要各自按路徑讀檔：途中同路徑改指方案 B、或另一個行程用 ``--replace``
裝上替身 B，核過的是 A、專案卻記 B，工作行程拿專案記的摘要核磁碟也會接受。修後開頭讀一次，寫專案前再量一次，不同就不開。"""
from __future__ import annotations

import hashlib
import json
import pytest
from pathlib import Path

from aosr.gradient import cli


def _manifest(surrogate: Path) -> Path:
    """舊替身旁邊那兩件的檔名，照當年的寫法。"""
    return surrogate.with_name(f"{surrogate.stem}.manifest.json")


def _receipt(surrogate: Path) -> Path:
    return surrogate.with_name(f"{surrogate.stem}.validation.json")


def _slot(tmp_path: Path, name: str) -> Path:
    surrogate = tmp_path / "slot" / "surrogate.npz"
    surrogate.parent.mkdir(exist_ok=True)
    _manifest(surrogate).write_text(json.dumps({"manifest_sha256": name * 64}), encoding="utf-8")
    _receipt(surrogate).write_text(json.dumps({"receipt": name}), encoding="utf-8")
    return surrogate


def test_start_inputs_are_read_once_and_a_swap_before_the_project_is_written_is_refused(tmp_path: Path) -> None:
    scheme = tmp_path / "scheme.json"
    scheme.write_text('{"scheme": "A"}', encoding="utf-8")
    surrogate = _slot(tmp_path, "a")
    inputs = cli.StartInputs.read(scheme, surrogate)
    assert inputs.scheme_bytes == b'{"scheme": "A"}' and inputs.manifest_sha256 == "a" * 64
    assert inputs.scheme_sha256 == hashlib.sha256(b'{"scheme": "A"}').hexdigest()
    assert inputs.manifest_file_sha256 == hashlib.sha256(_manifest(surrogate).read_bytes()).hexdigest()
    inputs.require_unchanged(scheme, surrogate)
    scheme.write_text('{"scheme": "B"}', encoding="utf-8")
    with pytest.raises(ValueError, match="方案檔 .* 在開跑途中被改過"):
        inputs.require_unchanged(scheme, surrogate)
    scheme.write_text('{"scheme": "A"}', encoding="utf-8")
    _slot(tmp_path, "b")
    with pytest.raises(ValueError, match="替身格子 .* 在開跑途中換過"):
        inputs.require_unchanged(scheme, surrogate)
    _slot(tmp_path, "a")
    _receipt(surrogate).write_text(json.dumps({"receipt": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="替身格子"):
        inputs.require_unchanged(scheme, surrogate)


def test_a_slot_unreadable_at_the_start_never_passes_the_last_check(tmp_path: Path) -> None:
    """開頭格子還沒裝好（交給准用閘門照它的話拒收）；閘門那一刻剛好裝好了，寫專案前那一道也不准放行。"""
    scheme = tmp_path / "scheme.json"
    scheme.write_text("{}", encoding="utf-8")
    surrogate = tmp_path / "slot" / "surrogate.npz"
    inputs = cli.StartInputs.read(scheme, surrogate)
    assert inputs.manifest_sha256 == ""
    _slot(tmp_path, "a")
    with pytest.raises(ValueError, match="替身格子"):
        inputs.require_unchanged(scheme, surrogate)


def test_scheme_bytes_are_parsed_as_strict_utf8_like_the_worker_reads_them(tmp_path: Path) -> None:
    """審查第 3 條：位元組直接交給 ``json.loads`` 會自己猜編碼、收下帶 BOM 的檔；工作行程照嚴格 UTF-8 讀會失敗，留下死資料夾。"""
    scheme = tmp_path / "scheme.json"
    scheme.write_bytes(b"\xef\xbb\xbf{}")
    with pytest.raises(ValueError, match="BOM"):
        cli._start_scheme(tmp_path / "root", scheme, scheme.read_bytes())


def test_check_surrogate_axis_rejects_point_missing_outside_scored_range() -> None:
    """3a 替-22：替身少了方案低頻軸計分範圍外的一點（例 20 Hz），開跑檢查就要拒收，不放到工作行程才失敗。"""
    from types import SimpleNamespace
    from typing import cast
    from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ, LowFrequencyAxis
    from aosr.gradient import run
    from aosr.physics.fem_reduced import ReducedModel
    from aosr.physics.fem_reduced_boundary import boundary_patches
    from tests.engine import _fem_shared_cases as shared_cases

    base = shared_cases.small_scheme()
    scheme = base.model_copy(update={"purpose": "dedicated_two_channel_listening_room",
                                     "scene": base.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})})
    score = run.search_objective_settings(scheme.purpose).stage_one
    assert FEM_LANE_FREQUENCIES_HZ[0] < score.scored_range_hz[0]
    model = cast(ReducedModel, SimpleNamespace(
        patch_keys=boundary_patches(), matrices=SimpleNamespace(boundary=(None,) * 6),
        frequencies_hz=FEM_LANE_FREQUENCIES_HZ[1:]))
    with pytest.raises(ValueError, match="頻率軸"):
        run.check_surrogate_axis_covers_scoring(model, scheme, score)


def test_the_old_start_no_longer_opens_anything(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """#2208：舊流程的開跑停用了，讀方案、核替身、建資料夾之前就講；不留半個資料夾。"""
    scheme = tmp_path / "scheme.json"
    scheme.write_text("{}", encoding="utf-8")
    presets = ",".join(["none"] * 6)
    code = cli.main(["start", "--scheme", str(scheme), "--surrogate", str(tmp_path / "gone.npz"), "--presets", presets,
                     "--purpose", "x", "--root", str(tmp_path / "root")])
    assert code == cli.EXIT_FAILED and "舊的搜尋流程已經停用" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["scheme.json"]
