"""建替身收每一區的可調範圍、照投影後的起點核固定材料（逐塊審主線第三步 agy 高 新-01）。

修前建替身不收 ``--range``：核固定材料只核沒投影的起點，核對紀錄的起跑配置也沒有範圍；網頁預覽照紀錄講「核過」，開跑照
投影後的起點重核，沒過就叫重建，重建又只核沒投影的——永遠過不了。修後建替身跟開跑收同一個 ``--range``、核對配置照範圍投影，
起跑配置的寫法記範圍（沒有範圍逐位照舊）。只量參數與交給核對的面，不建替身、不載入物理。
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.material_gradient import MOUNT_RIGID, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import cli, fixed_candidates, run, surrogate_build
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.fixed_surfaces import parse_ranges
from aosr.gradient.surrogate_fixed_checks import configuration_document, configuration_sha256
from tests.engine.test_material_gradient_max_depth import PRESET, _kept

RANGE = "x0=glass_wool_48k:0.1,0.1"
BASE = ["--scheme", "s.json", "--work", "work", "--slot", "slot", "--capabilities", "caps.toml"]


def test_build_takes_the_same_range_as_the_start() -> None:
    """抓建替身的命令列不收 ``--range``（網頁開跑那一份帶了，建替身那一份帶不進去）。"""
    args = surrogate_build._parser().parse_args([*BASE, "--range", RANGE])
    assert parse_ranges(args.range) == parse_ranges([RANGE])
    assert surrogate_build._parser().parse_args(BASE).range == []


def test_build_checks_the_candidates_on_the_projected_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """抓建替身算核對配置時沒把範圍交給起跑設計、也沒讓那幾面起點照範圍投影（開跑那一道兩樣都做）。"""
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    designs = run.designs_for((PRESET,) * 6, settings, kept=_kept())
    seen: dict[str, object] = {}

    def start_designs(*args: object, **kwargs: object) -> tuple[object, dict[str, tuple[str, ...]]]:
        seen["ranges"] = kwargs.get("ranges")
        return designs, {"x0": ("fixed:panel",)}

    def configurations(*args: object, **kwargs: object) -> dict[str, object]:
        seen["ranged"] = kwargs.get("ranged")
        return {}

    monkeypatch.setattr(cli, "start_designs", start_designs)
    monkeypatch.setattr(fixed_candidates, "candidate_configurations", configurations)
    ranges = parse_ranges([RANGE])
    start = surrogate_build._Start(presets=(PRESET,) * 6, mount=MOUNT_RIGID, fixed_surfaces={}, max_depths={},
                                   allowed={"x0": ("fixed:panel",)}, table=(), code_identity="c" * 64, ranges=ranges)
    job = SimpleNamespace(start=start, scheme=SimpleNamespace(scene=SimpleNamespace(density_kg_m3=1.2, sound_speed_m_s=343.0)),
                          materials=SimpleNamespace(settings=settings))
    surrogate_build._configurations(cast(surrogate_build._Run, job), (50.0,), cast(CapabilityTable, None), cast(DirectivityDefaults, None))
    assert seen == {"ranges": ranges, "ranged": frozenset({"x0"})}


def _document(ranges: dict[str, dict[str, ZoneRange]] | None = None) -> dict[str, object]:
    return configuration_document(presets=(PRESET,) * 6, mount=MOUNT_RIGID, fixed_surfaces={}, max_depths={},
                                  allowed={"x0": ("fixed:panel",)}, scene_json="{}", ranges=ranges)


def test_ranges_enter_the_start_configuration_only_when_given() -> None:
    """抓起跑配置的寫法不記範圍（建替身核的跟開跑那一組看起來同一組）；沒有範圍時逐位照舊（舊紀錄照收）。"""
    document = _document()
    assert "ranges" not in document
    assert _document(ranges={}) == document
    ranged = _document(ranges=parse_ranges([RANGE]))
    assert ranged == {**document, "ranges": [RANGE]}
    assert configuration_sha256(ranged) != configuration_sha256(document)
