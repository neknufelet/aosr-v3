"""舊替身流程的三組對照題，從產品考卷搬過來（#2208）：題目與斷言原文不動，跑在舊程式樹上。

一組是沒寫可調範圍時跟改動前主線逐位元組相同（原在 ``test_zone_range``，分區頁與計畫那幾份仍在那裡考產品現在的）；
一組是舊終點 ``--workers`` 的命令列（原在 ``test_parallel_full_solves``，直解的終點沒有這一格）；
一組是進階參數清單裡新頁拿掉的那幾格——背後怎麼裝、每批頻點、準備資料最多算幾次、停止殘差（原在 ``test_advanced_params``，
新頁留下的五格仍在那裡考產品現在的）。
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import aosr
from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import CONFIG_DIR, config_path
from aosr.gui.advanced_params import AdvancedParams, load_advanced_params, resolved_default
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.params_view import REGISTRY
from tests.engine._zone_range_control import control_hashes
from tests.engine.test_parallel_full_solves import _probe
from tests.engine.test_zone_range import MAIN

# 舊程式樹自己的那一份頁面檔，不是倉庫裡產品現在的。
STATIC = Path(str(aosr.__file__)).parent / "gui" / "static"
PAGE_FILES = {"input": "index.html", "search_start": "search_start.html", "gradient": "gradient.html",
              "compute": "params.html"}


def test_zone_range_absent_keeps_plan_designs_ledger_and_preview_byte_for_byte(tmp_path: Path) -> None:
    """抓沒寫範圍時計畫、開跑參數、起跑設計、帳本標頭、資料夾名、project.json 或網頁預覽多了東西。"""
    assert control_hashes(tmp_path) == MAIN


@pytest.mark.parametrize("case", ["cli", "cli_forwarding"])
def test_worker_contracts(case: str, tmp_path: Path) -> None:
    _probe(case, tmp_path)


# ---- 進階參數清單：新頁拿掉的那幾格（原在 test_advanced_params） ----

def _registry() -> AdvancedParams:
    return load_advanced_params(REGISTRY)


def _default(key: str) -> object:
    return resolved_default(_registry().by_key(key), CONFIG_DIR)


def test_every_param_names_a_field_that_exists_on_its_page() -> None:
    registry = _registry()
    assert {page.id for page in registry.page} == set(PAGE_FILES)
    for param in registry.param:
        html = (STATIC / PAGE_FILES[param.page]).read_text(encoding="utf-8")
        assert f'id="{param.field}"' in html, f"{param.key} 指的 #{param.field} 不在 {PAGE_FILES[param.page]}"


def test_gradient_request_defaults_come_from_the_registry() -> None:
    request = GradientRequest()
    assert request.mount == _default("gradient.mount")
    assert request.device == _default("gradient.device")
    # 沒填就不帶命令列參數：清單的「沒有固定值」對上請求的 None。
    assert request.frequency_batch is None and _default("gradient.frequency_batch") is None
    assert request.max_steps is None


def test_sourced_defaults_equal_the_engine_settings_and_keep_their_type() -> None:
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    steps = _default("gradient.max_steps")
    assert steps == settings.descent.max_steps and type(steps) is int
    assert _default("gradient.family") == settings.family[0].id
    reduced = load_reduced_model_settings(config_path("fem_reduced.toml"))
    solves = _default("surrogate.max_full_solves")
    assert solves == reduced.max_full_solves and type(solves) is int
    assert _default("surrogate.stop_residual") == reduced.stop_residual


def test_sourced_params_keep_no_number_of_their_own() -> None:
    with REGISTRY.open("rb") as handle:
        raw = tomllib.load(handle)
    sourced = [param for param in raw["param"] if "source" in param]
    assert {param["key"] for param in sourced} >= {"gradient.max_steps", "surrogate.max_full_solves", "surrogate.stop_residual"}
    assert all("default" not in param for param in sourced)


def test_gradient_page_takes_its_default_marks_from_the_server() -> None:
    html = (STATIC / "gradient.html").read_text(encoding="utf-8")
    assert "（預設）</option>" not in html, "裝法／裝置的預設改由伺服器標，選項字不另寫"
    script = (STATIC / "gradient.js").read_text(encoding="utf-8")
    assert 'markDefault("mount", defaults.mount)' in script and 'markDefault("device", defaults.device)' in script
