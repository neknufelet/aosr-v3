"""搜尋總表的考卷：必填停止條件、取樣設定與內容指紋。"""

import hashlib
import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.engine._search_store_cases import settings_document


@pytest.mark.parametrize("field", ["budget", "convergence_run"])
def test_stop_conditions_are_required(tmp_path: Path, field: str) -> None:
    from aosr.search.settings import SearchSettings

    document = settings_document()
    del document[field]
    with pytest.raises(ValidationError):
        SearchSettings.model_validate(document)
    assert tmp_path.is_dir()


@pytest.mark.parametrize("field", ["batch_size", "max_workers", "n_startup_trials", "budget", "convergence_run"])
@pytest.mark.parametrize("value", [0, -1])
def test_positive_counts_are_required(tmp_path: Path, field: str, value: int) -> None:
    from aosr.search.settings import SearchSettings

    with pytest.raises(ValidationError):
        SearchSettings.model_validate(settings_document() | {field: value})
    assert tmp_path.is_dir()


def test_sampler_settings_match(tmp_path: Path) -> None:
    from aosr.search.sampler import SamplerSettings
    from aosr.search.settings import SearchSettings

    for liar in (True, False):
        settings = SearchSettings.model_validate(settings_document() | {"constant_liar": liar})
        assert settings.sampler_settings() == SamplerSettings(0, 2, liar)
    document = settings_document()
    del document["constant_liar"]
    assert SearchSettings.model_validate(document).sampler_settings().constant_liar is True
    assert tmp_path.is_dir()


@pytest.mark.parametrize("field,value", [
    ("stage_one_refine", {"top_n": 2, "far_control_min_front_distance_m": .8}),
    ("stage", "stage_one_fem_only"), ("purpose", "production"), ("seed", 1), ("n_startup_trials", 4), ("constant_liar", False),
    ("batch_size", 4), ("max_workers", 2), ("budget", 12), ("convergence_run", 6),
    ("layout", {"front_wall": "y0"}),
    ("layout", {"seat_locked": True}),
])
def test_fingerprint_tracks_every_setting(tmp_path: Path, field: str, value: object) -> None:
    from aosr.search.settings import SearchSettings

    document = settings_document()
    original = SearchSettings.model_validate(document)
    if field == "layout":
        assert isinstance(value, dict)
        value = original.layout.model_dump(mode="json") | value
    changed = SearchSettings.model_validate(document | {field: value} |
        ({"stage": "stage_one_fem_only"} if field == "stage_one_refine" else {}))
    assert changed.fingerprint != original.fingerprint
    assert SearchSettings.model_validate(dict(reversed(tuple(document.items())))).fingerprint == original.fingerprint
    assert original.canonical() == document
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert original.fingerprint == hashlib.sha256(canonical.encode()).hexdigest()
    assert tmp_path.is_dir()


@pytest.mark.parametrize("field,value", [
    ("purpose", ""), ("purpose", "   "), ("unexpected", True), ("seed", True),
    ("n_startup_trials", 1.5), ("constant_liar", 1), ("max_workers", "2"),
    # #1358 審查：取樣器只收 0～2³²−1，超出的種子在設定驗證就擋（預覽時就講），不等開跑才爆。
    ("seed", -1), ("seed", 2**32),
])
def test_settings_reject_invalid_fields(tmp_path: Path, field: str, value: object) -> None:
    from aosr.search.settings import SearchSettings

    with pytest.raises(ValidationError):
        SearchSettings.model_validate(settings_document() | {field: value})
    assert tmp_path.is_dir()


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_seeds_at_both_ends_reach_the_sampler(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1358 審查：種子範圍的兩端，設定收下、取樣器也建得起來（範圍跟取樣器真正收的一樣）。"""
    from optuna.samplers import TPESampler

    from aosr.search import sampler as sampler_module
    from aosr.search.sampler import SamplerAdapter
    from aosr.search.settings import SearchSettings

    received: list[int | None] = []

    def recording(*, seed: int | None, n_startup_trials: int, constant_liar: bool) -> TPESampler:
        received.append(seed)
        return TPESampler(seed=seed, n_startup_trials=n_startup_trials, constant_liar=constant_liar)

    monkeypatch.setattr(sampler_module, "TPESampler", recording)
    settings = SearchSettings.model_validate(settings_document() | {"seed": seed})
    sampler_settings = settings.sampler_settings()
    assert sampler_settings.seed == seed
    first = SamplerAdapter({"x": (0.0, 1.0)}, sampler_settings).ask_batch(1)
    again = SamplerAdapter({"x": (0.0, 1.0)}, sampler_settings).ask_batch(1)
    other_settings = SearchSettings.model_validate(settings_document() | {"seed": seed ^ 1}).sampler_settings()
    other = SamplerAdapter({"x": (0.0, 1.0)}, other_settings).ask_batch(1)
    assert received == [seed, seed, seed ^ 1]
    assert first == again
    assert first != other
    assert 0.0 <= first[0].params["x"] <= 1.0


def test_params_page_shows_the_seed_range_the_settings_accept() -> None:
    """#1358 審查：「所有參數」頁的種子上下界與說明要等於設定真正收的範圍（頁面寫「任意整數」時這題要紅）。"""
    from aosr.gui.params_view import params_listing
    from aosr.search.settings import SearchSettings

    schema = SearchSettings.model_json_schema()["properties"]["seed"]
    low, high = schema["minimum"], schema["maximum"]
    rows = params_listing()["params"]
    assert isinstance(rows, list)
    seed, = (row for row in rows if isinstance(row, dict) and row.get("key") == "search.seed")
    assert (seed["min"], seed["max"], seed["min_open"], seed["max_open"]) == (low, high, False, False)
    assert seed["kind"] == "integer" and f"{low} 到 {high}" in str(seed["range_note"])


def test_settings_are_frozen_and_finite(tmp_path: Path) -> None:
    from aosr.search.settings import SearchSettings

    settings = SearchSettings.model_validate(settings_document())
    with pytest.raises(ValidationError):
        setattr(settings, "budget", 1)
    for value in (math.inf, math.nan):
        with pytest.raises(ValidationError):
            SearchSettings.model_validate(settings.canonical() | {
                "layout": settings.layout.model_dump() | {"speaker_height_m": value},
            })
    assert tmp_path.is_dir()


def test_r6c_stage_one_rejects_unused_refine_and_feedback() -> None:
    from aosr.search.settings import SearchSettings
    document = settings_document() | {"stage": "stage_one_fem_only",
        "refine": {"budget": 1, "convergence_run": 1}, "feedback": {"offset": .1}}
    with pytest.raises(ValidationError, match="refine.*feedback"):
        SearchSettings.model_validate(document)
