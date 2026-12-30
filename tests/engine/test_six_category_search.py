"""六類搜尋接線：版本拒收、逐類身分與不可估不落帳。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from aosr.gradient import folder_files
from aosr.gradient import result_documents


@pytest.mark.parametrize('version', ('aosr.material_gradient_result.v8', 'aosr.material_gradient_result.v9'))
def test_new_result_endpoint_checks_content_after_accepting_version(tmp_path: Path, version: str) -> None:
    (tmp_path / folder_files.RESULT_FILE).write_text(json.dumps({'format_version': version}))
    with pytest.raises(ValidationError, match='Field required'):
        result_documents.read_result(tmp_path)


@pytest.mark.parametrize('version', ('aosr.material_gradient_result.v6', 'aosr.material_gradient_result.v7'))
def test_old_ruler_result_is_refused_in_plain_words(tmp_path: Path, version: str) -> None:
    (tmp_path / folder_files.RESULT_FILE).write_text(json.dumps({'format_version': version}))
    with pytest.raises(ValueError, match='舊的低頻分數.*不能接著比.*重新開始搜尋'):
        result_documents.read_result(tmp_path)


@pytest.mark.parametrize('prefix', ('timbre_balance.', 'listening_area_stability.', 'reflections_and_echo.',
                                  'reverberation.', 'channel_matching.', 'direction_zones.', 'ranking.category_weights'))
def test_settings_fingerprint_includes_six_category_summary(prefix: str) -> None:
    from aosr.config.paths import config_path
    from aosr.config.quality_targets import load_quality_targets, WeightTable, QualityEntry
    from aosr.scoring.gradient_objective_settings import gradient_objective_settings
    purpose = 'dedicated_two_channel_listening_room'
    registry = load_quality_targets(config_path('quality_targets.toml'))
    section = registry.purpose(purpose)
    chosen = next(entry for entry in section.entries if entry.key.startswith(prefix))
    changed: QualityEntry
    if isinstance(chosen, WeightTable):
        changed = chosen.model_copy(update={'item': (chosen.item[0].model_copy(update={'value':chosen.item[0].value+1.}), *chosen.item[1:])})
        field = 'weight'
    else:
        from aosr.config.quality_targets import SettingEntry, TargetEntry
        assert isinstance(chosen, (SettingEntry, TargetEntry))
        value = chosen.value
        changed_value = tuple(x+1 for x in value) if isinstance(value, tuple) else value+1
        changed = chosen.model_copy(update={'value':changed_value})
        field = 'setting' if chosen in section.setting else 'target'
    changed_section = section.model_copy(update={field:tuple(changed if x.key == chosen.key else x for x in getattr(section,field))})
    altered = registry.model_copy(update={'purposes':tuple(changed_section if x.name == purpose else x for x in registry.purposes)})
    assert gradient_objective_settings(registry,purpose).fingerprint != gradient_objective_settings(altered,purpose).fingerprint


def test_endpoint_reader_keeps_non_object_rejection_as_value_error(tmp_path: Path) -> None:
    (tmp_path / folder_files.RESULT_FILE).write_text('[]')
    with pytest.raises(ValueError, match='版本'):
        result_documents.read_result(tmp_path)
