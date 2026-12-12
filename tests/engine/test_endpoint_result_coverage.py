"""終點只對舊結果且舊目標指紋豁免材料涵蓋重核。"""
from pathlib import Path

import pytest

from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, Mount
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient import endpoint_run, run
from aosr.gradient.surrogate_coverage import SurrogateNotTrainedOn
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.scoring.gradient_objective_settings import legacy_gradient_objective_settings
from tests.engine.test_endpoint_material_coverage import _write_inputs
from tests.engine.test_endpoint_material_coverage import endpoint_project as endpoint_project


def _write_legacy_target(folder: Path, project: run.GradientProject, mount: Mount, *, legacy_result: bool) -> run.GradientProject:
    targets = load_quality_targets(config_path("quality_targets.toml"))
    objective = legacy_gradient_objective_settings(targets, project.purpose)
    project = project.model_copy(update={"objective_settings_fingerprint": objective.fingerprint, "mount": mount})
    _write_inputs(folder, project, legacy=legacy_result)
    if mount == MOUNT_ON_WALL:
        result = endpoint_run.read_result(folder)
        version = run.LOW_FREQUENCY_MOUNTED_RESULT_VERSION if legacy_result else run.MOUNTED_RESULT_VERSION
        run.write_json_atomic(folder / run.RESULT_FILE, result.model_copy(update={"format_version": version}))
    (folder / TRAINING_FILE).write_text("{", encoding="utf-8")
    return project


@pytest.mark.parametrize("mount", (MOUNT_RIGID, MOUNT_ON_WALL))
def test_current_result_rechecks_coverage_with_legacy_target(tmp_path: Path, endpoint_project: run.GradientProject,
                                                            mount: Mount) -> None:
    _write_legacy_target(tmp_path, endpoint_project, mount, legacy_result=False)
    with pytest.raises(SurrogateNotTrainedOn, match="訓練說明.*讀不懂"):
        endpoint_run._endpoint_inputs(tmp_path, 1, "cpu")


@pytest.mark.parametrize("mount", (MOUNT_RIGID, MOUNT_ON_WALL))
def test_legacy_result_keeps_coverage_exemption_with_legacy_target(tmp_path: Path, endpoint_project: run.GradientProject,
                                                                 mount: Mount) -> None:
    legacy = _write_legacy_target(tmp_path, endpoint_project, mount, legacy_result=True)
    project, _, _, _, _ = endpoint_run._endpoint_inputs(tmp_path, 1, "cpu")
    assert project == legacy
