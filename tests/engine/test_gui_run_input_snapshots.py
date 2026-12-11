"""一般起算的待算方案與結果頁兩份比較快照各自保留。"""
import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.jobs import JobManager
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.gui.zone_result_routes import DESIGN_SNAPSHOT, ORIGINAL_SNAPSHOT
from tests.engine.test_gui_gradient_jobs import NAME, _data, _scheme


@pytest.mark.parametrize("name", ["design-settings", "original-scheme"])
def test_run_input_and_comparison_snapshots_survive_scheme_name_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    data_dir = _data(tmp_path, surrogate=False)
    original_path = data_dir / "schemes" / f"{NAME}.json"
    scheme = _scheme().model_copy(update={"scheme_id": name})
    input_path = data_dir / "schemes" / f"{name}.json"
    input_path.write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(data_dir, DesignSettings(scheme_id=name, original_scheme_id=NAME), scheme)
    design_path = data_dir / "designs" / f"{name}.json"
    launched: dict[str, Path] = {}

    def remember_input(
        self: JobManager, scheme_path: Path, run_id: str, scheme_label: str, *,
        extra_args: tuple[str, ...], job_fields: dict[str, object] | None,
    ) -> dict[str, object]:
        launched[run_id] = scheme_path
        state: dict[str, object] = {"run_id": run_id, "scheme_id": scheme_label, "status": "running"}
        (data_dir / "runs" / f"{run_id}.json").write_text(json.dumps(state), encoding="utf-8")
        return state

    monkeypatch.setattr(JobManager, "_launch", remember_input)
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir))
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post("/api/runs", json={"scheme_id": name})
        assert response.status_code == 200, response.text

    run_id = response.json()["run_id"]
    assert response.json()["scheme_id"] == name
    run_folder = data_dir / "runs" / run_id
    # 子行程可以等到請求回應才讀檔，此時比較快照已落盤。
    assert (run_folder / DESIGN_SNAPSHOT).read_bytes() == design_path.read_bytes()
    assert launched[run_id].read_bytes() == input_path.read_bytes()
    assert (run_folder / ORIGINAL_SNAPSHOT).read_bytes() == original_path.read_bytes()
