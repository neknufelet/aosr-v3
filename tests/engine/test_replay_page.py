"""#2208 §5：第六道交接的固定樣本重播——工作保存交給網頁。

固定同一批工作（正在跑、做完搜尋、沒算成、舊流程做完的、認不出版本的），把帶 ``X-AOSR-View: 1`` 的新頁形狀與不帶標頭的共用頁形狀
成對存下來：狀態碼、快取標頭、清單、單筆、動作與拒絕。兩種交錯著問也不准串。共用頁那一支腳本拿舊工作時沒有採用鍵，偽送也被拒。
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple, cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import ROOM
from tests.engine._old_job_case import compact, nothing_written, write_job, write_search
from tests.engine._replay_samples import Record, rejects, sample
from tests.engine.test_gui_finish_steps_browser import Logic
from tests.engine.test_gui_finish_steps_browser import page as shared_page

__all__ = ["shared_page"]
SHAPES = {"page": {"X-AOSR-View": "1"}, "shared": {}}
OLD, STRANGE = "1" * 32, "3" * 32
JOBS = "/api/gradient/jobs"
_TIMES = ("created_at", "launched_at", "finished_at", "elapsed_s", "spent_s")


class Scene(NamedTuple):
    client: TestClient
    data_dir: Path
    names: dict[str, str]


@pytest.fixture
def scene(tmp_path: Path) -> Iterator[Scene]:
    """五種工作各一個；代號是隨機的，``names`` 記哪一個是哪一種。"""
    from tests.engine import _direct_page_case as case

    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    old = write_job(data_dir, OLD, ROOM, kinds=("start", "endpoint"), codes=(0, 0))
    write_search(old, exported=(data_dir / "schemes" / f"{ROOM}.json").read_bytes())
    strange = data_dir / "gradient" / STRANGE
    strange.mkdir()
    (strange / "job.json").write_text(compact({"schema_version": "aosr.gui.gradient_job.v9"}), encoding="utf-8")
    jobs = data_dir / "gradient"
    names = {OLD: "old", STRANGE: "strange"}
    for name, build in (("failed", case.failed), ("searched", case.searched), ("running", case.started)):
        build(data_dir, launcher)
        new, = {path.name for path in jobs.iterdir()} - set(names)
        names[new] = name
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher))
    with TestClient(app, base_url="http://localhost") as client:
        yield Scene(client, data_dir, names)


def _steady(scene: Scene, body: object) -> object:
    """會變的東西換成固定的字：工作代號、搜尋代號、資料夾位置、時間。"""
    text = json.dumps(body, ensure_ascii=False).replace(str(scene.data_dir), "<資料夾>")
    for job_id, name in scene.names.items():
        text = text.replace(job_id, f"<{name}>")
    text = re.sub(r"/root/[0-9a-f]{32}", "/root/<搜尋>", text)

    def still(value: object) -> object:
        if isinstance(value, dict):
            return {key: "<時間>" if key in _TIMES and item is not None else still(item) for key, item in value.items()}
        return [still(item) for item in value] if isinstance(value, list) else value
    return still(json.loads(text))


def _asked() -> list[tuple[str, str]]:
    """問哪幾句：清單、每一種工作的單筆、對舊工作與正在跑的那一個偽送的動作。"""
    reads = [("GET", ""), *(("GET", f"/{name}") for name in ("running", "searched", "failed", "old", "strange"))]
    return [*reads, *(("POST", f"/old/{action}") for action in ("stop", "resume", "endpoint")), ("POST", "/running/endpoint"), ("POST", "/failed/resume")]


def replies(scene: Scene) -> dict[str, dict[str, Record]]:
    """同一句話兩種標頭輪流問；回 ``{形狀: {問的那句: 狀態碼、標頭、內容}}``。"""
    ids = {name: job_id for job_id, name in scene.names.items()}
    found: dict[str, dict[str, Record]] = {shape: {} for shape in SHAPES}
    for method, rest in _asked():
        url = JOBS + "/".join(ids.get(part, part) for part in rest.split("/"))
        for shape, headers in SHAPES.items():
            answer = scene.client.request(method, url, headers=headers, json=None if method == "GET" else {})
            found[shape][f"{method} jobs{rest}"] = {
                "status": answer.status_code, "vary": answer.headers.get("vary"), "cache": answer.headers.get("cache-control"),
                "body": _steady(scene, answer.json())}
    return found


def test_page_replies_are_the_frozen_pair(scene: Scene) -> None:
    """兩種形狀逐句等於存下來的那一對；問完一輪再問一輪（交錯）還是一樣，舊工作一個位元沒動。"""
    wanted = cast(Record, sample("page_replies")["expected"])["replies"]
    with nothing_written(scene.data_dir / "gradient" / OLD):
        assert replies(scene) == wanted and replies(scene) == wanted


def test_page_sample_follows_the_written_shape() -> None:
    """樣本自己合不合 §5.1 寫的格式：新頁固定那幾格、沒有內部路徑；共用頁不列只准看的，格式沒有版本號。"""
    pair = cast("dict[str, dict[str, Record]]", cast(Record, sample("page_replies")["expected"])["replies"])
    new, shared = (cast(Record, pair[shape]["GET jobs"]["body"]) for shape in ("page", "shared"))
    fields = {"scheme_id", "job_id", "state", "state_text", "read_only", "progress", "scores", "actions", "action_labels", "error", "result_url",
              "created_at", "spent_s", "run"}
    listed = cast(list[Record], new["jobs"])
    assert set(new) == {"version", "jobs", "busy", "busy_by", "busy_problem", "cards"} and all(set(item) == fields for item in listed)
    assert [item["job_id"] for item in listed] == ["<running>", "<searched>", "<failed>", "<old>", "<strange>"]
    assert [item["read_only"] for item in listed] == [False, False, False, True, True]
    assert [item["job_id"] for item in cast(list[Record], shared["jobs"])] == ["<running>", "<searched>", "<failed>"]
    assert "version" not in shared and {"prepare", "running_builds"} <= set(shared)
    assert not any(word in json.dumps(pair["page"], ensure_ascii=False) for word in ("<資料夾>", "aosr-gradient-", "surrogate", "device"))
    assert all(reply["vary"] == "X-AOSR-View" and reply["cache"] == "no-store" for side in pair.values() for reply in side.values())


def test_shared_replies_keep_what_mainline_answered() -> None:
    """共用頁那一側的尺：主線舊程式對同樣三種工作真的回過的欄位、順序、狀態與可按的動作，一格不多一格不少。"""
    expected = cast("dict[str, Record]", sample("page_replies")["expected"])
    shared, wanted = cast("dict[str, dict[str, Record]]", expected["replies"])["shared"], expected["mainline"]
    listing = cast(Record, shared["GET jobs"]["body"])
    listed = {str(item["job_id"]).strip("<>"): item for item in cast(list[Record], listing["jobs"])}
    assert sorted(listing) == wanted["top"] and list(listed) == wanted["order"] and listing["busy"] == f"<{wanted['busy']}>"
    for name, item in listed.items():
        old = cast(Record, cast(Record, wanted["jobs"])[name])
        assert sorted(item) == old["fields"] and sorted(cast(Record, item["plan"])) == old["plan"], name
        assert sorted(cast(list[Record], item["steps"])[0]) == old["step"] and (item["state"], item["actions"]) == (old["state"], old["actions"]), name
    assert sorted(cast(Record, shared["GET jobs/searched"]["body"])) == wanted["single"]


def test_shared_page_offers_no_adopt_key_for_an_old_finished_job(shared_page: Logic, tmp_path: Path) -> None:
    """只有一份舊的做完工作時，拿伺服器真的回的清單餵共用頁那一支腳本：頁底沒有採用鍵。

    對照組：把同一份舊工作直接交給那支腳本判，它真的會畫採用鍵——所以「不列進去」是必要的，不是剛好沒畫。
    """
    from tests.engine import _direct_page_case as case

    data_dir = case.one_room(tmp_path)
    write_search(write_job(data_dir, OLD, ROOM, kinds=("start", "endpoint"), codes=(0, 0)), exported=(data_dir / "schemes" / f"{ROOM}.json").read_bytes())
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=FakeLauncher()))
    with TestClient(app, base_url="http://localhost") as client:
        listing, old = client.get(JOBS).json(), client.get(f"{JOBS}/{OLD}").json()
    judge = "([job, detail]) => window.finishSteps.judge({listing: 'ok', job, detail, detailState: 'ok'}).button?.act ?? null"
    foot = "([data, room]) => { const steps = window.finishSteps; steps.listed(data, steps.ticket()); return steps.view(room).button?.act ?? null; }"
    assert old["state"] == "done" and shared_page.evaluate(judge, [old, {"adopted": None}]) == "adopt"
    assert listing["jobs"] == [] and shared_page.evaluate(foot, [listing, ROOM]) != "adopt"
    assert shared_page.evaluate(judge, [None, None]) == shared_page.evaluate(foot, [listing, ROOM])


@pytest.mark.parametrize(("name", "item"), rejects("page_replies"), ids=[name for name, _ in rejects("page_replies")])
def test_page_refuses_every_written_forgery(scene: Scene, name: str, item: Record) -> None:
    """偽送：採用、停止、接續舊工作，送舊欄位、送過期的預覽——狀態碼與那一句話照樣本，整個資料夾零寫入、零開跑。"""
    ids = {name: job_id for job_id, name in scene.names.items()}
    url = "/api/gradient/" + "/".join(ids.get(part, ROOM if part == "ROOM" else part) for part in str(item["post"]).split("/"))
    with nothing_written(scene.data_dir):
        answer = scene.client.post(url, json=item.get("body", {}), headers=SHAPES["page"])
    assert answer.status_code == item["status"] and str(item["says"]) in answer.text, answer.text
