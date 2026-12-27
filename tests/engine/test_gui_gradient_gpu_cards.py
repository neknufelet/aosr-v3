"""#2080 網頁開第三階段搜尋時指定顯卡：兩張卡各跑一份、同一張卡照舊一次一跑、沒指定跟以前一樣。

規則（只放寬一種情況）：兩個第三階段搜尋（開始或接續）都指定了卡、而且是不同張，才准同時跑。
其餘一律照舊整台一次一件：沒指定卡的搜尋（當成佔了每一張卡）、用處理器的、建替身、終點、第一二階段搜尋、
命令列正拿著網頁 searches/ 裡資料夾的第一二階段搜尋、看不出用哪張卡的服務（命令列直接開的第三階段搜尋網頁看不到，
#2085）。卡號記在服務名尾巴（``-gpu<N>``），別的網頁資料夾開的也看得出來。

開服務那一層換成假的（``FakeLauncher``），命令列不真的跑；卡數由考卷交（``gpu_cards``），不叫 nvidia-smi。
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from aosr.config.paths import config_path
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs, JobBusy
from aosr.gui.gradient_plan import GradientRequest, plan_search, start_arguments
from aosr.gui.surrogate_slots import surrogate_path
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_jobs import NAME, SEARCH, SETTINGS, _data, _design, _finish, _folder, _scheme

Record = dict[str, object]
OTHER_JOB = "e" * 32


def _jobs(data_dir: Path, launcher: FakeLauncher, cards: int | None = 2) -> GradientJobs:
    """``cards`` 是 None＝網頁沒交數卡的方法（跟以前一樣）。"""
    return GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), gpu_cards=None if cards is None else (lambda: cards))


def _command(argv: list[str]) -> list[str]:
    return argv[argv.index("--") + 4:]


def _value(command: list[str], flag: str) -> str | None:
    return command[command.index(flag) + 1] if flag in command else None


def _slot_digest(data_dir: Path) -> dict[str, str]:
    slot = surrogate_path(data_dir, _scheme()).parent
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(slot.iterdir())}


def test_two_cards_run_side_by_side_on_one_surrogate(tmp_path: Path) -> None:
    """抓第二張卡上的搜尋被「整台一次一跑」擋下、兩跑用了不同的替身、要重建替身、或兩跑寫進同一個資料夾。"""
    data_dir = _data(tmp_path)
    before = _slot_digest(data_dir)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    first = jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    second = jobs.start(NAME, GradientRequest(gpu_index=1, max_steps=5))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退；另一組開跑選項
    assert [unit for unit, _, _, _ in launcher.launched] == [f"aosr-gradient-{first['job_id']}-0-gpu0",
                                                            f"aosr-gradient-{second['job_id']}-0-gpu1"]
    commands = [_command(argv) for _, argv, _, _ in launcher.launched]
    assert [_value(command, "--gpu-index") for command in commands] == ["0", "1"]
    assert {_value(command, "--surrogate") for command in commands} == {str(surrogate_path(data_dir, _scheme()))}
    roots = [_value(command, "--root") for command in commands]
    assert roots[0] != roots[1] and all(command[0] == "start" for command in commands)
    assert not any(unit.startswith("aosr-gradient-surrogate-") for unit, _, _, _ in launcher.launched)  # 沒重建替身
    assert _slot_digest(data_dir) == before


def test_the_same_card_still_takes_one_job(tmp_path: Path) -> None:
    """抓同一張卡開了第二跑：同一張卡照舊整台規則擋下、講是哪一跑在用。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    first = jobs.start(NAME, GradientRequest(gpu_index=1))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with pytest.raises(JobBusy) as busy:
        jobs.start(NAME, GradientRequest(gpu_index=1))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert busy.value.job_id == first["job_id"] and len(launcher.launched) == 1


@pytest.mark.parametrize(("running", "request_card", "blocked_by"), [
    ("job:none", 0, "job"),                                    # 沒指定卡的搜尋在跑：當成佔了每一張卡
    ("job:0", None, "job"),                                    # 指定卡的在跑、新的沒指定：照舊擋
    ("job:cpu", 1, "job"),                                     # 處理器搜尋在跑
    ("unit:aosr-gradient-surrogate-" + "a" * 32, 0, "unit"),   # 建替身在跑
    (f"unit:aosr-gradient-{OTHER_JOB}-0", 1, "unit"),          # 別的網頁資料夾的、看不出卡號
    (f"unit:aosr-gradient-{OTHER_JOB}-0-gpu1", 1, "unit"),     # 別的網頁資料夾的、同一張卡
    ("unit:aosr-search-" + "a" * 32 + "-0", 0, "unit"),        # 第一二階段搜尋
])
def test_everything_else_still_blocks(tmp_path: Path, running: str, request_card: int | None, blocked_by: str) -> None:
    """抓放寬放過頭：只有「兩跑都指定了卡、而且不同張」才准同時跑，其餘照舊整台一次一件。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    kind, _, value = running.partition(":")
    if kind == "job":
        request = {"none": GradientRequest(), "cpu": GradientRequest(device="cpu")}.get(value) or GradientRequest(gpu_index=int(value))
        holder = str(jobs.start(NAME, request)["job_id"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    else:
        launcher.active.add(value)
        holder = value
    with pytest.raises(JobBusy) as busy:
        jobs.start(NAME, GradientRequest() if request_card is None else GradientRequest(gpu_index=request_card))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert busy.value.job_id == holder
    assert len(launcher.launched) == (1 if blocked_by == "job" else 0)


def test_a_job_on_another_card_from_another_data_folder_does_not_block(tmp_path: Path) -> None:
    """抓卡號只認自己資料夾的工作：別的網頁資料夾在 1 號卡跑，這裡的 0 號卡照樣開得起來。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    launcher.active.add(f"aosr-gradient-{OTHER_JOB}-0-gpu1")
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert launcher.launched[-1][0] == f"aosr-gradient-{view['job_id']}-0-gpu0"


def test_no_card_is_byte_for_byte_the_old_job(tmp_path: Path) -> None:
    """控制組：沒指定卡時請求、計畫、命令列、服務名、job.json、預覽與清單都跟以前一樣（不多一格）。"""
    request = GradientRequest()
    assert "gpu_index" not in request.model_dump() and "gpu_index" not in request.model_dump_json()
    plan = plan_search(_scheme(), _design(SEARCH), request, SETTINGS)
    assert "--gpu-index" not in start_arguments(plan) and "gpu_index" not in plan.model_dump_json()
    for cards in (None, 1, 2):
        data_dir = _data(tmp_path / f"cards-{cards}")
        launcher = FakeLauncher()
        jobs = _jobs(data_dir, launcher, cards)
        view = jobs.start(NAME, request)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        unit, argv, _, _ = launcher.launched[0]
        assert unit == f"aosr-gradient-{view['job_id']}-0" and "--gpu-index" not in argv
        job = json.loads((data_dir / "gradient" / str(view["job_id"]) / "job.json").read_text(encoding="utf-8"))
        assert "gpu_index" not in json.dumps(job)
        listed, previewed = jobs.listing(), jobs.preview(NAME, request)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        if cards != 2:  # 一張卡（或不知道幾張）：回覆逐格跟以前一樣
            assert set(listed) == {"jobs", "busy", "busy_problem"} and "gpu_cards" not in previewed


def test_resume_keeps_its_card_and_endpoint_stays_exclusive(tmp_path: Path) -> None:
    """抓接續換回 0 號卡（或沒帶卡號）、接續被另一張卡上的搜尋擋下、終點也被放寬（終點吃記憶體約 21 GB，照舊獨佔）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    first = jobs.start(NAME, GradientRequest(gpu_index=1))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    folder = _folder(data_dir, first)
    _finish(data_dir, launcher, first, 3)  # 停下了
    other = jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    resumed = jobs.resume(str(first["job_id"]))
    unit, argv, _, _ = launcher.launched[-1]
    assert unit == f"aosr-gradient-{first['job_id']}-1-gpu1"
    assert _command(argv) == ["resume", str(folder), "--compute-check", "--gpu-index", "1"]
    _finish(data_dir, launcher, resumed, 0)
    assert jobs.get(str(first["job_id"]))["state"] == "searched"
    with pytest.raises(JobBusy) as busy:
        jobs.endpoint(str(first["job_id"]))
    assert busy.value.job_id == other["job_id"]
    _finish(data_dir, launcher, other, 3)
    jobs.endpoint(str(first["job_id"]))
    unit, argv, _, _ = launcher.launched[-1]
    assert unit == f"aosr-gradient-{first['job_id']}-2" and "--gpu-index" not in argv


@pytest.mark.parametrize("fields", [{"gpu_index": 0, "device": "cpu"}, {"gpu_index": -1}, {"gpu_index": True},
                                    {"gpu_index": "1"}])
def test_request_rejects_bad_cards(fields: Record) -> None:
    with pytest.raises(ValidationError):
        GradientRequest.model_validate(fields)


@pytest.mark.parametrize(("cards", "card", "message"), [(2, 2, "這台只有 2 張顯卡"), (None, 0, "不知道這台有幾張顯卡")])
def test_a_card_the_machine_does_not_have_is_refused(tmp_path: Path, cards: int | None, card: int, message: str) -> None:
    """抓指定了不存在的卡也開跑（開下去工人才說找不到顯卡）；什麼都不留。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with pytest.raises(ActionRefused, match=message):
        _jobs(data_dir, launcher, cards).start(NAME, GradientRequest(gpu_index=card))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert launcher.launched == [] and list((data_dir / "gradient").iterdir()) == []


def test_two_cards_tell_the_page_which_card_is_free(tmp_path: Path) -> None:
    """抓兩張卡時畫面只拿得到「整台忙」：0 號卡在跑，1 號卡要顯示可以開；沒指定卡的整台忙照舊。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    assert jobs.listing()["gpu_cards"] == {"count": 2, "busy": [None, None]}
    first = jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    listed = jobs.listing()
    assert listed["busy"] == first["job_id"]  # 沒指定卡的看法不變
    assert listed["gpu_cards"] == {"count": 2, "busy": [first["job_id"], None]}
    assert jobs.preview(NAME, GradientRequest(gpu_index=1))["gpu_cards"] == listed["gpu_cards"]  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    launcher.active.add("aosr-gradient-surrogate-" + "a" * 32)
    assert cast(Record, jobs.listing()["gpu_cards"])["busy"] == [first["job_id"], "aosr-gradient-surrogate-" + "a" * 32]


def test_the_page_routes_carry_the_card(tmp_path: Path) -> None:
    """抓網址那一層把卡號丟掉或拒收（開跑的請求內文另有一份格式，畫面送的格子要兩邊都認得）；卡號配處理器照格式錯 400。"""
    import asyncio

    import httpx

    from aosr.gui.app import GuiSettings, create_app

    data_dir = _data(tmp_path)
    launcher = FakeLauncher()

    async def go() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher, gpu_cards=lambda: 2))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            first = await client.post(f"/api/gradient/schemes/{NAME}/start", json={"gpu_index": 0})
            assert first.status_code == 200, first.text
            preview = await client.post(f"/api/gradient/schemes/{NAME}/plan", json={"gpu_index": 1})
            assert preview.status_code == 200 and preview.json()["gpu_cards"] == {"count": 2, "busy": [first.json()["job_id"], None]}
            second = await client.post(f"/api/gradient/schemes/{NAME}/start", json={"gpu_index": 1})
            assert second.status_code == 200, second.text
            same = await client.post(f"/api/gradient/schemes/{NAME}/start", json={"gpu_index": 1})
            assert same.status_code == 409 and same.json()["busy"] == second.json()["job_id"]
            bad = await client.post(f"/api/gradient/schemes/{NAME}/start", json={"gpu_index": 0, "device": "cpu"})
            assert bad.status_code == 400 and "格式不對" in bad.json()["error"]
            listed = (await client.get("/api/gradient/jobs")).json()
            assert listed["gpu_cards"]["busy"] == [first.json()["job_id"], second.json()["job_id"]]
    asyncio.run(go())
    assert [_value(_command(argv), "--gpu-index") for _, argv, _, _ in launcher.launched] == ["0", "1"]
