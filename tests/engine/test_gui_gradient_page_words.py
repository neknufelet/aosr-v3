"""#2208：最佳化材料新頁拿到的字，一個內部代號都沒有——服務名、工作代號、資料夾位置、裝置參數。

深審在真的瀏覽器裡看到「已經有一跑在算（aosr-gradient-…）」。這裡從正式路由把會印上畫面的每一句都考過：開跑撞到別的在算、服務開不起來、
沒開起來的那一份、每一步的紀錄、查不到機器忙不忙。工作代號只准放在專門給程式認的那幾格。
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient.folder_files import SEARCH_PROGRESS_FILE, STATUS_FILE
from aosr.gui.systemd_launcher import LaunchFailed
from tests.engine import _direct_page_case as case
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._old_job_case import Record
from tests.engine.test_gui_gradient_jobs import STATUS
from tests.engine.test_gui_gradient_direct import JOBS, VIEW, _error, _served

UNIT = f"aosr-gradient-{'1' * 32}-0"
BUSY = "已經有一跑在算，整台機器同時只跑一跑，等它做完或先停掉"
# 給程式認的那幾格：裡面就是工作代號，畫面不印。
_NAMES = {"job_id", "group", "follow", "winner", "scheme_id"}


def _at(*names: str) -> str:
    return "/".join(names)


def _clean(value: object, where: str = "") -> None:
    """整份回覆裡每一句字：沒有服務名、代號、資料夾、裝置參數。"""
    if isinstance(value, dict):
        for name, item in value.items():
            assert not re.search("gpu|device|folder|unit|argv", name), f"{where}.{name}"
            if name not in _NAMES:
                _clean(item, f"{where}.{name}")
    elif isinstance(value, list):
        for item in value:
            _clean(item, where)
    elif isinstance(value, str):
        assert not re.search(r"aosr-|-gpu\d|[0-9a-f]{32}|/\w+/", value), f"{where}：{value}"


SPACED = _at("", "srv", "audio room", "private", "project", "run.json")


@pytest.mark.parametrize("card", (None, 0))
def test_busy_says_so_without_naming_the_service(tmp_path: Path, card: int | None) -> None:
    """看過預覽之後別處開了一個：不開跑，講整台（或那張卡）有別的在跑；共用頁收的那一句也一樣乾淨。"""
    launcher = FakeLauncher()
    with _served(case.one_room(tmp_path), launcher, cards=2) as page:
        shown = page.shown(**({} if card is None else {"card": card}))
        launcher.active.add(UNIT if card is None else f"{UNIT}-gpu{card}")
        error = _error(page.start(shown), 409, "busy")
        assert error["message"] == (BUSY if card is None else "卡 1 正在跑別的搜尋，等它做完或先停掉") and error["next_step"] is None
        listed = page.client.get(JOBS, headers=VIEW).json()
        _clean(listed)
        elsewhere = {"job_id": None, "text": "別處正在最佳化材料"}
        assert listed["busy_by"] == elsewhere and listed["cards"] == ([elsewhere] * 2 if card is None else [elsewhere, None])
        assert launcher.launched == []


def test_who_is_busy_is_said_in_words() -> None:
    """清單裡的那一次給代號讓畫面去找，別處的只給一句話；同一次兩步中間只剩服務在，也認得出是它。"""
    from aosr.gui.gradient_page import busy_by

    mine, other = "1" * 32, "2" * 32
    known = {mine}
    assert busy_by(None, known) is None
    assert [cast(Record, busy_by(who, known))["job_id"] for who in (mine, UNIT, f"{UNIT}-gpu1")] == [mine] * 3
    said = {who: busy_by(who, known) for who in (other, f"aosr-gradient-{other}-0", f"aosr-search-{other}", "搜尋 abc", "怪東西")}
    assert [cast(Record, found)["text"] for found in said.values()] == [
        "別處正在最佳化材料", "別處正在最佳化材料", "喇叭座位搜尋正在跑", "命令列的擺位搜尋正在跑", "別處的計算正在跑"]
    assert all(cast(Record, found)["job_id"] is None for found in said.values())


@pytest.mark.parametrize(("raw", "said"), [
    (f"systemd-run 開不了服務 {UNIT}-gpu1（離開碼 1）：Unit {UNIT}-gpu1.service exists", "systemd-run 開不了服務（離開碼 1）：Unit 服務 exists"),
    (f'File "{_at("", "srv", "data", "3" * 32, "root", "run.json")}", line 5', f'File "{_at("…", "run.json")}", line 5'),
    (f"工作 {'4' * 32} 的紀錄讀不開", "工作 … 的紀錄讀不開"),
    ("棉 100/200 mm、1/2 步、http 409", "棉 100/200 mm、1/2 步、http 409"),
    # 引號裡的位置可以有空格：從頭收到檔名前面，檔名自己的空格留著；引號外的分數、進度不動。
    (f'File "{SPACED}", line 42', f'File "{_at("…", "run.json")}", line 42'),
    (f"1/6 找不到：'{SPACED}'，總分 12.5／「{_at('', 'srv', '我的 房間（甲）', 'my run.json')}」 2/6",
     f"1/6 找不到：'{_at('…', 'run.json')}'，總分 12.5／「{_at('…', 'my run.json')}」 2/6"),
    ('進度 "1/6"、比例 "3/4 1/2"', '進度 "1/6"、比例 "3/4 1/2"'),
])
def test_codes_are_taken_out_and_the_rest_is_kept(raw: str, said: str) -> None:
    from aosr.gui.gradient_page import without_codes

    assert without_codes(raw) == said


class _Broken(FakeLauncher):
    """``cards`` 那幾張卡的服務開不起來，講的話跟真的一樣帶服務名。"""

    def __init__(self, *cards: int) -> None:
        super().__init__()
        self.cards = set(cards)

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        if int(unit.rpartition("-gpu")[2]) in self.cards:
            raise LaunchFailed(f"systemd-run 開不了服務 {unit}（離開碼 1）：考卷說的")
        super().launch(unit, argv, env=env, cwd=cwd)


def test_everything_the_page_reads_is_clean(tmp_path: Path) -> None:
    """兩份開不起來一份、另一份沒算成而且輸出裡寫滿代號與位置：清單、單筆、開跑的錯誤，每一句都乾淨，要講的話還在。"""
    launcher = _Broken(0, 1)
    with _served(case.one_room(tmp_path), launcher, cards=2) as page:
        shown = page.shown()
        failed = page.start(shown)
        assert "考卷說的" in str(_error(failed, 503, "service_unavailable")["message"])
        _clean(failed.json()["error"])
        launcher.cards = {1}
        job_id = str(page.start(page.shown()).json()["job_id"])
        case.write_log(page.data_dir, job_id, f"讀 {page.data_dir / 'gradient' / job_id / 'scheme.json'}\nValueError: raw words of {UNIT}\n")
        case.ended(page.data_dir, launcher, job_id, 1)
        listed, one = page.client.get(JOBS, headers=VIEW).json(), page.client.get(f"{JOBS}/{job_id}", headers=VIEW).json()
        _clean(listed)
        _clean(one)
        item, = listed["jobs"]
        assert item["run"]["steps"][0]["log_tail"] == [f"讀 {_at('…', 'scheme.json')}", "ValueError: raw words of 服務"]
        assert item["run"]["not_opened"]["card"] == 1 and "考卷說的" in item["run"]["not_opened"]["detail"] and item["run"]["where"] == "卡 1"


def test_the_step_record_still_shows_why_it_cannot_go_on(tmp_path: Path) -> None:
    """程式更新過、接不起來：每一步的紀錄裡兩邊的物理身分照原樣留著（只有出錯紀錄看得到長代碼，#2132）；工作代號照拿掉。"""
    from aosr.gui.gradient_page import without_codes

    launcher = FakeLauncher()
    old, new = (f"phys-v1:{digit * 64}" for digit in "05")
    with _served(case.one_room(tmp_path), launcher) as page:
        job_id = str(page.start(page.shown()).json()["job_id"])
        case.write_log(page.data_dir, job_id, f"工作 {job_id}：物理身分跟開始時不同（開始時 {old}，現在 {new}）\n")
        case.ended(page.data_dir, launcher, job_id, 1)
        item, = page.client.get(JOBS, headers=VIEW).json()["jobs"]
        assert item["run"]["steps"][0]["log_tail"] == [f"工作 …：物理身分跟開始時不同（開始時 {old}，現在 {new}）"]
    assert old not in without_codes(f"開始時 {old}")


def test_folders_with_spaces_stay_out_of_the_step_record(tmp_path: Path) -> None:
    """每一步的紀錄：引號裡的位置有沒有空格都只剩檔名；同一份裡的物理身分、分數與進度一個字都不動。"""
    launcher, kept = FakeLauncher(), f"phys-v1:{'c' * 64} 6/6 12.50"
    with _served(case.one_room(tmp_path), launcher) as page:
        job_id = str(page.start(page.shown()).json()["job_id"])
        case.write_log(page.data_dir, job_id, f'File "{SPACED}", line 42\n{kept}\nFile "{_at("", "srv", "data", job_id, "root", "run.json")}"\n')
        case.ended(page.data_dir, launcher, job_id, 1)
        item, = page.client.get(JOBS, headers=VIEW).json()["jobs"]
        said = f'File "{_at("…", "run.json")}"'
        assert item["run"]["steps"][0]["log_tail"] == [f"{said}, line 42", kept, said]


def _half_way(folder: Path) -> None:
    """工作行程剛寫下：往下走算完一次，還沒走完。"""
    now = datetime.now(tz=UTC).isoformat()
    (folder / STATUS_FILE).write_text(json.dumps({**STATUS, "started_at": now, "updated_at": now}), encoding="utf-8")
    (folder / SEARCH_PROGRESS_FILE).write_text(json.dumps({
        "started_at": now, "phase": "descent", "round_number": None, "phase_started_at": now, "redo_from": now, "evaluations": 1,
        "last_finished_at": now, "last_seconds": 0.0, "usual_seconds": 0.0}), encoding="utf-8")


def test_stopping_asks_first_in_the_page_shape(tmp_path: Path) -> None:
    """會丟掉算到一半的那一段時先問：要問的那一句跟同意的記號都在，記號不是服務名；帶著它才真的停。"""
    launcher = FakeLauncher()
    with _served(case.one_room(tmp_path), launcher) as page:
        job_id = str(page.start(page.shown()).json()["job_id"])
        _half_way(case.write_project(page.data_dir, job_id))
        asked = page.client.post(f"{JOBS}/{job_id}/stop", json={}, headers=VIEW)
        _error(asked, 409, "needs_confirmation")
        body = asked.json()
        assert "現在停" in body["stop_asks"] and body["stop_for"]
        _clean(body)
        answer = page.client.post(f"{JOBS}/{job_id}/stop?confirmed={body['stop_for']}", json={}, headers=VIEW)
        assert answer.status_code == 200 and answer.json()["state"] == "stopping", json.dumps(answer.json(), ensure_ascii=False)
