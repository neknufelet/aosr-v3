"""#2208：同一題從兩種材料開始各搜一份，走正式網頁的真路由（預覽 → 開始 → 清單），只有「開服務」那一層是假的。

深審在正式網頁開了兩份，兩份各成一組，永遠比不到哪份好。這裡不替任何工作補「同一次」的代號：兩份算同一次，只能是開跑那一支自己寫的。
兩張卡都空就一次開兩份；一張卡的電腦一次一份，換一種起點再開就跟前一份算同一次。跑過的要先問，只開說好的那幾份。
正式 04 接上真的判定那一題在 ``test_gui_formal_judge``。這裡的兩張卡是考卷說的，不碰真的顯卡。
"""
from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.systemd_launcher import LaunchFailed
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from tests.engine import _direct_page_case as case
from tests.engine._corner_zoning_cases import BACK_CUT, cell, constant, plan_document, scheme as cut_scheme
from tests.engine._direct_gui_cases import _direct_room
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import ROOM
from tests.engine._old_job_case import Record, snapshot
from tests.engine.test_gui_gradient_direct import VIEW, JOBS, OLD, Page, _error, _items, _placed, _served, _zone

WOOL_48, WOOL_24, WOOL_96 = "glass_wool_48k", "glass_wool_24k", "glass_wool_96k"
FIRST, SECOND = {"x0@a": "48K 玻璃棉（可調厚度與空腔）"}, {"x0@a": "24K 玻璃棉（可調厚度與空腔）"}


@pytest.fixture
def two(tmp_path: Path) -> Iterator[Page]:
    """兩張卡都空著的電腦。"""
    with _served(case.one_room(tmp_path), FakeLauncher(), cards=2) as page:
        yield page


@pytest.fixture
def one(tmp_path: Path) -> Iterator[Page]:
    """一張卡的電腦。"""
    with _served(case.one_room(tmp_path), FakeLauncher()) as page:
        yield page


def _records(page: Page) -> list[Record]:
    """每一份工作紀錄，照開的順序。"""
    found = [json.loads((folder / "job.json").read_bytes()) for folder in (page.data_dir / "gradient").iterdir() if (folder / "job.json").is_file()]
    return sorted(found, key=lambda job: cast(float, job["created_at"]))


def _groups(page: Page) -> list[set[str]]:
    """共用清單說哪幾份是同一次。"""
    found: dict[str, set[str]] = {}
    for job in page.client.get(JOBS).json()["jobs"]:
        found.setdefault(str(job.get("group") or job["job_id"]), set()).add(str(job["job_id"]))
    return list(found.values())


def _actions(shown: Record) -> list[tuple[object, object, bool]]:
    return [(one["id"], one["label"], one["confirmation_id"] is not None) for one in cast(list[Record], shown["actions"])]


def _runs(shown: Record, pick: str | None = None) -> list[tuple[object, object]]:
    """會開哪幾份：（卡, 從哪種材料開始）。``pick``：按那一個動作會開的。"""
    listed = shown["runs"] if pick is None else next(one["runs"] for one in cast(list[Record], shown["actions"]) if one["id"] == pick)
    return [(run["card"], run["start_from"]) for run in cast(list[Record], listed)]


def _cards(page: Page) -> list[str]:
    """開過的服務各在哪張卡，照開的順序。"""
    return [unit.rpartition("-")[2] for unit, *_ in page.launcher.launched]


def _option(argv: Sequence[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def _busy(page: Page, card: int) -> str:
    """別處在這張卡上開了一個搜尋。"""
    unit = f"aosr-gradient-{'9' * 32}-0-gpu{card}"
    page.launcher.active.add(unit)
    return unit


# ---- 兩張卡都空：一次開兩份 ----

def test_two_free_cards_open_two_starts_as_one_time(two: Page) -> None:
    """預覽說兩份、各在哪張卡、從哪種材料開始；按一次開兩個服務，各用各的卡與起點，同一次；其餘參數一模一樣。"""
    shown = two.shown()
    assert _runs(shown) == _runs(shown, "start") == [("卡 1", FIRST), ("卡 2", SECOND)] and shown["fewer_reason"] is None
    answer = two.start(shown, parameters={"carry_on": True})
    assert answer.status_code == 200, answer.text
    first, second = _records(two)
    assert answer.json()["job_id"] == first["job_id"] and _groups(two) == [{str(first["job_id"]), str(second["job_id"])}]
    assert first["batch"] == second["batch"] and [first["start_from"], second["start_from"]] == [FIRST, SECOND]
    assert _cards(two) == ["gpu0", "gpu1"] and all((two.data_dir / "gradient" / str(job["job_id"]) / "carry.json").is_file() for job in (first, second))
    one, other = [argv[argv.index("aosr.gradient.cli") + 1:] for _, argv, _, _ in two.launcher.launched]
    assert [_option(one, "--gpu-index"), _option(other, "--gpu-index")] == ["0", "1"]
    changed = {name: (a, b) for name, a, b in zip(one, one[1:], other[1:], strict=False) if a != b and name.startswith("--")}
    assert set(changed) == {"--scheme", "--root", "--gpu-index", "--presets"} and changed["--presets"][0] != changed["--presets"][1]
    assert not any("not_opened" in job for job in (first, second))


def test_pressing_twice_or_from_a_new_server_still_means_two(two: Page) -> None:
    """連按、回覆遺失重送、換一個網頁行程、送出紀錄不見了：都還是原來那兩份。"""
    shown = two.shown()
    first = two.start(shown).json()["job_id"]
    with _served(two.data_dir, two.launcher, cards=2) as again:
        assert again.start(shown).json()["job_id"] == first
    (two.data_dir / "gradient-plans" / f"{shown['plan_id']}.sent.json").unlink()
    assert two.start(shown).json()["job_id"] == first and len(two.opened()) == len(two.launcher.launched) == 2


def test_nothing_is_left_to_start_while_both_are_running(two: Page) -> None:
    """兩份都在跑：沒有可以開的，零個動作；兩張卡被別的佔著也一樣，不把它說成跑過了。"""
    two.start(two.shown())
    shown = two.shown()
    assert shown["busy"] is True and shown["actions"] == [] == shown["runs"]
    two.launcher.active.clear()
    for card in (0, 1):
        _busy(two, card)
    stale = two.shown(max_steps=7)
    assert stale["actions"] == [] and stale["busy"] is True


# ---- 只空一張卡、只有一種起點 ----

def test_one_free_card_opens_one_and_says_why(two: Page) -> None:
    _busy(two, 0)
    shown = two.shown()
    assert _runs(shown) == [("卡 2", FIRST)] and shown["fewer_reason"] == "卡 1 在用" and shown["busy"] is False
    assert two.start(shown).status_code == 200 and _cards(two) == ["gpu1"]
    assert "batch" not in _records(two)[0]


def test_the_other_start_joins_the_one_that_is_running(two: Page) -> None:
    """第 1 種起點正在卡 2 跑、卡 1 空出來了：只開第 2 種，跟它算同一次。"""
    unit = _busy(two, 0)
    two.start(two.shown())
    two.launcher.active.discard(unit)
    shown = two.shown()
    assert _runs(shown) == [("卡 1", SECOND)] and shown["fewer_reason"] == "卡 2 正在跑另一個起點"
    assert two.start(shown).status_code == 200 and _cards(two) == ["gpu1", "gpu0"]
    assert [len(group) for group in _groups(two)] == [2]


def test_a_zone_with_one_material_has_no_second_start(two: Page) -> None:
    """只准一種材料、又不准不貼：沒有第 2 種起點，只開一份並講原因。"""
    _zone(two, allowed=[WOOL_48])
    shown = two.shown()
    assert _runs(shown) == [("卡 1", FIRST)] and shown["fewer_reason"] == "沒有別的材料可換"
    assert two.start(shown).status_code == 200 and len(two.launcher.launched) == 1


def _clipped_room(data_dir: Path, *allowed: str) -> Path:
    """換成後左切一角的小房：左牆前段只准用 ``allowed``（沒給就都可以），尾段整塊在切角外、不限材料，兩段都交給搜尋。"""
    wall = constant(5000.0)
    plan = plan_document(cuts={"back_left": BACK_CUT}, corner_materials={"back_left": {"material": wall}})
    room = cut_scheme(ROOM, plan, side_wall_zones=[cell("in", (0.0, 2.4), (0.0, 1.5), 5000.0), cell("out", (2.4, 3.0), (0.0, 1.5), 5000.0)])
    inside = ZoneDesign(mode="search", allowed=allowed or None)
    return _direct_room(data_dir, room, DesignSettings(scheme_id=ROOM, zones={"y0": {"in": inside, "out": ZoneDesign(mode="search")}}))


def test_a_zone_outside_the_room_is_not_a_second_start(tmp_path: Path) -> None:
    """兩張空卡、房裡那一區只准一種材料：切角外那一區換什麼都是同一個搜尋（#2243），只開一份、講沒有別的材料可換。
    它在跑的時候改從別種材料開始，換到的也只有切角外那一區：不再開一份一樣的佔住另一張卡。"""
    with _served(_clipped_room(tmp_path / "data", WOOL_48), FakeLauncher(), cards=2) as page:
        shown = page.shown()
        assert _runs(shown) == [("卡 1", {"y0@in": FIRST["x0@a"]})] and shown["fewer_reason"] == "沒有別的材料可換"
        assert page.start(shown).status_code == 200 and _cards(page) == ["gpu0"]
        again = page.shown(family=WOOL_24)
        assert again["actions"] == [] and again["busy"] is True


def test_the_zone_inside_the_room_still_gives_a_second_start(tmp_path: Path) -> None:
    """房裡那一區換得了：照舊開兩份、從兩種材料開始；切角外那一區網頁上還是交給搜尋，只是不說它從哪種材料開始。"""
    with _served(_clipped_room(tmp_path / "data"), FakeLauncher(), cards=2) as page:
        shown = page.shown()
        assert _runs(shown) == [("卡 1", {"y0@in": FIRST["x0@a"]}), ("卡 2", {"y0@in": SECOND["x0@a"]})] and shown["fewer_reason"] is None
        plan = cast(dict[str, list[str]], shown["plan"])
        assert dict(zip(plan["surfaces"], plan["modes"], strict=True))["y0@out"] == "search"
        assert page.start(shown).status_code == 200 and _cards(page) == ["gpu0", "gpu1"]


@pytest.mark.parametrize("refused_by", ["cuts", "room"])
def test_a_second_start_that_cannot_be_laid_out_does_not_stop_the_first(two: Page, monkeypatch: pytest.MonkeyPatch, refused_by: str) -> None:
    """第 2 種起點是程式挑的：它排不出來（或排出來的切面跟這間房對不上，#2243）就只開第 1 種並講原因，不把整間擋掉。"""
    from aosr.gradient.direct_cuts import WallCuts, wall_cuts
    from aosr.gradient.direct_plan import SearchSetup, UnsupportedDirectScheme

    seen: list[object] = []

    def second_breaks(setup: SearchSetup) -> WallCuts:
        seen.append(setup)
        if len(seen) > 1 and refused_by == "cuts":
            raise UnsupportedDirectScheme("考卷說第二種排不出來")
        found = wall_cuts(setup)
        return found if len(seen) == 1 else found._replace(slabs=dict.fromkeys(found.slabs, ((50.0,), 50.0)))
    monkeypatch.setattr("aosr.gui.gradient_direct.wall_cuts", second_breaks)
    shown = two.shown()
    word = {"cuts": "考卷說第二種排不出來", "room": "超過房間那個方向的深度"}[refused_by]
    assert len(seen) == 2 and _runs(shown) == [("卡 1", FIRST)] and word in str(shown["fewer_reason"])


def test_a_picked_card_or_the_processor_opens_one(two: Page) -> None:
    """自己選了卡、或用處理器算：照選的只開一份，不多開。"""
    assert _runs(two.shown(card=1)) == [("卡 2", FIRST)] and _runs(two.shown(execution="local")) == [(None, FIRST)]
    two.start(two.shown(card=1, family=WOOL_24))
    assert _cards(two) == ["gpu1"] and _records(two)[0]["start_from"] == SECOND
    two.start(two.shown(card=0))
    assert _cards(two) == ["gpu1", "gpu0"] and [len(group) for group in _groups(two)] == [2]  # 同一題的兩種起點，一樣算同一次


# ---- 一張卡：一次一份，換一種起點再開算同一次 ----

def test_two_starts_one_after_another_can_be_compared(one: Page) -> None:
    """深審的反例：先從 48K 開始、做完，再從 24K 開始。兩份算同一次，畫面拿得到比較；第一份的紀錄一個字都不改。"""
    first = str(one.start(one.shown()).json()["job_id"])
    one.finish(first)
    kept = (one.data_dir / "gradient" / first / "job.json").read_bytes()
    shown = one.shown(family=WOOL_24)
    assert _runs(shown) == [(None, SECOND)] and _actions(shown) == [("start", "開始搜尋", False)]
    second = str(one.start(shown).json()["job_id"])
    assert _groups(one) == [{first, second}] and (one.data_dir / "gradient" / first / "job.json").read_bytes() == kept
    assert [item["comparison"] for item in _items(one).values()] == [{"state": "incomplete", "winner": None}] * 2
    one.finish(second)
    third = str(one.start(one.shown(family=WOOL_96)).json()["job_id"])  # 那一次已經有兩份了：第三種自己一次
    assert sorted(map(len, _groups(one))) == [1, 2] and {third} in _groups(one)


@pytest.mark.parametrize("mixed", (False, True))
def test_a_read_only_job_claiming_the_batch_does_not_take_the_partner_seat(one: Page, mixed: bool) -> None:
    """第一份做完之後，磁碟上多一份只准看的、自稱跟它同一次：第一份還是沒有伴，換一種起點再開照樣跟它算同一次、比得起來。"""
    first = str(one.start(one.shown()).json()["job_id"])
    one.finish(first)
    kept = snapshot(case.read_only_claim(one.data_dir, OLD, first, mixed=mixed))
    assert "comparison" not in _items(one)[first]
    second = str(one.start(one.shown(family=WOOL_24)).json()["job_id"])
    items = _items(one)
    assert _groups(one) == [{first, second}] and next(job for job in _records(one) if job["job_id"] == second)["batch"] == first
    assert [items[job_id]["comparison"] for job_id in (first, second)] == [{"state": "incomplete", "winner": None}] * 2
    assert "comparison" not in items[OLD] and snapshot(one.data_dir / "gradient" / OLD) == kept


def test_a_different_question_is_never_joined(one: Page) -> None:
    """步數、房間改過的不是同一題：不併。上一份沒算成的也不併。"""
    first = str(one.start(one.shown()).json()["job_id"])
    one.finish(first)
    second = str(one.start(one.shown(family=WOOL_24, max_steps=7)).json()["job_id"])
    assert sorted(map(len, _groups(one))) == [1, 1]
    from tests.engine._gradient_gui_cases import _finish

    _finish(one.data_dir, one.launcher, one.client.get(f"{JOBS}/{second}").json(), 1)
    one.start(one.shown(max_steps=7))
    assert sorted(map(len, _groups(one))) == [1, 1, 1]


def test_leaving_a_box_empty_is_the_same_question_as_typing_its_default(one: Page) -> None:
    """一打開的預覽什麼都沒填，改過一格之後每一格都明寫：數字一樣就是同一題——跑過的認得出來、另一種起點併得進同一次。"""
    first = str(one.start(one.shown()).json()["job_id"])
    typed = {"max_steps": 60, "template_hours": 5, "execution": "gpu"}
    assert one.start(one.shown(**typed)).json()["job_id"] == first and len(one.launcher.launched) == 1  # 正在跑：回原來那一個
    one.finish(first)
    assert _actions(one.shown(**typed)) == [("rerun", "照樣再跑一次", True)]
    second = str(one.start(one.shown(family=WOOL_24, **typed)).json()["job_id"])
    assert _groups(one) == [{first, second}]


# ---- 跑過的：只開沒跑過的／全部重跑 ----

def _half_done(page: Page) -> str:
    """第 1 種起點已經跑完（那時候只空一張卡），現在兩張都空。"""
    unit = _busy(page, 1)
    first = str(page.start(page.shown()).json()["job_id"])
    page.launcher.active.discard(unit)
    page.finish(first)
    return first


def test_only_the_start_not_run_yet_is_opened_and_joins(two: Page) -> None:
    """兩種起點跑過一種：先問；「只開沒跑過的」只開另一種，併進跑過的那一次。"""
    first = _half_done(two)
    shown = two.shown()
    assert _actions(shown) == [("fresh", "只開沒跑過的", True), ("rerun", "全部重跑", True)]
    assert _runs(shown, "fresh") == [("卡 1", SECOND)] and _runs(shown, "rerun") == [("卡 1", FIRST), ("卡 2", SECOND)]
    second = str(two.start(shown, "fresh").json()["job_id"])
    assert _groups(two) == [{first, second}] and len(two.launcher.launched) == 2
    assert two.start(shown, "rerun").json()["job_id"] == second and len(two.launcher.launched) == 2  # 同一份預覽只送得出一次


def test_running_everything_again_is_a_new_time(two: Page) -> None:
    first = _half_done(two)
    assert two.start(two.shown(), "rerun").status_code == 200
    assert len(two.launcher.launched) == 3 and sorted(map(len, _groups(two))) == [1, 2] and {first} in _groups(two)


def test_when_both_have_run_the_only_way_is_running_both_again(two: Page) -> None:
    """兩種都跑過：沒有「只開沒跑過的」，照問了才重跑，開的是新的一次。"""
    two.start(two.shown())
    for job in _records(two):
        two.finish(str(job["job_id"]))
    shown = two.shown()
    assert _actions(shown) == [("rerun", "全部重跑", True)] and "跑完" in str(cast(list[Record], shown["actions"])[0]["confirm"])
    assert two.start(shown).status_code == 200 and len(two.launcher.launched) == 4 and list(map(len, _groups(two))) == [2, 2]


def test_each_choice_only_takes_its_own_confirmation(two: Page) -> None:
    """不帶、帶錯、拿另一個動作的確認碼、改成直接開始：都不開，附現在的預覽。"""
    _half_done(two)
    shown = two.shown()
    codes = {one["id"]: one["confirmation_id"] for one in cast(list[Record], shown["actions"])}
    assert len(set(codes.values())) == 2
    for changes in ({"confirmation_id": None}, {"confirmation_id": "0" * 64}, {"confirmation_id": codes["rerun"]}, {"action": "start", "confirmation_id": None}):
        answer = two.start(shown, "fresh", **changes)
        _error(answer, 409, "needs_confirmation")
        assert answer.json()["plan"]["plan_id"] == shown["plan_id"]
    assert len(two.launcher.launched) == 1


# ---- 卡變了、忙了 ----

def test_cards_that_changed_after_the_preview_open_nothing(two: Page) -> None:
    """預覽說兩張卡各一份，按下去時有一張被別的拿走：零開跑，講是卡變了，附現在的預覽；照新的送就開得起來。"""
    shown = two.shown()
    unit = _busy(two, 0)
    answer = two.start(shown)
    assert "能用的卡剛變了" in str(_error(answer, 409, "plan_changed")["message"])
    fresh = answer.json()["plan"]
    assert _runs(fresh) == [("卡 2", FIRST)] and two.launcher.launched == [] and two.opened() == []
    two.launcher.active.discard(unit)  # 又空出來了：剛才那一份只說開一份，也不照舊送
    _error(two.start(fresh), 409, "plan_changed")
    assert two.launcher.launched == []
    assert two.start(two.shown()).status_code == 200 and len(two.launcher.launched) == 2


def test_a_job_on_the_whole_machine_keeps_both_cards_closed(two: Page) -> None:
    shown = two.shown()
    two.launcher.active.add("aosr-search-" + "8" * 32)
    assert two.shown()["actions"] == []
    _error(two.start(shown), 409, "busy")
    assert two.launcher.launched == [] and two.opened() == []


# ---- 兩份裡有一份沒開成 ----

class _Refuses(FakeLauncher):
    """``cards`` 那幾張卡的服務開不起來；``dies``：網頁整個不見的那一刻，0 是第一份剛送出，1 是第二份正要送出。"""

    def __init__(self, *cards: int, dies: int | None = None) -> None:
        super().__init__()
        self.cards, self.dies = set(cards), dies

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        card = int(unit.rpartition("-gpu")[2])
        if self.dies == card == 1:
            raise KeyboardInterrupt
        if card in self.cards:
            raise LaunchFailed("考卷說這張卡開不起來")
        super().launch(unit, argv, env=env, cwd=cwd)
        if self.dies == card == 0:
            raise KeyboardInterrupt


def _page(tmp_path: Path, launcher: FakeLauncher) -> AbstractContextManager[Page]:
    return _served(case.one_room(tmp_path), launcher, cards=2)


@pytest.mark.parametrize("broken", (0, 1))
def test_one_that_does_not_open_leaves_the_other_running(tmp_path: Path, broken: int) -> None:
    """有一份開不起來：另一份照跑、不收回，原因寫在它上面；再預覽一次就補得開沒開成的那一份，補成同一次。"""
    launcher = _Refuses(broken)
    with _page(tmp_path, launcher) as page:
        shown = page.shown()
        kept = str(page.start(shown).json()["job_id"])
        item, = page.client.get(JOBS).json()["jobs"]
        assert item["job_id"] == kept and item["not_opened"]["card"] == broken and "開不起來" in item["not_opened"]["detail"]
        assert page.start(shown).json()["job_id"] == kept and len(launcher.launched) == 1  # 重送不多開
        launcher.cards.clear()
        again = page.shown()
        assert _runs(again) == [(f"卡 {broken + 1}", (FIRST, SECOND)[broken])]
        assert page.start(again).status_code == 200 and [len(group) for group in _groups(page)] == [2]
        assert all("not_opened" not in job for job in page.client.get(JOBS).json()["jobs"])


def test_when_neither_opens_the_same_press_can_be_sent_again(tmp_path: Path) -> None:
    launcher = _Refuses(0, 1)
    with _page(tmp_path, launcher) as page:
        shown = page.shown()
        assert _error(page.start(shown), 503, "service_unavailable")["retryable"] is True
        launcher.cards.clear()
        assert page.start(shown).status_code == 200 and len(launcher.launched) == 2 and [len(group) for group in _groups(page)] == [2]


@pytest.mark.parametrize(("dies", "said"), ((0, "還沒送出"), (1, "沒有開始")))
def test_a_page_that_died_between_the_two_can_open_the_missing_one(tmp_path: Path, dies: int, said: str) -> None:
    """送出第一份之後網頁就不見了：重開看得出第二份沒開成，重送不多開；再預覽一次補開它，兩份同一次，不留半個資料夾。"""
    from aosr.gui import gradient_direct as direct

    launcher = _Refuses(dies=dies)
    with _page(tmp_path, launcher) as page:
        shown = page.shown()
        action, = cast(list[Record], shown["actions"])
        order = direct.StartOrder.model_validate({"plan_id": shown["plan_id"], "action": action["id"], "confirmation_id": None})
        with pytest.raises(KeyboardInterrupt):
            direct.start(case.manager(page.data_dir, launcher), ROOM, order, str(shown["input_version"]))
    launcher.dies = None
    with _served(tmp_path / "data", launcher, cards=2) as page:
        item, = page.client.get(JOBS).json()["jobs"]
        assert said in item["not_opened"]["detail"] and page.start(shown).json()["job_id"] == item["job_id"]
        again = page.shown()
        assert _runs(again) == [("卡 2", SECOND)] and page.start(again).status_code == 200
        assert [len(group) for group in _groups(page)] == [2] and len(launcher.launched) == 2
        assert all("not_opened" not in job for job in page.client.get(JOBS).json()["jobs"])
        assert sorted(path.name for path in (page.data_dir / "gradient").iterdir() if not path.name.startswith(".")) == page.opened()


def test_a_member_whose_exit_record_is_unreadable_still_counts(two: Page) -> None:
    """同一次裡有一份的離開碼讀不到：它跑過，不能當成沒開起來從清單拿掉，也不拿它的位子再開一份。"""
    two.start(two.shown())
    first, second = [str(job["job_id"]) for job in _records(two)]
    two.launcher.active.clear()
    (two.data_dir / "gradient" / second / "steps" / "0.exit.json").write_text("{", encoding="utf-8")
    two.finish(first)
    assert _groups(two) == [{first, second}]


# ---- 後來才補開的那一份：照樣自動算 04，算完再比 ----

def test_a_start_added_after_the_first_is_in_04_still_gets_its_own_04(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一張卡、照預設自動接著做：48K 那一份早就放進 04 了，再從 24K 開一份。它做完照樣自動算 04；比較好才放進去，比較差就留著原來那份。"""
    for name, total, placed in (("better", 11.0, 2), ("worse", 13.0, 1), ("tied", 12.0, 1)):
        chain = case.Chain(monkeypatch)
        monkeypatch.setattr("aosr.gui.gradient_carry_run.card_numbers", lambda: (0,))
        with _served(case.one_room(tmp_path / name), chain) as page:
            jobs = case.manager(page.data_dir, chain)
            first = str(page.start(page.shown(), parameters={"carry_on": True}).json()["job_id"])
            totals = {first: 12.0}
            case.judge_by(monkeypatch, totals, state="tied" if name == "tied" else "decided")
            _runs_to_the_end(page, chain, first)
            assert _placed(page.data_dir) == [first], name
            second = str(page.start(page.shown(family=WOOL_24), parameters={"carry_on": True}).json()["job_id"])
            totals[second] = total
            case.write_result(page.data_dir, second, 2.0)
            chain.ends(second)
            assert chain.opened()[-1] == f"{second}-1", name  # 自動算它的 04
            seen = {job: cast(Record, jobs.get(job)["carry"])["state"] for job in (first, second)}
            assert seen[first] == "adopted" and seen[second] == "ahead", name
            case.write_endpoint(page.data_dir, second)
            chain.ends(second)
            assert len(_placed(page.data_dir)) == placed, name
            after = cast(Record, jobs.get(second)["carry"])
            assert after["state"] == ("adopted" if placed == 2 else "ahead") and after["text"] is None, name


def test_the_one_a_person_put_in_04_is_not_overtaken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """兩份一起開、人在另一份還沒做完時先把這一份放進 04：另一份做完不再自動往下接，跟以前一樣。紀錄讀不懂也不猜。"""
    for name, kept in (("read", True), ("broken", False)):
        chain, data_dir = case.Chain(monkeypatch), case.one_room(tmp_path / name)
        jobs, (first, second) = case.pair(data_dir, chain, carry_on=True)
        placed = {"job_id": first, "scheme_id": "s", "run_id": "7" * 32, "created_at": jobs._job(second).created_at + 60}
        (data_dir / "gradient" / first / "adopted.json").write_text(json.dumps(placed) if kept else "{", encoding="utf-8")
        for job_id in (first, second):
            case.write_result(data_dir, job_id, 2.0)
            chain.ends(job_id)
        assert len(chain.launched) == 2 and cast(Record, jobs.get(second)["carry"])["state"] == "ahead"


def _runs_to_the_end(page: Page, chain: case.Chain, job_id: str) -> None:
    case.write_result(page.data_dir, job_id, 3.0)
    chain.ends(job_id)
    case.write_endpoint(page.data_dir, job_id)
    chain.ends(job_id)


def test_the_answers_carry_no_internals(two: Page) -> None:
    """會開哪幾份只說卡的名字與材料，不送裝置參數、服務名與資料夾。"""
    text = json.dumps([two.shown()["runs"], two.shown()["actions"]], ensure_ascii=False)
    assert "卡 2" in text and not any(word in text for word in ("gpu", "aosr-", str(two.data_dir), "presets"))
    assert two.client.get(JOBS, headers=VIEW).json()["jobs"] == []
