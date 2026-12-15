"""三張收據卡共用的放行那條路：具名放過一份壞收據的時候，三支檢查都要跳過它；過期或寫壞就不跳。

不 spawn 任何東西：直接餵 judge() 一個手造的 Mirror 與 settings。掃描根必須在 repo 裡（外殼會擋），
所以這裡不走整支檢查，只戳判決那一層——放行的名單與日期是共用零件 allowed_names 算的，三支都走它。
"""
from __future__ import annotations

import json
import tomllib
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from governance import cloud_receipts
from governance.checks import four_roles_different_actors, receipt_authority_is_the_cloud_run, receipt_schema_complete
from governance.exit_codes import ToolBroken

TODAY = date(2026, 9, 11)
NAME = "34439894217-1.json"
BOT = "41898282+github-actions[bot]@users.noreply.github.com"
FIXTURE = Path(__file__).resolve().parents[1] / "governance" / "fixtures" / "receipt-authority-is-the-cloud-run" / "control"


def bad_receipt() -> dict[str, object]:
    """三張卡都會咬的一份收據：authority 是 local、checks 是空的、寫收據的就是被查的那一跑。"""
    body = json.loads((FIXTURE / "governance" / "receipts" / "cloud" / "receipts" / NAME).read_text(encoding="utf-8"))
    assert isinstance(body, dict)
    body["checks"] = []
    body["written_by"] = {"run_id": body["run"]["run_id"], "attempt": 1}
    return body


def mirror_of(body: dict[str, object]) -> cloud_receipts.Mirror:
    receipt = cloud_receipts.Receipt(name=NAME, body=body, schema=int(str(body["schema"])))
    provenance: dict[str, object] = {"ref": "x", "commit": "y", "files": {NAME: {"commit": "z", "author_email": BOT, "committer_email": BOT}}}
    return cloud_receipts.Mirror(receipts=(receipt,), provenance=provenance, folder=Path())


def settings_with(allow: list[dict[str, str]] | None) -> dict[str, object]:
    base: dict[str, object] = {
        "newest_schema": 3,
        "authority_value": "cloud-run",
        "success_conclusion": "success",
        "signal_exit_base": 128,
        "machine_emails": [BOT],
        "sha_hex_len": 40,
        "sha256_hex_len": 64,
        "report_optional_names": ["pytest"],
        "required_top": {"1": ["schema", "run", "checks", "written_by"]},
        "required_run": {"1": ["run_id", "attempt", "head_sha"]},
        "required_written_by": {"1": ["run_id"]},
        "required_check": {"1": ["name", "exit_code"]},
        "required_pytest": {"1": ["tests"]},
    }
    if allow is not None:
        base["allow"] = allow
    return base


Judge = Callable[[cloud_receipts.Mirror, dict[str, object]], list[str]]


def judges() -> list[tuple[str, Judge]]:
    """三個裁判的「今天」一律由考卷給 TODAY：裁判自己讀時鐘的話，放行一到期這幾題就跟著日曆變紅（#1014）。"""
    return [
        ("schema", lambda m, s: receipt_schema_complete.judge(m, s, "卡", today=TODAY)),
        ("authority", lambda m, s: receipt_authority_is_the_cloud_run.judge(m, s, today=TODAY)),
        ("four-roles", lambda m, s: four_roles_different_actors.judge(m, s, today=TODAY)),
    ]


def test_without_allow_every_card_bites(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_clock(monkeypatch)
    for name, judge in judges():
        assert judge(mirror_of(bad_receipt()), settings_with(None)), f"{name} 沒咬那份壞收據"


def test_named_unexpired_allow_skips_the_receipt_on_every_card(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_clock(monkeypatch)
    allow = [{"path": NAME, "reason": "測試：假裝這一份出過事、拍板放過。", "expires": "2026-12-08"}]
    for name, judge in judges():
        assert judge(mirror_of(bad_receipt()), settings_with(allow)) == [], f"{name} 沒跳過被放行的那一份"


def test_expired_allow_does_not_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_clock(monkeypatch)
    allow = [{"path": NAME, "reason": "測試：放過但到期了。", "expires": "2026-01-01"}]
    for name, judge in judges():
        assert judge(mirror_of(bad_receipt()), settings_with(allow)), f"{name} 把過期的放行當成有效"


def test_allow_naming_another_receipt_does_not_skip() -> None:
    allow = [{"path": "999-1.json", "reason": "測試：放的是別份。", "expires": "2026-12-08"}]
    assert cloud_receipts.allowed_names(settings_with(allow), TODAY) == {"999-1.json"}
    assert receipt_authority_is_the_cloud_run.judge(mirror_of(bad_receipt()), settings_with(allow), today=TODAY)


def test_malformed_allow_is_tool_broken() -> None:
    for broken in ({"path": NAME, "reason": "沒有到期日"}, {"path": NAME, "expires": "2026-12-08"}, {"path": NAME, "reason": "日期壞掉", "expires": "someday"}):
        with pytest.raises(ToolBroken):
            cloud_receipts.allowed_names(settings_with([broken]), TODAY)


class _NoClock(date):
    """判決那一層不准讀時鐘：今天只能從參數進來。讀了就炸，不是悄悄拿到真的日期。"""

    @classmethod
    def today(cls) -> "_NoClock":
        raise AssertionError("判決那一層讀了真時鐘——今天要由呼叫者注入（#1014）")


def _no_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (cloud_receipts, four_roles_different_actors, receipt_authority_is_the_cloud_run, receipt_schema_complete):
        monkeypatch.setattr(module, "date", _NoClock)


SCHEMA_CARD = FIXTURE.parents[2] / "rules" / "receipt-schema-complete.toml"


def schema_three_body() -> dict[str, object]:
    """造兩片，讓第二片缺證據也有辨識力；不碰真鏡像。"""
    body = bad_receipt()
    body["schema"] = 3
    body["authority"] = "cloud-run"
    body["written_by"] = {"run_id": "7", "attempt": "1"}
    body["jobs"] = [{"name": name, "conclusion": "success", "seconds": 1, "steps": []}
                    for name in ("verify", "shard-a", "shard-b")]
    body["checks"] = [{"name": "style_guard", "job": "shard-b", "exit_code": 0,
                       "signal": None, "report": "scan_root=. files=1 hits=0", "seconds": 1, "stderr_tail": []}]
    body["pytest"] = {"parts": [{"job": name, "tests": 1, "failures": 0, "errors": 0, "skipped": 0,
                                 "junit": str(Path("shard") / "junit.xml"), "sha256": "a" * 64, "bytes": 1}
                                for name in ("shard-a", "shard-b")]}
    return body


def schema_hits(body: dict[str, object]) -> list[str]:
    settings = tomllib.loads(SCHEMA_CARD.read_text())["settings"]
    receipt = cloud_receipts.Receipt(name=NAME, body=body, schema=int(str(body["schema"])))
    return receipt_schema_complete.receipt_hits(receipt, settings, "卡")


def test_schema_three_complete_parts_are_accepted() -> None:
    assert schema_hits(schema_three_body()) == []


@pytest.mark.parametrize("defect", ["missing_hash", "unknown_check_job", "missing_check_job", "missing_jobs",
                                    "boolean_count", "boolean_bytes", "missing_junit", "null_part", "null_pytest"])
def test_schema_three_invalid_evidence_is_red(defect: str) -> None:
    """第二片也要核雜湊；所有計數必須是整數；檢查 job 必須能對回清單。"""
    body = schema_three_body()
    summary = cloud_receipts.table(body["pytest"], "pytest")
    parts = cloud_receipts.rows(summary["parts"], "parts")
    part = cloud_receipts.table(parts[-1], "part")
    checks = cloud_receipts.rows(body["checks"], "checks")
    check = cloud_receipts.table(checks[0], "check")
    if defect == "missing_hash":
        del part["sha256"]
    elif defect == "unknown_check_job":
        check["job"] = "impostor"
    elif defect == "missing_check_job":
        del check["job"]
    elif defect == "missing_jobs":
        del body["jobs"]
    elif defect == "boolean_count":
        part["tests"] = True
    elif defect == "boolean_bytes":
        part["bytes"] = True
    elif defect == "missing_junit":
        del part["junit"]
    elif defect == "null_pytest":
        body["pytest"] = None
    parts[-1] = None if defect == "null_part" else part
    checks[0] = check
    if defect != "null_pytest":
        body["pytest"] = summary
    body["checks"] = checks
    try:
        hits = schema_hits(body)
    except ToolBroken:
        assert defect == "null_part"
    else:
        assert hits, f"{defect} 沒被咬"


@pytest.mark.parametrize("schema", [1, 2])
def test_old_receipts_keep_their_own_required_fields(schema: int) -> None:
    body = schema_three_body()
    body["schema"] = schema
    del body["jobs"]
    check = cloud_receipts.table(cloud_receipts.rows(body["checks"], "checks")[0], "check")
    del check["job"]
    if schema == 1:
        del check["stderr_tail"]
    body["checks"] = [check]
    body["pytest"] = None
    assert schema_hits(body) == []


# ── 未合併合併請求的新步驟（#1953）────────────────────────────────────────────

NEW_STEP = "brand_new_step"
# 主線那一跑排在合併請求 NAME 之前：只有更早的主線收據能拿來判它。LATER_MAIN 是它之後才跑的主線。
MAIN_NAME = "34000000001-1.json"
LATER_MAIN = "41000000001-1.json"
VERDICT = "scan_root=. files=1 hits=0"


def receipt_from(name: str, event: str | None, branch: str, checks: list[dict[str, object]]) -> cloud_receipts.Receipt:
    """欄位齊全的 schema 3 收據，只換事件、分支與檢查清單；檔名跟內文一致。"""
    body = schema_three_body()
    run_id, attempt = (int(part) for part in name.removesuffix(".json").split("-"))
    run = {**cloud_receipts.table(body["run"], "run"), "run_id": run_id, "attempt": attempt, "head_branch": branch,
           "url": f"https://github.com/neknufelet/aosr-v3/actions/runs/{run_id}"}
    if event is None:
        del run["event"]
    else:
        run["event"] = event
    return cloud_receipts.Receipt(name=name, body={**body, "run": run, "checks": checks}, schema=3)


def step_row(name: str, report: str | None, job: str = "shard-a") -> dict[str, object]:
    return {"name": name, "job": job, "exit_code": 0, "signal": None, "report": report, "seconds": 1, "stderr_tail": []}


def main_receipt(*extra: dict[str, object]) -> cloud_receipts.Receipt:
    return receipt_from(MAIN_NAME, "push", "main", [step_row("style_guard", VERDICT), *extra])


def pull_receipt(*extra: dict[str, object], branch: str = "feat/not-merged") -> cloud_receipts.Receipt:
    return receipt_from(NAME, "pull_request", branch, [step_row("type_guard", VERDICT), *extra])


def several(*receipts: cloud_receipts.Receipt) -> cloud_receipts.Mirror:
    files = {one.name: {"commit": "z", "author_email": BOT, "committer_email": BOT} for one in receipts}
    return cloud_receipts.Mirror(receipts=receipts, provenance={"ref": "x", "commit": "y", "files": files}, folder=Path())


def schema_judge(*receipts: cloud_receipts.Receipt) -> list[str]:
    """拿真卡的登記簿判；真卡沒有登記 NEW_STEP，正是「主線還不認得這一步」的樣子。"""
    settings = tomllib.loads(SCHEMA_CARD.read_text(encoding="utf-8"))["settings"]
    assert NEW_STEP not in settings["report_optional_names"]
    return receipt_schema_complete.judge(several(*receipts), settings, "卡", today=TODAY)


def test_new_step_of_an_unmerged_pull_request_is_noted_not_red(capsys: pytest.CaptureFixture[str]) -> None:
    """主線的卡沒有這個新步驟的尺：不算紅，但一定要留下一句看得到的話，寫明哪一份、哪一步、為什麼。"""
    assert schema_judge(main_receipt(), pull_receipt(step_row(NEW_STEP, None))) == []
    said = [line for line in capsys.readouterr().err.splitlines() if NEW_STEP in line]
    assert said, "安靜放過了"
    assert all(NAME in line and "合併請求" in line and "主線收據" in line for line in said), said


def test_the_1112_incident_shape_goes_from_red_to_noted(capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-15 那一次：九片各兩步沒登記的名字，主線一次紅 18 筆。用造的名字，真卡之後登記什麼都不影響這一題。"""
    rows = [step_row(f"{NEW_STEP}_{part}", None) for _ in range(9) for part in ("key", "install")]
    assert schema_judge(main_receipt(), pull_receipt(*rows)) == []
    said = capsys.readouterr().err
    assert said.count(f"{NEW_STEP}_key") == said.count(f"{NEW_STEP}_install") == 9


def test_same_new_step_on_a_main_receipt_is_still_red() -> None:
    hits = schema_judge(main_receipt(step_row(NEW_STEP, None)), pull_receipt())
    assert hits and all(MAIN_NAME in hit and NEW_STEP in hit for hit in hits)


def test_a_check_that_prints_its_verdict_on_main_may_not_lose_it_in_a_pull_request() -> None:
    hits = schema_judge(main_receipt(), pull_receipt(step_row("style_guard", None)))
    assert hits and all(NAME in hit and "style_guard" in hit for hit in hits)


def test_a_step_main_printed_before_the_pull_request_ran_may_not_lose_its_verdict() -> None:
    """主線先印過、合併請求後來才少了判決行：紅。不管之後又來幾份主線收據，這一筆都還在。"""
    before = main_receipt(step_row(NEW_STEP, VERDICT))
    lost = pull_receipt(step_row(NEW_STEP, None))
    after = receipt_from(LATER_MAIN, "push", "main", [step_row(NEW_STEP, VERDICT)])
    for mirror in ((before, lost), (before, lost, after), (after, lost, before)):
        hits = schema_judge(*mirror)
        assert hits and all(NAME in hit and NEW_STEP in hit for hit in hits)


def test_a_later_main_verdict_does_not_turn_an_already_passed_pull_request_red(capsys: pytest.CaptureFixture[str]) -> None:
    """合併請求第一跑壞到沒印判決行、被放過；修好合併後主線開始印。那份舊收據不准回頭把主線弄紅。"""
    passed = pull_receipt(step_row(NEW_STEP, None))
    assert schema_judge(main_receipt(), passed) == []
    after = receipt_from(LATER_MAIN, "push", "main", [step_row("style_guard", VERDICT), step_row(NEW_STEP, VERDICT)])
    for mirror in ((main_receipt(), passed, after), (after, passed, main_receipt())):
        capsys.readouterr()
        assert schema_judge(*mirror) == []
        assert NAME in capsys.readouterr().err, "安靜放過了"


def test_only_later_main_receipts_are_no_basis_to_call_a_step_new() -> None:
    """比它早的主線收據一份都沒有：分不出哪一步是新的，照舊全判。"""
    after = receipt_from(LATER_MAIN, "push", "main", [step_row("style_guard", VERDICT)])
    assert [hit for hit in schema_judge(after, pull_receipt(step_row(NEW_STEP, None))) if NEW_STEP in hit]


@pytest.mark.parametrize("run_id", [None, "34000000001", True], ids=["空的", "字串", "布林"])
def test_a_run_id_that_is_not_a_number_is_no_basis_to_pass_a_step(run_id: object) -> None:
    """先後靠 run id 比；主線那一份的 run id 讀不成整數就不當依據，合併請求自己的讀不成就不放過。"""
    def broken(receipt: cloud_receipts.Receipt) -> cloud_receipts.Receipt:
        run = {**cloud_receipts.table(receipt.body["run"], "run"), "run_id": run_id}
        return cloud_receipts.Receipt(name=receipt.name, body={**receipt.body, "run": run}, schema=3)

    pull = pull_receipt(step_row(NEW_STEP, None))
    for mirror in ((broken(main_receipt()), pull), (main_receipt(), broken(pull))):
        assert [hit for hit in schema_judge(*mirror) if NEW_STEP in hit]


def without(key: str) -> dict[str, object]:
    return {name: value for name, value in step_row(NEW_STEP, None).items() if name != key}


@pytest.mark.parametrize("change", [
    {"checks": []},
    {"checks": [{**step_row(NEW_STEP, None), "exit_code": "0"}]},
    {"checks": [{**step_row(NEW_STEP, None), "report": 3}]},
    {"checks": [{**step_row(NEW_STEP, None), "job": "impostor"}]},
    {"checks": [without("name")]},
    {"checks": [without("report")]},
    {"run": {"head_sha": "abc"}},
    {"run": {"run_id": 1}},
    {"pytest": {"parts": [{"job": "shard-a", "tests": 1, "failures": 0, "errors": 0, "skipped": 0, "junit": "j", "bytes": 1}]}},
], ids=["空清單", "離開碼不是整數", "判決行不是字串", "job不在名單", "沒有步驟名", "缺判決欄", "提交號截短", "檔名對不上", "考卷沒雜湊"])
def test_really_broken_pull_request_receipts_are_still_red(change: dict[str, object]) -> None:
    good = pull_receipt(step_row(NEW_STEP, None))
    body = dict(good.body)
    for key, value in change.items():
        body[key] = {**cloud_receipts.table(body["run"], "run"), **cloud_receipts.table(value, "run")} if key == "run" else value
    hits = schema_judge(main_receipt(), cloud_receipts.Receipt(name=good.name, body=body, schema=3))
    assert hits and all(NAME in hit for hit in hits)


def test_a_fork_branch_called_main_is_still_a_pull_request() -> None:
    """別人複本的分支可以叫 main；認事件不認分支名。它也不能拿來當「主線印過」的依據。"""
    assert schema_judge(main_receipt(), pull_receipt(step_row(NEW_STEP, None), branch="main")) == []
    fake_main = receipt_from("34000000002-1.json", "pull_request", "main", [step_row(NEW_STEP, VERDICT)])
    assert schema_judge(main_receipt(), fake_main, pull_receipt(step_row(NEW_STEP, None))) == []


def test_a_push_to_another_branch_is_not_evidence_of_what_main_printed() -> None:
    """推到別條分支的收據不是主線收據：它印過判決行，不代表主線的卡認得這一步。"""
    elsewhere = receipt_from("34000000003-1.json", "push", "release", [step_row(NEW_STEP, VERDICT)])
    assert schema_judge(main_receipt(), elsewhere, pull_receipt(step_row(NEW_STEP, None))) == []


@pytest.mark.parametrize("event", [None, "workflow_dispatch", "pull_request_target", ""])
def test_unknown_or_missing_event_is_judged_in_full(event: str | None) -> None:
    odd = receipt_from(NAME, event, "feat/not-merged", [step_row(NEW_STEP, None)])
    assert [hit for hit in schema_judge(main_receipt(), odd) if NEW_STEP in hit]


@pytest.mark.parametrize("others", [(), ("workflow_dispatch",)], ids=["只有合併請求", "另一份也不是主線"])
def test_without_any_main_receipt_everything_is_judged_in_full(others: tuple[str, ...]) -> None:
    """沒有主線收據就分不出哪一步是新的，不准因此放寬。"""
    rest = [receipt_from(MAIN_NAME, event, "main", [step_row("style_guard", VERDICT)]) for event in others]
    assert [hit for hit in schema_judge(*rest, pull_receipt(step_row(NEW_STEP, None))) if NEW_STEP in hit]


def test_the_other_two_cards_still_judge_pull_request_receipts() -> None:
    """放過只住在 receipt-schema-complete：離開碼被吞、寫收據的就是被查的那一跑，合併請求的照樣紅。"""
    swallowed = pull_receipt({**step_row(NEW_STEP, VERDICT), "exit_code": 1})
    assert receipt_authority_is_the_cloud_run.judge(several(main_receipt(), swallowed), settings_with(None), today=TODAY)
    own = pull_receipt()
    run_id = cloud_receipts.table(own.body["run"], "run")["run_id"]
    self_written = cloud_receipts.Receipt(name=own.name, body={**own.body, "written_by": {"run_id": run_id, "attempt": 1}}, schema=3)
    assert four_roles_different_actors.judge(several(main_receipt(), self_written), settings_with(None), today=TODAY)
