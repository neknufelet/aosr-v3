"""規矩卡缺事故出處與無血債宣告時，必須說明原因並回紅。"""

from governance.exit_codes import VIOLATION
from tests.test_fixture_runner import CARDS, REPO, _assert_report_line, _run, _tail


def test_rule_card_without_blood_debt_declaration_is_red() -> None:
    card = next(card for card in CARDS if card.id == "rule-card-required-fields")
    case = REPO / card.negative_fixture / "case-blood-debt-undeclared"
    proc = _run(card, case)

    _assert_report_line(proc)
    assert proc.returncode == VIOLATION, _tail(proc)
    assert "卡 invented-card" in proc.stderr
    assert "無 v2 血債" in proc.stderr
