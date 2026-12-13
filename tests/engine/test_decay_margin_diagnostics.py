"""#1061：衰減視窗的逐帶邊際要出現在那一帶的斷言失敗訊息裡，不只在最後的總計。

這一題刻意把報表帶弄壞，攔下 ``test_report_marks_only_unreached_decay_windows_unavailable``
的 AssertionError，檢查訊息裡有「第幾帶、中心頻率、離 −25／−35 dB 的邊際」。修前那一帶
的斷言沒有訊息，這一題就紅；修後每個逐帶斷言都帶同一段邊際。
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from aosr.config.frequency_axis import GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ
from tests.engine import test_three_lane_report as report_test

_BAND_LINE_RE = re.compile(
    r"第 (\d+) 帶 (\S+ Hz)：離 -25 dB ([+-]\d+\.\d+) dB、離 -35 dB ([+-]\d+\.\d+) dB"
)


def _broken_band() -> SimpleNamespace:
    """T20_ONLY 那一組的 1 kHz 帶本來可估 T20；把 t20_s 拿掉讓逐帶斷言先紅。"""
    return SimpleNamespace(
        center_frequency_hz=1000.0,
        total_energy=1.0,
        geometric_energy=1.0,
        t20_s=None,
        t20_unavailable_reason=None,
        t30_s=1.0,
        t30_unavailable_reason=None,
    )


def test_per_band_assertion_message_carries_both_margins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """弄壞一帶的 T20 欄位；AssertionError 要說得出這一帶離兩個下緣多遠。"""
    broken = SimpleNamespace(points=(object(),), bands=(_broken_band(),))
    monkeypatch.setattr(report_test, "_solve_fake_report", lambda *_args, **_kwargs: broken)

    with pytest.raises(AssertionError) as caught:
        report_test.test_report_marks_only_unreached_decay_windows_unavailable(
            monkeypatch,
            report_test.T20_ONLY_IMPEDANCE_MULTIPLE,
            True,
            None,
            "-35 dB",
        )

    message = str(caught.value)
    assert "第 0 帶 1000 Hz" in message, message
    assert "離 -25 dB" in message, message
    assert "離 -35 dB" in message, message


def _parsed_band_margins(stdout: str) -> list[tuple[int, str, float, float]]:
    return [
        (int(band_index), band_label, float(margin25), float(margin35))
        for band_index, band_label, margin25, margin35 in _BAND_LINE_RE.findall(stdout)
    ]


@pytest.mark.parametrize(
    ("impedance_multiple", "t20_available", "t20_lower", "t30_lower"),
    (
        (report_test.T20_ONLY_IMPEDANCE_MULTIPLE, True, None, "-35 dB"),
        (report_test.UNREACHED_T20_IMPEDANCE_MULTIPLE, False, "-25 dB", "-35 dB"),
    ),
)
def test_decay_margin_stdout_prints_both_closest_margins(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    impedance_multiple: float,
    t20_available: bool,
    t20_lower: str | None,
    t30_lower: str,
) -> None:
    """兩組輸入通過時都要直接印出距 -25 dB 與 -35 dB 最近值（含頻帶）並標明最近。"""
    report_test.test_report_marks_only_unreached_decay_windows_unavailable(
        monkeypatch,
        impedance_multiple,
        t20_available,
        t20_lower,
        t30_lower,
    )
    out = capsys.readouterr().out
    per_band = _parsed_band_margins(out)
    assert len(per_band) == len(GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ), out
    closest25 = min(per_band, key=lambda row: abs(row[2]))
    closest35 = min(per_band, key=lambda row: abs(row[3]))
    assert f"距 -25 dB 最近（第 {closest25[0]} 帶 {closest25[1]}）：{closest25[2]:+.6f} dB" in out, out
    assert f"距 -35 dB 最近（第 {closest35[0]} 帶 {closest35[1]}）：{closest35[3]:+.6f} dB" in out, out
