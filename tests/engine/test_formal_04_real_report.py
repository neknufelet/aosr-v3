"""真的解過房間的正式 04 直接送進防注入那一關（#2208 R2 必改一）：真的要收，拿同一份改成編的要擋。

別支終點考卷的 04 用自由場公式頂替解聲壓那一步，只能考「編的擋得住」；真解出來的報告會不會被誤擋，要真的解一次才知道。
房間公開合成：2.4 × 1.8 × 1.2 m、四角各切掉 0.4 m，喇叭、座位、阻抗全部自己編，走 04 正式管線（`run_scheme`）逐頻解，處理器一核、
一份十幾秒。兩種原牆：有吸音的，和六面硬得等於沒有損耗的——後者解出來的聲壓本來就幾乎是實數，相位只在正負兩個方向之間換，
只看「相位有沒有一直在轉」會把這種合法原牆擋掉。
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np
import pytest

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.gradient import formal_04
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._formal_case import changed_pressure, context, own_calculation, room

pytestmark = pytest.mark.xdist_group("formal-04-real")

HARD = {"kind": "constant_impedance", "impedance_pa_s_m": 4e12}  # 比空氣硬一百億倍：等於沒有損耗的牆
ROOMS = {"有吸音的原牆": lambda: room("absorbing-wall"), "硬得沒有損耗的原牆": lambda: room("hard-wall", every=HARD)}


@cache
def solved(name: str) -> SchemeResult:
    """正式 04 真的算一次（算完那一關就已經在 ``formal_04`` 裡過了一次）；同一支考卷檔裡每間只算一次。"""
    with own_calculation():
        return formal_04.formal_04(ROOMS[name](), context())


@pytest.mark.parametrize("name", ROOMS)
def test_a_really_solved_report_goes_through(name: str) -> None:
    """真的解出來的報告照收，讀回檔案再核一次也一樣；關卡交回來的聲壓就是報告裡那一份。"""
    result = SchemeResult.model_validate_json(solved(name).model_dump_json())
    found = formal_04.refuse_injected(result)
    assert found.pressure.shape == (94, 2, 7) and np.all(np.isfinite(found.pressure))
    first = [point for point in result.pairs[0].report.points or () if point.fem_energy is not None]
    assert [complex(point.fem_pressure_real or 0.0, point.fem_pressure_imag or 0.0) for point in first] == list(
        found.pressure[:, found.speaker_ids.index(result.pairs[0].speaker_id), found.receiver_ids.index(result.pairs[0].receiver_id)])


def test_the_hard_room_is_the_case_the_phase_rule_alone_would_refuse() -> None:
    """硬牆那一份真的考到例外：每一對的聲壓都幾乎是實數、而且兩個正負號都有；有吸音的那一份不是。"""
    hard = formal_04.refuse_injected(solved("硬得沒有損耗的原牆")).pressure
    assert np.all(np.abs(hard.imag) < 1e-4 * np.abs(hard.real))
    assert np.all((hard.real > 0.0).any(axis=0) & (hard.real < 0.0).any(axis=0))
    absorbing = formal_04.refuse_injected(solved("有吸音的原牆")).pressure
    assert np.all(np.abs(absorbing.imag / absorbing.real).max(axis=0) > 0.1)


type Change = Callable[[float, complex], tuple[float | None, float | None]]
FAKES: dict[str, tuple[Change, bool]] = {
    "能量開根號": (lambda frequency, value: (abs(value), 0.0), True),
    "開根號再乘固定相位": (lambda frequency, value: (abs(value) * float(np.cos(0.7)), abs(value) * float(np.sin(0.7))), True),
    "聲壓換了能量沒跟": (lambda frequency, value: (float(np.nextafter(value.real, np.inf)) * (1.0 + 1e-15), value.imag), False),
    "只有能量": (lambda frequency, value: (None, None), False),
    "缺一個頻率": (lambda frequency, value: (None, None) if frequency < 21.0 else (value.real, value.imag), False)}


@pytest.mark.parametrize("name", ROOMS)
@pytest.mark.parametrize("fake", FAKES)
def test_the_same_report_with_made_up_pressure_is_refused(name: str, fake: str) -> None:
    """同一份真報告，只把低頻換成編的，兩種原牆都要擋：硬牆的例外不能變成後門。"""
    change, follows = FAKES[fake]
    with pytest.raises(formal_04.InjectedFem, match="不是 04 自己逐頻解的"):
        formal_04.refuse_injected(changed_pressure(solved(name), change, energy_follows=follows))


def test_an_absorbing_room_cannot_borrow_the_hard_room_exception() -> None:
    """硬牆解出來的那種「只有正負兩個方向」的聲壓掛在有吸音的方案上：看的是方案的牆，照樣擋。"""
    def real_only(frequency: float, value: complex) -> tuple[float, float]:
        return (float(np.sign(value.real)) * abs(value), 0.0)
    with pytest.raises(formal_04.InjectedFem, match="相位沒有隨頻率變"):
        formal_04.refuse_injected(changed_pressure(solved("有吸音的原牆"), real_only, energy_follows=True))


@pytest.mark.parametrize(("impedance", "refused"), [(411.6, True), (HARD["impedance_pa_s_m"], False)], ids=["一整片斜牆很吸音", "斜牆也沒有損耗"])
def test_a_whole_slanted_wall_counts_when_asking_whether_the_room_loses_nothing(impedance: float, refused: bool) -> None:
    """六面都硬、只有一整片斜牆是別的材料（``corner_materials``）：斜牆會吸音，這間就不是沒有損耗的房間，「只有正負兩個方向」
    的聲壓照樣擋；斜牆也一樣硬才是真的例外，照收。聲壓是手寫的（能量 1、正負交替），不必解房間。"""
    document = room("whole-corner", every=HARD).model_dump(mode="json")
    document["scene"]["plan"]["corner_materials"] = {"front_left": {"material": HARD | {"impedance_pa_s_m": impedance}}}
    scheme = Scheme.model_validate(document)
    axis = low_frequency_axis_frequencies(scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH)[0]
    points = [{"frequency_hz": frequency, "fem_energy": 1.0, "fem_pressure_real": (-1.0) ** index, "fem_pressure_imag": 0.0}
              for index, frequency in enumerate(axis)]
    problem = formal_04.low_frequency_problem([(speaker, point.receiver_id, points) for speaker in scheme.speakers
                                               for point in scheme.receiver_set.points], scheme)
    assert (problem is not None and "相位沒有隨頻率變" in problem) if refused else problem is None
