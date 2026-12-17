"""#1984 第 3 波第 1 題（Florian 2026-12-16）：早期反射 0→20 ms 權重 1.0→0.5、家用與專業兩套門檻。

資料全是自己編的合成反射。每一題的期望值都在考卷裡手算；可微版另外跟既有評分逐區比到 1e-12。
"""
from __future__ import annotations

import json
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import ValidationError

from aosr.config.quality_targets import QualityPurpose, SettingEntry, TargetEntry, load_quality_targets
from aosr.reporting.display import LABELS
from aosr.scoring.contract import CategoryEvaluation, Flag
from aosr.scoring.direction_zones import DirectionZone
from aosr.scoring.reflections_contract import ReflectionChannel, ReflectionsAndEchoPayload
from aosr.scoring.reflections_cost import cost_reflections_evaluation, reflections_registry_sources
from tests.engine import _reflection_time_weight_cases as cases
from tests.engine._reflection_time_weight_cases import HOME, RFZ, Echo

FRONT, LATERAL, REAR, VERTICAL = (DirectionZone.FRONT, DirectionZone.LATERAL, DirectionZone.REAR, DirectionZone.VERTICAL)
PREFIX = "reflections_and_echo."
AT_ZERO, AT_WINDOW = PREFIX + "time_weight_at_zero_ms", PREFIX + "time_weight_at_window_ms"
# 區代價＝區超標 dB ÷ 10（登記簿 zone_excess_db 的較差參考，這一支沒有改它）。
SCALE_DB = 10.0
# Python 與可微版逐區容許差：票 #1984 驗收條件寫的 1e-12 dB，比登記的精度契約更緊。
AGREE = 1e-12


def _value(purpose: QualityPurpose, key: str) -> float:
    entry = purpose.entry(key)
    assert isinstance(entry, SettingEntry) and isinstance(entry.value, float)
    return entry.value


def _changed(purpose: QualityPurpose, values: dict[str, float]) -> QualityPurpose:
    return purpose.model_copy(update={"setting": tuple(
        item.model_copy(update={"value": values[item.key]}) if item.key in values else item for item in purpose.setting)})


# ---- 登記簿 ----


@pytest.mark.parametrize("name", [HOME, RFZ])
def test_time_weights_live_in_the_registry_for_both_purposes(name: str) -> None:
    purpose = cases.purpose(name)
    for key, value in ((AT_ZERO, 1.0), (AT_WINDOW, 0.5)):
        entry = purpose.entry(key)
        assert isinstance(entry, SettingEntry)
        assert (entry.value, entry.unit, entry.status, entry.source_kind) == (value, "1", "baseline", "product_choice")
        assert "2026-12-16" in entry.source and "#1984" in entry.source
    sources = dict(reflections_registry_sources(purpose))
    assert sources[AT_ZERO] == sources[AT_WINDOW] == "baseline"


def test_home_and_rfz_zone_thresholds() -> None:
    def thresholds(name: str) -> dict[str, float]:
        return {zone.value: _value(cases.purpose(name), f"{PREFIX}zone_threshold_db.{zone.value}") for zone in DirectionZone}

    assert thresholds(HOME) == {"front": -10.0, "lateral": -6.0, "rear": -10.0, "vertical": -10.0}
    assert thresholds(RFZ) == {"front": -15.0, "lateral": -15.0, "rear": -15.0, "vertical": -15.0}


def test_rfz_purpose_only_differs_from_home_in_the_four_thresholds() -> None:
    """第二套用途是照家用抄一份：除了四區門檻，其餘每一格（含第一階段那一段）都要跟家用一樣，漏改一邊就紅。"""
    registry = load_quality_targets(cases.TARGETS)
    allowed = {f"{PREFIX}zone_threshold_db.{zone.value}" for zone in DirectionZone}

    def rest(purpose: QualityPurpose) -> dict[str, object]:
        return {entry.key: entry for entry in purpose.entries if entry.key not in allowed}

    assert rest(registry.purpose(RFZ)) == rest(registry.purpose(HOME))
    assert {entry.key for entry in registry.purpose(RFZ).entries} >= allowed
    assert registry.stage_one(RFZ).entries == registry.stage_one(HOME).entries


def test_rfz_purpose_has_a_display_name() -> None:
    assert LABELS[RFZ] == "專業控制室（RFZ）"


# ---- 權重與門檻 ----


@pytest.mark.parametrize(("delay_ms", "weight"), [(0.0, 1.0), (10.0, 0.75), (20.0, 0.5)])
def test_weight_falls_linearly_from_zero_to_the_window(delay_ms: float, weight: float) -> None:
    """−4 dB 打在前方門檻 −10 dB 上，超標 6 dB，乘上那個延遲的權重。"""
    found = cases.components(cases.cost((Echo(FRONT, delay_ms, -4.0),)))
    assert found["left.front"] * SCALE_DB == pytest.approx(6.0 * weight, abs=1e-9)
    assert sum(found.values()) == pytest.approx(found["left.front"])


def test_later_stronger_reflection_does_not_hide_the_earlier_one() -> None:
    """早 2 ms −9.2 dB：0.95×0.8＝0.76；晚 18 ms −9.0 dB：0.55×1.0＝0.55。取大的 0.76，不是最強那條的 0.55。"""
    pair = (Echo(REAR, 2.0, -9.2), Echo(REAR, 18.0, -9.0))
    evaluated = cases.cost(pair)
    assert cases.components(evaluated)["left.rear"] * SCALE_DB == pytest.approx(0.76, abs=1e-9)
    with jax.enable_x64(True):
        found, _, _ = cases.jax_cost(cases.records(pair)[0], cases.purpose(HOME))
        assert float(found.zone_excess_db[tuple(DirectionZone).index(REAR)]) == pytest.approx(0.76, abs=1e-9)
    # 診斷欄照舊記沒加權的最強那條，反射左右差讀的是它。
    payload = evaluated.payload
    assert isinstance(payload, ReflectionsAndEchoPayload)
    rear = next(zone for zone in payload.channels[0].zones if zone.zone is REAR)
    assert all(point.strongest_level_db == pytest.approx(-9.0) and point.strongest_delay_s == pytest.approx(0.018)
               for point in rear.points)


@pytest.mark.parametrize(("zone", "level_db", "excess_db"), [
    (FRONT, -8.0, 2.0), (REAR, -8.0, 2.0), (VERTICAL, -8.0, 2.0),
    (LATERAL, -8.0, 0.0), (LATERAL, -4.0, 2.0), (LATERAL, -30.0, 0.0), (FRONT, -30.0, 0.0),
])
def test_home_thresholds_only_punish_the_excess(zone: DirectionZone, level_db: float, excess_db: float) -> None:
    evaluated = cases.cost((Echo(zone, 0.0, level_db),))
    assert cases.components(evaluated)[f"left.{zone.value}"] * SCALE_DB == pytest.approx(excess_db, abs=1e-9)
    raised = {flag.value for flag in evaluated.flags if flag.value.endswith("_above_threshold")}
    assert raised == ({f"reflection_{zone.value}_above_threshold"} if excess_db > 0.0 else set())


@pytest.mark.parametrize("zone", list(DirectionZone))
@pytest.mark.parametrize(("level_db", "excess_db"), [(-12.0, 3.0), (-16.0, 0.0)])
def test_rfz_thresholds_are_minus_fifteen_in_every_zone(zone: DirectionZone, level_db: float, excess_db: float) -> None:
    found = cases.components(cases.cost((Echo(zone, 0.0, level_db),), name=RFZ))
    assert found[f"left.{zone.value}"] * SCALE_DB == pytest.approx(excess_db, abs=1e-9)


def test_slight_excess_at_the_window_end_still_raises_the_flag() -> None:
    """窗尾那一條權重最小（0.5）也大於 0：只要有一條超過門檻就掛標記。"""
    evaluated = cases.cost((Echo(FRONT, 20.0, -9.9),))
    assert Flag.REFLECTION_FRONT_ABOVE_THRESHOLD in evaluated.flags
    assert cases.components(evaluated)["left.front"] * SCALE_DB == pytest.approx(0.05, abs=1e-9)


def test_silent_room_costs_nothing_and_raises_no_flag() -> None:
    evaluated = cases.cost(())
    assert set(cases.components(evaluated).values()) == {0.0}
    assert not [flag for flag in evaluated.flags if flag.value.endswith("_above_threshold")]


# ---- 改設定只重算代價 ----


def test_weights_are_cost_settings_and_recost_from_the_same_evaluation() -> None:
    """改權重不動評估器身分；兩端都填 1 就回到沒有時間加權的老算法。"""
    measured = cases.evaluate((Echo(REAR, 2.0, -9.2), Echo(REAR, 18.0, -9.0)))
    flat = cost_reflections_evaluation(measured, _changed(cases.purpose(HOME), {AT_WINDOW: 1.0}), "flat")
    assert cases.components(flat)["left.rear"] * SCALE_DB == pytest.approx(1.0, abs=1e-9)
    assert flat.settings_fingerprint == measured.settings_fingerprint
    assert flat.payload == measured.payload


@pytest.mark.parametrize("values", [{AT_ZERO: 0.5, AT_WINDOW: 1.0}, {AT_WINDOW: 0.0}, {AT_WINDOW: -0.5}])
def test_weights_that_grow_or_vanish_are_rejected(values: dict[str, float]) -> None:
    """只留非支配的反射，前提是越晚權重越小、而且都大於 0；設定破了這個前提要拒收，不能靜靜算錯。"""
    measured = cases.evaluate((Echo(REAR, 2.0, -9.2),))
    changed = _changed(cases.purpose(HOME), values)
    with pytest.raises(ValueError, match="時間權重"):
        cost_reflections_evaluation(measured, changed, "bad")
    with pytest.raises(ValueError, match="時間權重"):
        cases.jax_cost(cases.records(())[0], changed)


# ---- Python 與可微版逐區相同 ----


def _random_echoes(seed: int) -> tuple[Echo, ...]:
    """每區六條、延遲 0～22 ms（含剛好 0 與 20、也有窗外）、逐頻聲級 −30～+1 dB，早晚強弱交錯。"""
    rng = np.random.default_rng(seed)
    found = []
    for zone in DirectionZone:
        delays = [0.0, 20.0, *rng.uniform(0.0, 22.0, 4)]
        found += [Echo(zone, float(delay), tuple(float(v) for v in rng.uniform(-30.0, 1.0, len(cases.AXIS_HZ))))
                  for delay in delays]
    return tuple(found)


def _by_hand(echoes: tuple[Echo, ...], purpose: QualityPurpose, zone: DirectionZone) -> float:
    """不經任何產品計分函式：逐條算 w×max(0, L−門檻)，取最大，再照兩端切到 300 Hz 與 8 kHz 的八度格平均。"""
    threshold = _value(purpose, f"{PREFIX}zone_threshold_db.{zone.value}")
    logs = np.log2([f for f in cases.AXIS_HZ if 300.0 <= f <= 8000.0])
    edges = np.concatenate(([logs[0]], (logs[1:] + logs[:-1]) / 2, [logs[-1]]))
    inside = [i for i, f in enumerate(cases.AXIS_HZ) if 300.0 <= f <= 8000.0]
    worst = np.zeros(len(inside))
    for echo in echoes:
        if echo.zone is zone and echo.delay_ms <= 20.0:
            assert isinstance(echo.level_db, tuple)
            levels = np.asarray([echo.level_db[i] for i in inside])
            worst = np.maximum(worst, (1.0 - 0.025 * echo.delay_ms) * np.maximum(levels - threshold, 0.0))
    return float(np.sum(worst * np.diff(edges)) / (edges[-1] - edges[0]))


def test_python_and_differentiable_scores_agree_zone_by_zone() -> None:
    """兩套用途 × 二十組早晚交錯的多路徑：逐區 dB、區代價、單支代價差都小於 1e-12，梯度有限。"""
    largest = 0.0
    with jax.enable_x64(True):
        for name, seed in product((HOME, RFZ), range(20)):
            purpose, echoes = cases.purpose(name), _random_echoes(seed)
            goal = purpose.entry(PREFIX + "zone_excess_db")
            assert isinstance(goal, TargetEntry) and goal.worse_reference == SCALE_DB
            found = cases.components(cases.cost(echoes, name=name))
            expected = np.asarray([found[f"left.{zone.value}"] for zone in DirectionZone])
            record = cases.records(echoes)[0]
            actual, _, energy = cases.jax_cost(record, purpose)
            largest = max(largest, float(np.max(np.abs(np.asarray(actual.zone_excess_db) - expected * SCALE_DB))),
                          float(np.max(np.abs(np.asarray(actual.zone_cost) - expected))),
                          abs(float(actual.channel_cost) - float(np.mean(expected))))
            by_hand = [_by_hand(echoes, purpose, zone) for zone in DirectionZone]
            np.testing.assert_allclose(expected * SCALE_DB, by_hand, rtol=0, atol=1e-9)

            def total(values: jax.Array) -> jax.Array:
                return cases.jax_cost(record, purpose, values)[0].channel_cost

            gradient = np.asarray(jax.grad(total)(jnp.asarray(energy)))
            assert np.all(np.isfinite(gradient)) and np.any(gradient > 0.0)
    assert largest < AGREE, largest


def test_gradient_is_finite_at_zero_energy_threshold_and_ties() -> None:
    """全零能量、剛好踩在門檻、兩條同延遲同聲級：梯度都有限，沒有 NaN。"""
    for echoes in ((), (Echo(FRONT, 5.0, -10.0),), (Echo(FRONT, 5.0, -4.0), Echo(FRONT, 5.0, -4.0))):
        with jax.enable_x64(True):
            record = cases.records(echoes)[0]
            _, _, energy = cases.jax_cost(record, cases.purpose(HOME))
            gradient = np.asarray(jax.grad(
                lambda values: cases.jax_cost(record, cases.purpose(HOME), values)[0].channel_cost)(jnp.asarray(energy)))
        assert np.all(np.isfinite(gradient))


# ---- 輸出格式 ----


def test_only_undominated_earlier_candidates_are_kept_and_old_files_still_load() -> None:
    """早的比晚的弱才留；被又早又強的蓋過的不留。舊結果檔沒有這一欄，讀回就只用最強那一條。"""
    measured = cases.evaluate((Echo(REAR, 2.0, -9.2), Echo(REAR, 5.0, -9.5), Echo(REAR, 18.0, -9.0), Echo(FRONT, 1.0, -3.0),
                               Echo(FRONT, 9.0, -5.0)))
    payload = measured.payload
    assert isinstance(payload, ReflectionsAndEchoPayload)
    zones = {zone.zone: zone for zone in payload.channels[0].zones}
    for point in zones[REAR].points:
        assert [level for level, _ in point.skyline] == pytest.approx([-9.2, -9.0])
        assert [delay for _, delay in point.skyline] == pytest.approx([0.002, 0.018])
    assert all(len(point.skyline) == 1 for point in zones[FRONT].points)
    assert ReflectionsAndEchoPayload.model_validate_json(payload.model_dump_json()) == payload
    document = payload.model_dump(mode="python")
    for channel in document["channels"]:
        for zone in channel["zones"]:
            for point in zone["points"]:
                point.pop("earlier_candidates", None)
    old = ReflectionsAndEchoPayload.model_validate(document)
    costed = cost_reflections_evaluation(measured.model_copy(update={"payload": old}), cases.purpose(HOME), "old")
    assert cases.components(costed)["left.rear"] * SCALE_DB == pytest.approx(0.55, abs=1e-9)


# ---- 候選要對得上同區路徑與總能量（#1988 第 1 輪返工）----

SILENT = float("-inf")
ZERO_PATH, OVER_TOTAL = "零能量路徑", "超過同區總能量"


def _payload(evaluated: CategoryEvaluation) -> ReflectionsAndEchoPayload:
    assert isinstance(evaluated.payload, ReflectionsAndEchoPayload)
    return evaluated.payload


def _delay(evaluated: CategoryEvaluation, zone: DirectionZone, near_ms: float) -> float:
    """左聲道同區那條路徑存進檔裡的延遲（減過直達延遲，跟整數毫秒差在最後幾位）。"""
    found = {path.relative_direct_delay_s for path in _payload(evaluated).channels[0].reflections
             if path.zone is zone and path.relative_direct_delay_s == pytest.approx(near_ms / 1000.0, abs=1e-12)}
    assert len(found) == 1
    return found.pop()


def _forged(evaluated: CategoryEvaluation, zone: DirectionZone, *candidates: tuple[float, float]) -> CategoryEvaluation:
    """只把左聲道那一區每個頻點的較早候選換掉，其餘一字不動；``model_copy`` 不跑檢查，寫成 JSON 就是一份偽造的檔。"""
    payload = _payload(evaluated)
    channel = payload.channels[0]
    target = next(item for item in channel.zones if item.zone is zone)
    assert target.points
    forged = target.model_copy(update={"points": tuple(
        point.model_copy(update={"earlier_candidates": candidates}) for point in target.points)})
    changed = channel.model_copy(update={"zones": tuple(forged if item is target else item for item in channel.zones)})
    return evaluated.model_copy(update={"payload": payload.model_copy(update={"channels": (changed, *payload.channels[1:])})})


def _assert_rejected(forged: CategoryEvaluation, message: str) -> None:
    """單獨讀 payload、讀整份評估，兩個 JSON 入口都要拒收。"""
    with pytest.raises(ValidationError, match=message):
        ReflectionsAndEchoPayload.model_validate_json(_payload(forged).model_dump_json())
    with pytest.raises(ValidationError, match=message):
        CategoryEvaluation.model_validate_json(forged.model_dump_json())


def _assert_accepted(evaluated: CategoryEvaluation) -> None:
    payload = _payload(evaluated)
    assert ReflectionsAndEchoPayload.model_validate_json(payload.model_dump_json()) == payload
    assert CategoryEvaluation.model_validate_json(evaluated.model_dump_json()) == evaluated


def test_candidate_cannot_borrow_the_delay_of_a_silent_path() -> None:
    """2 ms 那條全頻零能量，偽填 (−9.1 dB, 2 ms) 會把前區超標從 0.55 墊成 0.855 dB。

    同區另有 18、19 ms 兩條 −9 dB，總能量約 −5.99 dB，裝得下候選加最強的 −6.04 dB：總能量那道檢查看不出來，只有路徑
    這道擋得住。
    """
    evaluated = cases.evaluate((Echo(FRONT, 2.0, SILENT), Echo(FRONT, 18.0, -9.0), Echo(FRONT, 19.0, -9.0)))
    honest = cost_reflections_evaluation(evaluated, cases.purpose(HOME), "honest")
    assert cases.components(honest)["left.front"] * SCALE_DB == pytest.approx(0.55, abs=1e-9)
    _assert_rejected(_forged(evaluated, FRONT, (-9.1, _delay(evaluated, FRONT, 2.0))), ZERO_PATH)


def test_silent_path_borrowing_is_rejected_when_the_zone_has_no_spare_energy() -> None:
    """審查原本那個反例：同區只有 2 ms 零能量與 18 ms −9 dB；兩道檢查都不放行，先響哪一道不限。"""
    evaluated = cases.evaluate((Echo(FRONT, 2.0, SILENT), Echo(FRONT, 18.0, -9.0)))
    _assert_rejected(_forged(evaluated, FRONT, (-9.1, _delay(evaluated, FRONT, 2.0))), f"{ZERO_PATH}|{OVER_TOTAL}")


def test_furnished_channel_cannot_borrow_an_approximately_silent_path() -> None:
    """有家具的聲道用「近似零能量」那個原因碼，一樣不准借。"""
    evaluated = cases.evaluate((Echo(FRONT, 2.0, SILENT), Echo(FRONT, 18.0, -9.0), Echo(FRONT, 19.0, -9.0)))
    delay = _delay(evaluated, FRONT, 2.0)

    def channel(source: CategoryEvaluation) -> str:
        text = _payload(source).channels[0].model_copy(update={"coverage": "approximate"}).model_dump_json()
        for code in ("zero_reflection_energy", "no_reflection_in_zone_point"):
            text = text.replace(f'"{code}"', f'"approximate_{code}"')
        return text

    honest = ReflectionChannel.model_validate_json(channel(evaluated))
    silent = next(path for path in honest.reflections if path.relative_direct_delay_s == delay)
    assert silent.broadband_reason_codes == ("approximate_zero_reflection_energy",)
    with pytest.raises(ValidationError, match=ZERO_PATH):
        ReflectionChannel.model_validate_json(channel(_forged(evaluated, FRONT, (-9.1, delay))))


def test_candidates_plus_strongest_cannot_exceed_the_zone_total() -> None:
    """2 ms −30 dB、18 ms −9 dB 的同區總能量是 −8.9656 dB；候選偽填成 −9.1 dB，兩條加起來至少 −6.0394 dB。"""
    evaluated = cases.evaluate((Echo(FRONT, 2.0, -30.0), Echo(FRONT, 18.0, -9.0)))
    front = next(zone for zone in _payload(evaluated).channels[0].zones if zone.zone is FRONT)
    assert [point.total_energy_db.value for point in front.points] == pytest.approx([-8.965639052] * len(front.points))
    _assert_accepted(evaluated)
    _assert_rejected(_forged(evaluated, FRONT, (-9.1, _delay(evaluated, FRONT, 2.0))), OVER_TOTAL)


def test_every_earlier_candidate_counts_towards_the_zone_total() -> None:
    """三條候選各自跟最強那條相加都裝得下，全部加起來才超過：少算一條就漏掉。"""
    evaluated = cases.evaluate((Echo(FRONT, 2.0, -20.0), Echo(FRONT, 5.0, -19.0), Echo(FRONT, 9.0, -18.0),
                                Echo(FRONT, 18.0, -9.0)))
    _assert_accepted(evaluated)
    delays = [_delay(evaluated, FRONT, value) for value in (2.0, 5.0, 9.0)]
    _assert_rejected(_forged(evaluated, FRONT, *((-17.0, delay) for delay in delays)), OVER_TOTAL)


@pytest.mark.parametrize("pair", [(SILENT, -9.2), (-9.2, SILENT)])
def test_same_delay_with_one_sounding_path_is_accepted(pair: tuple[float, float]) -> None:
    """同區同延遲兩條，一條零能量、一條有能量：候選是有能量那條的，誰先誰後都照收。"""
    evaluated = cases.evaluate((*(Echo(REAR, 2.0, level) for level in pair), Echo(REAR, 18.0, -9.0)))
    rear = next(zone for zone in _payload(evaluated).channels[0].zones if zone.zone is REAR)
    assert all([level for level, _ in point.earlier_candidates] == pytest.approx([-9.2]) for point in rear.points)
    _assert_accepted(evaluated)


def test_paths_sounding_at_one_or_only_unscored_frequencies_are_accepted() -> None:
    """只在一個評估頻點有能量的照樣當候選；只在評估範圍外有能量的標零能量，本來就不會是候選。兩種檔都照收。"""
    one_point = tuple(-9.2 if hz == 1000.0 else SILENT for hz in cases.AXIS_HZ)
    outside = tuple(SILENT if 300.0 <= hz <= 8000.0 else -9.2 for hz in cases.AXIS_HZ)
    assert any(level > SILENT for level in outside)
    evaluated = cases.evaluate((Echo(REAR, 2.0, one_point), Echo(REAR, 18.0, -9.0),
                                Echo(FRONT, 2.0, outside), Echo(FRONT, 18.0, -9.0)))
    zones = {zone.zone: zone for zone in _payload(evaluated).channels[0].zones}
    assert [point.frequency_hz for point in zones[REAR].points if point.earlier_candidates] == [1000.0]
    assert not any(point.earlier_candidates for point in zones[FRONT].points)
    _assert_accepted(evaluated)


def test_old_json_without_the_candidate_field_still_loads() -> None:
    """舊結果檔沒有這一欄；就算同區有零能量路徑也照收，讀回只剩最強那一條。"""
    evaluated = cases.evaluate((Echo(REAR, 1.0, SILENT), Echo(REAR, 2.0, -9.2), Echo(REAR, 18.0, -9.0)))
    document = json.loads(evaluated.model_dump_json())
    removed = [point.pop("earlier_candidates", None) for channel in document["payload"]["channels"]
               for zone in channel["zones"] for point in zone["points"]]
    assert any(removed)
    old = _payload(CategoryEvaluation.model_validate_json(json.dumps(document)))
    assert all(len(point.skyline) <= 1 for channel in old.channels for zone in channel.zones for point in zone.points)


@pytest.mark.parametrize("seed", range(20))
def test_computed_results_always_pass_the_candidate_checks(seed: int) -> None:
    """真的算出來的多路徑結果不准被誤擋。"""
    _assert_accepted(cases.evaluate(_random_echoes(seed)))
