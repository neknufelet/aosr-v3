"""六類終點三組數的人看段落；不求值、不改任何結果。"""
from __future__ import annotations

from collections.abc import Iterable

from aosr.gradient.endpoint_six import EndpointSix, FloorBreach, SixComparison, SixScores
from aosr.reporting.display import LABELS, listening_point_label
from aosr.scoring.category_registry import EliminationReason
from aosr.scoring.ranking_models import CandidateStatus

_LABELS = ('音色平衡', '聆聽區穩定性', '反射與回聲', '殘響', '聲道匹配', '低頻響應（產品頻帶、無代理）')
_SAME_RULER_LABELS = (*_LABELS[:5], '低頻響應（三項低頻尺）')
_AXIS_LABELS = ('低段', '中段', '座位')
OLD_RULER_NOTE = '舊尺：這份終點的搜尋總分用的是舊的低頻分數，跟 02、04 的低頻分數不是同一把，不能互相比'
_NOT_COMPARED = '兩邊的尺不同，不比'
_UNKNOWN_CODE = '這份程式不認得的原因'
_FLOOR_CODES = frozenset(reason.value for reason in EliminationReason)
_UNITS = {'dB/oct': 'dB／八度', 'ms': '毫秒'}


def _number(value: float | None) -> str:
    return '不可估' if value is None else f'{value:.12g}'


def _ruler_differs(full: float | None, reference: float | None, difference: float | None) -> bool:
    """兩邊都有值卻沒有差：那一類兩邊不是同一把尺（#1986 起的低頻）；舊檔存了差就照印。"""
    return difference is None and full is not None and reference is not None


def _breach_text(breach: FloorBreach) -> str:
    """一條硬底線：哪一項、最差多少、上限多少、超出多少、哪兩支聲道、哪個座位；沒有數字的只印哪一項。"""
    name = LABELS.get(breach.reason, _UNKNOWN_CODE)
    if breach.worst is None or breach.limit is None:
        return name
    unit = _UNITS.get(breach.unit or '', breach.unit or '')
    pair = '' if breach.roles is None else '對'.join(LABELS.get(role, role) for role in breach.roles)
    seat = '' if breach.receiver_id is None else f'座位：{listening_point_label(breach.receiver_id)}'
    where = '，'.join(part for part in (pair, seat) if part)
    return (f'{name}：最差 {breach.worst:.6g} {unit}，上限 {breach.limit:.6g} {unit}，超出 {breach.worst - breach.limit:.6g} {unit}'
            + (f'（{where}）' if where else ''))


def _words(codes: Iterable[str]) -> str:
    return '、'.join(dict.fromkeys(LABELS.get(code, _UNKNOWN_CODE) for code in codes))


def _eliminated(value: SixComparison) -> bool:
    return (value.numpy_unavailable_reason or '').partition(': ')[0] == CandidateStatus.ELIMINATED.value


def _unranked_lines(label: str, value: SixComparison) -> list[str]:
    """正式評分沒給名次的原因，全用白話：超線逐條講哪一項、差多少；舊檔沒存的照實說沒存。存檔的代碼不原樣印出來。"""
    if value.numpy_unavailable_reason is None:
        return []
    status, _, joined = value.numpy_unavailable_reason.partition(': ')
    codes = [code for code in joined.split(',') if code]
    if not _eliminated(value):
        return [f'  {label}正式評分不可估（{LABELS.get(status, _UNKNOWN_CODE)}）' + (f'：{_words(codes)}' if codes else '')]
    # 「狀態: 代碼」的代碼是各類自己的不可估原因；踩到哪條底線另存在 ``floor_breaches``，#1795 之前的檔通常連那一項都沒有。
    floors = [code for code in codes if code in _FLOOR_CODES]
    others = [code for code in codes if code not in _FLOOR_CODES]
    head = f'  {label}超過硬底線，正式評分淘汰、不排名'
    if value.floor_breaches:
        lines = [f'{head}：', *(f'    {_breach_text(item)}' for item in value.floor_breaches)]
    elif floors:
        lines = [f'{head}：{_words(floors)}；這份舊紀錄沒有存差多少']
    else:
        lines = [f'{head}；這份舊紀錄沒有存是哪一項、差多少']
    return [*lines, *([f'  {label}正式評分另有不可估的項目：{_words(others)}'] if others else [])]


def _old_ruler_comparison(label: str, value: SixComparison, search: str, product: str) -> list[str]:
    rows = tuple(zip(_LABELS, value.reduced.categories, value.full.categories, value.numpy_categories,
                     value.implementation_categories, strict=True))
    differs = any(_ruler_differs(*row[2:]) for row in rows)
    scope, ruler = ('（只算同一把尺的五類）', '，低頻用三項低頻尺') if differs else ('', '')
    official = '已淘汰、沒有總分' if _eliminated(value) else _number(value.numpy_total)
    lines = [f'  {label}替身誤差：J（含代理、低頻 {search} 的搜尋目標），'
        f'替身 {_number(value.reduced.objective_total)}、完整 {_number(value.full.objective_total)}；'
        f'完整減替身 {_number(value.surrogate_difference)}',
        f'  {label}實作差：product_total（完整聲壓的無代理產品總分、低頻 {product}），'
        f'JAX（雙精度評分）{_number(value.full.product_total)}、numpy（正式六類評分{ruler}）{official}；'
        f'JAX 減 numpy{scope or " "}{_number(value.implementation_difference)}',
        f'  {label}逐類表：類別｜替身產品代價｜完整產品代價｜numpy（正式評分）代價｜JAX 減 numpy']
    for name, reduced, full, reference, difference in rows:
        compared = _NOT_COMPARED if _ruler_differs(full, reference, difference) else _number(difference)
        lines.append(f'    {name}｜{_number(reduced)}｜{_number(full)}｜{_number(reference)}｜{compared}')
    lines += _unranked_lines(label, value)
    for name, scores in (('替身', value.reduced), ('完整', value.full)):
        lines.append(f'  {label}{name}：proxy（大峰代理）{_number(scores.proxy_db)} dB；'
            f'低頻搜尋目標 {_number(scores.low_frequency_objective)}；J（六類搜尋目標）{_number(scores.objective_total)}；'
            f'product_total（無代理產品合分）{_number(scores.product_total)}')
    notes = value.crossover
    lines.append(f'  {label}：f_s（Schroeder 交接頻率，Hz）{_number(notes.schroeder_frequency_hz)}；'
        f'capped_by_upper_limit（交接超過上限而截斷）{notes.capped_by_upper_limit}；'
        f'殘響頻帶數 {notes.reverberation_band_count}')
    return lines


def _old_ruler_lines(value: EndpointSix) -> list[str]:
    """v5 舊檔照存的數字印：那時搜尋用舊的低頻分數、另混大峰代理，低頻那一格兩邊不是同一把尺。"""
    search = '～'.join(f'{f:g}' for f in value.search_range_hz) + ' Hz'
    product = '～'.join(f'{f:g}' for f in value.product_range_hz) + ' Hz'
    lines = [f'  {OLD_RULER_NOTE}', *_old_ruler_comparison('終點', value.endpoint, search, product), *_old_ruler_comparison('原牆基準', value.baseline, search, product)]
    gain = value.improvement
    for name, scores in (('替身', gain.reduced), ('完整', gain.full)):
        lines.append(f'  改善（原牆減終點，{name}）：J（六類搜尋目標）{_number(scores.objective_total)}；'
            f'product_total（無代理產品合分）{_number(scores.product_total)}；proxy（大峰代理）{_number(scores.proxy_db)} dB')
        lines.extend(f'    {label}改善 {_number(cost)}' for label, cost in zip(_LABELS, scores.categories, strict=True))
    lines.append(f'  numpy（正式評分）產品總分改善 {_number(gain.numpy_total)}')
    lines.extend(f'    {label}改善 {_number(cost)}' for label, cost in zip(_LABELS, gain.numpy_categories, strict=True))
    return lines


def _axes(scores: SixScores) -> str:
    axes = scores.low_frequency_axes
    if axes is None:
        raise ValueError('這份終點沒有低頻三軸，不能照同一把尺印')
    return '、'.join(f'{name} {_number(value)}' for name, value in zip(_AXIS_LABELS, axes, strict=True))


def _comparison(label: str, value: SixComparison) -> list[str]:
    official = '已淘汰、沒有總分' if _eliminated(value) else _number(value.numpy_total)
    lines = [f'  {label}替身誤差：總分，替身 {_number(value.reduced.objective_total)}、完整 {_number(value.full.objective_total)}；'
        f'完整減替身 {_number(value.surrogate_difference)}',
        f'  {label}實作差：總分（完整聲壓），搜尋用的算式（JAX）{_number(value.full.product_total)}、'
        f'正式評分（numpy）{official}；搜尋減正式 {_number(value.implementation_difference)}',
        f'  {label}逐類表：類別｜替身代價｜完整代價｜正式評分代價｜搜尋減正式']
    lines.extend(f'    {name}｜{_number(reduced)}｜{_number(full)}｜{_number(reference)}｜{_number(difference)}'
        for name, reduced, full, reference, difference in zip(_SAME_RULER_LABELS, value.reduced.categories,
            value.full.categories, value.numpy_categories, value.implementation_categories, strict=True))
    lines += _unranked_lines(label, value)
    lines.extend(f'  {label}{name}：低頻三軸代價 {_axes(scores)}' for name, scores in (('替身', value.reduced), ('完整', value.full)))
    notes = value.crossover
    lines.append(f'  {label}：f_s（Schroeder 交接頻率，Hz）{_number(notes.schroeder_frequency_hz)}；'
        f'capped_by_upper_limit（交接超過上限而截斷）{notes.capped_by_upper_limit}；'
        f'殘響頻帶數 {notes.reverberation_band_count}')
    return lines


def six_endpoint_lines(value: EndpointSix) -> list[str]:
    """基準與終點各列三組數；改善只比較同一定義，正數代表終點較低。舊低頻尺的檔照原來的字印、標明舊尺。"""
    if not value.same_ruler():
        return _old_ruler_lines(value)
    scored = '～'.join(f'{f:g}' for f in value.search_range_hz) + ' Hz'
    lines = [f'  搜尋跟 02、04 用同一把低頻分數（{scored}，三軸相加），下面兩邊直接相減',
             *_comparison('終點', value.endpoint), *_comparison('原牆基準', value.baseline)]
    gain = value.improvement
    for name, total, costs in (('替身', gain.reduced.objective_total, gain.reduced.categories),
                               ('完整', gain.full.objective_total, gain.full.categories),
                               ('正式評分', gain.numpy_total, gain.numpy_categories)):
        lines.append(f'  改善（原牆減終點，{name}）：總分 {_number(total)}')
        lines.extend(f'    {label}改善 {_number(cost)}' for label, cost in zip(_SAME_RULER_LABELS, costs, strict=True))
    lines.extend(f'  改善（原牆減終點，{name}）：低頻三軸代價 {_axes(scores)}' for name, scores in (('替身', gain.reduced), ('完整', gain.full)))
    return lines
