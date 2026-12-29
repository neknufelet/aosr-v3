"""牆面材料梯度搜尋的人看報告（#561 辛一、辛三、庚三）：只讀資料夾裡的 ``project.json``、``status.json``、兩本帳、方案檔、
``result.json`` 與 ``endpoint.json``，不求值、不寫檔。

每一段（下降幾步、取規格前後值、重調幾步）、每一輪的決定、累計求值次數、停止原因、最後的可行點（每面 preset、
厚度 mm、空腔 mm；不貼的面印方案原本那面牆的材料）、值與分項。帳本照 ``read_ledger`` 逐列驗，壞列照樣報錯。
換樣板一節（庚三）：每輪列全部快速評分的值，沒進重調的標「只快速評分」、進重調的標「重調過」（重調後的值與改善），
換過去那面沒有空腔變數的另標「無可重調變數」；基準重調後的值、門檻、決定、累計求值次數、停止原因照字面。換樣板帳本讀不開
時這一節印讀不開的原因（不中斷，終點那一節照樣判過期）。這裡的值都是替身算的；完整模型確認只在終點那一節。
最後可行點：換樣板帳本有決定列取它最後一列決定（配置照那一列），否則庚二帳本有決定列取最後一列決定，否則取前段收好的
重調末列，再否則取規格那一列。
不貼的面讀 ``project.json`` 記的方案檔（讀，不核雜湊；方案檔事後換過，這裡印的是現在那一份）。
最後一節是終點：``endpoint.json`` 綁的搜尋身分、兩本帳與結果檔摘要都等於現在的、兩本帳都有收尾、結果檔宣稱的兩本帳就是
現在這兩本，才印終點數字，任一件對不上印過期，
沒有 ``endpoint.json`` 最後一行是 :data:`FULL_MODEL_LINE`。

#561 壬一（老闆 2026-10-30：「第三場一定要同時列舊分數與新分數，避免只因加了權重、排名改變，就誤以為聲學真的改善」）：
每一列印「舊合分／新合分／代理」，終點段（完整模型）另印真大峰與上界 T·ln N，並列兩行：「代理 − 內部最大殘差」
（夾擠的對象是內部最大殘差：應在 0～上界，超出——兩端各放寬終點報告記的均方根零判地板 ``rms_floor_db``——就印
:data:`PROXY_MISMATCH`，只報不判）與「真大峰」（偵測器的最高峰，只保證不大於內部最大殘差；低於它表示那個最大值
不是嚴格局部極大，例如緊貼更高的端點）。
報告只讀、不接續，所以加代理之前的資料夾（庚二帳本 v4、換樣板帳本 v1、結果 v3、終點 v2，示範房那一種）照樣讀得回，
那些列印「舊合分」並註明沒有代理；接續與終點仍拒收它們。
#990：狀態之後一行印安裝方式（:func:`mount_line`，中文、不印代號）；貼在原牆上時最後可行點每個貼樣板的面另印它背後那面原牆。
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ValidationError

from aosr.config.material_gradient import EXTRA_LABELS, MOUNT_ON_WALL, WOOL_FIELDS, MaterialGradientSettings, fixed_target_id, is_fixed_target
from aosr.geometry.shoebox import Wall
from aosr.gradient.boundary import named_materials
from aosr.gradient.depth_fit import family_fit, family_shallowest_m, fixed_material_depth_m
from aosr.gradient.fixed_surfaces import SCHEME_MATERIAL, expanded_fixed_surfaces, expanded_max_depths
from aosr.gradient.descent_stop import STOP_SMALL_GAIN, rule_conflict
from aosr.gradient.endpoint import EndpointReport
from aosr.gradient.endpoint_run import ENDPOINT_FILE, EndpointBaseline, EndpointRecord, read_endpoint, read_result
from aosr.gradient.endpoint_six_report import six_endpoint_lines
from aosr.gradient.matching_floor import enters_breach, refused_note
from aosr.gradient.material_gradient_ledger import (
    LEDGER_VERSION, LEGACY_LEDGER_VERSION, LEGACY_LEDGER_VERSIONS, OLD_RULER_LEDGER_VERSION, PRE_PROXY_LEDGER_VERSION, CandidateOutcome,
    MaterialGradientHeader, MaterialGradientRow, RoundDecision, read_ledger,
)
from aosr.gradient.run import (
    LEDGER_FILE, RESULT_FILE, STATUS_FILE, STOP_FILE, TEMPLATES_FILE, GradientProject, GradientStatus, Layout,
    file_sha256, ledger_progress, project_presets, project_settings, project_wall_materials, read_project, surface_specs,
)
from aosr.gradient.template_ledger import (
    LEGACY_TEMPLATE_LEDGER_VERSION, OLD_RULER_TEMPLATE_LEDGER_VERSION, PRE_PROXY_TEMPLATE_LEDGER_VERSION, TEMPLATE_LEDGER_VERSION,
    TemplateDecision, TemplateHeader, TemplateOutcome, TemplateRow, decisions_seconds, read_template_ledger, template_progress,
)
from aosr.materials.construction_models import Assembly, ConstantImpedance, Layer, MountedOnWall, SurfaceMaterial
from aosr.reporting.scheme import Scheme, load_scheme

FULL_MODEL_LINE: Final = "終點完整模型重算：未做（跑 endpoint <資料夾>）"
STALE_ENDPOINT_LINE: Final = "終點報告過期：endpoint.json 跟現在的帳本、結果檔或搜尋身分對不上，要重跑 endpoint"
TEMPLATE_HEADING: Final = "換樣板（替身快速評分與重調；完整模型確認只在終點那一節）："
QUICK_ONLY: Final = "只快速評分"
RETUNED: Final = "重調過"
NOT_RETUNABLE: Final = "無可重調變數"
ENDPOINT_HEADING: Final = "終點完整模型重算（"
LEGACY_SCORE_NOTE: Final = "加大峰代理之前的帳本：值就是舊合分，沒有新合分與代理（接續會拒收、要重跑）"
OLD_RULER_NOTE: Final = "舊尺：這一次搜尋用的是舊的低頻分數，跟 02、04 的低頻分數不是同一把，不能互相比；不能接續，要重新開始搜尋"
LEGACY_ROW_MARK: Final = "（無代理）"
LEGACY_ENDPOINT_NOTE: Final = "加大峰代理之前的終點：只有舊合分，沒有新合分、代理與上界"
MOUNT_ON_WALL_LINE: Final = "安裝方式：貼在原牆上（貼樣板的面新增層背後接方案原本那面牆，不是剛背；換樣板沿用）"
MOUNT_RIGID_LINE: Final = "安裝方式：剛背（樣板照原樣，新增層背後是剛性牆）"
MOUNTED_TEXT: Final = "貼在原牆上"
# 左右聲道差（最差聲道差對登記簿的硬底線，#1795）：搜尋用替身判，正式評分在終點用完整模型再判一次。
FLOOR_REFUSED: Final = "；改善過了門檻，但會讓原本沒超線的左右聲道差超過硬底線，不接受"
FLOOR_SNAPPED: Final = ("取規格之後左右聲道差超過硬底線，取規格之前沒有：現行規則沒有定這時要換哪一組規格，"
                        "搜尋照舊往下走，交出的方案可能仍然超線")
FLOOR_WORDS: Final[Mapping[bool | None, str]] = {
    True: "超過硬底線（搜尋用的替身判的，終點還要用完整模型再判一次）",
    False: "沒有超過硬底線（搜尋用的替身判的，終點還要用完整模型再判一次）",
    None: "沒有記左右聲道差有沒有超過硬底線（舊版帳本沒有這一格），不代表沒有超線"}
PROXY_MISMATCH: Final = "代理與內部最大殘差對不上"
# 主帳本與換樣板帳本是同一次搜尋寫的，版本成對；不成對就是兩次搜尋的檔混在一起（#2142 審查）。
_TEMPLATE_VERSION_OF: Final[Mapping[str, str]] = {
    LEDGER_VERSION: TEMPLATE_LEDGER_VERSION, OLD_RULER_LEDGER_VERSION: OLD_RULER_TEMPLATE_LEDGER_VERSION,
    LEGACY_LEDGER_VERSION: LEGACY_TEMPLATE_LEDGER_VERSION, PRE_PROXY_LEDGER_VERSION: PRE_PROXY_TEMPLATE_LEDGER_VERSION}
_MM: Final = 1000.0


def _scores(row: MaterialGradientRow | TemplateRow) -> str:
    """一列的分數：「舊合分／新合分／代理」；加代理之前的列只有舊合分（它的值）。"""
    if len(row.components) == 11:
        categories = "／".join("不可估" if value is None else f"{value:.6f}" for value in row.components[3:9])
        return f"六類 J {row.value:.6f}／product {row.components[10]:.6f}／逐類 {categories}"
    proxy = row.proxy_db()
    if proxy is None or row.screening_total is None:
        return f"舊合分 {row.value:.6f}{LEGACY_ROW_MARK}"
    return f"舊合分 {row.screening_total:.6f}／新合分 {row.value:.6f}／代理 {proxy:.3f} dB"


def _last_of(rows: Sequence[MaterialGradientRow] | Sequence[TemplateRow], phase: str, round_index: int | None,
             candidate: str | None) -> MaterialGradientRow | TemplateRow | None:
    found = [row for row in rows if (row.phase, row.round, row.candidate) == (phase, round_index, candidate)]
    return found[-1] if found else None


def _retune_end(rows: Sequence[MaterialGradientRow] | Sequence[TemplateRow], phase: str, round_index: int | None,
                candidate: str | None) -> str:
    """基準或候選那一行最後接的：那一段重調走了幾步、停在哪一個原因（#2176 起印，單步改善早停跟走滿步數、走不動分得開）。"""
    found = [row for row in rows if (row.phase, row.round, row.candidate) == (phase, round_index, candidate)]
    if not found or found[-1].stop_reason is None:
        return ""
    return f"；重調 {len(found) - 1} 步，停止原因「{found[-1].stop_reason}」"


def _early_stop_lines(header: MaterialGradientHeader) -> list[str]:
    """這一場有單步改善早停就講清楚門檻，免得看成異常；沒有這條規則的舊帳本不印。"""
    stop = header.retune_improvement_stop
    return [] if stop is None else [f"{STOP_SMALL_GAIN}：重調某一步的改善不超過 {stop} 分就停在那一步，不是異常"]


def _scores_of(row: MaterialGradientRow | TemplateRow | None, value: float) -> str:
    """決定裡記的值（新合分）配上它出處那一列的三個數；找不到那一列只印值。"""
    return _scores(row) if row is not None and row.value == value else f"值 {value:.6f}"


def _segment(rows: Sequence[MaterialGradientRow], phase: str) -> list[MaterialGradientRow]:
    return [row for row in rows if row.phase == phase and row.round is None]


def _segment_lines(label: str, segment: Sequence[MaterialGradientRow]) -> list[str]:
    if not segment:
        return [f"{label}：還沒寫進帳本"]
    last = segment[-1]
    closing = (f"，停止原因「{last.stop_reason}」、這段求值 {last.evaluations} 次" if last.stop_reason is not None
               else "（沒寫完）")
    closing += f"，不可估試探拒收 {last.unestimable_trials} 次" if last.unestimable_trials else ""
    return [f"{label}：{len(segment) - 1} 步，{_scores(segment[0])} → {_scores(last)}{closing}"]


def matching_floor_lines(row: MaterialGradientRow | TemplateRow) -> list[str]:
    """最後那一點左右聲道差超線沒有；沒記就明講沒記。"""
    flag = row.matching_floor_breached
    return [f"  這本帳本{FLOOR_WORDS[flag]}" if flag is None else f"  左右聲道差：{FLOOR_WORDS[flag]}"]


def _refused(decision: RoundDecision | TemplateDecision, outcome: CandidateOutcome | TemplateOutcome) -> str:
    """改善過了門檻卻因為會從沒超線換進超線而不收的候選，那一行後面加的話；其他是空的。"""
    over = outcome.improvement is not None and outcome.improvement > decision.threshold
    return FLOOR_REFUSED if over and enters_breach(decision.baseline_floor_breached, outcome.matching_floor_breached) else ""


def _stop_note(row: MaterialGradientRow | TemplateRow) -> str:
    return refused_note(None if row.decision is None else row.decision.model_dump(mode="json"))


def _stop_words(row: MaterialGradientRow | TemplateRow) -> str:
    """決定那一行後面接的停止原因（原句，有因超線擋下的再接一句）；沒停是空的。"""
    return "" if row.stop_reason is None else f"；停止原因「{row.stop_reason}」{_stop_note(row)}"


def _pre_loop_lines(rows: Sequence[MaterialGradientRow]) -> list[str]:
    lines = ["前段："]
    descent, snaps, retune = _segment(rows, "descent"), _segment(rows, "snap"), _segment(rows, "retune")
    lines += ["  " + line for line in _segment_lines("連續下降", descent)]
    if snaps:
        before = _scores(descent[-1]) if descent else "？"
        blocked = [choice.surface_id for choice in snaps[0].snap or () if choice.cavity_clipped or choice.thickness_retreated]
        lines.append(f"  取規格：{before} → {_scores(snaps[0])}"
                     f"（被總深度擋過的面：{'、'.join(blocked) if blocked else '沒有'}）")
        if descent and enters_breach(descent[-1].matching_floor_breached, snaps[0].matching_floor_breached):
            lines.append(f"  {FLOOR_SNAPPED}")
    else:
        lines.append("  取規格：還沒寫進帳本")
    lines += ["  " + line for line in _segment_lines("空腔重調", retune)]
    return lines


def _pending_text(current: bool) -> str:
    """還沒有決定列的那一輪怎麼講：舊版的帳本不能接續，不說「接續時會丟掉重跑」。"""
    return "進行中（還沒有決定列，接續時這半輪會丟掉重跑）" if current else "沒做完（還沒有決定列；舊版不能接續，要重新開始搜尋）"


def _round_lines(rows: Sequence[MaterialGradientRow], current: bool) -> list[str]:
    lines = []
    for row in rows:
        decision = row.decision
        if decision is None:
            continue
        lines.append(f"第 {row.round} 輪：交出 {_scores(row)}；這輪求值 {decision.round_evaluations} 次、"
                     f"累計 {decision.total_evaluations} 次")
        if decision.baseline_value is not None:
            baseline = _last_of(rows, "baseline_retune", row.round, None)
            lines.append(f"  基準重調後 {_scores_of(baseline, decision.baseline_value)}（門檻 {decision.threshold}）"
                         f"{_retune_end(rows, 'baseline_retune', row.round, None)}")
        for outcome in decision.outcomes:
            if outcome.value is None or outcome.improvement is None:
                lines.append(f"  候選 {outcome.candidate}：{outcome.rejection}")
                continue
            retuned = _last_of(rows, "candidate_retune", row.round, outcome.candidate)
            lines.append(f"  候選 {outcome.candidate}：預測 {outcome.predicted_change:+.6f}、重調後 "
                         f"{_scores_of(retuned, outcome.value)}、改善 {outcome.improvement:+.6f}{_refused(decision, outcome)}"
                         f"{_retune_end(rows, 'candidate_retune', row.round, outcome.candidate)}")
        accepted = f"接受 {decision.accepted}" if decision.accepted is not None else "沒有接受"
        lines.append(f"  決定：{accepted}{_stop_words(row)}")
    pending = rows[-1] if rows and rows[-1].round is not None and rows[-1].decision is None else None
    if pending is not None:
        lines.append(f"第 {pending.round} 輪：{_pending_text(current)}")
    return lines


def _feasible(rows: Sequence[MaterialGradientRow]) -> MaterialGradientRow | None:
    decisions = [row for row in rows if row.decision is not None]
    if decisions:
        return decisions[-1]
    closed = [row for row in _segment(rows, "retune") if row.stop_reason is not None]
    if closed:
        return closed[-1]
    snaps = _segment(rows, "snap")
    return snaps[-1] if snaps else None


def _word(model: type[BaseModel], field: str, value: str) -> str:
    """從材料模型欄位描述取代號的中文（「代號 表示／是 中文」），不另建翻譯表；底層不能用網頁那一份。"""
    match = re.search(rf"(?<![A-Za-z_]){re.escape(value)}\s*(?:表示|是)\s*([^，；）]+)", model.model_fields[field].description or "")
    if match is None:
        raise ValueError(f"材料模型描述缺少 {value!r} 的中文說明")
    return match.group(1).strip()


def _layers_text(layers: Sequence[Layer]) -> str:
    return "、".join(_word(type(layer), "kind", layer.kind) for layer in layers)


def material_text(material: SurfaceMaterial) -> str:
    """原牆材料的一句話（中文，不印種類代號）：固定阻抗印數值（Pa·s/m），構造印各層與背後，實測阻抗表印涵蓋範圍；
    貼在原牆上的構造另印它的原牆。"""
    if isinstance(material, ConstantImpedance):
        return f"固定阻抗 {material.impedance_pa_s_m:.3f} Pa·s/m"
    if isinstance(material, Assembly):
        return f"多層構造（房間側起 {_layers_text(material.layers)}；背後{_word(Assembly, 'backing', material.backing)}）"
    if isinstance(material, MountedOnWall):
        return f"貼在原牆上的構造（房間側起 {_layers_text(material.layers)}；原牆 {material_text(material.wall)}）"
    return material.coverage_text()


def _fixed_text(material_id: str, scheme_material: SurfaceMaterial | None) -> str:
    """固定面那一句：構造預設印 id；保留字印方案檔那一面自己的材料（讀不到就照講）。"""
    if material_id != SCHEME_MATERIAL:
        return f"固定（材料 id：{material_id}）"
    if scheme_material is None:
        return "固定（方案這一面自己的材料；方案檔讀不到）"
    return f"固定（方案這一面自己的材料：{material_text(scheme_material)}）"


# 方案檔開跑後改過時那一句給每一片（含分區的面片）：鍵不是面片代號（代號沒有 ``*``）。
_EVERY_FACE: Final = "*"


class _SchemeChanged(ValueError):
    """方案檔在開跑之後被改過（雜湊跟 ``project.json`` 記的不同）：重讀出來的牆不是這次搜尋算的那一份。"""


SCHEME_CHANGED_WORDS: Final = "方案檔開跑後改過，這次搜尋用的原牆無法還原"


def _started_scheme(project: GradientProject) -> Scheme:
    """這次搜尋開跑時的方案：方案檔的 SHA-256 要等於 ``project.json`` 記的（逐塊審主線第三步 Astra 替-02：修前直接重讀，
    命令列對著可編輯的原檔開跑、之後改了天花，舊報告的「保留原牆」就印新數字配舊分數）。"""
    path = Path(project.scheme_path)
    if file_sha256(path) != project.scheme_sha256:
        raise _SchemeChanged(SCHEME_CHANGED_WORDS)
    return load_scheme(path)


def _kept_texts(project: GradientProject) -> dict[str, str]:
    """不貼的面那一句：方案檔那一面原本的牆；方案檔讀不到、或開跑後改過時每面都照實說（報告照印，不中斷）。"""
    fixed = {face: _fixed_text(material, None) for face, material in project.fixed_surfaces.items()}
    try:
        materials = project_wall_materials(project, _started_scheme(project))
    except _SchemeChanged:
        # 分區的面片（``x0@r0_c0``）不在六面名字裡：``_EVERY_FACE`` 那一句照樣給它們（審查 L4）。
        return {**{wall.wall_name(): f"不貼（保留原牆；{SCHEME_CHANGED_WORDS}）" for wall in Wall.all()},
                _EVERY_FACE: f"不貼（保留原牆；{SCHEME_CHANGED_WORDS}）", **fixed}
    except (OSError, ValueError) as error:
        return {**{wall.wall_name(): f"不貼（保留原牆；方案檔讀不到：{type(error).__name__}）" for wall in Wall.all()},
                **fixed}
    named = named_materials(materials)
    fixed = {face: _fixed_text(material, named[face]) for face, material in
             expanded_fixed_surfaces(project.fixed_surfaces, tuple(named)).items()}
    return {**{name: f"不貼（保留原牆：{material_text(material)}）" for name, material in named.items()}, **fixed}


def mount_line(project: GradientProject) -> str:
    """安裝方式那一行（中文、不印代號）。"""
    return MOUNT_ON_WALL_LINE if project.mount == MOUNT_ON_WALL else MOUNT_RIGID_LINE


def _mounted_texts(project: GradientProject) -> dict[str, str]:
    """貼在原牆上時，貼樣板的面那一行後面加的那一句（背後那面原牆）；剛背是空的。方案檔讀不到時每面都說讀不到。"""
    if project.mount != MOUNT_ON_WALL:
        return {}
    try:
        materials = project_wall_materials(project, _started_scheme(project))
    except _SchemeChanged:
        return {**{wall.wall_name(): f"，{MOUNTED_TEXT}（{SCHEME_CHANGED_WORDS}）" for wall in Wall.all()},
                _EVERY_FACE: f"，{MOUNTED_TEXT}（{SCHEME_CHANGED_WORDS}）"}
    except (OSError, ValueError) as error:
        return {wall.wall_name(): f"，{MOUNTED_TEXT}（方案檔讀不到：{type(error).__name__}）" for wall in Wall.all()}
    return {name: f"，{MOUNTED_TEXT}（原牆：{material_text(material)}）" for name, material in named_materials(materials).items()}


def face_text(texts: Mapping[str, str], face: str, default: str) -> str:
    """一片的那一句：照片名；沒有時照「每一片」那一句（方案檔開跑後改過，分區的面片也講），再沒有才用 ``default``。"""
    return texts.get(face, texts.get(_EVERY_FACE, default))


def _extra_word(field: str, value: float) -> str:
    """長度印毫米；棉的流阻率（#2208）照自己的單位印。"""
    return f"流阻率 {value:g} Pa·s/m²" if field in WOOL_FIELDS else f"{EXTRA_LABELS[field]} {value * _MM:.3f} mm"


def _extra_words(extras: Mapping[str, float] | None) -> str:
    """其他可調參數（#1564）那一段：「，板厚 1.000 mm、縫寬 4.000 mm」；沒有是空的。"""
    if not extras:
        return ""
    return "，" + "、".join(_extra_word(name.split(".", 1)[1], value) for name, value in extras.items())


def _point_lines(layout: Layout, row: MaterialGradientRow | TemplateRow | None,
                 kept: dict[str, str], mounted: Mapping[str, str],
                 settings: MaterialGradientSettings | None = None, *, same_ruler: bool = False) -> list[str]:
    if row is None:
        return ["最後的可行點：還沒有（取規格還沒寫進帳本）"]
    book = "換樣板帳本" if isinstance(row, TemplateRow) else "帳本"
    lines = [f"最後的可行點（{book}第 {row.step} 列 {row.phase}）："]
    if settings is None:
        lines.extend(_unclassified_point(layout, row.theta(), kept, mounted))
    for spec in (() if settings is None else surface_specs(layout, row.theta(), settings=settings)):
        if spec.preset_id is None:
            lines.append(f"  {spec.surface_id}：{face_text(kept, spec.surface_id, '不貼（保留原牆；方案沒有這一面）')}")
            continue
        if is_fixed_target(spec.preset_id):
            lines.append(f"  {spec.surface_id}：整塊換成固定材料 {fixed_target_id(spec.preset_id)}（准用清單裡的，沒有變數）")
            continue
        cavity = "沒有空腔層" if spec.cavity_m is None else f"空腔 {spec.cavity_m * _MM:.3f} mm"
        thickness = f"{spec.thickness_m * _MM:.3f}" if spec.thickness_m is not None else "？"
        lines.append(f"  {spec.surface_id}：{spec.preset_id}，棉板 {thickness} mm，{cavity}{_extra_words(spec.extras)}"
                     f"{face_text(mounted, spec.surface_id, '')}")
    items = (f"低頻三軸代價 低段 {row.components[0]:.6f}、中段 {row.components[1]:.6f}、座位 {row.components[2]:.6f}" if same_ruler
             else f"主位起伏 {row.components[0]:.6f} dB、座位穩健性 {row.components[1]:.6f} dB")
    lines.append(f"  {_scores(row)}；分項：{items}")
    if not row.is_legacy():
        lines += matching_floor_lines(row)
    return lines


def _unclassified_point(layout: Layout, theta: Sequence[float], kept: Mapping[str, str], mounted: Mapping[str, str]) -> list[str]:
    """家族設定失聯時保留原變數和值；光憑第二格的位置無法判定它是空腔或板厚。"""
    lines = ["  搜尋設定無法確認：以下照帳本原變數列值，不判棉板、空腔或板厚"]
    for face, preset in layout.surfaces:
        if preset is None:
            lines.append(f"  {face}：{face_text(kept, face, '不貼（保留原牆）')}")
        elif is_fixed_target(preset):
            lines.append(f"  {face}：整塊換成固定材料 {fixed_target_id(preset)}（沒有變數）")
        else:
            values = "、".join(f"{name.split('.', 1)[1]} {value * _MM:.3f} mm"
                              for name, value in zip(layout.variable_names, theta, strict=True) if name.startswith(face + "."))
            lines.append(f"  {face}：{preset}，{values}{face_text(mounted, face, '')}")
    return lines


def _quick_label(row: TemplateRow, retuned: Mapping[str, tuple[float, float, str]], block: Sequence[TemplateRow]) -> str:
    """一個快速評分候選的標記：沒進重調「只快速評分」、進了「重調過」（重調後的分數、改善、因超線不收的那一句）；
    換過去那面沒有可重調變數另標。"""
    if row.candidate is None or row.candidate not in retuned:
        return QUICK_ONLY + ("" if row.swapped_retunable else f"、{NOT_RETUNABLE}")
    value, improvement, refused = retuned[row.candidate]
    note = "" if row.swapped_retunable else f"（換過去那面{NOT_RETUNABLE}，重調只調整其他面的可調參數，走不動就停）"
    last = _last_of(block, "candidate_retune", row.round, row.candidate)
    return (f"{RETUNED}{note}：重調後 {_scores_of(last, value)}、改善 {improvement:+.6f}{refused}"
            f"{_retune_end(block, 'candidate_retune', row.round, row.candidate)}")


def _template_round_lines(rows: Sequence[TemplateRow], current: bool) -> list[str]:
    lines: list[str] = []
    for round_index in sorted({row.round for row in rows}):
        block = [row for row in rows if row.round == round_index]
        decision_row = block[-1] if block[-1].decision is not None else None
        decision = decision_row.decision if decision_row is not None else None
        retuned = {outcome.candidate: (outcome.value, outcome.improvement, _refused(decision, outcome))
                   for outcome in (decision.outcomes if decision is not None else ())
                   if decision is not None and outcome.value is not None and outcome.improvement is not None}
        lines.append(f"換樣板第 {round_index} 輪：" + (_pending_text(current) if decision is None
                                                    else f"這輪求值 {decision.round_evaluations} 次、累計 {decision.total_evaluations} 次"))
        for row in block:
            if row.phase == "quick_score":
                lines.append(f"  {row.candidate}：快速評分 {_scores(row)}，{_quick_label(row, retuned, block)}")
        if decision_row is None or decision is None:
            continue
        lines.extend(f"  {name}：快速評分不可估" for name in decision.rejected_quick)
        lines.extend(f"  {item.candidate}：{item.rejection}" for item in decision.outcomes if item.rejection is not None)
        if decision.baseline_value is not None:
            baseline = _last_of(block, "baseline_retune", round_index, None)
            lines.append(f"  基準（本輪起點配置）重調後 {_scores_of(baseline, decision.baseline_value)}"
                         f"（門檻 {decision.threshold}）{_retune_end(block, 'baseline_retune', round_index, None)}")
        accepted = f"接受 {decision.accepted}" if decision.accepted is not None else "沒有接受"
        if decision.quick_count == 0:
            accepted = "沒開（沒有快速評分）"
        lines.append(f"  決定：{accepted}；交出 {_scores(decision_row)}{_stop_words(decision_row)}")
    return lines


def _template_lines(folder: Path, main: MaterialGradientHeader) -> tuple[list[str], TemplateRow | None]:
    """換樣板一節與它最後一列決定（沒有就 None）；帳本沒有、讀不開、或跟主帳本（標頭 ``main``）對不上時印一行原因。"""
    ledger_version = main.ledger_version
    path = folder / TEMPLATES_FILE
    if not path.exists():
        return [TEMPLATE_HEADING, "  換樣板帳本：還沒有"], None
    try:
        header, rows = read_template_ledger(path, legacy=True)
    except (OSError, ValueError) as error:
        return [TEMPLATE_HEADING, f"  換樣板帳本讀不開：{type(error).__name__}：{error}"], None
    if (_TEMPLATE_VERSION_OF[ledger_version], file_sha256(folder / LEDGER_FILE)) != (header.ledger_version, header.base_ledger_sha256):
        return [TEMPLATE_HEADING, f"  換樣板帳本跟主帳本對不上（{header.ledger_version} 對 {ledger_version}），不是同一次搜尋的，不能用"], None
    if (conflict := rule_conflict(main, header)) is not None:
        return [TEMPLATE_HEADING, f"  {conflict}，不能用"], None
    evaluations, rounds, reason = template_progress(rows)
    legacy = [f"  換樣板帳本 {header.ledger_version}：{LEGACY_SCORE_NOTE}"] if any(row.screening_total is None for row in rows) else (
        [f"  換樣板帳本 {header.ledger_version}：{OLD_RULER_NOTE}"] if header.ledger_version == OLD_RULER_TEMPLATE_LEDGER_VERSION else [])
    lines = [TEMPLATE_HEADING, *legacy, *("  " + line for line in _template_round_lines(rows, header.ledger_version == TEMPLATE_LEDGER_VERSION)),
             f"  換樣板累計求值次數（換樣板帳本記的，不含庚二）：{evaluations}；做完 {rounds} 輪；"
             f"各輪秒數加總 {decisions_seconds(rows):.1f}",
             f"  換樣板停止原因：{reason}{_stop_note(rows[-1])}" if reason is not None else "  換樣板停止原因：還沒收尾"]
    decisions = [row for row in rows if row.decision is not None]
    return lines, (decisions[-1] if decisions else None)


def _read_status(folder: Path) -> GradientStatus | str:
    try:
        status = GradientStatus.model_validate_json((folder / STATUS_FILE).read_bytes())
    except (OSError, ValidationError) as error:
        return f"狀態：讀不到狀態檔（{type(error).__name__}）"
    return status


def _status_line(status: GradientStatus | str) -> str:
    if isinstance(status, str):
        return status
    note = f"；{status.message}" if status.message else ""
    return (f"狀態：{status.state}（子行程 {status.pid}，這次開始 {status.started_at}、最後寫 {status.updated_at}；"
            f"換樣板求值 {status.template_evaluations} 次、做完 {status.template_rounds_done} 輪{note}）")


def _dbs(values: Mapping[str, float | None]) -> str:
    return "、".join(f"{name} {'量不到' if value is None else f'{value:.3f} dB'}" for name, value in values.items())


def _peak(value: float | None) -> str:
    return "量不到" if value is None else f"{value:.3f} dB"


def proxy_lines(label: str, proxy_db: float | None, interior_max_db: float | None, big_peak_db: float | None,
                bound_db: float | None, floor_db: float) -> list[str]:
    """兩行：「代理 − 內部最大殘差 ＝ … dB（應在 0～上界之間）」，超出（兩端各放寬 ``floor_db``）加印
    :data:`PROXY_MISMATCH`、不判；「真大峰 … dB（偵測器……）」。加代理之前的終點只印一行註記。"""
    if proxy_db is None or interior_max_db is None or bound_db is None:
        return [f"  {label}代理：{LEGACY_ENDPOINT_NOTE}"]
    gap = proxy_db - interior_max_db
    inside = -floor_db <= gap <= bound_db + floor_db
    return [
        f"  {label}代理 − 內部最大殘差 ＝ {gap:+.6f} dB（應在 0～上界 {bound_db:.6f} dB 之間）"
        + ("" if inside else f"；{PROXY_MISMATCH}"),
        f"  {label}真大峰 {_peak(big_peak_db)}（偵測器；低於內部最大殘差 {interior_max_db:.3f} dB 表示那個最大值"
        "不是嚴格局部極大）",
    ]


def _full_scores(total: float, objective_total: float | None, proxy_db: float | None, big_peak_db: float | None,
                 bound_db: float | None) -> str:
    """完整模型那一組：舊合分／新合分／代理／真大峰／上界；加代理之前的終點只有舊合分與真大峰。"""
    if objective_total is None or proxy_db is None or bound_db is None:
        return f"舊合分 {total:.6f}／真大峰 {_peak(big_peak_db)}{LEGACY_ROW_MARK}"
    return (f"舊合分 {total:.6f}／新合分 {objective_total:.6f}／代理 {proxy_db:.3f} dB／真大峰 {_peak(big_peak_db)}"
            f"／上界 {bound_db:.3f} dB")


def _reduced_scores(report: EndpointReport) -> str:
    if report.reduced_objective_total is None or report.reduced_proxy_db is None:
        return f"舊合分 {report.reduced_total:.6f}"
    return (f"舊合分 {report.reduced_total:.6f}／新合分 {report.reduced_objective_total:.6f}／"
            f"代理 {report.reduced_proxy_db:.3f} dB")


def _baseline_scores(baseline: EndpointBaseline, bound_db: float | None) -> str:
    return _full_scores(baseline.full_total, baseline.full_objective_total, baseline.full_proxy_db,
                        baseline.big_peak_db, bound_db)


def _unscored_lines(record: EndpointRecord) -> list[str]:
    """加註只顯示 v4 有保存的資料，舊報告不現算或補猜。"""
    notes, original = record.report.below_scoring, record.baseline.below_scoring
    if notes is None or original is None:
        return []
    lines = []
    for name, row in notes.by_speaker.items():
        base = original.by_speaker[name]
        peak = ("沒有可辨識峰" if row.strongest_peak is None else
                f"最強峰 {row.strongest_peak.frequency_hz:.1f} Hz、比自己的擬合線高 {row.strongest_peak.db:.3f} dB")
        base_peak = ("沒有可辨識峰" if base.strongest_peak is None else
                     f"{base.strongest_peak.frequency_hz:.1f} Hz、比自己的擬合線高 {base.strongest_peak.db:.3f} dB")
        energy = ("無可用值" if row.seat_mean_max is None else
                  f"{row.seat_mean_max.frequency_hz:.1f} Hz、{row.seat_mean_max.db:.3f} dB")
        base_energy = ("無可用值" if base.seat_mean_max is None else
                       f"{base.seat_mean_max.frequency_hz:.1f} Hz、{base.seat_mean_max.db:.3f} dB")
        lines.append(f"  {name}：{notes.range_hz[1]:g} Hz 以下（不計分），自 {notes.range_hz[0]:g} Hz 起："
                     f"{peak}；原牆 {base_peak}；座位平均能量最高 {energy}，原牆 {base_energy}。")
    return lines


def _endpoint_section(record: EndpointRecord) -> list[str]:
    """有六類結果就不印舊低頻那一組分數（舊合分、新合分、代理、大峰）：總分變差時「新合分 +」會讓人以為變好（#2164）。

    那幾個數照存在 endpoint.json；沒有六類結果的歷史檔照舊印。"""
    if record.six_category is not None:
        return [f"{ENDPOINT_HEADING}{record.finished_at}，引擎 {record.engine_commit or '沒記'}）：",
                *six_endpoint_lines(record.six_category),
                f"  完整解次數：終點 {record.report.full_solves}、原牆 {record.baseline.full_solves}",
                _frequency_gap_line(record.report), *_closing_lines(record)]
    return _legacy_endpoint_section(record)


def _frequency_gap_line(report: EndpointReport) -> str:
    return (f"  每座位最大逐頻差（替身對完整模型）：{_dbs(report.frequency_db_by_seat)}；"
            f"全部最大 {report.max_frequency_db:.6f} dB")


def _closing_lines(record: EndpointRecord) -> list[str]:
    """不是分數的那幾行：不計分頻段、空腔、匯出方案、秒數。"""
    report, seconds = record.report, record.seconds
    dropped = "、".join(report.dropped_cavities) if report.dropped_cavities else "沒有"
    return [
        *_unscored_lines(record),
        f"  拿掉的空腔（小於最小空腔不放空氣層）：{dropped}",
        f"  匯出方案：{record.exported_scheme}（SHA-256 {record.exported_scheme_sha256}）",
        f"  秒數：匯出算子 {seconds.export_operators:.1f}、終點重算 {seconds.endpoint:.1f}、基準 {seconds.baseline:.1f}"
        + ("" if seconds.six_category is None else f"、六類評分對照 {seconds.six_category:.1f}"),
    ]


def _legacy_endpoint_section(record: EndpointRecord) -> list[str]:
    report, baseline, gain = record.report, record.baseline, record.improvement
    bound = report.proxy_gap_bound_db
    new_gain = ("" if gain.objective_total is None or gain.proxy_db is None
                else f"；新合分 {gain.objective_total:+.6f}、代理 {gain.proxy_db:+.3f} dB")
    return [
        f"{ENDPOINT_HEADING}{record.finished_at}，引擎 {record.engine_commit or '沒記'}）："
        + ("" if bound is not None else f"{LEGACY_ENDPOINT_NOTE}"),
        f"  替身：{_reduced_scores(report)}",
        f"  完整模型：{_full_scores(report.full_total, report.full_objective_total, report.full_proxy_db, report.big_peak_db, bound)}"
        f"（主位起伏 {report.full_components[0]:.6f} dB、座位穩健性 {report.full_components[1]:.6f} dB）",
        *proxy_lines("終點", report.full_proxy_db, report.full_interior_max_db, report.big_peak_db, bound,
                     report.rms_floor_db),
        f"  舊合分的差（完整減替身）{report.total_difference:+.6f}；上界 {report.total_difference_bound:.6f}",
        _frequency_gap_line(report),
        f"  真大峰（完整模型）：{_dbs(report.big_peak_db_by_speaker)}；較差 {_peak(report.big_peak_db)}",
        f"  基準（方案原本六面，完整模型）：{_baseline_scores(baseline, bound)}（主位起伏 {baseline.full_components[0]:.6f} dB、"
        f"座位穩健性 {baseline.full_components[1]:.6f} dB）；真大峰 {_dbs(baseline.big_peak_db_by_speaker)}",
        *proxy_lines("基準", baseline.full_proxy_db, baseline.full_interior_max_db, baseline.big_peak_db, bound,
                     report.rms_floor_db),
        f"  改善（基準減終點，完整模型）：舊合分 {gain.total:+.6f}（主位起伏 {gain.components[0]:+.6f} dB、"
        f"座位穩健性 {gain.components[1]:+.6f} dB）{new_gain}",
        *_closing_lines(record),
    ]


def stale_reasons(folder: Path, project: GradientProject, record: EndpointRecord) -> list[str]:
    """endpoint.json 對現在這個資料夾還算不算數：十件都要對，回對不上的那幾件（空的就是有效）。

    搜尋身分（endpoint.json 與 result.json 的 ``gradient_id`` 都等於 project.json 的）、現在帳本檔的 SHA-256 等於終點綁的、
    現在帳本有收尾（最後一列是帶停止原因與決定的 ``round_decision``）、現在 result.json 檔的 SHA-256 等於終點讀的那一份、
    result.json 宣稱出自的帳本（``ledger_sha256``）就是現在這本；庚三再三件：現在換樣板帳本檔的 SHA-256 等於終點綁的、
    換樣板帳本有收尾（讀得開、最後一列是帶停止原因的決定列）、result.json 宣稱的換樣板帳本（``template_ledger_sha256``）
    就是現在這本。各檔的摘要都對上、彼此也一致才算數；幾份檔一起偽造到內部一致擋不住（本機摘要不是簽章）。
    只讀檔、量摘要，不求值。
    """
    reasons = []
    exported = folder / record.exported_scheme
    try:
        if file_sha256(exported) != record.exported_scheme_sha256:
            reasons.append("匯出方案檔跟終點綁的不同")
    except OSError:
        reasons.append("匯出方案檔讀不到")
    if record.gradient_id != project.gradient_id:
        reasons.append("endpoint.json 的 gradient_id 不是這次搜尋的")
    ledger, result = folder / LEDGER_FILE, folder / RESULT_FILE
    current = file_sha256(ledger) if ledger.exists() else None
    if current != record.result_ledger_sha256:
        reasons.append("帳本檔跟終點綁的不同")
    header, rows = read_ledger(ledger, legacy=True) if current is not None else (None, ())
    last = rows[-1] if rows else None
    if last is None or last.phase != "round_decision" or last.stop_reason is None or last.decision is None:
        reasons.append("帳本沒收尾")
    templates = folder / TEMPLATES_FILE
    current_templates = file_sha256(templates) if templates.exists() else None
    if current_templates != record.result_template_ledger_sha256:
        reasons.append("換樣板帳本檔跟終點綁的不同")
    template_header, closed = _templates_state(templates)
    if not closed:
        reasons.append("換樣板帳本沒收尾")
    if header is not None and template_header is not None and (conflict := rule_conflict(header, template_header)) is not None:
        reasons.append(conflict)
    if not result.exists():
        return [*reasons, "result.json 跟終點讀的不同"]
    if file_sha256(result) != record.result_sha256:
        reasons.append("result.json 跟終點讀的不同")
    claimed = read_result(folder, legacy=True)
    if claimed.gradient_id != project.gradient_id:
        reasons.append("result.json 的 gradient_id 不是這次搜尋的")
    if claimed.ledger_sha256 != current:
        reasons.append("結果宣稱的帳本不是現在這本")
    if claimed.template_ledger_sha256 != current_templates:
        reasons.append("結果宣稱的換樣板帳本不是現在這本")
    return reasons


def _templates_state(path: Path) -> tuple[TemplateHeader | None, bool]:
    """換樣板帳本的標頭與收尾了沒；沒有檔或讀不開是（None、沒收尾）。"""
    try:
        header, rows = read_template_ledger(path, legacy=True)
    except (OSError, ValueError):
        return None, False
    return header, template_progress(rows)[2] is not None


def _endpoint_lines(folder: Path, project: GradientProject) -> list[str]:
    """有 endpoint.json 且 :func:`stale_reasons` 是空的就印終點一節；有對不上的印過期（指名哪幾件）；
    沒有 endpoint.json 印「未做」那一行；endpoint.json 或 result.json 讀不開（例如庚三之前的舊版本）也印過期、附原因。"""
    if not (folder / ENDPOINT_FILE).exists():
        return [FULL_MODEL_LINE]
    try:
        record = read_endpoint(folder, legacy=True)
        reasons = stale_reasons(folder, project, record)
    except (OSError, ValueError) as error:
        return [STALE_ENDPOINT_LINE, f"  讀不開：{type(error).__name__}：{error}"]
    if reasons:
        return [STALE_ENDPOINT_LINE, f"  對不上的：{'、'.join(reasons)}"]
    return _endpoint_section(record)


def _report_settings(project: GradientProject, surfaces: Sequence[tuple[str, str | None]]) -> MaterialGradientSettings:
    """層別與深度共用設定核對：指紋須仍屬本次搜尋，每個可調家族也必須找得到。"""
    settings = project_settings(project)
    if settings.fingerprint != project.settings_fingerprint:
        raise ValueError("設定指紋不同，無法確認這一跑的家族設定")
    if any(preset is not None and not is_fixed_target(preset) and settings.family_of(preset) is None for _, preset in surfaces):
        raise ValueError("設定裡找不到這一跑的家族")
    return settings


def _depth_lines(project: GradientProject, surfaces: Sequence[tuple[str, str | None]]) -> list[str]:
    """目前配置每面生效上限；不貼沒有新增層，但仍顯示保存的上限。"""
    try:
        settings = _report_settings(project, surfaces)
    except (OSError, ValueError) as error:
        return [f"每面總深度上限：設定無法確認（{type(error).__name__}：{error}）"]
    caps = expanded_max_depths(project.max_depths, tuple(face for face, _ in surfaces))
    fixed = expanded_fixed_surfaces(project.fixed_surfaces, tuple(face for face, _ in surfaces))
    cavities = _preset_cavities(project) if caps else {}
    lines = []
    for face, preset in surfaces:
        if face in fixed:
            lines.append(f"  {face}：固定面（不參與深度搜尋）")
            continue
        cap = caps.get(face)
        if is_fixed_target(preset):
            lines.append(f"  {face}：{_fixed_target_words(project, str(preset), cap)}")
            continue
        family = None if preset is None else settings.family_of(preset)
        if family is not None and cap is None:
            lines.append(f"  {face}：總深度上限 {family.max_total_depth_m:g} m")
        elif family is not None and cap is not None:
            # 這一面現在的構造有沒有空腔照它自己的那一份判，跟開跑入口同一條（#1118 r1-2）；讀不到照家族換樣板構造。
            fit = family_fit(family, cap, cavity=cavities.get(str(preset)))
            if fit.effective_m is None:
                lines.append(f"  {face}：個案上限 {cap:g} m 放不下家族 {family.id} 這一份構造（最淺 {fit.shallowest_m:g} m）")
                continue
            words = (f"個案上限擋；家族 {family.id} 自己 {family.max_total_depth_m:g} m" if fit.blocker == "case"
                     else f"家族 {family.id} 自己的上限擋；個案上限 {cap:g} m")
            lines.append(f"  {face}：總深度上限 {fit.effective_m:g} m（{words}）" + _unfit_words(settings, cap))
        elif cap is not None:
            lines.append(f"  {face}：總深度上限 {cap:g} m（目前不貼，換家族仍套用）" + _unfit_words(settings, cap))
        else:
            lines.append(f"  {face}：不貼（無新增層深度）")
    return lines


def _preset_cavities(project: GradientProject) -> dict[str, bool]:
    """這一跑構造清單裡每一份多層構造有沒有空氣層；清單讀不到回空的（呼叫端照家族換樣板構造判）。"""
    from pydantic import TypeAdapter

    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    try:
        table = project_presets(project)
        materials = {item.id: adapter.validate_python(item.material) for item in table}
    except (OSError, ValueError):
        return {}
    from aosr.materials.library import cavity_layers

    return {name: bool(cavity_layers(material.layers))  # 棉後面的空氣層才是空腔（#1564 第 3 支，同組設計那一條）
            for name, material in materials.items() if isinstance(material, Assembly)}


def _fixed_target_words(project: GradientProject, target: str, cap: float | None) -> str:
    """換樣板換成固定材料的面：整塊、沒有變數；寫它的總深（看不出多深就照講），有個案上限一併寫（開跑前核過放得下）。"""
    from pydantic import TypeAdapter

    try:
        preset = next(item for item in project_presets(project) if item.id == target)
        material: SurfaceMaterial = TypeAdapter(SurfaceMaterial).validate_python(preset.material)
    except (OSError, ValueError, StopIteration):
        depth_words = "材料讀不到，總深寫不出"
    else:
        depth = fixed_material_depth_m(material)
        depth_words = "直接給阻抗、看不出多深" if depth is None else f"總深 {depth:g} m"
    limit = "" if cap is None else f"；個案上限 {cap:g} m，開跑前核過放得下"
    return f"整塊換成固定材料 {fixed_target_id(target)}（{depth_words}{limit}）"


def _unfit_words(settings: MaterialGradientSettings, cap: float) -> str:
    """個案上限比哪幾個家族最淺排法還淺（那幾組在這一面不可用、換樣板不換過去）；都放得下回空字串。"""
    unfit = [family for family in settings.family if not family_fit(family, cap).usable]
    if not unfit:
        return ""
    return "；放不下、不換過去：" + "、".join(f"{family.id}（最淺 {family_shallowest_m(family):g} m）" for family in unfit)


def render_report(folder: Path) -> str:
    """整份報告文字；最後是終點一節（或過期、或「未做」那一行）。"""
    project = read_project(folder)
    status = _read_status(folder)
    lines = [f"梯度搜尋 {project.gradient_id}（用途 {project.purpose}，開始 {project.started_at}）", _status_line(status),
             mount_line(project)]
    if project.fixed_surfaces:
        lines.append("固定面：" + "、".join(f"{face}=" + ("方案自己的材料" if material == SCHEME_MATERIAL else material)
                                           for face, material in project.fixed_surfaces.items()))
    if (folder / STOP_FILE).exists():
        lines.append("停止記號：在（下一次求值之前會停；resume 會先清掉它）")
    ledger = folder / LEDGER_FILE
    if not ledger.exists():
        from aosr.gradient.boundary import scheme_patch_keys, surface_ids
        from aosr.gradient.material_gradient import wall_surface_ids

        try:
            names = surface_ids(scheme_patch_keys(load_scheme(Path(project.scheme_path))))
        except (OSError, ValueError):
            names = wall_surface_ids()
        if len(names) == len(project.presets):
            lines += _depth_lines(project, tuple(zip(names, project.presets, strict=True)))
        else:
            lines.append("每面總深度上限：方案讀不到，無法重建面片清單")
        lines.append("帳本：還沒有")
        return "\n".join([*lines, FULL_MODEL_LINE]) + "\n"
    header, rows = read_ledger(ledger, legacy=True)
    evaluations, rounds, _, reason = ledger_progress(rows)
    note = "" if reason is None else _stop_note(rows[-1])
    if header.ledger_version == OLD_RULER_LEDGER_VERSION:
        lines.append(f"帳本 {header.ledger_version}：{OLD_RULER_NOTE}")
    elif header.ledger_version in LEGACY_LEDGER_VERSIONS:
        lines.append("低頻舊版帳本：只讀，不與六類目標比較")
    if header.ledger_version == PRE_PROXY_LEDGER_VERSION:
        lines.append(f"帳本 {header.ledger_version}：{LEGACY_SCORE_NOTE}")
    lines += _early_stop_lines(header)
    lines += _pre_loop_lines(rows)
    lines += _round_lines(rows, header.ledger_version == LEDGER_VERSION)
    lines.append(f"累計求值次數（帳本記的、不含前段）：{evaluations}；做完 {rounds} 輪")
    if isinstance(status, GradientStatus):
        if status.state == "stopped" and status.stop_reason is not None and (
                reason is None or "不可估" in status.stop_reason):
            reason, note = status.stop_reason, ""
    lines.append(f"停止原因：{reason}{note}" if reason is not None else "停止原因：還沒收尾")
    template_lines, template_last = _template_lines(folder, header)
    lines += template_lines
    layout: Layout = template_last if template_last is not None else header
    lines += _depth_lines(project, layout.surfaces)
    try:
        settings: MaterialGradientSettings | None = _report_settings(project, layout.surfaces)
    except (OSError, ValueError):
        settings = None
    lines += _point_lines(layout, template_last if template_last is not None else _feasible(rows), _kept_texts(project),
                          _mounted_texts(project), settings, same_ruler=header.ledger_version == LEDGER_VERSION)
    lines += _endpoint_lines(folder, project)
    return "\n".join(lines) + "\n"
