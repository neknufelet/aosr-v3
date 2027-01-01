"""左右對稱接到直解開跑（#1206、#2216）：配得上的兩區多一個 ``--tie``，配不上講白話；網頁算出的參數命令列收得下，網頁不載入計算套件。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.gradient_plan import DirectPlan, DirectRequest, PlanRefused, TieInputs, plan_search, plan_symmetry, start_arguments
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_symmetry import Symmetry
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._corner_zoning_2026_room import corner_design, treated_document
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_gui_cases import DirectPage, _direct_room, _direct_serve, _flags, steady_program as steady_program
from tests.engine._gradient_gui_cases import SETTINGS
from tests.engine._zone_symmetry_room import CENTRED, FRONT_PAIR, NAME, SIDE, Box, Doc, searching, symmetry_document

pytestmark = pytest.mark.usefixtures("steady_program")
ALL_CUTS: dict[str, list[Box]] = {"x0": FRONT_PAIR, "y0": SIDE, "yL": SIDE, "ceiling": CENTRED}
ALL_ZONES = {"x0": ["b", "a"], "y0": ["s"], "yL": ["s"], "ceiling": ["c"]}
FRONT, SIDES = ("x0@b", "x0@a"), ("y0@s", "yL@s")
TIES = ["x0@b=x0@a", "y0@s=yL@s"]
CANNOT_START = "位置對上了；這份設定現在開不了搜尋，等開得了再看兩區的設定一不一樣"
NOT_CHECKED = "{first} 和 {second} 的位置對上了，但這份設定開跑前檢查沒過，先看不了兩區的設定一不一樣。"
CHECKED = "PASSED-THE-START-CHECK"


def _scheme(cuts: dict[str, list[Box]] | None = None) -> Scheme:
    return Scheme.model_validate(symmetry_document(ALL_CUTS if cuts is None else cuts))


def _design(document: Doc | None = None) -> DesignSettings:
    return DesignSettings.model_validate(searching(ALL_ZONES) if document is None else document)


def _pairs(found: Symmetry) -> tuple[tuple[str, str], ...]:
    return tuple((pair.first, pair.second) for pair in found.pairs)


def _page_arguments(tmp_path: Path, document: Doc | None = None) -> tuple[DirectPage, str, list[str]]:
    """從網頁預覽再開跑；回網頁、工作代號、交給命令列的那一串。"""
    with _direct_serve(_direct_room(tmp_path / "data", _scheme(), _design(document))) as page:
        job_id = str(page.start(page.shown(NAME)).json()["job_id"])
        return page, job_id, page.command()


def test_starting_from_the_page_sends_one_tie_per_pair_and_nothing_else_changes(tmp_path: Path) -> None:
    """設計檔沒寫對稱那一格就是開著：每一對多一個 ``--tie``（面序在前的在前），工作紀錄也記著；關掉之後只少這幾個字，其餘參數逐字相同。"""
    on, off = tmp_path / "on", tmp_path / "off"
    page, job_id, tied = _page_arguments(on)
    assert _flags(tied, "--tie") == TIES
    stored = json.loads((page.data_dir / "gradient" / job_id / "job.json").read_text(encoding="utf-8"))
    assert stored["plan"]["ties"] == [list(FRONT), list(SIDES)]
    page, plain_id, plain = _page_arguments(off, searching(ALL_ZONES, left_right_symmetry="off"))
    assert "--tie" not in plain
    assert "ties" not in json.loads((page.data_dir / "gradient" / plain_id / "job.json").read_text(encoding="utf-8"))["plan"]
    kept = [word for index, word in enumerate(tied) if word != "--tie" and tied[index - 1] != "--tie"]

    def same_place(command: list[str], root: Path, job: str) -> list[str]:
        """兩次開在不同的資料夾、不同的代號；設計不同，輸入版本本來就不同。"""
        words = [word.replace(str(root), "").replace(job, "") for word in command]
        words[words.index("--input-version") + 1] = ""
        return words

    assert same_place(kept, on, job_id) == same_place(plain, off, plain_id)


def test_nothing_to_pair_writes_nothing_extra() -> None:
    """前牆只有一區最佳化材料、沒有對象：開跑參數與計畫存檔都不多一格。"""
    lone = plan_search(_scheme(), _design(searching({"x0": ["b"]})), DirectRequest(), SETTINGS)
    assert lone.ties == () and "--tie" not in start_arguments(lone)
    stored = DirectPlan.model_validate(dict(lone)).model_dump_json()
    assert "ties" not in stored and DirectPlan.model_validate_json(stored).ties == ()


@pytest.mark.parametrize(("change", "word"), [({"allowed": ["glass_wool_48k", "none"]}, "材料"), ({"max_depth_m": 0.2}, "最深")])
def test_the_real_engine_check_decides_and_its_refusal_is_said_plainly(change: Doc, word: str) -> None:
    """位置對上、設定不同的兩區不綁：引擎的開跑前檢查說了算，畫面講的是白話（不露「綁定」與面片代號）；左右牆那一對照配。"""
    document = searching(ALL_ZONES)
    cast(dict[str, dict[str, Doc]], document["zones"])["x0"]["a"].update(change)
    scheme, design = _scheme(), _design(document)
    plan = plan_search(scheme, design, DirectRequest(), SETTINGS)
    assert plan.ties == (SIDES,) and _flags(start_arguments(plan), "--tie") == TIES[1:]
    found = plan_symmetry(scheme, design, plan, SETTINGS)
    assert _pairs(found) == (SIDES,) and [(item.first, item.second, item.kind) for item in found.missed] == [(*FRONT, "settings")]
    reason = found.missed[0].reason
    assert word in reason and "綁定" not in reason and "x0@" not in reason


@pytest.mark.parametrize(("cuts", "zones", "inputs", "secrets"), [
    pytest.param(ALL_CUTS, ALL_ZONES, "missing table", ("missing.toml",), id="table missing"),
    pytest.param({"x0": FRONT_PAIR}, {"x0": ["b", "a"]}, "no presets", ("preset", "glass_wool"), id="presets unknown"),
])
def test_a_check_that_cannot_run_pairs_nothing_and_never_starts_untied(tmp_path: Path, cuts: dict[str, list[Box]], zones: dict[str, list[str]],
                                                                      inputs: str, secrets: tuple[str, ...]) -> None:
    """開跑前檢查自己跑不了（能力表不在、起跑材料引擎不認得）：分區頁照樣有回覆，不丟例外、不露路徑與內部代號、不叫人把兩區設成一樣；
    正式排開跑計畫則拒收，不悄悄開出左右不對稱的搜尋。"""
    scheme, design = _scheme(cuts), _design(searching(zones))
    broken = TieInputs(capabilities=tmp_path / "missing.toml") if inputs == "missing table" else TieInputs(presets=())
    found = plan_symmetry(scheme, design, plan_search(scheme, design, DirectRequest(), SETTINGS, pair=False), SETTINGS, broken)
    assert found.pairs == () and [item.kind for item in found.missed] == ["settings"] * (len(zones) // 2 or 1)
    for item in found.missed:
        assert (item.summary, item.reason, item.detail) == (CANNOT_START, "這份設定開跑前檢查沒過", NOT_CHECKED)
        assert not any(secret in item.summary + item.reason + item.detail for secret in secrets)
    with pytest.raises(PlanRefused, match="左右對稱開著"):
        plan_search(scheme, design, DirectRequest(), SETTINGS, tie_inputs=broken)


def _lined(document: Doc, *zones: tuple[str, str, float]) -> Doc:
    """``zones`` 那幾區（牆、區代號、流阻率）在自己的原牆上各貼一層，朝房間的散射是貼層的。"""
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    for wall, name, sigma in zones:
        zone, = (item for item in walls[wall] if item["id"] == name)
        layer = {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": sigma}
        zone.update(material={"kind": "mounted_on_wall", "wall": zone["material"], "layers": [layer]}, scattering={"value": 0.9, "source": "考卷自編"})
    return document


@pytest.mark.parametrize("switch", ["on", "off"])
def test_zones_lined_by_an_earlier_result_pair_and_plan_as_bare_walls(tmp_path: Path, switch: str) -> None:
    """放進 04 過的方案（左右各調各的，兩邊貼的不一樣，有一區還沒貼）再開一次：配對、計畫、開跑參數都跟從沒貼過的那一份相同，
    對稱開著關著都收；分區頁還沒存的草稿算出來的配對也一樣。"""
    document = searching(ALL_ZONES, **({} if switch == "on" else {"left_right_symmetry": "off"}))
    adopted = _lined(symmetry_document(ALL_CUTS), ("x0", "b", 9000.0), ("x0", "a", 16000.0), ("y0", "s", 12000.0), ("ceiling", "c", 9000.0))
    scheme, design = Scheme.model_validate(adopted), _design(document)
    plan, bare = (plan_search(item, design, DirectRequest(), SETTINGS) for item in (scheme, _scheme()))
    assert plan == bare and [f"{first}={second}" for first, second in plan.ties] == (TIES if switch == "on" else [])
    assert plan_symmetry(scheme, design, plan, SETTINGS) == plan_symmetry(_scheme(), design, bare, SETTINGS)
    with _direct_serve(_direct_room(tmp_path / "data", scheme, design)) as page:
        drafts = [page.client.post("/api/zone-limits", json={"scheme": item, "design": document}).json()["symmetry"]
                  for item in (adopted, symmetry_document(ALL_CUTS))]
        assert drafts[0] == drafts[1] and len(drafts[0]["pairs"]) == (2 if switch == "on" else 0)
        assert page.start(page.shown(NAME)).status_code == 200
        assert _flags(page.command(), "--tie") == (TIES if switch == "on" else [])


@pytest.mark.parametrize("lined", [False, True])
@pytest.mark.parametrize(("right_flow", "right_mode", "paired"), [(None, "search", True), (10888.0, "search", False), (None, "fixed", False)],
                         ids=["同代號同實料", "同代號異實料", "單側固定"])
def test_corner_zones_pair_only_when_the_piece_behind_is_really_the_same(lined: bool, right_flow: float | None, right_mode: str, paired: bool) -> None:
    """左右斜牆各一區，背後記的是同一個材料代號（#2260）：方案裡存的那一塊真的一樣才綁；流阻不同就各自調，跟六面同一條規則。
    前面有沒有貼著上一次的都一樣。"""
    from aosr.gui.gradient_plan import library_depth_targets
    from tests.engine import _opening_cases as cases

    doc, design = treated_document("x0", "front"), DesignSettings.model_validate(corner_design("front")).model_dump(mode="json")
    corners = cast(dict[str, list[Doc]], cast(Doc, cast(Doc, doc["scene"])["plan"])["corner_zones"])
    for corner in ("front_left", "front_right"):
        zone, item, piece = corners[corner][1], design["zones"][corner]["auto1"], cases.surface(cases.PANEL)
        if corner == "front_right" and right_flow is not None:
            cast(list[Doc], piece["layers"])[0]["flow_resistivity_pa_s_m2"] = right_flow
        zone["material"] = cases.mounted(cases.OTHER_PANEL, piece) if lined else piece
        item.update(backing_wall=cases.PLAIN, backing_entry=cases.PANEL, max_depth_m=0.4)
    if right_mode == "fixed":
        design["zones"]["front_right"]["auto1"] = {"mode": "fixed"}
    targets = library_depth_targets(SETTINGS, [])
    plan = plan_search(Scheme.model_validate(doc), DesignSettings.model_validate(design), DirectRequest(), SETTINGS,
                       frozenset(targets.fixed), depth_targets=targets)
    assert plan.ties == ((("front_left@auto1", "front_right@auto1"),) if paired else ())
    assert plan.max_depths["front_left@auto1"] == pytest.approx(0.35)


def test_the_symmetry_check_passes_on_the_reason_it_was_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """開跑前檢查說得出白話原因時，原因跟著講、點名畫面上的那一區，不露面片代號；講的是程式的話（英文、路徑）就照舊只講沒過。"""
    from aosr.gradient import start_config

    scheme, design = _scheme(), _design()

    def refused(text: str) -> str:
        def broken(*_: object, **__: object) -> object:
            raise ValueError(text)

        monkeypatch.setattr(start_config, "start_configuration", broken)
        with pytest.raises(PlanRefused, match="左右對稱開著") as caught:
            plan_search(scheme, design, DirectRequest(), SETTINGS)
        return str(caught.value)

    said = refused("面 x0@a 方案原本的牆已經是貼在原牆上的構造，不能再貼一層")
    assert "前牆「a」方案原本的牆已經是貼在原牆上的構造，不能再貼一層" in said and "@" not in said
    for text in ("面 x0@a 的 layer1.thickness_m 不對", "讀不到 /srv/房間/表", "preset id 不認識：x"):
        assert refused(text) == "左右對稱開著，但這份設定開跑前檢查沒過，先看不了兩區的設定一不一樣；先改好再開"


# 命令列照產品跑到要起計算行程那一步，換成就地核那一份輸入（跟計算行程開跑時同一支），核過了就停，不切網格、不求解。
_CLI = f"""
import sys
from pathlib import Path
from aosr.gradient import cli, folder_files
from aosr.gradient.direct_plan import planned
from aosr.gradient.result_documents import StartRequest
from aosr.reporting.scheme import Scheme


def checked(folder, mode, lock_fd, *, card, extra=()):
    request = StartRequest.model_validate_json((folder / folder_files.REQUEST_FILE).read_bytes())
    planned(Scheme.model_validate_json(Path(request.scheme_path).read_bytes()), request)
    print("{CHECKED}", request.ties)
    return 0


cli._spawn_and_wait = checked
raise SystemExit(cli.main(sys.argv[1:]))
"""


def _python(tmp_path: Path, code: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    env = forward_cpu_pins(child_process_env())
    env["TMPDIR"] = str(tmp_path)
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    return subprocess.run([sys.executable, "-c", code, *arguments], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=300)


def test_the_command_line_accepts_the_ties_the_web_page_computed(tmp_path: Path) -> None:
    """網頁交出去的那一串原樣給真的命令列：開跑前檢查收下兩對。把其中一對換成設定不同的兩片，同一條路就點名拒收。"""
    _, _, command = _page_arguments(tmp_path)
    arguments = [word if word != "gpu" else "cpu" for word in command]
    accepted = _python(tmp_path, _CLI, *arguments)
    told = f"{CHECKED} {(tuple(sorted(FRONT)), SIDES)}"  # 命令列自己把一對照代號排
    assert accepted.returncode == 0 and told in accepted.stdout, accepted.stdout + accepted.stderr[-1500:]
    refused = _python(tmp_path, _CLI, *(word if word != TIES[0] else "x0@b=x0@auto1" for word in arguments))
    assert refused.returncode == 1 and CHECKED not in refused.stdout, refused.stdout
    assert "綁定 x0@auto1=x0@b" in refused.stderr, refused.stderr[-1500:]


_NO_JAX = """
import sys
from pathlib import Path
from aosr.config.construction_presets import load_construction_presets
from aosr.config.paths import config_path
from aosr.gui.zone_design import DesignSettings
from aosr.reporting.scheme import Scheme
from tests.engine._direct_gui_cases import _direct_room, _direct_serve
from tests.engine._zone_symmetry_room import CENTRED, FRONT_PAIR, NAME, SIDE, searching, symmetry_document

document = symmetry_document({"x0": FRONT_PAIR, "y0": SIDE, "yL": SIDE, "ceiling": CENTRED})
design = searching({"x0": ["b", "a"], "y0": ["s"], "yL": ["s"]})
if sys.argv[2] == "fixed":  # 准用清單帶一筆固定材料：引擎檢查會多走「把固定材料排進構造清單」那一支
    fixed = load_construction_presets(config_path("construction_presets.toml"))[0].id
    for wall, zone in (("x0", "b"), ("x0", "a"), ("y0", "s"), ("yL", "s")):
        design["zones"][wall][zone]["allowed"] = ["glass_wool_48k", "none", fixed]
data = _direct_room(Path(sys.argv[1]) / "data", Scheme.model_validate(document), DesignSettings.model_validate(design))
with _direct_serve(data) as page:
    found = page.client.post("/api/zone-limits", json={"scheme": document, "design": design}).json()["symmetry"]
    assert len(found["pairs"]) == 2, found
    shown = page.shown(NAME)
    assert len(shown["plan"]["ties"]) == 2, shown["plan"]["ties"]
    assert page.start(shown).status_code == 200
loaded = sorted(name for name in sys.modules if name in ("jax", "jaxlib"))
assert not loaded, loaded
"""


@pytest.mark.parametrize("allowed", ["plain", "fixed"])
def test_the_web_process_still_has_no_jax_after_really_pairing(tmp_path: Path, allowed: str) -> None:
    """網頁行程真的配過對、預覽過、開跑過之後還是沒有 JAX：引擎檢查第一次被叫才載入它要的模組，只看載入那一刻抓不到。"""
    done = _python(tmp_path, _NO_JAX, str(tmp_path), allowed)
    assert done.returncode == 0, done.stdout[-300:] + done.stderr[-1500:]
