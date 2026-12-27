"""#2208：直接求解搜尋的入口——哪些方案收、哪些不收，網頁行程不載入 JAX，命令列只剩直解那幾格。

網頁預覽與真的開跑走同一支判斷；這裡釘住「收」與「不收」各是哪些、不收時講的是哪一樣，以及被拒時一個檔都不留。
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import jax
import pytest

from aosr import runtime
from aosr.config.paths import config_path
from tests.engine import _direct_case as case
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._old_job_case import Record, nothing_written

LIGHT = ("aosr.gradient.cli", "aosr.gradient.material_reach", "aosr.gradient.result_documents", "aosr.gradient.legacy_documents",
         "aosr.gradient.folder_files", "aosr.gradient.job_actions", "aosr.gradient.direct_report", "aosr.gradient.surface_design",
         "aosr.gradient.start_config", "aosr.gradient.fixed_surfaces", "aosr.materials.slab_support", "aosr.reporting.scheme_coordinates",
         "aosr.gui.gradient_direct", "aosr.gui.gradient_completion", "aosr.gui.gradient_jobs")
CHILD = """
import importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
    heavy = sorted(item for item in ("jax", "cupy", "pydiso", "aosr.physics.direct_api") if item in sys.modules)
    print(name, heavy)
"""


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


def test_page_side_never_loads_the_solver() -> None:
    """網頁、命令列入口與讀檔那幾支逐支載入：一支都不帶 JAX、顯卡或直接求解進來。"""
    done = subprocess.run([sys.executable, "-B", "-c", CHILD, *LIGHT], capture_output=True, text=True, timeout=120,
                          env=forward_cpu_pins(runtime.child_process_env(threads=1)))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [f"{name} []" for name in LIGHT]


# ---- 收哪些方案 ----

def _checked(document: Record) -> object:
    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.gradient.material_reach import checked_room
    from aosr.reporting.scheme import Scheme

    scheme = Scheme.model_validate(document)
    return checked_room(scheme, capabilities=load_capabilities(config_path("capabilities.toml")),
                        directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), purpose=scheme.purpose).room


def _zones(document: Record) -> dict[str, list[Record]]:
    return cast("dict[str, list[Record]]", cast(Record, document["scene"])["surface_zones_by_wall"])


def _with(change: str) -> Record:
    """在收得下的那間房上只改一樣。"""
    document = copy.deepcopy(case.scheme_document())
    zones = _zones(document)
    mounted, control = next(item for item in zones["x0"] if item["id"] == "a"), next(item for item in zones["x0"] if item["id"] == "b")
    layers = cast(list[Record], cast(Record, mounted["material"])["layers"])
    if change == "沒有貼牆材料":
        mounted["material"] = copy.deepcopy(control["material"])
    elif change == "兩區貼牆材料":
        control["material"] = copy.deepcopy(mounted["material"])
    elif change == "不在表上的流阻率":
        layers[0]["flow_resistivity_pa_s_m2"] = 9000.0
    elif change == "別的多孔模型":
        layers[0]["model"] = "miki"
    elif change == "只有棉":
        cast(Record, mounted["material"])["layers"] = layers[:1]
    elif change == "後牆前面多一片板":
        board: Record = {"kind": "board", "surface_mass_kg_m2": 5.0, "resistance_pa_s_m": 0.0}
        zones["xL"][0]["material"] = {"kind": "assembly", "layers": [board, {"kind": "air", "thickness_m": 0.05}], "backing": "rigid"}
    elif change == "側反射板":
        from tests.engine.test_side_panels import SEARCH_PAIR

        document["side_panels"] = [SEARCH_PAIR]
    return document


@pytest.mark.parametrize("sigma", [8000.0, 12000.0, 16000.0])
def test_the_small_room_is_accepted_at_every_grade(sigma: float) -> None:
    """公開合成小房三個規格都收；翻出來的是同一片、同樣的切面深度，原牆留的是背後那一層。"""
    from aosr.gradient.material_reach import SearchRoom, wool_and_gap
    from aosr.geometry.patch_keys import named_materials

    room = cast(SearchRoom, _checked(case.scheme_document(sigma)))
    assert room.searched_name == "x0@a" and room.cuts_m == (0.05, 0.1)
    assert wool_and_gap(room.slab)[0].flow_resistivity_pa_s_m2 == sigma
    assert named_materials(room.kept)["x0@a"] == case.mounted().wall
    assert room.scattering is None and set(room.names.values()) == set(case.NAMES)


@pytest.mark.parametrize(("change", "said", "surface"), [
    ("沒有貼牆材料", "恰好一區", None), ("兩區貼牆材料", "有 2 區", None), ("不在表上的流阻率", "8000、12000、16000", "x0@a"),
    ("別的多孔模型", "Komatsu", "x0@a"), ("只有棉", "兩層", "x0@a"), ("後牆前面多一片板", "多孔棉", "xL"), ("側反射板", "側反射板", None)])
def test_other_rooms_are_refused_by_name(change: str, said: str, surface: str | None) -> None:
    """收不下就講是哪一樣、出在哪一片，不改走別的算法。"""
    from aosr.gradient.material_reach import UnsupportedDirectScheme

    with pytest.raises(UnsupportedDirectScheme, match=said) as caught:
        _checked(_with(change))
    assert caught.value.surface == surface


# ---- 命令列 ----

OLD_FLAGS = (("--surrogate", "x.npz"), ("--presets", "none"), ("--device", "gpu"), ("--gpu-index", "0"), ("--frequency-batch", "4"),
             ("--max-depth", "floor=0.1"), ("--mount", "on_wall"), ("--fixed-surface", "floor=x"), ("--allowed", "floor=x"),
             ("--workers", "2"), ("--tie", "y0=yL"), ("--range", "x"))


def _start(tmp_path: Path, document: Record, *extra: str) -> list[str]:
    path = tmp_path / "scheme.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return ["start", "--scheme", str(path), "--purpose", "dedicated_two_channel_listening_room", "--root", str(tmp_path / "root"),
            "--input-version", "v-a", *extra]


@pytest.mark.parametrize("flag", OLD_FLAGS, ids=[name for name, _ in OLD_FLAGS])
def test_command_line_has_no_way_back_to_the_surrogate(tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: tuple[str, str]) -> None:
    """舊替身那幾格命令列一律不認得：參數錯、離開碼 2，資料夾連建都沒建。"""
    from aosr.gradient import cli

    with pytest.raises(SystemExit) as stopped:
        cli.main(_start(tmp_path, case.scheme_document(), *flag))
    assert stopped.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
    assert not (tmp_path / "root").exists()


@pytest.mark.parametrize(("document", "extra", "said"), [
    ("兩區貼牆材料", (), "有 2 區"), ("只有棉", (), "兩層"), (None, ("--settings-fingerprint", "0" * 64), "設定")],
    ids=["收不下的方案", "收不下的材料", "設定不是按下去那一版"])
def test_refused_start_leaves_nothing_behind(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, document: str | None, extra: tuple[str, ...], said: str) -> None:
    """開跑被拒：離開碼 1、講原因、不起子行程，資料夾根連建都沒建。"""
    from aosr.gradient import cli

    monkeypatch.setattr(cli, "_spawn_and_wait", lambda *given: pytest.fail("被拒的開跑起了子行程"))
    given = case.scheme_document() if document is None else _with(document)
    assert cli.main(_start(tmp_path, given, *extra)) == cli.EXIT_FAILED
    assert said in capsys.readouterr().err and not (tmp_path / "root").exists()


def test_second_start_of_the_same_input_touches_nothing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """同一組輸入已經開始過：講要接續用哪一支，原資料夾一格不動，也不起子行程。"""
    from aosr.gradient import cli
    from tests.engine._direct_search_case import written_project

    root = tmp_path / "root"
    project = written_project(root / "draft")
    (root / "draft").rename(root / project.gradient_id)
    monkeypatch.setattr(cli, "_spawn_and_wait", lambda *given: pytest.fail("重複開跑起了子行程"))
    with nothing_written(root):
        assert cli._create_and_run(root, project) == cli.EXIT_FAILED
    assert "已經開始過" in capsys.readouterr().err


def test_resume_refuses_a_changed_scheme_without_writing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """接續前核輸入：方案檔改過一個位元組就不接，資料夾不多一個檔、停止記號原樣。"""
    from aosr.gradient import cli
    from tests.engine._direct_search_case import written_project

    folder = tmp_path / "search"
    project = written_project(folder)
    (folder / "stop").write_text("舊的停止記號\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_physics_now", lambda given: given.physics_identity)
    monkeypatch.setattr(cli, "_spawn_and_wait", lambda *given: pytest.fail("被拒的接續起了子行程"))
    with Path(project.scheme_path).open("ab") as target:
        target.write(b"\n")
    with nothing_written(folder):
        assert cli.main(["resume", str(folder)]) == cli.EXIT_FAILED
    assert "方案檔" in capsys.readouterr().err
