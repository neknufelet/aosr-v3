"""固定材料的核對那一組（留出）不准進訓練（逐塊審主線第三步 3a 替-04）。

未分區六面房：訓練那一側照 ``Wall`` 當鍵，開跑核對那一側照 ``(Wall, "")`` 當鍵，求解器把兩種鍵正規化成同一份阻抗列；
修前剔除核對那一組的 ``same_configuration`` 先比鍵集合，鍵寫法不同就說「不是同一組」，留出那一組照樣混進補訓練。
初始訓練另有一組「固定材料放在准用的面片、其他原牆」，起跑其他面也是原牆時就是核對那一組本身，進訓練前沒人剔。
修後兩條路都剔：比法照求解器那一份鍵，初始訓練與每一批補訓練都不收核對那一組。只算阻抗、不建替身；材料是產品內建構造。
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aosr.config.construction_environment import construction_environment
from aosr.config.fem_reduced import ReducedModelSettings
from aosr.geometry.shoebox import Wall
from aosr.gradient import run, surrogate_build as build
from aosr.gradient.fixed_candidates import candidate_configurations
from aosr.gradient.surrogate_coverage import FixedTarget, changed_original_walls
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.gradient.surrogate_training import TrainingSets, same_configuration
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.search_library import fixed_candidates, with_user_materials
from aosr.physics.fem_reduced import impedance_rows
from aosr.physics.fem_reduced_boundary import FrequencyBoundaryImpedances
from aosr.reporting.scheme import Scheme
from aosr.runtime import double_precision
from tests.engine.test_surrogate_training import SAMPLING, SEARCH

TARGET = "fixed:glass_wool_24k_50mm"
SAME = "fixed:same_as_original"
AXIS = (250.0,)
DENSITY, SPEED = 1.2, 343.0
KEPT: dict[Wall | tuple[Wall, str], SurfaceMaterial | MountedOnWall] = dict.fromkeys(
    Wall.all(), ConstantImpedance(impedance_pa_s_m=4000.0))


def _case() -> tuple[TrainingSets, FixedTarget, FrequencyBoundaryImpedances]:
    """地板准用 24K 玻璃棉（整塊固定材料）、起跑地板放 48K、其他五面原牆：訓練組與地板候選的核對配置。"""
    table = run.presets_table()
    candidate, = fixed_candidates((TARGET,), table, ())
    target = FixedTarget(TARGET, candidate.material, ("floor",))
    air, ranges = construction_environment(density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
    sets = TrainingSets(KEPT, SEARCH, SAMPLING, air=air, ranges=ranges, frequencies_hz=AXIS, fixed=(target,))
    start = tuple("glass_wool_48k_50mm" if wall.wall_name() == "floor" else None for wall in Wall.all())
    held = candidate_configurations(run.designs_for(start, SEARCH, kept=KEPT), {"floor": ("glass_wool_48k", TARGET, "none")},
                                    (*table, candidate), AXIS, density_kg_m3=DENSITY,
                                    sound_speed_m_s=SPEED)[TARGET]
    return sets, target, held


def _same_rows(left: FrequencyBoundaryImpedances, right: FrequencyBoundaryImpedances) -> bool:
    """求解器那一側看到的是不是同一組：兩邊都過產品的阻抗列閘門（鍵正規化），逐位比。"""
    return impedance_rows((left,), AXIS) == impedance_rows((right,), AXIS)


def test_the_exclusion_compares_what_the_solver_sees() -> None:
    """抓 ``Wall`` 與 ``(Wall, "")`` 兩種鍵被當成不同組：求解器眼中同一組的，剔除器也要說相同（補訓練才剔得掉）。"""
    with double_precision():  # 構造核心要雙精度；正式那一路整段在這個區段裡叫它
        sets, target, held = _case()
        first = next(item for item in sets.training_sets() if any(face.kind == "fixed" for face in item.faces))
        extension = sets.extension_sets(target, search=sets.names, mount="rigid", batch=0)[0]
        for item in (first, extension):
            impedances = sets.impedances(item)
            assert _same_rows(impedances, held)
            assert same_configuration(impedances, held)


def test_a_candidate_allowed_on_every_face_still_gets_trained(tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """抓固定候選准用全部面片時排到完全建不了模：兩組固定材料初始訓練都是「六面全放它」，都等於核對配置、都被剔掉，
    隨機組又不抽固定材料，寫訓練說明時必報「訓練材料一片都沒放過固定材料」。要有一組放過候選、又跟任何一組核對配置都不同的
    訓練組（核對配置照產品算：一起換那一組，加每一片單獨換的那幾組）。"""
    with double_precision():  # 構造核心要雙精度；正式那一路整段在這個區段裡叫它
        table = run.presets_table()
        candidate, = fixed_candidates((TARGET,), table, ())
        target = FixedTarget(TARGET, candidate.material, tuple(sorted(wall.wall_name() for wall in Wall.all())))
        air, ranges = construction_environment(density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
        sets = TrainingSets(KEPT, SEARCH, SAMPLING, air=air, ranges=ranges, frequencies_hz=AXIS, fixed=(target,))
        every = {name: (TARGET,) for name in sets.names}
        start = tuple(None for _ in Wall.all())
        configurations = candidate_configurations(run.designs_for(start, SEARCH, kept=KEPT), every,
                                                  (*table, candidate), AXIS, density_kg_m3=DENSITY,
                                                  sound_speed_m_s=SPEED)
        scheme = SimpleNamespace(scene=SimpleNamespace(low_frequency_axis="search_octave_24", density_kg_m3=DENSITY,
                                                       sound_speed_m_s=SPEED))
        operators = SimpleNamespace(density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
        monkeypatch.setattr(build, "_configurations", lambda *_: (configurations, sets.names, every))
        monkeypatch.setattr("aosr.reporting.fem_reduced_scheme.export_operators", lambda *_, **__: operators)
        monkeypatch.setattr("aosr.config.frequency_axis.low_frequency_axis_frequencies", lambda _: (AXIS,))
        monkeypatch.setattr("aosr.config.capabilities.load_capabilities", lambda _: None)
        monkeypatch.setattr(run, "scene_wall_materials", lambda *_, **__: dict(KEPT))
        job = build._Run(tmp_path / "work", tmp_path / "work" / "stage", tmp_path / "slot", None, cast(Scheme, scheme),
                         SAMPLING, cast(ReducedModelSettings, None), with_user_materials(SEARCH, run.presets_table(), ()),
                         (target,), 1, None, cast(build._Progress, None))
        prepared = None
        refused = None
        try:
            prepared = build._prepare(job, tmp_path / "capabilities.toml")
        except ValueError as error:
            refused = str(error)
        assert refused is None, refused
        assert prepared is not None
        assert any(face.kind == "fixed" for item in prepared.training_sets for face in item.faces)
        assert not any(_same_rows(impedances, held) for impedances in prepared.training
                       for held in configurations.values())


def test_original_walls_are_kept_even_when_the_held_check_equals_them(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """抓剔留出那一組時把原牆核對依據一起刪掉：六面原牆都是阻抗 4000、地板的固定候選也是阻抗 4000、其他面從原牆起跑，
    候選的核對配置就等於「全部原牆」，那一組訓練被剔掉，訓練說明因此沒有全部原牆那一組；之後換掉天花原牆，
    changed_original_walls() 回空、漏擋。原牆紀錄要另外存成必要資料，不依附有沒有進訓練。"""
    with double_precision():  # 構造核心要雙精度；正式那一路整段在這個區段裡叫它
        table = run.presets_table()
        same = next(preset for preset in table if preset.id == "glass_wool_24k_50mm").model_copy(
            update={"id": "same_as_original", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}})
        candidate, = fixed_candidates((SAME,), (*table, same), ())
        target = FixedTarget(SAME, candidate.material, ("floor",))
        air, ranges = construction_environment(density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
        sets = TrainingSets(KEPT, SEARCH, SAMPLING, air=air, ranges=ranges, frequencies_hz=AXIS, fixed=(target,))
        start = tuple(None for _ in Wall.all())
        held = candidate_configurations(run.designs_for(start, SEARCH, kept=KEPT), {"floor": (SAME,)},
                                        (*table, candidate), AXIS, density_kg_m3=DENSITY,
                                        sound_speed_m_s=SPEED)[SAME]
        scheme = SimpleNamespace(scene=SimpleNamespace(low_frequency_axis="search_octave_24", density_kg_m3=DENSITY,
                                                       sound_speed_m_s=SPEED))
        operators = SimpleNamespace(density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
        monkeypatch.setattr(build, "_configurations", lambda *_: ({SAME: held}, sets.names, {"floor": (SAME,)}))
        monkeypatch.setattr("aosr.reporting.fem_reduced_scheme.export_operators", lambda *_, **__: operators)
        monkeypatch.setattr("aosr.config.frequency_axis.low_frequency_axis_frequencies", lambda _: (AXIS,))
        monkeypatch.setattr("aosr.config.capabilities.load_capabilities", lambda _: None)
        monkeypatch.setattr(run, "scene_wall_materials", lambda *_, **__: dict(KEPT))
        job = build._Run(tmp_path / "work", tmp_path / "work" / "stage", tmp_path / "slot", None, cast(Scheme, scheme),
                         SAMPLING, cast(ReducedModelSettings, None), with_user_materials(SEARCH, run.presets_table(), ()),
                         (target,), 1, None, cast(build._Progress, None))
        prepared = build._prepare(job, tmp_path / "capabilities.toml")
        assert not any(_same_rows(impedances, held) for impedances in prepared.training)
        originals = {name: sets.originals[key] for name, key in zip(sets.names, sets.keys, strict=True)}
        changed = {**originals, "ceiling": ConstantImpedance(impedance_pa_s_m=1.0e7)}
        assert changed_original_walls(job.stage / TRAINING_FILE, changed) == ("ceiling",)


def test_the_build_never_trains_on_the_held_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓核對那一組混進初始訓練（建替身那一段 ``_prepare`` 交給建模的訓練組）：一組都不准跟它相同；固定材料仍有別的組
    放過它（涵蓋說明記的「訓練放過」照實）。匯出完整模型、起跑配置兩支換成這一題算好的，其餘走產品那一條。"""
    with double_precision():  # 構造核心要雙精度；正式那一路整段在這個區段裡叫它
        sets, target, held = _case()
        scheme = SimpleNamespace(scene=SimpleNamespace(low_frequency_axis="search_octave_24", density_kg_m3=DENSITY, sound_speed_m_s=SPEED))
        operators = SimpleNamespace(density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
        monkeypatch.setattr(build, "_configurations", lambda *_: ({TARGET: held}, sets.names, {"floor": (TARGET,)}))
        monkeypatch.setattr("aosr.reporting.fem_reduced_scheme.export_operators", lambda *_, **__: operators)
        monkeypatch.setattr("aosr.config.frequency_axis.low_frequency_axis_frequencies", lambda _: (AXIS,))
        monkeypatch.setattr("aosr.config.capabilities.load_capabilities", lambda _: None)
        monkeypatch.setattr(run, "scene_wall_materials", lambda *_, **__: dict(KEPT))
        job = build._Run(tmp_path / "work", tmp_path / "work" / "stage", tmp_path / "slot", None, cast(Scheme, scheme),
                         SAMPLING, cast(ReducedModelSettings, None), with_user_materials(SEARCH, run.presets_table(), ()), (target,),
                         1, None, cast(build._Progress, None))
        prepared = build._prepare(job, tmp_path / "capabilities.toml")
        trained = prepared.training_sets
        assert len(trained) == len(prepared.training)
        assert not any(_same_rows(impedances, held) for impedances in prepared.training)
        assert any(any(face.kind == "fixed" for face in item.faces) for item in trained)
