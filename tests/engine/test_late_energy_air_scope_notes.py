"""#1061：晚期核對表與「自己算晚期」那一支的範圍說明，逐字寫在能力表與文件字串裡。"""
from __future__ import annotations

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.physics.geometric_lane import solve_geometric_lane


def test_late_energy_capability_note_says_the_comparison_table_has_no_air_and_furniture() -> None:
    """能力表 late_energy 那一節要寫明「核對表不含空氣與家具」；只提空氣或只提家具都算沒寫。"""
    entry = load_capabilities(config_path("capabilities.toml")).for_entry("late_energy")
    assert entry.module == "aosr.physics.late_energy_cli"
    assert "核對表不含空氣與家具" in entry.note


def test_self_solved_late_docstring_says_no_air_and_furniture() -> None:
    """沒給 late_result 而自己算晚期的那一支，文件字串要寫明不含空氣與家具。"""
    docstring = solve_geometric_lane.__doc__ or ""
    assert "late_result" in docstring
    assert "不含空氣與家具" in docstring
