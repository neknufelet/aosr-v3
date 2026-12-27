"""舊替身流程的具名舊考卷：在考卷行程裡放回 #2208 之前的定義，跑完就還原。

#2208 K3 起產品一律不替舊版紀錄寫檔。下面這些考卷考的正是舊流程自己怎麼寫（開跑、接續、終點、自動接續、採用），要到
路 D 正本 §6.4 切到測試專用的舊入口之後才退役；在那之前題目、斷言一條不改，只有「那道門還沒有」這件事由這裡還原：

- 判權：#2208 之前沒有這道門，任何一版都准動。產品的每一個入口都只問 ``folder_files.admits``，換回這一支就是當年的樣子；
- 開清單順手清「還沒送出」的殘留記號：原碼照抄自 7199e5bf0 的 ``gui/gradient_start.py``（``tidy_sent_notes``），產品已拿掉。

只有這兩件真實的舊定義，沒有任何假回覆；產品碼不認得這一支，也沒有開關。名單以外的考卷一律照產品現在的規則跑。
真的另開行程跑舊命令列的考卷管不到（子行程沒有這一支），清冊在 #2208 的交件。產品模組用到才載入，不拖慢別的考卷。
"""
from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final

import pytest

if TYPE_CHECKING:
    from aosr.gradient.folder_files import Standing
    from aosr.gui.gradient_jobs import GradientJob, GradientJobs

_LOG = logging.getLogger(__name__)
# 具名的舊考卷；只准變少。
OLD_FLOW_TESTS: Final[frozenset[str]] = frozenset((
    "test_channel_matching_floor_jax.py", "test_compute_devices.py", "test_corner_wall_stage_three_r1_2026.py", "test_depth_fit.py",
    "test_endpoint_input_guards.py", "test_endpoint_material_coverage.py", "test_endpoint_result_coverage.py", "test_frequency_batch.py",
    "test_gradient_gpu_index.py", "test_gradient_ledger_scattering_identity.py", "test_gradient_objective_jax.py",
    "test_gradient_rebuild_controls.py", "test_gradient_report_fallbacks.py", "test_gui_gradient_adopt_retry.py",
    "test_gui_gradient_browser.py", "test_gui_gradient_build_replies_browser.py", "test_gui_gradient_card_reminders_browser.py",
    "test_gui_gradient_carry.py", "test_gui_gradient_carry_pair.py", "test_gui_gradient_follow.py", "test_gui_gradient_follow_names.py",
    "test_gui_gradient_frame_browser.py", "test_gui_gradient_gpu_cards.py", "test_gui_gradient_gpu_cards_browser.py",
    "test_gui_gradient_gpu_recheck.py", "test_gui_gradient_job_switch_browser.py", "test_gui_gradient_jobs.py",
    "test_gui_gradient_jobs_launch_edges.py", "test_gui_gradient_jobs_launch_unknown.py", "test_gui_gradient_left_browser.py",
    "test_gui_gradient_prepare.py", "test_gui_gradient_prepare_races.py", "test_gui_gradient_prepare_reachable_materials.py",
    "test_gui_gradient_prepare_record_retry.py", "test_gui_gradient_progress.py", "test_gui_gradient_start_checked.py",
    "test_gui_gradient_start_checked_browser.py", "test_gui_gradient_switch_browser.py", "test_gui_gradient_switch_late_browser.py",
    "test_gui_gradient_two_starts.py", "test_gui_gradient_two_starts_browser.py", "test_gui_results_review.py",
    "test_gui_search_misleading.py", "test_gui_surrogate_builds.py", "test_gui_vpr_stage3.py", "test_gui_vpr_stage3_browser.py",
    "test_gui_wall_words.py", "test_gui_zone_depth_mismatch.py", "test_gui_zone_symmetry.py", "test_material_gradient.py",
    "test_material_gradient_allowed.py", "test_material_gradient_allowed_runs.py", "test_material_gradient_carryover.py",
    "test_material_gradient_cli.py", "test_material_gradient_endpoint_cli.py", "test_material_gradient_endpoint_gpu.py",
    "test_material_gradient_extras.py", "test_material_gradient_fixed_surface.py", "test_material_gradient_gpu.py",
    "test_material_gradient_library.py", "test_material_gradient_loop.py", "test_material_gradient_max_depth.py",
    "test_material_gradient_mount.py", "test_material_gradient_templates.py", "test_material_gradient_ties.py",
    "test_material_gradient_ties_guards.py", "test_material_gradient_warm_start.py", "test_material_gradient_zones.py",
    "test_six_category_endpoint.py", "test_six_category_gpu.py", "test_six_category_search.py", "test_six_search_review_fixes.py",
    "test_surrogate_fixed_build.py", "test_surrogate_gate_followups.py", "test_surrogate_original_walls.py",
    "test_surrogate_purpose_gate.py", "test_surrogate_receipt_fixed_scattering.py", "test_template_accept_then_no_alternatives.py",
    "test_zone_range_search.py",
))


def _admits_every_version(standing: Standing) -> bool:
    """#2208 之前沒有判權：舊的、混的、認不出的都照動。"""
    return True


def _tidy_sent_notes(jobs: GradientJobs, found: Sequence[GradientJob]) -> None:
    """清單輪詢順手清那種殘留：``found`` 裡真的有才去拿開跑鎖（改工作紀錄要拿著它），拿不到就下次再清。"""
    from aosr.gui import gradient_start
    from aosr.gui.systemd_launcher import LaunchFailed

    if any(gradient_start._not_sent_is_stale(jobs, job) for job in found):
        try:
            with jobs.launching():
                gradient_start._clear_sent_notes(jobs)
        except LaunchFailed:
            _LOG.warning("拿不到開跑鎖，「還沒送出」的殘留記號下次再清", exc_info=True)


@contextmanager
def legacy_flow() -> Iterator[None]:
    """這一段裡是 #2208 之前的定義。"""
    from aosr.gradient import folder_files
    from aosr.gui.gradient_jobs import GradientJobs

    listing = GradientJobs.listing

    def tidied(self: GradientJobs) -> dict[str, object]:
        with self.lock:
            found = self._jobs()
        _tidy_sent_notes(self, found)
        return listing(self)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(folder_files, "admits", _admits_every_version)
        patch.setattr(GradientJobs, "listing", tidied)
        yield
