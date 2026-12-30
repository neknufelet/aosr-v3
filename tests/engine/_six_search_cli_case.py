"""六類可估的命令列小房；原小房的反射窗到第八階仍證明不了完整覆蓋。

只放大房殼，喇叭與座位不變；另建與驗證替身，絕不把舊網格冒充新房。
#1468 反射窗 15→20 ms：原本 2.4×1.8×1.5 與 2.5×2×1.5 是照 15 ms 放大的，20 ms 下到第 8 階仍證明不了
（前者六對全不行、後者左喇叭三對不行），只把高度拉到 2.4 m 與 2.0 m（長寬、喇叭、座位都不動）。
正式補算（窗 0.02 s）量過命令列三份方案（原樣、移喇叭、移座位）× 七個測點 × 兩支喇叭：終點房每一對都在第 6、7 階
證明完整；搜尋房除了左喇叭對「right」測點那一對（主線 15 ms 時就是反彈點落在牆角浮點邊界、算不出路徑；下面註解說
終點房另開就是要避開這種邊界）之外也都證明完整。2.2 m 時搜尋房移座位那份還有一對證明不了，所以取 2.4 m。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.geometry.shoebox import Room
from aosr.physics.fem_reduced import FullOperators, ReducedModel, export_room_operators
from aosr.physics.fem_reduced_build import build_reduced_model
from aosr.physics.fem_reduced_store import load_reduced, save_reduced
from tests.engine._gradient_input_cases import CLI_ROOM
from tests.engine._scheme_cache import shared_json
from tests.engine.test_fem_reduced import _settings
from tests.engine._small_room_cases import AXIS, DENSITY, SEATS, SOUND_SPEED, SOURCES, TRAINING

ROOM = CLI_ROOM
# 終點正式 numpy 路徑需避開反射的浮點邊界；搜尋控制保留原房殼與原判準。
ENDPOINT_ROOM = Room(2.5, 2., 2.)
# 只給 slow_material_gradient_allowed_cli 用的情境房（#1468）。那支要三件事同時成立：①窗 20 ms 下 14 對（主位＋六個周圍點
# × 兩支）反射補算都證明完整——正式補算量過，離窗最少 0.406 ms；②方案自己建的替身過固定材料留出核對（產品預設停止殘差）；
# ③第 0 輪天花板換那片構造型固定材料被接受——重調後 2.189 對原樣 2.263，改善 0.0748，門檻 0.05。終點房 2.5×2×2.0 在③
# 不成立（天花板候選重調後反而差 0.48，差在低頻那幾類），2.5×2.5×1.5 則快速評分第一名是 x0 換地毯、天花板輪不到。
# 證據：工作區 1468-early-window-20ms 底下的 allowed-cand2.log 與 rec 目錄的 allowed_room30x20x16_ledger.txt（repo 外）。
ALLOWED_CLI_ROOM = Room(3., 2., 1.6)
ENDPOINT_MODULES = frozenset(('test_material_gradient_endpoint_cli', 'test_gradient_endpoint_range_migration',
    'test_material_gradient_fixed_surface_cli', 'test_material_gradient_mount', 'test_material_gradient_templates_cli',
    'test_six_search_review_fixes', 'slow_material_gradient_endpoint_cli', 'slow_gradient_endpoint_range_migration',
    'slow_material_gradient_fixed_surface_cli', 'slow_material_gradient_mount', 'slow_material_gradient_library_cli',
    'slow_material_gradient_templates_cli', 'slow_six_search_review_fixes', 'slow_gui_gradient_jobs'))


@pytest.fixture(scope='module')
def operators(request: pytest.FixtureRequest) -> FullOperators:
    room = ENDPOINT_ROOM if request.module.__name__.rsplit(".", 1)[-1] in ENDPOINT_MODULES else ROOM
    return export_room_operators(room, SOURCES, SEATS, density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED,
        physics_identity='phys-v1:'+'0'*64, max_frequency_hz=300.)


@pytest.fixture(scope='module')
def model(operators: FullOperators, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> ReducedModel:
    def produce() -> str:
        directory = tmp_path_factory.mktemp('six-search-cli-model')
        path = directory / 'rom.npz'
        save_reduced(build_reduced_model(operators, AXIS, TRAINING, settings=_settings()), path, bind_training_note=False)
        return str(path)
    return load_reduced(Path(shared_json(tmp_path_factory, worker_id, f'six-search-cli-model-{operators.mesh_hash}', produce)))
