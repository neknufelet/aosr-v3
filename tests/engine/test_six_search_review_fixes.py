"""B2a 審查第 1 輪：混合拒收、產品行程不可估與 CLI 換版邊界。"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient.folder_files import SEARCH_PROGRESS_FILE
from aosr.gui.gradient_progress import search_now
from tests.engine._scheme_cache import shared_json
from tests.engine._six_search_cli_case import model as model, operators as operators
from tests.engine.test_material_gradient_cli import _env
from tests.engine.test_material_gradient_endpoint_cli import _inputs, _surrogate


def _probe(directory: Path, mode: str) -> dict[str,object]:
    done = subprocess.run([sys.executable,'-m','tests.engine._six_search_review_probe',mode,str(directory)],
        cwd=directory,env=_env(directory),capture_output=True,text=True,timeout=180)
    assert done.returncode==0,done.stdout+done.stderr
    return cast(dict[str,object],json.loads((directory/(mode+'.json')).read_text()))


@pytest.fixture(scope='module')
def measured(request: pytest.FixtureRequest,tmp_path_factory: pytest.TempPathFactory,worker_id: str
             ) -> Callable[[str],dict[str,object]]:
    def get(mode: str) -> dict[str,object]:
        def produce() -> str:
            directory=tmp_path_factory.mktemp('six-review-'+mode)
            if mode=='cli':
                _inputs(directory)
                _surrogate(directory,request)
            return json.dumps(_probe(directory,mode))
        return cast(dict[str,object],json.loads(shared_json(tmp_path_factory,worker_id,'six-review-'+mode,produce)))
    return get


Seen = dict[str,object]


def _phases(case: dict[str,object]) -> dict[str,list[Seen]]:
    """每次查停止時讀到的進度，照段分組（還沒有進度檔的那幾次不算）。"""
    found: dict[str,list[Seen]] = {}
    for item in cast(list[dict[str,object]],case['seen']):
        progress = cast('Seen | None',item['progress'])
        if progress is not None:
            found.setdefault(str(progress['phase']),[]).append({**progress,'ledger_rows':item['ledger_rows'],
                'template_rows':item['template_rows'],'status':item['status']})
    return found


def test_progress_moves_before_the_first_ledger_row(measured: Callable[[str],dict[str,object]]) -> None:
    """抓第一段整段沒有進度（#2137）：帳本還沒有任何一列之前，次數一次一次往上、時間不倒退；
    開始時刻等於狀態檔那一格（網頁靠它認是不是這個行程寫的）。"""
    case = cast(dict[str,object],measured('progress')['whole'])
    assert case['code']==0,case['stderr']
    descent = _phases(case).get('descent',[])
    assert len(descent)>=3 and {item['ledger_rows'] for item in descent}=={0}
    assert [item['evaluations'] for item in descent]==list(range(len(descent)))
    times = [str(item['last_finished_at']) for item in descent[1:]]
    assert times==sorted(times) and all(cast(float,item['last_seconds'])>=0 for item in descent[1:])
    assert all(item['started_at']==cast(Seen,item['status'])['started_at'] for item in descent)


def test_the_page_believes_every_progress_the_worker_really_writes(measured: Callable[[str],dict[str,object]],tmp_path: Path) -> None:
    """對照組：網頁擋掉內容矛盾的進度（#2137 審查），擋的條件不准誤殺真的工作行程寫的——四段每一次查停止時抄下的那一份都要採信。"""
    case = cast(dict[str,object],measured('progress')['whole'])
    seen = [item for items in _phases(case).values() for item in items]
    assert {'descent','retune','rounds','templates'}<={str(item['phase']) for item in seen}
    for item in seen:
        status = cast(Seen,item.pop('status'))
        (tmp_path/SEARCH_PROGRESS_FILE).write_text(json.dumps({k:v for k,v in item.items() if not k.endswith('_rows')}),encoding='utf-8')
        launched = datetime.fromisoformat(str(status['started_at'])).timestamp()
        assert search_now(tmp_path,status,launched),item


def test_every_later_segment_reports_too(measured: Callable[[str],dict[str,object]]) -> None:
    """抓後面幾段沒接：收尾重調、調厚度、換材料種類都有次數，次數跟帳本決定列記的對得上（最後一次還沒算完，少一）；
    收尾重調跟往下走是同一個單位，重做的起點不變，之後每一輪自己一個。換材料種類那一輪寫帳本之前就有進度。"""
    case = cast(dict[str,object],measured('progress')['whole'])
    found = _phases(case)
    assert {'descent','retune','rounds','templates'}<=set(found)
    for phase,book in (('rounds','ledger'),('templates','templates')):
        decision = next(cast(dict[str,int],row['decision']) for row in cast(list[Seen],case[book]) if row.get('decision'))
        assert [item['evaluations'] for item in found[phase]]==list(range(decision['round_evaluations'])),phase
        assert {item['round_number'] for item in found[phase]}=={1}
    assert {item['template_rows'] for item in found['templates']}=={0}
    assert {item['redo_from'] for item in found['retune']}=={found['descent'][0]['redo_from']}
    assert all(item['redo_from']==item['phase_started_at'] for phase in ('rounds','templates') for item in found[phase])


def test_progress_never_changes_the_calculation(measured: Callable[[str],dict[str,object]]) -> None:
    """抓進度寫不進去時計算跟著失敗、帳本不同，或停止檢查被多問、少問：寫不進去那一份照常跑完、兩本帳逐列相同（秒數除外），
    只講一次；喊停的那一次就停。收尾之後進度檔不留在資料夾裡。"""
    data = measured('progress')
    whole,blocked,stopped = (cast(dict[str,object],data[name]) for name in ('whole','blocked','stopped'))
    assert (blocked['code'],blocked['state'])==(0,'finished'),blocked['stderr']
    assert (blocked['ledger'],blocked['templates'])==(whole['ledger'],whole['templates'])
    assert len(cast(list[object],blocked['seen']))==len(cast(list[object],whole['seen']))
    assert str(blocked['stderr']).count('進度寫不進去')==1
    assert (stopped['code'],stopped['state'],len(cast(list[object],stopped['seen'])))==(3,'stopped',4)
    assert not any('search-progress' in name for case in (whole,stopped) for name in cast(list[str],case['left']))


@pytest.mark.parametrize(('version','expected'),(
    ('aosr.material_gradient_ledger.v7','aosr.material_gradient_templates.v4'),
    ('aosr.material_gradient_ledger.v6','aosr.material_gradient_templates.v3'),
    ('aosr.material_gradient_ledger.v5','aosr.material_gradient_templates.v2'),
    ('aosr.material_gradient_ledger.v4','aosr.material_gradient_templates.v1')))
def test_template_header_uses_explicit_ledger_version_mapping(version: str,expected: str) -> None:
    from aosr.gradient import run
    from aosr.geometry.shoebox import Wall
    from tests.engine._material_gradient_loop_probe import synthetic_header
    from tests.engine._material_gradient_templates_probe import kept_walls
    from tests.engine.test_material_gradient import DESCENT_CASE,_designs,_settings
    from tests.engine.test_material_gradient_templates import KEPT
    header=synthetic_header(_designs(DESCENT_CASE),_settings())
    constants=header.score_constants
    assert constants is not None
    old=type(constants)(component_weights=(.5,.5),worse_references=(1.,1.),proxy_weight=.5,proxy_worse_reference=1.,
        proxy_temperature_db=.5,category_weights=constants.category_weights)  # 換尺之前（v6）；v5 沒有六類權重
    by_version={'v7':constants,'v6':old,'v5':old.model_copy(update={'category_weights':None}),'v4':None}
    header=header.model_copy(update={'ledger_version':version,
        'score_constants':by_version[version[-2:]]})
    materials=kept_walls(KEPT)
    kept={wall:materials[wall.wall_name()] for wall in Wall.all()}
    result=run.template_header_for(header,_settings(),kept,base_ledger_sha256='e'*64)
    assert result.ledger_version==expected
