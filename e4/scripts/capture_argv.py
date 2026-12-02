"""照網頁那一套（GradientJobs／SurrogateBuilds）組命令列，只記下、不開服務。用法：capture_argv.py <data_dir> build|start"""
import json
import sys
import threading
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Sequence

from aosr.config.paths import config_path
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.surrogate_builds import SurrogateBuilds, SurrogateRequest


class Recorder:
    def __init__(self) -> None:
        self.launched: list[dict[str, object]] = []
        self.lock = threading.Lock()

    def starting(self) -> AbstractContextManager[object]:
        return self.lock

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.launched.append({"unit": unit, "argv": list(argv), "env": env, "cwd": str(cwd)})

    def is_active(self, unit: str) -> bool:
        return False

    def active_units(self) -> set[str]:
        return set()

    def stop(self, unit: str) -> None:
        pass


data_dir, what = Path(sys.argv[1]).resolve(), sys.argv[2]
recorder = Recorder()
jobs = GradientJobs(data_dir, launcher=recorder, engine_commit=sys.argv[3], capabilities=config_path("capabilities.toml"),
                    scheme_lock=threading.RLock())
if what == "build":
    builds = SurrogateBuilds(jobs)
    print(json.dumps(builds.preview("e4", SurrogateRequest(search=GradientRequest())), ensure_ascii=False, default=str)[:1500])
    builds.start("e4", SurrogateRequest(search=GradientRequest(), stop_residual=float(sys.argv[4]) if len(sys.argv) > 4 else None))
else:
    jobs.start("e4", GradientRequest(frequency_batch=int(sys.argv[4])) if len(sys.argv) > 4 else GradientRequest())
print("RECORDED " + json.dumps(recorder.launched, ensure_ascii=False))
