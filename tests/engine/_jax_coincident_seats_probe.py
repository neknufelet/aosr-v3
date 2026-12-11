"""#1842 子行程：六類常數建構必須拒收座標重合的座位。

建常數要雙精度行程（numpy 正式那組 Paris 角）；父行程的考卷只看離開碼，斷言留在這裡。
"""
from __future__ import annotations

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_inputs
from aosr.scoring.receiver_set import ReceiverSet
from aosr.scoring.six_category_jax import build_constants
from tests.engine import _six_category_jax_cases as cases
from tests.engine._directivity import DIRECTIVITY

_POSITION = (3.0, 2.0, 1.2)


def main() -> None:
    scheme = cases.scheme_case("whole")
    coincident = ReceiverSet(points=tuple(point.model_copy(update={"position_m": _POSITION})
                                          for point in scheme.receiver_set.points))
    changed = Scheme.model_validate(scheme.model_copy(update={"receiver_set": coincident}).model_dump())
    _, pairs = checked_inputs(changed, capabilities=load_capabilities(config_path("capabilities.toml")),
                              directivity=DIRECTIVITY)
    try:
        build_constants(changed, pair_inputs={key: value[1] for key, value in pairs.items()})
    except ValueError as exc:
        assert "座位座標不可重合" in str(exc), str(exc)
        return
    raise AssertionError("六類常數建構接受了座標重合的座位")


if __name__ == "__main__":
    main()
