"""合規：具名借方案型別，經公開入口求解。提到 /api/old-rom 的說明文字不算在用它。"""
from aosr.gradient.direct_objective import KEEP
from aosr.physics.direct_api import KEEP as SOLVE
from aosr.reporting.scheme import Scheme

USES = (KEEP, SOLVE, Scheme)
