# type: ignore
"""Single registry of the six benchmark models, shared by every experiment script.

Entries:
    spec     : () -> (m, regimes)
    objvar   : (m) -> float          reads the objective-relevant final state
    ref      : float                 reference objective for validation
    m_solver : str                   V1 solver for mbigm M-subproblems
                                     (gurobi for affine/linear disjuncts, baron for nonlinear)
    linear   : bool                  disjunct bodies affine -> Hull/cuttingplane apply
    K        : int                   number of regimes
"""

from pyomo.environ import value

from gdp_dae.models import (
    tank_draining,
    tank_draining_analytic,
    pipe_flow,
    pipe_flow_reference,
)
from gdp_dae.models_medium import (
    bioreactor,
    bioreactor_reference,
    vandevusse,
    vandevusse_reference,
    three_regime,
    three_regime_analytic,
    flash_phases,
    flash_phases_reference,
)


def _last(attr):
    return lambda m: value(getattr(m, attr)[m.t.last()])


BENCHMARKS = {
    "tank": dict(
        spec=tank_draining,
        objvar=_last("h"),
        ref=tank_draining_analytic(1.0),
        m_solver="gurobi",
        linear=True,
        K=2,
    ),
    "pipe": dict(
        spec=pipe_flow,
        objvar=_last("E"),
        ref=pipe_flow_reference(),
        m_solver="baron",
        linear=False,
        K=2,
    ),
    "bioreactor": dict(
        spec=bioreactor,
        objvar=_last("X"),
        ref=bioreactor_reference(),
        m_solver="baron",
        linear=False,
        K=2,
    ),
    "vandevusse": dict(
        spec=vandevusse,
        objvar=_last("cB"),
        ref=vandevusse_reference(),
        m_solver="baron",
        linear=False,
        K=2,
    ),
    "three_regime": dict(
        spec=three_regime,
        objvar=_last("C"),
        ref=three_regime_analytic(),
        m_solver="gurobi",
        linear=True,
        K=3,
    ),
    "flash": dict(
        spec=flash_phases,
        objvar=_last("D"),
        ref=flash_phases_reference(),
        m_solver="gurobi",
        linear=True,
        K=4,
    ),
}

# Reforms whose Hull applies (affine disjunct bodies).
HULL_OK = {n for n, c in BENCHMARKS.items() if c["linear"]}

# Representative linear+nonlinear pair for the multi-seed timing sweeps.
REPRESENTATIVE = ("three_regime", "pipe")
