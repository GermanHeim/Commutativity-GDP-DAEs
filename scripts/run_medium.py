# type: ignore
"""Run the ordering x reformulation sweep on the medium sized model set.

Models:
- bioreactor (Monod sat/lim, nonlinear, K=2),
- vandevusse (A->B->C/2A->D, nonlinear, K=2, exogenous T ramp),
- three_regime (linear, K=3), flash_phases (multi-phase flash, linear, K=4, exogenous T ramp).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyomo.environ import value

from gdp_dae.sweep import run_sweep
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

MODELS = {
    "bioreactor": dict(
        spec=bioreactor,
        objvar=lambda m: value(m.X[m.t.last()]),
        ref=bioreactor_reference(),
        m_solver="baron",
    ),
    "vandevusse": dict(
        spec=vandevusse,
        objvar=lambda m: value(m.cB[m.t.last()]),
        ref=vandevusse_reference(),
        m_solver="baron",
    ),
    "three_regime": dict(
        spec=three_regime,
        objvar=lambda m: value(m.C[m.t.last()]),
        ref=three_regime_analytic(),
        m_solver="gurobi",
    ),
    "flash": dict(
        spec=flash_phases,
        objvar=lambda m: value(m.D[m.t.last()]),
        ref=flash_phases_reference(),
        m_solver="gurobi",  # affine disjuncts -> mbigm M-subproblems are linear (no BARON)
    ),
}

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "results", "results_medium.csv")
    run_sweep(MODELS, out, nfes=(10, 20, 40))
