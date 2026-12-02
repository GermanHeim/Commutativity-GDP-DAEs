# type: ignore
"""Run the ordering x reformulation sweep on the small sized model set.

Models:
- tank_draining (saturating outflow, MILP),
- pipe_flow (laminar/turbulent, MINLP).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyomo.environ import value

from gdp_dae.sweep import run_sweep
from gdp_dae.models import (
    tank_draining,
    tank_draining_analytic,
    pipe_flow,
    pipe_flow_reference,
)

MODELS = {
    "tank": dict(
        spec=tank_draining,
        objvar=lambda m: value(m.h[m.t.last()]),
        ref=tank_draining_analytic(1.0),
        m_solver="gurobi",
    ),
    "pipe": dict(
        spec=pipe_flow,
        objvar=lambda m: value(m.E[m.t.last()]),
        ref=pipe_flow_reference(),
        m_solver="baron",
    ),
}

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "results", "results_small.csv")
    run_sweep(MODELS, out, nfes=(10, 20, 40))
