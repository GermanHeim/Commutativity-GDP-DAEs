# type: ignore
"""DR vs RD on the SAME regime spec.

RD uses the ContinuousSet-aware big-M.
Both orders should return x(1)=e^(-2) (regime B).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyomo.environ import (
    ConcreteModel,
    Var,
    Constraint,
    Objective,
    minimize,
    value,
    SolverFactory,
)
from pyomo.dae import ContinuousSet, DerivativeVar

from gdp_dae.cs_reform import build_DR, build_RD

NFE, NCP, SOLVER, EXPECTED = 10, 3, "gurobi", 0.1353
DISC = dict(nfe=NFE, ncp=NCP, scheme="LAGRANGE-RADAU")


def decay_spec():
    """x'(t) = -c x, c in {1,2} (disjunction); x(0)=1; min x(1) -> picks c=2."""
    m = ConcreteModel()
    m.t = ContinuousSet(bounds=(0, 1))
    m.x = Var(m.t, bounds=(0, 10))
    m.dxdt = DerivativeVar(m.x, wrt=m.t, bounds=(-50, 50))
    m.ic = Constraint(expr=m.x[0] == 1.0)
    m.obj = Objective(expr=m.x[m.t.last()], sense=minimize)
    regimes = [
        {"name": "A", "cons": [lambda m, ti: m.dxdt[ti] == -1.0 * m.x[ti]]},
        {"name": "B", "cons": [lambda m, ti: m.dxdt[ti] == -2.0 * m.x[ti]]},
    ]
    return m, regimes


def counts(m):
    nv = nb = nc = 0
    for v in m.component_data_objects(Var, active=True):
        nv += 1
        nb += v.is_binary()

    for _ in m.component_data_objects(Constraint, active=True):
        nc += 1

    return dict(vars=nv, binaries=nb, cons=nc)


def solve(m):
    res = SolverFactory(SOLVER).solve(m, tee=False)
    return str(res.solver.termination_condition), round(value(m.obj), 4)


if __name__ == "__main__":
    rows = []
    m = build_DR(decay_spec, DISC, reform="bigm")
    t, o = solve(m)
    rows.append(dict(order="DR", reform="bigm-stock", term=t, obj=o, **counts(m)))
    m = build_DR(decay_spec, DISC, reform="hull")
    t, o = solve(m)
    rows.append(dict(order="DR", reform="hull-stock", term=t, obj=o, **counts(m)))
    m = build_RD(decay_spec, DISC)  # M estimated from variable bounds
    t, o = solve(m)
    rows.append(dict(order="RD", reform="bigm-CSaware", term=t, obj=o, **counts(m)))

    for r in rows:
        r["ok"] = abs(r["obj"] - EXPECTED) < 1e-2
        print(r)
    print("\nAll correct:", all(r["ok"] for r in rows))
