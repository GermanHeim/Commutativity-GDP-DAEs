# type: ignore
"""Run both transformation orders on the same source model.

Source model = DAE constraints inside disjuncts.
With the patches (src/gdp_dae/dae_patch.py) both orders should
run and return the same correct optimum (x(1)=e^(-2), regB).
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
from pyomo.gdp import Disjunct, Disjunction

from gdp_dae import discretize, apply_gdp

NFE, NCP, SOLVER, EXPECTED = 10, 3, "gurobi", 0.1353


def build():
    """Natural formulation: ODE lives inside each disjunct, over the ContinuousSet."""
    m = ConcreteModel()
    m.t = ContinuousSet(bounds=(0, 1))
    m.x = Var(m.t, bounds=(0, 10))
    m.dxdt = DerivativeVar(m.x, wrt=m.t, bounds=(-50, 50))
    m.ic = Constraint(expr=m.x[0] == 1.0)
    m.regA = Disjunct()
    m.regA.ode = Constraint(m.t, rule=lambda d, ti: m.dxdt[ti] == -1.0 * m.x[ti])
    m.regB = Disjunct()
    m.regB.ode = Constraint(m.t, rule=lambda d, ti: m.dxdt[ti] == -2.0 * m.x[ti])
    m.pick = Disjunction(expr=[m.regA, m.regB])
    m.obj = Objective(expr=m.x[m.t.last()], sense=minimize)
    return m


def counts(m):
    from pyomo.environ import Var as V, Constraint as C

    nv = nb = nc = 0
    for v in m.component_data_objects(V, active=True):
        nv += 1
        nb += v.is_binary()

    for _ in m.component_data_objects(C, active=True):
        nc += 1

    return dict(vars=nv, binaries=nb, cons=nc)


def run(kind, order):
    m = build()
    if order == "DR":
        discretize(m, nfe=NFE, ncp=NCP, scheme="LAGRANGE-RADAU")
        apply_gdp(m, kind)
    else:
        apply_gdp(m, kind)
        discretize(m, nfe=NFE, ncp=NCP, scheme="LAGRANGE-RADAU")

    c = counts(m)
    res = SolverFactory(SOLVER).solve(m, tee=False)
    obj = value(m.obj)
    return dict(
        order=order,
        kind=kind,
        term=str(res.solver.termination_condition),
        obj=round(obj, 4),
        ok=(abs(obj - EXPECTED) < 1e-2),
        **c,
    )


if __name__ == "__main__":
    rows = [run(k, o) for k in ("bigm", "hull") for o in ("DR", "RD")]
    for r in rows:
        print(r)
    print("\nAll correct:", all(r["ok"] for r in rows))
    # commutativity report: same objective across orders?
    for k in ("bigm", "hull"):
        objs = {r["order"]: r["obj"] for r in rows if r["kind"] == k}
        sizes = {r["order"]: (r["vars"], r["cons"]) for r in rows if r["kind"] == k}
        print(
            f"{k}: obj DR={objs['DR']} RD={objs['RD']} | (vars,cons) DR={sizes['DR']} RD={sizes['RD']}"
        )
