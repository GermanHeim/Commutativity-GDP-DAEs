# type: ignore
"""Does GDP reformulation commute with DAE discretization in Pyomo?

Minimal regime-switching DAE-GDP:
    x'(t) defined by ONE of two regimes (disjunction), x(0)=1, t in [0,1].
        regA: x' = -1*x  ->  x(1) = e^(-1)
        regB: x' = -2*x  ->  x(1) = e^(-2)
    minimize x(1)  ->  optimum must pick regB, obj approx 0.1353.

We apply {bigm, hull} x {dae-first, gdp-first} and record:
  - whether the order is mechanically allowed (or raises),
  - whether dae actually expanded the constraints living INSIDE the disjuncts,
  - active var/bin/const counts,
  - solved objective.
"""

import traceback
from pyomo.environ import (
    ConcreteModel,
    Var,
    Constraint,
    Objective,
    minimize,
    value,
    TransformationFactory,
    SolverFactory,
)
from pyomo.dae import ContinuousSet, DerivativeVar
from pyomo.gdp import Disjunct, Disjunction
import math

NFE, NCP = 10, 3
SOLVER = "gurobi"
EXPECTED = math.exp(-2)


def build():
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


def discretize(m):
    TransformationFactory("dae.collocation").apply_to(
        m, nfe=NFE, ncp=NCP, scheme="LAGRANGE-RADAU"
    )


def reform(m, kind):
    TransformationFactory(f"gdp.{kind}").apply_to(m)


def counts(m):
    nvar = nbin = ncon = 0
    for v in m.component_data_objects(Var, active=True):
        nvar += 1
        if v.is_binary():
            nbin += 1

    for _ in m.component_data_objects(Constraint, active=True):
        ncon += 1

    return dict(vars=nvar, binaries=nbin, cons=ncon)


def run(kind, order):
    m = build()
    npts_after_dae = None
    try:
        if order == "dae_first":
            discretize(m)
            # did dae expand the constraints inside the disjuncts?
            npts_after_dae = len(m.regA.ode)
            reform(m, kind)
        else:
            reform(m, kind)
            discretize(m)
    except Exception:
        return dict(
            order=order,
            kind=kind,
            ok=False,
            err=traceback.format_exc().strip().splitlines()[-1],
        )

    c = counts(m)
    res = SolverFactory(SOLVER).solve(m, tee=False)
    term = str(res.solver.termination_condition)
    obj = value(m.obj)
    return dict(
        order=order,
        kind=kind,
        ok=True,
        npts_in_disjunct=npts_after_dae,
        term=term,
        obj=round(obj, 4),
        matches=(abs(obj - EXPECTED) < 1e-2),
        **c,
    )


def main():
    # before discretization (=2)
    n_t = len(build().t)
    print(
        f"pre-discretization |t| = {n_t}; nfe={NFE} ncp={NCP} -> expect "
        f"{NFE * NCP + 1} interior+endpoints after dae\n"
    )
    rows = []
    for kind in ("bigm", "hull"):
        for order in ("dae_first", "gdp_first"):
            r = run(kind, order)
            rows.append(r)
            print(r)

    return rows


if __name__ == "__main__":
    main()
