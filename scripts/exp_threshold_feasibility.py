# type: ignore
"""Feasibility of a collocated state-triggered disjunction.

x(0)=0, theta=0.5, t in [0, 1], uniform elements, Radau collocation.
  regime 1:  x <= theta,  dx/dt = f1(x)
  regime 2:  x >= theta,  dx/dt = f2(x)
The disjunction is enforced at every grid point.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyomo.environ as pe
import pyomo.dae as dae
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import TerminationCondition as TC

from gdp_dae.sweep import write_csv

THETA = 0.5
CASES = {
    "continuous": (lambda x: 1.0, lambda x: 1.0 - 2.0 * (x - THETA)),
    "jump_up": (lambda x: 1.0, lambda x: 2.0),
    "jump_down": (lambda x: 2.0, lambda x: 0.5),
}
NFES = range(2, 41)
NCPS = (1, 3)
REFORMS = ("bigm", "hull")


def build(f1, f2, nfe, ncp, reform):
    m = pe.ConcreteModel()
    m.t = dae.ContinuousSet(bounds=(0, 1))
    m.x = pe.Var(m.t, bounds=(-5, 5))
    m.dx = dae.DerivativeVar(m.x, wrt=m.t, bounds=(-10, 10))
    m.x[0].fix(0.0)
    pe.TransformationFactory("dae.collocation").apply_to(
        m, nfe=nfe, ncp=ncp, scheme="LAGRANGE-RADAU"
    )
    pts = list(m.t)
    m.R1 = Disjunct(pts)
    m.R2 = Disjunct(pts)
    for t in pts:
        m.R1[t].sel = pe.Constraint(expr=m.x[t] <= THETA)
        m.R2[t].sel = pe.Constraint(expr=m.x[t] >= THETA)
        if t != 0:
            m.R1[t].ode = pe.Constraint(expr=m.dx[t] == f1(m.x[t]))
            m.R2[t].ode = pe.Constraint(expr=m.dx[t] == f2(m.x[t]))
    m.D = Disjunction(pts, rule=lambda m, t: [m.R1[t], m.R2[t]])
    m.obj = pe.Objective(expr=0)
    pe.TransformationFactory(f"gdp.{reform}").apply_to(m)
    return m


def status(m):
    tc = pe.SolverFactory("gurobi").solve(m, load_solutions=False).solver.termination_condition
    if tc == TC.optimal:
        return "feasible"
    if tc in (TC.infeasible, TC.infeasibleOrUnbounded):
        return "infeasible"
    return str(tc)


def main():
    here = os.path.dirname(__file__)
    rows = []
    for ncp in NCPS:
        for case, (f1, f2) in CASES.items():
            for reform in REFORMS:
                bad = []
                for nfe in NFES:
                    s = status(build(f1, f2, nfe, ncp, reform))
                    rows.append(dict(case=case, ncp=ncp, reform=reform, nfe=nfe, status=s))
                    if s != "feasible":
                        bad.append(nfe)
                print(f"ncp={ncp} {case:10s} {reform:5s} infeasible nfe: {bad or 'none'}")
    write_csv(os.path.join(here, "..", "results", "threshold_feasibility.csv"), rows)


if __name__ == "__main__":
    main()
