# type: ignore
"""Small benchmark models as declarative regime specs (see cs_reform for the spec contract).

Each spec() returns (m, regimes) where m holds the continuous skeleton (ContinuousSet,
state Vars, DerivativeVars, ICs, Objective) and regimes is a list of
{"name": str, "cons": [rule(m, ti) -> relational expr]}.

NOTE: when the regime is selected by a state threshold and the regime also changes
the dynamics, they must be continuous across the threshold, otherwise the collocated
disjunction can be infeasible.
"""

from pyomo.environ import ConcreteModel, Var, Constraint, Objective, minimize
from pyomo.dae import ContinuousSet, DerivativeVar


def tank_draining(T=1.0, A=1.0, c=2.0, Qmax=1.0, h0=1.0):
    """Tank with a saturating outflow.

    A dh/dt = -Q(h),
        unsaturated (h <= hcrit): Q = c h,
        saturated (h >= hcrit): Q = Qmax,
    with hcrit = Qmax/c so Q is continuous at h = hcrit.
    Analytic: saturated phase h = h0 - (Qmax/A) t  until  h = hcrit at t* = A(h0-hcrit)/Qmax,
              then unsaturated h = hcrit exp(-(c/A)(t-t*)).
    """
    hcrit = Qmax / c
    m = ConcreteModel()
    m.t = ContinuousSet(bounds=(0, T))
    m.h = Var(m.t, bounds=(0, h0))
    m.dh = DerivativeVar(m.h, wrt=m.t, bounds=(-Qmax / A, 0))
    m.ic = Constraint(expr=m.h[0] == h0)
    m.obj = Objective(expr=m.h[m.t.last()], sense=minimize)

    regimes = [
        {
            "name": "sat",
            "cons": [
                lambda m, ti: m.dh[ti] == -Qmax / A,
                lambda m, ti: m.h[ti] >= hcrit,
            ],
        },
        {
            "name": "unsat",
            "cons": [
                lambda m, ti: m.dh[ti] == -(c / A) * m.h[ti],
                lambda m, ti: m.h[ti] <= hcrit,
            ],
        },
    ]
    return m, regimes


def tank_draining_analytic(t, T=1.0, A=1.0, c=2.0, Qmax=1.0, h0=1.0):
    import math

    hcrit = Qmax / c
    tstar = A * (h0 - hcrit) / Qmax
    if t <= tstar:
        return h0 - (Qmax / A) * t

    return hcrit * math.exp(-(c / A) * (t - tstar))


def _friction(Re, Recrit=2300.0):
    return 64.0 / Re if Re <= Recrit else 0.316 / Re**0.25


def pipe_flow(T=1.0, Re0=1000.0, Re1=4000.0, Recrit=2300.0, LD=100.0):
    """Pumping energy over a flow ramp whose friction regime switches laminar -> turbulent.

    Shared DAE at model level (pumping power). The disjunction picks the friction
    correlation per time point. Re is a prescribed ramp.
    The friction factor jumps at the transition.

        Re(t) = Re0 + (Re1-Re0) t/T,
        v = Re/1000,
        dE/dt = LD * 0.5 * f * v^3
            laminar  (Re <= Recrit): f = 64/Re
            turbulent(Re >= Recrit): f = 0.316 Re^(-0.25)
    """
    m = ConcreteModel()
    m.t = ContinuousSet(bounds=(0, T))
    m.Re = Var(m.t, bounds=(Re0, Re1))
    m.f = Var(m.t, bounds=(0.0, 0.2))
    m.E = Var(m.t, bounds=(0, 1.0e5))
    m.dE = DerivativeVar(m.E, wrt=m.t, bounds=(0, 1.0e5))
    m.ic = Constraint(expr=m.E[0] == 0.0)
    m.re_def = Constraint(
        m.t, rule=lambda mm, ti: mm.Re[ti] == Re0 + (Re1 - Re0) * ti / T
    )
    m.dE_def = Constraint(
        m.t,
        rule=lambda mm, ti: mm.dE[ti]
        == LD * 0.5 * mm.f[ti] * (mm.Re[ti] / 1000.0) ** 3,
    )
    m.obj = Objective(expr=m.E[m.t.last()], sense=minimize)

    regimes = [
        {
            "name": "lam",
            "cons": [
                lambda m, ti: m.f[ti] == 64.0 / m.Re[ti],
                lambda m, ti: m.Re[ti] <= Recrit,
            ],
        },
        {
            "name": "turb",
            "cons": [
                lambda m, ti: m.f[ti] == 0.316 / m.Re[ti] ** 0.25,
                lambda m, ti: m.Re[ti] >= Recrit,
            ],
        },
    ]
    return m, regimes


def pipe_flow_reference(
    T=1.0, Re0=1000.0, Re1=4000.0, Recrit=2300.0, LD=100.0, n=200000
):
    """Fine-grid trapezoidal reference for E(T)."""
    dt = T / n
    E = 0.0

    def rate(t):
        Re = Re0 + (Re1 - Re0) * t / T
        return LD * 0.5 * _friction(Re, Recrit) * (Re / 1000.0) ** 3

    prev = rate(0.0)
    for i in range(1, n + 1):
        cur = rate(i * dt)
        E += 0.5 * (prev + cur) * dt
        prev = cur

    return E
