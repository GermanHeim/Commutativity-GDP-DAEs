# type: ignore
"""Medium-size benchmark models as declarative regime specs.

- bioreactor:   regime selected by the substrate S. mu = mumax and mu = (mumax/Ks) S
                agree at S = Ks, so the dynamics are continuous at the switch.
                Nonlinear (bilinear mu*X). 2 regimes.
- vandevusse:   regime selected by an exogenous temperature ramp T(t); the kinetics
                jump at the switch. Nonlinear (cA^2). 2 regimes.
- three_regime: exogenous temperature ramp crossing two thresholds. Linear. 3 regimes.
- flash_phases: exogenous temperature program through four phase configurations.
                Linear. 4 regimes.
"""

import math
from pyomo.environ import (
    ConcreteModel,
    Var,
    Constraint,
    Objective,
    minimize,
    maximize,
)
from pyomo.dae import ContinuousSet, DerivativeVar


# --- Bioreactor ---

def bioreactor(T=5.0, mumax=1.0, Ks=0.5, Y=0.5, X0=0.1, S0=2.0):
    """Biomass X, substrate S.
    Shared DAE:
        dX/dt = mu X,
        dS/dt = -mu X / Y.

    Disjunction sets the specific growth rate mu (continuous at S = Ks):
        saturated (S >= Ks): mu = mumax,
        limited   (S <= Ks): mu = (mumax/Ks) S
    """
    Xmax = X0 + Y * S0 + 0.5
    m = ConcreteModel()
    m.t = ContinuousSet(bounds=(0, T))
    m.X = Var(m.t, bounds=(0, Xmax))
    m.S = Var(m.t, bounds=(0, S0))
    m.mu = Var(m.t, bounds=(0, mumax))
    m.dX = DerivativeVar(m.X, wrt=m.t, bounds=(0, mumax * Xmax))
    m.dS = DerivativeVar(m.S, wrt=m.t, bounds=(-mumax * Xmax / Y, 0))
    m.icX = Constraint(expr=m.X[0] == X0)
    m.icS = Constraint(expr=m.S[0] == S0)
    m.gX = Constraint(m.t, rule=lambda mm, ti: mm.dX[ti] == mm.mu[ti] * mm.X[ti])
    m.gS = Constraint(m.t, rule=lambda mm, ti: mm.dS[ti] == -mm.mu[ti] * mm.X[ti] / Y)
    m.obj = Objective(expr=m.X[m.t.last()], sense=maximize)

    regimes = [
        {
            "name": "sat",
            "cons": [
                lambda m, ti: m.mu[ti] == mumax,
                lambda m, ti: m.S[ti] >= Ks,
            ],
        },
        {
            "name": "lim",
            "cons": [
                lambda m, ti: m.mu[ti] == (mumax / Ks) * m.S[ti],
                lambda m, ti: m.S[ti] <= Ks,
            ],
        },
    ]
    return m, regimes


def bioreactor_reference(T=5.0, mumax=1.0, Ks=0.5, Y=0.5, X0=0.1, S0=2.0, n=40000):
    dt = T / n
    X, S = X0, S0

    def d(X, S):
        mu = mumax if S >= Ks else (mumax / Ks) * S
        return mu * X, -mu * X / Y

    for _ in range(n):
        a = d(X, S)
        b = d(X + 0.5 * dt * a[0], S + 0.5 * dt * a[1])
        c = d(X + 0.5 * dt * b[0], S + 0.5 * dt * b[1])
        e = d(X + dt * c[0], S + dt * c[1])
        X += dt / 6 * (a[0] + 2 * b[0] + 2 * c[0] + e[0])
        S += dt / 6 * (a[1] + 2 * b[1] + 2 * c[1] + e[1])

    return X


# --- Van de Vusse ---

_VDV_LOW = dict(k1=1.0, k2=0.5, k3=0.1)
_VDV_HIGH = dict(k1=3.0, k2=1.0, k3=0.5)


def vandevusse(T=2.0, T0=300.0, T1=360.0, Tsw=330.0, cA0=1.0):
    """A->B->C, 2A->D (Van de Vusse).
    dcA/dt = -k1 cA - 2 k3 cA^2,
    dcB/dt = k1 cA - k2 cB.
    Temperature ramp T(t)=T0+(T1-T0)t/T (exogenous) selects the kinetic stage.
    """
    m = ConcreteModel()
    m.t = ContinuousSet(bounds=(0, T))
    m.cA = Var(m.t, bounds=(0, cA0))
    m.cB = Var(m.t, bounds=(0, 1.0))
    m.Tv = Var(m.t, bounds=(T0, T1))
    m.dcA = DerivativeVar(m.cA, wrt=m.t, bounds=(-5.0, 0.0))
    m.dcB = DerivativeVar(m.cB, wrt=m.t, bounds=(-2.0, 4.0))
    m.icA = Constraint(expr=m.cA[0] == cA0)
    m.icB = Constraint(expr=m.cB[0] == 0.0)
    m.Tdef = Constraint(m.t, rule=lambda mm, ti: mm.Tv[ti] == T0 + (T1 - T0) * ti / T)
    m.obj = Objective(expr=m.cB[m.t.last()], sense=maximize)

    def ode(kk):
        return [
            lambda m, ti, kk=kk: m.dcA[ti]
            == -kk["k1"] * m.cA[ti] - 2 * kk["k3"] * m.cA[ti] ** 2,
            lambda m, ti, kk=kk: m.dcB[ti] == kk["k1"] * m.cA[ti] - kk["k2"] * m.cB[ti],
        ]

    regimes = [
        {"name": "lowT", "cons": ode(_VDV_LOW) + [lambda m, ti: m.Tv[ti] <= Tsw]},
        {"name": "highT", "cons": ode(_VDV_HIGH) + [lambda m, ti: m.Tv[ti] >= Tsw]},
    ]
    return m, regimes


def vandevusse_reference(T=2.0, T0=300.0, T1=360.0, Tsw=330.0, cA0=1.0, n=40000):
    dt = T / n
    cA, cB = cA0, 0.0
    for i in range(n):
        Tv = T0 + (T1 - T0) * (i * dt) / T
        kk = _VDV_LOW if Tv <= Tsw else _VDV_HIGH
        dcA = -kk["k1"] * cA - 2 * kk["k3"] * cA**2
        dcB = kk["k1"] * cA - kk["k2"] * cB
        cA += dt * dcA
        cB += dt * dcB

    return cB


# --- Three-regime (K=3) ---

_TR_K = {"low": 0.2, "mid": 1.0, "high": 3.0}


def three_regime(T=1.0, T0=300.0, T1=600.0, Tsw1=400.0, Tsw2=500.0, C0=1.0):
    """First-order decay
    dC/dt = -k C;
    the rate constant k switches across three temperature bands of an exogenous ramp T(t).
    Tests scaling in the number of disjuncts (K=3)."""
    m = ConcreteModel()
    m.t = ContinuousSet(bounds=(0, T))
    m.C = Var(m.t, bounds=(0, C0))
    m.Tv = Var(m.t, bounds=(T0, T1))
    m.dC = DerivativeVar(m.C, wrt=m.t, bounds=(-_TR_K["high"] * C0, 0))
    m.ic = Constraint(expr=m.C[0] == C0)
    m.Tdef = Constraint(m.t, rule=lambda mm, ti: mm.Tv[ti] == T0 + (T1 - T0) * ti / T)
    m.obj = Objective(expr=m.C[m.t.last()], sense=minimize)

    regimes = [
        {
            "name": "low",
            "cons": [
                lambda m, ti: m.dC[ti] == -_TR_K["low"] * m.C[ti],
                lambda m, ti: m.Tv[ti] <= Tsw1,
            ],
        },
        {
            "name": "mid",
            "cons": [
                lambda m, ti: m.dC[ti] == -_TR_K["mid"] * m.C[ti],
                lambda m, ti: m.Tv[ti] >= Tsw1,
                lambda m, ti: m.Tv[ti] <= Tsw2,
            ],
        },
        {
            "name": "high",
            "cons": [
                lambda m, ti: m.dC[ti] == -_TR_K["high"] * m.C[ti],
                lambda m, ti: m.Tv[ti] >= Tsw2,
            ],
        },
    ]
    return m, regimes


def three_regime_analytic(T=1.0, T0=300.0, T1=600.0, Tsw1=400.0, Tsw2=500.0, C0=1.0):
    t1 = T * (Tsw1 - T0) / (T1 - T0)
    t2 = T * (Tsw2 - T0) / (T1 - T0)
    C = C0 * math.exp(-_TR_K["low"] * t1)
    C *= math.exp(-_TR_K["mid"] * (t2 - t1))
    C *= math.exp(-_TR_K["high"] * (T - t2))
    return C


# --- Multi-phase flash ---

_FLASH = dict(kc=1.0, aV=0.5, aV2=0.4, bL2=0.3)


def flash_phases(T=1.0, T0=300.0, T1=400.0, Tsw1=325.0, Tsw2=350.0, Tsw3=375.0):
    """Stylized dynamic multi-phase flash (K=4, linear, exogenous).

    An exogenous temperature program Tv(t)=T0+(T1-T0) t/T sweeps a drum through the four
    phase configurations of a flash unit:
        single liquid (Tv <= Tsw1)    : no vapor, no second liquid
        two liquid    (Tsw1..Tsw2)    : liquid-liquid split (bL2>0), still no vapor
        vapor-liquid  (Tsw2..Tsw3)    : single liquid + vapor (bV ramps up from 0)
        three phase   (Tv >= Tsw3)    : two liquids + vapor (V-L-L)

    The differential state D is the light component recovered to vapor, dD/dt = kc * bV.
    The vapor fraction bV is continuous across all thresholds, so dD/dt is continuous.
    """
    kc, aV, aV2, bL2 = _FLASH["kc"], _FLASH["aV"], _FLASH["aV2"], _FLASH["bL2"]
    m = ConcreteModel()
    m.t = ContinuousSet(bounds=(0, T))
    m.Tv = Var(m.t, bounds=(T0, T1))
    m.bV = Var(m.t, bounds=(0, 1))
    m.bL2 = Var(m.t, bounds=(0, 1))
    m.D = Var(m.t, bounds=(0, 1.0))
    m.dD = DerivativeVar(m.D, wrt=m.t, bounds=(0, kc))
    m.ic = Constraint(expr=m.D[0] == 0.0)
    m.Tdef = Constraint(m.t, rule=lambda mm, ti: mm.Tv[ti] == T0 + (T1 - T0) * ti / T)
    m.obj = Objective(expr=m.D[m.t.last()], sense=maximize)

    regimes = [
        {
            "name": "single",
            "cons": [
                lambda m, ti: m.bV[ti] == 0.0,
                lambda m, ti: m.bL2[ti] == 0.0,
                lambda m, ti: m.dD[ti] == 0.0,
                lambda m, ti: m.Tv[ti] <= Tsw1,
            ],
        },
        {
            "name": "twoliq",
            "cons": [
                lambda m, ti: m.bV[ti] == 0.0,
                lambda m, ti: m.bL2[ti] == bL2,
                lambda m, ti: m.dD[ti] == 0.0,
                lambda m, ti: m.Tv[ti] >= Tsw1,
                lambda m, ti: m.Tv[ti] <= Tsw2,
            ],
        },
        {
            "name": "vapliq",
            "cons": [
                lambda m, ti: m.bL2[ti] == 0.0,
                lambda m, ti: m.bV[ti] == aV * (m.Tv[ti] - Tsw2) / (Tsw3 - Tsw2),
                lambda m, ti: m.dD[ti] == kc * m.bV[ti],
                lambda m, ti: m.Tv[ti] >= Tsw2,
                lambda m, ti: m.Tv[ti] <= Tsw3,
            ],
        },
        {
            "name": "threeph",
            "cons": [
                lambda m, ti: m.bL2[ti] == bL2,
                lambda m, ti: m.bV[ti] == aV + aV2 * (m.Tv[ti] - Tsw3) / (T1 - Tsw3),
                lambda m, ti: m.dD[ti] == kc * m.bV[ti],
                lambda m, ti: m.Tv[ti] >= Tsw3,
            ],
        },
    ]
    return m, regimes


def flash_phases_reference(
    T=1.0, T0=300.0, T1=400.0, Tsw1=325.0, Tsw2=350.0, Tsw3=375.0, n=40000
):
    """Fine-grid reference for the light recovery D(T) = integral of kc*bV(Tv(t))."""
    kc, aV, aV2 = _FLASH["kc"], _FLASH["aV"], _FLASH["aV2"]

    def bV(Tv):
        if Tv <= Tsw2: # single liquid and two-liquid (no vap)
            return 0.0

        if Tv <= Tsw3: # vapor-liquid, ramp 0 -> aV
            return aV * (Tv - Tsw2) / (Tsw3 - Tsw2)

        return aV + aV2 * (Tv - Tsw3) / (T1 - Tsw3) # three-phase, ramp aV -> aV+aV2

    dt = T / n

    def rate(t):
        return kc * bV(T0 + (T1 - T0) * t / T)

    D = 0.0
    prev = rate(0.0)
    for i in range(1, n + 1):
        cur = rate(i * dt)
        D += 0.5 * (prev + cur) * dt
        prev = cur

    return D
