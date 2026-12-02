# type: ignore
"""ContinuousSet-aware GDP reformulations + order pipelines.

Stock gdp.bigm/mbigm/hull flatten the ContinuousSet index, so they cannot be applied
before discretization (RD). The reformulations here keep their constraints
ContinuousSet-indexed, so a later dae discretization expands them to every grid point,
and DR and RD use the same reformulation code.

Spec contract (see models.py):
    spec() -> (m, regimes)
        regimes = [{"name": str, "cons": [rule(m, ti) -> relational expr in {==,<=,>=}]}, ...]

Reformulations (time-indexed, regime may switch along the domain):
    cs_aware_bigm_t   single Big-M (M estimated per constraint from variable bounds,
                      stock gdp.bigm-style, unless a constant override is passed).
    cs_aware_mbigm_t  Multiple Big-M: per-(constraint, other-regime) M from interval bounds
                      tightened by the other regime's simple bound-constraints (FBBT).
    cs_aware_hull_t   Hull (perspective) reformulation for LINEAR disjunct constraints
                      (raises NotImplementedError on nonlinear bodies).
"""

from pyomo.environ import Var, Constraint, Binary, Set, value
from pyomo.gdp import Disjunct, Disjunction
from pyomo.core.expr.relational_expr import EqualityExpression, InequalityExpression
from pyomo.contrib.fbbt.fbbt import compute_bounds_on_expr
from pyomo.repn import generate_standard_repn

from gdp_dae.dae_patch import discretize, apply_gdp, install

install()


def _time_set(m):
    from pyomo.dae import ContinuousSet

    css = list(m.component_objects(ContinuousSet))
    assert len(css) == 1, "expected exactly one ContinuousSet"
    return css[0]


def _indicators_t(m, names):
    """Create time-indexed binary indicators m.y[name, t] and the per-t exactly-one XOR."""
    t = _time_set(m)
    m.rset = Set(initialize=names, ordered=True)
    m.y = Var(m.rset, t, domain=Binary)
    m.pick = Constraint(t, rule=lambda mm, ti: sum(mm.y[n, ti] for n in names) == 1)
    return t


def _relational_pieces(relexpr, slack):
    """Big-M relaxation of a relational expr relaxed by `slack` (= M*(1-y) >= 0)."""
    body = relexpr.arg(0) - relexpr.arg(1)
    if isinstance(relexpr, EqualityExpression):
        return [body <= slack, body >= -slack]

    return [body <= slack]


def _piece_bodies(relexpr):
    """The '<= 0' bodies of a relational expr: equality -> [b, -b]; inequality -> [b]."""
    b = relexpr.arg(0) - relexpr.arg(1)
    if isinstance(relexpr, EqualityExpression):
        return [b, -b]

    return [b]


def _is_var(x):
    return hasattr(x, "is_variable_type") and x.is_variable_type()


def _num(x):
    try:
        return float(value(x))
    except Exception:
        return None


def _simple_bound(relexpr):
    """If relexpr is 'var <= const' or 'const <= var', return (vardata, 'ub'|'lb', value)."""
    if not isinstance(relexpr, InequalityExpression):
        return None

    a, b = relexpr.arg(0), relexpr.arg(1)  # a <= b
    if _is_var(a) and not _is_var(b):
        c = _num(b)
        return (a, "ub", c) if c is not None else None

    if _is_var(b) and not _is_var(a):
        c = _num(a)
        return (b, "lb", c) if c is not None else None

    return None


def _estimate_M(piece_body):
    """Big-M for one '<= 0' body: its interval (FBBT) upper bound over the declared
    variable bounds, as in stock gdp.bigm. Does not depend on the grid."""
    _lb, ub = compute_bounds_on_expr(piece_body)
    if ub is None or ub == float("inf"):
        raise ValueError(
            "cannot estimate big-M: body is unbounded above over the variable "
            "bounds; tighten the variable bounds or pass an explicit M"
        )

    return ub


# --- Big-M ---

def cs_aware_bigm_t(m, regimes, M=None):
    """Time-indexed single Big-M.

    With ``M=None``, M is estimated per constraint piece by ``_estimate_M``;
    otherwise the given constant is used for every piece.
    """
    t = _indicators_t(m, [r["name"] for r in regimes])
    t0 = t.first()

    for r in regimes:
        n = r["name"]
        for i, rule in enumerate(r["cons"]):
            bodies = _piece_bodies(rule(m, t0))
            for p in range(len(bodies)):
                Mp = M if M is not None else _estimate_M(bodies[p])

                def rulep(mm, ti, _rule=rule, _p=p, _n=n, _M=Mp):
                    body = _piece_bodies(_rule(mm, ti))[_p]
                    return body <= _M * (1 - mm.y[_n, ti])

                m.add_component(f"bigm_{n}_{i}_{p}", Constraint(t, rule=rulep))


# --- Multiple Big-M ---

def _M_under(regime_j, piece_body, m, ti):
    """Upper bound of piece_body over the region where regime_j is active.

    Tightens variable intervals using regime_j's simple bound-constraints, then FBBT.
    (Uses only bound-type inequalities -> a valid, conservative multiple-big-M M.)
    """
    tights = [
        sb for sb in (_simple_bound(rule(m, ti)) for rule in regime_j["cons"]) if sb
    ]

    # a regime can bound the same var twice (Tsw1 <= Tv <= Tsw2), so save each var once
    saved = {}
    for v, _kind, _c in tights:
        saved.setdefault(id(v), (v, v.lb, v.ub))

    for v, kind, c in tights:
        if kind == "ub":
            v.setub(c if v.ub is None else min(v.ub, c))
        else:
            v.setlb(c if v.lb is None else max(v.lb, c))

    _lb, ub = compute_bounds_on_expr(piece_body)
    for v, lo, hi in saved.values():
        v.setlb(lo)
        v.setub(hi)

    return ub


def cs_aware_mbigm_t(m, regimes, **_):
    """Time-indexed Multiple Big-M: body <= sum_{j != k} M_{k,j} y_j."""
    names = [r["name"] for r in regimes]
    t = _indicators_t(m, names)
    t0 = t.first()

    for r in regimes:
        n = r["name"]
        others = [rr for rr in regimes if rr["name"] != n]
        for i, rule in enumerate(r["cons"]):
            bodies = _piece_bodies(rule(m, t0))
            for p in range(len(bodies)):
                Ms = {rr["name"]: _M_under(rr, bodies[p], m, t0) for rr in others}

                def rulep(mm, ti, _rule=rule, _p=p, _Ms=Ms):
                    body = _piece_bodies(_rule(mm, ti))[_p]
                    return body <= sum(_Ms[j] * mm.y[j, ti] for j in _Ms)

                m.add_component(f"mbigm_{n}_{i}_{p}", Constraint(t, rule=rulep))


# --- Hull, linear disjunct constraints ---

def _orig_bounds(comp):
    d = next(iter(comp.values()))
    return d.lb, d.ub


def cs_aware_hull_t(m, regimes, **_):
    """Time-indexed convex-hull reformulation for LINEAR disjunct constraints."""
    names = [r["name"] for r in regimes]
    t = _indicators_t(m, names)

    # collect parent Var components appearing in any disjunct constraint, assert linear
    comps = {}
    for r in regimes:
        for rule in r["cons"]:
            e = rule(m, t.first())
            repn = generate_standard_repn(e.arg(0) - e.arg(1))
            if repn.nonlinear_expr is not None or repn.quadratic_coefs:
                raise NotImplementedError(
                    "cs-aware hull supports linear disjunct constraints only"
                )

            for v in repn.linear_vars:
                comps[v.parent_component().local_name] = v.parent_component()

    # disaggregated variables m._dis_<var>[regime, t], with 0 in range
    disagg = {}
    for cname, comp in comps.items():
        lb, ub = _orig_bounds(comp)
        D = Var(m.rset, t, bounds=(min(0.0, lb), max(0.0, ub)))
        m.add_component(f"_dis_{cname}", D)
        disagg[cname] = D

    # linking: original var = sum of disaggregates
    for cname, comp in comps.items():
        D = disagg[cname]
        m.add_component(
            f"_link_{cname}",
            Constraint(
                t,
                rule=lambda mm, ti, _c=comp, _D=D: _c[ti]
                == sum(_D[n, ti] for n in names),
            ),
        )

    # disaggregation bounds: lb*y <= D <= ub*y
    for cname, comp in comps.items():
        lb, ub = _orig_bounds(comp)
        D = disagg[cname]
        m.add_component(
            f"_dlo_{cname}",
            Constraint(
                m.rset,
                t,
                rule=lambda mm, n, ti, _D=D, _lb=lb: _lb * mm.y[n, ti] <= _D[n, ti],
            ),
        )
        m.add_component(
            f"_dhi_{cname}",
            Constraint(
                m.rset,
                t,
                rule=lambda mm, n, ti, _D=D, _ub=ub: _D[n, ti] <= _ub * mm.y[n, ti],
            ),
        )

    # perspective constraints per regime constraint
    def persp(rule, n):
        def _r(mm, ti):
            e = rule(mm, ti)
            repn = generate_standard_repn(e.arg(0) - e.arg(1))
            expr = sum(
                c * disagg[v.parent_component().local_name][n, ti]
                for c, v in zip(repn.linear_coefs, repn.linear_vars)
            )
            expr = expr + repn.constant * mm.y[n, ti]
            return (expr == 0) if isinstance(e, EqualityExpression) else (expr <= 0)

        return _r

    for r in regimes:
        n = r["name"]
        for i, rule in enumerate(r["cons"]):
            m.add_component(f"_hull_{n}_{i}", Constraint(t, rule=persp(rule, n)))


# --- global single Big-M (whole-horizon regime) ---

def cs_aware_bigm(m, regimes, M=None):
    """Whole-horizon single Big-M; M is chosen as in ``cs_aware_bigm_t``."""
    t = _time_set(m)
    names = [r["name"] for r in regimes]
    m.rset = Set(initialize=names, ordered=True)
    m.y = Var(m.rset, domain=Binary)
    m.pick = Constraint(expr=sum(m.y[n] for n in names) == 1)
    t0 = t.first()
    for r in regimes:
        n = r["name"]
        for i, rule in enumerate(r["cons"]):
            bodies = _piece_bodies(rule(m, t0))
            for p in range(len(bodies)):
                Mp = M if M is not None else _estimate_M(bodies[p])

                def rulep(mm, ti, _rule=rule, _p=p, _n=n, _M=Mp):
                    body = _piece_bodies(_rule(mm, ti))[_p]
                    return body <= _M * (1 - mm.y[_n])

                m.add_component(f"bigm_{n}_{i}_{p}", Constraint(t, rule=rulep))


# --- disjunct construction (stock-gdp DR side) ---

def build_disjuncts(m, regimes):
    """Global regime: one Disjunct per regime over the (already-finite) time set."""
    t = _time_set(m)
    djs = []
    for r in regimes:
        d = Disjunct()
        m.add_component(f"dj_{r['name']}", d)
        for i, rule in enumerate(r["cons"]):
            d.add_component(
                f"c{i}", Constraint(t, rule=(lambda _b, ti, _r=rule: _r(m, ti)))
            )

        djs.append(d)

    m.add_component("pick", Disjunction(expr=djs))


def build_disjuncts_t(m, regimes):
    """Time-indexed regime: a disjunction among regimes at each time point."""
    t = _time_set(m)
    names = [r["name"] for r in regimes]
    holders = {}
    for r in regimes:
        n = r["name"]

        def _drule(d, ti, _r=r):
            mm = d.model()
            for i, rule in enumerate(_r["cons"]):
                d.add_component(f"c{i}", Constraint(expr=rule(mm, ti)))

        D = Disjunct(t, rule=_drule)
        m.add_component(f"dj_{n}", D)
        holders[n] = D

    m.add_component(
        "pick", Disjunction(t, rule=lambda mm, ti: [holders[n][ti] for n in names])
    )


# --- order pipelines ---

_CS_REFORMS = {
    "bigm": cs_aware_bigm_t,
    "mbigm": cs_aware_mbigm_t,
    "hull": cs_aware_hull_t,
}


def build_DR(spec, disc_kw, reform="bigm", time_indexed=False, m_solver="gurobi"):
    """discretize -> reformulate (stock gdp on the finite grid)."""
    m, regimes = spec()
    discretize(m, **disc_kw)
    (build_disjuncts_t if time_indexed else build_disjuncts)(m, regimes)
    apply_gdp(m, reform, m_solver=m_solver)
    return m


def _apply_cs(m, regimes, reform, M):
    if reform == "bigm":
        cs_aware_bigm_t(m, regimes, M=M)
    else:
        _CS_REFORMS[reform](m, regimes)


def build_DR_cs(spec, disc_kw, reform="bigm", M=None):
    """discretize -> CS-aware reformulate."""
    m, regimes = spec()
    discretize(m, **disc_kw)
    _apply_cs(m, regimes, reform, M)
    return m


def build_RD(spec, disc_kw, reform="bigm", M=None, time_indexed=False):
    """reformulate (CS-aware) -> discretize."""
    m, regimes = spec()
    if not time_indexed:
        cs_aware_bigm(m, regimes, M=M)
    else:
        _apply_cs(m, regimes, reform, M)

    discretize(m, **disc_kw)
    return m
