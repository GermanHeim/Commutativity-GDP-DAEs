# type: ignore
"""Structural metrics for comparing DR and RD models.

  * Jacobian sparsity: nonzeros of the constraint Jacobian and its degree sequences.
  * Hessian sparsity: nonzeros of the Lagrangian Hessian.
  * LP relaxation: multisets of per-constraint coefficient signatures and
    per-variable (bounds, kind) signatures.
"""

from collections import Counter

from pyomo.environ import Constraint, Objective, Var, value
from pyomo.core.expr import identify_variables
from pyomo.repn import generate_standard_repn

_RND = 9


def _r(x):
    v = value(x, exception=False)
    return None if v is None else round(float(v), _RND)


def jacobian(m):
    """Structural Jacobian: (nnz, sorted row-degree seq, sorted col-degree seq).

    Row degree = # distinct var in a constr body.
    Column degree = # constr a var appears in.
    nnz = sum of row degrees.
    """
    col = Counter()
    rows = []
    for c in m.component_data_objects(Constraint, active=True, descend_into=True):
        ids = {id(v) for v in identify_variables(c.body, include_fixed=False)}
        rows.append(len(ids))
        for i in ids:
            col[i] += 1

    return sum(rows), tuple(sorted(rows)), tuple(sorted(col.values()))


def hessian_nnz(m):
    """Structural nonzeros of the Lagrangian Hessian.

    A pair (i, j) is a structural nonzero if some objective/constraint has a
    quadratic term in (x_i, x_j) or a general nonlinear term involving both
    (conservatively, all pairs among the NL subexpression's variables, diagonal incl).
    """
    pairs = set()

    def add_expr(expr):
        repn = generate_standard_repn(expr, quadratic=True, compute_values=True)
        for v1, v2 in repn.quadratic_vars:
            pairs.add(tuple(sorted((id(v1), id(v2)))))

        if repn.nonlinear_expr is not None:
            nl = [
                id(v)
                for v in identify_variables(repn.nonlinear_expr, include_fixed=False)
            ]
            for a in range(len(nl)):
                for b in range(a, len(nl)):
                    pairs.add(tuple(sorted((nl[a], nl[b]))))

    for o in m.component_data_objects(Objective, active=True, descend_into=True):
        add_expr(o.expr)

    for c in m.component_data_objects(Constraint, active=True, descend_into=True):
        add_expr(c.body)

    return len(pairs)


def constraint_signatures(m):
    """Multiset of renaming-invariant per-constraint signatures.

    Each signature is (sorted linear coefs, sorted quadratic coefs, has-nonlinear,
    constant, lower, upper).
    """
    sigs = Counter()
    for c in m.component_data_objects(Constraint, active=True, descend_into=True):
        repn = generate_standard_repn(c.body, quadratic=True, compute_values=True)
        sig = (
            tuple(sorted(round(float(x), _RND) for x in repn.linear_coefs)),
            tuple(sorted(round(float(x), _RND) for x in repn.quadratic_coefs)),
            repn.nonlinear_expr is not None,
            round(float(repn.constant), _RND),
            _r(c.lower),
            _r(c.upper),
        )
        sigs[sig] += 1

    return sigs


def variable_signatures(m):
    """Multiset of (lower, upper, kind) over variables.

    Captures big-M/disaggregation bounds built into variable domains.
    """
    sigs = Counter()
    for v in m.component_data_objects(Var, active=True, descend_into=True):
        kind = "B" if v.is_binary() else ("I" if v.is_integer() else "C")
        sigs[(_r(v.lb), _r(v.ub), kind)] += 1

    return sigs


def structural(m):
    """All deterministic structural descriptors of a model, in one dict."""
    jnnz, rowdeg, coldeg = jacobian(m)
    return dict(
        jac_nnz=jnnz,
        row_deg=rowdeg,
        col_deg=coldeg,
        hess_nnz=hessian_nnz(m),
        con_sig=constraint_signatures(m),
        var_sig=variable_signatures(m),
    )


def same_relaxation(mA, mB):
    """Compare two models (e.g. DR vs RD) structurally.

    Returns one boolean per metric (Jacobian nnz, Hessian nnz, degree sequences,
    constraint signatures, variable signatures) and ``iso``, true when all match.
    """
    a, b = structural(mA), structural(mB)
    r = dict(
        jac_nnz_eq=a["jac_nnz"] == b["jac_nnz"],
        hess_nnz_eq=a["hess_nnz"] == b["hess_nnz"],
        degseq_eq=(a["row_deg"], a["col_deg"]) == (b["row_deg"], b["col_deg"]),
        con_sig_eq=a["con_sig"] == b["con_sig"],
        var_sig_eq=a["var_sig"] == b["var_sig"],
    )
    r["iso"] = all(r.values())
    return r
