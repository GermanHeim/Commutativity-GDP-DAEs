# type: ignore
"""Ordering x reformulation sweep engine.

A caller supplies an ordered dict of model configs and calls run_sweep(...).
Each model cfg:
    spec:     () -> (m, regimes)          the declarative model (see cs_reform/models)
    objvar:   (m) -> float                 reads the objective-relevant final state
    ref:      float                        reference objective for validation
    M:        float                        big-M constant for CS-aware single big-M
    m_solver: str                          V1 solver for mbigm M-subproblems
                                           (gurobi for linear models, baron for nonlinear)

Per (model x nfe x method) it records termination, objective vs reference, the root
relaxation bound (integrality relaxed) and integrality gap |obj-root|, model size,
and solve wall-time, and writes a CSV.

Methods compared:
    DR/stock: discretize -> stock pyomo.gdp (bigm, mbigm, hull, psplit, cuttingplane)
    DR/cs   : discretize -> CS-aware reformulation (bigm, mbigm, hull)
    RD/cs   : CS-aware reformulation -> discretize (bigm, mbigm, hull)

DR/cs vs RD/cs is the commutativity test, since psplit/cuttingplane are DR-only.
Solver: gurobi 13 (GurobiDirectMINLP), handling linear MILP and nonlinear MINLP.
"""

import csv
import os
import time

from pyomo.environ import Var, Constraint, TransformationFactory
from pyomo.contrib.solver.solvers.gurobi import GurobiDirectMINLP

from gdp_dae.cs_reform import build_DR, build_DR_cs, build_RD
from gdp_dae.metrics import jacobian, hessian_nnz

_GRB = GurobiDirectMINLP()
_GRB.config.time_limit = 300
_GRB.config.raise_exception_on_nonoptimal_result = False

# (order, reform, impl, builder, kwargs-from-cfg)
METHODS = [
    ("DR", "bigm", "stock", build_DR, lambda c: dict(reform="bigm", time_indexed=True)),
    (
        "DR",
        "mbigm",
        "stock",
        build_DR,
        lambda c: dict(reform="mbigm", time_indexed=True, m_solver=c["m_solver"]),
    ),
    ("DR", "hull", "stock", build_DR, lambda c: dict(reform="hull", time_indexed=True)),
    (
        "DR",
        "psplit",
        "stock",
        build_DR,
        lambda c: dict(reform="psplit", time_indexed=True),
    ),
    (
        "DR",
        "cuttingplane",
        "stock",
        build_DR,
        lambda c: dict(reform="cuttingplane", time_indexed=True),
    ),
    ("DR", "bigm", "cs", build_DR_cs, lambda c: dict(reform="bigm")),
    ("DR", "mbigm", "cs", build_DR_cs, lambda c: dict(reform="mbigm")),
    ("DR", "hull", "cs", build_DR_cs, lambda c: dict(reform="hull")),
    ("RD", "bigm", "cs", build_RD, lambda c: dict(reform="bigm", time_indexed=True)),
    ("RD", "mbigm", "cs", build_RD, lambda c: dict(reform="mbigm", time_indexed=True)),
    ("RD", "hull", "cs", build_RD, lambda c: dict(reform="hull", time_indexed=True)),
]


def solve_model(m, seed=None):
    """Solve m. When ``seed`` is given, set Gurobi's ``Seed`` parameter so the
    (seed-dependent) wall-clock time can be sampled. Structural results are
    seed-independent."""
    if seed is not None:
        _GRB.config.solver_options["Seed"] = int(seed)

    res = _GRB.solve(m)
    return str(res.termination_condition).split(".")[-1]


def counts(m):
    nv = nb = nc = 0
    for v in m.component_data_objects(Var, active=True):
        nv += 1
        nb += v.is_binary()

    for _ in m.component_data_objects(Constraint, active=True):
        nc += 1

    return nv, nb, nc


def root_bound(m, objvar):
    """Continuous relaxation bound, relax integrality, solve, return relaxed objective.

    Only a converged relaxation gives a valid bound, so we return None unless
    the relaxation solved to optimality.
    """
    try:
        r = m.clone()
        TransformationFactory("core.relax_integer_vars").apply_to(r)
        if solve_model(r) != "convergenceCriteriaSatisfied":
            return None

        return objvar(r)
    except Exception:
        return None


def run_one(builder, kwargs, spec, disc, objvar, ref, seed=None, with_structural=True):
    """Build (timed separately as ``build_s``), solve, and record metrics.

    ``seed`` sets Gurobi's seed for timing samples. ``with_structural`` adds the
    deterministic Jacobian/Hessian nonzero counts.
    """
    try:
        t0 = time.perf_counter()
        m = builder(spec, disc, **kwargs)
        build_s = time.perf_counter() - t0
    except NotImplementedError as e:
        return dict(term="N/A", note=str(e)[:50])
    except Exception as e:
        return dict(
            term="ERROR", note=f"{type(e).__name__}: {str(e).splitlines()[0][:60]}"
        )

    try:
        jnnz = jacobian(m)[0] if with_structural else None
        hnnz = hessian_nnz(m) if with_structural else None
        t1 = time.perf_counter()
        term = solve_model(m, seed=seed)
        solve_s = time.perf_counter() - t1
        nv, nb, nc = counts(m)
        obj = objvar(m)
        err = abs(obj - ref) / abs(ref) if ref else None
        root = root_bound(m, objvar)
        gap = abs(obj - root) if root is not None else None
        return dict(
            term=term,
            obj=obj,
            err=err,
            root=root,
            gap=gap,
            vars=nv,
            bins=nb,
            cons=nc,
            jac_nnz=jnnz,
            hess_nnz=hnnz,
            build_s=build_s,
            solve_s=solve_s,
        )
    except Exception as e:
        return dict(
            term="ERROR", note=f"{type(e).__name__}: {str(e).splitlines()[0][:60]}"
        )


def _cell(r, key, fmt="{}"):
    v = r.get(key)
    return "-" if v is None else fmt.format(v)


def write_csv(path, rows, fields=None):
    """Write a list of dict rows to a CSV.

    ``fields`` fixes the column order, if omitted, the union of keys
    is used.
    """
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    return path


SWEEP_FIELDS = [
    "model",
    "nfe",
    "order",
    "reform",
    "impl",
    "term",
    "obj",
    "err",
    "root",
    "gap",
    "vars",
    "bins",
    "cons",
    "jac_nnz",
    "hess_nnz",
    "build_s",
    "solve_s",
    "note",
]


def run_sweep(models, out_path, nfes=(10, 20, 40), ncp=3):
    """models: ordered dict {name: cfg}. Writes a flat CSV of the raw rows to out_path."""
    rows = []
    for mname, cfg in models.items():
        for nfe in nfes:
            disc = dict(nfe=nfe, ncp=ncp, scheme="LAGRANGE-RADAU")
            for order, reform, impl, builder, kwf in METHODS:
                r = run_one(
                    builder, kwf(cfg), cfg["spec"], disc, cfg["objvar"], cfg["ref"]
                )
                r.update(model=mname, nfe=nfe, order=order, reform=reform, impl=impl)
                rows.append(r)
                tag = f"{mname} nfe={nfe:<3d} {order}/{reform}/{impl}"
                if r["term"] in ("ERROR", "N/A"):
                    print(f"{tag}: {r['term']}  {r.get('note', '')}")
                else:
                    g = "-" if r["gap"] is None else f"{r['gap']:.4f}"
                    print(
                        f"{tag}: obj={r['obj']:.4f} root={_cell(r, 'root', '{:.4f}')} gap={g} "
                        f"vars={r['vars']} cons={r['cons']} solve={r['solve_s']:.2f}s"
                    )

    write_csv(out_path, rows, fields=SWEEP_FIELDS)
    print(f"\nwrote {os.path.relpath(out_path)}")
    return rows
