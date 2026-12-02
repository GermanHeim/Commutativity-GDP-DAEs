# type: ignore
"""Scalability: model size and runtime vs number of finite elements.

Two exp:
  (size, all models):           nfe in {10,20,40,80,160}: vars, cons, jac_nnz for DR and RD.
                                DR and RD coincide exactly.
  (time, representative pair):  15 Gurobi seeds per (nfe, order); report mean/std of
                                the MINLP solve wall-time. Timing is the only seed-dependent
                                quantity. A global warmup plus one discarded solve per
                                group keeps first-solve setup cost out of the samples.

Reform = single big-M (applies to all six models).
"""

import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gdp_dae.benchmarks import BENCHMARKS, REPRESENTATIVE
from gdp_dae.cs_reform import build_DR_cs, build_RD
from gdp_dae.metrics import structural
from gdp_dae.sweep import solve_model, counts, write_csv

NFES = (10, 20, 40, 80, 160)
SEEDS = tuple(range(15))
REPS = 3

BUILDERS = {
    "DR": (build_DR_cs, dict(reform="bigm")),
    "RD": (build_RD, dict(reform="bigm", time_indexed=True)),
}


def _warmup():
    """Solve the linear and nonlinear representative models once with both builders,
    so one-time setup (Gurobi env, Pyomo writers) is not timed."""
    disc = dict(nfe=5, ncp=3, scheme="LAGRANGE-RADAU")
    for mname in REPRESENTATIVE:
        cfg = BENCHMARKS[mname]
        for builder, kw in BUILDERS.values():
            solve_model(builder(cfg["spec"], disc, **kw))


def main():
    here = os.path.dirname(__file__)
    _warmup()
    rows = []
    for mname, cfg in BENCHMARKS.items():
        for nfe in NFES:
            disc = dict(nfe=nfe, ncp=3, scheme="LAGRANGE-RADAU")
            for order, (builder, kw) in BUILDERS.items():
                m = builder(cfg["spec"], disc, **kw)
                nv, nb, nc = counts(m)
                jnnz = structural(m)["jac_nnz"]
                row = dict(
                    model=mname,
                    nfe=nfe,
                    order=order,
                    vars=nv,
                    bins=nb,
                    cons=nc,
                    jac_nnz=jnnz,
                    solve_mean="",
                    solve_std="",
                    n_seeds=0,
                )
                if mname in REPRESENTATIVE:
                    # untimed solve to absorb size-dep setup
                    solve_model(builder(cfg["spec"], disc, **kw))
                    ts = []
                    for s in SEEDS:
                        reps = []
                        for _ in range(REPS):
                            mm = builder(cfg["spec"], disc, **kw)
                            t0 = time.perf_counter()
                            solve_model(mm, seed=s)
                            reps.append(time.perf_counter() - t0)

                        ts.append(min(reps))

                    row["solve_mean"] = statistics.mean(ts)
                    row["solve_std"] = statistics.pstdev(ts)
                    row["n_seeds"] = len(ts)

                rows.append(row)
                sm = (
                    ""
                    if row["n_seeds"] == 0
                    else f" solve={row['solve_mean']:.3f}+/-{row['solve_std']:.3f}s"
                )
                print(
                    f"{mname:12s} nfe={nfe:<4d} {order}: vars={nv} cons={nc} jac_nnz={jnnz}{sm}"
                )

    write_csv(os.path.join(here, "..", "results", "scalability.csv"), rows)
    print(f"\nwrote results/scalability.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
