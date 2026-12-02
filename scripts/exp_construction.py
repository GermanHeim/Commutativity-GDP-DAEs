# type: ignore
"""Model build time for DR/cs and RD/cs.

For each model x nfe x reform, time the model build (no solve), reported as mean and
std over REPEATS builds, together with the Jacobian nnz.
"""

import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gdp_dae.benchmarks import BENCHMARKS, HULL_OK
from gdp_dae.cs_reform import build_DR_cs, build_RD
from gdp_dae.metrics import structural
from gdp_dae.sweep import write_csv

NFES = (10, 20, 40, 80, 160)
REPEATS = 30

BUILDERS = {
    "DR": (build_DR_cs, lambda reform: dict(reform=reform)),
    "RD": (build_RD, lambda reform: dict(reform=reform, time_indexed=True)),
}


def _time_build(builder, spec, disc, kw):
    # Mean +/- population std of the build wall-time over REPEATS builds.
    builder(spec, disc, **kw) # warmup, discarded
    ts = []
    m = None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        m = builder(spec, disc, **kw)
        ts.append(time.perf_counter() - t0)

    return statistics.mean(ts), statistics.pstdev(ts), m


def main():
    here = os.path.dirname(__file__)
    rows = []
    for mname, cfg in BENCHMARKS.items():
        reforms = ["bigm", "mbigm"] + (["hull"] if mname in HULL_OK else [])
        for nfe in NFES:
            disc = dict(nfe=nfe, ncp=3, scheme="LAGRANGE-RADAU")
            for reform in reforms:
                for order, (builder, kwf) in BUILDERS.items():
                    bmean, bstd, m = _time_build(
                        builder, cfg["spec"], disc, kwf(reform)
                    )
                    jnnz = structural(m)["jac_nnz"]
                    rows.append(
                        dict(
                            model=mname,
                            nfe=nfe,
                            reform=reform,
                            order=order,
                            build_s=bmean,
                            build_std=bstd,
                            n_reps=REPEATS,
                            jac_nnz=jnnz,
                        )
                    )
                    print(
                        f"{mname:12s} nfe={nfe:<4d} {reform:5s} {order}: "
                        f"build={bmean * 1e3:.1f}+/-{bstd * 1e3:.1f}ms jac_nnz={jnnz}"
                    )

    write_csv(os.path.join(here, "..", "results", "construction.csv"), rows)
    print(f"\nwrote results/construction.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
