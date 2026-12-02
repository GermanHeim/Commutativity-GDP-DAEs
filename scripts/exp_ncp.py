# type: ignore
"""Check DR/cs vs RD/cs isomorphism for ncp in {1, 2, 3, 5}, for every model x reform."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gdp_dae.benchmarks import BENCHMARKS
from gdp_dae.cs_reform import build_DR_cs, build_RD
from gdp_dae.metrics import same_relaxation, structural
from gdp_dae.sweep import write_csv

NCPS = (1, 2, 3, 5)
REFORMS = ("bigm", "mbigm", "hull")
NFE = 20


def main():
    here = os.path.dirname(__file__)
    rows = []
    for mname, cfg in BENCHMARKS.items():
        for ncp in NCPS:
            disc = dict(nfe=NFE, ncp=ncp, scheme="LAGRANGE-RADAU")
            for reform in REFORMS:
                try:
                    dr = build_DR_cs(cfg["spec"], disc, reform=reform)
                    rd = build_RD(cfg["spec"], disc, reform=reform, time_indexed=True)
                except NotImplementedError:
                    rows.append(dict(model=mname, ncp=ncp, reform=reform, note="N/A"))
                    continue

                r = same_relaxation(dr, rd)
                rows.append(
                    dict(
                        model=mname,
                        ncp=ncp,
                        reform=reform,
                        vars=structural_vars(dr),
                        jac_nnz=structural(dr)["jac_nnz"],
                        iso=r["iso"],
                        **{
                            k: r[k]
                            for k in (
                                "jac_nnz_eq",
                                "hess_nnz_eq",
                                "con_sig_eq",
                                "var_sig_eq",
                            )
                        },
                    )
                )
                print(f"{mname:12s} ncp={ncp} {reform:5s}: iso={r['iso']}")

    write_csv(os.path.join(here, "..", "results", "ncp.csv"), rows)
    ok = [r for r in rows if "iso" in r]
    print(
        f"\n{sum(1 for r in ok if r['iso'])}/{len(ok)} isomorphic across ncp "
        f"{{1,2,3,5}} ({sum(1 for r in rows if r.get('note') == 'N/A')} N/A)"
    )


def structural_vars(m):
    from pyomo.environ import Var

    return sum(1 for _ in m.component_data_objects(Var, active=True))


if __name__ == "__main__":
    main()
